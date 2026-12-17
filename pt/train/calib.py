
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)
"""int8 calibration for the conv layers of the learned denoisers.

python calib.py conv|tf ckpt out.bin [datadir]
Records the 99.99th percentile of |x| per input channel of every conv layer over training sequences and writes them (float32, layer order,
real input-channel order = PyTorch concat order) to out.bin. The host folds clip/127 into the int8 weights. apply_fq8() fake-quantizes a
network the same way the int8 tensor-core kernel computes (per-input-channel activation scale, per-output-channel weight scale).
"""
import sys, glob, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from denoiser import *

Q = 127.0


def calibrate(net, seqs, dev='cuda', frames=24):
    clips = [torch.zeros(c.in_channels, device=dev) for c in net.convs]
    hooks = []
    for i, c in enumerate(net.convs):
        def h(mod, inp, i=i):
            x = inp[0].detach().abs().transpose(0, 1).reshape(inp[0].shape[1], -1)
            x = x[:, ::7] if x.shape[1] > 2_000_000 else x
            clips[i] = torch.maximum(clips[i], torch.quantile(x.float(), 0.9999, dim=1) if x.shape[1] < 16_000_000 else x.max(1).values)
        hooks.append(c.register_forward_pre_hook(h))
    tf = isinstance(net, TNet)
    with torch.no_grad():
        for s in seqs:
            st = init_state(1, s.dw, s.dh, dev, tf)
            for f in range(min(frames, s.frames)):
                jit, cat = s.frame(f)
                _, st, _ = step_any(net, torch.from_numpy(cat)[None].to(dev), torch.from_numpy(jit)[None].to(dev), st, f == 0, s.dw, s.dh)
    for h in hooks: h.remove()
    return [c.clamp(min=1e-4).cpu().numpy() for c in clips]


def apply_fq8(net, clips):
    """Replace each conv's forward by the int8 computation (fake-quant)."""
    skip = {int(v) for v in os.environ.get('FQ8_SKIP', '').split(',') if v}
    for i, (c, clip) in enumerate(zip(net.convs, clips)):
        if i in skip: continue
        s = torch.tensor(clip, device=c.weight.device, dtype=torch.float32) / Q                  # activation scale per input channel
        w = c.weight.detach() * s[None, :, None, None]                                           # fold into weights
        ws = w.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12) / Q                                    # per output channel
        wq = torch.round(w / ws[:, None, None, None]).clamp(-Q, Q) * ws[:, None, None, None]
        def fwd(x, c=c, s=s, wq=wq):
            xq = torch.round(x / s[None, :, None, None]).clamp(-Q, Q)
            return F.conv2d(xq, wq, c.bias, c.stride, c.padding)
        c.forward = fwd


if __name__ == '__main__':
    arch, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
    d = sys.argv[4] if len(sys.argv) > 4 else os.path.join(_PT, 'data')
    net = (Net() if arch == 'conv' else TNet()).cuda().eval()
    net.load_state_dict(torch.load(ck)['net'])
    files = sorted(f for f in glob.glob(os.path.join(d, 's*_x*.bin')) if not f.endswith('_dn.bin'))
    files = files[::max(1, len(files) // 12)][:12]
    clips = calibrate(net, [Seq(f) for f in files])
    for i, c in enumerate(clips): print(i, len(c), np.round(c, 2).tolist())
    np.concatenate(clips).astype(np.float32).tofile(out)
    print('wrote', out)
