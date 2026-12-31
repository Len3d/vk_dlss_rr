# v30m: motion-flicker metric on sequences with per-frame references (val_slow / data_slow / data_mot).
# For each frame t >= T0 the error field e_t = luma(tm(out_t) - tm(ref_t)) is compared with the previous error warped along the
# display reprojection: eLF = RMS over valid pixels of box9(e_t - warp(e_{t-1})), x255. This is the low-frequency temporal
# change that the reference itself does not have (blotch / boil under motion), independent of view-dependent ref changes.
# Also reported: oLF (same on the plain output, like files/fmet.py), rLF (the reference's own floor), err = mean |e|,
# lfe = RMS box9(e) (low-frequency bias / blotch level).
# usage: python mflick.py <ckpt | dn> <dir> [<dir> ...] [--scale 2] [--t0 16] [--frames N] [--legacy-med]
#   'dn' reads the shader output s0_x{scale}_dn.bin written by PathTracer --dump-verify instead of running a network.
import sys, os, glob, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import denoiser as D

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--scale', default='2'); ap.add_argument('--t0', type=int, default=16); ap.add_argument('--frames', type=int, default=0)
ap.add_argument('--legacy-med', action='store_true', help='v24-era PyTorch median logit instead of the dn.hlsl mirror')
ap.add_argument('--no-med-gate', action='store_true', help='ablate only the handwritten pm/sup/iso/ext gate; keep the median candidate and its -5.1 base logit')
ap.add_argument('--ds-hist', action='store_true', help='v42ds: enable total+specular recurrent state and independent diffuse/specular weights')
ap.add_argument('--ds-spec-only', action='store_true', help='v42ds2: adjust only the specular history logits; diffuse keeps the shared v30 weights')
ap.add_argument('--ds-full', action='store_true', help='v43dsf: use the full independent 19-logit specular head')
ap.add_argument('--ds-split-bias', type=float, default=None)
a = ap.parse_args()

D.IN_CLAMP = 16; D.NO_SAMPLES = 'cold'
D.set_aa(2, None, (0.4, 1.2, 0.01)); D.set_med_cand(True); D.set_v11(True); D.AF_TPL = (4.0, 0.7)
D.SH_MED = not a.legacy_med
if a.no_med_gate: D.SH_PERS_G = 0.0
D.DS_HIST = a.ds_hist or a.ds_full
D.DS_SPEC_ONLY = a.ds_spec_only
D.DS_FULL = a.ds_full
if a.ds_split_bias is not None: D.DS_SPLIT_BIAS = a.ds_split_bias
net = None
if a.model != 'dn':
    sd = torch.load(a.model, map_location='cuda')['net']
    D.set_v60('v60h.weight' in sd)
    net = D.TNetSR(wide=True, afk=True, est=True, aa=True).cuda().eval(); net.load_state_dict(sd)

LW = torch.tensor([0.2126, 0.7152, 0.0722], device='cuda').view(1, 3, 1, 1)


def warp(x, pxy):
    B, _, H, W = x.shape
    g = torch.stack([pxy[:, 0] / W * 2 - 1, pxy[:, 1] / H * 2 - 1], -1)
    return F.grid_sample(x, g, mode='bilinear', padding_mode='border', align_corners=False)


def seqs(d):
    p = os.path.join(d, 's0_x%s.bin' % a.scale)
    if os.path.exists(p): return [p]
    return sorted(glob.glob(os.path.join(d, '*', 's*_x%s.bin' % a.scale)))


def run(path):
    s = D.Seq(path); n = s.frames if a.frames <= 0 else min(a.frames, s.frames)
    dn = None
    if net is None:
        dn = np.fromfile(path[:-4] + '_dn.bin', dtype=np.float16).reshape(s.frames, s.dh, s.dw, 4)[..., :3]
    st = D.init_state(1, s.dw, s.dh, 'cuda', True)
    acc = {k: [] for k in ('eLF', 'oLF', 'rLF', 'err', 'lfe')}
    pe = po = pr = None
    with torch.no_grad():
        for f in range(n):
            jit, cat = s.frame(f)
            if net is not None:
                y, st, _ = D.step_any(net, torch.from_numpy(cat)[None].cuda(), torch.from_numpy(jit)[None].cuda(), st, f == 0, s.dw, s.dh)
                out = torch.expm1(y).clamp(min=0)
            else:  # only the reprojection is needed: one cheap prep call
                c = torch.from_numpy(cat)[None].cuda(); j = torch.from_numpy(jit)[None].cuda()
                X = D.prep(c, j, st['hist'], st['guide'], f == 0, s.dw, s.dh)
                st['guide'] = torch.cat([X[:, 10:11] * 10.0, X[:, 6:9]], 1)  # same guide step_sr carries (depth / normal test)
                out = torch.from_numpy(dn[f].astype(np.float32)).cuda().permute(2, 0, 1)[None].clamp(min=0)
            ref = torch.from_numpy(s.ref(f)).cuda().permute(2, 0, 1)[None]
            o = (D.tm(out) * LW).sum(1, keepdim=True); r = (D.tm(ref) * LW).sum(1, keepdim=True); e = o - r
            pxy = D.LAST_PXY; dis = D.LAST_DIS
            inb = ((pxy[:, 0] >= 0) & (pxy[:, 0] < s.dw) & (pxy[:, 1] >= 0) & (pxy[:, 1] < s.dh)).float().unsqueeze(1)
            val = (inb * (1 - dis))
            val = -F.max_pool2d(-val, 5, 1, 2)
            if f >= a.t0 and pe is not None:
                box = lambda x: F.avg_pool2d(x, 9, 1, 4, count_include_pad=False)
                vs = val.sum().clamp(min=1)
                rms = lambda x: float(((box(x) ** 2) * val).sum() / vs) ** 0.5 * 255
                acc['eLF'].append(rms(e - warp(pe, pxy))); acc['oLF'].append(rms(o - warp(po, pxy))); acc['rLF'].append(rms(r - warp(pr, pxy)))
                acc['err'].append(float(e.abs().mean()) * 255); acc['lfe'].append(rms(e))
            pe, po, pr = e, o, r
    return {k: float(np.mean(v)) for k, v in acc.items()}


tot = []
for d in a.dirs:
    for p in seqs(d):
        r = run(p); tot.append(r)
        nm = os.path.relpath(os.path.dirname(p), os.path.dirname(os.path.dirname(p)))
        print('%-34s eLF %.3f  oLF %.3f  rLF %.3f  err %.3f  lfe %.3f' % (nm, r['eLF'], r['oLF'], r['rLF'], r['err'], r['lfe']), flush=True)
if len(tot) > 1:
    print('%-34s eLF %.3f  oLF %.3f  rLF %.3f  err %.3f  lfe %.3f' % ('MEAN', *[float(np.mean([t[k] for t in tot])) for k in ('eLF', 'oLF', 'rLF', 'err', 'lfe')]))
