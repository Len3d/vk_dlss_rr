import os
import sys, numpy as np, torch

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from denoiser import *
arch = sys.argv[1]; d = sys.argv[2]; ck = sys.argv[3]
sd = torch.load(ck)['net']
net = (tfsr_for(sd) if arch == 'tfsr' else {'conv': Net, 'tf': TNet}[arch]()).cuda().eval()
net.load_state_dict(sd)
if len(sys.argv) > 4:  # int8 calibration file: compare against the fake-quantized network (set FQ8_SKIP to the fp16 layers)
    from calib import apply_fq8
    cl = np.fromfile(sys.argv[4], np.float32); o = 0; clips = []
    for c in net.convs: clips.append(cl[o:o + c.in_channels]); o += c.in_channels
    apply_fq8(net, clips)
s = Seq(d + r'\s0_x2.bin')
dn = np.fromfile(d + r'\s0_x2_dn.bin', dtype=np.float16).reshape(s.frames, s.dh, s.dw, 4)[..., :3].astype(np.float32)
st = init_state(1, s.dw, s.dh, 'cuda', arch != 'conv')
with torch.no_grad():
    for f in range(s.frames):
        jit, cat = s.frame(f)
        y, st, _ = step_any(net, torch.from_numpy(cat)[None].cuda(), torch.from_numpy(jit)[None].cuda(), st, f == 0, s.dw, s.dh)
        py = torch.expm1(y).clamp(min=0)[0].permute(1, 2, 0).cpu().numpy()
        g = dn[f]
        print(f, 'mean|diff|', np.abs(py - g).mean(), 'max', np.abs(py - g).max(), 'mean val', g.mean())
