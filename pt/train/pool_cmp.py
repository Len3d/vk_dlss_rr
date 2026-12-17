import os
import sys, numpy as np, torch, torch.nn.functional as F

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from denoiser import *
d = sys.argv[1]; ck = sys.argv[2]
net = TNetSR().cuda().eval(); net.load_state_dict(torch.load(ck)['net'])
s = Seq(d + r'\s0_x2.bin')
raw = np.fromfile(d + r'\s0_x2_pool.bin', np.uint8)
hdr = raw[:64].view(np.uint32); mma = hdr[0]; pool = raw[64:]
names = ['XR', 'TA', 'E0', 'D1', 'T0', 'G4', 'G', 'Tk', 'U1', 'U0', 'Z', 'XD', 'Out']
off = dict(zip(names, hdr[1:14])); rw, rh = int(hdr[14]), int(hdr[15])
print('mma', mma, 'render', rw, rh, 'disp', s.dw, s.dh)
cap = {}
for i, c in enumerate(net.convs): c.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(i, o.detach()))
orig_sr = F.grid_sample
st = init_state(1, s.dw, s.dh, 'cuda', True)
with torch.no_grad():
    jit, cat = s.frame(0)
    cat = torch.from_numpy(cat)[None].cuda(); jit = torch.from_numpy(jit)[None].cuda()
    XR = prep(cat, jit, st['hist'], st['guide'], True, s.dw, s.dh, feat=st['feat'], rmode=True)[0]
    XD = prep(cat, jit, st['hist'], st['guide'], True, s.dw, s.dh, feat=st['feat'])[0]
    y, st2, _ = step_sr(net, cat, jit, st, True, s.dw, s.dh)
def gpu(name, ch, w, h):
    o = int(off[name]) * 16
    if mma:  # NHWC fp16, channels padded to 8
        cp = (ch + 7) // 8 * 8
        a = pool[o:o + w * h * cp * 2].view(np.float16).astype(np.float32).reshape(h, w, cp)[..., :ch].transpose(2, 0, 1)
    else:
        a = pool[o:o + w * h * ch * 4].view(np.float32).reshape(ch // 4, h, w, 4).transpose(0, 3, 1, 2).reshape(ch, h, w)
    return a
def cmp(name, ref, planar=False):
    ref = ref[0].cpu().numpy(); ch, h, w = ref.shape
    if planar and mma:
        o = int(off[name]) * 16
        g = pool[o:o + w * h * ch * 4].view(np.float32).reshape(ch // 4, h, w, 4).transpose(0, 3, 1, 2).reshape(ch, h, w)
    else:
        g = gpu(name, ch, w, h)
    e = np.abs(g - ref); print(f'{name:4s} {ch:3d}x{h}x{w}  mean|ref| {np.abs(ref).mean():.4f}  mean|diff| {e.mean():.6f}  max {e.max():.4f}  worst ch {e.mean((1, 2)).argmax()}')
r = F.relu
cmp('XR', XR, True); cmp('XD', XD, True)
cmp('TA', r(cap[0])); cmp('E0', r(cap[1])); cmp('D1', r(cap[2])); cmp('T0', cap[3]); cmp('G4', r(cap[4])); cmp('G', r(cap[5]))
cmp('U1', r(cap[7])); cmp('U0', r(cap[8])); cmp('Z', r(cap[9])); cmp('Out', cap[10], True)
