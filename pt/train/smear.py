
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)
"""Smearing analysis: conv vs transformer on validation sequences, bucketed by camera speed.
For each model it reports error in moving pixels, error in freshly disoccluded pixels, and how much
history the model keeps (blend alpha) in those pixels."""
import sys, math, numpy as np, torch
sys.path.insert(0, _HERE)
from denoiser import *
import glob, os

# usage: python smear.py [valdir] [nameA=ckpt nameB=ckpt]   (name starting with 'conv' -> conv net, else transformer)
dev = 'cuda'
vdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_PT, 'val')
spec = sys.argv[2:4] if len(sys.argv) > 3 else ['conv=' + os.path.join(_HERE, 'ckpt.pt'), 'tf=' + os.path.join(_HERE, 'ckpt_tf.pt')]
models = {}
for sp in spec:
    name, path = sp.split('=', 1)
    net = Net() if name.startswith('conv') else TNet()
    sd = torch.load(path)['net']; own = net.state_dict()
    for k, v in sd.items():  # older checkpoints: zero-extend appended input channels
        if own[k].shape != v.shape:
            nv = torch.zeros_like(own[k]); nv[tuple(slice(0, n) for n in v.shape)] = v; sd[k] = nv
    net.load_state_dict(sd); models[name] = net.to(dev).eval()
NA, NB = list(models)
files = sorted(f for f in glob.glob(os.path.join(vdir, 's*_x*.bin')) if not f.endswith('_dn.bin'))
seqs = [Seq(f) for f in files]


def step(net, cat, jit, st, reset, dw, dh):
    y, nst, X = step_any(net, cat, jit, st, reset, dw, dh)
    return y, nst, X, nst['alpha']


rows = []
with torch.no_grad():
    for s in seqs:
        r = {'scale': round(s.scale, 2)}
        for name, net in models.items():
            st = init_state(1, s.dw, s.dh, dev, isinstance(net, TNet))
            acc = {k: [] for k in ['mse', 'mv_err', 'dis_err', 'mv_a', 'dis_a', 'speed', 'edge_err']}
            for f in range(s.frames):
                jit, cat = s.frame(f)
                cat = torch.from_numpy(cat)[None].to(dev); jit = torch.from_numpy(jit)[None].to(dev)
                y, st, X, a = step(net, cat, jit, st, f == 0, s.dw, s.dh)
                if f < 8: continue
                ref = torch.from_numpy(s.ref(f).transpose(2, 0, 1))[None].to(dev)
                e = (tm(torch.expm1(y)) - tm(ref)).abs().mean(1, keepdim=True)
                spd = X[:, 22:23] * 8.0                                        # display px / frame
                mov = (spd > 2.0).float()
                dis = ((X[:, 18:19] > 0.5) | (X[:, 19:20] > 0.5) | (X[:, 17:18] < 0.5)).float()
                dis = F.max_pool2d(dis, 5, 1, 2)                               # include a small ring around disocclusions
                rt = tm(ref).mean(1, keepdim=True)                             # reference edges: trailing ghosts live here
                gx = (rt[..., :, 1:] - rt[..., :, :-1]).abs(); gy = (rt[..., 1:, :] - rt[..., :-1, :]).abs()
                edge = F.max_pool2d((F.pad(gx, (0, 1)) + F.pad(gy, (0, 0, 0, 1)) > 0.08).float(), 7, 1, 3) * mov
                m = lambda v, k: ((v * k).sum() / k.sum().clamp(min=1)).item()
                acc['mse'].append((e ** 2).mean().item()); acc['speed'].append(spd.mean().item())
                acc['mv_err'].append(m(e, mov)); acc['dis_err'].append(m(e, dis)); acc['edge_err'].append(m(e, edge))
                acc['mv_a'].append(m(a, mov)); acc['dis_a'].append(m(a, dis))
            for k, v in acc.items(): r[f'{name}_{k}'] = float(np.mean(v))
        r['speed'] = r[f'{NA}_speed']
        rows.append(r)
        print(f"{os.path.basename(s.path):12s} speed {r['speed']:5.2f}px/f | err moving {NA} {r[f'{NA}_mv_err']*1e3:6.2f} {NB} {r[f'{NB}_mv_err']*1e3:6.2f} | "
              f"moving edges {NA} {r[f'{NA}_edge_err']*1e3:6.2f} {NB} {r[f'{NB}_edge_err']*1e3:6.2f} | disocc {NA} {r[f'{NA}_dis_err']*1e3:6.2f} {NB} {r[f'{NB}_dis_err']*1e3:6.2f} | "
              f"hist alpha moving {NA} {r[f'{NA}_mv_a']:.2f} {NB} {r[f'{NB}_mv_a']:.2f}, disocc {NA} {r[f'{NA}_dis_a']:.2f} {NB} {r[f'{NB}_dis_a']:.2f}", flush=True)

print('\n== bucketed by speed (display px/frame), errors x1e-3 ==')
for lo, hi in [(0, 0.5), (0.5, 3), (3, 8), (8, 1e9)]:
    b = [r for r in rows if lo <= r['speed'] < hi]
    if not b: continue
    g = lambda k: np.mean([r[k] for r in b])
    print(f"speed [{lo},{hi}) n={len(b)}: PSNR {NA} {np.mean([-10*math.log10(r[f'{NA}_mse']) for r in b]):.2f} {NB} {np.mean([-10*math.log10(r[f'{NB}_mse']) for r in b]):.2f} | "
          f"moving err {NA} {g(f'{NA}_mv_err')*1e3:.2f} {NB} {g(f'{NB}_mv_err')*1e3:.2f} | moving-edge err {NA} {g(f'{NA}_edge_err')*1e3:.2f} {NB} {g(f'{NB}_edge_err')*1e3:.2f} | "
          f"disocc err {NA} {g(f'{NA}_dis_err')*1e3:.2f} {NB} {g(f'{NB}_dis_err')*1e3:.2f} | alpha moving {NA} {g(f'{NA}_mv_a'):.2f} {NB} {g(f'{NB}_mv_a'):.2f} | alpha disocc {NA} {g(f'{NA}_dis_a'):.2f} {NB} {g(f'{NB}_dis_a'):.2f}")
