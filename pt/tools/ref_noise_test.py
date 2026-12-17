# Measures reference-image noise: renders the same dump twice with independent RNG streams (--ref-rng 0/1) and reports the
# display-space (x/(1+x), gamma 2.2) per-pixel noise std = |a-b|/sqrt(2).
# usage: python tools\ref_noise_test.py outdir scene [--frames N] [--seed S] [--tag T] [-- extra PathTracer args...]
import subprocess, sys, os, numpy as np, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); EXE = os.path.join(ROOT, 'bin', 'PathTracer.exe')
a = sys.argv[1:]; extra = a[a.index('--') + 1:] if '--' in a else []; a = a[:a.index('--')] if '--' in a else a
out, scene = a[0], a[1]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
frames, seed, tag = int(opt('--frames', 4)), int(opt('--seed', 9100)), opt('--tag', 'run')


def load(d):
    h = np.fromfile(os.path.join(d, 's0_ref.bin'), np.uint32, 6); fr, w, hh = int(h[1]), int(h[4]), int(h[5])
    return np.fromfile(os.path.join(d, 's0_ref.bin'), np.float32, offset=24).reshape(fr, hh, w, 3)


def disp(x): x = np.maximum(x, 0); return (x / (1 + x)) ** (1 / 2.2)


refs = []
for r in (0, 1):
    d = os.path.join(out, f'{scene}_{tag}_r{r}'); os.makedirs(d, exist_ok=True)
    cmd = [EXE, '--scene', scene, '--dump-seed', str(seed), '--dump-seqs', '1', '--dump', d, '--w', '384', '--h', '216', '--dump-frames', str(frames),
           '--ref-clamp', '16', '--dump-scales', '1.5', '--ref-rng', str(r)] + extra
    p = subprocess.run(cmd, cwd=os.path.dirname(EXE), capture_output=True, text=True, errors='replace')
    if p.returncode: print(p.stdout[-2000:], p.stderr[-2000:]); sys.exit(1)
    for l in p.stdout.splitlines():
        if 'ref:' in l: print(f'  r{r}: {l.strip()}')
    refs.append(load(d))
e = np.abs(disp(refs[0]) - disp(refs[1])).max(-1) / np.sqrt(2)
q = lambda p: np.percentile(e, p) * 255
print(f'{scene} [{tag}] noise (display, /255): mean {e.mean() * 255:.3f}  p99 {q(99):.2f}  p99.9 {q(99.9):.2f}  max {e.max() * 255:.1f}  >1/255 {(e > 1 / 255).mean() * 100:.2f}%  >2/255 {(e > 2 / 255).mean() * 100:.3f}%')
np.save(os.path.join(out, f'{scene}_{tag}_err.npy'), e)
