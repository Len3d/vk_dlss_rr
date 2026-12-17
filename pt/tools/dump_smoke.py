# Quick dump smoke test: a few short low-spp sequences per scene, contact sheet of the first/last reference frames.
# usage: python tools/dump_smoke.py out.png outdir scene1 scene2 ... [--seqs N] [--spp N]
import subprocess, sys, os, numpy as np
from PIL import Image, ImageDraw
a = sys.argv[1:]
def opt(k, d):
    if k in a: i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
    return d
seqs, spp, frames = int(opt('--seqs', 3)), int(opt('--spp', 64)), int(opt('--frames', 32))
out, odir, scenes = a[0], os.path.abspath(a[1]), a[2:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); exe = os.path.join(root, 'bin', 'PathTracer.exe')
tiles = []
for s in scenes:
    d = os.path.join(odir, s)
    os.makedirs(d, exist_ok=True)
    cmd = [exe, '--scene', s, '--dump', d, '--dump-seed', '77', '--dump-seqs', str(seqs), '--dump-frames', str(frames), '--dump-spp', str(spp),
           '--w', '384', '--h', '216', '--ref-clamp', '16', '--dump-scales', '1.5']
    r = subprocess.run(cmd, cwd=os.path.dirname(exe), capture_output=True, text=True, errors='replace')
    print(s, 'rc', r.returncode, flush=True)
    for k in range(seqs):
        f = os.path.join(d, f's{k}_ref.bin')
        meta = open(os.path.join(d, f's{k}_meta.txt')).read().strip().replace('\n', ' ') if os.path.exists(os.path.join(d, f's{k}_meta.txt')) else ''
        print('  ', meta[:150])
        if not os.path.exists(f): continue
        h = np.fromfile(f, np.uint32, 6); fr, w, hh = int(h[1]), int(h[2]), int(h[3])
        img = np.fromfile(f, np.float32, offset=24).reshape(fr, hh, w, 3)
        for t in (0, fr - 1):
            x = img[t]; x = np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)
            im = Image.fromarray((x * 255).astype(np.uint8)); ImageDraw.Draw(im).text((4, 4), f'{s} s{k} f{t}', fill=(255, 255, 0))
            tiles.append(im)
cols = 6; W, H = tiles[0].size; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (cols * W, rows * H))
for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * W, (i // cols) * H))
sheet.save(out); print('wrote', out, sheet.size)
