# Renders near-converged previews (high spp, no denoiser) of scenes and builds a labelled contact sheet.
# usage: python tools\preview_sheet.py out.png [--spp N] scene1 scene2 ...
import subprocess, sys, os, time
from PIL import Image, ImageDraw
args = sys.argv[1:]; out = args.pop(0); spp = "1024"
if args and args[0] == "--spp": spp = args[1]; args = args[2:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); exe = os.path.join(root, "bin", "PathTracer.exe")
tiles = []
for s in args:
    bmp = os.path.join(root, "prev_" + s + ".bmp"); t0 = time.time()
    r = subprocess.run([exe, "--scene", s, "--frames", "3", "--shot", bmp, "--mode", "-1", "--denoiser", "none", "--spp", spp],
                       cwd=os.path.dirname(exe), capture_output=True, text=True, errors="replace")
    info = [l.strip() for l in r.stdout.splitlines() if "Scene '" in l]
    print(f"{s}: {time.time() - t0:.1f}s | {info[-1][:150] if info else r.stdout[-300:]}", flush=True)
    if not os.path.exists(bmp): print("  FAILED", r.returncode); continue
    im = Image.open(bmp).convert("RGB"); im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 8 + 7 * len(s), 16], fill=(0, 0, 0)); d.text((4, 3), s, fill=(255, 255, 255))
    tiles.append(im); os.remove(bmp)
if not tiles: sys.exit(1)
tw, th = tiles[0].size; cols = 3 if len(tiles) > 4 else 2; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tw, rows * th))
for k, t in enumerate(tiles): sheet.paste(t, ((k % cols) * tw, (k // cols) * th))
sheet.save(out); print("wrote", out, sheet.size)
