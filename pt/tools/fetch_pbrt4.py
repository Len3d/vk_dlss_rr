"""Parallel raw download of selected pbrt-v4-scenes folders (git clone stalls on this network)."""
import os, sys, urllib.request, urllib.parse, concurrent.futures as cf

ROOT = os.path.join(os.path.dirname(__file__), "..", "assets", "zips")
BASE = "https://raw.githubusercontent.com/mmp/pbrt-v4-scenes/master/"

def get(path, size):
    dst = os.path.join(ROOT, "pbrt4", path)
    if os.path.exists(dst) and os.path.getsize(dst) == size: return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(path), timeout=120) as r, open(dst + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b)
            os.replace(dst + ".part", dst)
            return size
        except Exception as e:
            err = e
    print("FAILED", path, err, flush=True); return 0

def main():
    dirs = sys.argv[1:]
    files = []
    for line in open(os.path.join(ROOT, "pbrt4_tree.tsv"), encoding="utf-16"):
        p, s = line.rstrip("\n").split("\t")
        if p.split("/")[0] in dirs or p in dirs or p == "README.md": files.append((p, int(s)))
    total = sum(s for _, s in files); done = 0
    with cf.ThreadPoolExecutor(16) as ex:
        for i, n in enumerate(ex.map(lambda a: get(*a), files)):
            done += n
            if i % 100 == 0: print(f"{i}/{len(files)} files, {done/2**20:.0f}/{total/2**20:.0f} MB", flush=True)
    print("DONE", len(files), flush=True)

if __name__ == "__main__":
    main()
