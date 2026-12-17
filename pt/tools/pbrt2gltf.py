"""Convert a pbrt-v4 scene into glTF 2.0 (+ scene_info.json camera, env.hdr) for our path tracer.

usage: python pbrt2gltf.py <scene.pbrt> <out_dir> [--tex-max 2048] [--max-tris 40000000] [--license "text"]

Material mapping onto the renderer's metal/rough model (alpha = rough^2, one-sided emitters, no transmission):
  diffuse/diffusetransmission/subsurface -> diffuse; coateddiffuse -> dielectric spec over base; conductor/coatedconductor
  -> metal (F0 from eta/k or reflectance); dielectric/thindielectric/interface -> dropped; mix with an invisible side ->
  alpha mask; measured -> grey plastic. pbrt roughness r maps to alpha = sqrt(r) (remaproughness) -> glTF rough = r^0.25.
Lights: diffuse area lights -> emissive triangles (winding = pbrt emission side, twosided duplicated); infinite (equal-area
octahedral image or constant) and distant (painted sun disk) -> equirect env.hdr; point/spot -> small emissive sphere/disk.
The world is rotated so the camera's up axis is +Y and mirrored when needed so the image is not flipped (pbrt is
left-handed).
"""
import gzip, json, math, os, re, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tungsten2gltf as tg

Image.MAX_IMAGE_PIXELS = None
TOK = re.compile(r'"[^"]*"|\[|\]|#[^\n]*|[^\s\[\]"#]+')
NPOS = {"Shape": 1, "Material": 1, "MakeNamedMaterial": 1, "NamedMaterial": 1, "Texture": 3, "LightSource": 1,
        "AreaLightSource": 1, "Camera": 1, "ObjectBegin": 1, "ObjectInstance": 1, "CoordinateSystem": 1,
        "CoordSysTransform": 1, "MakeNamedMedium": 1, "MediumInterface": 2, "Film": 1, "Sampler": 1, "Integrator": 1,
        "Accelerator": 1, "PixelFilter": 1, "ColorSpace": 1, "Attribute": 1, "Include": 1, "Import": 1}
PTYPES = {"integer", "float", "point2", "vector2", "point3", "vector3", "normal", "normal3", "point", "vector", "bool",
          "string", "texture", "spectrum", "rgb", "blackbody"}
F0_EXTRA = {"CuZn": [0.94, 0.79, 0.47], "MgO": [0.07, 0.07, 0.07], "TiO2": [0.2, 0.2, 0.2]}
PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
         "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
         "double": "f8", "float64": "f8"}


def lum(c): return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def blackbody_rgb(T):
    lam = np.arange(360.0, 831.0, 1.0)
    def g(mu, s1, s2): s = np.where(lam < mu, s1, s2); return np.exp(-0.5 * ((lam - mu) / s) ** 2)
    xb = 1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2)
    yb = 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1)
    zb = 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)
    l = lam * 1e-9; B = 1.0 / (l ** 5 * (np.exp(1.4387769e-2 / (l * T)) - 1.0))
    XYZ = np.array([(B * xb).sum(), (B * yb).sum(), (B * zb).sum()])
    rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ XYZ
    rgb = np.maximum(rgb, 0); return (rgb / max(lum(rgb), 1e-30)).tolist()


def rotate(deg, axis):
    a = np.asarray(axis, float); a /= np.linalg.norm(a); s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    M = np.eye(4); M[:3, :3] = c * np.eye(3) + s * K + (1 - c) * np.outer(a, a); return M


def look_at(v):
    pos, look, up = np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9])
    d = look - pos; d /= np.linalg.norm(d); r = np.cross(up / np.linalg.norm(up), d)
    if np.linalg.norm(r) < 1e-12: return np.eye(4)
    r /= np.linalg.norm(r); u = np.cross(d, r)
    W = np.eye(4); W[:3, 0], W[:3, 1], W[:3, 2], W[:3, 3] = r, u, d, pos
    return np.linalg.inv(W)


def srgb_to_lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def read_exr(path):
    import OpenEXR
    f = OpenEXR.File(path); ch = f.channels()
    if "RGBA" in ch: return np.asarray(ch["RGBA"].pixels, np.float32)
    if "RGB" in ch: return np.asarray(ch["RGB"].pixels, np.float32)
    names = [n for n in ("R", "G", "B", "A") if n in ch]
    if not names: names = [sorted(ch)[0]]
    return np.stack([np.asarray(ch[n].pixels, np.float32) for n in names], -1)


def read_pfm(path):
    with open(path, "rb") as f:
        kind = f.readline().strip(); w, h = map(int, f.readline().split()); s = float(f.readline())
        a = np.frombuffer(f.read(), "<f4" if s < 0 else ">f4").astype(np.float32)
    c = 3 if kind == b"PF" else 1
    return a.reshape(h, w, c)[::-1].copy()


def write_hdr(path, img):
    img = np.maximum(np.nan_to_num(img.astype(np.float32)), 0); h, w = img.shape[:2]
    m = img.max(-1); f, e = np.frexp(m); sc = np.where(m > 1e-32, f * 256.0 / np.maximum(m, 1e-38), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(img * sc[..., None], 0, 255).astype(np.uint8); rgbe[..., 3] = np.where(m > 1e-32, e + 128, 0)
    bad = (rgbe[:, 0, 0] == 2) & (rgbe[:, 0, 1] == 2); rgbe[bad, 0, 0] = 3  # never look like an RLE scanline header
    with open(path, "wb") as fo:
        fo.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w)); fo.write(rgbe.tobytes())


def equal_area_sphere_to_square(d):
    x, y, z = np.abs(d[..., 0]), np.abs(d[..., 1]), np.abs(d[..., 2])
    r = np.sqrt(np.maximum(0, 1 - z)); a = np.maximum(x, y); b = np.minimum(x, y)
    b = np.where(a == 0, 0, b / np.where(a == 0, 1, a))
    phi = np.arctan(b) * 2 / np.pi; phi = np.where(x < y, 1 - phi, phi)
    v = phi * r; u = r - v
    neg = d[..., 2] < 0; u, v = np.where(neg, 1 - v, u), np.where(neg, 1 - u, v)
    u = np.copysign(u, d[..., 0]); v = np.copysign(v, d[..., 1])
    return 0.5 * (u + 1), 0.5 * (v + 1)


def read_ply(path):
    data = gzip.open(path).read() if path.endswith(".gz") else open(path, "rb").read()
    e = data.index(b"end_header"); body = data.index(b"\n", e) + 1
    fmt, elems = "ascii", []
    for line in data[:e].decode("latin1").splitlines():
        t = line.split()
        if not t: continue
        if t[0] == "format": fmt = t[1]
        elif t[0] == "element": elems.append([t[1], int(t[2]), []])
        elif t[0] == "property":
            elems[-1][2].append((t[4], "list", t[2], t[3]) if t[1] == "list" else (t[2], t[1]))
    out = {}
    if fmt == "ascii":
        toks = data[body:].split(); k = 0
        for name, cnt, props in elems:
            if all(p[1] != "list" for p in props):
                a = np.array(toks[k:k + cnt * len(props)], np.float64).reshape(cnt, len(props)); k += cnt * len(props)
                out[name] = {p[0]: a[:, i] for i, p in enumerate(props)}
            else:
                faces = []
                for _ in range(cnt):
                    rec = {}
                    for p in props:
                        if p[1] == "list": n = int(toks[k]); rec[p[0]] = [int(x) for x in toks[k + 1:k + 1 + n]]; k += 1 + n
                        else: k += 1
                    faces.append(rec.get("vertex_indices", rec.get("vertex_index", [])))
                out[name] = {"faces": faces}
        return out
    end = "<" if fmt == "binary_little_endian" else ">"; off = body
    for name, cnt, props in elems:
        lists = [p for p in props if p[1] == "list"]
        if not lists:
            dt = np.dtype([(p[0], end + PLY_T[p[1]]) for p in props])
            a = np.frombuffer(data, dt, cnt, off); off += dt.itemsize * cnt
            out[name] = {p[0]: a[p[0]].astype(np.float64) for p in props}; continue
        ct = np.dtype(end + PLY_T[props[0][2]]) if props[0][1] == "list" else None
        if ct is not None and len(lists) == 1 and cnt > 0:
            n0 = int(np.frombuffer(data, ct, 1, off)[0])
            fields = []
            for p in props:
                if p[1] == "list": fields += [(p[0] + "_n", end + PLY_T[p[2]]), (p[0], end + PLY_T[p[3]], (n0,))]
                else: fields.append((p[0], end + PLY_T[p[1]]))
            dt = np.dtype(fields)
            if off + dt.itemsize * cnt <= len(data):
                a = np.frombuffer(data, dt, cnt, off)
                if np.all(a[lists[0][0] + "_n"] == n0):
                    out[name] = {"faces_arr": a[lists[0][0]].astype(np.int64)}; off += dt.itemsize * cnt; continue
        faces = []  # mixed polygon sizes: slow path
        for _ in range(cnt):
            rec = None
            for p in props:
                if p[1] == "list":
                    c = np.dtype(end + PLY_T[p[2]]); it = np.dtype(end + PLY_T[p[3]])
                    n = int(np.frombuffer(data, c, 1, off)[0]); off += c.itemsize
                    v = np.frombuffer(data, it, n, off); off += it.itemsize * n
                    if rec is None: rec = v.tolist()
                else: off += np.dtype(PLY_T[p[1]]).itemsize
            faces.append(rec or [])
        out[name] = {"faces": faces}
    return out


def triangulate(faces):
    if isinstance(faces, np.ndarray):
        n = faces.shape[1]
        return np.concatenate([faces[:, [0, k, k + 1]] for k in range(1, n - 1)]) if n >= 3 else np.zeros((0, 3), np.int64)
    T = []
    for f in faces:
        for k in range(1, len(f) - 1): T.append((f[0], f[k], f[k + 1]))
    return np.array(T, np.int64).reshape(-1, 3)


def disk_mesh(radius, inner=0.0, height=0.0, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(a), np.sin(a)
    if inner > 0:
        P = np.concatenate([np.stack([radius * c, radius * s, 0 * a + height], 1), np.stack([inner * c, inner * s, 0 * a + height], 1)])
        T = [[i, (i + 1) % n, n + i] for i in range(n)] + [[(i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    else:
        P = np.concatenate([[[0, 0, height]], np.stack([radius * c, radius * s, 0 * a + height], 1)])
        T = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    P = P.astype(np.float64); T = np.array(T, np.int64)
    if tg.face_normals(P, T)[0][2] < 0: T = T[:, [0, 2, 1]]
    return P, np.tile([[0, 0, 1.0]], (len(P), 1)), (P[:, :2] / (2 * radius) + 0.5), T


def cylinder_mesh(radius, zmin, zmax, n=64):
    a = np.linspace(0, 2 * np.pi, n + 1); c, s = np.cos(a), np.sin(a)
    P = np.concatenate([np.stack([radius * c, radius * s, 0 * a + zmin], 1), np.stack([radius * c, radius * s, 0 * a + zmax], 1)])
    N = np.concatenate([np.stack([c, s, 0 * a], 1)] * 2)
    UV = np.concatenate([np.stack([a / (2 * np.pi), 0 * a], 1), np.stack([a / (2 * np.pi), 0 * a + 1], 1)])
    T = np.array([[i, i + 1, n + 1 + i] for i in range(n)] + [[i + 1, n + 2 + i, n + 1 + i] for i in range(n)], np.int64)
    if np.dot(tg.face_normals(P, T[:1])[0], N[0]) < 0: T = T[:, [0, 2, 1]]
    return P, N, UV, T


class PbrtConverter(tg.Converter):
    def __init__(self, src, out, tex_max, max_tris, license_text):
        self.src, self.out, self.tex_max, self.max_tris, self.license_text = src, out, tex_max, max_tris, license_text
        self.base = os.path.dirname(os.path.abspath(src))
        self.images, self.img_index, self.textures = [], {}, []
        self.materials, self.mat_index = [], {}
        self.groups = {}; self.warn = set(); self.tris = 0
        self.named_mats, self.tex_defs, self.objects, self.coord = {}, {}, {}, {}
        self.infinite, self.distant, self.points, self.instances = [], [], [], []
        self.W = np.eye(3); self.cam = None; self.film = (1280, 720); self.cur_obj = None
        os.makedirs(os.path.join(out, "textures"), exist_ok=True)

    # ---------- parsing ----------
    def statements(self, path):
        try: text = open(path, encoding="utf-8", errors="replace").read() if not path.endswith(".gz") else gzip.open(path, "rt").read()
        except FileNotFoundError: self.warn.add("missing include " + os.path.basename(path)); return
        toks = [t for t in TOK.findall(text) if t[0] != "#"]; del text
        i, n = 0, len(toks)
        while i < n:
            d = toks[i]; i += 1
            if d == "ActiveTransform": i += 1; continue
            j = i
            while j < n and not (toks[j][0].isalpha() and toks[j][0].isupper()): j += 1
            args = toks[i:j]; i = j
            if d in ("Include", "Import"): yield from self.statements(os.path.join(self.base, args[0][1:-1]))
            else: yield d, args

    @staticmethod
    def parse_args(d, args):
        pos, params, i = [], {}, 0
        while i < len(args) and len(pos) < NPOS.get(d, 0) and args[i][0] == '"':
            if d == "MediumInterface" and args[i][1:-1].split()[:1] and args[i][1:-1].split()[0] in PTYPES: break
            pos.append(args[i][1:-1]); i += 1
        while i < len(args):
            decl = args[i][1:-1].split(); i += 1
            if len(decl) != 2 or i >= len(args): continue
            if args[i] == "[":
                j = args.index("]", i); vals = args[i + 1:j]; i = j + 1
            else: vals = [args[i]]; i += 1
            if decl[0] in ("string", "texture") or (vals and vals[0][0] == '"'): v = [x.strip('"') for x in vals]
            elif decl[0] == "bool": v = [x.strip('"') == "true" for x in vals]
            else: v = np.array(vals, dtype=np.float64)
            params[decl[1]] = (decl[0], v)
        return pos, params

    # ---------- parameter helpers ----------
    @staticmethod
    def one(p, name, default):
        if name not in p: return default
        v = p[name][1]; return v[0] if len(v) else default

    def spec(self, p, name, default, cls="spectrum"):
        """-> ('const', rgb) | ('file', path, enc, scale3, invert, uvx) | ('named', str) | None (if default None)."""
        if name not in p: return None if default is None else ("const", list(map(float, tg.vec3(default))))
        typ, v = p[name]
        if typ == "texture": return self.tex(v[0], cls)
        if typ == "blackbody": return ("const", blackbody_rgb(float(v[0])))
        if isinstance(v, list) and v and isinstance(v[0], str): return ("named", v[0])
        v = [float(x) for x in v]
        if typ == "spectrum" and len(v) >= 4: return ("const", [float(np.mean(v[1::2]))] * 3)
        return ("const", tg.vec3(v[:3] if len(v) >= 3 else v[:1]))

    def tex(self, name, cls):
        d = self.tex_defs.get((cls, name)) or self.tex_defs.get(("float" if cls == "spectrum" else "spectrum", name))
        if d is None: self.warn.add("missing texture " + name); return ("const", [0.5] * 3)
        typ, p = d
        if typ == "imagemap":
            fn = self.one(p, "filename", ""); path = os.path.join(self.base, fn)
            enc = self.one(p, "encoding", "sRGB" if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tga", ".bmp")) else "linear")
            s = float(self.one(p, "scale", 1.0))
            uvx = (float(self.one(p, "uscale", 1)), float(self.one(p, "vscale", 1)), float(self.one(p, "udelta", 0)), float(self.one(p, "vdelta", 0)))
            if not os.path.exists(path): self.warn.add("missing image " + fn); return ("const", [0.5] * 3)
            return ("file", path, enc, [s] * 3, bool(self.one(p, "invert", False)), uvx)
        if typ == "constant": return self.spec(p, "value", 1.0, cls)
        if typ == "scale":
            a, b = self.spec(p, "tex", 1.0, cls), self.spec(p, "scale", 1.0, "float")
            return self.mul(a, b)
        if typ in ("mix", "directionmix"):
            a, b = self.spec(p, "tex1", 0.0, cls), self.spec(p, "tex2", 1.0, cls)
            amt = self.spec(p, "amount", 0.5, "float") if typ == "mix" else ("const", [0.5] * 3)
            if a[0] == "const" and b[0] == "const" and amt[0] == "const":
                t = amt[1][0]; return ("const", [x * (1 - t) + y * t for x, y in zip(a[1], b[1])])
            if a[0] == "file" and b[0] != "file": return a
            if b[0] == "file" and a[0] != "file": return b
            return b if amt[0] == "const" and amt[1][0] >= 0.5 else a
        if typ == "checkerboard":
            a, b = self.spec(p, "tex1", 1.0, cls), self.spec(p, "tex2", 0.0, cls)
            if a[0] == "const" and b[0] == "const": return ("const", [(x + y) / 2 for x, y in zip(a[1], b[1])])
            return a if a[0] == "file" else b
        self.warn.add("texture type " + typ); return ("const", [0.5] * 3)

    @staticmethod
    def mul(a, b):
        if a[0] == "const" and b[0] == "const": return ("const", [x * y for x, y in zip(a[1], b[1])])
        if a[0] == "file" and b[0] == "const": return a[:3] + ([x * y for x, y in zip(a[3], b[1])],) + a[4:]
        if b[0] == "file" and a[0] == "const": return b[:3] + ([x * y for x, y in zip(b[3], a[1])],) + b[4:]
        return a if a[0] == "file" else b

    def img_linear(self, s):
        """file spec -> float32 HxWxC linear image (scale/invert applied), downsized to tex_max."""
        path, enc = s[1], s[2]; ext = path.lower().rsplit(".", 1)[-1]
        if ext == "exr": a = read_exr(path)
        elif ext == "pfm": a = read_pfm(path)
        else:
            im = Image.open(path)
            if im.mode in ("I;16", "I;16B", "I"): a = np.asarray(im, np.float32) / 65535.0
            else:
                im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P", "PA") and ("transparency" in im.info or "A" in im.mode) else "RGB")
                a = np.asarray(im, np.float32) / 255.0
            if a.ndim == 2: a = a[..., None]
            c = a[..., :3]
            if enc.lower() == "srgb": c = srgb_to_lin(c)
            elif enc.startswith("gamma"): c = c ** float(enc.split()[1])
            a = np.concatenate([c, a[..., 3:]], -1)
        if a.ndim == 2: a = a[..., None]
        if a.shape[-1] == 2: a = a[..., :1]
        h, w = a.shape[:2]
        if max(h, w) > self.tex_max:
            k = self.tex_max / max(h, w); nw, nh = max(1, int(w * k)), max(1, int(h * k))
            a = np.stack([np.asarray(Image.fromarray(a[..., i]).resize((nw, nh), Image.BILINEAR)) for i in range(a.shape[-1])], -1)
        a = a.astype(np.float32); sc = np.array(s[3], np.float32)
        a[..., :3] = a[..., :3] * (sc[:a[..., :3].shape[-1]] if a.shape[-1] >= 3 else sc[0])
        if s[4]: a[..., :3] = 1 - a[..., :3]
        return np.maximum(a, 0)

    # ---------- materials ----------
    def flatten(self, mref):
        """-> dict(kind diffuse|plastic|metal|invisible, base spec, rough float|('tex', spec, remap), nmap, alpha spec)"""
        if mref is None: return {"kind": "diffuse", "base": ("const", [0.5] * 3), "rough": 1.0, "nmap": None, "alpha": None}
        if mref[0] == "named":
            if mref[1] not in self.named_mats: self.warn.add("missing material " + mref[1]); return self.flatten(None)
            typ, p = self.named_mats[mref[1]]
        else: typ, p = mref[1], mref[2]
        r = {"kind": "diffuse", "base": ("const", [0.5] * 3), "rough": 1.0, "nmap": None, "alpha": None}
        nm = self.one(p, "normalmap", None)
        if nm: r["nmap"] = os.path.join(self.base, nm)
        if self.one(p, "displacement", None) is not None: self.warn.add("displacement ignored")
        remap = bool(self.one(p, "remaproughness", True))
        def rough(key="roughness", default=0.0):
            if key not in p and "uroughness" in p: key = "uroughness"
            s = self.spec(p, key, default, "float")
            if s[0] == "file": return ("tex", s, remap)
            v = max(float(s[1][0]), 0.0); return v ** 0.25 if remap else math.sqrt(v)
        if typ in ("diffuse", "diffusetransmission"):
            r["base"] = self.spec(p, "reflectance", 0.5 if typ == "diffuse" else 0.25)
        elif typ == "subsurface":
            r["base"] = self.spec(p, "reflectance", 0.8)
        elif typ == "coateddiffuse":
            r["base"] = self.spec(p, "reflectance", 0.5)
            r["coat"] = 1.0; r["coat_rough"] = rough()
            if isinstance(r["coat_rough"], tuple): r["coat_rough"] = 0.1; self.warn.add("textured coat roughness")
        elif typ in ("conductor", "coatedconductor"):
            r["kind"] = "metal"; pre = "conductor." if typ == "coatedconductor" else ""
            if "reflectance" in p: r["base"] = self.spec(p, "reflectance", 1.0)
            else:
                eta, k = self.spec(p, pre + "eta", None), self.spec(p, pre + "k", None)
                f0 = None
                for s in (eta, k):
                    if s and s[0] == "named":
                        m = re.match(r"metal-(\w+?)-(eta|k)", s[1])
                        if m and m.group(1) in tg.METALS: f0 = tg.f0_of(*tg.METALS[m.group(1)])
                        elif m and m.group(1) in F0_EXTRA: f0 = F0_EXTRA[m.group(1)]
                        else: self.warn.add("spectrum " + s[1])
                if f0 is None and eta and k and eta[0] == "const" and k[0] == "const": f0 = tg.f0_of(eta[1], k[1])
                if f0 is None: f0 = tg.f0_of(*tg.METALS["Cu"])
                r["base"] = ("const", f0)
            r["rough"] = rough(pre + "roughness" if typ == "coatedconductor" else "roughness")
            if typ == "coatedconductor":
                ci = rough("interface.roughness")
                r["coat"] = 1.0; r["coat_rough"] = 0.1 if isinstance(ci, tuple) else ci
        elif typ in ("dielectric", "thindielectric"):
            es = self.spec(p, "eta", 1.5, "float")
            eta = float(es[1][0]) if es[0] == "const" else 1.5
            if abs(eta - 1.0) < 1e-3: r["kind"] = "invisible"  # index-matched boundary (medium container)
            else:
                ro = rough() if typ == "dielectric" else 0.0
                if isinstance(ro, tuple): ro = 0.3; self.warn.add("textured dielectric roughness")
                r.update(kind="glass", base=("const", [1.0] * 3), rough=ro, ior=eta, thin=typ == "thindielectric")
        elif typ == "interface":
            r["kind"] = "invisible"
        elif typ == "mix":
            names = p.get("materials", (None, []))[1]
            subs = [self.flatten(("named", n)) for n in names[:2]] or [self.flatten(None)]
            amt = self.spec(p, "amount", 0.5, "float")
            if len(subs) == 2 and amt[0] == "file" and (subs[0]["kind"] == "invisible") != (subs[1]["kind"] == "invisible"):
                vis = subs[1] if subs[0]["kind"] == "invisible" else subs[0]; r = dict(vis)
                r["alpha"] = amt if subs[0]["kind"] == "invisible" else amt[:4] + (not amt[4],) + amt[5:]
                return r
            t = amt[1][0] if amt[0] == "const" else 0.0
            return subs[1] if len(subs) == 2 and t >= 0.5 else subs[0]
        elif typ == "measured":
            r["kind"] = "plastic"; r["base"] = ("const", [0.6] * 3); r["rough"] = 0.4
            self.warn.add("measured material approximated")
        elif typ in ("hair", ""):
            r["base"] = ("const", [0.3, 0.2, 0.1])
        else:
            self.warn.add("material " + typ)
        if r["base"][0] == "named": r["base"] = ("const", [0.5] * 3)
        return r

    def material(self, mref, emission, alpha):
        key = json.dumps([mref, emission, alpha], default=str, sort_keys=True)
        if key in self.mat_index: return self.mat_index[key]
        f = self.flatten(mref)
        if alpha is not None: f["alpha"] = alpha
        if f["kind"] == "invisible" and emission is None: self.mat_index[key] = -1; return -1
        a = f["alpha"]; cov = None
        if a is not None and a[0] == "const":
            if a[1][0] < 0.02 and emission is None: self.mat_index[key] = -1; return -1
            if a[1][0] < 0.98: cov = float(a[1][0])
            a = None
        m = {"name": mref[1] if mref and mref[0] == "named" else "inline", "pbrMetallicRoughness": {}, "doubleSided": True}
        pbr = m["pbrMetallicRoughness"]; bs = f["base"]
        factor = [1.0] * 3
        if bs[0] == "const": factor = bs[1]
        if bs[0] == "file" or a is not None:
            def make(bs=bs, a=a):
                rgb = self.img_linear(bs) if bs[0] == "file" else None
                al = None
                if a is not None:
                    am = self.img_linear(a); al = am[..., 3] if am.shape[-1] == 4 else am[..., :3].mean(-1)
                    if a[4] and am.shape[-1] == 4: al = 1 - al
                if rgb is None: rgb = np.ones(al.shape + (3,), np.float32)
                if rgb.shape[-1] == 1: rgb = np.repeat(rgb, 3, -1)
                if al is None and rgb.shape[-1] == 4 and rgb[..., 3].min() < 0.5 and f["kind"] != "metal": al = rgb[..., 3]
                c = (lin_to_srgb(rgb[..., :3]) * 255 + 0.5).astype(np.uint8); im = Image.fromarray(c, "RGB")
                if al is not None:
                    am = Image.fromarray((np.clip(al, 0, 1) * 255).astype(np.uint8), "L")
                    if am.size != im.size: am = am.resize(im.size, Image.BILINEAR)
                    im = im.convert("RGBA"); im.putalpha(am)
                return im
            kt = ("base", json.dumps(bs, default=str), json.dumps(a, default=str))
            pbr["baseColorTexture"] = {"index": self.add_image(kt, make)}
            if a is not None: m["alphaMode"] = "MASK"; m["alphaCutoff"] = 0.5
        pbr["baseColorFactor"] = [float(min(max(c, 0.0), 1.0)) for c in factor] + [1.0]
        if cov is not None: m["alphaMode"] = "BLEND"; pbr["baseColorFactor"][3] = cov
        pbr["metallicFactor"] = 1.0 if f["kind"] == "metal" else 0.0
        ro = f["rough"]
        if isinstance(ro, tuple):
            def mk(s=ro[1], remap=ro[2]):
                g = self.img_linear(s)[..., :3].mean(-1); g = g ** 0.25 if remap else np.sqrt(g)
                g = (np.clip(g, 0, 1) * 255).astype(np.uint8); z = np.zeros_like(g)
                return Image.fromarray(np.stack([z, g, z], -1), "RGB")
            pbr["metallicRoughnessTexture"] = {"index": self.add_image(("mr", json.dumps(ro, default=str)), mk)}
            pbr["roughnessFactor"] = 1.0
        else: pbr["roughnessFactor"] = float(min(max(ro, 0.0), 1.0))
        if f["kind"] == "plastic": pbr["roughnessFactor"] = max(pbr["roughnessFactor"], 0.03)
        ext = m.setdefault("extensions", {})
        if f["kind"] == "glass":
            ext["KHR_materials_transmission"] = {"transmissionFactor": 1.0}
            if abs(f["ior"] - 1.5) > 1e-4: ext["KHR_materials_ior"] = {"ior": f["ior"]}
            if not f["thin"]: ext["KHR_materials_volume"] = {"thicknessFactor": 1.0}
        if f.get("coat"):
            ext["KHR_materials_clearcoat"] = {"clearcoatFactor": float(f["coat"]), "clearcoatRoughnessFactor": float(min(max(f["coat_rough"], 0.0), 1.0))}
        if not ext: m.pop("extensions")
        if f["nmap"]:
            if os.path.exists(f["nmap"]):
                m["normalTexture"] = {"index": self.add_image(("nrm", f["nmap"]), lambda p=f["nmap"]: self.load_img(p, "RGB"))}
            else: self.warn.add("missing normal map")
        if emission is not None:
            mx = max(max(emission), 1e-9); m["emissiveFactor"] = [c / mx for c in emission]
            if mx != 1.0: m.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": mx}
            if f["kind"] == "invisible": pbr["baseColorFactor"] = [0, 0, 0, 1]; pbr.pop("baseColorTexture", None)
        self.materials.append(m); self.mat_index[key] = len(self.materials) - 1
        return self.mat_index[key]

    def uvx_of(self, mref):
        f = self.flatten(mref)
        for s in (f["base"], f["alpha"], f["rough"][1] if isinstance(f["rough"], tuple) else None):
            if s and s[0] == "file": return s[5]
        return (1.0, 1.0, 0.0, 0.0)

    # ---------- geometry ----------
    def shape_geom(self, typ, p):
        """-> P, N|None, UV|None, T (object space)"""
        if typ == "plymesh":
            fn = os.path.join(self.base, self.one(p, "filename", ""))
            if not os.path.exists(fn): self.warn.add("missing ply " + self.one(p, "filename", "")); return None
            if "displacement" in p: self.warn.add("displacement ignored")
            ply = read_ply(fn); v = ply.get("vertex", {}); f = ply.get("face", {})
            P = np.stack([v["x"], v["y"], v["z"]], 1)
            N = np.stack([v["nx"], v["ny"], v["nz"]], 1) if "nx" in v else None
            UV = None
            for a, b in (("u", "v"), ("s", "t"), ("texture_u", "texture_v"), ("texture_s", "texture_t")):
                if a in v: UV = np.stack([v[a], v[b]], 1); break
            T = triangulate(f["faces_arr"] if "faces_arr" in f else f.get("faces", []))
            return P, N, UV, T
        if typ in ("trianglemesh", "bilinearmesh", "loopsubdiv"):
            P = np.asarray(p["P"][1], float).reshape(-1, 3)
            idx = np.asarray(p["indices"][1], np.int64) if "indices" in p else np.arange(len(P))
            N = np.asarray(p["N"][1], float).reshape(-1, 3) if "N" in p and typ != "loopsubdiv" else None
            UV = np.asarray(p["uv"][1], float).reshape(-1, 2) if "uv" in p else None
            if typ == "bilinearmesh": q = idx.reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 3]], q[:, [0, 3, 2]]])
            else: T = idx.reshape(-1, 3)
            if typ == "loopsubdiv": N = tg.smooth_normals(P, T)
            return P, N, UV, T
        if typ == "sphere":
            P, N, UV, T = tg.sphere_geom(); P = P[:, [0, 2, 1]].astype(float) * float(self.one(p, "radius", 1.0))
            return P, N[:, [0, 2, 1]].astype(float), UV, T[:, [0, 2, 1]].astype(np.int64)
        if typ == "disk":
            return disk_mesh(float(self.one(p, "radius", 1)), float(self.one(p, "innerradius", 0)), float(self.one(p, "height", 0)))
        if typ == "cylinder":
            return cylinder_mesh(float(self.one(p, "radius", 1)), float(self.one(p, "zmin", -1)), float(self.one(p, "zmax", 1)))
        if typ == "curves": self.warn.add("curves skipped"); return None
        self.warn.add("shape " + typ); return None

    def emit(self, st, P, T, N):
        """Area light -> (emission rgb, T oriented so the winding normal is pbrt's emitting side, twosided)."""
        typ, p = st["area"]
        L = self.spec(p, "L", 1.0)
        if L[0] != "const": self.warn.add("textured/named emission approximated"); L = ("const", [1.0] * 3)
        L = [c * float(self.one(p, "scale", 1.0)) for c in L[1]]
        two = bool(self.one(p, "twosided", False))
        fn = tg.face_normals(P, T)
        if N is not None: flip = (fn * N[T].mean(1)).sum(1) < 0
        else: flip = np.full(len(T), st["rev"] ^ (np.linalg.det(st["ctm"][:3, :3]) < 0))
        T = T.copy(); T[flip] = T[flip][:, [0, 2, 1]]
        if "power" in p:
            area = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum()
            k = float(self.one(p, "power", 0)) / (math.pi * (2 if two else 1) * max(area, 1e-12) * max(lum(L), 1e-12))
            L = [c * k for c in L]
        return [float(c) for c in L], T, two

    def place(self, geom, M, st, mref, alpha):
        P, N, UV, T = geom
        if len(T) == 0: return
        P = P @ M[:3, :3].T + M[:3, 3]
        if N is not None: N = N @ np.linalg.inv(M[:3, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        emission, two = None, False
        if st is not None and st["area"] is not None: emission, T, two = self.emit(st, P, T, N)
        mi = self.material(mref, emission, alpha)
        if mi < 0: return
        if UV is None: UV = np.zeros((len(P), 2))
        else:
            su, sv, du, dv = self.uvx_of(mref); UV = np.stack([UV[:, 0] * su + du, 1.0 - (UV[:, 1] * sv + dv)], 1)
        if N is None:  # pbrt shades triangles without normals flat
            fn = tg.face_normals(P, T); idx = T.reshape(-1)
            P, UV, N, T = P[idx], UV[idx], np.repeat(fn, 3, 0), np.arange(len(idx)).reshape(-1, 3)
        if two: T = np.concatenate([T, T[:, [0, 2, 1]]])
        P = P @ self.W.T; N = N @ self.W.T
        if np.linalg.det(self.W) < 0: T = T[:, [0, 2, 1]]
        self.tris += len(T); self.add(mi, P, N, UV, T)

    # ---------- lights ----------
    def light(self, typ, p, ctm):
        sc = float(self.one(p, "scale", 1.0))
        if typ == "infinite":
            fn = self.one(p, "filename", None)
            if fn: self.infinite.append(("img", os.path.join(self.base, fn), sc, ctm, p))
            else:
                L = self.spec(p, "L", 1.0); self.infinite.append(("const", L[1] if L[0] == "const" else [1.0] * 3, sc, ctm, p))
        elif typ == "distant":
            fr, to = np.array(self.one_vec(p, "from", [0, 0, 0])), np.array(self.one_vec(p, "to", [0, 0, 1]))
            d = ctm[:3, :3] @ (fr - to); d /= np.linalg.norm(d)
            L = self.spec(p, "L", 1.0); L = L[1] if L[0] == "const" else [1.0] * 3
            if "illuminance" in p: sc *= float(self.one(p, "illuminance", 1)) / max(lum(L), 1e-12)
            self.distant.append((d, [c * sc for c in L]))
        elif typ in ("point", "spot", "goniometric", "projection"):
            fr = np.array(self.one_vec(p, "from", [0, 0, 0])); pos = (ctm @ np.append(fr, 1))[:3]
            I = self.spec(p, "I", 1.0); I = I[1] if I[0] == "const" else [1.0] * 3
            if "power" in p:
                k = float(self.one(p, "power", 0)) / (4 * math.pi * max(lum(I), 1e-12)); sc = k
            dirn = None
            if typ == "spot":
                to = np.array(self.one_vec(p, "to", [0, 0, 1])); dirn = ctm[:3, :3] @ (to - fr); dirn /= np.linalg.norm(dirn)
            self.points.append((pos, [c * sc for c in I], dirn))
            if typ in ("goniometric", "projection"): self.warn.add(typ + " light as point")
        else: self.warn.add("light " + typ)

    def one_vec(self, p, name, default):
        return [float(x) for x in p[name][1][:3]] if name in p else default

    def finish_lights(self, bmin, bmax):
        r = 0.004 * float(np.linalg.norm(bmax - bmin)) if np.all(np.isfinite(bmin)) else 0.05
        for pos, I, dirn in self.points:
            L = [c / (math.pi * r * r) for c in I]
            if dirn is None:
                P, N, UV, T = tg.sphere_geom(16, 8); P = P.astype(float) * r
            else:
                P, N, UV, T = disk_mesh(r, n=24); z = dirn; x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z); x /= np.linalg.norm(x)
                R = np.stack([x, np.cross(z, x), z], 1); P = P @ R.T; N = N @ R.T
            mi = self.material(None, [float(c) for c in L], None)
            P = (P + pos) @ self.W.T; N = N @ self.W.T; T = T.astype(np.int64)
            if np.linalg.det(self.W) < 0: T = T[:, [0, 2, 1]]
            self.add(mi, P, N, UV, T)

    def build_env(self):
        if not self.infinite and not self.distant: return None
        imgs = {}
        for e in self.infinite:
            if e[0] != "img": continue
            if not os.path.exists(e[1]): self.warn.add("missing env " + os.path.basename(e[1])); continue
            try: img = read_exr(e[1]) if e[1].lower().endswith(".exr") else read_pfm(e[1])
            except Exception as ex: self.warn.add("env load failed: %s" % ex); continue
            imgs[e[1]] = img[..., :3] if img.shape[-1] >= 3 else np.repeat(img[..., :1], 3, -1)
        N = max([1024] + [i.shape[0] for i in imgs.values()])
        W = min(4096, 2 * N); H = W // 2
        v, u = (np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W
        th, ph = np.meshgrid(v * np.pi, u * 2 * np.pi, indexing="ij")
        d = np.stack([np.sin(th) * np.sin(ph), np.cos(th), -np.sin(th) * np.cos(ph)], -1)  # renderer env direction
        dw = d @ self.W  # inverse of the (orthogonal) world fix-up -> pbrt world direction
        env = np.zeros((H, W, 3), np.float32)
        for e in self.infinite:
            if e[0] == "const": env += np.array(e[1], np.float32) * e[2]; continue
            if e[1] not in imgs: continue
            img = imgs[e[1]]
            if img.shape[0] != img.shape[1]: self.warn.add("non-square env image"); continue
            dl = dw @ np.linalg.inv(e[3][:3, :3]).T; dl /= np.linalg.norm(dl, axis=-1, keepdims=True)
            su, sv = equal_area_sphere_to_square(dl); n = img.shape[0]
            env += img[np.clip((sv * n).astype(int), 0, n - 1), np.clip((su * n).astype(int), 0, n - 1)] * e[2]
        if self.distant:
            sa = (np.pi / H) * (2 * np.pi / W) * np.sin(th)  # pixel solid angles
            rad = max(math.radians(0.27), 2.0 * math.pi / W * 1.5)
            for dirw, E in self.distant:
                dr = self.W @ dirw; m = (d @ dr) > math.cos(rad)
                if not m.any(): continue
                env[m] += np.array(E, np.float32) / sa[m].sum()
        return env

    # ---------- driver ----------
    def run(self):
        # pbrt-v4 resolves named materials/textures after parsing, so they may be used before their definition
        for d, args in self.statements(self.src):
            if d == "MakeNamedMaterial":
                pos, p = self.parse_args(d, args); self.named_mats[pos[0]] = (self.one(p, "type", "diffuse"), p)
            elif d == "Texture":
                pos, p = self.parse_args(d, args); self.tex_defs[("float" if pos[1] == "float" else "spectrum", pos[0])] = (pos[2], p)
        I = np.eye(4)
        st = {"ctm": I.copy(), "rev": False, "mat": None, "area": None}
        stack, world = [], False
        for d, args in self.statements(self.src):
            if d in ("Translate", "Scale", "Rotate", "LookAt", "Transform", "ConcatTransform"):
                v = [float(x) for x in args if x not in "[]"]
                if d == "Translate": M = np.eye(4); M[:3, 3] = v[:3]
                elif d == "Scale": M = np.diag(v[:3] + [1.0])
                elif d == "Rotate": M = rotate(v[0], v[1:4])
                elif d == "LookAt": M = look_at(v)
                else: M = np.array(v[:16]).reshape(4, 4).T
                st["ctm"] = M if d == "Transform" else st["ctm"] @ M
                continue
            if d == "Identity": st["ctm"] = I.copy(); continue
            if d in ("AttributeBegin", "TransformBegin"): stack.append((d, dict(st))); continue
            if d in ("AttributeEnd", "TransformEnd"):
                if stack:
                    kind, s = stack.pop()
                    if kind == "TransformBegin": st["ctm"] = s["ctm"]
                    else: st = s
                continue
            if d == "ReverseOrientation": st["rev"] = not st["rev"]; continue
            if d == "WorldBegin": st["ctm"] = I.copy(); world = True; self.coord["world"] = I.copy(); continue
            if d == "ObjectEnd":
                self.cur_obj = None
                if stack: st = stack.pop()[1]
                continue
            pos, p = self.parse_args(d, args)
            if d == "CoordinateSystem": self.coord[pos[0]] = st["ctm"].copy()
            elif d == "CoordSysTransform":
                if pos[0] in self.coord: st["ctm"] = self.coord[pos[0]].copy()
            elif d == "Camera":
                wfc = np.linalg.inv(st["ctm"]); self.coord["camera"] = wfc
                fov = float(self.one(p, "fov", 90)); self.cam = (wfc, fov)
                self.setup_world()
            elif d == "Film":
                self.film = (int(self.one(p, "xresolution", 1280)), int(self.one(p, "yresolution", 720)))
            elif d == "MakeNamedMaterial": self.named_mats[pos[0]] = (self.one(p, "type", "diffuse"), p)
            elif d == "Material": st["mat"] = ("anon", pos[0], p)
            elif d == "NamedMaterial": st["mat"] = ("named", pos[0])
            elif d == "Texture":
                cls = "float" if pos[1] == "float" else "spectrum"; self.tex_defs[(cls, pos[0])] = (pos[2], p)
            elif d == "AreaLightSource": st["area"] = (pos[0], p)
            elif d == "LightSource": self.light(pos[0], p, st["ctm"])
            elif d == "ObjectBegin":
                stack.append(("AttributeBegin", dict(st))); self.cur_obj = pos[0]; self.objects[pos[0]] = []
            elif d == "ObjectInstance": self.instances.append((pos[0], st["ctm"].copy()))
            elif d == "Shape":
                alpha = self.spec(p, "alpha", None, "float")
                if pos[0] == "curves": self.warn.add("curves skipped"); continue
                geom = self.shape_geom(pos[0], p)
                if geom is None: continue
                if self.cur_obj is not None:
                    if st["area"] is not None: self.warn.add("area light in instance ignored")
                    self.objects[self.cur_obj].append((geom, st["ctm"].copy(), st["mat"], alpha))
                else: self.place(geom, st["ctm"], st, st["mat"], alpha)
        if self.cur_obj is not None and stack: stack.pop()
        # instances nearest the camera first, so a triangle budget drops only distant copies
        cpos = self.cam[0][:3, 3] if self.cam is not None else np.zeros(3)
        dropped = 0
        for name, M in sorted(self.instances, key=lambda x: np.linalg.norm(x[1][:3, 3] - cpos)):
            parts = self.objects.get(name, [])
            if self.tris + sum(len(g[0][3]) for g in parts) > self.max_tris: dropped += 1; continue
            for geom, Mdef, mref, alpha in parts: self.place(geom, M @ Mdef, None, mref, alpha)
        if dropped: self.warn.add("triangle budget: %d of %d distant instances dropped" % (dropped, len(self.instances)))
        Ps = [g[0] for parts in self.groups.values() for g in parts]
        bmin = np.min([P.min(0) for P in Ps], 0) if Ps else np.full(3, np.inf)
        bmax = np.max([P.max(0) for P in Ps], 0) if Ps else np.full(3, np.inf)
        if self.points: self.finish_lights(bmin, bmax)
        tris = self.write()
        info = {"source": "pbrt-v4-scenes (github.com/mmp/pbrt-v4-scenes): " + os.path.relpath(self.src, os.path.dirname(self.base))}
        if self.cam is not None:
            wfc, fov = self.cam; w, h = self.film
            pos = self.W @ wfc[:3, 3]; fwd = self.W @ wfc[:3, 2]; fwd /= np.linalg.norm(fwd)
            fovh = math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) * w / h)) if w >= h else fov
            info["camera"] = {"position": pos.tolist(), "look_at": (pos + fwd).tolist(), "fov": fovh, "resolution": [w, h]}
        env = self.build_env()
        if env is None: env = np.full((32, 64, 3), 1e-4, np.float32)  # lit only by emitters: near-black sky, no fallback HDRI
        if env is not None: write_hdr(os.path.join(self.out, "env.hdr"), env); info["env_file"] = "env.hdr"
        json.dump(info, default=float, fp=open(os.path.join(self.out, "scene_info.json"), "w"), indent=1)
        if self.license_text: open(os.path.join(self.out, "LICENSE.txt"), "w", encoding="utf-8").write(self.license_text + "\n")
        print("%s: %d tris, %d materials, %d textures, %d env lights, %d sun, %d point%s" % (
            os.path.basename(os.path.normpath(self.out)), tris, len(self.materials), len(self.textures), len(self.infinite),
            len(self.distant), len(self.points), ("\n  warnings: " + "; ".join(sorted(self.warn))) if self.warn else ""))

    def setup_world(self):
        """Rotate the camera's up axis to +Y; mirror X if the pbrt (left-handed) image would come out flipped."""
        wfc = self.cam[0]; r, u, f = wfc[:3, 0], wfc[:3, 1], wfc[:3, 2]
        k = int(np.argmax(np.abs(u))); a = np.zeros(3); a[k] = np.sign(u[k]); y = np.array([0, 1.0, 0])
        if np.allclose(a, y): R = np.eye(3)
        elif np.allclose(a, -y): R = np.diag([1.0, -1, -1])
        else:
            ax = np.cross(a, y); R = rotate(90, ax)[:3, :3]
        R = np.round(R)
        if np.dot(np.cross(R @ f, R @ u), R @ r) < 0: R = np.diag([-1.0, 1, 1]) @ R
        self.W = R

    def write(self):
        if not self.groups: raise SystemExit("no geometry")
        return super().write()


if __name__ == "__main__":
    a = sys.argv[1:]; tm, mt, lic = 2048, 20_000_000, ""
    if "--tex-max" in a: i = a.index("--tex-max"); tm = int(a[i + 1]); del a[i:i + 2]
    if "--max-tris" in a: i = a.index("--max-tris"); mt = int(float(a[i + 1])); del a[i:i + 2]
    if "--license" in a: i = a.index("--license"); lic = a[i + 1]; del a[i:i + 2]
    PbrtConverter(a[0], a[1], tm, mt, lic).run()
