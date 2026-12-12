"""Convert a Tungsten scene (scene.json + .wo3/.obj meshes) into a glTF 2.0 scene our path tracer can load.

usage: python tungsten2gltf.py <tungsten_scene_dir> <out_dir> [--tex-max 2048]

Mapping onto the renderer's metal/rough material model (alpha = rough^2, one-sided emitters, no transmission):
  lambert/oren_nayar -> diffuse; plastic/rough_plastic/coats -> dielectric spec over base; conductor/mirror -> metal with
  F0 from the complex IOR; dielectric/thinsheet/null -> dropped (renderer has no refraction, windows become openings);
  transparency -> alpha mask merged into the base texture; bump -> tangent-space normal map; emission -> emissive_strength.
The camera and any environment map are written to scene_info.json next to the .gltf (env map copied as env.hdr).
"""
import json, math, os, shutil, struct, sys
import numpy as np
from PIL import Image

METALS = {  # name: (eta, k) from Tungsten's ComplexIorData
    "Ag": ((0.155, 0.117, 0.138), (4.828, 3.122, 2.147)), "Al": ((1.657, 0.880, 0.521), (9.224, 6.270, 4.837)),
    "Au": ((0.143, 0.375, 1.442), (3.983, 2.386, 1.603)), "Cr": ((4.370, 2.917, 1.655), (5.206, 4.231, 3.755)),
    "Cu": ((0.200, 0.924, 1.102), (3.913, 2.453, 2.142)), "Ni": ((2.367, 1.663, 1.467), (4.499, 3.050, 2.345)),
    "W": ((4.371, 3.300, 2.998), (3.501, 2.605, 2.273)), "Rh": ((2.586, 1.860, 1.554), (6.782, 4.703, 3.976)),
    "Mo": ((4.484, 3.525, 2.776), (4.111, 3.421, 3.151)), "Ir": ((3.086, 2.082, 1.618), (5.592, 4.067, 3.267)),
    "Hg": ((2.399, 1.440, 0.910), (6.328, 4.372, 3.422)), "TiN": ((1.648, 1.150, 1.380), (3.368, 1.943, 1.102)),
}


def f0_of(eta, k):
    return [((n - 1) ** 2 + kk ** 2) / ((n + 1) ** 2 + kk ** 2) for n, kk in zip(eta, k)]


def vec3(v, default=1.0):
    if v is None: return [default] * 3
    if isinstance(v, (int, float)): return [float(v)] * 3
    if isinstance(v, list): return [float(x) for x in (v * 3 if len(v) == 1 else v[:3])]
    return None


def mat_of(t):
    """Tungsten transform object/array -> 4x4 matrix (mirrors JsonPtr::get(Mat4f&))."""
    if t is None: return np.eye(4)
    if isinstance(t, list): return np.array(t, dtype=np.float64).reshape(4, 4)
    x, y, z = np.array([1., 0, 0]), np.array([0., 1, 0]), np.array([0., 0, 1])
    pos = np.array(vec3(t.get("position"), 0.0))
    ex = "x_axis" in t; ey = "up" in t or "y_axis" in t; ez = "look_at" in t or "z_axis" in t
    if "look_at" in t: z = np.array(vec3(t["look_at"])) - pos
    if "up" in t: y = np.array(vec3(t["up"]))
    if "x_axis" in t: x = np.array(vec3(t["x_axis"]))
    if "y_axis" in t: y = np.array(vec3(t["y_axis"]))
    if "z_axis" in t: z = np.array(vec3(t["z_axis"]))
    if ex or ey or ez:
        def gs(a, b):
            a = a / np.linalg.norm(a); b = b - a * np.dot(a, b); return a, b / np.linalg.norm(b)
        sid = (4 if ez else 0) + (2 if ey else 0) + (1 if ex else 0)
        if sid in (0, 4, 6, 7): z, y = gs(z, y); x = np.cross(y, z)
        elif sid == 1: x, z = gs(x, z); y = np.cross(z, x)
        elif sid == 2: y, z = gs(y, z); x = np.cross(y, z)
        elif sid == 3: y, x = gs(y, x); z = np.cross(x, y)
        elif sid == 5: z, x = gs(z, x); y = np.cross(z, x)
        if np.dot(np.cross(x, y), z) < 0:
            if not ex: x = -x
            elif not ey: y = -y
            else: z = -z
    if "scale" in t:
        s = vec3(t["scale"]); x, y, z = x * s[0], y * s[1], z * s[2]
    if "rotation" in t:
        rx, ry, rz = [math.radians(a) for a in vec3(t["rotation"], 0.0)]
        c, s = [math.cos(rx), math.cos(ry), math.cos(rz)], [math.sin(rx), math.sin(ry), math.sin(rz)]
        R = np.array([[c[1] * c[2] - s[1] * s[0] * s[2], -c[1] * s[2] - s[1] * s[0] * c[2], -s[1] * c[0]],
                      [c[0] * s[2], c[0] * c[2], -s[0]],
                      [s[1] * c[2] + c[1] * s[0] * s[2], -s[1] * s[2] + c[1] * s[0] * c[2], c[1] * c[0]]])
        x, y, z = R @ x, R @ y, R @ z
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, pos
    return M


def load_wo3(path):
    with open(path, "rb") as f: data = f.read()
    nv = struct.unpack_from("<Q", data, 0)[0]
    V = np.frombuffer(data, np.float32, nv * 8, 8).reshape(nv, 8)
    nt = struct.unpack_from("<Q", data, 8 + nv * 32)[0]
    T = np.frombuffer(data, np.int32, nt * 4, 16 + nv * 32).reshape(nt, 4)
    return V[:, 0:3].copy(), V[:, 3:6].copy(), V[:, 6:8].copy(), T[:, :3].astype(np.uint32), T[:, 3].copy()


def load_obj(path):
    P, N, UV, verts, idx, cache = [], [], [], [], [], {}
    fix = lambda i, L: i - 1 if i > 0 else len(L) + i
    for line in open(path, errors="replace"):
        a = line.split()
        if not a: continue
        if a[0] == "v": P.append([float(x) for x in a[1:4]])
        elif a[0] == "vn": N.append([float(x) for x in a[1:4]])
        elif a[0] == "vt": UV.append([float(x) for x in a[1:3]])
        elif a[0] == "f":
            ids = []
            for c in a[1:]:
                if c not in cache:
                    p = c.split("/"); pi = int(p[0]); ti = int(p[1]) if len(p) > 1 and p[1] else 0; ni = int(p[2]) if len(p) > 2 and p[2] else 0
                    cache[c] = len(verts); verts.append((fix(pi, P), fix(ti, UV) if ti else -1, fix(ni, N) if ni else -1))
                ids.append(cache[c])
            for k in range(1, len(ids) - 1): idx.append([ids[0], ids[k], ids[k + 1]])
    P = np.array(P, np.float32)
    pos = P[np.array([v[0] for v in verts])]
    nrm = np.array(N, np.float32)[np.array([v[2] for v in verts])] if N and all(v[2] >= 0 for v in verts) else np.zeros_like(pos)
    uv = np.array(UV, np.float32)[np.array([max(v[1], 0) for v in verts])] if UV else np.zeros((len(verts), 2), np.float32)
    T = np.array(idx, np.uint32).reshape(-1, 3)
    return pos, nrm, uv, T, np.zeros(len(T), np.int32)


def face_normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def smooth_normals(P, T):
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])  # area weighted
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def quad_geom():
    P = np.array([[-.5, 0, -.5], [.5, 0, -.5], [.5, 0, .5], [-.5, 0, .5]], np.float32)
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    T = np.array([[0, 2, 1], [0, 3, 2]], np.uint32)  # normal +Y (Tungsten: edge1 x edge0)
    return P, np.tile([[0, 1, 0]], (4, 1)).astype(np.float32), UV, T


def disk_geom(n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.concatenate([[[0, 0, 0]], np.stack([np.cos(a), 0 * a, np.sin(a)], 1)]).astype(np.float32)
    T = np.array([[0, 1 + (i + 1) % n, 1 + i] for i in range(n)], np.uint32)
    if face_normals(P, T)[0][1] < 0: T = T[:, [0, 2, 1]]
    return P, np.tile([[0, 1, 0]], (len(P), 1)).astype(np.float32), (P[:, [0, 2]] * 0.5 + 0.5).astype(np.float32), T


def sphere_geom(nu=64, nv=32):
    th, ph = np.meshgrid(np.linspace(0, np.pi, nv + 1), np.linspace(0, 2 * np.pi, nu + 1), indexing="ij")
    P = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3).astype(np.float32)
    UV = np.stack([ph / (2 * np.pi), th / np.pi], -1).reshape(-1, 2).astype(np.float32)
    T = []
    for i in range(nv):
        for j in range(nu):
            a, b, c, d = i * (nu + 1) + j, i * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j, (i + 1) * (nu + 1) + j + 1
            T += [[a, c, b], [b, c, d]]
    T = np.array(T, np.uint32)
    k = nu * 2 * (nv // 2)
    if np.dot(face_normals(P, T[k:k + 1])[0], P[T[k]].sum(0)) < 0: T = T[:, [0, 2, 1]]
    return P, P.copy(), UV, T


def cube_geom():
    P, N, UV, T = [], [], [], []
    for ax in range(3):
        for sgn in (-1, 1):
            n = np.zeros(3); n[ax] = sgn; u = np.zeros(3); u[(ax + 1) % 3] = 1; v = np.cross(n, u)
            b = len(P)
            for (s, t) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                P.append(0.5 * (n + s * u + t * v)); N.append(n); UV.append([(s + 1) / 2, (t + 1) / 2])
            T += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    P, N, UV, T = np.array(P, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(T, np.uint32)
    fn = face_normals(P, T); flip = (fn * N[T[:, 0]]).sum(1) < 0; T[flip] = T[flip][:, [0, 2, 1]]
    return P, N, UV, T


class Converter:
    def __init__(self, src, out, tex_max):
        self.src, self.out, self.tex_max = src, out, tex_max
        self.scene = json.load(open(os.path.join(src, "scene.json")))
        self.bsdfs = {b["name"]: b for b in self.scene.get("bsdfs", []) if "name" in b}
        self.images, self.img_index, self.textures = [], {}, []
        self.materials, self.mat_index = [], {}
        self.groups = {}  # material index -> list of (P, N, UV, T)
        self.warn = set(); self.env = None
        os.makedirs(os.path.join(out, "textures"), exist_ok=True)

    # ---------- textures ----------
    def tex_spec(self, v):
        """-> ('const', rgb) | ('file', path, gamma) | None"""
        if v is None: return None
        if isinstance(v, (int, float, list)): return ("const", vec3(v))
        if isinstance(v, str): return ("file", os.path.join(self.src, v), True)
        if isinstance(v, dict):
            t = v.get("type", "bitmap")
            if t == "bitmap": return ("file", os.path.join(self.src, v["file"]), v.get("gamma_correct", True))
            if t == "constant": return ("const", vec3(v.get("value", 1.0)))
            if t == "checker": return ("const", [(a + b) * 0.5 for a, b in zip(vec3(v.get("on_color", 1.0)), vec3(v.get("off_color", 0.0)))])
            self.warn.add("texture type " + t)
            return ("const", vec3(v.get("value", 0.5)))
        return None

    def load_img(self, path, mode):
        im = Image.open(path)
        if im.mode in ("I;16", "I;16B", "I"): im = Image.fromarray((np.array(im, np.float32) / 256).clip(0, 255).astype(np.uint8))
        im = im.convert(mode)
        if max(im.size) > self.tex_max:
            s = self.tex_max / max(im.size); im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
        return im

    def add_image(self, key, make):
        """make() -> PIL image; returns glTF texture index (cached by key)."""
        if key in self.img_index: return self.img_index[key]
        im = make()
        name = "t%03d" % len(self.images)
        if im.mode == "RGB" and key[0] == "copy" and key[1].lower().endswith((".jpg", ".jpeg")):
            name += ".jpg"; im.save(os.path.join(self.out, "textures", name), quality=95)
        else:
            name += ".png"; im.save(os.path.join(self.out, "textures", name))
        self.images.append({"uri": "textures/" + name})
        self.textures.append({"source": len(self.images) - 1, "sampler": 0})
        self.img_index[key] = len(self.textures) - 1
        return self.img_index[key]

    # ---------- materials ----------
    def resolve(self, b):
        if isinstance(b, str):
            if b not in self.bsdfs: self.warn.add("missing bsdf " + b); return {"type": "lambert", "albedo": 0.5}
            return self.bsdfs[b]
        return b

    def flatten(self, b):
        """Reduce a (possibly nested) Tungsten bsdf to: kind, albedo, rough, metal_f0, alpha, bump."""
        b = self.resolve(b); t = b.get("type", "lambert"); albedo = b.get("albedo", 1.0)
        r = {"kind": "diffuse", "albedo": albedo, "rough": 1.0, "metal_f0": None, "alpha": None, "bump": None, "bump_s": 1.0}
        rough_of = lambda ro: ("sqrt", ro) if isinstance(ro, (str, dict)) else math.sqrt(max(float(ro), 0.0))
        if t in ("lambert", "oren_nayar", "lambertian_fiber"): pass
        elif t == "plastic": r["kind"] = "plastic"; r["rough"] = 0.05
        elif t == "rough_plastic": r["kind"] = "plastic"; r["rough"] = rough_of(b.get("roughness", 0.1))
        elif t in ("smooth_coat", "rough_coat"):
            r.update(self.flatten(b.get("substrate", {})))
            sa = b.get("sigma_a", 0.0)
            if sa:  # absorbing coat tints the substrate by its two-pass transmittance
                tr = [math.exp(-2.0 * float(b.get("thickness", 1.0)) * s) for s in vec3(sa)]
                key = "tint" if r["kind"] == "metal" else "albedo"; v = r.get(key, 1.0)
                if isinstance(v, (int, float, list)): r[key] = [a * t for a, t in zip(vec3(v), tr)]
                else: self.warn.add("coat absorption over textured substrate ignored")
            coat = 0.05 if t == "smooth_coat" else rough_of(b.get("roughness", 0.02))
            if r["kind"] == "diffuse": r["kind"] = "plastic"; r["rough"] = coat
        elif t in ("conductor", "rough_conductor", "mirror"):
            if t == "mirror": f0 = [0.95] * 3
            elif "eta" in b and "k" in b: f0 = f0_of(vec3(b["eta"]), vec3(b["k"]))
            else:
                m = b.get("material", "Cu")
                if m not in METALS: self.warn.add("metal " + m); m = "Al"
                f0 = f0_of(*METALS[m])
            r["kind"] = "metal"; r["metal_f0"] = f0; r["tint"] = albedo
            r["rough"] = rough_of(b.get("roughness", 0.1)) if t == "rough_conductor" else 0.0
        elif t == "phong":
            r["kind"] = "plastic"; r["rough"] = (2.0 / (float(b.get("exponent", 64)) + 2)) ** 0.25
        elif t in ("dielectric", "rough_dielectric", "thinsheet", "null", "forward"):
            r["kind"] = "invisible"
        elif t == "transparency":
            r.update(self.flatten(b.get("base", {}))); r["alpha"] = b.get("alpha", 1.0)
        elif t == "mixed":
            ratio = b.get("ratio", 0.5)
            r.update(self.flatten(b.get("bsdf1" if isinstance(ratio, (int, float)) and ratio > 0.5 else "bsdf0", {})))
        elif t == "bump":
            r.update(self.flatten(b.get("bsdf", {}))); r["bump"] = b.get("bump"); r["bump_s"] = float(b.get("bump_strength", 1.0))
        else:
            self.warn.add("bsdf " + t)
        return r

    def material(self, bsdf, emission):
        key = json.dumps([bsdf, emission], sort_keys=True, default=float)
        if key in self.mat_index: return self.mat_index[key]
        f = self.flatten(bsdf)
        if f["kind"] == "invisible" and emission is None: self.mat_index[key] = -1; return -1
        rb = self.resolve(bsdf)
        m = {"name": rb.get("name", "inline"), "pbrMetallicRoughness": {}, "doubleSided": True}
        pbr = m["pbrMetallicRoughness"]
        base = f.get("tint", 1.0) if f["kind"] == "metal" else f["albedo"]
        bs = self.tex_spec(base); alpha = self.tex_spec(f["alpha"]) if f["alpha"] is not None else None
        factor = bs[1] if bs and bs[0] == "const" else [1.0, 1.0, 1.0]
        if f["kind"] == "metal": factor = [a * c for a, c in zip(f["metal_f0"], factor)]
        if alpha and alpha[0] == "const" and alpha[1][0] < 0.5 and emission is None: self.mat_index[key] = -1; return -1
        tex_base = bs is not None and bs[0] == "file"
        alpha_tex = alpha is not None and alpha[0] == "file"
        if tex_base or alpha_tex:
            def make(bs=bs, alpha=alpha):
                im = self.load_img(bs[1], "RGB") if tex_base else None
                if alpha_tex:
                    am = self.load_img(alpha[1], "L")
                    if im is None: im = Image.new("RGB", am.size, (255, 255, 255))
                    if am.size != im.size: am = am.resize(im.size, Image.BILINEAR)
                    im = im.convert("RGBA"); im.putalpha(am)
                return im
            key_t = ("rgba" if alpha_tex else "copy", bs[1] if tex_base else "white", alpha[1] if alpha_tex else "")
            pbr["baseColorTexture"] = {"index": self.add_image(key_t, make)}
            if tex_base and bs[2] is False: self.warn.add("linear albedo texture treated as sRGB")
        pbr["baseColorFactor"] = [float(min(max(c, 0.0), 1.0)) for c in factor] + [1.0]
        if alpha_tex: m["alphaMode"] = "MASK"; m["alphaCutoff"] = 0.5
        pbr["metallicFactor"] = 1.0 if f["kind"] == "metal" else 0.0
        ro = f["rough"]
        if isinstance(ro, tuple):  # textured roughness
            rs = self.tex_spec(ro[1])
            if rs and rs[0] == "file":
                def mk(p=rs[1]):
                    g = (np.sqrt(np.asarray(self.load_img(p, "L"), np.float32) / 255.0) * 255).astype(np.uint8)
                    z = np.zeros_like(g); return Image.fromarray(np.stack([z, g, z], -1), "RGB")
                pbr["metallicRoughnessTexture"] = {"index": self.add_image(("mr", rs[1]), mk)}; pbr["roughnessFactor"] = 1.0
            else: pbr["roughnessFactor"] = math.sqrt(rs[1][0] if rs else 0.1)
        else:
            pbr["roughnessFactor"] = float(min(max(ro, 0.0), 1.0))
        if f["kind"] == "plastic": pbr["roughnessFactor"] = max(pbr["roughnessFactor"], 0.03)
        if f["bump"] is not None:
            bsp = self.tex_spec(f["bump"])
            if bsp and bsp[0] == "file":
                def mkn(p=bsp[1], s=f["bump_s"]):
                    h = np.asarray(self.load_img(p, "L"), np.float32) / 255.0
                    k = 4.0 * s * max(h.shape) / 512.0  # Tungsten bumps by texel-space derivatives; keeps relief comparable
                    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * k
                    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * k
                    n = np.stack([-gx, gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
                    return Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8), "RGB")
                m["normalTexture"] = {"index": self.add_image(("nrm", bsp[1], f["bump_s"]), mkn)}
        if emission is not None:
            mx = max(max(emission), 1e-9); m["emissiveFactor"] = [c / mx for c in emission]
            if mx != 1.0: m.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": mx}
            if f["kind"] == "invisible": pbr["baseColorFactor"] = [0, 0, 0, 1]; pbr.pop("baseColorTexture", None)
        self.materials.append(m); self.mat_index[key] = len(self.materials) - 1
        return self.mat_index[key]

    # ---------- geometry ----------
    def add(self, mi, P, N, UV, T):
        if mi < 0 or len(T) == 0: return
        self.groups.setdefault(mi, []).append((P.astype(np.float32), N.astype(np.float32), UV.astype(np.float32), T.astype(np.uint32)))

    def primitive(self, p):
        t = p.get("type"); M = mat_of(p.get("transform")); tm = None
        if t == "mesh":
            path = os.path.join(self.src, p["file"])
            P, N, UV, T, tm = load_wo3(path) if path.endswith(".wo3") else load_obj(path)
        elif t == "quad": P, N, UV, T = quad_geom()
        elif t == "disk": P, N, UV, T = disk_geom()
        elif t == "sphere": P, N, UV, T = sphere_geom(); M = M @ np.diag([p.get("radius", 1.0)] * 3 + [1.0])
        elif t == "cube": P, N, UV, T = cube_geom()
        elif t in ("infinite_sphere", "skydome", "infinite_sphere_cap"): self.env = p; return
        else: self.warn.add("primitive " + str(t)); return
        if len(T) == 0: return
        P = (P @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
        if np.linalg.det(M[:3, :3]) < 0: T = T[:, [0, 2, 1]]
        smooth = p.get("smooth", t == "sphere")
        if t == "mesh" and (p.get("recompute_normals", False) or not np.any(N)): N = smooth_normals(P, T)
        else:
            N = N @ np.linalg.inv(M[:3, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        if not smooth:  # flat shading: unshare vertices
            fn = face_normals(P, T); idx = T.reshape(-1)
            P, UV, N, T = P[idx], UV[idx], np.repeat(fn, 3, 0), np.arange(len(idx), dtype=np.uint32).reshape(-1, 3)
            if tm is not None: pass  # per-triangle material ids keep their order
        UV = np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1)  # Tungsten v=0 is the image bottom; glTF v=0 is the top
        emission = None
        if "emission" in p:
            es = self.tex_spec(p["emission"]); emission = es[1] if es and es[0] == "const" else [1.0, 1.0, 1.0]
            if es and es[0] == "file": self.warn.add("textured emission approximated as white")
        elif "power" in p:
            area = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum()
            emission = [c / (math.pi * max(area, 1e-9)) for c in vec3(p["power"])]
        bsdf = p.get("bsdf", {"type": "lambert", "albedo": 0.5})
        if isinstance(bsdf, list) and tm is not None:
            for k, b in enumerate(bsdf):
                sel = (tm == k) if k > 0 else ((tm <= 0) | (tm >= len(bsdf)))
                self.add(self.material(b, emission), P, N, UV, T[sel])
        else:
            if isinstance(bsdf, list): bsdf = bsdf[0]
            self.add(self.material(bsdf, emission), P, N, UV, T)

    # ---------- output ----------
    def write(self):
        name = os.path.basename(os.path.normpath(self.out))
        buf = bytearray(); views, accs, meshes, nodes = [], [], [], []
        def view(arr, target):
            while len(buf) % 4: buf.extend(b"\0")
            views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": arr.nbytes, "target": target}); buf.extend(arr.tobytes())
            return len(views) - 1
        tris = 0
        for mi, parts in sorted(self.groups.items()):
            off = 0; Ps, Ns, UVs, Ts = [], [], [], []
            for P, N, UV, T in parts: Ps.append(P); Ns.append(N); UVs.append(UV); Ts.append(T + off); off += len(P)
            P, N, UV, T = np.concatenate(Ps), np.concatenate(Ns), np.concatenate(UVs), np.concatenate(Ts)
            a0 = len(accs)
            accs.append({"bufferView": view(P, 34962), "componentType": 5126, "count": len(P), "type": "VEC3", "min": P.min(0).tolist(), "max": P.max(0).tolist()})
            accs.append({"bufferView": view(N, 34962), "componentType": 5126, "count": len(N), "type": "VEC3"})
            accs.append({"bufferView": view(UV, 34962), "componentType": 5126, "count": len(UV), "type": "VEC2"})
            accs.append({"bufferView": view(T.reshape(-1), 34963), "componentType": 5125, "count": T.size, "type": "SCALAR"})
            meshes.append({"primitives": [{"attributes": {"POSITION": a0, "NORMAL": a0 + 1, "TEXCOORD_0": a0 + 2}, "indices": a0 + 3, "material": mi}]})
            nodes.append({"mesh": len(meshes) - 1}); tris += len(T)
        g = {"asset": {"version": "2.0", "generator": "tungsten2gltf"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
             "nodes": nodes, "meshes": meshes, "materials": self.materials, "accessors": accs, "bufferViews": views,
             "buffers": [{"uri": name + ".bin", "byteLength": len(buf)}]}
        if self.textures:
            g["textures"] = self.textures; g["images"] = self.images
            g["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        if any("extensions" in m for m in self.materials): g["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        open(os.path.join(self.out, name + ".bin"), "wb").write(buf)
        json.dump(g, default=float, fp=open(os.path.join(self.out, name + ".gltf"), "w"))
        return tris

    def run(self):
        for p in self.scene.get("primitives", []): self.primitive(p)
        tris = self.write()
        info = {"source": "Benedikt Bitterli rendering resources (Tungsten)", "camera": self.scene.get("camera", {})}
        lic = os.path.join(self.src, "LICENSE.txt")
        if os.path.exists(lic): shutil.copy(lic, os.path.join(self.out, "LICENSE.txt"))
        if self.env is not None:
            e = self.env; info["env"] = {k: v for k, v in e.items() if k != "bsdf"}
            es = self.tex_spec(e.get("emission")) if e.get("emission") is not None else None
            if es and es[0] == "file" and es[1].lower().endswith(".hdr"):
                shutil.copy(es[1], os.path.join(self.out, "env.hdr")); info["env_file"] = "env.hdr"
        json.dump(info, default=float, fp=open(os.path.join(self.out, "scene_info.json"), "w"), indent=1)
        print("%s: %d tris, %d materials, %d textures, env %s%s" % (os.path.basename(self.out), tris, len(self.materials), len(self.textures),
              (self.env or {}).get("type"), ("  warnings: " + "; ".join(sorted(self.warn))) if self.warn else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    tm = 2048
    if "--tex-max" in a: i = a.index("--tex-max"); tm = int(a[i + 1]); del a[i:i + 2]
    Converter(a[0], a[1], tm).run()
