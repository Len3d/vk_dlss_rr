import os, struct, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Hard VRAM cap (the 12 GB card is shared with the desktop): the driver's sysmem fallback otherwise spills an over-allocating job into
# system RAM, which thrashed and froze the whole machine. With the cap PyTorch raises a clean CUDA OOM instead. PT_GPU_FRAC overrides.
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('PT_GPU_FRAC', '0.75')))
    # one GPU job at a time: a second process (concurrent eval / benchmark) is what pushed the card over the limit. PT_GPU_SHARED=1 opts out
    # (CPU-only use such as exporting a checkpoint). The lock is released automatically when the process exits.
    if os.environ.get('PT_GPU_SHARED') != '1':
        import msvcrt, sys
        _gpu_lock = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.gpu.lock'), 'a+')
        try:
            msvcrt.locking(_gpu_lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit('another GPU training/eval job is running (train/.gpu.lock) - wait for it, or set PT_GPU_SHARED=1 for CPU-only use')

FIX = 0  # inference-time history fixes (mirrors DnPrep p27): bit0 = 4-tap same-surface history, bit1 = speed-adaptive history clip
LAST_DIS = None
IN_CLAMP = None  # cap each (1-spp) input sample's max channel, like the renderer's clampMax (tfsr: 16 = the reference cap)
LEGACY = False  # True (+ zero wsd/wsn/wtd/wtn/wtv) reproduces the v3 transformer: no Catmull-Rom, no geometry gating
# (cin, cout, stride) - mirrors dn.hlsl / main.cpp layer table
LAYERS = [(24, 16, 1), (16, 32, 2), (32, 32, 1), (32, 48, 2), (48, 48, 1), (80, 32, 1), (48, 16, 1), (16, 4, 1)]


def tm(x):
    x = x.clamp(min=0)
    return torch.sqrt(x / (1 + x) + 1e-6)


class Seq:
    """Memory-mapped dump written by PathTracer --dump."""

    def __init__(self, path):
        self.path = path
        h = np.fromfile(path, dtype=np.uint32, count=6)
        assert h[0] == 0x53444E44
        self.frames, self.rw, self.rh, self.dw, self.dh = [int(v) for v in h[1:]]
        self.scale = self.dw / self.rw
        n = self.rw * self.rh
        self.n = n
        self.fsz = 8 + n * 36
        self.refpath = os.path.join(os.path.dirname(path), os.path.basename(path).split('_x')[0] + '_ref.bin')
        self.ref_frames = int(np.fromfile(self.refpath, dtype=np.uint32, count=2)[1])  # 1 = static camera (--dump-static): one reference for all frames
        self.ref_fixed = None  # optional shared reference (e.g. temporal mean of a static sequence's per-frame references)

    # Explicit reads instead of np.memmap: on Windows, mapped pages of the ~110 GB dataset stay in the process
    # working set and exhaust RAM; buffered reads go through the system file cache, which is trimmed under pressure.
    def frame(self, f):
        raw = np.fromfile(self.path, dtype=np.uint8, count=self.fsz, offset=24 + f * self.fsz)
        n, rh, rw = self.n, self.rh, self.rw
        jit = raw[:8].view(np.float32).copy()
        o = 8

        def take(nbytes):
            nonlocal o
            r = raw[o:o + nbytes]; o += nbytes; return r
        col = np.nan_to_num(take(n * 8).view(np.float16).reshape(n, 4)[:, :3].astype(np.float32), nan=0.0, posinf=65504.0, neginf=0.0)  # fp16 overflow (firefly) -> inf
        if IN_CLAMP: col *= np.minimum(1.0, IN_CLAMP / np.maximum(col.max(1, keepdims=True), 1e-6))
        dif = take(n * 4).reshape(n, 4)[:, :3].astype(np.float32) / 255.0
        spc = take(n * 4).reshape(n, 4)[:, :3].astype(np.float32) / 255.0
        nr = take(n * 8).view(np.float16).reshape(n, 4).astype(np.float32)
        dep = take(n * 4).view(np.float32).reshape(n, 1)
        mv = take(n * 4).view(np.float16).reshape(n, 2).astype(np.float32)
        ez = take(n * 4).view(np.float32).reshape(n, 1)
        cat = np.nan_to_num(np.concatenate([col, dif, spc, nr, dep, mv, ez], axis=1), nan=0.0, posinf=1e5, neginf=-1e5)  # 17 channels
        cat = np.ascontiguousarray(cat.T.reshape(17, rh, rw))
        return jit, cat

    def ref(self, f):
        if self.ref_fixed is not None: return self.ref_fixed
        f = min(f, self.ref_frames - 1)
        n = self.dh * self.dw * 3
        return np.nan_to_num(np.fromfile(self.refpath, dtype=np.float32, count=n, offset=24 + f * n * 4).reshape(self.dh, self.dw, 3), nan=0.0, posinf=65504.0, neginf=0.0).clip(0, None)


def _gather(img, idx):
    # img [B,C,H*W], idx [B,h,w] flat indices -> [B,C,h,w]
    B, C, _ = img.shape
    h, w = idx.shape[1:]
    return img.gather(2, idx.reshape(B, 1, -1).expand(-1, C, -1)).reshape(B, C, h, w)


def prep(cat, jit, hist, guide, reset, dw, dh, feat=None, rmode=False, hard_last=False):
    # rmode (transformer-SR): one output per render pixel at its own jittered sample position instead of one per display pixel
    B, _, rh, rw = cat.shape
    dev = cat.device
    if rmode:
        ix = torch.arange(rw, device=dev, dtype=torch.float32).view(1, 1, rw).expand(B, rh, rw)
        iy = torch.arange(rh, device=dev, dtype=torch.float32).view(1, rh, 1).expand(B, rh, rw)
        tx = ix + 0.5 + jit[:, 0].view(B, 1, 1); ty = iy + 0.5 + jit[:, 1].view(B, 1, 1)
        ox = jit[:, 0].view(B, 1, 1).expand(B, rh, rw); oy = jit[:, 1].view(B, 1, 1).expand(B, rh, rw)
    else:
        sx = rw / dw; sy = rh / dh
        xs = (torch.arange(dw, device=dev, dtype=torch.float32) + 0.5) * sx
        ys = (torch.arange(dh, device=dev, dtype=torch.float32) + 0.5) * sy
        tx = xs.view(1, 1, dw).expand(B, dh, dw); ty = ys.view(1, dh, 1).expand(B, dh, dw)
        ux = tx - jit[:, 0].view(B, 1, 1); uy = ty - jit[:, 1].view(B, 1, 1)
        ix = torch.floor(ux).clamp(0, rw - 1); iy = torch.floor(uy).clamp(0, rh - 1)
        ox = ix + 0.5 - ux; oy = iy + 0.5 - uy
    idx = iy.long() * rw + ix.long()
    g = _gather(cat.reshape(B, 17, -1), idx)
    col = g[:, 0:3].clamp(min=0); dif = g[:, 3:6]; spc = g[:, 6:9]; nrm = g[:, 9:12]; rough = g[:, 12:13]
    depth = g[:, 13:14]; mv = g[:, 14:16]; ez = g[:, 16:17]
    cur = torch.log1p(col)

    px = (tx + mv[:, 0]) * dw / rw; py = (ty + mv[:, 1]) * dh / rh
    inb = ((px >= 0) & (px < dw) & (py >= 0) & (py < dh)).float().unsqueeze(1)
    qx = px - 0.5; qy = py - 0.5
    fx = torch.floor(qx); fy = torch.floor(qy)
    frx = (qx - fx).unsqueeze(1); fry = (qy - fy).unsqueeze(1)
    ax = fx.clamp(0, dw - 1).long(); bx = (fx + 1).clamp(0, dw - 1).long()
    ay = fy.clamp(0, dh - 1).long(); by = (fy + 1).clamp(0, dh - 1).long()
    hsrc = hist if feat is None else torch.cat([hist, feat], 1)
    hf = hsrc.reshape(B, hsrc.shape[1], -1)
    h00 = _gather(hf, ay * dw + ax); h10 = _gather(hf, ay * dw + bx)
    h01 = _gather(hf, by * dw + ax); h11 = _gather(hf, by * dw + bx)
    h = (h00 * (1 - frx) + h10 * frx) * (1 - fry) + (h01 * (1 - frx) + h11 * frx) * fry
    fw = h[:, 3:]; h = h[:, :3]
    if feat is not None and not LEGACY:  # fix C (transformer): Catmull-Rom history resampling (sharper), clamped to the 4 bilinear taps (no ringing)
        if hist.requires_grad:  # recompute in backward: 16 gathers would otherwise keep 16 full-res int64 index tensors alive
            from torch.utils.checkpoint import checkpoint
            h = checkpoint(_cr_hist, hist, fx, fy, frx, fry, use_reentrant=False)
        else:
            h = _cr_hist(hist, fx, fy, frx, fry)
    gx = torch.floor(px).clamp(0, dw - 1).long(); gy = torch.floor(py).clamp(0, dh - 1).long()
    gv = _gather(guide.reshape(B, 4, -1), gy * dw + gx)
    dmis = ((gv[:, 0:1] - ez).abs() / ez.clamp(min=0.05) * 20.0).clamp(0, 1)
    nmis = ((1.0 - (gv[:, 1:4] * nrm).sum(1, keepdim=True)) * 4.0).clamp(0, 1)
    global LAST_DIS
    if not rmode: LAST_DIS = ((inb < 0.5) | (dmis > 0.5) | (nmis > 0.5)).float()  # legacy single-tap disocclusion mask (keeps eval metrics comparable across FIX)
    if FIX & 1:  # 4-tap same-surface history resampling (mirrors dn.hlsl DnPrep)
        gf = guide.reshape(B, 4, -1)
        taps = [(ay * dw + ax, (1 - frx) * (1 - fry), h00), (ay * dw + bx, frx * (1 - fry), h10),
                (by * dw + ax, (1 - frx) * fry, h01), (by * dw + bx, frx * fry, h11)]
        den = 0; num = 0; ds = 0; ns = 0; dx = torch.zeros_like(dmis); nx = torch.zeros_like(nmis); tv = []
        for ti, w, hh in taps:
            gk = _gather(gf, ti)
            dm = ((gk[:, 0:1] - ez).abs() / ez.clamp(min=0.05) * 20.0).clamp(0, 1)
            nm = ((1.0 - (gk[:, 1:4] * nrm).sum(1, keepdim=True)) * 4.0).clamp(0, 1)
            v = w * (1 - dm) * (1 - nm); tv.append(v)
            den = den + v; num = num + v * hh; ds = ds + v * dm; ns = ns + v * nm; dx = torch.maximum(dx, dm); nx = torch.maximum(nx, nm)
        ok = den > 0.05; dn_ = den.clamp(min=0.05)
        h = torch.where(ok, num[:, :3] / dn_, h)
        dmis = torch.where(ok, ds / dn_, dx); nmis = torch.where(ok, ns / dn_, nx)
        if feat is not None:
            fw = sum(torch.where(ok, v / dn_, v) * hh[:, 3:] for (_, _, hh), v in zip(taps, tv))
    if FIX & 4:  # experimental: conservative (max over 4 taps) disocclusion flags, history untouched
        gf = guide.reshape(B, 4, -1)
        for ti in (ay * dw + ax, ay * dw + bx, by * dw + ax, by * dw + bx):
            gk = _gather(gf, ti)
            dmis = torch.maximum(dmis, ((gk[:, 0:1] - ez).abs() / ez.clamp(min=0.05) * 20.0).clamp(0, 1))
            nmis = torch.maximum(nmis, ((1.0 - (gk[:, 1:4] * nrm).sum(1, keepdim=True)) * 4.0).clamp(0, 1))
        fw = fw * (1 - dmis) * (1 - nmis)
    if FIX & 2:  # speed-adaptive history clip into the current 3x3 render neighbourhood
        cl = torch.log1p(cat[:, 0:3].clamp(min=0))
        m1 = F.avg_pool2d(cl, 3, 1, 1, count_include_pad=False); m2 = F.avg_pool2d(cl * cl, 3, 1, 1, count_include_pad=False)
        m1 = _gather(m1.reshape(B, 3, -1), idx); sd = (_gather(m2.reshape(B, 3, -1), idx) - m1 * m1).clamp(min=0).sqrt()
        spd = torch.sqrt((mv[:, 0] * dw / rw) ** 2 + (mv[:, 1] * dh / rh) ** 2).unsqueeze(1)
        kk = (4.0 - 2.5 * ((spd - 2.0) / 6.0).clamp(0, 1)) * (2.0 if FIX & 8 else 1.0)
        h = torch.where(spd > 2.0, torch.maximum(torch.minimum(h, m1 + kk * sd), m1 - kk * sd), h)
    if hard_last:  # v7 frame count: binary validity (a soft factor would decay the count every frame)
        hv_ = (inb > 0.5) & (dmis < 0.5) & (nmis < 0.5)
        fw = torch.cat([fw[:, :-1] * (inb * (1 - dmis) * (1 - nmis)), fw[:, -1:] * hv_.float()], 1)
    else:
        fw = fw * (inb * (1 - dmis) * (1 - nmis))  # drop recurrent features that were warped from a different surface (disocclusion)
    if reset:
        h = cur; inb = torch.zeros_like(inb); dmis = torch.ones_like(dmis); nmis = torch.ones_like(nmis); fw = torch.zeros_like(fw)
    mvm = (torch.sqrt((mv[:, 0] * dw / rw) ** 2 + (mv[:, 1] * dh / rh) ** 2) / 8.0).clamp(0, 1).unsqueeze(1)
    o = torch.stack([ox * 2.0, oy * 2.0], 1)
    sc = torch.full_like(inb, rw / dw)
    X = torch.cat([cur, h, nrm, rough, depth.clamp(max=100.0) * 0.1, dif, spc, inb, dmis, nmis, o, mvm, sc], 1)
    if feat is None:
        return X
    # v2: append the warped recurrent features and return the reprojected display position (for temporal token attention)
    if rmode:
        return torch.cat([X, fw], 1), mv, inb, ez
    return torch.cat([X, fw], 1), torch.stack([px, py], 1), inb, ez


def _cr_hist(hist, fx, fy, frx, fry):
    # 16-tap Catmull-Rom of hist [B,3,dh,dw] clamped to the min/max of its 4 bilinear taps
    B, _, dh, dw = hist.shape
    hl = hist.reshape(B, 3, -1)
    wx = _cr_w(frx); wy = _cr_w(fry)
    xs4 = [(fx + k).clamp(0, dw - 1).long() for k in (-1, 0, 1, 2)]; ys4 = [(fy + k).clamp(0, dh - 1).long() for k in (-1, 0, 1, 2)]
    hc = 0; lo = None; hi = None
    for j in range(4):
        row = 0
        for i in range(4):
            t = _gather(hl, ys4[j] * dw + xs4[i])
            row = row + wx[i] * t
            if i in (1, 2) and j in (1, 2):
                lo = t if lo is None else torch.minimum(lo, t); hi = t if hi is None else torch.maximum(hi, t)
        hc = hc + wy[j] * row
    return torch.minimum(torch.maximum(hc, lo), hi)


def rcas(c, sharp):
    # mirrors svgf.hlsl RcasEncode + FsrRcas (AMD FSR1 robust contrast-adaptive sharpening) on linear HDR [B,3,H,W]; sharp in stops, 0 = strongest
    c = c.clamp(min=0); e = c / (1 + c.amax(1, keepdim=True))
    p = F.pad(e, (1, 1, 1, 1), mode='replicate')
    b = p[..., :-2, 1:-1]; h = p[..., 2:, 1:-1]; d = p[..., 1:-1, :-2]; f = p[..., 1:-1, 2:]
    mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h)); mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
    hit_min = torch.minimum(mn4, e) / (4.0 * mx4 + 1e-6)
    hit_max = (1.0 - torch.maximum(mx4, e)) / (4.0 * mn4 - 4.0)
    lobe = torch.maximum(-hit_min, hit_max).amax(1, keepdim=True).clamp(max=0).clamp(min=-(0.25 - 1.0 / 16.0)) * 2.0 ** (-sharp)
    L2 = lambda x: x[:, 1:2] + 0.5 * (x[:, 0:1] + x[:, 2:3])
    ls = torch.cat([L2(b), L2(d), L2(e), L2(f), L2(h)], 1)
    nz = 0.25 * (ls[:, 0:1] + ls[:, 1:2] + ls[:, 3:4] + ls[:, 4:5]) - ls[:, 2:3]
    nz = (nz.abs() / (ls.amax(1, keepdim=True) - ls.amin(1, keepdim=True)).clamp(min=1e-6)).clamp(0, 1)
    lobe = lobe * (-0.5 * nz + 1.0)
    t = ((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0)).clamp(0, 0.999)
    return t / (1 - t.amax(1, keepdim=True))


def _cr_w(f):
    # Catmull-Rom weights for taps at -1, 0, 1, 2 given fractional position f
    return [f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f)]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(ci, co, 3, stride=s, padding=1) for ci, co, s in LAYERS])
        with torch.no_grad():
            self.convs[-1].weight.mul_(0.1)
            self.convs[-1].bias.zero_(); self.convs[-1].bias[3] = -1.0

    @staticmethod
    def up(x, h, w):
        return F.interpolate(x, scale_factor=2, mode='nearest')[:, :, :h, :w]

    def forward(self, x):
        c = self.convs
        H, W = x.shape[2:]
        e0 = F.relu(c[0](x))
        d1 = F.relu(c[1](e0))
        e1 = F.relu(c[2](d1))
        d2 = F.relu(c[3](e1))
        e2 = F.relu(c[4](d2))
        u1 = F.relu(c[5](torch.cat([self.up(e2, e1.shape[2], e1.shape[3]), e1], 1)))
        u0 = F.relu(c[6](torch.cat([self.up(u1, H, W), e0], 1)))
        return c[7](u0)


def step(net, cat, jit, hist, guide, reset, dw, dh):
    X = prep(cat, jit, hist, guide, reset, dw, dh)
    out = net(X)
    a = torch.sigmoid(out[:, 3:4])
    y = a * X[:, 3:6] + (1 - a) * (X[:, 0:3] + out[:, 0:3])
    guide = torch.cat([X[:, 10:11] * 10.0, X[:, 6:9]], 1)
    return y, guide


def export(net, path):
    parts = []
    for conv in net.convs:
        w = conv.weight.detach().cpu().float()
        co, ci = w.shape[:2]
        ob, cb = co // 4, ci // 4
        w = w.reshape(ob, 4, cb, 4, 3, 3).permute(0, 4, 5, 2, 1, 3).contiguous()
        parts.append(w.numpy().reshape(-1))
        parts.append(conv.bias.detach().cpu().float().numpy().reshape(-1))
    np.concatenate(parts).astype(np.float32).tofile(path)


# ---------------------------------------------------------------- transformer variant (mirrors DnTfQKV / DnTfAttn / DnTfMLP in dn.hlsl)
# ---------------------------------------------------------------------------------------------------------------
# Transformer v2: full-res conv stem (2 layers) -> 1/4-res tokens -> 4 windowed-attention blocks whose queries also
# attend to the previous frame's tokens (3x3 neighbourhood around the motion-reprojected position) -> conv decoder with
# an extra full-res layer. Outputs 3 residual + 1 blend logit + 8 recurrent features (tanh) that are warped into the next frame.
# ---------------------------------------------------------------------------------------------------------------
TLAYERS = [(32, 16, 1), (16, 16, 1), (16, 32, 2), (32, 64, 2), (96, 32, 1), (48, 16, 1), (48, 16, 1), (16, 12, 1)]  # c6 also sees the raw input X (full-res blend path)
TC, THEADS, TWIN, TBLOCKS, TREL = 64, 4, 8, 4, 228  # token dim, heads, window, blocks, padded rel-bias floats per head (15*15=225)
TFEAT = 8


def gelu(x):
    return F.gelu(x, approximate='tanh')


_mask_cache = {}


def _win_consts(h, w, off, dev):
    key = (h, w, off, str(dev))
    if key not in _mask_cache:
        Hp = -(-(h + off) // TWIN) * TWIN; Wp = -(-(w + off) // TWIN) * TWIN
        valid = torch.zeros(Hp, Wp, device=dev)
        valid[off:off + h, off:off + w] = 1
        nwy, nwx = Hp // TWIN, Wp // TWIN
        vm = valid.view(nwy, TWIN, nwx, TWIN).permute(0, 2, 1, 3).reshape(nwy * nwx, TWIN * TWIN)
        keymask = (1 - vm) * -1e4
        a = torch.arange(TWIN * TWIN, device=dev)
        ay, ax, by, bx = a[:, None] // TWIN, a[:, None] % TWIN, a[None, :] // TWIN, a[None, :] % TWIN
        ridx = (by - ay + TWIN - 1) * (2 * TWIN - 1) + (bx - ax + TWIN - 1)
        _mask_cache[key] = (Hp, Wp, nwy, nwx, keymask, ridx)
    return _mask_cache[key]


def _to_windows(t, off, Hp, Wp, nwy, nwx):
    # t [B,h,w,heads,...] -> [B,nW,heads,64,...] (zero padded, same window partition as the qkv tensors)
    B, h, w = t.shape[:3]
    rest = t.shape[4:]
    pad = [0, 0] * (t.dim() - 3) + [off, Wp - w - off, off, Hp - h - off]
    t = F.pad(t, pad)
    t = t.view(B, nwy, TWIN, nwx, TWIN, THEADS, *rest)
    perm = [0, 1, 3, 5, 2, 4] + list(range(6, 6 + len(rest)))
    return t.permute(*perm).reshape(B, nwy * nwx, THEADS, TWIN * TWIN, *rest)


class TfBlock(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.off = TWIN // 2 if shift else 0
        self.ln1 = nn.LayerNorm(TC); self.qkv = nn.Linear(TC, 3 * TC)
        self.rel = nn.Parameter(torch.zeros(THEADS, TREL))
        self.hrel = nn.Parameter(torch.zeros(THEADS, 9))       # bias of the 9 temporal keys
        self.hw = nn.Parameter(torch.full((THEADS,), -0.5))     # * squared distance to the exact reprojected position
        # fix D: geometry-aware spatial attention (relative depth / normal difference between query and key tokens)
        self.wsd = nn.Parameter(torch.full((THEADS,), -2.0)); self.wsn = nn.Parameter(torch.full((THEADS,), -2.0))
        # fix A: geometry-aware temporal keys (prev token depth vs expected depth, normal) + token validity
        self.wtd = nn.Parameter(torch.full((THEADS,), -4.0)); self.wtn = nn.Parameter(torch.full((THEADS,), -4.0))
        self.wtv = nn.Parameter(torch.full((THEADS,), -4.0))
        self.proj = nn.Linear(TC, TC); self.ln2 = nn.LayerNorm(TC)
        self.fc1 = nn.Linear(TC, 2 * TC); self.fc2 = nn.Linear(2 * TC, TC)
        with torch.no_grad():
            self.proj.weight.mul_(0.5); self.fc2.weight.mul_(0.5)
            self.rel.normal_(0, 0.02); self.rel[:, 225:] = 0

    def hist_terms(self, q, xprev, tp, hv, geo):
        # q [B,h,w,heads,d]; xprev [B,h,w,C] previous-frame block input; tp [B,h,w,2] reprojected token coords; hv [B,h,w] bool
        # geo: tg/tgp [B,h,w,4] current/previous token (depth, normal), ez [B,h,w] expected previous depth, vf [B,h,w] token validity
        B, h, w = q.shape[:3]
        C = TC; d = C // THEADS
        kvp = F.linear(self.ln1(xprev), self.qkv.weight[C:], self.qkv.bias[C:]).reshape(B, h * w, 2 * C)
        tgp = geo['tgp'].reshape(B, h * w, 4); tg = geo['tg']; ez = geo['ez']
        vpen = (self.wtv * (1.0 - geo['vf']).unsqueeze(-1))
        tx, ty = tp[..., 0], tp[..., 1]
        nx = torch.floor(tx + 0.5); ny = torch.floor(ty + 0.5)
        logits, vals = [], []
        for j in range(9):
            kx = nx + (j % 3 - 1); ky = ny + (j // 3 - 1)
            ok = hv & (kx >= 0) & (kx < w) & (ky >= 0) & (ky < h)
            fi = (ky.clamp(0, h - 1) * w + kx.clamp(0, w - 1)).long().reshape(B, -1, 1)
            g = kvp.gather(1, fi.expand(-1, -1, 2 * C)).view(B, h, w, 2 * C)
            gp = tgp.gather(1, fi.expand(-1, -1, 4)).view(B, h, w, 4)
            rd = (gp[..., 0] - ez).abs() / ez.clamp(min=0.05)
            nd = 1.0 - (gp[..., 1:4] * tg[..., 1:4]).sum(-1)
            if not LEGACY: ok = ok & (rd <= 0.25) & (nd <= 0.5)  # hard reject: previous token lies on a different surface
            k = g[..., :C].view(B, h, w, THEADS, d); v = g[..., C:].view(B, h, w, THEADS, d)
            dist2 = ((kx - tx) ** 2 + (ky - ty) ** 2).unsqueeze(-1)
            s = (q * k).sum(-1) * (1.0 / math.sqrt(d)) + self.hrel[:, j] + self.hw * dist2
            s = s + self.wtd * (rd * 10.0).clamp(0, 1).unsqueeze(-1) + self.wtn * (nd * 2.0).clamp(0, 1).unsqueeze(-1) + vpen
            logits.append(torch.where(ok.unsqueeze(-1), s, torch.full_like(s, -1e4))); vals.append(v)
        return torch.stack(logits, -1), torch.stack(vals, -2)  # [B,h,w,heads,9], [B,h,w,heads,9,d]

    def forward(self, x, xprev=None, tp=None, hv=None, geo=None):  # x [B,h,w,C]
        B, h, w, C = x.shape
        off = self.off; d = C // THEADS
        Hp, Wp, nwy, nwx, keymask, ridx = _win_consts(h, w, off, x.device)
        qkv = self.qkv(self.ln1(x))
        qw = F.pad(qkv, (0, 0, off, Wp - w - off, off, Hp - h - off))
        qw = qw.view(B, nwy, TWIN, nwx, TWIN, 3, THEADS, d).permute(0, 1, 3, 5, 6, 2, 4, 7)
        q, k, v = qw.reshape(B, nwy * nwx, 3, THEADS, TWIN * TWIN, d).unbind(2)
        bias = self.rel[:, :225][:, ridx]  # [heads,64,64]
        att = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(d)) + bias[None, None] + keymask[None, :, None, None, :]
        # fix D: penalise keys on a different surface than the query (relative depth / normal difference)
        key = ('sgeo', off)
        if key not in geo:  # input-only geometry terms, shared by all blocks with the same window shift
            with torch.no_grad():
                gw = F.pad(geo['tg'], (0, 0, off, Wp - w - off, off, Hp - h - off))
                gw = gw.view(B, nwy, TWIN, nwx, TWIN, 4).permute(0, 1, 3, 2, 4, 5).reshape(B, nwy * nwx, TWIN * TWIN, 4)
                dq = gw[..., 0]
                rd = ((gw[..., None, :, 0] - dq[..., :, None]).abs() / dq.clamp(min=0.05)[..., :, None] * 10.0).clamp(0, 1)
                nd = ((1.0 - gw[..., 1:4] @ gw[..., 1:4].transpose(-1, -2)) * 2.0).clamp(0, 1)
                geo[key] = torch.stack([rd, nd], 2)  # [B,nw,2,64,64]
        sg = geo[key]
        att = att + self.wsd.view(1, 1, -1, 1, 1) * sg[:, :, 0:1] + self.wsn.view(1, 1, -1, 1, 1) * sg[:, :, 1:2]
        if xprev is None:
            o = att.softmax(-1) @ v
        else:
            hl, hvv = self.hist_terms(qkv[..., :C].view(B, h, w, THEADS, d), xprev, tp, hv, geo)
            hl = _to_windows(hl, off, Hp, Wp, nwy, nwx); hvv = _to_windows(hvv, off, Hp, Wp, nwy, nwx)
            a = torch.cat([att, hl], -1).softmax(-1)
            o = a[..., :64] @ v + (a[..., 64:, None] * hvv).sum(-2)
        o = o.view(B, nwy, nwx, THEADS, TWIN, TWIN, d).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, Hp, Wp, C)
        x = x + self.proj(o[:, off:off + h, off:off + w])
        return x + self.fc2(gelu(self.fc1(self.ln2(x))))


class TNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(ci, co, 3, stride=s, padding=1) for ci, co, s in TLAYERS])
        self.blocks = nn.ModuleList([TfBlock(i % 2 == 1) for i in range(TBLOCKS)])
        with torch.no_grad():
            self.convs[-1].weight.mul_(0.1)
            self.convs[-1].bias.zero_(); self.convs[-1].bias[3] = -1.0

    @staticmethod
    def up(x, h, w):
        return F.interpolate(x, scale_factor=2, mode='nearest')[:, :, :h, :w]

    def forward(self, x, prev=None, tp=None, hv=None, geo=None):
        from torch.utils.checkpoint import checkpoint
        c = self.convs
        H, W = x.shape[2:]
        e0 = F.relu(c[1](F.relu(c[0](x))))
        d1 = F.relu(c[2](e0))
        t = c[3](d1).permute(0, 2, 3, 1)
        if geo is None:
            geo = {'tg': token_geo(x)}
        toks = []
        for i, b in enumerate(self.blocks):
            toks.append(t)
            xp = None if prev is None else prev[i]
            if self.training and torch.is_grad_enabled():
                t = checkpoint(b, t, xp, tp, hv, geo, use_reentrant=False)
            else:
                t = b(t, xp, tp, hv, geo)
        t = t.permute(0, 3, 1, 2)
        u1 = F.relu(c[4](torch.cat([self.up(t, d1.shape[2], d1.shape[3]), d1], 1)))
        u0 = F.relu(c[5](torch.cat([self.up(u1, H, W), e0], 1)))
        u0 = F.relu(c[6](torch.cat([u0, x], 1)))
        return c[7](u0), toks


def init_state(B, dw, dh, dev, tf):
    st = {'hist': torch.zeros(B, 3, dh, dw, device=dev), 'guide': torch.zeros(B, 4, dh, dw, device=dev)}
    if tf:
        st['feat'] = torch.zeros(B, TFEAT, dh, dw, device=dev); st['toks'] = None; st['tgeo'] = None
    return st


def token_geo(X):
    # per-token (depth, normal) sampled at the token's display pixel (4x, 4y) -> [B,h,w,4]
    return torch.cat([X[:, 10:11] * 10.0, X[:, 6:9]], 1)[:, :, ::4, ::4].permute(0, 2, 3, 1)


def token_valid_frac(X):
    # fraction of the 4x4 display pixels [4x-1, 4x+2]^2 (clamped) around each token whose history is valid (in bounds, same surface)
    v = ((X[:, 17:18] > 0.5) & (X[:, 18:19] < 0.5) & (X[:, 19:20] < 0.5)).float()
    th, tw = -(-X.shape[2] // 4), -(-X.shape[3] // 4)
    v = F.pad(v, (1, 3, 1, 3), mode='replicate')[:, :, :4 * th, :4 * tw]
    return F.avg_pool2d(v, 4)[:, 0]


def step_any(net, cat, jit, st, reset, dw, dh):
    """One recurrent frame for either architecture. Returns (output log-HDR, new state, input features)."""
    if isinstance(net, TNetSR):
        return step_sr(net, cat, jit, st, reset, dw, dh)
    if not isinstance(net, TNet):
        X = prep(cat, jit, st['hist'], st['guide'], reset, dw, dh)
        out = net(X)
        a = torch.sigmoid(out[:, 3:4])
        y = a * X[:, 3:6] + (1 - a) * (X[:, 0:3] + out[:, 0:3])
        return y, {'hist': y, 'guide': torch.cat([X[:, 10:11] * 10.0, X[:, 6:9]], 1), 'alpha': a}, X
    X, pp, inb, ez = prep(cat, jit, st['hist'], st['guide'], reset, dw, dh, feat=st['feat'])
    tp = ((pp[:, :, ::4, ::4] - 0.5) * 0.25).permute(0, 2, 3, 1)
    vf = token_valid_frac(X)
    hv = ((X[:, 17] > 0.5) & (X[:, 18] < 0.5) & (X[:, 19] < 0.5))[:, ::4, ::4] & ((vf >= 0.5) | LEGACY)  # centre + >= half of the 4x4 footprint valid
    tg = token_geo(X)
    prev = None if (reset or st['toks'] is None or st.get('tgeo') is None) else st['toks']
    geo = {'tg': tg, 'tgp': st.get('tgeo'), 'ez': ez[:, 0, ::4, ::4], 'vf': vf}
    out, toks = net(X, prev, tp, hv, geo)
    a = torch.sigmoid(out[:, 3:4])
    y = a * X[:, 3:6] + (1 - a) * (X[:, 0:3] + out[:, 0:3])
    return y, {'hist': y, 'guide': torch.cat([X[:, 10:11] * 10.0, X[:, 6:9]], 1), 'feat': torch.tanh(out[:, 4:4 + TFEAT]), 'toks': toks, 'tgeo': tg, 'alpha': a}, X


def _conv_blob(conv):
    w = conv.weight.detach().cpu().float()
    co, ci = w.shape[:2]
    b = conv.bias.detach().cpu().float()
    pc, pi = -co % 4, -ci % 4  # zero-pad channels to a multiple of 4 (e.g. 45-ch aa head)
    if pc or pi:
        w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, pi, 0, pc)); b = torch.nn.functional.pad(b, (0, pc)); co, ci = co + pc, ci + pi
    w = w.reshape(co // 4, 4, ci // 4, 4, 3, 3).permute(0, 4, 5, 2, 1, 3).contiguous()
    return [w.numpy().reshape(-1), b.numpy().reshape(-1)]


def export_tf(net, path):
    f = lambda t: t.detach().cpu().float().numpy().reshape(-1)
    parts = []
    for conv in net.convs:
        parts += _conv_blob(conv)
    for b in net.blocks:
        rel = np.zeros((THEADS, TREL), np.float32); rel[:] = b.rel.detach().cpu().numpy()
        parts += [f(b.ln1.weight), f(b.ln1.bias), f(b.qkv.weight), f(b.qkv.bias), rel.reshape(-1),
                  f(b.proj.weight), f(b.proj.bias), f(b.ln2.weight), f(b.ln2.bias),
                  f(b.fc1.weight), f(b.fc1.bias), f(b.fc2.weight), f(b.fc2.bias), f(b.hrel), f(b.hw),
                  f(b.wsd), f(b.wsn), f(b.wtd), f(b.wtn), f(b.wtv)]
    np.concatenate(parts).astype(np.float32).tofile(path)

# ---------------------------------------------------------------- transformer-SR (native learned upscaling, DLSS-RR style)
# ---------------------------------------------------------------------------------------------------------------
# Everything heavy runs at RENDER resolution: render-res prep (each render pixel at its own jittered sample position, history /
# features reprojected there) -> stem -> 1/4-res tokens (+ 1/8-res global context) -> 4 windowed temporal attention blocks
# (shifts 0/4/2/6) -> decoder with aligned bilinear upsampling -> learned features resampled to display resolution at the
# jitter-aware position -> light display-res decoder (sees the display-res prep X) -> KPN head: per display pixel softmax
# weights over {reprojected history, net estimate (nearest sample + residual), 3x3 raw render samples around the nearest}.
# Output channels: 0-2 residual, 3 history logit, 4-11 recurrent features, 12 estimate logit, 13-21 sample logits, 22-23 unused.
# ---------------------------------------------------------------------------------------------------------------
SLAYERS = [(32, 16, 1), (16, 16, 1), (16, 32, 2), (32, 64, 2), (64, 64, 2), (64, 64, 1), (128, 64, 1),
           (96, 32, 1), (48, 16, 1), (48, 16, 1), (16, 24, 1)]
# wide full-res head (v4): c9 48->32, extra 32->32 display-res conv, 32->24 output (c11)
SLAYERS_W = SLAYERS[:9] + [(48, 32, 1), (32, 32, 1), (32, 24, 1)]
SSHIFT = [0, 4, 2, 6]
DEEP_LAYERS = [(64, 96, 2), (96, 128, 2), (128, 128, 1), (224, 96, 1), (160, 64, 1)]
SOUT = 24
# v6 "afk": learned-affinity a-trous filter of the albedo-demodulated current frame (single-frame / cold-start smoothness).
# Render-res head (u0 16 ch + render-res X channels 4..19 = 4 float4 planes -> 24 -> 20): 8 affinity features, 5 per-level bandwidths, 5 per-level centre
# logits, 2 unused. 5 cascaded 5x5 levels with dilation 1..16 (reach 62 render px); every level output is remodulated at
# display res and becomes one more KPN candidate (output channels 22..26 of the widened 28-channel display head).
AF_LEV = 5
AF_FEAT = 8
AF_LAYERS = [(32, 24, 1), (24, 20, 1)]
AF_H = (1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16)
AF_ALB_MIN = 0.02
SOUT_A = 28
# --est: extra KPN candidates, 24:27 direct log1p radiance, 27:30 log1p irradiance (x display-res albedo), 30:32 their weight logits
SOUT_E = 32
est_base = lambda afk: SOUT_A if afk else 24  # --est channels start after the afk logits when both are on
# --aa (v9, requires --est): 9 logits (est_base + 8 ..) of a per-display-pixel 3x3 render-sample resampling kernel, added to a
# bilinear-tent prior. The afk levels are remodulated with each sample's own albedo at render res and resampled with it; the
# demod estimate uses the resampled albedo. Lets cold frames place edges between samples (anti-aliasing) instead of
# inheriting the nearest-sample staircase of the point-sampled display albedo.
AA_R = 1  # resampling kernel radius in render samples: 1 = 3x3 (v9), 2 = 5x5 (v10)
AA_SIG = None  # None: bilinear-tent prior (v9); else Gaussian prior with this sigma in render px
AA_N = 9
AA_PEN = None  # set by step_sr: per-pixel kernel-spread shortfall vs. the prior on cold pixels (training regulariser)


AA_EDGE = None  # (sigma across, max sigma along, strength knee): edge-directed anisotropic Gaussian prior (v10)


def set_aa(r, sig=None, edge=None):
    global AA_R, AA_SIG, AA_N, AA_EDGE
    AA_R, AA_SIG, AA_N, AA_EDGE = r, sig, (2 * r + 1) ** 2, edge


def aa_orient(cat):
    # render-res edge orientation from the noise-free guides (log albedo, normal, log depth): smoothed structure tensor ->
    # unit gradient direction (nx, ny) and an edge weight in [0,1] (= strength * anisotropy) [B,3,rh,rw]
    alb = torch.log((cat[:, 3:6] + cat[:, 6:9]).clamp(min=0) + 0.02)
    dep = torch.log(cat[:, 13:14].clamp(1e-3, 1e4))
    g = torch.cat([alb, cat[:, 9:12], 4.0 * dep], 1)
    gp = F.pad(g, (1, 1, 1, 1), mode='replicate')
    gx = ((gp[..., 1:-1, 2:] - gp[..., 1:-1, :-2]) * 0.5).clamp(-1, 1); gy = ((gp[..., 2:, 1:-1] - gp[..., :-2, 1:-1]) * 0.5).clamp(-1, 1)
    J = torch.stack([(gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)], 1)
    J = F.avg_pool2d(F.pad(J, (1, 1, 1, 1), mode='replicate'), 3, 1)
    a, b, c = J[:, 0], J[:, 1], J[:, 2]
    tr = a + c; disc = torch.sqrt(((a - c) * 0.5) ** 2 + b * b + 1e-12)
    th = 0.5 * torch.atan2(2 * b, a - c)
    l1 = tr * 0.5 + disc
    w = (2 * disc / (tr + 1e-6)) * (l1 / (l1 + AA_EDGE[2]))
    return torch.stack([torch.cos(th), torch.sin(th), w], 1)
NO_SAMPLES = False  # diagnosis: drop the 9 raw-sample KPN candidates
# v7 "rf": recurrent filtered history. The learned a-trous filter runs at display res on the albedo-demodulated
# temporal blend A (history + current candidates); its output is both the frame and the next frame's history.
# Display head (48 ch): 0..21 as before, 22..29 affinity features, 30..34 per-level bandwidths, 35..39 per-level
# centre logits, 40..45 level-mix logits (A, F1..F5). Edge stopping also uses the noise-free guides (normal, relative
# depth, albedo) with learned per-level strengths (rfg, log scale). A hidden 9th state channel (not a net input) carries
# the per-pixel accumulated frame count s = n / (n + 1) (warped with the history, 0 on disocclusion); the level-mix
# logits of F1..F5 are shifted by rfb * log(n) (learned per level).
SOUT_R = 48
RF_F, RF_BW, RF_CW, RF_MIX = 22, 30, 35, 40
RF_NMAX = 255.0
RF_G0 = (32.0, 20.0, 20.0)  # initial normal / depth / albedo edge-stopping strengths


def af_filter(L, a):
    # L [B,3,H,W] linear demodulated radiance, a [B,20,H,W] affinity head -> list of AF_LEV filtered images (edge clamp)
    # (the 25 taps of a level are gathered with unfold: ~3x faster than a per-tap loop, mirrors dn.hlsl DnAfLevel)
    f = a[:, 0:AF_FEAT]; bw = F.softplus(a[:, AF_FEAT:AF_FEAT + AF_LEV]); cw = a[:, AF_FEAT + AF_LEV:AF_FEAT + 2 * AF_LEV].clamp(-6, 6)
    B, _, H, W = L.shape
    h = torch.tensor(AF_H, device=L.device, dtype=L.dtype); k2 = (h.view(5, 1) * h.view(1, 5)).reshape(1, 25, 1, 1)
    ctr = torch.zeros(1, 25, 1, 1, device=L.device, dtype=L.dtype); ctr[0, 12] = 1
    def level(x, f, b, c, d):
        fp = F.unfold(F.pad(f, (2 * d,) * 4, mode='replicate'), 5, dilation=d).view(B, AF_FEAT, 25, H, W)
        xp = F.unfold(F.pad(x, (2 * d,) * 4, mode='replicate'), 5, dilation=d).view(B, 3, 25, H, W)
        w = k2 * torch.exp(-b * ((fp - f.unsqueeze(2)) ** 2).sum(1) + ctr * c)
        return (w.unsqueeze(1) * xp).sum(2) / w.sum(1, keepdim=True)
    # training: each level is checkpointed on its own, so a backward recompute holds one level's 25-tap intermediates, not all five
    ck = torch.is_grad_enabled() and a.requires_grad
    if ck: from torch.utils.checkpoint import checkpoint
    outs = []; x = L
    for l in range(AF_LEV):
        args_ = (x, f, bw[:, l:l + 1], cw[:, l:l + 1], 1 << l)
        x = checkpoint(level, *args_, use_reentrant=False) if ck else level(*args_)
        outs.append(x)
    return outs


def rf_filter(L, a, g, gp):
    # L [B,3,H,W] demodulated blend, a [B,18,H,W] (8 features, 5 bandwidths, 5 centre logits), g [B,7,H,W] guides
    # (normal, depth, albedo), gp [3,AF_LEV] log edge-stopping strengths -> list of AF_LEV cascaded levels
    f = a[:, 0:AF_FEAT]; bw = F.softplus(a[:, AF_FEAT:AF_FEAT + AF_LEV]); cw = a[:, AF_FEAT + AF_LEV:AF_FEAT + 2 * AF_LEV].clamp(-6, 6)
    gs = gp.exp()
    B, _, H, W = L.shape
    h = torch.tensor(AF_H, device=L.device, dtype=L.dtype); k2 = (h.view(5, 1) * h.view(1, 5)).reshape(1, 25, 1, 1)
    ctr = torch.zeros(1, 25, 1, 1, device=L.device, dtype=L.dtype); ctr[0, 12] = 1
    def level(x, f, g, b, c, gl, d):
        un = lambda t: F.unfold(F.pad(t, (2 * d,) * 4, mode='replicate'), 5, dilation=d).view(B, t.shape[1], 25, H, W)
        fp = un(f); gq = un(g); xp = un(x)
        e = b * ((fp - f.unsqueeze(2)) ** 2).sum(1)
        e = e + gl[0] * (1 - (gq[:, 0:3] * g[:, 0:3].unsqueeze(2)).sum(1))
        e = e + gl[1] * (gq[:, 3] - g[:, 3:4]).abs() / (g[:, 3:4].clamp(min=1e-3) * d)
        e = e + gl[2] * ((gq[:, 4:7] - g[:, 4:7].unsqueeze(2)) ** 2).sum(1)
        w = k2 * torch.exp(-e + ctr * c)
        return (w.unsqueeze(1) * xp).sum(2) / w.sum(1, keepdim=True)
    ck = torch.is_grad_enabled() and (a.requires_grad or L.requires_grad)
    if ck: from torch.utils.checkpoint import checkpoint
    outs = []; x = L
    for l in range(AF_LEV):
        args_ = (x, f, g, bw[:, l:l + 1], cw[:, l:l + 1], gs[:, l], 1 << l)
        x = checkpoint(level, *args_, use_reentrant=False) if ck else level(*args_)
        outs.append(x)
    return outs


def up2(x, h, w):
    # aligned 2x bilinear upsampling for a stride-2 / pad-1 conv pyramid: fine pixel j sits at coarse coordinate j/2 (edge replicate)
    xp = F.pad(x, (0, 1, 0, 1), mode='replicate')
    a = xp[..., :-1, :-1]; b = xp[..., :-1, 1:]; c = xp[..., 1:, :-1]; d = xp[..., 1:, 1:]
    top = torch.stack([a, 0.5 * (a + b)], -1).flatten(-2)
    bot = torch.stack([0.5 * (a + c), 0.25 * (a + b + c + d)], -1).flatten(-2)
    return torch.stack([top, bot], -2).flatten(-3, -2)[..., :h, :w]


def sr_grid(jit, rw, rh, dw, dh):
    # display pixel centre -> continuous render index coordinate (sample i sits at i + 0.5 + jit), as a grid_sample grid (border clamp)
    B = jit.shape[0]; dev = jit.device
    u = (torch.arange(dw, device=dev, dtype=torch.float32) + 0.5).view(1, 1, dw) * (rw / dw) - jit[:, 0].view(B, 1, 1) - 0.5
    v = (torch.arange(dh, device=dev, dtype=torch.float32) + 0.5).view(1, dh, 1) * (rh / dh) - jit[:, 1].view(B, 1, 1) - 0.5
    gx = (u + 0.5) / rw * 2 - 1; gy = (v + 0.5) / rh * 2 - 1
    return torch.stack([gx.expand(B, dh, dw), gy.expand(B, dh, dw)], -1)


class TNetSR(nn.Module):
    def __init__(self, wide=True, afk=False, rf=False, deep=False, est=False, aa=False):
        super().__init__()
        assert est or not aa
        self.wide = wide; self.afk = afk; self.rf = rf; self.deep = deep; self.est = est; self.aa = aa
        if deep:  # 1/8 -> 1/16 -> 1/32 and back (U-Net), added residually to the 1/8 global branch
            self.dp = nn.ModuleList([nn.Conv2d(ci, co, 3, stride=s, padding=1) for ci, co, s in DEEP_LAYERS])
            with torch.no_grad(): self.dp[-1].weight.mul_(0.1); self.dp[-1].bias.zero_()
        lay = list(SLAYERS_W if wide else SLAYERS)
        if afk: lay[-1] = (lay[-1][0], SOUT_A, 1)
        if rf: lay[-1] = (lay[-1][0], SOUT_R, 1)
        if est: lay[-1] = (lay[-1][0], est_base(afk) + 8 + (AA_N if aa else 0), 1)
        self.convs = nn.ModuleList([nn.Conv2d(ci, co, 3, stride=s, padding=1) for ci, co, s in lay])
        self.blocks = nn.ModuleList([TfBlock(False) for _ in range(TBLOCKS)])
        for b, s in zip(self.blocks, SSHIFT): b.off = s
        with torch.no_grad():
            c = self.convs[-1]; c.weight.mul_(0.1); c.bias.zero_(); c.bias[3] = -1.0; c.bias[13:22] = -6.0
            c.weight[13:].zero_()
            if afk: c.bias[22:22 + AF_LEV] = -2.0
            if est: e0 = est_base(afk); c.bias[e0 + 6:e0 + 8] = -3.0
            if aa: c.weight[est_base(afk) + 8:].zero_(); c.bias[est_base(afk) + 8:] = 0  # start from the bilinear prior
            if rf: c.weight[22:].zero_(); c.bias[22:] = 0; c.bias[RF_MIX + 1:RF_MIX + 1 + AF_LEV] = -4.0
        if rf:
            self.rfg = nn.Parameter(torch.tensor(RF_G0).log().view(3, 1).repeat(1, AF_LEV))
            self.rfb = nn.Parameter(torch.zeros(AF_LEV))
        if afk:
            self.af = nn.ModuleList([nn.Conv2d(ci, co, 3, stride=s, padding=1) for ci, co, s in AF_LAYERS])
            with torch.no_grad():
                a = self.af[-1]; a.weight.mul_(0.1); a.bias.zero_()

    def afk_from(self, sd):
        # warm start from a (wide) TNetSR checkpoint: everything copied, the display head widened 24 -> 28 with the new
        # filter-candidate logits starting from a constant (they only take weight as the affinity filter becomes useful)
        own = self.state_dict()
        for k in own:
            if k in sd and own[k].shape == sd[k].shape: own[k] = sd[k].clone()
        n = len(self.convs) - 1
        w = own[f'convs.{n}.weight']; b = own[f'convs.{n}.bias']
        w[:22] = sd[f'convs.{n}.weight'][:22]; b[:22] = sd[f'convs.{n}.bias'][:22]; w[22:] = 0; b[22:] = 0; b[22:22 + AF_LEV] = -2.0
        self.load_state_dict(own)

    def rf_from(self, sd):
        # warm start v7 from a wide TNetSR checkpoint: rows 0..21 of the display head copied, the filter starts nearly off
        # (level-mix logits -4 vs 0 for the unfiltered blend), so the initial function is close to the warm start
        own = self.state_dict()
        for k in own:
            if k in sd and own[k].shape == sd[k].shape: own[k] = sd[k].clone()
        n = len(self.convs) - 1
        w = own[f'convs.{n}.weight']; b = own[f'convs.{n}.bias']
        w[:22] = sd[f'convs.{n}.weight'][:22]; b[:22] = sd[f'convs.{n}.bias'][:22]; w[22:] = 0; b[22:] = 0
        b[RF_MIX + 1:RF_MIX + 1 + AF_LEV] = -4.0
        self.load_state_dict(own)

    def from_v3(self, sd):
        # warm start from a TNet (v3) checkpoint: stem / blocks / decoder copied, global branch identity-initialised (contributes 0)
        own = self.state_dict()
        m = {0: 0, 1: 1, 2: 2, 3: 3, 7: 4, 8: 5, 9: 6}
        for k in own:
            if k.startswith('blocks.') and k in sd: own[k] = sd[k].clone()
        for a, b in m.items():
            own[f'convs.{a}.weight'] = sd[f'convs.{b}.weight'].clone(); own[f'convs.{a}.bias'] = sd[f'convs.{b}.bias'].clone()
        w = torch.zeros_like(own['convs.6.weight']); w[:, 64:, 1, 1] = torch.eye(64); own['convs.6.weight'] = w; own['convs.6.bias'].zero_()
        w = own['convs.10.weight'].clone(); bb = own['convs.10.bias'].clone()
        w[:12] = sd['convs.7.weight']; bb[:12] = sd['convs.7.bias']; w[12:] = 0; bb[12] = 0; bb[13:22] = -6.0; bb[22:] = 0
        own['convs.10.weight'] = w; own['convs.10.bias'] = bb
        self.load_state_dict(own)

    def widen_from(self, sd):
        # warm start the wide head from a narrow TNetSR checkpoint, function-preserving: new c9 outputs 16..31 are ignored by the
        # identity-initialised c10 (relu(relu(x)) = relu(x)) and c11 reads only the first 16 channels, so the output is unchanged
        own = self.state_dict()
        for k in own:
            if k.startswith('blocks.') or (k.startswith('convs.') and int(k.split('.')[1]) <= 8): own[k] = sd[k].clone()
        own['convs.9.weight'][:16] = sd['convs.9.weight']; own['convs.9.bias'][:16] = sd['convs.9.bias']
        w = torch.zeros_like(own['convs.10.weight'])
        for i in range(16): w[i, i, 1, 1] = 1.0
        own['convs.10.weight'] = w; own['convs.10.bias'].zero_()
        w = torch.zeros_like(own['convs.11.weight']); w[:, :16] = sd['convs.10.weight']
        own['convs.11.weight'] = w; own['convs.11.bias'] = sd['convs.10.bias'].clone()
        self.load_state_dict(own)

    def _enc(self, xr):
        c = self.convs
        e0 = F.relu(c[1](F.relu(c[0](xr))))
        d1 = F.relu(c[2](e0))
        t0 = c[3](d1)
        g = F.relu(c[5](F.relu(c[4](t0))))
        if self.deep:
            d = self.dp; g16 = F.relu(d[0](g)); g32 = F.relu(d[2](F.relu(d[1](g16))))
            g16 = F.relu(d[3](torch.cat([up2(g32, g16.shape[2], g16.shape[3]), g16], 1)))
            g = F.relu(g + d[4](torch.cat([up2(g16, g.shape[2], g.shape[3]), g], 1)))
        return e0, d1, c[6](torch.cat([up2(g, t0.shape[2], t0.shape[3]), t0], 1))

    def _dec(self, t, d1, e0, grid, xd):
        c = self.convs
        u1 = F.relu(c[7](torch.cat([up2(t, d1.shape[2], d1.shape[3]), d1], 1)))
        u0 = F.relu(c[8](torch.cat([up2(u1, e0.shape[2], e0.shape[3]), e0], 1)))
        ud = F.grid_sample(u0, grid, mode='bilinear', padding_mode='border', align_corners=False)
        z = F.relu(c[9](torch.cat([ud, xd], 1)))
        if self.wide: z = F.relu(c[10](z))
        return c[-1](z), u0

    def _af(self, u0, xr):
        return self.af[1](F.relu(self.af[0](torch.cat([u0, xr[:, 4:20]], 1))))

    def forward(self, xr, xd, grid, prev=None, tp=None, hv=None, geo=None):
        from torch.utils.checkpoint import checkpoint
        ck = self.training and torch.is_grad_enabled()  # BPTT over up to 32 frames: recompute activations in backward to stay in VRAM
        run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if ck else (lambda f, *a: f(*a))
        e0, d1, t = run(self._enc, xr)
        t = t.permute(0, 2, 3, 1)
        toks = []
        for i, b in enumerate(self.blocks):
            toks.append(t)
            xp = None if prev is None else prev[i]
            t = run(b, t, xp, tp, hv, geo)
        t = t.permute(0, 3, 1, 2)
        out, u0 = run(self._dec, t, d1, e0, grid, xd)
        if self.afk:
            self.aff = run(self._af, u0, xr)
        return out, toks


def kpn_samples(cat, jit, dw, dh):
    # log1p colour of the 3x3 render samples around the sample nearest to every display pixel (clamped) -> list of 9 [B,3,dh,dw]
    B, _, rh, rw = cat.shape; dev = cat.device
    ux = (torch.arange(dw, device=dev, dtype=torch.float32) + 0.5).view(1, 1, dw) * (rw / dw) - jit[:, 0].view(B, 1, 1)
    uy = (torch.arange(dh, device=dev, dtype=torch.float32) + 0.5).view(1, dh, 1) * (rh / dh) - jit[:, 1].view(B, 1, 1)
    ix = torch.floor(ux).clamp(0, rw - 1).long().expand(B, dh, dw); iy = torch.floor(uy).clamp(0, rh - 1).long().expand(B, dh, dw)
    cl = torch.log1p(cat[:, 0:3].clamp(min=0)).reshape(B, 3, -1)
    return [_gather(cl, (iy + dy).clamp(0, rh - 1) * rw + (ix + dx).clamp(0, rw - 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def aa_taps(jit, rw, rh, dw, dh, cat=None):
    # (2R+1)^2 render samples around the one nearest to each display pixel: gather indices (N x [B,dh,dw]), the log prior
    # [B,N,dh,dw] (bilinear tent, or a Gaussian of AA_SIG render px) and the squared sample-to-pixel-centre distance [B,N,dh,dw]
    B = jit.shape[0]; dev = jit.device
    ux = ((torch.arange(dw, device=dev, dtype=torch.float32) + 0.5).view(1, 1, dw) * (rw / dw) - jit[:, 0].view(B, 1, 1)).expand(B, dh, dw)
    uy = ((torch.arange(dh, device=dev, dtype=torch.float32) + 0.5).view(1, dh, 1) * (rh / dh) - jit[:, 1].view(B, 1, 1)).expand(B, dh, dw)
    ix = torch.floor(ux).clamp(0, rw - 1); iy = torch.floor(uy).clamp(0, rh - 1)
    idx = []; pr = []; d2 = []; da = []
    if AA_EDGE is not None:
        ori = _gather(aa_orient(cat).reshape(B, 3, -1), (iy.long() * rw + ix.long()))
        nx, ny, ew = ori[:, 0], ori[:, 1], ori[:, 2]
        sa = AA_EDGE[0]; sb = sa + (AA_EDGE[1] - sa) * ew; aa_taps.ew = ew[:, None]
    for dy in range(-AA_R, AA_R + 1):
        for dx in range(-AA_R, AA_R + 1):
            sx = (ix + dx).clamp(0, rw - 1); sy = (iy + dy).clamp(0, rh - 1)
            idx.append(sy.long() * rw + sx.long())
            ox = sx + 0.5 - ux; oy = sy + 0.5 - uy; d2.append(ox * ox + oy * oy)
            if AA_EDGE is not None:
                a_ = ox * nx + oy * ny; b_ = -ox * ny + oy * nx; da.append(b_ * b_)
                pr.append(-a_ * a_ / (2 * sa * sa) - b_ * b_ / (2 * sb * sb))
            elif AA_SIG is None:
                pr.append(torch.log((1 - ox.abs()).clamp(min=0) * (1 - oy.abs()).clamp(min=0) + 1e-4))
            else:
                pr.append(-d2[-1] / (2 * AA_SIG * AA_SIG))
    aa_taps.d2 = torch.stack(da if da else d2, 1)  # spread measure for the regulariser: along-edge distance^2 for the edge prior
    return idx, torch.stack(pr, 1)


def aa_resample(x, idx, K):
    # x [B,C,rh,rw] render-res, K [B,N,dh,dw] normalised kernel -> [B,C,dh,dw]
    xf = x.reshape(x.shape[0], x.shape[1], -1)
    return sum(K[:, k:k + 1] * _gather(xf, i) for k, i in enumerate(idx))


def step_sr(net, cat, jit, st, reset, dw, dh):
    B, _, rh, rw = cat.shape; dev = cat.device
    hl = getattr(net, 'rf', False)
    if hl and st['feat'].shape[1] == TFEAT:  # v7: a hidden 9th state channel carries the frame count (warped with the features, not a net input)
        st = dict(st, feat=torch.cat([st['feat'], torch.zeros_like(st['feat'][:, :1])], 1))
    XR, mvr, _, ezr = prep(cat, jit, st['hist'], st['guide'], reset, dw, dh, feat=st['feat'], rmode=True, hard_last=hl)
    XD, _, _, _ = prep(cat, jit, st['hist'], st['guide'], reset, dw, dh, feat=st['feat'], hard_last=hl)  # last: sets LAST_DIS at display res
    if hl:
        cw = XD[:, 24 + TFEAT:]; XR = XR[:, :24 + TFEAT]; XD = XD[:, :24 + TFEAT]
    m = mvr[:, :, ::4, ::4]
    th, tw = m.shape[2:]
    gx = (torch.arange(tw, device=dev, dtype=torch.float32) * 4).view(1, 1, tw); gy = (torch.arange(th, device=dev, dtype=torch.float32) * 4).view(1, th, 1)
    tp = torch.stack([(gx + m[:, 0]) * 0.25, (gy + m[:, 1]) * 0.25], -1)
    vf = token_valid_frac(XR)
    hv = ((XR[:, 17] > 0.5) & (XR[:, 18] < 0.5) & (XR[:, 19] < 0.5))[:, ::4, ::4] & (vf >= 0.5)
    tg = token_geo(XR)
    prev = None if (reset or st['toks'] is None or st.get('tgeo') is None) else st['toks']
    geo = {'tg': tg, 'tgp': st.get('tgeo'), 'ez': ezr[:, 0, ::4, ::4], 'vf': vf}
    out, toks = net(XR, XD, sr_grid(jit, rw, rh, dw, dh), prev, tp, hv, geo)
    if getattr(net, 'rf', False):
        return _step_rf(net, out, toks, tg, cat, jit, XD, cw, dw, dh)
    extra = []
    if net.afk:
        def filt(aff, cat, XD, jit, K=None, aidx=None):
            alb = (cat[:, 3:6] + cat[:, 6:9]).clamp(min=AF_ALB_MIN)
            lv = af_filter(cat[:, 0:3].clamp(min=0) / alb, aff)
            if K is not None:
                return tuple(torch.log1p(aa_resample(x * alb, aidx, K).clamp(min=0)) for x in lv)
            g = sr_grid(jit, rw, rh, dw, dh); ad = (XD[:, 11:14] + XD[:, 14:17]).clamp(min=AF_ALB_MIN)
            return tuple(torch.log1p((F.grid_sample(x, g, mode='bilinear', padding_mode='border', align_corners=False) * ad).clamp(min=0)) for x in lv)
        extra = [net.aff]  # filtered inside kpn: under checkpointing only the 20-ch affinity map is kept per frame, the candidates are recomputed
        net.aff = None
    want_pen = getattr(net, 'aa', False) and (AA_SIG is not None or AA_EDGE is not None) and torch.is_grad_enabled()
    def kpn(out, XD, *ex):
        # the (2R+1)^2 taps / prior / kernel are built in here so that under checkpointing they are recomputed, not stored per frame
        K = None; aidx = None; pen = out.new_zeros(())
        if getattr(net, 'aa', False):
            aidx, aprior = aa_taps(jit, rw, rh, dw, dh, cat)
            a0 = est_base(net.afk) + 8
            K = (aprior + out[:, a0:a0 + AA_N]).softmax(1)
            if want_pen:  # cold pixels: along detected edges the kernel may reshape but not get narrower than the prior
                cold = 1 - ((XD[:, 17:18] > 0.5) & (XD[:, 18:19] < 0.5) & (XD[:, 19:20] < 0.5)).float()
                sp = (K * aa_taps.d2).sum(1, keepdim=True); sp0 = (aprior.softmax(1) * aa_taps.d2).sum(1, keepdim=True)
                pen = ((sp0 - sp).clamp(min=0) * cold * (aa_taps.ew if AA_EDGE is not None else 1.0)).mean()
        if ex: ex = filt(ex[0], cat, XD, jit, K, aidx)
        src = [XD[:, 3:6], XD[:, 0:3] + out[:, 0:3]] + kpn_samples(cat, jit, dw, dh) + list(ex)
        if net.est:
            alb = (XD[:, 11:14] + XD[:, 14:17]).clamp(min=AF_ALB_MIN)
            if K is not None: alb = aa_resample((cat[:, 3:6] + cat[:, 6:9]).clamp(min=AF_ALB_MIN), aidx, K)
            e0 = est_base(net.afk)
            src += [out[:, e0:e0 + 3], torch.log1p((alb * torch.expm1(out[:, e0 + 3:e0 + 6].clamp(max=12))).clamp(min=0))]
        w = torch.cat([out[:, 3:4], out[:, 12:22]] + ([out[:, 22:22 + AF_LEV]] if ex else []) + ([out[:, e0 + 6:e0 + 8]] if net.est else []), 1)
        if NO_SAMPLES == 'cold':  # raw samples only where the pixel has valid same-surface history (no speckle on cold / disoccluded pixels)
            hvd = ((XD[:, 17:18] > 0.5) & (XD[:, 18:19] < 0.5) & (XD[:, 19:20] < 0.5)).float()
            w = torch.cat([w[:, :2], w[:, 2:11] - 1e4 * (1 - hvd), w[:, 11:]], 1)
        elif NO_SAMPLES: w = torch.cat([w[:, :2], w[:, 2:11] - 1e4, w[:, 11:]], 1)
        w = w.softmax(1)
        return sum(w[:, k:k + 1] * s for k, s in enumerate(src)), w[:, 0:1], pen
    global AA_PEN
    if net.training and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        y, a, pen = checkpoint(kpn, out, XD, *extra, use_reentrant=False)
    else:
        y, a, pen = kpn(out, XD, *extra)
    AA_PEN = pen if want_pen else None
    return y, {'hist': y, 'guide': torch.cat([XD[:, 10:11] * 10.0, XD[:, 6:9]], 1), 'feat': torch.tanh(out[:, 4:4 + TFEAT]), 'toks': toks, 'tgeo': tg, 'alpha': a}, XD


def rf_count(cw):
    # accumulated frame count n after this frame from the warped hidden state s = n / (n + 1) (0 = no history) -> (n, s)
    sw = cw.clamp(0, RF_NMAX / (RF_NMAX + 1))
    n = (sw / (1 - sw) + 1).clamp(max=RF_NMAX)
    return n, n / (n + 1)


def _step_rf(net, out, toks, tg, cat, jit, XD, cw, dw, dh):
    n, sc = rf_count(cw)
    B, _, rh, rw = cat.shape
    def kpn(out, XD, ln):
        src = [XD[:, 3:6], XD[:, 0:3] + out[:, 0:3]] + kpn_samples(cat, jit, dw, dh)
        w = torch.cat([out[:, 3:4], out[:, 12:22]], 1).softmax(1)
        A = sum(w[:, k:k + 1] * s for k, s in enumerate(src))
        alb = (XD[:, 11:14] + XD[:, 14:17]).clamp(min=AF_ALB_MIN)
        L = torch.expm1(A).clamp(min=0) / alb
        g = torch.cat([XD[:, 6:9], XD[:, 10:11], XD[:, 11:14] + XD[:, 14:17]], 1)
        lv = rf_filter(L, out[:, RF_F:RF_MIX], g, net.rfg)
        ml = out[:, RF_MIX:RF_MIX + 1 + AF_LEV]  # level-mix logits, the filtered levels shifted by a learned multiple of log(frame count)
        m = torch.cat([ml[:, :1], ml[:, 1:] + net.rfb.view(1, AF_LEV, 1, 1) * ln], 1).softmax(1)
        Fd = m[:, 0:1] * L + sum(m[:, k + 1:k + 2] * x for k, x in enumerate(lv))
        return torch.log1p(Fd * alb), w[:, 0:1]
    if net.training and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        y, a = checkpoint(kpn, out, XD, torch.log(n), use_reentrant=False)
    else:
        y, a = kpn(out, XD, torch.log(n))
    feat = torch.cat([torch.tanh(out[:, 4:4 + TFEAT]), sc], 1)
    return y, {'hist': y, 'guide': torch.cat([XD[:, 10:11] * 10.0, XD[:, 6:9]], 1), 'feat': feat, 'toks': toks, 'tgeo': tg, 'alpha': a}, XD


def tfsr_for(sd):
    no = sd['convs.11.weight'].shape[0] if 'convs.11.weight' in sd else 0; eb = est_base('af.0.weight' in sd)
    na = no - eb - 8
    if na == 25: set_aa(2, AA_SIG, AA_EDGE if AA_EDGE is not None else (0.4, 1.2, 0.01))
    elif na == 9: set_aa(1, None)
    return TNetSR(wide='convs.11.weight' in sd, afk='af.0.weight' in sd, rf='rfg' in sd, deep='dp.0.weight' in sd, est=no in (eb + 8, eb + 8 + 9, eb + 8 + 25), aa=na in (9, 25))


def export_tfsr(net, path):
    export_tf(net, path)  # same format: conv blobs (11 layers) followed by the 4 transformer blocks
    if net.afk:  # v6: the affinity-head convs are appended after the transformer blocks
        with open(path, 'ab') as fo:
            np.concatenate([p for c in net.af for p in _conv_blob(c)]).astype(np.float32).tofile(fo)
    if getattr(net, 'rf', False):  # v7: the 3 x AF_LEV edge-stopping strengths (already exponentiated) follow the transformer blocks
        with open(path, 'ab') as fo:
            net.rfg.detach().exp().cpu().numpy().astype(np.float32).reshape(-1).tofile(fo)
            net.rfb.detach().cpu().numpy().astype(np.float32).reshape(-1).tofile(fo)  # then the AF_LEV log-count mix slopes
