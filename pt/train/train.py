import argparse, glob, os, random, threading, queue, time, math
import numpy as np
import torch
import torch.nn.functional as F
from denoiser import *

_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)

p = argparse.ArgumentParser()
p.add_argument('--data', default=os.path.join(_PT, 'data'))
p.add_argument('--val', default=os.path.join(_PT, 'val'))
p.add_argument('--arch', default='conv', choices=['conv', 'tf', 'tfsr'])
p.add_argument('--out', default=None)
p.add_argument('--ckpt', default=None)
p.add_argument('--steps', type=int, default=6000)
p.add_argument('--eval-every', type=int, default=1000)
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--resume', action='store_true')
p.add_argument('--eval-only', action='store_true')
p.add_argument('--eval-dn', action='store_true', help='with --eval-only: score the renderer output s*_x*_dn.bin (e.g. DLSS-RR from --dump-verify --denoiser dlss) instead of the network')
p.add_argument('--fq8', default=None, help='int8 calibration file: evaluate with fake-quantized int8 convs')
p.add_argument('--rcas', type=float, default=None, help='eval: apply RCAS post-sharpening (sharpness in stops, 0 = strongest) to the output before metrics')
p.add_argument('--tw', type=float, default=1.0, help='weight of temporal-coherence loss')
p.add_argument('--data-fast', default=os.path.join(_PT, 'data_fast'))
p.add_argument('--val-fast', default=os.path.join(_PT, 'val_fast'))
p.add_argument('--fast-frac', type=float, default=0.3, help='fraction of batches drawn from fast-motion sequences')
p.add_argument('--mw', type=float, default=2.0, help='weight of the extra loss on disoccluded / moving-edge pixels (anti-ghosting)')
p.add_argument('--init', default=None, help='warm-start weights (zero-extends added input channels)')
p.add_argument('--fix', type=int, default=0, help='inference history fixes (bit0 4-tap same-surface history, bit1 speed-adaptive clip)')
p.add_argument('--legacy', action='store_true', help='evaluate a pre-A/C/D checkpoint (v3 behaviour)')
p.add_argument('--gw', type=float, default=0.0, help='weight of the image-gradient (edge sharpness) loss in tonemapped space')
p.add_argument('--aa-r', type=int, default=1, help='--aa kernel radius in render samples (1 = 3x3, 2 = 5x5)')
p.add_argument('--aa-sig', type=float, default=None, help='--aa Gaussian prior sigma in render px (default: bilinear tent)')
p.add_argument('--aa-edge', type=str, default=None, help='--aa edge-directed prior: sigma across, max sigma along, strength knee (e.g. 0.4,1.2,0.01)')
p.add_argument('--aa-reset', action='store_true', help='after --init, reset the --aa kernel logits to the prior')
p.add_argument('--aaw', type=float, default=0.0, help='penalty on the --aa kernel getting narrower than its prior on cold pixels')
p.add_argument('--cl2', type=float, default=0.0, help='squared tonemapped error on reference edges for cold frames t<4 (prefers a soft edge over a guessed staircase)')
p.add_argument('--gw-cold', type=float, default=1.0, help='multiplier of --gw on cold frames t<4')
p.add_argument('--ew', type=float, default=0.0, help='weight of the edge-weighted L1 loss (tonemapped error on reference edges)')
p.add_argument('--warm', type=int, default=0, help='max no-grad warm-up frames before the BPTT window (truncated BPTT from a converged history)')
p.add_argument('--data-spec', default=os.path.join(_PT, 'data_spec') + ',' + os.path.join(_PT, 'data_spec_fast'), help='comma-separated sphere-focused (glossy / mirror reflection) datasets')
p.add_argument('--val-spec', default=os.path.join(_PT, 'val_spec'))
p.add_argument('--spec-frac', type=float, default=0.0, help='fraction of batches drawn from the sphere-focused sequences')
p.add_argument('--sw', type=float, default=0.0, help='weight of the extra loss on metal (specular-only) pixels')
p.add_argument('--ms', action='store_true', help='overlapping randomly-offset multi-scale (4..32 px) low-frequency error loss instead of the grid-aligned 4/16 one')
p.add_argument('--narrow', action='store_true', help='tfsr: original 16-channel display-res head (v3-SR) instead of the wide 32-channel one')
p.add_argument('--cold-p', type=float, default=None, help='probability of a cold-start window (history reset at the first frame)')
p.add_argument('--cw', type=float, default=0.0, help='cold-start loss boost: frame t < 8 after a reset is weighted 1 + cw * (1 - t / 8)')
p.add_argument('--data-long', default='', help='comma-separated long static-camera datasets (dump_static.py: one converged reference per sequence)')
p.add_argument('--val-long', default='', help='long static-camera validation set (reports the low-frequency temporal wobble)')
p.add_argument('--long-frac', type=float, default=0.0, help='fraction of batches drawn from the long static sequences (long no-grad warm-up, then a BPTT window)')
p.add_argument('--short-b', type=int, default=4, help='batch of the 12-frame short windows (the 20%% long-window batches use 2 x --short-long-t)')
p.add_argument('--short-long-t', type=int, default=24)
p.add_argument('--long-t', type=int, default=32, help='BPTT window of the long static batches')
p.add_argument('--lw', type=float, default=0.0, help='weight of the multi-lag (4 / 16 frames) low-frequency stability loss on static sequences')
p.add_argument('--static-avg-ref', action='store_true', help='static sequences with per-frame references train against their temporal mean (sqrt(T) less reference noise)')
p.add_argument('--in-clamp', type=float, default=None, help='cap the noisy input max channel per sample (renderer --tfsr-clamp; 16 matches the --ref-clamp of the references)')
p.add_argument('--save-frames', default=None, help='eval-only: write PNGs of the last and middle frame of every validation sequence into this directory')
p.add_argument('--lfw', type=float, default=0.0, help='weight of the wide (16..64 px) single-frame low-frequency error loss (large blotches on flat surfaces)')
p.add_argument('--dkw', type=float, default=0.0, help='weight of the dark-speckle loss (output locally darker than the reference after a 5x5 high-pass)')
p.add_argument('--anchor-ckpt', default=None, help='static distillation anchor: frozen checkpoint whose output on the static batches must not drift (default: the --init warm start)')
p.add_argument('--anchor-w', type=float, default=0.0, help='weight of the distillation penalty against the anchor on static batches (0 = off)')
p.add_argument('--anchor-band', type=int, default=0, help='anchor band: box low-pass (px) applied to both outputs before the penalty, 0 = full band')
p.add_argument('--afk', action='store_true', help='tfsr v6: learned-affinity a-trous filter of the albedo-demodulated frame as extra KPN candidates')
p.add_argument('--rf', action='store_true', help='tfsr v7: recurrent filtered history (learned display-res a-trous filter of the temporal blend, fed back as history)')
p.add_argument('--single', action='store_true', help='single-frame training: every item is one cold frame (no history) drawn at random from all sequences')
p.add_argument('--sb', type=int, default=16, help='--single batch size')
p.add_argument('--eval-reset', action='store_true', help='eval: reset the history at every frame (single-frame quality)')
p.add_argument('--est', action='store_true', help='tfsr: direct + albedo-demodulated candidates in the KPN')
p.add_argument('--no-samples', action='store_true', help='tfsr: no raw-sample KPN candidates')
p.add_argument('--aa', action='store_true', help='tfsr (with --est): learned 3x3 render-sample resampling kernel for the remodulated candidates (cold-frame anti-aliasing)')
p.add_argument('--cew', type=float, default=0.0, help='cold-frame (t < 4 after a reset) edge-gradient loss weight on dilated reference edges (staircase / aliasing)')
p.add_argument('--cold-no-samples', action='store_true', help='tfsr: raw-sample KPN candidates only on pixels with valid history')
p.add_argument('--deep', action='store_true', help='tfsr: extra 1/16 + 1/32 pyramid levels under the 1/8 global branch (large receptive field)')
p.add_argument('--new-lr-mult', type=float, default=1.0, help='learning-rate multiplier for the affinity head and the display output conv')
args = p.parse_args()
import denoiser; denoiser.FIX = args.fix; denoiser.LEGACY = args.legacy; denoiser.IN_CLAMP = args.in_clamp; denoiser.NO_SAMPLES = 'cold' if args.cold_no_samples else args.no_samples; denoiser.set_aa(args.aa_r, args.aa_sig, tuple(float(x) for x in args.aa_edge.split(',')) if args.aa_edge else None)
if args.out is None: args.out = {'conv': os.path.join(_PT, 'bin', 'denoiser.bin'), 'tf': os.path.join(_PT, 'bin', 'denoiser_tf.bin'), 'tfsr': os.path.join(_PT, 'bin', 'denoiser_tfsr.bin')}[args.arch]
if args.ckpt is None: args.ckpt = {'conv': os.path.join(_HERE, 'ckpt.pt'), 'tf': os.path.join(_HERE, 'ckpt_tf.pt'), 'tfsr': os.path.join(_HERE, 'ckpt_tfsr.pt')}[args.arch]
export_fn = {'conv': export, 'tf': export_tf, 'tfsr': export_tfsr}[args.arch]

dev = 'cuda'
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def load_set(d):
    # d: comma-separated dataset dirs; sequences are found recursively (multi-scene dumps: one sub-dir per job, used once it has a 'done' marker)
    files = []
    for root in [x for x in d.split(',') if x]:
        for f in glob.glob(os.path.join(root, '**', 's*_x*.bin'), recursive=True):
            sub = os.path.dirname(f)
            if f.endswith('_dn.bin') or f.endswith('_pool.bin'): continue
            if os.path.normcase(os.path.abspath(sub)) != os.path.normcase(os.path.abspath(root)) and not os.path.exists(os.path.join(sub, 'done')): continue
            files.append(f)
    seqs = [Seq(f) for f in sorted(files)]
    avg = {}
    for s in seqs:
        mvs = [float(np.abs(s.frame(f)[1][14:16]).mean()) for f in sorted({min(6, s.frames - 1), s.frames // 2, s.frames - 1})]
        meta = os.path.join(os.path.dirname(s.path), os.path.basename(s.path).split('_x')[0] + '_meta.txt')
        s.anim = os.path.exists(meta) and any(l.split()[:2] == ['anim', '1'] for l in open(meta))  # --dump-anim: scene content changes over time
        s.static = max(mvs) < 1e-4 and not s.anim
        if s.static and s.ref_frames > 1 and args.static_avg_ref:
            if s.refpath not in avg: avg[s.refpath] = np.mean([s.ref(f) for f in range(s.ref_frames)], 0).astype(np.float32)
            s.ref_fixed = avg[s.refpath]
    return seqs


train = load_set(args.data)
val = load_set(args.val)
fast = load_set(args.data_fast) if args.fast_frac > 0 and all(os.path.isdir(x) for x in args.data_fast.split(',')) else []
val_fast = load_set(args.val_fast) if args.val_fast and all(os.path.isdir(x) for x in args.val_fast.split(',')) else []
spec = [s for d in args.data_spec.split(',') if os.path.isdir(d) for s in load_set(d)] if args.spec_frac > 0 else []
val_spec = load_set(args.val_spec) if os.path.isdir(args.val_spec) else []
long_by_scale = {}
for s in (load_set(args.data_long) if args.data_long else []):
    long_by_scale.setdefault(round(s.scale, 2), []).append(s)
val_long = [s for s in load_set(args.val_long) if round(s.scale, 2) in (1.5, 2.0)] if args.val_long else []
print({k: len(v) for k, v in long_by_scale.items()}, 'long static train;', len(val_long), 'long static val')
spec_by_scale = {}
for s in spec:
    spec_by_scale.setdefault(round(s.scale, 2), []).append(s)
by_scale, fast_by_scale = {}, {}
for s in train:
    by_scale.setdefault(round(s.scale, 2), []).append(s)
for s in fast:
    fast_by_scale.setdefault(round(s.scale, 2), []).append(s)
print({k: len(v) for k, v in by_scale.items()}, 'train;', len(fast), 'fast train;', len(spec), 'spec train;', len(val), 'val;', len(val_fast), 'fast val;', len(val_spec), 'spec val;', sum(s.static for s in train), 'static train')


def metal_mask(cat, dw, dh):
    # metal (specular-only) pixels from the render-res guides, nearest-upsampled to display res: diffuse albedo ~0, specular albedo high
    m = ((cat[:, 3:6].amax(1, keepdim=True) < 0.02) & (cat[:, 6:9].amax(1, keepdim=True) > 0.3)).float()
    return F.interpolate(m, size=(dh, dw), mode='nearest')


def make_batch():
    if args.single:
        sc = random.choice(list(by_scale.keys()))
        pool = by_scale[sc] + long_by_scale.get(sc, [])
        seqs = random.sample(pool, min(args.sb, len(pool)))
        return _load(seqs, random.randint(0, min(s.frames for s in seqs) - 1), 1, 0) + (True,)
    if long_by_scale and random.random() < args.long_frac:
        # long static view: converge the history for 16..(frames - T) frames without gradients, then train on a T-frame window
        sc = random.choice(list(long_by_scale.keys()))
        seqs = random.sample(long_by_scale[sc], 2); T = args.long_t
        nfr = min(s.frames for s in seqs)
        W = random.randint(16, nfr - T); s0 = 0
        return _load(seqs, s0, T, W) + (False,)
    if spec_by_scale and random.random() < args.spec_frac:
        src = spec_by_scale
    else:
        src = fast_by_scale if fast_by_scale and random.random() < args.fast_frac else by_scale
    sc = random.choice(list(src.keys()))
    pool = src[sc]
    T, B = (args.short_long_t, 2) if random.random() < 0.2 else (12, args.short_b)
    seqs = random.sample(pool, min(B, len(pool)))
    nfr = min(s.frames for s in seqs)
    if random.random() < (args.cold_p if args.cold_p is not None else 0.3 if args.warm else 0.4):
        s0, W = 0, 0  # cold start (camera cut / first frames)
    else:
        W = random.randint(args.warm // 2, args.warm) if args.warm else 0
        W = min(W, nfr - T)
        s0 = random.randint(0, nfr - T - W)
    return _load(seqs, s0, T, W) + (s0 == 0 and W == 0,)


def _load(seqs, s0, T, W):
    cats, jits, refs = [], [], []
    for t in range(T + W):
        c, j, r = [], [], []
        for s in seqs:
            jit, cat = s.frame(s0 + t)
            c.append(cat); j.append(jit); r.append(s.ref(s0 + t).transpose(2, 0, 1))
        cats.append(torch.from_numpy(np.stack(c))); jits.append(torch.from_numpy(np.stack(j))); refs.append(torch.from_numpy(np.stack(r)))
    return cats, jits, refs, [s.static for s in seqs], seqs[0].dw, seqs[0].dh, W


q = queue.Queue(maxsize=3)
def worker():
    while True:
        q.put(make_batch())
for _ in range(2):
    threading.Thread(target=worker, daemon=True).start()

net = (TNetSR(wide=not args.narrow, afk=args.afk, rf=args.rf, deep=args.deep, est=args.est, aa=args.aa) if args.arch == 'tfsr' else {'conv': Net, 'tf': TNet}[args.arch]()).to(dev)
print('params', sum(p.numel() for p in net.parameters()))
_fast = [p_ for n_, p_ in net.named_parameters() if n_.startswith('af.') or n_ in ('rfg', 'rfb') or n_.startswith(f'convs.{len(getattr(net, "convs", [])) - 1}.')] if args.new_lr_mult != 1.0 else []
_slow = [p_ for p_ in net.parameters() if all(p_ is not q_ for q_ in _fast)]
opt = torch.optim.Adam([{'params': _slow, 'mult': 1.0}] + ([{'params': _fast, 'mult': args.new_lr_mult}] if _fast else []), lr=args.lr)
start = 0
if args.resume and os.path.exists(args.ckpt):
    ck = torch.load(args.ckpt); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); start = ck['step']
elif args.init and args.arch == 'tfsr' and args.rf and 'rfg' not in torch.load(args.init)['net']:
    net.rf_from(torch.load(args.init)['net']); print('recurrent-filter transformer-SR warm-started from', args.init)
elif args.init and args.arch == 'tfsr' and args.afk and 'af.0.weight' not in torch.load(args.init)['net']:
    net.afk_from(torch.load(args.init)['net']); print('affinity-filter transformer-SR warm-started from', args.init)
elif args.init and args.arch == 'tfsr' and 'convs.10.weight' not in torch.load(args.init)['net']:
    net.from_v3(torch.load(args.init)['net']); print('transformer-SR warm-started from v3 checkpoint', args.init)
elif args.init and args.arch == 'tfsr' and net.wide and 'convs.11.weight' not in torch.load(args.init)['net']:
    net.widen_from(torch.load(args.init)['net']); print('wide transformer-SR warm-started (function-preserving) from narrow checkpoint', args.init)
elif args.init:
    sd = torch.load(args.init)['net']; own = net.state_dict()
    for k in own:
        if k not in sd: sd[k] = own[k]; print('new param (default init)', k)
    for k, v in sd.items():
        if own[k].shape != v.shape:  # new input channels appended at the end: zero weights keep the warm-started function unchanged
            nv = torch.zeros_like(own[k]); nv[tuple(slice(0, n) for n in v.shape)] = v; sd[k] = nv; print('extended', k, tuple(v.shape), '->', tuple(nv.shape))
    net.load_state_dict(sd)
    if args.aa_reset:
        with torch.no_grad():
            c = net.convs[-1]; a0 = est_base(net.afk) + 8; c.weight[a0:].zero_(); c.bias[a0:] = 0
        print('aa kernel logits reset to the prior', a0, c.weight.shape[0])

anchor = None
if args.anchor_w > 0:
    # static distillation anchor: a frozen copy of the shipped function. The penalty below is zero at the
    # start and only pushes back when dynamic training moves the static-scene output, so it preserves the
    # static operating point without taking away the directions that only affect moving content.
    import copy
    anchor = copy.deepcopy(net).to(dev).eval()
    for q_ in anchor.parameters(): q_.requires_grad_(False)
    if args.anchor_ckpt:
        sd0 = torch.load(args.anchor_ckpt)['net']; own0 = anchor.state_dict()
        for k in own0:
            if k not in sd0: sd0[k] = own0[k]
        for k, v in sd0.items():
            if own0[k].shape != v.shape:
                nv = torch.zeros_like(own0[k]); nv[tuple(slice(0, n) for n in v.shape)] = v; sd0[k] = nv
        anchor.load_state_dict(sd0)
    print(f'anchor: static distillation w {args.anchor_w} band {args.anchor_band} from', args.anchor_ckpt or args.init or 'the current weights')


def ghost_mask(X, ref):
    # pixels where stale history shows up as smearing: disocclusions (+ a small ring) and reference edges under motion
    dis = denoiser.LAST_DIS if denoiser.LAST_DIS is not None and denoiser.LAST_DIS.shape[0] == X.shape[0] else ((X[:, 17:18] < 0.5) | (X[:, 18:19] > 0.5) | (X[:, 19:20] > 0.5)).float()
    dis = F.max_pool2d(dis, 5, 1, 2)
    rt = tm(ref).mean(1, keepdim=True)
    g = F.pad((rt[..., :, 1:] - rt[..., :, :-1]).abs(), (0, 1)) + F.pad((rt[..., 1:, :] - rt[..., :-1, :]).abs(), (0, 0, 0, 1))
    edge = F.max_pool2d((g > 0.08).float(), 7, 1, 3) * (X[:, 22:23] * 8.0 > 2.0).float()
    return torch.maximum(dis, edge)
sched = lambda i: 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + math.cos(math.pi * min(i / args.steps, 1)))


def coh_err(e, k):
    # low-pass (k x k box) of the tonemapped error vs. reference: blotchy, slowly varying error survives, per-pixel noise does not
    return F.avg_pool2d(e, k)


def coherence_loss(e, e_prev):
    # spatial: low-frequency error energy; temporal: frame-to-frame change of the low-frequency error (camera motion cancels since the reference moves too)
    if args.ms:  # overlapping (stride k/2) windows at a random offset: no fixed pooling grid the network can hide blotches between
        l = 0
        for k, wk in ((4, 0.5), (8, 0.5), (16, 0.5), (32, 0.25)):
            ox, oy = random.randrange(k // 2), random.randrange(k // 2)
            lp = lambda x: F.avg_pool2d(x[..., oy:, ox:], k, k // 2)
            l = l + wk * lp(e).abs().mean()
            if e_prev is not None: l = l + args.tw * wk * lp(e - e_prev).abs().mean()
        return l
    l = 0.5 * coh_err(e, 4).abs().mean() + 0.5 * coh_err(e, 16).abs().mean()
    if e_prev is not None:
        d = e - e_prev
        l = l + args.tw * (coh_err(d, 4).abs().mean() + coh_err(d, 16).abs().mean())
    return l


def wide_lf_loss(e):
    l = 0
    for k in (16, 32, 64):
        ox, oy = random.randrange(k // 2), random.randrange(k // 2)
        l = l + F.avg_pool2d(e[..., oy:, ox:], k, k // 2).abs().mean()
    return l


def hp_err(a, b):
    # 5x5 high-pass of the tonemapped luma, output minus reference: < 0 = a dark speck / hole the reference does not have
    hp = lambda x: x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return hp(a.mean(1, keepdim=True)) - hp(b.mean(1, keepdim=True))


def speckle_loss(a, b):
    h = hp_err(a, b)
    return (F.relu(-h - 0.01) + 0.25 * F.relu(h - 0.01)).mean()


def grad_loss(a, b):
    # L1 between horizontal / vertical finite differences: penalises blurred (or doubled) edges directly
    return ((a[..., :, 1:] - a[..., :, :-1]) - (b[..., :, 1:] - b[..., :, :-1])).abs().mean() + \
           ((a[..., 1:, :] - a[..., :-1, :]) - (b[..., 1:, :] - b[..., :-1, :])).abs().mean()


def edge_ratio(a, b):
    # edge contrast: sum |grad a| / sum |grad b| over the reference's edge pixels (< 1 = softer than the reference, > 1 = over-sharpened)
    g = lambda x: (x[..., :-1, 1:] - x[..., :-1, :-1]).abs() + (x[..., 1:, :-1] - x[..., :-1, :-1]).abs()
    ga = g(a).mean(1); gb = g(b).mean(1); m = (gb > 0.05).float()
    return ((ga * m).sum() / (gb * m).sum().clamp(min=1e-6)).item()


@torch.no_grad()
def evaluate():
    net.eval()
    res = {}
    for tag, s in [('val', s) for s in val] + [('fast', s) for s in val_fast] + [('spec', s) for s in val_spec] + [('long', s) for s in val_long]:
        key = (tag, round(s.scale, 2))
        st = init_state(1, s.dw, s.dh, dev, args.arch != 'conv'); ps_n = []; ps_m = []; outs = []; refs = []; tc = []; lf = []; lf32 = []; spk = []; gh = []; ge = []; er = []; ps_c = []; lf_c = []; ep = None; mse_m = [0.0, 0.0]; tiles = []
        dn = np.fromfile(s.path[:-4] + '_dn.bin', dtype=np.float16).reshape(s.frames, s.dh, s.dw, 4) if args.eval_dn else None
        for f in range(s.frames):
            jit, cat = s.frame(f)
            cat = torch.from_numpy(cat)[None].to(dev); jit = torch.from_numpy(jit)[None].to(dev)
            y, st, X = step_any(net, cat, jit, st, f == 0 or args.eval_reset, s.dw, s.dh)
            if dn is not None:
                y = torch.log1p(torch.from_numpy(dn[f, ..., :3].astype(np.float32).transpose(2, 0, 1))[None].to(dev).clamp(min=0))
            ref = torch.from_numpy(s.ref(f).transpose(2, 0, 1))[None].to(dev)
            noisy = torch.expm1(X[:, 0:3])
            yl = torch.expm1(y) if args.rcas is None else rcas(torch.expm1(y), args.rcas)  # display output (sharpening never feeds the recurrence)
            mse = lambda a: ((tm(a) - tm(ref)) ** 2).mean().item()
            if f < 4:
                ps_c.append(-10 * math.log10(mse(yl) + 1e-12)); lf_c.append(coh_err(tm(yl) - tm(ref), 8).abs().mean().item())
            if f >= 8:
                ps_n.append(-10 * math.log10(mse(noisy) + 1e-12)); ps_m.append(-10 * math.log10(mse(yl) + 1e-12))
            outs.append(tm(yl)); refs.append(tm(ref))
            if f >= 64: tiles.append(F.avg_pool2d(outs[-1].mean(1, keepdim=True), 24).flatten())
            e = outs[-1] - refs[-1]
            if f >= 8:
                gm = ghost_mask(X, ref); gh.append(((e.abs().mean(1, keepdim=True) * gm).sum() / gm.sum().clamp(min=1)).item())
                lf.append(coh_err(e, 8).abs().mean().item()); lf32.append(coh_err(e, 32).abs().mean().item()); spk.append((hp_err(outs[-1], refs[-1]) < -0.05).float().mean().item()); ge.append(grad_loss(outs[-1], refs[-1]).item()); er.append(edge_ratio(outs[-1], refs[-1]))
                mm = metal_mask(cat, s.dw, s.dh); mse_m[0] += ((e ** 2).mean(1, keepdim=True) * mm).sum().item(); mse_m[1] += mm.sum().item()
                if ep is not None: tc.append(coh_err(e - ep, 8).abs().mean().item())
            ep = e
        if args.save_frames and tag == 'val' and outs:
            from PIL import Image as _Im
            nm = os.path.basename(os.path.dirname(s.path)) + '_x%.2f' % s.scale
            dd = os.path.join(args.save_frames, nm); os.makedirs(dd, exist_ok=True)
            save8 = lambda t, p: _Im.fromarray((t.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)).save(p)
            for fi in sorted({0, s.frames // 3, 2 * s.frames // 3, s.frames - 1}):
                save8(outs[fi], os.path.join(dd, 'out_f%03d.png' % fi))
                save8(refs[fi], os.path.join(dd, 'ref_f%03d.png' % fi))
        flick = torch.stack([(outs[i] - outs[i - 1]).abs().mean() for i in range(16, s.frames)]).mean().item() if s.frames > 16 else 0.0
        rflick = torch.stack([(refs[i] - refs[i - 1]).abs().mean() for i in range(16, s.frames)]).mean().item() if s.frames > 16 else 0.0
        wob = torch.stack(tiles).std(0).mean().item() if len(tiles) > 8 and s.static else 0.0  # long static views: temporal std of 24x24-px tile means (slow LF wobble)
        r = res.setdefault(key, []); r.append((np.mean(ps_n), np.mean(ps_m), flick, rflick, s.static, np.mean(tc), np.mean(lf), np.mean(gh), np.mean(ge), np.mean(er), mse_m[0], mse_m[1], wob, np.mean(lf32), np.mean(spk), np.mean(ps_c), np.mean(lf_c)))
    for k, v in sorted(res.items()):
        a = np.array(v, dtype=np.float64)
        st = a[a[:, 4] > 0]
        print(f'  {k[0]:4s} scale {k[1]}: PSNR noisy {a[:,0].mean():.2f} -> net {a[:,1].mean():.2f} dB | cold(f0-3) {a[:,15].mean():.2f} dB LF {a[:,16].mean()*1e3:.2f}e-3 | TCoh(8x8 LF temporal err) {a[:,5].mean()*1e3:.3f}e-3 | LF err {a[:,6].mean()*1e3:.3f}e-3 | LF32 err {a[:,13].mean()*1e3:.3f}e-3 | dark specks {a[:,14].mean()*1e3:.2f}e-3 | ghost err {a[:,7].mean()*1e3:.2f}e-3 | grad err {a[:,8].mean()*1e3:.2f}e-3 | edge contrast {a[:,9].mean()*100:.1f}%' +
              (f' | metal PSNR {-10 * math.log10(a[:,10].sum() / a[:,11].sum() + 1e-12):.2f}' if a[:, 11].sum() > 0 else '') +
              (f' | static flicker net {st[:,2].mean():.5f} (ref {st[:,3].mean():.5f})' if len(st) else '') +
              (f' | LF wobble {a[:,12].mean()*1e3:.3f}e-3' if k[0] == 'long' else ''))
    net.train()


if args.eval_only:
    ck = torch.load(args.ckpt); net.load_state_dict(ck['net'], strict=not args.legacy)
    if args.legacy:
        with torch.no_grad():
            for b in net.blocks: b.wsd.zero_(); b.wsn.zero_(); b.wtd.zero_(); b.wtn.zero_(); b.wtv.zero_()
    if args.fq8:
        from calib import apply_fq8
        cl = np.fromfile(args.fq8, np.float32); o = 0; clips = []
        for c in net.convs: clips.append(cl[o:o + c.in_channels]); o += c.in_channels
        apply_fq8(net, clips)
    evaluate(); raise SystemExit
net.train()
t0 = time.time(); ema = None; skipped = 0
for it in range(start, args.steps):
    for g in opt.param_groups: g['lr'] = sched(it) * g.get('mult', 1.0)
    cats, jits, refs, statics, dw, dh, W, cold = q.get()
    B = cats[0].shape[0]
    st = init_state(B, dw, dh, dev, args.arch != 'conv')
    use_anchor = anchor is not None and any(statics)  # every static item in the batch carries the constraint
    st0 = init_state(B, dw, dh, dev, args.arch != 'conv') if use_anchor else None
    loss = 0; prev = None; eprev = None; ehist = []
    for t in range(len(cats)):
        cat = cats[t].to(dev, non_blocking=True); jit = jits[t].to(dev); ref = refs[t].to(dev)
        if t < W:  # warm-up: converge the recurrent state without gradients, then train on the following window
            with torch.no_grad():
                _, st, _ = step_any(net, cat, jit, st, t == 0, dw, dh)
                if use_anchor: _, st0, _ = step_any(anchor, cat, jit, st0, t == 0, dw, dh)
            continue
        y, st, X = step_any(net, cat, jit, st, t == 0, dw, dh)
        tgt = torch.log1p(ref)
        l = (y - tgt).abs().mean() + 0.5 * (tm(torch.expm1(y.clamp(max=12))) - tm(ref)).abs().mean()
        if args.mw > 0 and t > 0:
            l = l + args.mw * ((y - tgt).abs().mean(1, keepdim=True) * ghost_mask(X, ref)).mean()
        if use_anchor:
            # per-frame low-frequency distillation: the frozen function's own recurrent trajectory is the target,
            # so both the static level and its temporal behaviour are pinned (a single-frame match would let the
            # history blend drift while the still frame still looks right)
            with torch.no_grad():
                y0, st0, _ = step_any(anchor, cat, jit, st0, t == 0, dw, dh)
                b = tm(torch.expm1(y0.clamp(max=12)))
                if args.anchor_band > 1: b = F.avg_pool2d(b, args.anchor_band, 1, args.anchor_band // 2, count_include_pad=False)
            a = tm(torch.expm1(y.clamp(max=12)))
            if args.anchor_band > 1: a = F.avg_pool2d(a, args.anchor_band, 1, args.anchor_band // 2, count_include_pad=False)
            d = (a - b).abs().mean(1, keepdim=True)
            smask = torch.tensor([1.0 if s else 0.0 for s in statics], device=dev).view(-1, 1, 1, 1)
            npix = float(d.shape[-1] * d.shape[-2])
            l = l + args.anchor_w * (d * smask).sum() / (smask.sum() * npix).clamp(min=1.0)
        if args.sw > 0:  # metal pixels: noisy glossy reflections are a tiny fraction of the mean loss
            mm = metal_mask(cat, dw, dh)
            es = tm(torch.expm1(y.clamp(max=12))) - tm(ref)
            et = es.abs().mean(1, keepdim=True) + F.avg_pool2d(es, 8, 1, 4, count_include_pad=False)[..., :dh, :dw].abs().mean(1, keepdim=True)
            l = l + args.sw * (et * mm).sum() / mm.sum().clamp(min=1) * (mm.mean() > 0.002).float()
        if prev is not None:
            sm = torch.tensor([1.0 if s else 0.0 for s in statics], device=dev).view(-1, 1, 1, 1)
            l = l + 0.5 * ((y - prev).abs() * sm).mean()
        e = tm(torch.expm1(y.clamp(max=12))) - tm(ref)
        if args.gw > 0:
            l = l + args.gw * (args.gw_cold if cold and t < 4 else 1.0) * grad_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref))
        if args.ew > 0:  # extra L1 on (dilated) reference edges: boundaries are a tiny fraction of pixels in the mean loss
            rt = tm(ref).mean(1, keepdim=True)
            gm = F.pad((rt[..., :, 1:] - rt[..., :, :-1]).abs(), (0, 1)) + F.pad((rt[..., 1:, :] - rt[..., :-1, :]).abs(), (0, 0, 0, 1))
            em = F.max_pool2d((gm > 0.05).float(), 3, 1, 1)
            l = l + args.ew * (e.abs().mean(1, keepdim=True) * em).sum() / em.sum().clamp(min=1)
        if args.cew > 0 and cold and t < 4:
            yt = tm(torch.expm1(y.clamp(max=12))); rt_ = tm(ref)
            r1 = rt_.mean(1, keepdim=True)
            gx = (r1[..., :, 1:] - r1[..., :, :-1]).abs(); gy = (r1[..., 1:, :] - r1[..., :-1, :]).abs()
            em2 = F.max_pool2d((F.pad(gx, (0, 1)) + F.pad(gy, (0, 0, 0, 1)) > 0.02).float(), 3, 1, 1)
            dx = ((yt[..., :, 1:] - yt[..., :, :-1]) - (rt_[..., :, 1:] - rt_[..., :, :-1])).abs().mean(1, keepdim=True) * em2[..., :, 1:]
            dy = ((yt[..., 1:, :] - yt[..., :-1, :]) - (rt_[..., 1:, :] - rt_[..., :-1, :])).abs().mean(1, keepdim=True) * em2[..., 1:, :]
            l = l + args.cew * (dx.sum() + dy.sum()) / em2.sum().clamp(min=1)
        if args.cl2 > 0 and cold and t < 4:
            r1 = tm(ref).mean(1, keepdim=True)
            em3 = F.max_pool2d((F.pad((r1[..., :, 1:] - r1[..., :, :-1]).abs(), (0, 1)) + F.pad((r1[..., 1:, :] - r1[..., :-1, :]).abs(), (0, 0, 0, 1)) > 0.02).float(), 3, 1, 1)
            l = l + args.cl2 * ((e * e).mean(1, keepdim=True) * em3).sum() / em3.sum().clamp(min=1)
        if args.aaw > 0 and denoiser.AA_PEN is not None:
            l = l + args.aaw * denoiser.AA_PEN
        l = l + coherence_loss(e, eprev); eprev = e
        if args.lfw > 0: l = l + args.lfw * wide_lf_loss(e)
        if args.dkw > 0: l = l + args.dkw * speckle_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref))
        if args.lw > 0 and any(statics):
            # slow low-frequency drift on static views: tile-pooled change over 4 and 16 frames (reference is constant, so this is pure output wobble)
            sm = torch.tensor([1.0 if s else 0.0 for s in statics], device=dev).view(-1, 1, 1, 1)
            for k in (4, 16):
                if len(ehist) >= k:
                    d = (e - ehist[-k]) * sm
                    l = l + args.lw * (F.avg_pool2d(d, 16, 8).abs().mean() + F.avg_pool2d(d, 32, 16).abs().mean())
            ehist.append(e)
        prev = y
        if cold and args.cw > 0 and t < 8:  # the first frames after a reset (no history) are the hardest: single-frame denoising
            l = l * (1 + args.cw * (1 - t / 8))
        loss = loss + l
    loss = loss / (len(cats) - W)
    opt.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if not torch.isfinite(loss) or not torch.isfinite(gn):  # one non-finite batch would poison the weights (and Adam moments) for good
        skipped += 1; opt.zero_grad(set_to_none=True)
        print(f'step {it+1}: non-finite loss/grad, skipped ({skipped} total)', flush=True)
        if skipped > 50: raise SystemExit('too many non-finite steps')
    else:
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if (it + 1) % 50 == 0:
        print(f'step {it+1}/{args.steps} loss {ema if ema is not None else float("nan"):.4f} lr {sched(it):.2e} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB retries {torch.cuda.memory_stats().get("num_alloc_retries", 0)}', flush=True)
    if (it + 1) % args.eval_every == 0 or it + 1 == args.steps:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': it + 1}, args.ckpt)
        export_fn(net, args.out)
        print('eval @', it + 1, flush=True); evaluate()
print('done')
