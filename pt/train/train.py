import gc
import argparse, glob, os, random, threading, queue, time, math, shutil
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
p.add_argument('--lr-min', type=float, default=1e-4, help='cosine schedule floor')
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
p.add_argument('--gmw', type=float, default=0.0, help='v17: weight of the ghost low-frequency loss: 9x9 low-passed tonemapped error in the ghost mask (trails, not noise)')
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
p.add_argument('--halw', type=float, default=0.0, help='v12: weight of the halo loss - positive (too bright) low-frequency excess at 9 / 17 px, i.e. the wide dim plate a rejected firefly is smeared into; normalised by the halo pixel count')
p.add_argument('--hal-thr', type=float, default=0.006, help='halo loss dead zone in tonemapped luma (~1.5/255)')
p.add_argument('--hal-k', type=float, default=1e-2, help='unused (halo loss is mean-normalised since the count-normalised form starved the other terms)')
p.add_argument('--qtw', type=float, default=0.0, help='v12: weight of the top-quantile absolute-error loss (mean of the worst --qt-frac pixels): rare but visually dominant artifacts')
p.add_argument('--qt-thr', type=float, default=0.03, help='v12 hinge threshold in tonemapped luma: only errors above it get a gradient (rare big artifacts)')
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
p.add_argument('--v11', action='store_true', help='tfsr v11: noisy-radiance affinity inputs, learned level-0 tap trust (firefly rejection), pyramid levels 3/4')
p.add_argument('--v34', action='store_true', help='tfsr v34: 9th render-stem input plane = internal temporal variance feature (denoiser._v34_feat, mirrors dn.hlsl DnVar); scale-1 dumps only')
p.add_argument('--v35', action='store_true', help='tfsr v35: the internal variance plane also enters the display branch, so the a-trous level weights see convergence (implies --v34); scale-1 dumps only')
p.add_argument('--ffw', type=float, default=0.0, help='weight of the firefly loss (tonemapped 5x5 high-pass of the output above the reference by > 0.04), all frames')
p.add_argument('--bpw', type=float, default=0.0, help='weight of the cold-frame (t < 4) band-pass (5 px - 17 px box) error loss (blotches)')
p.add_argument('--spw', type=float, default=0.0, help='weight of the speck loss: tonemapped luma above its 5x5 median by > --sp-thr where the reference is locally flat, '
               'normalised by the speck count (+ --sp-k of the pixels) so the few speck pixels get a strong gradient')
p.add_argument('--sp-thr', type=float, default=0.04)
p.add_argument('--sp-k', type=float, default=1e-2, help='speck loss normaliser: speck count + this fraction of the pixels (smaller = stronger per-speck gradient)')
p.add_argument('--sew', type=float, default=0.0, help='v16: weight of the smooth speck-energy loss: positive excess of the output 5x5-median high-pass over the reference one on '
               'reference-flat pixels, through d^3 / (d + c)^2 (no threshold, so dimming a firefly to just under a detector threshold earns nothing)')
p.add_argument('--se-c', type=float, default=0.03, help='v16: knee of the speck-energy / pop penalty d^3 / (d + c)^2 (cubic below, linear above)')
p.add_argument('--se-k', type=float, default=1e-2, help='v16: speck-energy / pop normaliser: sum / (this fraction of the pixels)')
p.add_argument('--popw', type=float, default=0.0, help='v16: weight of the static pop penalty: frame-to-frame rise of the output 5x5-median high-pass on reference-flat pixels of static '
               'views (history age >= 8), same smooth penalty; a converged static view must not grow new isolated bright pixels')
p.add_argument('--tp', default='', help='v11b: initial beta,tau of the learned trust outlier prior (trust logit a18 - beta * relu(l - max8 - tau))')
p.add_argument('--tp-lr-mult', type=float, default=50.0, help='learning-rate multiplier of the 2 outlier-prior scalars')
p.add_argument('--new-lr-mult', type=float, default=1.0, help='learning-rate multiplier for the affinity head and the display output conv')
p.add_argument('--trim', action='store_true', help='tfsr v13: levels 3 / 4 pyramid inputs use a per-channel trimmed mean (4 samples, maximum dropped) instead of the 2x2 box mean, so a 1spp firefly cannot fold its energy into the coarse buffer')
p.add_argument('--vfix', type=float, default=0.0, help='tfsr v14: replace (not down-weight) the value of an isolated bright sample before any tap sees it; threshold on o = log1p(l) - max8(log1p(l)), 0 = off')
p.add_argument('--med-lr-mult', type=float, default=100.0, help='v20: learning-rate multiplier of mb, the global offset of the median-of-history logit')
p.add_argument('--stp-cand', action='store_true', help='v40: two more KPN candidates = an edge-stopped average of the accumulated field at radius 2 and 4; '
                    'the mixture learns, per pixel, how much extra spatial blur this pixel takes (no hand-set dial). Needs --med-cand and --aa-r 2')
p.add_argument('--med-cand', action='store_true', help='v20: one more KPN candidate = the 5x5 median of the history field; the '
                    'network picks by itself between the history and its median per pixel (extra display-head logit, .bin layout unchanged)')
p.add_argument('--med-mb', type=float, default=None, help='v25: fixed operating point of the median-of-history logit (overrides the loaded mb, which is then frozen and baked into dn.hlsl MED_MB)')
p.add_argument('--freeze-pg', action='store_true', help='v24: freeze the persistence gain of the median-of-history candidate (net.pg) so the network only learns WHERE the median wins, not how strong the gate is')
p.add_argument('--hgate', action='store_true', help='v18: one extra display-head channel = a learned 0..1 gate that blends the 3x3 median of the history candidate in (zero init: step 0 output is exactly the warm start)')
p.add_argument('--hgw', type=float, default=0.02, help='v18: L1 sparsity weight on the history-median gate (keeps it from flattening smooth areas)')
p.add_argument('--hg-lr-mult', type=float, default=50.0, help='v18: lr multiplier for the three history-median gate coefficients')
p.add_argument('--save-every', type=int, default=0, help='checkpoint-only save interval (no eval), for chunked runs')
p.add_argument('--speck-p', type=float, default=0.0, help='v19: fraction of batches drawn as a small window centred on a detected renderer firefly (spike-pixel resampling, so the gate sees a spike in ~1e-3 of the loss instead of ~4e-5)')
p.add_argument('--speck-s', type=int, default=64, help='v19: display-res size of the firefly window')
p.add_argument('--speck-min', type=float, default=0.15, help='v19: minimum log-luma excess over the 3x3 max for a pixel to count as a firefly')
p.add_argument('--log-every', type=int, default=50, help='step log interval')
p.add_argument('--run-until', type=int, default=0, help='stop after this many steps (chunked foreground runs); the lr schedule still uses --steps')
p.add_argument('--sh-med', action='store_true', help='v30m: median-of-history logit mirrors dn.hlsl exactly (MED_MB / PERS_G constants + sup / iso / ext gates, persistence carried along the motion) instead of the v24-era net.mb + relu(row)')
p.add_argument('--ds-hist', action='store_true', help='v42ds: total+specular recurrent state, independent diffuse/specular 19-way temporal weights; uses the two free v30 head rows')
p.add_argument('--ds-row-mult', type=float, default=1.0, help='v42ds: post-clipping gradient multiplier for ONLY the two new display-head rows, so the v30 backbone keeps its original effective LR')
p.add_argument('--ds-spec-only', action='store_true', help='v42ds2: only specular history gets the new logit offset; diffuse remains at the shared v30 weights')
p.add_argument('--ds-full', action='store_true', help='v43dsf: full independent 19-logit specular head, copied row-for-row from v30 at warm start')
p.add_argument('--ds-split-bias', type=float, default=None, help='override the specular-fraction logit bias (v42 default -3; 0 activates the albedo-prior split)')
p.add_argument('--keep-med', action='store_true', help='v30m: with --init and --med-cand, keep the loaded median-of-history logit row instead of zeroing it (fine-tune a model that already uses it)')
p.add_argument('--data-mot', default='', help='v30m: comma-separated steady camera-motion datasets with per-frame references (data_slow, data_dyn_slow)')
p.add_argument('--mot-frac', type=float, default=0.0, help='v30m: fraction of batches drawn from --data-mot as a long no-grad warm-up followed by a BPTT window')
p.add_argument('--mot-t', type=int, default=12, help='v30m: BPTT window of the motion batches')
p.add_argument('--mot-b', type=int, default=2, help='v30m: batch of the motion batches')
p.add_argument('--mot-warm', default='16,48', help='v30m: min,max no-grad warm-up frames of the motion batches (converged history, as at runtime)')
p.add_argument('--mfw', type=float, default=0.0, help='v30m: weight of the motion-flicker loss: multi-scale (8 / 16 / 32 px) low-pass of the tonemapped-luma error change e_t - warp(e_t-1), warped along the display reprojection, on pixels with valid history (reference-relative, so legitimate view-dependent change is free)')
p.add_argument('--mf-one', action='store_true', help='v30m2: one-sided motion-flicker loss - only error growth or a sign flip of the windowed error vs the (detached) warped previous error is penalised, so trails / lag decaying toward the reference after a disocclusion or a shading change are not taxed')
p.add_argument('--mf-t0', type=int, default=8, help='v30m: the motion-flicker loss starts this many frames after a history reset (the cold-start convergence is a wanted error change)')
p.add_argument('--tlw', type=float, default=0.0, help='v30m3: weight of the trail loss: 9 px low-passed error on pixels whose history went stale in the last few frames (reference change along the motion, carried along the motion with --tl-decay), normalised by the mask area')
p.add_argument('--tl-decay', type=float, default=0.85, help='v30m3: per-frame decay of the warped trail mask')
p.add_argument('--tl-ref', type=float, default=0.02, help='v30m3: a trail starts where the 5 px low-passed tonemapped reference changes by more than this along the display reprojection, i.e. where even a perfect history is stale (contrasting disocclusions, reflections, moving highlights); soft ramp to 2x')
p.add_argument('--tl-dis', action='store_true', help='v30m3: also start trails at the (broad, ~45%% of pixels on pan data) legacy disocclusion mask')
p.add_argument('--tl-k', type=int, default=9, help='v30m4: low-pass window (odd, px) of the trail-loss error; smaller keeps the trails of thin objects (taps, their reflections) from averaging out')
p.add_argument('--tl-floor', type=float, default=0.02, help='v30m3: the trail-loss normaliser is at least this fraction of the pixels (no huge weights on tiny masks)')
p.add_argument('--mirw', type=float, default=0.0, help='v30m5: weight of the PSR-mirror loss: per-pixel + 8 px low-passed tonemapped error on mirror pixels (dump diffuse alpha 0, Seq.mirror), normalised by the mirror area')
p.add_argument('--mir-tl', type=float, default=0.0, help='v30m5: weight of the trail loss restricted to PSR-mirror pixels (reflections dragged along the motion), normalised by the mirror trail area')
p.add_argument('--mlw', type=float, default=0.0, help='v30m6: weight of the motion low-frequency loss: 5 / 9 px low-passed tonemapped error on every pixel of the --data-mot frames (smear / lag bias left after a pan)')
p.add_argument('--gw-mot', type=float, default=1.0, help='v30m6: multiplier of --gw on the --data-mot frames (texture detail lost to repeated history resampling under motion)')
p.add_argument('--v60', action='store_true', help='v60: fast history + history-change features + fast / rectified history candidates (new zero-initialized modules on the v30 graph)')
p.add_argument('--v60-lr-mult', type=float, default=1.0, help='v60: learning-rate multiplier of the new v60 modules (Adam is gradient-scale invariant, so this is the only way to move them faster)')
args = p.parse_args()
import denoiser; denoiser.V34 = bool(args.v34 or args.v35); denoiser.V35 = bool(args.v35); denoiser.FIX = args.fix; denoiser.LEGACY = args.legacy; denoiser.IN_CLAMP = args.in_clamp; denoiser.NO_SAMPLES = 'cold' if args.cold_no_samples else args.no_samples; denoiser.set_aa(args.aa_r, args.aa_sig, tuple(float(x) for x in args.aa_edge.split(',')) if args.aa_edge else None)
if args.v11: denoiser.set_v11(True)
if args.trim: denoiser.AF_TRIM = True
if args.vfix > 0: denoiser.AF_VFIX = args.vfix
if args.hgate: denoiser.set_hgate(True)
if args.med_cand: denoiser.set_med_cand(True)
if args.stp_cand: denoiser.set_stp_cand(True)
if args.tp: denoiser.AF_TPL = tuple(float(x) for x in args.tp.split(','))
if args.sh_med: denoiser.SH_MED = True
if args.v60: denoiser.set_v60(True)
if args.ds_full: args.ds_hist = True
if args.ds_hist:
    if args.stp_cand or args.fix: raise ValueError('--ds-hist currently targets the v30 path and is mutually exclusive with --stp-cand / --fix')
    if args.ds_full and args.ds_spec_only: raise ValueError('--ds-full and --ds-spec-only select different dual-head modes')
    denoiser.DS_HIST = True
    denoiser.DS_SPEC_ONLY = args.ds_spec_only
    denoiser.DS_FULL = args.ds_full
if args.ds_split_bias is not None: denoiser.DS_SPLIT_BIAS = args.ds_split_bias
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
            if denoiser.V34 and not f.endswith('_x1.bin'): continue  # v34: the moment state is defined at render resolution, so only native-scale dumps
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
mot_by_scale = {}
for s in (load_set(args.data_mot) if args.data_mot else []):
    if s.ref_frames > 1: mot_by_scale.setdefault(round(s.scale, 2), []).append(s)
if mot_by_scale: print({k: len(v) for k, v in mot_by_scale.items()}, 'motion train')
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


MIRM = args.mirw > 0 or args.mir_tl > 0


def make_batch():
    if args.single:
        sc = random.choice(list(by_scale.keys()))
        pool = by_scale[sc] + long_by_scale.get(sc, [])
        seqs = random.sample(pool, min(args.sb, len(pool)))
        return _load(seqs, random.randint(0, min(s.frames for s in seqs) - 1), 1, 0) + (True,)
    if mot_by_scale and random.random() < args.mot_frac:
        # v30m: steady camera motion from a converged history (the runtime case where the motion flicker shows): long no-grad
        # warm-up, then a BPTT window scored with the warped motion-flicker loss
        sc = random.choice(list(mot_by_scale.keys()))
        seqs = random.sample(mot_by_scale[sc], min(args.mot_b, len(mot_by_scale[sc]))); T = args.mot_t
        nfr = min(s.frames for s in seqs); w0, w1 = (int(x) for x in args.mot_warm.split(','))
        W = min(random.randint(w0, w1), nfr - T); s0 = random.randint(0, nfr - T - W)
        return _load(seqs, s0, T, W) + (False, True)  # 9th item: motion batch (--mlw / --gw-mot)
    if long_by_scale and random.random() < args.long_frac:
        # long static view: converge the history for 16..(frames - T) frames without gradients, then train on a T-frame window
        sc = random.choice(list(long_by_scale.keys()))
        seqs = random.sample(long_by_scale[sc], 2); T = args.long_t
        nfr = min(s.frames for s in seqs)
        W = random.randint(16, nfr - T); s0 = 0
        return _load(seqs, s0, T, W) + (False,)
    if args.speck_p > 0 and random.random() < args.speck_p:
        # v19: hard-example resampling - balance the loss so the learned history-median gate has a gradient at fireflies
        sc = random.choice(list(by_scale.keys()))
        seqs = random.sample(by_scale[sc], min(2, len(by_scale[sc])))
        T = 12; nfr = min(s.frames for s in seqs)
        if random.random() < 0.5:
            s0, W = 0, 0  # cold start: the spike is then also a cold (no history) pixel
        else:
            W = min(random.randint(4, max(4, args.warm)), max(0, nfr - T)); s0 = random.randint(0, nfr - T - W)
        return _load(seqs, s0, T, W, speck=args.speck_s) + (s0 == 0 and W == 0,)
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


def _speck_box(cats, refs, S, thr):
    # v19: display-res window around the strongest isolated bright pixel of the frames we are about to train on. The
    # renderer drops a high-energy sample on a few pixels of a frame; in a full 1600x900 frame those pixels are ~4e-5 of
    # the loss, and no gate can learn "open here" from a signal that rare. In a 64x64 window a spike is ~1e-3 of the loss
    # and the surrounding patch is mostly flat wall (few reference edges), so the median blend is worth more than it costs.
    dh, dw = refs[-1].shape[-2], refs[-1].shape[-1]
    best = None
    with torch.no_grad():
        for t in random.sample(range(len(cats)), min(4, len(cats))):
            c = cats[t][0, :3].float().clamp(min=0)
            v = torch.log1p(c.mean(0)).view(1, 1, *c.shape[-2:])
            u = F.pad(v, (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1).reshape(1, 1, v.shape[-2], v.shape[-1], 9)
            nb = torch.cat([u[..., :4], u[..., 5:]], -1).max(-1).values  # 8 neighbours, centre excluded
            hp = (v - nb).view(-1)
            i = int(hp.argmax()); sc = float(hp[i])
            if best is None or sc > best[0]:
                best = (sc, i % c.shape[-1], i // c.shape[-1], c.shape[-1], c.shape[-2])
    if best is None or best[0] < thr: return None
    _, xr, yr, rw, rh = best
    xd, yd = int(round(xr * dw / rw)), int(round(yr * dh / rh))
    return max(0, min(dw - S, xd - S // 2)), max(0, min(dh - S, yd - S // 2)), S


def _crop(cats, refs, box):
    x0, y0, S = box
    dh, dw = refs[0].shape[-2], refs[0].shape[-1]; rh, rw = cats[0].shape[-2], cats[0].shape[-1]
    sx, sy = rw / dw, rh / dh
    rSx, rSy = int(round(S * sx)), int(round(S * sy))
    rx, ry = int(round(x0 * sx)), int(round(y0 * sy))
    rx = max(0, min(rw - rSx, rx)); ry = max(0, min(rh - rSy, ry))
    return [c[..., ry:ry + rSy, rx:rx + rSx] for c in cats], [r[..., y0:y0 + S, x0:x0 + S] for r in refs]


def _load(seqs, s0, T, W, speck=0):
    cats, jits, refs = [], [], []
    for t in range(T + W):
        c, j, r = [], [], []
        for s in seqs:
            jit, cat = s.frame(s0 + t)
            if MIRM: cat = np.concatenate([cat, s.mirror(s0 + t)[None]], 0)  # 18th channel: PSR-mirror mask, split off before the network
            c.append(cat); j.append(jit); r.append(s.ref(s0 + t).transpose(2, 0, 1))
        cats.append(torch.from_numpy(np.stack(c))); jits.append(torch.from_numpy(np.stack(j))); refs.append(torch.from_numpy(np.stack(r)))
    if speck:
        S = min(speck, refs[0].shape[-2], refs[0].shape[-1])
        box = _speck_box(cats, refs, S - S % 2, args.speck_min)
        if box is not None: cats, refs = _crop(cats, refs, box)
    return cats, jits, refs, [s.static for s in seqs], refs[0].shape[-1], refs[0].shape[-2], W


q = queue.Queue(maxsize=3)
def worker():
    while True:
        q.put(make_batch())
for _ in range(2):
    threading.Thread(target=worker, daemon=True).start()

net = (TNetSR(wide=not args.narrow, afk=args.afk, rf=args.rf, deep=args.deep, est=args.est, aa=args.aa) if args.arch == 'tfsr' else {'conv': Net, 'tf': TNet}[args.arch]()).to(dev)
print('params', sum(p.numel() for p in net.parameters()))
_fast = [p_ for n_, p_ in net.named_parameters() if n_.startswith('af.') or n_ in ('rfg', 'rfb') or n_.startswith(f'convs.{len(getattr(net, "convs", [])) - 1}.')] if args.new_lr_mult != 1.0 else []
_slow = [p_ for p_ in net.parameters() if all(p_ is not q_ for q_ in _fast) and not (getattr(net, 'ga', None) is not None and p_ is net.ga)]
_tpp = [net.tp] if getattr(net, 'tp', None) is not None else []
if _tpp and args.tp_lr_mult <= 0.0:
    # v12: freeze the trust outlier prior. v11c let beta/tau drift (3.85->3.22 / 0.83->1.11) and bought fewer specks by
    # blurring everything; the prior is now a fixed physical gate and the new losses do the work.
    for _p_ in _tpp: _p_.requires_grad_(False)
    _tpp = []
    print('trust outlier prior frozen at beta %.2f tau %.2f' % (float(F.softplus(net.tp[0])), float(net.tp[1])))
_slow = [p_ for p_ in _slow if all(p_ is not q_ for q_ in _tpp)]
_mb = [p_ for p_ in (getattr(net, 'mb', None), getattr(net, 'pg', None)) if p_ is not None]
_slow = [p_ for p_ in _slow if all(p_ is not q_ for q_ in _mb)]
_v6 = [p_ for n_, p_ in net.named_parameters() if n_.startswith('v60')]
_slow = [p_ for p_ in _slow if all(p_ is not q_ for q_ in _v6)]
opt = torch.optim.Adam([{'params': _mb, 'mult': args.med_lr_mult}] + [{'params': [net.ga], 'mult': args.hg_lr_mult} if getattr(net, 'ga', None) is not None else {'params': [], 'mult': 1.0}] + [{'params': _slow, 'mult': 1.0}] + ([{'params': _fast, 'mult': args.new_lr_mult}] if _fast else []) + ([{'params': _tpp, 'mult': args.tp_lr_mult}] if _tpp else []) + ([{'params': _v6, 'mult': args.v60_lr_mult}] if _v6 else []), lr=args.lr)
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
    sd = torch.load(args.init)['net']; own = net.state_dict(); ds_copy = False
    for k in own:
        if k not in sd: sd[k] = own[k]; print('new param (default init)', k)
    for k in list(sd.keys()):
        v = sd[k]
        if k not in own:  # checkpoints from earlier generation (e.g. a separate median bias) carry params the current arch bakes into dn.hlsl
            print('dropped param not in current arch:', k); del sd[k]; continue
        if v.dim() == 4 and v.shape[0] > own[k].shape[0]:  # rows retired to a shader constant: they are all-zero, dropping them keeps the function
            bkey = k[:-len('.weight')] + '.bias'
            bias = sd[bkey].float() if bkey in sd else torch.zeros(v.shape[0])
            dead = [i for i in range(v.shape[0]) if float(v[i].abs().max()) == 0.0 and float(bias[i]) == 0.0]
            need = v.shape[0] - own[k].shape[0]
            if len(dead) >= need:
                keep = [i for i in range(v.shape[0]) if i not in dead[:need]]
                print('retired rows dropped from', k, dead[:need])
                sd[k] = v[keep]
                if bkey in sd: sd[bkey] = sd[bkey][keep]
                v = sd[k]
        if own[k].shape != v.shape:  # new input channels appended at the end: zero weights keep the warm-started function unchanged
            # v43dsf's additional specular rows are pre-initialized as a copy of the v30 logits; preserve them while extending.
            nv = own[k].clone() if args.ds_full and k.startswith('convs.11.') else torch.zeros_like(own[k])
            nv[tuple(slice(0, n) for n in v.shape)] = v; sd[k] = nv; print('extended', k, tuple(v.shape), '->', tuple(nv.shape))
            if args.ds_full and k == 'convs.11.weight': ds_copy = True
    net.load_state_dict(sd)
    if ds_copy:
        with torch.no_grad():
            c = net.convs[-1]; d0 = denoiser.ds_e0(net.afk)
            for j, r in enumerate(denoiser.kpn_logit_rows(net.afk)):
                c.weight[d0 + 1 + j].copy_(c.weight[r]); c.bias[d0 + 1 + j].copy_(c.bias[r])
        print('initialized independent specular logits from the extended v30 base rows')
    if args.v11 and torch.load(args.init)['net']['af.0.weight'].shape[1] == 32:  # warm start from v10: the unused head rows 18/19 become the trust logit (start uniform)
        with torch.no_grad(): net.af[1].weight[18:].zero_(); net.af[1].bias[18:].zero_()
        print('v11: trust logit reset')
    if args.med_cand and not args.keep_med:
        with torch.no_grad():
            _c = net.convs[-1]; _m = denoiser.med_e0(net.afk)
            _c.weight[_m:].zero_(); _c.bias[_m:] = 0.0
        print('median-of-history candidate logit starts almost unused', _m, _c.bias.shape[0])
        print('v22 persistence gain starts at %.2f' % float(net.pg))
        if args.freeze_pg:  # v24: the gain has to stay fixed (PSNR never rewards removing sparse spikes, it only penalises the
            net.pg.requires_grad_(False)  # smoothing the median costs on real detail, so a learned gain always drifts down)
            print('v24: persistence gain FROZEN at %.4f (the network only learns where the median wins)' % float(net.pg))
            if args.med_mb is not None:  # v25: the operating point is likewise frozen and lives in dn.hlsl MED_MB
                with torch.no_grad(): net.mb.fill_(args.med_mb)
                net.mb.requires_grad_(False)
                print('v25: median operating point FROZEN at %.4f (bake the same value into dn.hlsl MED_MB)' % float(net.mb))
    if args.med_cand and args.keep_med: print('v30m: median-of-history logit row kept from', args.init)
    if args.sh_med:  # the shader constants MED_MB / PERS_G replace both learned scalars, keep them unchanged in the export
        for _p_ in (getattr(net, 'mb', None), getattr(net, 'pg', None)):
            if _p_ is not None: _p_.requires_grad_(False)
        print('v30m: shader-mirrored median gate (MED_MB %.2f, PERS_G %.4f), mb / pg frozen' % (denoiser.SH_MED_MB, denoiser.SH_PERS_G))
    if args.aa_reset:
        with torch.no_grad():
            c = net.convs[-1]; a0 = est_base(net.afk) + 8; c.weight[a0:].zero_(); c.bias[a0:] = 0
        print('aa kernel logits reset to the prior', a0, c.weight.shape[0])
    if getattr(net, 'tp', None) is not None and args.tp_lr_mult <= 0.0 and args.tp:
        # v12: pin the frozen trust prior to the requested gate (the init checkpoint carries the drifted v11b values)
        _b, _t = (float(x) for x in args.tp.split(','))
        with torch.no_grad():
            net.tp.copy_(torch.tensor([float(torch.log(torch.expm1(torch.tensor(_b)))), _t], device=net.tp.device))
        print('trust prior pinned to beta %.2f tau %.2f' % (_b, _t))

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
sched = lambda i: args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(i / args.steps, 1)))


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
        h, w = e.shape[-2] - k, e.shape[-1] - k
        if min(h, w) < 0: continue  # v19: a 64 px firefly patch has no room for the widest window
        ox, oy = random.randrange(min(k // 2, w) + 1), random.randrange(min(k // 2, h) + 1)
        l = l + F.avg_pool2d(e[..., oy:, ox:], k, k // 2).abs().mean()
    return l


_LW = None


def motion_flicker_loss(e, eprev, pxy, dis):
    # v30m: the frame-to-frame change of the low-frequency error, measured along the motion. e_t - warp(e_t-1) is
    # (o_t - warp o_t-1) - (r_t - warp r_t-1): view-dependent shading that the reference also changes costs nothing, only
    # the output's own boil / blotch drift does. Same measure as mflick.py eLF (there: RMS of a 9 px box), here a masked
    # L1 of 8 / 16 / 32 px overlapping windows at a random offset so no fixed grid can hide the blotches.
    global _LW
    if _LW is None or _LW.device != e.device: _LW = torch.tensor([0.2126, 0.7152, 0.0722], device=e.device).view(1, 3, 1, 1)
    H, W = e.shape[-2:]
    g = torch.stack([pxy[:, 0] / W * 2 - 1, pxy[:, 1] / H * 2 - 1], -1)
    ec = (e * _LW).sum(1, keepdim=True)
    ep = F.grid_sample((eprev.detach() if args.mf_one else eprev) * _LW, g, mode='bilinear', padding_mode='border', align_corners=False).sum(1, keepdim=True)
    inb = ((pxy[:, 0] >= 0) & (pxy[:, 0] < W) & (pxy[:, 1] >= 0) & (pxy[:, 1] < H)).float().unsqueeze(1)
    v = -F.max_pool2d(-(inb * (1 - dis)), 5, 1, 2)  # 2 px erosion: no bilinear footprint across a disocclusion edge
    l = 0
    for k, wk in ((8, 1.0), (16, 1.0), (32, 0.5)):
        if min(H, W) < 2 * k: continue
        ox, oy = random.randrange(k // 2), random.randrange(k // 2)
        vs = F.avg_pool2d(v[..., oy:, ox:], k, k // 2)
        a = F.avg_pool2d((ec * v)[..., oy:, ox:], k, k // 2) / vs.clamp(min=1e-3)
        b = F.avg_pool2d((ep * v)[..., oy:, ox:], k, k // 2) / vs.clamp(min=1e-3)
        if args.mf_one:  # distance from [min(0, b), max(0, b)]: error growth / sign flips cost, decay toward the reference is free
            lp = F.relu(a - b.clamp(min=0)) + F.relu(b.clamp(max=0) - a)
        else:
            lp = (a - b).abs()
        m = (vs > 0.5).float()
        l = l + wk * (lp * m).sum() / m.sum().clamp(min=1)
    return l


def trail_step(trail, rprev, ref, t):
    # v30m3: where stale history can still show. A pixel starts a trail where the reference itself changes along the
    # display reprojection (so even a perfect history would be wrong there: contrasting disocclusions, reflections,
    # moving highlights); the mask is then carried along the motion and decays, so the frames the network needs to let
    # go of the old history are scored too, not just the first one (ghost_mask).
    with torch.no_grad():
        rt_ = tm(ref)
        pxy, dis = denoiser.LAST_PXY, denoiser.LAST_DIS
        if t == 0 or pxy is None or pxy.shape[0] != ref.shape[0] or pxy.shape[-2:] != ref.shape[-2:]:
            return None, rt_
        H, W = ref.shape[-2:]
        g = torch.stack([pxy[:, 0] / W * 2 - 1, pxy[:, 1] / H * 2 - 1], -1)
        src = torch.zeros_like(rt_[:, :1])
        if args.tl_dis and dis is not None and dis.shape == src.shape: src = F.max_pool2d(dis, 3, 1, 1)
        if args.tl_ref > 0 and rprev is not None and rprev.shape == rt_.shape:
            dr = F.avg_pool2d((rt_ - F.grid_sample(rprev, g, mode='bilinear', padding_mode='border', align_corners=False)).mean(1, keepdim=True), 5, 1, 2, count_include_pad=False).abs()
            src = torch.maximum(src, ((dr - args.tl_ref) / args.tl_ref).clamp(0, 1))
        if trail is not None and trail.shape == src.shape:
            src = torch.maximum(src, F.grid_sample(trail, g, mode='bilinear', padding_mode='zeros', align_corners=False) * args.tl_decay)
        return src, rt_


def halo_loss(a, b, thr):
    # v12: a rejected firefly does not vanish - its energy is box-pooled into the coarse levels and comes back as a wide, dim,
    # positive plate. Mean |e| cannot see it (a few tenths of a percent of the pixels) and the peak-only speck loss rewards
    # spreading, so this term looks at the positive low-frequency excess at 9 / 17 px. Mean-normalised on purpose: the gradient
    # is still concentrated where the plate is, but its total magnitude stays small enough not to starve the other terms.
    d = a.mean(1, keepdim=True) - b.mean(1, keepdim=True)
    l = 0.0
    n = 0.0
    for kk, wk in ((9, 1.0), (17, 0.6)):
        oy, ox = random.randrange(kk), random.randrange(kk)
        lp = F.avg_pool2d(d[..., oy:, ox:], kk, 1, kk // 2, count_include_pad=False)
        # symmetric on purpose: a one-sided (too bright only) penalty biases the network dark and the low-frequency error grows
        s = F.relu(lp - thr) + F.relu(-lp - thr)
        l = l + wk * s.mean()
        n = n + (s > 0).float().sum()
    return l, n / max(1, d.shape[0])


def hinge_loss(e, thr):
    # v12: the visual judgement keys on the worst spots, but a hard top-k average puts its whole gradient on a few hundred
    # pixels and destabilises the step; a hinge over every pixel above thr keeps the pressure directed at rare big errors only.
    return F.relu(e.abs() - thr).mean()


_mon = {}  # running unweighted v11 loss terms (logged every 50 steps)


def hp_err(a, b):
    # 5x5 high-pass of the tonemapped luma, output minus reference: < 0 = a dark speck / hole the reference does not have
    hp = lambda x: x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return hp(a.mean(1, keepdim=True)) - hp(b.mean(1, keepdim=True))


def med5(x):
    return F.unfold(F.pad(x, (2, 2, 2, 2), mode='replicate'), 5).median(1).values.view_as(x)


def speck_loss(a, b, thr, k):
    # isolated bright pixels the reference does not have (same detector as the bathroom harness, lower threshold); returns (loss, specks per image)
    La, Lb = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    with torch.no_grad(): ma, flat = med5(La), ((Lb - med5(Lb)).abs() < 0.03).float()  # the 25x unfold buffer stays out of the graph
    s = F.relu(La - ma - thr) * flat
    n = (s > 0).float().sum()
    return s.sum() / (n + k * s.numel()), n / s.shape[0]


def med5_g(x):
    # v16: 5x5 median of a 1-channel image whose value carries a gradient to the selected pixel (index picked without grad,
    # value gathered with grad). With a detached median a dense one-sided penalty only ever pushes pixels down and the
    # median follows, so the whole flat area drifts dark (first v16 try: val -3.4 dB, LF32 error 10x); through the median
    # every downward push on a pixel is matched by an upward one on its neighbourhood median, so there is no DC drift.
    B, _, H, W = x.shape
    xp = F.pad(x, (2, 2, 2, 2), mode='replicate')
    with torch.no_grad():
        i = F.unfold(xp, 5).median(1).indices.view(B, 1, H, W)
        yy = torch.arange(H, device=x.device).view(1, 1, H, 1) + i // 5
        xx = torch.arange(W, device=x.device).view(1, 1, 1, W) + i % 5
        j = (yy * (W + 4) + xx).view(B, 1, -1)
    return xp.reshape(B, 1, -1).gather(2, j).view(B, 1, H, W)


def soft_pos(d, c):
    # v16: smooth one-sided penalty, cubic below c and linear above, with no plateau, so the gradient keeps pushing a
    # bright speck all the way down instead of stopping just under a threshold (v15: fireflies became dim flickers).
    # Cubic (not quadratic) at the bottom: the per-pixel noise floor (d ~ 0.005) on every flat pixel otherwise sums
    # into a gradient 10x the rest of the loss (first v16 try: gn 5.5, everything else starved by the clip).
    d = F.relu(d)
    return d * d * d / (d + c) ** 2


def speck_hp(a, b):
    # tonemapped luma minus its 5x5 median (output: median with gradient, reference) and the reference-flat mask
    La, Lb = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    with torch.no_grad():
        mb = med5(Lb); hb = Lb - mb; flat = (hb.abs() < 0.03).float()
    return La - med5_g(La), hb, flat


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
        st = init_state(1, s.dw, s.dh, dev, args.arch != 'conv'); ps_n = []; ps_m = []; outs = []; refs = []; tc = []; lf = []; lf32 = []; spk = []; gh = []; gl = []; ge = []; er = []; ps_c = []; lf_c = []; ep = None; mse_m = [0.0, 0.0]; tiles = []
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
                # 9x9 low-passed signed error in the ghost mask: translucent trails (coherent lag bias) survive, residual noise averages out
                gl.append(((F.avg_pool2d(e, 9, 1, 4).abs().mean(1, keepdim=True) * gm).sum() / gm.sum().clamp(min=1)).item())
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
        r = res.setdefault(key, []); r.append((np.mean(ps_n), np.mean(ps_m), flick, rflick, s.static, np.mean(tc), np.mean(lf), np.mean(gh), np.mean(ge), np.mean(er), mse_m[0], mse_m[1], wob, np.mean(lf32), np.mean(spk), np.mean(ps_c), np.mean(lf_c), np.mean(gl)))
    for k, v in sorted(res.items()):
        a = np.array(v, dtype=np.float64)
        st = a[a[:, 4] > 0]
        print(f'  {k[0]:4s} scale {k[1]}: PSNR noisy {a[:,0].mean():.2f} -> net {a[:,1].mean():.2f} dB | cold(f0-3) {a[:,15].mean():.2f} dB LF {a[:,16].mean()*1e3:.2f}e-3 | TCoh(8x8 LF temporal err) {a[:,5].mean()*1e3:.3f}e-3 | LF err {a[:,6].mean()*1e3:.3f}e-3 | LF32 err {a[:,13].mean()*1e3:.3f}e-3 | dark specks {a[:,14].mean()*1e3:.2f}e-3 | ghost err {a[:,7].mean()*1e3:.2f}e-3 | ghost LF {a[:,17].mean()*1e3:.2f}e-3 | grad err {a[:,8].mean()*1e3:.2f}e-3 | edge contrast {a[:,9].mean()*100:.1f}%' +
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
GRAPH_NAMES = ('loss', 'l', 'y', 'X', 'e', 'eprev', 'prev', 'ehist', 'hprev', 'st', 'st0', 'tgt', 'cat', 'ref', 'jit', 'y0', 'a', 'b', 'd',
               'es', 'et', 'mm', 'gl_', 'ha_', 'hb_', 'fl_', 'po_', 'se_', 'bp_', 'qt_', 'sp_', 'spn_', 'ff_', 'gm', 'em', 'rt', 'yt', 'rt_',
               'r1', 'em2', 'em3', 'dx', 'dy', 'smask', 'sm', 'smp', 'cats', 'jits', 'refs', 'mf_', 'trail', 'rprev', 'tl_', 'mk', 'el_', 'mi_', 'tw_', 'mt_', 'ml_')


def drop_graph():
    # after a CUDA OOM: the loop runs at module level, so every tensor of the failed step (and its autograd graph) stays referenced
    # by a global until overwritten in the next step; release them all before emptying the cache
    g = globals()
    for n in GRAPH_NAMES:
        if n in g: g[n] = None
    denoiser.AA_PEN = None; denoiser.LAST_DIS = None; denoiser.LAST_PXY = None
    gc.collect(); torch.cuda.empty_cache()


net.train()
t0 = time.time(); ema = None; skipped = 0; ooms = 0
for it in range(start, args.steps):
    for g in opt.param_groups: g['lr'] = sched(it) * g.get('mult', 1.0)
    _b = q.get(); cats, jits, refs, statics, dw, dh, W, cold = _b[:8]; mot = len(_b) > 8
    oom_ = False
    try:
        B = cats[0].shape[0]
        st = init_state(B, dw, dh, dev, args.arch != 'conv')
        use_anchor = anchor is not None and any(statics)  # every static item in the batch carries the constraint
        st0 = init_state(B, dw, dh, dev, args.arch != 'conv') if use_anchor else None
        loss = 0; prev = None; eprev = None; ehist = []; hprev = None; trail = None; rprev = None
        for t in range(len(cats)):
            cat = cats[t].to(dev, non_blocking=True); jit = jits[t].to(dev); ref = refs[t].to(dev)
            mk = None
            if MIRM:
                mk = F.interpolate(cat[:, 17:18], size=(dh, dw), mode='nearest'); cat = cat[:, :17].contiguous()
                if mk.mean() <= 0.002: mk = None
            if t < W:  # warm-up: converge the recurrent state without gradients, then train on the following window
                with torch.no_grad():
                    _, st, _ = step_any(net, cat, jit, st, t == 0, dw, dh)
                    if use_anchor: _, st0, _ = step_any(anchor, cat, jit, st0, t == 0, dw, dh)
                if args.tlw > 0: trail, rprev = trail_step(trail, rprev, ref, t)
                continue
            y, st, X = step_any(net, cat, jit, st, t == 0, dw, dh)
            if args.tlw > 0: trail, rprev = trail_step(trail, rprev, ref, t)
            tgt = torch.log1p(ref)
            l = (y - tgt).abs().mean() + 0.5 * (tm(torch.expm1(y.clamp(max=12))) - tm(ref)).abs().mean()
            if denoiser.HGATE and args.hgw > 0:
                l = l + args.hgw * net.hg_mean
                _mon['hg'] = _mon.get('hg', 0.0) + float(net.hg_mean); _mon['ngh'] = _mon.get('ngh', 0) + 1; _mon['hgm'] = max(_mon.get('hgm', 0.0), float(net.hg_max)); _mon['hgf'] = _mon.get('hgf', 0.0) + float(net.hg_f); _mon['nghf'] = _mon.get('nghf', 0) + 1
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
            if args.gmw > 0 and t > 0:  # v17: low-passed signed error in the ghost mask (translucent trails = coherent lag bias, not noise)
                gl_ = (F.avg_pool2d(e, 9, 1, 4, count_include_pad=False).abs().mean(1, keepdim=True) * ghost_mask(X, ref)).mean()
                l = l + args.gmw * gl_; _mon['gl'] = _mon.get('gl', 0.0) + gl_.item(); _mon['ngl'] = _mon.get('ngl', 0) + 1
            if args.tlw > 0 and trail is not None and trail.shape[-2:] == e.shape[-2:]:
                tl_ = (F.avg_pool2d(e, args.tl_k, 1, args.tl_k // 2, count_include_pad=False).abs().mean(1, keepdim=True) * trail).sum() / (trail.sum() + args.tl_floor * trail.numel())
                l = l + args.tlw * tl_; _mon['tl'] = _mon.get('tl', 0.0) + tl_.item(); _mon['tlc'] = _mon.get('tlc', 0.0) + trail.mean().item(); _mon['ntl'] = _mon.get('ntl', 0) + 1
            if args.mirw > 0 and mk is not None:  # v30m5: PSR-mirror pixels (reflections smeared along the motion)
                el_ = F.avg_pool2d(e, 9, 1, 4, count_include_pad=False).abs().mean(1, keepdim=True)
                mi_ = ((e.abs().mean(1, keepdim=True) + el_) * mk).sum() / mk.sum()
                l = l + args.mirw * mi_; _mon['mi'] = _mon.get('mi', 0.0) + mi_.item(); _mon['mic'] = _mon.get('mic', 0.0) + mk.mean().item(); _mon['nmi'] = _mon.get('nmi', 0) + 1
            if args.mir_tl > 0 and mk is not None and trail is not None and trail.shape[-2:] == e.shape[-2:]:
                tw_ = trail * mk
                mt_ = (F.avg_pool2d(e, args.tl_k, 1, args.tl_k // 2, count_include_pad=False).abs().mean(1, keepdim=True) * tw_).sum() / (tw_.sum() + args.tl_floor * mk.sum())
                l = l + args.mir_tl * mt_; _mon['mt'] = _mon.get('mt', 0.0) + mt_.item(); _mon['nmt'] = _mon.get('nmt', 0) + 1
            if args.gw > 0:
                l = l + args.gw * (args.gw_cold if cold and t < 4 else args.gw_mot if mot else 1.0) * grad_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref))
            if args.mlw > 0 and mot:  # v30m6: low-passed signed error on every pixel of a moving-camera frame (lag / smear bias, not noise)
                ml_ = sum(F.avg_pool2d(e, k, 1, k // 2, count_include_pad=False).abs().mean() for k in (5, 9)) * 0.5
                l = l + args.mlw * ml_; _mon['ml'] = _mon.get('ml', 0.0) + ml_.item(); _mon['nml'] = _mon.get('nml', 0) + 1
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
            if args.mfw > 0 and eprev is not None and t >= args.mf_t0 and denoiser.LAST_PXY is not None and denoiser.LAST_PXY.shape[0] == e.shape[0]:
                mf_ = motion_flicker_loss(e, eprev, denoiser.LAST_PXY, denoiser.LAST_DIS)
                l = l + args.mfw * mf_; _mon['mf'] = _mon.get('mf', 0.0) + mf_.item(); _mon['nmf'] = _mon.get('nmf', 0) + 1
            l = l + coherence_loss(e, eprev); eprev = e
            if args.lfw > 0: l = l + args.lfw * wide_lf_loss(e)
            if args.halw > 0:  # v12: the wide dim plate a rejected firefly is smeared into
                ha_, han_ = halo_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref), args.hal_thr)
                l = l + args.halw * ha_
                _mon['ha'] = _mon.get('ha', 0.0) + ha_.item(); _mon['han'] = _mon.get('han', 0.0) + han_.item(); _mon['nha'] = _mon.get('nha', 0) + 1
            if args.qtw > 0:  # v12: the worst spots, not the mean
                qt_ = hinge_loss(e, args.qt_thr); l = l + args.qtw * qt_
                _mon['qt'] = _mon.get('qt', 0.0) + qt_.item(); _mon['nqt'] = _mon.get('nqt', 0) + 1
            if args.dkw > 0: l = l + args.dkw * speckle_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref))
            if args.ffw > 0:
                ff_ = F.relu(hp_err(tm(torch.expm1(y.clamp(max=12))), tm(ref)) - 0.04).mean(); l = l + args.ffw * ff_; _mon['ff'] = _mon.get('ff', 0.0) + ff_.item(); _mon['nff'] = _mon.get('nff', 0) + 1
            if args.spw > 0:
                sp_, spn_ = speck_loss(tm(torch.expm1(y.clamp(max=12))), tm(ref), args.sp_thr, args.sp_k); l = l + args.spw * sp_
                _mon['sp'] = _mon.get('sp', 0.0) + sp_.item(); _mon['spn'] = _mon.get('spn', 0.0) + spn_.item(); _mon['nsp'] = _mon.get('nsp', 0) + 1
            if args.sew > 0 or args.popw > 0:
                ha_, hb_, fl_ = speck_hp(tm(torch.expm1(y.clamp(max=12))), tm(ref)); nk_ = args.se_k * ha_.numel()
                _mon['dc'] = _mon.get('dc', 0.0) + e.mean().item(); _mon['ndc'] = _mon.get('ndc', 0) + 1
                if args.sew > 0:
                    se_ = (soft_pos(ha_ - hb_, args.se_c) * fl_).sum() / nk_; l = l + args.sew * se_
                    _mon['se'] = _mon.get('se', 0.0) + se_.item(); _mon['nse'] = _mon.get('nse', 0) + 1
                if args.popw > 0 and any(statics):
                    if hprev is not None and t >= 8:
                        smp = torch.tensor([1.0 if s else 0.0 for s in statics], device=dev).view(-1, 1, 1, 1)
                        po_ = (soft_pos(ha_ - hprev, args.se_c) * fl_ * smp).sum() / nk_; l = l + args.popw * po_
                        _mon['po'] = _mon.get('po', 0.0) + po_.item(); _mon['npo'] = _mon.get('npo', 0) + 1
                    hprev = ha_.detach()
            if args.bpw > 0 and cold and t < 4:
                bp_ = (F.avg_pool2d(e, 5, 1, 2, count_include_pad=False) - F.avg_pool2d(e, 17, 1, 8, count_include_pad=False)).abs().mean()
                l = l + args.bpw * bp_; _mon['bp'] = _mon.get('bp', 0.0) + bp_.item(); _mon['nbp'] = _mon.get('nbp', 0) + 1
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
    except torch.OutOfMemoryError:  # forward spike (the batch graph is held until the loss): drop this batch
        drop_graph(); ooms += 1
        print(f'step {it+1}: CUDA OOM in forward, batch skipped ({ooms} total)', flush=True)
        if ooms > 250: raise SystemExit('too many CUDA OOMs')
        oom_ = True
    opt.zero_grad(set_to_none=True)
    if not oom_ and torch.isfinite(loss):
        try:
            loss.backward()
        except torch.OutOfMemoryError:  # rare allocator-fragmentation spike: drop this batch instead of losing the run
            oom_ = True; opt.zero_grad(set_to_none=True); drop_graph(); ooms += 1
            print(f'step {it+1}: CUDA OOM in backward, batch skipped ({ooms} total)', flush=True)
            if ooms > 250: raise SystemExit('too many CUDA OOMs')
        else:
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); _mon['gn'] = _mon.get('gn', 0.0) + float(gn); _mon['ngn'] = _mon.get('ngn', 0) + 1
            if args.ds_hist and args.ds_row_mult != 1.0:  # boost only the two new rows AFTER global clipping; the v30 backbone's update is unchanged
                _c = net.convs[-1]; _d0 = denoiser.ds_e0(net.afk)
                _c.weight.grad[_d0:].mul_(args.ds_row_mult); _c.bias.grad[_d0:].mul_(args.ds_row_mult)
    if oom_: pass
    elif not torch.isfinite(loss) or not torch.isfinite(gn):  # one non-finite batch would poison the weights (and Adam moments) for good
        skipped += 1; opt.zero_grad(set_to_none=True)
        print(f'step {it+1}: non-finite loss/grad, skipped ({skipped} total)', flush=True)
        if skipped > 50: raise SystemExit('too many non-finite steps')
    else:
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if (it + 1) % args.log_every == 0:
        print(f'step {it+1}/{args.steps} loss {ema if ema is not None else float("nan"):.4f} lr {sched(it):.2e} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB retries {torch.cuda.memory_stats().get("num_alloc_retries", 0)}' + (f' ff {_mon.get("ff", 0) / max(_mon.get("nff", 0), 1):.5f} bp {_mon.get("bp", 0) / max(_mon.get("nbp", 0), 1):.5f}' if args.ffw > 0 or args.bpw > 0 else '') + (f' sp {_mon.get("sp", 0) / max(_mon.get("nsp", 0), 1):.4f} spn {_mon.get("spn", 0) / max(_mon.get("nsp", 0), 1):.1f}' if args.spw > 0 else '') + (f' ha {_mon.get("ha", 0) / max(_mon.get("nha", 0), 1):.5f} han {_mon.get("han", 0) / max(_mon.get("nha", 0), 1):.1f}' if args.halw > 0 else '') + (f' qt {_mon.get("qt", 0) / max(_mon.get("nqt", 0), 1):.5f}' if args.qtw > 0 else '') + (f' se {_mon.get("se", 0) / max(_mon.get("nse", 0), 1):.4f} dc {_mon.get("dc", 0) / max(_mon.get("ndc", 0), 1) * 1e3:+.2f}e-3' if args.sew > 0 else '') + (f' pop {_mon.get("po", 0) / max(_mon.get("npo", 0), 1):.4f}' if args.popw > 0 else '') + (f' gl {_mon.get("gl", 0) / max(_mon.get("ngl", 0), 1) * 1e3:.3f}e-3' if args.gmw > 0 else '') + (f' mf {_mon.get("mf", 0) / max(_mon.get("nmf", 0), 1) * 1e3:.3f}e-3' if args.mfw > 0 else '') + (f' tl {_mon.get("tl", 0) / max(_mon.get("ntl", 0), 1) * 1e3:.3f}e-3 cov {_mon.get("tlc", 0) / max(_mon.get("ntl", 0), 1) * 100:.1f}%' if args.tlw > 0 else '') + (f' mi {_mon.get("mi", 0) / max(_mon.get("nmi", 0), 1) * 1e3:.2f}e-3 n {_mon.get("nmi", 0)} cov {_mon.get("mic", 0) / max(_mon.get("nmi", 0), 1) * 100:.1f}%' if args.mirw > 0 else '') + (f' mt {_mon.get("mt", 0) / max(_mon.get("nmt", 0), 1) * 1e3:.2f}e-3' if args.mir_tl > 0 else '') + (f' ml {_mon.get("ml", 0) / max(_mon.get("nml", 0), 1) * 1e3:.2f}e-3 n {_mon.get("nml", 0)}' if args.mlw > 0 else '') + f' gn {_mon.get("gn", 0) / max(_mon.get("ngn", 0), 1):.2f}' + (f' hg {_mon.get("hg", 0) / max(_mon.get("ngh", 0), 1):.4f} max {_mon.get("hgm", 0):.3f} f50 {_mon.get("hgf", 0) / max(_mon.get("nghf", 0), 1):.5f} ga {net.ga[0]:+.4f} {net.ga[1]:+.4f} {net.ga[2]:+.4f} {net.ga[3]:+.4f}' if args.hgate else '') + (f' beta {F.softplus(net.tp[0]).item():.2f} tau {net.tp[1].item():.2f}' if getattr(net, 'tp', None) is not None else ''), flush=True); _mon.clear()
    if args.save_every and (it + 1) % args.save_every == 0 and (it + 1) % args.eval_every != 0 and it + 1 != args.steps:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': it + 1}, args.ckpt)
    if (it + 1) % args.eval_every == 0 or it + 1 == args.steps:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': it + 1}, args.ckpt)
        if it + 1 < args.steps: shutil.copyfile(args.ckpt, args.ckpt.replace('.pt', f'_s{it+1}.pt'))
        export_fn(net, args.out)
        if it + 1 < args.steps: shutil.copyfile(args.out, args.out.replace('.bin', f'_s{it+1}.bin'))
        print('eval @', it + 1, flush=True); evaluate()
    if args.run_until and it + 1 >= args.run_until:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': it + 1}, args.ckpt)
        print('stop at', it + 1, flush=True); break
print('done')
