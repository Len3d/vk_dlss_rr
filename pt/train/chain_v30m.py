# v30m: fine-tune v30 for motion stability with a loss + data change only (no architecture or renderer-input change).
# Goal: replace the hand-coded runtime motion-flicker stabilizer (--cgate 20.001 --cgateh 0.10 --cage 16 --cspec 4.5) with
# learned behaviour. Same graph and export format as v30, so the result swaps in as a .bin and is judged with the
# stabilizer OFF (--cgate 0 --cgateh 0 --cage 0 --cspec 0).
#   --sh-med     train against the exact dn.hlsl median-of-history gate (v30 = v24 weights + hand-added shader gates)
#   --keep-med   keep v30's median row (the --med-cand init path would zero it)
#   --data-mot   steady-motion sequences with per-frame refs, long no-grad warm-up then BPTT (runtime-like converged history)
#   --mfw        warped, reference-relative low-frequency error-change loss (same measure as mflick.py eLF)
# bl_bathroom2 / bl_living_room_2 (val_slow) stay held out; no Cornell data.
# usage: python chain_v30m.py [--resume] [--tag x] [--mfw 30] [--steps 400] [--mf-one] [--data-mot dirs] [--init ckpt] [--tlw w --tl-decay d --tl-ref thr]
# v30m3: python chain_v30m.py --tag 30m3 --mf-one --data-mot ..\data_slow,..\data_dyn_slow,..\data_pan,..\data_pan --tlw <w>
# v30m4: python chain_v30m.py --tag 30m4 --mf-one --init ckpt_tfsr30m3.pt --data-mot ..\data_slow,..\data_dyn_slow,..\data_pan,..\data_pan,..\data_pan --mot-frac 0.45 --tlw 30 --tl-ref 0.015 --tl-k 5 --steps 600
# v30m5: + PSR-mirror-masked loss on re-dumped pan data (data_panm, mirror mask in diffuse alpha) and new mirror-heavy pans (data_panm2)
# v30m6: longer / stronger motion fine-tune from v30m5: + motion low-frequency loss (--mlw) and motion texture-detail weight (--gw-mot), --lr 5e-5, 1500 steps
# v30m7: from v30m5 with --psr-mix (PSR-on and PSR-off guides mixed for the mirror scenes) and the *_psr motion sets in --data-mot
import os, sys, time, subprocess
T = os.path.dirname(os.path.abspath(__file__))
log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
tag = arg('--tag', '30m'); mfw = arg('--mfw', '30'); steps = arg('--steps', '400'); motf = arg('--mot-frac', '0.35')
dmot = arg('--data-mot', r'..\data_slow,..\data_dyn_slow'); init = arg('--init', 'ckpt_tfsr30.pt')
lr = arg('--lr', '2.5e-5'); eve = arg('--eval-every', '200')
# --psr-mix (v30m7): add the PSR-on re-dumps of the planar-mirror scenes (dump_psr.py: <dataset>_psr, same references) next to
# the PSR-off originals, so the network sees both guide conventions for the same content
psr = '--psr-mix' in sys.argv
data = r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat,..\data_dyn_obj,..\data_dyn_obj,..\data_dyn_obj'
data_long = r'..\data_static,..\data_static2,..\data_flat_static'
if psr:
    data += r',..\data_dyn_psr,..\data_dyn_static_psr,..\data_dyn_slow_psr,..\data_hq_psr,..\data_hq2_psr,..\data_dyn_obj_psr,..\data_dyn_obj_psr,..\data_dyn_obj_psr'
    data_long += r',..\data_static_psr,..\data_static2_psr'

cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', data,
       '--val', r'..\val_dyn,..\val_dyn_obj', '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', data_long, '--val-long', r'..\val_static',
       '--long-frac', '0.25', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--data-mot', dmot, '--mot-frac', motf, '--mot-t', '12', '--mot-b', '2', '--mot-warm', '16,48',
       '--mfw', mfw, '--mf-t0', '8',
       '--init', init, '--med-cand', '--keep-med', '--sh-med',
       '--ckpt', 'ckpt_tfsr%s.pt' % tag, '--out', r'..\bin\denoiser_tfsr_v%s.bin' % tag,
       '--steps', steps, '--eval-every', eve, '--lr', lr, '--lr-min', '1e-5', '--new-lr-mult', '1', '--tp-lr-mult', '1',
       '--mw', '8', '--gmw', '20', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.5',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '20', '--bpw', '2', '--tp', '4,0.7',
       '--sew', '6', '--popw', '10', '--se-c', '0.1', '--se-k', '1e-2', '--log-every', '10']
if '--resume' in sys.argv: cmd.append('--resume')
if '--mf-one' in sys.argv: cmd.append('--mf-one')
for k in ('--tlw', '--tl-decay', '--tl-ref', '--tl-k', '--mirw', '--mir-tl', '--mlw', '--gw-mot', '--v60-lr-mult'):  # v30m3: trail loss; v30m5: PSR-mirror loss; v30m6: motion LF / detail; v60: lr of the new modules
    if k in sys.argv: cmd += [k, arg(k, '0')]
if '--tl-dis' in sys.argv: cmd.append('--tl-dis')
if '--v60' in sys.argv: cmd.append('--v60')  # v60: fast history + change features + rectified-history candidate (separate zero-init modules)
if '--run-until' in sys.argv: cmd += ['--run-until', arg('--run-until', '0')]
log('train start ' + tag)
with open(os.path.join(T, 'train_v%s.log' % tag), 'a' if '--resume' in sys.argv else 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN, env=dict(os.environ, PT_GPU_FRAC='0.85'))
log(f'train exit {r.returncode}')
if r.returncode == 0 and '--run-until' not in sys.argv:
    with open(os.path.join(T, 'mflick_v%s.log' % tag), 'w') as f:
        for ck in ['ckpt_tfsr30.pt', 'ckpt_tfsr%s_s%s.pt' % (tag, eve), 'ckpt_tfsr%s.pt' % tag]:
            if not os.path.exists(os.path.join(T, ck)): continue
            f.write('== %s\n' % ck); f.flush()
            subprocess.run(['python', '-u', 'mflick.py', ck, r'..\val_slow'], cwd=T, stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN)
    log('mflick done')
