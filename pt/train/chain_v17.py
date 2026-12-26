# v17: anti-ghosting fine-tune of v16. v10 / v16 leave translucent trails behind moving objects over detailed backgrounds (cloth over
#   the armchair in bl_living_room_2): data_dyn's authored-scene clips have no moving objects (placement check rejected every spot),
#   and the per-pixel --mw term is met by denoising the ghost region rather than by dropping stale history. This run adds
#   data_dyn_obj (moving objects in all real training scenes, moving + static camera, oversampled 3x), doubles --mw, and adds the
#   low-passed ghost loss --gmw that only a lag bias (not residual noise) can pay. Everything else is v16's recipe (speck / pop terms).
# usage: python chain_v17.py [--skip-dump] [--resume]
import os, sys, time, subprocess
T = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(T)
log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)  # silent: no console windows (the renderer hides its own window in batch modes)

if '--skip-dump' not in sys.argv:
    log('dump start')
    with open(os.path.join(ROOT, 'dump_dynobj.log'), 'a') as f:
        r = subprocess.run(['python', '-u', 'dump_dynobj.py'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN)
    log(f'dump exit {r.returncode}')
    if not os.path.exists(os.path.join(ROOT, 'val_dyn_obj', 'bl_living_room_2', 'done')): log('val dump missing, abort'); sys.exit(1)

OBJ = r'..\data_dyn_obj'
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat,' + ','.join([OBJ] * 3),
       '--val', r'..\val_dyn,..\val_dyn_obj',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr16.pt',
       '--ckpt', 'ckpt_tfsr17.pt', '--out', r'..\bin\denoiser_tfsr_v17.bin',
       '--steps', '900', '--eval-every', '300', '--lr', '3e-5', '--lr-min', '1e-5', '--new-lr-mult', '2',
       '--mw', '8', '--gmw', '20', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.5',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '20', '--bpw', '2', '--tp', '4,0.7',
       '--sew', '6', '--popw', '10', '--se-c', '0.1', '--se-k', '1e-2']
resume = '--resume' in sys.argv
if resume: cmd.append('--resume')
log('train start')
with open(os.path.join(T, 'train_v17.log'), 'a' if resume else 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN, env=dict(os.environ, PT_GPU_FRAC='0.85'))
log(f'train exit {r.returncode}')
if r.returncode != 0: sys.exit(1)

ARCH = ['--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--cold-no-samples', '--v11', '--tp', '4,0.7']
EV = ['--eval-only', '--data', r'..\val_flat', '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--static-avg-ref', '--ms', '--in-clamp', '16']
G = os.path.join(ROOT, '_exp', 'ghost')
for name, ck, val in [('v16_obj', 'ckpt_tfsr16.pt', r'..\val_dyn_obj'), ('v17_obj', 'ckpt_tfsr17.pt', r'..\val_dyn_obj'),
                      ('v17_gl', 'ckpt_tfsr17.pt', r'..\val_dyn')]:
    extra = ['--val-long', r'..\val_static'] if val.endswith('val_dyn') else ['--val-long', '']
    with open(os.path.join(G, f'eval_{name}.log'), 'w') as f:
        r = subprocess.run(['python', '-u', 'train.py'] + ARCH + ['--ckpt', ck, '--val', val] + EV + extra, cwd=T, stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN)
    log(f'eval {name} exit {r.returncode}')

out = os.path.join(G, 'tfsr17'); os.makedirs(out, exist_ok=True)
with open(os.path.join(G, 'tfsr17.log'), 'w') as f:
    r = subprocess.run([os.path.join(ROOT, 'bin', 'PathTracer.exe'), '--scene', 'bl_living_room_2', '--anim', '9901', '--denoiser', 'tfsr17', '--test',
                        '--test-frames', '180', '--test-hold', '60', '--w', '1280', '--h', '720', '--out', out],
                       cwd=os.path.join(ROOT, 'bin'), stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN)
log(f'ghost sequence exit {r.returncode}')
log('all done')
