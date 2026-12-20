# Round 5e: static distillation anchor over the FULL band. Round 5d (band 8 / lambda 4 / long-frac 0.35,
# per-item mask) pinned val_hq static flicker below the shipped baseline (0.00039 vs 0.00055) and restored the
# slow-motion gain (+1.3 .. +1.8 dB), but the real shot on bl_bathroom2 became grainier (wall high-pass sigma
# 1.097 -> 1.411, +29 %). Mechanism: an 8 px low-pass anchor leaves the high band unconstrained, so the reference
# loss relieves its residual gradient there. Here the anchor compares the raw tonemapped output (band 0), which
# closes that escape channel while still touching static items only.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(ROOT, 'train')
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq2',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0',
       '--data-long', r'..\data_static,..\data_flat_static', '--val-long', r'..\val_static',
       '--long-frac', '0.35', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr4_st3.pt',
       '--anchor-ckpt', 'ckpt_tfsr4_st3.pt', '--anchor-w', '4', '--anchor-band', '0',
       '--ckpt', 'ckpt_tfsr5_anch3.pt', '--out', r'..\bin\denoiser_tfsr_v5_anch3.bin',
       '--steps', '500', '--eval-every', '250', '--lr', '1e-4',
       '--mw', '4', '--gw', '0.5', '--ew', '0.5', '--warm', '8', '--ms', '--cw', '1',
       '--cold-p', '0.3', '--in-clamp', '16']
with open(os.path.join(T, 'train_v5anch3.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT)
print('training exit', r.returncode, time.ctime(), flush=True)
if r.returncode == 0:
    r = subprocess.run(['python', '-u', 'eval_dyn.py', 'ckpt_tfsr5_anch3.pt', '--in-clamp', '16'], cwd=T, capture_output=True, text=True, errors='replace')
    open(os.path.join(T, 'eval_v5anch3.txt'), 'w').write(r.stdout + r.stderr)
    print('dyn eval done', time.ctime(), flush=True)
    r = subprocess.run(['python', '-u', 'train.py', '--arch', 'tfsr', '--eval-only', '--ckpt', 'ckpt_tfsr5_anch3.pt',
                        '--data', r'..\val_flat', '--val', r'..\val_hq', '--val-fast', 'none', '--val-spec', 'none',
                        '--fast-frac', '0', '--val-long', r'..\val_static', '--static-avg-ref', '--ms', '--in-clamp', '16'],
                       cwd=T, capture_output=True, text=True, errors='replace')
    open(os.path.join(T, 'eval_v5anch3_hq.txt'), 'w').write(r.stdout + r.stderr)
    print('hq regression eval done', time.ctime(), flush=True)
print('all done', time.ctime(), flush=True)
