# v10: v9 step 2000 -> 5x5 kernel with a edge-directed anisotropic prior (0.4 across, up to 1.2 render px along edges), along-edge no-shrink penalty on cold pixels, cold-edge L2.
# (was v9: v8 + learned 3x3 render-sample resampling kernel (--aa, cold-frame anti-aliasing), cold edge-gradient loss, more long static.
# Raw-sample candidates only on pixels with valid history (--cold-no-samples); heavy cold-start share / weighting.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aa-reset', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr9_s2000.pt',
       '--ckpt', 'ckpt_tfsr10.pt', '--out', r'..\bin\denoiser_tfsr_v10.bin',
       '--steps', '2500', '--eval-every', '1250', '--lr', '2e-4', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.5',
       '--cold-p', '0.5', '--in-clamp', '16']
with open(os.path.join(T, 'train_v10.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
