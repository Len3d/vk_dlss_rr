# v15: v12 weights + the v11c speck loss (one variable against v12).
#   v12 has the best quality (bathroom 35.08 dB, val 1.5x 33.50) but kept v10-level specks (17.7/f, cold 43.8) and its static
#   flicker rose 3.5x vs v11b; v11c's speck loss cut specks to 7.1/f and gave the lowest flicker, without using the trust gate
#   (v11c raw trust at outliers is ~1.0 too), so it should still work from v12 whose a18 is saturated.
#   trust prior stays frozen at (4, 0.7) as in v12.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr12.pt',
       '--ckpt', 'ckpt_tfsr15.pt', '--out', r'..\bin\denoiser_tfsr_v15.bin',
       '--steps', '900', '--eval-every', '300', '--lr', '8e-5', '--lr-min', '1e-5', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.8',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '8', '--bpw', '2',
       '--tp', '4,0.7', '--tp-lr-mult', '0',
       '--halw', '20', '--hal-thr', '0.006', '--qtw', '0', '--qt-thr', '0.03',
       '--spw', '2', '--sp-k', '1e-2']
import sys
resume = '--resume' in sys.argv  # continue from ckpt_tfsr15.pt (weights + Adam state + step), appending to the log
if resume: cmd.append('--resume')
with open(os.path.join(T, 'train_v15.log'), 'a' if resume else 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
