# v16: v11c weights + v11c recipe, the hinge speck loss replaced by a smooth speck-energy loss (no threshold) + a static pop penalty.
#   v15 (v12 + hinge speck loss) only dimmed fireflies to just under the 0.04 hinge and kept them as per-frame flickers (dim pops
#   1.2/f vs v11c 0.1); v12's recipe (halo loss / ffw 8) is what let fresh outliers through. v11c is the most stable base
#   (flicker 0.068e-3, 7.1 specks/f, dim pops 0.1/f); this run pushes its remaining speck energy to zero without a plateau and
#   penalises any new isolated bright pixel on converged static views.
import os, sys, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr11c.pt',
       '--ckpt', 'ckpt_tfsr16.pt', '--out', r'..\bin\denoiser_tfsr_v16.bin',
       '--steps', '900', '--eval-every', '300', '--lr', '5e-5', '--lr-min', '1e-5', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.5',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '20', '--bpw', '2', '--tp', '4,0.7',
       '--sew', '6', '--popw', '10', '--se-c', '0.1', '--se-k', '1e-2']
# try 1 (quadratic knee 0.03, detached median): gn 5.5, other terms starved. try 2 (cubic knee 0.03, detached median): the
# one-sided dense push drifted flat areas dark, val 1.5x 29.8 dB @300. Try 3: gradient through the median (no DC push), knee 0.1,
# sew 2 / popw 2: healthy (val 33.30, bathroom 33.97 dB) but weaker than v11c's hinge on mid specks (8.7/f vs 7.1, pop term ~0);
# steps 300-900 resume from the try-3 step-300 checkpoint with sew 6 / popw 10.
resume = '--resume' in sys.argv  # continue from ckpt_tfsr16.pt (weights + Adam state + step), appending to the log
if resume: cmd.append('--resume')
with open(os.path.join(T, 'train_v16.log'), 'a' if resume else 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
