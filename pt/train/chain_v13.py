# v13: v12 weights + method 1 from the halo analysis (structure change, coarse levels only).
#   --trim : levels 3 / 4 pyramid inputs are formed with a per-channel trimmed mean (the maximum of the 4 samples of every
#            2x2 block is dropped) instead of the 2x2 box mean. The wide dim disks are not a loss-weighting problem: the box
#            mean folds 1/4 of a 1spp firefly into level 3 and 1/16 into level 4, and no output-space loss can put that energy
#            back on the right pixel. Trimming rejects the lone sample at the source; a genuine 1 px highlight still reaches the
#            output through levels 0-2, and the level-0 trust gate is left untouched.
#   everything else is the v12 recipe (symmetric 9/17 px halo, --lfw 0.8, --ffw 8, trust prior frozen at beta 4.0 / tau 0.7),
#   so this run changes one variable against v12.
# notes: v12 (run 4) reached val 1.72x 32.96 dB / LF32 5.123e-3 / edge 55.5%, val 1.0x 35.27 dB / 4.071e-3.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr12.pt',
       '--ckpt', 'ckpt_tfsr13.pt', '--out', r'..\bin\denoiser_tfsr_v13.bin',
       '--steps', '1800', '--eval-every', '300', '--lr', '8e-5', '--lr-min', '1e-5', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.8',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '8', '--bpw', '2',
       '--tp', '4,0.7', '--tp-lr-mult', '0',
       '--halw', '20', '--hal-thr', '0.006', '--qtw', '0', '--qt-thr', '0.03',
       '--trim']
with open(os.path.join(T, 'train_v13.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
