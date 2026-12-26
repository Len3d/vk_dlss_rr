# v11c: v11b recipe + speck loss (--spw 2 --sp-k 1e-2 (spw 5 / k 1e-3 diverged: loss 0.40 -> 0.84 in 150 steps, grad clip starved the other terms): harness-style 5x5-median speck detector, normalised by speck count): v11b's trust saturated (a18 ~ 8.5) and
# defeated the prior because no loss term valued speck removal; restarting from v11@900 keeps the trust gradient alive.
# v11b: v11@900 (v11@1800 drifted at constant lr: -0.5 dB val, more specks) + cosine lr to 2e-5 + learned trust outlier prior (trust logit a18 - beta * relu(l - max8 - tau), beta / tau learned, init 4 / 0.7): v11 left the trust
# head unused (sigmoid ~0.59 everywhere) and specks above v10; the untrained prior halves them (fix_v11 tp), training recovers the PSNR.
# (was v11: v10 -> affinity head sees the noisy radiance (4 outlier features), learned level-0 tap trust (firefly rejection), levels 3/4 as a
# 1/2 + 1/4 res pyramid (16x the samples at L4: cold-frame blotches); firefly (tonemapped high-pass overshoot) + cold band-pass losses.
# (was v10: v9 step 2000 -> 5x5 kernel with a edge-directed anisotropic prior (0.4 across, up to 1.2 render px along edges), along-edge no-shrink penalty on cold pixels, cold-edge L2.
# (was v9: v8 + learned 3x3 render-sample resampling kernel (--aa, cold-frame anti-aliasing), cold edge-gradient loss, more long static.
# Raw-sample candidates only on pixels with valid history (--cold-no-samples); heavy cold-start share / weighting.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr11_s900.pt',
       '--ckpt', 'ckpt_tfsr11c.pt', '--out', r'..\bin\denoiser_tfsr_v11c.bin',
       '--steps', '1200', '--eval-every', '400', '--lr', '1e-4', '--lr-min', '2e-5', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.5',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '20', '--bpw', '2', '--tp', '4,0.7', '--spw', '2', '--sp-k', '1e-2']
with open(os.path.join(T, 'train_v11c.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
