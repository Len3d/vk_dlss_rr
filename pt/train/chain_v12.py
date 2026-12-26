# v12: v11b weights + losses that match what the eye actually flags (no structure change, gentle fine-tune).
#   --halw  : positive low-frequency (9 / 17 px) bright excess = the wide dim plate a rejected firefly is smeared into.
#             v11b fixed the blotches by pooling levels 3/4 at 2x/4x, but the same box pooling spreads one 1spp outlier over
#             4x4..16x16 px; the old loss set (mean L1 + 5x5-median speck counting) rewarded lowering the peak, i.e. spreading.
#   --qtw   : hinge on |e| > --qt-thr instead of the mean, so only rare big artifacts get a gradient (mean L1 says nothing
#             about the worst spots, and a hard top-k quantile destabilised the step).
#   trust prior frozen at (4, 0.7): v11c let beta/tau drift (3.85->3.22 / 0.83->1.11) and bought fewer specks by blurring.
# attempt log: run 1 (halw 3 + top-k qtw 2, 5e-4) put 58% of the loss on qt and clipped the gradient (gn 2.0);
#              run 2 (halw 6 count-normalised + qtw 0.15) still degraded to 30.8 dB / LF32 15.6e-3 at eval 150.
#              this run: mean-normalised halo + hinge, 5e-5, 300 steps.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = ROOT  # this script lives next to train.py
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--afk', '--est', '--aa', '--aa-r', '2', '--aa-edge', '0.4,1.2,0.01', '--aaw', '1.0', '--cl2', '5', '--cold-no-samples',
       '--data', r'..\data_dyn,..\data_dyn_static,..\data_dyn_slow,..\data_hq,..\data_hq2,..\data_flat',
       '--val', r'..\val_dyn',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--data-fast', 'none',
       '--data-long', r'..\data_static,..\data_static2,..\data_flat_static,..\data_slow', '--val-long', r'..\val_static',
       '--long-frac', '0.4', '--long-t', '24', '--lw', '3', '--static-avg-ref',
       '--init', 'ckpt_tfsr11b.pt',
       '--ckpt', 'ckpt_tfsr12.pt', '--out', r'..\bin\denoiser_tfsr_v12.bin',
       '--steps', '250', '--eval-every', '125', '--lr', '8e-5', '--lr-min', '1e-5', '--new-lr-mult', '2',
       '--mw', '4', '--gw', '0.5', '--ew', '1.0', '--cew', '0', '--warm', '8', '--ms', '--cw', '3', '--lfw', '0.8',
       '--cold-p', '0.5', '--in-clamp', '16', '--v11', '--ffw', '8', '--bpw', '2',
       '--tp', '4,0.7', '--tp-lr-mult', '0',
       '--halw', '20', '--hal-thr', '0.006', '--qtw', '0', '--qt-thr', '0.03']
with open(os.path.join(T, 'train_v12.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PT_GPU_FRAC='0.85'))
print('training exit', r.returncode, time.ctime(), flush=True)
