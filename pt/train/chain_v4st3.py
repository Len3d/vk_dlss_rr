# Round 4: a middle point between v4_st (flicker 0.0008-0.0010, full detail) and
# v4_st2 (flicker ~0.0001, over-smoothed). Same recipe as round 3 but with the
# long-static share and multi-lag stability weight roughly halved.
import os, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(ROOT, 'train')
cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--data', r'..\data_hq', '--val', r'..\val_hq',
       '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0',
       '--data-long', r'..\data_static,..\data_flat_static,..\data_static2', '--val-long', r'..\val_static',
       '--long-frac', '0.35', '--lw', '3', '--static-avg-ref', '--init', 'ckpt_tfsr4_st.pt',
       '--ckpt', 'ckpt_tfsr4_st3.pt', '--out', r'..\bin\denoiser_tfsr_v4_st3.bin',
       '--steps', '1000', '--eval-every', '500', '--lr', '1.5e-4', '--mw', '4', '--gw', '0.5', '--ew', '0.5',
       '--warm', '8', '--ms', '--cw', '1', '--cold-p', '0.3', '--in-clamp', '16']
with open(os.path.join(T, 'train_v4st3.log'), 'w') as f:
    f.write(' '.join(cmd) + '\n'); f.flush()
    r = subprocess.run(cmd, cwd=T, stdout=f, stderr=subprocess.STDOUT)
print('training exit', r.returncode, time.ctime(), flush=True)
r = subprocess.run(['python', '-u', 'eval_v4.py', 'ckpt_tfsr4_st3.pt', '--in-clamp', '16'], cwd=T, capture_output=True, text=True, errors='replace')
open(os.path.join(T, 'eval_v4st3.txt'), 'w').write(r.stdout + r.stderr)
print('eval done', time.ctime(), flush=True)
print('all done', time.ctime(), flush=True)