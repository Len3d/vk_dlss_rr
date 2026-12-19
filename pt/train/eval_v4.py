# Evaluate a tfsr checkpoint on every v4 metric set. usage: python eval_v4.py ckpt.pt [extra train.py args...]
import subprocess, sys
ck, extra = sys.argv[1], sys.argv[2:]
SETS = [('hq', r'..\val_hq', r'..\val_static'), ('flat', r'..\val_flat', r'..\val_flat_static'), ('cornell(test)', '', r'..\test_cornell'), ('slow', '', r'..\val_slow')]
for name, v, vl in SETS:
    cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--eval-only', '--ckpt', ck, '--data', r'..\val_flat', '--val', v, '--val-fast', 'none',
           '--val-spec', 'none', '--fast-frac', '0', '--val-long', vl, '--static-avg-ref', '--ms'] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
    print(f'== {name}', flush=True)
    for line in r.stdout.splitlines():
        if 'scale' in line and 'PSNR' in line: print(line, flush=True)
    if r.returncode: print(r.stderr[-2000:])
