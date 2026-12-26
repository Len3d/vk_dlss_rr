# Evaluate a tfsr checkpoint on the dynamic-scene sets (dump_dyn.py). usage: python eval_dyn.py ckpt.pt [extra train.py args...]
import subprocess, sys
ck, extra = sys.argv[1], sys.argv[2:]
SETS = [('dyn(move)', r'..\val_dyn'), ('dyn(static)', r'..\val_dyn_static'), ('dyn(slow)', r'..\val_dyn_slow'), ('cornell(anim, test)', r'..\test_cornell_anim')]
for name, v in SETS:
    cmd = ['python', '-u', 'train.py', '--arch', 'tfsr', '--eval-only', '--ckpt', ck, '--data', r'..\val_flat', '--val', v,
           '--val-fast', 'none', '--val-spec', 'none', '--fast-frac', '0', '--ms'] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
    print(f'== {name}', flush=True)
    for line in r.stdout.splitlines():
        if 'scale' in line and 'PSNR' in line: print(line, flush=True)
    if r.returncode: print(r.stderr[-2000:])