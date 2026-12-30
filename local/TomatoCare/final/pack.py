"""Create an immutable allowlisted validation evidence archive."""
import hashlib, zipfile, sys, subprocess, json
from pathlib import Path
base=Path(__file__).resolve().parents[2]
tc=base/'TC09'
w=tc/'work'
u=base/'TC09_U'
src=base/'TomatoCare/final'
aux=sys.argv[1]=='aux'
runs='R0 A1 A2 A3 LR1 LR2 BS1 BS2 AUG1 AUG2'.split() if aux else 'ULP M0 M1 M2 M3'.split()
def sha(b):
    return hashlib.sha256(b).hexdigest()
files={}
def add(p):
    files[p.relative_to(base).as_posix()]=p.read_bytes()
for p in src.glob('*.py'):
    add(p)
for name in ['STATUS.md','PROTOCOL.md','runs.csv','tools/verify.py','tools/policy.py','tools/collect.py','tools/split.py']:
    add(tc/name)
for name in ['environment.txt','split.csv','selection.json','policy.json','smoke.json']:
    add(w/name)
add(u/'cache.json')
add(src/'README.md')
for k in runs:
    d=u/k
    for pattern in ['*.json','*.csv','*.npy']:
        for p in d.glob(pattern):
            add(p)
    assert sha((d/'best.pth').read_bytes())==json.loads((d/'done.json').read_text())['checkpoint_sha256']
if not aux:
    for name in 'truth_model.csv val.csv verify_model.json comparison.csv contrasts.json sensitivity.json group_comparison.json cal.csv threshold.csv parity.json benchmark.json leaf_groups.py leaf_groups.csv'.split():
        add(w/name)
    for name in ['PROMPT_02.md','TC09_Val408_flags.csv']:
        add(base/'TC09_Review'/name)
    for name in ['features','main','selection','candidate']:
        add(base/'tc09_local'/(name+'.log'))
    add(u/'collect.log')
    for d in (base/'TC09_B').glob('B??'):
        for name in ['metrics.json','done.json','predictions.csv','logits.npy','history.json']:
            add(d/name)
else:
    add(tc/'STATUS_AUX.md')
    for name in ('legacy','supplementary','replay'):
        add(base/'tc09_local'/(name+'.log'))
    add(u/'aux_verify.json')
    add(u/'numeric.json')
    add(base/'tc09_local/numeric.log')
files['HEAD.txt']=subprocess.check_output(['git','-C',str(base/'TomatoCare'),'rev-parse','HEAD'])
files['SHA256SUMS.txt']=''.join(sha(b)+'  '+k+'\n' for k,b in sorted(files.items())).encode()
path=tc/('TC09_AUX.zip' if aux else 'TC09_S4-S6.zip')
with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
    for k,b in files.items():
        z.writestr(k,b)
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None and all(z.read(k)==b for k,b in files.items())
print(path,len(files),sha(path.read_bytes()))

