"""Bind selected model policy and baseline heads after validation. Uses Python stdlib."""
from pathlib import Path
import argparse,json,math
from split import sha

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('baselines','split','policy','checkpoint','selection','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    data=read(a.policy);sel=read(a.selection)
    h=sha(a.split)
    if h!=sha(a.baselines/'split.csv') or data['split_sha256']!=h:raise ValueError('Different split')
    if sha(a.checkpoint)!=data['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    ids=['M0','M1','M2','M3']
    scores=sel['val_macro_f1']
    if set(scores)!=set(ids) or not all(0<=v<=1 for v in scores.values()):raise ValueError('Need M0-M3 Val model F1')
    run=max(ids,key=scores.get)
    if run!=data['run_id'] or sel['split_sha256']!=h:raise ValueError('Wrong selection')
    if not math.isfinite(data['T']) or data['T']<=0:raise ValueError('Bad T')
    eligible=[r['tau'] for r in data['sweep'] if r['coverage']>=.50 and r['accuracy_ok']>=.95]
    if data['tau']!=(min(eligible) if eligible else None):raise ValueError('Threshold inconsistency')
    heads={}
    for i in range(1,11):
        rid='B%02d'%i;d=a.baselines/rid
        info=read(d/'done.json')
        if (d/'failed.txt').exists() or info['run_id']!=rid or info['split_sha256']!=h or info['head_sha256']!=sha(d/'head.pt'):
            raise ValueError('Invalid baseline '+rid)
        heads[rid]=info['head_sha256']
    result=dict(split_sha256=h,baseline_heads=heads,main=run,checkpoint_sha256=sha(a.checkpoint),
                policy_sha256=sha(a.policy),selection_sha256=sha(a.selection),T=data['T'],tau=data['tau'])
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(run,'freeze SHA-256',sha(a.out))
if __name__=='__main__':main()
