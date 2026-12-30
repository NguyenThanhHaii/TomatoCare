"""Fit T on cal only, choose tau on threshold only. CSV sample_id,z0,z1,z2,z3"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import json,csv,argparse
from pathlib import Path
from split import sha, TARGETS

def load(path,truth,subset):
    with open(path,encoding='utf-8-sig',newline='') as f:r=list(csv.DictReader(f))
    ids=[i['sample_id'] for i in r]
    expect={k for k,v in truth.items() if v['split']==subset}
    if len(ids)!=len(set(ids)) or set(ids)!=expect or len(ids)!=sum(TARGETS[subset]):
        raise ValueError('Wrong IDs for '+subset)
    z=np.array([[float(v['z'+str(j)]) for j in range(4)] for v in r])
    if not np.isfinite(z).all():raise ValueError('Invalid logits')
    y=np.array([int(truth[k]['y_true']) for k in ids])
    if np.bincount(y,minlength=4).tolist()!=TARGETS[subset]:raise ValueError('Class count')
    return z,y

def logprobs(z,T):
    v=z/T
    return v-logsumexp(v,axis=1,keepdims=True)

def metrics(z,y,T):
    lp=logprobs(z,T);p=np.exp(lp)
    c=p.max(1);ok=p.argmax(1)==y
    ids=np.minimum((c*10).astype(int),9)
    ece=sum(abs((ok[j]-c[j]).sum()) for j in (ids==i for i in range(10)))/len(y)
    return dict(nll=float(-lp[np.arange(len(y)),y].mean()),ece=float(ece),
                brier=float(((p-np.eye(4)[y])**2).sum(1).mean()),accuracy=float(ok.mean()))
def fit(z,y,a,b):
    opt=minimize_scalar(lambda u:metrics(z,y,np.exp(u))['nll'],bounds=(-4,4),method='bounded')
    if not opt.success:raise RuntimeError(opt.message)
    T=float(np.exp(opt.x)) if opt.fun<metrics(z,y,1)['nll'] else 1.
    p=np.exp(logprobs(a,T));c=p.max(1);ok=p.argmax(1)==b
    sweep=[]
    for q in range(50,96,5):
        take=c>=q/100
        sweep.append(dict(tau=q/100,coverage=float(take.mean()),n_ok=int(take.sum()),
                          accuracy_ok=float(ok[take].mean()) if take.any() else None))
    eligible=[r for r in sweep if r['coverage']>=.5 and r['accuracy_ok']>=.95]
    return dict(T=T,tau=eligible[0]['tau'] if eligible else None,sweep=sweep,
                calibration_fit_before=metrics(z,y,1),calibration_fit_after=metrics(z,y,T))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('split','cal','threshold','checkpoint','run','out'):p.add_argument(name)
    args=p.parse_args()
    with open(args.split,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    truth={v['sample_id']:v for v in rows}
    if len(rows)!=len(truth):raise ValueError('Duplicated ID')
    policy=fit(*load(args.cal,truth,'cal'),*load(args.threshold,truth,'threshold'))
    policy.update(run_id=args.run,split_sha256=sha(args.split),checkpoint_sha256=sha(args.checkpoint),
                  cal_sha256=sha(args.cal),threshold_sha256=sha(args.threshold))
    with open(args.out,'x',encoding='utf-8') as f:json.dump(policy,f,indent=2,allow_nan=False)
