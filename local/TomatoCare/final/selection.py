"""Independent validation and post-selection sensitivity. No evaluation images."""
from inputs import *
import re, collections, subprocess
import numpy as np
sys.path.insert(0,str(tc/'tools'))
import verify

val=subset('model')
truth={r['sample_id']:int(r['y_true']) for r in val}
assert len(truth)==408
write(work/'truth_model.csv',['sample_id','y_true'],truth.items())
main=['ULP','M0','M1','M2','M3']
ids=[f'B{i:02}' for i in range(1,11)]+main
preds={}
epochs={}
for key in ids:
    folder=(out if key in main else BASE/'TC09_B')/key
    info=read(folder/'done.json')
    assert info['split_sha256']==S
    if key in main:
        assert info['checkpoint_sha256']==sha(folder/'best.pth')
        hist=read(folder/'history.json')
        assert info['epoch']==max(hist,key=lambda r:r['validation']['macro_f1'])['epoch']
        if key!='ULP':
            assert info['source_sha256']==sha(out/'ULP/best.pth')
            for i,row in enumerate(hist,1):
                assert sha(folder/f'order_{i}.npy')==sha(out/'ULP'/f'order_{i}.npy')
    epochs[key]=info['epoch']
    pred=table(folder/'predictions.csv')
    z=np.load(folder/'logits.npy')
    assert z.shape==(408,4) and np.isfinite(z).all()
    assert [int(r['y_pred']) for r in pred]==z.argmax(1).tolist()
    np.testing.assert_allclose([float(r['confidence']) for r in pred],1/np.exp(z-z.max(1,keepdims=True)).sum(1),atol=2e-6)
    assert all(r['run_id']==key for r in pred)
    preds[key]=pred
cols=['run_id','sample_id','y_true','y_pred','confidence']
write(work/'val.csv',cols,([r[c] for c in cols] for pred in preds.values() for r in pred))
with (work/'verify_model.json').open('w') as f:
    subprocess.run([sys.executable,'-B',tc/'tools/verify.py',work/'truth_model.csv',work/'val.csv','--expected','408','--require',*ids],stdout=f,check=True)
scores=read(work/'verify_model.json')['runs']
for k,v in scores.items():
    m=read((out if k in main else BASE/'TC09_B')/k/'metrics.json')
    assert m['matrix']==v['matrix'] and abs(v['macro_f1']-m['macro_f1'])<1e-12
ms={k:scores[k]['macro_f1'] for k in main[1:]}
winner=max(ms,key=ms.get)
selection=dict(split_sha256=S,val_macro_f1=ms,run_id=winner,epoch=epochs[winner],checkpoint_sha256=sha(out/winner/'best.pth'))
path=work/'selection.json'
if path.exists():
    assert read(path)==selection
else:
    save(path,selection)
print(selection)
save(work/'contrasts.json',{a+'-'+b:ms[a]-ms[b] for a,b in [('M2','M0'),('M3','M1'),('M1','M0'),('M3','M2')]})

flags=table(BASE/'TC09_Review/TC09_Val408_flags.csv')
assert len(flags)==len(set(r['sample_id'] for r in flags))==408 and {r['sample_id']:int(r['y_true']) for r in flags}==truth
groups=collections.defaultdict(list)
for r in rows:
    match=re.match(r'(.+?leaf\s+)(\d+)',r['sample_id'].split('___')[-1].lower())
    if match:
        groups[(r['y_true'],match[1],int(match[2]))].append(r)
cross=[g for g in groups.values() if len(set(r['split'] for r in g))>1]
excluded={r['sample_id'] for g in cross if any(t['split']=='train' for t in g) for r in g if r['split']=='model'}
keep={r['sample_id']:truth[r['sample_id']] for r in flags if r['keep_for_sensitivity']=='1'}
assert len(keep)==360 and set(truth)-set(keep)==excluded and collections.Counter(truth[k] for k in excluded)=={0:25,2:23}
narrow={r['sample_id'] for r in table(work/'leaf_groups.csv') if r['cross_split']=='True'}
def stats(gg):
    return [len(gg),sum({'train','test'}<={r['split'] for r in g} for g in gg)]
result={}
for k in ('narrow','day','other'):
    gg=[g for g in cross if ('narrow' if any(r['sample_id'] in narrow for r in g) else 'day' if any(' day ' in r['sample_id'].lower() for r in g) else 'other')==k]
    result[k]=dict(counts=stats(gg),example=[r['sample_id'] for r in gg[0]] if gg else [])
result['broad']=stats(cross)
save(work/'group_comparison.json',result)
print(result)
summary=[]
small={}
for k,p in preds.items():
    a=scores[k]
    b=verify.score(keep,{r['sample_id']:(int(r['y_pred']),float(r['confidence'])) for r in p if r['sample_id'] in keep},None)
    small[k]=b
    summary.append([k,epochs[k],a['correct'],a['accuracy'],a['macro_f1'],a['recall'][1],a['matrix'][1][2],a['matrix'][2][1],b['correct'],b['macro_f1']])
save(work/'sensitivity.json',small)
write(work/'comparison.csv',['run','epoch','correct408','accuracy','macro_f1','early_recall','early_late','late_early','correct360','f1_360'],summary)

