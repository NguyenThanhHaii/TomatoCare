"""Check the Kaggle archive against its split. Run after extracting TC09_B.zip."""
import csv,sys,json
from pathlib import Path
from split import sha, TARGETS
from verify import read,score,label

def check(root,subset):
    if subset not in ('model','test'):raise ValueError(subset)
    manifest=root/'split.csv'
    h=sha(manifest)
    rows=[r for r in read(manifest,['sample_id','y_true','split']) if r['split']==subset]
    truth={r['sample_id']:label(r['y_true']) for r in rows}
    if len(rows)!=len(truth) or [list(truth.values()).count(i) for i in range(4)]!=TARGETS[subset]:
        raise ValueError('Bad split')
    print('split_sha256',h)
    for i in range(1,11):
        rid='B%02d'%i
        folder=root/rid
        info=json.loads((folder/'done.json').read_text())
        if info['run_id']!=rid or (folder/'failed.txt').exists() or info['split_sha256']!=h or info['head_sha256']!=sha(folder/'head.pt'):
            raise ValueError('Check '+rid)
        d=folder if subset=='model' else folder/'test'
        m=json.loads((d/'metrics.json').read_text())
        pred={}
        for r in read(d/'predictions.csv',['run_id','sample_id','y_true','y_pred','confidence']):
            k=r['sample_id'];c=float(r['confidence'])
            if r['run_id']!=rid or k in pred or truth[k]!=label(r['y_true']) or not 0<=c<=1:
                raise ValueError('Bad row '+rid)
            pred[k]=(label(r['y_pred']),c)
        calc=score(truth,pred,None)
        if m['split']!=subset or m['matrix']!=calc['matrix'] or m['n']!=len(truth) or not all(abs(m[x]-calc[x])<1e-8 for x in ('macro_f1','accuracy')):
            raise ValueError('Metrics mismatch '+rid)
        print(rid,subset,calc['correct'],len(truth),'Macro-F1',calc['macro_f1'])
if __name__=='__main__':
    check(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'model')
