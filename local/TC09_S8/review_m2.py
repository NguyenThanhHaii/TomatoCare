"""Interim read-only check of M2 outputs. No models or images accessed."""
from check_results import *
S=O.parent/'TC09_S7'
E=O.parent/'TC09_External'
for d in ['D1','D2','D3']:
    if d=='D1':
        source=[r for r in rows(O.parent/'TC09/work/split.csv') if r['split']=='test']
        f=O/'raw'
    else:
        source=rows(E/d/'manifest.csv')
        f=S/('results_'+d)
        assert obj(f/'complete.json')['approval']==sha(S/'approved.json')
    truth={r['sample_id']:r['y_true'] for r in source}
    rr=rows(f/'M2.csv')
    validate(rr,truth,'M2')
    a=obj(f/'M2.json')
    if d=='D3':
        assert a['all']['false_accept']==sum(r['status']=='OK' for r in rr)
        print(d,len(rr),a['all']['false_accept'])
    else:
        assert a['matrix']==matrix(rr)
        print(d,len(rr),a['correct'])
        if d=='D1':
            for t in [1,0.45829121664014927]:print(t,calib(rr,t))
            write=sorted((r for r in rr if r['y_true']!=r['y_pred']),key=lambda r:(-float(r['confidence']),r['sample_id']))
            print('First errors',[(r['y_true'],r['y_pred'],r['confidence']) for r in write[:8]])
        else:
            for src in ['A','PlantDoc']:
                ids={r['sample_id'] for r in source if r['source']==src}
                print(src,sum(r['y_pred']==truth[r['sample_id']] for r in rr if r['sample_id'] in ids))
print('Verified M2 interim')
