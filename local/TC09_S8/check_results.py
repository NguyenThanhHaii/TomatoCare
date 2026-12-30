"""Independent offline check. Python 3.11+ standard library only. Never loads a model."""
from pathlib import Path
import sys,json,csv,math,hashlib,statistics as st
from collections import Counter
O=Path(__file__).resolve().parent
if not __debug__:raise SystemExit('Run without -O')
def rows(path):
    with (O/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(path):return json.loads((O/path).read_bytes())
def sha(path):return hashlib.sha256((O/path).read_bytes()).hexdigest()
def equal(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-9),(a,b)
def calc(r,temp):
    z=[float(r['z'+str(j)])/temp for j in range(4)]
    assert all(map(math.isfinite,z))
    v=[math.exp(x-max(z)) for x in z]
    return [x/sum(v) for x in v]
def validate(rr,truth,k):
    assert len(rr)==len(truth)==len({r['sample_id'] for r in rr})
    for r in rr:
        assert r['run_id']==k and truth[r['sample_id']]==r['y_true']
        p=calc(r,0.45829121664014927 if k=='M2' else 1)
        assert int(r['y_pred'])==p.index(max(p))
        assert abs(float(r['confidence'])-max(p))<1e-6
        assert r['status']==(('OK' if max(p)>=.55 else 'UNCERTAIN') if k=='M2' else '')
def matrix(rr):
    return [[sum(int(r['y_true'])==i and int(r['y_pred'])==j for r in rr) for j in range(4)] for i in range(4)]
def verify_cm(rr,a):
    c=matrix(rr)
    assert c==a['matrix'] and a['n']==len(rr)
    right=sum(c[j][j] for j in range(4))
    assert right==a['correct']==len(rr)-a['wrong']
    equal(a['accuracy'],right/len(rr))
    for i in range(4):
        v=c[i][i];x=sum(c[i]);y=sum(row[i] for row in c)
        for label,val in [('precision',v/y if y else 0),('recall',v/x if x else 0),('f1',2*v/(x+y) if x+y else 0)]:
            equal(a[label][i],val)
            equal(a['macro_'+label],st.mean(a[label]))
    if 'coverage' in a:
        ok=[r for r in rr if r['status']=='OK']
        bad=sum(r['y_true']!=r['y_pred'] for r in ok)
        assert bad==a['wrong_ok'] and len(ok)==a['ok_count']==len(rr)-a['review_count']
        equal(a['coverage'],len(ok)/len(rr))
        if ok:
            equal(a['selective_risk'],bad/len(ok))
            equal(a['accuracy_ok'],1-bad/len(ok))
def calib(rr,t):
    bins=[[] for _ in range(10)]
    losses=[];brier=[]
    for r in rr:
        p=calc(r,t);y=int(r['y_true']);v=max(p)
        bins[min(9,int(v*10))].append((p.index(v)==y)-v)
        losses.append(-math.log(p[y]))
        brier.append(sum((x-int(i==y))**2 for i,x in enumerate(p)))
    return dict(nll=st.mean(losses),brier=st.mean(brier),ece=sum(abs(sum(b)) for b in bins)/len(rr))
def main():
    if (O/'SHA256SUMS.txt').is_file():
        for line in (O/'SHA256SUMS.txt').read_text().splitlines():
            h,n=line.split('  ',1)
            assert (O/n).resolve().is_relative_to(O) and sha(n)==h,n
    m=obj('FINAL_METRICS.json')
    p=obj('protocol.json')
    assert m['protocol_sha256']==sha('protocol.json') and m['freeze_sha256']==sha('evidence/freeze.json')
    assert obj('complete.json')['metrics_sha256']==sha('FINAL_METRICS.json')
    assert list(m['D1'])==p['local_baselines']+['ULP','M0','M1','M2','M3']
    assert m['T']==0.45829121664014927 and m['tau']==.55
    for d,n in [('D1',820),('D2',40)]:
        rr=rows(d+'_RESULTS.csv')
        truth={r['sample_id']:r['y_true'] for r in rows(d+'_truth.csv')}
        assert len(truth)==n and len(rr)==n*len(m[d])
        for k,a in m[d].items():
            part=[r for r in rr if r['run_id']==k]
            validate(part,truth,k)
            verify_cm(part,a)
            if d=='D1' and k=='M2':
                for label,t in [('before',1),('after',m['T'])]:
                    for key,v in calib(part,t).items():equal(v,m['calibration'][label][key])
            if d=='D2':
                for g,q in m['D2_sources'][k].items():verify_cm([r for r in part if r['source']==g],q)
        print(d,len(rr),'rows verified')
    rr=rows('D3_RESULTS.csv')
    assert len(rr)==40
    validate(rr,{r['sample_id']:'' for r in rr},'M2')
    for k,a in m['D3'].items():
        part=[r for r in rr if k=='all' or r['group']==k]
        v=sum(r['status']=='OK' for r in part)
        assert v==a['false_accept']==len(part)-a['uncertain']
        equal(v/len(part),a['false_accept_rate'])
        equal(st.mean(float(r['confidence']) for r in part),a['confidence']['mean'])
    rr=rows('D4_ROI_RESULTS.csv')
    assert [r['parent_id'] for r in rr]==[f'F{i:03}' for i in range(25,39)]
    for r in rr:
        assert r['label_status']=='UNVERIFIED'
        equal(float(r['roi_confidence'])-float(r['original_confidence']),float(r['confidence_difference']))
    for k in ('roi','original'):
        equal(m['D4']['coverage'][k],sum(float(r[k+'_confidence'])>=.55 for r in rr)/14)
    equal(m['D4']['prediction_change_rate'],sum(r['original_class']!=r['roi_class'] for r in rr)/14)
    equal(m['D4']['mean_confidence_difference'],st.mean(float(r['confidence_difference']) for r in rr))
    print('D3 and D4 verified. PASS.')
if __name__=='__main__':main()
