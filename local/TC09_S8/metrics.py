from lock import *
import numpy as np, policy,verify,io,math
from contextlib import redirect_stdout
labels=ev.contract['class_names']
T=ev.contract['T']
tau=ev.contract['tau']
def calibrated(rows,temp):
    z=np.array([[float(r['z'+str(j)]) for j in range(4)] for r in rows])
    y=np.array([int(r['y_true']) for r in rows])
    p=np.exp(policy.logprobs(z,temp))
    m=policy.metrics(z,y,temp)
    conf=p.max(1)
    hit=y==p.argmax(1)
    bins=[]
    for j in range(10):
        a=np.minimum((conf*10).astype(int),9)==j
        bins.append(dict(bin=j,n=int(a.sum()),confidence=float(conf[a].mean()) if a.any() else None,accuracy=float(hit[a].mean()) if a.any() else None))
    m['bins']=bins
    assert abs(m['ece']-sum(b['n']*abs(b['accuracy']-b['confidence']) for b in bins if b['n'])/len(rows))<1e-10
    return m
def scores(rows,k):
    z=ev.score(rows,k,'D1')
    mat=np.array(z['matrix'])
    assert mat.sum()==len(rows) and mat.trace()==z['correct']
    z.update(wrong=z['n']-z['correct'],support=mat.sum(1).tolist(),late_as_early=int(mat[2,1]))
    if k=='M2':
        z['selective_risk']=z['wrong_ok']/z['ok_count'] if z['ok_count'] else None
        z['review_rate']=z['review_count']/len(rows)
    return z
def validate(rr,truth,k):
    assert len(rr)==len(truth)==len(set(x['sample_id'] for x in rr))
    for r in rr:
        t=truth[r['sample_id']]
        assert k==r['run_id'] and t['y_true']==r['y_true']
        v=ev.prediction(k,t,[r['z'+str(i)] for i in range(4)])
        assert int(r['y_pred'])==v['y_pred'] and abs(float(r['confidence'])-v['confidence'])<1e-6 and r['status']==v['status']
        r['source']=t.get('source','D1')
        assert r['group']==t.get('group','')
def independent(d,rows,combined,results):
    truth=O/(d+'_truth.csv')
    dump(truth,[dict(sample_id=r['sample_id'],y_true=r['y_true']) for r in rows])
    path=O/(d+'_RESULTS.csv')
    dump(path,combined)
    out=subprocess.check_output([sys.executable,'-B',str(tc/'tools/verify.py'),str(truth),str(path),'--expected',str(len(rows)),'--main','M2','--threshold',str(tau),'--require',*results])
    check=json.loads(out)
    assert set(check['runs'])==set(results)
    for k,values in check['runs'].items():
        assert all(results[k][key]==v for key,v in values.items())
    save(O/(d+'_verify.json'),check)
def dist(rr):
    v=np.array([float(r['confidence']) for r in rr])
    return dict(mean=float(v.mean()),**dict(zip(['min','p25','median','p75','max'],map(float,np.quantile(v,[0,.25,.5,.75,1])))),histogram_10=np.histogram(v,bins=np.linspace(0,1,11))[0].tolist())
def main():
    guard()
    prot=load(V)
    ids=prot['local_baselines']+ev.un
    m=dict(classes=labels,model=ev.contract['model_version'],T=T,tau=tau,freeze_sha256=sha(F),protocol_sha256=sha(V),missing_baselines=sorted(set(ev.bn)-set(ids)),D1={},D2={},D2_sources={})
    compare=[]
    for d,keys in [('D1',ids),('D2',ev.plan['D2']),('D3',['M2'])]:
        src=[r for r in table(ev.split) if r['split']=='test'] if d=='D1' else table(ext/d/'manifest.csv')
        truth={r['sample_id']:r for r in src}
        assert len(truth)==len(src)==(820 if d=='D1' else 40)
        folder=O/'raw' if d=='D1' else s/('results_'+d)
        if d!='D1':assert load(folder/'complete.json')==dict(dataset=d,runs=keys,n=len(src),approval=sha(A))
        combined=[]
        for k in keys:
            path=folder/(k+'.csv')
            if d=='D1':
                receipt=load(path.with_suffix('.json' if k in ev.bn else '.receipt'))
                assert receipt['sha256']==sha(path) and receipt['protocol']==sha(V)
            rr=table(path)
            validate(rr,truth,k)
            combined.extend(rr)
            if d=='D3':
                q=ev.score(rr,k,d)
                assert q==load(folder/'M2.json')
                for group,res in q.items():
                    res['confidence']=dist([r for r in rr if group=='all' or r['group']==group])
                m[d]=q
                m['D3_source']={g:ev.score([r for r in rr if r['source']==g],k,d)['all'] for g in sorted({r['source'] for r in rr})}
                continue
            z=m[d][k]=scores(rr,k)
            if d=='D2':
                m['D2_sources'][k]={g:scores([r for r in rr if r['source']==g],k) for g in ['A','PlantDoc']}
                assert all(a==z[b] for b,a in load(folder/(k+'.json')).items())
                z['delta_D2_minus_D1']={key:z[key]-m['D1'][k][key] for key in ['accuracy','macro_f1']} if k in m['D1'] else None
            row=dict(dataset=d,run=k,architecture=load(O/'validation.json')['checks'][k]['arch'] if k in ev.bn else 'UniRepLKNet-A',runtime='local ORT CPU' if k=='M2' else 'local PyTorch CPU')
            for key in ['n','correct','wrong','accuracy','macro_precision','macro_recall','macro_f1','early_as_late','late_as_early','coverage','ok_count','accuracy_ok','wrong_ok','review_count','selective_risk']:row[key]=z.get(key,'')
            for key in ['precision','recall','f1']:
                for j,name in enumerate(labels):row[key+'_'+name]=z[key][j]
            compare.append(row)
            if d=='D1' and k=='M2':
                m['calibration']={'before':calibrated(rr,1),'after':calibrated(rr,T)}
                wrong=sorted([r for r in rr if r['y_pred']!=r['y_true']],key=lambda r:(-float(r['confidence']),r['sample_id']))
                chosen=[]
                for a,b in [('1','2'),('2','1')]:
                    chosen.extend([r for r in wrong if r['y_true']==a and r['y_pred']==b][:1])
                chosen=(chosen+[r for r in wrong if r not in chosen])[:20]
                if chosen:dump(O/'ERRORS.csv',chosen)
                m['error_examples']=len(chosen)
        if d!='D3':independent(d,src,combined,m[d])
        else:dump(O/'D3_RESULTS.csv',combined)
    dump(O/'MODEL_COMPARISON.csv',compare)
    pairs=table(P/'reports/EXP08/pairs.csv')
    sm=load(P/'reports/EXP08/summary.json')
    assert sm['approval_sha256']==sha(U) and sm['contract_sha256']==sha(R/'TC_NEXT/model_contract.json')
    assert [r['parent_id'] for r in pairs]==prot['D4']
    for r in pairs:
        assert str(r['original_class']!=r['roi_class'])==r['changed']
        assert abs(float(r['confidence_difference'])-(float(r['roi_confidence'])-float(r['original_confidence'])))<1e-12
        for j in ['original','roi']:
            assert r[j+'_class'] in labels and 0<=float(r[j+'_confidence'])<=1 and r[j+'_status']==('OK' if float(r[j+'_confidence'])>=tau else 'UNCERTAIN')
        r['label_status']='UNVERIFIED'
    assert sm['prediction_change_rate']==sum(r['changed']=='True' for r in pairs)/14
    for a in ['OK','UNCERTAIN']:
        for b in ['OK','UNCERTAIN']:
            name=a+'_to_'+b
            n=sum(r['original_status']==a and r['roi_status']==b for r in pairs)
            assert sm.get(name,n)==n
            sm[name]=n
    sm['coverage']={j:sum(r[j+'_status']=='OK' for r in pairs)/14 for j in ['original','roi']}
    sm['changed_count']=sum(r['changed']=='True' for r in pairs)
    m['D4']=sm
    dump(O/'D4_ROI_RESULTS.csv',pairs)
    save(O/'FINAL_METRICS.json',m)
    save(O/'complete.json',dict(verified=stamp(),D1=ids,D2=ev.plan['D2'],D3=['M2'],D4_pairs=14,metrics_sha256=sha(O/'FINAL_METRICS.json')))
    print('VERIFIED',[(r['dataset'],r['run'],r['correct']) for r in compare])
if __name__=='__main__':main()
