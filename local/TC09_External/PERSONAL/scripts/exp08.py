"""EXP08. Offline only. Default action uses synthetic records only."""
from scan import P,E,sha,read,write,json,Image
import sys,re
def pair(parent,a,b):
    return dict(parent_id=parent,original_class=a[0],original_confidence=a[1],original_status=a[2],
                roi_class=b[0],roi_confidence=b[1],roi_status=b[2],
                confidence_difference=b[1]-a[1],changed=a[0]!=b[0])
def summary(rows):
    n=len(rows)
    def count(a,b):
        return sum(r['original_status']==a and r['roi_status']==b for r in rows)
    return dict(n=n,prediction_change_rate=sum(r['changed'] for r in rows)/n,
                OK_to_UNCERTAIN=count('OK','UNCERTAIN'),UNCERTAIN_to_OK=count('UNCERTAIN','OK'),
                mean_confidence_difference=sum(r['confidence_difference'] for r in rows)/n)
def check(ok):
    if not ok: raise SystemExit('LOCKED or invalid inputs')
def run():
    root=E.parent
    manifest=P/'manifests/ROI_manifest.csv'
    auth=P/'EXP08_approval.json'
    check(auth.is_file())
    a=json.loads(auth.read_text(encoding='utf-8-sig'))
    check(a['approved'] is True and a['roi_manifest_sha256']==sha(manifest))
    ids=a['approved_parent_ids']
    check(isinstance(ids,list) and ids and len(set(ids))==len(ids))
    rows=[r for r in read(manifest) if r['parent_id'] in ids]
    check(len(rows)==len(ids) and {r['parent_id'] for r in rows}==set(ids) and len({r['sha256'] for r in rows})==len(ids))
    for r in rows:
        i=r['parent_id']
        check(re.fullmatch('F[0-9]{3}',i) and r['proposed_group']=='TOMATO' and r['sample_id']==i+'_R1')
        for k,h,f in [('copy_path','copy_sha256',f'reviewed/{i}.png'),('roi_file','roi_sha256',f'roi/{i}_R1.png')]:
            check(r[k]==f and (P/f).resolve().is_relative_to(P) and sha(P/f)==r[h])
    contract=root/'TC_NEXT/model_contract.json'
    check(sha(contract)=='03900c4d97e25df46c7e654db5bf010d2e3255eb25241826f1e5949fc3ad3f55')
    c=json.loads(contract.read_text())
    model=root/'TC09_U/M2/candidate.onnx'
    check(sha(model)==c['onnx_sha256'] and sha(root/'TC09/work/policy.json')==c['policy_sha256'])
    import numpy as np,onnxruntime as ort
    cfg=c['preprocessing']
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    sess=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
    def predict(path):
        with Image.open(path) as im:
            x=np.array(im.convert('RGB').resize(tuple(cfg['image_size']),Image.Resampling.BILINEAR),np.float32)/255
        x=(x-np.array(cfg['mean'],np.float32))/np.array(cfg['std'],np.float32)
        z=np.array(sess.run([c['output_name']],{c['input_name']:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0],float)
        check(z.shape==(4,) and np.isfinite(z).all())
        v=z/c['T']
        p=np.exp(v-v.max())
        p/=p.sum()
        conf=float(p.max())
        return c['class_names'][p.argmax()],conf,'OK' if conf>=c['tau'] else 'UNCERTAIN'
    results=[pair(r['parent_id'],predict(P/r['copy_path']),predict(P/r['roi_file'])) for r in rows]
    out=P/'reports/EXP08'
    out.mkdir()
    write(out/'pairs.csv',results)
    (out/'summary.json').write_text(json.dumps(dict(**summary(results),approval_sha256=sha(auth),contract_sha256=sha(contract)),indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--run-approved']:run()
    else:
        a,b=('A',0.75,'OK'),('B',0.5,'UNCERTAIN')
        s=summary([pair('1',a,b),pair('2',b,a),pair('3',a,a)])
        check(s==dict(n=3,prediction_change_rate=2/3,OK_to_UNCERTAIN=1,UNCERTAIN_to_OK=1,mean_confidence_difference=0))
        print('Synthetic paired metrics PASS. No model loaded.')

