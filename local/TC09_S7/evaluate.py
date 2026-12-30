"""CPU evaluation CLI. Default mode checks only the 16 validation records.
Never creates a freeze, approval or final manifest."""
from common import *
import argparse,sys,os,math
import numpy as np
from PIL import Image
from collections import Counter
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TORCH_HOME']=str(s/'torch')
sys.dont_write_bytecode=True
sys.path.insert(0,str(tc/'tools'))
import verify
contract=load(base/'TC_NEXT/model_contract.json')
b=base/'TC09_B'
u=base/'TC09_U'
work=tc/'work'
split=work/'split.csv'
bn=[f'B{i:02}' for i in range(1,11)]
un=['ULP','M0','M1','M2','M3']
plan={'D1':bn+un,'D2':['M2','B08'],'D3':['M2']}
weights=s/'torch/hub/checkpoints/densenet121-a639ec97.pth'
def require(cond,msg):
    if not cond:raise ValueError(msg)
def inputs():
    for p,key in [(split,'split'),(b/'split.csv','split'),(work/'selection.json','selection'),(work/'policy.json','policy'),(u/'M2/best.pth','checkpoint'),(u/'M2/candidate.onnx','onnx')]:
        require(sha(p)==contract[key+'_sha256'],str(p))
    policy=load(work/'policy.json')
    require(all(policy[k]==contract[k] for k in ['T','tau','run_id','checkpoint_sha256','split_sha256']),'policy')
    hashes={}
    for k in bn+un:
        path=b/k/'head.pt' if k in bn else u/k/'best.pth'
        h=sha(path)
        require(h==load(path.with_name('done.json'))['head_sha256' if k in bn else 'checkpoint_sha256'],k)
        hashes[k]=h
    require(sha(weights).startswith('a639ec97'),'B08 backbone')
    return dict(runs=plan,hashes=hashes,contract_sha256=sha(base/'TC_NEXT/model_contract.json'),b08_backbone=sha(weights),model=contract['model_version'])
def authorize():
    approval=s/'approved.json'
    f=work/'freeze.json'
    if not approval.is_file() or not f.is_file():raise SystemExit('LOCKED: no approved final evaluation and freeze')
    a=load(approval)
    require(a['approved'] is True and a['freeze_sha256']==sha(f) and a['registration']==inputs(),'approval mismatch')
    lock=load(f)
    require(lock['main']=='M2' and all(lock[k]==contract[k] for k in ('checkpoint_sha256','policy_sha256','selection_sha256','split_sha256','T','tau')),'freeze mismatch')
    require(lock['baseline_heads']=={k:a['registration']['hashes'][k] for k in bn},'heads')
    known={r['sha256'] for r in table(split)}
    ids=set()
    for d in ['D2','D3']:
        p=ext/d/'manifest.csv'
        require(sha(p)==a['manifest_sha256'][d],d)
        rr=table(p)
        require(len(rr)>0 and (d!='D2' or set(r['y_true'] for r in rr)==set('0123')),'empty or labels')
        for r in rr:
            require(r['decision']=='KEEP' and r['dataset']==d and r['sample_id'] not in ids and r['sha256'] not in known,'duplicates or unreviewed')
            require((d=='D2' and r['y_true'] in list('0123')) or (d=='D3' and not r['y_true'] and r['group'] in ['other_species','other_tomato_disease','non_leaf_object']),'wrong group')
            path=(ext/r['file']).resolve()
            require(path.is_relative_to((ext/d).resolve()) and sha(path)==r['sha256'],'image hash')
            ids.add(r['sample_id'])
            known.add(r['sha256'])
    return a
def reader(r,d):
    if d in ['val','D1']:
        root=base/'tc09_local/d1/tomatocare_data'
        require(r['sample_id'].startswith('images/val/' if d=='val' else 'images/test/'),'role')
        p=root/r['sample_id']
    else:
        p=ext/r['file']
    require(sha(p)==r['sha256'],'image checksum')
    with Image.open(p) as im:
        x=np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/255
    cfg=contract['preprocessing']
    x=(x-np.array(cfg['mean'],np.float32))/np.array(cfg['std'],np.float32)
    return np.ascontiguousarray(x.transpose(2,0,1)[None])
def engine(k):
    if k=='M2':
        import onnxruntime as ort
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        sess=ort.InferenceSession(str(u/k/'candidate.onnx'),opt,providers=['CPUExecutionProvider'])
        return lambda x:sess.run(['logits'],{'image':x})[0][0]
    import torch
    torch.set_num_threads(2)
    def state(p):return torch.load(p,map_location='cpu',weights_only=True)
    if k=='B08':
        from torchvision.models import densenet121,DenseNet121_Weights
        require(load(b/k/'done.json')['weights']==str(DenseNet121_Weights.IMAGENET1K_V1),'B08 variant')
        model=densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier=torch.nn.Linear(1024,4)
        model.classifier.load_state_dict(state(b/k/'head.pt'),strict=True)
    else:
        require(k in un,'bad run')
        sys.path.insert(0,str(base/'TomatoCare'))
        from tomatocare.model import create_unireplknet_a
        model=create_unireplknet_a()
        model.load_state_dict(state(u/k/'best.pth')['state_dict'],strict=True)
    model.eval()
    @torch.inference_mode()
    def forward(x):return model(torch.from_numpy(x))[0].numpy()
    return forward
def prediction(k,r,z):
    z=np.array(z,dtype=float)
    require(z.shape==(4,) and np.isfinite(z).all(),'logits')
    v=z/(contract['T'] if k=='M2' else 1.)
    p=np.exp(v-v.max())
    p/=p.sum()
    c=float(p.max())
    t=contract['tau']
    status=('OK' if t is not None and c>=t else 'UNCERTAIN') if k=='M2' else ''
    return dict(run_id=k,sample_id=r['sample_id'],group=r.get('group',''),y_true=r['y_true'],y_pred=int(p.argmax()),
        confidence=c,status=status,**{f'z{i}':float(a) for i,a in enumerate(z)})
def score(rows,k,d):
    if d=='D3':
        def group(rr):
            n=len(rr)
            ok=sum(r['status']=='OK' for r in rr)
            return dict(n_valid=n,false_accept=ok,false_accept_rate=ok/n,uncertain=n-ok,review_rate=(n-ok)/n,technical_errors=0)
        return {g:group([r for r in rows if g=='all' or r['group']==g]) for g in ['all']+sorted({r['group'] for r in rows})}
    truth={r['sample_id']:int(r['y_true']) for r in rows}
    pred={r['sample_id']:(int(r['y_pred']),float(r['confidence'])) for r in rows}
    require(len(truth)==len(rows)>0,'count')
    return verify.score(truth,pred,contract['tau'] if k=='M2' else None)
def export(d,k,rr,folder):
    fn=engine(k)
    records=[]
    for r in rr:
        try:records.append(prediction(k,r,fn(reader(r,d))))
        except Exception as e:
            save(folder/(k+'_error.json'),dict(sample_id=r['sample_id'],technical_error=type(e).__name__,complete=False))
            raise
    dump(folder/(k+'.csv'),records)
    if d!='val':
        save(folder/(k+'.json'),score(records,k,d))
        if d!='D3':
            errors=sorted((r for r in records if int(r['y_true'])!=r['y_pred']),key=lambda r:-r['confidence'])[:20]
            save(folder/(k+'_errors.json'),errors)
    return records
def validate():
    save(s/'registration_draft.json',inputs())
    ids=load(base/'TC_NEXT/validation16.json')
    assert len(ids)==16
    val={r['sample_id']:r for r in table(split) if r['split']=='model'}
    rr=[val[r['sample_id']] for r in ids]
    for k in un+['B08']:
        pred=export('val',k,rr,s/'checks')
        ref={r['sample_id']:r for r in table((b if k in bn else u)/k/'predictions.csv')}
        match=sum(r['y_pred']==int(ref[r['sample_id']]['y_pred']) for r in pred)
        print(k,'matches validation reference',match,len(rr))
        require(match==16,'reference')
        if k=='M2':
            require(all(r['status']==q['expected_status'] and r['y_pred']==q['expected_top'] for r,q in zip(pred,ids)),'contract')
            print(Counter(r['status'] for r in pred))
    fixture=[prediction('M2',dict(sample_id=str(i),group='mock',y_true=''),z) for i,z in enumerate(([0]*4,[5,0,0,0]))]
    require(score(fixture,'M2','D3')['all']['false_accept']==1,'fixture D3')
    for i,r in enumerate(fixture):r['y_true']=str(i)
    require(score(fixture,'M2','D2')['correct']==1,'fixture D2')
    print('PASS synthetic aggregation only')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['validate','final'],default='validate',nargs='?')
    ap.add_argument('--dataset',choices=list(plan))
    args=ap.parse_args()
    if args.mode=='validate':
        require(not args.dataset,'validation only')
        (s/'checks').mkdir(exist_ok=True)
        return validate()
    auth=authorize()
    d=args.dataset
    require(d in plan,'specify dataset')
    folder=s/('results_'+d)
    folder.mkdir(exist_ok=False)
    rr=[r for r in table(split) if r['split']=='test'] if d=='D1' else table(ext/d/'manifest.csv')
    if d=='D1':
        require(len(rr)==820,'D1 count')
        truth={r['sample_id']:int(r['y_true']) for r in rr}
        for k in bn:
            p=b/k/'test/predictions.csv'
            require(sha(p)==auth['kaggle_predictions_sha256'][k],'approved Kaggle export')
            records=table(p)
            require(len(records)==len(truth) and {r['sample_id'] for r in records}==set(truth),'Kaggle ID mismatch')
            for r in records:
                require(r['run_id']==k and int(r['y_true'])==truth[r['sample_id']] and r['y_pred'] in list('0123') and 0<=float(r['confidence'])<=1,'Kaggle row')
            dump(folder/(k+'.csv'),records)
            save(folder/(k+'.json'),score(records,k,d))
    for k in plan[d]:
        if d=='D1' and k in bn:continue
        export(d,k,rr,folder)
    save(folder/'complete.json',dict(dataset=d,runs=plan[d],n=len(rr),approval=sha(s/'approved.json')))
if __name__=='__main__':main()

