from pathlib import Path
import sys,os,platform,time,json,hashlib,csv
R=Path(__file__).resolve().parent.parent
O=R/'TC09_S8'
sys.path[:0]=[str(R/'TomatoCare'),str(R/'TC09_S7')]
from common import *
from research_local import artifacts as art
from research_local.engine import baseline,CONTRACT,preprocess
import torch,torchvision,numpy as np
from torchvision import transforms
from PIL import Image
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
transform=transforms.Compose([transforms.Resize((224,224),antialias=True),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
def getx(r,subset):
    assert r['split']==subset and r['sample_id'].startswith('images/'+('val' if subset=='model' else 'test')+'/')
    root=R/'tc09_local/d1/tomatocare_data'
    p=(root/r['sample_id']).resolve()
    assert p.is_relative_to(root) and sha(p)==r['sha256']
    with Image.open(p) as im:
        im=im.convert('RGB')
        x=transform(im)
        assert np.array_equal(preprocess(im)[0],x.numpy())
        return x
def env():
    return dict(device=device,hardware=torch.cuda.get_device_name() if device=='cuda' else platform.machine(),python=platform.python_version(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),pillow=Image.__version__,batch=32,tf32=False)
def main():
    assert __debug__ and sys.argv[1] in ('model','test')
    subset=sys.argv[1]
    split=R/'TC09/work/split.csv'
    assert CONTRACT==load(R/'TC_NEXT/model_contract.json') and sha(split)==CONTRACT['split_sha256']==art.REG['split_sha256'] and CONTRACT['class_names']==art.REG['labels']
    reg=load(s/'registration_draft.json')
    cfgs={q['run_id']:q for q in art.REG['models']}
    assert list(cfgs)==reg['runs']['D1'][:10]
    if subset=='test':
        import subprocess
        subprocess.run([sys.executable,'-B',str(O/'lock.py'),'guard'],check=True)
        a=load(O/'protocol.json')
        assert a['local']==env()
        keys=a['local_baselines']
    else:keys=list(cfgs)
    print(subset,env())
    rr=[r for r in table(split) if r['split']==subset]
    assert len(rr)==len({r['sample_id'] for r in rr})==(408 if subset=='model' else 820)
    batches=[torch.stack([getx(r,subset) for r in rr[i:i+32]]) for i in range(0,len(rr),32)]
    checks={}
    for k in keys:
        cfg=cfgs[k]
        dest=O/'raw'/(k+'.csv')
        if subset=='test' and dest.exists():
            assert sha(dest)==load(dest.with_suffix('.json'))['sha256']
            continue
        folder=R/'TC09_B'/k
        assert sha(art.metadata(cfg))==reg['hashes'][k]
        bb=sha(art.backbone(cfg))
        net=baseline(cfg).to(device)
        with torch.inference_mode():
            z=torch.cat([net(x.to(device)).cpu() for x in batches])
            probs=z.softmax(1)
        del net
        assert tuple(z.shape)==(len(rr),4) and torch.isfinite(z).all()
        if subset=='model':
            v=table(folder/'predictions.csv')
            refs={r['sample_id']:r for r in v}
            assert len(v)==len(refs)==408 and set(refs)=={r['sample_id'] for r in rr}
            ref=[refs[r['sample_id']] for r in rr]
            assert all(q['run_id']==k and r['y_true']==q['y_true'] for r,q in zip(rr,ref))
            hits=sum(int(p.argmax())==int(r['y_pred']) for r,p in zip(ref,probs))
            delta=max(abs(float(p.max())-float(r['confidence'])) for r,p in zip(ref,probs))
            checks[k]=dict(arch=cfg['arch'],head=cfg['head_sha256'],backbone=bb,ref=sha(folder/'predictions.csv'),kaggle=load(folder/'done.json')['env'],n=408,hits=hits,max_conf_delta=delta,eligible=hits==408 and delta<=0.001)
            print(k,hits,delta)
        else:
            out=[dict(run_id=k,sample_id=r['sample_id'],group='',y_true=r['y_true'],y_pred=int(p.argmax()),confidence=float(p.max()),status='',**{'z'+str(j):float(v) for j,v in enumerate(l)}) for r,l,p in zip(rr,z,probs)]
            dump(dest,out)
            save(dest.with_suffix('.json'),dict(sha256=sha(dest),n=len(out),protocol=sha(O/'protocol.json')))
            print(k,'saved',len(out))
    if subset=='model':save(O/'validation.json',dict(local=env(),checks=checks))
if __name__=='__main__':main()
