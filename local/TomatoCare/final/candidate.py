"""Calibrate only a verified selection, compare offline CPU implementations."""
from inputs import *
from tomatocare.inference import preprocess, CONFIRMED_METADATA
import copy, subprocess
import numpy as np
import onnxruntime as ort
import onnx

sel=read(work/'selection.json')
rid=sel['run_id']
assert rid==max(sorted(sel['val_macro_f1']),key=sel['val_macro_f1'].get)
ck=out/rid/'best.pth'
assert sel['split_sha256']==S and sel['checkpoint_sha256']==sha(ck)
net=create_unireplknet_a().eval()
net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'],strict=True)
policy=work/'policy.json'
if not policy.exists():
    with torch.no_grad():
        net.cuda()
        for s in ['cal','threshold']:
            x,y=batch(s)
            z=torch.cat([net(b.cuda()).cpu() for b in x.split(16)])
            assert z.shape==(204,4) and torch.isfinite(z).all()
            write(work/(s+'.csv'),['sample_id','z0','z1','z2','z3'],([r['sample_id'],*l] for r,l in zip(subset(s),z.tolist())))
        net.cpu()
    subprocess.run([sys.executable,'-B',tc/'tools/policy.py',split,work/'cal.csv',work/'threshold.csv',ck,rid,policy],check=True)
p=read(policy)
assert p['run_id']==rid and p['checkpoint_sha256']==sha(ck) and p['split_sha256']==S
assert all(p[s+'_sha256']==sha(work/(s+'.csv')) for s in ('cal','threshold'))
print(p)
T0,tau=p['T'],p['tau']
def classify(z):
    x=z.astype(np.float64)/T0
    v=np.exp(x-x.max())
    conf=float(v.max()/v.sum())
    return dict(top=int(v.argmax()),confidence=conf,status='OK' if tau is not None and conf>=tau else 'UNCERTAIN')
items=[r for y in range(4) for r in sorted([r for r in subset('model') if int(r['y_true'])==y],key=lambda r:r['sample_id'])[:3]]
config=CONFIRMED_METADATA['preprocessing']
merged=copy.deepcopy(net).eval()
merged.reparameterize_unireplknet()
merged.eval()
file=out/rid/'candidate.onnx'
sample=torch.zeros(1,3,224,224)
torch.onnx.export(merged,sample,str(file),opset_version=17,input_names=['image'],output_names=['logits'],dynamo=False)
onnx.checker.check_model(str(file))
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
opts.inter_op_num_threads=1
start=time.perf_counter()
sess=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
cold=time.perf_counter()-start
assert sess.get_inputs()[0].shape==[1,3,224,224] and sess.get_outputs()[0].shape==[1,4]
def infer(x):
    return sess.run(None,{'image':x})[0]
records=[]
with torch.no_grad():
    for r in items:
        im=image(r)
        x=transform(im)[None]
        api=preprocess(im,config)
        assert np.array_equal(api,x.numpy())
        z=[net(x).numpy(),merged(x).numpy(),infer(api)]
        assert all(a.shape==(1,4) and a.dtype==np.float32 and np.isfinite(a).all() for a in z)
        outcomes=[classify(a) for a in z]
        errors=[float(np.abs(z[i]-z[j]).max()) for i,j in [(0,1),(0,2),(1,2)]]
        records.append(dict(sample_id=r['sample_id'],logits=[a.tolist()[0] for a in z],results=outcomes,errors=errors,
            match=len({(o['top'],o['status']) for o in outcomes})==1))
    err=max(max(row['errors']) for row in records)
    matched=sum(row['match'] for row in records)
    result=dict(**CONFIRMED_METADATA,run_id=rid,T=T0,tau=tau,onnx_sha256=sha(file),checkpoint_sha256=sha(ck),
        policy_sha256=sha(policy),max_abs=err,matched=matched,passed=matched==12 and err<=1e-4,
        order=['original','merged','ort'],error_order=['original-merged','original-ort','merged-ort'],samples=records)
    save(work/'parity.json',result)
    print('parity',matched,err)
    def bench(fn):
        for _ in range(10):
            fn()
        ms=[]
        for _ in range(100):
            t=time.perf_counter()
            fn()
            ms.append((time.perf_counter()-t)*1000)
        return dict(p50=float(np.percentile(ms,50)),p95=float(np.percentile(ms,95)),ms=ms)
    stats=dict(device='CPU',torch=torch.__version__,ort=ort.__version__,threads=2,batch_size=1,warmup=10,n=100,
        ort_session_init_s=cold,sample_id=items[-1]['sample_id'],onnx_mib=file.stat().st_size/2**20,
        original_params=sum(v.numel() for v in net.parameters()),merged_params=sum(v.numel() for v in merged.parameters()),
        preprocess=bench(lambda:preprocess(im,config)),original=bench(lambda:net(x)),merged=bench(lambda:merged(x)),ort_cpu=bench(lambda:infer(api)))
    save(work/'benchmark.json',stats)
    assert result['passed'], 'Parity failed, candidate isolated'

