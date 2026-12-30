"""Validation-only runner. Completed checkpoints are immutable."""
from inputs import *
import numpy as np
from torch import nn
import random
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from torch.nn import functional as F

config={r['run_id']:r for r in table(tc/'runs.csv')}
def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)
def cache(s):
    info=read(out/'cache.json')
    path=local/(s+'_cache.pt')
    assert info['imagenet_sha256']==W and info['split_sha256']==S and info['transform']==str(transform)
    assert info[s]['sha256']==sha(path) and info[s]['max_error']<1e-4
    a,f,y=load(path)
    assert y.tolist()==[int(r['y_true']) for r in subset(s)]
    return a.cuda(),f.cuda(),y.cuda()

def metrics(y,z):
    p=z.argmax(1)
    cm=confusion_matrix(y,p,labels=range(4))
    pr,rc,f,_=precision_recall_fscore_support(y,p,labels=range(4),zero_division=0)
    return dict(n=len(y),correct=int(cm.trace()),accuracy=float(cm.trace()/len(y)),
        precision=pr.tolist(),recall=rc.tolist(),f1=f.tolist(),macro_precision=float(pr.mean()),
        macro_recall=float(rc.mean()),macro_f1=float(f.mean()),matrix=cm.tolist(),
        early_as_late=int(cm[1,2]),early_n=int(cm[1].sum()),early_recall=float(rc[1]))

def run(rid):
    cfg=config[rid]
    assert cfg['architecture']=='unireplknet_a'
    d=out/rid
    d.mkdir(exist_ok=True)
    ck=d/'best.pth'
    if (d/'done.json').exists():
        assert read(d/'done.json')['checkpoint_sha256']==sha(ck)
        print('Verified existing',rid)
        return
    if ck.exists():
        raise FileExistsError('Archive incomplete run before retry: '+rid)
    t=time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    ft=cfg['trainable']!='head'
    bs=int(cfg['batch'])
    m=start()
    source=W
    if cfg['init']=='ULP':
        parent=out/'ULP/best.pth'
        source=sha(parent)
        assert source==read(parent.with_name('done.json'))['checkpoint_sha256']
        m.load_state_dict(load(parent)['state_dict'],strict=True)
    a,f,y=cache('train')
    av,fv,yv=cache('model')
    val=subset('model')
    assert y.bincount().tolist()==[1113,700,1337,666] and yv.bincount().tolist()==[119,75,143,71]
    if rid.startswith('A') or rid=='R0':
        from extra import prepare
        val,yv,aug=prepare(rid,m,d,a,val,yv)
    else:
        aug=None
    groups={'head':m.head}
    if ft:
        groups.update(stage4=m.stages[3],norm=m.norm)
    params=[]
    for k,g in groups.items():
        g.requires_grad_(True)
        params.append(dict(params=g.parameters(),lr=float(cfg['head_lr' if k=='head' else 'stage_norm_lr'])))
    opt=torch.optim.AdamW(params,weight_decay=float(cfg['weight_decay']))
    rng=torch.Generator().manual_seed(42)
    weights=3816/(4*y.bincount().float())
    w=weights if cfg['loss']=='WCE' else torch.ones_like(weights)
    criterion=nn.CrossEntropyLoss(weight=w)
    frozen={k:v.clone() for k,v in m.state_dict().items() if not k.startswith(('head.','stages.3.','norm.') if ft else ('head.',))}
    bn={n:b for n,b in m.named_modules() if isinstance(b,nn.BatchNorm2d)}
    init_hash=hashlib.sha256(m.head.weight.detach().cpu().numpy().tobytes()).hexdigest()
    details=dict(**cfg,split_sha256=S,source_sha256=source,head_init_hash=init_hash,
        optimizer='AdamW',class_weights=w.tolist(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        total=sum(p.numel() for p in m.parameters()),trainable_params=sum(p.numel() for p in m.parameters() if p.requires_grad),
        bn_total=len(bn),seed_value=42,preprocessing=str(transform),cache_layer='stage4_input' if ft else ('none' if aug else 'norm'))
    save(d/'config.json',details)
    best=-1
    hist=[]
    for epoch in range(1,int(cfg['epochs'])+1):
        before=time.perf_counter()
        m.eval()
        for g in groups.values():
            g.train()
        assert all(b.training==(ft and n.startswith('stages.3.')) for n,b in bn.items())
        active=[n for n,b in bn.items() if b.training]
        counters={n:b.num_batches_tracked.item() for n,b in bn.items()}
        old={k:[p.detach().clone() for p in g.parameters()] for k,g in groups.items()}
        order=torch.randperm(len(y),generator=rng)
        np.save(d/f'order_{epoch}.npy',order.numpy())
        total=torch.zeros(3,device='cuda',dtype=torch.float64)
        for step,idx in enumerate(order.split(bs),1):
            opt.zero_grad(set_to_none=True)
            target=y[idx]
            if aug:
                z=m(aug(idx))
            else:
                z=m.head(features(m,a[idx]) if ft else f[idx])
            loss=criterion(z,target)
            loss.backward()
            if step==1:
                norms={k:torch.cat([p.grad.flatten() for p in g.parameters()]).norm().item() for k,g in groups.items()}
                assert all(np.isfinite(v) and v>0 for v in norms.values())
            opt.step()
            with torch.no_grad():
                ce=F.cross_entropy(z,target,reduction='none').double()
                wt=w[target].double()
                total+=torch.stack([(wt*ce).sum(),wt.sum(),ce.sum()])
        num,den,raw=total.tolist()
        delta={k:max((p.detach()-q).abs().max().item() for p,q in zip(g.parameters(),old[k])) for k,g in groups.items()}
        assert min(delta.values())>0 and np.isfinite(num)
        assert all(b.num_batches_tracked.item()==counters[n]+(step if n in active else 0) for n,b in bn.items())
        state=m.state_dict()
        assert all(torch.equal(state[k],v) for k,v in frozen.items())
        m.eval()
        with torch.no_grad():
            if rid=='R0':
                logits=torch.cat([m(b.cuda()) for b in aug.validation.split(bs)])
            else:
                logits=torch.cat([m.head(features(m,b)) for b in av.split(bs)]) if ft else m.head(fv)
            logits=logits.cpu()
            assert torch.isfinite(logits).all()
            scores=metrics(yv.cpu().numpy(),logits.numpy())
            scores['loss']=F.cross_entropy(logits,yv.cpu()).item()
        row=dict(epoch=epoch,loss=num/den,loss_numerator=num,loss_denominator=den,ce=raw/len(y),steps=step,
            order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),grad_norm=norms,max_delta=delta,
            bn_train=len(active),frozen_unchanged=True,seconds=time.perf_counter()-before,validation=scores)
        hist.append(row)
        save(d/'history.json',hist)
        print(rid,epoch,'loss',num/den,'F1',scores['macro_f1'],'s',row['seconds'],flush=True)
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            tmp=d/'pending.pth'
            torch.save(dict(state_dict={k:v.cpu() for k,v in state.items()},class_names=list(CLASS_NAMES),
                config=cfg,epoch=epoch,validation_metrics=scores,split_sha256=S,source_sha256=source),tmp)
            tmp.replace(ck)
            save(d/'metrics.json',dict(**scores,epoch=epoch,split=cfg['validation']))
            np.save(d/'logits.npy',logits.numpy())
            conf,pred=logits.softmax(1).max(1)
            write(d/'predictions.csv',['run_id','sample_id','y_true','y_pred','confidence'],
                [(rid,r['sample_id'],r['y_true'],p,c) for r,p,c in zip(val,pred.tolist(),conf.tolist())])
    m.load_state_dict(load(ck)['state_dict'],strict=True)
    with torch.no_grad():
        if rid=='R0':
            z=torch.cat([m(b.cuda()) for b in aug.validation.split(bs)])
        else:
            z=torch.cat([m.head(features(m,b)) for b in av.split(bs)])
        z=z.cpu().numpy()
        ref=np.load(d/'logits.npy')
        err=float(np.abs(z-ref).max())
        assert err<=1e-4 and (z.argmax(1)==ref.argmax(1)).all()
        assert metrics(yv.cpu().numpy(),z)['macro_f1']==best
    save(d/'done.json',dict(run_id=rid,reload_max_error=err,split_sha256=S,checkpoint_sha256=sha(ck),source_sha256=source,
        epoch=read(d/'metrics.json')['epoch'],macro_f1=best,steps=sum(r['steps'] for r in hist),
        total_wall_s=time.perf_counter()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))

if __name__=='__main__':
    for rid in sys.argv[1:]:
        run(rid)

