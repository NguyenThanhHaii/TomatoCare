"""R0: retain legacy loader order, sanity draw, init and validation, omit final evaluation."""
from train import *
from tomatocare.data import LeafDataset,Record
from torch.utils.data import DataLoader,RandomSampler

d=out/'R0'
if __name__=='__main__':
    d.mkdir(exist_ok=False)
t=time.perf_counter()
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
gen=torch.Generator().manual_seed(42)
root=local/'d1/tomatocare_data'
index={r['sample_id']:r for r in rows}
ordered=[index[r['image_path']] for r in table(root/'metadata.csv') if r['split'] in ('train','val')]
tr=[r for r in ordered if r['split']=='train']
va=[r for r in ordered if r['split'] in ('model','cal','threshold')]
assert len(tr)==3816 and len(va)==816
def data(rr,flip):
    return LeafDataset([Record(root/r['sample_id'],int(r['y_true']),r['split']) for r in rr],train=flip)
class RecordedSampler(RandomSampler):
    def __iter__(self):
        self.order=[]
        for i in super().__iter__():
            self.order.append(i)
            yield i

if __name__=='__main__':
    ds=data(tr,True)
    sampler=RecordedSampler(ds,generator=gen)
    train=DataLoader(ds,batch_size=32,sampler=sampler,num_workers=2,pin_memory=True,generator=gen)
    valid=DataLoader(data(va,False),batch_size=32,num_workers=2,pin_memory=True)
    m=create_unireplknet_a()
    load_imagenet_backbone(m,weights)
    m.cuda().eval().requires_grad_(False)
    m.head.train().requires_grad_(True)
    with torch.no_grad():
        assert torch.isfinite(m(next(iter(train))[0].cuda())).all()
    opt=torch.optim.AdamW(m.head.parameters(),lr=.001,weight_decay=.05)
    save(d/'config.json',dict(**config['R0'],workers=2,source=W,split_sha256=S,sanity_batch=True))
    write(d/'train_ids.csv',['sample_id'],[[r['sample_id']] for r in tr])
    hist=[]
    best=-1
    frozen={k:v.clone() for k,v in m.state_dict().items() if not k.startswith('head.')}
    for epoch in range(1,6):
        begin=time.perf_counter()
        m.eval()
        m.head.train()
        raw=0
        old=m.head.weight.detach().clone()
        for step,(x,y) in enumerate(train,1):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x.cuda()),y.cuda())
            loss.backward()
            if step==1:
                norm=m.head.weight.grad.norm().item()
            opt.step()
            raw+=loss.item()*len(y)
        state=m.state_dict()
        delta=(m.head.weight-old).abs().max().item()
        assert norm>0 and delta>0 and all(torch.equal(state[k],v) for k,v in frozen.items())
        np.save(d/f'order_{epoch}.npy',sampler.order)
        m.eval()
        with torch.no_grad():
            z=torch.cat([m(x.cuda()).cpu() for x,_ in valid])
        assert torch.isfinite(z).all()
        score=metrics(np.array([int(r['y_true']) for r in va]),z.numpy())
        hist.append(dict(epoch=epoch,ce=raw/3816,validation=score,steps=step,grad_norm=norm,max_delta=delta,seconds=time.perf_counter()-begin))
        save(d/'history.json',hist)
        print('R0',epoch,hist[-1]['seconds'],score['macro_f1'])
        if score['macro_f1']>best:
            best=score['macro_f1']
            torch.save(dict(state_dict={k:v.cpu() for k,v in state.items()},epoch=epoch,class_names=list(CLASS_NAMES)),d/'best.pth')
            save(d/'metrics.json',dict(**score,epoch=epoch,split='legacy816'))
            np.save(d/'logits.npy',z.numpy())
            c,p=z.softmax(1).max(1)
            write(d/'predictions.csv',['run_id','sample_id','y_true','y_pred','confidence'],
                [('R0',r['sample_id'],r['y_true'],a,b) for r,a,b in zip(va,p.tolist(),c.tolist())])
    m.load_state_dict(load(d/'best.pth')['state_dict'],strict=True)
    save(d/'done.json',dict(run_id='R0',epoch=read(d/'metrics.json')['epoch'],macro_f1=best,
        checkpoint_sha256=sha(d/'best.pth'),total_wall_s=time.perf_counter()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))

