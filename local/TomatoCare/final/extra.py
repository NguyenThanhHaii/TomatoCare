"""Isolated stage 4 interventions and fresh per-step Train augmentation."""
from inputs import *
from torch import nn

def prepare(rid,m,d,a,val,yv):
    if rid in ('AUG1','AUG2'):
        images=[image(r) for r in subset('train')]
        steps=[T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.RandomHorizontalFlip(.5)]
        if rid=='AUG2':
            steps.extend([T.RandomRotation(10),T.ColorJitter(brightness=.15,contrast=.15)])
        tf=T.Compose(steps+[T.ToTensor(),T.Normalize(MEAN,STD)])
        save(d/'augmentation.json',dict(transform=str(tf),train_only=True))
        def aug(idx):
            return torch.stack([tf(images[i]) for i in idx.tolist()]).cuda()
        return val,yv,aug
    targets={'A1':['stages.3.0.se','stages.3.1.se'],
             'A2':['stages.3.0.act.1','stages.3.1.act.1'],
             'A3':['stages.3.1']}[rid]
    expected={'A1':'SEBlock','A2':'GRNwithNHWC','A3':'UniRepLKNetBlock'}[rid]
    def inspect():
        hits=[]
        handles=[]
        def hook(name):
            def record(mod,inputs,output):
                assert inputs[0].shape==output.shape
                hits.append(dict(name=name,module=type(mod).__name__,shape=list(output.shape),
                                 change=float((output-inputs[0]).abs().max())))
            return record
        for name in targets:
            handles.append(m.get_submodule(name).register_forward_hook(hook(name)))
        with torch.no_grad():
            logits=m.head(features(m,a[:16]))
        for h in handles:
            h.remove()
        assert len(hits)==len(targets)
        return hits,logits
    before,z=inspect()
    assert all(row['module']==expected and row['change']>0 for row in before)
    for name in targets:
        m.set_submodule(name,nn.Identity())
    after,modified=inspect()
    err=float((z-modified).abs().max())
    save(d/'intervention.json',dict(before=before,after=after,max_logit_change=err))
    assert all(row['module']=='Identity' and row['change']==0 for row in after) and err>0
    return val,yv,None

