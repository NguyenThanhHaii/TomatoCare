"""Independent checkpoint replay. No cache. No policy or selection writes."""
from inputs import *
import numpy as np
from torch import nn
import zipfile
sys.path.insert(0,str(tc/'tools'))
import verify

assert sha(tc/'TC09_S4-S6.zip')=='e714e3978b48fbdba7780d0aa7e9e8084623bf38cfff0c1c18cb420148e54110'
with zipfile.ZipFile(tc/'TC09_S4-S6.zip') as z:
    for name in ['selection.json','policy.json','comparison.csv','parity.json']:
        assert z.read('TC09/work/'+name)==(work/name).read_bytes()
data,labels=batch('model')
summary={}
keys=sys.argv[1:]
for k in keys:
    d=out/k
    ck=d/'best.pth'
    info=read(d/'done.json')
    assert sha(ck)==info['checkpoint_sha256']
    assert abs(info['macro_f1']-max(r['validation']['macro_f1'] for r in read(d/'history.json')))<1e-12
    if k!='R0':
        cfg=read(d/'config.json')
        if k in ['A1','A2','A3','M0','M1','M2','M3']:
            assert cfg['source_sha256']==sha(out/'ULP/best.pth')
        else:
            assert cfg['head_init_hash']==read(out/'ULP/config.json')['head_init_hash']
        for i in range(1,int(cfg['epochs'])+1):
            assert sha(d/f'order_{i}.npy')==sha(out/'ULP'/f'order_{i}.npy')
    pred=table(d/'predictions.csv')
    val=subset('legacy816' if k=='R0' else 'model')
    truth={r['sample_id']:int(r['y_true']) for r in val}
    assert len(truth)==len(pred)==(816 if k=='R0' else 408)
    assert all(int(r['y_true'])==truth[r['sample_id']] for r in pred)
    score=verify.score(truth,{r['sample_id']:(int(r['y_pred']),float(r['confidence'])) for r in pred},None)
    assert score['matrix']==read(d/'metrics.json')['matrix'] and abs(score['macro_f1']-info['macro_f1'])<1e-12
    m=create_unireplknet_a()
    if k in ('A1','A2','A3'):
        for layer in read(d/'intervention.json')['after']:
            m.set_submodule(layer['name'],nn.Identity())
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    m.eval().cuda()
    if k=='R0':
        lookup={r['sample_id']:r for r in val}
        x=torch.stack([transform(image(lookup[r['sample_id']])) for r in pred])
    else:
        assert [r['sample_id'] for r in val]==[r['sample_id'] for r in pred]
        x=data
    with torch.no_grad():
        z=torch.cat([m(b.cuda()).cpu() for b in x.split(32)]).numpy()
    saved=np.load(d/'logits.npy')
    err=float(np.abs(saved-z).max())
    assert np.isfinite(z).all() and z.argmax(1).tolist()==[int(r['y_pred']) for r in pred]
    np.testing.assert_allclose(1/np.exp(saved-saved.max(1,keepdims=True)).sum(1),[float(r['confidence']) for r in pred],atol=2e-6)
    summary[k]=dict(**score,epoch=info['epoch'],max_full_replay_error=err,top1_agreement=len(pred),
                    seconds=info['total_wall_s'],peak_mib=info['peak_allocated_mib'],checkpoint_sha256=sha(ck))
    print(k,info['epoch'],score['correct'],score['macro_f1'],err,flush=True)
    save(out/'aux_verify.json',summary)

