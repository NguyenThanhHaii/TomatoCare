"""Compare cached replay, direct GPU batches and TF32 settings on fixed model data."""
from inputs import *
import numpy as np
x,y=batch('model')
cache=local/'model_cache.pt'
assert sha(cache)==read(out/'cache.json')['model']['sha256']
a=torch.load(cache,map_location='cpu',weights_only=True)[0].cuda()
result=dict(cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
with torch.no_grad():
    for rid in ['M2','M3']:
        m=start()
        d=out/rid
        m.load_state_dict(torch.load(d/'best.pth',map_location='cpu',weights_only=True)['state_dict'],strict=True)
        ref=torch.from_numpy(np.load(d/'logits.npy'))
        def forward(b):
            return torch.cat([m(t.cuda()).cpu() for t in x.split(b)])
        def stat(p,q):
            return dict(max_abs=(p-q).abs().max().item(),labels_equal=int((p.argmax(1)==q.argmax(1)).sum()))
        def cached(t):
            return torch.cat([m.head(features(m,b)).cpu() for b in t.split(16)])
        fresh=torch.cat([stage_input(m,b.cuda()) for b in x.split(32)])
        direct=forward(32)
        same=forward(16)
        result[rid]=dict(cache_vs_saved=stat(cached(a),ref),recomputed_prefix_vs_saved=stat(cached(fresh),ref),
            repeated_direct=stat(direct,forward(32)),direct32_vs_saved=stat(direct,ref),
            direct16_vs_saved=stat(same,ref),direct32_vs_direct16=stat(direct,same))
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            result[rid]['direct32_vs_direct16_without_tf32']=stat(forward(32),forward(16))
        print(rid,result[rid])
save(out/'numeric.json',result)

