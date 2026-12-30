"""Locked data boundary for validation experiments."""
import csv, hashlib, io, json, sys, time
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms as T

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'TomatoCare'))
from tomatocare.model import CLASS_NAMES, create_unireplknet_a
from tomatocare.pretrained import FILENAME,load_imagenet_backbone
from tomatocare.data import MEAN, STD
tc = BASE/'TC09'
work = tc/'work'
local = BASE/'tc09_local'
out = BASE/'TC09_U'
out.mkdir(exist_ok=True)
split = work/'split.csv'
weights = local/FILENAME
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(path,fields,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(rows)
S=sha(split)
W=sha(weights)
assert S==sha(BASE/'TC09_B/split.csv')=='f3ecd9f4ca031aa9dcb9e79e0d3e2b0dab056d92e87f59efa54482aa9252e9de'
assert W=='a0ef11d8514590413a11493850e4882bb2c15c4c0203f97481158c7c58d76128'
assert CLASS_NAMES==('Healthy','Early Blight','Late Blight','Leaf Mold')
rows=table(split)
def subset(s):
    if s not in ('train','model','cal','threshold','legacy816'):
        raise ValueError('Locked split')
    return [r for r in rows if r['split']==s or (s=='legacy816' and r['split'] in ('model','cal','threshold'))]
def image(r):
    if r['split'] not in ('train','model','cal','threshold'):
        raise ValueError('Locked image')
    b=(local/'d1/tomatocare_data'/r['sample_id']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==r['sha256']
    return Image.open(io.BytesIO(b)).convert('RGB')
transform=T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize(MEAN,STD)])
def batch(s):
    rr=subset(s)
    return torch.stack([transform(image(r)) for r in rr]),torch.tensor([int(r['y_true']) for r in rr])
def start():
    m=create_unireplknet_a()
    load_imagenet_backbone(m,weights)
    torch.manual_seed(42)
    m.head=torch.nn.Linear(320,4)
    return m.cuda().eval().requires_grad_(False)
def stage_input(m,x):
    for i in range(3):
        x=m.stages[i](m.downsample_layers[i](x))
    return m.downsample_layers[3](x)
def features(m,x):
    return m.norm(m.stages[3](x).mean((-2,-1)))
torch.set_num_threads(2)
if __name__=='__main__':
    t=time.perf_counter()
    m=start()
    meta=dict(split_sha256=S,imagenet_sha256=W,transform=str(transform),layer='downsample_layers[3] and norm after GAP',classes=CLASS_NAMES)
    for s in ['train','model']:
        x,y=batch(s)
        print(s,x.shape,y.bincount(),flush=True)
        chunks=[]
        for b in x.split(32):
            a=stage_input(m,b.cuda())
            f=features(m,a)
            chunks.append((a.cpu(),f.cpu()))
        a,f=[torch.cat(v) for v in zip(*chunks)]
        err=(m(x[:16].cuda())-m.head(features(m,a[:16].cuda()))).abs().max().item()
        assert err<1e-4 and torch.isfinite(f).all()
        p=local/(s+'_cache.pt')
        torch.save((a,f,y),p)
        meta[s]=dict(sha256=sha(p),max_error=err,n=len(y),seconds_elapsed=time.perf_counter()-t)
        print(meta[s],flush=True)
        del x
    save(out/'cache.json',meta)

