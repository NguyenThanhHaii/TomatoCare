"""Read-only verification. Use python -B, never -O."""
from pathlib import Path
import sys,subprocess,datetime,os,traceback
O=Path(__file__).resolve().parent
R=O.parent
sys.path[:0]=[str(R/'TC09_S7'),str(R/'TC_NEXT06')]
import evaluate as ev,precheck
from common import *
from PIL import Image,ImageOps,ImageChops
from collections import Counter
if not __debug__:raise SystemExit('Assertions required')
P=ext/'PERSONAL'
F=tc/'work/freeze.json'
A=s/'approved.json'
U=P/'EXP08_approval.json'
V=O/'protocol.json'
G=R/'TC06_AI'
D=['D2','D3']
def inventory():
    f=G/'hashes.json'
    assert sha(f)=='feb6e1a2cbe29fcc31f19edc70c6f7f78336c2d1d6de16e71b2b641f65d1e697'
    expected=load(f)
    for k,h in expected.items():assert sha(R/k)==h,k
    return expected
def verify_only():
    assert not any(p.exists() for p in [F,A,U,V,P/'reports/EXP08',s/'results_D1',s/'results_D2',s/'results_D3',*[ext/d/'manifest.csv' for d in D]])
    files=inventory()
    reg=ev.inputs()
    assert reg==load(s/'registration_draft.json')
    c=ev.contract
    assert c['class_names']==['Healthy','Early Blight','Late Blight','Leaf Mold'] and c['model_version']=='m2-a763909c359c' and c['T']==0.45829121664014927 and c['tau']==0.55
    assert c['preprocessing']==dict(color_mode='RGB',image_size=[224,224],resize='exact',interpolation='bilinear',mean=[.485,.456,.406],std=[.229,.224,.225])
    assert load(ev.work/'selection.json')['epoch']==load(ev.u/'M2/done.json')['epoch']==2
    for k in ('cal','threshold'):assert sha(ev.work/(k+'.csv'))==load(ev.work/'policy.json')[k+'_sha256']
    split=table(ev.split)
    test=[r for r in split if r['split']=='test']
    assert len(split)==len(set(r['sample_id'] for r in split))==5452
    assert [sum(r['y_true']==str(i) for r in test) for i in range(4)]==[240,150,286,144]
    root=R/'tc09_local/d1/tomatocare_data'
    assert all(r['sample_id'].startswith('images/test/') and (root/r['sample_id']).resolve().is_relative_to(root/'images/test') and (root/r['sample_id']).is_file() for r in test)
    d2=table(s/'D2_draft.csv')
    d3=table(P/'manifests/D3_mixed_proposal.csv')
    precheck.check_rows(d2,d3)
    inv={r['sample_id']:r for r in table(P/'inventory/personal_inventory.csv')}
    selected=set()
    known={r['sha256'] for r in split}
    for d,rr in zip(D,[d2,d3]):
        for r in rr:
            i=r['sample_id']
            f=(ext/r['file']).resolve()
            assert f.is_relative_to(ext/d) and r['dataset']==d and sha(f)==r['sha256'] and sha(f) not in known
            known.add(r['sha256'])
            with Image.open(f) as im:
                im.load()
                assert im.getexif().get(274,1)==1
                if d=='D2':assert r['group']==c['class_names'][int(r['y_true'])]
                if r['source_type']=='self_captured':
                    assert r['decision']=='REVIEW' and f==ext/f'D3/staged_personal/{i}.png' and im.format=='PNG'
                    q=inv[i]
                    assert q['copy_sha256']==sha(f)==sha(P/q['copy_path']) and sha(P/q['relative_path'])==q['sha256']
                    with Image.open(P/q['relative_path']) as raw:
                        x=ImageOps.exif_transpose(raw).convert('RGB')
                        assert im.size==x.size and ImageChops.difference(x,im).getbbox() is None
                    selected.add(i)
                    r.update(decision='KEEP',reason='Proposed after visual review for out-of-scope evaluation only')
                assert r['decision']=='KEEP'
        assert rr==table(G/f'staging/{d}.candidate.csv')
    assert selected==set(load(R/'TC_NEXT06/review05.json')['chosen']) and len(selected)==19
    roi=P/'manifests/ROI_manifest.csv'
    ids=[f'F{i:03}' for i in range(25,39)]
    assert [r['parent_id'] for r in table(roi)]==ids
    for r in table(roi):
        i=r['parent_id']
        assert r['label_status']=='UNVERIFIED' and r['copy_path']==f'reviewed/{i}.png' and r['roi_file']==f'roi/{i}_R1.png'
        assert sha(P/r['copy_path'])==r['copy_sha256'] and sha(P/r['roi_file'])==r['roi_sha256']
        x,y,w,h=[int(r['roi_'+k]) for k in ('x','y','width','height')]
        with Image.open(P/r['copy_path']) as im, Image.open(P/r['roi_file']) as crop:
            assert 0<=x<x+w<=im.width and 0<=y<y+h<=im.height and crop.size==(w,h) and ImageChops.difference(crop,im.crop((x,y,x+w,y+h))).getbbox() is None
    print('Checks passed: D1 metadata only, D2/D3 80 files, 19 personal PNG, D4 14 exact crops')

if __name__=='__main__':verify_only()
