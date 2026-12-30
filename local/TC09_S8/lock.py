"""S8 pre-registration, freeze and local runners. Use python -B, never -O."""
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
def write(f,d):
    with f.open('x',encoding='utf8') as h:json.dump(d,h,ensure_ascii=False,indent=2,allow_nan=False)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def inventory():
    f=G/'hashes.json'
    assert sha(f)=='feb6e1a2cbe29fcc31f19edc70c6f7f78336c2d1d6de16e71b2b641f65d1e697'
    expected=load(f)
    for k,h in expected.items():assert sha(R/k)==h,k
    return expected
def guard():
    a=ev.authorize()
    assert a['s8_protocol_sha256']==sha(V) and a['exp08_approval_sha256']==sha(U)
    p=load(V)
    assert p['registration']==a['registration'] and p['manifest_sha256']==a['manifest_sha256']
    for k,h in p['files'].items():assert sha(R/k)==h,k
    assert load(U)['freeze_sha256']==sha(F)
    print('S7 authorization + S8 protocol PASS',sha(V),flush=True)
def freeze():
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
    v=load(O/'validation.json')
    assert list(v['checks'])==ev.bn
    keys=[]
    for k,q in v['checks'].items():
        assert q['ref']==sha(ev.b/k/'predictions.csv') and q['head']==reg['hashes'][k]
        if q['eligible'] and q['hits']==q['n']==408 and q['max_conf_delta']<=.001:keys.append(k)
    for f in [O/'lab.py',O/'lock.py',O/'validation.json',P/'scripts/exp08.py',P/'scripts/scan.py',tc/'tools/policy.py',R/'TomatoCare/backend/m2.py',R/'.ui05_weights/sha256.json',*[R/'TomatoCare/research_local'/n for n in ['engine.py','artifacts.py','models.json']]]:
        files[f.relative_to(R).as_posix()]=sha(f)
    for d in D:
        with (ext/d/'manifest.csv').open('xb') as out:out.write((G/f'staging/{d}.candidate.csv').read_bytes())
    m={d:sha(ext/d/'manifest.csv') for d in D}
    write(V,dict(registered_utc=stamp(),registration=reg,files=files,manifest_sha256=m,local=v['local'],local_baselines=keys,
        amendment='S8 authorized local D1 baselines only by UI05 strict loader, Kaggle preprocessing, 408 matching top1 and max confidence delta <=0.001. No Kaggle Test claim. Other D1 runs via S7 export CPU. D2/D3 S7 final. D4 approved EXP08.',
        error_rule='M2 D1 only: first highest-confidence mistake in each Early/Late direction if present, then remaining by confidence descending, ties by sample_id, cap 20. Illustrate first 6.',
        D4=ids,roi_manifest_sha256=sha(roi),labels='UNVERIFIED',personal_D3=sorted(selected)))
    print('Registered before freeze',sha(V),keys)
    subprocess.run([sys.executable,'-B',str(tc/'tools/freeze.py'),str(ev.b),str(ev.split),str(ev.work/'policy.json'),str(ev.u/'M2/best.pth'),str(ev.work/'selection.json'),str(F)],check=True)
    write(U,dict(approved=True,approved_parent_ids=ids,roi_manifest_sha256=sha(roi),freeze_sha256=sha(F)))
    write(A,dict(approved=True,approved_utc=stamp(),freeze_sha256=sha(F),registration=reg,manifest_sha256=m,s8_protocol_sha256=sha(V),exp08_approval_sha256=sha(U)))
    (O/'raw').mkdir()
    guard()
def run(task):
    guard()
    if task=='D1':
        rr=[r for r in table(ev.split) if r['split']=='test']
        assert len(rr)==820
        for k in ['M2','ULP','M0','M1','M3']:
            path=O/'raw'/(k+'.csv')
            if path.exists():
                assert sha(path)==load(path.with_suffix('.receipt'))['sha256']
                continue
            print(stamp(),k,flush=True)
            ev.export('D1',k,rr,O/'raw')
            write(path.with_suffix('.receipt'),dict(sha256=sha(path),protocol=sha(V)))
    elif task in D:subprocess.run([sys.executable,'-B',str(s/'evaluate.py'),'final','--dataset',task],check=True)
    elif task=='D4':subprocess.run([sys.executable,'-B',str(P/'scripts/exp08.py'),'--run-approved'],check=True)
    else:assert task=='guard'
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1])

