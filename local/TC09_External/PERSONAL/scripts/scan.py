from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont
import hashlib,csv,json,itertools
P=Path(__file__).resolve().parents[1]
E=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows,cols=None):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,cols or rows[0].keys(),lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
def sheet(items,name,cols=3,W=360,H=300):
    if not items:items=[('No matching records',[])]
    for offset in range(0,len(items),cols*5):
        chunk=items[offset:offset+cols*5]
        page=Image.new('RGB',(cols*W,((len(chunk)+cols-1)//cols)*(H+34)),(239,243,241))
        pen=ImageDraw.Draw(page)
        for j,(label,paths) in enumerate(chunk):
            x=j%cols*W;y=j//cols*(H+34)
            pen.text((x+10,y+5),label,fill='#083d32',font=ImageFont.truetype('arial.ttf',18))
            for k,path in enumerate(paths):
                with Image.open(path) as pic:
                    w=W//len(paths)
                    pic.thumbnail((w-6,H-4))
                    page.paste(pic,(x+k*w+(w-pic.width)//2,y+30+(H-pic.height)//2))
        page.save(P/'contact_sheets'/f'{name}_{1+offset//(cols*5):02}.jpg',quality=91)
if __name__=='__main__':
    import numpy as np,imagehash
    from scipy.ndimage import laplace
    for d in 'inventory reviewed roi previews contact_sheets manifests reports'.split():(P/d).mkdir(exist_ok=True)
    rows=[]
    for i,p in enumerate(sorted(p for p in (P/'raw').rglob('*') if p.is_file()),1):
        group={'tomato':'TOMATO','other_leaves':'OTHER_LEAF','objects':'OBJECT'}.get(p.relative_to(P/'raw').parts[0],'NEED_REVIEW')
        id=f'F{i:03}'
        r=dict(sample_id=id,parent_id=id,source_type='self_captured',original_filename=p.name,relative_path=p.relative_to(P).as_posix(),capture_time='',plant_id='unknown',leaf_id='unknown',proposed_group=group,label_status='UNVERIFIED',width='',height='',sha256=sha(p),phash='',blur_score='',brightness='',duplicate_group='',roi_x='',roi_y='',roi_width='',roi_height='',review_status='PENDING',notes='',format='',orientation='',raw_size='',copy_sha256='',burst='',possible_leaf='',flags='')
        try:
            with Image.open(p) as img:
                img.load()
                ex=img.getexif()
                dt=ex.get_ifd(34665).get(36867) or ex.get(36867,'')
                r.update(format=img.format,orientation=ex.get(274,''),raw_size=str(img.size),capture_time=str(dt))
                im=ImageOps.exif_transpose(img).convert('RGB')
            im.info.clear()
            target=P/f'reviewed/{id}.png'
            im.save(target,compress_level=1)
            r.update(width=im.width,height=im.height,phash=str(imagehash.phash(im)),copy_sha256=sha(target))
            im.thumbnail((768,768))
            a=np.array(im.convert('L'),dtype=float)
            r.update(blur_score=round(float(laplace(a).var()),2),brightness=round(float(a.mean()),2))
            r['flags']=' '.join(t for t,v in [('blur',r['blur_score']<70),('lighting',not 45<=r['brightness']<=215),('low_res',min(r['width'],r['height'])<480)] if v)
        except Exception as e:r.update(review_status='NEED_REVIEW',notes=type(e).__name__)
        rows.append(r)
    write(P/'inventory/scan.csv',rows)
    for g,n in [('TOMATO','01_TOMATO_ORIGINAL'),('OTHER_LEAF','04_OTHER_LEAVES'),('OBJECT','05_OBJECTS')]:
        sheet([(r['sample_id'],[P/('reviewed/'+r['sample_id']+'.png')]) for r in rows if r['proposed_group']==g and r['copy_sha256']],n)
    for r in rows:print(r['sample_id'],r['raw_size'],r['capture_time'],r['flags'],r['notes'])

