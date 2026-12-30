"""TomatoCare • deterministic partitions shared by Kaggle and local workers."""
from pathlib import Path
import csv, hashlib, json, random, collections, sys
NAMES=['Healthy','Early Blight','Late Blight','Leaf Mold']
TARGETS={'train':[1113,700,1337,666], 'model':[119,75,143,71],
         'cal':[60,37,72,35], 'threshold':[59,38,71,36], 'test':[240,150,286,144]}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def allocate(groups,limits):
    # Exact packing for the observed small number of duplicate groups, then singles.
    if sum(map(len,groups.values()))!=sum(limits.values()):raise ValueError('Wrong class count within validation')
    seq=sorted(groups)
    random.Random(42).shuffle(seq)
    multi=[k for k in seq if len(groups[k])>1]
    free=dict(limits)
    where={}
    def fill(i):
        if i==len(multi):return True
        k=multi[i]
        for s in sorted(free,key=lambda s:-free[s]):
            n=len(groups[k])
            if n<=free[s]:
                where[k]=s;free[s]-=n
                if fill(i+1):return True
                free[s]+=n
        return False
    if not fill(0):raise ValueError("Cannot partition without splitting duplicate groups")
    single=iter(k for k in seq if len(groups[k])==1)
    for s,n in free.items():
        for _ in range(n): where[next(single)]=s
    if len(where)!=len(groups):raise ValueError("Bad validation group count")
    return where
def partition(root,out):
    root,out=Path(root),Path(out)
    labels=json.loads((root/'labels.json').read_text(encoding='utf-8-sig'))
    if isinstance(labels,dict):
        for k in ('classes','class_to_idx','idx_to_class','labels'):
            if k in labels:labels=labels[k];break
    if labels not in [NAMES,dict(zip(NAMES,range(4))),{str(i):n for i,n in enumerate(NAMES)}]:
        raise ValueError("Check label order in labels.json")
    with (root/'metadata.csv').open(encoding='utf-8-sig',newline='') as f: data=list(csv.DictReader(f))
    records=[]; seen={}; paths=set()
    for d in data:
        label=d['label'].strip(); y=NAMES.index(label)
        if int(d['label_id'])!=y:raise ValueError('Label mismatch')
        s=d['split'].lower().strip()
        s={'validation':'val','training':'train','testing':'test','valid':'val'}.get(s,s)
        if s not in ('train','val','test'):raise ValueError(s)
        rel=Path(d['image_path'].strip().replace(chr(92),'/'))
        if rel.is_absolute() or '..' in rel.parts:raise ValueError(rel)
        p=(root/rel if rel.parts[0]=='images' else root/'images'/rel).resolve()
        if not p.is_relative_to((root/'images').resolve()) or p in paths:raise ValueError(p)
        paths.add(p)
        h=sha(p)
        if h!=d['sha256'].strip().lower():raise ValueError(f'Checksum mismatch {rel}')
        if seen.setdefault(h,(s,y))!=(s,y):raise ValueError('Duplicate across splits/classes')
        records.append(dict(sample_id=p.relative_to(root.resolve()).as_posix(),y_true=y,sha256=h,split=s))
    for y in range(4):
        g=collections.defaultdict(list)
        for r in records:
            if r['y_true']==y and r['split']=='val':g[r['sha256']].append(r)
        dest=allocate(g,{s:TARGETS[s][y] for s in ('model','cal','threshold')})
        for h,items in g.items():
            for r in items:r['split']=dest[h]
    for s,ns in TARGETS.items():
        counts=[sum(r['split']==s and r['y_true']==i for r in records) for i in range(4)]
        if counts!=ns:raise ValueError((s,counts,ns))
    records.sort(key=lambda r:r['sample_id'])
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.pending')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
    if out.exists() and sha(out)!=sha(tmp):raise ValueError("Conflicting split, see .pending")
    tmp.replace(out)
    print('Split SHA-256',sha(out),'counts',{s:sum(ns) for s,ns in TARGETS.items()},'extra copies',len(records)-len(seen))
    return records
if __name__=='__main__' and '__file__' in globals():
    partition(sys.argv[1],sys.argv[2])
