"""Independent checks for one split. No torch, no project imports.
python verify.py truth.csv predictions.csv --expected 820 --main M0 --threshold 0.85 > results_verify.json
Set threshold only to the real frozen value. Without it no selective metrics are computed.
"""
from pathlib import Path
import csv, argparse, math, json, hashlib

def read(path, cols):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rd = csv.DictReader(f)
        if not set(cols) <= set(rd.fieldnames or []): raise ValueError(f"{path}: need {cols}")
        for i,r in enumerate(rd,2):
            if None in r or any(not (r[k] or "").strip() for k in cols):
                raise ValueError(f"Bad record {i} in {path}")
            yield {k:(v or "").strip() for k,v in r.items()}

def label(x):
    if x not in ("0","1","2","3"): raise ValueError(f"Invalid label {x}")
    return int(x)

def score(truth, pred, tau):
    if set(truth) != set(pred):
        raise ValueError(f"Missing {len(set(truth)-set(pred))}, extra {len(set(pred)-set(truth))}")
    cm=[[0]*4 for _ in range(4)]
    ok=correct=0
    for k,y in truth.items():
        z,c=pred[k]
        cm[y][z]+=1
        if tau is not None:
            if c is None: raise ValueError("Missing confidence for selected model")
            if c>=tau:
                ok+=1
                correct+=int(y==z)
    n=len(truth)
    result={"n":n,"matrix":cm,"early_as_late":cm[1][2],"correct":sum(cm[i][i] for i in range(4))}
    result["accuracy"]=result["correct"]/n
    for name in ["precision","recall","f1"]:
        vals=[]
        for i in range(4):
            tp,real,guess=cm[i][i],sum(cm[i]),sum(row[i] for row in cm)
            top,bot={"precision":(tp,guess),"recall":(tp,real),"f1":(2*tp,real+guess)}[name]
            vals.append(top/bot if bot else 0)
        result[name]=vals
        result["macro_"+name]=sum(vals)/4
    if tau is not None:
        result.update(threshold=tau,coverage=ok/n,ok_count=ok,wrong_ok=ok-correct,
                      accuracy_ok=correct/ok if ok else None,review_count=n-ok)
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("truth",type=Path)
    a.add_argument("predictions",type=Path)
    a.add_argument("--expected",type=int,required=True)
    a.add_argument("--main")
    a.add_argument("--threshold",type=float)
    a.add_argument("--require",nargs="+",default=[])
    args=a.parse_args()
    if args.threshold is not None and (not args.main or not 0<=args.threshold<=1):
        a.error("threshold requires --main and must be in [0,1]")
    truth={}
    for r in read(args.truth,["sample_id","y_true"]):
        k=r["sample_id"]
        if k in truth: raise ValueError("Repeated truth ID: "+k)
        truth[k]=label(r["y_true"])
    if len(truth)!=args.expected or not truth: raise ValueError("Check truth count")
    counts=[list(truth.values()).count(i) for i in range(4)]
    if args.expected==820 and counts!=[240,150,286,144]: raise ValueError("Unexpected internal split")
    if args.expected==816 and counts!=[238,150,286,142]: raise ValueError("Unexpected validation split")
    runs={}
    for r in read(args.predictions,["run_id","sample_id","y_pred"]):
        k=r["sample_id"]
        rows=runs.setdefault(r["run_id"],{})
        if k in rows: raise ValueError("Repeated prediction ID: "+k)
        c=float(r["confidence"]) if r.get("confidence") else None
        if c is not None and (not math.isfinite(c) or not 0<=c<=1): raise ValueError("Invalid confidence")
        if "y_true" in r and (k not in truth or label(r["y_true"])!=truth[k]): raise ValueError("Wrong label in prediction export")
        rows[k]=(label(r["y_pred"]),c)
    missing=set(args.require)-set(runs)
    if not runs or missing or (args.main and args.main not in runs): raise ValueError(f"Check missing runs {missing} or main")
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    out={"truth_sha256":sha(args.truth),"prediction_sha256":sha(args.predictions),
         "counts":counts,"absent_labels":[i for i,n in enumerate(counts) if not n],
         "runs":{k:score(truth,v,args.threshold if k==args.main else None) for k,v in sorted(runs.items())}}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__": main()
