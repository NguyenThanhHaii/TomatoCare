"""Build a blind review queue. No predictions, no automatic selection of KEEP."""
from pathlib import Path
import argparse, csv, random, hashlib, datetime
from PIL import Image
from collections import Counter

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--date", type=datetime.date.fromisoformat, required=True)
    args = p.parse_args()
    origin = {"A":"10.17632/3mbnb82mxd.2", "B":"10.17632/93h9p62kg4.1"}
    with args.metadata.open(encoding="utf-8-sig", newline="") as f:
        known = {row["sha256"].strip().lower() for row in csv.DictReader(f)}
    if not known or not all(len(z)==64 and set(z)<=set("0123456789abcdef") for z in known):
        raise ValueError("Expected SHA-256 values from TomatoCare metadata")
    rng = random.Random(42)
    counts = Counter()
    rows, rejects = [], []
    for src, doi in origin.items():
        for y in range(4):
            folder = args.root/src/str(y)
            paths = sorted(x for x in folder.rglob("*") if x.is_file() and x.suffix.lower() in (".png",".jpg",".jpeg"))
            rng.shuffle(paths)
            for path in paths:
                name = path.relative_to(args.root).as_posix()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in known:
                    rejects.append((name, "duplicate"))
                    continue
                try:
                    with Image.open(path) as img:
                        img.verify()
                    with Image.open(path) as img:
                        img.load()
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    rejects.append((name,"unreadable"))
                    continue
                known.add(digest)
                counts[src,y]+=1
                rows.append([digest[:16],src,doi,"CC BY 4.0",str(args.date),name,y,counts[src,y],digest,"",""])
    if not rows:
        raise ValueError("No readable unique candidates. Check paths A/0 ... B/3.")
    with args.out.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow("sample_id source doi license retrieved file y_true rank sha256 decision reason".split())
        w.writerows(rows)
    for key in origin:
        print(key,[counts[key,y] for y in range(4)])
    print("Candidates only. Review near-duplicates and labels BEFORE scoring. Rejected",len(rejects))
    for item in rejects: print(*item)
if __name__=="__main__":
    main()
