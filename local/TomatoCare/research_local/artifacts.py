"""Prepare ImageNet files explicitly. The server never calls prepare()."""

import hashlib, json, os, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / ".ui05_weights"


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok):
    if not ok:
        raise ValueError("Artifact mismatch")


def metadata(cfg):
    folder = ROOT / "TC09_B" / cfg["run_id"]
    meta = read(folder / "done.json")
    require(
        all(
            meta[k] == v
            for k, v in cfg.items()
            if k not in ("in_features", "extractor")
        )
    )
    require(
        meta["split_sha256"] == REG["split_sha256"]
        and sha(folder / "head.pt") == cfg["head_sha256"]
    )
    return folder / "head.pt"


REG = read(HERE / "models.json")


def source(cfg):
    from torchvision import models

    url = models.get_weight(cfg["weights"]).url
    m = re.fullmatch(
        r"https://download\.pytorch\.org/models/([\w.-]+-([0-9a-f]{8,64})\.pth)", url
    )
    require(m)
    return url, *m.groups()


def backbone(cfg):
    _, name, prefix = source(cfg)
    expected = read(CACHE / "sha256.json")[name]
    p = CACHE / name
    require(expected.startswith(prefix) and sha(p) == expected)
    return p


def prepare():
    import torch, concurrent.futures
    from torchvision import models

    CACHE.mkdir(exist_ok=True)
    index = CACHE / "sha256.json"
    known = read(index) if index.exists() else {}

    def fetch(cfg):
        metadata(cfg)
        url, name, prefix = source(cfg)
        path = CACHE / name
        if not path.exists():
            choices = [
                ROOT / "TC09_S7/torch/hub/checkpoints" / name,
                Path(torch.hub.get_dir()) / "checkpoints" / name,
            ]
            cached = next(
                (q for q in choices if q.is_file() and sha(q).startswith(prefix)), None
            )
            if cached:
                shutil.copyfile(cached, path)
            else:
                torch.hub.download_url_to_file(
                    url, str(path), hash_prefix=prefix, progress=False
                )
        digest = sha(path)
        require(digest.startswith(prefix) and known.get(name, digest) == digest)
        print(cfg["run_id"], name, digest, flush=True)
        return name, digest

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        new = dict(pool.map(fetch, REG["models"]))
    index.write_text(json.dumps(new, indent=2))


if __name__ == "__main__":
    prepare()
