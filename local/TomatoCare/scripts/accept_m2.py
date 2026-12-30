"""Local Validation only. Compare HTTP with the independent TC_NEXT/preflight.py --ort log."""

import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import jsonschema
import numpy as np
import openapi_spec_validator
from PIL import Image

root = Path(__file__).resolve().parents[2]
url = sys.argv[1]
assert urlsplit(url).hostname in ("127.0.0.1", "localhost")


def load(name):
    return json.loads((root / "TC_NEXT" / name).read_text("utf-8-sig"))


rows = load("validation16.json")
spec = load("api/openapi.json")
model = load("model_contract.json")
log = (root / "preflight.log").read_text("utf-8-sig").splitlines()
assert log[-1].startswith("PASS 16")
refs = [json.loads(l) for l in log if l.startswith("{")]
client = httpx.Client(base_url=url, timeout=30, trust_env=False)
live = client.get("/openapi.json").json()
openapi_spec_validator.validate(live)


def check(r):
    path = r.request.url.path
    method = r.request.method.lower()
    assert r.status_code == 200, (r.status_code, r.text[:200])
    body = r.json()
    for contract in (spec, live):
        operation = contract["paths"][path][method]
        schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        jsonschema.Draft202012Validator(
            {"components": contract["components"], **schema},
            format_checker=jsonschema.FormatChecker(),
        ).validate(body)
    assert r.headers["X-Request-ID"] == body["meta"]["request_id"]
    return body["data"]


check(client.get("/api/v1/health"))
info = check(client.get("/api/v1/model/info"))
assert (
    info["classes"] == model["class_names"]
    and info["temperature"] == model["T"]
    and info["threshold"] == model["tau"]
)
assert info["model"] == {"name": "UniRepLKNet-A", "version": model["model_version"]}
result = {"version": model["model_version"], "original12": [], "extra4": []}
lat = []
for idx, (sample, ref) in enumerate(zip(rows, refs, strict=True)):
    sid = sample["sample_id"]
    assert (
        sid.startswith("images/val/")
        and ".." not in Path(sid).parts
        and ref["sample_id"] == sid
    )
    data = (root / "tc09_local/d1/tomatocare_data" / sid).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sample["sha256"]
    with Image.open(io.BytesIO(data)) as im:
        orientation = im.getexif().get(274, 1)
    start = time.perf_counter()
    r = client.post("/api/v1/predict", files={"file": ("leaf.jpg", data, "image/jpeg")})
    elapsed = (time.perf_counter() - start) * 1000
    lat.append(elapsed)
    d = check(r)
    probs = [d["probabilities"][c] for c in model["class_names"]]
    delta = max(abs(a - b) for a, b in zip(probs, ref["probabilities"], strict=True))
    assert (
        delta <= 1e-6
        and d["prediction_status"] == ref["status"]
        and d["model"] == info["model"]
        and d["predicted_class"] == info["classes"][ref["top"]]
    ), (idx, orientation, delta)
    result[sample["group"]].append(
        dict(
            index=idx + 1,
            exif=orientation,
            top=ref["top"],
            status=ref["status"],
            probabilities=probs,
            max_abs_error=delta,
            http_ms=elapsed,
        )
    )
assert len(lat) == 16
result["http"] = {
    **{f"p{p}": float(np.percentile(lat, p)) for p in (50, 95, 99)},
    "errors": 0,
    "fallback": 0,
    "uncertain": sum(r["status"] == "UNCERTAIN" for r in refs),
    "n": len(lat),
}
print(
    result["http"],
    "max_abs_error",
    max(x["max_abs_error"] for g in ("original12", "extra4") for x in result[g]),
)
Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
