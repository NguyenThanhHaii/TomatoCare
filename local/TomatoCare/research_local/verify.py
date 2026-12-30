"""Local acceptance client. No file names, cookies or image bytes in results."""

import json, io, sys, hashlib, math, time, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import httpx

root = Path(__file__).resolve().parents[2]
lab = "http://127.0.0.1:8014"
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8012
assert port in (8012, 8013)
product = f"http://127.0.0.1:{port}"


def read(f):
    return json.loads((root / f).read_text("utf-8-sig"))


client = httpx.Client(trust_env=False, timeout=90)


def check(r):
    assert r.status_code == 200 and not r.headers.get("set-cookie"), r.status_code
    v = r.json()
    assert v["meta"]["request_id"] == r.headers["X-Request-ID"]
    return v["data"]


for _ in range(180):
    health = check(client.get(lab + "/health"))
    if health["state"] != "warming":
        break
    time.sleep(1)
print(health, flush=True)
assert len(health["available"]) == 11
spec = client.get(lab + "/openapi.json").json()
assert sum(len(v) for v in spec["paths"].values()) == 8
for path in [
    "/docs",
    "/swagger/swagger-ui.css",
    "/swagger/swagger-ui-bundle.js",
    "/icon.svg",
    "/",
]:
    assert client.get(lab + path).is_success
assert client.get(lab + "/api/v1/plants").status_code == 404
from openapi_spec_validator import validate as validate_openapi

validate_openapi(spec)
original = read("APP_EVIDENCE/openapi.json")
for path, methods in original["paths"].items():
    if "/experiments/" in path:
        assert spec["paths"][path] == methods, path
record = {}
for key in ["dataset", "models", "training", "comparison", "errors", "ablation"]:
    resp = client.get(lab + "/api/v1/experiments/" + key)
    assert "images/val/" not in resp.text
    record[key] = check(resp)["results"]
    if (root / "UI05_BACKUP/backend/lab.json").exists():
        prev = read("UI05_BACKUP/backend/lab.json")[key]
        if isinstance(prev, dict):
            assert all(record[key][k] == v for k, v in prev.items())
        else:
            assert prev == record[key]
m = {v["run"]: v for v in record["models"]}
assert [m[k]["correct"] for k in ["B08", "ULP", "M2"]] == [402, 387, 393]
assert m["M2"]["epoch"] == 2
d = record["dataset"]
assert (
    d["counts"] == [119, 75, 143, 71] and sum(d["split"].values()) + d["test"] == 5452
)
assert [
    round(v, 5) for v in [*d["cal_ece"], d["before"]["ece"], d["after"]["ece"]]
] == [0.06975, 0.0155, 0.05597, 0.03205]
conf = record["errors"]["M2"]
assert (conf[1][2], conf[2][1]) == (8, 4)
with (root / "TC_UI05/M2_epochs.csv").open(encoding="utf-8-sig") as f:
    for actual, ref in zip(record["training"]["M2"], csv.DictReader(f), strict=True):
        assert math.isclose(actual["loss"], float(ref["train_loss"])) and math.isclose(
            actual["macro_f1"], float(ref["macro_f1"])
        )
for idx, expected in [(69, [1, 1, 2, 2]), (46, [1, 2, 1, 1])]:
    row = record["comparison"][idx - 1]
    assert [
        row["truth"],
        *[row["predictions"][k] for k in ["M2", "B08", "ULP"]],
    ] == expected
assert [
    round((v["macro_f1"] - m["M2"]["macro_f1"]) * 100, 2)
    for v in record["ablation"]["runs"]
    if v["run"] in ("A1", "A2", "A3")
] == [1, 0.69, 1.20]


def compare(raw, suffix="jpg"):
    return client.post(
        lab + "/compare",
        files={
            "file": (
                "leaf." + suffix,
                raw,
                "image/png" if suffix == "png" else "image/jpeg",
            )
        },
    )


def validate(r):
    data = check(r)
    assert data["success"] == len(data["rows"]) == sum(data["votes"].values()) == 11
    assert [x["id"] for x in data["rows"]] == ["M2"] + [
        f"B{i:02}" for i in range(1, 11)
    ]
    for x in data["rows"]:
        p = x["probabilities"]
        assert len(p) == 4 and abs(sum(p.values()) - 1) < 1e-8 and x["inference_ms"] > 0
        assert x["confidence"] == max(p.values()) == p[x["predicted_class"]]
    return data


def timing(d):
    return dict(wall=d["wall_ms"], **{r["id"]: r["inference_ms"] for r in d["rows"]})


reg = read("TC_UI05/registry.json")
cases = read("TC_NEXT/validation16.json")
assert len(cases) == len(reg["validation16"]) == 16
logs = []
for i, (s, expected) in enumerate(zip(cases, reg["validation16"], strict=True)):
    path = s["sample_id"]
    assert (
        path == expected["sample_id"]
        and path.startswith("images/val/")
        and ".." not in Path(path).parts
    )
    raw = (root / "tc09_local/d1/tomatocare_data" / path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == s["sha256"]
    data = validate(compare(raw))
    top = {r["id"]: reg["labels"].index(r["predicted_class"]) for r in data["rows"]}
    diff = [k for k, x in top.items() if x != expected["expected_top1"][k]]
    ai = httpx.post(
        product + "/api/v1/predict",
        files={"file": ("leaf.jpg", raw, "image/jpeg")},
        trust_env=False,
        timeout=35,
    ).json()["data"]
    first = data["rows"][0]
    assert (
        first["model"] == ai["model"]
        and ai["prediction_status"]
        == first["prediction_status"]
        == s["expected_status"]
        and ai["predicted_class"] == first["predicted_class"]
    )
    delta = max(
        abs(first["probabilities"][k] - ai["probabilities"][k]) for k in reg["labels"]
    )
    assert delta <= 1e-6
    logs.append(
        dict(
            index=i + 1,
            group=s["group"],
            top=top,
            mismatch=diff,
            delta=delta,
            status=first["prediction_status"],
            ms=timing(data),
        )
    )
fixtures = []
for color in ("red", "blue"):
    buf = io.BytesIO()
    Image.new("RGB", (143, 87), color).save(buf, "PNG")
    raw = buf.getvalue()
    assert hashlib.sha256(raw).hexdigest() not in {v["sha256"] for v in cases}
    fixtures.append(timing(validate(compare(raw, "png"))))
assert compare(b"broken").status_code == 422
with ThreadPoolExecutor(2) as pool:
    assert sorted(pool.map(lambda _: compare(raw, "png").status_code, range(2))) == [
        200,
        429,
    ]
matches = 176 - sum(len(x["mismatch"]) for x in logs)
result = {
    "health": health,
    "product_port": port,
    "top1_matches": matches,
    "validation": logs,
    "fixture_ms": fixtures,
    "snapshot_tests": "passed",
    "invalid": 422,
    "busy": 429,
}
print(
    "Top-1",
    matches,
    "/176; max M2 delta",
    max(r["delta"] for r in logs),
    "ms",
    logs[0]["ms"],
)
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
assert matches == 176
