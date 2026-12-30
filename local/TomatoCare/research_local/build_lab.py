"""Build a public, de-identified Validation snapshot from verified local outputs."""

import csv
import hashlib
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parents[2]
N = R / "TC_NEXT"


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


audit = read(N / "review/audit_result.json")
comparison = {v["run"]: v for v in table(N / "review/comparison.csv")}
contract = read(N / "model_contract.json")
assert (audit["T"], audit["tau"]) == (contract["T"], contract["tau"])
assert (
    hashlib.sha256((R / "TC09/work/split.csv").read_bytes()).hexdigest()
    == contract["split_sha256"]
)
models = []
aux = []
training = {}
matrices = {}
samples = {}
for cfg in table(N / "context/runs.csv"):
    run = cfg["run_id"]
    folder = R / ("TC09_B" if run[0] == "B" and run[1].isdigit() else "TC09_U") / run
    n = 816 if run == "R0" else 408
    rows = table(folder / "predictions.csv")
    ids = {r["sample_id"]: int(r["y_true"]) for r in rows}
    assert len(ids) == len(rows) == n and all(s.startswith("images/val/") for s in ids)
    if not samples:
        samples = {s: {"truth": ids[s], "predictions": {}} for s in sorted(ids)}
    if n == 408:
        assert ids == {s: x["truth"] for s, x in samples.items()}
    mat = [[0] * 4 for _ in range(4)]
    for r in rows:
        assert r["run_id"] == run
        y, k = int(r["y_true"]), int(r["y_pred"])
        assert 0 <= y < 4 and 0 <= k < 4
        mat[y][k] += 1
        if run in comparison:
            samples[r["sample_id"]]["predictions"][run] = k
    correct = sum(mat[i][i] for i in range(4))
    f1 = (
        sum(
            2 * mat[i][i] / (sum(mat[i]) + sum(row[i] for row in mat)) for i in range(4)
        )
        / 4
    )
    hist = read(folder / "history.json")
    curve = [
        dict(
            epoch=h["epoch"],
            loss=h.get("train_loss", h.get("loss")),
            macro_f1=h.get("val_macro_f1", h.get("validation", {}).get("macro_f1")),
        )
        for h in hist
    ]
    if run in comparison:
        c = comparison[run]
        a = audit["validation"][run]
        assert (
            mat == a["matrix"]
            and correct == int(c["correct408"]) == a["correct"]
            and math.isclose(f1, float(c["macro_f1"]))
        )
        epoch = int(c["epoch"])
        assert epoch == a["epoch"]
        matrices[run] = mat
        training[run] = curve
    else:
        metrics = read(folder / "metrics.json")
        assert (
            correct == metrics["correct"]
            and math.isclose(f1, metrics["macro_f1"])
            and metrics["n"] == n
        )
        epoch = metrics["epoch"]
    if n == 408:
        assert math.isclose(
            next(x["macro_f1"] for x in curve if x["epoch"] == epoch), f1, abs_tol=1e-6
        ), run
    row = dict(
        run=run,
        architecture=cfg["architecture"],
        epoch=epoch,
        correct=correct,
        n=n,
        macro_f1=f1,
        accuracy=correct / n,
        setting=cfg["intervention"]
        or (
            cfg["trainable"] + " " + cfg["loss"]
            if run.startswith("M")
            else cfg["augmentation"]
            if run.startswith("AUG")
            else "batch " + cfg["batch"]
            if run.startswith("BS")
            else "lr " + cfg["head_lr"]
        ),
    )
    if run == "R0":
        legacy = row
    elif run in comparison:
        models.append(row)
    else:
        aux.append(row)
assert len(models) == 15 and len(aux) == 9
policy = read(R / "TC09/work/policy.json")
assert (
    hashlib.sha256((R / "TC09/work/policy.json").read_bytes()).hexdigest()
    == contract["policy_sha256"]
)
d = dict(
    dataset=dict(
        split={"train": 3816, "model": 408, "cal": 204, "threshold": 204},
        test=820,
        cal_ece=[
            policy["calibration_fit_before"]["ece"],
            policy["calibration_fit_after"]["ece"],
        ],
        counts=list(map(sum, matrices["M2"])),
        temperature=audit["T"],
        threshold=audit["tau"],
        before=audit["threshold_subset_before"],
        after=audit["threshold_subset_after"],
    ),
    models=models,
    training=training,
    ablation=dict(runs=aux, legacy=legacy),
    errors=matrices,
    comparison=[
        dict(sample_id=f"V{i:03}", **x) for i, x in enumerate(samples.values(), 1)
    ],
)
(R / "TomatoCare/research_local/lab.json").write_text(
    json.dumps(d, separators=(",", ":"), allow_nan=False), encoding="utf8"
)
print("Checked 15 main + 9 auxiliary runs and separate R0. Matched 408 IDs.")
