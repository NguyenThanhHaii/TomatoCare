"""Local CPU inference only. Does not import or inspect the Validation snapshot."""

import json, os, re, sys, time
from pathlib import Path
from .artifacts import REG, ROOT, backbone, metadata, require, read

for key in ("ARTIFACT_BUCKET", "MODEL_PATH", "POLICY_PATH"):
    os.environ.pop(key, None)
from backend.m2 import (
    CONTRACT,
    M2,
    LABELS,
    decode_image,
    preprocess,
    decision,
    MAX_BYTES,
)
import numpy as np


def baseline(cfg):
    import torch
    from torch import nn
    from torchvision import models

    head = metadata(cfg)
    weights = torch.load(backbone(cfg), map_location="cpu", weights_only=True)
    if cfg["arch"] == "densenet121":
        # TorchVision's original DenseNet keys contain an extra dot before the index.
        weights = {
            re.sub(r"(denselayer\d+\.(?:norm|relu|conv))\.([12]\.)", r"\1\2", k): v
            for k, v in weights.items()
        }
    net = models.get_model(cfg["arch"], weights=None)
    net.load_state_dict(weights, strict=True)
    method = cfg["extractor"]
    if method == "fc_identity":
        net.fc = nn.Identity()
    elif method == "classifier_identity":
        net.classifier = nn.Identity()
    elif method == "features_avgpool_flatten":
        net = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    else:
        raise ValueError("Unknown extractor")
    require(sum(p.numel() for p in net.parameters()) == cfg["backbone_params"])
    linear = nn.Linear(cfg["in_features"], 4)
    linear.load_state_dict(
        torch.load(head, map_location="cpu", weights_only=True), strict=True
    )
    return nn.Sequential(net, linear).float().eval().requires_grad_(False)


def ms(start):
    return round(1000 * (time.perf_counter() - start), 3)


class Engine:
    def __init__(self):
        self.nets = {}
        self.status = {"state": "warming", "available": [], "failures": {}}
        self.names = {
            "M2": "UniRepLKNet-A",
            **{c["run_id"]: c["arch"] for c in REG["models"]},
        }

    def load(self, omit=None):
        start = time.perf_counter()
        errors = {}
        require(
            REG["labels"] == LABELS and REG["split_sha256"] == CONTRACT["split_sha256"]
        )
        require(CONTRACT == read(ROOT / "TC_NEXT/model_contract.json"))
        self.info = {}
        try:
            import torch, torchvision

            torch.set_num_threads(2)
            self.info = dict(
                torch=str(torch.__version__),
                torchvision=torchvision.__version__,
                training_torchvision=read(ROOT / "TC09_B/B01/done.json")["env"][
                    "torchvision"
                ],
            )
        except Exception:
            pass
        for idx, key in enumerate(self.names):
            try:
                if key == omit:
                    raise FileNotFoundError()
                self.nets[key] = M2() if idx == 0 else baseline(REG["models"][idx - 1])
                self.forward(key, np.zeros((1, 3, 224, 224), dtype=np.float32))
            except Exception as exc:
                self.nets.pop(key, None)
                errors[key] = type(exc).__name__
        self.status = dict(
            state="ready" if not errors else "partial",
            available=list(self.nets),
            failures=errors,
            cold_ms=ms(start),
            **self.info,
        )
        return self.status

    def forward(self, key, x):
        start = time.perf_counter()
        net = self.nets[key]
        if key == "M2":
            z = net.session.run(["logits"], {"image": x})[0]
            T = net.info["temperature"]
        else:
            import torch

            with torch.inference_mode():
                z = net(torch.from_numpy(x)).numpy()
            T = 1.0
        require(z.shape == (1, 4) and np.isfinite(z).all())
        v = z[0].astype(np.float64) / T
        p = np.exp(v - v.max())
        p /= p.sum()
        require(abs(p.sum() - 1) < 1e-8)
        result = dict(
            predicted_class=LABELS[int(p.argmax())],
            confidence=float(p.max()),
            probabilities=dict(zip(LABELS, p.tolist())),
            inference_ms=ms(start),
        )
        if key == "M2":
            result.update(
                prediction_status=decision(p.max(), net.info["threshold"]),
                threshold=net.info["threshold"],
                model=net.info["model"],
            )
        return result

    def compare(self, raw):
        start = time.perf_counter()
        with decode_image(raw) as img:
            # Cùng một tensor cho M2 và mười CNN. Phiếu chỉ mô tả kết quả so sánh.
            x = preprocess(img)
        rows = []
        votes = dict.fromkeys(LABELS, 0)
        for key, name in self.names.items():
            row = dict(id=key, architecture=name)
            try:
                row.update(self.forward(key, x))
                votes[row["predicted_class"]] += 1
            except Exception:
                row["error"] = (
                    "MODEL_UNAVAILABLE" if key not in self.nets else "FORWARD_FAILED"
                )
            rows.append(row)
        return dict(
            rows=rows, votes=votes, success=sum(votes.values()), wall_ms=ms(start)
        )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    require(
        path.suffix.lower() in (".jpg", ".jpeg", ".png")
        and 0 < path.stat().st_size <= MAX_BYTES
    )
    engine = Engine()
    engine.load()
    print(json.dumps(engine.compare(path.read_bytes()), indent=2))
