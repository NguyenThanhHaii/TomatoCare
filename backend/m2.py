"""Read-only production inference. No checkpoint downloader or training imports."""

import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
CONTRACT = json.loads((HERE / "model_contract.json").read_text("utf-8-sig"))
LABELS = CONTRACT["class_names"]
IDENTITY = {"name": "UniRepLKNet-A", "version": CONTRACT["model_version"]}
MAX_BYTES = 10 * 1024 * 1024


def storage_headers():
    key = os.environ["SUPABASE_SERVICE_KEY"]
    if key.startswith("sb_secret_"):
        return {"apikey": key}
    if key.count(".") == 2:
        return {"apikey": key, "Authorization": "Bearer " + key}
    raise ValueError("Invalid storage credential format")


def verified(path, key):
    bucket = os.getenv("ARTIFACT_BUCKET")
    if bucket:
        import httpx

        url = os.environ["SUPABASE_URL"].rstrip("/")
        if not url.startswith("https://") or bucket != "tc-m2":
            raise ValueError("Invalid artifact storage")
        filename = {"onnx": "candidate.onnx", "policy": "policy.json"}[key]
        r = httpx.get(
            f"{url}/storage/v1/object/{bucket}/{filename}",
            headers=storage_headers(),
            timeout=60,
        )
        r.raise_for_status()
        data = r.content
    else:
        data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != CONTRACT[key + "_sha256"]:
        raise ValueError("Artifact mismatch")
    return data


def decode_image(payload):
    try:
        with Image.open(io.BytesIO(payload)) as f:
            if f.format not in ("JPEG", "PNG"):
                raise HTTPException(415)
            if f.width * f.height > 20_000_000 or getattr(f, "is_animated", False):
                raise HTTPException(422)
            return ImageOps.exif_transpose(f).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422) from None


def read_photo(file):
    if file.content_type not in ("image/jpeg", "image/png") or not (
        file.filename or ""
    ).lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(415)
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413)
    if not data:
        raise HTTPException(422)
    return data


def decision(score, tau):
    # So sánh trước khi làm tròn. UNCERTAIN yêu cầu người dùng xem lại.
    return "OK" if tau is not None and score >= tau else "UNCERTAIN"


def preprocess(image):
    # Resize và chuẩn hóa như lúc học. ONNX nhận tensor RGB theo thứ tự NCHW.
    cfg = CONTRACT["preprocessing"]
    x = (
        np.asarray(
            image.convert("RGB").resize(
                tuple(cfg["image_size"]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255
    )
    x = (x - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class M2:
    def __init__(self):
        policy = json.loads(
            verified(os.getenv("POLICY_PATH", "/models/policy.json"), "policy")
        )
        if (
            any(
                policy[k] != CONTRACT[k]
                for k in ("run_id", "T", "tau", "split_sha256", "checkpoint_sha256")
            )
            or IDENTITY["version"] != "m2-" + CONTRACT["onnx_sha256"][:12]
        ):
            raise ValueError("Incompatible version")
        self.info = dict(
            model=IDENTITY,
            classes=LABELS,
            temperature=policy["T"],
            threshold=policy["tau"],
        )
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        opt.log_severity_level = 4
        self.session = ort.InferenceSession(
            verified(
                os.getenv("MODEL_PATH", "/models/candidate.onnx"), "onnx"
            ),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        (i,) = self.session.get_inputs()
        (o,) = self.session.get_outputs()
        if (
            (i.name, o.name) != ("image", "logits")
            or i.shape[1:] != [3, 224, 224]
            or o.shape[1:] != [4]
        ):
            raise ValueError("Invalid I/O")

    def predict(self, image):
        start = perf_counter()
        # ONNX chỉ trả logits, giữ chính sách tin cậy bên ngoài đồ thị.
        z = self.session.run(["logits"], {"image": preprocess(image)})[0]
        if z.shape != (1, 4) or not np.isfinite(z).all():
            raise ValueError("Invalid output")
        # Chia cho T đúng một lần, trừ cực đại để softmax ổn định.
        v = z[0].astype(np.float64) / self.info["temperature"]
        p = np.exp(v - v.max())
        p /= p.sum()
        tau = self.info["threshold"]
        return dict(
            model=IDENTITY,
            predicted_class=LABELS[int(p.argmax())],
            confidence=float(p.max()),
            probabilities=dict(zip(LABELS, p.tolist())),
            prediction_status=decision(p.max(), tau),
            threshold=tau,
            inference_ms=(perf_counter() - start) * 1000,
        )
