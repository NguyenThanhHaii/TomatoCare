"""Real local M2 for integration tests. Only error and timing conditions are injected."""

import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect

from backend.m2 import MAX_BYTES, decision
from backend.main import create_app


def image(color="green"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, "PNG")
    return {"file": ("leaf.png", buf.getvalue(), "image/png")}


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in [
        "DATABASE_URL",
        "SUPABASE_URL",
        "COOKIE_SECURE",
        "ARTIFACT_BUCKET",
        "MODEL_PATH",
        "POLICY_PATH",
    ]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(env):
    with TestClient(create_app(), base_url="http://testserver/api/v1/") as c:
        yield c


@pytest.mark.parametrize(
    "v,t,state",
    [(0.55, 0.55, "OK"), (0.549999999, 0.55, "UNCERTAIN"), (1, None, "UNCERTAIN")],
)
def test_threshold_fixture(v, t, state):
    assert decision(v, t) == state


def check_problem(r, status):
    assert r.status_code == status, r.text[:140]
    assert r.headers["content-type"] == "application/problem+json"
    body = r.json()
    assert r.headers["x-request-id"] == body["request_id"] and body["status"] == status
    assert "data" not in body and "Traceback" not in r.text


def test_media(client):
    for file, status in [
        (None, 422),
        ({"file": ("x.gif", b"bad", "image/gif")}, 415),
        ({"file": ("a.png", b"bad", "image/png")}, 422),
        ({"file": ("a.png", b"x" * (MAX_BYTES + 1), "image/png")}, 413),
    ]:
        check_problem(client.post("predict", files=file), status)
    check_problem(client.post("predict", content=b"x" * (MAX_BYTES + 70000)), 413)
    check_problem(client.post("plants", json={"name": " "}), 422)
    check_problem(
        client.post(
            "plants", json={"name": "x"}, headers={"Origin": "https://other.invalid"}
        ),
        403,
    )


def test_cancel_and_session(client, env):
    c = client
    assert len(inspect(c.app.state.engine).get_table_names()) == 7
    r = c.post("predict", files=image())
    assert r.status_code == 200, r.text
    ai = r.json()["data"]
    ticket = r.headers["x-review-token"]
    assert not c.get("predictions").json()["data"] and not list(
        (env / "photos").iterdir()
    )
    plant = c.post("plants", json={"name": "Cây A"})
    assert plant.status_code == 201 and plant.headers["location"].endswith(
        plant.json()["data"]["id"]
    )
    pid = plant.json()["data"]["id"]
    assert (
        c.patch("plants/" + pid, json={"name": "Cây B"}).json()["data"]["name"]
        == "Cây B"
    )
    data = dict(ticket=ticket, action="confirm", confirmed="true", plant_id=pid)
    check_problem(
        c.post("predictions", files=image(), data=dict(data, confirmed="false")), 422
    )
    check_problem(c.post("predictions", files=image("red"), data=data), 409)
    check_problem(
        c.post(
            "predictions",
            files=image(),
            data=dict(data, ticket=r.headers["x-request-id"]),
        ),
        409,
    )
    first = dict(c.cookies)
    c.cookies.clear()
    check_problem(c.post("predictions", files=image(), data=data), 409)
    check_problem(
        c.post(
            "predictions",
            files=image(),
            data=dict(action="manual", confirmed="true", plant_id=pid),
        ),
        404,
    )
    check_problem(c.get("plants/" + pid), 404)
    c.cookies.update(first)
    saved = c.post(
        "predictions",
        files=image(),
        data={**data, "predicted_class": "forged", "confidence": 0},
    )
    assert saved.status_code == 201, saved.text
    path = "predictions/" + saved.json()["data"]["id"]
    assert saved.headers["location"].endswith(path)
    assert len(list((env / "photos").iterdir())) == 1
    check_problem(c.post("predictions", files=image(), data=data), 409)
    assert c.get(path).json()["data"]["ai"] == ai
    label = "Healthy" if ai["predicted_class"] != "Healthy" else "Leaf Mold"
    ack = c.post(path + "/feedback", json={"action": "correct", "label": label})
    assert ack.status_code == 201 and ack.headers["location"]
    assert c.post(path + "/feedback", json={"action": "unknown"}).status_code == 201
    assert c.get(path).json()["data"]["ai"] == ai
    assert (
        c.get(path + "/feedback?page_size=1").json()["meta"]["pagination"][
            "total_pages"
        ]
        == 3
    )
    assert len(c.get("predictions?plant_id=" + pid).json()["data"]) == 1
    c.cookies.clear()
    for suffix in ("", "/feedback"):
        check_problem(c.get(path + suffix), 404)
    check_problem(c.delete(path), 404)
    assert not c.get("predictions").json()["data"]
    c.cookies.update(first)
    assert c.delete("plants/" + pid).content == b""
    assert c.get(path).json()["data"]["plant_id"] is None
    deleted = c.delete(path)
    assert deleted.status_code == 204 and deleted.content == b""
    assert not list((env / "photos").iterdir())
    check_problem(c.get(path), 404)


def test_missing_model_and_restart(env, monkeypatch):
    invalid = env / "bad.onnx"
    invalid.write_bytes(b"invalid")
    monkeypatch.setenv("MODEL_PATH", str(invalid))
    with TestClient(create_app()) as c:
        check_problem(c.get("/api/v1/health"), 503)
        check_problem(c.post("/api/v1/predict", files=image()), 503)
        manual = c.post(
            "/api/v1/predictions",
            files=image(),
            data=dict(action="manual", confirmed="true"),
        )
        assert manual.status_code == 201 and manual.json()["data"]["ai"] is None
        cookie = dict(c.cookies)
    with TestClient(create_app()) as c:
        c.cookies.update(cookie)
        assert c.get(manual.headers["location"]).json()["data"]["ai"] is None


def test_timeout_and_busy_fixture(client, monkeypatch):
    engine = client.app.state.predictor
    original = engine.predict

    def delayed(im):
        time.sleep(0.35)
        return original(im)

    monkeypatch.setattr(engine, "predict", delayed)
    monkeypatch.setenv("INFERENCE_TIMEOUT", "0.05")
    check_problem(client.post("predict", files=image()), 503)
    check_problem(client.post("predict", files=image()), 429)


def test_library_and_removed_experiments(client):
    assert len(client.get("diseases").json()["data"]) == 4
    assert client.get("diseases/2").json()["data"]["label"] == "Late Blight"
    for name in ["models", "dataset", "training", "comparison", "ablation", "errors"]:
        r = client.get("experiments/" + name)
        check_problem(r, 404)
