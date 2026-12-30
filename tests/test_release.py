"""Kiểm thử release không cần model, dịch vụ cloud hoặc dữ liệu thật."""
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import garden, m2
from backend.m2 import MAX_BYTES, decision
from backend.main import create_app


def test_storage(monkeypatch, tmp_path):
    assert m2.IDENTITY["version"] == "m2-a763909c359c"
    secret = "sb_secret_" + "fixture"
    monkeypatch.setenv("SUPABASE_URL", "https://fixture.invalid")
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", secret)
    monkeypatch.setenv("ARTIFACT_BUCKET", "tc-m2")
    monkeypatch.setenv("PRIVATE_BUCKET", "tc-private")
    store = garden.Storage(tmp_path)
    assert store.headers == {"apikey": secret, "Content-Type": "image/jpeg"}
    assert store.endpoint.endswith("/object/tc-private/")

    def invalid_file(url, headers, timeout):
        assert headers == {"apikey": secret}
        return httpx.Response(200, request=httpx.Request("GET", url), content=b"wrong")

    monkeypatch.setattr(httpx, "get", invalid_file)
    for kind in ("onnx", "policy"):
        with pytest.raises(ValueError, match="Artifact mismatch"):
            m2.verified(tmp_path / "unused", kind)


def test_schema():
    connection = MagicMock()
    connection.autocommit = False
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = ("tomatocare",)
    garden.set_schema(connection, None)
    assert not connection.autocommit
    assert cursor.execute.call_args_list[0].args == ("SET search_path TO tomatocare",)
    cursor.fetchone.return_value = (None,)
    with pytest.raises(RuntimeError):
        garden.set_schema(connection, None)
    assert not connection.autocommit
    assert len(garden.Base.metadata.tables) == 7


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
    with TestClient(create_app(lambda: object()), base_url="http://testserver/api/v1/") as c:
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
