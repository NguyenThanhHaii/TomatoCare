"""Loopback restart + isolation smoke test. Does not persist any session credentials."""

import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent


def docker(*args):
    result = subprocess.run(["docker", *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-900:])
    return result.stdout.strip()


def ready(c):
    for _ in range(60):
        try:
            if c.get("/api/v1/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("Readiness timeout")


def flow(client, photo, restart):
    ready(client)
    for route in (
        "/",
        "/docs",
        "/openapi.json",
        "/swagger/swagger-ui-bundle.js",
        "/swagger/swagger-ui.css",
        "/icon.svg",
    ):
        assert client.get(route).status_code == 200, route
    files = {"file": ("leaf.png", photo, "image/png")}
    r = client.post("/api/v1/predict", files=files)
    assert r.status_code == 200, r.text[:120]
    result = r.json()["data"]
    assert result["model"]["version"] == "m2-a763909c359c"
    s = client.post(
        "/api/v1/predictions",
        files=files,
        data={
            "action": "unknown",
            "confirmed": "true",
            "ticket": r.headers["x-review-token"],
        },
    )
    assert s.status_code == 201, s.text[:120]
    path = s.headers["location"]
    print("PASS assets, health, real predict, review, 201")
    restart()
    ready(client)
    d = client.get(path).json()["data"]
    assert d["photo"].startswith("data:image/jpeg") and d["ai"] == result
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    print(
        "PASS restart, private history, original scores, image retrieval and deletion"
    )


if __name__ == "__main__":
    if sys.argv[1] == "inside":
        # Uses a design fixture only for system behavior, never for evaluation.
        flow(
            httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False),
            Path("/leaf.png").read_bytes(),
            lambda: None,
        )
    else:
        url = sys.argv[1]
        assert url=="http://127.0.0.1:8013"
        fixture = ROOT / "TomatoCare/frontend/tests/fixtures/design-leaf.png"
        flow(
            httpx.Client(base_url=url, trust_env=False),
            fixture.read_bytes(),
            lambda: docker("compose","-p","ui05trial","restart", "app"),
        )
        name = "tc-offline-" + uuid.uuid4().hex[:12]
        mounts = []
        for source, dest in [
            (ROOT / "TC09_U/M2/candidate.onnx", "/models/candidate.onnx"),
            (ROOT / "TC09/work/policy.json", "/models/policy.json"),
            (fixture, "/leaf.png"),
            (Path(__file__).resolve(), "/check.py"),
        ]:
            mounts.extend(
                ["--mount", f"type=bind,source={source},target={dest},readonly"]
            )
        docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            name,
            "--network",
            "none",
            *mounts,
            "tomatocare-m2:ui05",
        )
        try:
            assert (
                docker("inspect", "--format", "{{.HostConfig.NetworkMode}}", name)
                == "none"
            )
            for i in range(2):
                if i:
                    docker("restart", name)
                docker("exec", name, "python", "/check.py", "inside")
            print(
                "PASS network=none, pull=never, cold start and restart, local assets, predict, review, history"
            )
        finally:
            docker("rm", "-f", name)
