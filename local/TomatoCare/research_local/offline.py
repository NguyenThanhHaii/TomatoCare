"""Deny outgoing Python socket connections during offline acceptance testing."""

import sys


def offline(event, args):
    if event == "socket.connect" and (
        args[1][0] not in ("127.0.0.1", "::1") or args[1][1] in (8012, 8013)
    ):
        raise OSError("Offline rehearsal")


sys.addaudithook(offline)
import uvicorn

uvicorn.run(
    "research_local.server:app",
    host="127.0.0.1",
    port=8014,
    access_log=False,
    proxy_headers=False,
)
