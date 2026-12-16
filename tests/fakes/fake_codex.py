"""A fake ``codex app-server --listen stdio://``: newline-delimited JSON-RPC on stdin and stdout.

Launched as ``sys.executable -I fake_codex.py <mode> app-server --listen stdio://``. It never touches the network
(the guard below is its first import) and never reads a credential file. What it reports about its environment is
NAMES only, plus whether any value equals the key the driver sent by RPC: never a value.

Modes:
- ``normal``: a turn streams one agent message (its text is a JSON report) and completes.
- ``hostile``: before answering ``initialize`` it writes a malformed line, a list, a primitive, a response for an id
  nobody asked about whose body carries a marker, and stderr lines carrying the marker.
- ``tree``: starts a grandchild that sleeps, so a stop has a tree to end.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import netguard  # noqa: F401, I001  (the guard is loaded before anything else runs)

import json
import subprocess

MARKER = "FAKE-CODEX-PRIVATE-MARKER"


def write(message: object) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
    login_key: str | None = None
    children: list[subprocess.Popen[bytes]] = []
    if mode == "tree":
        children.append(
            subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"])
        )
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        method = message.get("method")
        request_id = message.get("id")
        if method == "initialize":
            if mode == "hostile":
                sys.stdout.write("{not json " + MARKER + "\n")
                write([1, 2])
                write(7)
                write({"jsonrpc": "2.0", "id": 999, "result": {"echo": MARKER}})
                write({"jsonrpc": "2.0", "id": 998, "error": {"code": 1, "message": MARKER}})
                sys.stdout.flush()
                # Bytes, so Windows text mode cannot turn the CRLF into CR CR LF.
                sys.stderr.buffer.write(("token " + MARKER + "\r\n" + "second line\n").encode())
                sys.stderr.buffer.flush()
            write({"jsonrpc": "2.0", "id": request_id, "result": {}})
        elif method == "account/login/start":
            params = message.get("params") or {}
            login_key = params.get("apiKey")
            write({"jsonrpc": "2.0", "id": request_id, "result": {"type": "apiKey"}})
        elif method in ("thread/start", "thread/resume"):
            write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"thread": {"id": "thread-fake"}, "model": "fake-model"},
                }
            )
        elif method == "account/rateLimits/read":
            write({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "no"}})
        elif method == "turn/start":
            write({"jsonrpc": "2.0", "id": request_id, "result": {"turn": {"id": "turn-fake"}}})
            report = {
                "argv": sys.argv[1:],
                "envNames": sorted(os.environ),
                "loginKeyReceived": login_key is not None,
                "keyInArgv": login_key is not None and any(login_key in a for a in sys.argv),
                "keyInEnv": login_key is not None
                and any(login_key in value for value in os.environ.values()),
                "children": len(children),
            }
            params = {"threadId": "thread-fake", "turnId": "turn-fake"}
            write(
                {
                    "jsonrpc": "2.0",
                    "method": "item/agentMessage/delta",
                    "params": {**params, "itemId": "msg-1", "delta": json.dumps(report)},
                }
            )
            write(
                {
                    "jsonrpc": "2.0",
                    "method": "turn/completed",
                    "params": {**params, "turn": {"id": "turn-fake", "status": "completed"}},
                }
            )
        elif method == "turn/interrupt" or request_id is not None:
            write({"jsonrpc": "2.0", "id": request_id, "result": {}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
