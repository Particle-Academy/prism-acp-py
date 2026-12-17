"""A stand-in for ``claude --print --input-format stream-json --output-format stream-json``, for the driver tests.

Ported from prism-acp-php 0.2.0 tests/fixtures/fake-claude.php. It speaks the frames the real CLI does (shapes from the
captures in fixtures/claude/claude-to-acp/corpus) and records what it was given, so a test asks what reached the CLI
rather than what the driver meant to send. Run as ``python -I fake_claude.py ...``; it never touches the network.

FAKE_CLAUDE_LOG names a file: the first line is its argv and environment variable NAMES (never values), then one line
per stdin frame. A prompt's text chooses the turn:

- ``slow`` waits for an interrupt; ``fail`` fails on a rate limit; ``exit`` exits 3 mid-turn
- ``hook <tool>`` runs the PreToolUse hook from --settings as Claude would and reports what it answered
- ``file`` / ``settings`` report the --mcp-config / --settings file's contents
- ``stderr-echo <text>`` / ``stderr-cutoff <text>`` write ``<text>`` to stderr, split across writes (for the
  redactor). The test chooses the text and sends it in the prompt; the fake never reads a credential to echo it.
- ``grandchild`` starts a long-sleeping grandchild and reports its pid
- ``hostile`` writes malformed, ANSI, bidi and lone-surrogate frames
- ``reinit <version>`` sends a second system/init claiming another version
- anything else is echoed.

FAKE_CLAUDE_VERSION sets the version ``initialize`` reports (``none`` omits it); FAKE_CLAUDE_INIT_VERSION the one the
first system/init reports.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import netguard  # noqa: F401, I001  (first: nothing below may reach the network)

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

SESSION = "9adbc891-a558-48e0-93b0-460d6500ead8"
LOG = os.environ.get("FAKE_CLAUDE_LOG") or None
ARGV = sys.argv[1:]


def record(entry: Any) -> None:
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def emit(frame: Any) -> None:
    sys.stdout.write(json.dumps(frame, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def raw(line: str) -> None:
    sys.stdout.buffer.write(line.encode("utf-8", "surrogatepass"))
    sys.stdout.flush()


def option(flag: str) -> str | None:
    if flag not in ARGV:
        return None
    at = ARGV.index(flag)
    return ARGV[at + 1] if at + 1 < len(ARGV) else None


def text(turn: int, said: str) -> None:
    def event(body: Any) -> None:
        emit(
            {
                "type": "stream_event",
                "event": body,
                "parent_tool_use_id": None,
                "session_id": SESSION,
            }
        )

    usage = {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5}
    event(
        {
            "type": "message_start",
            "message": {"id": f"msg_fake_{turn}", "usage": {**usage, "output_tokens": 1}},
        }
    )
    event(
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    )
    event(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": said}}
    )
    event({"type": "content_block_stop", "index": 0})
    event({"type": "message_delta", "usage": {**usage, "output_tokens": 7}})


def result(**extra: Any) -> None:
    emit(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "stop_reason": "end_turn",
            "session_id": SESSION,
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 7},
            "modelUsage": {"claude-fake": {"contextWindow": 200000}},
            **extra,
        }
    )


def run_hook(turn: int, tool: str) -> None:
    path = option("--settings")
    settings = (
        json.loads(Path(path).read_text(encoding="utf-8")) if path and os.path.isfile(path) else {}
    )
    entries = settings.get("hooks", {}).get("PreToolUse", []) if isinstance(settings, dict) else []
    hook = entries[0] if entries else None
    if hook is None or (
        hook["matcher"] != "" and re.fullmatch("(?:" + hook["matcher"] + ")", tool) is None
    ):
        text(turn, f"no hook for {tool}")
        result()
        return
    command = hook["hooks"][0]
    # Exec-form hook: command and args are data, never shell source.
    payload = os.environ.get("FAKE_CLAUDE_HOOK_INPUT")
    body = (
        payload.encode("utf-8")
        if payload is not None
        else json.dumps(
            {
                "session_id": SESSION,
                "tool_name": tool,
                "tool_input": {"command": "rm -rf /tmp/x"},
                "tool_use_id": f"toolu_{turn}",
                "cwd": os.getcwd(),
            }
        ).encode("utf-8")
    )
    done = subprocess.run(
        [command["command"], *command["args"]],
        input=body,
        capture_output=True,
        timeout=command["timeout"],
        check=False,
    )
    try:
        stdout: Any = json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        stdout = done.stdout.decode("utf-8", "replace")
    report = {
        "exit": done.returncode,
        "stdout": stdout,
        "stderr": done.stderr.decode("utf-8", "replace").strip(),
    }
    text(turn, json.dumps(report))
    result()


def main() -> None:
    record(
        {
            "argv": ARGV,
            "env": sorted(os.environ),
            "keyMatchesDummy": os.environ.get("ANTHROPIC_API_KEY") == "dummy-explicit-key",
        }
    )
    version = os.environ.get("FAKE_CLAUDE_VERSION", "2.1.310")
    init_version = os.environ.get("FAKE_CLAUDE_INIT_VERSION", version)
    started = False
    turn = 0
    waiting_for_interrupt = False
    children: list[subprocess.Popen[bytes]] = []
    for line in sys.stdin.buffer:
        try:
            frame = json.loads(line.decode("utf-8"))
        except ValueError:
            continue
        record({"stdin": frame})
        if not isinstance(frame, dict):
            continue
        if frame.get("type") == "control_request":
            request = frame.get("request") or {}
            subtype = request.get("subtype")
            if subtype == "initialize":
                response: dict[str, Any] = {
                    "models": [
                        {
                            "value": "default",
                            "resolvedModel": "claude-opus-5-5",
                            "displayName": "Default \x1b[1m(recommended)",
                            "description": "Opus",
                        },
                        {"value": "haiku", "displayName": "Haiku", "description": " fast "},
                        {"value": "--dangerously-skip-permissions", "displayName": "not a model"},
                    ]
                }
                if version != "none":
                    response["claude_code_version"] = version
                if os.environ.get("FAKE_CLAUDE_SILENT_INIT") == "1":
                    continue
                emit(
                    {
                        "type": "control_response",
                        "response": {
                            "subtype": "success",
                            "request_id": frame["request_id"],
                            "response": response,
                        },
                    }
                )
            elif subtype == "set_model":
                ok = request.get("model") != "refuse-me"
                emit(
                    {
                        "type": "control_response",
                        "response": {
                            "subtype": "success" if ok else "error",
                            "request_id": frame["request_id"],
                            "error": None if ok else "no such model",
                        },
                    }
                )
            elif subtype == "interrupt" and waiting_for_interrupt:
                waiting_for_interrupt = False
                emit(
                    {
                        "type": "result",
                        "subtype": "error_during_execution",
                        "stop_reason": None,
                        "terminal_reason": "aborted_streaming",
                        "is_error": True,
                        "session_id": SESSION,
                    }
                )
            continue
        if frame.get("type") != "user":
            continue
        turn += 1
        if not started:
            started = True
            init: dict[str, Any] = {
                "type": "system",
                "subtype": "init",
                "session_id": SESSION,
                "model": option("--model") or "claude-fake",
                "slash_commands": ["/compact"],
                "skills": [],
            }
            if init_version != "none":
                init["claude_code_version"] = init_version
            emit(init)
        content = frame.get("message", {}).get("content", [])
        said = " ".join(
            block.get("text")
            if isinstance(block.get("text"), str)
            else "[" + str(block.get("type", "?")) + "]"
            for block in (content if isinstance(content, list) else [])
        )
        if said == "slow":
            waiting_for_interrupt = True
            text(turn, "working")
        elif said == "exit":
            text(turn, "about to go")
            sys.stdout.flush()
            os._exit(3)
        elif said == "fail":
            emit(
                {
                    "type": "assistant",
                    "parent_tool_use_id": None,
                    "error": "rate_limit",
                    "message": {"id": f"msg_fake_{turn}", "content": []},
                }
            )
            emit(
                {
                    "type": "rate_limit_event",
                    "rate_limit_info": {
                        "status": "rejected",
                        "resetsAt": 1800000000,
                        "rateLimitType": "five_hour",
                        "unifiedWindows": {"five_hour": {"utilization": 1, "resetsAt": 1800000000}},
                    },
                }
            )
            emit(
                {
                    "type": "result",
                    "subtype": "error_during_execution",
                    "is_error": True,
                    "stop_reason": None,
                    "session_id": SESSION,
                }
            )
        elif said.startswith("hook "):
            run_hook(turn, said[5:])
        elif said in ("file", "settings"):
            path = option("--mcp-config" if said == "file" else "--settings") or ""
            text(
                turn,
                Path(path).read_text(encoding="utf-8")
                if os.path.isfile(path)
                else "(inline) " + path,
            )
            result()
        elif said.startswith("stderr-echo "):
            echoed = said[len("stderr-echo ") :]
            sys.stderr.buffer.write(("fixture diagnostic \u96ea " + echoed[:7]).encode("utf-8"))
            sys.stderr.flush()
            time.sleep(0.04)
            sys.stderr.write(echoed[7:] + " complete\n")
            sys.stderr.flush()
            text(turn, "fixture completed")
            result()
        elif said.startswith("stderr-cutoff "):
            sys.stderr.write("fixture cutoff " + said[len("stderr-cutoff ") :][:8])
            sys.stderr.flush()
            text(turn, "fixture completed")
            result()
            sys.stdout.flush()
            os._exit(0)
        elif said == "grandchild":
            flags = 0x08000000 if sys.platform == "win32" else 0
            child = subprocess.Popen(
                [sys.executable, "-I", "-c", "import time; time.sleep(120)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            children.append(child)
            text(turn, f"grandchild {child.pid}")
            result()
        elif said == "hostile":
            raw("{not json\n")
            raw(
                '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\\ud800 \\u001b[31mred\\u001b[0m \\u202eevil"}},"parent_tool_use_id":null}\n'
            )
            raw(
                '{"type":"stream_event","event":{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"dup","name":"Bash\\u001b]0;pwn\\u0007"}},"parent_tool_use_id":null}\n'
            )
            raw(
                '{"type":"stream_event","event":{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"dup","name":"__proto__"}},"parent_tool_use_id":null}\n'
            )
            raw('{"type":"mystery","payload":[1,2,3]}\n')
            raw("[]\n")
            result()
        elif said.startswith("reinit "):
            emit(
                {
                    "type": "system",
                    "subtype": "init",
                    "session_id": SESSION,
                    "claude_code_version": said[7:],
                }
            )
            text(turn, "reinitialised")
            result()
        elif said == "bad-session":
            emit(
                {
                    "type": "system",
                    "subtype": "init",
                    "session_id": "--resume=../../etc",
                    "claude_code_version": version,
                }
            )
            text(turn, "bad session id sent")
            result()
        else:
            text(turn, f"echo: {said}")
            result()


if __name__ == "__main__":
    main()
