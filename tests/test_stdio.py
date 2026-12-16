"""The agent over a pipe: NDJSON in, NDJSON out, and what happens when the client sends what it should not.

Row for row with the PHP port's StdioTest where it drives the surface with a scripted driver; its provider rows are
covered by the Claude and Codex driver tests, which run the drivers against fake CLIs.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

from conftest import run

from prism_acp.agent import AcpAgent, DriverEvents, TurnOutcome, serve
from prism_acp.jsonrpc import JsonRpcPeer
from prism_acp.ndjson import MAX_LINE_BYTES


class _Output:
    """A binary sink the serving loop writes to, read back as frames."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.lock = threading.Lock()

    def write(self, data: bytes) -> int:
        with self.lock:
            self.data += data
        return len(data)

    def flush(self) -> None:
        pass

    def frames(self) -> list[Any]:
        with self.lock:
            text = bytes(self.data).decode("utf-8")
        return [json.loads(line) for line in text.split("\n") if line]


class _Driver:
    def __init__(self, events: DriverEvents, log: list[str]) -> None:
        self.events = events
        self.log = log

    def start(self) -> None:
        self.log.append("start")

    def prompt(self, content: str | list[dict[str, Any]]) -> None:
        self.log.append(f"prompt:{content}")
        events = self.events
        loop = asyncio.get_running_loop()

        def respond() -> None:
            assert events.on_update is not None and events.on_turn_end is not None
            events.on_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"echo {content}"},
                }
            )
            events.on_turn_end(TurnOutcome("end_turn", False, "end_turn"))

        loop.call_soon(respond)

    def end_input(self) -> None:
        self.log.append("end_input")

    def kill(self) -> None:
        self.log.append("kill")

    def cli_session_id(self) -> str | None:
        return None

    def withheld_credentials(self) -> list[str]:
        return []


class Pipe:
    def __init__(self) -> None:
        read_fd, self.write_fd = os.pipe()
        self.reader = os.fdopen(read_fd, "rb", buffering=0)

    def send(self, data: bytes) -> None:
        os.write(self.write_fd, data)

    def close(self) -> None:
        os.close(self.write_fd)


def frame(value: Any) -> bytes:
    return (json.dumps(value) + "\n").encode("utf-8")


async def _until(predicate: Any, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


def _serve(pipe: Pipe, out: _Output, log: list[str], problems: list[str]) -> Any:
    def agent(peer: JsonRpcPeer) -> AcpAgent:
        return AcpAgent(
            peer=peer,
            driver_factory=lambda _options, events: _Driver(events, log),
            new_session_id=lambda: "sess_stdio",
        )

    return serve(pipe.reader, out, agent, problems.append)  # type: ignore[arg-type]


def test_initializes_opens_a_session_runs_a_turn_and_ends_its_sessions_when_the_client_leaves() -> (
    None
):
    async def scenario() -> tuple[list[Any], list[str], bool]:
        pipe, out, log, problems = Pipe(), _Output(), [], []  # type: ignore[var-annotated]
        served = _serve(pipe, out, log, problems)
        pipe.send(
            frame(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
        )
        # Split across writes, mid-frame: the framer joins them.
        new = frame(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": os.getcwd(), "mcpServers": []},
            }
        )
        pipe.send(new[:7])
        await asyncio.sleep(0.05)
        pipe.send(new[7:])
        await _until(lambda: len(out.frames()) >= 2)
        # The client's last message has no trailing newline: it is still delivered when input ends.
        pipe.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": "sess_stdio",
                        "prompt": [{"type": "text", "text": "hi"}],
                    },
                }
            ).encode("utf-8")
        )
        await asyncio.sleep(0.05)
        pipe.close()
        await asyncio.wait_for(served.closed, 10)
        await asyncio.sleep(0.05)
        return out.frames(), log, served.peer.failed

    frames, log, failed = run(scenario)
    assert frames[0]["id"] == 1 and frames[0]["result"]["protocolVersion"] == 1
    assert frames[0]["result"]["agentInfo"]["name"] == "prism-ai-acp"
    assert frames[1] == {"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "sess_stdio"}}
    assert log[:2] == ["start", "prompt:hi"]
    # Every session's agent is told to stop when the client leaves.
    assert "kill" in log
    assert failed


def test_a_hostile_line_is_reported_by_size_never_by_content_and_the_stream_goes_on() -> None:
    secret = "PRIVATE-CONTENT-MARKER"

    async def scenario() -> tuple[list[Any], list[str]]:
        pipe, out, log, problems = Pipe(), _Output(), [], []  # type: ignore[var-annotated]
        served = _serve(pipe, out, log, problems)
        pipe.send(("{not json " + secret + "\n").encode("utf-8"))
        pipe.send(b"\xff\xfe" + secret.encode("utf-8") + b"\n")
        pipe.send(b"[1,2,3]\n")
        pipe.send(b"42\n")
        pipe.send(frame({"jsonrpc": "2.0", "id": 9, "result": {"leak": secret}}))
        pipe.send(
            frame(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
        )
        await _until(lambda: len(out.frames()) >= 1)
        pipe.close()
        await asyncio.wait_for(served.closed, 10)
        return out.frames(), problems

    frames, problems = run(scenario)
    assert [f.get("id") for f in frames] == [1]
    assert len(problems) >= 4
    for problem in problems:
        assert secret not in problem
    assert any("bytes" in p for p in problems)
    assert any("unknown id" in p for p in problems)


def test_an_oversized_line_is_refused_without_being_held_and_the_next_line_still_parses() -> None:
    async def scenario() -> tuple[list[Any], list[str]]:
        pipe, out, log, problems = Pipe(), _Output(), [], []  # type: ignore[var-annotated]
        served = _serve(pipe, out, log, problems)

        def flood() -> None:
            block = b"x" * (1 << 20)
            for _ in range(MAX_LINE_BYTES // len(block) + 2):
                pipe.send(block)
            pipe.send(b"\n")
            pipe.send(frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
            pipe.close()

        await asyncio.to_thread(flood)
        await asyncio.wait_for(served.closed, 60)
        await asyncio.sleep(0.05)
        return out.frames(), problems

    frames, problems = run(scenario, timeout=90)
    assert [f.get("id") for f in frames] == [1]
    # As the reference does: the line is cut at the cap and reported by size, and what followed the cut up to the
    # newline is reported as its own unusable line. Never the content, either time.
    assert problems[0].startswith(f"NDJSON frame exceeds {MAX_LINE_BYTES} bytes")
    assert all("content withheld" in p and "xxxx" not in p for p in problems)


def test_a_lone_surrogate_from_the_client_is_kept_and_written_back_escaped() -> None:
    async def scenario() -> bytes:
        pipe, out, log, problems = Pipe(), _Output(), [], []  # type: ignore[var-annotated]
        served = _serve(pipe, out, log, problems)
        # An unknown method echoes the name back in its error: a lone surrogate must survive as an escape.
        pipe.send(b'{"jsonrpc":"2.0","id":1,"method":"x\\ud800"}\n')
        await _until(lambda: len(out.data) > 0)
        pipe.close()
        await asyncio.wait_for(served.closed, 10)
        return bytes(out.data)

    data = run(scenario)
    data.decode("utf-8")  # strict: never an unpaired surrogate on the wire
    assert b"\\ud800" in data
