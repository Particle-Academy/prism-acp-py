"""THE CLAUDE MAPPING PRODUCES THE REFERENCE'S BYTES.

Every stream in fixtures/claude/claude-to-acp/corpus went through prism-acp-ts's framer and ClaudeToAcp (the version is
in REFERENCE), and expected/ holds what it produced: one line per update, then the frames it left unmapped. The corpus
and the readers' units are copied verbatim from prism-acp-php 0.2.0, which passes the same comparison. Bytes, not
decoded values: key order, number spelling and ``{}`` against ``[]`` are all part of what a client receives.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import FIXTURES

from prism_acp import json_codec
from prism_acp.claude.rate_limit import ClaudeRateLimit
from prism_acp.claude.to_acp import ClaudeToAcp
from prism_acp.claude.turn_failures import ClaudeTurnFailures
from prism_acp.ndjson import NdjsonFramer

DIR = FIXTURES / "claude" / "claude-to-acp"
STREAMS = sorted(path.stem for path in (DIR / "corpus").glob("*.ndjson"))
UNITS: dict[str, Any] = json.loads((FIXTURES / "claude" / "units.json").read_text(encoding="utf-8"))


def map_stream(data: bytes) -> list[str]:
    framer = NdjsonFramer()
    mapper = ClaudeToAcp()
    lines: list[str] = []
    for frame in [*framer.push(data), *framer.end()]:
        if not frame.ok:
            assert frame.error is not None
            lines.append(f"ERR {frame.error.kind} {frame.error.bytes}")
            continue
        for update in mapper.frame(frame.value):
            lines.append(json_codec.encode(update))
    lines.append("UNMAPPED " + json_codec.encode(mapper.unmapped))
    return lines


def test_has_a_corpus_of_captures_mutations_and_edges() -> None:
    assert len(STREAMS) > 20
    for name in ("claude-tool-turn", "claude-subagent-turn", "claude-plan-turn", "edges"):
        assert name in STREAMS


@pytest.mark.parametrize("stream", STREAMS)
def test_maps_every_stream_exactly_as_the_reference(stream: str) -> None:
    expected = (
        (DIR / "expected" / f"{stream}.txt").read_bytes().decode("utf-8").rstrip("\n").split("\n")
    )
    assert "THROW" not in expected
    actual = map_stream((DIR / "corpus" / f"{stream}.ndjson").read_bytes())
    for index, line in enumerate(expected):
        got = actual[index] if index < len(actual) else "(no line)"
        assert got == line, f"{stream}: line {index + 1} differs from the reference"
    assert len(actual) == len(expected)


def _read_result(read: ClaudeRateLimit | str) -> str:
    if isinstance(read, str):
        return json_codec.encode({"ok": False, "reason": read})
    return json_codec.encode({"ok": True, "limit": read.to_json()})


@pytest.mark.parametrize("case", UNITS["claudeRateLimit"], ids=lambda _: "")
def test_reads_a_claude_rate_limit_as_the_reference(case: list[Any]) -> None:
    given, expected, notice = case
    read = ClaudeRateLimit.read(json_codec.decode(given))
    assert _read_result(read) == expected
    assert (read.notice() if isinstance(read, ClaudeRateLimit) else None) == notice


@pytest.mark.parametrize("case", UNITS["claudeTurn"], ids=lambda _: "")
def test_takes_a_claude_turn_failure_and_starts_the_next_clean(case: list[Any]) -> None:
    frames, first, second = case
    tracker = ClaudeTurnFailures()
    for frame in frames:
        tracker.observe(json_codec.decode(frame))
    for expected in (first, second):
        failure = tracker.take()
        assert json_codec.encode(None if failure is None else failure.to_json()) == expected


def test_proto_named_tool_has_no_kind_and_hostile_index_keys_stay_apart() -> None:
    mapper = ClaudeToAcp()
    start = {
        "type": "stream_event",
        "event": {
            "type": "content_block_start",
            "index": "0",
            "content_block": {"type": "tool_use", "name": "__proto__"},
        },
    }
    (update,) = mapper.frame(start)
    assert "kind" not in update
    # A string "0" is not the number 0: it is keyed -1, as the reference keys a non-number.
    assert update["toolCallId"] == "tool_-1"


def test_tool_name_with_escapes_keeps_name_verbatim_and_strips_title() -> None:
    mapper = ClaudeToAcp()
    hostile = "Bash\x1b]8;;http://x\x07\u202e"
    (update,) = mapper.frame(
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t", "name": hostile},
            },
        }
    )
    assert update["name"] == hostile
    assert "\x1b" not in update["title"] and "\x07" not in update["title"]


def test_lone_surrogates_survive_mapping_and_encode_as_escapes() -> None:
    framer = NdjsonFramer()
    mapper = ClaudeToAcp()
    line = b'{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a\\ud800b"}}}\n'
    (frame,) = framer.push(line)
    (update,) = mapper.frame(frame.value)
    assert json_codec.encode(update).endswith('"text":"a\\ud800b"}}')


def test_duplicate_subagent_tool_ids_are_announced_once() -> None:
    mapper = ClaudeToAcp()
    frame = {
        "type": "assistant",
        "parent_tool_use_id": "toolu_parent",
        "message": {
            "content": [{"type": "tool_use", "id": "dup", "name": "Read", "input": {}}] * 2
        },
    }
    assert len(mapper.frame(frame)) == 1
    assert mapper.frame(frame) == []


def test_unparseable_tool_arguments_are_never_reported_as_raw_input() -> None:
    mapper = ClaudeToAcp()
    mapper.frame(
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "t", "name": "Bash"},
            },
        }
    )
    mapper.frame(
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"command":"rm -rf'},
            },
        }
    )
    (update,) = mapper.frame(
        {"type": "stream_event", "event": {"type": "content_block_stop", "index": 0}}
    )
    assert "rawInput" not in update and update["status"] == "in_progress"
