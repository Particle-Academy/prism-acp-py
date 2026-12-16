"""The turn failure a client receives is rebuilt from its documented fields (G-372), as prism-acp-ts 0.48.0's
wireTurnFailure rebuilds it: the reason bounded and marked as provider text, the kind one of the five or ``other``,
and the reset a date JavaScript can hold, rounded up to a whole millisecond.

Ported from the PHP port's TurnFailureWireTest. The kind and reset rows are checked on ``TurnFailure.wire()``; the
end-to-end rows end a real turn through the driver interface and read the ``session/prompt`` error off the ACP wire.
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any

import pytest
from conftest import run

from prism_acp import json_codec, provider_text
from prism_acp.agent import DriverEvents, TurnOutcome
from prism_acp.agent.acp_agent import AcpAgent
from prism_acp.jsonrpc import JsonRpcPeer
from prism_acp.turn_failure import MAX_DATE_MS, TurnFailure


def wire(failure: TurnFailure) -> dict[str, Any]:
    out = failure.wire()
    assert out is not None
    return out


@pytest.mark.parametrize(
    ("kind", "sent"),
    [
        ("rate_limit", "rate_limit"),
        ("overloaded", "overloaded"),
        ("auth", "auth"),
        ("billing", "billing"),
        ("other", "other"),
        # Padded, cased, look-alike (Cyrillic a), zero-width, bidi and invented kinds are not the documented one.
        ("rate_limit ", "other"),
        (" auth", "other"),
        ("Rate_Limit", "other"),
        ("r\u0430te_limit", "other"),
        ("rate_limit\u200b", "other"),
        ("\u202ebilling", "other"),
        ("owned-unknown-kind", "other"),
        ("", "other"),
    ],
)
def test_sends_a_documented_kind_as_it_is_and_every_other_kind_as_other(
    kind: str, sent: str
) -> None:
    assert wire(TurnFailure("rate_limit", kind))["kind"] == sent


@pytest.mark.parametrize(
    ("reset", "sent"),
    [
        (1_800_000_000_000, 1_800_000_000_000),
        (1_800_000_000_000.4, 1_800_000_000_001),
        (0, 0),
        (8_640_000_000_000_000, 8_640_000_000_000_000),
        (8_640_000_000_000_001, None),
        (8.64e15 + 2048, None),
        (1e300, None),
        (-1, None),
        (-0.5, None),
        (math.inf, None),
        (-math.inf, None),
        (math.nan, None),
        (None, None),
        (True, None),
    ],
)
def test_sends_a_reset_only_as_a_date_javascript_can_hold_rounded_up(
    reset: Any, sent: int | None
) -> None:
    out = wire(TurnFailure("rate_limit", "rate_limit", reset))
    assert out.get("resetsAtMs") == sent
    if sent is not None:
        assert isinstance(out["resetsAtMs"], int)
        assert out["resetsAtMs"] <= MAX_DATE_MS


def test_sends_the_documented_fields_only_as_plain_json() -> None:
    out = wire(TurnFailure("rate_limit", "rate_limit", 1_800_000_000_000))
    assert json_codec.encode(out) == (
        '{"reason":"rate_limit","kind":"rate_limit","resetsAtMs":1800000000000}'
    )


def test_marks_hidden_and_control_characters_in_the_reason_and_bounds_it() -> None:
    assert wire(TurnFailure("limit\x1b[31m\u202ex", "other"))["reason"] == (
        "limit<U+001B>[31m<U+202E>x"
    )
    # The Python equivalent of PHP's invalid-UTF-8 row: a lone surrogate is marked, never sent raw.
    assert wire(TurnFailure("bad \ud800 utf-16", "other"))["reason"] == "bad <U+D800> utf-16"
    assert wire(TurnFailure("tab\tand\nline", "other"))["reason"] == "tab\tand\nline"
    long = wire(TurnFailure("r" * 10_000, "other"))["reason"]
    assert (
        long == "r" * (provider_text.MAX + len(provider_text.TRUNCATED)) + provider_text.TRUNCATED
    )


def test_sends_no_failure_for_a_failure_that_names_no_reason() -> None:
    assert TurnFailure("", "rate_limit", 1_800_000_000_000).wire() is None


def test_serializes_as_the_wire_form_wherever_it_is_encoded() -> None:
    assert json_codec.encode(TurnFailure("rate_limit ", "rate_limit ", math.inf).to_json()) == (
        '{"reason":"rate_limit ","kind":"other"}'
    )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"codexErrorInfo": "usageLimitExceeded"}, ("usageLimitExceeded", "rate_limit")),
        ({"codexErrorInfo": {"httpConnectionFailed": {}}}, ("httpConnectionFailed", None)),
        ({"codexErrorInfo": "inventedByAHostileServer"}, ("inventedByAHostileServer", "other")),
        ({"codexErrorInfo": ""}, None),
        ({"codexErrorInfo": {}}, None),
        ({"message": "no info"}, None),
        ("usageLimitExceeded", None),
        (None, None),
    ],
)
def test_reads_a_codex_turn_error(error: Any, expected: tuple[str, str | None] | None) -> None:
    failure = TurnFailure.from_codex(error)
    if expected is None:
        assert failure is None
        return
    assert failure is not None
    assert failure.reason == expected[0]
    if expected[1] is not None:
        assert failure.kind == expected[1]


# End to end: the error the client receives for a turn the driver ended with a failure.


class _Driver:
    def __init__(self, events: DriverEvents) -> None:
        self.events = events

    def start(self) -> None:
        pass

    def prompt(self, content: str | list[dict[str, Any]]) -> None:
        pass

    def end_input(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def cli_session_id(self) -> str | None:
        return None

    def withheld_credentials(self) -> list[str]:
        return []


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def failed_turn_error(failure: TurnFailure | None) -> dict[str, Any]:
    sent: list[Any] = []
    drivers: list[_Driver] = []
    peer = JsonRpcPeer(send=lambda m: sent.append(json_codec.decode(json_codec.encode(m))))

    def factory(_options: dict[str, Any], events: DriverEvents) -> _Driver:
        drivers.append(_Driver(events))
        return drivers[-1]

    AcpAgent(peer=peer, driver_factory=factory, new_session_id=lambda: "sess_fail")
    peer.receive(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    )
    peer.receive(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {"cwd": os.getcwd(), "mcpServers": []},
        }
    )
    await _settle()
    peer.receive(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {"sessionId": "sess_fail", "prompt": [{"type": "text", "text": "hi"}]},
        }
    )
    await _settle()
    on_turn_end = drivers[0].events.on_turn_end
    assert on_turn_end is not None
    on_turn_end(TurnOutcome(None, True, "error", failure))
    await _settle()
    for message in sent:
        if message.get("id") == 3:
            error: dict[str, Any] = message["error"]
            return error
    raise AssertionError("session/prompt was not answered")


def test_a_failed_turn_carries_the_rebuilt_failure_on_the_wire() -> None:
    error = run(lambda: failed_turn_error(TurnFailure("rate_limit ", "rate_limit\u200b", math.nan)))
    assert error["code"] == -32603
    assert error["message"] == "turn did not complete: error"
    assert json_codec.encode(error["data"]) == (
        '{"particle.academy/turn_failure":{"reason":"rate_limit ","kind":"other"}}'
    )


def test_a_failure_that_names_no_reason_sends_no_data() -> None:
    assert "data" not in run(lambda: failed_turn_error(TurnFailure("", "rate_limit", 1)))
    assert "data" not in run(lambda: failed_turn_error(None))
