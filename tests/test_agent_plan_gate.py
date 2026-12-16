"""The plan gate (G-362, G-376, G-377), row for row with the PHP port's AgentPlanGateTest and AgentPlanGateBoundsTest,
which are themselves row for row with prism-acp-ts 0.48.0's acp-agent test.

``plan_update`` and ``plan_removed`` MUST NOT reach a client that did not advertise ``clientCapabilities.plan``; a plan
entry MUST carry a priority; and every plan field is capped and checked for hidden characters. Every row enters where a
driver does, ``DriverEvents.on_update``, and is read back off the ACP wire.

PHP's rows on invalid UTF-8 have no Python equivalent (a str cannot hold it); the Python equivalent is a lone
surrogate, which is what the reference refuses, and those rows use one.
"""

from __future__ import annotations

import asyncio
import os
from collections import UserDict, UserList
from collections.abc import Callable
from typing import Any

import pytest

from prism_acp import json_codec
from prism_acp.agent import DriverEvents
from prism_acp.agent.acp_agent import AcpAgent
from prism_acp.jsonrpc import JsonRpcPeer

ENTRY = {"content": "step", "priority": "medium", "status": "pending"}
HIDDEN_ID = "plan update was not sent: its planId holds a control, format or invisible character"
HIDDEN_MARKDOWN = (
    "plan update was not sent: its markdown path holds a control, format or invisible character, "
    "or its content a control or bidi character"
)
TOO_MANY = "plan update was not sent: it has more than 256 entries"
MALFORMED_ENTRIES = (
    "plan update was not sent: an entry was not an object with a string content, an ACP status "
    "and an object _meta"
)
MALFORMED_SNAPSHOT = (
    "update was not sent: it does not serialize as an object of the kind it declares"
)
NO_KIND = "update without a string sessionUpdate of its own was not sent"

ADVERTISED: dict[str, Any] = {"plan": {}}
PLAN_CLIENTS = [pytest.param(ADVERTISED, id="advertised plan"), pytest.param({}, id="did not")]


class _Driver:
    def __init__(self, options: dict[str, Any], events: DriverEvents) -> None:
        self.options = options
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


class Session:
    def __init__(self, reporter: Callable[[str, str, bool | None], None] | None = None) -> None:
        self.sent: list[Any] = []
        self.problems: list[str] = []
        self.drivers: list[_Driver] = []
        self.peer = JsonRpcPeer(
            send=lambda message: self.sent.append(json_codec.decode(json_codec.encode(message)))
        )

        def factory(options: dict[str, Any], events: DriverEvents) -> _Driver:
            driver = _Driver(options, events)
            self.drivers.append(driver)
            return driver

        AcpAgent(
            peer=self.peer,
            driver_factory=factory,
            new_session_id=lambda: "sess_plan",
            on_protocol_error=reporter
            or (lambda _session, problem, _recoverable: self.problems.append(problem)),
        )

    async def open(self, client_capabilities: Any) -> Session:
        params: dict[str, Any] = {"protocolVersion": 1}
        if client_capabilities is not None:
            params["clientCapabilities"] = client_capabilities
        self.peer.receive({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params})
        self.peer.receive(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": os.getcwd(), "mcpServers": []},
            }
        )
        await _drain()
        return self

    def emit(self, update: Any) -> None:
        """Emit as the driver does. Nothing the gate refuses may raise back into the driver's event path."""
        on_update = self.drivers[0].events.on_update
        assert on_update is not None
        on_update(update)

    def params(self) -> list[Any]:
        return [m["params"] for m in self.sent if m.get("method") == "session/update"]

    def updates(self) -> list[Any]:
        return [p["update"] for p in self.params()]


async def _drain() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def session(capabilities: Any, reporter: Any = None) -> Session:
    async def make() -> Session:
        return await Session(reporter).open(capabilities)

    # The agent and peer only need a loop while a request is answered; the gate itself is synchronous.
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(make())
    finally:
        loop.close()


def markdown(**plan_fields: Any) -> dict[str, Any]:
    return {
        "sessionUpdate": "plan_update",
        "plan": {"type": "markdown", "planId": "pl_md", "content": "# plan", **plan_fields},
    }


def items(plan_id: str = "pl_1", entries: Any = None, **extra: Any) -> dict[str, Any]:
    return {
        "sessionUpdate": "plan_update",
        "plan": {
            "type": "items",
            "planId": plan_id,
            "entries": [ENTRY] if entries is None else entries,
            **extra,
        },
    }


# AgentPlanGateTest


@pytest.mark.parametrize(
    ("capabilities", "accepted"), [({"plan": {}}, True), ({"plan": None}, False), (None, False)]
)
def test_tells_each_driver_whether_the_client_accepts_plan_updates(
    capabilities: Any, accepted: bool
) -> None:
    s = session(capabilities)
    assert s.drivers[0].options["clientCapabilities"] == {"plan": accepted}
    assert list(s.drivers[0].options) == ["cwd", "mcpServers", "clientCapabilities"]


def test_forwards_plan_update_and_plan_removed_to_a_client_that_advertised_plan() -> None:
    s = session(ADVERTISED)
    with_meta = items(_meta={"particle.academy/plan": {"revision": 1}})
    s.emit(with_meta)
    s.emit({"sessionUpdate": "plan_removed", "planId": "pl_1"})
    assert json_codec.encode(s.updates()) == json_codec.encode(
        [with_meta, {"sessionUpdate": "plan_removed", "planId": "pl_1"}]
    )
    assert all(p["sessionId"] == "sess_plan" for p in s.params())


def test_turns_plan_update_into_the_full_replacement_plan_for_a_client_that_did_not() -> None:
    s = session({})
    s.emit(items(_meta={"particle.academy/plan": {"revision": 1}}))
    assert json_codec.encode(s.updates()) == json_codec.encode(
        [
            {
                "sessionUpdate": "plan",
                "entries": [ENTRY],
                "_meta": {"particle.academy/plan": {"revision": 1}},
            }
        ]
    )


def test_sends_no_removal_markdown_or_delta_to_a_client_without_plan_and_reports_each() -> None:
    s = session(None)
    s.emit({"sessionUpdate": "plan_removed", "planId": "pl_1"})
    s.emit(markdown())
    s.emit({"sessionUpdate": "plan_update", "delta": "progress"})
    assert s.updates() == []
    assert len(s.problems) == 3


def test_refuses_a_plan_update_that_is_not_acp_shaped_even_for_a_client_that_advertised() -> None:
    s = session(ADVERTISED)
    s.emit({"sessionUpdate": "plan_update", "delta": "progress"})
    s.emit({"sessionUpdate": "plan_update", "plan": {"type": "items", "entries": []}})
    assert s.updates() == []
    assert len(s.problems) == 2


@pytest.mark.parametrize("capabilities", PLAN_CLIENTS)
def test_gives_a_plan_entry_with_no_valid_priority_the_neutral_one(capabilities: Any) -> None:
    s = session(capabilities)
    s.emit(
        {
            "sessionUpdate": "plan",
            "entries": [
                {"content": "a", "status": "pending"},
                {"content": "b", "priority": "urgent", "status": "completed"},
                {"content": "c", "priority": "high", "status": "pending"},
                {"content": "d", "priority": 7, "status": "pending"},
            ],
        }
    )
    assert [e["priority"] for e in s.updates()[0]["entries"]] == [
        "medium",
        "medium",
        "high",
        "medium",
    ]
    assert len(s.problems) == 1


# AgentPlanGateBoundsTest

HIDDEN_IDS = [
    "pl\u202e1",
    "pl\x1b[31m",
    "pl\u200b",
    "pl\x00",
    "pl\ud800",
    # Padded and disguised: trailing zero-width, a leading BOM, an isolate pair, a tag character, a soft hyphen,
    # a Hangul filler, a line separator, a bare CR, DEL, a C1 control, a variation selector.
    "pl_1\u200b",
    "\ufeffpl_1",
    "pl\u20661\u2069",
    "pl_1\U000e0041",
    "pl\xad1",
    "pl\u3164",
    "pl\u20281",
    "pl\r1",
    "pl\x7f",
    "pl\x85",
    "pl\ufe0f",
    "pl\udfff",
]


def test_refuses_a_plan_id_holding_a_control_format_or_invisible_character() -> None:
    s = session(ADVERTISED)
    for plan_id in HIDDEN_IDS:
        s.emit(items(plan_id))
        s.emit({"sessionUpdate": "plan_removed", "planId": plan_id})
    assert s.updates() == []
    assert s.problems == [HIDDEN_ID] * (len(HIDDEN_IDS) * 2)

    # The controls: an ordinary id, non-ASCII letters, an id padded with spaces and one with a look-alike letter are
    # sent unchanged: a planId is an opaque key the client matches exactly.
    controls = ["plan_\xe9.1:a-b", " pl_1 ", "pl_\u04401"]
    for plan_id in controls:
        s.emit(items(plan_id))
    assert [u["plan"]["planId"] for u in s.updates()] == controls


BAD_MARKDOWN: list[dict[str, str]] = [
    {"path": "\u202e../../etc/passwd"},
    {"path": "a\u200bb"},
    {"path": "a\x00"},
    {"path": "docs/a\r\n.md"},
    {"path": "docs/\ud800.md"},
    {"content": "safe\rEVIL"},
    {"content": "ends\r"},
    {"content": "a\u206ab"},
    {"content": "a\ufff9b"},
    {"content": "x\x1b[2J"},
    {"content": "\u202eevil"},
    {"content": "a\u2066b\u2069"},
    {"content": "a\x07"},
    {"content": "a\ud800"},
    {"content": "a\u2028b"},
    {"content": "a\u200fb"},
    {"content": "a\u061c"},
    {"content": "\ufeff# plan"},
    {"content": "a\x9b31m"},
    {"content": "a\x0b"},
    {"content": "a\udc00"},
]


def test_refuses_a_hidden_markdown_path_or_control_or_bidi_markdown_content() -> None:
    s = session(ADVERTISED)
    for fields in BAD_MARKDOWN:
        s.emit(markdown(**fields))
    assert s.updates() == []
    assert s.problems == [HIDDEN_MARKDOWN] * len(BAD_MARKDOWN)

    # The control: line breaks, tabs, a joined emoji and a non-ASCII path are ordinary markdown.
    content = "# Plan\r\n\t- step \U0001f469\u200d\U0001f4bb\n"
    s.emit(markdown(content=content, path="docs/pl\xe4n.md"))
    sent = s.updates()
    assert len(sent) == 1
    assert sent[0]["plan"]["content"] == content
    assert sent[0]["plan"]["path"] == "docs/pl\xe4n.md"


def test_refuses_markdown_content_a_path_or_a_plan_id_over_the_caps() -> None:
    s = session(ADVERTISED)
    # At every cap, counted in code points: an astral character is one.
    s.emit(markdown(content="\U0001f600" * 65536, path="p" * 4096, planId="i" * 256))
    s.emit({"sessionUpdate": "plan_removed", "planId": "\xe9" * 256})
    assert len(s.updates()) == 2
    assert s.problems == []

    bad = [
        markdown(content="x" * 65537),
        markdown(path="p" * 4097),
        markdown(planId="i" * 257),
        items("i" * 257),
        {"sessionUpdate": "plan_removed", "planId": "\xe9" * 257},
    ]
    for update in bad:
        s.emit(update)
    assert len(s.updates()) == 2
    assert len(s.problems) == len(bad)
    assert all("larger than" in p for p in s.problems)


class _Trap(dict[str, Any]):
    """A dict subclass whose reads raise: the gate must never read it."""

    reads = 0

    def get(self, *_args: Any, **_kwargs: Any) -> Any:
        _Trap.reads += 1
        raise RuntimeError("read")

    def __getitem__(self, key: str) -> Any:
        _Trap.reads += 1
        raise RuntimeError("read")


@pytest.mark.parametrize("capabilities", PLAN_CLIENTS)
def test_refuses_more_entries_than_the_cap_before_reading_any(capabilities: Any) -> None:
    s = session(capabilities)
    at = [{"content": f"step {i}", "priority": "medium", "status": "pending"} for i in range(256)]
    s.emit({"sessionUpdate": "plan", "entries": at})
    s.emit(items(entries=at))
    assert len(s.updates()) == 2
    assert s.problems == []

    _Trap.reads = 0
    over = [*at, _Trap()]
    s.emit({"sessionUpdate": "plan", "entries": over})
    s.emit(items(entries=over))
    assert len(s.updates()) == 2
    assert _Trap.reads == 0
    assert s.problems == [TOO_MANY, TOO_MANY]


class _LyingList(list[Any]):
    def __len__(self) -> int:
        return 1


def test_counts_only_a_real_list() -> None:
    s = session(ADVERTISED)
    many = [
        {"content": f"step {i}", "priority": "medium", "status": "pending"} for i in range(5000)
    ]
    lists: list[Any] = [
        _LyingList(many),
        UserList(many),
        tuple(many),
        iter(many),
        {0: ENTRY, 2: ENTRY},
        {"a": ENTRY},
    ]
    for entries in lists:
        s.emit({"sessionUpdate": "plan", "entries": entries})
        s.emit(items(entries=entries))
    assert s.updates() == []
    assert len(s.problems) == len(lists) * 2
    assert all("more than" not in p for p in s.problems)


def _meta(size: int) -> dict[str, str]:
    # JSON {"k":"..."} is eight bytes around the value.
    return {"k": "x" * (size - 8)}


@pytest.mark.parametrize("capabilities", PLAN_CLIENTS)
def test_refuses_an_entry_content_or_a_meta_over_the_caps(capabilities: Any) -> None:
    s = session(capabilities)
    # e-acute is two bytes in UTF-8 and one code point.
    wide_meta = {"k": "\xe9" * 8189}
    full: dict[str, Any] = {
        "content": "\xe9" * 1024,
        "priority": "medium",
        "status": "pending",
        "_meta": _meta(16384),
    }
    s.emit({"sessionUpdate": "plan", "entries": [full], "_meta": _meta(16384)})
    assert len(s.updates()) == 1
    assert s.problems == []

    over = {**full, "content": full["content"] + "x"}
    bad = [
        {"sessionUpdate": "plan", "entries": [over]},
        {"sessionUpdate": "plan", "entries": [{**full, "_meta": _meta(16385)}]},
        {"sessionUpdate": "plan", "entries": [{**full, "_meta": wide_meta}]},
        {"sessionUpdate": "plan", "entries": [full], "_meta": _meta(16385)},
        items(entries=[over]),
        items(entries=[full], _meta=_meta(16385)),
        {**items(entries=[full]), "_meta": wide_meta},
        {"sessionUpdate": "plan_removed", "planId": "pl_1", "_meta": _meta(16385)},
    ]
    for update in bad:
        s.emit(update)
    assert len(s.updates()) == 1
    assert len(s.problems) == len(bad)
    # A client without plan support is refused plan_removed before its _meta is read.
    named = s.problems if capabilities else s.problems[:-1]
    assert all("larger than" in p for p in named)


@pytest.mark.parametrize("capabilities", PLAN_CLIENTS)
def test_sends_the_checked_fields_not_a_copy_of_what_the_driver_passed(capabilities: Any) -> None:
    s = session(capabilities)
    s.emit(
        {
            "sessionUpdate": "plan",
            "entries": [{**ENTRY, "extra": "x", "_meta": {"k": 1}}],
            "_meta": {"m": 1},
            "stray": True,
        }
    )
    s.emit(
        {
            **items(entries=[{**ENTRY, "_meta": None}], stray=1),
            "_meta": None,
        }
    )
    s.emit({"sessionUpdate": "plan_removed", "planId": "pl_1", "_meta": {"k": 1}, "extra": "x"})
    sent = s.updates()
    assert json_codec.encode(sent[0]) == json_codec.encode(
        {"sessionUpdate": "plan", "entries": [{**ENTRY, "_meta": {"k": 1}}], "_meta": {"m": 1}}
    )
    expected = (
        {
            "sessionUpdate": "plan_update",
            "plan": {"type": "items", "planId": "pl_1", "entries": [ENTRY]},
        }
        if capabilities
        else {"sessionUpdate": "plan", "entries": [ENTRY]}
    )
    assert json_codec.encode(sent[1]) == json_codec.encode(expected)
    if capabilities:
        assert json_codec.encode(sent[2]) == json_codec.encode(
            {"sessionUpdate": "plan_removed", "planId": "pl_1", "_meta": {"k": 1}}
        )
    else:
        assert len(sent) == 2


class _Mapping(UserDict[str, Any]):
    pass


class _DictSubclass(dict[str, Any]):
    pass


def test_reads_an_entry_only_as_a_plain_dict() -> None:
    s = session(ADVERTISED)
    bad: list[Any] = [
        _Mapping(ENTRY),
        _DictSubclass(ENTRY),
        {**ENTRY, "status": "done"},
        {**ENTRY, "content": 5},
        {**ENTRY, "_meta": [1]},
        "step",
        None,
    ]
    for entry in bad:
        s.emit({"sessionUpdate": "plan", "entries": [entry]})
    assert s.updates() == []
    assert s.problems == [MALFORMED_ENTRIES] * len(bad)


@pytest.mark.parametrize("capabilities", PLAN_CLIENTS)
def test_sends_no_plan_whose_meta_would_not_serialize_as_an_object(capabilities: Any) -> None:
    s = session(capabilities)
    metas: list[Any] = [
        5,
        "x",
        ["a", "b"],
        _DictSubclass({"k": 1}),
        {"k": object()},
        {"nested": {"deeper": {1, 2}}},
    ]
    for meta in metas:
        for update in [
            {"sessionUpdate": "plan", "entries": [{**ENTRY, "_meta": meta}]},
            {"sessionUpdate": "plan", "entries": [ENTRY], "_meta": meta},
            items(entries=[{**ENTRY, "_meta": meta}]),
            items(_meta=meta),
            {**items(), "_meta": meta},
        ]:
            s.emit(update)
    assert s.updates() == []
    assert len(s.problems) == len(metas) * 5


def test_sends_every_other_update_as_it_serialized_and_refuses_one_without_a_kind() -> None:
    s = session(ADVERTISED)

    def chunk(content: Any) -> dict[str, Any]:
        return {"sessionUpdate": "agent_message_chunk", "content": content}

    s.emit(chunk({"type": "text", "text": "checked"}))
    s.emit(chunk({"type": "text", "text": object()}))
    s.emit(chunk({"type": "text", "text": {1, 2}}))
    # As JSON.stringify writes it, a non-finite number is null: the reference sends it so, and so does this port.
    s.emit(chunk({"type": "text", "text": float("inf")}))
    s.emit({"content": {"type": "text", "text": "no kind"}})
    s.emit({"sessionUpdate": 7})
    s.emit(_DictSubclass({"sessionUpdate": "agent_message_chunk"}))
    assert json_codec.encode(s.updates()) == json_codec.encode(
        [chunk({"type": "text", "text": "checked"}), chunk({"type": "text", "text": None})]
    )
    assert s.problems == [MALFORMED_SNAPSHOT, MALFORMED_SNAPSHOT, NO_KIND, NO_KIND, NO_KIND]


def test_a_snapshot_is_what_is_sent_so_a_later_mutation_cannot_change_it() -> None:
    s = session(ADVERTISED)
    content = {"type": "text", "text": "checked"}
    s.emit({"sessionUpdate": "agent_message_chunk", "content": content})
    content["text"] = "swapped"
    assert s.updates()[0]["content"]["text"] == "checked"


def test_a_host_reporter_that_raises_neither_reaches_the_driver_nor_stops_a_corrected_plan() -> (
    None
):
    def reporter(_session: str, _problem: str, _recoverable: bool | None) -> None:
        raise RuntimeError("reporter")

    s = session(None, reporter)
    s.emit({"sessionUpdate": "plan"})
    s.emit({"sessionUpdate": "plan_removed", "planId": "pl\u202e"})
    s.emit({"sessionUpdate": "plan", "entries": [{"content": "x", "status": "pending"}]})
    assert json_codec.encode([u["entries"] for u in s.updates()]) == json_codec.encode(
        [[{"content": "x", "priority": "medium", "status": "pending"}]]
    )
