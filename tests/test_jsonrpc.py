"""The JSON-RPC peer's pinned decisions, each one because the alternative hangs. Ported from the PHP port's
JsonRpcPeerTest and prism-acp-ts test/jsonrpc.test.ts; wire shapes are compared as JSON text, as the far side reads
them.

A hostile or confused far side is the attack surface here: a response for an id never sent, a duplicate response, a
frame that is not an object, a handler that raises. None of them may be dropped silently, delivered twice, or leave a
caller waiting.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from conftest import run

from prism_acp import json_codec
from prism_acp.jsonrpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    JsonRpcPeer,
    RpcError,
    RpcTimeoutError,
)


class Sink:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.problems: list[str] = []
        self.peer = JsonRpcPeer(
            send=lambda message: self.sent.append(json_codec.encode(message)),
            on_protocol_error=lambda problem, _frame: self.problems.append(problem),
        )

    def receive(self, text: str) -> Any:
        return self.peer.receive(json_codec.decode(text))


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def test_sends_a_well_formed_request_in_the_reference_key_order_and_resolves() -> None:
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("session/prompt", {"text": "hi"}))
        await _settle()
        assert s.sent[0] == (
            '{"jsonrpc":"2.0","method":"session/prompt","id":1,"params":{"text":"hi"}}'
        )
        s.receive('{"jsonrpc":"2.0","id":1,"result":{"stopReason":"end_turn"}}')
        assert json_codec.encode(await answer) == '{"stopReason":"end_turn"}'

    run(body)


def test_omits_params_entirely_when_there_are_none() -> None:
    async def body() -> None:
        s = Sink()
        pending = asyncio.ensure_future(s.peer.request("initialize"))
        await _settle()
        s.peer.notify("session/cancel")
        assert s.sent[0] == '{"jsonrpc":"2.0","method":"initialize","id":1}'
        assert s.sent[1] == '{"jsonrpc":"2.0","method":"session/cancel"}'
        pending.cancel()

    run(body)


def test_sends_explicit_null_params_as_null() -> None:
    s = Sink()
    s.peer.notify("x", None)
    assert s.sent[0] == '{"jsonrpc":"2.0","method":"x","params":null}'


def test_correlates_strictly_by_id_with_responses_out_of_order() -> None:
    async def body() -> None:
        s = Sink()
        first = asyncio.ensure_future(s.peer.request("a"))
        second = asyncio.ensure_future(s.peer.request("b"))
        await _settle()
        s.receive('{"jsonrpc":"2.0","id":2,"result":"second"}')
        s.receive('{"jsonrpc":"2.0","id":1,"result":"first"}')
        assert await first == "first"
        assert await second == "second"

    run(body)


def test_rejects_with_the_code_and_data_the_far_side_sent() -> None:
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("fs/read_text_file"))
        await _settle()
        s.receive(
            '{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"bad path","data":{"path":"/x"}}}'
        )
        with pytest.raises(RpcError) as caught:
            await answer
        assert caught.value.code == INVALID_PARAMS
        assert caught.value.message == "bad path"
        assert json_codec.encode(caught.value.data) == '{"path":"/x"}'

    run(body)


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        ('{"code":"-32602","message":5}', INTERNAL_ERROR, "unknown RPC error"),
        ('{"code":1.5,"message":"m"}', INTERNAL_ERROR, "m"),
        ('{"code":1e300,"message":"m"}', INTERNAL_ERROR, "m"),
        ('{"code":-32000}', -32000, "unknown RPC error"),
    ],
)
def test_a_malformed_error_reply_still_rejects_with_a_usable_error(
    error: str, code: int, message: str
) -> None:
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("a"))
        await _settle()
        s.receive('{"jsonrpc":"2.0","id":1,"error":' + error + "}")
        with pytest.raises(RpcError) as caught:
            await answer
        assert (caught.value.code, caught.value.message) == (code, message)

    run(body)


def test_does_not_leave_a_caller_waiting_when_the_transport_refuses_the_write() -> None:
    def refuse(_message: Any) -> None:
        raise OSError("pipe closed")

    async def body() -> None:
        peer = JsonRpcPeer(send=refuse)
        with pytest.raises(OSError):
            await peer.request("a")
        assert peer.in_flight == 0

    run(body)


def test_tracks_the_in_flight_count() -> None:
    async def body() -> None:
        s = Sink()
        a = asyncio.ensure_future(s.peer.request("a"))
        b = asyncio.ensure_future(s.peer.request("b"))
        await _settle()
        assert s.peer.in_flight == 2
        s.receive('{"jsonrpc":"2.0","id":1,"result":null}')
        await a
        assert s.peer.in_flight == 1
        b.cancel()

    run(body)


def test_answers_a_request_with_no_handler_with_an_error_never_silence() -> None:
    async def body() -> None:
        s = Sink()
        await s.receive('{"jsonrpc":"2.0","id":9,"method":"fs/unknown"}')
        assert s.sent[0] == (
            '{"jsonrpc":"2.0","id":9,"error":{"code":-32601,"message":"method not found: fs/unknown"}}'
        )

    run(body)


def test_answers_a_raising_handler_with_its_rpc_error_or_as_an_internal_error() -> None:
    async def body() -> None:
        s = Sink()
        later: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def a(_params: Any) -> Any:
            raise RpcError(-32602, "bad", {"k": 1})

        def b(_params: Any) -> Any:
            raise RuntimeError("boom")

        async def d(_params: Any) -> Any:
            return await later

        async def e(_params: Any) -> Any:
            raise ValueError("async boom")

        s.peer.handle("a", a)
        s.peer.handle("b", b)
        s.peer.handle("c", lambda _params: None)
        s.peer.handle("d", d)
        s.peer.handle("e", e)
        replies = [
            s.receive('{"jsonrpc":"2.0","id":' + str(n + 1) + ',"method":"' + m + '"}')
            for n, m in enumerate("abcde")
        ]
        await _settle()
        later.set_result({"late": True})
        for reply in replies:
            await reply
        assert sorted(s.sent) == sorted(
            [
                '{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"bad","data":{"k":1}}}',
                '{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"boom"}}',
                '{"jsonrpc":"2.0","id":3,"result":null}',
                '{"jsonrpc":"2.0","id":4,"result":{"late":true}}',
                '{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"async boom"}}',
            ]
        )

    run(body)


def test_delivers_params_to_the_handler_and_replies_with_its_result() -> None:
    async def body() -> None:
        s = Sink()
        s.peer.handle("echo", lambda params: {"got": params})
        await s.receive('{"jsonrpc":"2.0","id":"abc","method":"echo","params":[1,"x"]}')
        assert s.sent == ['{"jsonrpc":"2.0","id":"abc","result":{"got":[1,"x"]}}']

    run(body)


def test_never_answers_a_notification_even_an_unknown_one() -> None:
    async def body() -> None:
        s = Sink()
        s.peer.on_notify("known", lambda _params: None)
        await s.receive('{"jsonrpc":"2.0","method":"known"}')
        await s.receive('{"jsonrpc":"2.0","method":"nobody/listens"}')
        await _settle()
        assert s.sent == []
        assert s.problems == ["unhandled notification: nobody/listens"]

    run(body)


def test_surfaces_a_raising_notification_handler_instead_of_losing_it() -> None:
    async def body() -> None:
        s = Sink()

        def boom(_params: Any) -> None:
            raise RuntimeError("handler blew up")

        s.peer.on_notify("n", boom)
        await s.receive('{"jsonrpc":"2.0","method":"n"}')
        assert s.sent == []
        assert s.problems == ["notification handler threw: handler blew up"]

    run(body)


def test_rejects_every_in_flight_request_when_the_transport_dies_and_refuses_new_ones() -> None:
    async def body() -> None:
        s = Sink()
        a = asyncio.ensure_future(s.peer.request("a"))
        b = asyncio.ensure_future(s.peer.request("b"))
        await _settle()
        s.peer.fail(RuntimeError("child exited"))
        with pytest.raises(RuntimeError, match="a: child exited"):
            await a
        with pytest.raises(RuntimeError, match="b: child exited"):
            await b
        with pytest.raises(RuntimeError, match="child exited"):
            await s.peer.request("c")
        with pytest.raises(RuntimeError, match="child exited"):
            s.peer.notify("d")
        assert s.peer.in_flight == 0
        assert s.peer.failed
        # Idempotent: a second failure changes nothing.
        s.peer.fail(RuntimeError("other"))
        with pytest.raises(RuntimeError, match="child exited"):
            await s.peer.request("e")

    run(body)


def test_a_reply_after_the_transport_died_is_reported_not_delivered() -> None:
    async def body() -> None:
        s = Sink()
        a = asyncio.ensure_future(s.peer.request("a"))
        await _settle()
        s.peer.fail(RuntimeError("gone"))
        s.receive('{"jsonrpc":"2.0","id":1,"result":"late"}')
        with pytest.raises(RuntimeError, match="gone"):
            await a
        assert s.problems == ["response for unknown id: 1"]

    run(body)


def test_reports_what_it_cannot_act_on_rather_than_dropping_it() -> None:
    async def body() -> None:
        s = Sink()
        s.receive('{"jsonrpc":"2.0","id":5,"result":1}')
        s.receive('{"jsonrpc":"2.0","method":"nobody/listens"}')
        s.receive("[1]")
        s.receive('{"jsonrpc":"2.0"}')
        s.receive("42")
        s.receive("null")
        await _settle()
        assert s.problems == [
            "response for unknown id: 5",
            "unhandled notification: nobody/listens",
            "frame is not a JSON-RPC object",
            "frame has neither a method nor an id",
            "frame is not a JSON-RPC object",
            "frame is not a JSON-RPC object",
        ]

    run(body)


def test_a_duplicate_response_is_reported_and_never_delivered_twice() -> None:
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("a"))
        await _settle()
        s.receive('{"jsonrpc":"2.0","id":1,"result":"first"}')
        s.receive('{"jsonrpc":"2.0","id":1,"result":"second"}')
        assert await answer == "first"
        assert s.problems == ["response for unknown id: 1"]

    run(body)


@pytest.mark.parametrize(
    "frame",
    [
        '{"jsonrpc":"2.0","id":"01","result":"spoof"}',
        '{"jsonrpc":"2.0","id":1.0000000000000002,"result":"spoof"}',
        '{"jsonrpc":"2.0","id":true,"result":"spoof"}',
        '{"jsonrpc":"2.0","id":[1],"result":"spoof"}',
    ],
)
def test_a_response_whose_id_only_looks_like_an_outstanding_one_is_not_delivered(
    frame: str,
) -> None:
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("a"))
        await _settle()
        s.receive(frame)
        await _settle()
        assert not answer.done() or answer.result() != "spoof"
        answer.cancel()
        assert s.problems

    run(body)


def test_a_string_id_spelling_the_number_correlates_as_the_reference_does() -> None:
    # The reference keys outstanding requests by String(id), and so does every port: "1" answers request 1. It is
    # still one answer for one request; a second is reported as a duplicate.
    async def body() -> None:
        s = Sink()
        answer = asyncio.ensure_future(s.peer.request("a"))
        await _settle()
        s.receive('{"jsonrpc":"2.0","id":"1","result":"string"}')
        s.receive('{"jsonrpc":"2.0","id":1,"result":"number"}')
        assert await answer == "string"
        assert s.problems == ["response for unknown id: 1"]

    run(body)


def test_a_request_with_a_timeout_raises_and_forgets_the_id() -> None:
    async def body() -> None:
        s = Sink()
        with pytest.raises(RpcTimeoutError):
            await s.peer.request("slow", timeout_ms=10)
        assert s.peer.in_flight == 0
        # A reply that arrives after the deadline is reported, not delivered.
        s.receive('{"jsonrpc":"2.0","id":1,"result":"late"}')
        assert s.problems == ["response for unknown id: 1"]

    run(body)


@pytest.mark.parametrize("timeout_ms", [0, -1, float("nan"), float("inf")])
def test_refuses_a_timeout_that_is_not_a_positive_finite_number(timeout_ms: float) -> None:
    async def body() -> None:
        s = Sink()
        with pytest.raises(ValueError):
            await s.peer.request("a", timeout_ms=timeout_ms)
        assert s.sent == []

    run(body)


def test_a_reply_the_transport_cannot_write_is_reported_not_raised() -> None:
    problems: list[str] = []

    def refuse(_message: Any) -> None:
        raise OSError("pipe closed")

    async def body() -> None:
        peer = JsonRpcPeer(send=refuse, on_protocol_error=lambda p, _f: problems.append(p))
        peer.handle("a", lambda _params: "ok")
        await peer.receive({"jsonrpc": "2.0", "id": 1, "method": "a"})
        assert problems == ["reply could not be sent: OSError"]

    run(body)
