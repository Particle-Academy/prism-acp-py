"""The ACP agent surface: ``initialize``, ``authenticate``, ``session/new``, ``session/load``, ``session/set_model``,
``session/prompt`` and ``session/cancel``.

Ported from prism-acp-ts ``src/acp/agent.ts`` (through the PHP port's ``AcpAgent``, which carries the reference's plan
gate from 0.48.0); their comments carry the reasoning. The short of it:

- Several sessions, each its own driver and its own agent process, from the start.
- Capabilities are claims, reported honestly: ``loadSession`` is true because it is proven, and prompt capabilities
  come from the driver's own declaration.
- A turn that did not finish is answered as an ERROR, never given the nearest-looking stop reason.
- ``session/load`` refuses, at the load, an id that cannot resume: one this server minted, one whose agent is still
  running, and one the session probe says does not exist.
- Every update a driver sends passes the plan gate before it reaches the client.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .. import _js, json_codec, mcp, meta, models, plan
from .._version import VERSION
from ..hidden_characters import in_markdown, in_plan_text
from ..jsonrpc import INTERNAL_ERROR, INVALID_PARAMS, JsonRpcPeer, RpcError
from ..ndjson import utf8_length
from ..prompt import PromptRefused, block_kind, blocks
from .driver import AgentDriver, CancelsTurns, ReportsModels
from .events import DriverEvents, PermissionOutcome, TurnOutcome

#: The protocol version this agent speaks.
PROTOCOL_VERSION = 1

#: The shape session/new mints: ``sess_<counter>_<epoch ms>``. Deliberately narrow.
_MINTED_SESSION_ID = re.compile(r"sess_\d+_\d+\Z", re.ASCII)

_PRIORITIES = ("high", "medium", "low")
_PLAN_ENTRY_STATUSES = ("pending", "in_progress", "completed")

_MALFORMED_ENTRIES = (
    "plan update was not sent: an entry was not an object with a string content, "
    "an ACP status and an object _meta"
)
_MALFORMED_META = "plan update was not sent: its _meta was not an object that serializes as one"
_MALFORMED_READ = "plan update was not sent: reading it threw"
_MALFORMED_SNAPSHOT = (
    "update was not sent: it does not serialize as an object of the kind it declares"
)
_OVERSIZE_CONTENT = (
    "plan update was not sent: an entry content is larger than "
    f"{plan.ENTRY_CONTENT_MAX} code points"
)
_OVERSIZE_META = (
    f"plan update was not sent: a _meta is larger than {plan.META_MAX_BYTES} bytes of JSON"
)
_OVERSIZE_ENTRIES = f"plan update was not sent: it has more than {plan.ENTRIES_MAX} entries"
_OVERSIZE_MARKDOWN = (
    "plan update was not sent: its markdown content is larger than "
    f"{plan.MARKDOWN_MAX} code points or its path larger than {plan.PATH_MAX}"
)
_OVERSIZE_PLAN_ID = f"plan update was not sent: its planId is larger than {plan.ID_MAX} code points"
_HIDDEN_PLAN_ID = (
    "plan update was not sent: its planId holds a control, format or invisible character"
)
_HIDDEN_MARKDOWN = (
    "plan update was not sent: its markdown path holds a control, format or invisible "
    "character, or its content a control or bidi character"
)

DriverFactory = Callable[[dict[str, Any], DriverEvents], AgentDriver]
ProbeSession = Callable[[str], Mapping[str, str]]


class _Refused(Exception):
    """A plan gate refusal, carrying the problem reported."""


@dataclass
class _Turn:
    settle: asyncio.Future[TurnOutcome]
    cancelled: bool = False


@dataclass
class _Session:
    id: str
    cwd: str
    driver: AgentDriver | None = None
    turn: _Turn | None = None
    exited: bool = False
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)


class AcpAgent:
    """The agent surface over one :class:`~prism_acp.jsonrpc.JsonRpcPeer`.

    ``driver_factory(options, events)`` builds a driver for each session. ``options`` is
    ``{"cwd", "mcpServers", "clientCapabilities": {"plan": bool}}`` plus ``"resumeSessionId"`` for a
    load; pass it to a driver options' ``for_session`` so nothing else an ACP client sends reaches
    trusted host policy.
    """

    def __init__(
        self,
        peer: JsonRpcPeer,
        driver_factory: DriverFactory,
        driver_capabilities: Mapping[str, Any] | None = None,
        probe_session: ProbeSession | None = None,
        agent_info: Mapping[str, str] | None = None,
        new_session_id: Callable[[], str] | None = None,
        on_stderr: Callable[[str, str], None] | None = None,
        on_protocol_error: Callable[[str, str, bool | None], None] | None = None,
        model_wait_seconds: float = 10.0,
    ) -> None:
        self._peer = peer
        self._driver_factory = driver_factory
        self._capabilities = dict(driver_capabilities) if driver_capabilities is not None else None
        self._probe_session = probe_session
        self._agent_info = dict(agent_info) if agent_info is not None else None
        self._new_session_id = new_session_id
        self._on_stderr = on_stderr
        self._on_protocol_error = on_protocol_error
        self._model_wait_seconds = model_wait_seconds
        self._sessions: dict[str, _Session] = {}
        self._counter = 0
        self._minted: set[str] = set()
        self._client_accepts_plan = False
        peer.handle("initialize", self._initialize)
        peer.handle("authenticate", lambda _params: None)
        peer.handle("session/new", self._session_new)
        peer.handle("session/load", self._session_load)
        peer.handle("session/set_model", self._session_set_model)
        peer.handle("session/prompt", self._session_prompt)
        peer.on_notify("session/cancel", self._session_cancel)

    def session_ids(self) -> list[str]:
        """Session ids currently open."""
        return list(self._sessions)

    def close_all(self) -> None:
        """Stop every session's process."""
        for session in self._sessions.values():
            if session.driver is not None:
                session.driver.kill()
        self._sessions = {}

    # initialize

    def _initialize(self, params: Any) -> dict[str, Any]:
        # The spec negotiates: we speak 1, and say so whatever was asked.
        self._client_accepts_plan = plan.client_accepts_plan_updates(
            _js.get(params, "clientCapabilities")
        )
        capabilities: dict[str, Any] = {}
        if self._capabilities is not None and "mcpCapabilities" in self._capabilities:
            capabilities["mcpCapabilities"] = self._capabilities["mcpCapabilities"]
        accepts = self._accepts()
        capabilities["loadSession"] = True
        capabilities["promptCapabilities"] = {
            "image": "image" in accepts,
            "audio": False,
            "embeddedContext": "resource-text" in accepts or "resource-blob" in accepts,
        }
        info = self._agent_info
        response: dict[str, Any] = {
            "protocolVersion": PROTOCOL_VERSION,
            "agentInfo": info
            if info is not None
            else {"name": "prism-ai-acp", "title": "Prism ACP", "version": VERSION},
            # Empty because there is no authentication STEP: the CLI is already signed in.
            "authMethods": [],
            "agentCapabilities": capabilities,
        }
        # No declaration means the embedder did not identify a driver; inventing false values
        # would be a claim.
        if self._capabilities is None:
            return response
        return meta.with_meta(response, {meta.DRIVER_CAPABILITIES: self._capabilities})

    # session/new, session/load, session/set_model

    async def _session_new(self, params: Any) -> Any:
        cwd = _require_absolute_cwd(params)
        servers = self._mcp_servers(params)
        if self._new_session_id is not None:
            session_id = self._new_session_id()
        else:
            self._counter += 1
            session_id = f"sess_{self._counter}_{int(time.time() * 1000)}"
        self._open(session_id, cwd, None, servers)
        self._minted.add(session_id)
        return await self._with_models({"sessionId": session_id}, session_id)

    async def _session_load(self, params: Any) -> Any:
        cwd = _require_absolute_cwd(params)
        servers = self._mcp_servers(params)
        session_id = _js.string(params, "sessionId")
        if session_id is None:
            raise RpcError(INVALID_PARAMS, "session/load requires a sessionId")
        # Refused only while the session is genuinely LIVE: an exited session is the main thing
        # anyone resumes.
        existing = self._sessions.get(session_id)
        if existing is not None and not existing.exited:
            raise RpcError(
                INVALID_PARAMS,
                f"session {session_id} is already open and its agent is still running",
            )
        for session in self._sessions.values():
            if (
                not session.exited
                and session.driver is not None
                and session.driver.cli_session_id() == session_id
            ):
                raise RpcError(
                    INVALID_PARAMS,
                    f"session {session_id} is already open as {session.id} "
                    "and its agent is still running",
                )
        if _MINTED_SESSION_ID.match(session_id) is not None or session_id in self._minted:
            raise RpcError(
                INVALID_PARAMS,
                f"{session_id} is an ACP session id minted by this server and cannot be resumed "
                "by the provider. Resume with the CLI's own session id, sent as "
                f"'{meta.CLI_SESSION_ID}' in the _meta of the first session/update of the "
                "original session.",
            )
        probe = self._probe_session(session_id) if self._probe_session is not None else None
        if probe is not None and probe.get("existence") == "absent":
            raise RpcError(INVALID_PARAMS, f"cannot resume {session_id}: {probe.get('detail', '')}")
        self._open(session_id, cwd, session_id, servers)
        # The spec's result is an empty object; history arrives as session/update notifications.
        return await self._with_models({}, session_id)

    async def _with_models(self, result: dict[str, Any], session_id: str) -> dict[str, Any]:
        """ACP's (unstable) session model state from the provider itself, waited for at most
        model_wait_seconds and LEFT OUT, never invented, if the driver cannot say."""
        session = self._sessions.get(session_id)
        driver = session.driver if session is not None else None
        if not isinstance(driver, ReportsModels):
            return result
        task = asyncio.ensure_future(driver.model_state())
        try:
            state = await asyncio.wait_for(asyncio.shield(task), self._model_wait_seconds)
        except asyncio.TimeoutError:
            task.add_done_callback(_consume)
            seconds = _js.number_to_string(self._model_wait_seconds)
            self._protocol_error(
                session_id, f"the agent did not report its models within {seconds} s", True
            )
            return result
        except Exception as cause:  # noqa: BLE001 - a driver that cannot say is reported, left out
            self._protocol_error(
                session_id, f"the agent could not report its models ({cause})", True
            )
            return result
        try:
            return {**result, "models": models.acp(models.state(state))}
        except Exception as cause:  # noqa: BLE001 - an invalid state is reported, never invented
            self._protocol_error(
                session_id, f"the agent could not report its models ({cause})", True
            )
            return result

    async def _session_set_model(self, params: Any) -> dict[str, Any]:
        session_id = _js.string(params, "sessionId")
        model_id = _js.string(params, "modelId")
        if session_id is None or model_id is None:
            raise RpcError(INVALID_PARAMS, "session/set_model requires a sessionId and a modelId")
        session = self._sessions.get(session_id)
        if session is None or session.exited:
            raise RpcError(INVALID_PARAMS, f"no live session: {session_id}")
        if not isinstance(session.driver, ReportsModels):
            raise RpcError(INVALID_PARAMS, "this agent cannot switch models")
        try:
            await session.driver.set_model(model_id)
        except Exception as cause:  # noqa: BLE001 - the agent's refusal is the client's answer
            raise RpcError(INVALID_PARAMS, str(cause)) from None
        return {}

    def _mcp_servers(self, params: Any) -> list[dict[str, Any]]:
        servers = mcp.read(params["mcpServers"]) if _js.has(params, "mcpServers") else mcp.read()
        capabilities = self._capabilities.get("mcpCapabilities") if self._capabilities else None
        if isinstance(capabilities, Mapping):
            mcp.assert_support(servers, capabilities)
        return servers

    def _open(
        self, session_id: str, cwd: str, resume: str | None, servers: list[dict[str, Any]]
    ) -> _Session:
        session = _Session(session_id, cwd)
        options: dict[str, Any] = {
            "cwd": cwd,
            "mcpServers": servers,
            "clientCapabilities": {"plan": self._client_accepts_plan},
        }
        if resume is not None:
            options["resumeSessionId"] = resume

        def on_update(update: dict[str, Any]) -> None:
            sent = self._plan_gate(session_id, update)
            if sent is not None:
                self._peer.notify("session/update", {"sessionId": session_id, "update": sent})

        def on_request_permission(request: dict[str, Any]) -> asyncio.Task[PermissionOutcome]:
            return asyncio.get_running_loop().create_task(self._ask_permission(session_id, request))

        def on_turn_end(outcome: TurnOutcome) -> None:
            turn, session.turn = session.turn, None
            if turn is not None and not turn.settle.done():
                # Once the client has cancelled, the prompt is answered `cancelled`, even if the
                # turn won the race.
                turn.settle.set_result(
                    TurnOutcome("cancelled", False, outcome.raw) if turn.cancelled else outcome
                )

        def on_protocol_error(problem: str, recoverable: bool | None) -> None:
            self._protocol_error(session_id, problem, recoverable)

        def on_stderr(line: str) -> None:
            if self._on_stderr is not None:
                self._on_stderr(session_id, line)

        def on_exit(code: int | None, _signal: str | None) -> None:
            session.exited = True
            # A turn still in flight when the process dies must be settled, or session/prompt
            # never returns.
            turn, session.turn = session.turn, None
            if turn is not None and not turn.settle.done():
                code_text = "null" if code is None else str(code)
                turn.settle.set_result(
                    TurnOutcome(None, True, f"agent exited with code {code_text}")
                )

        driver = self._driver_factory(
            options,
            DriverEvents(
                on_update=on_update,
                on_request_permission=on_request_permission,
                on_turn_end=on_turn_end,
                on_protocol_error=on_protocol_error,
                on_stderr=on_stderr,
                on_exit=on_exit,
            ),
        )
        session.driver = driver
        self._sessions[session_id] = session
        driver.start()
        return session

    async def _ask_permission(self, session_id: str, request: dict[str, Any]) -> PermissionOutcome:
        result = await self._peer.request(
            "session/request_permission", {"sessionId": session_id, **request}
        )
        outcome = _js.get(result, "outcome")
        # Built fresh, so nothing else on the client's object travels inward.
        reason = _js.string(_js.get(result, "_meta"), meta.PERMISSION_REASON)
        if _js.get(outcome, "outcome") == "cancelled":
            return PermissionOutcome.cancelled(reason)
        option_id = _js.string(outcome, "optionId")
        if _js.get(outcome, "outcome") == "selected" and option_id is not None:
            return PermissionOutcome.selected(option_id, reason)
        return PermissionOutcome.cancelled()

    # session/prompt, session/cancel

    async def _session_prompt(self, params: Any) -> dict[str, str]:
        session_id = _js.string(params, "sessionId")
        if session_id is None:
            raise RpcError(INVALID_PARAMS, "session/prompt requires a sessionId")
        session = self._sessions.get(session_id)
        if session is None:
            raise RpcError(INVALID_PARAMS, f"no such session: {session_id}")
        if session.exited:
            raise RpcError(INTERNAL_ERROR, f"session {session_id} has exited")
        if session.turn is not None:
            # One turn at a time per session: two would mix their updates on one stream.
            raise RpcError(INVALID_PARAMS, f"session {session_id} already has a turn in flight")
        content = self._prompt_content(_js.get(params, "prompt"))
        settle: asyncio.Future[TurnOutcome] = asyncio.get_running_loop().create_future()
        session.turn = _Turn(settle)
        try:
            if session.driver is not None:
                session.driver.prompt(content)
        except PromptRefused as refused:
            session.turn = None
            # A block the driver would not send is the client's request to fix, not a failed turn.
            raise RpcError(INVALID_PARAMS, str(refused)) from None
        except Exception as cause:  # noqa: BLE001 - a driver that could not take the turn fails it
            session.turn = None
            if not settle.done():
                settle.set_result(TurnOutcome(None, True, str(cause)))
        outcome = await settle
        if outcome.stop_reason is None:
            # The reason, when the provider gave one, is structured in `data`, rebuilt from its
            # documented fields, never the driver's values as given.
            failure = outcome.failure.wire() if outcome.failure is not None else None
            message = "turn did not complete" + ("" if outcome.raw is None else f": {outcome.raw}")
            if failure is None:
                raise RpcError(INTERNAL_ERROR, message)
            raise RpcError(INTERNAL_ERROR, message, {meta.TURN_FAILURE: failure})
        return {"stopReason": outcome.stop_reason}

    def _accepts(self) -> list[str]:
        declared = self._capabilities.get("promptBlocks") if self._capabilities else None
        return list(declared) if isinstance(declared, list) else ["text"]

    def _prompt_content(self, prompt: Any) -> str | list[dict[str, Any]]:
        """session/prompt's blocks, checked against the driver's declaration. Text blocks alone are
        joined into the text every driver takes; a block the driver does not take refuses the WHOLE
        prompt, naming it."""
        if not isinstance(prompt, list) or not prompt:
            raise RpcError(INVALID_PARAMS, "session/prompt requires a prompt of content blocks")
        try:
            checked = blocks(prompt, self._accepts())
        except Exception as cause:  # noqa: BLE001 - every refusal is the client's to fix
            raise RpcError(INVALID_PARAMS, str(cause)) from None
        if any(block_kind(block) != "text" for block in checked):
            return checked
        return "\n".join(_js.string(block, "text") or "" for block in checked)

    def _session_cancel(self, params: Any) -> None:
        session_id = _js.string(params, "sessionId")
        session = self._sessions.get(session_id) if session_id is not None else None
        if session is None:
            return
        # Nothing in flight, nothing to stop: cancel ends a TURN.
        turn = session.turn
        if turn is None or session.exited:
            return
        turn.cancelled = True
        driver = session.driver
        if not isinstance(driver, CancelsTurns):
            self._stop_for_cancel(session, turn)
            return

        async def interrupt(cancels: CancelsTurns) -> None:
            try:
                await cancels.cancel()
            except Exception as cause:  # noqa: BLE001 - a refused interrupt must still stop the turn
                self._protocol_error(
                    session.id, f"turn cancel failed, stopping the agent: {cause}", None
                )
                if session.turn is turn:
                    self._stop_for_cancel(session, turn)

        task = asyncio.get_running_loop().create_task(interrupt(driver))
        session.tasks.add(task)
        task.add_done_callback(session.tasks.discard)

    def _stop_for_cancel(self, session: _Session, turn: _Turn) -> None:
        """Stop a turn by stopping its agent: the only cancel a driver without CancelsTurns has."""
        session.turn = None
        # `cancelled` is a real stop reason, so a cancelled turn RESOLVES rather than erroring.
        if not turn.settle.done():
            turn.settle.set_result(TurnOutcome("cancelled", False, "cancelled"))
        if session.driver is not None:
            session.driver.kill()
        session.exited = True

    def _protocol_error(self, session_id: str, problem: str, recoverable: bool | None) -> None:
        if self._on_protocol_error is not None:
            self._on_protocol_error(session_id, problem, recoverable)

    # The plan gate (G-362, G-376, G-377)

    def _plan_gate(self, session_id: str, update: Any) -> dict[str, Any] | None:
        """Every update a driver sends, held to the protocol at the one place every driver's updates
        leave.

        - ``plan_update`` and ``plan_removed`` MUST NOT reach a client that did not advertise
          ``clientCapabilities.plan``: an items update becomes the equivalent full-replacement
          ``plan``, and anything else is not sent.
        - Caps: ENTRIES_MAX entries (counted on the list before any entry is read),
          ENTRY_CONTENT_MAX code points per entry content, META_MAX_BYTES of JSON per ``_meta``,
          MARKDOWN_MAX / PATH_MAX / ID_MAX code points.
        - A planId or markdown path holding a control, format or invisible character, and markdown
          content holding a control or bidi character, is refused.
        - Only plain ``dict`` and ``list`` values are read, so no subclass's overridden accessor
          decides what is checked. What is sent is built here from the checked fields; a ``_meta``
          is sent as its serialization read back; every other update is sent as its serialization
          read back, and only if that is an object of the kind it declares.
        - A plan entry with no valid priority is given ``medium``, and that is reported.

        A read or serialization that raises refuses the update; nothing is raised into the
        driver's event path.
        """
        try:
            return self._check_plan(session_id, update)
        except _Refused as refused:
            self._report_plan(session_id, str(refused))
        except Exception:  # noqa: BLE001 - nothing is raised into the driver's event path
            self._report_plan(session_id, _MALFORMED_READ)
        return None

    def _report_plan(self, session_id: str, problem: str) -> None:
        try:
            self._protocol_error(session_id, problem, True)
        except Exception:  # noqa: BLE001, S110 - a reporter that raises has nobody left to tell
            pass

    def _check_plan(self, session_id: str, update: Any) -> dict[str, Any] | None:
        fields = _fields(update)
        kind = fields.get("sessionUpdate") if fields is not None else None
        if fields is None or not isinstance(kind, str):
            raise _Refused("update without a string sessionUpdate of its own was not sent")
        if kind == "plan":
            entries = fields.get("entries")
            if type(entries) is not list:
                raise _Refused("plan update without an entries list was not sent")
            checked = _checked_plan_entries(entries)
            update_meta = _plan_meta(fields.get("_meta"))
            sent_entries = self._plan_entries(session_id, checked)
            return _with_meta({"sessionUpdate": "plan", "entries": sent_entries}, update_meta)
        if kind == "plan_update":
            return self._check_plan_update(session_id, fields)
        if kind == "plan_removed":
            plan_id = fields.get("planId")
            if not isinstance(plan_id, str) or plan_id == "":
                raise _Refused("plan_removed without a planId was not sent")
            if not self._client_accepts_plan:
                raise _Refused(
                    "plan_removed was not sent: the client did not advertise plan updates"
                )
            _plan_id_problem(plan_id)
            removed_meta = _plan_meta(fields.get("_meta"))
            return _with_meta({"sessionUpdate": "plan_removed", "planId": plan_id}, removed_meta)
        # Sent as it serializes, read back: the snapshot is what is sent, and one that cannot be
        # serialized is refused here, not at the write.
        try:
            snapshot = json_codec.decode(json_codec.encode(update))
        except Exception:  # noqa: BLE001 - an unserializable update is refused, not raised
            raise _Refused(_MALFORMED_SNAPSHOT) from None
        if not isinstance(snapshot, dict) or snapshot.get("sessionUpdate") != kind:
            raise _Refused(_MALFORMED_SNAPSHOT)
        return snapshot

    def _check_plan_update(self, session_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        body = _fields(fields.get("plan"))
        if body is None:
            raise _Refused("plan_update that is not an ACP plan update was not sent")
        plan_type = body.get("type")
        plan_id = body.get("planId")
        entries = body.get("entries")
        content = body.get("content")
        path = body.get("path")
        items = plan_type == "items" and type(entries) is list
        markdown = (
            plan_type == "markdown"
            and isinstance(content, str)
            and (path is None or isinstance(path, str))
        )
        if not isinstance(plan_id, str) or plan_id == "" or not (items or markdown):
            raise _Refused("plan_update that is not an ACP plan update was not sent")
        if not self._client_accepts_plan and not items:
            raise _Refused("plan_update was not sent: the client did not advertise plan updates")
        _plan_id_problem(plan_id)
        if markdown:
            assert isinstance(content, str)
            path_text = path if isinstance(path, str) else None
            if len(content) > plan.MARKDOWN_MAX or (
                path_text is not None and len(path_text) > plan.PATH_MAX
            ):
                raise _Refused(_OVERSIZE_MARKDOWN)
            if in_markdown(content) or (path_text is not None and in_plan_text(path_text)):
                raise _Refused(_HIDDEN_MARKDOWN)
        checked = _checked_plan_entries(entries) if isinstance(entries, list) and items else None
        plan_meta = _plan_meta(body.get("_meta"))
        update_meta = _plan_meta(fields.get("_meta"))
        sent_entries = self._plan_entries(session_id, checked) if checked is not None else None
        if not self._client_accepts_plan:
            return _with_meta({"sessionUpdate": "plan", "entries": sent_entries}, plan_meta)
        if items:
            sent: dict[str, Any] = {"type": "items", "planId": plan_id, "entries": sent_entries}
        else:
            sent = {"type": "markdown", "planId": plan_id, "content": content}
            if isinstance(path, str):
                sent["path"] = path
        return _with_meta(
            {"sessionUpdate": "plan_update", "plan": _with_meta(sent, plan_meta)}, update_meta
        )

    def _plan_entries(
        self, session_id: str, entries: list[tuple[str, str, Any, dict[str, Any] | None]]
    ) -> list[dict[str, Any]]:
        fixed = 0
        out: list[dict[str, Any]] = []
        for content, status, priority, entry_meta in entries:
            valid = priority in _PRIORITIES
            if not valid:
                fixed += 1
            entry = {
                "content": content,
                "priority": priority if valid else plan.PRIORITY,
                "status": status,
            }
            out.append(_with_meta(entry, entry_meta))
        if fixed > 0:
            noun = "entry" if fixed == 1 else "entries"
            self._report_plan(
                session_id,
                f"{fixed} plan {noun} had no valid priority and were sent as medium",
            )
        return out


def _consume(task: asyncio.Future[Any]) -> None:
    if not task.cancelled():
        task.exception()


def _fields(value: Any) -> dict[str, Any] | None:
    """A value's fields when it is a plain dict; None for anything else, a dict subclass included."""
    return value if type(value) is dict else None


def _checked_plan_entries(
    entries: list[Any],
) -> list[tuple[str, str, Any, dict[str, Any] | None]]:
    """Each entry as ACP can carry it and within the caps. Counted before any entry is read."""
    if len(entries) > plan.ENTRIES_MAX:
        raise _Refused(_OVERSIZE_ENTRIES)
    out: list[tuple[str, str, Any, dict[str, Any] | None]] = []
    for entry in entries:
        fields = _fields(entry)
        if fields is None:
            raise _Refused(_MALFORMED_ENTRIES)
        content = fields.get("content")
        status = fields.get("status")
        priority = fields.get("priority")
        if not isinstance(content, str) or status not in _PLAN_ENTRY_STATUSES:
            raise _Refused(_MALFORMED_ENTRIES)
        try:
            entry_meta = _plan_meta(fields.get("_meta"))
        except _Refused as refused:
            problem = _OVERSIZE_META if str(refused) == _OVERSIZE_META else _MALFORMED_ENTRIES
            raise _Refused(problem) from None
        if len(content) > plan.ENTRY_CONTENT_MAX:
            raise _Refused(_OVERSIZE_CONTENT)
        kept = priority if isinstance(priority, str) else None
        out.append((content, str(status), kept, entry_meta))
    return out


def _plan_meta(value: Any) -> dict[str, Any] | None:
    """``_meta`` as ACP allows it: None for none (absent and null both mean none), or the checked
    serialization read back."""
    if value is None:
        return None
    if type(value) is not dict:
        raise _Refused(_MALFORMED_META)
    try:
        text = json_codec.encode(value)
        wire = json_codec.decode(text)
    except Exception:  # noqa: BLE001 - an unserializable _meta is refused, not raised
        raise _Refused(_MALFORMED_META) from None
    if not isinstance(wire, dict):
        raise _Refused(_MALFORMED_META)
    if utf8_length(text) > plan.META_MAX_BYTES:
        raise _Refused(_OVERSIZE_META)
    return wire


def _plan_id_problem(plan_id: str) -> None:
    if len(plan_id) > plan.ID_MAX:
        raise _Refused(_OVERSIZE_PLAN_ID)
    if in_plan_text(plan_id):
        raise _Refused(_HIDDEN_PLAN_ID)


def _with_meta(body: dict[str, Any], value: dict[str, Any] | None) -> dict[str, Any]:
    return body if value is None else {**body, "_meta": value}


def _require_absolute_cwd(params: Any) -> str:
    """ACP requires an absolute cwd, and says so with a MUST. Enforced, never resolved against our
    own cwd."""
    cwd = _js.string(params, "cwd")
    if cwd is None:
        raise RpcError(INVALID_PARAMS, "cwd is required and MUST be an absolute path")
    if not cwd.startswith("/") and re.match(r"[A-Za-z]:[\\/]", cwd) is None:
        raise RpcError(INVALID_PARAMS, f"cwd MUST be an absolute path: {cwd}")
    return cwd
