"""Run the Claude CLI and turn its ``stream-json`` output into ACP updates.

Ported from prism-acp-php 0.2.0 ``ClaudeDriver`` (itself from prism-acp-ts src/claude/driver.ts). :func:`env.build`
makes the environment, :class:`NdjsonFramer` splits the output, :class:`ClaudeToAcp` translates it, and the CLI runs
inside a Job Object that owns its whole process tree (:func:`prism_acp.process.launch`). What is left here is process
handling, kept small. asyncio throughout: :meth:`ClaudeDriver.start` is synchronous and must run on the loop.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import sys
import time
from typing import Any

from .. import _js, json_codec, mcp, meta, models, prompt
from .. import env as child_env
from ..agent.events import DriverEvents, PermissionOutcome, TurnOutcome
from ..credentials import ApiKeyHome, SecretRedactor
from ..ndjson import Frame, NdjsonFramer, encode_line
from ..private_directory import DirectoryCleanupError, DirectoryProtectionError
from ..private_directory import create as create_private_directory
from ..private_directory import remove as remove_private_directory
from ..process import launch
from ..process.errors import ContainmentUnavailable, ProcessTreeError
from ..process.provider import ProcessTree, ProviderProcess, StopVerdict
from ..session_id import is_valid_cli_session_id
from . import approvals, launch_settings, tool_rules
from .approval_server import ApprovalServer
from .options import ClaudeDriverOptions
from .to_acp import ClaudeToAcp
from .turn_failures import ClaudeTurnFailures

#: The driver's behaviour claim, published by ``initialize`` for clients.
CAPABILITIES: dict[str, Any] = {
    "permissionRequests": False,
    "transcriptReplay": False,
    "mcpCapabilities": {"http": True, "sse": True},
    # A binary file has no documented stream-json block, so it is refused rather than sent in an undocumented one.
    "promptBlocks": ["text", "image", "resource-text"],
    "cancel": True,
}

#: The CLI's own permission modes.
PERMISSION_MODES = ("acceptEdits", "auto", "bypassPermissions", "manual", "dontAsk", "plan")

#: ACP stop reasons the CLI reports under the same names: a map, never a pass-through into a closed enum.
STOP_REASONS = {
    "end_turn": "end_turn",
    "max_tokens": "max_tokens",
    "max_turn_requests": "max_turn_requests",
    "refusal": "refusal",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}

#: Result terminal reasons that mean the agent loop was ABORTED (documented; ``aborted_streaming`` measured).
ABORTED_TERMINAL_REASONS = ("aborted_streaming", "aborted_tools")

#: Prompts held while the permission hook's CLI version is checked.
MAX_HELD_PROMPTS = 32
MAX_HELD_PROMPT_BYTES = 1_000_000

CONTROL_SECONDS = 30.0
CLEANUP_SECONDS = 3.0

_HOOK_FILE = "approve.py"
_SETTINGS_FILE = "settings.json"
_LINE_BREAK = re.compile(r"\r?\n")


def args(
    options: ClaudeDriverOptions,
    mcp_config_path: str | None = None,
    settings_path: str | None = None,
) -> list[str]:
    """The CLI arguments. ``--print`` with stream-json in and out is the structured stream, ``--verbose`` is required
    for stream-json output, and ``--include-partial-messages`` produces the deltas."""
    out = [
        "--print",
        "--output-format",
        "stream-json",
        "--input-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    if options.resume_session_id is not None:
        out += ["--resume", options.resume_session_id]
    if options.permission_mode is not None:
        # A value shaped like a flag would reach the CLI as one.
        if options.permission_mode not in PERMISSION_MODES or not isinstance(
            options.permission_mode, str
        ):
            raise ValueError(
                "unknown permission mode " + json_codec.encode(str(options.permission_mode))
            )
        out += ["--permission-mode", options.permission_mode]
    if options.model is not None:
        out += ["--model", meta.assert_model(options.model)]
    allowed = tool_rules.rules(options.allowed_tools, "allowedTools")
    disallowed = tool_rules.rules(options.disallowed_tools, "disallowedTools")
    # G-305: both flags are variadic; caller-supplied rule boundaries are kept, never joined with delimiters.
    if allowed:
        out += ["--allowed-tools", *allowed]
    if disallowed:
        out += ["--disallowed-tools", *disallowed]
    if len(options.mcp_servers) > 0 and mcp_config_path is None:
        raise ValueError(
            "ClaudeDriver args require an MCP config file path when mcp_servers is non-empty"
        )
    if mcp_config_path is not None:
        out += ["--mcp-config", mcp_config_path]
    # Exactly one --settings. A settings file must already carry the forced keys (launch_settings.merge).
    out += ["--settings", launch_settings.inline() if settings_path is None else settings_path]
    return out


def _claude_content(block: dict[str, Any]) -> dict[str, Any]:
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": _js.string(block, "text")}
    if kind == "image":
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": _js.string(block, "mimeType"),
                "data": _js.string(block, "data"),
            },
        }
    resource = block.get("resource")
    # prompt.blocks admitted only a text resource here.
    return {
        "type": "text",
        "text": prompt.file_as_text(resource if isinstance(resource, dict) else {}),
    }


def prompt_line(content: str | list[Any]) -> str:
    """One user turn for ``--input-format stream-json``: the CLI's own message envelope."""
    checked = prompt.blocks(content, CAPABILITIES["promptBlocks"])
    return encode_line(
        {
            "type": "user",
            "message": {"role": "user", "content": [_claude_content(block) for block in checked]},
        }
    )


def turn_outcome_of(frame: Any) -> TurnOutcome | None:
    """A turn's outcome from a ``result`` frame, or None when it is not one. ``stop_reason`` is None when the CLI
    reported an error or a reason ACP has no literal for: none of ACP's reasons describes a crash."""
    if _js.get(frame, "type") != "result":
        return None
    raw = _js.string(frame, "stop_reason")
    is_error = _js.get(frame, "is_error") is True or _js.get(frame, "subtype") == "error"
    mapped = None if raw is None else STOP_REASONS.get(raw)
    # A built-in command runs no model turn: a successful result with no stop reason finished, cleanly.
    if not is_error and raw is None and _js.get(frame, "subtype") == "success":
        return TurnOutcome("end_turn", False, None)
    return TurnOutcome(None if is_error or mapped is None else mapped, is_error, raw)


def cli_session_id_of(frame: Any) -> str | None:
    if _js.get(frame, "type") != "system" or _js.get(frame, "subtype") != "init":
        return None
    return _js.string(frame, "session_id")


def _interrupted_outcome_of(frame: Any) -> TurnOutcome | None:
    """A cancelled turn, when THIS driver interrupted it: the CLI reports it as an error result."""
    reason = _js.string(frame, "terminal_reason")
    if (
        _js.get(frame, "type") != "result"
        or reason is None
        or reason not in ABORTED_TERMINAL_REASONS
    ):
        return None
    return TurnOutcome("cancelled", False, reason)


def _write_new(path: str, content: str) -> None:
    """Create a file that must not exist yet, readable by this user only."""
    try:
        descriptor = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600
        )
    except OSError:
        raise RuntimeError("could not create a private file") from None
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(content.encode("utf-8", "surrogatepass"))


def _write_new_bytes(path: str, content: bytes) -> None:
    try:
        descriptor = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600
        )
    except OSError:
        raise RuntimeError("could not create a private file") from None
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(content)


class ClaudeDriver:
    """An AgentDriver that also cancels turns, reports models and owns its process tree."""

    CAPABILITIES = CAPABILITIES
    PERMISSION_MODES = PERMISSION_MODES

    def __init__(self, options: ClaudeDriverOptions, events: DriverEvents | None = None) -> None:
        self._options = options
        self._events = events if events is not None else DriverEvents()
        # Refused at construction, before any CLI process or file, as the reference does.
        tool_rules.rules(options.allowed_tools, "allowedTools")
        tool_rules.rules(options.disallowed_tools, "disallowedTools")
        launch_settings.assert_host_args(options.binary_args)
        self._disabled_mcp_servers = mcp.read_disabled(
            list(options.disabled_mcp_servers), list(options.mcp_servers)
        )
        # The model and permission mode too: a flag-shaped value is refused here, not inside start's generic error.
        args(options, "mcp.json" if len(options.mcp_servers) > 0 else None)
        if options.permission_prompts is not None:
            approvals.matcher(list(options.permission_prompts))
            approvals.wait_seconds(options.permission_timeout_seconds)
        self._framer = NdjsonFramer()
        self._mapper = ClaudeToAcp()
        self._failures = ClaudeTurnFailures()
        self._stderr_text = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._provider: ProviderProcess | None = None
        self._started = False
        self._stderr = ""
        self._stderr_redactor: SecretRedactor | None = None
        self._pending_outcome: TurnOutcome | None = None
        self._turns_in_flight = 0
        self._interrupt_pending = False
        self._control_sequence = 0
        self._control_waiters: dict[str, asyncio.Future[Any]] = {}
        self._control_timers: dict[str, asyncio.TimerHandle] = {}
        self._models: asyncio.Future[list[dict[str, Any]]] | None = None
        self._current_model_id: str | None = None
        self._mcp_config_directory: str | None = None
        self._mcp_config_path: str | None = None
        self._approval_directory: str | None = None
        self._approval_files: list[str] = []
        self._approvals: ApprovalServer | None = None
        self._approval_version: str | None = None
        self._approval_init_version: str | None = None
        self._approval_failure: str | None = None
        self._approval_stopped = False
        self._cleanup: asyncio.Future[None] | None = None
        self._held_prompts: list[bytes] = []
        self._held_prompt_bytes = 0
        self._held_end_input = False
        self._withheld: list[str] = []
        self._cli_session_id: str | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    # --- the read side ------------------------------------------------------------------------------------------

    @property
    def unmapped(self) -> list[Any]:
        """Frames the mapper could not place."""
        return self._mapper.unmapped

    @property
    def running(self) -> bool:
        return self._provider is not None and not self._provider.closed

    def cli_session_id(self) -> str | None:
        return self._cli_session_id

    def withheld_credentials(self) -> list[str]:
        return list(self._withheld)

    @property
    def stderr(self) -> str:
        """Everything the CLI has written to stderr so far, with an API key redacted."""
        return self._stderr

    def process_tree(self) -> ProcessTree | None:
        return None if self._provider is None else self._provider.tree

    # --- start ------------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            raise RuntimeError("driver already started")
        self._started = True
        loop = asyncio.get_running_loop()
        self._loop = loop
        # Before anything is resolved, created or run: a platform with no containment is refused, not run uncontained.
        if sys.platform != "win32":
            raise ContainmentUnavailable(
                "cannot contain the provider: this release supports Windows Job Objects only"
            )
        resume = self._options.resume_session_id
        if resume is not None and not is_valid_cli_session_id(resume):
            self._problem("invalid resumeSessionId: rejected CLI session id shape", None)
            if self._events.on_exit is not None:
                self._events.on_exit(1, None)
            return
        tools = (
            None
            if self._options.permission_prompts is None
            else list(self._options.permission_prompts)
        )
        python_runtime: str | None = None
        if tools is not None:
            approvals.wait_seconds(self._options.permission_timeout_seconds)
            python_runtime = approvals.python_runtime(self._options.python_binary)
        # The CLI finds the user's own login through these, so they are allowed explicitly rather than inherited.
        parent_env: Any = (
            os.environ if self._options.parent_env is None else self._options.parent_env
        )
        keyed = ApiKeyHome.check("claude", self._options.credentials, parent_env)
        self._stderr_redactor = None if keyed is None else SecretRedactor(keyed.key())
        built = child_env.build(
            parent_env,
            ["CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME", *self._options.allow_env],
            {} if keyed is None else keyed.environment("claude"),
        )
        environment = dict(built.env)
        self._withheld = list(built.withheld)
        settings_path: str | None = None
        try:
            if len(self._options.mcp_servers) > 0:
                self._mcp_config_directory = create_private_directory("prism-acp-mcp-")
                self._mcp_config_path = os.path.join(self._mcp_config_directory, "mcp.json")
                _write_new(
                    self._mcp_config_path,
                    json_codec.encode(mcp.claude_config(list(self._options.mcp_servers))),
                )
            if tools is not None or self._disabled_mcp_servers:
                directory = create_private_directory("prism-acp-approve-")
                self._approval_directory = directory
                hook_path = os.path.join(directory, _HOOK_FILE)
                settings_path = os.path.join(directory, _SETTINGS_FILE)
                settings: dict[str, Any] = {}
                if tools is not None:
                    assert python_runtime is not None
                    _write_new_bytes(hook_path, approvals.hook_source())
                    self._approval_files.append(hook_path)
                    settings = approvals.settings(
                        python_runtime, hook_path, tools, self._options.permission_timeout_seconds
                    )
                if self._disabled_mcp_servers:
                    settings["deniedMcpServers"] = [
                        {"serverName": name} for name in self._disabled_mcp_servers
                    ]
                _write_new(settings_path, json_codec.encode(launch_settings.merge(settings)))
                self._approval_files.append(settings_path)
            if tools is not None:
                self._approvals = ApprovalServer(
                    self._ask, self._options.permission_timeout_seconds
                )
                channel = self._approvals.listen()
                # The token travels in the environment, never in argv.
                environment["PRISM_ACP_APPROVAL_SOCKET"] = channel["socket"]
                environment["PRISM_ACP_APPROVAL_TOKEN"] = channel["token"]
            # Configuration setup can take time. Recheck the key's home at the actual provider handoff.
            if keyed is not None:
                environment.update(keyed.environment("claude"))
            self._provider = launch(
                self._options.binary,
                [
                    *self._options.binary_args,
                    *args(self._options, self._mcp_config_path, settings_path),
                ],
                self._options.cwd,
                environment,
                on_stdout=lambda chunk: self._emit(self._framer.push(chunk)),
                on_stderr=self._on_stderr,
                on_exited=lambda code: None,
                on_closed=self._on_closed,
            )
        except BaseException as cause:
            self._cleanup_now()
            # Its message names no path, and says why the CLI could not be run.
            if isinstance(
                cause, (ProcessTreeError, DirectoryProtectionError, DirectoryCleanupError)
            ):
                raise
            # A filesystem or spawn error can contain a sensitive path: keep the report structural.
            raise RuntimeError("failed to prepare Claude MCP configuration or spawn CLI") from None
        self._current_model_id = self._options.model
        self._models = loop.create_future()
        # Retrieved here so a list nobody asked for never logs "exception was never retrieved".
        self._models.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        self._spawn(self._initialize())

    async def _initialize(self) -> None:
        assert self._models is not None
        models_future = self._models
        try:
            response = await self._control({"subtype": "initialize"})
        except Exception as error:  # noqa: BLE001  (fail closed)
            if self._options.permission_prompts is not None:
                self._refuse_approvals(
                    "Claude permission prompts refused: initialize failed or timed out"
                )
            if not models_future.done():
                models_future.set_exception(error)
            return
        try:
            if _js.get(response, "subtype") != "success":
                raise models.ModelListError("the Claude CLI refused the initialize request")
            available = models.claude_models_of(_js.get(response, "response"))
            if self._options.permission_prompts is not None:
                version = approvals.cli_version(
                    _js.get(_js.get(response, "response"), "claude_code_version")
                )
                if version is None or (
                    self._approval_init_version is not None
                    and self._approval_init_version != version
                ):
                    raise models.ModelListError(
                        "Claude permission prompts require a stable initialize version of 2.1.295 or later, "
                        "consistent with system/init"
                    )
                self._approval_version = version
                if self._approval_failure is None and not self._approval_stopped:
                    held, self._held_prompts = self._held_prompts, []
                    self._held_prompt_bytes = 0
                    for line in held:
                        self._write(line)
                    if self._held_end_input and self._provider is not None:
                        self._provider.close_input()
            if not models_future.done():
                models_future.set_result(available)
        except Exception as error:  # noqa: BLE001  (fail closed)
            if self._options.permission_prompts is not None:
                self._refuse_approvals(
                    "Claude permission prompts refused: initialize failed or reported an unsupported version"
                )
            if not models_future.done():
                models_future.set_exception(error)

    async def _ask(self, hook_input: dict[str, Any]) -> PermissionOutcome:
        """One hook call, put to the client. Cancelled unless approvals are validated, live and have a handler."""
        ask = self._events.on_request_permission
        if (
            ask is None
            or self._approval_version is None
            or self._approval_failure is not None
            or self._approval_stopped
        ):
            return PermissionOutcome.cancelled()
        try:
            outcome = await ask(approvals.permission_request_for(hook_input))
        except Exception:  # noqa: BLE001  (fail closed)
            return PermissionOutcome.cancelled()
        if (
            self._approval_failure is not None
            or self._approval_stopped
            or not isinstance(outcome, PermissionOutcome)
        ):
            return PermissionOutcome.cancelled()
        return outcome

    def _refuse_approvals(self, reason: str) -> None:
        """Stop before any more hook decisions or held prompts can be released."""
        if self._approval_failure is not None:
            return
        self._approval_failure = reason
        self._approval_stopped = True
        pending = self._turns_in_flight
        self._held_prompts = []
        self._held_prompt_bytes = 0
        self._turns_in_flight = 0
        self._pending_outcome = None
        if self._approvals is not None:
            self._approvals.close()
        if self._provider is not None:
            self._provider.kill()
        self._problem(reason, None)
        for _ in range(pending):
            if self._events.on_turn_end is not None:
                self._events.on_turn_end(TurnOutcome("refusal", True, reason))

    # --- the write side ---------------------------------------------------------------------------------------

    def prompt(self, content: str | list[Any]) -> None:
        """Send a user turn. A block it cannot send refuses the whole turn, naming it."""
        # Encoded first, so a refused prompt raises PromptRefused whether or not the CLI is running.
        line = prompt_line(content).encode("utf-8", "surrogatepass")
        if self._provider is None or self._provider.closed:
            raise RuntimeError("driver is not started, or its stdin has closed")
        if self._approval_failure is not None:
            raise RuntimeError(self._approval_failure)
        if self._options.permission_prompts is not None and self._approval_version is None:
            if (
                self._approval_stopped
                or len(self._held_prompts) >= MAX_HELD_PROMPTS
                or self._held_prompt_bytes + len(line) > MAX_HELD_PROMPT_BYTES
            ):
                self._refuse_approvals(
                    "Claude permission-hook initialization stopped or exceeded its pending prompt bound"
                )
                raise RuntimeError("Claude permission-hook initialization is not ready")
            self._held_prompts.append(line)
            self._held_prompt_bytes += len(line)
        else:
            self._write(line)
        self._turns_in_flight += 1

    def _write(self, data: bytes) -> None:
        if self._provider is not None:
            self._provider.write(data)

    async def cancel(self) -> None:
        """Interrupt the turn in flight and keep the CLI and its session: the control ``interrupt`` request. The turn
        ends through ``on_turn_end``. No turn running: nothing is sent."""
        if self._turns_in_flight == 0 or self._provider is None or self._provider.closed:
            return
        self._interrupt_pending = True
        self._control_sequence += 1
        try:
            self._provider.write(
                encode_line(
                    {
                        "type": "control_request",
                        "request_id": f"prism-acp-interrupt-{self._control_sequence}",
                        "request": {"subtype": "interrupt"},
                    }
                ).encode("utf-8")
            )
        except Exception:  # noqa: BLE001  (fail closed)
            raise RuntimeError("failed to write the Claude interrupt request") from None

    async def model_state(self) -> dict[str, Any]:
        if self._models is None:
            raise RuntimeError("driver is not started")
        available = await asyncio.shield(self._models)
        state = models.state(
            {"availableModels": available, "currentModelId": self._current_model_id}
        )
        if state["currentModelId"] is None:
            for model in state["availableModels"]:
                if "isDefault" in model:
                    return {
                        "availableModels": state["availableModels"],
                        "currentModelId": model["modelId"],
                    }
        return state

    async def set_model(self, model_id: str) -> None:
        """Switch the live session's model; the next turn uses it. The control ``set_model`` request."""
        model = meta.assert_model(model_id)
        response = await self._control({"subtype": "set_model", "model": model})
        if _js.get(response, "subtype") != "success":
            raise RuntimeError(
                "the Claude CLI refused to switch model to " + json_codec.encode(model)
            )
        self._current_model_id = model

    def end_input(self) -> None:
        """Close stdin, which tells the CLI no more turns are coming."""
        if (
            self._options.permission_prompts is not None
            and self._approval_version is None
            and not self._approval_stopped
        ):
            self._held_end_input = True
            return
        if self._provider is not None:
            self._provider.close_input()

    def kill(self) -> None:
        """End the CLI and every process it started, now."""
        self._approval_stopped = True
        self._held_prompts = []
        self._held_prompt_bytes = 0
        if self._provider is not None:
            self._provider.kill()

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        self._approval_stopped = True
        self._held_prompts = []
        self._held_prompt_bytes = 0
        if self._provider is None:
            verdict = StopVerdict(True, True, 0, True)
        else:
            verdict = await self._provider.stop(grace_ms)
        if verdict.verified and verdict.empty:
            await self._finish_cleanup()
        return verdict

    # --- control requests -------------------------------------------------------------------------------------

    async def _control(
        self, request: dict[str, Any], timeout_seconds: float = CONTROL_SECONDS
    ) -> Any:
        """Send one control request; settles with the CLI's control_response ``response`` object."""
        loop = asyncio.get_running_loop()
        if self._provider is None or self._provider.closed:
            raise RuntimeError("driver is not started, or its stdin has closed")
        self._control_sequence += 1
        request_id = f"prism-acp-control-{self._control_sequence}"
        answer: asyncio.Future[Any] = loop.create_future()
        self._control_waiters[request_id] = answer
        subtype = request.get("subtype")
        label = subtype if isinstance(subtype, str) else "undefined"

        def expire() -> None:
            self._settle_control(
                request_id,
                None,
                models.ModelListError(
                    f"the Claude CLI did not answer {label} within "
                    + _js.number_to_string(timeout_seconds * 1000)
                    + " ms"
                ),
            )

        self._control_timers[request_id] = loop.call_later(timeout_seconds, expire)
        try:
            self._provider.write(
                encode_line(
                    {"type": "control_request", "request_id": request_id, "request": request}
                ).encode("utf-8", "surrogatepass")
            )
        except Exception as cause:  # noqa: BLE001  (fail closed)
            self._settle_control(request_id, None, cause)
        return await answer

    def _settle_control(
        self, request_id: str, response: Any, error: BaseException | None = None
    ) -> None:
        waiter = self._control_waiters.pop(request_id, None)
        timer = self._control_timers.pop(request_id, None)
        if timer is not None:
            timer.cancel()
        if waiter is None or waiter.done():
            return
        if error is None:
            waiter.set_result(response)
        else:
            waiter.set_exception(error)

    # --- output -----------------------------------------------------------------------------------------------

    def _on_closed(self) -> None:
        if self._options.permission_prompts is not None and self._approval_version is None:
            self._refuse_approvals("Claude exited before permission-hook initialization completed")
        self._approval_stopped = True
        for request_id in list(self._control_waiters):
            self._settle_control(
                request_id, None, models.ModelListError("the Claude CLI exited before answering")
            )
        self._finish_cleanup()
        # Flush first: the LAST frame of a turn is the `result` that carries the outcome, newline or not.
        self._emit(self._framer.end())
        tail = self._stderr_text.decode(b"", final=True)
        if self._stderr_redactor is not None:
            self._accept_stderr(self._stderr_redactor.push(tail))
            self._accept_stderr(self._stderr_redactor.end())
        else:
            self._accept_stderr(tail)
        if self._events.on_exit is not None:
            self._events.on_exit(None if self._provider is None else self._provider.exit_code, None)

    def _emit(self, frames: list[Frame]) -> None:
        accepted: list[Frame] = []
        # Raw frames are inspected for turn boundaries and the CLI's session id BEFORE mapping: neither survives it.
        for frame in frames:
            if not frame.ok:
                accepted.append(frame)
                continue
            value = frame.value
            is_init = _js.get(value, "type") == "system" and _js.get(value, "subtype") == "init"
            if self._options.permission_prompts is not None and is_init:
                version = approvals.cli_version(_js.get(value, "claude_code_version"))
                if version is None or (
                    self._approval_version is not None and version != self._approval_version
                ):
                    self._refuse_approvals(
                        "Claude system/init omitted or changed the validated permission-hook version"
                    )
                    continue
                self._approval_init_version = version
            if self._approval_failure is not None:
                continue
            cli_session_id = cli_session_id_of(value)
            if (
                is_init
                and _js.has(value, "session_id")
                and not is_valid_cli_session_id(cli_session_id)
            ):
                self._problem("invalid session_id: rejected Claude CLI session id shape", None)
                continue
            if cli_session_id is not None:
                self._cli_session_id = cli_session_id
            # The CLI's answer to this driver's own control request: neither mapped nor unmapped.
            if _js.get(value, "type") == "control_response":
                response = _js.get(value, "response")
                request_id = _js.string(response, "request_id")
                if (
                    isinstance(response, dict)
                    and request_id is not None
                    and request_id in self._control_waiters
                ):
                    self._settle_control(request_id, response)
                continue
            accepted.append(frame)
            self._failures.observe(value)
            outcome = turn_outcome_of(value)
            if outcome is not None:
                self._turns_in_flight = max(0, self._turns_in_flight - 1)
                interrupted = _interrupted_outcome_of(value) if self._interrupt_pending else None
                self._interrupt_pending = False
                # Taken for every turn, so a reason never leaks into the next; attached only to a turn that failed.
                failure = self._failures.take()
                settled = interrupted if interrupted is not None else outcome
                self._pending_outcome = (
                    settled.with_failure(failure)
                    if settled.is_error and failure is not None
                    else settled
                )
        updates: list[dict[str, Any]] = []
        problems: list[str] = []
        for frame in accepted:
            if not frame.ok:
                problems.append(
                    frame.error.message
                    if frame.error is not None
                    else "NDJSON frame could not be read"
                )
                continue
            updates.extend(self._mapper.frame(frame.value))
        # A frame that could not be read is ONE lost frame; the stream after it is mapped as normal.
        for problem in problems:
            self._problem(problem, True)
        if self._events.on_update is not None:
            for update in updates:
                self._events.on_update(update)
        # AFTER the updates, so a caller resolving a turn here has everything the turn produced, usage included.
        if self._pending_outcome is not None:
            outcome, self._pending_outcome = self._pending_outcome, None
            if self._events.on_turn_end is not None:
                self._events.on_turn_end(outcome)

    def _on_stderr(self, chunk: bytes) -> None:
        text = self._stderr_text.decode(chunk, final=False)
        self._accept_stderr(
            text if self._stderr_redactor is None else self._stderr_redactor.push(text)
        )

    def _accept_stderr(self, text: str) -> None:
        if text == "":
            return
        self._stderr += text
        # Line-wise within a chunk, as the reference splits each chunk it receives.
        if self._events.on_stderr is not None:
            for line in _LINE_BREAK.split(text):
                if _js.trim(line) != "":
                    self._events.on_stderr(line)

    def _problem(self, problem: str, recoverable: bool | None) -> None:
        if self._events.on_protocol_error is not None:
            self._events.on_protocol_error(problem, recoverable)

    def _spawn(self, work: Any) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            work.close()
            return
        task = loop.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # --- cleanup ----------------------------------------------------------------------------------------------

    def _cleanup_now(self) -> None:
        """A start that failed: one synchronous attempt, then the bounded retry in the background."""
        self._remove_mcp_config()
        self._remove_approvals()
        if self._mcp_config_directory is not None or self._approval_directory is not None:
            self._finish_cleanup()

    def _finish_cleanup(self) -> asyncio.Future[None]:
        """Retry known Windows pending-deletion entries for at most three seconds, without blocking the loop."""
        if self._cleanup is not None:
            return self._cleanup
        loop = self._loop if self._loop is not None else asyncio.get_running_loop()
        done: asyncio.Future[None] = loop.create_future()
        self._cleanup = done
        self._remove_mcp_config()
        self._remove_approvals()
        if self._mcp_config_directory is None and self._approval_directory is None:
            done.set_result(None)
        else:
            task = loop.create_task(self._retry_cleanup(time.monotonic() + CLEANUP_SECONDS))
            self._tasks.add(task)

            def settle(finished: asyncio.Task[None]) -> None:
                self._tasks.discard(finished)
                if done.done():
                    return
                if finished.cancelled():
                    done.cancel()
                elif finished.exception() is not None:
                    done.set_exception(finished.exception())  # type: ignore[arg-type]
                else:
                    done.set_result(None)

            task.add_done_callback(settle)
        return done

    async def _retry_cleanup(self, deadline: float) -> None:
        while True:
            await asyncio.sleep(0)
            # Read BEFORE this attempt's removal as well as after it (G-379): the last handle to a delete-pending file
            # can close between a failed rmdir and the read after it, leaving an empty directory the next removes.
            pending_before = self._approval_deletion_state() == "pending"
            self._remove_mcp_config()
            self._remove_approvals()
            if self._mcp_config_directory is None and self._approval_directory is None:
                return
            after = self._approval_deletion_state()
            if time.monotonic() < deadline and (
                after == "pending" or (pending_before and after == "empty")
            ):
                await asyncio.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                continue
            if self._mcp_config_directory is not None:
                self._problem("failed to remove temporary Claude MCP configuration", False)
            if self._approval_directory is not None:
                self._problem(
                    "failed to remove the temporary Claude permission-prompt directory", False
                )
            return

    def _approval_deletion_state(self) -> str | None:
        """``pending`` when the only entries left are this driver's own known files in delete-pending state, ``empty``
        when none is left, None for anything else. Never deletes unknown entries or follows links."""
        directory = self._approval_directory
        if sys.platform != "win32" or self._mcp_config_directory is not None or directory is None:
            return None
        if os.path.islink(directory):
            return None
        try:
            names = os.listdir(directory)
        except OSError:
            return None
        state = "empty"
        for name in names:
            path = os.path.join(directory, name)
            if name not in (_HOOK_FILE, _SETTINGS_FILE) or path not in self._approval_files:
                return None
            if os.path.islink(path):
                return None
            try:
                os.lstat(path)
            except OSError:
                state = "pending"
                continue
            return None
        return state

    def _remove_mcp_config(self) -> None:
        directory = self._mcp_config_directory
        if directory is None:
            return
        files = [] if self._mcp_config_path is None else [self._mcp_config_path]
        if remove_private_directory(directory, *files):
            self._mcp_config_directory = None
            self._mcp_config_path = None

    def _remove_approvals(self) -> None:
        if self._approvals is not None:
            self._approvals.close()
            self._approvals = None
        directory = self._approval_directory
        if directory is None:
            return
        if remove_private_directory(directory, *self._approval_files):
            self._approval_directory = None
            self._approval_files = []

    def __repr__(self) -> str:
        return f"ClaudeDriver(binary={self._options.binary!r}, running={self.running})"
