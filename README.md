# prism-acp for Python

Speak the [Agent Client Protocol](https://agentclientprotocol.com) (ACP) to the Claude or Codex CLI the user has
already signed in to, from Python. The package has no third-party runtime dependencies.

This is the Python port of prism-acp. The reference is the TypeScript package
[`@particle-academy/prism-acp`](https://github.com/Particle-Academy/prism-acp-ts). A PHP port is
[`particle-academy/prism-acp`](https://github.com/Particle-Academy/prism-acp). This first release covers what the PHP
port's v0.2.0 covers, with the same behaviour and the same refusals. Where the PHP port and the reference differ, this
port follows the reference, unless the PHP port documents a deliberate reason not to.

**Windows only, for Claude and Codex.** Linux and macOS are refused before a provider starts, because the
process-tree containment this package relies on is a Windows Job Object.

**Not released yet.** Nothing has been published to PyPI. The distribution will be `prism-ai-acp` and the import
package is `prism_acp`.

## Install

```sh
pip install prism-ai-acp
```

Requirements:

- Python 3.10 or newer.
- Windows.
- An installed Claude or Codex CLI that is signed in.

Node is needed only when the CLI is installed as an npm shim.

## Run as an ACP agent

Configure your ACP client to start the command with an absolute working directory:

```sh
prism-acp --cwd=C:/Projects/my-app --model=sonnet
prism-acp --provider=codex --cwd=C:/Projects/my-app
python -m prism_acp --help
```

The client and the agent exchange newline-delimited JSON on stdin and stdout.

- **Options:**
  - `--provider=claude|codex`. Claude is the default.
  - `--cwd`, `--model`.
  - `--claude-binary=ABSOLUTE_PATH` and `--codex-binary=ABSOLUTE_PATH` select a particular installation.
  - `--help` and `--version` do not start a provider.
  - Unknown, empty and repeated options are refused.
- **Errors:** any failure prints a single generic line on stderr and exits with code 1. It never includes a path, a
  provider payload or an exception.
- **ACP methods:** the server implements `initialize`, `authenticate`, `session/new`, `session/load`,
  `session/prompt`, `session/cancel` and `session/set_model`.
- **Models:** the choices come from the provider. For Claude, that is its initialize response. For Codex, it is its
  model catalog.

**Claude asks through the ACP client before every tool call.**

- Only an explicit `allow_once` answer allows the tool.
- Everything else blocks it: cancellation, a missing handler, a malformed reply, a hook failure or a timeout.
- Reasons accompany both allow and deny.

This is a tool-approval mechanism, not an operating-system sandbox. A tool you allow runs with the signed-in user's
permissions.

**Codex runs with `on-request` approval and its own sandbox default.**

- Its native approval requests map to the choices the ACP client shows, and only a choice that was offered can allow.
- Cancellation, and a missing, invalid or failed handler, deny.
- Cancelling a turn interrupts that turn and keeps the app-server running for the next prompt.
- Loading a Codex thread replays its transcript.

## Embed the agent

```python
import asyncio
import sys

from prism_acp import AcpAgent, serve
from prism_acp.claude import CAPABILITIES, ClaudeDriver, ClaudeDriverOptions

base = ClaudeDriverOptions(
    cwd="C:/Projects/my-app", model="claude-sonnet-5-5", permission_prompts=["*"]
)


async def main() -> None:
    served = serve(
        sys.stdin.buffer,
        sys.stdout.buffer,
        lambda peer: AcpAgent(
            peer=peer,
            # for_session copies only what the session may set (cwd, MCP servers, resume id) onto the trusted base.
            driver_factory=lambda session, events: ClaudeDriver(base.for_session(session), events),
            driver_capabilities={**CAPABILITIES, "permissionRequests": True},
        ),
    )
    await served.closed


asyncio.run(main())
```

A driver can also be used directly. It reports through `DriverEvents` callbacks:

- `on_update`;
- `on_request_permission`;
- `on_turn_end`;
- `on_protocol_error`;
- `on_stderr`;
- `on_exit`.

`ClaudeDriver` and `CodexDriver` both implement `stop(grace_ms)`. It returns a `StopVerdict` with four fields:
`graceful`, `empty`, `survivors` and `verified`. `verified: False` means the tree's emptiness was not observed, and
must not be reported as proven cleanup.

## Security model

- **Credentials.** The CLIs use their own sign-in. This package starts them, and never reads, copies or logs their
  stored credentials.
  - Child environments are built from an allowlist.
  - Credentials that would outrank the CLI's sign-in, such as `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, are
    withheld unless the embedder opts in explicitly. Names are compared case-insensitively over full Unicode.
  - An API key an app chooses to supply runs in its own private home.
  - The redactor removes the key from anything the provider echoes back.
- **Process tree.**
  - Every provider is started suspended. It is assigned to its own Job Object before its first instruction, then
    resumed.
  - The job has kill-on-close and no breakaway. Descendants are covered, including detached grandchildren that ask to
    break away.
  - When the host process dies, even from a hard kill, the kernel closes the job handle and ends the whole tree.
- **Commands.**
  - Arguments are passed as a list, never through a shell.
  - Relative binaries, a binary in the current directory and arbitrary batch files are refused.
  - Recognised npm shims resolve to Node plus their script.
- **Wire.**
  - An NDJSON line is capped at 64,000,000 bytes.
  - A line that is oversized or not valid JSON is reported by its size, never its content.
  - A response for an id nobody asked about, or a duplicate response, is reported and never delivered.
  - A transport that dies rejects every request in flight.
- **Plans.** Every update a driver sends passes the plan gate before it reaches the client:
  - entry counts and sizes are capped;
  - hidden and control characters in plan ids and markdown plans are refused;
  - updates a client did not advertise support for are not sent;
  - what is sent is rebuilt from the checked fields.
- **Telemetry.** The package sends none.

## Differences from the reference and the PHP port

- **Containment is held in-process.** The reference and the PHP port run a small C# supervisor process that owns the
  Job Object. This port holds the job handle in the host process itself, through `ctypes`, so it needs no compiler and
  no extra binary.
  - The kernel guarantee is the same: when the host dies, the handle closes and the tree ends.
  - `ProcessTree.supervisor_pid` is the host's own pid, and `containment` is `"job-object"`.
- **No stdin relay.** The PHP port relays stdin through a contained helper process, because PHP cannot wait on a
  Windows pipe. Python reads it on a thread.
- **The Claude permission hook is a Python script.** It runs with `-I -S` under a verified console interpreter,
  instead of PHP's hook.
- **Lone UTF-16 surrogates are kept and written back escaped (`\ud800`), as the reference does.** The PHP port
  replaces them with U+FFFD. JSON nesting is limited to 512 levels, as in the PHP port.

## Not yet ported

These reference capabilities are not in this release. The numbers in brackets are the ecosystem's tracking ids.

| Area | Not yet ported |
|---|---|
| Claude | `ping` and MCP server status [G-314]; self-started turns [G-331]; the queued-cancellation state machine [G-238]; strict MCP config [G-234]; prompt-file append [G-235]; setting sources [G-233]; plugin paths [G-236]; account selection, browser sign-in and shared session store [G-333, G-335, G-337]; reading rate limits on demand [G-373, G-374]; message ids [G-330]; prompts Claude folds into a running turn [G-306]; the app-MCP-only native-tool restriction (reference 0.33) |
| Codex | steering [G-297]; compact and review commands [G-300]; native tool names [G-301]; reading rate limits on demand and MCP server status (reference 0.26, 0.27); thread config [G-237]; `ping`; `kill(signal)`; provider failure messages [G-329] |
| Both | driver liveness [G-332]; stop-verdict observers [G-303]; FileEdit metadata [G-302]; replay markers and opt-out (reference 0.31); restricted startup flags [G-140]; AppContainer LOCAL (reference 0.28); overloaded and rate-limited turn failures as retryable [G-367]; the external driver exports [G-378] |
| Platform | Linux and macOS containment. Both are refused before a provider starts |
| Prompt | binary resource blocks |

The same gaps are tracked for the PHP port. The executed golden baseline is the same as the PHP port's: the Claude
mapper at reference 0.25.1, plus the agent and Codex driver scenarios the PHP port regenerates from the reference.

## Verification

Golden tests run the PHP port's reference fixtures and compare the output byte for byte:

- the Claude-to-ACP corpus and its hostile mutations;
- 101 Codex driver scenarios;
- the agent-surface scenarios;
- the rate-limit, turn-failure, text and session-id readers.

Adversarial tests cover:

- **Hostile CLI output:** malformed, oversized, split and surrogate-bearing lines; unknown and duplicate response ids.
- **Hostile tool names, paths and plan text:** padded, homoglyph and hidden characters.
- **Leakage into child processes:** credentials withheld from child environments.
- **Process-tree escape:** a detached grandchild that asks to break away, an orphaned grandchild, and a hard kill of
  the host.
- **Permission requests:** only an explicit choice the human was offered can allow.

No test signs in to a provider or starts a real Claude or Codex CLI. The fakes are Python scripts, and the network is
blocked for the whole test session.

Development checks:

```sh
pip install -e . pytest mypy ruff build twine
ruff check . && ruff format --check .
mypy --strict src tests
pytest
python -m build && python tools/check-package-contents.py dist
```

See [the changelog](CHANGELOG.md) and [the release procedure](RELEASING.md). Report vulnerabilities privately
through GitHub's security advisory mechanism.

## License

MIT. See [LICENSE](LICENSE).
