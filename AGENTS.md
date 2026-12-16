# AGENTS.md — prism-acp-py

The Python port of prism-acp, the Agent Client Protocol client that drives the signed-in Claude and Codex CLIs.
The reference is [`prism-acp-ts`](https://github.com/Particle-Academy/prism-acp-ts); the PHP port is
[`prism-acp`](https://github.com/Particle-Academy/prism-acp). Read the shared agent guide in
`prism-parity/docs/AGENTS.md` first: the boundary, the satellite map, the rules that bind, and the review skills.

## Gates — run them on EXIT CODES

```sh
python -m ruff check .
python -m ruff format --check .
python -m mypy --strict src tests
python -m mypy --strict --platform win32 src tests
python -m pytest
```

Never pipe a gate into `head`/`tail`/`grep` and read `$?` — that is the FILTER's exit code, not the gate's. Redirect
to a file, echo `$?`, then look.

## Rules that bind this package

- **Never read, copy or log a credential.** The CLIs use their own login. This package spawns them and never opens
  their stored credentials. An app-supplied API key is held privately, kept out of argv and `repr`, and redacted
  from stderr.
- **Never spawn a real Claude or Codex CLI in a test.** Tests use the fake CLIs in `tests/fakes/`. A test or probe
  that could touch the network blocks it from its first line.
- **Windows only.** A provider runs only inside a Job Object with kill-on-close and no breakaway. Every other
  platform is refused before a process starts, never run uncontained.
- **Faithful to the reference, or a DOCUMENTED divergence — never a quiet one.** Where this port does something the
  reference does not, the reason is in the code and in the envelope's port gaps register.
