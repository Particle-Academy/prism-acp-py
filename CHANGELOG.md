# Changelog

## Unreleased

First release in preparation. Nothing has been published to PyPI.

- The ACP agent surface:
  - `initialize`, `authenticate`, `session/new`, `session/load`, `session/set_model`, `session/prompt` and
    `session/cancel`;
  - the plan gate;
  - stdio serving;
  - the `prism-acp` command.
- The Claude driver:
  - stream-JSON mapping to ACP updates;
  - the permission prompt through the ACP client, run by a Python hook;
  - turn failures and rate limits;
  - models;
  - cancel;
  - resume.
- The Codex driver:
  - the app-server JSON-RPC protocol;
  - native approvals mapped to ACP permission requests;
  - turn failures and rate limits;
  - models;
  - cancel;
  - resume with transcript replay;
  - remote control forced off.
- Process-tree containment in a Windows Job Object, held in-process, with a `StopVerdict` on stop. Every other
  platform is refused before a provider starts.
- An allowlisted child environment that withholds credentials which would outrank the CLI's sign-in.
- Optional API-key homes and redaction of the key from provider output.
- JSON that matches JavaScript, and NDJSON framing with a 64,000,000-byte line cap. A refused line is reported by
  its size, never its content.
- An embedded text file is framed in the prompt as `<file uri="..." mimeType="...">`, its text, and `</file>`,
  byte for byte as the TypeScript reference (prism-acp-ts#94) and the PHP port do. The uri and type are quoted
  attributes kept as printable ASCII (`"` `&` `<` `>` as `&quot;` `&amp;` `&lt;` `&gt;`, every other code point
  as `&#xHEX;`). In the text, `<` is written `&lt;`, an `&` followed by `#` or an ASCII letter is written `&amp;`,
  and a listed set of characters that read as `<` is written `&#xHEX;`; everything else is kept. A `mimeType` that
  is not a string is omitted. This changes the framing format from the earlier `<file URI (MIME)>` of the port
  branch; nothing has been published with the old format.
