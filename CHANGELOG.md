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
- An embedded text file is framed in the prompt as `<file-H uri="..." mimeType="...">`, the text, and `</file-H>`,
  byte for byte as the TypeScript reference (prism-acp-ts#94) and the PHP port do. The text is carried exactly as
  supplied, unescaped, so a model can quote and edit it. `H` is derived from the content: the first 32 lowercase hex
  digits of SHA-256 over the length-prefixed UTF-8 uri, type (with a presence byte) and text, so the closing tag
  occurs only as the final line. `prompt.blocks` computes every text file's tag first and refuses with
  `PromptRefused`, naming the block, any text block or text file whose text contains ANY tag of the same prompt. The uri and type
  are quoted attributes kept as printable ASCII (`"` `&` `<` `>` as `&quot;` `&amp;` `&lt;` `&gt;`, every other code
  point as `&#xHEX;`). Unpaired surrogates become U+FFFD first. A `mimeType` that is not a string is omitted.
  `prompt.file_frame_tag` returns the tag. Nothing has been published with an earlier format.
- The type and mimeType quoted in a `PromptRefused` message are written as the frame header writes them, so a
  refusal is one line of plain ASCII.
