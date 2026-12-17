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
  occurs only as the final line. The uri and type
  are quoted attributes kept as printable ASCII (`"` `&` `<` `>` as `&quot;` `&amp;` `&lt;` `&gt;`, every other code
  point as `&#xHEX;`). Unpaired surrogates become U+FFFD first. A `mimeType` that is not a string is omitted.
  `prompt.file_frame_tag` returns the tag. Nothing has been published with an earlier format.
- `prompt.prepare` reads each prompt block's fields once and returns the blocks exactly as a driver sends them
  (`PreparedBlock`); the Claude and Codex drivers send that result. Before anything is sent, one check reads the text
  the prompt sends -- its text blocks and framed files joined with nothing between them -- through a projection:
  NFKD, full case folding, and every code point that is not an ASCII letter or digit deleted. Each framed file's
  digest must occur in it exactly twice per identical copy (its opening and closing tag), and `file` followed by 32
  hex digits must name a file framed in that prompt. Otherwise the prompt is refused with `PromptRefused`, naming the
  first block that fails on its own, or the prompt as a whole (index -1) when only the joined text fails, as with a
  tag split across text blocks. A text block, or a text file's uri, type or text, holding a code point the runtime's
  Unicode tables do not assign is refused. `prompt.blocks` gives the same verdict. `prompt.file_as_text` called
  directly runs the same checks on its one file and raises `ValueError`. A prompt holds at most
  `prompt.MAX_PROMPT_BLOCKS` (10,000) blocks and `prompt.MAX_PROMPT_TEXT_BYTES` (4 MiB) of UTF-8 text, and content
  that is not a string or a list is refused.
- The type and mimeType quoted in a `PromptRefused` message are written as the frame header writes them, so a
  refusal is one line of plain ASCII.
