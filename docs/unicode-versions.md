# Unicode versions and tokenizer output

Pre-tokenization classifies characters with Unicode properties (`\p{L}` letter, `\p{N}` number,
`\s` whitespace). Those properties come from a specific version of the Unicode Character
Database, so **the same text can split differently depending on the regex engine's Unicode
version** — and the pieces decide which BPE merges are possible.

| engine | used by | Unicode data |
|---|---|---|
| Rust `regex-syntax` 0.8.12 (via `regex` / `fancy-regex`) | tiktoken, bytepair's Rust core | 16.0.0 |
| Python `regex` 2026.9.29 | bytepair's Python reference | newer than 16.0 |
| Python `unicodedata` (CPython 3.10) | — | 13.0.0 |

## Example

U+323B0 (a CJK ideograph assigned after Unicode 16.0) is a letter to the Python `regex`
module but unassigned to `regex-syntax`. With the r50k pattern, `"a\U000323b0"` splits as

- Python `regex`: `["a\U000323b0"]` (one run of letters)
- Rust (tiktoken, bytepair): `["a", "\U000323b0"]`

## Consequences

- bytepair's **Rust core** uses the same tables as tiktoken, so its parity with tiktoken
  holds for every code point; `tests/test_backends.py::test_unicode_version_skew_follows_tiktoken`
  pins this.
- The **Python reference** can disagree with tiktoken on code points newer than Unicode 16.0.
  The differential test against the Python `regex` module therefore only draws characters that
  are assigned in Python's own (older) `unicodedata`; the Rust fast-vs-fancy test has no such
  filter, because both sides share the tables.
- A tiktoken release built against a newer `regex-syntax` could tokenize newly assigned
  characters differently from an older release with the same vocabulary. Token ids for such text
  are only stable for a fixed (tokenizer build, Unicode version) pair.
