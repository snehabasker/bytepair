# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [Unreleased]

### Fixed
- HF parity tests work with tokenizers 1.0, which moved `encode`/`decode` to
  `Tokenizer.compile()`; still tested against 0.23. `benchmarks/hf_compare.py` uses the
  compiled tokenizer.

### Changed
- README: the speed comparison with `tokenizers` now covers 1.0, which encodes 5-9x faster
  than bytepair (bytepair was 6-14x faster than 0.23).

## [0.1.0] - 2026-12-11

First release.

### Added
- Byte-level BPE `Encoding` with tiktoken's API: `encode`, `encode_ordinary`, `decode`,
  special-token handling (`allowed_special` / `disallowed_special`), `encode_batch` and
  `encode_ordinary_batch` with `num_threads`, `pretokenize`.
- Published OpenAI encodings via `get_encoding`: `r50k_base`, `p50k_base`, `cl100k_base`,
  `o200k_base` (downloaded once, SHA-256 verified, cached). Output is identical to tiktoken.
- `train_bpe`: deterministic byte-level BPE training (count ties break on bytes, so corpus
  order and hash seeds don't matter), special tokens, `min_frequency`.
- Rust core (PyO3, abi3 wheels for Python ≥ 3.10) used by default; `backend="python"` or
  `BYTEPAIR_PURE=1` selects the pure-Python reference implementation.
- Regular-language pre-tokenizer for the r50k / cl100k / o200k / Qwen2 patterns (2.1–2.7×
  faster than backtracking); other patterns fall back to fancy-regex.
- Hugging Face interop: `from_hf`, `to_hf`, `save_hf`, `fetch_hf_tokenizer` for byte-level BPE
  `tokenizer.json` (GPT-2, Qwen2.5); `Encoding(normalizer="NFC" | "NFKC")`.
- `.tiktoken` file I/O and a `bytepair train | encode | decode` CLI.
- `extend_bpe`: continue training from an existing vocabulary on domain text (base ids kept;
  never more tokens than the base).

[Unreleased]: https://github.com/snehabasker/bytepair/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/snehabasker/bytepair/releases/tag/v0.1.0
