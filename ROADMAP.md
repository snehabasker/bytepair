# Roadmap

- [x] **M1: reference implementation.** Pure-Python byte-level BPE: training, tiktoken-format
  I/O, published encodings, special tokens. Parity suite against tiktoken (0 mismatches on
  20.6 MB).
- [x] **M2: Rust core.** `bytepair-core` crate (encode + train) with PyO3 bindings (abi3, one
  wheel for Python ≥ 3.10), built with maturin; `backend="python"` keeps the reference. Gate met:
  tiktoken parity (0 mismatches on 19.5 MB), Hypothesis differential tests Rust vs reference
  (encoding and training), 1.1–1.3× tiktoken single-thread. Still to do: a `cargo fuzz` target.
- [x] **M3: throughput.** Regular-language pre-tokenizer for the tiktoken patterns
  (look-ahead emulated, anchored DFA search, 2.1–2.7× faster than fancy-regex), rayon batch
  encoding with per-worker regex caches, parallel pre-tokenization in training. Single thread
  1.7–2.7× tiktoken, 16 threads 1.7–2.2×; methodology in the README. Found and documented a
  Unicode-version skew between regex engines (docs/unicode-versions.md).
- [x] **M4: Hugging Face interop.** `from_hf` / `to_hf` / `save_hf` for byte-level BPE
  `tokenizer.json` (GPT-2 byte-to-unicode map, merges, added tokens, NFC/NFKC), Qwen2 pattern
  on the fast path. 0 mismatches against `tokenizers` for GPT-2 and Qwen2.5 on 19.5 MB; trained
  vocabularies export to identical HF tokenizers.
- [ ] **M5: release engineering.** Wheels for Linux/macOS/Windows (cibuildwheel), PyPI trusted
  publishing, semver + CHANGELOG, docs site.
- [ ] **M6: domain tokenizer study.** Extend a base vocabulary for semiconductor text
  (follow-up to SiliconLM's fertility analysis) and measure fertility and downstream loss.

Upstream: fixes found during the parity/fuzz work go to `openai/tiktoken` and
`huggingface/tokenizers` as issues and PRs.
