# Roadmap

- [x] **M1: reference implementation.** Pure-Python byte-level BPE: training, tiktoken-format
  I/O, published encodings, special tokens. Parity suite against tiktoken (0 mismatches on
  20.6 MB).
- [ ] **M2: Rust core.** `bpe-forge-core` crate (encode + train) with PyO3 bindings, built with
  maturin; the Python package keeps its API and falls back to the reference code. Gate: the same
  parity suite, plus a differential fuzz target (`cargo fuzz`) Rust vs reference.
- [ ] **M3: throughput.** Release the GIL; `encode_batch` with a thread pool; the trainer's
  pair-count updates in parallel. Gate: ≥ tiktoken single-thread on the stdlib benchmark, with
  the methodology published.
- [ ] **M4: Hugging Face interop.** Load/save `tokenizer.json` (ByteLevel BPE: GPT-2 byte-to-
  unicode map, merges list); parity against `tokenizers` for GPT-2 and Qwen2.5.
- [ ] **M5: release engineering.** Wheels for Linux/macOS/Windows (cibuildwheel), PyPI trusted
  publishing, semver + CHANGELOG, docs site.
- [ ] **M6: domain tokenizer study.** Extend a base vocabulary for semiconductor text
  (follow-up to SiliconLM's fertility analysis) and measure fertility and downstream loss.

Upstream: fixes found during the parity/fuzz work go to `openai/tiktoken` and
`huggingface/tokenizers` as issues and PRs.
