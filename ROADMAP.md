# Roadmap

- [x] **M1: reference implementation.** Pure-Python byte-level BPE: training, tiktoken-format
  I/O, published encodings, special tokens. Parity suite against tiktoken (0 mismatches on
  20.6 MB).
- [x] **M2: Rust core.** `bytepair-core` crate (encode + train) with PyO3 bindings (abi3, one
  wheel for Python ≥ 3.10), built with maturin; `backend="python"` keeps the reference. Gate met:
  tiktoken parity (0 mismatches on 19.5 MB), Hypothesis differential tests Rust vs reference
  (encoding and training), 1.1–1.3× tiktoken single-thread. Still to do: a `cargo fuzz` target.
- [ ] **M3: throughput.** The GIL is already released during encoding; next: multithreaded
  `encode_ordinary_batch` and parallel pre-tokenization in training, then a faster
  pre-tokenizer (the regex is ~75% of encode time). Gate: report scaling with threads against
  tiktoken's `encode_batch`, with the methodology published.
- [ ] **M4: Hugging Face interop.** Load/save `tokenizer.json` (ByteLevel BPE: GPT-2 byte-to-
  unicode map, merges list); parity against `tokenizers` for GPT-2 and Qwen2.5.
- [ ] **M5: release engineering.** Wheels for Linux/macOS/Windows (cibuildwheel), PyPI trusted
  publishing, semver + CHANGELOG, docs site.
- [ ] **M6: domain tokenizer study.** Extend a base vocabulary for semiconductor text
  (follow-up to SiliconLM's fertility analysis) and measure fertility and downstream loss.

Upstream: fixes found during the parity/fuzz work go to `openai/tiktoken` and
`huggingface/tokenizers` as issues and PRs.
