# Roadmap

- [x] **M1: reference implementation.** Pure-Python byte-level BPE: training, tiktoken-format
  I/O, published encodings, special tokens. Parity suite against tiktoken (0 mismatches on
  20.6 MB).
- [x] **M2: Rust core.** `bytepair-core` crate (encode + train) with PyO3 bindings (abi3, one
  wheel for Python ≥ 3.10), built with maturin; `backend="python"` keeps the reference. Gate met:
  tiktoken parity (0 mismatches on 19.5 MB), Hypothesis differential tests Rust vs reference
  (encoding and training), 1.1–1.3× tiktoken single-thread. Fuzz targets added with M6.
- [x] **M3: throughput.** Regular-language pre-tokenizer for the tiktoken patterns
  (look-ahead emulated, anchored DFA search, 2.1–2.7× faster than fancy-regex), rayon batch
  encoding with per-worker regex caches, parallel pre-tokenization in training. Single thread
  1.7–2.7× tiktoken, 16 threads 1.7–2.2×; methodology in the README. Found and documented a
  Unicode-version skew between regex engines (docs/unicode-versions.md).
- [x] **M4: Hugging Face interop.** `from_hf` / `to_hf` / `save_hf` for byte-level BPE
  `tokenizer.json` (GPT-2 byte-to-unicode map, merges, added tokens, NFC/NFKC), Qwen2 pattern
  on the fast path. 0 mismatches against `tokenizers` for GPT-2 and Qwen2.5 on 19.5 MB; trained
  vocabularies export to identical HF tokenizers.
- [x] **M5: release engineering.** Version 0.1.0, CHANGELOG, typed package (`py.typed`,
  `_core.pyi`), release workflow: abi3 wheels for Linux x86_64/aarch64, macOS x86_64/arm64,
  Windows; every native wheel and the sdist installed and tested in a clean environment; PyPI
  trusted publishing on `v*` tags; CONTRIBUTING and issue templates. Still to do: the first
  publish (needs the PyPI trusted publisher configured by the maintainer).
- [x] **M6: domain tokenizer study.** `extend_bpe` (continue training from a base vocabulary;
  never more tokens than the base, Rust and Python identical) and a Verilog study on
  cl100k / o200k / Qwen2.5: +1k tokens → −4.2–4.5% tokens on held-out Verilog, +16k → −7.6–8.1%,
  general text unaffected; the pre-tokenizer caps any extension at −11–12%
  ([studies/verilog](studies/verilog/README.md)). Downstream model loss not measured.
- [x] `cargo fuzz` targets, run in CI: fast vs fancy pre-tokenizer, scan vs heap merge.
- [ ] **Next:** PyPI
  release, near-duplicate removal in the study, a pattern study (how much a Verilog-aware
  pre-tokenizer would gain).

Upstream: fixes found during the parity/fuzz work go to `openai/tiktoken` and
`huggingface/tokenizers` as issues and PRs.
