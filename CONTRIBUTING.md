# Contributing to bytepair

Thanks for helping. Bug reports with a failing input are the most valuable contribution: a
tokenizer bug is almost always "this text gives different ids than X".

## Reporting a tokenization mismatch

Please include:
- the text (or a file), ideally minimized: `repr(text)` shows invisible characters;
- the encoding or `tokenizer.json`, and the ids from bytepair and from the reference
  (tiktoken or HF `tokenizers`), with versions;
- `bytepair.BACKEND` (`rust` or `python`).

## Development setup

You need Python ≥ 3.10, [uv](https://docs.astral.sh/uv/) and a Rust toolchain (`rustup`).

```
uv sync --group dev                  # builds the Rust extension
uv run maturin develop --release     # rebuild after editing rust/
uv run pytest                        # offline suite (Rust core + differential tests)
BYTEPAIR_PURE=1 uv run pytest        # same suite on the pure-Python reference
BYTEPAIR_PARITY=1 uv run pytest -m parity     # tiktoken parity (downloads ~10 MB)
BYTEPAIR_HF=1 uv run pytest tests/test_hf.py  # HF tokenizers parity (downloads)
cd rust && cargo fmt --check && cargo clippy --all-targets --features python -- -D warnings && cargo test
uv run ruff check .
```

## Rules of the codebase

- **The Python reference is the specification.** Any change to encoding or training behaviour
  goes into both `src/bytepair/` and `rust/src/`, and the differential tests
  (`tests/test_backends.py`) must keep passing. A new fast path needs its own differential
  test against the slow one.
- **Parity is not negotiable.** Changes must keep 0 mismatches in
  `benchmarks/parity_corpus.py` (tiktoken) and `benchmarks/hf_compare.py` (HF `tokenizers`).
- **Every bug fix gets a regression test** that fails without the fix.
- **Performance claims come with the benchmark command** and are measured interleaved against
  the baseline (see the README for why).
- Update `CHANGELOG.md` under *Unreleased*.

## Releasing (maintainers)

1. Move *Unreleased* in `CHANGELOG.md` to the new version; bump `version` in `pyproject.toml`
   and `rust/Cargo.toml` (the release workflow refuses mismatches).
2. Merge, then tag `vX.Y.Z` on `main` and push the tag. The `Release` workflow builds wheels for
   Linux (x86_64, aarch64), macOS (x86_64, arm64) and Windows, tests the wheels and the sdist,
   publishes to PyPI via trusted publishing and creates the GitHub release.
