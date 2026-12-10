# bytepair

Byte-level BPE tokenizers: **train** your own vocabulary, and **encode** with the published OpenAI
vocabularies **byte-identically to [tiktoken](https://github.com/openai/tiktoken)**.

Two implementations behind one API:
- a **Rust core** (PyO3, used by default): 1.1–1.3× tiktoken's single-thread throughput, and
  training 7× faster than the reference;
- a readable **pure-Python reference** (`backend="python"`), which is the specification:
  differential tests check that the Rust core agrees with it exactly.

See [ROADMAP.md](ROADMAP.md) for what's next.

```python
from bytepair import get_encoding, train_bpe

enc = get_encoding("cl100k_base")          # downloaded once, SHA-256 verified, cached
enc.encode("hello world")                  # [15339, 1917]  (same as tiktoken)
enc.encode("<|endoftext|>")                # ValueError: disallowed special token
enc.encode("<|endoftext|>", allowed_special="all")   # [100257]

res = train_bpe(texts, vocab_size=8192, special_tokens=["<|endoftext|>"])
res.encoding.encode("...")                 # train → use, same Encoding class
```

```
bytepair train corpus/*.txt --vocab-size 8192 --special "<|endoftext|>" --out my.tiktoken
bytepair encode "hello world" --encoding o200k_base
```

## Correctness: parity with tiktoken

| check | result |
|---|---|
| vocabularies, special tokens, `n_vocab` for r50k / p50k / cl100k / o200k | identical |
| 18 edge cases × 4 encodings × 3 special-token modes (10k spaces, emoji ZWJ sequences, combining marks, RTL scripts, CJK, `\r\n`, lone surrogates, …) | identical |
| 300 random Unicode strings per encoding (Hypothesis) | identical |
| Python standard library, 1,434 files, 19.5 MB, 4.8M cl100k tokens | **0 mismatched files** (r50k, cl100k, o200k; Rust and Python backends) |
| Rust core vs Python reference: random vocabularies × random text × 3 patterns, special-token modes, training on random corpora (Hypothesis) | identical |

Run it yourself: `BYTEPAIR_PARITY=1 pytest -m parity` and `python benchmarks/parity_corpus.py`.

## Performance (one thread, Windows laptop, Python 3.10 stdlib as corpus)

| encode 19.5 MB of Python source | bytepair (Rust) | tiktoken 0.14 | bytepair (Python reference) |
|---|---|---|---|
| r50k_base | 3.69 MB/s (**1.27×**) | 2.90 MB/s | n/a |
| cl100k_base | 4.01 MB/s (**1.31×**) | 3.05 MB/s | 0.85 MB/s |
| o200k_base | 5.11 MB/s (**1.12×**) | 4.66 MB/s | n/a |

The same benchmark on a GitHub Actions Linux runner (3 rounds, Python 3.12 stdlib): r50k
15.6 vs 13.1 MB/s (**1.19×**), cl100k 16.3 vs 12.2 MB/s (**1.34×**), o200k 19.8 vs 18.8 MB/s
(**1.05×**), again with 0 mismatched files.

| train an 8,192-token vocabulary on 10 MB | Rust | Python reference |
|---|---|---|
| wall time | **3.2 s** | 23.0 s |
| result | identical merges and ranks | |

Method: `benchmarks/parity_corpus.py` alternates tiktoken and bytepair on the whole corpus
for 5 rounds and reports medians and the median per-round ratio. On this laptop, absolute
throughput drifted by up to 2.5× between runs because of power management, so only the
interleaved ratio is meaningful. Profiling the core in pure Rust (`rust/examples/profile.rs`)
shows where the time goes: **~75% in the pre-tokenization regex** (fancy-regex, needed for the
patterns' look-ahead and possessive quantifiers) and ~25% in BPE merges. Faster regex
evaluation and multithreaded batch encoding are the next steps (M3).

Tokenizer efficiency on code is mostly about whitespace: on the same corpus, r50k (GPT-2 era)
gets **2.18 bytes/token** while cl100k gets **4.04**, largely because cl100k has tokens for runs
of indentation.

## How it works

**Pre-tokenization.** A regex (copied verbatim from tiktoken) splits text into chunks; merges
never cross chunk boundaries. It decides what *can* be a token: a leading space attaches to the
next word, digits group in 1–3, contractions split off. It uses possessive quantifiers (`++`),
hence the `regex` module in Python and `fancy-regex` in Rust.

**Encoding** ([core.py](src/bytepair/core.py), [bpe.rs](rust/src/bpe.rs)). Within a chunk, start from bytes and repeatedly
merge the adjacent pair whose concatenation has the lowest rank, leftmost on ties. The naive loop
rescans every pair after each merge: O(n²), which is pathological on a 10k-space chunk. Here pairs
sit in a min-heap keyed by `(rank, position)` over a linked list of parts, with lazy invalidation
of stale entries, so a chunk costs O(n log n). The Rust core uses a flat scan (tiktoken's
approach: no allocation, cache-friendly) for chunks up to 128 bytes and the heap beyond that;
randomized tests check both against the naive rule.

**Training** ([train.py](src/bytepair/train.py), [train.rs](rust/src/train.rs)). Count *unique* chunks once; then repeatedly
merge the most frequent pair. Each merge only touches the chunks containing that pair (inverted
index `pair → chunks`, max-heap of counts with lazy deletion), so training doesn't rescan the
corpus. Deliberate choices, each pinned by a test:
- the base vocabulary is all 256 bytes, so there is no `<unk>` and any input round-trips;
- ties break on the lexicographically smallest `(left, right)` bytes, so training is deterministic
  and independent of corpus order and hash seeds;
- two pairs that concatenate to the same bytes (`ab+c`, `a+bc`) share one token, keeping ranks a
  bijection.

**Special tokens** follow tiktoken: disallowed by default (raises, because a literal
`<|endoftext|>` in user text is usually an injection), encodable as one id via `allowed_special`,
or as plain text via `disallowed_special=()`.

## Development

Needs a Rust toolchain (`rustup`); `uv sync` builds the extension with maturin.

```
uv sync --group dev                            # builds bytepair._core
uv run maturin develop --release               # rebuild after editing rust/ (optimized)
uv run pytest                                  # Rust core + differential tests, offline
BYTEPAIR_PURE=1 uv run pytest                  # same suite on the Python reference
BYTEPAIR_PARITY=1 uv run pytest -m parity      # tiktoken parity (downloads ~10 MB once)
cd rust && cargo test && cargo clippy --all-targets --features python
uv run ruff check .
```

## License

MIT. The pre-tokenization patterns and the published vocabularies' URLs and hashes come from
tiktoken (MIT, © OpenAI).
