# bytepair

Byte-level BPE tokenizers: **train** your own vocabulary, and **encode** with the published OpenAI
vocabularies **byte-identically to [tiktoken](https://github.com/openai/tiktoken)**, or with
Hugging Face byte-level BPE tokenizers (GPT-2, Qwen2.5) **identically to
[`tokenizers`](https://github.com/huggingface/tokenizers)**.

Two implementations behind one API:
- a **Rust core** (PyO3, used by default): 2–3× tiktoken's single-thread throughput,
  1.7–2.2× with 16 threads, and training ~10× faster than the reference;
- a readable **pure-Python reference** (`backend="python"`), which is the specification:
  differential tests check that the Rust core agrees with it exactly.

See [ROADMAP.md](ROADMAP.md) for what's next.

## Install

Prebuilt wheels (no Rust needed) are attached to the
[v0.1.0 release](https://github.com/snehabasker/bytepair/releases/tag/v0.1.0): Linux (x86_64,
aarch64), macOS (x86_64, arm64) and Windows x64, one abi3 wheel per platform for every
Python >= 3.10. For example, on Windows:

```
pip install https://github.com/snehabasker/bytepair/releases/download/v0.1.0/bytepair-0.1.0-cp310-abi3-win_amd64.whl
```

From source (needs a Rust toolchain): `pip install git+https://github.com/snehabasker/bytepair`.
PyPI publishing (`pip install bytepair`) is wired up in `release.yml` and waits on the PyPI
trusted-publisher setup.

## Use

```python
from bytepair import get_encoding, train_bpe

enc = get_encoding("cl100k_base")          # downloaded once, SHA-256 verified, cached
enc.encode("hello world")                  # [15339, 1917]  (same as tiktoken)
enc.encode("<|endoftext|>")                # ValueError: disallowed special token
enc.encode("<|endoftext|>", allowed_special="all")   # [100257]
enc.encode_ordinary_batch(docs, num_threads=8)        # parallel, GIL released
enc.pretokenize("hello  world")            # ['hello', ' ', ' world']

res = train_bpe(texts, vocab_size=8192, special_tokens=["<|endoftext|>"])
res.encoding.encode("...")                 # train → use, same Encoding class

from bytepair import from_hf, save_hf
from bytepair.hf import fetch_hf_tokenizer
qwen = from_hf(fetch_hf_tokenizer("Qwen/Qwen2.5-0.5B"))   # tokenizer.json → Encoding
qwen.encode("<|im_start|>hi", allowed_special="all")     # == HF encode(..., add_special_tokens=False)
save_hf(res.encoding, "tokenizer.json")    # your vocabulary, usable by HF tokenizers / transformers
```

## Extending a vocabulary for a domain

`extend_bpe(base, texts, n_new)` adds `n_new` merges learned on domain text to an existing
vocabulary. Base token ids don't change, and the result never produces more tokens than the
base on any text. On Verilog, adding 1k tokens to cl100k cuts held-out token counts by 4.5%
(16k tokens: 8.1%) with no loss on other text. The pre-tokenizer caps the possible gain at
12.3%. Full study: [studies/verilog](studies/verilog/README.md).

```python
from bytepair import extend_bpe, get_encoding
res = extend_bpe(get_encoding("cl100k_base"), verilog_files, 4000)
res.encoding.encode("always @(posedge clk)")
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

## Hugging Face interop

`from_hf` loads byte-level BPE `tokenizer.json` files; `to_hf` / `save_hf` export any
`Encoding`. Checked against the `tokenizers` library (0.23):

| check | result |
|---|---|
| GPT-2 and Qwen2.5 `tokenizer.json`: Python 3.10 stdlib, 1,434 files, 19.5 MB | **0 mismatched files** |
| same, edge cases + 300 random Unicode strings each (Hypothesis) | identical |
| vocabularies trained with r50k / cl100k / o200k patterns, exported, encoded by `tokenizers` (Hypothesis) | identical ids, identical decode |
| export → import round trip | same ranks, specials, pattern |

What the mapping has to get right:
- **Two BPE algorithms.** tiktoken merges the pair whose *concatenation* has the lowest rank and
  takes a whole piece if it is in the vocabulary; HF merges by *merge-list* priority. `from_hf`
  accepts a file only if merge order matches id order (it raises otherwise). Exports list one
  merge per token (its split under lower-ranked tokens) and set `ignore_merges`, HF's
  equivalent of the whole-piece lookup.
- **Possessive quantifiers.** HF compiles the split regex with Oniguruma, whose default syntax
  reads `\p{N}{1,3}+` as *one or more repetitions of 1–3 digits*, not as possessive. Exports use
  the possessive-free form, which matches identically for these patterns (see
  [pretok.rs](rust/src/pretok.rs)).
- **Added tokens** are always split out by HF; here they become special tokens, so HF's
  `encode(text, add_special_tokens=False)` is `encode(text, allowed_special="all")`.
- **Normalizers**: NFC / NFKC (Qwen2 uses NFC) via `Encoding(normalizer=...)`.

Speed against `tokenizers` (`benchmarks/hf_compare.py`, ids identical on every file):

| `tokenizers` version | batch | one text at a time |
|---|---|---|
| 0.23 (Python 3.10 stdlib, 19.5 MB) | bytepair 6.1× (GPT-2), 8.9× (Qwen2.5) faster | 11–14× faster |
| **1.0** (Python 3.12 stdlib, 5 MB) | bytepair **5–7× slower** (62–85 vs 409–466 MB/s) | **8–9× slower** |

`tokenizers` 1.0 (December 2026) rewrote encoding around `Tokenizer.compile()` and is now much
faster than bytepair. bytepair's advantages over it are training speed, tiktoken compatibility
and a readable reference implementation, not encoding throughput against 1.0.

## Performance

Windows laptop (16 logical CPUs), Python 3.10 standard library as corpus (1,434 files, 19.5 MB),
outputs checked identical to tiktoken before timing. Rounds alternate tiktoken and bytepair and
medians are reported: absolute throughput on this laptop drifts up to 2.5× with power state, so
**the ratio is the meaningful number** (absolute MB/s below are from one session).

**Single text at a time** (`encode_ordinary`, `benchmarks/parity_corpus.py`):

| | bytepair (Rust) | tiktoken 0.14 | ratio |
|---|---|---|---|
| r50k_base | 8.7 MB/s | 3.7 MB/s | **2.36×** |
| cl100k_base | 10.9 MB/s | 4.0 MB/s | **2.72×** |
| o200k_base | 10.9 MB/s | 6.1 MB/s | **1.73×** |
| cl100k_base, Python reference | 0.85 MB/s | | 0.3× |

On a GitHub Actions Linux runner (3 rounds): 1.99× / 2.38× / 1.62× single text, 2.6–3.1× batch
(1–4 threads), again with 0 mismatched files.

**Batches** (`encode_ordinary_batch(docs, num_threads=n)`, `benchmarks/batch.py`):

| threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| cl100k bytepair | 25.2 MB/s | 46.6 | 70.0 | 93.9 | 107.7 |
| cl100k tiktoken | 7.9 | 16.9 | 32.4 | 46.8 | 51.2 |
| ratio | 3.15× | 2.77× | 2.16× | 2.01× | 2.19× |
| o200k ratio | 2.09× | 1.96× | 1.58× | 1.40× | 1.66× |

**Training** an 8,192-token vocabulary on 10 MB: 0.7 s (Rust) vs 6.7 s (Python reference),
identical merges; pre-tokenization runs in parallel, the merge loop is sequential.

Where the speed comes from:
1. **A regular pre-tokenizer.** The tiktoken patterns need a backtracking engine only for
   possessive quantifiers (which never change the result in these patterns) and the look-ahead
   in `\s+(?!\S)`, which can be emulated after the match by giving back the last whitespace
   character. The rest runs on `regex-automata`'s DFA with anchored searches (every piece starts
   where the previous one ended): **2.1–2.7× faster than fancy-regex**. Other patterns keep the
   backtracking engine. Equivalence: 60,000 randomized cases in Rust, Hypothesis against both
   fancy-regex and Python's `regex`, and the tiktoken parity corpus.
2. **One regex cache per worker thread.** Sharing the regex's internal cache pool made 16
   threads *slower* than 8 (30 vs 35 MB/s); per-worker caches give 78–108 MB/s.
3. **BPE merges** on a flat array for short pieces, a heap for long ones.

Unicode caveat: character classes come from the regex engine's Unicode version; see
[docs/unicode-versions.md](docs/unicode-versions.md).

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
