# bpe-forge

Byte-level BPE tokenizers: **train** your own vocabulary, and **encode** with the published OpenAI
vocabularies **byte-identically to [tiktoken](https://github.com/openai/tiktoken)**.

This is the readable reference implementation (pure Python). A Rust core with PyO3 bindings is
next (see [ROADMAP.md](ROADMAP.md)); it has to pass the same parity suite, so this code is the
specification it is tested against.

```python
from bpe_forge import get_encoding, train_bpe

enc = get_encoding("cl100k_base")          # downloaded once, SHA-256 verified, cached
enc.encode("hello world")                  # [15339, 1917]  (same as tiktoken)
enc.encode("<|endoftext|>")                # ValueError: disallowed special token
enc.encode("<|endoftext|>", allowed_special="all")   # [100257]

res = train_bpe(texts, vocab_size=8192, special_tokens=["<|endoftext|>"])
res.encoding.encode("...")                 # train → use, same Encoding class
```

```
bpe-forge train corpus/*.txt --vocab-size 8192 --special "<|endoftext|>" --out my.tiktoken
bpe-forge encode "hello world" --encoding o200k_base
```

## Correctness: parity with tiktoken

| check | result |
|---|---|
| vocabularies, special tokens, `n_vocab` for r50k / p50k / cl100k / o200k | identical |
| 18 edge cases × 4 encodings × 3 special-token modes (10k spaces, emoji ZWJ sequences, combining marks, RTL scripts, CJK, `\r\n`, lone surrogates, …) | identical |
| 300 random Unicode strings per encoding (Hypothesis) | identical |
| Python 3.11 standard library, 1,304 files, 20.6 MB, 5.0M cl100k tokens | **0 mismatched files** (r50k, cl100k, o200k) |

Run it yourself: `BPE_FORGE_PARITY=1 pytest -m parity` and `python benchmarks/parity_corpus.py`.

## Performance (pure Python, one thread, Windows laptop)

| | bpe-forge | tiktoken 0.14 (Rust) |
|---|---|---|
| encode cl100k, 20.6 MB of Python source | 0.72 MB/s | 2.23 MB/s |
| encode o200k | 0.69 MB/s | 3.77 MB/s |
| train 8,192-token vocab on 10.5 MB (56k unique chunks) | 30 s (15 s of it regex pre-tokenization) | n/a |

Tokenizer efficiency on code is mostly about whitespace: on the same 20.6 MB, r50k (GPT-2 era)
gets **2.24 bytes/token** while cl100k gets **4.13**, largely because cl100k has tokens for runs
of indentation. A vocabulary trained on 10 MB of the stdlib with only 8k tokens reaches 3.41
bytes/token on the next 19.5 MB.

## How it works

**Pre-tokenization.** A regex (copied verbatim from tiktoken) splits text into chunks; merges
never cross chunk boundaries. It decides what *can* be a token: a leading space attaches to the
next word, digits group in 1–3, contractions split off. It uses possessive quantifiers (`++`),
hence the `regex` module.

**Encoding** ([core.py](src/bpe_forge/core.py)). Within a chunk, start from bytes and repeatedly
merge the adjacent pair whose concatenation has the lowest rank, leftmost on ties. The naive loop
rescans every pair after each merge: O(n²), which is pathological on a 10k-space chunk. Here pairs
sit in a min-heap keyed by `(rank, position)` over a linked list of parts, with lazy invalidation
of stale entries, so a chunk costs O(n log n). A Hypothesis test checks the heap version against
the naive rule on random vocabularies.

**Training** ([train.py](src/bpe_forge/train.py)). Count *unique* chunks once; then repeatedly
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

```
uv sync --group dev
uv run pytest                                  # unit tests, offline
BPE_FORGE_PARITY=1 uv run pytest -m parity     # tiktoken parity (downloads ~10 MB once)
uv run ruff check .
```

## License

MIT. The pre-tokenization patterns and the published vocabularies' URLs and hashes come from
tiktoken (MIT, © OpenAI).
