"""Train a byte-level BPE vocabulary.

1. Pre-tokenize the corpus with the encoding's regex and count *distinct* chunks: training cost
   then scales with the number of unique chunks, not corpus size.
2. Start from the 256 single bytes (ranks 0..255), so any input is encodable: no <unk>.
3. Repeat: merge the most frequent adjacent pair (weighted by chunk frequency) into a new token.

Each merge only touches the chunks that contain the pair, so we keep
    pair_counts: pair -> weighted count       where: pair -> ids of chunks containing it
and a max-heap of pair counts with lazy deletion (an entry is stale if its count no longer
matches). A naive trainer recounts every pair after every merge: O(merges x corpus).

Tie-break (documented because it decides the vocabulary): highest count, then the
lexicographically smallest (left bytes, right bytes). This makes training deterministic and
independent of corpus order or hash seeds.

Two different pairs can concatenate to the same bytes (("ab","c") and ("a","bc")). The second
one reuses the existing token instead of creating a duplicate rank: the rank table must be a
bijection for decoding to work.
"""

from __future__ import annotations

import heapq
import itertools
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import regex

from . import _backend, patterns
from ._backend import Backend
from .encoding import Encoding

Pair = tuple[int, int]


@dataclass
class TrainResult:
    encoding: Encoding
    merges: list[tuple[bytes, bytes]] = field(default_factory=list)
    stopped_because: str = ""


def count_chunks(texts: Iterable[str], pat_str: str) -> Counter[bytes]:
    pat = regex.compile(pat_str)
    counts: Counter[bytes] = Counter()
    for text in texts:
        for m in pat.finditer(text):
            counts[m.group().encode("utf-8")] += 1
    return counts


def train_bpe(
    texts: Iterable[str],
    vocab_size: int,
    *,
    pat_str: str = patterns.CL100K,
    special_tokens: Iterable[str] = (),
    min_frequency: int = 2,
    name: str = "trained",
    progress: Callable[[int, bytes, int], None] | None = None,
    backend: Backend | None = None,
    num_threads: int | None = None,
) -> TrainResult:
    """Learn merges until `vocab_size` (including special tokens) is reached, or until no pair
    occurs at least `min_frequency` times.

    The Rust backend (default when built) materializes `texts` as a list; it produces the same
    vocabulary as the Python reference, and pre-tokenizes in parallel (`num_threads=None`: one
    thread per core). `progress` is only supported by the Python backend."""
    special_tokens = list(dict.fromkeys(special_tokens))
    if vocab_size < 256 + len(special_tokens):
        raise ValueError(f"vocab_size must be >= 256 + {len(special_tokens)} special tokens")
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")
    backend = _backend.resolve(backend)
    if backend == "rust" and progress is not None:
        raise ValueError("progress callbacks need backend='python'")
    if backend == "rust":
        target = vocab_size - len(special_tokens)
        vocab, merges, stopped = _backend.core().train(
            list(texts), target, pat_str, min_frequency, num_threads
        )
        ranks = {tok: i for i, tok in enumerate(vocab)}
        specials = {tok: len(vocab) + i for i, tok in enumerate(special_tokens)}
        enc = Encoding(name, pat_str=pat_str, mergeable_ranks=ranks, special_tokens=specials,
                       backend="rust")
        return TrainResult(enc, list(merges), stopped)
    return _train_from_counts(
        count_chunks(texts, pat_str), vocab_size, pat_str, special_tokens, min_frequency, name,
        progress,
    )


def _train_from_counts(
    chunk_counts: Mapping[bytes, int],
    vocab_size: int,
    pat_str: str,
    special_tokens: list[str],
    min_frequency: int,
    name: str,
    progress: Callable[[int, bytes, int], None] | None,
) -> TrainResult:
    vocab: list[bytes] = [bytes([b]) for b in range(256)]  # id -> bytes
    ranks: dict[bytes, int] = {b: i for i, b in enumerate(vocab)}
    target = vocab_size - len(special_tokens)

    words: list[list[int]] = [list(chunk) for chunk in chunk_counts]
    freqs: list[int] = list(chunk_counts.values())
    pair_counts: dict[Pair, int] = defaultdict(int)
    where: dict[Pair, set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        for pair in itertools.pairwise(w):
            pair_counts[pair] += freqs[wi]
            where[pair].add(wi)

    heap: list[tuple[int, bytes, bytes, Pair]] = []

    def push(pair: Pair) -> None:
        c = pair_counts.get(pair, 0)
        if c > 0:
            heapq.heappush(heap, (-c, vocab[pair[0]], vocab[pair[1]], pair))

    for pair in pair_counts:
        push(pair)

    merges: list[tuple[bytes, bytes]] = []
    stopped = "vocab_size reached"
    while len(vocab) < target:
        best: Pair | None = None
        while heap:
            neg, _, _, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) == -neg:
                best = pair
                break
        if best is None:
            stopped = "no pairs left"
            break
        count = pair_counts[best]
        if count < min_frequency:
            stopped = f"best pair count {count} < min_frequency"
            break

        a, b = best
        merged = vocab[a] + vocab[b]
        new_id = ranks.get(merged)
        if new_id is None:
            new_id = len(vocab)
            vocab.append(merged)
            ranks[merged] = new_id
        merges.append((vocab[a], vocab[b]))
        if progress:
            progress(len(vocab), merged, count)

        changed: set[Pair] = set()
        for wi in list(where.pop(best, ())):
            old = words[wi]
            new = _merge_word(old, a, b, new_id)
            if new is old:
                continue
            f = freqs[wi]
            for pair in itertools.pairwise(old):
                pair_counts[pair] -= f
                changed.add(pair)
            for pair in itertools.pairwise(new):
                pair_counts[pair] += f
                changed.add(pair)
            new_pairs = set(itertools.pairwise(new))
            for pair in set(itertools.pairwise(old)) - new_pairs:
                where[pair].discard(wi)
            for pair in new_pairs:
                where[pair].add(wi)
            words[wi] = new
        pair_counts.pop(best, None)
        for pair in changed:
            if pair_counts.get(pair, 0) <= 0:
                pair_counts.pop(pair, None)
                where.pop(pair, None)
            else:
                push(pair)

    specials = {tok: len(vocab) + i for i, tok in enumerate(special_tokens)}
    enc = Encoding(name, pat_str=pat_str, mergeable_ranks=ranks, special_tokens=specials,
                   backend="python")
    return TrainResult(enc, merges, stopped)


def _merge_word(w: list[int], a: int, b: int, new_id: int) -> list[int]:
    """Replace non-overlapping (a, b) left to right. Returns `w` itself if nothing changed."""
    out: list[int] = []
    i, n, hit = 0, len(w), False
    while i < n:
        if i + 1 < n and w[i] == a and w[i + 1] == b:
            out.append(new_id)
            i += 2
            hit = True
        else:
            out.append(w[i])
            i += 1
    return out if hit else w
