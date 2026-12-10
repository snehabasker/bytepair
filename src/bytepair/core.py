"""The BPE merge loop: turn one pre-tokenized piece (bytes) into token ids.

Rule (same as tiktoken): start from single bytes; repeatedly merge the adjacent pair whose
concatenation has the *lowest rank* in the vocabulary, taking the leftmost pair on ties; stop when
no adjacent concatenation is in the vocabulary.

A naive implementation rescans all pairs after every merge: O(n^2) per piece, which is
pathological for long pieces such as a run of 10k spaces. Here pairs live in a min-heap keyed by
(rank, start) over a doubly linked list of parts, so a piece costs O(n log n). Heap entries are
invalidated lazily: an entry records the exact span it was computed for and is skipped if that
span no longer exists.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping


def byte_pair_merge(piece: bytes, ranks: Mapping[bytes, int]) -> list[bytes]:
    """Split `piece` into the parts the BPE rule produces (each part is a vocabulary entry)."""
    n = len(piece)
    if n <= 1:
        return [piece] if n else []

    # Part i covers piece[i:end[i]]; parts are linked by nxt/prv; dead parts have end[i] == -1.
    end = list(range(1, n + 1))
    nxt = list(range(1, n + 1))  # n = sentinel "no next"
    prv = list(range(-1, n - 1))
    heap: list[tuple[int, int, int, int]] = []

    def push(i: int) -> None:
        j = nxt[i]
        if j >= n:
            return
        rank = ranks.get(piece[i : end[j]])
        if rank is not None:
            heapq.heappush(heap, (rank, i, j, end[j]))

    for i in range(n - 1):
        push(i)

    while heap:
        _, i, j, j_end = heapq.heappop(heap)
        if end[i] == -1 or nxt[i] != j or end[j] != j_end:
            continue  # stale: one side was merged since this entry was pushed
        # merge j into i
        end[i] = end[j]
        end[j] = -1
        nxt[i] = nxt[j]
        if nxt[j] < n:
            prv[nxt[j]] = i
        if prv[i] >= 0:
            push(prv[i])
        push(i)

    parts: list[bytes] = []
    i = 0
    while i < n:
        parts.append(piece[i : end[i]])
        i = nxt[i]
    return parts


def byte_pair_encode(piece: bytes, ranks: Mapping[bytes, int]) -> list[int]:
    """Token ids for one piece. Raises KeyError if a single byte is missing from `ranks`."""
    rank = ranks.get(piece)
    if rank is not None:
        return [rank]
    return [ranks[part] for part in byte_pair_merge(piece, ranks)]
