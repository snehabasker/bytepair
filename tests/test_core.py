from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bpe_forge import byte_pair_encode, byte_pair_merge

BYTES = {bytes([b]): b for b in range(256)}


def naive_merge(piece: bytes, ranks: dict[bytes, int]) -> list[bytes]:
    """The textbook O(n^2) rule: merge the lowest-rank adjacent pair, leftmost on ties."""
    parts = [piece[i : i + 1] for i in range(len(piece))]
    while True:
        best = None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            return parts
        i = best[1]
        parts[i : i + 2] = [parts[i] + parts[i + 1]]


def ranks_with(*merged: bytes) -> dict[bytes, int]:
    r = dict(BYTES)
    for m in merged:
        r[m] = len(r)
    return r


def test_lowest_rank_wins_over_position():
    r = ranks_with(b"bc", b"ab")  # bc has the lower rank
    assert byte_pair_merge(b"abc", r) == [b"a", b"bc"]


def test_leftmost_wins_on_equal_rank():
    r = ranks_with(b"aa")
    assert byte_pair_merge(b"aaa", r) == [b"aa", b"a"]


def test_merges_cascade():
    r = ranks_with(b"ab", b"cd", b"abcd")
    assert byte_pair_merge(b"abcd", r) == [b"abcd"]


def test_unreachable_token_is_not_produced():
    # "abc" is in the vocab but neither "ab" nor "bc" is, so BPE can never build it
    r = ranks_with(b"abc")
    assert byte_pair_encode(b"abc", r) == [r[b"abc"]]  # whole-piece shortcut (as tiktoken)
    assert byte_pair_merge(b"xabc", r) == [b"x", b"a", b"b", b"c"]


def test_empty_and_single():
    assert byte_pair_merge(b"", BYTES) == []
    assert byte_pair_encode(b"z", BYTES) == [ord("z")]


def test_missing_byte_raises():
    r = dict(BYTES)
    del r[b"q"]
    with pytest.raises(KeyError):
        byte_pair_encode(b"aq", r)


def test_long_run_is_not_quadratic():
    r = ranks_with(b"  ", b"    ", b"        ")
    parts = byte_pair_merge(b" " * 20_001, r)
    assert b"".join(parts) == b" " * 20_001
    assert parts.count(b"        ") == 2_500


@settings(max_examples=400, deadline=None)
@given(
    piece=st.binary(min_size=0, max_size=40).map(lambda b: bytes(x % 4 + 97 for x in b)),
    extra=st.lists(st.binary(min_size=2, max_size=5).map(lambda b: bytes(x % 4 + 97 for x in b)),
                   max_size=25, unique=True),
)
def test_heap_merge_matches_naive_rule(piece, extra):
    r = ranks_with(*extra)
    assert byte_pair_merge(piece, r) == naive_merge(piece, r)
