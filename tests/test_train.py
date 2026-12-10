from __future__ import annotations

import pytest

from bytepair import patterns, train_bpe
from bytepair.train import _merge_word, _train_from_counts, count_chunks

from .conftest import CORPUS


def test_vocab_size_includes_specials(trained):
    enc = trained.encoding
    assert enc.n_vocab == 300
    assert sorted(enc.special_tokens.values()) == [298, 299]
    assert trained.stopped_because == "vocab_size reached"


def test_first_merge_is_most_frequent_pair():
    res = train_bpe(["aaab aaab aaab xy"], 257, min_frequency=1)
    assert res.merges[0] == (b"a", b"a")


def test_tie_break_is_lexicographic_and_order_independent():
    a = train_bpe(["xy ab", "ab xy"], 258, min_frequency=1)
    b = train_bpe(["ab xy", "xy ab"], 258, min_frequency=1)
    assert a.merges == b.merges
    # (a,b) and (x,y) both occur twice; the lexicographically smaller pair goes first
    assert a.merges[:2] == [(b"a", b"b"), (b"x", b"y")]


def test_deterministic(trained):
    again = train_bpe(CORPUS, 300, special_tokens=["<|endoftext|>", "<|pad|>"])
    assert again.merges == trained.merges
    assert again.encoding.mergeable_ranks == trained.encoding.mergeable_ranks


def test_merges_never_cross_pretokenizer_boundaries(trained):
    chunks = list(count_chunks(CORPUS, patterns.CL100K))
    for tok in trained.encoding.mergeable_ranks:
        if len(tok) > 1:
            assert any(tok in c for c in chunks), tok


def test_min_frequency_stops_training():
    res = train_bpe(["ab cd"], 1000, min_frequency=2)
    assert res.merges == []
    assert "min_frequency" in res.stopped_because


def test_stops_when_no_pairs_left():
    res = train_bpe(["aa"], 1000, min_frequency=1)
    assert res.stopped_because == "no pairs left"
    assert b"aa" in res.encoding.mergeable_ranks


def test_duplicate_merge_result_reuses_token():
    # Both ("ab","c") and ("a","bc") can produce b"abc"; ranks must stay a bijection.
    counts = {b"abx": 10, b"bcy": 9, b"abc": 5}
    res = _train_from_counts(counts, 270, patterns.CL100K, [], 1, "t", None)
    ranks = res.encoding.mergeable_ranks
    assert len(set(ranks.values())) == len(ranks)
    assert sorted(ranks.values()) == list(range(len(ranks)))


def test_encoding_trained_text_compresses(trained):
    enc = trained.encoding
    text = CORPUS[0]
    assert len(enc.encode(text)) < len(text) / 2


def test_merge_word_non_overlapping():
    assert _merge_word([1, 1, 1], 1, 1, 9) == [9, 1]
    w = [1, 2]
    assert _merge_word(w, 3, 4, 9) is w


@pytest.mark.parametrize(("size", "specials"), [(255, []), (257, ["a", "b"])])
def test_too_small_vocab_rejected(size, specials):
    with pytest.raises(ValueError, match="vocab_size"):
        train_bpe(["x"], size, special_tokens=specials)


def test_progress_callback_called():
    seen = []
    train_bpe(["aaaa bbbb"] * 3, 258, progress=lambda n, tok, c: seen.append((n, tok, c)),
              backend="python")
    assert [n for n, _, _ in seen] == [257, 258]
