"""Differential tests: the Rust core must agree exactly with the Python reference."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bytepair import Encoding, _backend, patterns, train_bpe

from .conftest import CORPUS

pytestmark = pytest.mark.skipif(_backend._core is None, reason="Rust core not built")

BYTES = {bytes([b]): b for b in range(256)}
ALPHA = "ab c\n"
tokens = st.text(alphabet=ALPHA, min_size=2, max_size=6)


def pair_of(ranks, specials=None, pat=patterns.CL100K):
    return tuple(
        Encoding("t", pat_str=pat, mergeable_ranks=ranks, special_tokens=specials, backend=b)
        for b in ("rust", "python")
    )


@settings(max_examples=300, deadline=None)
@given(extra=st.lists(tokens, max_size=40, unique=True), text=st.text(alphabet=ALPHA, max_size=300),
       pat=st.sampled_from([patterns.R50K, patterns.CL100K, patterns.O200K]))
def test_encode_random_vocab(extra, text, pat):
    ranks = dict(BYTES)
    for t in extra:
        ranks.setdefault(t.encode(), len(ranks))
    rust, py = pair_of(ranks, pat=pat)
    assert rust.encode_ordinary(text) == py.encode_ordinary(text)


def test_long_piece_takes_heap_path():
    ranks = {**BYTES, b"  ": 256, b"    ": 257, b"ab": 258, b"abab": 259}
    rust, py = pair_of(ranks)
    for text in [" " * 5000 + "x", "ab" * 3000, "\n" * 400, "x" + " " * 129]:
        assert rust.encode_ordinary(text) == py.encode_ordinary(text)


@pytest.fixture(scope="module")
def trained_pair():
    kw = dict(special_tokens=["<|endoftext|>", "<|a|>", "<|a|>x"], min_frequency=2)
    return (train_bpe(CORPUS, 300, backend="rust", **kw),
            train_bpe(CORPUS, 300, backend="python", **kw))


def test_training_identical(trained_pair):
    rust, py = trained_pair
    assert rust.merges == py.merges
    assert rust.encoding.mergeable_ranks == py.encoding.mergeable_ranks
    assert rust.encoding.special_tokens == py.encoding.special_tokens
    assert rust.stopped_because == py.stopped_because


@settings(max_examples=60, deadline=None)
@given(texts=st.lists(st.text(alphabet="aab bc\n'1é🙂", max_size=60), min_size=1, max_size=8),
       vocab_size=st.integers(256, 330), min_frequency=st.integers(1, 3))
def test_training_identical_random(texts, vocab_size, min_frequency):
    r = train_bpe(texts, vocab_size, min_frequency=min_frequency, backend="rust")
    p = train_bpe(texts, vocab_size, min_frequency=min_frequency, backend="python")
    assert (r.merges, r.stopped_because) == (p.merges, p.stopped_because)
    assert r.encoding.mergeable_ranks == p.encoding.mergeable_ranks


@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(text=st.text(max_size=120)
       | st.lists(st.sampled_from(["<|a|>", "<|a|>x", "<|endoftext|>", "the cat", " \n"]))
       .map("".join))
def test_special_modes_identical(trained_pair, text):
    rust_enc = trained_pair[0].encoding
    py_enc = Encoding("t", pat_str=rust_enc.pat_str, mergeable_ranks=rust_enc.mergeable_ranks,
                      special_tokens=rust_enc.special_tokens, backend="python")
    for kw in [dict(allowed_special="all"), dict(allowed_special={"<|a|>"}, disallowed_special=()),
               dict(disallowed_special=())]:
        assert rust_enc.encode(text, **kw) == py_enc.encode(text, **kw), kw
    ids = py_enc.encode(text, allowed_special="all")
    assert rust_enc.decode_bytes(ids) == py_enc.decode_bytes(ids)


def test_batch_matches_single(trained_pair):
    enc = trained_pair[0].encoding
    texts = ["the cat", "", "a\ud800b", "Grüße"]
    assert enc.encode_ordinary_batch(texts) == [enc.encode_ordinary(t) for t in texts]


@pytest.mark.parametrize("bad", [[10**6], [-1], [2**40]])
def test_decode_errors_identical(trained_pair, bad):
    for res in trained_pair:
        with pytest.raises(KeyError, match="unknown token id"):
            res.encoding.decode_bytes(bad)


def test_errors_match_reference():
    with pytest.raises(ValueError, match="single byte"):
        _backend.core().CoreBPE({b"a": 0}, {}, patterns.CL100K)
    with pytest.raises(ValueError):
        _backend.core().CoreBPE(BYTES, {}, "(")
    with pytest.raises(ValueError, match="progress"):
        train_bpe(["x"], 300, backend="rust", progress=print)
