"""Differential tests: the Rust core must agree exactly with the Python reference."""

from __future__ import annotations

import os
import unicodedata

import pytest
import regex
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bytepair import Encoding, _backend, patterns, train_bpe

from .conftest import CORPUS

pytestmark = pytest.mark.skipif(_backend._core is None, reason="Rust core not built")

BYTES = {bytes([b]): b for b in range(256)}
ALPHA = "ab c\n\r\t\u00a0'S1!é"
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


PATTERNS = [patterns.R50K, patterns.CL100K, patterns.O200K]
WS_HEAVY = st.text(alphabet=" \t\n\r\u00a0\u3000\u2028xÉ1'.s", max_size=80)


def _assigned_long_ago(text: str) -> bool:
    """Characters assigned in this Python's (older) Unicode database. Letter/number classes of
    newly added code points differ between the `regex` module's Unicode version and the Rust
    `regex-syntax` tables that tiktoken also uses (see docs/unicode-versions.md)."""
    return all(unicodedata.category(c) != "Cn" for c in text)


@settings(max_examples=1500, deadline=None)
@given(text=st.text(max_size=80) | WS_HEAVY, pat=st.sampled_from(PATTERNS))
def test_fast_pretokenizer_matches_fancy(text, pat):
    """Same Unicode tables on both sides, so this must hold for every string."""
    text = text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    core = _backend.core()
    assert core.pretokenize(pat, text) == core.pretokenize(pat, text, fancy=True)


@settings(max_examples=1500, deadline=None)
@given(text=(st.text(max_size=80) | WS_HEAVY).filter(_assigned_long_ago),
       pat=st.sampled_from(PATTERNS))
def test_fast_pretokenizer_matches_python_regex(text, pat):
    text = text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    assert _backend.core().pretokenize(pat, text) == regex.findall(pat, text)


def test_unicode_version_skew_follows_tiktoken():
    """Regression: U+323B0 is a letter to the `regex` module's newer Unicode data but not to
    regex-syntax. The Rust core must side with tiktoken (same tables)."""
    tiktoken = pytest.importorskip("tiktoken")
    text = "a\U000323b0 :\U000323b0"
    rust = _backend.core().pretokenize(patterns.R50K, text)
    assert rust == ["a", "\U000323b0", " :\U000323b0"]
    if os.environ.get("BYTEPAIR_PARITY") == "1":
        from bytepair import get_encoding
        for name in ["r50k_base", "cl100k_base", "o200k_base"]:
            assert (get_encoding(name, backend="rust").encode_ordinary(text)
                    == tiktoken.get_encoding(name).encode_ordinary(text))


@pytest.mark.parametrize("pat", PATTERNS)
def test_known_patterns_take_fast_path(pat):
    # the Rust copies of the patterns must equal the Python ones, or the fast path is skipped
    assert _backend.core().CoreBPE(BYTES, {}, pat).pretokenizer_kind == "fast"


def test_unknown_pattern_falls_back_to_fancy():
    pat = r"\w+(?=\s)|\s+|\W"
    core = _backend.core().CoreBPE(BYTES, {}, pat)
    assert core.pretokenizer_kind == "fancy"
    rust, py = pair_of(BYTES, pat=pat)
    assert rust.encode_ordinary("ab cd  e!") == py.encode_ordinary("ab cd  e!")


@pytest.mark.parametrize("num_threads", [None, 1, 4])
def test_encode_batch_matches_encode(trained_pair, num_threads):
    enc = trained_pair[0].encoding
    texts = [t + "<|a|>" for t in CORPUS[:40]] + ["", "a\ud800b"]
    expected = [enc.encode(t, allowed_special="all") for t in texts]
    assert enc.encode_batch(texts, allowed_special="all", num_threads=num_threads) == expected
    assert enc.encode_ordinary_batch(texts, num_threads=num_threads) == [
        enc.encode_ordinary(t) for t in texts]


def test_encode_batch_checks_disallowed(trained_pair):
    enc = trained_pair[0].encoding
    with pytest.raises(ValueError, match="disallowed special token"):
        enc.encode_batch(["fine", "not <|endoftext|> fine"])
    with pytest.raises(ValueError, match="num_threads"):
        enc.encode_ordinary_batch(["x"], num_threads=0)


def test_python_backend_batch_matches(trained_pair):
    rust_enc = trained_pair[0].encoding
    py_enc = Encoding("t", pat_str=rust_enc.pat_str, mergeable_ranks=rust_enc.mergeable_ranks,
                      special_tokens=rust_enc.special_tokens, backend="python")
    texts = CORPUS[:10]
    assert py_enc.encode_batch(texts) == rust_enc.encode_batch(texts)
    assert py_enc.pretokenize("a  b\n") == rust_enc.pretokenize("a  b\n") == ["a", " ", " b", "\n"]


def test_training_thread_count_does_not_change_result():
    one = train_bpe(CORPUS, 300, backend="rust", num_threads=1)
    many = train_bpe(CORPUS, 300, backend="rust", num_threads=8)
    assert one.merges == many.merges
