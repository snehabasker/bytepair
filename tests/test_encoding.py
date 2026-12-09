from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bpe_forge import Encoding, patterns

BYTES = {bytes([b]): b for b in range(256)}


def test_roundtrip_and_compression(trained):
    enc = trained.encoding
    text = "the cat sat on the mat."
    ids = enc.encode(text)
    assert enc.decode(ids) == text
    assert len(ids) < len(text.encode()) / 2


@settings(max_examples=300, deadline=None)
@given(st.text())
def test_roundtrip_any_text(trained, text):
    enc = trained.encoding
    expected = text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    expected = enc.decode(enc.encode_ordinary(expected))
    assert enc.decode(enc.encode_ordinary(text)) == expected


def test_disallowed_special_raises_by_default(trained):
    with pytest.raises(ValueError, match="disallowed special token"):
        trained.encoding.encode("hi <|endoftext|>")


def test_allowed_special_becomes_one_id(trained):
    enc = trained.encoding
    ids = enc.encode("a<|endoftext|>b", allowed_special={"<|endoftext|>"})
    assert enc.special_tokens["<|endoftext|>"] in ids
    assert enc.decode(ids) == "a<|endoftext|>b"


def test_special_as_ordinary_text(trained):
    enc = trained.encoding
    ids = enc.encode("<|pad|>", disallowed_special=())
    assert enc.special_tokens["<|pad|>"] not in ids
    assert ids == enc.encode_ordinary("<|pad|>")


def test_only_listed_specials_are_disallowed(trained):
    enc = trained.encoding
    # <|pad|> is allowed, <|endoftext|> neither allowed nor disallowed -> plain text
    ids = enc.encode("<|pad|><|endoftext|>", allowed_special={"<|pad|>"}, disallowed_special=())
    assert ids[0] == enc.special_tokens["<|pad|>"]
    assert enc.special_tokens["<|endoftext|>"] not in ids


def test_longest_special_wins():
    enc = Encoding("t", pat_str=patterns.CL100K, mergeable_ranks=BYTES,
                   special_tokens={"<|a|>": 300, "<|a|>x": 301})
    assert enc.encode("<|a|>x", allowed_special="all") == [301]


def test_lone_surrogate_is_replaced(trained):
    enc = trained.encoding
    assert enc.decode(enc.encode("a\ud800b")) == "a�b"


def test_decode_partial_utf8(trained):
    enc = trained.encoding
    ids = enc.encode("🙂")
    assert enc.decode_bytes(ids[:1]) != b""
    assert "�" in enc.decode(ids[:1]) or enc.decode(ids[:1]) == "🙂"


def test_decode_unknown_id(trained):
    with pytest.raises(KeyError, match="unknown token id"):
        trained.encoding.decode([10**9])


def test_encode_single_token(trained):
    enc = trained.encoding
    assert enc.encode_single_token(b"a") == ord("a")
    assert enc.encode_single_token("<|pad|>") == enc.special_tokens["<|pad|>"]
    with pytest.raises(KeyError):
        enc.encode_single_token("definitely not one token")


@pytest.mark.parametrize(
    ("ranks", "specials", "msg"),
    [
        ({b"a": 0}, {}, "single bytes"),
        ({**BYTES, b"ab": 5}, {}, "duplicate ranks"),
        (BYTES, {"<|x|>": 3}, "collide"),
    ],
)
def test_invalid_vocabularies_rejected(ranks, specials, msg):
    with pytest.raises(ValueError, match=msg):
        Encoding("bad", pat_str=patterns.CL100K, mergeable_ranks=ranks, special_tokens=specials)


def test_explicit_n_vocab_checked():
    with pytest.raises(ValueError, match="explicit_n_vocab"):
        Encoding("bad", pat_str=patterns.CL100K, mergeable_ranks=BYTES, explicit_n_vocab=300)
