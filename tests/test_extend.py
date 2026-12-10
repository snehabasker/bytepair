from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bytepair import _backend, extend_bpe, train_bpe

from .conftest import CORPUS

DOMAIN = [
    "always @(posedge clk) begin if (rst) q <= 1'b0; else q <= d; end",
    "module fifo #(parameter WIDTH = 8) (input wire clk, input wire rst_n, output reg [7:0] q);",
    "assign sum = a + b; assign carry = (a & b) | (cin & (a ^ b));",
] * 30
BACKENDS = ["python"] + (["rust"] if _backend._core is not None else [])


@pytest.fixture(scope="module")
def base():
    return train_bpe(CORPUS, 300, special_tokens=["<|endoftext|>", "<|pad|>"],
                     backend="python").encoding


@pytest.fixture(scope="module", params=BACKENDS)
def extended(request, base):
    return extend_bpe(base, DOMAIN, 60, backend=request.param)


def test_base_ids_kept_and_new_ids_after_specials(base, extended):
    enc = extended.encoding
    assert all(enc.mergeable_ranks[t] == r for t, r in base.mergeable_ranks.items())
    new = {t: r for t, r in enc.mergeable_ranks.items() if t not in base.mergeable_ranks}
    assert len(new) == 60 and extended.stopped_because == "vocab_size reached"
    assert sorted(new.values()) == list(range(base.max_token_value + 1,
                                              base.max_token_value + 61))
    assert enc.special_tokens == base.special_tokens


def test_domain_text_gets_shorter(base, extended):
    text = DOMAIN[0]
    assert len(extended.encoding.encode(text)) < len(base.encode(text))
    assert extended.encoding.decode(extended.encoding.encode(text)) == text


@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(text=st.text(max_size=120) | st.sampled_from(DOMAIN + CORPUS))
def test_never_more_tokens_than_base(base, extended, text):
    ext = extended.encoding
    ours, theirs = ext.encode_ordinary(text), base.encode_ordinary(text)
    assert len(ours) <= len(theirs)
    assert ext.decode_bytes(ours) == base.decode_bytes(theirs)


def test_zero_new_tokens_is_identity(base):
    ext = extend_bpe(base, DOMAIN, 0).encoding
    assert ext.mergeable_ranks == base.mergeable_ranks
    assert ext.encode_ordinary(DOMAIN[0]) == base.encode_ordinary(DOMAIN[0])


def test_backends_identical(base):
    if len(BACKENDS) < 2:
        pytest.skip("Rust core not built")
    r = extend_bpe(base, DOMAIN, 60, backend="rust")
    p = extend_bpe(base, DOMAIN, 60, backend="python")
    assert r.merges == p.merges and r.stopped_because == p.stopped_because
    assert r.encoding.mergeable_ranks == p.encoding.mergeable_ranks


@pytest.mark.skipif(_backend._core is None, reason="Rust core not built")
@settings(max_examples=60, deadline=None)
@given(texts=st.lists(st.text(alphabet="ab cé\n'1🙂", max_size=50), min_size=1, max_size=6),
       n_new=st.integers(0, 40), min_frequency=st.integers(1, 3))
def test_backends_identical_random(texts, n_new, min_frequency):
    base = train_bpe(["ab ab abc", "c c"], 260, min_frequency=1, backend="python",
                     special_tokens=["<s>"]).encoding
    r = extend_bpe(base, texts, n_new, min_frequency=min_frequency, backend="rust")
    p = extend_bpe(base, texts, n_new, min_frequency=min_frequency, backend="python")
    assert (r.merges, r.stopped_because) == (p.merges, p.stopped_because)
    assert r.encoding.mergeable_ranks == p.encoding.mergeable_ranks


def test_min_frequency_and_validation(base):
    res = extend_bpe(base, ["zq"], 10, min_frequency=2)
    assert "min_frequency" in res.stopped_because
    with pytest.raises(ValueError, match="n_new"):
        extend_bpe(base, DOMAIN, -1)
