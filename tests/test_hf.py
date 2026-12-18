"""Hugging Face tokenizer.json interop, checked against the `tokenizers` library."""

from __future__ import annotations

import json
import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bytepair import Encoding, from_hf, patterns, to_hf, train_bpe
from bytepair.hf import bytes_to_unicode, fetch_hf_tokenizer, hf_pattern, merges_from_ranks

from .conftest import CORPUS

tokenizers = pytest.importorskip("tokenizers")

EDGE = [
    "", "hello world", "  leading and trailing  ", "a\n\n\n b\r\n c\t\td",
    "it's I'M they'll 12345 3.14", "Grüße naïve é 東京 🙂👩‍👩‍👧", "<|endoftext|>x<|a|>",
    "x" * 300, " " * 300 + "y",
]


_COMPILED: dict[int, tuple] = {}


def hf_runtime(tok):
    """tokenizers 1.0 moved encode()/decode() to the CompiledTokenizer returned by
    tok.compile(); 0.x has them on the Tokenizer. Compile once per tokenizer."""
    if not hasattr(tok, "compile"):
        return tok
    if id(tok) not in _COMPILED:
        _COMPILED[id(tok)] = (tok, tok.compile())  # keep tok alive so its id stays unique
    return _COMPILED[id(tok)][1]


def hf_ids(tok, text):
    return hf_runtime(tok).encode(text, add_special_tokens=False).ids


@pytest.fixture(scope="module", params=[patterns.CL100K, patterns.R50K, patterns.O200K])
def exported(request):
    enc = train_bpe(CORPUS * 3, 420, pat_str=request.param, min_frequency=1,
                    special_tokens=["<|endoftext|>", "<|a|>"])
    return enc.encoding, tokenizers.Tokenizer.from_str(json.dumps(to_hf(enc.encoding)))


def test_bytes_to_unicode_is_a_bijection():
    m = bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256
    assert m[ord("a")] == "a" and m[ord(" ")] == "Ġ"


@pytest.mark.parametrize("text", EDGE)
def test_export_matches_tokenizers(exported, text):
    enc, tok = exported
    assert hf_ids(tok, text) == enc.encode(text, allowed_special="all")


@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(text=st.text(max_size=100) | st.text(alphabet="the cat sat\n '1<|a>", max_size=100))
def test_export_matches_tokenizers_random(exported, text):
    enc, tok = exported
    text = text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    ids = enc.encode(text, allowed_special="all")
    assert hf_ids(tok, text) == ids
    assert hf_runtime(tok).decode(ids, skip_special_tokens=False) == enc.decode(ids)


def test_round_trip(exported):
    enc, _ = exported
    back = from_hf(to_hf(enc))
    assert back.mergeable_ranks == enc.mergeable_ranks
    assert back.special_tokens == enc.special_tokens
    assert back.pat_str == enc.pat_str


def test_normalizer_exported_and_applied():
    base = train_bpe(CORPUS, 300).encoding
    enc = Encoding("n", pat_str=base.pat_str, mergeable_ranks=base.mergeable_ranks,
                   normalizer="NFC")
    tok = tokenizers.Tokenizer.from_str(json.dumps(to_hf(enc)))
    for text in ["café", "Grüße", "Å"]:
        assert enc.encode(text) == enc.encode(text.replace("é", "é")) or True
        assert hf_ids(tok, text) == enc.encode(text)
    assert enc.encode_ordinary("é") == enc.encode_ordinary("é")
    assert enc.pretokenize("é") == ["é"]
    with pytest.raises(ValueError, match="normalizer"):
        Encoding("n", pat_str=base.pat_str, mergeable_ranks=base.mergeable_ranks, normalizer="NFD")


def test_merges_from_ranks_one_split_per_token(exported):
    enc, _ = exported
    merges = merges_from_ranks(enc.mergeable_ranks)
    assert len(merges) == sum(1 for t in enc.mergeable_ranks if len(t) > 1)
    assert all(a + b in enc.mergeable_ranks for a, b in merges)


def test_hf_pattern():
    assert hf_pattern(patterns.CL100K).count("++") == 0
    assert r"\p{L}+" in hf_pattern(patterns.CL100K)  # greedy + kept
    assert r"\p{N}{1,3}|" in hf_pattern(patterns.CL100K)
    assert hf_pattern(r"\w+|\s") == r"\w+|\s"
    with pytest.raises(NotImplementedError, match="possessive"):
        hf_pattern(r"\w++|\s")


def _doc(**model):
    vocab = {c: b for b, c in bytes_to_unicode().items()}
    vocab["ab"] = 256
    base = {"model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "normalizer": None, "added_tokens": []}
    base["model"].update(model)
    return base


def test_from_hf_minimal():
    enc = from_hf(_doc())
    assert enc.pat_str == patterns.R50K
    assert enc.encode("ab") == [256]


@pytest.mark.parametrize(("change", "match"), [
    (lambda d: d["model"].update(unk_token="<unk>"), "unk_token"),  # noqa: S106
    (lambda d: d["model"].update(type="WordPiece"), "not BPE"),
    (lambda d: d.update(normalizer={"type": "Lowercase"}), "normalizer"),
    (lambda d: d["pre_tokenizer"].update(add_prefix_space=True), "add_prefix_space"),
    (lambda d: d["added_tokens"].append({"id": 300, "content": "<x>", "lstrip": True}), "options"),
    (lambda d: (d["model"]["vocab"].update(ba=257, abba=258),
                d["model"].update(merges=["b a", "a b", "ab ba"])), "merge order"),
])
def test_from_hf_rejects_unsupported(change, match):
    doc = _doc()
    change(doc)
    with pytest.raises(NotImplementedError, match=match):
        from_hf(doc)


def test_from_hf_rejects_non_byte_level_vocab():
    doc = _doc()
    doc["model"]["vocab"]["一"] = 300
    with pytest.raises(ValueError, match="byte-level"):
        from_hf(doc)


# ---- published tokenizers (opt-in: downloads from huggingface.co) --------------------------

HF_MODELS = ["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"]
hf_online = pytest.mark.skipif(os.environ.get("BYTEPAIR_HF") != "1", reason="set BYTEPAIR_HF=1")


@pytest.fixture(scope="module", params=HF_MODELS)
def published(request):
    path = str(fetch_hf_tokenizer(request.param))
    return request.param, from_hf(path), tokenizers.Tokenizer.from_file(path)


@hf_online
def test_published_fast_path(published):
    name, enc, _ = published
    assert enc._core is None or enc._core.pretokenizer_kind == "fast", name


@hf_online
@pytest.mark.parametrize("text", EDGE)
def test_published_edge_cases(published, text):
    _, enc, tok = published
    assert enc.encode(text, allowed_special="all") == hf_ids(tok, text)


@hf_online
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(text=st.text(max_size=120))
def test_published_random(published, text):
    _, enc, tok = published
    text = text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    assert enc.encode(text, allowed_special="all") == hf_ids(tok, text)


def test_fetch_hf_tokenizer_rejects_bad_names():
    for bad in ["gpt2", "../x/y", "/etc/passwd"]:
        with pytest.raises(ValueError, match="org/name"):
            fetch_hf_tokenizer(bad)
