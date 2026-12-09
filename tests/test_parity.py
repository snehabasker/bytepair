"""Byte-exact parity with tiktoken on the published vocabularies.

Opt-in (downloads the rank files once): BPE_FORGE_PARITY=1 pytest -m parity
"""

from __future__ import annotations

import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(os.environ.get("BPE_FORGE_PARITY") != "1", reason="set BPE_FORGE_PARITY=1"),
]
tiktoken = pytest.importorskip("tiktoken")

from bpe_forge import get_encoding  # noqa: E402

NAMES = ["r50k_base", "p50k_base", "cl100k_base", "o200k_base"]

EDGE_CASES = [
    "",
    "hello world",
    "Hello, World! It's   a test\n\n\n  with    whitespace\t\t\n",
    " " * 10_000,
    "\n" * 500 + "x",
    "1234567890 12345678901234567890 3.14159 1e-9 0x1F",
    "I'm you're we've they'll she'd IT'S WE'VE",
    "def f(x):\n    return x**2  # comment\n\tif x != None: pass\r\n",
    "Grüße aus München — naïve café, déjà vu, ﬁ ligature",
    "東京都 中华人民共和国 日本語のテキスト 한국어 텍스트",
    "مرحبا بالعالم שלום עולם नमस्ते दुनिया",
    "🙂🙃 👩‍👩‍👧‍👦 🇳🇱🇮🇳 🏳️‍🌈 é ä́",
    "​‍﻿ zero width   nbsp   line sep",
    "<|endoftext|> appears as text",
    "a" * 5000,
    "".join(chr(c) for c in range(32, 0x2FF)),
    "https://example.com/path?q=1&r=two#frag user@host.org",
    "SELECT * FROM t WHERE x='y'; -- sql",
]


@pytest.fixture(scope="module", params=NAMES)
def pair(request):
    return get_encoding(request.param), tiktoken.get_encoding(request.param)


def test_same_vocabulary(pair):
    ours, theirs = pair
    assert ours.mergeable_ranks == theirs._mergeable_ranks
    assert ours.special_tokens == theirs._special_tokens
    assert ours.n_vocab == theirs.n_vocab


@pytest.mark.parametrize("text", EDGE_CASES)
def test_edge_cases(pair, text):
    ours, theirs = pair
    assert ours.encode_ordinary(text) == theirs.encode_ordinary(text)
    assert ours.encode(text, disallowed_special=()) == theirs.encode(text, disallowed_special=())
    assert ours.encode(text, allowed_special="all") == theirs.encode(text, allowed_special="all")


@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(text=st.text(max_size=200))
def test_random_text(pair, text):
    ours, theirs = pair
    assert ours.encode_ordinary(text) == theirs.encode_ordinary(text)


def test_lone_surrogate(pair):
    ours, theirs = pair
    assert ours.encode("a\ud800b") == theirs.encode("a\ud800b")
