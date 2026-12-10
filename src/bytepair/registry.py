"""Published OpenAI encodings: where their rank files live and how they are configured."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from . import patterns
from ._backend import Backend
from .encoding import Encoding
from .io import fetch, parse_tiktoken_bpe

_BLOB = "https://openaipublic.blob.core.windows.net/encodings"
ENDOFTEXT = "<|endoftext|>"
FIM_PREFIX = "<|fim_prefix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_SUFFIX = "<|fim_suffix|>"
ENDOFPROMPT = "<|endofprompt|>"


@dataclass(frozen=True)
class Spec:
    url: str
    sha256: str
    pat_str: str
    special_tokens: dict[str, int]
    explicit_n_vocab: int | None = None


SPECS: dict[str, Spec] = {
    "r50k_base": Spec(
        f"{_BLOB}/r50k_base.tiktoken",
        "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
        patterns.R50K, {ENDOFTEXT: 50256}, 50257,
    ),
    "p50k_base": Spec(
        f"{_BLOB}/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
        patterns.R50K, {ENDOFTEXT: 50256}, 50281,
    ),
    "cl100k_base": Spec(
        f"{_BLOB}/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        patterns.CL100K,
        {ENDOFTEXT: 100257, FIM_PREFIX: 100258, FIM_MIDDLE: 100259, FIM_SUFFIX: 100260,
         ENDOFPROMPT: 100276},
    ),
    "o200k_base": Spec(
        f"{_BLOB}/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        patterns.O200K, {ENDOFTEXT: 199999, ENDOFPROMPT: 200018},
    ),
}


def list_encoding_names() -> list[str]:
    return sorted(SPECS)


def get_encoding(name: str, backend: Backend | None = None) -> Encoding:
    """Load a published encoding (downloaded once, SHA-256 verified, then cached on disk)."""
    return _get_encoding(name, backend)


@cache
def _get_encoding(name: str, backend: Backend | None) -> Encoding:
    """Load a published encoding (downloaded once, SHA-256 verified, then cached on disk)."""
    try:
        spec = SPECS[name]
    except KeyError:
        raise ValueError(f"unknown encoding {name!r}; known: {list_encoding_names()}") from None
    ranks = parse_tiktoken_bpe(fetch(spec.url, spec.sha256))
    return Encoding(
        name,
        pat_str=spec.pat_str,
        mergeable_ranks=ranks,
        special_tokens=spec.special_tokens,
        explicit_n_vocab=spec.explicit_n_vocab,
        backend=backend,
    )
