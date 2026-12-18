"""Hugging Face `tokenizer.json` interop for byte-level BPE (GPT-2, Qwen2, ...).

`from_hf` loads one into an `Encoding`; `to_hf` / `save_hf` export an `Encoding` so the
`tokenizers` library produces the same ids. Both directions are checked against `tokenizers`
in tests/test_hf.py.

Two models of BPE meet here:
- tiktoken/bytepair: merge the adjacent pair whose *concatenation* has the lowest rank (= id),
  and take a whole pre-tokenized piece directly if it is in the vocabulary;
- HF: merge the adjacent pair with the lowest *merge-list* priority.
They agree when merge order matches id order, which `from_hf` checks. Exports list one merge
per token (its split under the lower-ranked tokens) and set `ignore_merges` so HF also takes
whole pieces directly.

HF semantics mapped onto `Encoding`:
- every `added_tokens` entry becomes a special token. HF always splits them out, so the HF
  equivalent of `tokenizer.encode(text, add_special_tokens=False)` (tokenizers 1.0:
  `tokenizer.compile().encode(...)`) is
  `enc.encode(text, allowed_special="all")`;
- an `NFC`/`NFKC` normalizer becomes `Encoding(normalizer=...)`.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from . import patterns
from ._backend import Backend
from .core import byte_pair_merge
from .encoding import Encoding
from .io import cache_dir

# The regex HF's ByteLevel pre-tokenizer applies when use_regex is true (GPT-2's pattern);
# tiktoken's R50K is the equivalent, faster form.
HF_BYTELEVEL_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
# possessive quantifiers: `?+`, `++`, `*+`, `{n,m}+` (a `+` after `\p{L}` is just greedy)
_POSSESSIVE = re.compile(r"(\?|\+|\*|\{\d+(?:,\d*)?\})\+")


@cache
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable character map used in byte-level vocab files."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapping = {b: chr(b) for b in printable}
    n = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


@cache
def _unicode_to_bytes() -> dict[str, int]:
    return {c: b for b, c in bytes_to_unicode().items()}


def _to_bytes(token: str) -> bytes:
    try:
        return bytes(_unicode_to_bytes()[c] for c in token)
    except KeyError as e:
        raise ValueError(f"token {token!r} is not byte-level encoded") from e


def _to_str(token: bytes) -> str:
    m = bytes_to_unicode()
    return "".join(m[b] for b in token)


def _load(source: str | os.PathLike[str] | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    text = str(source)
    if text.lstrip().startswith("{"):
        return json.loads(text)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _pattern(pre: Mapping[str, Any] | None) -> str:
    """The split regex of a byte-level pre-tokenizer."""
    if pre is None:
        raise NotImplementedError("tokenizer has no pre-tokenizer")
    steps = pre["pretokenizers"] if pre["type"] == "Sequence" else [pre]
    split = [s for s in steps if s["type"] == "Split"]
    byte_level = [s for s in steps if s["type"] == "ByteLevel"]
    if len(byte_level) != 1 or len(steps) != len(split) + 1 or len(split) > 1:
        raise NotImplementedError(f"unsupported pre-tokenizer: {json.dumps(pre)[:200]}")
    bl = byte_level[0]
    if bl.get("add_prefix_space"):
        raise NotImplementedError("ByteLevel add_prefix_space=true is not supported")
    if split:
        s = split[0]
        if s.get("behavior") != "Isolated" or s.get("invert") or "Regex" not in s["pattern"]:
            raise NotImplementedError(f"unsupported Split: {json.dumps(s)[:200]}")
        if bl.get("use_regex", True):
            raise NotImplementedError("Split followed by ByteLevel(use_regex=true)")
        pat = s["pattern"]["Regex"]
    else:
        if not bl.get("use_regex", True):
            raise NotImplementedError("ByteLevel without a regex splits nothing")
        pat = HF_BYTELEVEL_PATTERN
    # map HF spellings of known patterns (incl. our own exports) back to ours, so the Rust
    # fast path applies and round trips are exact
    known = {HF_BYTELEVEL_PATTERN: patterns.R50K}
    known.update({hf_pattern(p): p for p in (patterns.R50K, patterns.CL100K, patterns.O200K)})
    return known.get(pat, pat)


def from_hf(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    name: str = "hf",
    backend: Backend | None = None,
) -> Encoding:
    """Load a byte-level BPE `tokenizer.json` (path, JSON text, or parsed dict)."""
    data = _load(source)
    model = data["model"]
    if model.get("type", "BPE") != "BPE":
        raise NotImplementedError(f"model type {model.get('type')!r} is not BPE")
    for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"):
        if model.get(key):
            raise NotImplementedError(f"BPE option {key}={model[key]!r} is not supported")
    if model.get("byte_fallback"):
        raise NotImplementedError("byte_fallback BPE is not byte-level")

    normalizer = data.get("normalizer")
    norm = None
    if normalizer is not None:
        if normalizer.get("type") not in ("NFC", "NFKC"):
            raise NotImplementedError(f"unsupported normalizer: {json.dumps(normalizer)[:200]}")
        norm = normalizer["type"]

    specials: dict[str, int] = {}
    for t in data.get("added_tokens", []):
        if t.get("lstrip") or t.get("rstrip") or t.get("single_word"):
            raise NotImplementedError(f"added token options on {t['content']!r}")
        specials[t["content"]] = t["id"]
    special_ids = set(specials.values())

    ranks = {_to_bytes(tok): i for tok, i in model["vocab"].items() if i not in special_ids}
    last = -1
    for k, m in enumerate(model["merges"]):
        a, b = m.split(" ") if isinstance(m, str) else m
        merged = _to_bytes(a) + _to_bytes(b)
        rank = ranks.get(merged)
        if rank is None:
            raise ValueError(f"merge {k} ({a!r}, {b!r}) produces a token missing from vocab")
        if rank <= last:
            raise NotImplementedError(
                f"merge {k} produces id {rank} after id {last}: merge order differs from id "
                "order, so rank-based BPE would not reproduce this tokenizer"
            )
        last = rank
    return Encoding(name, pat_str=_pattern(data.get("pre_tokenizer")), mergeable_ranks=ranks,
                    special_tokens=specials, normalizer=norm, backend=backend)


def hf_pattern(pat_str: str) -> str:
    """The pattern as HF should compile it. Oniguruma's default syntax reads `{1,3}+` as a
    repetition, not a possessive quantifier, so possessive quantifiers are dropped; they never
    change the matches of the known patterns (see rust/src/pretok.rs)."""
    if pat_str in (patterns.R50K, patterns.CL100K, patterns.O200K):
        return _POSSESSIVE.sub(r"\1", pat_str)
    if _POSSESSIVE.search(pat_str):
        raise NotImplementedError("cannot export a custom pattern with possessive quantifiers")
    return pat_str


def merges_from_ranks(ranks: Mapping[bytes, int]) -> list[tuple[bytes, bytes]]:
    """One merge per multi-byte token, in rank order: the split BPE produces for the token
    using only lower-ranked tokens. Tokens that no single merge can build are skipped (they are
    still reachable as whole pieces, which `ignore_merges` handles)."""
    known: dict[bytes, int] = {tok: r for tok, r in ranks.items() if len(tok) == 1}
    merges = []
    for tok, r in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tok) == 1:
            continue
        parts = byte_pair_merge(tok, known)
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
        known[tok] = r
    return merges


def to_hf(enc: Encoding) -> dict[str, Any]:
    """A `tokenizer.json` document reproducing `enc.encode(text, allowed_special="all")`."""
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                  "use_regex": False}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True}
            for s, i in sorted(enc.special_tokens.items(), key=lambda kv: kv[1])
        ],
        "normalizer": {"type": enc.normalizer} if enc.normalizer else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": hf_pattern(enc.pat_str)},
             "behavior": "Isolated", "invert": False},
            byte_level,
        ]},
        "post_processor": None,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
            "ignore_merges": True,
            "vocab": {_to_str(tok): r for tok, r in
                      sorted(enc.mergeable_ranks.items(), key=lambda kv: kv[1])},
            "merges": [[_to_str(a), _to_str(b)] for a, b in merges_from_ranks(enc.mergeable_ranks)],
        },
    }


def save_hf(enc: Encoding, path: str | os.PathLike[str]) -> None:
    Path(path).write_text(json.dumps(to_hf(enc), ensure_ascii=False), encoding="utf-8")


def fetch_hf_tokenizer(model: str, revision: str = "main", *, timeout: float = 60.0) -> Path:
    """Download `tokenizer.json` of a Hugging Face model repo once into the cache and return its
    path. Unlike the published tiktoken files there is no pinned hash: pin `revision` to a
    commit for reproducibility."""
    if "/" not in model or ".." in model or model.startswith("/"):
        raise ValueError(f"expected 'org/name', got {model!r}")
    path = cache_dir() / "hf" / model.replace("/", "__") / revision / "tokenizer.json"
    if not path.exists():
        url = f"https://huggingface.co/{model}/resolve/{revision}/tokenizer.json"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path
