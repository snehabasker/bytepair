"""Read/write the `.tiktoken` rank file format and fetch published files with hash checks.

Format: one line per token, `<base64 of token bytes> <rank>`, ordered by rank.
"""

from __future__ import annotations

import base64
import hashlib
import os
import urllib.request
from collections.abc import Mapping
from pathlib import Path


def parse_tiktoken_bpe(data: bytes) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    for lineno, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        except ValueError as e:
            raise ValueError(f"line {lineno}: malformed .tiktoken entry {line[:60]!r}") from e
    return ranks


def load_tiktoken_bpe(path: str | os.PathLike[str]) -> dict[bytes, int]:
    return parse_tiktoken_bpe(Path(path).read_bytes())


def dump_tiktoken_bpe(ranks: Mapping[bytes, int], path: str | os.PathLike[str]) -> None:
    lines = (base64.b64encode(tok) + b" " + str(rank).encode() for tok, rank in
             sorted(ranks.items(), key=lambda kv: kv[1]))
    Path(path).write_bytes(b"\n".join(lines) + b"\n")


def cache_dir() -> Path:
    return Path(os.environ.get("BPE_FORGE_CACHE", Path.home() / ".cache" / "bpe-forge"))


def fetch(url: str, sha256: str, *, timeout: float = 60.0) -> bytes:
    """Download `url` once into the cache; refuse content whose SHA-256 does not match."""
    target = cache_dir() / sha256
    if target.exists():
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() == sha256:
            return data
        target.unlink()  # corrupted cache entry
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed URLs or tests)
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ValueError(f"hash mismatch for {url}: expected {sha256}, got {got}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return data
