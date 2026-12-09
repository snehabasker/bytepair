from __future__ import annotations

import hashlib
import json

import pytest

from bpe_forge import Encoding, dump_tiktoken_bpe, load_tiktoken_bpe, patterns
from bpe_forge.cli import main
from bpe_forge.io import fetch, parse_tiktoken_bpe


def test_dump_load_roundtrip(trained, tmp_path):
    path = tmp_path / "v.tiktoken"
    dump_tiktoken_bpe(trained.encoding.mergeable_ranks, path)
    assert load_tiktoken_bpe(path) == trained.encoding.mergeable_ranks
    first = path.read_bytes().splitlines()[0]
    assert first == b"AA== 0"  # base64 of b"\x00", sorted by rank


def test_parse_rejects_malformed_line():
    with pytest.raises(ValueError, match="line 2"):
        parse_tiktoken_bpe(b"AA== 0\nnot-base64!! x\n")


def _file_url(path):
    return path.resolve().as_uri()


def test_fetch_verifies_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("BPE_FORGE_CACHE", str(tmp_path / "cache"))
    src = tmp_path / "f.tiktoken"
    src.write_bytes(b"AA== 0\n")
    digest = hashlib.sha256(b"AA== 0\n").hexdigest()
    assert fetch(_file_url(src), digest) == b"AA== 0\n"
    src.unlink()  # second call must come from the cache
    assert fetch(_file_url(src), digest) == b"AA== 0\n"


def test_fetch_rejects_hash_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("BPE_FORGE_CACHE", str(tmp_path / "cache"))
    src = tmp_path / "f.tiktoken"
    src.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        fetch(_file_url(src), "0" * 64)
    assert not (tmp_path / "cache" / ("0" * 64)).exists()


def test_fetch_replaces_corrupted_cache_entry(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("BPE_FORGE_CACHE", str(cache))
    data = b"AA== 0\n"
    digest = hashlib.sha256(data).hexdigest()
    cache.mkdir()
    (cache / digest).write_bytes(b"garbage")
    src = tmp_path / "f"
    src.write_bytes(data)
    assert fetch(_file_url(src), digest) == data
    assert (cache / digest).read_bytes() == data


def test_cli_train_writes_loadable_vocab(tmp_path, capsys):
    corpus = tmp_path / "c.txt"
    corpus.write_text("the cat sat on the mat " * 50, encoding="utf-8")
    out = tmp_path / "v.tiktoken"
    assert main(["train", str(corpus), "--vocab-size", "262", "--special", "<|eot|>",
                 "--out", str(out)]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["n_vocab"] == 262
    enc = Encoding("cli", pat_str=patterns.CL100K, mergeable_ranks=load_tiktoken_bpe(out),
                   special_tokens=meta["special_tokens"])
    assert enc.decode(enc.encode("the mat")) == "the mat"
