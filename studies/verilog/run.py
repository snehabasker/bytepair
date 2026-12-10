"""Domain-extending general tokenizers for Verilog.

Question: how many tokens does a general-purpose tokenizer waste on hardware-description code,
and how much of that does extending its vocabulary with domain merges recover, at what cost to
other text?

Data: shard 0 of the `shailja/Verilog_GitHub` dataset (MIT-tagged, Verilog files from GitHub),
as auto-converted to parquet by Hugging Face. Files over 100 KB (mostly generated netlists) and
exact duplicates are dropped; the rest is split ~90/10 into train / held-out by content hash,
so the split is reproducible and no file is in both. "Other text" is the Python standard
library, a stand-in for general code and English docstrings.

    uv run --with pyarrow python studies/verilog/run.py PARQUET [--out studies/verilog/results.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sysconfig
import time
from pathlib import Path

import pyarrow.parquet as pq

from bytepair import extend_bpe, from_hf, get_encoding, patterns, train_bpe
from bytepair.hf import fetch_hf_tokenizer

MAX_FILE_BYTES = 100_000
SIZES = [1_000, 4_000, 16_000]


def load_verilog(path: Path, train_mb: float, heldout_mb: float) -> tuple[list[str], list[str]]:
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    seen: set[str] = set()
    train: list[str] = []
    held: list[str] = []
    n_train = n_held = 0
    for t in texts:
        if not t or len(t) < 200 or len(t.encode()) > MAX_FILE_BYTES:
            continue
        h = hashlib.sha256(t.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        if int(h[:2], 16) < 230:  # ~90% train
            if n_train < train_mb * 1e6:
                train.append(t)
                n_train += len(t.encode())
        elif n_held < heldout_mb * 1e6:
            held.append(t)
            n_held += len(t.encode())
    return train, held


def load_python(mb: float) -> list[str]:
    out, total = [], 0
    for p in sorted(Path(sysconfig.get_paths()["stdlib"]).rglob("*.py")):
        try:
            t = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        out.append(t)
        total += len(t.encode())
        if total >= mb * 1e6:
            break
    return out


def bytes_per_token(enc, docs: list[str]) -> tuple[float, int]:
    n = sum(map(len, enc.encode_ordinary_batch(docs)))
    return sum(len(d.encode()) for d in docs) / n, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", type=Path)
    ap.add_argument("--train-mb", type=float, default=40)
    ap.add_argument("--heldout-mb", type=float, default=8)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    a = ap.parse_args()

    train, held = load_verilog(a.parquet, a.train_mb, a.heldout_mb)
    other = load_python(8)
    def mb(docs: list[str]) -> float:
        return round(sum(len(t.encode()) for t in docs) / 1e6, 1)

    data = {"train_files": len(train), "train_mb": mb(train), "heldout_files": len(held),
            "heldout_mb": mb(held), "other_mb": mb(other)}
    print(json.dumps(data))

    bases = {
        "cl100k_base": get_encoding("cl100k_base"),
        "o200k_base": get_encoding("o200k_base"),
        "Qwen2.5": from_hf(fetch_hf_tokenizer("Qwen/Qwen2.5-0.5B"), name="Qwen2.5"),
    }
    rows = []
    for name, base in bases.items():
        v0, n0 = bytes_per_token(base, held)
        o0, m0 = bytes_per_token(base, other)
        rows.append({"tokenizer": name, "added": 0, "vocab": base.n_vocab,
                     "verilog_bytes_per_token": round(v0, 3), "verilog_tokens": n0,
                     "other_bytes_per_token": round(o0, 3), "other_tokens": m0})
        print(json.dumps(rows[-1]))
        for n_new in SIZES:
            t0 = time.perf_counter()
            res = extend_bpe(base, train, n_new)
            dt = time.perf_counter() - t0
            v, n = bytes_per_token(res.encoding, held)
            o, m = bytes_per_token(res.encoding, other)
            rows.append({
                "tokenizer": name, "added": n_new, "vocab": res.encoding.n_vocab,
                "verilog_bytes_per_token": round(v, 3), "verilog_tokens": n,
                "verilog_token_reduction": round(1 - n / n0, 4),
                "other_bytes_per_token": round(o, 3), "other_tokens": m,
                "other_token_reduction": round(1 - m / m0, 4),
                "extend_seconds": round(dt, 1), "stopped_because": res.stopped_because,
                "first_new_tokens": [(x + y).decode("utf-8", "replace")
                                     for x, y in res.merges[:25]],
            })
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "first_new_tokens"}))

    scratch = []
    for vocab in [16_384, 32_768]:
        t0 = time.perf_counter()
        enc = train_bpe(train, vocab, pat_str=patterns.CL100K).encoding
        dt = time.perf_counter() - t0
        v, n = bytes_per_token(enc, held)
        o, m = bytes_per_token(enc, other)
        scratch.append({"tokenizer": f"verilog-only {vocab}", "vocab": vocab,
                        "verilog_bytes_per_token": round(v, 3), "verilog_tokens": n,
                        "other_bytes_per_token": round(o, 3), "other_tokens": m,
                        "train_seconds": round(dt, 1)})
        print(json.dumps(scratch[-1]))

    a.out.write_text(json.dumps({"data": data, "extended": rows, "from_scratch": scratch},
                                indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
