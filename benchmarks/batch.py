"""Batch-encoding throughput vs thread count, bytepair vs tiktoken.

Both run `encode_ordinary_batch(docs, num_threads=n)`. tiktoken releases the GIL and uses a
Python ThreadPoolExecutor; bytepair runs the whole batch on a rayon pool. Rounds are
interleaved (tiktoken, bytepair, tiktoken, ...) and medians reported, because CPU frequency on
laptops drifts between runs.

    python benchmarks/batch.py [DIR] [--encoding cl100k_base] [--threads 1 2 4 8] [--rounds 5]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sysconfig
import time
from pathlib import Path

import tiktoken
from parity_corpus import load_corpus

from bytepair import get_encoding


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path(sysconfig.get_paths()["stdlib"]))
    ap.add_argument("--encoding", default="cl100k_base")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--limit-mb", type=float, default=20)
    a = ap.parse_args()

    docs = load_corpus(a.root, a.limit_mb)
    mb = sum(len(d.encode()) for d in docs) / 1e6
    ours, theirs = get_encoding(a.encoding, backend="rust"), tiktoken.get_encoding(a.encoding)
    if ours.encode_ordinary_batch(docs) != theirs.encode_ordinary_batch(docs):
        raise SystemExit("batch outputs differ from tiktoken")
    print(json.dumps({"encoding": a.encoding, "files": len(docs), "mb": round(mb, 2),
                      "cpus": os.cpu_count()}))
    for n in a.threads:
        t_ours, t_theirs = [], []
        for _ in range(a.rounds):
            t_theirs.append(_time(lambda n=n: theirs.encode_ordinary_batch(docs, num_threads=n)))
            t_ours.append(_time(lambda n=n: ours.encode_ordinary_batch(docs, num_threads=n)))
        print(json.dumps({
            "threads": n,
            "ours_mb_s": round(mb / statistics.median(t_ours), 1),
            "tiktoken_mb_s": round(mb / statistics.median(t_theirs), 1),
            "speed_vs_tiktoken": round(statistics.median(
                [t / o for t, o in zip(t_theirs, t_ours, strict=True)]), 2),
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
