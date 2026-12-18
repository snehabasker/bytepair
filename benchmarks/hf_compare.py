"""bytepair vs Hugging Face `tokenizers` on published tokenizer.json files.

Checks ids are identical on every file of the corpus, then times batch encoding (both
libraries parallelize with rayon over all cores) and one-text-at-a-time encoding. Rounds are
interleaved and medians reported.

    python benchmarks/hf_compare.py [DIR] [--models openai-community/gpt2 Qwen/Qwen2.5-0.5B]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sysconfig
import time
from pathlib import Path

import tokenizers
from parity_corpus import load_corpus

from bytepair import from_hf
from bytepair.hf import fetch_hf_tokenizer


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _ratio(theirs: list[float], ours: list[float]) -> float:
    return round(statistics.median([t / o for t, o in zip(theirs, ours, strict=True)]), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path(sysconfig.get_paths()["stdlib"]))
    ap.add_argument("--models", nargs="+", default=["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--limit-mb", type=float, default=20)
    a = ap.parse_args()
    docs = load_corpus(a.root, a.limit_mb)
    mb = sum(len(d.encode()) for d in docs) / 1e6
    worst = 0
    for model in a.models:
        path = str(fetch_hf_tokenizer(model))
        ours, theirs = from_hf(path), tokenizers.Tokenizer.from_file(path)
        if hasattr(theirs, "compile"):  # tokenizers 1.0: encoding lives on the compiled form
            theirs = theirs.compile()
        hf_ids = [e.ids for e in theirs.encode_batch(docs, add_special_tokens=False)]
        our_ids = ours.encode_batch(docs, allowed_special="all")
        mismatched = sum(x != y for x, y in zip(our_ids, hf_ids, strict=True))
        worst = max(worst, mismatched)
        tb_o, tb_t, ts_o, ts_t = [], [], [], []
        hf_batch = lambda t=theirs: t.encode_batch(docs, add_special_tokens=False)  # noqa: E731
        our_batch = lambda o=ours: o.encode_batch(docs, allowed_special="all")  # noqa: E731
        hf_one = lambda t=theirs: [t.encode(d, add_special_tokens=False) for d in docs]  # noqa: E731
        our_one = lambda o=ours: [o.encode(d, allowed_special="all") for d in docs]  # noqa: E731
        for _ in range(a.rounds):
            tb_t.append(_time(hf_batch))
            tb_o.append(_time(our_batch))
            ts_t.append(_time(hf_one))
            ts_o.append(_time(our_one))
        print(json.dumps({
            "model": model, "files": len(docs), "mb": round(mb, 2),
            "tokens": sum(map(len, hf_ids)), "mismatched_files": mismatched,
            "batch_ours_mb_s": round(mb / statistics.median(tb_o), 1),
            "batch_hf_mb_s": round(mb / statistics.median(tb_t), 1),
            "batch_speedup": _ratio(tb_t, tb_o),
            "single_ours_mb_s": round(mb / statistics.median(ts_o), 1),
            "single_hf_mb_s": round(mb / statistics.median(ts_t), 1),
            "single_speedup": _ratio(ts_t, ts_o),
        }))
    return 1 if worst else 0


if __name__ == "__main__":
    raise SystemExit(main())
