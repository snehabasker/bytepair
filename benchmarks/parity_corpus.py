"""Byte-exact parity + throughput against tiktoken on a real corpus.

Default corpus: every .py file of the running Python's standard library (code, docstrings,
non-ASCII test data). Any directory can be passed instead.

    python benchmarks/parity_corpus.py [DIR] [--encodings cl100k_base o200k_base] [--limit-mb 20]
"""

from __future__ import annotations

import argparse
import json
import sys
import sysconfig
import time
from pathlib import Path

import tiktoken

from bpe_forge import get_encoding


def load_corpus(root: Path, limit_mb: float) -> list[str]:
    docs, total = [], 0
    for p in sorted(root.rglob("*.py")):
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        docs.append(text)
        total += len(text.encode())
        if total >= limit_mb * 1e6:
            break
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path(sysconfig.get_paths()["stdlib"]))
    ap.add_argument("--encodings", nargs="+", default=["cl100k_base", "o200k_base"])
    ap.add_argument("--limit-mb", type=float, default=20)
    a = ap.parse_args()

    docs = load_corpus(a.root, a.limit_mb)
    nbytes = sum(len(d.encode()) for d in docs)
    print(f"corpus: {len(docs)} files, {nbytes / 1e6:.1f} MB from {a.root}", file=sys.stderr)
    results = []
    for name in a.encodings:
        ours, theirs = get_encoding(name), tiktoken.get_encoding(name)
        t0 = time.perf_counter()
        theirs_ids = [theirs.encode_ordinary(d) for d in docs]
        t_theirs = time.perf_counter() - t0
        t0 = time.perf_counter()
        ours_ids = [ours.encode_ordinary(d) for d in docs]
        t_ours = time.perf_counter() - t0
        pairs = zip(ours_ids, theirs_ids, strict=True)
        mismatched = [i for i, (x, y) in enumerate(pairs) if x != y]
        n_tokens = sum(map(len, theirs_ids))
        results.append({
            "encoding": name,
            "files": len(docs),
            "mb": round(nbytes / 1e6, 2),
            "tokens": n_tokens,
            "mismatched_files": len(mismatched),
            "bytes_per_token": round(nbytes / n_tokens, 3),
            "ours_mb_s": round(nbytes / 1e6 / t_ours, 2),
            "tiktoken_mb_s": round(nbytes / 1e6 / t_theirs, 2),
        })
        print(json.dumps(results[-1]))
    return 1 if any(r["mismatched_files"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
