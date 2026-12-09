"""`bpe-forge train|encode|decode`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import patterns
from .io import dump_tiktoken_bpe
from .registry import get_encoding, list_encoding_names
from .train import train_bpe


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bpe-forge")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a byte-level BPE vocabulary from text files")
    t.add_argument("files", nargs="+", type=Path)
    t.add_argument("--vocab-size", type=int, required=True)
    t.add_argument("--pattern", choices=sorted(patterns.BY_NAME), default="cl100k")
    t.add_argument("--special", action="append", default=[], help="special token (repeatable)")
    t.add_argument("--min-frequency", type=int, default=2)
    t.add_argument("--out", type=Path, required=True, help="output .tiktoken rank file")

    e = sub.add_parser("encode", help="encode text with a published encoding")
    e.add_argument("text")
    e.add_argument("--encoding", choices=list_encoding_names(), default="cl100k_base")

    d = sub.add_parser("decode", help="decode token ids")
    d.add_argument("ids", nargs="+", type=int)
    d.add_argument("--encoding", choices=list_encoding_names(), default="cl100k_base")

    a = p.parse_args(argv)
    if a.cmd == "train":
        texts = (f.read_text(encoding="utf-8") for f in a.files)
        res = train_bpe(texts, a.vocab_size, pat_str=patterns.BY_NAME[a.pattern],
                        special_tokens=a.special, min_frequency=a.min_frequency)
        dump_tiktoken_bpe(res.encoding.mergeable_ranks, a.out)
        meta = {"pattern": a.pattern, "special_tokens": res.encoding.special_tokens,
                "n_vocab": res.encoding.n_vocab, "merges": len(res.merges),
                "stopped_because": res.stopped_because}
        a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta))
    elif a.cmd == "encode":
        print(json.dumps(get_encoding(a.encoding).encode(a.text)))
    else:
        sys.stdout.write(get_encoding(a.encoding).decode(a.ids) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
