# Extending general tokenizers for Verilog

**Question.** General-purpose tokenizers spend more tokens per byte on hardware-description
code than on ordinary code. How much does adding Verilog-specific merges to an existing
vocabulary recover, what does it cost on other text, and what limits it?

**Method.** `extend_bpe(base, texts, n_new)` continues BPE training from a base vocabulary:
every distinct pre-tokenized chunk of the domain text starts as its base encoding, and new
merges are learned on top. Base tokens keep their ids, so a model's existing embeddings stay
valid; new tokens rank after every base merge. Consequence (tested with Hypothesis in
`tests/test_extend.py`): **an extended tokenizer never produces more tokens than its base on
any text**.

- Domain data: shard 0 of [`shailja/Verilog_GitHub`](https://huggingface.co/datasets/shailja/Verilog_GitHub)
  (MIT-tagged, Verilog files from GitHub). Files over 100 KB (mostly generated netlists) and
  exact duplicates dropped; split by content hash into 40 MB train (4,818 files) and 8 MB
  held-out (998 files), never overlapping.
- Other text: 8 MB of the Python 3.10 standard library (code and English docstrings).
- Bases: `cl100k_base`, `o200k_base`, Qwen2.5 (loaded from its `tokenizer.json`).
- Reproduce: `uv run --with pyarrow python studies/verilog/run.py 0.parquet`
  (raw numbers in [results.json](results.json)).

## Results

Held-out Verilog, bytes per token (higher is better), and token reduction relative to the base:

| base | base | +1k tokens | +4k | +16k | pre-tokenizer ceiling |
|---|---|---|---|---|---|
| cl100k_base | 3.22 | 3.37 (−4.5%) | 3.44 (−6.3%) | 3.51 (−8.1%) | −12.3% |
| o200k_base | 3.24 | 3.38 (−4.2%) | 3.45 (−6.1%) | 3.52 (−7.9%) | −11.4% |
| Qwen2.5 | 3.07 | 3.20 (−4.2%) | 3.26 (−6.0%) | 3.32 (−7.6%) | −11.5% |

Other text (Python stdlib), same tokenizers: base 3.89 / 3.85 / 3.77 bytes per token. The
extensions change it by −0.02% to −0.28% tokens (i.e. slightly *fewer*; never more).

A tokenizer trained only on the Verilog train split, for comparison:

| | Verilog bytes/token | Python bytes/token |
|---|---|---|
| Verilog-only, 16k vocab | 3.32 | 3.05 (−22% vs cl100k) |
| Verilog-only, 32k vocab | 3.44 | 3.27 (−16% vs cl100k) |
| cl100k + 4k Verilog tokens | 3.44 | 3.90 |

Extending (0.6–0.9 s) and training from scratch (1.7–1.9 s) both run in seconds on 40 MB.

## Findings

1. **Verilog costs 16–19% more tokens per byte** than Python under all three general tokenizers
   (3.07–3.24 vs 3.77–3.89 bytes per token).
2. **Small extensions capture most of the reachable gain.** 1k tokens recover 4.2–4.5%; 16× more
   tokens add only 3.4–3.7 points more. 4k tokens match a 32k Verilog-only tokenizer on Verilog
   while keeping general text intact; the Verilog-only tokenizer loses 16% on Python.
3. **The pre-tokenizer is the binding constraint.** Merges cannot cross pre-tokenizer pieces, so
   the number of pieces is a floor for *any* vocabulary with that pattern: at most 12.3% fewer
   tokens on Verilog with cl100k's pattern. Bus ranges like `[7:0]` and literals like `8'hFF`
   are split into several pieces before BPE runs, and no merge can rejoin them. Larger gains need
   a different split pattern, which changes tokenization of all text and invalidates a trained
   model's embeddings.
4. **Qwen2.5 learns the same first merges as cl100k** (`_axi`, `posedge`, `endmodule`, …),
   consistent with Qwen's vocabulary being derived from cl100k.
5. **Learned tokens show the data, warts included.** Real HDL vocabulary (`posedge`,
   `endmodule`, `` `timescale ``, `localparam`, AXI signal suffixes such as `_tvalid` and
   `_rdata`, SkyWater PDK pins `VPWR`/`VGND`) appears alongside vendor boilerplate (`" Retrieval"`,
   `" NUMERIC"` from repeated license headers). Exact-duplicate removal does not remove
   near-duplicate generated files; a production run would deduplicate near-duplicates (for
   example MinHash) first.

## Not measured

Downstream model quality. Using an extended tokenizer means adding embedding rows for the new
tokens (commonly initialized as the mean of the embeddings of the base tokens they replace) and
continuing pre-training; whether 4–8% shorter sequences translate into better loss per byte or
lower cost at equal quality needs that training run.
