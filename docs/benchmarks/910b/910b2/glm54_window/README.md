# GLM‑5.4 second-pass cache on 910B2

The private TP8 text runner evaluates 26 layers, a loop of 28 layers twice, and the last 24 layers. Each run used the same converted GLM‑5.4 checkpoint with FP16 expert scales, the original gates, W4A16 expert projections and the [shortened verification group](../glm54-draft.md). The default GLM‑5.3 service is unchanged.

In this loop, historical sparse indices come from the first pass. The second pass reads its own 128 most recent positions, including the query. All first-pass data, the sparse indices and the logical positions are preserved. Only the storage for the 28 second-pass key and value projections changes.

A prefill launch writes up to 1,024 positions before its first query reads the previous 127 positions. The union of second-pass positions needed in one launch is at most 1,151 contiguous entries. With 128 entries per page this takes nine pages. Map a second-pass logical position to its remainder modulo 1,152. Writes use the actual sequence position, independent of the first-pass page permutation. Reads use the matching virtual page mapping. This assumes a single active sequence with no shared prefix pages. The implementation rejects larger query chunks and multiple sequences.

| Per-rank allocation for the 28 extra caches | Full | Circular |
|---|---:|---:|
| Pages per layer | 68 | 9 |
| Bytes | 280,756,224 | 37,158,912 |
| MiB | 267.75 | 35.4375 |

Each page holds 128 positions, with 512 content and 64 rotary channels in BF16. The saving of 232.3125 MiB per rank is computed from tensor allocations. Total device use also includes weights, first-pass caches, indices and scratch. Both runners reserved the same [scratch capacity](arena.csv).

## Checks

* [Fourteen single-sequence attention comparisons](attention.csv) matched all 26,443,776 output bytes across reversed physical page orders, page wraps, 1,024-query prefill and sequences up to 32,768 positions. A [separate numerical check](oracle.csv) covers 14 small-query shapes, including batches. It compares 1,933,312 values against a CPU calculation. The minimum per-head cosine was 0.999996.
* [Seven synthetic inventory lookups](generation.csv) used input lengths of 1,152, 2,305, 4,095, 4,097, 6,145, 8,191 and 8,209 tokens. Each lookup ran once in eager mode and six times with graph replay, split evenly between greedy decoding and three-token drafting. Both configurations retrieved the correct six digits. All 49 pairs matched on generated token digest, output length and stopping status. The independent unit comparison at 32,768 positions covers attention only.
* [Warm times](summary.csv) come from one launch per configuration. The short outputs contain only five generated tokens each. These results establish the allocation saving and the observed token agreement. They do not establish a throughput gain or general accuracy.

Run `python3 check.py` in this folder to check capacity and the recorded comparisons. The accompanying measurement package contains the two source generators and NPU runner in `reproduction/glm54/ring`. Follow the GLM‑5.4 text instructions in that package to build both variants from clean archives.

## Why the padded sparse index width stays fixed

Shrinking the second-pass storage and shrinking a sparse index tensor have different numerical consequences. We separately tested whether the attention call could omit trailing columns containing only −1 indices. We kept every valid index in the same order, including the second bank's independent occurrences of past tokens. The full index widths were 2,048 and 2,176. The shorter width rounded the longest history up to a multiple of 128 and added 128 for the two-bank test. The single-bank test also compared both AIV-generated index lists with the host reference.

On B2, [297 paired shapes](short_cases.csv) used reversed physical pages, BF16 keys and three query inputs per shape. All outputs were finite. The [bitwise check](short_indices.csv) found differences in 49 shapes, affecting 365,372 BF16 entries out of 264,830,976. The largest absolute difference was 0.00048828. For example, the one-bank, eight-head case with one query at length 753 reduced the index width to 768 and changed 4,860 entries across the three queries. Even lengths through 512 differed in 27 of 61 two-bank cases. The data do not establish the internal cause.

The shorter index format is excluded from the text runner. Its timing data are diagnostic only. To reproduce, use a private engine archive from the measurement package and run `bash reproduction/glm/compact/run.sh WORKSPACE DEVICE NEW_OUTPUT`. Its diagnostic mode records every difference. Omitting `--diagnose` from the test binary stops at the first mismatch.
