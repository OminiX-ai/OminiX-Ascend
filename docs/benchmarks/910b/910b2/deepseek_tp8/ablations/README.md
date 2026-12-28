# DeepSeek text decode ablations on one 8-card 910B2 host

The checkpoint is DeepSeek-V4.1-Flash-1214. The runs used deterministic
collectives, no two-batch overlap, no images, and no vision encoder. The
timed loop starts after weight loading. Each of seven prompts produces one
prefill token and 64 decode tokens. Of the 448 decode calls, three record
a graph and the other 445 replay one. The 455-token total excludes HTTP,
queueing and tokenization. Ratios use the mean of each pair of process
runs in ABBA order. The row with case -1 aggregates all steps of a phase.

| CSV | Control | Treatment | 445 replay calls, ms each | Ratio |
| --- | --- | --- | --- | --- |
| total_step | Native grouped matmul | Mixed W4 and associated paths including replicated rows, column mHC and direct routing | 26.614 → 18.970 | 1.403 |
| post_step | Mixed W4 and replicated rows | Add column mHC and direct routing | 19.233 → 19.444 | 0.989 |
| column_step | Mixed W4 and replicated rows | Add column mHC only | 19.508 → 19.376 | 1.007 |

The full comparison in total_step uses one executable with OMINIX_W4_DISABLE
set to 1 or absent. Throughput including prefill and capture rises from
28.76 to 37.87 generated tokens/s. Prefill saves 0.449 s and replay saves
3.402 s. Graph recording costs an additional 0.047 s. This gain includes
the replicated-row optimization in the parent directory.

The combined paths also win 19/19 decode shapes in each of TP8 and DP2
in combined_shapes.csv. In contrast, adding just the column and dispatch
kernels wins 8/19 in TP8 and 5/19 in DP2 in shapes.csv. Their isolated
kernel wins in operators.csv do not carry through consistently. Keep them
opt-in with DSV41_COLUMNS=1 and DSV41_DISPATCH_ONE=1. A corresponding
_DISABLE setting takes priority. The earlier experimental executables used
the same kernels with opt-out switches. The two changes do not alter the
default choice of mixed W4 and short replicated rows.

Each sp run in digests.csv checks all 455 greedy outputs. The separate
ck201 pair compares column and dispatch off versus on with mixed W4 in
both runs. It checks 175 greedy tokens, 22,624,000 logits and 525 draft IDs.
The full-logit comparison does not cover the native arm of sp204.
Use tests/compare_deepseek_columns.py and tests/compare_deepseek_dispatch_one.py
on the built DeepSeek vector ELF to repeat isolated numerical comparisons.

## Default selection

The [default comparison](default_step.csv) keeps column mHC and direct
routing disabled for both arms. It compares native grouped matmul with the
default W4 and short replicated-row paths in the same executable. It uses
the same seven prompts with vision disabled.

| Work | Calls | Native mean ms | Default mean ms | Total ms saved |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 7 | 435.764 | 409.880 | 181.2 |
| First graph capture | 3 | 271.018 | 248.039 | 68.9 |
| Steady graph replay | 445 | 26.801 | 19.543 | 3229.8 |
| All | 455 | 34.703 | 27.055 | 3479.9 |

Decode replay rises from 37.31 to 51.17 tokens/s. The loop including
prefill and graph capture rises from 28.82 to 36.96 tokens/s. Independent
pairs show a 1.288× and 1.277× total gain. Capture time alone varies in
both directions. The two ck261 runs verify all 22,624,000 logits as
well as greedy tokens and draft IDs for this exact toggle.
