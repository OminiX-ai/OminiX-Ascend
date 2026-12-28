# DeepSeek latency from prefill through the last token

Two rounds of control, candidate, candidate, control on one 8 × 910B2 machine used DeepSeek-V4.1-Flash-1214, TP8, CANN 9.3, deterministic collectives and one active request. Each process ran the same seven prompts in sequence. Input lengths were 18, 125, 509, 1,021, 2,045, 4,093 and 17 tokens. Each prompt generated 65 greedy tokens. Timing covers the engine after model load, with no HTTP, draft verification or vision. Graph capture is on demand. The capture rows include the first execution of each graph.

The control sets OMINIX_W4_DISABLE=1 to use native grouped matmul with sequence partitioning. The optimized engine uses mixed Cube and AIV experts and keeps the residual on every rank for eligible short buckets. Both arms disable the column mHC and one-token routing experiments. The [earlier comparison](../README.md) changes only the placement of the residual. See the [HTTP experiment](../../deepseek_vision/requests.md) for the effect of vision, draft verification and cache hits.

| Stage | Outputs | Control, ms | Optimized, ms | Saved, ms | Share of net saving |
|---|---:|---:|---:|---:|---:|
| Prefill | 7 | 3,045.0 | 2,795.1 | 249.9 | 7.0% |
| Capture and execution | 3 | 843.9 | 807.4 | 36.5 | 1.0% |
| Replay | 445 | 12,016.4 | 8,706.8 | 3,309.6 | 92.0% |
| Total | 455 | 15,905.4 | 12,309.3 | 3,596.1 | 100% |

The 455 tokens divided by mean total duration yield 28.61 and 36.96 tokens/s. This is a 29.2% throughput improvement or a 22.6% time reduction. The [four matched ratios](step_pairs.csv) range from 1.277 to 1.311. Replay alone changes from 37.03 to 51.11 tokens/s. Prefill and capture durations each went up in at least one pair.

## First prompt of a new process

| Step | Control, ms | Optimized, ms | Saved, ms |
|---|---:|---:|---:|
| Prefill | 1,405.6 | 1,412.4 | −6.8 |
| First graph and execution | 463.3 | 533.4 | −70.1 |
| Next 63 steps | 1,730.6 | 1,248.5 | 482.1 |
| Total | 3,599.5 | 3,194.4 | 405.1 |

On this prompt the [cumulative time](first_tokens.csv) was still 19.3 ms higher at token eight. Starting at token ten, it was consistently lower on average. Starting at token sixteen, each of the four pairs was faster. These are prefixes of the measured sequences. The boundary depends on the prompt, sampling mode and whether the service warms graphs in advance.

## Recheck

Run `python3 combined_steps.py .` to rebuild [pooled results](step_pool.csv) from [round one](default_step/steps.csv) and [round two](final_step/steps.csv). Each round also includes a separate untimed check of 175 greedy IDs, 22,624,000 logits and 525 draft IDs. Each pair of binary outputs matched. The [first](default_step/digests.csv) and [second](final_step/digests.csv) round digests also match for both checks. The measurement archive includes `reproduction/deepseek/replicated/run_total.sh` to run both rounds on one fresh build.

The second round used engine code at 1eed6797c and kernels at 1f84ae1. [Workspace tests](tests.csv) passed on aarch64 in both the clean revision (121) and a separate copy including pending workspace changes (157). The latter changes are outside the performance patch.

[Operator probes](probes.csv) cover DeepSeek, GLM and Mistral. The fused DeepSeek QLI preparation differed from its unfused chain by one integer level at 31 positions in the synthetic 48-row input. The earlier run had the same delta. Scales and weights matched. The [deployed and updated AIV implementations](../../qli.csv) matched exactly on all twelve checks. The GLM EP8 pipeline and four eight-device collective checks passed. Its QLI diagnostic retrieved 2,047 of 2,048 reference indices on one decode row, with no causal violations in the prefill test. ACLNN rejected the C1, C2, D, C3 and C5 experimental weight layouts. These layouts are excluded. The Mistral kernel checks use synthetic data.
