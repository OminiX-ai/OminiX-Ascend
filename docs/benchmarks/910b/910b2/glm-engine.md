# GLM engine checks with a text fixture

## What ran

These tests exercise the GLM-5.3 engine on one host with eight 910B2 cards. No GLM-5.3 checkpoint was available. The fixture uses text tensors from GLM-5.4-FP8 with group-128 INT4 experts, BF16 input scales, W8A8 projection conversion and no loop execution. This measures the engine and its operators. For actual loop execution with the two learned gates, see the separate [GLM-5.4 text pilot](http-and-glm54.md).

For each run the host compared the concatenation of prefill greedy IDs, FP32 logits, BF16 last hidden states, verification logits, greedy outputs and, when enabled, the generated IDs. [Process records](glm_check.csv) include byte counts, SHA-256, HBM, block count and rank 0 weight time. The four-process order was baseline, candidate, candidate, baseline. Each individual serial comparison passed before aggregation. The 64-layer test has one pair.

| Run | Layers | DP × TP | Processes | Compared bytes per process | Faster replay shapes | Median paired speedup |
|---|---:|---|---:|---:|---:|---:|
| bfp | 11 | 1 × 8 | 4 | 91,163,560 | 9/9 | 1.027× |
| det | 11 | 2 × 4 | 4 | 182,327,120 | 9/9 | 1.024× |
| l64p | 64 | 1 × 8 | 2 | 91,163,560 | 9/9 | 1.023× |
| mp78 | 78 + MTP | 1 × 8 | 4 | 91,165,096 | 9/9 | 1.023× |

The baseline uses the engine from `95c7817e0`. The 64-layer candidate includes the compact BF16 head and vector dispatch. The 11-layer candidates add the first device expert packer. The full-depth candidate uses `29ffb114e`. See [per-shape results](glm_replay.csv) and [individual samples](glm_samples.csv). These tests predate the later router merge and FP8 loader changes. A 64-layer DP2 stress run was variable across repeated fresh processes, including baseline against baseline. Exclude that run from speed claims. A small deterministic fixture cannot establish reproducibility for a deeper model.

## Full-depth observations

The 78-layer runs used 40 KV blocks per replica with MTP enabled and deterministic ACL and HCCL settings. Each shape includes seven timing groups of four replays per process. The graph measurement includes host synchronization and greedy selection. The one-token step after a 17-token prompt fell from 38.05 to 36.12 ms. With 32 sequences it fell from 96.17 to 95.01 ms. The ratio of mean rank 0 **weight loading** times was 3.39×, from 95.75 to 28.29 seconds. These timings exclude service initialization, network overhead and cache warmup from a cold disk.

For each of four synthetic prompts of length 17, 129, 1,025 and 2,102, the generation driver used a fresh KV allocator and requested 24 tokens with draft lengths 0, 3, 3, 0. The [64 runs](glm_generation.csv) agree within each prompt, including cross-process comparisons. The accepted counter includes target emissions. It can exceed the requested token limit at the final step. The first use of a graph may include capture.

## Data correction

The earlier `glm_fixture.csv` measurements used a prefix conversion with FP16 scale words consumed as BF16 by the old host path. Those numbers document development tests only. All four rows of the table above use correctly typed BF16 scales. The [text pilot](http-and-glm54.md) also uses corrected scales. Operator parity on this fixture gives no quality guarantee against the original full-precision checkpoint.
