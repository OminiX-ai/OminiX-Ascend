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

## DP2 expert communication order on 910B2

A 64-layer prefix of the text fixture ran on two replicas with four ranks each, two sequences per replica and eight expert ranks. ACL deterministic mode and HCCL deterministic mode were enabled. The runtime selects AIV for HCCL when the shell leaves the setting unset. The [individual calls](glm_dp2_order.csv) include all four sequence lengths. The [summary](glm_dp2_order_summary.csv) separates transfers that led to changed scores from calls that changed the selected token.

The test rotates method order and changes the batch shape on every trial. The reference is the original order with a host synchronization immediately after the TP gather. It had one stable result per input. Each comparison includes hashes of the four FP32 logit rows and last hidden states, plus all four greedy IDs. Timing ratios exclude the first trial and report the median of the ratios computed for each pair of times.

| Lengths | Original calls with any difference | Changed IDs | Reordered calls with any difference | Speedup vs original | Speedup vs synchronized |
|---|---:|---:|---:|---:|---:|
| Equal per sequence, 20 lengths | 95 / 240 | 13 | 0 / 240 | 1.002× | 1.264× |
| Unequal, 36 distinct inputs | 35 / 185 | 4 | 0 / 185 | 1.002× | 1.515× |

1. Mode 0 reduces and scatters the routed experts across eight ranks, gathers within TP and then reduces the shared experts.
2. Mode 2 joins the shared expert stream and performs its TP reduction between the reduce-scatter and gather. The FP16 arithmetic, counts and gather ordering within the output are unchanged.
3. Mode 10 adds the host wait to mode 0. Mode 12 adds waits before and after the gather to mode 2. The latter also agreed on all 185 unequal calls.
4. Mode 1 replaces the reduce-scatter and gather with an eight-rank reduction. The different summation order gave 20 divergent calls out of 240. It was discarded.

A [separate probe](glm_dp2_snapshots.csv) compared sender slices with each gathered copy in the 32-layer prefix. Each order checked 20,568,637,440 bytes across 30 calls. Stages 1 and 3 each check 15 calls with only the sender and gathered copies. Stages 2 and 4 each check 15 calls and also recheck the sender and the output after the last collective. The run order was 2, 4, 1, 3. In the original order 35 gathered slices differed in stage 1 and two in stage 2. Those two differences persisted after the shared reduction. Sender rechecks agreed. Both sets matched for mode 2.

### Remaining limitations

The order change removes all observed differences in these model tests. A [separate synthetic stress test](glm_dp2_wire.csv) queues four consecutive transfers with distinct input values on each rank, then reads each result. Its [mismatch records](glm_dp2_wire_diff.csv) include cases where the first differing value matches the next transfer. Some of these discrepancies occur in reduce-scatter alone, including when the destination buffers are distinct. Both the original and reordered synthetic sequences can fail. The first two launch groups, `wseq` and `wseqA`, both resolve to AIV on this build. The second sets it explicitly. The test checks full buffers including padding and differs from the model in the work between collectives.

These observations do not establish a general fix for collective ordering. Test results here are for one eight-card node. Cluster throughput shares the reordered path and has not been measured on two nodes.
