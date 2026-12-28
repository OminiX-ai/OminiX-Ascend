# DeepSeek TP8 with up to three rows

For the combined change relative to native grouped matmul, see the [complete generation loop](recheck/README.md) and the [vision and text HTTP comparison](../deepseek_vision/requests.md).

## When it runs

For one to three allocated positions on a single 8 × 910B2 host, each worker can handle the full batch of residuals. Head projections, attention weights and routed experts stay sharded. This removes the sequence gathers from the next attention input, the draft handoff and the vocabulary head. The router already sees identical inputs and gate weights on every worker, so each worker can determine which tokens its own experts must process. The output of each attention and routed branch uses a deterministic BF16 AllReduce.

The switch requires the perf plan, the signed W4A16 panel layout on all eight ranks, HCCL's AIV mode with deterministic reductions, and no explicit HCCL_ALGO. Workers settle eligibility before graph capture. The graph bucket provides the number of allocated rows, equal to the rounded batch size times query length. In particular, the ordinary five-draft verification step allocates six rows and keeps sequence parallelism. DP2, cross-node plans and two-batch overlap also keep their existing collective order.

To disable this path, set `DSV41_REPLICATED_DISABLE=1` before loading the engine. All graph variants sharing the same batch bucket and query length must see the same choice. A captured graph has fixed buffer addresses and collective order.

## Consecutive generation

One process loaded DeepSeek-V4.1-Flash-1214 for each of four trials in control, candidate, candidate, control order. Both paths used the same W4A16 projection schedule at `1170f5437`. Each trial generated 65 greedy tokens for each of seven synthetic prompts of length 17 to 4,093. The first output comes from prefill, leaving 448 decode calls. Three captured new graph variants. The other 445 are the steady-state sample.

| Engine time per output | Control | Replicated |
|---|---:|---:|
| Mean replay | 23.528 ms | 20.348 ms |
| Replay median | 20.397 ms | 17.935 ms |
| Replay P95 | 39.582 ms | 34.752 ms |
| Mean including prefill and captures | 31.262 ms | 27.717 ms |

Aggregate replay throughput rose from 42.50 to 49.14 tokens/s. All seven prompts improved in both pairs. This measures the engine call without draft generation, tokenization, HTTP or request scheduling. Graph construction and prefill account for the smaller gain of 12.8% over all outputs. [Step times](steps.csv) retain the capture labels and both pairs. [Latency](latency.csv) gives the per-prompt summaries and the overall row with case −1.

The four timed runs emitted identical token IDs. A separate pair compared 22,624,000 finite vocabulary scores, 175 greedy selections and 525 DSpark candidates byte for byte. The drafts did not steer the sequence. See the [digests](digests.csv).

## Selection and numerical checks

Two additional paired sweeps evaluated allocation sizes through eight, with larger buckets as controls. [Shorter inputs](many_buckets.csv) improved in eight of eight eligible cases and [longer inputs](long_buckets.csv) in ten of eleven. The median speedups were 1.061× and 1.096×. At six rows, the corresponding ratios were 0.946× and 1.015×. The implementation retains the three-row limit. See [all capacities](capacity.csv) and the full score and top-3 digests for the [first](many_runs.csv) and [second](long_runs.csv) sweeps. These tests repeatedly replay fixed inputs.

The [one-row collective](reduce_summary.csv) compared AllReduce with ReduceScatter followed by AllGather on eight devices. [Forty-eight active sizes](sequences.csv) also checked compact and padded AllReduce against the same reference, over 10,758,389,760 output bytes. All matched. Some isolated collective shapes were slower. The engine also saves work by removing the routed input exchange.

The measurement package under `reproduction/deepseek/replicated` includes the standalone collective tests, the consecutive generation driver, an isolated build script and the result checks. Use CANN 9.3 on a single idle eight-device host. The server configuration stays unchanged.
