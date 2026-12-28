# Routed INT4 experts on 910B2

## Scope

DeepSeek-V4.1-Flash-1214 and its DSpark draft use BF16 activations and groups of 32. The GLM text experiments use FP16 activations and groups of 128. This is the same signed INT4 representation and the same per-group scale in both arms. The existing device packer writes directly into 128-channel panels. It stores a separate four-dimensional tensor for each packed projection and its scale tensor. No second packed copy is retained by the inference engine.

The selector checks the chip, data types, workspace and supported projectors before packing. A failed image load, ordinary rank-three weights, host conversion and other chips retain the ACLNN path. Set `OMINIX_W4_DISABLE=1` **before loading the model** to force that path. Removing the variable on the next launch allows the mixed kernel. Other 910B2 fast paths that require this image follow the same switch. For timing a specific optimization keep the rest of the engine fixed. Each stream reuses 12 MiB of its own existing workspace. Do not reinterpret an already packed four-dimensional tensor as an ACLNN descriptor.

## Arithmetic and synchronization

Each of the 24 Cube cores has two vector subblocks. All three read the expert counts, including empty experts, in the same order. They derive the same tiles without a host-side prefix sum. The vector subblocks expand signed nibbles. Group-32 dequantization multiplies in FP32 and rounds once to BF16. Group-128 uses FP16 throughout expansion. The Cube accumulates in FP32 before casting the result. Two alternating workspace regions and per-team flags prevent early consumption or reuse. The two streams in overlapping DeepSeek batches keep separate workspaces.

For a capacity of up to 96 assignments in DeepSeek or 128 in GLM, each Cube retains its activation block in L1. For the 5,120, 6,144 and 2,048 inner dimensions, the vectors publish 1,024 rows of dequantized weights per notification. Cube reads two 512-row pages before returning that slot. The 2,304 dimension uses a 768-row strip. At capacities above 768 the kernel schedules up to 256 rows per expert job and trims the last matrix product to the live rows. The 128-channel weight layout is unchanged.

The vector store uses a contiguous copy. The matrix pipe orders successive products into the same accumulator. A matrix-to-fixpipe event protects each output, and its reverse prevents the next job from recycling L0C before the store completes. An earlier prototype with 64-channel panels hit a device error without explicit ordering. It was discarded. A separate ordered retest passed but was slower.

The destination after the last live row is left untouched. The contract requires a valid expert count vector and a row capacity large enough for its sum. Routing supplies those counts on device.

## Checks on CANN 9.3

The first two rows below are DeepSeek TP8 and DP2/TP4. The next two use GLM‑5.4-derived weights in a GLM‑5.3 engine without loop execution. The last runs the separate GLM‑5.4 text pilot including its repeated layers. No native GLM‑5.3 checkpoint was available.

| Run | Configuration | Projection calls | Bytes compared | Blocks with differences |
|---|---|---:|---:|---:|
| tp1850 | DeepSeek TP8 | 279,680 | 152,382,504,960 | 0 |
| tt1850 | DeepSeek DP2/TP4, two-batch overlap | 392,320 | 299,413,831,680 | 0 |
| gp1850 | GLM TP8, 78 layers plus MTP | 594,624 | 246,832,660,480 | 0 |
| gt1850 | GLM DP2/TP4, 64 layers | 141,520 | 126,167,285,760 | 0 |
| l54_190f | GLM‑5.4 text pilot, FP16 scales | 40,352 | 100,822,220,800 | 0 |
| Total | All eight ranks per run | 1,448,496 | 925,618,503,680 | 0 |

An instrumented build restored the native weight layout, ran ACLNN on the same activations and counts, and compared all live output bytes on the same stream. The checks include graph replays. The extra scratch and reference launches are confined to that build. Count each expert assignment once per projection. See [per-rank records](w4_live.csv) and [totals](w4_live_summary.csv).

The isolated graph sweep changed the counts between replays. Across 980 main-model and 310 draft comparisons the median per-case ACLNN time divided by mixed time was 1.2514× and 1.1803× respectively. The distributed subset improved in 199 of 202 and 70 of 71 cases, with median ratios of 1.7404× and 1.6717×. The [detailed timings](w4_replay.csv) and [group summaries](w4_replay_summary.csv) also cover empty routes, single rows, hot experts and synthetic skew. Empty groups and some single rows and skewed inputs ran slower.

## Measured routes and weight reuse

For large prefill, record the 48 local expert counts for each of 40 layers and eight ranks, once in each parallel plan. Replay the resulting 640 receive distributions on a single card for both projections, using synthetic operands shared by all three implementations. The comparison includes 29,473,505,280 valid output bytes per variant. The 1,280 cases are equally weighted in the win counts. Speedups divide the sum of the reference times by the sum of the new times. This excludes communication, overlap and the rest of the model.

| DeepSeek prefill | Faster than ACLNN | Speedup vs ACLNN | Faster than first panels | Speedup vs first panels |
|---|---:|---:|---:|---:|
| TP8 | 635 / 640 | 1.5601× | 614 / 640 | 1.0478× |
| DP2/TP4 | 633 / 640 | 1.4695× | 625 / 640 | 1.0814× |
| Combined | 1,268 / 1,280 | 1.5079× | 1,239 / 1,280 | 1.0672× |

See the [breakdown by projector](all_route_summary.csv). The control is the original 128-channel panel kernel at `ad66afb7c`. The `probe184` timings use the mixed image extracted from the linked candidate. Each row in the detailed measurement package includes a unique run, layer, rank and projection.

For short batches the [rotating weights test](selected.csv) cycles independent synthetic weights across layers. The selected schedule improved all 32 nonempty route patterns over the prior panels. The median ratios for K = 2,048, 2,304, 5,120 and 6,144 were 1.026×, 1.081×, 1.062× and 1.092×. This test uses the selected kernel in isolation.

## Reproduce the isolated comparison

Run in the engine repository with CANN 9.3 loaded, NumPy installed and an idle 910B2. The first two arguments select the device ID and alternating timing trials. The script writes images to a private temporary directory. The test uses different sentinels around the outputs and verifies the padding separately.

```bash
bash tests/compare_w4a16_mixed.sh 7 11 --iterations 5 --capacities 6 8 24 96 97 128 129 384 768 769 1536 3072 8192 16384
bash tests/compare_w4a16_mixed.sh 7 11 --iterations 4 --dspark --capacities 3 6 12 48 96 97 129 768 769 1024
```
