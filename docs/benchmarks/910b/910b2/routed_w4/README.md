# Routed INT4 experts on 910B2

## Scope

DeepSeek-V4.1-Flash-1214 and its DSpark draft use BF16 activations and groups of 32. The GLM text experiments use FP16 activations and groups of 128. This is the same signed INT4 representation and the same per-group scale in both arms. The existing device packer writes directly into 128-channel panels. It stores a separate four-dimensional tensor for each packed projection and its scale tensor. No second packed copy is retained by the inference engine.

The selector checks the chip, data types, workspace and supported projectors before packing. A failed image load, ordinary rank-three weights, host conversion and other chips retain the ACLNN path. Set `OMINIX_W4_DISABLE=1` **before loading the model** to force that path. Removing the variable on the next launch allows the mixed kernel. Each stream reuses 9 MiB of its own existing workspace. Do not reinterpret an already packed four-dimensional tensor as an ACLNN descriptor.

## Arithmetic and synchronization

Each of the 24 Cube cores has two vector subblocks. All three read the expert counts, including empty experts, in the same order. They derive the same tiles without a host-side prefix sum. The vector subblocks expand signed nibbles. Group-32 dequantization multiplies in FP32 and rounds once to BF16. Group-128 uses FP16 throughout expansion. The Cube accumulates in FP32 before casting the result. Two alternating workspace regions and per-team flags prevent early consumption or reuse. The two streams in overlapping DeepSeek batches keep separate workspaces.

For small batches, each Cube keeps its activation block in L1. The implementation loads activation strips for larger batches. The destination after the last live row is left untouched. The contract requires a valid expert count vector and a row capacity large enough for its sum. Routing supplies those counts on device.

## Checks on CANN 9.3

The first two rows below are DeepSeek TP8 and DP2/TP4. The next two use GLM‑5.4-derived weights in a GLM‑5.3 engine without loop execution. The last runs the separate GLM‑5.4 text pilot including its repeated layers. No native GLM‑5.3 checkpoint was available.

| Run | Configuration | Projection calls | Bytes compared | Blocks with differences |
|---|---|---:|---:|---:|
| tp1180 | DeepSeek TP8 | 279,680 | 152,382,504,960 | 0 |
| tt1270 | DeepSeek DP2/TP4, two-batch overlap | 392,320 | 299,413,831,680 | 0 |
| gp1230 | GLM TP8, 78 layers plus MTP | 594,624 | 246,832,660,480 | 0 |
| gt1180 | GLM DP2/TP4, 64 layers | 141,520 | 126,167,285,760 | 0 |
| l54_119f | GLM‑5.4 text pilot, FP16 scales | 40,352 | 100,822,220,800 | 0 |
| Total | All eight ranks per run | 1,448,496 | 925,618,503,680 | 0 |

An instrumented build restored the native weight layout, ran ACLNN on the same activations and counts, and compared all live output bytes on the same stream. The checks include graph replays. The extra scratch and reference launches are confined to that build. Count each expert assignment once per projection. See [per-rank records](w4_live.csv) and [totals](w4_live_summary.csv).

The isolated graph sweep changed the counts between replays. Across 488 main-model and 218 draft comparisons, the median of the per-case ACLNN time divided by mixed time was 1.215× and 1.251× respectively. The subset with distributed routing improved in 93 of 96 and 46 of 48 cases. Some empty groups, single-row down projections and heavily skewed stress cases were slower. [Detailed timings](w4_replay.csv) and [group summaries](w4_replay_summary.csv) retain the regressions. These ratios measure the kernels in isolation.

## Reproduce the isolated comparison

Run in the engine repository with CANN 9.3 loaded, NumPy installed and an idle 910B2. The first two arguments select the device ID and alternating timing trials. The script writes images to a private temporary directory. The test uses different sentinels around the outputs and verifies the padding separately.

```bash
bash tests/compare_w4a16_mixed.sh 7 11 --iterations 5 --capacities 96 128 768 1536 3072 8192
bash tests/compare_w4a16_mixed.sh 7 11 --iterations 5 --dspark --capacities 24 48 192 384 1152 6144
```
