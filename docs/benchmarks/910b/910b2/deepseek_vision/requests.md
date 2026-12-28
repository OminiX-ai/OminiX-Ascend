# Separating vision and text inference

Four settings of the same DeepSeek-V4.1-Flash-1214 binary isolate the two changes. The runs use loopback HTTP, one live request, eight 910B2 devices, TP8, CANN 9.3, deterministic collectives, and a 2,048-token prefill limit. The service loads the vision and draft weights in each configuration. It builds graphs on demand to expose the initial cost. Each request asks for up to 65 tokens at temperature zero. The measurements start after readiness. Model loading and client-side construction of a PNG are excluded.

The first switch selects the text path. With OMINIX_W4_DISABLE=1, native grouped matrix multiplication and sequence sharding stay active. With the variable unset, W4A16 uses the mixed Cube and AIV kernels. On eligible buckets of at most three allocated token rows, all eight ranks keep a copy of the residuals. A one-sequence verification graph with six positions exceeds that threshold.

The second switch selects vision. With DSV41_VISION_AIV_DISABLE=1 and DSV41_VISION_CPU_SERIAL=1, the encoder uses the previous ACLNN path and serial preprocessing. With both variables unset, image requests use the AIV path, CPU parallelism and workspace reuse. Both switches leave the other shared improvements in place. A separate historical comparison is required to measure all changes from an earlier checkout.

## Order and accounting

- The eight starts use 00, 11, 01, 10, 10, 01, 11, 00. Within a setting, average the same request position across two processes. The tables use arithmetic means within each group. The initial image has only two measurements per setting.
- After the first 544 × 544 image, each run includes three different patterns for each of four sizes. Change the prompt before the same image, then repeat the entire request. Nine of the twelve repeats restore at least one prefix block. The final twelve inputs contain text alone.
- Time to first content includes the first nonempty text or reasoning field. The complete interval ends at the end of the stream. Graph timestamps use the server and client clocks on the same host. Graph time is already in these intervals whenever it falls inside them.
- Compute the text saving as the average of the reductions 00 to 10 and 01 to 11. Compute the vision saving as the average of the reductions 00 to 01 and 10 to 11. These two values sum to the difference between 00 and 11. The convention splits interactions equally. Small positive or negative differences on text-only controls indicate timing variation.
- At each position compare the PNG digest or text-only payload digest, request size, prompt length, cached tokens, completion length, finish reason and output digest across all eight launches for that draft setting. Cross-setting draft lengths can produce different continuations. The repeated prompt may also have different results at a different cache state.

## Direct decoding

Across 392 requests there were 25,480 output tokens. Every response produced 65 tokens. All 49 positions matched across eight launches in this set.

### Through the end of the response

| Request | Both off ms | Both on ms | Text saved ms | Vision saved ms | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Initial 544 × 544 | 3660.0 | 2858.6 | 605.3 | 196.2 | -21.9% |
| New image, all sizes | 2483.3 | 1627.7 | 523.0 | 332.6 | -34.5% |
| New image, 1920 × 1080 | 3272.5 | 1941.2 | 531.6 | 799.8 | -40.7% |
| Image cache, new question | 1858.4 | 1324.4 | 520.5 | 13.6 | -28.7% |
| Repeat question | 1798.0 | 1276.7 | 499.1 | 22.1 | -29.0% |
| Text only | 1824.3 | 1304.4 | 514.5 | 5.3 | -28.5% |

### To first content

| Request | Both off ms | Both on ms | Text saved ms | Vision saved ms | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Initial 544 × 544 | 1698.0 | 1430.9 | 103.3 | 163.9 | -15.7% |
| New image, all sizes | 777.5 | 417.2 | 46.6 | 313.7 | -46.3% |
| New image, 1920 × 1080 | 1499.3 | 672.6 | 48.3 | 778.4 | -55.1% |
| Image cache, new question | 207.9 | 156.2 | 49.8 | 1.9 | -24.9% |
| Repeat question | 154.0 | 117.3 | 36.3 | 0.3 | -23.8% |
| Text only | 177.2 | 136.0 | 38.7 | 2.5 | -23.2% |

In 8 of 8 launches, capture of the first 40-layer decode graph began after the first content arrived. It finished before that event in 0 launches. Events within 1 ms of the boundary count as overlapping. The first graph capture took 121.5–181.9 ms. The [24 capture events](factor/captures.csv) are included in complete request times.

[All four configurations and paired time deltas](factor/summary.csv) · [Per-request data](factor/requests.csv) · [First request](factor/startup.csv) · [Program digests and switches](factor/programs.csv)

## Up to five draft tokens

Across 392 requests there were 25,480 output tokens. Every response produced 65 tokens. All 49 positions matched across eight launches in this set.

### Through the end of the response

| Request | Both off ms | Both on ms | Text saved ms | Vision saved ms | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Initial 544 × 544 | 3041.8 | 2552.6 | 372.4 | 116.9 | -16.1% |
| New image, all sizes | 1629.8 | 1046.9 | 327.6 | 255.3 | -35.8% |
| New image, 1920 × 1080 | 2381.5 | 1329.7 | 310.9 | 740.8 | -44.2% |
| Image cache, new question | 1103.2 | 776.8 | 329.9 | -3.5 | -29.6% |
| Repeat question | 1021.7 | 712.6 | 311.6 | -2.5 | -30.3% |
| Text only | 1150.5 | 782.0 | 351.6 | 16.9 | -32.0% |

### To first content

| Request | Both off ms | Both on ms | Text saved ms | Vision saved ms | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Initial 544 × 544 | 1523.4 | 1434.6 | -5.7 | 94.5 | -5.8% |
| New image, all sizes | 712.9 | 397.9 | 55.0 | 260.0 | -44.2% |
| New image, 1920 × 1080 | 1477.7 | 677.8 | 54.9 | 745.0 | -54.1% |
| Image cache, new question | 202.9 | 155.7 | 46.8 | 0.4 | -23.3% |
| Repeat question | 157.3 | 116.7 | 38.1 | 2.6 | -25.8% |
| Text only | 172.4 | 136.2 | 32.8 | 3.5 | -21.0% |

In 8 of 8 launches, capture of the first 40-layer decode graph began after the first content arrived. It finished before that event in 0 launches. Events within 1 ms of the boundary count as overlapping. The first graph capture took 103.9–125.1 ms. The [24 capture events](factor_k5/captures.csv) are included in complete request times.

[All four configurations and paired time deltas](factor_k5/summary.csv) · [Per-request data](factor_k5/requests.csv) · [First request](factor_k5/startup.csv) · [Program digests and switches](factor_k5/programs.csv)

Run `python3 attribution.py` in this directory to check the timings and response identities. The measurement archive includes `reproduction/deepseek/vision/run_factor.sh` for fresh runs.
