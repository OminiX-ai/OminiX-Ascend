# BF16 vocabulary transfers on 910B2

For contiguous BF16 projections the loader takes whole groups of 16 output rows from the mapped shard. Each group is split into strips up to 1,024 columns wide. A vector core reads 16 rows with one block of padding after each row and transposes the bits directly into the final NZ layout. Sliced input columns and unsupported dimensions retain the existing conversion path.

The two pinned slots and two device slots start at 64 MiB each. The host copies stripes of at most 32 MiB into alternating slots. Host copies of at least 4 MiB are split into 512 KiB chunks using the shared Rayon pool. Each slot waits for its last completion event before reuse. Other conversions can still grow these slots. The GLM embedding stays in row order and clears its extra padding row on the same stream.

## Comparison with the host loader

All 320 paired conversions matched across 77,946,224,640 bytes, including the full GLM padding row. Each of the eight ranks loaded the same two tensors with both implementations in alternating order over five repetitions. The input files were cached. TP4 runs two replicas, one on each four-device group. Every comparison checks descriptors, copies both results back and compares their bytes after timing. The 42 [layout checks](bf16_pack_tiles.csv) cover every possible 16-bit value and compare against the corresponding NumPy transpose, including tail tiles.

| Source | TP | Rank pairs | Median paired speedup | Faster pairs | Median speedup of the slowest rank | Faster groups |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | 8 | 80 | 2.42× | 75 | 1.31× | 6/10 |
| DeepSeek | 4 | 80 | 2.59× | 70 | 3.15× | 8/10 |
| GLM text fixture | 8 | 80 | 2.21× | 77 | 1.43× | 9/10 |
| GLM text fixture | 4 | 80 | 2.88× | 77 | 2.76× | 10/10 |

The slowest-rank ratio divides the largest host time by the largest candidate time in each repetition for a particular tensor. The slowest rank can change. Median ratios are taken over the resulting ten groups. DeepSeek includes the language head and the smaller Markov head. GLM includes the language head and embedding. These measurements cover these transfers and conversions only.

[Rank measurements](bf16_pack.csv), [per-tensor summary](bf16_pack_summary.csv) and [per-repetition maxima](bf16_pack_max.csv) show the variation.

## Why parallel stripes

Direct transfers from the mapped GLM embedding varied widely across devices. In a separate [ten-way comparison](glm_embedding_stripes.csv), the median time for the slowest rank for the original whole-shard pinned upload was 151.40 ms at TP8. Serial 32 MiB stripes took 166.03 ms. Parallel copies into the same two slots took 124.93 ms. At TP4 the corresponding times were 582.47, 288.31 and 200.71 ms.

Each variant ran six times on eight ranks with the order rotated and reversed. The [summary](glm_embedding_stripe_summary.csv) uses zero for the original upload, a positive stripe size in MiB for a serial copy and a negative size for parallel copies. All 960 outputs matched. The comparison used 24 Rayon threads shared between the workers. Results depend on host memory locality and other host activity.
