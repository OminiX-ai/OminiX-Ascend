# FP8 projection conversion on eight Ascend 910B2 cards

Both decoders convert block-scaled E4M3 weights to the same per-output-channel W8A8 representation their CPU loaders produce. DeepSeek uses groups of 32 with E8M0 scales. GLM uses groups of 128 with FP32 scales. Each model supplies its own lookup table. A vector kernel quantizes in place using FP32 and half-away-from-zero rounding. A second kernel transposes 32 adjacent output channels at a time into CANN's blocked INT8 layout. The loader checks CANN's physical layout and retains the host path for unsupported slices, scales, dtypes and formats.

## Conversion times

Every [projection](fp8_projections.csv) here uses a checkpoint tensor from DeepSeek V4.1 Flash 1214 or the GLM-5.4 text fixture. The GLM fixture includes 78 layers and the draft layer. These measurements use a dedicated conversion harness. In TP4 the two groups of four ranks use the same projection. The harness alternates the order by layer and operation, aligns eight workers before each arm, waits for stream completion, and compares every output byte after timing. It checks both weight bytes and per-row scale bits. All 94,560,104,448 bytes across 1,292 projection comparisons matched.

| Family | Tensor parallelism | Matched bytes | CPU sum (s) | AIV sum (s) | Median speedup | Faster projections |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | 8 | 13,356,630,016 | 9.46 | 3.35 | 1.97× | 116 / 128 |
| DeepSeek | 4 | 15,039,594,496 | 9.54 | 4.09 | 1.70× | 117 / 128 |
| GLM | 8 | 26,002,790,400 | 22.59 | 8.78 | 2.53× | 454 / 518 |
| GLM | 4 | 40,161,089,536 | 27.60 | 10.31 | 2.67× | 448 / 518 |

Times sum the slowest rank for each projection. The median uses ratios of paired maxima. They include data movement and occasional long host stalls. Each pair was timed once per shape and layer, so use the distribution across layers to interpret the result. In particular, small index projections sometimes ran slower on the device. Engine startup also depends on file cache, other tensors and initialization. Decode throughput is a separate measurement.

## Kernel selection

A [kernel sweep](fp8_variants.csv) compared 11 candidates on 68 inputs, including patterns used only for correctness. All 748 outputs matched. On the 28 timed inputs with 16 interleaved trials each, the selected quantizer won 26 times with a median speedup of 1.08× over the first AIV implementation. It reuses scales and uses a 16-bit intermediate. For the transpose, 1,024-byte strips with 32 bytes of additional row spacing won 28 times against the first AIV implementation with a median speedup of 2.50×. Short strips at the end of a matrix use their true width.

The final [independent tests](fp8_tiles.csv) cover 170 cases per executable, including nonzero starting offsets, ties, signed zeros, and extreme scales. The test checks the intermediate INT8 rows, corresponding FP32 scale bits, blocked output, and guard regions. Run `tests/compare_decoder_aiv.sh` with the baseline tree and the device number, or run `tests/compare_fp8_aiv.py` with the path to each decoder's kernel ELF.

## DeepSeek BF16 output projections

Where the runtime needs BF16, a separate kernel decodes FP8 with the 32 × 32 E8M0 scale grid, casts to BF16 and writes the final matrix. It transposes 16 channels at a time directly into the native blocked layout, or into groups of 1,024 for the first output projection. Stacked DSpark KV and shared gate/up pairs can share a launch. The host fallback handles incompatible dimensions, scales and layouts.

A [tile sweep](fp8_to_bf16_tiles.csv) matched all 61 cases, including guard buffers, signed zeros and extreme scales. A 256-column tile covers all 22 input shapes and patterns and was within one percent of both alternatives at the median. The production test is in `tests/compare_bf16_aiv.py`.

The host reference dequantizes, transposes and uploads through pinned buffers. The AIV path uploads raw rows and scales and performs the conversion on the NPU. Timings include staging and synchronization. Eight ranks started each arm at a barrier with alternating test order. All physical formats, shapes and bytes agreed on the 40 main layers and three draft layers, including both Engram matrices. [Raw samples](fp8_to_bf16.csv) include both four-rank replicas at TP4.

| TP | Matched bytes | Per-rank median speedup | Slowest-rank median speedup | CPU sum (s) | AIV sum (s) | Faster projections |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 21,172,846,592 | 2.79× | 1.16× | 8.53 | 5.61 | 108 / 185 |
| 4 | 27,917,287,424 | 3.46× | 1.44× | 9.20 | 4.88 | 120 / 185 |

The [per-rank summary](fp8_to_bf16_summary.csv) reports the median of individual ratios over 1,480 pairs per configuration. The other columns use the [maximum time across all eight ranks](fp8_to_bf16_max.csv) in each arm before taking ratios or sums. The latter includes delays due to competing host work. The measurements are single pairs per layer and rank and exclude reading results back for comparison. End-to-end model load can overlap transfers with other work.
