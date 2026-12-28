# DeepSeek V4.1 vision on Ascend 910B2

## What the encoder run measures

Each 910B2 worker loaded the 266 vision tensors of DeepSeek-V4.1-Flash-1214 and built deterministic RGB patterns. The paired driver checked the FP32 patches after serial and parallel preparation, then timed the encoder on the same prepared input with synchronization. Timings include patch conversion to BF16, the 32 vision transformer blocks, downsampling, projection to 5,120 and retrieval of embeddings. The timer excludes weight loading, PNG preparation and the text engine. Timings use CANN 9.3.

The [36 image sizes](arena.csv) span portrait and landscape, small upscaled inputs, uneven patch grids, a full attention tile, and partial final query tiles. For each size there is one initial pass through every arm. Each timed arm occupies each position twice across a balanced order. Arm 0 uses the reference ACLNN operations and serial conversion. Arm 3 enables the AIV path and parallel conversion with independent scratch regions. Arm 7 also shares space across non-overlapping operations. Seven sizes used three arms for six measured rounds, 29 used the two endpoint arms for four rounds.

All 158 paired encoder calls were faster, with a median of 2.125× across the 36 ratios of median latency. The paired driver compared 2,244,311,040 bytes of complete BF16 embeddings with the first reference, including warmup and intermediate arms. Every byte matched. The fastest and slowest individual size ratios were 3.020× and 1.522×. [Samples](workspace/samples.csv) retain trial zero, execution position and the digest of the reference embedding. Further sizes are in [extra](workspace_extra/samples.csv), [more](workspace_more/samples.csv) and [uneven grids](workspace_odd/samples.csv).

| Input pixels | Reference ms | AIV with shared space ms | Reference peak MiB | Shared peak MiB |
|---|---:|---:|---:|---:|
| 64 × 64 | 71.35 | 32.24 | 185.28 | 52.73 |
| 672 × 544 | 87.69 | 44.27 | 227.92 | 64.95 |
| 896 × 640 | 129.05 | 61.01 | 358.16 | 103.63 |
| 1024 × 1024 | 440.69 | 278.33 | 665.76 | 190.81 |
| 1920 × 1080 | 1027.84 | 412.57 | 1023.18 | 292.09 |

The high-water counter tracks allocations above the encoder's entry mark on one device. The median reduction is 71.37%. The server's reserved arena and KV cache sizes are unchanged. On the 1920 × 1080 case the separate AIV buffers occupied 489.51 MiB and took 403.20 ms. Reuse traded 9.37 ms in that measurement for 197.42 MiB less peak space. The attention, projection and FFN stages share space only after earlier consumers on the same stream have finished. Padded K stays live separately.

## Selection and numerical checks

The AIV path requires Ascend910B2, hidden size 1,024, 16 heads, FFN width 2,816, reduction factor 3 and 1,500 through 9,216 patches. Other layouts retain ACLNN. Set `DSV41_VISION_AIV_DISABLE=1` before starting the process to use the reference path. Set `DSV41_VISION_CPU_SERIAL=1` to force serial CPU work. Leave each variable unset to enable the corresponding optimization. Text W4 selection is independent.

Five kernels handle QKV bias, rotation and packing, FP32 scaled softmax, head interleaving, BF16 SiLU followed by multiplication, and 3 × 3 downsampling. Each stage keeps the original rounding boundaries. Softmax follows the 64-lane accumulation order and divides by the sum. Query tiles hold 128 rows except at the end of a grid. The K stride and score rows round up to 64 columns. The probability matrix passed to the value product has exactly the original key count.

- [Operator checks](production/kernels.csv) compare 1,387,006,512 values in 251 cases including Q, K, V, padded edges and partial tiles.
- [Attention scan](scores/summary.csv) covers every eligible length and each distinct full or final tile with seeded BF16 inputs. Across 15,373 cases, 126,887,978,208 BF16 probabilities and 1,514,903,552 BF16 attention outputs matched the original ACLNN chain. These synthetic inputs establish coverage of the widths and tails. The encoder runs above check the model weights on rendered patterns.
- [Rejected layout](both_padded/summary.csv) also padded the reduction of the value product. All probabilities still matched, but 4,538 output elements across 416 lengths changed. This layout is excluded.
- The device checks are in `tests/compare_deepseek_vision.py` and `tests/compare_vision_attention.py`. They load the image built from the DeepSeek kernels. The checked 172,720-byte image has SHA-256 `34b8ac4e513fbe025f7d2a33f7e3ae313a5b1675639e10663d316b92181f926f`.

## Host preparation

The [RGB preparation measurements](cpu/summary.csv) time decoded RGB through BF16 patches on the host. This overlaps the conversion in the encoder benchmark. Adding the two results would count conversion twice. The paired comparison covered 13 sizes with eight measured rounds per worker count. Median ratios were 0.980× with a single worker, 3.688× with eight and 4.413× with 24. For 1920 × 1080 the 24-worker measurement was 124.27 to 21.75 ms. A single worker uses serial row loops. These results exclude compressed image decoding and text inference.

Run `python3 review.py` in this directory to check the operator coverage, rejected case, high-water marks, balanced order and timing arithmetic.

## Isolated changes in the HTTP service

Four launches used the same release binary. The two middle launches enabled aligned AIV attention with separate buffers and parallel CPU work. The two outer launches used the reference path. Text settings stayed fixed. A local client sent one request at a time on eight 910B2 devices, TP8, up to five draft tokens, 2,048-token prefill chunks, and a limit of 24 generated tokens. Pre-capture was off. The first request starts after the process reports ready. TTFT ends at the first non-empty content or reasoning delta. Stream completion includes any later on-demand graph creation.

| Request | TTFT reference ms | TTFT AIV ms | Full reference ms | Full AIV ms |
|---|---:|---:|---:|---:|
| Initial 544x544 | 1512.7 | 1390.8 | 2112.3 | 1973.6 |
| New image 1024x1024 | 678.6 | 466.5 | 901.5 | 722.4 |
| New image 1920x1080 | 1373.8 | 666.0 | 1600.4 | 894.8 |
| New image 672x544 | 226.7 | 208.4 | 454.0 | 429.6 |
| New image 896x640 | 281.3 | 243.7 | 499.9 | 472.3 |
| New image across sizes | 482.7 | 347.2 | 722.1 | 583.9 |
| Same image, new prompt across sizes | 154.5 | 145.7 | 380.1 | 375.2 |
| Same full request across sizes | 114.4 | 116.0 | 344.5 | 341.9 |

Each request position is averaged over the two matching launches per arm. Each size shows the median across three distinct patterns. Across sizes the table uses the median over 12 positions. Summing elapsed time for those 12 new images gives a 38.8% reduction to first content and 28.3% through the end of the stream. These timings predate shared scratch. [All 37 positions](http_aligned/paired.csv) have identical prompt counts, cached token counts, output lengths, finish reasons and content digests in all four processes. The [first image](http_aligned/requests.csv) is a small sample, with two observations per setting.

The request with a changed prompt reuses only the image. On full repetition, nine inputs restore a complete KV block. Three prompts have fewer than 256 tokens. [Three repeated responses](http_aligned/history.csv) differed from the first response to that prompt, in the same positions with both settings. Compare configurations at the same cache state.

## Separating text from vision

The [four-way comparison](requests.md) measures both optimizations in one service binary. It includes graph capture and prefill. A separate [text-only engine run](../deepseek_tp8/recheck/README.md) times the first prompt token by token.

## Changing prefill boundaries

A separate diagnostic used an earlier build with 12 image requests and 12 text requests, each submitted three times per process. Second and third completions matched in all 144 cases. First and repeated completions differed in 10 of 24 with [up to five draft tokens](split/summary.csv) and in 11 of 24 [without drafts](split_k0/summary.csv) at the 2,048-token prefill limit. A 256-token cap made all 24 first and repeated completions agree in each process. It also changed 10 and 13 of the respective first responses relative to 2,048 and increased total cold elapsed time by 18.2% and 12.0%. The service retains the existing chunk limit.

Run python3 review_stream.py in this directory for the offline check. Synthetic requests target latency, cache behavior and numerical preservation. They do not measure visual understanding or subjective quality.
