# B2 text runs from 27 December 2026

## DeepSeek-V4.1-Flash-1214

Eight fresh localhost processes ran on one 8 × 910B2 host. For each parallel mode the order was baseline, candidate, candidate, baseline. The baseline engine came from `95c7817e0`. The candidate used `401851563` plus the first device expert packer. Later packer tile adjustments, locality tests and padding experiments are outside this comparison. The same client binary drove all eight processes. The SHA-256 values appear in [http_loads.csv](http_loads.csv).

* `perf` uses TP8, DP1 and EP8. `throughput` uses TP4, DP2 and EP8.
* Both arms used graph pre-capture, five draft tokens, greedy generation, no vision, a 32,768-token limit, 32 sequences per replica, 2,048 batched tokens and the same exchange threshold of 4,096.
* Each process ran a shared-prefix and a cold-prefix series. Cold describes a prompt, not the host file cache. A concurrency point consists of a single wave, with 256 output tokens per request. The [84 waves](http_samples.csv) completed 1,232 requests and generated 315,392 tokens. Short isolated AIV tests overlapped CPU weight loading on four starts. No other experiment overlapped client timing.
* [http_pairs.csv](http_pairs.csv) preserves both paired percentage changes. Compare only rows with identical prompt, output and cached token counts. Throughput at concurrency eight with a shared prefix fails that check. Prefix hits change how much prefill the server executes.
* [http_chat.csv](http_chat.csv) covers six deterministic chat checks after each run, including top log probabilities when requested. The 48 choice digests match within each case and mode. Bulk throughput checks count responses and tokens. They do not compare the text of every bulk response.

| Mode and prompt | Concurrency | Baseline tokens/s | Candidate tokens/s | Change |
|---|---:|---:|---:|---:|
| TP8 shared | 1 | 48.38 | 52.43 | +8.37% |
| TP8 cold | 1 | 55.49 | 60.51 | +9.05% |
| TP8 shared | 32 | 530.95 | 510.32 | −3.89% |
| TP8 cold | 16 | 302.18 | 287.52 | −4.85% |
| TP8 cold | 32 | 527.04 | 553.40 | +5.00% |
| DP2 cold | 32 | 461.90 | 480.82 | +4.10% |
| DP2 shared | 64 | 868.90 | 958.44 | +10.30% |

These are two samples per arm and shape. DP2 shared concurrency 64 gained 20.19% in one pair and 2.03% in the reverse pair. Its median time to first token increased 13.16%. TP8 shared concurrency 32 had a 39.52% increase in median time to first token. Neither the aggregate rates nor the much faster engine initialization predict all request latencies.

## GLM-5.4 quantized text pilot

The original [FP8 checkpoint](https://huggingface.co/zai-org/GLM-5.4-FP8/blob/main/config.json) contains approximately 705 GiB across 142 shards. Eight cards expose about 488 GiB of total device memory on this host, before runtime allocations. A separate text-only copy uses group-128 INT4 experts with BF16 scales and W8A8 projections. The source files were unchanged. These experiments exercise the local conversion and do not validate parity with full FP8, vision, tools or production serving.

The experimental binary uses the model's tokenizer, chat template, both learned gates and all 78 physical layers. The 26-layer prelude, two passes over 28 shared layers and 24-layer coda produce 106 layer evaluations per main forward pass. It follows the [reference loop and cache logic](https://github.com/huggingface/transformers/blob/253bd4a79290501c0b8872347e2ce5a15a237566/src/transformers/models/glm_loop/modeling_glm_loop.py#L736-L770). On the second visit, attention sees the first visit's indexed keys and its own 128-token sliding window in a single softmax. The two visits occupy different physical pages.

* [Helper kernels](glm54_kernels.csv) compare page translation, joined lists and gated residuals against CPU references. All 26 cases match.
* [Attention](glm54_attention.csv) compares the device sparse operator with a double-precision reference. The minimum per-head cosine similarity exceeds 0.999996 across eight cases.
* [Text generation](glm54_text.csv) compares greedy token IDs with eager execution on the same quantized weights. `p54q` is the three-case preflight. `p54b` includes arithmetic, Chinese, a sequence, code and two retrieval prompts. All 12 graph trials match the eager sequences. The longest input has 2,376 tokens. Trial 0 is eager. Trial 1 can include capture and trial 2 reuses the graph. There is no shared prefix cache between trials.
* Initial engine load took 39.71 s for `p54b`. The 40-token sequence answer ran at 13.96 tokens/s eager and 19.58 tokens/s on the warm graph. Decode rate excludes the first generated token, includes the final EOS check, and can look very low for two- or three-token outputs. These are single-request checks on eight NPUs. They do not establish a quality score or sustained serving rate.

### Speculative decoding and context boundaries

The same pilot loaded the quantized text model and its MTP head on eight 910B2s in TP8 mode. The [extended trials](glm54_text.csv) use `p54m` for the initial short answers and `p54l` for the 13-case run. The latter tested five prompts with a 128-token generation limit and eight retrieval prompts returning three tokens before EOS. There were 24 KV blocks per sequence for these tests.

In each group, trial 0 ran eagerly, trials 1–2 with graph replay and trials 3–4 with graph replay and a draft length of three. The verification step can emit an additional target token and may run past the generation limit. The `draft_hits` column counts successful draft comparisons, including any past the limit. It does not count target bonuses. The stored digest uses little-endian signed 32-bit token IDs. All 52 graph sequences from `p54l` matched their eager reference, including EOS handling. The two graph repetitions also matched in all 26 pairs. Results are ordered and include only one warm observation per case and mode.

| Input | Prompt tokens | Eager decode | Warm graph decode | Warm graph with MTP decode | Warm graph with MTP including prefill |
|---|---:|---:|---:|---:|---:|
| List | 35 | 14.64 | 20.05 | 44.78 | 42.17 |
| Python | 45 | 15.15 | 20.06 | 39.52 | 37.21 |
| Chinese | 41 | 15.15 | 19.94 | 29.51 | 28.37 |
| Crosses 2,048 during decode | 2,027 | 14.28 | 18.43 | 25.76 | 20.34 |
| Sparse from prefill | 2,591 | 14.26 | 18.11 | 29.97 | 21.06 |
| Median, tokens/s | | 14.64 | 19.94 | 29.97 | 28.37 |

These five examples reached the output cap. Decode counts 127 tokens and excludes both prefill and the initial draft. The last column counts all 128 and includes those costs. Combining elapsed time across these examples gives 17.44 tokens/s with warm replay and 27.40 with warm replay plus MTP, including prefill. The three-token cases returned the requested word at 127, 128, 129, 2,047, 2,048, 2,049, 2,176 and 2,559 input tokens. At 2,047 and above these short calls were slightly slower with speculation. The pilot omits network time, simultaneous requests, prompt tokenization and detokenization.

[Draft-length sweep and scale sensitivity](glm54-draft.md) reports the larger test, including cases that changed generated tokens.
