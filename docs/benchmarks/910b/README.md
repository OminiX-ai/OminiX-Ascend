# Ascend 910B performance and correctness checks

These tables describe independent experiments. Compare the two arms within a row. Avoid multiplying speedups across rows. The measurements below use CANN 9.3 on 910B2. The [910B1 data](910b1) were collected earlier. After the two B1 hosts were reserved for DeepSeek service, all experiments used B2.

## Which numbers apply to my workload?

| Model family | Setting | Reference → candidate | Data and scope |
|---|---|---:|---|
| DeepSeek-V4.1-Flash-1214 | TP8, 7 text prompts, 455 tokens with prefill and on-demand graph capture | 28.61 → 36.96 tokens/s | [One active request](910b2/deepseek_tp8/recheck/README.md), two rounds of four processes, no draft verification. |
| DeepSeek-V4.1-Flash-1214 | TP8, 1,920 × 1,080 image encoding | 1,027.84 → 412.57 ms | [Image encoder](910b2/deepseek_vision/README.md) and [contribution to HTTP latency](910b2/deepseek_vision/requests.md). |
| DeepSeek-V4.1-Flash-1214 | TP8, one request, greedy graph replay | 42.50 → 49.14 tokens/s | [Replicated residuals](910b2/deepseek_tp8/README.md), 445 replay calls per process. Both versions use the same expert kernel. |
| GLM | TP8, prefill on a 78-layer fixture | 1.0555× median | [FP16 expert schedule](910b2/routed_w4/README.md), relative to the previous short-input tuning. The measured cases also improved on the 64-layer DP2/TP4 fixture. |
| Mistral-5 | TP8, per-rank expert scratch | 2,740.5 → 1,344 MiB | [Arena allocations](910b2/mistral_arena.csv), four-block synthetic model. These are tensor sizes, not measured total HBM savings. |
| Qwen-Image-2.1 Turbo | SP8, 2,048 × 2,048, 8 steps | 2,695.6 → 1,981.1 ms | [Warm requests](910b2/image_load.csv). Model load fell from 38.07 to 7.45 s. |
| Qwen3-ASR-1.7B | 14 clips totaling about 103 seconds | 286.5 → 246.5 ms | [Four processes](910b2/speech_final.csv). Readiness fell from 28.20 to 7.41 s. |
| Qwen3-TTS-12Hz-1.7B | Eight streams | 609.5 → 491.2 ms | [Same utterances](910b2/speech_final.csv). Warm single-stream time to first audio fell from 34.03 to 30.80 ms. |
| MiniMax-H3 | 768 × 448, two seconds, quantized cache | 148.03 → 24.86 s | [Wall clock including files and teardown](910b2/h3.md). Reusing the text embedding too gives 27.09 → 18.27 s. |

## Text inference

- The [HTTP runs](910b2/http-and-glm54.md) include network and scheduling. The original HTTP comparison predates the mixed W4A16 implementation. The [head](910b2/bf16-vocabulary.md), [rotation](910b2/decode-rotations.md), [live packet](910b2/live_padding.md) and [router](910b2/router.md) measurements have their own references.
- The [GLM engine experiments](910b2/glm-engine.md) use converted weights from GLM‑5.4 with the GLM‑5.3 runtime. The [GLM‑5.4 text pilot](910b2/glm54-draft.md) additionally runs the two gates and a second execution of the loop layers. See [the second-pass cache](910b2/glm54_window/README.md) for the single-sequence constraint and rejected sparse index change. We did not measure a native GLM‑5.3 checkpoint on these B2 hosts.
- The [Mistral expert dequantization](910b2/mistral_mxfp4.csv) and [matrix-vector product](910b2/mistral_gemv.csv) medians were 1.445× and 1.480× across 65 and 14 shapes. The 27 indexed [joint KV reads](910b2/mistral_cache.csv) had a 3.277× median. Two [graph settings](910b2/mistral_graph.csv) each matched 546 rows of logits against their own eager arithmetic. Full 422B weights were unavailable on B2. The earlier [B1 experiments](910b1/mistral_model.csv) have different residency settings.
- [TP8 profiling](910b2/profile/README.md) measures one rank and accounts for overlap in the timeline. Timed engine comparisons run without profiling or intermediate-output checks. The [projection study](910b2/projections/README.md) explains why moving a faster isolated kernel into a model can still slow down generation.

## Media checks

The speech runs used baseline, candidate, candidate, baseline order. The 14 transcripts and nine waveforms retained the same digests. The image runs use two fresh processes per side with six warm calls each. The reported engine latency is the median of the two within-process medians. File cache state affects load times.

The VAE now covers tails that previously went unwritten. Three rectangular PNGs changed while their [input latents](910b2/image_model.csv) matched. Check [non-aligned rows](910b2/vae.csv) against an independent calculation or padded execution. Ten [same-process image requests](910b2/image_layout.csv) matched fresh inputs at the same parallelism, including width and height swaps. No cross-parallelism equivalence or subjective quality score is implied.

For H3, the 15 [runs](910b2/h3_samples.csv) each matched five reference files. The fresh conversion result has one pair. The cached comparisons have two pairs per group. These are short two-step checks.

## Recompute the summaries offline

Run from this directory using Python 3 and the standard library. These commands read the recorded samples. They do not launch device workloads.

~~~bash
python3 check_models.py
python3 check_replays.py
python3 910b2/routed_w4/check_prefill.py
python3 910b2/glm54_window/check.py
~~~

For individual hardware comparisons, see the tests under `tests/` and the reproduction guide in the measurement package. The [optimization log](../../../B2_AIV_OPTIMIZATION_CONTRACT.md) tracks the separate controls, limitations and rejected changes.
