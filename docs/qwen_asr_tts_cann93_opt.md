# Qwen3-ASR & Qwen3-TTS CANN 9.3+ Ascend Optimization Architecture

This document summarizes the CANN 9.3+ and custom Ascend C (`dav-c220-vec`) optimizations implemented for **Qwen3-ASR-1.7B** and **Qwen3-TTS-12Hz-1.7B** in `OminiX-Ascend`, covering single-stream latency, batched serving throughput (`OminiX-API` FFI), zero-`llama.cpp` cleanup, and 1-card to 8-card scaling on **Ascend 910B1**.

---

## 1. Bottlenecks Identified in Previous Ascend Support (CANN 8.3/8.5)

| Component | Previous Baseline | Root Bottlenecks |
|---|---|---|
| **Qwen3-ASR Mel** (`mel_spectrogram.cpp`) | `25–42 ms` (`mayun_ref` 9.85s: `40.3 ms`) | Dense `[201 × 128]` filterbank MAC per frame with strided writes + `kiss_fftr_alloc` per call |
| **Qwen3-ASR Audio Encoder** (`audio_encoder.cpp`) | `118–335 ms` | Rebuilds and re-schedules two `ggml-cann` graphs per clip; F32 weights; CPU↔NPU copies between Conv2d and 24L Transformer |
| **Qwen3-ASR Decoder** (`asr_text_decoder_engine.cpp`) | `RTF 0.160–0.228` (`pre_ms=864 ms` cold) | 3 separate prefills per clip (`pre` + `audio` + `post`); F16 ND `lm_head` (`622 MB`) with 2 host syncs + `607 KB` D2H logits + CPU argmax + `8 KB` H2D next-embed per token; no warmup; no C ABI |
| **Shared 28L Backbone** (`talker_cann_engine.cpp`) | `~530 ops/tok`, `4.3 GB` VRAM in S1 W8 | Separate Q/K/V and Gate/Up matmuls; A16W8 dequant overhead without `FRACTAL_NZ`; duplicate F16+INT8 weights; per-position `aclGraph` (up to 4,096 graphs) disabled by default |
| **Qwen3-TTS Code Predictor** (`cp_cann_engine.cpp` + `talker.cpp`) | `32.2 fps` xvec / `23.9 fps` ICL (`~31–42 ms/frame`) | `TALKER_CP_INPLACE_ADDRMSNORM=1` silently disabled `TALKER_CP_ACLGRAPH=1`; 15-group loop performed **30 host syncs + 15 D2H + 15 H2D + 16 separate launches per frame**; CPU `codec_head` + CPU next-frame embedding sum added `~1.8–2.4 ms/frame` |

---

## 2. Implemented Optimizations (Tier-1 + Tier-2)

### 2.1 Ten Custom Ascend C (`dav-c220-vec`) AIV Kernels
- Source: `tools/qwen_common/ascend_kernels/qwen_aiv_kernels.cpp`
- Build script: `tools/qwen_common/ascend_kernels/compile_kernels.sh` (compiles via `ccec --cce-aicore-only --cce-aicore-arch=dav-c220-vec` + `ld.lld` into embedded `73,144`-byte ELF header `qwen_aiv_kernels_elf.h`)
- Runtime launcher: `tools/qwen_common/ascend_kernels/qwen_aiv_runtime.{h,cpp}` (loaded via `dlopen`'d `aclrtBinaryLoadFromData` / `aclrtLaunchKernelWithHostArgs` in `cp_cann_symbols.{h,cpp}` — zero build-time link dependency on `libascendcl.so`)

| # | Kernel Symbol | Function |
|---|---|---|
| 1 | `qwen_fused_add_rmsnorm_quant_i8_f16` | Residual Add + RMSNorm (F32 gamma) + Dynamic per-token INT8 Quant (`D ≤ 2048`) |
| 2 | `qwen_fused_qk_norm_rope_kv_write_f16` | **24/48-core parallel** per-head Q/K RMSNorm + vectorized NEOX RoPE + direct K/V cache scatter using device-side `pos_i32_dev`/`slot_i32_dev` |
| 3 | `qwen_fused_swiglu_quant_i8_f16` | Single-UB-pass SwiGLU + Dynamic INT8 Quant on fused `[gate\|up]` (`inter ≤ 6144`) |
| 4 | `qwen_fused_dynamic_quant_f16_i8` | General per-row F16 → INT8 + F32 scale (`D ≤ 6144`) |
| 5 | `qwen_fused_argmax_embed_f16` | Zero-sync ASR ArgMax over `V=151,936` + next-token F16 embedding copy on NPU (4-byte D2H vs `607 KB`) |
| 6 | `qwen_fused_cp_sample_embed_accum_f16` | Zero-sync TTS CP group Greedy/Top-K categorical sampling (SplitMix64 PRNG) + CP next-input copy + F32-accumulated Talker next-frame embedding sum |
| 7 | `qwen_fused_bias_gelu_f16` | In-place bias add + branchless Abramowitz-Stegun `GELU_erf` / `GELU_tanh` |
| 8 | `qwen_fused_cp_attn_block_i8` | Experimental opt-in (`TALKER_CP_USE_AIV_ATTN=1`) fused UB-resident CP attention block (`S ≤ 32`) |
| 9 | `qwen_fused_flash_decode_gqa_f16` | Experimental opt-in (`TALKER_FLASH_DECODE_AIV=1`) multi-core AIV FlashDecode GQA (`B × 16` cores) |
| 10 | `qwen_fused_tts_next_emb_f16` | Zero-host TTS `codec_emb[g0]` lookup + F32-accumulated `g0_emb + cp_accum + trailing_text[step]` → `cur_dev_` directly on NPU |

> **Hardware A/B Verdict on Ascend 910B1 (`CANN 9.3.0`)**: Live head-to-head testing proved that **24/48-core AIV Kernel 2 (`QK-Norm + RoPE + KV write`) paired with Cube `aclnnFusedInferAttentionScoreV2` (`FIAv2`)** outperforms pure-AIV attention (`Kernel 8` & `Kernel 9`) in both latency and numerical fidelity (`Talker: 3.43 vs 3.49 ms/f`; `CP: 7.20 vs 9.26 ms/f`; `ASR B=1: 3.86 vs 4.19 ms/tok`, exact `0.255%` CER). Accordingly, **Cube `FIAv2` + 24/48-core Kernel 2** is the production default across Talker (`B=1` and batched `B=2..16`) and CP.

### 2.2 Shared 28-Layer Backbone (`TalkerCannEngine` V2)
- Files: `tools/qwen_tts/talker_cann_engine.{h,cpp}`, `tools/qwen_tts/talker_cann_engine_v2.cpp`, `tools/qwen_common/qwen_cann_{quant,nz_ops}.h`
- **Fused W8A8 `FRACTAL_NZ` (`TALKER_W8A8_NZ=1` / `TALKER_CANN93_FAST=1`)**: Fuses `[Q;K;V]` and `[Gate;Up]` per layer, converts INT8 weights to `FRACTAL_NZ_C0_32` via `aclnnNpuFormatCast`, dispatches `aclnnQuantMatmulWeightNz` for **both prefill and decode**, and drops duplicate F16 projection copies (`~4.3 GB → ~1.43 GB` weight VRAM).
- **A16W4 Per-Group-128 (`TALKER_W4_QUANT=1`)**: Optional symmetric group-128 `ACL_INT4` weight packing via `aclnnWeightQuantBatchMatmulV3` (`~720 MB` weight VRAM).
- **6-Bucket Fixed-Shape Cube `FIAv2` Decode `aclGraph` (`TALKER_SINGLE_GRAPH=1`)**: Captures at most 6 position-independent decode graphs (`KV buckets = {64, 256, 512, 1024, 2048, 4096}`), with pre-sized `64 MB` workspace to avoid mid-run recaptures.
- **2-Bucket Captured Batched Decode `aclGraph` (`B=1..16`, KV buckets `{256, 512}`)**: Captures the entire 28-layer batched decode pass (`batch_decode_graphs_[B][bidx]`) using Cube `FIAv2` + tightly packed `[B, kv_len_view]` `pseShift` H2D (`4–7 KB/step`).
- **Zero-Host On-NPU TTS `codec_head` + `codec_emb` + Kernel 10 Next-Frame Builder**: Fuses `28L Talker + Final RMSNorm + W8A8 FRACTAL_NZ codec_head + F32 Cast` into a single captured graph (`forward_decode_tts_step`), hands off post-norm F16 `normed_dev_` and `tts_g0_emb_f16_dev_` directly to CP on the same NPU stream, and builds the next frame's Talker input on NPU via Kernel 10 (`cur_dev_ = g0_emb + cp_accum + trailing[step]`).

### 2.3 Zero-Sync Single-Graph TTS Code Predictor (`CpCannEngine` V2)
- Files: `tools/qwen_tts/cp_cann_engine.{h,cpp}`, `tools/qwen_tts/cp_cann_engine_v2.cpp`, `tools/qwen_tts/talker.cpp`
- Fixes the `TALKER_CP_INPLACE_ADDRMSNORM=1` silent `aclGraph` disable check on CANN 9.3+.
- Uploads all 15 CP codec embedding tables (F16) + 15 W8A8 `FRACTAL_NZ` `lm_head` matrices + 5L W8A8 `FRACTAL_NZ` CP weights onto NPU (`TALKER_CP_ZERO_SYNC=1` / `TALKER_CANN93_FAST=1`), sharing Talker's primary NPU stream for zero cross-stream sync.
- **Fused `T=2` Causal CP Prefill (`run_v2_cp_prefill2_dev_f16_`)**: Combines `pos 0` (`talker_hidden`) and `pos 1` (`g0_emb`) into a single `T=2` 5-layer pass with a static `2×2` causal `pseShift` mask (`innerPrecise=2`), saving **45 kernel launches/frame** (`-0.76 ms/frame` CP, bit-identical WAV output!).
- **Fused Layer-0 `proj_bias`**: Folds CP input projection bias into Layer-0 `launch_add_rmsnorm_quant_i8` (saves 14 launches/frame).
- Unrolls fused `T=2` prefill + all 15 autoregressive RVQ groups (with on-device sampling, next-group embed copy, and Talker next-frame sum) into **one captured `aclGraph`** — cutting host syncs from **30/frame → 1/frame** and D2H traffic from **120 KB → 60 bytes/frame**.

### 2.4 Full Native CANN 9.3 Qwen3-ASR + Batched Serving + Persistent C ABI
- **Thread-Safe Sparse + NEON + OpenMP Parallel Mel** (`tools/qwen_asr/mel_spectrogram.{h,cpp}`): `thread_local` cached `kiss_fftr_cfg` + precomputed sparse non-zero filterbank intervals + ARM64 NEON + `#pragma omp parallel for` across batch clips.
- **Native CANN 9.3 Batched AudioEncoder** (`tools/qwen_asr/native/audio_encoder_cann.{h,cpp}`): Persistent NPU weights, 3× `aclnnConvolution` + 32B-aligned AIV `GELU_erf`, 24L W8A8 `FRACTAL_NZ` Transformer with native `F16` bias (`aclnnQuantMatmulWeightNz` bias, bit-exact `cos=1.000000`, `-73` launches/clip) + bidirectional `FIAv2`, init-time warmup, and **`encode_batch_to_dev_f16`** packing all `B` clips into ONE Conv2d stem + ONE 24L Transformer pass with per-clip padding mask.
- **Zero-Sync ASR Decoder + Batched Prefill + Captured Graphs** (`tools/qwen_asr/native/asr_text_decoder_engine.{h,cpp}`, `talker_cann_engine_v2.cpp`): Caches constant 9-token `pre_tokens` KV prefix once at init, fuses `[audio, post]` into one prefill, batches Stage-1 Talker prefill (`forward_prefill_batch_from_dev_f16`) writing directly into `batch_k_cache_dev_`/`batch_v_cache_dev_` (zero D2D KV copies), quantizes `lm_head` to W8A8 `FRACTAL_NZ` (`296.8 MB`) with captured `lm_head + AIV ArgMax+Embed` `aclGraph` (4-byte D2H), supports `--batch_size N` (`B=1..16`).
- **Persistent C ABI** (`tools/qwen_asr/qwen_asr_api.{h,cpp,version}`): `libqwen_asr_api.so` exporting 7 symbols (`qwen_asr_load`, `qwen_asr_free`, `qwen_asr_transcribe_pcm`, `qwen_asr_transcribe_file`, `qwen_asr_transcribe_batch_pcm`, `qwen_asr_last_timing`, `qwen_asr_string_free`) for direct `OminiX-API` FFI.

### 2.5 Multi-Stream Batched Qwen3-TTS (`B = 1..16`)
- **Multi-Core Batched Kernel 6** (`qwen_fused_cp_sample_embed_accum_f16`): Launches `B` parallel AIV blocks to sample, scatter next-group embeddings, and accumulate Talker next-frame sums for all `B` concurrent streams simultaneously.
- **Batched Single-Graph 15-Group CP (`CpCannEngine::predict_all_groups_batch_from_dev_f16`)**: Captures `B` lockstep streams × fused `T=2` causal prefill + 15 RVQ groups into ONE `aclGraph` (`v2b_frame_graphs_[B]`) — 1 graph replay + 1 sync per frame for all `B` streams.
- **Batched Talker TTS Graph (`TalkerCannEngine::forward_decode_batch_tts_step`) + `TalkerLLM::generate_xvec_batch`**: Captures 28L Talker + W8A8 `FRACTAL_NZ` `codec_head` + F32 Cast for `B` concurrent streams (`--mode xvec --batch_size B --batch_texts "p1|p2|..."`).

---

## 3. Verified Compilation & CPU Parity / Benchmark Results

### Compilation (Verified on ARM64 Linux + CANN 9.3.0)
- `compile_kernels.sh` (`ccec` + `ld.lld`): **PASS** (`73,144 bytes` `dav-c220-vec` ELF, all 10 `qwen_fused_*` symbols exported)
- All 4 zero-`llama.cpp` production targets (`qwen_asr_native`, `libqwen_asr_api.so`, `qwen_tts`, `libqwen_tts_api.so`): **PASS**, `dlopen` verified, zero `libllama` / `llama_*` symbols (`ldd` + `nm -D`)
- Pure C11 header check (`gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only tools/qwen_asr/qwen_asr_api.h`): **PASS**

### CPU Verification & Real-Audio Microbenchmark (`tools/qwen_asr/test_opt_cpu.cpp`)

| Test | Scope | Verified Result |
|---|---|---|
| **Test 1 — AIV ELF** | Embedded `dav-c220-vec` ELF | **PASS** — `73,144 B`, valid ELF64 header, all 10 symbols present |
| **Test 2 — Sparse + NEON Mel** | 14 real WAV clips (`tools/qwen_tts/data/ref_audios`, `103.1 s` total) | **PASS** — `395.98 ms → 58.31 ms` (**`6.79×` single-thread**, further scaled across cores via OpenMP), worst abs diff **`2.38e-7`** |
| **Test 3 — W8A8 Fused QKV** | `[1, 2048] × [2048, 4096]` fused `[Q;K;V]` | **PASS** — `cos_sim = 0.9999182` |
| **Test 4 — A16W4 Group-128** | Exact nibble packing `[-7..+7]` + `[1, 2048] × [2048, 512]` | **PASS** — exact round-trip; Gaussian `cos_sim = 0.993752` |
| **Test 5a — AIV `GELU_erf`** | Abramowitz-Stegun formula over `[-10, 10]` | **PASS** — `max_abs_err = 5.54e-7` vs `std::erff` |
| **Test 5b — SplitMix64 Top-K** | 50,000 categorical draws (`V=2048, K=5`) | **PASS** — `max_prob_err = 0.0017` |

---

## 4. Live Measured Ascend 910B1 CANN 9.3.0 A/B Benchmark Results (Single Card)

All benchmarks below were executed live on **1 single Ascend 910B1 NPU (`device_id=0`, ~2.2–2.5 GB HBM)** with **CANN 9.3.0**, using official **Qwen3-ASR-1.7B** and **Qwen3-TTS-12Hz-1.7B-Base** weights and the canonical 14-clip Chinese+English test set (`tools/qwen_tts/data/ref_audios/`, `103.06 s` total audio; 13 clips with `.txt` ground truth totaling 785 normalized characters).

### 4.1 Qwen3-ASR-1.7B End-to-End A/B Progression (1× Ascend 910B1)

| Configuration | 14-Clip Total / Warm 13-Clip | Warm RTF / Throughput | Warm Stage Avg (Mel / Enc / Gen) | Exact CER (13 GT clips, 785 chars) | Speedup vs Legacy F16 Native | Speedup vs Legacy A16W8 Native | Speedup vs Prior `llama.cpp` (`RTF 0.142–0.160`) |
|---|---|---|---|---|---|---|---|
| **Legacy Native F16** (`ggml-cann` Enc + F16 Talker + F16 `lm_head`) | `8,705.4 ms` / `7,954.3 ms` | `0.0824` / `12.1× RT` | `4.42 / 17.25 / 16.09 ms/tok` (`62.2 tok/s`) | `0.127%` (`1/785`) | `1.00×` | — | `~1.7–1.9×` |
| **Legacy Native A16W8** (`TALKER_W8_QUANT=1` + `ggml-cann` Enc) | `5,766.0 ms` / `5,076.5 ms` | `0.0526` / `19.0× RT` | `4.35 / 16.55 / 8.73 ms/tok` (`114.5 tok/s`) | `0.127%` (`1/785`) | `1.57×` | `1.00×` | `~2.7–3.0×` |
| **Tier-1 CANN 9.3 (`--cann93 B=1`)** | `2,135.7 ms` / `1,901.7 ms` | `0.0197` / `50.8× RT` | `4.52 / 11.43 / 4.23 ms/tok` (`236.4 tok/s`) | `0.255%` (`2/785`) | `4.18×` | `2.67×` | `~7.2–8.1×` |
| **Tier-2 CANN 9.3 (`--cann93 B=1`, Zero `llama.cpp`)** | **`1,868.6 ms` / `1,720.1 ms`** | **`0.01782` / `56.1× RT`** (`55.2×` all-14) | **`4.25 / 10.62 / 3.86 ms/tok` (`259.3 tok/s`)** | **`0.255%` (`2/785`)** | **`4.66×`** | **`3.09×`** | **`~8.0–9.0×`** |
| **Tier-1 CANN 9.3 Batched (`B=8`)** | `900.0 ms` (`103.06 s` audio) | `0.00873` / `114.5× RT` | Eager batched decode | `0.255%` (`2/785`) | `9.67×` | `6.02×` | `~16.3–18.3×` |
| **Tier-2 CANN 9.3 Batched (`B=8`, Captured Batch + LM Graphs)** | `752.0 ms` (`103.06 s` audio) | `0.00730` / `137.1× RT` | OpenMP Mel + Serial Enc + Captured FIAv2 Batch Graph | `0.255%` (`2/785`) | `11.3×` | `7.2×` | `~19.5–21.9×` |
| **Tier-2 CANN 9.3 Batched (`B=14`, Single Wave)** | `588.0 ms` (`103.06 s` audio) | `0.00571` / `175.4× RT` | Serial Enc/Prefill + Captured Decode Graph | `0.255%` (`2/785`) | `14.5×` | `9.2×` | `~24.9–28.1×` |
| **Tier-3 CANN 9.3 Batched (`B=8`, Batched Enc + Batched Prefill)** | **`642.0 ms`** (`103.06 s` audio) | **`0.00623` / `160.5× RT`** | OpenMP Mel + Batched Enc + Batched Prefill + Captured Decode | **`0.382%` (`3/785`)** | **`13.3×`** | **`8.4×`** | **`~22.8–25.7×`** |
| **Tier-3 CANN 9.3 Batched (`B=14`, Full End-to-End Batched)** | **`480.0 ms`** (`103.06 s` audio) | **`0.00466` / `214.7× RT`** | ONE Conv2d + ONE 24L Enc + ONE 28L Prefill + ONE Decode Wave | **`0.382%` (`3/785`)** | **`17.7×`** | **`11.3×`** | **`~30.5–34.4×`** |

Key ASR observations:
- **100% deterministic parity**: `B=1`, `B=8`, and `B=14` produce identical transcripts across all 14 clips (`2/785` character edits vs `1/785` in F16 — a single `she` vs `he` letter difference on `juniper_ref.wav`; 100% match with baseline on all Chinese clips).
- **Zero cold-start cliff**: Init-time `AudioEncoderCann` warmup + `64 MB` pre-sized Talker workspace + captured `lm_head` graph cuts clip-0 overhead from `~234 ms` down to `<15 ms` (`ALL(14) = 55.2× RT` vs `WARM(13) = 56.1× RT`).
- **Persistent C ABI (`libqwen_asr_api.so`)**: Verified end-to-end on NPU 0 via `ctypes` with zero `llama.cpp` dependency.

### 4.2 Qwen3-TTS-12Hz-1.7B End-to-End A/B Progression (1× Ascend 910B1)

Fixed `--seed 42 --max_tokens 200`, 15 RVQ code groups, 24 kHz output (`12.5 Hz` real-time frame rate). Every generated WAV was transcribed back through `qwen_asr_native` to verify round-trip speech intelligibility.

| Mode & Language | Configuration | Frame Rate (`fps`) | `ms/frame` Total (incl. prefill) | Talker `ms/f` (28L) | CP `ms/f` (15 groups) | Speedup vs Legacy F16 | Speedup vs Prev Best A16W8 | Round-Trip ASR Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`xvec` English** (`ellen_ref_24k.wav`) | Legacy Native F16 | `17.6 fps` | `56.68 ms` | `14.57 ms` | `38.94 ms` | `1.00×` | — | Intelligible (`5.45 s`) |
| **`xvec` English** | Prev Best (`TALKER_W8_QUANT=1` + `CP_FUSION` + `LM_HEAD_NPU` + `CP_ACLGRAPH`) | `35.9 fps` | `27.86 ms` | `6.69 ms` | `19.08 ms` | `2.04×` | `1.00×` | Intelligible (`4.89 s`) |
| **`xvec` English** | Tier-1 CANN 9.3 W8A8 NZ + Zero-Sync CP | `67.0 fps` (`5.36× RT`) | `14.93 ms` | `3.94 ms` | `9.01 ms` | `3.81×` | `1.87×` | Intelligible (`5.21 s`) |
| **`xvec` English** | **Tier-2 CANN 9.3 (`W8A8 NZ + On-NPU Head + Kernel 10 + 24-Core K2 + Fused T=2 CP Prefill`)** | **`86.8 fps`** (`6.94× RT`; steady-state **`94.1 fps`**) | **`11.53 ms`** | **`3.43 ms`** | **`7.20 ms`** | **`4.93×`** | **`2.42×`** | **Bit-identical vs non-prefill2** (`5.69 s`, `rms=0.0686`, clean EN ASR) |
| **`xvec` English** | **Tier-2 CANN 9.3 A16W4 + On-NPU Head + Fused T=2 CP** | **`81.9 fps`** (`6.55× RT`) | **`12.21 ms`** | **`4.01 ms`** | **`7.23 ms`** | **`4.65×`** | **`2.28×`** | Clean EN ASR (`5.21 s`, ~50% less Talker weight VRAM) |
| **`xvec` Chinese** (`mayun_ref.wav`) | Prev Best A16W8 + CP Graph | `36.6 fps` | `27.35 ms` | `6.69 ms` | `18.87 ms` | — | `1.00×` | Intelligible (`7.37 s`) |
| **`xvec` Chinese** | Tier-1 CANN 9.3 | `67.7 fps` (`5.42× RT`) | `14.78 ms` | `3.93 ms` | `9.02 ms` | `~3.85×` | `1.85×` | Intelligible (`6.97 s`) |
| **`xvec` Chinese** | **Tier-2 CANN 9.3 Full** | **`84.1 fps`** (`6.73× RT`) | **`11.88 ms`** | **`3.49 ms`** | **`7.53 ms`** | **`~4.78×`** | **`2.30×`** | Clean ZH ASR (`7.45 s`, `rms=0.0995`) |
| **`icl` English** (`ellen_ref_24k.wav`) | Legacy Native F16 | `16.7 fps` | `59.72 ms` | `14.46 ms` | `39.97 ms` | `1.00×` | — | Intelligible (`5.08 s`) |
| **`icl` English** | Prev Best A16W8 + CP Graph | `33.5 fps` | `29.86 ms` | `6.73 ms` | `18.99 ms` | `2.01×` | `1.00×` | Intelligible (`5.32 s`) |
| **`icl` English** | Tier-1 CANN 9.3 | `64.4 fps` (`5.15× RT`) | `15.57 ms` | `4.32 ms` | `8.80 ms` | `3.86×` | `1.92×` | Intelligible (`5.72 s`) |
| **`icl` English** | **Tier-2 CANN 9.3 Full** | **`80.8 fps`** (`6.46× RT`) | **`12.43 ms`** | **`3.53 ms`** | **`7.32 ms`** | **`4.84×`** | **`2.41×`** | Exact EN ASR (`5.32 s`, `rms=0.0594`) |
| **`xvec` EN Multi-Stream (`B=4`)** | **Tier-3 Batched Talker + Batched CP Graph** (4 distinct sentences) | **`188.6 fps`** agg (`15.1× RT`; steady-state **`285 fps`**) | **`5.30 ms/f`** | **`4.86 ms/step`** (`1.22/stream`) | **`9.18 ms/step`** (`2.30/stream`) | **`10.7×`** | **`5.25×`** | All 4 distinct EN streams ASR-verified |
| **`xvec` EN Multi-Stream (`B=8`)** | **Tier-3 Batched Talker + Batched CP Graph** (8 distinct sentences) | **`306.3 fps`** agg (`24.5× RT`; steady-state **`481 fps`**) | **`3.26 ms/f`** | **`5.34 ms/step`** (`0.67/stream`) | **`11.29 ms/step`** (`1.41/stream`) | **`17.4×`** | **`8.53×`** | All 8 distinct EN streams ASR-verified |
| **`xvec` ZH Multi-Stream (`B=8`)** | **Tier-3 Batched Talker + Batched CP Graph** (8 distinct sentences) | **`331.7 fps`** agg (`26.5× RT`; steady-state **`497 fps`**) | **`3.01 ms/f`** | **`5.31 ms/step`** (`0.66/stream`) | **`10.80 ms/step`** (`1.35/stream`) | **`18.8×`** | **`9.06×`** | All 8 distinct ZH streams ASR-verified |

Key TTS observations:
- **Fused `T=2` Causal CP Prefill A/B verified**: `01_xvec_en_t2_prefill2` (`86.8 fps`, `CP=7.20 ms/f`) vs `02_xvec_en_t2_nopref2` (`80.3 fps`, `CP=7.96 ms/f`) produces **bit-identical WAV statistics (`5.69 s, rms=0.0686, peak=0.4064`) and bit-identical round-trip ASR**, while delivering a pure **`+6.5 fps` (`-0.76 ms/f`)** gain.
- **Near-5× end-to-end speedup over Legacy Native F16**: **`4.93×`** on `xvec` EN (`17.6 → 86.8 fps`), **`4.84×`** on `icl` EN (`16.7 → 80.8 fps`), and **`2.70×`–`3.38×`** over prior 910B4 records (`32.2 fps` xvec / `23.9 fps` ICL).
- **Zero-host Talker→CP loop**: Steady-state per-frame decode (`Talker 3.43 ms + CP 7.20 ms = 10.63 ms/frame`) reaches **`94.1 fps` (`7.53×` real-time)** on a single 910B1 card!

---

## 5. Single-Card vs 8-Card Scaling & Zero-`llama.cpp` Architecture

### 5.1 1-Card to 8-Card Linear Scaling (Pure Data Parallelism)
All measured numbers above run on **1 single Ascend 910B1 card (`device_id=0`)** using only **`~2.2–2.5 GB` HBM** out of `64 GB` per card:
- **Aggregate Serving Throughput scales linearly (`~8×` across 8 cards)** by running 1 independent worker per NPU (`device_id=0..7`) with **zero HCCL/cross-card communication**:
  - **Qwen3-ASR-1.7B (`B=14` / card, Tier-3 End-to-End Batched)**: `214.7× RT` (1 card) → **`~1,718× RT` (8 cards, ~28.6 minutes of audio transcribed per wall second)**
  - **Qwen3-ASR-1.7B (`B=1` low-latency)**: `56.1× RT` (1 card) → **`~449× RT` (8 concurrent streams across 8 cards)**
  - **Qwen3-TTS-12Hz-1.7B (`xvec B=1`)**: `86.8 fps` / `6.94× RT` (1 card) → **`~694 fps` / `~55.5× RT` (8 cards)**
  - **Qwen3-TTS-12Hz-1.7B (`xvec B=8` multi-stream, Tier-3)**: `331.7 fps` agg / `497 fps` steady-state (1 card) → **`~2,654 fps` agg / `~3,970 fps` steady-state (`~212×–318× RT` across 8 cards)**
- **Single-request (`B=1`) latency does not scale with card count**: 1.7B weights are already ~1.43 GB W8A8 (~720 MB W4) and kernel-launch/HBM-latency bound; Tensor Parallelism across cards would add HCCL `AllReduce` latency (`56×` per token) and make single-stream latency *slower*. Use 1 card per worker (or multiple workers per card if saturating `64 GB` HBM with independent streams).

### 5.2 Zero-`llama.cpp` Verification
All 4 production targets (`qwen_asr`/`qwen_asr_native`, `libqwen_asr_api.so`, `qwen_tts`, `libqwen_tts_api.so`) are **100% free of `llama.cpp`**:
- Zero `#include "llama.h"`, zero `libllama` / `common` link dependency, zero `QWEN_TTS_LLAMA` code paths (~470 lines removed from `talker.{h,cpp}`, `main.cpp`, `qwen_tts_api.cpp`, and `CMakeLists.txt`).
- Verified compiling without the root `include/` directory on the compiler search path and confirmed via `ldd`, `nm -D`, and `ctypes.CDLL` `dlopen` on all 4 binaries.

### 5.3 Tier-4: Low-TTFA Streaming `xvec` TTS + CANN 9.3 `CANN0` Vocoder Fix

To cut conversational **Time-To-First-Audio (TTFA)** below `200 ms`, Tier-4 adds incremental frame-streaming synthesis across the full C++/C ABI stack (`TalkerLLM::generate_xvec(..., on_frame)`, `QwenTTS::generate_xvec_streaming(...)`, `qwen_tts --stream`, and additive C11 symbol `qwen_tts_synthesize_stream` in `libqwen_tts_api.so`):

1. **CANN 9.3 `ggml-cann` `RmsNorm` Rank Fix** (`ggml/src/ggml-cann/aclnn_ops.cpp`): CANN 9.3 tightened `aclnnRmsNorm` validation (`EZ0013`), requiring `rstd` to match `src`'s 4D rank (`[1, ne1, ne2, ne3]` in GGML layout instead of legacy 3D `[ne1, ne2, ne3]`). Fixing this unlocked the **`CANN0` neural vocoder (`--n_gpu_layers 1`)** on CANN 9.3 (**`12.2×–15.3×` faster** than 16-thread CPU vocoding), cutting Chunk 0 vocode from `861 ms` (CPU) to **`48–71 ms`** (`CANN0`) and end-to-end RTF from `1.755` to **`0.246`** (`4.07×` real-time including full 24 kHz vocoding).
2. **In-Memory Speaker Embedding Cache (`QwenTTS::spk_cache_`)**: Caches extracted ECAPA speaker embeddings by reference audio path, eliminating `~300 ms` of per-request CPU `load_audio + speaker_encoder` latency on repeat voice calls (`0.0 ms` on cache hit).
3. **One-Time Load Vocoder Warmup**: Runs a 5-frame throwaway `forward_chunk(..., prefer_cann=true)` inside `QwenTTS::load()` (skipping unused `standalone_tfm_` when native CANN Talker is active), eliminating `~1.2 s` of cold `aclnn` JIT latency from the first real request.
4. **Overlap-Trim Causal Chunk Stitching**: Emits Chunk 0 at `first_chunk` frames (applying the `150 ms` cold-start trim on Chunk 0 only) and subsequent chunks every `chunk_frames` frames with `overlap_frames` left context (`ctx_start = max(0, emitted - overlap)`, window clamped `<= 96` frames for `CANN0` safety), trimming `(emitted - ctx_start) * 1920` prefix samples.

#### Live Ascend 910B1 Streaming TTFA & Round-Trip ASR Results (Single Card, `CANN 9.3.0`, `--seed 42`)

| Configuration (`xvec`, `chunk=16`, `overlap=16`) | Cold TTFA (uncached voice) | **Warm TTFA (cached voice)** | Chunk-0 Vocode | End-to-End RTF (warm) | Round-Trip Qwen3-ASR |
|---|---:|---:|---:|---:|---|
| EN `CPU` vocoder, `first_chunk=8` (`490 ms`) | `1,959.9 ms` | `985.2 ms` | `861.4 ms` (CPU) | `1.755` (`0.57× RT`) | PASS (verbatim) |
| **EN `CANN0`, `first_chunk=4` (`170 ms`)** | `436.0 ms` | **`133.3 ms`** | **`52.2 ms`** (CANN) | **`0.258` (`3.88× RT`)** | PASS (verbatim) |
| **EN `CANN0`, `first_chunk=8` (`490 ms`, default)** | `499.8 ms` | **`196.9 ms`** | **`70.8 ms`** (CANN) | **`0.259` (`3.86× RT`)** | PASS (verbatim) |
| EN `CANN0`, `first_chunk=12` (`810 ms`) | `564.3 ms` | `251.4 ms` | `86.0 ms` (CANN) | `0.258` (`3.88× RT`) | PASS (verbatim) |
| **ZH `CANN0`, `first_chunk=4` (`170 ms`)** | `473.9 ms` | **`133.1 ms`** | **`48.1 ms`** (CANN) | **`0.246` (`4.07× RT`)** | PASS (verbatim) |
| **ZH `CANN0`, `first_chunk=8` (`490 ms`, default)** | `584.7 ms` | **`200.3 ms`** | **`70.5 ms`** (CANN) | **`0.258` (`3.88× RT`)** | PASS (verbatim) |
| **C ABI `qwen_tts_synthesize_stream` (`fc=8` / early-cancel `fc=4`)** | `516.7 ms` | **`194.9 ms` / `133.6 ms`** | `70.6 ms` / `53.1 ms` | **`0.254` (`3.94× RT`)** | PASS (verbatim) |

All **9/9** generated streamed & non-streamed EN/ZH/C-ABI WAVs passed round-trip Qwen3-ASR verbatim with zero seam glitches; C ABI early cancellation (returning `0` from callback on Chunk 0) terminated cleanly in **`133.8 ms`** total (`rc=0`, 1 chunk received).

### 5.4 Remaining Hardware-Roofline Potentials (Next Wave)

| Optimization Lever | Remaining Bottleneck | Realistic Next Target (1× 910B1) |
|---|---|---|
| **Custom `dav-c220` Cube+Vector Fused W4/W8 GEMV** (merge RMSNorm+Quant+Matmul & SwiGLU+Quant+DownProj; custom W4A8 beats `aclnnWeightQuantBatchMatmulV3` at `M=1`) | 28L Talker (`3.43 ms/f`) & 15-group CP (`7.20 ms/f`) are dispatch-overhead bound (~280 & ~600 kernel launches vs `1.1 ms` W8A8 / `0.56 ms` W4 HBM roofline) | Talker `~1.8–2.2 ms/f`, CP `~3.0–4.0 ms/f` → **TTS `140–180 fps` (`11–14× RT`)**, **ASR `B=1` `80–95× RT`**, **TTFA `<100 ms`** |
| **Continuous / Dynamic Batching (`B=16..32`)** | Static wave batching pads decode to longest utterance in wave | **ASR `350–600+ ×RT`**, **TTS `500+ fps` agg** per 910B1 card |
| **ASR `B=1` Speculative / Multi-Token Decoding** (`K=4` tokens verified per step) | `84%` of `B=1` ASR latency is serial autoregressive decode | **ASR `B=1` `~110–130× RT`** |
| **Zero-`ggml` Direct Safetensors Loading** | `ggml`/`gguf` only remains for GGUF container parsing and peripheral vocoder | Single standalone binary loading official HuggingFace `.safetensors` directly |

---

## 6. Commands to Build & Run Live NPU Benchmarks

```bash
# 1. Recompile Ascend C AIV kernels (already checked in as qwen_aiv_kernels_elf.h)
ASCEND_HOME_PATH=/path/to/cann-9.3.0 tools/qwen_common/ascend_kernels/compile_kernels.sh

# 2. Configure & build with CMake (zero llama.cpp; CANN 9.3 auto-detected via ASCEND_HOME_PATH)
export ASCEND_HOME_PATH=/path/to/cann-9.3.0
cmake -B build -DGGML_CANN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qwen_asr qwen_asr_api qwen_tts qwen_tts_api -j

# 3. Live Qwen3-ASR single-stream & batched benchmarks (CANN 9.3 Tier-2 defaults)
OMP_NUM_THREADS=16 ./build/bin/qwen_asr \
  --model_dir /path/to/qwen3_asr_gguf \
  --audio_dir tools/qwen_tts/data/ref_audios --cann93 --batch_size 1

OMP_NUM_THREADS=16 ./build/bin/qwen_asr \
  --model_dir /path/to/qwen3_asr_gguf \
  --audio_dir tools/qwen_tts/data/ref_audios --cann93 --batch_size 14

# 4. Live Qwen3-TTS single-stream, multi-stream batched, and low-TTFA streaming benchmarks
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m /path/to/qwen3_tts_gguf --tokenizer_dir /path/to/qwen3_tts_gguf --mode xvec \
  -r tools/qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  -t "Welcome to Ascend nine ten B native speech synthesis running on CANN nine point three." \
  --target_lang English -o out.wav

# Low-TTFA streaming TTS with CANN0 vocoder (~133 ms warm TTFA at first_chunk=4, ~197 ms at first_chunk=8)
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m /path/to/qwen3_tts_gguf --mode xvec --n_gpu_layers 1 --n_threads 16 \
  -r tools/qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  -t "Hello, welcome to the voice synthesis system on Ascend." \
  --target_lang English --stream --first_chunk 4 --chunk_frames 16 --overlap_frames 16 \
  --stream_repeat 2 -o out_stream.wav

# Multi-stream batched xvec TTS (B=8 concurrent streams)
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m /path/to/qwen3_tts_gguf --mode xvec --batch_size 8 \
  -r tools/qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  --batch_texts "Stream one.|Stream two.|Stream three.|Stream four.|Stream five.|Stream six.|Stream seven.|Stream eight." \
  --target_lang English -o out_b8.wav
```
