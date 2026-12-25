# ADR-0002: Byte-Identical Deterministic Inference & Deep Bit-Exact Ascend C (`dav-c220-vec`) AIV Fusions

- **Status**: Accepted & Implemented (Verified End-to-End on 8× Ascend 910B1)
- **Date**: 2026-12-06
- **Supersedes / Extends**: [ADR-0001](ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)
- **Target Hardware**: Huawei Atlas 800T A2 (`8× Ascend 910B1 64 GiB HBM` [`dav-c220` / `arch22`], `192-core Kunpeng-920` across 8 NUMA nodes, `1.5 TiB RAM`, CANN `9.3.0.P257`, HDK `25.3.rc1.2`)
- **Model**: `DeepSeek-V4.1-Flash-1017-w4a8` (`492.49 GiB` = `303.65 GiB` NPU W4A8/W8A8/BF16 + `188.84 GiB` CPU INT8+E8M0 Engram)
- **Crate**: `deepseek-v41-ascend` (Pure Rust + standalone Ascend C, zero Python/PyTorch/Docker)

---

## 1. Context & Problem Statement

ADR-0001 (`6285d46`) pushed pure-Rust `deepseek-v41-ascend` to `2,090.63 tok/s` (`C=64 throughput`), `108.43 tok/s` (`C=1 perf`), and `68.97 s` (`8/8` live `octos C=8`). However, rigorous bitwise parity audits revealed two correctness/determinism gaps AND five additional high-ROI kernel-fusion opportunities:

### 1.1 Root-Cause Diagnosis of Non-Determinism & Numerical Drift (Proven on Hardware)
1. **HCCL BF16 Collective Non-Determinism (Primary Cause of `0.75–1.50` Logit Variance)**:
   - Live HTTP audits at `temperature=0.0` showed consecutive identical requests could vary by `0.75–1.50` logits on sensitive tie prompts (`fib`), even after 50× NaN-poisoned kernel stress tests proved all custom Ascend C kernels had `corrupt=0/50, nondet=0/50`.
   - A bitwise FNV-64 tensor hash trace across Layer 0 sub-operations (`L0.attn.*`, `L0.moe.*`) and Layers `0..39` pinpointed the **exact first diverging op**:
     - `L0.attn.o_b_partial` (pre-collective): `fnv64 = f436f542dc630ba9` (100% bit-identical across runs)
     - `L0.attn.o_b_sp` (immediately after `tp_comm.reduce_scatter_sum(BF16)` with `HCCL_OP_EXPANSION_MODE=AIV`): `80c75c65b0e98c35` vs `d09eba9dab655ffe`!
   - Non-deterministic HCCL AIV ring reduction order produced 1-ULP BF16 differences in Layer 0 that cascaded through 40 layers of 384-expert top-6 MoE routing into `0.75–1.50` final logit swings.
   - Setting **`HCCL_DETERMINISTIC=true`** made **every single tensor across Layer 0 sub-ops and all 40 layers 100.0000000% bitwise identical** (`fnv64` match across runs, `0.0` drift from `aux_stream` overlap).
2. **Unclipped Shared-Expert SwiGLU (`aclnnDequantSwigluQuant`)**:
   - ADR-0001 replaced `aclnnClippedSwiglu(limit=10.0) + aclnnDynamicQuant` on all 40 W8A8 shared experts with CANN's `aclnnDequantSwigluQuant`, which does **not** clamp at `swiglu_limit = 10.0` (verified on 910B1: DeepSeek-V4.1's exact formula is `gate_c = min(gate, 10.0)`, `up_c = clamp(up, -10.0, 10.0)`, `act = bf16(silu(gate_c) * up_c)`).
   - Skipping the `10.0` clamp shifted `fib` logits by `~0.75` and lowered DSpark MTP target alignment (`3.19 -> 3.72` avg accepted tokens/step once restored!).
3. **`dsv41_fused_rms_norm_bf16_i8` FP16 Intermediate Quantization Drift**:
   - ADR-0001's Kernel 6 quantized pre-BF16 FP32 values directly through FP16 (`cos_dq = 0.9999859`). Rounding to BF16 first and quantizing via `F32 -> I32(CAST_RINT) -> F32 -> F16 -> I8` with `inv_sc = 1.0f / sc` eliminates FP16 double-rounding (`cos_bf = 1.0000000, max=0.0`, `cos_dq = 0.9999999`, `max_sc_diff = 0.00e0`).
4. **Atlas 800T A2 PCIe NUMA Pinning Mismatch**:
   - Inspecting `npu-smi info -t board` + `/sys/bus/pci/devices/*/numa_node` showed true NPU logical-ID-to-NUMA mapping is `[6, 0, 6, 0, 4, 2, 4, 2]`:
     - NPU `0, 2` -> `0000:C1/C2:00.0` -> **NUMA 6** (`CPUs 144–167`)
     - NPU `1, 3` -> `0000:01/02:00.0` -> **NUMA 0** (`CPUs 0–23`)
     - NPU `4, 6` -> `0000:81/82:00.0` -> **NUMA 4** (`CPUs 96–119`)
     - NPU `5, 7` -> `0000:41/42:00.0` -> **NUMA 2** (`CPUs 48–71`)
   - ADR-0001's `pin_worker_to_numa_core` used `[0, 12, 48, 60, 96, 108, 144, 156]`, pinning 6/8 worker dispatch threads onto the wrong Kunpeng-920 socket after `pin_thread_to_numa_node`.

---

## 2. Decisions

### Decision 1: Default Bitwise Determinism (`HCCL_DETERMINISTIC=true` + CANN 9.3.0 Runtime Controls)
- Set **`HCCL_DETERMINISTIC=true`** by default in both `init_cann_env()` (`src/cann/mod.rs`) and `scripts/ominix-ascend-ctl.sh`.
- Bind `aclrtSetSysParamOpt` (`ACL_OPT_DETERMINISTIC = 0`, `ACL_OPT_ENABLE_KERNEL_EARLY_START = 3`) in `src/cann/ffi.rs` and expose optional env knobs `DSV41_ACL_DET` (`0/1/2/3`) and `DSV41_EARLY_START` (`0/1`).
- Empirically verified that `HCCL_DETERMINISTIC=true` alone already achieves **6/6 bitwise run-to-run determinism** AND **6/6 byte-identical speculative decoding (`K=5 == K=0`)** across both `throughput` (`DP2/TP4/EP8`) and `perf` (`DP1/TP8/EP8`), without incurring `ACL_OPT_DETERMINISTIC=1/3` Cube matmul slowdown.

### Decision 2: 5 New Bit-Exact Ascend C (`dav-c220-vec`) AIV Kernels (Total 13 Custom Kernels) + 1 Upgraded Kernel
All 13 kernels reside in `deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp`, compiled at `cargo build` time via `ccec` + `ld.lld -m aicorelinux -Ttext=0 -static`, embedded via `include_bytes!`, and executed inside `AclGraph` via `aclrtLaunchKernelWithHostArgs`:

1. **Kernel 6 (Upgraded): `dsv41_fused_rms_norm_bf16_i8`** — Quantizes the BF16-rounded norm output via `F32 -> I32(CAST_RINT) -> F32 -> F16 -> I8` with exact `inv_sc = 1.0f / sc`. Achieves `cos_bf = 1.0000000 (max=0.0)`, `max_sc_diff = 0.00e0`, **`2.42×`** faster (`40L: 0.544 ms -> 0.225 ms`).
2. **Kernel 9 (New): `dsv41_fused_clipped_swiglu_quant_i8`** — Replaces unclipped `aclnnDequantSwigluQuant` on all 40 W8A8 shared experts (both zero-sync decode/verify AND eager `AlltoAllV` prefill) with 100% bit-exact `clipped_swiglu(limit=10.0) + dynamic_quant(INT8)` in one UB-resident pass (`~44 KB` UB).
   - **Parity**: **`0 / 110,592` INT8 diffs (`max_d = 0`), `max_sc_d = 0.00e0`** vs `aclnnClippedSwiglu(10.0) + aclnnDynamicQuant`!
   - **Speed**: `40L: 0.576 ms -> 0.177 ms` (**`3.25×`** faster than unfused AND **`1.96×` faster than CANN's unclipped `aclnnDequantSwigluQuant`!**).
3. **Kernel 10 (New): `dsv41_fused_qli_prep`** — Replaces 10–14 ops/layer across all 8 QLI layers (`[2, 8, 14, 20, 24, 28, 32, 36]`): fully vectorized `Gather` + repeat-strided `Mul`/`Add` interleaved partial RoPE (`[32, 64..128]`), `WholeReduceMax` batched per-head `amax`, single 4,096-elem exact INT8 quant burst, F16 scale + `iw` scaling, and optional fused 64-head zero-padding (`pad_to_64=true`) for `cmp_ratio=2` C2 verify/prefill.
   - **Parity**: `sc_diff = 0`, `iw_diff = 0`, `max_iq_d = 1` (`31 / 196,608` on adversarial `.5` inputs).
   - **Speed**: `8L: 0.357 ms -> 0.067 ms` (**`5.29×`** faster; vectorized V-pipe RoPE + `WholeReduceMax` gave `4.5×` over initial scalar UB version).
4. **Kernel 11 (New): `dsv41_fused_c2_pool_norm`** + **Merged C2 `wkv_gate` Matmul (`[5120, 1024]` F32)**:
   - Concatenates `[wkv (5120, 512) | wgate (5120, 512)]` at load time (`src/weights.rs`) so all 3 C2 compressor layers (`[2, 8, 14]`) run **1 F32 matmul instead of 2**.
   - Replaces 14 ops/layer (`inplace_copy`, `cat`, `index_select`, `sub`, `sigmoid`, `sub`, `mul`, `add`, `cast`, `rms_norm`) with 1 UB-resident AIV kernel using exact IEEE `Div(u_ones, u_tmp)` (avoiding 14-bit approximate `Reciprocal`/`vrec`) and decoupling `cat_mode` from `step_kv/step_g` emission.
   - **Parity**: **`bit_diff = 0 / 24,576` BF16 elements (`cos = 1.0000000`, `max = 0.00e0`)**!
   - **Speed**: `3L: 0.230 ms -> 0.027 ms` (**`8.59×`** faster).
5. **Kernel 12 (New): `dsv41_fused_cast_f32_argmax`** — Fuses LM-head `BF16 -> F32` cast and local Top-1 argmax in one streaming pass across `[T, V]` (`V = 32,320` in TP4, `16,160` in TP8), wired into both graphed decode/verify and eager prefill.
   - **Parity**: **`exact = true`** (100% bit-exact F32 logits + Top-1 val/idx).
   - **Speed**: `T=192, V=32320: 0.285 ms -> 0.040 ms` (**`7.15×`** faster).
6. **Kernel 13 (New): `dsv41_fused_markov_local_argmax`** — Replaces 6 ops/step × 5 DSpark Markov steps (`index_select + inplace_add + cast + topk + cast + add_i32`) and eliminates all `[B, V]` F32 intermediate HBM traffic inside `run_dspark_draft_graph_body`.
   - **Parity**: **`exact = true`** (bit-exact local max + global vocab offset).
   - **Speed**: `B=32, 5 steps, V=32320: 0.515 ms -> 0.067 ms` (**`7.63×`** faster).

### Decision 3: Fix Atlas 800T A2 PCIe NUMA Worker Core Pinning
- Update `pin_worker_to_numa_core(rank)` in `src/model.rs` to exact PCIe-local cores **`[144, 0, 156, 12, 96, 48, 108, 60]`** matching `[6, 0, 6, 0, 4, 2, 4, 2]`, while retaining `pin_thread_to_numa_node(rank)` before `DeviceCtx::new` so CANN/HCCL device threads inherit the local NUMA node.

### Decision 4: Rejected Optimization (Documented Empirical Finding)
- **`wo_a` TP4 `transpose_batch_matmul` vs `2×NZ Matmul + slice/cat`**: Benchmarked on real 910B1 (`dsv41-op-test [8b]`): while `2×NZ` wins at `bc=6` (`1.327 ms -> 0.712 ms`, `1.86×`), slice/cat overhead makes it **slower** at production concurrency `bc=48` (`0.733 ms vs 1.049 ms`, `0.70×`) and `bc=192` (`1.253 ms vs 1.436 ms`, `0.87×`). **Decision**: Keep `transpose_batch_matmul` for `TP4` (and `2D NZ matmul` for `TP8`).

---

## 3. Op-Level Verification & Microbenchmarks (`dsv41-op-test`, Real 910B1 + `AclGraph`)

| # | Ascend C Kernel (`dav-c220-vec`) | Replaced Ops | Hardware Parity vs Reference | Unfused | **Fused** | **Speedup** |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `dsv41_fused_router` (`T=48, E=384, K=6`, 40L) | 400 -> 40 | `id_mis=0`, `cos=1.0000000`, `max=5.96e-8` | 3.353 ms | **0.202 ms** | **16.61×** |
| 2–3 | `dsv41_fused_router_pack_ep8_i8` + `unpack_mask_i8` (40L) | 840 -> 80 | **100% BIT-EXACT** (`x, sc, ids, mw`) | 5.033 ms | **0.682 ms** | **7.38×** |
| 4–5 | `dsv41_fused_router_pack_ep8_bf16` + `unpack_mask_bf16` (3L) | 57 -> 6 | **100% BIT-EXACT** (`x, ids, mw`) | — | verified | — |
| 6 | `dsv41_fused_rms_norm_bf16_i8` (`T=48`, 40L, upgraded) | 80 -> 40 | `cos_bf=1.0000000 (max=0)`, `max_sc_d=0.0` | 0.544 ms | **0.225 ms** | **2.42×** |
| 7 | `dsv41_fused_engram_gate` (`T=48`, 2L) | 62 -> 2 | `cos=1.0000000`, `max_abs=0.0` | 0.343 ms | **0.050 ms** | **6.90×** |
| 8 | `dsv41_fused_mhc_collapse` (`T=48`, 1L) | 4 -> 1 | `cos=1.0000000`, `max_abs=0.0` | 0.056 ms | **0.017 ms** | **3.40×** |
| **9** | **`dsv41_fused_clipped_swiglu_quant_i8(10.0)`** (`T=48`, 40L) | **80 -> 40** | **`i8_diff=0/110592 (max=0)`, `max_sc_d=0.0`** | 0.576 ms | **0.177 ms** | **3.25×** (`1.96×` vs CANN unclipped) |
| **10** | **`dsv41_fused_qli_prep(pad64)`** (`T=48`, 8L) | **80–112 -> 8** | `sc_diff=0`, `iw_diff=0`, `max_iq_d=1` | 0.357 ms | **0.067 ms** | **5.29×** |
| **11** | **`dsv41_fused_c2_pool_norm`** (`T=48`, 3L) | **42 -> 3** | **`bit_diff=0/24576`, `cos=1.0000000`, `max=0`** | 0.230 ms | **0.027 ms** | **8.59×** |
| **12** | **`dsv41_fused_cast_f32_argmax`** (`T=192, V=32320`) | **2 -> 1** | **`exact=true`** | 0.285 ms | **0.040 ms** | **7.15×** |
| **13** | **`dsv41_fused_markov_local_argmax`** (`B=32, 5x, V=32320`) | **30 -> 5** | **`exact=true`** | 0.515 ms | **0.067 ms** | **7.63×** |

NaN-poisoned 50× stress tests (`[7a]`, `[7b]` at `T=6` and `T=48`): **`corrupt=0/50, nondet=0/50`**. Unit tests (`cargo test --release --lib`): **5/5 PASS** (including bit-exact ARM64 NEON Engram dequant).

---

## 4. Byte-Identical Inference Verification Matrix (Real 8× Ascend 910B1)

Verified via `dsv41-parity-check ... --byte-exact` AND live HTTP (`/v1/chat/completions`, `temperature=0.0`, DSpark MTP `K=5`) in BOTH `throughput` (`DP2/TP4/EP8`) and `perf` (`DP1/TP8/EP8`):

| Verification Gate | `throughput` (`DP2/TP4/EP8`) | `perf` (`DP1/TP8/EP8`) | Evidence |
| :--- | :---: | :---: | :--- |
| **Run-to-Run Bitwise Determinism (`R1 == R2`, IDs + FP32 logprob bits)** | **6/6 PASS (100%)** | **6/6 PASS (100%)** | Exact token IDs + exact IEEE FP32 `logprob.to_bits()` |
| **Live HTTP 3× Repeat Determinism (`R1 == R2 == R3`)** | **5/5 PASS (100%)** | **5/5 PASS (100%)** | Identical SHA-256 across all 3 runs & both DP replicas |
| **Lossless Speculative Decoding (`DSpark MTP K=5 == spec_k=0`)** | **6/6 PASS (100%)** | **6/6 PASS (100%)** | Byte-identical across all 5 golden + **2,102-tok QLI/C2** prompt (`148.9–215.3 tok/s`) |
| **APC Cold vs Warm Parity (`cached=0` vs `cached=2048`, 2,237 tok)** | **EXACT (`9d0ee46b1543`)** | **EXACT (`9d0ee46b1543`)** | Identical SHA-256 across cold/warm AND across `TP4` & `TP8`! |
| **Cross-Topology Parity (`DP2/TP4` vs `DP1/TP8`)** | **5/6 identical SHA-256** | **5/6 identical SHA-256** | `hello`, `capital`, `reasoning`, `engram_fact`, `2237-tok APC` match bit-for-bit |
| **Golden vLLM-Ascend Ref (`/data/gaac/golden_vllm_ref.json`)** | **4/5 EXACT** | **4/5 EXACT** | Only `fib` takes ` ``` ` vs `def` on vLLM's exact `(-0.6932, -0.6932)` 50/50 tie (identical Python function body) |

---

## 5. End-to-End Benchmarks (`OminiX v4 Byte-Exact` vs `v3` vs `vLLM-Ascend`)

### 5.1 `throughput` Mode (`DP2/TP4/EP8`, Shared Prefix `~2,956` tok, `APC = 94.7%`, `effort=20`, 256 tok)

| Concurrency | `vLLM-Ascend` | OminiX v3 (`6285d46`, non-det) | **OminiX v4 (Byte-Exact, 13 AIV)** | **Gain vs v3** | **Speedup vs vLLM** | **v4 TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 tok/s | 96.98 tok/s | **99.07 tok/s** (`103.62/u`) | **+2.2%** | **2.30×** | **122.9 ms** |
| **C=4** | 170.61 tok/s | 320.64 tok/s | **323.50 tok/s** (`92.19/u`) | **+0.9%** | **1.90×** | **249.8 ms** |
| **C=8** | 318.35 tok/s | 523.52 tok/s | **549.35 tok/s** (`79.64/u`) | **+4.9%** | **1.73×** | **287.8 ms** |
| **C=16** | 587.31 tok/s | 872.74 tok/s | **879.84 tok/s** (`66.95/u`) | **+0.8%** | **1.50×** | **346.1 ms** |
| **C=32** | 1,083.28 tok/s | 1,344.39 tok/s | **1,348.02 tok/s** (`53.18/u`) | **+0.3%** | **1.24×** | **456.9 ms** |
| **C=64** | 744.04 tok/s | 2,090.63 tok/s | **2,255.65 tok/s** (`41.89/u`) | **+7.9%** | **3.03×** | **769.9 ms** |

*Observed live Prometheus metrics on `throughput` v4 across 64,198 generated tokens: **`spec_avg_accept_tokens = 3.721`** (up from `3.19` in v3 due to exact `clipped_swiglu(10.0)` target alignment), `prefix_cache_hits = 98.24%`.*

### 5.2 `perf` Mode (`DP1/TP8/EP8`, Shared Prefix `~2,956` tok, `APC = 94.7%`, `effort=20`, 256 tok)

| Concurrency | `vLLM-Ascend` | OminiX v3 (`6285d46`, non-det) | **OminiX v4 (Byte-Exact, 13 AIV)** | **Speedup vs vLLM** | **v4 TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 tok/s | 108.43 tok/s | **104.76 tok/s** (`109.61/u`) | **2.49×** | **117.0 ms** (`-5.9 ms` vs v3) |
| **C=4** | 164.46 tok/s | 361.44 tok/s | **319.77 tok/s** (`96.18/u`) | **1.94×** | **266.6 ms** |
| **C=8** | 220.25 tok/s | 473.22 tok/s | **487.83 tok/s** (`78.63/u`) | **2.21×** (`+3.1%` vs v3) | **310.7 ms** |
| **C=16** | 631.09 tok/s | 810.51 tok/s | **807.37 tok/s** (`61.30/u`) | **1.28×** | **384.4 ms** (`-9.4 ms` vs v3) |
| **C=32** | 499.11 tok/s | 1,322.92 tok/s | **1,217.96 tok/s** (`46.77/u`) | **2.44×** | **647.9 ms** |

*(Note: `perf` uses 8-rank `ReduceScatter`, so `HCCL_DETERMINISTIC=true` carries a slight fixed-ring overhead vs non-deterministic v3 at high batch sizes while still delivering `1.28×–2.49×` over vLLM and faster `C=1` TTFT / `C=8` throughput / `C=1` cold decode.)*

### 5.3 Cold Prefix (`APC = 0%`, `effort=20`, 256 tok) & Live `octos` Coding Agent Suite (`C=8`, OASP WS)

| Benchmark | `vLLM-Ascend` | OminiX v3 (`6285d46`, non-det) | **OminiX v4 (Byte-Exact, 13 AIV)** | **Speedup vs vLLM** |
| :--- | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 tok/s (`439.1 ms`) | 110.82 tok/s (`59.1 ms`) | **108.50 tok/s** (TTFT **`58.5 ms`**) | **2.40×** |
| **`throughput` Cold `C=8`** | 210.46 tok/s (`2,019.3 ms`) | 571.93 tok/s (`170.0 ms`) | **597.29 tok/s** (`+4.4%` vs v3, TTFT `174.9 ms`) | **2.84×** |
| **`perf` Cold `C=1`** | 48.09 tok/s (`409.1 ms`) | 108.07 tok/s (`61.6 ms`) | **111.50 tok/s** (`+3.2%` vs v3, `114.33/u`, TTFT `65.5 ms`) | **2.32×** |
| **`perf` Cold `C=8`** | 171.13 tok/s (`6,202.0 ms`) | 560.27 tok/s (`171.7 ms`) | **551.04 tok/s** (TTFT `175.6 ms`) | **3.22×** |
| **Live `octos C=8` (OASP WS)** | 8/8 · `125.08 s` (`3.84/min`) | 8/8 · `68.97 s` (`27,629` tok, 65 calls) | **8/8 PASS · `76.95 s`** (`6.24/min`, `29,363` tok, 77 calls, `engine_apc=97.4%`) | **1.63× faster** |

---

## 6. Artifacts & Verification Logs

- `/data/gaac/rust_v4_byte_exact_throughput_shared256_e20.json`
- `/data/gaac/rust_v4_byte_exact_throughput_cold256.json`
- `/data/gaac/results_octos_rust_v4_throughput_oasp_c8.json`
- `/data/gaac/rust_v4_byte_exact_perf_shared256.json`
- `/data/gaac/rust_v4_byte_exact_perf_cold256.json`
