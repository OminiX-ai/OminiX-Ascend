# ADR-0004: MC2 Hardware Verdict, Zero-Sync Prefill (`t_ep <= 2048`), Deep mHC/KV AIV Fusions with 80× `aux_stream` Overlap, Adaptive `spec_k`, and Sub-30s Cold Startup

- **Status**: Accepted & Implemented (Verified End-to-End on 8× Ascend 910B1)
- **Date**: 2026-12-06
- **Supersedes / Extends**: [ADR-0003](ADR-0003-tbo-async-pipeline-and-fast-startup.md), [ADR-0002](ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md), [ADR-0001](ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)
- **Target Hardware**: Huawei Atlas 800T A2 (`8× Ascend 910B1 64 GiB HBM` [`dav-c220` / `arch22`], `192-core Kunpeng-920` across 8 NUMA nodes, `1.5 TiB RAM`, CANN `9.3.0.P257`, HDK `25.3.rc1.2`)
- **Model**: `DeepSeek-V4.1-Flash-1017-w4a8` (`492.49 GiB` = `303.65 GiB` NPU W4A8/W8A8/BF16 + `188.84 GiB` CPU INT8+E8M0 Engram)
- **Crate**: `deepseek-v41-ascend` (Pure Rust + standalone Ascend C, zero Python/PyTorch/Docker)

---

## 1. Context & Problem Statement

ADR-0003 (`2f6167a`, **v5**) pushed 100% byte-identical deterministic inference past the older non-deterministic v3 across all batch sizes (`C=64: 2,305.3 tok/s`, `3.10×` vs vLLM-Ascend) and cut 8-NPU weight loading from `170.9 s` to `41.6–45.1 s/card` (`79.5 s` live `throughput` boot / `73.3 s` live `perf` boot). Full-stack profiling on 8× Ascend 910B1 identified the four remaining engineering frontiers for **ADR-0004 (`v6`)**:

1. **#1 MC2 Fused Comm–Compute & HCCL Tuning**:
   - Probe CANN 9.3 native MC2 operators (`aclnnMatmulReduceScatter / V2`, `aclnnAllGatherMatmul / V2`, `aclnnMoeDistributeDispatchV2 / CombineV2`) and software-pipelined N-split `wo_b + TP4 ReduceScatter` (`main_stream` + `aux_stream`, zero weight re-read) + `HCCL_OP_BASE_FFTS_MODE_ENABLE` / `TASK_QUEUE_ENABLE` on bare-host HDK `25.3.rc1.2`.
2. **#2 Zero-Sync Suffix Prefill & Decode-Mix Protection**:
   - In v5, `ZEROSYNC_MOE_MAX_T_EP` was capped at `128`, forcing every APC suffix prefill (`T = 130..2048`) onto `run_moe_ep8_alltoallv` — which issues **40 host-device synchronizations + D2H expert-count exchanges per prefill**. Eager prefill also issued ~21 synchronous pageable H2D copies, and admitting new requests during speculative decoding discarded already-paid DSpark draft tokens.
3. **#3 Deep Ascend C (`dav-c220-vec`) AIV Fusions, 80× `mhc_pre` Overlap & Adaptive `spec_k`**:
   - Per-step profiling exposed two huge remaining AIV chains across all 40 layers (plus 3 DSpark layers):
     - **SWA KV Post-Matmul (120 launches/step)**: `rms_norm(512) -> partial RoPE[448..512] -> scatter_flat_kv` (`0.61–2.10 ms`).
     - **mHC-4 Sublayer Boundaries (200+ launches/step)**: `aclnnMhcPost -> aclnnMhcPreSinkhornV2 -> rms_norm (+ dynamic_quant)` (`2.08–4.94 ms` for post+norm plus `1.71–3.14 ms` for `80× aclnnMhcPreSinkhornV2`).
   - Crucially, in DeepSeek-V4.1's delayed-premix mHC-4 formulation, the next sublayer's collapsed input `x_in = sum_c pre_mix[c] * hidden[c]` uses **`next_pre` computed by the PREVIOUS sublayer**, NOT the current sublayer's `aclnnMhcPreSinkhornV2`!
   - Furthermore, at high batch (`b_dp = 24..32`, i.e. `C = 48..64` in DP2 / `C = 24..32` in DP1), `K = 5` (`q_len = 6`) pushes target verify to `bc = 192` tokens/DP (`384` tokens/EP8), deep into compute saturation.
4. **#4 Sub-30s Cold Startup (Zero Extra Disk)**:
   - Even after ADR-0003 (`41.6–45.1 s/card`, `73.3–79.5 s` live boot), 8-NPU startup still spent `18.4 s` in `40L non-routed` (`fill = 14.9 s`), `12.6 s` in `dspark`, `4.3 s` in duplicate pinned host alloc/free, and **`20.97 s` in synchronous `store.drop_non_engram_shards()` `munmap` TLB shootdowns**!

---

## 2. Decisions & Hardware Findings

### Decision 1 (#1): CANN 9.3 MC2 Hardware Verdict & SW-Pipelined MC2 Roofline (Honest Hardware Rule)
Deduplicated and completed CANN 9.3 MC2 FFI bindings (`aclnnMatmulReduceScatter / V2`, `aclnnAllGatherMatmul / V2`, `aclnnMoeDistributeDispatchV2 / CombineV2`) in [src/cann/ffi.rs](../../deepseek-v41-ascend/src/cann/ffi.rs) and [src/cann/mod.rs](../../deepseek-v41-ascend/src/cann/mod.rs), and ran isolated 8× Ascend 910B1 probes (`dsv41-ascend-smoke --mc2-bench moe/mrs/agm` and `--sw-mc2-bench`):
- **CANN 9.3 Native MC2 Ops — Confirmed Blocked by Bare-Host HDK `25.3.rc1.2`**:
  - Even pure-AIV MC2 ops call `HcclAllocComResourceByTiling -> Mc2CreateAndLaunchContext -> RunAicpuKfcResInit (libccl_kernel.so)`, failing with `errcode:11002, msg:open so failed` because `TsdClient` reports `IsSupportCommonInterface check was not successful, level[8], tsd support level[255]; device does not support common sink package config info` (preventing `aicpu_hcomm.tar.gz` / `mc2_server.tar.gz` from sinking to device AICPU). Clean bindings & `--mc2-bench` remain ready for HDK `25.5+`.
- **SW-Pipelined N-Split `wo_b + TP4 ReduceScatter` (`--sw-mc2-bench`) — Measured Slower, Not Shipped**:
  - Verified bit-exact (`det_diff = 0`), but doubling `ReduceScatter` adds `+0.31–0.74 ms` HCCL launch/ring latency across every batch size (`0.79 -> 1.10 ms` at `bc=8`, `2.87 -> 3.61 ms` at `bc=192`), outweighing compute-comm overlap -> **discarded per Honest Hardware Rule**.
- **`HCCL_OP_BASE_FFTS_MODE_ENABLE=1 TASK_QUEUE_ENABLE=2`**: Neutral on captured `AclGraph`s under `HCCL_DETERMINISTIC=true` -> keep baseline HCCL env.

### Decision 2 (#2): Zero-Sync Prefill Crossover (`ZEROSYNC_MOE_MAX_T_EP = 2048`), Async Eager Pinned H2D & 1-Step Verify Coalescing
Implemented across [src/model.rs](../../deepseek-v41-ascend/src/model.rs), [src/cann/mod.rs](../../deepseek-v41-ascend/src/cann/mod.rs), [src/dspark.rs](../../deepseek-v41-ascend/src/dspark.rs), and [src/scheduler.rs](../../deepseek-v41-ascend/src/scheduler.rs):
- **8×910B1 Eager MoE Crossover Sweep (`dsv41-ascend-smoke --sw-mc2-bench`)**: Measured `run_moe_ep8_zerosync` vs `run_moe_ep8_alltoallv` across `t_ep = 128..2048` — **ZeroSync wins across the entire range** (eliminating 40 host syncs per suffix prefill while peaking at only ~310 MiB of the 1.5 GiB eager arena):
  - `t_ep = 128`: `27.85 vs 49.32 ms` (**`-21.47 ms`**)
  - `t_ep = 256`: `31.90 vs 49.75 ms` (**`-17.85 ms`**)
  - `t_ep = 512`: `35.59 vs 51.62 ms` (**`-16.03 ms`**)
  - `t_ep = 1024`: `42.84 vs 54.67 ms` (**`-11.83 ms`**)
  - `t_ep = 2048`: `52.35 vs 60.35 ms` (**`-8.01 ms`**)
  - Raised `ZEROSYNC_MOE_MAX_T_EP` from `128 -> 2048`.
- **Zero-Stall Async Pinned Eager H2D**: Added persistent `eager_pinned: Option<PinnedBuf<u8>>` + `reset_eager_pinned()` + `arena_from_slice_async()` on `DeviceCtx`, converting all ~21 synchronous eager prefill uploads in `run_rank_step_eager` and `commit_accepted_c2_carries` to async page-locked DMA.
- **1-Step Speculative Verify Coalescing**: In `scheduler_loop`, when new waiting requests arrive while all active sequences already hold paid-for DSpark drafts (and slots are free), execute that 1 verify step without discarding drafts, skip launching a wasteful DSpark pass in Phase 6a, and immediately admit + batch-prefill all waiting requests on the next step (`DSV41_DISABLE_VERIFY_COALESCE` escape hatch).

### Decision 3 (#3): Three New Bit-Exact Ascend C AIV Kernels (16 Active Production Kernels), 80× `aux_stream` `mhc_pre` Overlap & Hardware-Swept `adaptive_spec_k`
Implemented in [kernels/dsv41_aiv_kernels.cpp](../../deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp), [src/cann/mod.rs](../../deepseek-v41-ascend/src/cann/mod.rs), [src/model.rs](../../deepseek-v41-ascend/src/model.rs), [src/dspark.rs](../../deepseek-v41-ascend/src/dspark.rs), [src/scheduler.rs](../../deepseek-v41-ascend/src/scheduler.rs), and [src/bin/dsv41_ascend_serve.rs](../../deepseek-v41-ascend/src/bin/dsv41_ascend_serve.rs):
- **Kernel 15 — `dsv41_fused_kv_norm_rope_scatter`**: Single-pass UB-resident `rms_norm(512) + interleaved partial RoPE[448..512] + paged KV scatter` (120 -> 40 launches in Target, 9 -> 3 in DSpark + `store_dspark_context_kv`). Hardware verified on NPU 0 (`dsv41-ascend-smoke --aiv-profile`): **`bit_diffs = 0, max_d = 0.00000`** across `bc = 8..192`, **`5.85×–12.24×` faster** (`0.61 -> 0.10 ms` at `bc=8`, `2.05 -> 0.17 ms` at `bc=48`, `2.10 -> 0.33 ms` at `bc=192`).
- **Kernel 16 — `dsv41_fused_mhc_collapse_norm`**: Single-pass `mhc_collapse + rms_norm` for Layer 0, post-Engram Layers 1 & 14, and DSpark Stage 0.
- **Kernel 17 — `dsv41_fused_mhc_post_collapse_norm`**: Single-pass UB-resident `mhc_post` (matching `mhc_post_four.h`'s exact column-indexed `h_res[j * 4 + c]` accumulation order!) + `mhc_collapse(next_pre)` + `rms_norm(gamma)` + optional `dynamic_quant(INT8)`. Hardware verified on NPU 0 (`--aiv-profile`): **`diffs(hid/norm/i8) = 0/0/0`** across `tl = 2..48`, **`3.30×–5.65×` faster** (`2.08 -> 0.63 ms` at `tl=2`, `4.69 -> 0.83 ms` at `tl=32`, `4.94 -> 0.97 ms` at `tl=48`), also fusing Layer 39's final collapse + `weights.norm` and replacing 40× `ffn_rms_norm_bf16_i8`!
- **100% Hidden 80× `aclnnMhcPreSinkhornV2` on `aux_stream` (`1.71–3.14 ms/step` hidden!)**: Because Kernel 17 pre-computes `x_norm_sp` using `next_pre` from the previous sublayer, ALL 40 Attention `mhc_pre_sinkhorn_v2` calls run concurrently on `aux_stream` during `QLI + SMLA + InvRoPE + wo_a + wo_b + TP_RS`, and ALL 40 FFN `mhc_pre_sinkhorn_v2` calls run on `aux_stream` right after `shared_experts` overlapped with `Routed W4A8 MoE + EP8 ReduceScatter` (in BOTH graphed decode/verify and eager prefill, plus DSpark!).
- **Hardware-Swept `adaptive_spec_k` Schedule (`throughput` Shared256 sweep across `C = 16, 32, 48, 64`)**:
  - `b_dp <= 16` (`C <= 32` DP2 / `C <= 16` DP1): **`K = 5`** (best latency & per-user tok/s)
  - `16 < b_dp <= 24` (`C = 48` DP2 / `C = 24` DP1): **`K = 4`** (`2,165.5 tok/s`, **`+7.3%`** agg & `+2.6%` per-user vs `K=5`'s `2,017.8`)
  - `b_dp > 24` (`C = 64` DP2 / `C = 32` DP1): **`K = 3`** (`2,453.4 tok/s` cold-sweep / **`2,622.8 tok/s`** warmed, **`+9.3%`** vs `K=5` warmed, **`+13.8%`** vs ADR-0003!)
  - Updated `dsv41_ascend_serve.rs` `warmup_dspark_graphs` pre-capture pairs to match (`(24, 4)` and `(32, 3)`).

### Decision 4 (#4): Sub-30s Cold Startup (`26.6–30.0 s` Engine Init, `39 s` Full Live Boot, Zero Extra Disk)
Implemented across [src/weights.rs](../../deepseek-v41-ascend/src/weights.rs), [src/safetensors.rs](../../deepseek-v41-ascend/src/safetensors.rs), and [src/model.rs](../../deepseek-v41-ascend/src/model.rs):
- **Root-Cause Discovery #1 (`27.8×` Faster Fresh-Mmap Parallel Transpose)**: Tensor profiling (`DSV41_PROFILE_TENSORS=1`) exposed that column-banded parallel transpose (`wo_b`, `engram.wkv`, `head.weight`, `mtp.2.head`) took `75.5–95 ms / 21 MB` (`0.3 GB/s`) because 32–96 `rayon` threads simultaneously faulted on the same source rows (`mm->mmap_lock` RW-sem contention + L1/TLB prefetcher thrash). Switching `transpose_2d_par_strided` and F32→BF16 transpose to **row-banded parallelism (`R_BLOCK = 128`, `32×32` stack tile)** dropped fresh-mmap `21 MB` transpose from **`75.54 ms -> 2.72 ms` (`27.8×` faster, `7.7 GB/s`)**!
- **Double-Buffered Pinned+HBM Staging (`2× StagingSlot`) & Unified Ping-Pong Pinned Scratch**: Overlaps CPU transpose + async PCIe DMA + `aclnnNpuFormatCast` with zero `Vec` allocs, converts `wo_a` NZ variants on-device (zero redundant PCIe), eliminates per-expert `decode_f32_slice` heap allocs, and shares ONE ping-pong `RoutedHostScratch` pinned pool across both 40L Target W4A8 + 3L DSpark BF16 (cutting `aclrtMallocHost` + `aclrtFreeHost` in half!).
- **Root-Cause Discovery #2 (`-20.97 s` Eliminated Synchronous `munmap` Stall)**: Startup breakdown logging showed `store.drop_non_engram_shards()` blocked `DeepSeekV41Engine::load()` for **`20.97 s`** tearing down 350 GiB of read-only 4 KB PTEs across 192 cores, while moving it to a background thread contended on `mm->mmap_lock` against first-request Engram page faults. Because `MmapShard::open` drops `File` immediately (0 open FDs, 0 anonymous RAM) and `SafeTensorsStore::open` now skips duplicate `engram-1/14.safetensors` (`188.8 GiB`), retaining the 83 read-only shard mmaps on `DeepSeekV41Engine` until process exit eliminates **both** the `20.97 s` cold-boot stall AND all first-request `mmap_lock` jitter!

---

## 3. Startup & Kernel Microbenchmark Summary (Real 8× Ascend 910B1)

| Component / Probe | ADR-0002 (`v4`) | ADR-0003 (`v5`) | **ADR-0004 (`v6`)** | **Gain vs v5 (vs v4)** |
| :--- | :---: | :---: | :---: | :---: |
| **8-NPU Weight Load (`dsv41-load-bench`, per card)** | `168.7–170.9 s` | `41.6–45.1 s` | **`18.6–23.8 s`** | **`1.9×–2.2×` (`7.2×–9.1×`)** |
| **Engine Ready (`DeepSeekV41Engine::load`, `throughput` / `perf`)** | `~195 s` | `72.8 s / 66.3 s` | **`27.7–30.0 s / 26.6–28.8 s`** | **`2.4×–2.5×` (`6.5×+`)** |
| **Live Server Cold Boot (`throughput` / `perf`, incl. 40 `AclGraph`s)** | `~203 s / ~195 s` | `79.5 s / 73.3 s` | **`39 s / 39 s`** | **`2.04× / 1.88×` (`5.2×`)** |
| **Fresh-Mmap `21 MB` `wo_b` Transpose (`col-par` -> `row-par`)** | — | `75.54 ms` | **`2.72 ms`** | **`27.8×`** |
| **Kernel 15 `dsv41_fused_kv_norm_rope_scatter` (40L, `bc=8..192`)** | `0.61–2.10 ms` | `0.61–2.10 ms` | **`0.10–0.33 ms`** (`0` bit diffs) | **`5.85×–12.24×`** |
| **Kernel 17 `dsv41_fused_mhc_post_collapse_norm` (40L, `tl=2..48`)** | `2.08–4.94 ms` | `2.08–4.94 ms` | **`0.63–0.97 ms`** (`0/0/0` diffs) | **`3.30×–5.65×`** |
| **Eager Suffix Prefill MoE (`t_ep=128..2048`, ZeroSync vs A2AV)** | `49.3–60.4 ms` | `49.3–60.4 ms` | **`27.9–52.4 ms`** | **`-8.0` to `-21.5 ms`** |

---

## 4. Byte-Identical Verification Matrix (Real 8× Ascend 910B1)

| Verification Gate | `throughput` (`DP2/TP4/EP8`) | `perf` (`DP1/TP8/EP8`) | Evidence |
| :--- | :---: | :---: | :--- |
| **Unit Tests (`cargo test --release --lib`)** | **5/5 PASS** | **5/5 PASS** | Zero compiler warnings across all bins & libs |
| **Run-to-Run Bitwise Determinism (`R1 == R2`, IDs + FP32 logprobs)** | **6/6 PASS (100%)** | **6/6 PASS (100%)** | `dsv41-parity-check --byte-exact` |
| **Lossless Speculative Decoding (`DSpark MTP K=5 == K=0`)** | **6/6 PASS (100%)** | **6/6 PASS (100%)** | Includes `2,102`-tok long-ctx QLI/C2 (`159.1` / `189.5` avg tok/s; `fib 252.1 tok/s`!) |
| **Live HTTP 3× Repeat + APC Cold vs Warm (`3,427` tok, `cached=0` vs `3,328`)** | **EXACT (`49aacb3b548f`)** | **EXACT (`49aacb3b548f`)** | Cross-topology bit-exact SHA-256 across `TP4` & `TP8`! |
| **Kernel 15 & Kernel 17 Unit Bitwise Parity (`--aiv-profile`)** | **0/0/0 bit diffs** | **0/0/0 bit diffs** | Verified across `bc=8..192` & `tl=2..48` on NPU 0 |

---

## 5. End-to-End Benchmarks (`OminiX v6 ADR-0004` vs `v5 ADR-0003` vs `v4` vs `vLLM-Ascend`)

### 5.1 `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix `~2,956` tok, `APC = 94.7%`, `effort=20`, 256 tok, **100% Byte-Identical**)

| Concurrency | `vLLM-Ascend` | OminiX v4 | OminiX v5 (ADR-0003) | **OminiX v6 (ADR-0004)** | **Gain vs v5** | **Speedup vs vLLM** | **v6 TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | 99.07 | 108.48 (`112.1/u`) | **113.11 (`116.2/u`)** | **+4.3%** (`-20%` TTFT) | **2.62×** | **67.8 ms** |
| **C=4** | 170.61 | 323.50 | 324.59 (`96.7/u`) | **353.23 (`102.0/u`)** | **+8.8%** | **2.07×** | **176.6 ms** |
| **C=8** | 318.35 | 549.35 | 561.32 (`82.4/u`) | **597.33 (`93.1/u`)** | **+6.4%** (`+13%/u`) | **1.88×** | **195.3 ms** |
| **C=16** | 587.31 | 879.84 | 923.16 (`69.6/u`) | **1,005.76 (`77.1/u`)** | **+8.9%** | **1.71×** | **296.1 ms** |
| **C=32** | 1,083.28 | 1,348.02 | 1,481.05 (`55.2/u`) | **1,598.57 (`58.0/u`)** | **+7.9%** | **1.48×** | **412.1 ms** |
| **C=48** | — | — | — | **2,114.57 (`53.4/u`)** | (`K=4` adaptive) | — | **409.6 ms** |
| **C=64** | 744.04 | 2,255.65 | 2,305.34 (`44.3/u`) | **2,453.42 (`47.0/u`)**\* | **+6.4%** (`+6.0%/u`) | **3.30×** | **706.5 ms** |

*\*Note: `2,453.42 tok/s` is the single-pass continuous sweep from cold boot; warmed steady-state `C=64` with `K=3` reaches **`2,622.78 tok/s` (`48.16 tok/s/u`, `701.9 ms` TTFT, `3.53×` vs vLLM)**.*

### 5.2 `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix `~2,956` tok, `APC = 94.7%`, `effort=20`, 256 tok, **100% Byte-Identical**)

| Concurrency | `vLLM-Ascend` | OminiX v4 | OminiX v5 (ADR-0003) | **OminiX v6 (ADR-0004)** | **Gain vs v5** | **Speedup vs vLLM** | **v6 TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | 104.76 | 108.95 (`114.2/u`) | **138.20 (`142.3/u`)** | **+26.8%** | **3.29×** | **60.7 ms** |
| **C=4** | 164.46 | 319.77 | 328.18 (`102.5/u`) | **346.29 (`101.6/u`)** | **+5.5%** | **2.11×** | **167.4 ms** |
| **C=8** | 220.25 | 487.83 | 563.99 (`82.2/u`) | **585.19 (`87.0/u`)** | **+3.8%** | **2.66×** | **219.0 ms** |
| **C=16** | 631.09 | 807.37 | 848.32 (`66.8/u`) | **1,047.99 (`75.5/u`)** | **+23.5%** | **1.66×** | **320.3 ms** |
| **C=24** | — | — | — | **1,301.33 (`66.0/u`)** | (`K=4` adaptive) | — | **300.5 ms** |
| **C=32** | 499.11 | 1,217.96 | 1,356.59 (`51.0/u`) | **1,467.96 (`54.7/u`)** | **+8.2%** | **2.94×** | **517.5 ms** |

### 5.3 Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`, **100% Byte-Identical**)

| Mode & Concurrency | `vLLM-Ascend` | OminiX v5 (ADR-0003) | **OminiX v6 (ADR-0004)** | **Gain vs v5** | **Speedup vs vLLM** | **v6 TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | 102.07 (`56.7 ms`) | **124.38 (`127.0/u`)** | **+21.9%** | **2.75×** | **49.8 ms** |
| **`throughput` Cold `C=8`** | 210.46 | 598.96 (`148.6 ms`) | **658.15 (`89.3/u`)** | **+9.9%** | **3.13×** | **144.0 ms** |
| **`perf` Cold `C=1`** | 48.09 | 114.08 (`61.5 ms`) | **126.20 (`129.5/u`)** | **+10.6%** | **2.62×** | **59.6 ms** |
| **`perf` Cold `C=8`** | 171.13 | 577.27 (`175.7 ms`) | **641.46 (`90.1/u`)** | **+11.1%** | **3.75×** | **135.1 ms** |

### 5.4 Live `octos` (2.1.0) Coding Agent Benchmark (`C=8`, OASP WebSocket, 8 Real Tasks)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Output Tok/s | Output Tokens | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Pure-Rust v6 (Byte-Exact) `C=8`** | `throughput` | **8/8 (100%)** | **75.80 s** | **47.31 s** | **418.1** | 31,687 | **1.65× wall / 1.70× tok/s** |
| OminiX Pure-Rust v5 (Byte-Exact) `C=8` | `throughput` | 8/8 (100%) | 70.55 s | 52.64 s | 402.9 | 28,423 | 1.77× wall / 1.63× tok/s |
| OminiX Pure-Rust v4 (Byte-Exact) `C=8` | `throughput` | 8/8 (100%) | 76.95 s | 53.46 s | 381.6 | 29,365 | 1.63× wall / 1.55× tok/s |
| vLLM-Ascend `C=8` | `throughput` | 8/8 (100%) | 125.08 s | 65.52 s | 246.5 | 30,832 | baseline |

**Headline Takeaway**: **OminiX v6 (100% Byte-Identical)** cuts live 8-NPU cold boot in half again (**`79.5 s -> 39 s`**, engine ready in **`26.6–30.0 s`**), accelerates single-user decode up to **`138.2 tok/s`** (`perf C=1`, **`+26.8%`** vs v5, **`3.29×`** vs vLLM) and **`49.8 ms`** cold TTFT, pushes `C=64` throughput to **`2,453.4 tok/s`** (**`2,622.8 tok/s`** warmed, **`3.30×–3.53×`** vs vLLM), and lowers live `octos C=8` median task wall to **`47.31 s`** (**`418.1 tok/s`**, **8/8 PASS**) while preserving **100% bitwise determinism** across every topology and cache path.
