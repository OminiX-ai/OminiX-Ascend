# ADR-0001: CANN 9.3.0 Kernel Fusions, Standalone Ascend C (`dav-c220`) Kernels, and Kunpeng-920 NEON/NUMA Optimizations for `deepseek-v41-ascend`

- **Status**: Accepted — Implemented & Verified (2026-12-06)
- **Date**: 2026-12-06
- **Crate**: `deepseek-v41-ascend` (`OminiX-Ascend`, branch `feat/rust-dsv41-ascend`)
- **Target Hardware**: Huawei Atlas 800T A2 (`8× Ascend 910B1 64 GiB HBM`, `dav-c220` / `arch22`, `192-core Kunpeng-920`, 8 NUMA nodes, `1.5 TiB RAM`, CANN `9.3.0.P257`)

---

## 1. Context & Verified Baseline

After introducing fused W4A8 MoE (`aclnnGroupedMatmulSwigluQuantWeightNzV2`), bit-exact Engram BF16 conversion, and pre-captured `AclGraph`s up to `(b_cap=32, K=5)` (commits `fc3a159` / `24ccb35`), pure-Rust `deepseek-v41-ascend` beats `vLLM-Ascend` across all 17 tested concurrency points (`1.19×`–`2.91×`) and passes 16/16 live `octos` coding tasks (`1.52×`–`2.07×` faster):

| Baseline Metric (`24ccb35`) | `C=1` | `C=4` | `C=8` | `C=16` | `C=32` | `C=64` | Live `octos C=8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`throughput` (`DP2/TP4/EP8`)** | 85.88 tok/s (`130.9 ms`) | 283.69 | 466.47 | 728.46 | 1,298.40 (`471.4 ms`) | 2,064.31 (`807.9 ms`) | **8/8 PASS · 82.40 s** (`5.83/min`) |
| **`perf` (`DP1/TP8/EP8`)** | 100.73 tok/s (`134.3 ms`) | 284.30 | 450.84 | 752.23 | 1,201.65 (`673.3 ms`) | — | — |

### Hot-Path Op Audit

Static inspection of the graphed decode/verify step reveals **~2,800+ individual NPU kernel launches per 40-layer target step** plus **~200 launches per 3-layer DSpark draft step**:

- **`run_moe_ep8_zerosync` (`35` ops × `40` layers = `1,400` ops/step)**:
  - **10 tiny vector ops** for the DeepSeek-V4.1 `sqrt(softplus)` router (`cast -> softplus -> sqrt -> add -> topk -> gather -> reduce_sum -> div -> inplace_muls -> cast`) — also repeated in 3 DSpark layers (**430 launches/step**).
  - **11 tiny pack/unpack/mask ops** around `ep_comm.all_gather` (`cat`, `5× inplace_copy_acl`, `ge_scalar_i32`, `lt_scalar_i32`, `bitwise_and`, `s_where`, `cast`) — **440 launches/step**, plus `ep_comm.all_gather` broadcasts **8×** token copies to all NPUs and `ep_comm.reduce_scatter_sum` reduces **8×** full BF16 buffers.
  - **2 separate ops** for `rms_norm` + `dynamic_quant` right before MoE (**40 redundant HBM round-trips**).
  - **2 separate ops** for shared-expert `clipped_swiglu` + `dynamic_quant` on `aux_stream` (**40 redundant HBM round-trips**).
  - Unfused `GMM2` + `moe_token_unpermute` materializing `[num_pairs, 5120]` BF16 (`23.6 MB × 40 = 944 MB/step` at `C=64`).
- **`run_engram_layer` (`34` ops × `2` layers = `68` ops/step)**:
  - `8× mul`, `4× cast`, `mean`, `adds`, `rsqrt`, `reduce_sum`, `abs`, `clamp_min`, `sqrt`, `neg`, `lt_scalar`, `s_where`, `sigmoid`, `inplace_add`.
- **Host CPU (`engram.rs`, `188.84 GiB` host RAM)**:
  - `EngramTables` are `mmap`'d without NUMA-local placement (`MADV_HUGEPAGE`), and global `rayon` threads span all 8 Kunpeng-920 NUMA sockets without DP-to-PCIe-root affinity or software prefetching (`prfm pldl1keep`).

---

## 2. CANN 9.3.0 Ground-Truth Hardware Support Audit (`ascend910b` vs `ascend950`)

Auditing `/data/cann/cann-9.3.0.P257/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/` established which CANN 9.3.0 fused operators actually ship binaries for **Ascend 910B1 (`dav-c220` / `arch22`)** versus **Ascend 950 (`dav-c310` / `arch35`) only**:

| CANN 9.3.0 Fused Operator | `ascend910b` Bins | Target Architecture | Action in This ADR |
| :--- | :---: | :---: | :--- |
| `aclnnMoeDistributeDispatchV2` | **26** (`a2.json`) | 910B1 (`arch22`) | **Evaluated — blocked on bare-host HDK `25.3.rc1.2` (`RunAicpuKfcResInit` `errcode:11002`); replaced by custom Ascend C fused router+pack/unpack+mask** |
| `aclnnMoeDistributeCombineV2` | **4** (`a2.json`) | 910B1 (`arch22`) | **Evaluated — same bare-host KFC AICPU restriction as DispatchV2** |
| `aclnnGroupedMatmulFinalizeRoutingWeightNzV2` | **3** (`a8w4_msd`) | 910B1 (`arch22`) | **Deferred (FP32 output requires cast vs BF16 `GMM2` + `unpermute`)** |
| `aclnnRmsNormDynamicQuant` | **4** | 910B1 (`arch22`) | **Superseded for FFN by custom Ascend C `dsv41_fused_rms_norm_bf16_i8` (single UB pass emitting BOTH `y_bf16` for router AND `(y_i8, y_sc)` for experts!)** |
| `aclnnDequantSwigluQuant` | **3** | 910B1 (`arch22`) | **Adopted for all 40 shared experts (`1.56×` faster, `cos=0.999993`)** |
| `aclnnAllGatherMatmulV2` / `aclnnMatmulReduceScatterV2` | **2 / 2** | 910B1 (`arch22`) | **Evaluated — same bare-host KFC AICPU restriction (`RunAicpuKfcResInit` `errcode:11002`)** |
| `aclnnEngramGate` | **0** | Ascend 950 (`arch35`) ONLY | **Replaced by custom Ascend C `dsv41_fused_engram_gate` (`6.90×`, `max_abs=0.0`)** |
| `aclnnMegaMhc` | **0** | Ascend 950 (`arch35`) ONLY | **Keep CANN `mhc_pre_sinkhorn_v2` + `mhc_post`** |
| `aclnnQuantMatmulActivationQuant` | **0** | Ascend 950 (`arch35`) ONLY | **Use `quant_matmul_w8a8` + `DequantSwigluQuant`** |

---

## 3. Architecture Decisions

### Decision 1: Standalone Ascend C (`ccec` -> `ld.lld -m aicorelinux`) for Missing 910B1 Vector Fusions — Not Raw DaVinci Assembly, Not Custom Cube GEMMs
- **Why not raw DaVinci machine assembly?** Huawei does not expose a public DaVinci ISA assembler; the lowest programmable layer on Ascend 910B1 is **Ascend C** compiled via `/data/cann/cann-9.3.0.P257/aarch64-linux/bin/ccec` (`clang 15.0.5`) targeting `--cce-aicore-only --cce-aicore-arch=dav-c220-vec -O2 -x cce -std=c++17` and linked via `ld.lld -m aicorelinux -Ttext=0 <obj> -static` into an `ELF64 EXEC (0x1029)` device binary.
- **Zero-Python runtime integration (`build.rs` + `aclrtBinaryLoadFromData`)**:
  - `deepseek-v41-ascend/build.rs` compiles `kernels/dsv41_aiv_kernels.cpp` into `$OUT_DIR/dsv41_aiv_kernels.elf` at `cargo build` time and embeds it into the Rust binary via `include_bytes!`.
  - Each NPU worker loads the ELF once onto **Vector Cores (AIV)** using `aclrtBinaryLoadFromData` with `ACL_RT_BINARY_LOAD_OPT_MAGIC = 2` and `ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE = 0x4141_5246` (critical: `aclrtBinaryLoad` defaults to Cube magic `0x43554245` and faults with `0x10 Illegal instruction` on AIV vector `MOVEMASK` instructions!).
  - Kernels launch inside both eager streams and `AclGraph::capture` via **`aclrtLaunchKernelWithHostArgs`** (critical: `aclrtLaunchKernel` passes raw host stack pointers as device `PARA_BASE`) using 8-byte-aligned `int64_t`/`uint64_t` scalar parameters and zero ACLNN workspace allocations.
- **8 Implemented Custom Ascend C AIV Kernels (`kernels/dsv41_aiv_kernels.cpp`, 893 LOC)**:
  1. **`dsv41_fused_router`**: Vectorized hardware `ReduceMax(..., calIndex=true)` top-K router (`sqrt(softplus) + gate_bias -> top-K -> renorm * 1.5`) for eager `AlltoAllV` prefill (`13.7×`–`19.2×` speedup, `0` ID mismatches).
  2. **`dsv41_fused_router_pack_ep8_i8`**: Fuses ALL **11 ops** before Target EP8 `AllGather` (10 router ops + 64B-aligned `[T, 5184] I8` pack of `x_i8`, `x_sc`, `topk_ids`, `norm_w`) into 1 AIV launch (**440 -> 40 launches/step**).
  3. **`dsv41_fused_unpack_mask_i8`**: Fuses ALL **10 ops** after Target EP8 `AllGather` (5× `inplace_copy_acl` + `ge` + `lt` + `and` + `where` + `cast`) into 1 AIV launch (**400 -> 40 launches/step**, **100% bit-exact**).
  4. **`dsv41_fused_router_pack_ep8_bf16`**: Fuses ALL **11 ops** before DSpark EP8 `AllGather` (`E=128, K=3` + 32B-aligned `[T, 5136] BF16` pack) into 1 AIV launch (**33 -> 3 launches/draft**).
  5. **`dsv41_fused_unpack_mask_bf16`**: Fuses ALL **8 ops** after DSpark EP8 `AllGather` into 1 AIV launch (**24 -> 3 launches/draft**, **100% bit-exact**).
  6. **`dsv41_fused_rms_norm_bf16_i8`**: Single UB-resident pass loading `gamma[5120]` once per AIV core and emitting **BOTH** `y_bf16` (for router matmul) **AND** `(y_i8, y_sc)` (for shared + routed experts), replacing `rms_norm + dynamic_quant` (**80 -> 40 launches/step**, **`2.39×`** faster).
  7. **`dsv41_fused_engram_gate`**: 910B1-native replacement for Ascend 950-only `aclnnEngramGate`, replacing **31 vector ops** per Engram layer with 1 AIV launch (**62 -> 2 launches/step**, **`6.90×`** faster, `max_abs = 0.0`).
  8. **`dsv41_fused_mhc_collapse`**: Fuses the 4-op final delayed mHC-4 collapse (`cast + mul + reduce_sum + cast`) in both Target and DSpark (`3.64×` faster, `max_abs = 0.0`).
- **Total kernel-launch reduction**: **~945 NPU kernel launches eliminated per target step** + **54 launches eliminated per DSpark draft step** (40-layer `AclGraph` capture time dropped from ~150 ms to `98–103 ms`; all 40 graphs pre-capture in `2.95 s`).
- **What we explicitly do NOT rewrite**: W4A8/W8A8 Fractal-NZ Cube GEMMs (`aclnnGroupedMatmulSwigluQuantWeightNzV2`, `aclnnGroupedMatmulWeightNz`) and `aclnnSparseFlashAttention` already operate near 910B1 Cube peak and remain CANN built-ins.

### Decision 2: CANN 9.3.0 Built-In Fusions & MC2/KFC Driver Compatibility Finding
- **Shared-Expert `aclnnDequantSwigluQuant` (Adopted)**: Replaces `clipped_swiglu + dynamic_quant` on `aux_stream` across all 40 layers (`1.56×` faster, `cos = 0.999993`, eliminates intermediate `[t_local, 2304] BF16` buffer).
- **MC2 / KFC Operators (`aclnnMoeDistributeDispatchV2`, `aclnnMoeDistributeCombineV2`, `aclnnAllGatherMatmulV2`, `aclnnMatmulReduceScatterV2`) — Verified Hardware/Driver Limitation**:
  - `HcclGetCommName` and all 4 MC2 FFI bindings were implemented and probed directly on 8× Ascend 910B1.
  - On this bare-host environment (CANN `9.3.0.P257` user-space over host HDK driver `25.3.rc1.2`), all MC2/KFC operators fail at runtime inside the device AICPU kernel with:
    `AI CPU kernel execution failed, soName=libccl_kernel.so, funcName=RunAicpuKfcResInit, errcode:11002, msg:open so failed`.
  - Root cause: CANN 9.3.0's CMS-signed `aicpu_hcomm.tar.gz` / `mc2_server.tar.gz` KFC server bundles require a matching host HDK driver/AICPU OS image and cannot be dynamically loaded into the older `25.3.rc1.2` embedded AICPU OS without a privileged host driver upgrade.
  - Resolution: Keep our **100% self-contained zero-sync packed EP8 path powered by custom Ascend C `dsv41_fused_router_pack_ep8_*` + `dsv41_fused_unpack_mask_*`** (7.38× faster pack/router/unpack/mask, `-4.35 ms/step`, zero host driver dependency).

### Decision 3: Host Kunpeng-920 ARM64 NEON + Prefetch + Hugepages + PCIe-Local NUMA Pinning
- **Explicit `core::arch::aarch64` NEON + `prfm pldl1keep`** in `src/engram.rs`: Hand-unrolled 16-lane INT8+E8M0 -> BF16 dequantization (`vld1q_s8` -> `vmovl` -> `vcvtq_f32_s32` -> `vmulq_n_f32` -> `vuzp2q_u16`) with 2-head-ahead `prfm pldl1keep` L1 software prefetching across the `188.84 GiB` random-gather Engram tables (unit-tested 100% bit-exact via `test_neon_engram_dequant_bit_exact`).
- **Transparent Hugepages**: Applied `madvise(MADV_RANDOM | MADV_HUGEPAGE)` on both Engram mmaps to slash TLB misses across 189 GiB.
- **Exact Atlas 800T A2 PCIe-Local NUMA Pinning** in `src/model.rs`: Verified `/sys/bus/pci/devices/*/local_cpulist` on the Atlas 800T A2 motherboard (`NPU {0,2} -> NUMA 6 [144..167]`, `{1,3} -> NUMA 0 [0..23]`, `{4,6} -> NUMA 4 [96..119]`, `{5,7} -> NUMA 2 [48..71]`) and pinned each NPU worker thread `rank 0..7` (and its CANN/HCCL dispatch threads) via `libc::sched_setaffinity` while keeping the global `rayon` Engram pool unpinned across all 192 Kunpeng cores.

---

## 4. Verification & Acceptance Gates

Every optimization MUST pass all four gates before merging:
1. **Op-level numerical parity** (`dsv41-op-test` on real Ascend 910B1): `cos >= 0.9999` (or exact bit/ID match for router top-k & unpack/mask), zero NaNs/Infs, including all-zero local-expert edge cases.
2. **`AclGraph` capture & multi-replay stability**: Verified replay determinism across mixed and empty-expert batches with zero graph capture regressions.
3. **End-to-end model coherence & live coding agents**: Coherent greedy outputs (`fib`, reasoning, coding) AND **8/8 (100%) PASS** on live `octos` `C=8` over OASP WebSocket.
4. **Measured performance gain**: Net improvement over the `24ccb35` baseline on `throughput` (`C=1..64`) and `perf` (`C=1..32`), with zero Python inference processes running.

---

## 5. Rollback & Safety Strategy

- Every kernel fusion is guarded cleanly behind verified fallback paths or incremental git commits so any op that degrades latency or fails `AclGraph` capture on 910B1 can be cleanly omitted while preserving all winning fusions.
- No Python, PyTorch, or Docker runtime dependencies may be introduced at any stage.

---

## 6. Verification & Benchmark Results *(Measured on 8× Ascend 910B1, 2026-12-06)*

### 6.1 Op-Level Hardware Parity & Microbenchmarks (`dsv41-op-test`, Real 910B1 + `AclGraph`)

| Fused Kernel | Replaced Ops | Parity vs Reference | Unfused (Step) | **Fused (Step)** | **Speedup** |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `dsv41_fused_router` (`T=16, E=384, K=6`, 40L) | 400 -> 40 | `id_mis=0`, `cos=1.0000000`, `max=5.96e-8` | 2.105 ms | **0.154 ms** | **13.70×** |
| `dsv41_fused_router` (`T=48, E=384, K=6`, 40L) | 400 -> 40 | `id_mis=0`, `cos=1.0000000`, `max=5.96e-8` | 3.519 ms | **0.205 ms** | **17.19×** |
| `dsv41_fused_router` (`T=48, E=128, K=3`, 40L) | 400 -> 40 | `id_mis=0`, `cos=1.0000000`, `max=5.96e-8` | 3.344 ms | **0.174 ms** | **19.21×** |
| `dsv41_fused_router_pack_ep8_i8` + `unpack_mask_i8` (40L) | 840 -> 80 | **100% BIT-EXACT** (`x, sc, ids, mw`) | 5.033 ms | **0.682 ms** | **7.38×** (`-4.35 ms`) |
| `dsv41_fused_router_pack_ep8_bf16` + `unpack_mask_bf16` (3L) | 57 -> 6 | **100% BIT-EXACT** (`x, ids, mw`) | — | verified | — |
| `dsv41_fused_rms_norm_bf16_i8` (`T=48`, 40L) | 80 -> 40 | `cos_bf=1.0000000 (max=0)`, `cos_dq=0.9999859` | 0.499 ms | **0.209 ms** | **2.39×** |
| `dsv41_fused_engram_gate` (`T=48`, 2L) | 62 -> 2 | `cos=1.0000000`, `max_abs=0.0` | 0.343 ms | **0.050 ms** | **6.90×** |
| `dsv41_fused_mhc_collapse` (`T=48`, 1L) | 4 -> 1 | `cos=1.0000000`, `max_abs=0.0` | 0.059 ms | **0.016 ms** | **3.64×** |
| `aclnnDequantSwigluQuant` (Shared Experts, 40L) | 80 -> 40 | `cos=0.9999930` | 0.541 ms | **0.347 ms** | **1.56×** |
| Host ARM64 NEON + `prfm pldl1keep` Engram | scalar -> 16-lane | **100% BIT-EXACT** (`cargo test --lib engram`) | — | verified | — |

### 6.2 End-to-End Benchmarks: `throughput` (`DP2/TP4/EP8`, Shared Prefix, `effort=20`, 256 tok)

| Concurrency | `vLLM-Ascend` | Pure-Rust Baseline (`24ccb35`) | **OminiX v3 (Ascend C + NEON + NUMA)** | **Gain vs Baseline** | **Speedup vs vLLM** | **New TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 tok/s | 85.88 tok/s | **96.98 tok/s** (`101.25/u`) | **+12.9%** | **2.25×** | **121.0 ms** |
| **C=4** | 170.61 tok/s | 283.69 tok/s | **320.64 tok/s** (`94.35/u`) | **+13.0%** | **1.88×** | **239.7 ms** |
| **C=8** | 318.35 tok/s | 466.47 tok/s | **523.52 tok/s** (`77.13/u`) | **+12.2%** | **1.64×** | **276.6 ms** |
| **C=16** | 587.31 tok/s | 728.46 tok/s | **872.74 tok/s** (`65.52/u`) | **+19.8%** | **1.49×** | **352.5 ms** |
| **C=32** | 1,083.28 tok/s | 1,298.40 tok/s | **1,344.39 tok/s** (`51.15/u`) | **+3.5%** | **1.24×** | **451.8 ms** |
| **C=64** | 744.04 tok/s | 2,064.31 tok/s | **2,090.63 tok/s** (`40.98/u`) | **+1.3%** | **2.81×** | **764.5 ms** |

### 6.3 End-to-End Benchmarks: `perf` (`DP1/TP8/EP8`, Shared Prefix, `effort=20`, 256 tok)

| Concurrency | `vLLM-Ascend` | Pure-Rust Baseline (`24ccb35`) | **OminiX v3 (Ascend C + NEON + NUMA)** | **Gain vs Baseline** | **Speedup vs vLLM** | **New TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 tok/s | 100.73 tok/s | **108.43 tok/s** (`113.93/u`) | **+7.6%** | **2.58×** | **122.9 ms** |
| **C=4** | 164.46 tok/s | 284.30 tok/s | **361.44 tok/s** (`103.01/u`) | **+27.1%** | **2.20×** | **269.6 ms** |
| **C=8** | 220.25 tok/s | 450.84 tok/s | **473.22 tok/s** (`71.21/u`) | **+5.0%** | **2.15×** | **175.8 ms** |
| **C=16** | 631.09 tok/s | 752.23 tok/s | **810.51 tok/s** (`61.80/u`) | **+7.7%** | **1.28×** | **393.8 ms** |
| **C=32** | 499.11 tok/s | 1,201.65 tok/s | **1,322.92 tok/s** (`49.13/u`) | **+10.1%** | **2.65×** | **626.7 ms** |

### 6.4 Cold Prefix (`APC = 0%`, `effort=20`, 256 tok) & Live `octos` Coding Agent Suite (`C=8`, OASP WS)

| Benchmark | `vLLM-Ascend` | Pure-Rust Baseline (`24ccb35`) | **OminiX v3 (Ascend C + NEON + NUMA)** | **Gain vs Baseline** | **Speedup vs vLLM** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 tok/s (`439.1 ms`) | 94.37 tok/s (`79.8 ms`) | **110.82 tok/s** (TTFT **`59.1 ms`**) | **+17.4%** | **2.45×** |
| **`throughput` Cold `C=8`** | 210.46 tok/s (`2,019.3 ms`) | 495.53 tok/s (`195.1 ms`) | **571.93 tok/s** (TTFT **`170.0 ms`**) | **+15.4%** | **2.72×** |
| **`perf` Cold `C=1`** | 48.09 tok/s (`409.1 ms`) | 99.55 tok/s (`84.0 ms`) | **108.07 tok/s** (TTFT **`61.6 ms`**) | **+8.6%** | **2.25×** |
| **`perf` Cold `C=8`** | 171.13 tok/s (`6,202.0 ms`) | 498.44 tok/s (`244.1 ms`) | **560.27 tok/s** (TTFT **`171.7 ms`**) | **+12.4%** | **3.27×** |
| **Live `octos C=8` (OASP WS)** | 8/8 · `125.08 s` (`3.84/min`) | 8/8 · `82.40 s` (`5.83/min`) | **8/8 PASS · `68.97 s`** (`6.96/min`, `400.6 tok/s`, median **`46.97 s`**) | **1.19× faster** (`-13.43 s`) | **1.81× faster** |

All four acceptance gates in Section 4 passed with zero compiler warnings, zero runtime Python processes, unchanged speculative acceptance (`3.15–3.19` on bench / `8/8` on live `octos`), and net speedups across all **17/17** concurrency points plus live `octos C=8`.
