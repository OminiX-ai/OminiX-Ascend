# DeepSeek-V4.1-Flash Pure-Rust CANN 9.3 Architecture (`deepseek-v41-ascend`)

This document describes the implementation architecture of **`deepseek-v41-ascend`**, a standalone pure-Rust + Ascend C (`dav-c220-vec`) inference engine for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) running across **8× Huawei Ascend 910B1 (64 GiB HBM)** NPUs and a 192-core Kunpeng-920 host with **zero Python, zero PyTorch, zero Triton, and zero Docker** at runtime. See [ADR-0001](adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md), [ADR-0002](adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md), [ADR-0003](adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md), [ADR-0004](adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md), and [ADR-0005](adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md) for all **17 custom bit-exact Ascend C AIV kernels (16 active in production)**, **80× `aux_stream` `mhc_pre` overlap**, **ZeroSync suffix prefill (`t_ep <= 2048`)**, **1-step verify coalescing**, **hardware-swept `adaptive_spec_k` (`K=5/4/3`)**, **MC2 HDK `25.3.rc1.2` verdict**, **sub-30s engine init (`39s` full server cold boot)**, and **long-context QSLI + lossless KV preemption**.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Coding Agents"]
        Octos["octos 2.1.0 / OpenAI / OASP WS Clients"]
    end

    subgraph Gateway["OminiX-API Gateway (Native Rust, :8088 + ~/.ominix/oasp.sock)"]
        OASP["OASP WebSocket + OpenAI HTTP Router"]
        ModeCtl["Mode Controller (/v1/ascend/mode -> ominix-ascend-ctl.sh)"]
    end

    subgraph Engine["dsv41-ascend-serve (Single Native Rust Binary, :8000)"]
        HTTP["Axum HTTP/SSE Server + DSML Tool & Think Parser (server.rs, tools.rs, chat.rs)"]
        Sched["ContinuousBatching Scheduler + PrefixBlockManager APC (scheduler.rs, kv_cache.rs)"]
        CPU["Parallel CPU Engram Lookup & Bit-Exact NEON BF16 Dequant (engram.rs, 188.8 GiB RAM)"]
        Pool["8x Dedicated NPU Worker Threads (model.rs, lock-free barriers)"]
    end

    subgraph NPUs["8x Ascend 910B1 (HCCS Full-Mesh + HCCL)"]
        Target["40-Layer Target AclGraph (Sparse MLA + QLI + mHC-4 + Fused W4A8 EP8 MoE)"]
        DSpark["3-Layer DSpark MTP AclGraph (SWA + 128-Exp BF16 MoE + K=5 Markov Head)"]
        CANN["Direct CANN 9.3.0 C FFI (libascendcl, libnnopbase, libopapi, libhccl)"]
    end

    Octos --> OASP
    OASP --> HTTP
    ModeCtl -. "perf / throughput switch" .-> Engine
    HTTP --> Sched
    Sched --> CPU
    CPU --> Pool
    Pool --> Target
    Pool --> DSpark
    Target --> CANN
    DSpark --> CANN
```

### Design Principles
- **Single-process, multi-threaded Rust runtime**: One `11 MiB` native binary (`dsv41-ascend-serve`) spawns 8 OS worker threads (`rank 0..7`), each bound to one Ascend 910B1 NPU. Coordination uses lock-free Rust barriers and shared `Arc` snapshots instead of Python ZMQ/IPC multi-process serialization.
- **Direct CANN 9.3.0 C FFI**: All tensor ops, memory management, streams, events, `AclGraph` capture/replay, and HCCL collectives bind directly to `libascendcl.so`, `libnnopbase.so`, `libopapi.so`, and `libhccl.so` ([src/cann/ffi.rs](../deepseek-v41-ascend/src/cann/ffi.rs), [src/cann/mod.rs](../deepseek-v41-ascend/src/cann/mod.rs)).
- **Whole-step zero-sync `AclGraph` replay**: Both the 40-layer target verify pass and the 3-layer DSpark draft + 5-step Markov pass execute as static `AclGraph`s with zero host-device synchronizations between layers or draft steps.
- **Hardware-matched split**: NPU weights (`303.65 GiB`) + paged KV caches stay in `512 GiB` aggregate HBM across 8 NPUs, while the `188.84 GiB` INT8+E8M0 Engram tables stay in host RAM and run on the 192-core Kunpeng CPU.

---

## 2. Multi-NPU Hybrid Parallelism (`8× Ascend 910B1`)

All 8 NPUs participate in every forward step via two HCCL communicators initialized at startup (`ParallelMode` in [src/config.rs](../deepseek-v41-ascend/src/config.rs)):
- **`ep_comm`**: Global 8-rank communicator spanning NPUs `0..7` (`EP = 8`).
- **`tp_comm`**: Intra-DP communicator (`TP = 4` on NPUs `0..3` and `4..7` in `throughput`; `TP = 8` on NPUs `0..7` in `perf`).

| Mode | Parallelism | DP Groups | Attn Heads / NPU (`64` total) | Output Groups / NPU (`8` total) | Routed Experts / NPU (`384` total) | DSpark Experts / NPU (`128` total) | Vocab Shard / NPU (`129,280` total) | KV Capacity (128-tok blocks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`throughput`** | **DP2 / TP4 / EP8** | 2 (`0..3`, `4..7`) | 16 | 2 | 48 (W4A8) | 16 (BF16) | 32,320 | 768/DP (**196,608** tok total) |
| **`perf`** | **DP1 / TP8 / EP8** | 1 (`0..7`) | 8 | 1 | 48 (W4A8) | 16 (BF16) | 16,160 | 960 (**122,880** tok single DP) |

### Per-Submodule Sharding & Collective Flow

```mermaid
flowchart LR
    SP1["SP Hidden [T_dp/TP, 4, 5120]"] -->|"mHC-4 Pre + RMSNorm (local SP)"| AG1["TP AllGather -> [T_dp, 5120]"]
    AG1 --> Attn["Sparse MLA + QLI + Paged KV (DP x TP)"]
    Attn --> RS1["TP ReduceScatter -> [T_dp/TP, 5120]"]
    RS1 -->|"mHC-4 Post + FFN Pre + RMSNorm (local SP)"| Split{"Dual-Stream Split"}
    Split -->|"main stream: Router + Quant + EP8 AllGather"| MoE["48 Local W4A8 Experts (Fused SwiGLU-Quant + GMM2)"]
    Split -->|"aux_stream: Shared Expert (local SP)"| Shared["Shared W8A8/BF16 MLP"]
    MoE -->|"EP8 ReduceScatter -> [T_dp/TP, 5120]"| Join["Join aux_stream + Residual Add"]
    Shared --> Join
    Join -->|"mHC-4 Post (local SP)"| SP2["Next Layer SP Hidden [T_dp/TP, 4, 5120]"]
```

1. **Sequence Parallelism (SP) on Norms & mHC-4**: Activations remain sharded along the token dimension (`tl = T_dp_pad / TP`) across RMSNorm, 4-stream manifold-constrained hyper-connection Sinkhorn mixing (`hc_mult = 4`, `20` Sinkhorn iterations), and residual updates.
2. **Attention & KV Cache (`DP × TP`)**: Each DP replica schedules an independent batch and owns an independent KV pool. Within a DP replica, `tp_comm.all_gather` materializes `[T_dp, 5120]`, attention runs across `64 / TP` local heads and `8 / TP` output groups, and `tp_comm.reduce_scatter_sum` returns `[tl, 5120]`.
3. **MoE FFN (`EP8` across all 8 NPUs)**: Even in `DP2/TP4`, both DP groups pool their tokens across `ep_comm` (`T_ep = 8 * tl = T_dp0 + T_dp1`) so every NPU computes only its 48 local routed experts and reduces back to each rank's SP slice.
4. **Vocab-Parallel LM Head (`TP`)**: The final norm gathers `[T_dp, 5120]`, projects against `[5120, vocab / TP]`, computes local top-k/max on each TP shard, and merges across `tp_comm.all_gather` without ever materializing full `[T, 129280]` logits on one NPU.

---

## 3. Direct CANN 9.3.0 Runtime, Memory Arenas & Fractal-NZ Layout

Implemented in [src/cann/ffi.rs](../deepseek-v41-ascend/src/cann/ffi.rs) and [src/cann/mod.rs](../deepseek-v41-ascend/src/cann/mod.rs):

- **Device Context (`DeviceCtx`)**:
  - Primary compute stream (`stream`) + secondary overlap stream (`aux_stream`) synchronized via lightweight device `aclrtEvent`s (`fork_aux` / `join_aux`).
  - **Dual Bump Arenas**:
    - **Eager bump arena (`1.5 GiB`)**: Used for variable-length prefill and eager ops; reset in `O(1)` (`arena_reset_to`) per layer/step with zero `aclrtMalloc` calls during inference.
    - **Static `AclGraph` scratch arena (`512 MiB`)**: Fixed device addresses used exclusively during `AclGraph::capture` (`ctx.set_use_graph_arena(true)`), paired with a dedicated **`128 MiB` `aux_workspace`** for concurrent `aux_stream` execution (`QuaRot || Engram wkv`, `SWA KV + C1/C2 Compressor || Q`, `Shared Experts || EP8 MoE`, and opt-in TBO Ping-Pong `DSV41_ENABLE_TBO=1`).
  - **Page-Locked Async DMA (`PinnedBuf<T>`)**: Persistent `aclrtMallocHost` staging buffers accelerate weight H2D (`2.08×`, `21.66 GB/s`) and per-step input H2D (`2.65×`, `299.9 µs` at `b_cap=32, q=6`), with async top-1 / draft D2H pipelined before `ctx.sync()`.
  - **Auto-growing ACLNN workspace**: Every `aclnn*GetWorkspaceSize` call checks a single reusable device buffer; if it grows, `workspace_gen` increments and any stale captured graphs are cleanly invalidated across all 8 ranks.
- **Fast Sub-30s Weight Loading & Fractal-NZ Conversion ([src/weights.rs](../deepseek-v41-ascend/src/weights.rs), [src/safetensors.rs](../deepseek-v41-ascend/src/safetensors.rs))**:
  - Pre-opens all non-Engram safetensor shards in parallel (`rayon`, skipping duplicate 188.8 GiB Engram mmaps) with lock-free `snapshot_shards()`, uses **row-banded parallel transpose (`R_BLOCK = 128`, `32×32` stack tile; `27.8×` faster on fresh mmap shards)**, double-buffered `StagingUploader` (`2× StagingSlot`), a unified ping-pong pinned `RoutedHostScratch` shared across Target W4A8 + DSpark BF16, on-device `wo_a` NZ casting, and zero-FD retained shard mmaps — loading all 8 NPUs in **`18.6–23.8 s/card`** (**`26.6–30.0 s` engine ready**, **`39 s` full live server boot** incl. 40 pre-captured `AclGraph`s, **`5.2×` faster** than `~203 s`!).
  - Pre-packs selective `wo_a_tp4_nz` (`2 × [4096, 1024]` BF16 NZ) for TP4 `bc <= 12` (`1.64–1.82×` faster `wo_a`), alongside W4A8/W8A8/BF16 Fractal-NZ tensors and pre-packed `INT64` scales + `F32` bias descriptors.
  - HCCL communicators and operator tilings are warmed up **before** querying `aclrtGetMemInfo` to size `KvCachePool`, ensuring KV allocation accounts for `HCCL_BUFFSIZE=1400` and runtime workspaces accurately.

---

## 4. DeepSeek-V4.1-Flash 40-Layer Target Forward Pass

Implemented in [src/model.rs](../deepseek-v41-ascend/src/model.rs) (`run_decode_graph_body` for graphed decode/verify, `run_rank_step_eager` for chunked prefill).

### Model Hyperparameters
- `num_hidden_layers = 40`, `hidden_size = 5120`, `head_dim = 512`, `qk_rope_head_dim = 64`
- `num_attention_heads = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, `o_groups = 8`
- `sliding_window = 128`, `kv_source_layer_ids = [2, 8, 14, 20]`, `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`
- `candidate_source_layer_id = 20`, `index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`
- `n_routed_experts = 384`, `num_experts_per_tok = 6`, `moe_intermediate_size = 2304`, `n_shared_experts = 1`
- `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `engram_layer_ids = [1, 14]`

### 4.1 Sparse MLA (C1 / C2 Compressed KV + SWA) & QLI Indexer
- **Multi-tier KV compression**:
  - Local **Sliding Window Attention (SWA)** (`window = 128`) covers recent tokens.
  - **C1 (1:1) & C2 (2:1 pair-compressed) KV pools** are generated at KV source layers (`[2, 8, 14, 20]`). For C2 layers (`[2, 8, 14]`), `wkv` and `wgate` are merged at load time into a single `[5120, 1024]` F32 matmul, followed by our bit-exact custom Ascend C kernel **`dsv41_fused_c2_pool_norm`** (`8.59×` faster, `0/24,576` BF16 bit diffs, replacing 14 ops/layer).
  - **QLI (Query-Lookup Indexer)** runs at `[2, 8, 14, 20, 24, 28, 32, 36]` (`32` heads × `128` dim, selecting `index_topk = 512` blocks, with layer 20 acting as the candidate filter source for deeper layers). All pre-QLI transforms (vectorized interleaved partial RoPE + `WholeReduceMax` per-head INT8 dynamic quant + F16 scale + `iw` scaling + optional 64-head zero-padding for `cmp_ratio=2` C2 verify) run in a single custom Ascend C kernel **`dsv41_fused_qli_prep`** (`5.29×` faster, replacing 10–14 ops/layer) before `aclnnQuantLightningIndexerV3` / `aclnnSparseFlashAttention`.
- **Critical Q RMSNorm Ordering**: After `q_a` low-rank projection + `q_a_norm` + `wq_b`, the per-head Q RMSNorm is applied **after `wq_b`** before partial RoPE (`qk_rope_head_dim = 64`), matching the model checkpoint numerically.

### 4.2 Fused Zero-Sync W4A8 MoE & 16 Active Bit-Exact Standalone Ascend C (`dav-c220-vec`) AIV Kernels
During decode, speculative verification, and suffix prefills up to `t_ep <= 2048` (`run_moe_ep8_zerosync`, [src/model.rs](../deepseek-v41-ascend/src/model.rs)), host-synchronized `AllToAllV` breaks `AclGraph` capture and incurs 40 host syncs per prefill, while unfused ACLNN vector chains create ~1,600+ tiny kernel launches per 40-layer step. OminiX eliminates **~1,300+ kernel launches per target step** (plus ~90 per DSpark draft step) using **16 active bit-exact custom standalone Ascend C (`dav-c220-vec`) AIV kernels** (17 total in [kernels/dsv41_aiv_kernels.cpp](../deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp)) compiled at `cargo build` time via `ccec` + `ld.lld -m aicorelinux -Ttext=0 -static` ([build.rs](../deepseek-v41-ascend/build.rs)), embedded with `include_bytes!`, loaded onto Vector Cores via `aclrtBinaryLoadFromData(ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE)`, and launched inside `AclGraph::capture` via `aclrtLaunchKernelWithHostArgs`:

1. **Single-Pass FFN Norm + Bit-Exact Dynamic Quant (`dsv41_fused_rms_norm_bf16_i8`)**: Loads `gamma[5120]` once per AIV core into Unified Buffer (UB), emits `y_bf16` (for router matmul), and quantizes the BF16-rounded values via `F32->I32(CAST_RINT)->F32->F16->I8` (`cos_bf=1.0000000`, `max_sc_diff=0.0`, **`2.42×`** faster).
2. **Fork Shared Expert (`dsv41_fused_clipped_swiglu_quant_i8`)**: Records an event on the main stream and launches the dense W8A8 shared expert on `aux_stream` using our 100% bit-exact **`dsv41_fused_clipped_swiglu_quant_i8(limit=10.0)`** (`0/110,592` INT8 diffs, **`3.25×`** faster than unfused and **`1.96×` faster than CANN's unclipped `aclnnDequantSwigluQuant`**), in parallel with routed MoE.
3. **Fused Router + 64B-Aligned Pack (`dsv41_fused_router_pack_ep8_i8`)**: Replaces all **11 ops** before EP8 `AllGather` (vectorized hardware `ReduceMax(..., calIndex=true)` `sqrt(softplus) + gate_bias` top-6 router + pack of `[x_i8 (5120 B), x_sc (4 B), topk_ids (24 B), norm_w (24 B), pad (12 B)] = 5184 B`) with **1 AIV launch**, followed by a single deterministic `ep_comm.all_gather` (`HCCL_DETERMINISTIC=true`).
4. **Fused Unpack + Local-Expert Mask (`dsv41_fused_unpack_mask_i8`)**: Replaces all **10 ops** after `AllGather` with **1 AIV launch** (100% bit-exact; combined pack+router+unpack+mask is **`7.38×`** faster, saving `4.35 ms/step`). DSpark layers use matching BF16 kernels (`dsv41_fused_router_pack_ep8_bf16` + `dsv41_fused_unpack_mask_bf16`).
5. **Local-Only Routing & Fused W4A8 GMM1+SwiGLU+Quant -> W4A8 GMM2**:
   - `moe_init_routing_v3` filters `[rank*48, (rank+1)*48)` directly into `[num_pairs, 5120]`, writing `-1` into `expanded_row_idx` for non-local experts and exact per-expert counts into `expert_tokens [48]`.
   - Calls CANN 9.3's **`aclnnGroupedMatmulSwigluQuantWeightNzV2`** (`ops::grouped_matmul_swiglu_quant_w4a8_nz`), fusing `GMM1(W4A8) + SwiGLU + DynamicQuant(INT8)` strictly on active local rows (`~12.5%` of `num_pairs`, eliminating both `zero_tensor` clears).
   - Follows directly with `ops::grouped_matmul_w4a8_nz` (`GMM2`) -> `moe_token_unpermute` -> deterministic `ep_comm.reduce_scatter_sum` -> `join_aux` + add shared expert.
6. **Single-Pass KV Norm+RoPE+Scatter, Fused mHC Post+Collapse+Norm(+I8) & 100% Hidden 80× `mhc_pre` Overlap**: **`dsv41_fused_kv_norm_rope_scatter`** (`5.85×–12.24×`, `0` bit diffs, 120→40 launches) fuses SWA KV normalization, partial RoPE, and paged KV scatter in one UB-resident pass; **`dsv41_fused_mhc_post_collapse_norm`** (`3.30×–5.65×`, `0/0/0` bit diffs) fuses mHC-4 post-update, delayed-premix collapse, RMSNorm, and optional INT8 dynamic quant — enabling ALL **80 calls to `aclnnMhcPreSinkhornV2`** (`1.71–3.14 ms/step`) to execute 100% hidden on `aux_stream` concurrently with Attention (`SMLA + TP_RS`) and `W4A8 MoE + EP8_RS`! Complemented by `dsv41_fused_mhc_collapse_norm`, `dsv41_fused_engram_gate` (`6.90×`), and `dsv41_fused_cast_f32_argmax` (`7.15×`).
7. **Zero-Sync Prefill (`t_ep <= 2048`) & Large-Chunk Fallback (`run_moe_ep8_alltoallv`)**: Eager prefills use async pinned H2D (`arena_from_slice_async`) and stay on ZeroSync MoE all the way up to `t_ep = 2048` (`-8.0` to `-21.5 ms` per suffix prefill, zero host syncs); only chunks exceeding `t_ep > 2048` fall back to `run_moe_ep8_alltoallv` (using standalone `dsv41_fused_router`).

#### Complete Inventory of All 17 Custom Ascend C (`dav-c220-vec`) AIV Kernels & Host ARM64 NEON Kernel

All 17 Ascend C AIV kernels reside in [deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp](../deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp) (`2,200` LOC), built at `cargo build` time via `ccec` + `ld.lld` ([build.rs](../deepseek-v41-ascend/build.rs)) and launched inside `AclGraph` via `aclrtLaunchKernelWithHostArgs` with zero ACLNN workspace allocations.

| # | Kernel | Path / Scope | Fused Ops (Launches) | Hardware Parity vs Ref | Measured Speedup (910B1) | Status |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | `dsv41_fused_router` | Target eager `AllToAllV` prefill (`t_ep > 2048`) | Vectorized `ReduceMax` top-6 router (`400 -> 40`) | `id_mis=0`, `cos=1.0000000`, `max=5.96e-8` | **`16.61×`** (`3.353 -> 0.202 ms`) | Active |
| 2 | `dsv41_fused_router_pack_ep8_i8` | Target ZeroSync EP8 pre-AllGather (`40L`) | 10 router ops + 64B-aligned `[T, 5184]` I8 pack (`440 -> 40`) | **100% bit-exact** (`x, sc, ids, w`) | **`7.38×`** combined (#2+#3, `5.033 -> 0.682 ms`) | Active |
| 3 | `dsv41_fused_unpack_mask_i8` | Target ZeroSync EP8 post-AllGather (`40L`) | 5× copy + local-expert `[first, last)` mask + BF16 cast (`400 -> 40`) | **100% bit-exact** (`x, sc, ids, mw`) | *(with #2 above)* | Active |
| 4 | `dsv41_fused_router_pack_ep8_bf16` | DSpark ZeroSync EP8 pre-AllGather (`3L`) | `E=128, K=3` router + 32B-aligned `[T, 5136]` BF16 pack (`33 -> 3`) | **100% bit-exact** (`x, ids, w`) | Verified in `dsv41-op-test` | Active |
| 5 | `dsv41_fused_unpack_mask_bf16` | DSpark ZeroSync EP8 post-AllGather (`3L`) | Unpack + local-expert mask for 16 DSpark experts (`24 -> 3`) | **100% bit-exact** (`x, ids, mw`) | Verified in `dsv41-op-test` | Active |
| 6 | `dsv41_fused_rms_norm_bf16_i8` | Target FFN Norm + Quant (eager / non-mHC-post paths) | Single UB pass emitting `y_bf16` + `(y_i8, y_sc)` (`80 -> 40`) | `cos_bf=1.0000000 (max=0)`, `max_sc_d=0.0` | **`2.42×`** (`0.544 -> 0.225 ms`) | Active |
| 7 | `dsv41_fused_engram_gate` | Target Engram layers `1, 14` (replaces 950-only `aclnnEngramGate`) | 31 vector ops/layer -> 1 AIV launch (`62 -> 2`) | `cos=1.0000000`, `max_abs=0.0` | **`6.90×`** (`0.343 -> 0.050 ms`) | Active |
| 8 | `dsv41_fused_mhc_collapse` | Eager / standalone 4-stream mHC collapse | `cast + mul + reduce_sum + cast` (`4 -> 1`) | `cos=1.0000000`, `max_abs=0.0` | **`3.40×–3.64×`** (`0.056 -> 0.017 ms`) | Active |
| 9 | `dsv41_fused_clipped_swiglu_quant_i8` | All 40 W8A8 shared experts (`aux_stream`) | `clipped_swiglu(limit=10.0) + dynamic_quant(I8)` (`80 -> 40`) | **`0 / 110,592` I8 diffs**, `max_sc_d=0.0` | **`3.25×`** (`1.96×` vs CANN unclipped) | Active |
| 10 | `dsv41_fused_qli_prep` | All 8 QLI indexer layers (`[2,8,14,20,24,28,32,36]`) | Interleaved RoPE + `WholeReduceMax` I8 quant + `iw` + `pad64` (`80–112 -> 8`) | `sc_diff=0`, `iw_diff=0`, `max_iq_d=1` | **`5.29×`** (`0.357 -> 0.067 ms`) | Active |
| 11 | `dsv41_fused_c2_pool_norm` | C2 compressor layers `2, 8, 14` (w/ merged `wkv_gate`) | Carry copy/gather + exact IEEE `sigmoid` pool + RMSNorm (`42 -> 3`) | **`0 / 24,576` BF16 diffs**, `max=0.0` | **`8.59×`** (`0.230 -> 0.027 ms`) | Active |
| 12 | `dsv41_fused_cast_f32_argmax` | Target vocab-parallel LM head (`[T, V/TP]`) | Streaming `BF16 -> F32` cast + local Top-1 argmax (`2 -> 1`) | **`exact=true`** (100% bit-exact) | **`7.15×`** (`0.285 -> 0.040 ms`) | Active |
| 13 | `dsv41_fused_markov_local_argmax` | DSpark 5-step Markov draft head (`[B, V/TP]`) | 6 ops/step (`30 -> 5`), eliminates `[B, V]` F32 HBM traffic | **`exact=true`** (100% bit-exact) | **`7.63×`** (`0.515 -> 0.067 ms`) | Active |
| 14 | `dsv41_fused_engram_gate_quarot` | Empirical Cube-vs-AIV study ([ADR-0003](adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md)) | `cast + QuaRot[32×32] + engram_gate` (`33 -> 1`) | **`0 / 983,040` diffs**, `max=0.0` | `0.29×` vs AIC Cube (`0.265 vs 0.077 ms`) | Retained *(Cube faster)* |
| 15 | `dsv41_fused_kv_norm_rope_scatter` | Target (`40L`) + DSpark (`3L`) + context KV commit | UB-resident `rms_norm(512) + RoPE[448..512] + paged scatter` (`120 -> 40`) | **`0` bit diffs**, `max_d=0.0` | **`5.85×–12.24×`** (`0.61–2.10 -> 0.10–0.33 ms`) | Active |
| 16 | `dsv41_fused_mhc_collapse_norm` | Layer 0, post-Engram L1/L14, DSpark Stage 0 | Single-pass `mhc_collapse + rms_norm` (`5 -> 1`) | **100% bit-exact** | Fuses boundary collapse + norm | Active |
| 17 | `dsv41_fused_mhc_post_collapse_norm` | Target (`80×/step`) + DSpark + Layer 39 final norm | Exact `mhc_post + collapse(next_pre) + rms_norm (+ I8 quant)` | **`0/0/0` diffs** (`hid/norm/i8`) | **`3.30×–5.65×`** (`2.08–4.94 -> 0.63–0.97 ms`) | Active |
| *CPU* | `dequant_engram_row_256` | Host Kunpeng-920 (`192` cores, [engram.rs](../deepseek-v41-ascend/src/engram.rs)) | 16-lane ARM64 NEON INT8+E8M0 → BF16 + `prfm pldl1keep` + `MADV_HUGEPAGE` | **100% bit-exact** (`test_neon_engram_dequant_bit_exact`) | Zero-stall CPU Engram across `188.84 GiB` RAM | Active |

> **CANN 9.3 Kernel Gotcha Discovered**: `aclnnGroupedMatmulWeightNz` (`grouped_matmul_w4a8_nz`) mutates its `x_int8` input buffer in place during internal MSD splitting, whereas `aclnnGroupedMatmulSwigluQuantWeightNzV2` preserves its `x_int8` input. Because `mid_i8` is consumed solely by `GMM2`, in-place mutation is safe on `GMM2` and never corrupts shared inputs.

---

## 5. DSpark Multi-Token Prediction (`K=5`) & `AclGraph` Capture

Implemented in [src/dspark.rs](../deepseek-v41-ascend/src/dspark.rs):

- **Architecture**: 3 BF16 SWA-only transformer layers (paired with target layers `[37, 38, 39]`, `128` routed BF16 experts with `top_k = 3`, `16` local experts per NPU) followed by a vocab-parallel base LM head and a **5-step sequential low-rank Markov chain** (`dspark_markov_rank = 256`).
- **Single Zero-Sync `AclGraph` (`run_dspark_draft_graph_body`)**:
  - All 3 DSpark layers **plus all `K = 5` sequential Markov argmax steps** (each doing `embedding -> matmul -> dsv41_fused_markov_local_argmax (7.63×, zero [B, V] F32 HBM traffic) -> TP AllGather -> global argmax -> copy to prev_tok`) execute inside **one** `AclGraph` with **zero D2H syncs** between Markov steps.
  - At the end of replay, only `k_draft * b_cap` `i32` draft token IDs (`<= 640` bytes) are copied back to the host on `tp_rank == 0`.
  - Latency stays flat at **`~7 ms/step`** across `C=1..64`.
- **Context & C2 Carry Synchronization**: Before each draft replay, `commit_accepted_c2_carries` and `store_dspark_context_kv` eagerly commit only the accepted target tokens from the previous verify step (`< 0.3 ms`), keeping DSpark KV and C2 parity states exact even after partial rejection.
- **Pre-Capture Matrix (2.95 s at startup)**:
  - Pre-captures **32 target verify graphs** and **8 DSpark draft graphs** (`b_cap ∈ {1, 2, 4, 8, 12, 16, 24, 32}` matched to hardware-swept `adaptive_spec_k`: `K=5` for `b_dp <= 16`, `K=4` for `b_dp = 24`, `K=3` for `b_dp = 32`; `~7.6 s` total including decode graphs).
  - Graph capture executes on dedicated null KV block `0` so live KV blocks are never touched during capture.
  - Hardware-swept `adaptive_spec_k` (`K=5 / 4 / 3`) boosts `C=48` (`+7.3%`) and `C=64` (**`2,453.4 tok/s`** cold-sweep / **`2,622.8 tok/s`** warmed, `+9.3%` vs `K=5`) while keeping `K=5` latency optimal for `C <= 32`.

---

## 6. CPU-Offloaded Engram (`188.84 GiB` Host RAM)

Implemented in [src/engram.rs](../deepseek-v41-ascend/src/engram.rs):

- Layers `1` and `14` inject DeepSeek-V4.1's `188.84 GiB` n-gram Engram memory (`8` heads × `256` dim, stored as `INT8` values + `E8M0` per-row power-of-two exponents in host RAM).
- **Per-step host pipeline** (`prepare_dp_batch`, parallelized across DP replicas and tokens with `rayon`):
  1. Compress token IDs via the Engram vocabulary map and hash 2-grams / 3-grams (`EngramHasher`).
  2. **Hugepage-Backed Mmaps + L1 Software Prefetch**: Applies `madvise(MADV_RANDOM | MADV_HUGEPAGE)` to both 189 GiB Engram mmaps to slash TLB misses, and issues 2-head-ahead ARM64 `prfm pldl1keep` prefetches before gathering rows across all 192 Kunpeng cores.
  3. **Explicit ARM64 NEON (`core::arch::aarch64`) Bit-Exact BF16 Dequantization**: Because `INT8` has at most 7 mantissa bits and `2^(e - 127)` has zero fractional bits, the lower 16 mantissa bits of the `f32` product are identically zero. Hand-unrolled 16-lane NEON intrinsics (`vld1q_s8` -> `vmovl` -> `vcvtq_f32_s32` -> `vmulq_n_f32` -> `vuzp2q_u16`) dequantize 16 INT8 elements into 16 BF16 outputs per iteration with 100% bit-exact parity (`test_neon_engram_dequant_bit_exact`).
  4. **Atlas 800T A2 PCIe-Local NUMA Worker Pinning**: Each NPU worker thread `rank 0..7` (and its CANN/HCCL dispatch threads) is pinned via `libc::sched_setaffinity` to its hardware PCIe-root NUMA node (`NPU {0,2}->node 6`, `{1,3}->node 0`, `{4,6}->node 4`, `{5,7}->node 2`), while keeping the global `rayon` Engram pool unpinned across all 192 Kunpeng cores.
  5. Upload the compact `[T_dp, 6144]` BF16 vectors H2D once per step; on-device `run_engram_layer` runs `dsv41_fused_engram_gate` to fuse the gated key/value update onto the 4-stream mHC residual.

---

## 7. Continuous Batching Scheduler, APC Prefix Cache & HTTP/OASP Server

- **Paged KV, Block-Level APC & Native OASP KV Pinning ([src/kv_cache.rs](../deepseek-v41-ascend/src/kv_cache.rs))**:
  - `KV_BLOCK_SIZE = 128` tokens; `PrefixBlockManager` maintains a rolling content-hash tree of immutable prefix blocks with ref-counted LRU eviction and **physical HBM KV pinning** (`/v1/oasp/pin`, `/v1/oasp/unpin`, `/v1/oasp/kv/stats`) so `tool_wait` agent contexts stay resident under background KV churn (`99.43%` retention, `42.98×` TTFT speedup) while safely yielding on hard OOM.
  - Achieves **`94.7%`–`99.1%`** engine APC hit rates on multi-turn agent conversations and shared-prefix benchmarks.
- **Continuous Scheduler, Fits-First DP Routing & Lossless KV Preemption ([src/scheduler.rs](../deepseek-v41-ascend/src/scheduler.rs))**:
  - Fits-first DP replica assignment (`select_target_dp` prioritizes physical KV headroom and exclusive prefix residency before honoring `preferred_dp`), automatic prefix-cache reuse, chunked prefill (`DSV41_MAX_BATCHED_TOKENS = 2048`), decode/verify batching up to `32` concurrent sequences/DP (`64` total in `throughput`), lossless LIFO KV-OOM preemption ([ADR-0005](adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)), and exact greedy / top-p / top-k / temperature speculative verification.
- **OpenAI & Native OASP Server ([src/server.rs](../deepseek-v41-ascend/src/server.rs), [src/chat.rs](../deepseek-v41-ascend/src/chat.rs), [src/tools.rs](../deepseek-v41-ascend/src/tools.rs))**:
  - Serves `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming), native `/v1/oasp/{warm,pin,unpin,chat,kv/stats}`, and Prometheus `/metrics` (including `vllm:prefix_cache_*`, `ominix:spec_*`, and `ominix:pinned_kv_blocks` counters).
  - Stays 100% faithful to DeepSeek's official MiniJinja chat template ([assets/dsv41_chat_template.jinja](../deepseek-v41-ascend/assets/dsv41_chat_template.jinja)) with `thinking` / `reasoning_effort` controls, streaming `<think>` splitting, DeepSeek DSML tool-call parsing (preserving any unclosed tail on truncation), OpenAI-standard `400 context_length_exceeded` when prompts exceed `max_model_len` (so agent clients like `octos` perform compaction/pruning cleanly), and `max_output_tokens` defaulting safely to `min(remaining_context, 32_768)`.

---

## 8. High-Concurrency Optimization Breakdown (Why It Beats vLLM-Ascend)

Live step profiling on 8× 910B1 pinpointed the exact high-concurrency bottleneck and led to a `1.60×`–`1.76×` jump at `C=32..64`:

| Stage (`throughput` `DP2/TP4/EP8`) | `C=1` | `C=16` | `C=32` | `C=64` | Live `octos C=8` | Key Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **vLLM-Ascend (`throughput`)** | 43.1 tok/s | 587.3 tok/s | 1,083.3 tok/s | 744.0 tok/s | 125.08 s (8/8) | Python + `torch_npu` + ZMQ multi-process baseline |
| **OminiX Rust v1 (unfused W4A8 MoE)** | 77.2 tok/s | 554.5 tok/s | 811.0 tok/s | 1,174.7 tok/s | — | 5-kernel MoE scanned 87.5% zero rows (`92.1 ms` / 40L at `C=32`) |
| **OminiX Rust v2 (Fused W4A8 MoE + `K=5`)** | 85.9 tok/s | 728.5 tok/s | 1,298.4 tok/s | 2,064.3 tok/s | 82.40 s (8/8) | Fused `aclnnGroupedMatmulSwigluQuantWeightNzV2` (`3.35×` MoE speedup) + `HCCL_BUFFSIZE=1400` + `K=5` through `C=64` |
| **OminiX Rust v3 (+ Ascend C AIV + NEON + NUMA)** | 97.0 tok/s | 872.7 tok/s | 1,344.4 tok/s | 2,090.6 tok/s | 68.97 s (8/8) | 8 standalone Ascend C `dav-c220-vec` kernels (`-945` launches/step) + `aclnnDequantSwigluQuant` + explicit NEON/`prfm`/`MADV_HUGEPAGE` (non-det HCCL, unclipped shared SwiGLU) |
| **OminiX Rust v4 (Byte-Exact + 13 AIV Kernels)** | 99.1 tok/s | 879.8 tok/s | 1,348.0 tok/s | 2,255.7 tok/s | 76.95 s (8/8) | `HCCL_DETERMINISTIC=true` (100% byte-identical `R1==R2`, `K=5==K=0`, `APC cold==warm`) + 5 new bit-exact AIV kernels + merged C2 `wkv_gate` + fixed Atlas 800T A2 NUMA core pinning |
| **OminiX Rust v5 (ADR-0003 Async Pipeline + Fast Boot)** | 108.5 tok/s | 923.2 tok/s | 1,481.1 tok/s | 2,305.3 tok/s | 70.55 s (8/8, 402.9 tok/s) | `3.8–4.1×` faster startup (`41.6–45.1 s/card`), pinned async H2D/D2H, async DSpark/CPU detok+SSE+APC overlap, selective `bc <= 12` dual-NZ `wo_a`, concurrent `aux_stream` QuaRot & Compressor |
| **OminiX Rust v6 (ADR-0004 Deep mHC/KV AIV + ZeroSync + 30s Boot)** | **113.1 tok/s** (`138.2` perf) | **1,005.8 tok/s** | **1,598.6 tok/s** | **2,453.4 tok/s** (`2,622.8` warmed) | **75.80 s (8/8, 47.31 s med, 418.1 tok/s)** | Kernels 15–17 (`kv_norm+RoPE+scatter` `5.85–12.24×`, `mhc_post+collapse+norm` `3.30–5.65×`), **100% hidden 80× `aux_stream` `mhc_pre`**, ZeroSync prefill (`t_ep <= 2048`), 1-step verify coalescing, adaptive `spec_k (5/4/3)`, **`18.6–23.8 s/card` load (`39 s` live boot)** (**`3.30×–3.53×`** vs vLLM at `C=64`, **100% Byte-Identical**) |

### Summary of Advantages Over `vLLM-Ascend`
1. **No Python/PyTorch/IPC tax & Async CPU–NPU Pipeline**: Single native Rust process drops `C=1` TTFT by `6.6×–8.8×` (**`60.7–67.8 ms`** shared, **`49.8 ms`** cold!) and pushes `C=1` decode to **`138.2 tok/s`** (`perf` shared, `3.29×`) / **`124.4 tok/s`** (`throughput` cold, `2.75×`) and `C=64` to **`2,453.4 tok/s`** (**`2,622.8 tok/s`** warmed, **`3.30×–3.53×`** vs vLLM's `744.0 tok/s`).
2. **100% Byte-Identical Deterministic Inference**: Default `HCCL_DETERMINISTIC=true` + 100% bit-exact Ascend C AIV kernels guarantees identical SHA-256 outputs across repeated runs, lossless `DSpark MTP K=5 == K=0` (even on 2K+ long-context QLI/C2), and cross-topology `APC cold == warm` ([ADR-0002](adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md), [ADR-0003](adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md), [ADR-0004](adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md)).
3. **16 Active Custom Standalone Ascend C (`dav-c220-vec`) AIV Kernels & 100% Hidden `aux_stream` Overlap**: Eliminate ~1,300+ tiny kernel launches per step and hide ALL 80× `mhc_pre_sinkhorn_v2`, QuaRot, SWA KV, C1/C2 Compressor, and Shared Experts concurrently on `aux_stream` with zero extra weight reads.
4. **End-to-end `AclGraph` (Target + DSpark Markov), Verify Coalescing & Adaptive `spec_k (5/4/3)`**: Hardware-swept speculation depth keeps `C=1..32` latency optimal at `K=5` while accelerating `C=48` (`K=4`) and `C=64` (`K=3`, up to `2,622.8 tok/s`).
5. **Sub-30s Engine Init (`39 s` Full Live Server Boot)**: Row-banded parallel transpose (`27.8×` on fresh mmap), unified ping-pong pinned scratch, double-buffered staging, and zero-FD retained shard mmaps cut 8-NPU weight loading to **`18.6–23.8 s/card`** (`5.2×` faster cold boot than `~203 s`, zero extra disk).
6. **192-core Explicit NEON + `prfm` + `MADV_HUGEPAGE` CPU Engram & Exact Atlas 800T A2 PCIe-Local NUMA Pinning**: Parallel Layer 1 + Layer 14 `rayon::join` lookups eliminate host stalls and cross-socket DMA hops (`NPU 0..7 -> cores [144, 0, 156, 12, 96, 48, 108, 60]`).
7. **Mode-Switch Reliability**: [ominix-ascend-ctl.sh](../deepseek-v41-ascend/scripts/ominix-ascend-ctl.sh) handles Ascend NPU RoCE teardown cleanly for zero-touch live `throughput` ↔ `perf` switching via `POST /v1/ascend/mode` in `~55 s`.

---

## 9. Crate Module Map (`25,888` LOC Pure Rust + Ascend C)

| File | LOC | Role |
| :--- | :---: | :--- |
| `deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp` | 2,200 | 17 standalone Ascend C (`dav-c220-vec`) AIV kernels (16 active bit-exact production kernels incl. `kv_norm_rope_scatter` & `mhc_post_collapse_norm`) |
| `deepseek-v41-ascend/build.rs` | 101 | Build-time `ccec` + `ld.lld -m aicorelinux -Ttext=0 -static` compiler embedding `dsv41_aiv_kernels.elf` |
| `deepseek-v41-ascend/src/cann/ffi.rs` | 1,802 | Raw C FFI bindings to CANN 9.3 (`aclrt`, `aclrtSetSysParamOpt`, `aclnn`, `hccl`, MC2 ops, binary ELF loader) |
| `deepseek-v41-ascend/src/cann/mod.rs` | 4,781 | Safe `DeviceCtx`, `PinnedBuf<T>`, async H2D/D2H, eager pinned DMA, dual arenas, `AclGraph`, TBO events, AIV ELF wrappers, `HCCL_DETERMINISTIC=true` |
| `deepseek-v41-ascend/src/model.rs` | 5,836 | 40-layer DeepSeek-V4.1 target engine, Sparse MLA/QLI, ZeroSync prefill (`t_ep<=2048`), 80× `aux_stream` `mhc_pre` overlap, selective NZ `wo_a`, opt-in TBO |
| `deepseek-v41-ascend/src/dspark.rs` | 1,095 | 3-layer DSpark MTP + K=5/4/3 vocab-parallel fused Markov `AclGraph` with fused KV/mHC AIV kernels & async pinned DMA |
| `deepseek-v41-ascend/src/scheduler.rs` | 1,493 | Continuous batching scheduler, DP load balancer, 1-step verify coalescing, adaptive `spec_k (5/4/3)`, async CPU detok/SSE/APC |
| `deepseek-v41-ascend/src/weights.rs` | 1,898 | Sub-30s parallel safetensors loader (`18.6–23.8 s/card`), row-banded parallel transpose, double-buffered staging, unified pinned scratch |
| `deepseek-v41-ascend/src/engram.rs` | 527 | Lock-free CPU n-gram hasher + explicit ARM64 NEON/`prfm`/`MADV_HUGEPAGE` INT8+E8M0 -> BF16 dequant |
| `deepseek-v41-ascend/src/chat.rs` | 514 | MiniJinja chat template, tokenizer, `<think>` streaming splitter |
| `deepseek-v41-ascend/src/server.rs` | 499 | Axum OpenAI HTTP/SSE server & Prometheus `/metrics` |
| `deepseek-v41-ascend/src/kv_cache.rs` | 305 | Paged SWA/C1/C2/QLI KV pool + APC `PrefixBlockManager` |
| `deepseek-v41-ascend/src/config.rs` | 190 | `ParallelMode` (`Perf` / `Throughput`) and `ModelConfig` parser |
| `deepseek-v41-ascend/src/safetensors.rs` | 190 | Parallel pre-opened zero-copy mmap safetensors reader (skips duplicate Engram mmaps, zero-FD shard retention) |
| `deepseek-v41-ascend/src/tools.rs` | 153 | Streaming DeepSeek DSML tool-call extractor |
| `deepseek-v41-ascend/src/rope.rs` | 123 | YaRN partial RoPE cos/sin table generator |
| `deepseek-v41-ascend/src/bin/*.rs` | 4,181 | `dsv41-ascend-serve`, `dsv41-bench`, `dsv41-parity-check`, `cann-smoke` (`--mc2-bench`, `--sw-mc2-bench`, `--aiv-profile`), `op-unit-test`, `load-bench` |
