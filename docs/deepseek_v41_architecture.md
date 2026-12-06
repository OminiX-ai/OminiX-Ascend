# DeepSeek-V4.1-Flash Pure-Rust CANN 9.3 Architecture (`deepseek-v41-ascend`)

This document describes the implementation architecture of **`deepseek-v41-ascend`**, a standalone pure-Rust inference engine for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) running across **8× Huawei Ascend 910B1 (64 GiB HBM)** NPUs and a 192-core Kunpeng-920 host with **zero Python, zero PyTorch, zero Triton, and zero Docker** at runtime.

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
    - **Static `AclGraph` scratch arena (`256 MiB`)**: Fixed device addresses used exclusively during `AclGraph::capture` (`ctx.set_use_graph_arena(true)`), guaranteeing address stability across replays while leaving `4 GiB` headroom for CANN graph workspaces.
  - **Auto-growing ACLNN workspace**: Every `aclnn*GetWorkspaceSize` call checks a single reusable device buffer; if it grows, `workspace_gen` increments and any stale captured graphs are cleanly invalidated across all 8 ranks.
- **Weight Loading & Fractal-NZ Conversion ([src/weights.rs](../deepseek-v41-ascend/src/weights.rs), [src/safetensors.rs](../deepseek-v41-ascend/src/safetensors.rs))**:
  - Memory-maps all safetensor shards in parallel across the 8 rank threads.
  - Repacks W4A8 (`INT4` packed into `INT8`), W8A8, and BF16 linear/expert weights on-device into Ascend Cube-unit **Fractal-NZ** (`ACL_FORMAT_FRACTAL_NZ`) layout at load time, plus pre-packs per-channel W4A8 scales into `INT64` / `UINT64` + `F32` bias descriptors required by `aclnnGroupedMatmulSwigluQuantWeightNzV2` and `aclnnGroupedMatmulWeightNz`.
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
  - **C1 (1:1) & C2 (2:1 pair-compressed) KV pools** are generated at KV source layers (`[2, 8, 14, 20]`) via `run_compressor_decode_static` / `run_compressor_eager` (storing odd/even carry state in `KvCachePool` for exact C2 boundary pairing across decode & speculative verify steps).
  - **QLI (Query-Lookup Indexer)** runs at `[2, 8, 14, 20, 24, 28, 32, 36]` (`32` heads × `128` dim, selecting `index_topk = 512` blocks, with layer 20 acting as the candidate filter source for deeper layers) and feeds CANN's `SparseFlashAttention` (`aclnnSparseFlashAttention`).
- **Critical Q RMSNorm Ordering**: After `q_a` low-rank projection + `q_a_norm` + `wq_b`, the per-head Q RMSNorm is applied **after `wq_b`** before partial RoPE (`qk_rope_head_dim = 64`), matching the model checkpoint numerically.

### 4.2 Fused Zero-Sync W4A8 MoE (`run_moe_ep8_zerosync`)
During decode and speculative verification (`run_moe_ep8_zerosync`, [src/model.rs](../deepseek-v41-ascend/src/model.rs#L1958-L2165)), host-synchronized `AllToAllV` breaks `AclGraph` capture. Instead, OminiX uses a **zero-sync packed EP8 path**:

1. **Fork Shared Expert**: Record event on main stream and launch the dense shared expert on `aux_stream` in parallel with routed MoE.
2. **Router + Dynamic INT8 Quant**: Compute `384`-expert router logits -> `moe_gating_top_k_softmax` (`top_k = 6`, normalized & scaled) + `dynamic_quant(x_norm_sp) -> (x_i8, x_sc)`.
3. **Single Packed EP8 `AllGather`**: Concatenate `[x_i8 (5120 B), x_sc (4 B), topk_ids (24 B), norm_w (24 B)]` (`5152` bytes/row) into one buffer and execute **one** `ep_comm.all_gather` across all 8 NPUs.
4. **Local-Only Expert Masking & Routing**: On-device `moe_init_routing_v3` filters `[rank*48, (rank+1)*48)` directly into `[num_pairs, 5120]`, writing `-1` into `expanded_row_idx` for all non-local experts and exact per-expert counts into `expert_tokens [48]`.
5. **Fused W4A8 GMM1+SwiGLU+Quant -> W4A8 GMM2**:
   - Calls CANN 9.3's **`aclnnGroupedMatmulSwigluQuantWeightNzV2`** (`ops::grouped_matmul_swiglu_quant_w4a8_nz`), fusing `GMM1(W4A8) + SwiGLU + DynamicQuant(INT8)` in one kernel operating **strictly on active local rows** (`~12.5%` of `num_pairs`).
   - Eliminates both `zero_tensor(gmm1)` and `zero_tensor(gmm2)` clears (verified NaN-free under `AclGraph` replay, including all-zero local-expert batches, because `moe_token_unpermute` skips `-1` indices; cosine similarity `0.999947` against reference on real layer-0 W4A8 weights).
   - Follows directly with `ops::grouped_matmul_w4a8_nz` (`GMM2`) -> `moe_token_unpermute` -> `ep_comm.reduce_scatter_sum` -> `join_aux` + add shared expert.
6. **Prefill Path (`run_moe_ep8_alltoallv`)**: For large variable-length prefills (`T` up to `2048`), uses exact `ep_comm.all_to_all_v` dispatch so only `1×` active token pairs traverse HCCS, also using the same fused `aclnnGroupedMatmulSwigluQuantWeightNzV2` + `GMM2` kernel pair.

> **CANN 9.3 Kernel Gotcha Discovered**: `aclnnGroupedMatmulWeightNz` (`grouped_matmul_w4a8_nz`) mutates its `x_int8` input buffer in place during internal MSD splitting, whereas `aclnnGroupedMatmulSwigluQuantWeightNzV2` preserves its `x_int8` input. Because `mid_i8` is consumed solely by `GMM2`, in-place mutation is safe on `GMM2` and never corrupts shared inputs.

---

## 5. DSpark Multi-Token Prediction (`K=5`) & `AclGraph` Capture

Implemented in [src/dspark.rs](../deepseek-v41-ascend/src/dspark.rs):

- **Architecture**: 3 BF16 SWA-only transformer layers (paired with target layers `[37, 38, 39]`, `128` routed BF16 experts with `top_k = 3`, `16` local experts per NPU) followed by a vocab-parallel base LM head and a **5-step sequential low-rank Markov chain** (`dspark_markov_rank = 256`).
- **Single Zero-Sync `AclGraph` (`run_dspark_draft_graph_body`)**:
  - All 3 DSpark layers **plus all `K = 5` sequential Markov argmax steps** (each doing `embedding -> matmul -> add -> topk -> TP AllGather -> global argmax -> copy to prev_tok`) execute inside **one** `AclGraph` with **zero D2H syncs** between Markov steps.
  - At the end of replay, only `k_draft * b_cap` `i32` draft token IDs (`<= 640` bytes) are copied back to the host on `tp_rank == 0`.
  - Latency stays flat at **`~7 ms/step`** across `C=1..64`.
- **Context & C2 Carry Synchronization**: Before each draft replay, `commit_accepted_c2_carries` and `store_dspark_context_kv` eagerly commit only the accepted target tokens from the previous verify step (`< 0.3 ms`), keeping DSpark KV and C2 parity states exact even after partial rejection.
- **Pre-Capture Matrix (3.80 s at startup)**:
  - Pre-captures **32 target verify graphs** (`b_cap ∈ {1, 2, 4, 8, 12, 16, 24, 32}`, `q_len = 6`, both short-SWA and long-QLI variants) and **8 DSpark draft graphs** (`b_cap ∈ {1, 2, 4, 8, 12, 16, 24, 32}`, `k = 5`).
  - Graph capture executes on dedicated null KV block `0` so live KV blocks are never touched during capture.
  - Adaptive `K=5` stays enabled up to `b_cap = 32` per DP replica (`32 * 6 = 192 <= 256` graph arena budget), enabling full 5-token speculation all the way to **`C=64`** in `throughput` (`DP2`) mode.

---

## 6. CPU-Offloaded Engram (`188.84 GiB` Host RAM)

Implemented in [src/engram.rs](../deepseek-v41-ascend/src/engram.rs):

- Layers `1` and `14` inject DeepSeek-V4.1's `188.84 GiB` n-gram Engram memory (`8` heads × `256` dim, stored as `INT8` values + `E8M0` per-row power-of-two exponents in host RAM).
- **Per-step host pipeline** (`prepare_dp_batch`, parallelized across DP replicas and tokens with `rayon`):
  1. Compress token IDs via the Engram vocabulary map and hash 2-grams / 3-grams (`EngramHasher`).
  2. Gather rows from the memory-mapped `INT8 + E8M0` tables across the 192 Kunpeng CPU cores.
  3. **Bit-exact NEON BF16 dequantization**: Because `INT8` has at most 7 mantissa bits and `2^(e - 127)` has zero fractional bits, the lower 16 mantissa bits of the `f32` product are identically zero. Replacing `bf16::from_f32(v)` with `bf16::from_bits((v.to_bits() >> 16) as u16)` lets LLVM auto-vectorize the loop with ARM64 NEON instructions with zero precision loss.
  4. Upload the compact `[T_dp, 2048]` BF16 vectors H2D once per step; on-device `run_engram_layer` applies the gated key/value fusion onto the 4-stream mHC residual.

---

## 7. Continuous Batching Scheduler, APC Prefix Cache & HTTP/OASP Server

- **Paged KV & Block-Level APC ([src/kv_cache.rs](../deepseek-v41-ascend/src/kv_cache.rs))**:
  - `KV_BLOCK_SIZE = 128` tokens; `PrefixBlockManager` maintains a rolling content-hash tree of immutable prefix blocks with ref-counted LRU eviction.
  - Achieves **`94.7%`–`97.5%`** engine APC hit rates on multi-turn agent conversations and shared-prefix benchmarks.
- **Continuous Scheduler ([src/scheduler.rs](../deepseek-v41-ascend/src/scheduler.rs))**:
  - Least-loaded DP replica assignment, automatic prefix-cache reuse, chunked prefill (`DSV41_MAX_BATCHED_TOKENS = 2048`), decode/verify batching up to `32` concurrent sequences/DP (`64` total in `throughput`), and exact greedy / top-p / top-k / temperature speculative verification.
- **OpenAI & OASP Compatibility ([src/server.rs](../deepseek-v41-ascend/src/server.rs), [src/chat.rs](../deepseek-v41-ascend/src/chat.rs), [src/tools.rs](../deepseek-v41-ascend/src/tools.rs))**:
  - Serves `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming), and Prometheus `/metrics` (including `vllm:prefix_cache_*` and `ominix:spec_*` counters).
  - Native MiniJinja chat template ([assets/dsv41_chat_template.jinja](../deepseek-v41-ascend/assets/dsv41_chat_template.jinja)) with `thinking` / `reasoning_effort` controls, streaming `<think>` splitting, DeepSeek DSML tool-call parsing (preserving any unclosed tail on truncation), and `max_output_tokens` defaulting safely to `min(remaining_context, 32_768)`.

---

## 8. High-Concurrency Optimization Breakdown (Why It Beats vLLM-Ascend)

Live step profiling on 8× 910B1 pinpointed the exact high-concurrency bottleneck and led to a `1.60×`–`1.76×` jump at `C=32..64`:

| Stage | `C=1` | `C=16` | `C=32` | `C=64` | Key Change |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **vLLM-Ascend (`throughput`)** | 43.1 tok/s | 587.3 tok/s | 1,083.3 tok/s | 744.0 tok/s | Python + `torch_npu` + ZMQ multi-process baseline |
| **OminiX Rust (unfused W4A8 MoE)** | 77.2 tok/s | 554.5 tok/s | 811.0 tok/s | 1,174.7 tok/s | 5-kernel MoE (`zero_tensor` + `GMM1` + `clipped_swiglu` + `dynamic_quant` + `zero_tensor`) scanned 87.5% zero rows (`92.1 ms` / 40 layers at `C=32`) |
| **OminiX Rust (Fused MoE + NEON Engram + `b_cap=32/K=5`)** | **85.9 tok/s** | **728.5 tok/s** | **1,298.4 tok/s** | **2,064.3 tok/s** | Fused `aclnnGroupedMatmulSwigluQuantWeightNzV2` + no `zero_tensor` (`27.5 ms` / 40 layers = **3.35× MoE speedup, `-64.7 ms/step`**) + NEON Engram + `HCCL_BUFFSIZE=1400` + `K=5` up to `C=64` |

### Summary of Advantages Over `vLLM-Ascend`
1. **No Python/PyTorch/IPC tax**: Single native Rust process drops `C=1` TTFT by `3.1×–3.4×` and pushes `C=1` decode to `100.7 tok/s` (`perf`) / `85.9 tok/s` (`throughput`) vs vLLM's `42–43 tok/s`.
2. **End-to-end `AclGraph` (Target + DSpark Markov)**: Keeps `K=5` speculation active through `C=64` with `~7 ms` draft latency and `4.60` accepted tokens/step on live coding tasks.
3. **Fused W4A8 MoE + dual-stream shared-expert overlap**: Eliminates ~`2.7 GiB/step` of wasted HBM traffic on empty expert rows at `C=32`.
4. **Native 192-core NEON CPU Engram**: Eliminates CPU stalls between NPU graph launches.
5. **Mode-Switch Reliability**: [ominix-ascend-ctl.sh](../deepseek-v41-ascend/scripts/ominix-ascend-ctl.sh) handles Ascend NPU RoCE port `16666` `TIME_WAIT` cleanly (`npu-smi` drain + 15 s settle + automatic retry) for zero-touch live `throughput` ↔ `perf` switching via `POST /v1/ascend/mode`.

---

## 9. Crate Module Map (`16,601` LOC Pure Rust)

| File | LOC | Role |
| :--- | :---: | :--- |
| `deepseek-v41-ascend/src/cann/ffi.rs` | 1,627 | Raw C FFI bindings to CANN 9.3 (`aclrt`, `aclnn`, `hccl`) |
| `deepseek-v41-ascend/src/cann/mod.rs` | 3,271 | Safe `DeviceCtx`, dual arenas, `AclGraph`, Fractal-NZ, op wrappers |
| `deepseek-v41-ascend/src/model.rs` | 4,218 | 40-layer DeepSeek-V4.1 target engine, Sparse MLA/QLI, fused W4A8 EP8 MoE |
| `deepseek-v41-ascend/src/dspark.rs` | 1,056 | 3-layer DSpark MTP + K=5 vocab-parallel Markov `AclGraph` |
| `deepseek-v41-ascend/src/scheduler.rs` | 1,248 | Continuous batching scheduler, DP load balancer, spec verify, metrics |
| `deepseek-v41-ascend/src/weights.rs` | 1,219 | Parallel safetensors loader, W4A8/W8A8/BF16 sharding & NZ repacking |
| `deepseek-v41-ascend/src/chat.rs` | 514 | MiniJinja chat template, tokenizer, `<think>` streaming splitter |
| `deepseek-v41-ascend/src/server.rs` | 499 | Axum OpenAI HTTP/SSE server & Prometheus `/metrics` |
| `deepseek-v41-ascend/src/engram.rs` | 380 | Lock-free CPU n-gram hasher + bit-exact NEON INT8+E8M0 -> BF16 dequant |
| `deepseek-v41-ascend/src/kv_cache.rs` | 305 | Paged SWA/C1/C2/QLI KV pool + APC `PrefixBlockManager` |
| `deepseek-v41-ascend/src/config.rs` | 190 | `ParallelMode` (`Perf` / `Throughput`) and `ModelConfig` parser |
| `deepseek-v41-ascend/src/safetensors.rs` | 164 | Zero-copy mmap safetensors reader |
| `deepseek-v41-ascend/src/tools.rs` | 153 | Streaming DeepSeek DSML tool-call extractor |
| `deepseek-v41-ascend/src/rope.rs` | 123 | YaRN partial RoPE cos/sin table generator |
| `deepseek-v41-ascend/src/bin/*.rs` | 1,661 | `dsv41-ascend-serve`, `dsv41-bench`, `dsv41-parity-check`, `cann-smoke`, `op-unit-test`, `load-bench` |
