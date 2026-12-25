# GLM-5.3 (753B `GlmMoeDsaForCausalLM`) Pure-Rust + Ascend C Engine Architecture & Benchmarks

> **Target Platform**: 8× Huawei Ascend 910B1 (`64 GiB` raw / `60.96 GiB` usable HBM per card, `192-core Kunpeng-920`, CANN `9.3.0`).
> **Engine Location**: [`glm53-ascend/`](../glm53-ascend/) — **100% pure Rust + Ascend C (`dav-c220-vec`)**, **zero Python runtime**, **zero PyTorch**, **zero `llama.cpp` / `ggml`**.

---

## 1. Executive Summary

`glm53-ascend` is a ground-up native CANN 9.3 inference and serving engine for full **753B GLM-5.3 (`GlmMoeDsaForCausalLM`, W4A8/W4A16 checkpoint `372.30 GiB`)** on a single 8-card Huawei Atlas 800T A2 node (`8× Ascend 910B1`). It delivers:

- **Zero-Python, zero-`llama.cpp` single-binary stack** (`glm53-ascend-serve`, `glm53-bench`, `glm53-parity-check`, `glm53-op-test`) calling Huawei `libascendcl`, `libopapi`, `libopapi_transformer`, and `libhccl` directly over Rust FFI.
- **13 custom standalone Ascend C (`dav-c220-vec`) AIV fused kernels** compiled at build time via `ccec` + `ld.lld` and embedded directly into the Rust binary via `include_bytes!`, launched inside `AclGraph` with zero workspace overhead.
- **Full Native FP16 Routed MoE + FP16 `FRACTAL_NZ` Router** (lossless Group-128 W4A16 via `aclnnGroupedMatmulV5`, `1.0000000` cosine vs CPU FP64) with `aux_stream` overlap hiding shared-expert and KV/Indexer scatter latency.
- **Absorbed MLA (`H=64, D_nope=512, D_rope=64`) + 21-Layer IndexShare DSA** (`aclnnSparseFlashAttention(attentionMode=2)` + `aclnnQuantLightningIndexerV3`), achieving near-flat `O(1)` decode latency up to 12K+ tokens (`40.66 ms` @ 4K, `43.72 ms` @ 12K) and 4/4 exact needle recall up to `12,584` tokens.
- **Lossless Layer 78 Recursive Multi-Token Prediction (`MTP K=3`)** with post-norm target/MTP hidden alignment (`model.norm` + `shared_head.norm`) and **right-aligned fixed-pad `CapturedMtpGraph`** (zero eager fallback across mixed acceptance batches `B = 1..64`):
  - **`48.63 tok/s`** single-user decode in `perf` (`DP1/TP8/EP8`, `1.78×` over `K=0` `27.37 tok/s`, `mean_accept = 3.05`, 128/128 byte-exact)
  - **`45.92 tok/s`** single-user decode in `throughput` (`DP2/TP4/EP8`, **`2.59×`** over `K=0` `17.72 tok/s`, `mean_accept = 3.49`, 128/128 byte-exact)
  - **`623.2 tok/s`** live HTTP `C=64` (`perf` cold) and **`765.3 tok/s`** live HTTP `C=128` (`throughput` cold) / **`698.9 tok/s`** (`shared-OASP`)
- **Dual Topology Support (`perf` `DP1/TP8/EP8` & `throughput` `DP2/TP4/EP8`)** with 100% deterministic `HCCL_DETERMINISTIC=true`, multi-sequence batched chunked prefill (`chunk=1024`), 128-token Automatic Prefix Caching (APC), and **Native OASP** (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`) delivering **`10.94×` TTFT speedup** (`2,783.7 ms → 253.7 ms`) on ~5K-token agent prompts with parallel all-DP prefix warming.

---

## 2. Model Architecture & Memory Footprint (8× Ascend 910B1)

GLM-5.3 (`GlmMoeDsaForCausalLM`) consists of:
- **78 Target Transformer Layers**: Layers `0..2` Dense MLP (`intermediate = 12,288`), Layers `3..77` Routed + Shared MoE (`256` routed experts, `top-8`, `moe_intermediate = 2,048`, sigmoid + `e_score_correction_bias`, `routed_scaling_factor = 2.5`, 1 TP-sharded shared expert).
- **Absorbed Multi-Head Latent Attention (MLA)**: `H = 64` heads, `q_lora_rank = 2048`, `kv_lora_rank = 512`, `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64` (interleaved RoPE, `rope_theta = 8,000,000`), `v_head_dim = 256`, `vocab_size = 154,880`.
- **21-Layer IndexShare DSA (`index_topk = 2048`)**: Only 21 target layers (`0, 1, 2, 6, 10, ..., 74`) + Layer 78 MTP carry full `GlmMoeDsaIndexer` weights (`32` heads × `128` dim); the remaining 57 `"shared"` layers reuse the preceding full layer's `sparse_indices [T, 1, 2048]` directly, cutting QLI V3 compute and indexer K cache HBM by **73%**.
- **Layer 78 Recursive MTP Head**: Full MoE + IndexShare transformer block (`enorm`, `hnorm`, `eh_proj [6144, 12288]`, `shared_head.norm`, sharing `embed_tokens` and `lm_head` with target).

### Live & Multi-Node HBM Budget per Ascend 910B1 Card (`60.96 GiB` usable)

| Mode | Nodes / Topology | Weights + Comms HBM | Arena + Headroom | KV Cache Capacity | Verification Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`perf`** | 1×8 (`DP1 / TP8 / EP8`) | `50.77 GiB` | `960M` + `256M` + `1.38G` | **`726` blks (`92,928` toks/DP)** | **Hardware-verified live (8×910B1)** |
| **`throughput`** | 1×8 (`DP2 / TP4 / EP8`) | `53.54 GiB` | `960M` + `256M` + `2.12G` | **`434` blks/DP (`111,104` total)** | **Hardware-verified live (8×910B1)** |
| **`cluster-perf`** | 2×8 RoCE (`DP1 / TP16 / EP16`) | `~27.0 GiB` (est.) | `960M` + `256M` + `1.62G` | **`~2,750+` blks (`>350K` toks/DP)** | Sharding + TCP loopback verified |
| **`cluster-throughput`** | 2×8 RoCE (`DP2 / TP8 / EP16`) | `~29.6 GiB` (est.) | `960M` + `256M` + `2.38G` | **`~2,500+` blks/DP (`>640K` total)** | Sharding + TCP loopback verified |

### Cross-Node RoCE HCCL Architecture (`src/cluster.rs`)
- **Pure-Rust TCP Rendezvous (`G53C` binary framing, `TCP_NODELAY`)**: Node 0 generates a `4,108`-byte `HcclRootInfo` via `HcclGetRootInfo` on device 0, validates `mode`, `nnodes`, `local_world_size`, and model fingerprint (`layers/vocab/hidden/experts/mtp`) against Node 1, and broadcasts `HcclRootInfo`. Both nodes then spawn 8 parallel OS threads calling `aclrtSetDevice(local_rank)` + `HcclCommInitRootInfo(16, &root_info, global_rank)` concurrently so all 16 ranks join the RoCE communicator without deadlocking.
- **Topology-Aware Communicators**:
  - `cluster-perf` (`DP1 / TP16 / EP16`): shares ONE 16-rank RoCE communicator (`tp_comm == ep_comm`), cutting per-card routed experts `32 → 16`, attention heads `8 → 4`, dense/shared FFN `1/16`, and vocab shard `154,880 / 16 = 9,680` (exact `FRACTAL_NZ` C0=16 multiple!).
  - `cluster-throughput` (`DP2 / TP8 / EP16`): keeps **`TP8` 100% intra-node over HCCS** (`HcclCommInitAll([0..8])` on each server, with Node 0 = DP0 and Node 1 = DP1) and uses cross-node RoCE **exclusively** for the 16-rank `EP16` MoE `AllGather`/`ReduceScatter`!
- **Two-Phase Cluster KV Negotiation**: Before allocating KV blocks, both nodes report their minimum post-weight-load free HBM and agree on `min(node0_blocks, node1_blocks)` so both servers maintain identical paged KV block tables.
- **Lockstep Step Dispatch + Raw Little-Endian Logits Tail**: Node 0 broadcasts `ClusterStepCmd` before dispatching local NPUs so all 16 cards enter HCCL collectives concurrently. For `cluster-throughput` DP1 stochastic sampling (`want_logits=true`), raw little-endian F32 logits stream back in the binary frame tail (`<0.3 ms` over 100GbE RoCE, zero JSON float serialization overhead).

Key HBM optimizations built into [`src/weights.rs`](../glm53-ascend/src/weights.rs):
- **Vocab-sharded `embed_tokens` (`[V_local + 1, 6144]` with permanent zero OOB row) + `lm_head` (`FRACTAL_NZ`)** and **TP-sharded `shared_experts`** (saves `~4.0 GiB/card`).
- **FP16 `FRACTAL_NZ` MoE routers (`[6144, 256]`)** instead of F32 ND (saves `236 MiB/card` = `+14 KV blocks` and speeds up router GEMM `2.0–3.7×`).
- **Single shared 8-card HCCL communicator** in `perf` mode via `HcclCommInitAll` (saves `~250 MiB/card`).
- **192-core cache-tiled CPU INT4 repack** (`compressed-tensors` unsigned `0..15` → branchless `(raw ^ 8) & 0xF` signed LSB-first CANN `INT4Pack`) streamed through double-buffered page-locked `PinnedBuf` staging.

---

## 3. Custom Ascend C (`dav-c220-vec`) AIV Kernels

All 13 custom kernels live in [`glm53-ascend/kernels/glm53_aiv_kernels.cpp`](../glm53-ascend/kernels/glm53_aiv_kernels.cpp) and are compiled into a standalone AIV ELF binary during `cargo build` via [`build.rs`](../glm53-ascend/build.rs). Every kernel is verified against CPU FP64 references in `glm53-op-test`:

| # | Kernel | Function & Fusion Scope | Precision / Verification (`glm53-op-test`) |
| :---: | :--- | :--- | :--- |
| **K1** | `glm53_fused_rms_norm_bf16_i8` | UB-resident RMSNorm (`D <= 6144`) → `BF16` + optional dynamic `INT8` `(y_i8, y_sc)` | `bf16_cos = 1.0000000`, `i8_cos = 1.0000000`, `0/1024` nondet |
| **K2** | `glm53_fused_add_rms_norm_bf16_i8` | Single-pass residual `BF16 + (BF16\|FP16) → BF16` + RMSNorm → `(BF16\|FP16)` + optional `INT8` | `res_cos = 1.0000000`, `y_cos = 1.0000000` (BF16 & FP16 modes) |
| **K3** | `glm53_fused_kv_norm_rope_scatter` | MLA KV prep: RMSNorm on `[0..512)` + interleaved RoPE on `[512..576)` + paged scatter into split `kv_nope`/`kv_rope` | `cos = 1.0000000`, `max_err = 0.00000` |
| **K4** | `glm53_fused_q_rope_concat` | Split/transpose `q_raw [T, H_loc, 256]` → `q_nope [H_loc, T, 192]` + interleaved RoPE `q_rope [T, H_loc, 64]` (with strict `PIPE_ALL` barriers across `PIPE_V→PIPE_S`) | `cos = 1.0000000`, `max_err = 0.00000`, `0` bad bits at `T=820` |
| **K5** | `glm53_fused_qli_k_norm_rope_scatter` | IndexShare K prep: `LayerNorm(128, w, b)` + first-64 interleaved RoPE + INT8 quant + paged scatter | `cos = 1.0000000`, `max_err = 0.00000`, `0/1024` nondet |
| **K6** | `glm53_fused_qli_q_prep` | IndexShare Q prep: 32-head first-64 interleaved RoPE + per-head INT8 quant + `iw * (1/64)` FP16 scaling | `cos = 1.0000000` |
| **K7** | `glm53_fused_swiglu` | Unclipped SwiGLU supporting 3 modes: `BF16→BF16`, `BF16→INT8` (dense/shared), and **`FP16→FP16`** (routed MoE) | `bf16_cos = 1.0000000`, `f16_cos = 1.0000000`, `i8_cos = 0.99995` |
| **K8** | `glm53_fused_router_sigmoid` | FP16/FP32 logits → exact FP32 `sigmoid + e_score_correction_bias` → Top-8 → normalized & local-expert-masked `BF16\|FP16` weights | `ids = EXACT`, `w_cos = 1.0000000` |
| **K9** | `glm53_fused_router_pack_ep8_bf16` | `Throughput` ZeroSync EP8 pack: fused router + 64B-aligned `[x_2B(12288) \| ids(32) \| w_f32(32)] = 12352 B` | `ids = EXACT`, `x = BIT-EXACT` |
| **K10** | `glm53_fused_unpack_mask_ep8_bf16` | `Throughput` ZeroSync EP8 unpack after `AllGather`: unpack `x (BF16\|FP16)`, `ids`, and local-masked `BF16\|FP16` weights | `ids = EXACT`, `mw_cos = 1.0000000` |
| **K11** | `glm53_fused_cast_f32_argmax` | Vocab-parallel LM Head `BF16→F32` cast + fused local Top-1 argmax (`V_local = 19,360` or `38,720`) | `BIT-EXACT` |
| **K12** | `glm53_fused_mtp_eh_norm_cat` | Layer 78 MTP entry: `cat(RMSNorm(embed, enorm), RMSNorm(hidden, hnorm))` → `[T, 12288]` BF16 | `cos = 1.0000000` |
| **K13** | `glm53_fill_dense_sparse_indices` | On-NPU causal dense index fill `out[r, j] = (j <= pos[r]) ? j : -1`, eliminating up to 16 MiB CPU/H2D per chunk when `S <= 2048` | `BIT-EXACT` (`11.3 us` for `256×2048`) |

---

## 4. Deep Ascend 910B1 Optimization Passes

### 4.1 Native FP16 Routed MoE + FP16 `FRACTAL_NZ` Router (`cos = 1.0000000`)
Live activation telemetry across all 75 MoE layers (`DIAG 4` on real prompts) proved `max(|exp_x|) = 2.12`, `max(|gmm1_out|) = 7.88`, `max(|sw_out|) = 4.22`, and `max(|gmm2_out|) = 1.25` — over `8,000×` below FP16 max (`65,504.0`), with `0` expert scale underflows across all checkpoint layers. Keeping the residual stream (`hidden`) in `BF16` while executing the entire MoE block (`K2 → Router F16_NZ → K8/K9 → MoeInitRoutingV3(F16) → GMM1 V5(F16) → K7 SwiGLU(F16) → GMM2 V5(F16) → MoeTokenUnpermute(F16) + Shared W8A8→F16 → HCCL F16 → K2 BF16 fold`) natively in **FP16** delivers:
- **Router GEMM (`[T, 6144] @ [6144, 256]`)**: `16.9–32.0 us` (`Cast + F32 ND`) → **`8.4–10.5 us`** (`F16_NZ → F16`, **`2.0×–3.7×` faster**, `cos = 1.0000000`, `-236 MiB/card` HBM).
- **75-Layer Routed MoE (`aclnnGroupedMatmulV5` F16 vs BF16)**: saves **`-2.40 ms`** at `T=1`, **`-3.48 ms`** at `T=4`, **`-15.21 ms`** at `T=32`, and **`-17.34 ms`** at `T=64` (`-20%` on `GMM2`), raising single-user `K=0` decode from `24.88 → 27.37 tok/s` (`+10.0%`).

### 4.2 Post-Norm Layer 78 MTP Alignment + Right-Aligned Fixed-Pad `CapturedMtpGraph`
Empirical alignment sweeps on live 753B weights established that GLM-5.3's Layer 78 MTP module expects **post-`model.norm` target hidden states** on step 0, **post-`shared_head.norm` MTP hidden states** on recursive steps `j >= 1`, `pos_offset = 0`, and `inputs_embeds[pos == 0] = 0`:
- **Acceptance Jump**: `d1 = 72.2% → 95.0%`, `d2 = 6.9% → 72.5%`, `d3 = 0.0% → 55.0%`, raising `mean_accept` from **`1.79 → 3.05–3.49 tok/step`** (`128/128` byte-exact vs `K=0`!).
- **Right-Aligned Fixed-Pad `CapturedMtpGraph`**: For multi-sequence batches (`B = 2..64`) where each sequence accepts a different number of tokens (`ql ∈ 1..4`), `step_j = 0` right-aligns each sequence's real tokens at the tail `[q_pad - ql .. q_pad)` of a fixed `q_pad = 1 + K` window (leading dummy slots write safely to scratch block 0). Because `K13`, `QLI V3`, and `SparseFlashAttention(sparseMode=3)` are all bottom-right causal-aligned, **every mixed-acceptance batch runs 100% inside a single captured Layer 78 `AclGraph` with zero eager fallback** and static `last_idx_d`, boosting live `C=32..64` HTTP throughput by **`+25% to +30%`**.

### 4.3 `aux_stream` Compute/Memory Overlap & Zero-Sync Pinned H2D
- Dual-stream overlap (`ctx.fork_aux()` / `ctx.join_aux()`) executes MLA `kv_a_proj + K3` and Indexer `wk + K5` concurrently with `q_a_proj + q_b_proj + K4 + w_uk`, and executes TP-sharded `shared_experts` concurrently with routed MoE (`+9%` net decode speedup).
- All per-step `AclGraph` metadata (`local_ids`, `cos32`, `sin32`, `slots`, `block_table`, `seq_kv`, `pos`) upload via zero-sync pinned async H2D (`copy_slice_to_buf_async`) before a single `aclmdlRIExecuteAsync` replay call.

### 4.4 Continuous Batching, Multi-Sequence Batched Prefill & Parallel All-DP OASP
- **Multi-Sequence Batched Prefill** packs multiple waiting requests up to `PREFILL_CHUNK_SIZE = 1024` tokens per DP into one `engine.prefill()` call (with `next_token_hint` preserving contiguous Layer 78 MTP KV across chunk boundaries).
- **Parallel All-DP OASP Warming**: In `throughput` (`DP2`) mode, `/v1/oasp/warm` warms and pins **both DP0 and DP1 simultaneously in one lockstep prefill step** (zero extra latency), maintaining exact 50/50 load balance (`398/398` free blocks, `35/35` pinned blocks across DP0/DP1).

---

## 5. Live 8× Ascend 910B1 Verification & Benchmark Results

All numbers below were measured live on **8× Ascend 910B1 (`CANN 9.3.0`)** running the full 753B `GLM-5.3-W4A8` checkpoint with `HCCL_DETERMINISTIC=true`.

### 5.1 Correctness, Determinism, Lossless MTP & Long-Context Needle Recall (`glm53-parity-check`)

| Check | `perf` (`DP1/TP8/EP8`) | `throughput` (`DP2/TP4/EP8`) |
| :--- | :---: | :---: |
| **Multi-Domain Quality** (Math `<think>` `37×43=1591`, ZH Python `quick_sort`, XML `get_weather` tool call) | **3/3 PASS** | **3/3 PASS** |
| **`K=0` Repeat Determinism (`k0_a == k0_b`)** | **`true`** (`27.37 tok/s`, `36.24 ms/tok`) | **`true`** (`17.72 tok/s`, `56.00 ms/tok`) |
| **`AclGraph == Eager` Parity** (`S=37` 32/32 & `S=2733` sparse needle) | **`true`** (`100% exact`) | **`true`** |
| **Lossless `MTP K=3 == K=0` Parity** (`128/128` tokens) | **`true` · `48.63 tok/s` (`1.78×`, `acc=3.05`)** | **`true` · `45.92 tok/s` (`2.59×`, `acc=3.49`)** |
| **Lossless `MTP K=4 == K=0` Parity** (`128/128` tokens) | **`true` · `48.04 tok/s` (`1.76×`, `acc=3.34`)** | **`true` · `44.66 tok/s` (`2.52×`, `acc=4.00`)** |
| **Needle Recall `S = 820` (`chunk=1024`)** | **PASS** (`TTFT 443.7 ms`, `1,848 tok/s`) | **PASS** (`TTFT 584.3 ms`, `1,403 tok/s`) |
| **Needle Recall `S = 3,200` (DSA + 21-L IndexShare active)** | **PASS** (`TTFT 1,788.4 ms`, `1,789 tok/s`) | **PASS** (`TTFT 2,287.3 ms`, `1,399 tok/s`) |
| **Needle Recall `S = 6,328` (DSA + 21-L IndexShare active)** | **PASS** (`TTFT 3,455.1 ms`, `1,831 tok/s`) | **PASS** (`TTFT 4,455.5 ms`, `1,420 tok/s`) |
| **Needle Recall `S = 12,584` (DSA + 21-L IndexShare active)** | **PASS** (`TTFT 6,819.4 ms`, `1,845 tok/s`) | *(verified up to 6.3K)* |

### 5.2 Warmed-Up `AclGraph` Long-Context Scaling (`B=1/DP`, `perf` `DP1/TP8/EP8`)

| Context Length (`S`) | `q=1` (`K=0`) Step Latency | `q=1` Effective tok/s | `q=4` (`K=3` Verify) Step Latency | DSA Overhead vs `S=512` |
| ---: | :---: | :---: | :---: | :---: |
| **`512` (dense K13)** | `38.06 ms` | `26.3 tok/s` | `52.29 ms` | baseline |
| **`4,096` (21-L QLI V3)** | **`40.66 ms`** | **`24.6 tok/s`** | **`57.59 ms`** | `+2.60 ms` (`+6.8%`) |
| **`12,288` (21-L QLI V3)** | **`43.72 ms`** | **`22.9 tok/s`** | **`56.92 ms`** | `+5.66 ms` (`+14.9%`) |

### 5.3 Live HTTP Serving Concurrency Sweeps (`glm53-ascend-serve` + `glm53-bench`, `MTP K=3`, `max_tokens=128`)

#### (a) Cold Prompts (`~37` prompt tokens, `APC = 0%`)

| Concurrency | `perf` TTFT p50 | **`perf` Per-User / Aggregate** | `throughput` TTFT p50 | **`throughput` Per-User / Aggregate** |
| ---: | :---: | :---: | :---: | :---: |
| **C=1** | **154.5 ms** | **40.1 / 38.6 tok/s** | 161.4 ms | 35.0 / 33.7 tok/s |
| **C=4** | **171.2 ms** | **22.1 / 81.3 tok/s** | 192.7 ms | 21.5 / 82.9 tok/s |
| **C=8** | **206.0 ms** | **18.9 / 143.0 tok/s** | 206.0 ms | 17.7 / 131.1 tok/s |
| **C=16** | **218.3 ms** | **15.8 / 233.5 tok/s** | 254.3 ms | 15.0 / 224.8 tok/s |
| **C=32** | **333.6 ms** | **12.8 / 377.6 tok/s** | 395.8 ms | 12.4 / 363.2 tok/s |
| **C=64** | **334.4 ms** | **10.7 / 623.2 tok/s** | 498.8 ms | 10.6 / 602.7 tok/s |
| **C=128** | *(DP1 max 64)* | — | **485.2 ms** | **6.1 / 765.3 tok/s** |

#### (b) Shared System Prompt via Native OASP Warm+Pin (`720` prompt tokens, `640` cached = `88.9%` hit)

| Concurrency | `perf` TTFT p50 | **`perf` Per-User / Aggregate** | `throughput` TTFT p50 | **`throughput` Per-User / Aggregate** |
| ---: | :---: | :---: | :---: | :---: |
| **C=1** | **216.1 ms** | **42.7 / 40.1 tok/s** | 301.9 ms | 34.1 / 31.8 tok/s |
| **C=4** | **257.6 ms** | **24.1 / 87.7 tok/s** | 271.8 ms | 22.0 / 80.3 tok/s |
| **C=8** | 347.7 ms | 18.0 / 134.0 tok/s | **334.9 ms** | **18.8 / 135.7 tok/s** |
| **C=16** | 467.1 ms | 14.1 / 197.3 tok/s | **458.0 ms** | **15.2 / 212.8 tok/s** |
| **C=32** | 465.9 ms | 11.1 / 313.4 tok/s | 604.4 ms | **12.6 / 358.2 tok/s** (`+14.3%`) |
| **C=64** | 466.1 ms | 8.3 / 480.2 tok/s | 604.7 ms | **9.7 / 556.4 tok/s** (`+15.9%`) |
| **C=128** | *(DP1 max 64)* | — | **604.8 ms** | **5.6 / 698.9 tok/s** |

#### (c) Heavy Agent Shared Context via Native OASP Warm+Pin (`4,596` prompt tokens, `4,480` cached = `97.5%` hit)

| Concurrency | `perf` TTFT p50 | **`perf` Per-User / Aggregate** | `throughput` TTFT p50 | **`throughput` Per-User / Aggregate** |
| ---: | :---: | :---: | :---: | :---: |
| **C=1** | **248.2 ms** | **43.7 / 40.6 tok/s** | 380.2 ms | 29.1 / 27.0 tok/s |
| **C=4** | 341.0 ms | **20.5 / 74.1 tok/s** | **338.3 ms** | 20.4 / 75.3 tok/s |
| **C=8** | 514.5 ms | **16.9 / 123.2 tok/s** | **340.3 ms** | 15.7 / 117.5 tok/s |
| **C=16** | **585.1 ms** | 13.0 / 187.1 tok/s | 700.1 ms | **13.5 / 190.3 tok/s** |
| **C=32** | **584.3 ms** | 9.6 / 279.3 tok/s | 733.3 ms | **10.5 / 304.1 tok/s** (`+8.9%`) |

### 5.4 Native OASP End-to-End Live Verification (`~5K`-Token Agent Context, `perf` mode)

| Endpoint / Test | Prompt / Cached Tokens | TTFT | End-to-End Wall | Speedup / Result |
| :--- | :---: | :---: | :---: | :--- |
| Cold Baseline (`/v1/chat/completions`) | `4,999` / `0` (`0%`) | `2,783.7 ms` | `3,842.3 ms` | baseline (32 output tokens) |
| **`/v1/oasp/warm` + `/v1/oasp/pin`** | `4,978` / `4,864` pinned (`38` HBM blks) | `238.8 ms` warm / `1.5 ms` pin | — | `ttl_seconds = 300`, `/v1/oasp/unpin` `0.9 ms` |
| **`/v1/oasp/chat` (OASP Pin Hit)** | `4,990` / **`4,864` (`97.5%`)** | **`253.7 ms`** | **`1,160.3 ms`** | **`10.97×` TTFT · `3.31×` wall** |
| OpenAI Non-Stream `<think>` (`29×31`) | `23` / `0` (`96` comp toks) | `127.0 ms` | `1,840.8 ms` (`55.5 tok/s` dec) | Clean `reasoning_content` + `**29 × 31 = 899**` |
| OpenAI SSE Stream XML Tool Call | `174` / `0` (`18` comp toks) | `241.0 ms` | `538.9 ms` | Structured `tool_calls: get_weather(Shanghai, celsius)` |

---

## 6. Build, Verify & Serve Quickstart

```bash
cd glm53-ascend
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common"
export HCCL_DETERMINISTIC=true

# 1. Unit tests + Release build (compiles all 13 Ascend C dav-c220-vec AIV kernels via ccec)
cargo test --lib
cargo build --release

# 2. Single-card + 8-card kernel/operator accuracy verification
./target/release/glm53-op-test

# 3. Full 8x910B1 quality, determinism, MTP K=3==K=0 & long-context needle verification
export GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8
./target/release/glm53-parity-check --model "$GLM53_MODEL_DIR" --mode perf --spec-k 3 --long-ctx 8192
./target/release/glm53-parity-check --model "$GLM53_MODEL_DIR" --mode throughput --spec-k 3 --long-ctx 4096

# 4. Launch production OpenAI + Native OASP server (perf or throughput)
./target/release/glm53-ascend-serve --model "$GLM53_MODEL_DIR" --mode perf --port 8000 --spec-k 3
# Or via helper script:
GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 GLM53_MODE=throughput ./scripts/glm53-ctl.sh start

# 5. Live concurrency + OASP benchmark
./target/release/glm53-bench --addr 127.0.0.1:8000 --shared --sys-repeat 120 --concurrencies 1,4,8,16,32
```
