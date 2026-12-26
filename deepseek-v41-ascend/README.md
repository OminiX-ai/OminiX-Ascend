# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture, [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the initial Ascend C + NEON/NUMA fusions, [ADR-0002](../docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) for **100% byte-identical determinism** (`HCCL_DETERMINISTIC=true`, `K=5 == K=0`, `APC cold == warm`), [ADR-0003](../docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) for Tier 1 async CPU–NPU pipelining & TBO roofline analysis, [ADR-0004](../docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) for **MC2 HDK `25.3.rc1.2` hardware verification**, **ZeroSync suffix prefill (`t_ep <= 2048`) + 1-step verify coalescing**, **16 active bit-exact Ascend C AIV kernels + 80× `aux_stream` `mhc_pre` overlap**, **hardware-swept `adaptive_spec_k` (`K=5/4/3`)**, and **sub-30s engine init**, and [ADR-0005](../docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md) for **long-context `>65k` QSLI workspace zeroing**, **lossless LIFO KV-OOM preemption**, and **127-trial full 3-stage agent validation (`18.69M` tokens, `0` errors)**.

### Latest Memory & Context Upgrades (`50f4a739b` & `49f731d08`)
- **True Lossless 1M (`1,048,576`) Context Window**: 3-pool SWA-ring KV cache (`SWA ring` + `C1 Long KV` + `C2 Long KV`) + CANN 9.3.0 QSLI fix (`candidateBlockLengthOptional = None`), verified on single-node 8×910B2 at `768K` & `1,000K` (`logprob = -0.00`, `4.26–4.48 s` 1M APC, full `AclGraph` + DSpark `K=5`).
- **LMKDN 3-Tier Local KV Cache (`L1 HBM <-> L2 1 TB RAM <-> L3 2 TB NVMe SSD`)** ([src/tiered_kv.rs](src/tiered_kv.rs)): 0-bit lossless `LMKDN001` BF16 frames with IEEE-CRC32, fast header-only startup hydration surviving cold server restarts (`tier: "ssd"`), async background auto-spill, and transparent `SSD -> RAM -> HBM` auto-restore (`36.3K` prefix restored in `1.97 s`, `min_lp = -0.0000`).
- **Plan B Active Sparse-Gather Host RAM Long KV (`RamLongKvPool`)** ([src/ram_kv.rs](src/ram_kv.rs)): keeps SWA ring + INT8 `index_k` in HBM and places overflow active BF16 `long_kv[0..4]` in shared per-DP Host RAM (`+12.57M` extra active tokens → `14.76M` total active cluster tokens on single-node 8×910B2; `32/32` hardware `--ram-smla-probe` cases `max_diff = 0.000000`; `81.6K` forced RAM & `37.5K` hybrid HBM→RAM auto-overflow verified exact at `-0.0000`).

---

## Benchmarks vs `vLLM-Ascend` (8× Ascend 910B1, Atlas 800T A2)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP enabled on both engines; OminiX **v6** runs with `HCCL_DETERMINISTIC=true` and 100% bit-exact AIV kernels). 8-NPU weight loading completes in **`18.6–23.8 s/card`** (`26.6–30.0 s` engine ready, **`39 s` full server boot** incl. 40 pre-captured `AclGraph`s, down from `~203 s` — **`5.2×` faster**).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v6 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **113.11** | **2.62×** | 46.60 | **116.16** | 444.1 ms | **67.8 ms** |
| **C=4** | 170.61 | **353.23** | **2.07×** | 50.29 | **101.98** | 522.0 ms | **176.6 ms** |
| **C=8** | 318.35 | **597.33** | **1.88×** | 52.73 | **93.08** | 644.4 ms | **195.3 ms** |
| **C=16** | 587.31 | **1,005.76** | **1.71×** | 48.40 | **77.08** | 516.2 ms | **296.1 ms** |
| **C=32** | 1,083.28 | **1,598.57** | **1.48×** | 43.36 | **58.00** | 567.0 ms | **412.1 ms** |
| **C=48** | — | **2,114.57** | — | — | **53.36** | — | **409.6 ms** |
| **C=64** | 744.04 | **2,453.42** (`2,622.78` warmed) | **3.30×** (`3.53×`) | 27.77 | **46.96** (`48.16`) | 1,257.8 ms | **706.5 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v6 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **138.20** | **3.29×** | 45.08 | **142.33** | 414.8 ms | **60.7 ms** |
| **C=4** | 164.46 | **346.29** | **2.11×** | 49.68 | **101.63** | 809.2 ms | **167.4 ms** |
| **C=8** | 220.25 | **585.19** | **2.66×** | 49.97 | **86.97** | 3,656.9 ms | **219.0 ms** |
| **C=16** | 631.09 | **1,047.99** | **1.66×** | 50.49 | **75.52** | 863.7 ms | **320.3 ms** |
| **C=24** | — | **1,301.33** | — | — | **65.97** | — | **300.5 ms** |
| **C=32** | 499.11 | **1,467.96** | **2.94×** | 36.74 | **54.72** | 3,279.3 ms | **517.5 ms** |

### Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`, Byte-Identical)

| Mode & Concurrency | vLLM Agg (tok/s) | **OminiX Rust v6 Agg (tok/s)** | **Speedup** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **124.38** | **2.75×** | 439.1 ms | **49.8 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **658.15** | **3.13×** | 2,019.3 ms | **144.0 ms** |
| **`perf` Cold `C=1`** | 48.09 | **126.20** | **2.62×** | 409.1 ms | **59.6 ms** |
| **`perf` Cold `C=8`** | 171.13 | **641.46** | **3.75×** | 6,202.0 ms | **135.1 ms** |

### Native OASP vs. `ominix-api` OpenAI Chat Completions

#### 1. Long-Context KV-Eviction Pressure (`2 × 30.4K`-tok Agents, `tool_wait` + `8 × 22K` Background Churn, Matched `effort=low`, `temp=0.0`)

Reproduce with [scripts/bench_oasp_kv_pressure.py](scripts/bench_oasp_kv_pressure.py); raw JSON: [oasp_kv_pressure_30k_ab.json](../docs/benchmarks/octos_ab/oasp_kv_pressure_30k_ab.json).

| Transport (`ominix-api :8088`) | Resumed TTFT (p50 / mean) | Resumed Turn Mean | KV Cache Retention | Resumed Wire | Speedup |
| :--- | :---: | :---: | :---: | :---: | :--- |
| OpenAI HTTP `/v1/chat/completions` | `5,092.5 ms` / `5,101.6 ms` | `5,792.2 ms` | `0.00%` (evicted) | `412.9 KB` | baseline |
| **Native OASP WS `/v1/oasp/ws` + HBM Pin** | **`118.5 ms` / `118.7 ms`** | **`672.0 ms`** | **`99.43%`** (`238` blks/DP pinned) | **`2.6 KB`** | **`42.98×` TTFT · `8.62×` turn · `158.8×` less wire** |

#### 2. Live `octos` (2.1.0) Coding Agent Concurrency Sweep (`C=1, 4, 8, 16`)

`taskflow` suite ([scripts/bench_octos.py](scripts/bench_octos.py), matched `effort=low`, stdlib `unittest` verification). Raw JSONs: [docs/benchmarks/octos_ab/](../docs/benchmarks/octos_ab/).

| Engine & Mode | `ominix-api` Transport | Conc. | Pass | Suite Wall | Median Task | Tasks / min | Output Tok/s | Client Hit / APC | Speedup / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OminiX Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws`** | **`C=1`** | **8/8** | **222.45 s** | **25.34 s** | **2.16** | **139.7** | **90.6% / 97.87%** | 100% pass (OpenAI `C=1`: 7/8, 1×300s timeout, `24.82 s` med) |
| **OminiX Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws`** | **`C=4`** | **8/8** | **70.60 s** | **34.25 s** | **6.80** | **377.8** | **89.9% / 97.62%** | **`1.36×` wall / `+12.6%` tok/s** vs matched OpenAI (`95.80 s`, `335.5 t/s`) |
| **OminiX Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws` (warm / cold)** | **`C=8`** | **8/8** | **68.50 / 67.59 s** | **41.38 / 46.72 s** | **7.01 / 7.10** | **444.7 / 425.4** | **90.6% / 97.74%** | **`1.85×` wall vs vLLM OASP** · median parity vs matched OpenAI (`58.7–66.6 s`) |
| **OminiX Rust v6 (`throughput`)** | **Native OASP WS `/v1/oasp/ws` (`16` agents)** | **`C=16`** | **16/16** | **79.47 s** | **51.52 s** | **12.08** | **717.5** | **90.3% / 97.52%** | **`1.24×` wall · `1.28×` median · `+7.9%` tok/s · min hit `86.7%`** |
| OminiX Rust v6 (`throughput`) | OpenAI HTTP `/v1/chat/completions` (matched `low`) | `C=16` | 16/16 | 98.72 s | 66.00 s | 9.72 | 664.7 | 88.8% / 97.62% | KV pressure drops individual tasks to `76.0%` hit (`155` vs `141` calls) |
| OminiX Rust v6 (`throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 410.4 | 85.4% / 97.60% | `octos` strips `reasoning_effort` on custom URLs → `high` (`1.71×` slower) |
| vLLM-Ascend (`throughput`) | OASP WS `/v1/oasp/ws` (`effort=low`) | `C=8` | 8/8 | 125.08 s | 65.52 s | 3.84 | 246.5 | — / 85.4% | vLLM `effort=low` baseline |

### Full 127-Task Matched Agent Benchmark Suite (`octos 2.1.0`, OpenAI HTTP vs. Native OASP v2, `EFFORT=low`)

| Suite | Matched OpenAI HTTP | **Native OASP v2 (`20261210-1925`)** | Native OASP v2 Gain | Backend Errors |
| :--- | :---: | :---: | :--- | :---: |
| **Terminal-Bench 2.1** (`87`, `N=4`) | `49/87` (`56.32%`), `4h 20m` (`3.31M` out) | **`53/87` (`60.92%`), `3h 40m` (`2.12M` out)** | **`+4.60 pp` · `1.18×` wall · `-36%` out tok** | **0** |
| **AlgoTune `algo20`** (`20`, `N=1`) | Mean `2.678×` (`19/20` scored), `5h 16m` | **Mean `3.882×` (`20/20` scored, max `39.54×`), `2h 23m`** | **`+44.9%` mean · `2.22×` wall · `97.7%` hit** | **0** |
| **Frontier-CS `fcs20`** (`20`, `N=2`) | Mean `0.1765` (`8/20` `>0`), `4h 32m` (`22.7M` in) | **Mean `0.2248` (`12/20` `>0`, max `0.605`), `4h 29m` (`38.4M` in)** | **`+27.4%` mean · `+69%` prompt tok (`97.1%` hit)** | **0** |
| **Total (`127` tasks)** | `123/127` scored, `14h 08m` (`3,959` calls) | **`126/127` scored, `10h 31m` (`3,371` calls)** | **`1.34×` wall (`-3h 37m`) · `-31%` out tok** | **0** |

Continuous 5-stage NPU telemetry (`20h 19m`, `167` trials): `1,793,095` steps, `25.48M` computed tokens, **`99.26%` APC chunk hit rate**, **`3.590 tok/step` DSpark accept**, `3,295` HBM pins / `0` leaks, `26` lossless LIFO KV preemptions, `0` errors. Full per-task breakdown & raw CSVs: [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](../docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md).

---

## Custom Ascend C (`dav-c220-vec`) AIV & ARM64 NEON Kernels

All **17 standalone Ascend C (`dav-c220-vec`) AIV kernels** (**16 active in production** + 1 retained bit-exact Cube-vs-AIV study kernel) live in [kernels/dsv41_aiv_kernels.cpp](kernels/dsv41_aiv_kernels.cpp), compile at `cargo build` time via `ccec` + `ld.lld` ([build.rs](build.rs)), and run inside `AclGraph` via `aclrtLaunchKernelWithHostArgs` with zero ACLNN workspace allocations (~1,300+ kernel launches eliminated per step). Details: [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) §4.2 and [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)–[ADR-0004](../docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md).

| # | Kernel | Scope / Fused Ops (Launches) | Hardware Parity | Speedup (910B1) | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | `dsv41_fused_router` | Target `AllToAllV` prefill (`t_ep > 2048`) top-6 router (`400 -> 40`) | `id_mis=0`, `cos=1.0` | **`16.61×`** | Active |
| 2 | `dsv41_fused_router_pack_ep8_i8` | Target ZeroSync EP8 pre-AllGather router + 64B I8 pack (`440 -> 40`) | **100% bit-exact** | **`7.38×`** (#2+#3) | Active |
| 3 | `dsv41_fused_unpack_mask_i8` | Target ZeroSync EP8 post-AllGather unpack + local mask (`400 -> 40`) | **100% bit-exact** | *(with #2)* | Active |
| 4 | `dsv41_fused_router_pack_ep8_bf16` | DSpark ZeroSync EP8 pre-AllGather `E=128, K=3` + BF16 pack (`33 -> 3`) | **100% bit-exact** | Verified | Active |
| 5 | `dsv41_fused_unpack_mask_bf16` | DSpark ZeroSync EP8 post-AllGather unpack + local mask (`24 -> 3`) | **100% bit-exact** | Verified | Active |
| 6 | `dsv41_fused_rms_norm_bf16_i8` | Single-pass UB FFN RMSNorm emitting `y_bf16` + `(y_i8, y_sc)` (`80 -> 40`) | `max=0`, `max_sc_d=0.0` | **`2.42×`** | Active |
| 7 | `dsv41_fused_engram_gate` | Engram layers `1, 14` (replaces 950-only `aclnnEngramGate`, `62 -> 2`) | `cos=1.0`, `max_abs=0.0` | **`6.90×`** | Active |
| 8 | `dsv41_fused_mhc_collapse` | Eager / standalone 4-stream mHC delayed collapse (`4 -> 1`) | `cos=1.0`, `max_abs=0.0` | **`3.40×–3.64×`** | Active |
| 9 | `dsv41_fused_clipped_swiglu_quant_i8` | 40L W8A8 shared experts `clipped_swiglu(10.0) + quant(I8)` (`80 -> 40`) | **`0 / 110,592` diffs** | **`3.25×`** (`1.96×` vs CANN) | Active |
| 10 | `dsv41_fused_qli_prep` | 8L QLI RoPE + `WholeReduceMax` I8 quant + `iw` + `pad64` (`80–112 -> 8`) | `sc=0`, `iw=0`, `max_iq=1` | **`5.29×`** | Active |
| 11 | `dsv41_fused_c2_pool_norm` | C2 layers `2, 8, 14` carry + exact IEEE `sigmoid` pool + norm (`42 -> 3`) | **`0 / 24,576` diffs** | **`8.59×`** | Active |
| 12 | `dsv41_fused_cast_f32_argmax` | Target LM-head `BF16 -> F32` cast + local Top-1 argmax (`2 -> 1`) | **`exact=true`** | **`7.15×`** | Active |
| 13 | `dsv41_fused_markov_local_argmax` | DSpark 5-step Markov argmax (`30 -> 5`, zero `[B, V]` F32 HBM) | **`exact=true`** | **`7.63×`** | Active |
| 14 | `dsv41_fused_engram_gate_quarot` | `cast + QuaRot[32×32] + engram_gate` study ([ADR-0003](../docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md), `33 -> 1`) | **`0 / 983,040` diffs** | `0.29×` vs AIC Cube | Retained *(Cube faster)* |
| 15 | `dsv41_fused_kv_norm_rope_scatter` | Target (`40L`) + DSpark (`3L`) `RMSNorm + RoPE + paged scatter` (`120 -> 40`) | **`0` bit diffs** | **`5.85×–12.24×`** | Active |
| 16 | `dsv41_fused_mhc_collapse_norm` | Boundary `mhc_collapse + RMSNorm` (L0, post-Engram L1/L14, DSpark) | **100% bit-exact** | Boundary fusion | Active |
| 17 | `dsv41_fused_mhc_post_collapse_norm` | `mhc_post + collapse(next_pre) + RMSNorm (+ I8)` (hides 80× `mhc_pre`) | **`0/0/0` diffs** | **`3.30×–5.65×`** | Active |
| *CPU* | `dequant_engram_row_256` | Kunpeng-920 192-core 16-lane ARM64 NEON INT8+E8M0 → BF16 ([engram.rs](src/engram.rs)) | **100% bit-exact** | Zero-stall `188.84 GiB` | Active |

---

## Build, Verify & Run

```bash
# Point to your Huawei CANN 9.3 installation (auto-detects /usr/local/Ascend/ascend-toolkit/latest if installed there)
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"

cargo test  --release --lib
cargo build --release --bin dsv41-ascend-serve --bin dsv41-bench --bin dsv41-parity-check

# Verify 100% byte-identical parity (golden_vllm_ref.json is bundled under assets/)
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export HCCL_DETERMINISTIC=true
./target/release/dsv41-parity-check "$DSV41_MODEL_DIR" throughput --byte-exact
```

### Start / Switch Modes & Benchmark

```bash
# Auto-detects binary, CANN toolkit, and host primary NIC/IP for HCCL
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
./scripts/ominix-ascend-ctl.sh start throughput
./scripts/ominix-ascend-ctl.sh switch perf
./scripts/ominix-ascend-ctl.sh status

# Run pure-Rust high-concurrency SSE benchmark
./target/release/dsv41-bench \
  --url http://127.0.0.1:8000 \
  --model dsv41 \
  --max-tokens 256 \
  --shared \
  --effort 20 \
  --concurrencies 1,4,8,16,32,64

# Reproduce the 3-stage Harbor/Octos agent benchmark suite against OminiX-API (:8088)
OASP_BASE_URL=http://127.0.0.1:8088 OCTOS_LINUX_BIN=/path/to/octos HARBOR_DIR=/path/to/harbor \
  ./scripts/bench-agent-suite.sh
```
