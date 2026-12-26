<div align="center">

# OminiX-Ascend

**Native Zero-Python, Zero-`llama.cpp` Multimodal AI Inference Suite for Huawei Ascend 910B1 / 910B2 (CANN 9.3)**

**English** | [简体中文](README_CN.md)

</div>

---

**OminiX-Ascend** is the unified native AI inference repository of the [OminiX](https://github.com/OminiX-ai) ecosystem for **Huawei Atlas 800T A2 (8× / 16× Ascend 910B1 & 910B2, 64 GiB HBM, CANN 9.3.0)**. It consolidates a **Pure-Rust LLM Workspace** and **Native C++ Multimodal Engines** directly on Ascend ACLNN, HCCL, and `AclGraph` — with **zero Python, zero PyTorch, zero Docker, and zero `llama.cpp`** — powered by the shared standalone Ascend C kernel library **[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)** (**28 fused `dav-c220-vec` AIV kernels** in a single ELF with C99/CMake and zero-dependency Rust bindings, reused at 36 hot-path sites across all 7 model families).

> **Zero-`llama.cpp` Architecture:** The `main` branch has completely removed legacy `llama.cpp` code and promotes all 7 native CANN 9.3 engines to top-level directories. Legacy `llama.cpp` / `ggml-cann` / `ominix_diffusion` code is archived on the `legacy-llamacpp` branch.

---

## Architecture Overview

![OminiX-Ascend Architecture](media/OminiX_framework.png)

### Key Highlights

1. **True Lossless 1M (`1,048,576`) Context Window (`deepseek-v41-ascend/`)**
   - **3-Pool SWA-Ring KV Cache**: Decouples HBM KV into 3 independent pools (`SWA ring`, `C1 Long KV`, `C2 Long KV`) with lossless sliding-window ring recycling — a full `1,048,576`-token sequence uses only `~2.89 GiB` Long KV + `2–3` live SWA blocks per NPU (zero truncation, zero lossy quantization, full `AclGraph` + DSpark MTP `K=5`).
   - Hardware-verified on single-node 8× Ascend 910B2 across `768K` and `1,000K` multi-needle & edge-pad tests (`logprob = -0.00`, `4.26–4.48 s` 1M APC hits, zero KV leaks).
2. **LMKDN-Compatible 3-Tier Local KV Cache (`L1 HBM <-> L2 1 TB RAM <-> L3 2 TB NVMe SSD`)**
   - Built directly on `lmkdn::store::TieredKvStore` (`L15HostRam` + `L2LocalNvme` `FsKvStore`) using canonical self-delimiting `LMKDN001` frames with **0-bit lossless `WireDType::Bf16`** and IEEE-CRC32 integrity checks.
   - Fast header-only startup hydration from `DSV41_L3_SSD_DIR` survives full server cold restarts (`tier: "ssd"` in `GET /v1/oasp/kv/directory`), with non-blocking background auto-spill and **transparent `SSD -> RAM -> HBM` auto-restore** (`36.3K` prefix restored in **`1.97 s`** vs `8.24 s` cold prefill, `min_lp = -0.0000`).
3. **Plan B: Active Sparse-Gather Host RAM Long KV (`RamLongKvPool`)**
   - Keeps the tiny SWA ring + INT8 `index_k` / F16 scales in HBM while placing overflow active sessions' BF16 `long_kv[0..4]` in demand-paged shared per-DP Host RAM (`DSV41_ACTIVE_RAM_KV_GB=32` adds **`+12.57M`** active cluster tokens → **`14.76M` combined active cluster tokens** on single-node 8×910B2).
   - Gathers only QLI-selected unique Top-512 BF16 rows (`<= 512 KiB/decode token`) into compact HBM scratch for bit-exact `aclnnSparseFlashMla` (**32/32 hardware probe cases `max_diff = 0.000000`**, `81.6K` forced-RAM & `37.5K` hybrid HBM→RAM auto-overflow verified at `-0.0000`), leaving pure-HBM batches 100% on `AclGraph` + DSpark `K=5`.
4. **Shared `ominix-aiv-kernels` + Native OASP QoS**
   - 28 shared Ascend C (`dav-c220-vec`) fused AIV kernels + model-specific AIV kernels eliminate thousands of kernel launches per step with 100% deterministic `HCCL_DETERMINISTIC=true` execution.
   - Native engine-level **OASP** (`/v1/oasp/{warm,pin,unpin,chat,reprioritize,kv/stats,kv/directory,kv/export,kv/import,kv/l2_*,kv/l3_*}`) delivers up to **`42.98×` TTFT speedup** under multi-tenant KV pressure and **`+4.60 pp`** higher pass rate on Terminal-Bench 2.1.

---

## Native Engine Matrix

| Engine Directory | Model Family | Stack | Hardware Topology | Key Capabilities & Verified Performance |
| :--- | :--- | :--- | :--- | :--- |
| **`deepseek-v41-ascend/`** | **DeepSeek-V4.1-Flash** (`W4A8/BF16` + CPU Engram) | Pure Rust + Ascend C (Zero `ggml`) | 8× & 16× 910B1/910B2 (`DP1/2`, `TP4/8`, `EP8/16`) | **`2,453.4 t/s`** (`C=64`, **`3.30–3.53×`** vs vLLM), **`138.2 t/s`** (`C=1`, **`3.29×`**), **1M lossless ctx**, **3-tier HBM/RAM/SSD KV**, **14.76M (8×) / 27.76M (16×) Active KV**, Native OASP ([Arch](docs/deepseek_v41_architecture.md)) |
| **`glm53-ascend/`** | **GLM-5.3 753B** (`GlmMoeDsaForCausalLM`) | Pure Rust + Ascend C (Zero `ggml`) | 8× 910B1 (`DP1/2`, `TP4/8`, `EP8`) | Native FP16 G128 W4A16 MoE + IndexShare DSA + Layer-78 MTP `AclGraph`: **`48.63 t/s`** (`K=3`, byte-exact), **`765.3 t/s`** (`C=128`), 5K OASP **`10.97×` TTFT** ([Arch](docs/glm53_architecture.md)) |
| **`mistral5-ascend/`** | **Mistral-5 / NemoChonk-Flash-422B-A24B** | Pure Rust + Ascend C (Zero `ggml`) | 8× 910B1/910B2 (`TP8/EP8`) | Hybrid Mamba2/GDP/MQA + 512-Expert MXFP4 MoE + MTP + 11 shared AIV kernels + 7 `cann-bench-ops` (`GDP 12.8 µs/L`, `MXFP4 dequant 630 GB/s`) ([Ops](mistral5-ascend/cann-bench-ops/README.md)) |
| **`minimax_h3/`** | **MiniMax-H3 33B** (Audio + Video) | Native C++ CANN 9.3 (Zero `ggml`) | 8× 910B1/910B2 (`Ulysses SP=8`) | W8A8 FRACTAL_NZ + INT8 A2A + SolH3DWDHead + 32 kHz AudioVAE + `AclGraph`: **124 frames (5.17 s) 1344×768 in `2.895 s` warm E2E** (DiT `2.243 s`, DWD `550.5 ms`, Audio `101.3 ms`) |
| **`qwen_image21/`** | **Qwen-Image-2.1 / 2.1-Turbo** (1K & 2K) | Native C++ CANN 9.3 (Zero `ggml`) | 8× 910B1/910B2 (`Ulysses SP=8`) | W8A8 NZ + INT8 A2A + Parallel Spatial-Strip VAE (`76.2 ms`) + `HcclBroadcast` load (`27.1 s`): **1024×1024 Turbo 8-step `0.534 s` E2E (`49.8 ms/step`, `5.8×`)**, Base 40-step **`2.163 s`** (`6.6×`) |
| **`qwen_asr/`** | **Qwen3-ASR-1.7B** + `libqwen_asr_api.so` | Native C++ CANN 9.3 (Zero `llama.cpp`) | 1×–8× 910B (linear DP) | W8A8 NZ + 10 AIV kernels + `AclGraph`: **`214.7× RT`** (`B=14`, CER `0.38%`), **`56.1× RT`** (`B=1`, `259 tok/s`, CER `0.26%`), **`~1,718× RT`** on 8×910B ([Report](docs/qwen_asr_tts_cann93_opt.md)) |
| **`qwen_tts/`** | **Qwen3-TTS-12Hz-1.7B** + `libqwen_tts_api.so` | Native C++ CANN 9.3 (Zero `llama.cpp`) | 1×–8× 910B (linear DP) | W8A8 NZ + Zero-Sync 15-Group CP + `CANN0` Vocoder: **`86.8 fps`** (`B=1`), **`331.7 fps`** (`B=8`, steady `497 fps`), **`133.1 ms` warm TTFA** streaming (`RTF 0.246`, **`7.4×`** vs CPU) ([Report](docs/qwen_asr_tts_cann93_opt.md)) |

---

## Benchmarks & Hardware Verification

### 1. DeepSeek-V4.1-Flash — 1M Context, 3-Tier KV (`HBM/RAM/SSD`), & Active RAM Sparse-Gather (8× Ascend 910B2, CANN 9.3.0)

All tests below ran on real single-node 8× Ascend 910B2 (`64 GiB HBM × 8`, `2.0 TiB RAM`, `7.0 TB NVMe RAID-0`) with `HCCL_DETERMINISTIC=true`, zero truncation, and 0-bit lossless BF16 KV:

| Verification Milestone | Workload / Configuration | Measured Result | Accuracy / Integrity |
| :--- | :--- | :--- | :--- |
| **Lossless 1M Context (`50f4a739b`)** | `768K` cold (`4% ALPHA`) & APC (`65% BETA`), full `AclGraph` + DSpark `K=5` | `385.91 s` (`1,990 tok/s`) cold · **`3.43 s`** APC (`768,000` cached) | Exact needles, all tokens `logprob = -0.00`, 0 leaks |
| **Lossless 1M Context (`50f4a739b`)** | `1,000K` incremental + APC (`4%` / `50%` / `90%` needles) + 4 edge pads (`0/26/30/34`) | **`4.26–4.48 s`** 1M APC (`999,936` cached) | **7/7 exact**, `logprob = -0.00`, 0 KV leaks |
| **Plan B Hardware Probe (`49f731d08`)** | `dsv41-ascend-smoke --ram-smla-probe` (`ratio ∈ {1,2}`, `ql ∈ {1..2048}`, `sl ∈ {256..2049}`) | **32 / 32 cases PASS** | **`max_diff = 0.000000`**, `mismatches = 0`, `nans = 0` |
| **Plan B Forced Active RAM (`49f731d08`)** | `DSV41_FORCE_RAM_LONG_KV=1`, `DSV41_ACTIVE_RAM_KV_GB=32` (`+12.57M` cluster tok) | `20.4K` (`1,882 tok/s`), **`81.6K`** (`1,593 tok/s`), `81.4K` APC **`1.65 s`** | Exact `ALPHA`/`BETA` (`min_lp = -0.0000`), `411` chunks auto-spilled, 0 leaks |
| **Hybrid HBM → RAM Auto-Overflow** | `DSV41_C1_BLOCKS=128` (`16.2K` HBM cap), `37.5K` hybrid + 3× concurrent `24K` (`72.1K` total) | `37.5K` at **`2,107 tok/s`**, `37.4K` hybrid APC **`1.33 s`**, 3× concurrent 0 preemption | All HBM & RAM needles exact (`min_lp = -0.0000`), 0 leaks |
| **3-Tier Cold-Restart SSD Durability (8× 910B2)** | `1 TB` L2 RAM + `2 TB` L3 NVMe (`/data/kv_cache_l3`), `36.3K` cold → auto-spill → `l3_flush` → **kill & restart** → query `BETA` | Cold `8.24 s` (`4,403 tok/s`) → `141` `.kdn` hydrated (`tier="ssd"`) → **transparent auto-restore `1.97 s`** (`36,096` cached) | Exact `'ASTRAL-4821-QUASAR'` (`min_lp = -0.0000`), `l3_ssd_kv.hits = 141`, promoted to `tier="hbm"`, 0 leaks |
| **2-Node 16× 910B1 RoCE (`cluster-throughput`)** | `DP2/TP8/EP16`, `27.76M` active cluster KV (`14.55M` HBM + `13.21M` RAM), `768 GiB` L2 RAM + `2 TB` L3 SSD, **kill & restart** → `47.6K` `GAMMA`/`DELTA` | `47.6K` cold **`7.82 s` (`6,089 tok/s`)** → `526` `.kdn` hydrated → **cross-node SSD→RAM→DP1 HBM restore `1.58 s`** (`3.62 s` E2E, `47,616` cached) · `:8088` gateway **`0.31 s`** | **32/32** 910B1 hardware probe `max_diff = 0.000000`, exact `'EMERALD-9041-VORTEX'` (`min_lp = -3.1e-5`) & `'OBSIDIAN-5529-NOVA'`, `l3_ssd_kv.hits = 186`, 0 leaks |

### 2. DeepSeek-V4.1-Flash vs. `vLLM-Ascend` & Coding Agent Suites (8× Ascend 910B1)

| Benchmark (`8× Ascend 910B1`, 100% Byte-Exact, DSpark MTP) | **OminiX-Ascend Pure Rust** | Baseline | Speedup / Gain |
| :--- | :---: | :---: | :---: |
| **`throughput` Shared Prefix (`DP2/TP4/EP8`, `C=64`)** | **`2,453.4 t/s`** (`2,622.8` warmed, TTFT `706.5 ms`) | vLLM-Ascend `744.0 t/s` (`1,257.8 ms`) | **`3.30×`** (`3.53×` warmed) |
| **`perf` Shared Prefix (`DP1/TP8/EP8`, `C=1` / `C=32`)** | **`138.2 t/s`** (`60.7 ms`) / **`1,468.0 t/s`** | vLLM-Ascend `42.0 t/s` / `499.1 t/s` | **`3.29×`** / **`2.94×`** |
| **Cold Prefix `C=8` (`APC=0%`, `throughput` / `perf`)** | **`658.2 t/s`** (`144 ms`) / **`641.5 t/s`** (`135 ms`) | vLLM-Ascend `210.5` / `171.1 t/s` | **`3.13×`** / **`3.75×`** |
| **OASP KV Eviction Pressure (`2 × 30.4K` + `8 × 22K` churn)** | **TTFT `118.7 ms` · `99.43%` hit · `2.6 KB` wire** | OpenAI HTTP `5,101.6 ms` (`0.0%` hit, `412.9 KB`) | **`42.98×` TTFT · `8.62×` turn · `158.8×` less wire** |
| **Terminal-Bench 2.1 (`87` tasks, `N=4`, `octos 2.1.0`, `low`)** | **Native OASP v2: `53/87` (`60.92%`), `3h 40m`** | OpenAI HTTP: `49/87` (`56.32%`), `4h 20m` | **`+4.60 pp` · `1.18×` faster · `-36%` out tok** |
| **AlgoTune `algo20` & Frontier-CS `fcs20` (127-task suite)** | **`3.882×` mean** (max `39.54×`) · **FCS `0.2248`** | OpenAI HTTP `2.678×` · `0.1765` | **`+44.9%` Algo20 · `+27.4%` FCS20 · `0` errors** ([CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)) |

### 3. GLM-5.3 753B, Mistral-5 422B, & Native Multimodal Engines (8× / 1× Ascend 910B)

| Model / Engine | Hardware | Measured Performance | Baseline / Reference | Speedup / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **GLM-5.3 753B (`glm53-ascend`)** | 8× 910B1 | **`48.63 t/s`** (`perf` MTP `K=3`, byte-exact) · **`765.3 t/s`** (`throughput C=128`) · 5K OASP **`253.7 ms` TTFT** | `K=0` `27.37 t/s` · 5K cold `2,783.7 ms` | **`1.78×`** MTP · **`10.97×` TTFT** ([Doc](docs/glm53_architecture.md)) |
| **Mistral-5 422B (`mistral5-ascend`)** | 8× 910B1/B2 | 7 novel Ascend C fused ops: `m5_gdp_step_packed` **`12.8 µs/L`**, `m5_mxfp4_dequant` **`44.2 µs` (`630 GB/s`)**, `m5_mxfp4_gemv` **`81.8 µs`** | Naive BF16 / scalar refs | **`64.8×`** dequant · **`35.9×`** GEMV ([Ops](mistral5-ascend/cann-bench-ops/README.md)) |
| **MiniMax-H3 33B (`minimax_h3`)** | 8× 910B1/B2 | **1344×768, 124 frames (5.17 s) audio-video: `2.895 s` warm E2E** (DiT `2.243 s`, DWD `550.5 ms`, Audio `101.3 ms`) | Single-card / FP16 baseline | Zero `llama.cpp`/Zero `ggml`, 0 NaN/Inf |
| **Qwen-Image-2.1 / Turbo (`qwen_image21`)** | 8× 910B1/B2 | **1024×1024 Turbo 8-step: `0.534–0.545 s` E2E (`49.8 ms/step`)** · **Base 40-step: `2.163 s` (`50.2 ms/step`)** · Parallel VAE `76.2 ms` | Initial baseline (`212 s` load → `27.1 s`) | **`5.8×` Turbo / `6.6×` Base**, 2K supported |
| **Qwen3-ASR-1.7B (`qwen_asr`)** | 1× 910B1 | **`214.7× RT`** (`B=14`, `103.06 s` → `0.480 s`, CER `0.38%`) · **`56.1× RT`** (`B=1`, `259 tok/s`, CER `0.26%`) | F16 `12.1× RT` / A16W8 `19.0× RT` | **`17.7×`** vs F16 · **`~1,718× RT`** on 8×910B ([Doc](docs/qwen_asr_tts_cann93_opt.md)) |
| **Qwen3-TTS-12Hz-1.7B (`qwen_tts`)** | 1× 910B1 | **`86.8 fps`** (`B=1`) · **`331.7 fps`** (`B=8`, steady `497 fps`) · **`133.1 ms` warm TTFA** (`CANN0` stream, `RTF 0.246`) | F16 `17.6 fps` / CPU stream `985 ms` TTFA | **`18.8×`** throughput · **`7.4×`** TTFA ([Doc](docs/qwen_asr_tts_cann93_opt.md)) |

---

## Repository Structure

```text
OminiX-Ascend/
├── Cargo.toml                     # Unified Pure-Rust LLM Workspace (DS4F / GLM-5.3 / Mistral-5)
├── CMakeLists.txt                 # Minimal Native CMake for C++ Multimodal Engines (zero llama.cpp)
├── deepseek-v41-ascend/           # Rust: DeepSeek-V4.1-Flash (1M 3-pool KV, LMKDN 3-tier, Plan B Active RAM, DSpark MTP, OASP)
│   ├── kernels/                   #   └── 17 standalone Ascend C (dav-c220-vec) AIV kernels
│   ├── src/{ram_kv,tiered_kv}.rs  #   └── Plan B Active Sparse-Gather RAM KV + LMKDN L2 RAM / L3 NVMe SSD cache
│   └── scripts/                   #   └── Service control & Harbor/Octos agent benchmark scripts
├── glm53-ascend/                  # Rust: GLM-5.3 753B (FP16 W4A16 MoE, IndexShare DSA, Layer-78 MTP AclGraph, OASP)
├── mistral5-ascend/               # Rust: Mistral-5 / NemoChonk-Flash-422B (Mamba2/GDP/MQA, MXFP4 MoE, cann-bench-ops)
├── minimax_h3/                    # C++:  MiniMax-H3 33B Audio-Video (8x Ulysses SP=8, W8A8_NZ, SolH3DWDHead, AudioVAE; zero ggml)
├── qwen_image21/                  # C++:  Qwen-Image-2.1 / 2.1-Turbo (8x Ulysses SP=8, Parallel Spatial-Strip VAE, 2K; zero ggml)
├── qwen_asr/                      # C++:  Qwen3-ASR-1.7B CLI + libqwen_asr_api.so (zero llama.cpp)
├── qwen_tts/                      # C++:  Qwen3-TTS-12Hz-1.7B CLI + libqwen_tts_api.so (zero llama.cpp)
├── qwen_common/                   # C++:  Shared CANN 9.3 base + 10 dav-c220-vec ASR/TTS AIV kernels
├── third_party/                   # Minimal vendored deps (ggml for ASR/TTS GGUF loading, kissfft, miniaudio, nlohmann, stb)
├── media/                         # Architecture diagram (OminiX_framework.png)
└── docs/                          # Architecture docs, ADR-0001..0005, and raw agent benchmark CSVs
```

---

## Quick Start

### Prerequisites

- **Hardware**: Huawei Atlas 800T A2 (Ascend 910B1 / 910B2, 64 GiB HBM per NPU; `>= 512 GiB` Host RAM recommended for DeepSeek-V4.1-Flash Engram & L2 RAM KV, NVMe SSD for L3 KV persistence).
- **Software**: Huawei CANN `9.3.0` (`ccec`, `ld.lld`, `libascendcl.so`, `libhccl.so`, `libopapi.so`), Rust `1.85+`, CMake `>= 3.14`, C++17 (`g++` + OpenMP).
- **Sibling Repositories**:
  - **[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)** at `../ominix-aiv-kernels` (or `-DOMINIX_AIV_KERNELS_DIR=...`).
  - **LMKDN** crate at `../LMKDN` (for `deepseek-v41-ascend` LMKDN001 3-tier KV & directory support).

### 1. Build All Native Engines

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# 1. Clone shared Ascend C AIV kernel library alongside OminiX-Ascend
git clone https://github.com/OminiX-ai/ominix-aiv-kernels ../ominix-aiv-kernels

# 2. Build Pure-Rust LLM Workspace (DeepSeek-V4.1-Flash, GLM-5.3 753B, Mistral-5 422B)
cargo test --lib --workspace
cargo build --release --workspace

# 3. Build Native C++ Multimodal Engines (MiniMax-H3, Qwen-Image-2.1, Qwen3-ASR, Qwen3-TTS)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### 2. Run DeepSeek-V4.1-Flash (1M Context + 3-Tier HBM/RAM/SSD KV + Plan B Active RAM)

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export DSV41_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214
export DSV41_MODE=throughput          # DP2/TP4/EP8 (1-node) or cluster-throughput (2-node DP2/TP8/EP16)
export DSV41_NNODES=1
export DSV41_HOST=0.0.0.0
export DSV41_PORT=8000
export DSV41_MAX_MODEL_LEN=1048576    # True lossless 1M context via 3-pool SWA-ring KV
export DSV41_MAX_SEQS_PER_DP=32
export DSV41_PRE_CAPTURE=1
export DSV41_SPEC_K=5
export DSV41_ZEROSYNC_MAX_T_EP=4096

# LMKDN 3-Tier Local KV Cache (L1 HBM <-> L2 Host RAM <-> L3 NVMe SSD)
export DSV41_L2_RAM_GB=1024
export DSV41_L3_SSD_DIR=/data/kv_cache_l3
export DSV41_L3_SSD_GB=2048
export DSV41_L3_WRITE_POLICY=write_through
export DSV41_AUTO_TIER_SPILL=1

# Plan B: Active Sparse-Gather Host RAM Long KV (+12.57M extra active cluster tokens)
export DSV41_ACTIVE_RAM_KV_GB=32

export HCCL_DETERMINISTIC=true
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_WHITELIST_DISABLE=1

./target/release/dsv41-ascend-serve
```

Hardware diagnostic probes bundled in `dsv41-ascend-smoke`:

```bash
# Verify 1M QLI V3 / QSLI / SMLA / AclGraph recall up to 1,048,576 tokens
./target/release/dsv41-ascend-smoke --long-qli-probe

# Verify Plan B Active RAM Sparse-Gather vs Native HBM SMLA (32/32 cases max_diff=0.000000)
./target/release/dsv41-ascend-smoke --ram-smla-probe
```

### 3. Run GLM-5.3 753B & Mistral-5 422B

```bash
# GLM-5.3 753B (8x 910B1, perf or throughput, lossless MTP K=3)
HCCL_DETERMINISTIC=true ./target/release/glm53-ascend-serve \
  --model /data/models/GLM-5.3-W4A8 --mode perf --port 8000 --spec-k 3

# Mistral-5 / NemoChonk-Flash-422B (8x 910B1/910B2, MXFP4 MoE + MTP)
./target/release/mistral5-ascend-serve \
  --model-dir /data/models/NemoChonk-Flash-422B-A24B-Preview \
  --host 0.0.0.0 --port 8055 --devices 0,1,2,3,4,5,6,7 --mtp --max-batch 32
```

### 4. Run Native C++ Multimodal Engines (MiniMax-H3, Qwen-Image-2.1, Qwen3-ASR, Qwen3-TTS)

```bash
# Qwen3-ASR-1.7B (single or batched --batch_size 14, CANN 9.3 W8A8 NZ)
OMP_NUM_THREADS=16 ./build/bin/qwen_asr \
  --model_dir /data/models/qwen3_asr_gguf \
  --audio_dir ./wavs --batch_size 14 --cann93 --threads 16

# Qwen3-TTS-12Hz-1.7B low-latency streaming (CANN0 vocoder, ~133 ms warm TTFA)
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m /data/models/qwen3_tts_gguf --mode xvec --n_gpu_layers 1 --n_threads 16 \
  -r qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  -t "Hello, welcome to OminiX-Ascend native voice synthesis." \
  --target_lang English --stream --first_chunk 4 --chunk_frames 16 --overlap_frames 16 \
  -o out_stream.wav
```

---

## Documentation

- **[DeepSeek-V4.1-Flash Architecture](docs/deepseek_v41_architecture.md)** & **[Crate Guide](deepseek-v41-ascend/README.md)**
- **[GLM-5.3 753B Architecture & Benchmarks](docs/glm53_architecture.md)** & **[Crate Guide](glm53-ascend/README.md)**
- **[Mistral-5 Flash `cann-bench-ops` Operator Suite](mistral5-ascend/cann-bench-ops/README.md)**
- **[Qwen3-ASR & Qwen3-TTS CANN 9.3 Optimization Report](docs/qwen_asr_tts_cann93_opt.md)**
- **[127-Task 3-Stage Coding Agent Benchmark Report & CSVs](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)**
- **[GAAC Unified Agent Benchmark Proposal](docs/gaac_agent_benchmark_proposal.md)**
- **Architecture Decision Records (ADRs):** [ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) · [ADR-0002](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) · [ADR-0003](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) · [ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) · [ADR-0005](docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)
- **[Benchmarks Overview](docs/benchmarks.md)** · **[CANN Optimizations](LLM_CANN_OPTIMIZATIONS.md)** · **[Shared AIV Kernels (`ominix-aiv-kernels`)](https://github.com/OminiX-ai/ominix-aiv-kernels)**
