# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture and [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the custom Ascend C kernel-fusion & Kunpeng NEON/NUMA optimization design and microbenchmarks.

---

## Benchmarks vs `vLLM-Ascend` (8× Ascend 910B1, Atlas 800T A2)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP enabled on both engines).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **96.98** | **2.25×** | 46.60 | **101.25** | 444.1 ms | **121.0 ms** |
| **C=4** | 170.61 | **320.64** | **1.88×** | 50.29 | **94.35** | 522.0 ms | **239.7 ms** |
| **C=8** | 318.35 | **523.52** | **1.64×** | 52.73 | **77.13** | 644.4 ms | **276.6 ms** |
| **C=16** | 587.31 | **872.74** | **1.49×** | 48.40 | **65.52** | 516.2 ms | **352.5 ms** |
| **C=32** | 1,083.28 | **1,344.39** | **1.24×** | 43.36 | **51.15** | 567.0 ms | **451.8 ms** |
| **C=64** | 744.04 | **2,090.63** | **2.81×** | 27.77 | **40.98** | 1,257.8 ms | **764.5 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **108.43** | **2.58×** | 45.08 | **113.93** | 414.8 ms | **122.9 ms** |
| **C=4** | 164.46 | **361.44** | **2.20×** | 49.68 | **103.01** | 809.2 ms | **269.6 ms** |
| **C=8** | 220.25 | **473.22** | **2.15×** | 49.97 | **71.21** | 3,656.9 ms | **175.8 ms** |
| **C=16** | 631.09 | **810.51** | **1.28×** | 50.49 | **61.80** | 863.7 ms | **393.8 ms** |
| **C=32** | 499.11 | **1,322.92** | **2.65×** | 36.74 | **49.13** | 3,279.3 ms | **626.7 ms** |

### Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`)

| Mode & Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **110.82** | **2.45×** | 439.1 ms | **59.1 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **571.93** | **2.72×** | 2,019.3 ms | **170.0 ms** |
| **`perf` Cold `C=1`** | 48.09 | **108.07** | **2.25×** | 409.1 ms | **61.6 ms** |
| **`perf` Cold `C=8`** | 171.13 | **560.27** | **3.27×** | 6,202.0 ms | **171.7 ms** |

### Live `octos` (2.1.0) Coding Agent Suite (OASP WebSocket)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Tasks / min | Output Tok/s | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Rust v3 `C=8`** | `throughput` | **8/8 (100%)** | **68.97 s** | **46.97 s** | **6.96** | **400.6** | **1.81×** |
| OminiX Rust v2 `C=8` | `throughput` | 8/8 (100%) | 82.40 s | 54.36 s | 5.83 | 356.9 | 1.52× |
| vLLM-Ascend `C=8` | `throughput` | 8/8 (100%) | 125.08 s | 65.52 s | 3.84 | 246.5 | baseline |
| **OminiX Rust v2 `C=4`** | `throughput` | **8/8 (100%)** | **95.45 s** | **39.83 s** | **5.03** | **305.3** | **2.07×** (`1.51×` vs vLLM `perf`) |
| vLLM-Ascend `C=4` | `throughput` | 8/8 (100%) | 197.26 s | 58.34 s | 2.43 | 168.9 | baseline |
| vLLM-Ascend `C=4` | `perf` | 8/8 (100%) | 144.59 s | 62.59 s | 3.32 | 219.2 | baseline |

---

## Build & Run

```bash
export ASCEND_HOME_PATH=/data/cann/cann-9.3.0.P257
export ASCEND_OPP_PATH=${ASCEND_HOME_PATH}/opp
export ASCEND_AICPU_PATH=${ASCEND_HOME_PATH}

cargo build --release --bin dsv41-ascend-serve --bin dsv41-bench --bin dsv41-parity-check
```

### Start / Switch Modes

```bash
# Start in throughput (DP2/TP4/EP8) or perf (DP1/TP8/EP8) mode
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
```
