# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture.

---

## Benchmarks vs `vLLM-Ascend` (8× Ascend 910B1, Atlas 800T A2)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP enabled on both engines).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **85.88** | **1.99×** | 46.60 | **89.48** | 444.1 ms | **130.9 ms** |
| **C=4** | 170.61 | **283.69** | **1.66×** | 50.29 | **83.73** | 522.0 ms | **266.6 ms** |
| **C=8** | 318.35 | **466.47** | **1.47×** | 52.73 | **70.44** | 644.4 ms | **304.9 ms** |
| **C=16** | 587.31 | **728.46** | **1.24×** | 48.40 | **57.55** | 516.2 ms | **378.5 ms** |
| **C=32** | 1,083.28 | **1,298.40** | **1.20×** | 43.36 | **47.42** | 567.0 ms | **471.4 ms** |
| **C=64** | 744.04 | **2,064.31** | **2.77×** | 27.77 | **38.81** | 1,257.8 ms | **807.9 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **100.73** | **2.40×** | 45.08 | **105.94** | 414.8 ms | **134.3 ms** |
| **C=4** | 164.46 | **284.30** | **1.73×** | 49.68 | **89.92** | 809.2 ms | **290.2 ms** |
| **C=8** | 220.25 | **450.84** | **2.05×** | 49.97 | **65.62** | 3,656.9 ms | **356.1 ms** |
| **C=16** | 631.09 | **752.23** | **1.19×** | 50.49 | **56.29** | 863.7 ms | **408.6 ms** |
| **C=32** | 499.11 | **1,201.65** | **2.41×** | 36.74 | **44.14** | 3,279.3 ms | **673.3 ms** |

### Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`)

| Mode & Concurrency | vLLM Agg (tok/s) | **OminiX Rust Agg (tok/s)** | **Speedup** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **94.37** | **2.08×** | 439.1 ms | **79.8 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **495.53** | **2.35×** | 2,019.3 ms | **195.1 ms** |
| **`perf` Cold `C=1`** | 48.09 | **99.55** | **2.07×** | 409.1 ms | **84.0 ms** |
| **`perf` Cold `C=8`** | 171.13 | **498.44** | **2.91×** | 6,202.0 ms | **244.1 ms** |

### Live `octos` (2.1.0) Coding Agent Suite (OASP WebSocket)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Tasks / min | Output Tok/s | Avg Spec Accept | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Rust `C=8`** | `throughput` | **8/8 (100%)** | **82.40 s** | **54.36 s** | **5.83** | **356.9** | **4.60 tok/step** | **1.52×** |
| vLLM-Ascend `C=8` | `throughput` | 8/8 (100%) | 125.08 s | 65.52 s | 3.84 | 246.5 | — | baseline |
| **OminiX Rust `C=4`** | `throughput` | **8/8 (100%)** | **95.45 s** | **39.83 s** | **5.03** | **305.3** | **4.60 tok/step** | **2.07×** (`1.51×` vs vLLM `perf`) |
| vLLM-Ascend `C=4` | `throughput` | 8/8 (100%) | 197.26 s | 58.34 s | 2.43 | 168.9 | — | baseline |
| vLLM-Ascend `C=4` | `perf` | 8/8 (100%) | 144.59 s | 62.59 s | 3.32 | 219.2 | — | baseline |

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
