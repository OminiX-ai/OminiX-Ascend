# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture, [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the initial Ascend C + NEON/NUMA fusions, and [ADR-0002](../docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) for **100% byte-identical determinism** (`HCCL_DETERMINISTIC=true`, `K=5 == K=0`, `APC cold == warm`) and **13 standalone bit-exact Ascend C (`dav-c220-vec`) AIV kernels**.

---

## Benchmarks vs `vLLM-Ascend` (8× Ascend 910B1, Atlas 800T A2)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP enabled on both engines; OminiX v4 runs with `HCCL_DETERMINISTIC=true` and bit-exact `clipped_swiglu(10.0)`).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v4 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **99.07** | **2.30×** | 46.60 | **103.62** | 444.1 ms | **122.9 ms** |
| **C=4** | 170.61 | **323.50** | **1.90×** | 50.29 | **92.19** | 522.0 ms | **249.8 ms** |
| **C=8** | 318.35 | **549.35** | **1.73×** | 52.73 | **79.64** | 644.4 ms | **287.8 ms** |
| **C=16** | 587.31 | **879.84** | **1.50×** | 48.40 | **66.95** | 516.2 ms | **346.1 ms** |
| **C=32** | 1,083.28 | **1,348.02** | **1.24×** | 43.36 | **53.18** | 567.0 ms | **456.9 ms** |
| **C=64** | 744.04 | **2,255.65** | **3.03×** | 27.77 | **41.89** | 1,257.8 ms | **769.9 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v4 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **104.76** | **2.49×** | 45.08 | **109.61** | 414.8 ms | **117.0 ms** |
| **C=4** | 164.46 | **319.77** | **1.94×** | 49.68 | **96.18** | 809.2 ms | **266.6 ms** |
| **C=8** | 220.25 | **487.83** | **2.21×** | 49.97 | **78.63** | 3,656.9 ms | **310.7 ms** |
| **C=16** | 631.09 | **807.37** | **1.28×** | 50.49 | **61.30** | 863.7 ms | **384.4 ms** |
| **C=32** | 499.11 | **1,217.96** | **2.44×** | 36.74 | **46.77** | 3,279.3 ms | **647.9 ms** |

### Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`, Byte-Identical)

| Mode & Concurrency | vLLM Agg (tok/s) | **OminiX Rust v4 Agg (tok/s)** | **Speedup** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **108.50** | **2.40×** | 439.1 ms | **58.5 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **597.29** | **2.84×** | 2,019.3 ms | **174.9 ms** |
| **`perf` Cold `C=1`** | 48.09 | **111.50** | **2.32×** | 409.1 ms | **65.5 ms** |
| **`perf` Cold `C=8`** | 171.13 | **551.04** | **3.22×** | 6,202.0 ms | **175.6 ms** |

### Live `octos` (2.1.0) Coding Agent Suite (OASP WebSocket)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Tasks / min | Output Tok/s | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Rust v4 (Byte-Exact) `C=8`** | `throughput` | **8/8 (100%)** | **76.95 s** | **53.46 s** | **6.24** | **381.6** | **1.63×** |
| OminiX Rust v3 `C=8` (non-det) | `throughput` | 8/8 (100%) | 68.97 s | 46.97 s | 6.96 | 400.6 | 1.81× |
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
