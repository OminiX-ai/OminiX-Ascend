# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture, [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the initial Ascend C + NEON/NUMA fusions, [ADR-0002](../docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) for **100% byte-identical determinism** (`HCCL_DETERMINISTIC=true`, `K=5 == K=0`, `APC cold == warm`), [ADR-0003](../docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) for Tier 1 async CPU–NPU pipelining & TBO roofline analysis, and [ADR-0004](../docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) for **MC2 HDK `25.3.rc1.2` hardware verification**, **ZeroSync suffix prefill (`t_ep <= 2048`) + 1-step verify coalescing**, **16 active bit-exact Ascend C AIV kernels + 80× `aux_stream` `mhc_pre` overlap**, **hardware-swept `adaptive_spec_k` (`K=5/4/3`)**, and **sub-30s engine init (`39s` full server cold boot)**.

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

### Live `octos` (2.1.0) Coding Agent Suite (OASP WebSocket)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Tasks / min | Output Tok/s | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Rust v6 (Byte-Exact) `C=8`** | `throughput` | **8/8 (100%)** | **75.80 s** (`31.7K` tok) | **47.31 s** | **6.33** | **418.1** | **1.70× tok/s** |
| OminiX Rust v5 (Byte-Exact) `C=8` | `throughput` | 8/8 (100%) | 70.55 s (`28.4K` tok) | 52.64 s | 6.80 | 402.9 | 1.77× wall |
| OminiX Rust v4 (Byte-Exact) `C=8` | `throughput` | 8/8 (100%) | 76.95 s | 53.46 s | 6.24 | 381.6 | 1.63× |
| OminiX Rust v3 `C=8` (non-det) | `throughput` | 8/8 (100%) | 68.97 s | 46.97 s | 6.96 | 400.6 | 1.81× |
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
