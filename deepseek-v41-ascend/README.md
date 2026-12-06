# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture, [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the initial Ascend C + NEON/NUMA fusions, [ADR-0002](../docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) for **100% byte-identical determinism** (`HCCL_DETERMINISTIC=true`, `K=5 == K=0`, `APC cold == warm`) and **13 standalone bit-exact Ascend C (`dav-c220-vec`) AIV kernels**, and [ADR-0003](../docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) for **Tier 1 async CPU–NPU pipelining & TBO analysis**, **`3.8–4.1×` faster 8-NPU startup**, **selective `bc <= 12` NZ `wo_a`**, and **concurrent `aux_stream` QuaRot/Compressor overlap**.

---

## Benchmarks vs `vLLM-Ascend` (8× Ascend 910B1, Atlas 800T A2)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP enabled on both engines; OminiX v5 runs with `HCCL_DETERMINISTIC=true` and bit-exact `clipped_swiglu(10.0)`). 8-NPU weight loading completes in **`41.6–45.1 s/card`** (`79.5 s` full server boot incl. 40 pre-captured `AclGraph`s, down from `~203 s`).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v5 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **108.48** | **2.52×** | 46.60 | **112.10** | 444.1 ms | **85.1 ms** |
| **C=4** | 170.61 | **324.59** | **1.90×** | 50.29 | **96.72** | 522.0 ms | **204.6 ms** |
| **C=8** | 318.35 | **561.32** | **1.76×** | 52.73 | **82.40** | 644.4 ms | **252.3 ms** |
| **C=16** | 587.31 | **923.16** | **1.57×** | 48.40 | **69.60** | 516.2 ms | **307.5 ms** |
| **C=32** | 1,083.28 | **1,481.05** | **1.37×** | 43.36 | **55.20** | 567.0 ms | **399.0 ms** |
| **C=64** | 744.04 | **2,305.34** | **3.10×** | 27.77 | **44.32** | 1,257.8 ms | **714.1 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC, Byte-Identical)

| Concurrency | vLLM Agg (tok/s) | **OminiX Rust v5 Agg (tok/s)** | **Speedup** | vLLM User p50 (tok/s) | **OminiX User p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **108.95** | **2.59×** | 45.08 | **114.16** | 414.8 ms | **115.8 ms** |
| **C=4** | 164.46 | **328.18** | **2.00×** | 49.68 | **102.49** | 809.2 ms | **253.5 ms** |
| **C=8** | 220.25 | **563.99** | **2.56×** | 49.97 | **82.20** | 3,656.9 ms | **297.7 ms** |
| **C=16** | 631.09 | **848.32** | **1.34×** | 50.49 | **66.80** | 863.7 ms | **362.8 ms** |
| **C=32** | 499.11 | **1,356.59** | **2.72×** | 36.74 | **51.04** | 3,279.3 ms | **617.9 ms** |

### Cold Prefix (`APC = 0%`, `max_tokens=256`, `effort=20`, Byte-Identical)

| Mode & Concurrency | vLLM Agg (tok/s) | **OminiX Rust v5 Agg (tok/s)** | **Speedup** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **102.07** | **2.25×** | 439.1 ms | **56.7 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **598.96** | **2.85×** | 2,019.3 ms | **148.6 ms** |
| **`perf` Cold `C=1`** | 48.09 | **114.08** | **2.37×** | 409.1 ms | **61.5 ms** |
| **`perf` Cold `C=8`** | 171.13 | **577.27** | **3.37×** | 6,202.0 ms | **175.7 ms** |

### Live `octos` (2.1.0) Coding Agent Suite (OASP WebSocket)

| Run | Mode | Pass Rate | Suite Wall | Median Task | Tasks / min | Output Tok/s | Speedup vs vLLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OminiX Rust v5 (Byte-Exact) `C=8`** | `throughput` | **8/8 (100%)** | **70.55 s** | **52.64 s** | **6.80** | **402.9** | **1.77×** |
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
