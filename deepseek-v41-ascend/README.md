# `deepseek-v41-ascend` — Pure-Rust DeepSeek-V4.1-Flash Engine for 8× Ascend 910B1

100% pure-Rust + standalone Ascend C (`dav-c220-vec`) inference runtime for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + CPU-offloaded Engram) calling Huawei **CANN 9.3.0** C APIs directly (`libascendcl.so`, `libnnopbase.so`, `libopapi.so`, `libhccl.so`) — **zero Python, zero PyTorch, zero Triton, zero Docker**.

See [docs/deepseek_v41_architecture.md](../docs/deepseek_v41_architecture.md) for the complete implementation architecture, [ADR-0001](../docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) for the initial Ascend C + NEON/NUMA fusions, [ADR-0002](../docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) for **100% byte-identical determinism** (`HCCL_DETERMINISTIC=true`, `K=5 == K=0`, `APC cold == warm`), [ADR-0003](../docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) for Tier 1 async CPU–NPU pipelining & TBO roofline analysis, [ADR-0004](../docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) for **MC2 HDK `25.3.rc1.2` hardware verification**, **ZeroSync suffix prefill (`t_ep <= 2048`) + 1-step verify coalescing**, **16 active bit-exact Ascend C AIV kernels + 80× `aux_stream` `mhc_pre` overlap**, **hardware-swept `adaptive_spec_k` (`K=5/4/3`)**, and **sub-30s engine init**, and [ADR-0005](../docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md) for **long-context `>65k` QSLI workspace zeroing**, **lossless LIFO KV-OOM preemption**, and **127-trial full 3-stage agent validation (`18.69M` tokens, `0` errors)**.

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

### Live `octos` (2.1.0) Coding Agent Suite: `ominix-api` OASP WS vs. OpenAI Chat Completions

All runs route through `ominix-api :8088` on the 8-task `taskflow` coding suite ([scripts/bench_octos.py](scripts/bench_octos.py), `effort=low`, stdlib `unittest` verification). Raw JSONs: [docs/benchmarks/octos_ab/](../docs/benchmarks/octos_ab/).

| Engine & Mode | `ominix-api` Transport | Conc. | Pass | Suite Wall | Median Task | Tasks / min | Output Tok/s | Client→GW Wire | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OminiX Rust v6 (Byte-Exact, `throughput`)** | **OASP WS `/v1/oasp/ws`** | `C=8` | **8/8** | **71.04 s** (`31.4K` tok) | **51.84 s** | **6.76** | **442.4** | **264 KB (`-89.3%`)** | **`3.38×` vs vLLM OpenAI / `1.76×` vs vLLM OASP / `1.63×` vs default OpenAI** |
| OminiX Rust v6 (Byte-Exact, `throughput`) | OpenAI HTTP `/v1/chat/completions` (matched `low`) | `C=8` | 8/8 | 62.84 s (`28.1K` tok) | 43.89 s | 7.64 | 446.9 | 1,960 KB | Parity (`~445 t/s`, `97.3%` APC) on loopback; `7.4×` more wire bytes |
| OminiX Rust v6 (Byte-Exact, `throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI) | `C=8` | 8/8 | 115.74 s (`47.5K` tok) | 60.59 s | 4.15 | 410.4 | 2,738 KB | `octos` strips `reasoning_effort` on custom URLs → server `high` default |
| vLLM-Ascend (`throughput`) | OASP WS `/v1/oasp/ws` | `C=8` | 8/8 | 125.08 s (`30.8K` tok) | 65.52 s | 3.84 | 246.5 | incremental | **`1.92×` faster wall vs vLLM OpenAI** |
| vLLM-Ascend (`throughput`) | OpenAI HTTP `/v1/chat/completions` | `C=8` | 8/8 | 240.17 s (`36.2K` tok) | 104.38 s | 2.00 | 150.9 | full history | baseline (`C=8`) |
| **OminiX Rust v6 (Byte-Exact, `throughput`)** | **OASP WS `/v1/oasp/ws`** | `C=4` | **8/8** | **137.00 s** (`42.1K` tok; `95.45 s` on `29.1K`) | **38.84 s** | **3.50** (`5.03`) | **307.0** | **269 KB (`-89.2%`)** | `2.10×`–`3.01×` vs vLLM `perf` OpenAI |
| OminiX Rust v6 (Byte-Exact, `throughput`) | OpenAI HTTP `/v1/chat/completions` (matched `low`) | `C=4` | 8/8 | 87.29 s (`31.4K` tok) | 34.64 s | 5.50 | 359.4 | 2,068 KB | `3.29×` vs vLLM `perf` OpenAI |
| OminiX Rust v6 (Byte-Exact, `throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI) | `C=4` | 8/8 | 133.73 s (`50.8K` tok) | 53.13 s | 3.59 | 379.7 | 3,208 KB | `2.15×` vs vLLM `perf` OpenAI |
| vLLM-Ascend (`perf`) | OASP WS `/v1/oasp/ws` | `C=4` | 8/8 | 144.59 s (`31.7K` tok) | 62.59 s | 3.32 | 219.2 | incremental | **`1.99×` faster wall vs vLLM OpenAI** |
| vLLM-Ascend (`perf`) | OpenAI HTTP `/v1/chat/completions` | `C=4` | 8/8 | 287.46 s (`33.8K` tok) | 74.90 s | 1.67 | 117.6 | full history | baseline (`C=4`) |

### Full 3-Stage Agent Benchmark Suite (`octos 2.1.0` + `octoscode 0.4.0-rc.1`, OASP, `EFFORT=low`)

| Stage | Suite | Trials | Wall Runtime | Score | Backend Errors |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **1/3** | **Terminal-Bench 2.1** (`N=4`) | 87 / 87 | `4h 30m 51s` | **`50/87` (`57.47%`)**, mean `0.575` | **0** |
| **2/3** | **AlgoTune `algo20`** (`N=1`) | 20 / 20 | `6h 26m 24s` | **Mean `2.658x`** (clipped HMean **`1.229x`**, GMean **`1.552x`**, max **`21.57x`**) | **0** |
| **3/3** | **Frontier-CS `fcs20`** (`N=2`) | 20 / 20 | `4h 17m 42s` | **Mean `0.2333` (`23.33/100`)**, `11/20` non-zero (max `0.603`) | **0** |

Cumulative telemetry (`15h 15m`): `3,693` LLM calls, `92.65M` prompt tokens (`88.9%` APC-cached; `18.69M` computed tokens), `98.97%` chunk hit rate, `3.423 tok/step` DSpark accept, `14` lossless KV preemptions, `0` errors. Full per-task breakdown & raw CSVs: [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](../docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md).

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
