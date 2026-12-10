# DeepSeek-V4.1-Flash on 8× Ascend 910B1 — Full 3-Stage Coding Agent Benchmark Reference

Complete, reproducible reference results for **OminiX DS4F Ascend v6** (Pure-Rust CANN 9.3, zero Python, 100% byte-identical `HCCL_DETERMINISTIC=true`, `throughput` DP2/TP4/EP8 + DSpark MTP `K=5/4/3`) serving **DeepSeek-V4.1-Flash-1017-w4a8** behind **OminiX-API** (OASP/1.0-draft) on an 8× Huawei Ascend 910B1 Atlas 800T A2 server.

## Test Configuration & Provenance

| Component | Exact Version / Setting |
| :--- | :--- |
| **Hardware** | 8× Huawei Ascend 910B1 (`64 GiB` HBM/card, Atlas 800T A2), 192-core Kunpeng-920, 1.5 TiB RAM |
| **CANN Runtime** | Huawei CANN `9.3.0.P257` (zero Python, zero PyTorch, zero Docker on NPU host) |
| **Model** | `DeepSeek-V4.1-Flash-1017-w4a8` (`492.49 GiB`: `303.65 GiB` NPU W4A8/W8A8/BF16 + `188.84 GiB` CPU Engram) |
| **Inference Engine** | `dsv41-ascend-serve` (`OminiX-Ascend@132ad30` / `OminiX-ds4f-ascend@ee32364`), `throughput` DP2/TP4/EP8, DSpark MTP `K=5`, `max_model_len=79744` |
| **Gateway & Protocol** | `ominix-api` (`OminiX-API@main`), OASP/1.0-draft streaming over HTTP/WS |
| **Agent Harness** | `octos 2.1.0` (`505513520`, sha256 `13e360429bd3...`) + `octoscode 0.4.0-rc.1` (`a506060a5`), Harbor 0.24, `EFFORT=low` |
| **Run Stamp / Window** | `20261207-0256` (`2026-12-07 02:56 UTC` → `18:11 UTC`, **`15h 15m 12s`** total continuous runtime) |

## Executive Summary (All 3 Stages)

| Stage | Suite | Trials | Concurrency | Wall Runtime | Headline Score | LLM Calls | Input Tokens | Cached % | Output Tokens | Median Task | Timeouts | Backend Errors |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1/3** | **Terminal-Bench 2.1** | 87 / 87 | `N=4` | `4h 30m 51s` | **`50/87` (`57.47%`)**, mean `0.575` | 2,126 | 46,895,410 | 82.8% | 2,655,684 | 357.8 s | 15 | **0** |
| **2/3** | **AlgoTune `algo20`** | 20 / 20 | `N=1` | `6h 26m 24s` | **Mean `2.658x`** (`11/20` valid `>=1x`, `5/20` `>1x`; clipped HMean **`1.229x`**, GMean **`1.551x`**, max **`21.57x`**) | 974 | 31,940,126 | 97.8% | 1,079,929 | 524.9 s | 1 | **0** |
| **3/3** | **Frontier-CS `fcs20`** | 20 / 20 | `N=2` | `4h 17m 42s` | **Mean `0.2333` (`23.33/100`)**, `11/20` non-zero (max `0.603`) | 593 | 13,810,314 | 89.0% | 2,326,074 | 1742.0 s | 10 | **0** |
| **Total** | **3-Stage Full Suite** | **127 / 127** | — | **`15h 15m 12s`** | **All 127 trials scored cleanly** | **3,693** | **92,645,850** | **88.9%** | **6,061,687** | — | 26 | **0** |

### Server-Side NPU Engine Telemetry (`dsv41-ascend-serve` `/metrics`)

- **Stability:** **0 `ERROR` / 0 `FATAL`** events across 15h 15m continuous serving.
- **Engine steps:** `1,202,296` total forward steps (`11,597,788` non-cached prefill tokens + `7,090,899` generated tokens = **`18,688,687`** computed tokens).
- **DSpark speculative decoding:** `2,067,035` verify steps, `7,075,934` accepted tokens (**`3.423 tok/step`** average acceptance).
- **Automatic Prefix Cache (APC):** `83,496,448 / 84,368,640` chunks hit (**`98.97%`** hit rate).
- **KV-cache pressure management:** `14` lossless LIFO preemptions (including `65,660`-token contexts) cleanly resumed without drops or livelocks.

## Raw Per-Trial Reference CSVs

- **Terminal-Bench 2.1 Full A/B (87 trials each, `20261209-1602`):** [tb21_native_oasp_low_20261209.csv](tb21_native_oasp_low_20261209.csv) · [tb21_openai_matched_low_20261209.csv](tb21_openai_matched_low_20261209.csv)
- **3-Stage Suite (`20261207-0256`):** [tb21_low_20261207.csv](tb21_low_20261207.csv) · [algo20_low_20261207.csv](algo20_low_20261207.csv) · [fcs20_low_20261207.csv](fcs20_low_20261207.csv)

## Stage 2/3 Detailed Per-Task Breakdown: AlgoTune `algo20`

| Task | Reward (Speedup) | Clipped (`>=1x`) | LLM Calls | Input Tokens | Cached % | Output Tokens | Time (s) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `battery-scheduling` | **21.5714x** | 21.5714x | 6 | 88,711 | 91.5% | 5,678 | 73.8 | faster |
| `graph-isomorphism` | **17.8385x** | 17.8385x | 56 | 1,302,403 | 97.3% | 66,066 | 1397.8 | faster |
| `l0-pruning` | **2.7980x** | 2.7980x | 6 | 63,152 | 95.7% | 3,019 | 39.2 | faster |
| `cholesky-factorization` | **2.7302x** | 2.7302x | 8 | 96,319 | 94.1% | 4,254 | 77.9 | faster |
| `optimal-advertising` | **2.2217x** | 2.2217x | 11 | 150,623 | 94.5% | 7,632 | 104.4 | faster |
| `btsp` | **1.0000x** | 1.0000x | 13 | 161,000 | 95.6% | 7,548 | 360.5 | baseline |
| `communicability` | **1.0000x** | 1.0000x | 81 | 2,327,294 | 98.0% | 46,416 | 760.0 | baseline |
| `cumulative-simpson-multid` | **1.0000x** | 1.0000x | 27 | 559,214 | 95.7% | 34,085 | 260.0 | baseline |
| `fft-convolution` | **1.0000x** | 1.0000x | 4 | 43,999 | 92.5% | 8,339 | 72.9 | baseline |
| `matrix-sqrt` | **1.0000x** | 1.0000x | 2 | 22,363 | 87.0% | 5,891 | 61.3 | baseline |
| `spectral-clustering` | **1.0000x** | 1.0000x | 66 | 2,045,274 | 97.7% | 34,736 | 2833.9 | baseline |
| `affine-transform-2d` | **0.0000x** | 1.0000x | 96 | 3,362,158 | 98.1% | 104,267 | 1470.3 | invalid/0 |
| `count-riemann-zeta-zeros` | **0.0000x** | 1.0000x | 139 | 6,159,118 | 97.8% | 224,520 | 3600.7 | AgentTimeoutError |
| `elementwise-integration` | **0.0000x** | 1.0000x | 80 | 2,249,093 | 97.7% | 113,268 | 1028.1 | invalid/0 |
| `matrix-exponential` | **0.0000x** | 1.0000x | 58 | 1,483,341 | 97.3% | 55,910 | 689.3 | invalid/0 |
| `ode-nbodyproblem` | **0.0000x** | 1.0000x | 9 | 128,956 | 91.5% | 11,039 | 329.9 | invalid/0 |
| `polynomial-real` | **0.0000x** | 1.0000x | 131 | 5,608,805 | 98.5% | 142,216 | 1924.4 | invalid/0 |
| `rocket-landing-optimization` | **0.0000x** | 1.0000x | 19 | 344,893 | 94.0% | 25,513 | 268.8 | invalid/0 |
| `sparse-eigenvectors-complex` | **0.0000x** | 1.0000x | 37 | 814,658 | 96.4% | 70,149 | 1053.8 | invalid/0 |
| `unit-simplex-projection` | **0.0000x** | 1.0000x | 125 | 4,928,752 | 98.4% | 109,383 | 2648.8 | invalid/0 |

## Stage 3/3 Detailed Per-Task Breakdown: Frontier-CS `fcs20`

| Problem | Score (0–1) | LLM Calls | Input Tokens | Cached % | Output Tokens | Time (s) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frontier-cs-249` | **0.6028** | 20 | 774,706 | 86.3% | 172,511 | 1684.0 | scored |
| `frontier-cs-187` | **0.6001** | 39 | 706,874 | 94.6% | 18,959 | 625.2 | scored |
| `frontier-cs-175` | **0.5848** | 36 | 612,550 | 93.5% | 69,725 | 680.9 | scored |
| `frontier-cs-158` | **0.5739** | 44 | 1,255,276 | 90.9% | 106,071 | 1505.0 | scored |
| `frontier-cs-6` | **0.4633** | 38 | 818,674 | 96.7% | 86,699 | 875.0 | scored |
| `frontier-cs-5` | **0.4562** | 42 | 935,316 | 88.7% | 56,387 | 722.1 | scored |
| `frontier-cs-50` | **0.4018** | 22 | 330,333 | 89.3% | 69,718 | 985.1 | scored |
| `frontier-cs-243` | **0.3364** | 80 | 1,947,066 | 93.1% | 126,087 | 1800.1 | AgentTimeoutError |
| `frontier-cs-183` | **0.3144** | 39 | 691,035 | 89.5% | 40,316 | 1180.3 | scored |
| `frontier-cs-85` | **0.3000** | 16 | 289,448 | 89.9% | 159,516 | 1800.2 | AgentTimeoutError |
| `frontier-cs-151` | **0.0321** | 65 | 1,840,616 | 82.7% | 59,725 | 1669.6 | scored |
| `frontier-cs-11` | **0.0000** | 28 | 534,602 | 95.6% | 163,231 | 1800.5 | AgentTimeoutError |
| `frontier-cs-113` | **0.0000** | 28 | 535,926 | 93.1% | 136,481 | 1354.3 | 0.0 |
| `frontier-cs-120` | **0.0000** | 1 | 8,806 | 98.8% | 87 | 1800.2 | AgentTimeoutError |
| `frontier-cs-14` | **0.0000** | 4 | 72,457 | 95.7% | 162,651 | 1800.2 | AgentTimeoutError |
| `frontier-cs-145` | **0.0000** | 48 | 1,437,503 | 74.0% | 127,432 | 1800.2 | AgentTimeoutError |
| `frontier-cs-25` | **0.0000** | 19 | 591,236 | 93.0% | 191,533 | 1800.2 | AgentTimeoutError |
| `frontier-cs-27` | **0.0000** | 3 | 70,823 | 96.5% | 192,215 | 1800.1 | AgentTimeoutError |
| `frontier-cs-54` | **0.0000** | 14 | 222,985 | 95.2% | 199,832 | 1800.2 | AgentTimeoutError |
| `frontier-cs-68` | **0.0000** | 7 | 134,082 | 91.3% | 186,898 | 1800.1 | AgentTimeoutError |

## Stage 1/3 Summary Breakdown: Terminal-Bench 2.1 (87 Tasks)

- **Passed (`50/87`, `57.47%`):** `bn-fit-modify`, `break-filter-js-from-html`, `build-cython-ext`, `build-pmars`, `build-pov-ray`, `circuit-fibsqrt`, `code-from-image`, `compile-compcert`, `constraints-scheduling`, `count-dataset-tokens`, `crack-7z-hash`, `custom-memory-heap-crash`, `db-wal-recovery`, `distribution-search`, `dna-assembly`, `extract-elf`, `feal-linear-cryptanalysis`, `financial-document-processor`, `fix-code-vulnerability`, `fix-git`, `git-leak-recovery`, `git-multibranch`, `headless-terminal`, `hf-model-inference`, `kv-store-grpc`, `largest-eigenval`, `log-summary-date-ranges`, `mailman`, `merge-diff-arc-agi-task`, `modernize-scientific-stack`, `mteb-leaderboard`, `multi-source-data-merger`, `nginx-request-logging`, `openssl-selfsigned-cert`, `password-recovery`, `polyglot-c-py`, `portfolio-optimization`, `protein-assembly`, `prove-plus-comm`, `pypi-server`, `pytorch-model-recovery`, `regex-log`, `reshard-c4-data`, `rstan-to-pystan`, `sparql-university`, `sqlite-db-truncate`, `sqlite-with-gcov`, `torch-pipeline-parallelism`, `vulnerable-secret`, `winning-avg-corewars`
- **Failed (`37/87`, `15` agent timeouts):** `adaptive-rejection-sampler`, `caffe-cifar-10`, `cancel-async-tasks`, `chess-best-move` (AgentTimeoutError), `cobol-modernization`, `configure-git-webserver`, `dna-insert`, `extract-moves-from-video`, `feal-differential-cryptanalysis`, `filter-js-from-html`, `fix-ocaml-gc`, `gcode-to-text` (AgentTimeoutError), `gpt2-codegolf` (AgentTimeoutError), `install-windows-3.11` (AgentTimeoutError), `large-scale-text-editing`, `llm-inference-batching-scheduler` (AgentTimeoutError), `make-doom-for-mips` (AgentTimeoutError), `make-mips-interpreter` (AgentTimeoutError), `mcmc-sampling-stan`, `model-extraction-relu-logits`, `mteb-retrieve`, `overfull-hbox`, `path-tracing` (AgentTimeoutError), `path-tracing-reverse` (AgentTimeoutError), `polyglot-rust-c` (AgentTimeoutError), `pytorch-model-cli`, `query-optimize`, `raman-fitting` (AgentTimeoutError), `regex-chess` (AgentTimeoutError), `sam-cell-seg`, `sanitize-git-repo`, `schemelike-metacircular-eval` (AgentTimeoutError), `torch-tensor-parallelism`, `train-fasttext` (AgentTimeoutError), `tune-mjcf`, `video-processing`, `write-compressor` (AgentTimeoutError)

## Native Engine-Level OASP A/B Benchmarks: `ominix-api` OASP WebSocket vs. OpenAI Chat Completions

`dsv41-ascend-serve` implements native engine-level OASP endpoints (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`): physical HBM KV-block pinning inside `PrefixBlockManager` (capped at 75% HBM with automatic active-OOM yield), zero-decode prefill-only warmup (`1.39 ms` cached fast-path), deep-prefix + sticky-DP routing, and delta continuation preserving DeepSeek-V4.1 interleaved `reasoning_content` across tool turns. Raw JSON artifacts: [octos_ab/](octos_ab/).

### A. Long-Context Multi-Tenant KV-Eviction Pressure (`tool_wait` + Background KV Churn)

Controlled deterministic A/B ([deepseek-v41-ascend/scripts/bench_oasp_kv_pressure.py](../../deepseek-v41-ascend/scripts/bench_oasp_kv_pressure.py), [oasp_kv_pressure_30k_ab.json](octos_ab/oasp_kv_pressure_30k_ab.json)): `2` coding agents (`~30.4K` tokens each across `DP2`, `temperature=0.0`, matched `reasoning_effort="low"`) execute `4` turns separated by `tool_wait` waves of `8 × 22K`-token stateless background requests (`176K` total churn > `79.7K`/DP physical KV capacity).

| Metric (Resumed Turns 2–4 after KV Churn) | `ominix-api` OpenAI HTTP (`/v1/chat/completions`) | **`ominix-api` Native OASP WS (`/v1/oasp/ws` + HBM Pin)** | **Native OASP Gain** |
| :--- | :---: | :---: | :---: |
| **Resumed TTFT (p50 / mean)** | `5,092.5 ms` / `5,101.6 ms` | **`118.5 ms` / `118.7 ms`** | **`42.98×` faster TTFT** |
| **Resumed Turn Latency (mean)** | `5,792.2 ms` | **`672.0 ms`** | **`8.62×` faster turn** |
| **KV Cache Retention** | `0.00%` (evicted by churn) | **`99.43%`** (`238` SWA blocks/DP pinned untouched) | **`+99.43 pp`** |
| **Resumed Client→GW Wire** | `412.9 KB` | **`2.6 KB`** | **`158.8×` smaller (`-99.4%`)** |
| **Post-`ctx.drop` KV Residency** | — | **`0` pinned / `623/623` free on DP0 & DP1** | **Zero leaks** |

### B. Real `octos 2.1.0` Concurrency Sweep (`C=1, 4, 8, 16`, Native OASP WS vs. Matched OpenAI HTTP)

Self-contained `taskflow` coding suite ([deepseek-v41-ascend/scripts/bench_octos.py](../../deepseek-v41-ascend/scripts/bench_octos.py), stdlib `unittest` verification, matched `effort=low`; `8` tasks at `C=1/4/8`, `16` concurrent tasks at `C=16`):

| Engine & Mode | `ominix-api` Endpoint (`:8088`) | Conc. | Pass | Suite Wall | Median Task | Tasks/min | Calls | Output Tok | Agg Out Tok/s | Client Hit / APC | Raw JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws`** | **`C=1`** | **8/8** | **222.45 s** | **25.34 s** | **2.16** | 78 | 31,067 | **139.7** | **90.6% / 97.87%** | [json](octos_ab/ominix_v6_native_oasp_c1.json) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=1` | 7/8 | 491.44 s | 24.82 s | 0.98 | 61 | 26,673 | 54.3 | 89.7% / 97.60% | [json](octos_ab/ominix_v6_openai_matched_c1.json) |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws`** | **`C=4`** | **8/8** | **70.60 s** | **34.25 s** | **6.80** | 73 | 26,676 | **377.8** | **89.9% / 97.62%** | [json](octos_ab/ominix_v6_native_oasp_c4.json) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=4` | 8/8 | 95.80 s | 33.89 s | 5.01 | 79 | 32,145 | 335.5 | 90.9% / 97.83% | [json](octos_ab/ominix_v6_openai_matched_c4_v2.json) |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws` (warm / cold)** | **`C=8`** | **8/8** | **68.50 s / 67.59 s** | **41.38 s / 46.72 s** | **7.01 / 7.10** | 79 / **69** | 30.5K / 28.8K | **444.7 / 425.4** | **90.6% / 97.74%** | [warm](octos_ab/ominix_v6_native_oasp_c8_warm.json) · [cold](octos_ab/ominix_v6_native_oasp_c8.json) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=8` | 8/8 | 58.70–66.57 s | 40.86–43.09 s | 7.21–8.18 | 76–77 | 28.5–29.7K | 427.8–506.0 | 89.2–91.0% / 97.6% | [v2](octos_ab/ominix_v6_openai_matched_c8_v2.json) · [v3](octos_ab/ominix_v6_openai_matched_c8_v3.json) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (default CLI²) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 91 | 47,501 | 410.4 | 85.4% / 97.60% | [json](octos_ab/ominix_v6_throughput_openai_c8.json) |
| **OminiX Pure-Rust v6** | **Native OASP WS `/v1/oasp/ws` (`16` agents)** | **`C=16`** | **16/16** | **79.47 s** | **51.52 s** | **12.08** | **141** | 57,020 | **717.5** | **90.3% / 97.52%** | [json](octos_ab/ominix_v6_native_oasp_c16.json) |
| **OminiX Pure-Rust v6** | OpenAI HTTP `/v1/chat/completions` (matched `low`¹) | `C=16` | 16/16 | 98.72 s | 66.00 s | 9.72 | 155 | 65,617 | 664.7 | 88.8% / 97.62% | [json](octos_ab/ominix_v6_openai_matched_c16.json) |
| `vLLM-Ascend` (`throughput`) | OASP WS `/v1/oasp/ws` (`effort=low`) | `C=8` | 8/8 | 125.08 s | 65.52 s | 3.84 | 72 | 30,838 | 246.5 | — / 85.4% | [json](octos_ab/vllm_throughput_oasp_c8.json) |
| `vLLM-Ascend` (`throughput`) | OpenAI HTTP `/v1/chat/completions` (default CLI³) | `C=8` | 8/8 | 240.17 s | 104.38 s | 2.00 | 74 | 36,234 | 150.9 | — / 84.6% | [json](octos_ab/vllm_throughput_openai_c8.json) |

**Analysis:**
1. **Engine speedup (`OminiX Pure-Rust v6 Native OASP` vs. `vLLM-Ascend OASP`, `C=8`, matched `effort=low`):** **`1.85×` faster wall (`67.59 s` vs. `125.08 s`), `1.80×` higher output tok/s (`444.7` vs. `246.5 tok/s`)**.
2. **Real OASP engine-level advantage under KV-eviction pressure (Table A + `C=16` in Table B):**
   - Under `176K`-token competing churn during `tool_wait` (Table A), physical HBM KV pinning preserves **`99.43%` vs. `0.00%`** cache hit — delivering **`42.98×` faster TTFT (`118.7 ms` vs. `5,101.6 ms`)** and **`8.62×` faster resumed turns (`672 ms` vs. `5,792 ms`)**, with `0` leaked pins after `ctx.drop`.
   - At **`C=16` simultaneous real `octos` agents** (Table B), as active KV begins pressuring HBM, Native OASP delivers **`1.24×` faster wall (`79.47 s` vs. `98.72 s`)**, **`1.28×` faster median task (`51.52 s` vs. `66.00 s`)**, **`12.08` vs. `9.72 tasks/min`**, **`717.5` vs. `664.7 tok/s` (`+7.9%`)**, and **`90.3%` vs. `88.8%` cache hit** (minimum per-task hit `86.7%` vs. `76.0%` under OpenAI).
3. **Low-concurrency zero-eviction regime (`C=1..8`, Table B):**
   - ¹ With strictly matched `effort=low`, native OASP and OpenAI HTTP run at median parity (`C=1: 25.3s vs 24.8s`, `C=4: 34.3s vs 33.9s`, `C=8: 41.4s vs 40.9–43.1s`), with Native OASP ahead at `C=4` (`1.36×` wall / `377.8` vs. `335.5 tok/s`) and cutting wire bytes by `-89%` on both hops.
   - ² Stock `octos 2.1.0` strips `reasoning_effort` on custom OpenAI URLs (`!url.contains("api.deepseek.com")`), falling back to `effort=high` (`115.74 s` vs. native OASP `67.59 s`, **`1.71×` faster** out of the box).
   - ³ In the Dec 5 `vLLM-Ascend` OpenAI runs (`--model dsv41`), that same `octos` OpenAI stripping triggered `effort=high` and a `240 s` timeout on `t5_fix_cycles`; on the 7 non-timed-out tasks, per-task speed was equal (`50.8–55.4` OpenAI vs. `50.0–55.4 tok/s` OASP).

### C. Full 87-Task Harbor Terminal-Bench 2.1 A/B (`Matched OpenAI HTTP` vs. `Native OASP WS + HBM Pin`)

Back-to-back full 87 non-QEMU Terminal-Bench 2.1 A/B (`STAMP=20261209-1602`, Harbor 0.24, `octos 2.1.0`, `N=4`, strictly matched `effort=low`, same `hz01 8×910B1` `throughput` DP2/TP4/EP8 server, zero restarts, `0` engine errors, `0` leaked KV blocks after `2,246` pins). Raw per-trial CSVs: [tb21_openai_matched_low_20261209.csv](tb21_openai_matched_low_20261209.csv) · [tb21_native_oasp_low_20261209.csv](tb21_native_oasp_low_20261209.csv).

| Metric | Dec 7 Pre-Native OASP (`20261207-0256`) | **Matched OpenAI HTTP** (`custom/grok-4-dsv41`, `20261209-1602`) | **Native OASP WS + HBM Pin** (`oasp/DeepSeek-V4.1-Flash`, `20261209-1602`) | **Native OASP vs. Matched OpenAI** |
| :--- | :---: | :---: | :---: | :---: |
| **Pass rate (all 87 non-qemu)** | `50/87` (`57.47%`) | `49/87` (`56.32%`) | **`51/87` (`58.62%`)** | **`+2` tasks (`+2.30 pp`)** |
| **Pass rate (80-task clean paired)**⁴ | — | `47/80` (`58.75%`) | **`51/80` (`63.75%`)** | **`+4` tasks (`+5.00 pp`)** |
| **Total wall clock (`N=4`)** | `4h 30m 51s` | `4h 19m 57s` | **`3h 23m 53s`** | **`1.275×` faster (`-56m 04s`)** |
| **Median trial / agent time (all 87)** | `433.1 s` / `357.8 s` | `380.5 s` / `335.7 s` | **`220.1 s` / `181.0 s`** | **`1.73×` / `1.85×` faster** |
| **Median / sum agent time (80-clean)**⁴ | — | `270.0 s` / `41,060 s` | **`165.3 s` / `34,364 s`** | **`1.63×` / `1.20×` faster** |
| **Total LLM calls (all / 80-clean)** | `2,126` / — | `2,321` / `1,906` | **`1,835` / `1,582`** | **`-20.9%` / `-17.0%`** |
| **Total output tokens (all / 80-clean)** | `2.66M` / — | `3.31M` / `2.47M` | **`2.04M` / `1.70M`** | **`-38.3%` / `-31.0%`** |
| **Decode tok/s (med, `out≥500, uncached<2K`)** | `92.2 tok/s` | `100.3 tok/s` | **`107.4 tok/s`** | **`+7.1%` (`+16.5%` vs Dec 7)** |
| **Per-trial cache hit (median)** | `89.98%` | `93.77%` | **`94.44%`** | **`+0.67 pp`** |
| **Token-weighted cache hit (overall)** | `82.76%` | **`90.06%`** | `80.45%`⁵ | `-9.61 pp`⁵ |
| **Interleaved `reasoning_content` kept?** (`med Δprompt / prev_out`) | No (`0.19`) | No (`0.18`) | **Yes (`1.03`)** | Native DeepSeek-V4.1 continuity |
| **Harbor timeouts (all / 80-clean)** | `15` / — | `17` / `12` | **`9` / `8`**⁶ | **`-47%` / `-33%`** |
| **Infra / setup errors** | `0` | `1` (`bn-fit-modify` apt-get) | **`0`** | Clean (`0` engine errors/leaks) |

**Transparent Engineering Audit of the 87-Task TB2.1 A/B:**
- **Interleaved `reasoning_content` + HBM pinning drive the core win:** On the `80`-task clean paired subset⁴ (`42` both-pass tasks: Native OASP median `92.9 s` vs. OpenAI `129.0 s`, `1.06×` paired median / `1.05×` geo-mean), preserving DeepSeek-V4.1's `reasoning_content` across tool turns inside `OaspEngineCtxStore` (`Δprompt / prev_out = 1.03` vs. `0.18` on OpenAI) eliminated redundant re-derivation after tool calls: **`+5.00 pp` pass rate (`51/80` vs. `47/80`)**, **`-17.0%` fewer calls**, **`-31.0%` fewer output tokens**, **`1.63×` faster median agent runtime**, and **`+7.1%` faster decode (`107.4` vs. `100.3 tok/s`)**. Both arms verified matched `effort=low` (median assistant reasoning `532` vs. `617` chars; `fix-git` turn-1 output `114` vs. `114` tokens; `42` both-pass output tokens within `6.8%`).
- **Two engine bugs surfaced by this run (both fixed immediately afterward):**
  - ⁵ **`preferred_dp` same-DP collision trap (cost `-9.6 pp` OASP cache hit):** When two `60K+` contexts collided on the same DP and evicted each other down to the shared `8,448`-token system prompt, `hits[0] == hits[1] == 8448` still satisfied `hits[pref] + 512 >= max_hit`, trapping both on one DP in an eviction ping-pong while the other DP sat idle. **Fixed** in `scheduler.rs` (`select_target_dp`) to require exclusive prefix residency (`hits[pref] >= min_hit + 512`) or ample free KV headroom before staying sticky.
  - ⁶ **`>79,744` `reasoning_content` overflow & non-standard error code (cost ~2 passable tasks & ~29.6 min of raw wall clock):** Retaining all historical `reasoning_content` pushed `6` long trials past `max_model_len=79,744` (`count-dataset-tokens`, `install-windows-3.11`, `make-mips-interpreter`, `path-tracing`, `path-tracing-reverse`, `schemelike-metacircular-eval`) while `octos`'s client-side estimator underestimated prompt length. Returning `400 "Invalid prompt length"` without `"code": "context_length_exceeded"` caused `octos` to exit early (`exit=1`) instead of compacting — costing OASP `2` passable tasks (`count-dataset-tokens` and `schemelike-metacircular-eval`, both passed by OpenAI) while shaving `~29.6 min` off raw wall time (the remaining `~26.5 min` / `1.20×` 80-clean agent-sum speedup is genuine). **Fixed** in `server.rs` (auto-pruning oldest turns' `reasoning_content` near `max_model_len` + returning standard `"code": "context_length_exceeded"`) and `OminiX-API` (`ascend_cluster.rs` forwarding structured `code` in `task.failed`).
- ⁴ Clean 80-task subset excludes `bn-fit-modify` (OpenAI container `apt-get` failure) and the `6` OASP `>79,744`-token overflow trials listed in ⁶.

## Reproduction

```bash
# 1. Start OminiX-ds4f-ascend (throughput DP2/TP4/EP8) + OminiX-API (:8088)
DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8 ./scripts/ominix-ascend-ctl.sh start throughput
source config/ominix-api-ascend.env && ominix-api &

# 2. Long-context KV-eviction-pressure OASP vs. OpenAI A/B (~2 min)
python3 scripts/bench_oasp_kv_pressure.py --agents 2 --agent-tokens 28000 --turns 4 --churn-jobs 8 --churn-tokens 22000 --effort low

# 3. Local 8-task octos OASP vs. OpenAI A/B suite (~2 min)
python3 scripts/bench_octos.py --api-type oasp --base-url ws://127.0.0.1:8088/v1/oasp/ws --concurrency 8
python3 scripts/bench_octos.py --api-type openai --base-url http://127.0.0.1:8088/v1 --concurrency 8

# 4. Run all 3 Harbor/Octos suites against OminiX-API (OASP)
OASP_BASE_URL=http://<ascend-host>:8088 OCTOS_LINUX_BIN=/path/to/octos HARBOR_DIR=/path/to/harbor \
  EFFORT=low ./scripts/bench-agent-suite.sh
```
