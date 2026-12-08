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

- **Terminal-Bench 2.1 (87 trials):** [tb21_low_20261207.csv](tb21_low_20261207.csv)
- **AlgoTune `algo20` (20 trials):** [algo20_low_20261207.csv](algo20_low_20261207.csv)
- **Frontier-CS `fcs20` (20 trials):** [fcs20_low_20261207.csv](fcs20_low_20261207.csv)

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

## Local 8-Task `octos 2.1.0` Coding Agent A/B Suite: `ominix-api` OASP WebSocket vs. OpenAI Chat Completions

Controlled end-to-end A/B comparison on the self-contained 8-task `taskflow` coding suite ([scripts/bench_octos.py](../../deepseek-v41-ascend/scripts/bench_octos.py): 4 feature additions, 2 bugfix/test suites, 2 CLI/docs tasks; stdlib `unittest` verification; `effort=low`) routed through **`ominix-api :8088`** across both inference engines (`OminiX DS4F Ascend v6` vs. `vLLM-Ascend`) and both gateway endpoints (`WS /v1/oasp/ws` vs. `POST /v1/chat/completions`). Raw JSONs: [octos_ab/](octos_ab/).

| Engine & Mode | `ominix-api` Endpoint (`:8088`) | Conc. | Pass | Suite Wall | Median Task | Tasks/min | Calls | Output Tok | Agg Out Tok/s | Engine APC | Client→GW Wire | Raw JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `vLLM-Ascend` (`throughput`) | OpenAI HTTP `/v1/chat/completions` | `C=8` | 8/8 | 240.17 s | 104.38 s | 2.00 | 74 | 36,234 | 150.9 | 84.6% | full history | [json](octos_ab/vllm_throughput_openai_c8.json) |
| `vLLM-Ascend` (`throughput`) | **OASP WS `/v1/oasp/ws`** | `C=8` | **8/8** | **125.08 s** | **65.52 s** | **3.84** | 72 | 30,838 | **246.5** | — | incremental | [json](octos_ab/vllm_throughput_oasp_c8.json) |
| `vLLM-Ascend` (`perf`) | OpenAI HTTP `/v1/chat/completions` | `C=4` | 8/8 | 287.46 s | 74.90 s | 1.67 | 63 | 33,798 | 117.6 | — | full history | [json](octos_ab/vllm_perf_openai_c4.json) |
| `vLLM-Ascend` (`perf`) | **OASP WS `/v1/oasp/ws`** | `C=4` | **8/8** | **144.59 s** | **62.59 s** | **3.32** | 77 | 31,696 | **219.2** | — | incremental | [json](octos_ab/vllm_perf_oasp_c4.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (default CLI¹) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 91 | 47,501 | 410.4 | 97.6% | 2,738 KB | [json](octos_ab/ominix_v6_throughput_openai_c8.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (matched `low`²) | `C=8` | 8/8 | 62.84 s | 43.89 s | 7.64 | 70 | 28,085 | 446.9 | 97.3% | 1,960 KB | [json](octos_ab/ominix_v6_throughput_openai_matched_c8.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | **OASP WS `/v1/oasp/ws` (`effort=low`)** | `C=8` | **8/8** | **71.04 s** | **51.84 s** | **6.76** | 86 | 31,429 | **442.4** | **97.5%** | **264 KB (`-89.3%`)** | [json](octos_ab/ominix_v6_throughput_oasp_c8.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (default CLI¹) | `C=4` | 8/8 | 133.73 s | 53.13 s | 3.59 | 101 | 50,782 | 379.7 | 97.8% | 3,208 KB | [json](octos_ab/ominix_v6_throughput_openai_c4.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | OpenAI HTTP `/v1/chat/completions` (matched `low`²) | `C=4` | 8/8 | 87.29 s | 34.64 s | 5.50 | 74 | 31,367 | 359.4 | 97.6% | 2,068 KB | [json](octos_ab/ominix_v6_throughput_openai_matched_c4.json) |
| **OminiX Pure-Rust v6 (`throughput`)** | **OASP WS `/v1/oasp/ws` (`effort=low`)** | `C=4` | **8/8** | **137.00 s**³ | **38.84 s** | **3.50** | 84 | 42,064 | **307.0** | **97.5%** | **269 KB (`-89.2%`)** | [json](octos_ab/ominix_v6_throughput_oasp_c4.json) |

**Analysis:**
1. **Combined stack (`OminiX Pure-Rust v6 + OASP` vs. `vLLM-Ascend + OpenAI`, `C=8`):** **`3.38×` faster wall (`71.04 s` vs. `240.17 s`), `3.38×` higher tasks/min (`6.76` vs. `2.00`), `2.93×` higher output tok/s (`442.4` vs. `150.9 tok/s`)**; **`1.76×` faster wall / `1.79×` higher tok/s** than `vLLM-Ascend + OASP`.
2. **OASP gain on `vLLM-Ascend`:** **`1.92×` (`C=8`) – `1.99×` (`C=4`) faster wall** (`1.63×`–`1.86×` tok/s) via `ctx.fork(warm="eager")` hiding vLLM's slow `644–3,657 ms` prefill stalls plus portable `reasoning_effort`.
3. **OASP vs. `ominix-api` OpenAI HTTP on `OminiX Pure-Rust v6` (single-node loopback):**
   - ¹ Out-of-the-box `octos 2.1.0` CLI (`--model DeepSeek-V4.1-Flash --effort low`): OASP is **`1.63×` faster wall (`71.04 s` vs. `115.74 s`, `6.76` vs. `4.15 tasks/min`)** and **`1.08×` higher tok/s (`442.4` vs. `410.4`)**, because OASP carries a portable `generation.reasoning_effort` field while `octos-llm` strips non-standard `reasoning_effort` on custom OpenAI URLs (`!url.contains("api.deepseek.com")`), falling back to server `high` default (`+51%` extra output tokens).
   - ² Matched-effort (`reasoning_effort="low"` forced on `/v1/chat/completions`): both OASP WS (`442.4 tok/s`, `71.04 s` for `31.4K` tok) and OpenAI HTTP (`446.9 tok/s`, `62.84 s` for `28.1K` tok) saturate Pure-Rust v6 at **`~445 tok/s`** (`97.3–97.5%` engine APC) thanks to Pure-Rust v6's `65–208 ms` ZeroSync prefill, while OASP still reduces **client→gateway wire bytes by `89.3%` (`264 KB` vs. `1,960–2,738 KB`, `7.4×–10.4×` smaller)** via incremental `ctx.fork` deltas and enables `ctx.hint(tool_wait)` pinning + multi-replica sticky routing (`2x8x910b` / dual Ascend+MLX).
   - ³ At `C=4`, `t5_fix_cycles` sampled `11.7K` tokens in that single run (`42.1K` total; earlier `29.1K`-token `C=4` OASP run finished in `95.45 s` / `5.03 tasks/min`).

## Reproduction

```bash
# 1. Start OminiX-ds4f-ascend (throughput DP2/TP4/EP8) + OminiX-API (:8088)
DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8 ./deepseek-v41-ascend/scripts/ominix-ascend-ctl.sh start throughput
source config/ominix-api-ascend.env && ominix-api &

# 2. Local 8-task OASP vs. OpenAI Chat Completions A/B suite (~2 min)
python3 deepseek-v41-ascend/scripts/bench_octos.py --api-type oasp --base-url ws://127.0.0.1:8088/v1/oasp/ws --concurrency 8
python3 deepseek-v41-ascend/scripts/bench_octos.py --api-type openai --base-url http://127.0.0.1:8088/v1 --concurrency 8

# 3. Run all 3 Harbor/Octos suites against OminiX-API (OASP)
OASP_BASE_URL=http://<ascend-host>:8088 OCTOS_LINUX_BIN=/path/to/octos HARBOR_DIR=/path/to/harbor \
  EFFORT=low ./deepseek-v41-ascend/scripts/bench-agent-suite.sh
```
