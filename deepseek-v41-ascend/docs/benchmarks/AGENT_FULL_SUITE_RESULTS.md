# DeepSeek-V4.1-Flash on 8× Ascend 910B1 — Full 3-Stage Coding Agent Benchmark Reference

Complete, reproducible reference results for **OminiX DS4F Ascend v6** (Pure-Rust CANN 9.3, zero Python, 100% byte-identical `HCCL_DETERMINISTIC=true`, `throughput` DP2/TP4/EP8 + DSpark MTP `K=5/4/3`) serving both **DeepSeek-V4.1-Flash-1214** (official upstream `FP8_E4M3` + `MXFP4` + `F8_E8M0` weights loaded directly via on-the-fly Group-32 W4A16 ND repacking, `max_model_len=110,464`, zero `msmodelslim`) and **DeepSeek-V4.1-Flash-1017-w4a8** (`max_model_len=79,744`) behind **OminiX-API** (OpenAI HTTP `/v1/chat/completions` & Native OASP `/v1/oasp/ws` + HBM KV pinning) on an 8× Huawei Ascend 910B1 Atlas 800T A2 server.

---

## 1. DeepSeek-V4.1-Flash-1214 (Native FP8 + MXFP4 Group-32 W4A16) vs. 1017-w4a8 — Full 127-Task Matched Native OASP Sweep (`20261214-1930`)

All 3 coding-agent benchmark suites (**Terminal-Bench 2.1**, **AlgoTune `algo20`**, **Frontier-CS `fcs20`** — **127 tasks**) were run end-to-end on the exact same `octos 2.1.0` + Harbor 0.24 harness (`EFFORT=low`, Native OASP WS `/v1/oasp/ws`), comparing **DeepSeek-V4.1-Flash-1214** (loaded directly from official upstream FP8/MXFP4 safetensors in pure Rust with on-the-fly MSE-optimal Group-32 INT4 W4A16 repacking and `max_model_len=110,464`) against the **DeepSeek-V4.1-Flash-1017-w4a8** Native OASP v2 baseline (`20261210-1925`, `max_model_len=79,744`).

### Test Configuration & Provenance

| Component | DeepSeek-V4.1-Flash-1017-w4a8 (`20261210-1925`) | **DeepSeek-V4.1-Flash-1214 (`20261214-1930`)** |
| :--- | :--- | :--- |
| **Hardware & CANN** | 8× Huawei Ascend 910B1 (`64 GiB` HBM/card, Atlas 800T A2), CANN `9.3.0.P257` | Same 8× Ascend 910B1, CANN `9.3.0.P257` |
| **Model Weights** | Community `1017-w4a8` (`msmodelslim` per-channel W4A8/W8A8) | **Official upstream `1214` (`FP8_E4M3` + `MXFP4_E2M1` + `F8_E8M0`), zero `msmodelslim`** |
| **MoE / Dense Execution** | Per-channel W4A8 (`aclnnGroupedMatmulV4`) + W8A8 | **On-the-fly Group-32 INT4 W4A16 ND (`aclnnGroupedMatmulV5`, `cos=0.9986`, `3.3×` lower quant error) + BF16 dense** |
| **KV Capacity (`throughput` DP2)** | `max_model_len=79,744` (`623` blocks/DP) | **`max_model_len=110,464` (`864` blocks/DP, `+38.5%` headroom)** |
| **Determinism & DSpark** | `det(R1==R2)=6/6`, `spec(K5==K0)=6/6` | **`det(R1==R2)=6/6`, `spec(K5==K0)=6/6`, `golden=5/5 EXACT`, `3.776 tok/step` live DSpark** |
| **Harness & Transport** | `octos 2.1.0` (`sha256: 13e360429bd3...`), Harbor 0.24, Native OASP WS, `EFFORT=low` | **Exact same `octos 2.1.0` binary**, Harbor 0.24, Native OASP WS, `EFFORT=low` |
| **Run Window** | `2026-12-10 19:25 UTC` → `2026-12-11 15:44 UTC` (`10h 31m` across 3 Native OASP stages) | `2026-12-14 19:29 UTC` → `2026-12-15 08:26 UTC` (**`12h 57m 23s`** continuous 3-stage run) |

### Executive Summary: 1214 vs. 1017-w4a8 (All 127 Matched Tasks, Native OASP, `EFFORT=low`)

| Suite | Model / Engine | Scored | Mean Score (All / Scored) | Nonzero (`>0`) | Paired `W/L/T` | Wall-Clock | Median / Avg Agent | LLM Calls | Input Tokens (Weighted / Med Hit) | Output Tokens | Timeouts / Backend Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TB2.1** (`87`, `N=4`) | `1017-w4a8` (`79.7K` ctx) | `87/87` | `60.92%` / `60.92%` | `53` | — | `3h 39m 42s` | `326.6 s` / `541.0 s` | `2,061` | `60.74M` (`83.70%` / `93.43%`) | `2.12M` | `11` / `0` |
| **TB2.1** (`87`, `N=4`) | **`1214` G32 W4A16 (`110.5K`)** | **`87/87`** | **`70.11%` / `70.11%`** (**`+9.20 pp`**) | **`61`** (**`+8`**) | **`14 / 6 / 67`** | `4h 45m 38s` | `418.4 s` / `690.3 s` | **`1,654`** (**`-19.7%`**) | `50.89M` (**`89.47%` / `94.18%`**) | **`1.57M`** (**`-26.0%`**) | `16` / **`0`** |
| **Algo20** (`20`, `N=1`) | `1017-w4a8` (`79.7K` ctx) | `20/20` | `3.882×` (`HMean 1.215×`, `GMean 1.585×`) | `9` (`6` `>1×`) | — | `2h 22m 31s` | `255.5 s` / `305.9 s` | `479` | `15.40M` (`97.69%` / `95.78%`) | `0.40M` | `0` / `0` |
| **Algo20** (`20`, `N=1`) | **`1214` G32 W4A16 (`110.5K`)** | **`20/20`** | **`5.252×`** (**`+35.3%`**, `HMean 1.640×`, `GMean 2.468×`) | **`18`** (**`14` `>1×`, `2.33×`**) | **`13 / 5 / 2`** | `3h 35m 15s` | `432.1 s` / `473.2 s` | `499` | `16.32M` (`97.09%` / **`96.95%`**) | `0.58M` | **`0`** / **`0`** |
| **FCS20** (`20`, `N=2`) | `1017-w4a8` (`79.7K` ctx) | `19/20` | `0.2248` / `0.2367` | `12` | — | `4h 28m 54s` | `1800.1 s` / `1531.1 s` | `831` | `38.42M` (`97.14%` / `97.61%`) | `2.03M` | `13` / `0` |
| **FCS20** (`20`, `N=2`) | **`1214` G32 W4A16 (`110.5K`)** | `19/20` | `0.1502` / `0.1581`¹ | `7`¹ | `4 / 7 / 9` | `4h 36m 30s` | `1795.2 s` / `1568.8 s` | **`460`** (**`-44.6%`**) | `23.94M` (**`97.82%` / `98.50%`**) | **`1.01M`** (**`-50.3%`**) | **`10`** / **`0`** |
| **Total (`127` tasks)** | **`1017-w4a8` → `1214` G32 W4A16** | **`126 / 126`** | **TB2.1 `+9.20 pp` · Algo20 `+35.3%`** | **`74 → 86` (`+12`)** | **`31 / 18 / 78`** | `10h 31m → 12h 57m` | — | **`3,371 → 2,613` (`-22.5%`)** | `114.56M → 91.15M` (**`93.03%` hit, `+2.94 pp`**) | **`4.56M → 3.16M` (`-30.7%`)** | `24 → 26` TOs · **`0` backend err** |

### Server-Side NPU Engine Telemetry (`20261214-1930`, `12h 57m` Continuous 3-Stage Run, `127` Trials)

- **Stability:** **0 `ERROR` / 0 `FATAL` / 0 restarts / 0 HCCL or ACLNN failures** across `12h 57m 31s` continuous serving (`127` total trials).
- **Engine steps & compute:** `657,736` total forward steps (`10,467,667` non-cached prefill tokens + `4,560,231` generated tokens = **`15,027,898` computed tokens**).
- **DSpark speculative decoding (`K=5`):** `1,203,737` verify steps, `4,545,698` accepted tokens (**`3.776 tok/step`** average acceptance — `+5.2%` higher than `1017-w4a8`'s `3.590 tok/step`).
- **Automatic Prefix Cache (APC):** `91,267,840 / 91,909,888` chunks hit (**`99.30%`** engine-wide hit rate).
- **HBM KV Pinning & Preemption:** `2,526` OASP pin operations, **`0` pinned blocks / `0` pinned contexts leaked** post-run; `14` lossless LIFO KV preemptions resumed cleanly without drops.

### Transparent Engineering Audit (`1214` vs. `1017-w4a8`)

1. **Attribution (Weights + Execution Fidelity + Context Headroom):**
   - The gains on TB2.1 (`+9.20 pp`) and Algo20 (`+35.3%` mean speedup, `2.0×` valid rate, `2.33×` speedup rate) reflect **both** DeepSeek's `1214` post-training improvements (parallel tool calling, `-22.5%` fewer LLM calls, `-30.7%` fewer output tokens across 127 tasks) **and** our pure-Rust Ascend 910B1 Group-32 W4A16 execution (`3.3×` lower quantization error than per-channel W4A8 + `+38.5%` larger `110,464`-token KV window).
2. **Terminal-Bench 2.1 (`87` tasks) — Major Accuracy & Efficiency Leap:**
   - Pass rate jumped from **`53/87` (`60.92%`) → `61/87` (`70.11%`)** (`14` wins vs. `6` losses), while cutting LLM calls **`-19.7%`** (`2,061 → 1,654`), cutting output tokens **`-26.0%`** (`2.12M → 1.57M`), raising weighted cache hit **`+5.77 pp`** (`83.70% → 89.47%`), and increasing parallel multi-tool turns (`12.4%` = `197/1,591` tool turns vs. `9.5%` = `189/1,999` on `1017-w4a8`).
   - Wins (`14`): `bn-fit-modify`, `caffe-cifar-10`, `crack-7z-hash`, `dna-assembly`, `large-scale-text-editing`, `largest-eigenval`, `mailman`, `model-extraction-relu-logits`, `path-tracing`, `polyglot-rust-c`, `protein-assembly`, `rstan-to-pystan`, `sanitize-git-repo`, `sqlite-with-gcov`.
   - Losses (`6`): `cancel-async-tasks`, `mteb-retrieve`, `pytorch-model-cli`, `query-optimize`, `torch-tensor-parallelism`, `write-compressor`.
3. **AlgoTune `algo20` (`20` tasks) — Bimodal Collapse Eliminated:**
   - Valid solutions (`>=1.0×`) **doubled** from **`9/20` (`45%`) → `18/20` (`90%`)**, and real speedups (`>1.0×`) jumped **`2.33×`** from **`6/20` (`30%`) → `14/20` (`70%`)** (`W/L/T = 13 / 5 / 2`, `0` timeouts, `0` errors).
   - Mean speedup rose **`+35.3%`** (`3.882× → 5.252×`), clipped HMean rose **`+35.0%`** (`1.215× → 1.640×`), and clipped GMean rose **`+55.7%`** (`1.585× → 2.468×`), including breakthroughs on `cumulative-simpson-multid` (**`29.05×`** vs. `0×`), `battery-scheduling` (**`21.69×`** vs. `0×`), `btsp` (**`10.55×`** vs. `0×`), and `affine-transform-2d` (**`7.31×`** vs. `0×`).
4. **Frontier-CS `fcs20` (`20` tasks, `N=2`) — ¹ Two Diagnosed Harness/Reasoning Interactions:**
   - On problems where `1214` iterated normally, it posted large gains: `frontier-cs-151` (`0.0011 → 0.3266`), `frontier-cs-243` (`0.2646 → 0.4937`), `frontier-cs-183` (`0.1548 → 0.3160` in `589 s` vs. `1,800 s`), and `frontier-cs-5` (`0.4334 → 0.4422`), with **`97.82%` weighted / `98.50%` median cache hit**.
   - However, two harness-level bottlenecks suppressed `fcs20`'s headline mean (`0.1502` vs. `0.2248`):
     1. **Turn-1/2 `32,768`-token `MaxTokens` reasoning cap (`6` tasks with only `1` LLM call in `1,800 s`):** On hard Olympiad/NP-hard tasks (`frontier-cs-14`, `249`, `25`, `54`, `68`, plus `27` with `4` calls), `1214` exhausted the full `32,768`-token `max_output_tokens` limit inside `<think>` even at `effort=low` before emitting a tool call; `octos` treated `stop_reason=MaxTokens` with empty content/tool calls as an abnormal empty reply and retried 3–4× until hitting the `1,800 s` trial cap.
     2. **Pre-fix `octos` context-overflow bug (`4` trials across the 127-task sweep: `frontier-cs-120`, `frontier-cs-113`, `make-mips-interpreter`, `video-processing`):** Because the apples-to-apples sweep intentionally pinned the same Dec 6 `octos 2.1.0` binary as the `1017` baseline, deep-reasoning turns hitting `110,496–110,513 > 110,464` failed instead of stripping historical `reasoning_content` and retrying (`frontier-cs-120` alone scored `0.5942` on `1017`). Fixed upstream in [`octos-org/octos#4240`](https://github.com/octos-org/octos/pull/4240).

### Raw Per-Trial Reference CSVs (`1214` Sweep, `20261214-1930`)

- **Terminal-Bench 2.1 (`87`):** [tb21_1214_native_oasp_low_20261214.csv](tb21_1214_native_oasp_low_20261214.csv)
- **AlgoTune `algo20` (`20`):** [algo20_1214_native_oasp_low_20261214.csv](algo20_1214_native_oasp_low_20261214.csv)
- **Frontier-CS `fcs20` (`20`):** [fcs20_1214_native_oasp_low_20261214.csv](fcs20_1214_native_oasp_low_20261214.csv)

### Detailed Per-Task Comparison: AlgoTune `algo20` (`1017-w4a8` vs. `1214` G32 W4A16)

| Task | `1017-w4a8` Speedup | **`1214` G32 Speedup** | LLM Calls (`1017` / `1214`) | Cache Hit (`1017` / `1214`) | Agent Time (`1017` / `1214`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cumulative-simpson-multid` | `0.0000×` | **`29.0489×`** | 13 / **8** | 95.6% / 94.7% | 137.9 s / 196.9 s | ok / ok |
| `battery-scheduling` | `0.0000×` | **`21.6863×`** | 56 / **18** | 98.4% / 96.4% | 855.0 s / **229.9 s** | ok / ok |
| `graph-isomorphism` | **`27.7946×`** | `16.6616×` | 12 / 26 | 95.7% / **97.1%** | 290.9 s / 768.8 s | ok / ok |
| `btsp` | `0.0000×` | **`10.5487×`** | 29 / **27** | 96.4% / **97.3%** | 290.4 s / 483.1 s | ok / ok |
| `affine-transform-2d` | `0.0000×` | **`7.3133×`** | 53 / **40** | 98.1% / 97.3% | 490.2 s / **472.5 s** | ok / ok |
| `l0-pruning` | `2.7915×` | **`2.8731×`** | 7 / **3** | 95.7% / 95.0% | 45.9 s / 50.6 s | ok / ok |
| `rocket-landing-optimization` | `0.0000×` | **`2.6212×`** | 18 / 33 | 95.9% / **97.0%** | 229.3 s / 637.8 s | ok / ok |
| `communicability` | `0.0000×` | **`2.4334×`** | 10 / **7** | 95.3% / 93.6% | 109.2 s / **83.0 s** | ok / ok |
| `unit-simplex-projection` | `0.0000×` | **`1.4455×`** | 60 / **15** | 98.9% / 96.3% | 873.3 s / **355.3 s** | ok / ok |
| `cholesky-factorization` | `1.4552×` | `1.4374×` | 9 / **7** | 95.4% / **95.5%** | 83.5 s / 106.0 s | ok / ok |
| `spectral-clustering` | **`1.8215×`** | `1.4374×` | 27 / 27 | 96.4% / **96.7%** | 265.7 s / 391.8 s | ok / ok |
| `optimal-advertising` | `1.2313×` | **`1.4372×`** | 10 / 35 | 94.9% / **96.9%** | 245.4 s / 873.3 s | ok / ok |
| `fft-convolution` | `1.0000×` | **`1.0989×`** | 6 / 16 | 94.4% / **96.3%** | 31.3 s / 202.5 s | ok / ok |
| `polynomial-real` | `0.0000×` | **`1.0046×`** | 36 / 39 | 97.6% / 97.3% | 721.0 s / 766.2 s | ok / ok |
| `elementwise-integration` | `0.0000×` | **`1.0000×`** | 12 / 19 | 95.3% / **96.6%** | 64.3 s / 264.3 s | ok / ok |
| `matrix-exponential` | `1.0000×` | `1.0000×` | 51 / **38** | 98.5% / 97.9% | 466.1 s / 704.7 s | ok / ok |
| `matrix-sqrt` | **`39.5410×`** | `1.0000×` | 23 / 25 | 97.3% / 97.0% | 216.2 s / 265.6 s | ok / ok |
| `sparse-eigenvectors-complex` | `0.0000×` | **`1.0000×`** | 25 / 31 | 96.5% / **97.1%** | 321.0 s / 691.1 s | ok / ok |
| `count-riemann-zeta-zeros` | `0.0000×` | `0.0000×` | 8 / 41 | 94.1% / **97.6%** | 39.0 s / 663.8 s | ok / ok |
| `ode-nbodyproblem` | **`1.0000×`** | `0.0000×` | 14 / 44 | 95.1% / **97.2%** | 343.4 s / 1255.8 s | ok / ok |

### Detailed Per-Task Comparison: Frontier-CS `fcs20` (`1017-w4a8` vs. `1214` G32 W4A16)

| Problem | `1017-w4a8` Score | **`1214` G32 Score** | LLM Calls (`1017` / `1214`) | Cache Hit (`1017` / `1214`) | Agent Time (`1017` / `1214`) | Status / Note (`1214`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `frontier-cs-175` | **`0.6050`** | `0.5849` | 72 / **56** | 97.7% / **98.9%** | 1137.9 s / 1413.7 s | ok |
| `frontier-cs-187` | **`0.6001`** | `0.5401` | 70 / **59** | 98.5% / 96.7% | 1800.2 s / **1496.8 s** | ok (vs. TO on `1017`) |
| `frontier-cs-243` | `0.2646` | **`0.4937`** | 45 / **17** | 97.7% / 95.5% | 1800.2 s / 1800.1 s | AgentTimeoutError |
| `frontier-cs-5` | `0.4334` | **`0.4422`** | 50 / **32** | 94.4% / **98.9%** | 1262.9 s / 1790.2 s | ok |
| `frontier-cs-151` | `0.0011` | **`0.3266`** | 28 / 59 | 98.1% / **98.6%** | 506.6 s / 1614.0 s | ok |
| `frontier-cs-183` | `0.1548` | **`0.3160`** | 72 / **24** | 97.9% / **98.4%** | 1800.2 s / **588.9 s** | ok (vs. TO on `1017`) |
| `frontier-cs-85` | `0.3000` | `0.3000` | 18 / **8** | 95.1% / **96.2%** | 567.2 s / **356.6 s** | ok |
| `frontier-cs-120` | **`0.5942`** | `0.0000` | 36 / 24 | 98.0% / **98.6%** | 1185.5 s / 1656.3 s | pre-fix `octos` ctx overflow (`110496 > 110464`) |
| `frontier-cs-249` | **`0.5303`** | `0.0000` | 37 / 1 | 95.9% / **98.8%** | 1429.7 s / 1800.1 s | `MaxTokens` (`32K`) on Turn 1–2 → TO |
| `frontier-cs-6` | **`0.4133`** | `0.0000` | 26 / 8 | 95.1% / **97.3%** | 1800.2 s / 1800.2 s | AgentTimeoutError |
| `frontier-cs-50` | **`0.4109`** | `0.0000` | 66 / 37 | 97.7% / **98.3%** | 1800.1 s / 1319.8 s | ok (wrong answer) |
| `frontier-cs-14` | **`0.1890`** | `0.0000` | 26 / 1 | 98.5% / **98.8%** | 1130.6 s / 1800.7 s | `MaxTokens` (`32K`) on Turn 1–2 → TO |
| `frontier-cs-11` | `0.0000` | `0.0000` | 73 / 25 | 96.9% / 94.9% | 1800.1 s / 1626.1 s | empty response after 4 retries |
| `frontier-cs-113` | `0.0000` | `0.0000` | 72 / 26 | 97.7% / 94.5% | 1800.1 s / 1511.3 s | pre-fix `octos` ctx overflow (`110496 > 110464`) |
| `frontier-cs-145` | `0.0000` | `0.0000` | 62 / 17 | 96.9% / 95.7% | 1800.1 s / 1800.1 s | AgentTimeoutError |
| `frontier-cs-158` | *(timeout)* | *(timeout)* | 42 / 59 | 96.2% / **98.9%** | 1800.1 s / 1800.2 s | AgentTimeoutError |
| `frontier-cs-25` | `0.0000` | `0.0000` | 19 / 1 | 97.5% / **98.8%** | 1800.2 s / 1800.2 s | `MaxTokens` (`32K`) on Turn 1–2 → TO |
| `frontier-cs-27` | `0.0000` | `0.0000` | 1 / 4 | 98.9% / 96.9% | 1800.1 s / 1800.1 s | AgentTimeoutError |
| `frontier-cs-54` | `0.0000` | `0.0000` | 7 / 1 | 97.4% / **98.8%** | 1800.2 s / 1800.1 s | `MaxTokens` (`32K`) on Turn 1–2 → TO |
| `frontier-cs-68` | `0.0000` | `0.0000` | 9 / 1 | 96.1% / **98.8%** | 1800.1 s / 1800.2 s | `MaxTokens` (`32K`) on Turn 1–2 → TO |

---

## 2. Full 127-Task Head-to-Head A/B (`1017-w4a8`): Matched OpenAI HTTP vs. Native OASP v2 (`20261210-1925`)

All 3 coding-agent benchmark suites (**Terminal-Bench 2.1**, **AlgoTune `algo20`**, **Frontier-CS `fcs20`** — **127 tasks per arm**) were run end-to-end against the exact same `dsv41-ascend-serve` engine, `ominix-api` gateway, and `octos 2.1.0` harness at strictly matched `EFFORT=low`, varying only the transport (**OpenAI Chat Completions HTTP** vs. **Native OASP v2 WebSocket + HBM KV pinning + fits-first DP routing + reasoning context management**).

### Test Configuration & Provenance

| Component | Exact Version / Setting |
| :--- | :--- |
| **Hardware** | 8× Huawei Ascend 910B1 (`64 GiB` HBM/card, Atlas 800T A2), 192-core Kunpeng-920, 1.5 TiB RAM |
| **CANN Runtime** | Huawei CANN `9.3.0.P257` (zero Python, zero PyTorch, zero Docker on NPU host) |
| **Model** | `DeepSeek-V4.1-Flash-1017-w4a8` (`492.49 GiB`: `303.65 GiB` NPU W4A8/W8A8/BF16 + `188.84 GiB` CPU Engram) |
| **Inference Engine** | `dsv41-ascend-serve` (`OminiX-ds4f-ascend@302bbbe`), `throughput` DP2/TP4/EP8, DSpark MTP `K=5/4/3`, `max_model_len=79744` |
| **Gateway & Protocol** | `ominix-api` (`OminiX-API@main`), OpenAI HTTP `/v1/chat/completions` vs. Native OASP WS `/v1/oasp/ws` |
| **Agent Harness** | `octos 2.1.0` (`sha256: 13e360429bd3...`) + `octoscode 0.4.0-rc.1`, Harbor 0.24, matched `EFFORT=low` |
| **Run Window** | `20261210-1925` (`2026-12-10 19:25 UTC` → `2026-12-11 15:44 UTC`, **`20h 19m 16s`** continuous 5-stage run; matched OpenAI TB2.1 from `20261209-1602`) |

### Executive Summary (All 127 Matched Tasks)

| Suite | Transport | Scored | Mean Score (All / Scored) | Nonzero (`>0`) | Wall-Clock | Median / Avg Agent | LLM Calls | Input Tokens (Weighted / Med Hit) | Output Tokens | Timeouts / Backend Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TB2.1** (`87`, `N=4`) | Matched OpenAI HTTP (`20261209`) | `86/87` | `56.32%` / `56.98%` | `49` | `4h 19m 58s` | `335.7 s` / `617.3 s` | `2,321` | `56.91M` (`90.06%` / `93.77%`) | `3.31M` | `17` / `0` (`1` apt-get) |
| **TB2.1** (`87`, `N=4`) | **Native OASP v2** (`20261210`) | **`87/87`** | **`60.92%` / `60.92%`** | **`53`** | **`3h 39m 42s`** | **`326.6 s` / `541.0 s`** | **`2,061`** | `60.74M` (`83.70%` / `93.43%`) | **`2.12M`** | **`11`** / **`0`** |
| **Algo20** (`20`, `N=1`) | Matched OpenAI HTTP (`20261210`) | `19/20` | `2.678×` / `2.819×` | `13` (`8` `>1×`) | `5h 16m 06s` | `376.6 s` / `643.5 s` | `850` | `29.33M` (`97.15%` / `95.67%`) | `0.87M` | `0` (`1` verifier TO) / `0` |
| **Algo20** (`20`, `N=1`) | **Native OASP v2** (`20261210`) | **`20/20`** | **`3.882×` / `3.882×`** | `9` (`6` `>1×`) | **`2h 22m 31s`** | **`255.5 s` / `305.9 s`** | **`479`** | `15.40M` (`97.69%` / `95.78%`) | **`0.40M`** | **`0`** / **`0`** |
| **FCS20** (`20`, `N=2`) | Matched OpenAI HTTP (`20261210`) | `18/20` | `0.1765` / `0.1961` | `8` | `4h 31m 44s` | `1800.1 s` / `1533.6 s` | `788` | `22.73M` (`94.96%` / `95.82%`) | `2.43M` | `12` (`1` verifier TO) / `0` |
| **FCS20** (`20`, `N=2`) | **Native OASP v2** (`20261210`) | **`19/20`** | **`0.2248` / `0.2367`** | **`12`** | **`4h 28m 54s`** | `1800.1 s` / `1531.1 s` | `831` | **`38.42M`** (**`97.14%` / `97.61%`**) | **`2.03M`** | `13` (`0` verifier TO) / **`0`** |
| **Total (`127` tasks)** | **OpenAI HTTP → Native OASP v2** | **`123 → 126`** | **Higher on all 3 suites** | **`70 → 74`** | **`14h 08m → 10h 31m` (`1.34×`)** | — | **`3,959 → 3,371` (`-14.9%`)** | `108.98M → 114.56M` (`90.09%` hit) | **`6.62M → 4.56M` (`-31.1%`)** | **`31 → 24` TOs · `0` backend err** |

### Server-Side NPU Engine Telemetry (`20261210-1925`, `20h 19m` Continuous 5-Stage Run, `167` Trials)

- **Stability:** **0 `ERROR` / 0 `FATAL` / 0 restarts / 0 context-overflow crashes** across `20h 19m 16s` continuous serving (`167` total trials across all 5 stages).
- **Engine steps & compute:** `1,793,095` total forward steps (`15,844,401` non-cached prefill tokens + `9,635,296` generated tokens = **`25,479,697` computed tokens**).
- **DSpark speculative decoding:** `2,679,110` verify steps, `9,617,536` accepted tokens (**`3.590 tok/step`** average acceptance).
- **Automatic Prefix Cache (APC):** `158,726,912 / 159,906,048` chunks hit (**`99.26%`** server-wide hit rate).
- **HBM KV Pinning & Preemption:** `3,295` OASP pin operations, **`0` pinned blocks / `0` pinned contexts leaked** post-run; `26` lossless LIFO KV preemptions resumed cleanly without drops.

### Transparent Engineering Audit of the 127-Task A/B

1. **Terminal-Bench 2.1 (`87` tasks) — Overflow & DP-Routing Fixes Verified:**
   - All `6` trials that previously hit `>79,744`-token overflow crashes in `20261209` (`count-dataset-tokens`, `install-windows-3.11`, `make-mips-interpreter`, `path-tracing`, `path-tracing-reverse`, `schemelike-metacircular-eval`) ran with **`0` overflow crashes** in Native OASP v2; both passable tasks (`count-dataset-tokens` in `343.3 s`, `schemelike-metacircular-eval` in `1,849.8 s`) **passed (`1.0`)**.
   - Overall TB2.1 pass rate rose to **`53/87` (`60.92%`)** vs. **`49/87` (`56.32%`)** on Matched OpenAI HTTP (**`+4.60 pp`**, `W/L/T = 12/8/66`; on the 86 clean paired tasks excluding OpenAI's `bn-fit-modify` `apt-get` failure: **`53/86` `61.63%` vs. `49/86` `56.98%`**), while cutting wall-clock by **`1.18×`** (`-40m 16s`), LLM calls by **`-11.2%`**, and output tokens by **`-36.0%`**.
   - Token-weighted TB2.1 cache hit improved `+3.25 pp` over pre-fix OASP (`80.45% → 83.70%`) following the fits-first DP routing fix.
2. **AlgoTune `algo20` (`20` tasks) — Speedup & Distribution Nuance:**
   - Native OASP v2 completed `20/20` scored (`0` errors, vs. `1 VerifierTimeoutError` on OpenAI) in **`2h 22m 31s`** vs. **`5h 16m 06s`** (**`2.22×` faster wall-clock**, **`2.10×` faster avg agent**, **`-43.6%` LLM calls**, **`-53.8%` output tokens**, **`97.69%` vs. `97.15%` weighted cache hit**).
   - Mean speedup rose **`+44.9%`** (`3.882×` vs. `2.678×` all-20; `3.882×` vs. `2.819×` scored), driven by breakthrough speedups on `matrix-sqrt` (**`39.541×`** vs. `0.0×`) and `graph-isomorphism` (**`27.795×`** vs. `11.928×`). Note the bimodal variance: OpenAI HTTP achieved `>= 1.0×` on more tasks (`13/20` vs. `9/20`, clipped HMean `1.283×` vs. `1.215×`, GMean `1.634×` vs. `1.585×`, `W/L/T = 3/8/8`).
3. **Frontier-CS `fcs20` (`20` tasks, `N=2`) — Heavy-Context Throughput Advantage:**
   - Under the `1,800 s` per-task cap, Native OASP v2 processed **`+69.0%` more prompt tokens** (`38.42M` vs. `22.73M`) at **`97.14%` weighted / `97.61%` median cache hit** (vs. `94.96%` / `95.82%` OpenAI), raising mean score **`+27.4%`** (`0.2248` vs. `0.1765` all-20; `0.2367` vs. `0.1961` scored), lifting nonzero tasks from **`8/20` → `12/20`** (`W/L/T = 6/4/8`), and converting `frontier-cs-120` (`0.5942`), `frontier-cs-14` (`0.1890`), and `frontier-cs-243` (`0.2646`) from `0.0` timeouts into positive scores.

### Raw Per-Trial Reference CSVs

- **Full 127-Task Matched A/B (`20261210-1925` + matched TB2.1 `20261209-1602`):**
  - **Terminal-Bench 2.1 (`87`):** [tb21_native_oasp_v2_low_20261210.csv](tb21_native_oasp_v2_low_20261210.csv) · [tb21_openai_matched_low_20261209.csv](tb21_openai_matched_low_20261209.csv)
  - **AlgoTune `algo20` (`20`):** [algo20_native_oasp_v2_low_20261210.csv](algo20_native_oasp_v2_low_20261210.csv) · [algo20_openai_matched_low_20261210.csv](algo20_openai_matched_low_20261210.csv)
  - **Frontier-CS `fcs20` (`20`):** [fcs20_native_oasp_v2_low_20261210.csv](fcs20_native_oasp_v2_low_20261210.csv) · [fcs20_openai_matched_low_20261210.csv](fcs20_openai_matched_low_20261210.csv)
- **Historical Baselines:**
  - **Dec 9 Pre-Fix Native OASP TB2.1 (`20261209-1602`):** [tb21_native_oasp_low_20261209.csv](tb21_native_oasp_low_20261209.csv)
  - **Dec 7 Pre-Native OASP 3-Stage Baseline (`20261207-0256`):** [tb21_low_20261207.csv](tb21_low_20261207.csv) · [algo20_low_20261207.csv](algo20_low_20261207.csv) · [fcs20_low_20261207.csv](fcs20_low_20261207.csv)

---

### Detailed Per-Task Comparison: AlgoTune `algo20` (`20261210-1925`)

| Task | OpenAI HTTP Speedup | **Native OASP v2 Speedup** | LLM Calls (OA / OASP) | Cache Hit (OA / OASP) | Agent Time (OA / OASP) | Status (OA / OASP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `matrix-sqrt` | `0.0000×` | **`39.5410×`** | 12 / 23 | 93.72% / **97.30%** | 126.4 s / 216.2 s | ok / ok |
| `graph-isomorphism` | `11.9284×` | **`27.7946×`** | 23 / **12** | 95.41% / **95.65%** | 681.0 s / **290.9 s** | ok / ok |
| `l0-pruning` | **`4.1009×`** | `2.7915×` | 68 / **7** | 97.60% / 95.67% | 367.6 s / **45.9 s** | ok / ok |
| `spectral-clustering` | **`3.9711×`** | `1.8215×` | 90 / **27** | 96.13% / **96.43%** | 1844.1 s / **265.7 s** | ok / ok |
| `cholesky-factorization` | `1.1406×` | **`1.4552×`** | 12 / **9** | 96.04% / 95.40% | 46.5 s / 83.5 s | ok / ok |
| `optimal-advertising` | `1.2365×` | `1.2313×` | 5 / 10 | 91.70% / **94.94%** | 46.9 s / 245.4 s | ok / ok |
| `fft-convolution` | `1.0000×` | `1.0000×` | 7 / **6** | 95.00% / 94.36% | 42.5 s / **31.3 s** | ok / ok |
| `matrix-exponential` | `1.0000×` | `1.0000×` | 128 / **51** | 97.18% / **98.52%** | 1491.1 s / **466.1 s** | ok / ok |
| `ode-nbodyproblem` | `1.0000×` | `1.0000×` | 26 / **14** | 95.43% / 95.14% | 385.7 s / **343.4 s** | ok / ok |
| `affine-transform-2d` | **`1.0000×`** | `0.0000×` | 88 / 53 | 97.84% / **98.07%** | 847.0 s / 490.2 s | ok / ok |
| `battery-scheduling` | **`22.3065×`** | `0.0000×` | 23 / 56 | 96.02% / **98.40%** | 221.1 s / 855.0 s | ok / ok |
| `btsp` | `0.0000×` | `0.0000×` | 14 / 29 | 95.13% / **96.42%** | 201.7 s / 290.4 s | ok / ok |
| `communicability` | **`2.8009×`** | `0.0000×` | 8 / 10 | 94.46% / **95.27%** | 39.5 s / 109.2 s | ok / ok |
| `count-riemann-zeta-zeros` | `0.0000×` | `0.0000×` | 8 / 8 | 94.42% / 94.11% | 2330.4 s / **39.0 s** | ok / ok |
| `cumulative-simpson-multid` | `0.0000×` | `0.0000×` | 19 / 13 | 93.74% / **95.57%** | 137.9 s / 137.9 s | ok / ok |
| `elementwise-integration` | `0.0000×` | `0.0000×` | 171 / 12 | 98.27% / 95.31% | 2475.8 s / **64.3 s** | ok / ok |
| `polynomial-real` | **`1.0000×`** | `0.0000×` | 54 / 36 | 97.23% / **97.59%** | 414.3 s / 721.0 s | ok / ok |
| `rocket-landing-optimization` | *(verifier TO)* | `0.0000×` | 65 / 18 | 96.70% / 95.88% | 520.9 s / 229.3 s | VerifierTimeoutError / ok |
| `sparse-eigenvectors-complex` | `0.0000×` | `0.0000×` | 25 / 25 | 95.82% / **96.55%** | 630.8 s / 321.0 s | ok / ok |
| `unit-simplex-projection` | **`1.0782×`** | `0.0000×` | 4 / 60 | 95.52% / **98.86%** | 19.1 s / 873.3 s | ok / ok |

### Detailed Per-Task Comparison: Frontier-CS `fcs20` (`20261210-1925`)

| Problem | OpenAI HTTP Score | **Native OASP v2 Score** | LLM Calls (OA / OASP) | Cache Hit (OA / OASP) | Agent Time (OA / OASP) | Status (OA / OASP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frontier-cs-175` | `0.5848` | **`0.6050`** | 62 / 72 | 97.62% / **97.68%** | 673.4 s / 1137.9 s | ok / ok |
| `frontier-cs-187` | `0.4629` | **`0.6001`** | 31 / 70 | 96.21% / **98.53%** | 859.2 s / 1800.2 s | ok / AgentTimeoutError |
| `frontier-cs-120` | `0.0000` | **`0.5942`** | 9 / 36 | 93.17% / **98.01%** | 1800.1 s / **1185.5 s** | AgentTimeoutError / **ok** |
| `frontier-cs-249` | **`0.5555`** | `0.5303` | 59 / 37 | 97.56% / 95.92% | 1516.5 s / **1429.7 s** | ok / ok |
| `frontier-cs-5` | `0.3573` | **`0.4334`** | 93 / 50 | 98.11% / 94.37% | 1800.1 s / **1262.9 s** | AgentTimeoutError / **ok** |
| `frontier-cs-6` | **`0.5333`** | `0.4133` | 56 / 26 | 86.07% / **95.06%** | 1746.9 s / 1800.2 s | ok / AgentTimeoutError |
| `frontier-cs-50` | **`0.4189`** | `0.4109` | 54 / 66 | 97.72% / 97.70% | 1256.1 s / 1800.1 s | ok / AgentTimeoutError |
| `frontier-cs-85` | `0.3000` | `0.3000` | 18 / 18 | 95.69% / 95.11% | 930.6 s / **567.2 s** | ok / ok |
| `frontier-cs-243` | `0.0000` | **`0.2646`** | 33 / 45 | 95.95% / **97.74%** | 1800.2 s / 1800.2 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-14` | `0.0000` | **`0.1890`** | 10 / 26 | 94.04% / **98.46%** | 1800.2 s / **1130.6 s** | AgentTimeoutError / **ok** |
| `frontier-cs-183` | **`0.3174`** | `0.1548` | 46 / 72 | 97.19% / **97.92%** | 732.3 s / 1800.2 s | ok / AgentTimeoutError |
| `frontier-cs-151` | *(verifier TO)* | **`0.0011`** | 75 / 28 | 96.41% / **98.07%** | 1354.4 s / **506.6 s** | VerifierTimeoutError / **ok** |
| `frontier-cs-11` | `0.0000` | `0.0000` | 19 / 73 | 94.85% / **96.88%** | 1800.4 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-113` | `0.0000` | `0.0000` | 38 / 72 | 94.00% / **97.71%** | 1800.4 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-145` | `0.0000` | `0.0000` | 73 / 62 | 91.60% / **96.93%** | 1800.2 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-158` | *(timeout)* | *(timeout)* | 86 / 42 | 96.45% / 96.15% | 1800.1 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-25` | `0.0000` | `0.0000` | 13 / 19 | 91.20% / **97.54%** | 1800.2 s / 1800.2 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-27` | `0.0000` | `0.0000` | 7 / 1 | 95.43% / **98.86%** | 1800.1 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-54` | `0.0000` | `0.0000` | 5 / 7 | 94.21% / **97.42%** | 1800.1 s / 1800.2 s | AgentTimeoutError / AgentTimeoutError |
| `frontier-cs-68` | `0.0000` | `0.0000` | 1 / 9 | 98.74% / 96.09% | 1800.2 s / 1800.1 s | AgentTimeoutError / AgentTimeoutError |

### Detailed Summary Breakdown: Terminal-Bench 2.1 (`87` Tasks, Native OASP v2 `20261210-1925`)

- **Passed (`53/87`, `60.92%`):** `break-filter-js-from-html`, `build-pmars`, `build-pov-ray`, `cancel-async-tasks`, `chess-best-move`, `circuit-fibsqrt`, `cobol-modernization`, `compile-compcert`, `constraints-scheduling`, `count-dataset-tokens`, `custom-memory-heap-crash`, `distribution-search`, `extract-elf`, `feal-differential-cryptanalysis`, `feal-linear-cryptanalysis`, `financial-document-processor`, `fix-code-vulnerability`, `fix-git`, `fix-ocaml-gc`, `git-leak-recovery`, `git-multibranch`, `headless-terminal`, `hf-model-inference`, `kv-store-grpc`, `llm-inference-batching-scheduler`, `log-summary-date-ranges`, `mcmc-sampling-stan`, `merge-diff-arc-agi-task`, `modernize-scientific-stack`, `mteb-retrieve`, `multi-source-data-merger`, `nginx-request-logging`, `openssl-selfsigned-cert`, `overfull-hbox`, `password-recovery`, `polyglot-c-py`, `portfolio-optimization`, `prove-plus-comm`, `pypi-server`, `pytorch-model-cli`, `pytorch-model-recovery`, `query-optimize`, `regex-log`, `reshard-c4-data`, `sam-cell-seg`, `schemelike-metacircular-eval`, `sparql-university`, `sqlite-db-truncate`, `torch-pipeline-parallelism`, `torch-tensor-parallelism`, `vulnerable-secret`, `winning-avg-corewars`, `write-compressor`
- **Failed (`34/87`, `11` agent timeouts, `0` context-overflow crashes):** `adaptive-rejection-sampler` (AgentTimeoutError), `bn-fit-modify`, `build-cython-ext`, `caffe-cifar-10`, `code-from-image` (AgentTimeoutError), `configure-git-webserver`, `crack-7z-hash`, `db-wal-recovery`, `dna-assembly`, `dna-insert`, `extract-moves-from-video` (AgentTimeoutError), `filter-js-from-html`, `gcode-to-text`, `gpt2-codegolf` (AgentTimeoutError), `install-windows-3.11` (AgentTimeoutError), `large-scale-text-editing`, `largest-eigenval` (AgentTimeoutError), `mailman`, `make-doom-for-mips` (AgentTimeoutError), `make-mips-interpreter` (AgentTimeoutError), `model-extraction-relu-logits`, `mteb-leaderboard`, `path-tracing`, `path-tracing-reverse` (AgentTimeoutError), `polyglot-rust-c` (AgentTimeoutError), `protein-assembly`, `raman-fitting`, `regex-chess`, `rstan-to-pystan`, `sanitize-git-repo`, `sqlite-with-gcov`, `train-fasttext`, `tune-mjcf`, `video-processing`

---

## 3. Native Engine-Level OASP Micro & Concurrency A/B Benchmarks

`dsv41-ascend-serve` implements native engine-level OASP endpoints (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`): physical HBM KV-block pinning inside `PrefixBlockManager` (capped at 75% HBM with automatic active-OOM yield), zero-decode prefill-only warmup (`1.39 ms` cached fast-path), deep-prefix + sticky-DP routing, and delta continuation preserving DeepSeek-V4.1 interleaved `reasoning_content` across tool turns. Raw JSON artifacts: [octos_ab/](octos_ab/).

### A. Long-Context Multi-Tenant KV-Eviction Pressure (`tool_wait` + Background KV Churn)

Controlled deterministic A/B ([scripts/bench_oasp_kv_pressure.py](../../scripts/bench_oasp_kv_pressure.py), [oasp_kv_pressure_30k_ab.json](octos_ab/oasp_kv_pressure_30k_ab.json)): `2` coding agents (`~30.4K` tokens each across `DP2`, `temperature=0.0`, matched `reasoning_effort="low"`) execute `4` turns separated by `tool_wait` waves of `8 × 22K`-token stateless background requests (`176K` total churn > `79.7K`/DP physical KV capacity).

| Metric (Resumed Turns 2–4 after KV Churn) | `ominix-api` OpenAI HTTP (`/v1/chat/completions`) | **`ominix-api` Native OASP WS (`/v1/oasp/ws` + HBM Pin)** | **Native OASP Gain** |
| :--- | :---: | :---: | :---: |
| **Resumed TTFT (p50 / mean)** | `5,092.5 ms` / `5,101.6 ms` | **`118.5 ms` / `118.7 ms`** | **`42.98×` faster TTFT** |
| **Resumed Turn Latency (mean)** | `5,792.2 ms` | **`672.0 ms`** | **`8.62×` faster turn** |
| **KV Cache Retention** | `0.00%` (evicted by churn) | **`99.43%`** (`238` SWA blocks/DP pinned untouched) | **`+99.43 pp`** |
| **Resumed Client→GW Wire** | `412.9 KB` | **`2.6 KB`** | **`158.8×` smaller (`-99.4%`)** |
| **Post-`ctx.drop` KV Residency** | — | **`0` pinned / `623/623` free on DP0 & DP1** | **Zero leaks** |

### B. Real `octos 2.1.0` Concurrency Sweep (`C=1, 4, 8, 16`, Native OASP WS vs. Matched OpenAI HTTP)

Self-contained `taskflow` coding suite ([scripts/bench_octos.py](../../scripts/bench_octos.py), stdlib `unittest` verification, matched `effort=low`; `8` tasks at `C=1/4/8`, `16` concurrent tasks at `C=16`):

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

---

## 4. Historical Evolution: TB2.1 (`20261207` → `20261209` → `20261210`) & Pre-Native 3-Stage Baseline

### TB2.1 Progression Across OASP Iterations (`87` Tasks, `N=4`, `EFFORT=low`)

| Metric | Dec 7 Pre-Native OASP (`20261207-0256`) | Matched OpenAI HTTP (`20261209-1602`) | Dec 9 Native OASP v1 (`20261209-1602`) | **Dec 10 Native OASP v2** (`20261210-1925`) |
| :--- | :---: | :---: | :---: | :---: |
| **Pass rate (all 87 non-qemu)** | `50/87` (`57.47%`) | `49/87` (`56.32%`) | `51/87` (`58.62%`) | **`53/87` (`60.92%`)** |
| **Total wall clock (`N=4`)** | `4h 30m 51s` | `4h 19m 58s` | `3h 23m 53s`⁴ | **`3h 39m 42s`** (`1.18×` vs OA) |
| **Median trial / agent time** | `433.1 s` / `357.8 s` | `380.5 s` / `335.7 s` | `220.1 s` / `181.0 s`⁴ | **`367.9 s` / `326.6 s`** (`541.0 s` avg) |
| **Total LLM calls** | `2,126` | `2,321` | `1,835`⁴ | **`2,061`** (`-11.2%` vs OA) |
| **Total output tokens** | `2.66M` | `3.31M` | `2.04M`⁴ | **`2.12M`** (`-36.0%` vs OA) |
| **Weighted / median cache hit** | `82.76%` / `89.98%` | `90.06%` / `93.77%` | `80.45%`⁵ / `94.44%` | **`83.70%` / `93.43%`** |
| **Context-overflow crashes** | `0` | `0` | `6`⁴ | **`0`** |
| **Harbor agent timeouts** | `15` | `17` | `9`⁴ | **`11`** (`-35%` vs OA) |
| **Infra / setup errors** | `0` | `1` (`bn-fit-modify` apt-get) | `0` | **`0`** |

- ⁴ In `20261209-1602` Native OASP v1, retaining unbounded historical `reasoning_content` pushed `6` long trials past `max_model_len=79,744`, exiting early (`~29.6 min` shaved off wall time and costing `2` passable tasks). Fixed across `OminiX-ds4f-ascend`, `OminiX-API`, `oasp-sdk-rs`, and `octos` (PR `#4174`): Native OASP v2 (`20261210-1925`) ran with **`0` overflow crashes** and recovered both passable tasks (`51/87 → 53/87`).
- ⁵ In `20261209-1602`, same-DP collisions on shared `8,448`-token prefixes caused eviction ping-pong (`80.45%` weighted hit). Fixed via fits-first DP routing in `scheduler.rs` (`select_target_dp`), lifting weighted hit to `83.70%` on TB2.1 and `97.69%` / `97.14%` on Algo20 / FCS20.

### Dec 7 Pre-Native OASP 3-Stage Baseline (`20261207-0256`, `15h 15m 12s`)

| Stage | Suite | Trials | Concurrency | Wall Runtime | Headline Score | LLM Calls | Input Tokens | Cached % | Output Tokens | Median Task | Timeouts | Backend Errors |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1/3** | **Terminal-Bench 2.1** | 87 / 87 | `N=4` | `4h 30m 51s` | `50/87` (`57.47%`), mean `0.575` | 2,126 | 46,895,410 | 82.8% | 2,655,684 | 357.8 s | 15 | **0** |
| **2/3** | **AlgoTune `algo20`** | 20 / 20 | `N=1` | `6h 26m 24s` | Mean `2.658×` (`11/20` `>=1×`, clipped HMean `1.229×`, GMean `1.551×`, max `21.57×`) | 974 | 31,940,126 | 97.8% | 1,079,929 | 524.9 s | 1 | **0** |
| **3/3** | **Frontier-CS `fcs20`** | 20 / 20 | `N=2` | `4h 17m 42s` | Mean `0.2333` (`23.33/100`), `11/20` non-zero (max `0.603`) | 593 | 13,810,314 | 89.0% | 2,326,074 | 1742.0 s | 10 | **0** |
| **Total** | **3-Stage Baseline** | **127 / 127** | — | **`15h 15m 12s`** | All 127 trials scored cleanly (`98.97%` APC, `3.423 tok/step` DSpark) | **3,693** | **92,645,850** | **88.9%** | **6,061,687** | — | 26 | **0** |

---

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
