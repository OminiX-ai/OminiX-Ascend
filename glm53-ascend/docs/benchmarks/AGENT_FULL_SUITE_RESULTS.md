# GLM-5.3 (753B) Full Coding Agent Suite & 3-Way OASP Group Race Benchmark Results

> **Hardware:** Single-node **8× Huawei Ascend 910B1** (`64 GiB` HBM/card, CANN `9.3.0`, `HCCL_DETERMINISTIC=true`).
> **Engine Stack:** `glm53-ascend-serve` (`--mode perf --spec-k 3`, `DP1/TP8/EP8`, `92,800`-token unified KV pool) behind `OminiX-API` Native OASP WebSocket gateway, driven by `octos 2.1.0` + Harbor `0.24`.

---

## 1. Full 127-Task Single-Agent Baseline Sweep (`20261213-0519`, `effort=low`, `T=0.0`)

All three canonical coding-agent benchmarks ran back-to-back in one continuous **`12h 37m 40s`** soak with **`0` infrastructure/backend errors** and **`0` leaked KV pins**.

| Stage | Suite | Completed | Wall Time | Score Summary | Timeouts | Infra Errors | Raw CSV |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **1/3** | **Terminal-Bench 2.1** (`N=4`) | `87 / 87` | `3h 56m 42s` | **`41 / 87` (`47.13%`)** | `15` | **0** | [tb21 CSV](glm53-perf-oasp-tb21-low-20261213-0519.csv) |
| **2/3** | **AlgoTune `algo20`** (`N=1`) | `20 / 20` | `4h 16m 12s` | **Mean `2.9127×`**, **`17 / 20` valid (`>=1×`)**, **`9 / 20` faster (`>1×`)**, Clipped HMean `1.2595×`, GMean `1.6220×`, Max **`21.00×`** | `1` | **0** | [algo20 CSV](glm53-perf-oasp-algo20-low-20261213-0519.csv) |
| **3/3** | **Frontier-CS `fcs20`** (`N=2`, `NO_WEB=1`) | `20 / 20` | `4h 24m 30s` | **`8 / 20` non-zero**, Mean **`0.1549`** (`0.1631` over 19 scored), Max **`0.5646`** | `15` | **0** | [fcs20 CSV](glm53-perf-oasp-fcs20-low-20261213-0519.csv) |

### Top Per-Task Highlights
- **AlgoTune `algo20` (`9/20` > `1.0×`):** `battery-scheduling` **`21.00×`**, `spectral-clustering` **`11.45×`**, `graph-isomorphism` **`8.45×`**, `l0-pruning` **`2.87×`**, `communicability` **`2.32×`**, `unit-simplex-projection` `1.10×`, `optimal-advertising` `1.04×`, `cholesky-factorization` `1.02×`, `sparse-eigenvectors-complex` `1.0005×`.
- **Frontier-CS `fcs20` (`8/20` > `0`):** `fcs-175` **`0.5646`**, `fcs-27` **`0.5207`**, `fcs-187` **`0.4684`**, `fcs-5` **`0.4545`**, `fcs-50` **`0.3950`**, `fcs-183` **`0.3132`**, `fcs-85` **`0.3000`**, `fcs-151` **`0.2416`**.
  - **Root-cause note on the 9 Turn-2 timeouts (`fcs-6, 11, 14, 25, 54, 68, 120, 243, 249`):** On those 9 Olympiad competitive-programming tasks, GLM-5.3's Turn-2 CoT exceeded `default_max_tokens = 16,384` before closing `</think>`, returning an empty `MaxTokens` response that retried until the 30-min cap. On the 11 problems that did not hit that CoT cap, GLM-5.3 scored **`8 / 11` (`72.7%`) non-zero** with a mean of **`0.2817`**.

### Engine Telemetry (`12h 38m` Continuous Soak)
- **Prompt tokens:** `31,254,990` total / `28,994,176` APC cached (**`92.77%` token hit**; **`1,913 / 1,914` = `99.95%`** prefix query hit)
- **Decode tokens:** `1,879,947` across `713,303` Layer 78 MTP steps (**`2.633 tok/step`** at `K=3`)
- **KV health:** `16` lossless LIFO preemptions, `725 / 725` free KV blocks at end, **`0` leaked KV pins**, **`0` errors**

---

## 2. 3-Way OASP Group Race (`oasp.group.v1`) A/B Evaluation (`20261214-race3`)

### 2.1 Live Single-Turn `oasp.group.v1` Verification (`8× Ascend 910B1`)
- **`policy: "race"` (`grp_2`)**: `greedy-interactive` (`T=0.0, prio=200`) completed in `17.4 s` (`171.7 ms` TTFT, `400` tokens), emitting `group.satisfied` and aborting 2 concurrent stochastic siblings (`T=0.65`, `T=0.90`) mid-decode with `0` leaked slots and **`2.814 tok/step`** mixed greedy+stochastic MTP `K=3`.
- **`policy: "all"` + `straggler_boost`**: live-promoted the trailing branch to **`priority: 210`** via `POST /v1/oasp/reprioritize`.
- **5.4K Shared-Prefix 3-Way Fan-Out (`T=0.0 / 0.65 / 0.90`, `ctx.fork(warm="eager")`)**: all 3 racers achieved **`98.8%` shared KV cache hit** (`5,376 / 5,444` tokens) and completed concurrently in **`1.57–1.61 s`**.

### 2.2 Full Multi-Turn Harbor 3-Way Race (`12` Hard Tasks × `3` Racers = `36` Docker Trials)

Portfolio per task bound under one unsealed `policy: "all"` OASP group (`OASP_GROUP_ID`, `OASP_TEMPERATURE`, `OASP_SEED`, `OASP_SCHEDULE_CLASS`, `OASP_PRIORITY`):
1. **Racer A (`fast-greedy` / `jit-compiled` / `fast-baseline`)**: `effort=low`, `T=0.0`, `seed=11`, `class=interactive`, `priority=200`
2. **Racer B (`shared-explorer` / `vectorized-scipy` / `stochastic-opt`)**: `effort=low`, `T=0.65–0.70`, `seed=42`, `class=agent`, `priority=128` *(100% KV prefix shared with Racer A)*
3. **Racer C (`deep-reasoner` / `deep-algorithmic` / `deep-planner`)**: `effort=high`, `T=0.35`, `seed=99`, `class=agent`, `priority=128`

| Suite / Policy | Task | Baseline (`low, T=0.0`) | 3-Way OASP Race | Winner | Wall Time | Group Turns (Done / Cancelled) | Receipt |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **TB2.1** (`first-pass`) | `bn-fit-modify` | `0.0` | **`1.0` PASS** | **`deep-reasoner`** (`high/T=0.35`) | `220.6 s` | `33` / **`1`** | [tb21 race](tb21-race-20261214-race3.json) |
| **TB2.1** (`first-pass`) | `build-cython-ext` | `0.0` | **`1.0` PASS** | **`fast-greedy`** (`low/T=0.0`) | `571.6 s` | `138` / **`1`** | [tb21 race](tb21-race-20261214-race3.json) |
| **TB2.1** (`first-pass`) | `cancel-async-tasks` | `0.0` | **`1.0` PASS** | **`fast-greedy`** (`low/T=0.0`) | `836.7 s` | `73` / **`2`** | [tb21 race](tb21-race-20261214-race3.json) |
| **TB2.1** (`first-pass`) | `count-dataset-tokens` | `0.0` | **`1.0` PASS** | **`fast-greedy`** (`low/T=0.0`) | `106.1 s` | `12` / **`1`** | [tb21 race](tb21-race-20261214-race3.json) |
| **TB2.1** (`first-pass`) | `financial-document-processor` | `0.0` | **`1.0` PASS** | **`shared-explorer`** (`low/T=0.65`) | `188.9 s` | `40` / `0` | [tb21 race](tb21-race-20261214-race3.json) |
| **Algo20** (`best-score`, 15m cap) | `fft-convolution` | `1.0×` | `1.0×` | `jit-compiled` | `972.3 s` | `38` / `0` | [algo20 race](algo20-race-20261214-race3.json) |
| **Algo20** (`best-score`, 15m cap) | `elementwise-integration` | `1.0×` | `1.0×` | `vectorized-scipy` | `975.5 s` | `49` / `1` | [algo20 race](algo20-race-20261214-race3.json) |
| **Algo20** (`best-score`, 15m cap) | `matrix-sqrt` | `1.0×` | `1.0×` | `jit-compiled` | `2806.5 s` | `61` / `0` | [algo20 race](algo20-race-20261214-race3.json) |
| **Algo20** (`best-score`, 15m cap) | `ode-nbodyproblem` | `0.0×` | `0.0×` (15m cap) | — | `972.7 s` | `57` / `3` | [algo20 race](algo20-race-20261214-race3.json) |
| **FCS20** (`best-score`, 15m cap) | `fcs-11`, `fcs-14`, `fcs-6` | `0.00` (×3) | `0.00` (×3, 15m cap) | — | `938–940 s` | `16` / `7` | [fcs20 race](fcs20-race-20261214-race3.json) |

### 36-Trial Harbor Race Engine Telemetry (`2h 55m` Continuous)
- **Prompt tokens:** `8,624,107` total / `8,203,776` APC cached (**`95.13%` token hit**; **`688 / 697` = `98.71%`** query hit)
- **Decode tokens:** `472,712` across `174,179` MTP steps (**`2.711 tok/step`** mixed greedy + stochastic `K=3`)
- **OASP group aborts & KV health:** **`16` mid-flight `group.cancel` aborts**, **`0` KV preemptions**, `725 / 725` free KV blocks at end, **`0` leaked pins**, **`0` errors**

### Engineering Lessons from the Race A/B
1. **Terminal-Bench 2.1 (`0/5 → 5/5`)**: All three portfolio roles won at least one task (`deep-reasoner` solved `bn-fit-modify` where both `low` racers failed; `shared-explorer` finished `financial-document-processor` fastest; `fast-greedy` won 3 tasks and triggered instant `group.cancel` on losing NPU decodes).
2. **Frontier-CS**: Even at `T=0.70`, GLM-5.3's Olympiad CoT can exceed `16,384` output tokens before `</think>`. For FCS racing, pair a **`thinking=disabled` (`effort=none`) fast-baseline racer** (writes & verifies a working solution in `<60 s`) alongside **`max_tokens = 32,768`** thinking racers.
3. **AlgoTune**: Keep per-racer budgets at `30–60 min` and run CPU timing verification **sequentially** after parallel NPU search completes so concurrent CPU verifiers never contend on host cores.
