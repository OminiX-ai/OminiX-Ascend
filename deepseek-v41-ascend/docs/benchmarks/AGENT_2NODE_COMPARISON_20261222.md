# DeepSeek-V4.1-Flash-1214: 1-Node (8×910B1) vs. 2-Node (16×910B1 RoCE) — Full 127-Task Coding Agent & Micro-Benchmark Comparison (`20261222`)

Complete, reproducible comparison of **OminiX DS4F Ascend** (Pure-Rust CANN `9.3.0.P257`, zero Python, 100% byte-identical `HCCL_DETERMINISTIC=true`, on-the-fly Group-32 INT4 W4A16 ND repacking, DSpark MTP `K=5/4/3`) scaling **DeepSeek-V4.1-Flash-1214** from **1-Node 8× Ascend 910B1** (`throughput` `DP2/TP4/EP8`, `20261214-1930`) to **2-Node 16× Ascend 910B1** (`cluster-throughput` `DP2/TP8/EP16` over 200GbE RoCE HCCL + intra-node HCCS, `20261222-0936`) across all **127** coding-agent benchmark tasks (**Terminal-Bench 2.1**, **AlgoTune `algo20`**, **Frontier-CS `fcs20`**) plus controlled Round 2 concurrency and long-context micro-benchmarks.

---

## 1. Test Configuration & Provenance

| Component | 1-Node 8×910B1 Baseline (`20261214-1930`) | **2-Node 16×910B1 Cluster (`20261222-0936`)** |
| :--- | :--- | :--- |
| **Hardware** | 1× Atlas 800T A2 (`8×` Huawei Ascend 910B1, `64 GiB` HBM/card, `512 GiB` total HBM) | **2× Atlas 800T A2 (`16×` Huawei Ascend 910B1, `1,024 GiB` total HBM, `bms-910b-01` + `bms-910b-02` over RoCE)** |
| **Topology & Collectives** | `throughput`: `DP2 / TP4 / EP8` (all intra-node HCCS) | **`cluster-throughput`: `DP2 / TP8 / EP16`** (intra-node 392 GB/s HCCS `TP8` per server + cross-node RoCE `EP16`) |
| **CANN & Engine** | CANN `9.3.0.P257`, `dsv41-ascend-serve` (pure Rust, zero Python) | Same CANN `9.3.0.P257`, pure-Rust TCP rendezvous + RoCE HCCL `dsv41-ascend-serve` (`vision=true` in Stage 3) |
| **Model Weights** | Official `DeepSeek-V4.1-Flash-1214` (`FP8_E4M3` + `MXFP4` G32 W4A16, `188.8 GiB` CPU Engram) | **Exact same `DeepSeek-V4.1-Flash-1214` checkpoint**, LAN-synced on both nodes |
| **KV Capacity & `max_model_len`** | `864` blocks/DP (`110,592` tok/DP, `221,184` total), `max_model_len=110,464` | **`4,784` blocks/DP (`1,224,704` total) in Stages 1–2; `4,592` blocks/DP (`1,175,552` total, `5.31×`) with native Vision in Stage 3; `max_model_len=131,072` (`+18.7%`)** |
| **Determinism & Parity** | `det(R1==R2)=6/6`, `spec(K5==K0)=6/6`, `golden=5/5 EXACT` | **`det(R1==R2)=6/6`, `spec(K5==K0)=6/6`, `golden=5/5 EXACT`** (`cluster-throughput` `108.3 tok/s`, `cluster-dp4` `107.5 tok/s`) |
| **Agent Harness & Transport** | `octos 2.1.0` (`sha256: 13e360429bd3`), Harbor 0.24, Native OASP WS `/v1/oasp/ws`, `EFFORT=low` | **Exact same `octos 2.1.0` binary (`sha256: 13e360429bd3`)**, Harbor 0.24, Native OASP WS via `ms001` Tailscale forwarder (~189 ms RTT), `EFFORT=low` |
| **Run Window (UTC)** | `2026-12-14 19:29Z` → `2026-12-15 08:26Z` (`12h 57m 23s` across 3 stages) | `2026-12-22 09:36Z` → `2026-12-22 22:46Z` (**`13h 00m 40s`** active across 3 stages) |

---

## 2. Executive Summary — All 127 Matched Coding Agent Tasks (`1214` 1-Node vs. 2-Node)

| Suite | Cluster | Scored | Mean Score (All / Scored) | Nonzero (`>0`) | Paired `W/L/T` (2N vs 1N) | Wall-Clock | Median / Avg Agent | LLM Calls | Input Tokens (Weighted / Med Hit) | Output Tokens | Timeouts / Ctx Err / Backend Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TB2.1** (`87`, `N=4`) | 1-Node (`8×910B1`, `110.5K`) | `87/87` | `70.11%` / `70.11%` | `61` | — | `4h 45m 38s` | `418.4 s` / `690.3 s` | `1,654` | `50.89M` (`89.47%` / `94.18%`) | `1.57M` | `16` / `1` / `0` |
| **TB2.1** (`87`, `N=4`) | **2-Node (`16×910B1`, `131.1K`)** | **`87/87`** | `67.82%`¹ (`70.24%` clean 84) | `59`¹ | `9 / 11 / 67` (`9/10/65` clean 84) | **`4h 11m 52s`** (**`-33m 46s`, `1.13×`**) | **`302.0 s`** (**`-27.8%`**) / **`620.1 s`** | **`1,628`** | `51.64M` (**`96.75%`** **`+7.28 pp`** / **`95.62%`**) | `1.66M` | **`12`** (**`-25%`**) / **`0`** / `3`¹ |
| **Algo20** (`20`, `N=1`) | 1-Node (`8×910B1`, `110.5K`) | `20/20` | `5.252×` (`HMean 1.640×`, `GMean 2.468×`) | `18` (`14` `>1×`) | — | `3h 35m 15s` | `432.1 s` / `473.2 s` | `499` | `16.32M` (`97.09%` / `96.95%`) | `0.58M` | `0` / `0` / `0` |
| **Algo20** (`20`, `N=1`) | **2-Node (`16×910B1`, `131.1K`)** | **`20/20`** | **`5.856×`** (**`+11.5%`**, **`HMean 1.931×`**, **`GMean 3.088×`**) | `16` (**`15` `>1×`, `75%`**) | **`9 / 9 / 2`** | `3h 47m 38s` | `558.0 s` / `535.3 s` | `572` | `21.49M` (**`97.54%`** / **`97.21%`**) | `0.63M` | **`0`** / **`0`** / **`0`** |
| **FCS20** (`20`, `N=2`) | 1-Node (`8×910B1`, `110.5K`) | `19/20` | `0.1502` / `0.1581` | `7` | — | `4h 36m 30s` | `1795.2 s` / `1568.8 s` | `460` | `23.94M` (`97.82%` / `98.51%`) | `1.01M` | `10` / `2` / `0` |
| **FCS20** (`20`, `N=2`) | **2-Node (`16×910B1`, `131.1K`, `vision=true`)** | **`20/20`** | `0.1491` / `0.1491` | `7` | **`5 / 4 / 11`** | `5h 01m 10s` | `1800.1 s` / `1684.3 s` | `306` | `14.74M` (**`98.26%`** / `98.47%`) | `0.89M` | `17`² / **`0`** / **`0`** |
| **Total (`127` tasks)** | **1-Node → 2-Node (`16×910B1`)** | **`126 → 127`** | **Algo20 `+11.5%` (`+25.1%` GMean) · Clean TB2.1 parity** | `86 → 82` | **`23 / 24 / 80`** (**`23 / 23 / 78`** clean 124) | `12h 57m → 13h 01m` | **TB2.1 `-27.8%` med** | `2,613 → 2,506` | `91.15M → 87.87M` (**`93.03% → 97.20%`, `+4.17 pp`**) | `3.16M → 3.17M` | `26 → 29` TO · **`3 → 0` ctx err** · `3`¹ |

### Key Takeaways

1. **Zero KV Preemptions & Massive APC Cache Hit Leap (`+4.17 pp` suite-wide, `+7.28 pp` on TB2.1 `N=4`):**
   - Scaling to 2-node `DP2/TP8/EP16` expanded cluster HBM KV capacity by **`5.31×`–`5.54×`** (`221K → 1.18M–1.22M` tokens) and raised `max_model_len` to **`131,072`**.
   - Across all 127 trials, **server-side KV preemptions dropped from `14` → `0`**, **context-length overflow errors dropped from `3` → `0`** (`video-processing`, `frontier-cs-120`, `frontier-cs-113`), and token-weighted APC cache hit jumped from **`89.47% → 96.75%` (`+7.28 pp`)** on `N=4` TB2.1 (`93.03% → 97.20%` across all 127 tasks).
2. **Faster Wall-Clock & Fewer Timeouts Under Concurrency (TB2.1 `N=4`):**
   - Even through a ~189 ms Tailscale WAN relay (`thinker → ms001 → bms-910b-01`), TB2.1 completed **`33m 46s` faster** (`4h 45m 38s → 4h 11m 52s`, `1.13×`), cut **median agent runtime `-27.8%`** (`418.4 s → 302.0 s`), and reduced **`AgentTimeoutError` by `-25%`** (`16 → 12`).
3. **New AlgoTune `algo20` Record (`5.856×` Mean, `3.088×` GMean, `75%` `>1×` Speedup Rate):**
   - Faster single-user `TP8` prefill/decode (`+25%` tok/s, `1.34×` long-context prefill) enabled deeper optimization loops within budget (`499 → 572` LLM calls, `0` timeouts, `0` errors), lifting mean speedup **`+11.5%`** (`5.252× → 5.856×`), clipped HMean **`+17.7%`** (`1.640× → 1.931×`), and clipped GMean **`+25.1%`** (`2.468× → 3.088×`).
4. **Full Parity Across Clean Tasks & Vision-Enabled Production Serving:**
   - Excluding the 3 TB2.1 tasks interrupted by the `13:40:53Z` RoPE boundary restart (audited in §3 below), paired outcomes across the remaining **124 clean tasks** are **`23 W / 23 L / 78 T`** (exact accuracy parity), confirming zero numerical degradation across cross-node RoCE EP16 and live native Vision (`VisionEncoder` loaded on Node 0 Device 0 throughout all 20 FCS20 tasks with `0` errors).

---

## 3. Transparent Forensic Audit: TB2.1 Restart Window (`13:40:53Z`–`13:46:38Z`)

During Stage 1/3 (TB2.1), after `4h 04m` of error-free serving (`84/87` tasks already completed with `0` backend errors), a long-context sequence hit exact position `131,072` during DSpark speculative verification (`pos..pos+K+1`) on the pre-fix binary whose RoPE table was allocated to exact `131,072` rows:

```text
2026-12-22T13:40:53.516Z ERROR deepseek_v41_ascend::model: FATAL: NPU local_rank=0..7 failed during worker step:
  [AIV Block 5/12] [ASSERT] gather_v3_base.h:137: CheckIdxValue:
  Assertion '(0 <= val && val < this->gxSize_)' failed. Index 131072 out of range[0 131072)!
```

- **Root Cause & Fix:** Because 2-node KV capacity (`>587K` tok/DP) exceeded `128K` for the first time, sequences could reach `max_model_len = 131,072` and DSpark verification probed `pos + 1..K` past `131,071`. `dsv41-ascend-serve` immediately exited (preventing partial-DP HCCL deadlock), was patched with `RopeTables::build(..., 131_072 + 128)`, rebuilt, and restarted cleanly (`13:43:57Z` boot, `13:44:53Z` ready, pre-captured and live by `13:46:38Z`).
- **Complete Overlap Audit (All 87 TB2.1 Trials Checked):** Exactly **3 trials** overlapped `13:40:50Z`–`13:46:45Z`, and they are the **only 3 trials out of all 127 tasks** with any backend/WebSocket error:

| Task | Active Window (UTC) | Progress Before `13:40:53Z` | Failure Mode Logged in `octos.stderr.log` | 1-Node Result | 2-Node Result | Impact Assessment |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `winning-avg-corewars` | `13:08:51Z → 13:43:30Z` | `59` calls, `3.43M` in (`99.13%` hit), `86,961` out; entered iter 60 (`124` msgs) at `13:37:11Z` | `13:42:11Z` `error decoding response body` → 6 retries failed (`127.0.0.1:8000/v1/oasp/chat`) → `octos_exit=1` at `13:43:30Z` | **`1.0`** (`48` calls, `1,148.5 s`) | `0.0` | **Direct false loss (`-1`):** actively iterating cleanly when killed mid-turn 60. |
| `video-processing` | `12:55:10Z → 13:44:37Z` | `64` calls, `1.81M` in (`97.92%` hit), `27,108` out; compacted at iter 54, entered iter 65 (`132` msgs) | `13:42:11Z` `error decoding response body` → `OASP connection closed` → `WebSocket Handshake not finished` → retry bucket exhausted at `13:44:37Z` (`octos_exit=1`) | `0.0` (110.5K ctx overflow) | `0.0` | **Interrupted mid-run:** had surpassed 1-node's 110.5K crash point cleanly; outcome unknown due to restart. |
| `train-fasttext` | `12:44:06Z → 13:43:45Z` | `27` calls, `382K` in (`96.67%` hit), `6,999` out; entered iter 28 (`19,787` tok est) at `13:42:06Z` | `13:42:11Z`–`13:43:43Z` all 6 retries hit `127.0.0.1:8000/v1/oasp/chat` during server rebuild → `octos_exit=1` at `13:43:45Z` | `0.0` (`3,600 s` timeout) | `0.0` | **Interrupted at 58m:** was already near its 60m timeout budget when restart occurred. |

- **Clean 84-Task TB2.1 Comparison:** Excluding those 3 restart-window trials, **1-Node = `60/84` (`71.43%`)** vs. **2-Node = `59/84` (`70.24%`)**, `W/L/T = 9 / 10 / 65` — within normal single-trial stochastic variance. Zero RoPE or backend errors occurred anywhere in the subsequent `8h 49m` across all 20 Algo20 and 20 FCS20 trials.

---

## 4. Server-Side 2-Node NPU Engine Telemetry

Three clean engine telemetry segments cover the full 127-task run (`0` KV preemptions, `0` leaked pinned blocks, `0` HCCL errors across all segments):

| Segment | Engine Config | KV Capacity (Cluster) | Steps | Prefill Tok | Gen Tok | APC Chunk Hit | DSpark Accept (`K=5`) | KV Preemptions | Engine Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: TB2.1 (`87` tasks)** | `DP2/TP8/EP16`, pre-RoPE-fix (`09:36Z–13:40Z`) | `4,784` blk/DP (`1,224,704` tok) | `224,554` | `3,335,091` | `2,875,662` | `65,921,536 / 66,395,904` (**`99.29%`**) | **`4.227 tok/step`** | **`0`** | `1` (`pos=131072` RoPE bug, fixed) |
| **Stage 2: Algo20 (`20` tasks)** | `DP2/TP8/EP16`, RoPE `+128` fix (`13:44Z–17:37Z`) | `4,784` blk/DP (`1,224,704` tok) | `163,607` | `534,240` | `632,715` | `21,009,152 / 21,149,440` (**`99.34%`**) | **`3.857 tok/step`** | **`0`** | **`0`** |
| **Stage 3: FCS20 (`20` tasks)³** | `DP2/TP8/EP16`, **`vision=true`** (`17:41Z–22:55Z`) | `4,592` blk/DP (`1,175,552` tok) | `259,103` | `1,413,281` | `2,740,837` | `16,953,856 / 17,076,992` (**`99.28%`**) | **`3.606 tok/step`** | **`0`** | **`0`** |

> ³ Note: The post-FCS20 `/metrics` snapshot (`22:55Z`, `8.5` min after FCS20 finished at `22:46:47Z`) also includes a small tail of interactive post-benchmark traffic (`oasp_warm=42`, `active_seqs=8`) from a Tailscale client; `dsv41_master.log` confirms **0 `ERROR` / 0 `WARN` / 0 `FATAL` / 0 preemptions** across the entire 5h 01m vision-enabled FCS20 run.

---

## 5. Detailed Per-Task Breakdown

### 5.1 Terminal-Bench 2.1 (`87` Tasks, `N=4`): Wins & Losses (`2-Node` vs. `1-Node`)

- **2-Node Wins (`9` tasks, `0.0 → 1.0`):**
  - `adaptive-rejection-sampler` (`900.1 s` TO → **`591.4 s`**, `3 → 10` calls)
  - `build-cython-ext` (`426.2 s` → `646.0 s`, `14 → 31` calls)
  - `db-wal-recovery` (`161.4 s` → **`87.7 s`**, `9 → 9` calls)
  - `mteb-leaderboard` (`740.6 s` → `1,660.0 s`, `44 → 96` calls)
  - `path-tracing-reverse` (`1,800.1 s` TO → **`1,136.2 s`**, `24 → 25` calls)
  - `regex-chess` (`3,600.1 s` TO → **`3,415.8 s`**, `3 → 22` calls)
  - `torch-tensor-parallelism` (`349.8 s` → `359.1 s`, `5 → 10` calls)
  - `tune-mjcf` (`155.6 s` → `153.5 s`, `6 → 10` calls)
  - `write-compressor` (`900.2 s` TO → **`420.8 s`**, `1 → 10` calls)
- **2-Node Losses (`11` tasks, `1.0 → 0.0`):**
  - **Restart-window casualty (`1`):** `winning-avg-corewars` (cut off mid-iteration 60 at `13:40:53Z`; see §3).
  - **Clean run stochastic diffs (`10`):** `chess-best-move`, `count-dataset-tokens` (TO), `dna-assembly`, `fix-ocaml-gc`, `largest-eigenval` (TO), `model-extraction-relu-logits` (TO after 1 call), `protein-assembly`, `sam-cell-seg`, `sparql-university`, `torch-pipeline-parallelism` (TO).

### 5.2 AlgoTune `algo20` (`20` Tasks, `N=1`): All 20 Paired Tasks (`W/L/T = 9 / 9 / 2`)

| Task | 1-Node (`1214`) Speedup | **2-Node (`1214`) Speedup** | Delta | LLM Calls (`1N → 2N`) | Cache Hit (`1N → 2N`) | Agent Time (`1N → 2N`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cumulative-simpson-multid` | **`29.0489×`** | `28.2687×` | `-0.78×` | `8 → 12` | `94.71% → 95.59%` | `196.9 s → 298.8 s` |
| `battery-scheduling` | **`21.6863×`** | `21.1970×` | `-0.49×` | `18 → 15` | `96.36% → 95.24%` | `229.9 s → 239.6 s` |
| `spectral-clustering` | `1.4374×` | **`16.0555×`** | **`+14.62×`** | `27 → 47` | `96.74% → 97.55%` | `391.8 s → 558.3 s` |
| `elementwise-integration` | `1.0000×` | **`11.3889×`** | **`+10.39×`** | `19 → 43` | `96.63% → 98.05%` | `264.3 s → 794.1 s` |
| `graph-isomorphism` | **`16.6616×`** | `7.7247×` | `-8.94×` | `26 → 26` | `97.07% → 98.01%` | `768.8 s → 903.1 s` |
| `btsp` | **`10.5487×`** | `7.6783×` | `-2.87×` | `27 → 43` | `97.30% → 97.94%` | `483.1 s → 906.2 s` |
| `count-riemann-zeta-zeros` | `0.0000×` | **`7.2941×`** | **`+7.29×`** | `41 → 45` | `97.64% → 97.64%` | `663.8 s → 833.9 s` |
| `rocket-landing-optimization` | `2.6212×` | **`4.8220×`** | **`+2.20×`** | `33 → 36` | `96.98% → 97.06%` | `637.8 s → 523.9 s` |
| `l0-pruning` | **`2.8731×`** | `2.6969×` | `-0.18×` | `3 → 4` | `94.96% → 91.41%` | `50.6 s → 96.8 s` |
| `communicability` | **`2.4334×`** | `2.1549×` | `-0.28×` | `7 → 8` | `93.59% → 95.05%` | `83.0 s → 97.6 s` |
| `matrix-exponential` | `1.0000×` | **`1.4843×`** | **`+0.48×`** | `38 → 35` | `97.89% → 97.66%` | `704.7 s → 552.2 s` |
| `unit-simplex-projection` | `1.4455×` | **`1.4508×`** | **`+0.01×`** | `15 → 10` | `96.31% → 95.49%` | `355.3 s → 235.3 s` |
| `cholesky-factorization` | `1.4374×` | **`1.4412×`** | **`+0.004×`** | `7 → 5` | `95.54% → 95.29%` | `106.0 s → 44.4 s` |
| `fft-convolution` | `1.0989×` | **`1.3008×`** | **`+0.20×`** | `16 → 27` | `96.27% → 97.50%` | `202.5 s → 557.7 s` |
| `sparse-eigenvectors-complex` | `1.0000×` | **`1.1609×`** | **`+0.16×`** | `31 → 51` | `97.11% → 98.15%` | `691.1 s → 689.8 s` |
| `matrix-sqrt` | `1.0000×` | `1.0000×` | `0.00×` | `25 → 37` | `97.04% → 97.35%` | `265.6 s → 629.2 s` |
| `affine-transform-2d` | **`7.3133×`** | `0.0000×` | `-7.31×` | `40 → 23` | `97.29% → 94.55%` | `472.5 s → 600.3 s` |
| `optimal-advertising` | **`1.4372×`** | `0.0000×` | `-1.44×` | `35 → 14` | `96.92% → 96.32%` | `873.3 s → 399.7 s` |
| `polynomial-real` | **`1.0046×`** | `0.0000×` | `-1.00×` | `39 → 56` | `97.34% → 98.33%` | `766.2 s → 950.0 s` |
| `ode-nbodyproblem` | `0.0000×` | `0.0000×` | `0.00×` | `44 → 35` | `97.23% → 96.90%` | `1,255.8 s → 794.8 s` |

### 5.3 Frontier-CS `fcs20` (`20` Tasks, `N=2`, Vision-Enabled Engine): All 20 Paired Tasks (`W/L/T = 5 / 4 / 11`)

| Problem | 1-Node (`1214`) Score | **2-Node (`1214`) Score** | LLM Calls (`1N → 2N`) | Cache Hit (`1N → 2N`) | Agent Time (`1N → 2N`) | 2-Node Diagnostic Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `frontier-cs-187` | `0.5401` | **`0.6001`** | `59 → 29` | `96.73% → 97.46%` | `1,496.8 s → 1,800.1 s` | **`+0.0600`**, `AgentTimeoutError` |
| `frontier-cs-175` | `0.5849` | `0.5849` | `56 → 36` | `98.91% → 98.48%` | `1,413.7 s → 1,800.2 s` | tie (`0.584857` vs `0.584851`), TO |
| `frontier-cs-151` | `0.3266` | **`0.5591`** | `59 → 41` | `98.62% → 98.59%` | `1,614.0 s → 1,800.1 s` | **`+0.2325`**, TO |
| `frontier-cs-50` | `0.0000` | **`0.4174`** | `37 → 15` | `98.29% → 97.53%` | `1,319.8 s → 1,800.1 s` | **`+0.4174`**, TO |
| `frontier-cs-158` | *(unscored)* | **`0.3330`** | `59 → 37` | `98.94% → 98.51%` | `1,800.2 s → 1,800.2 s` | **scored on 2N** (unscored on 1N), TO |
| `frontier-cs-183` | **`0.3160`** | `0.3143` | `24 → 26` | `98.39% → 98.39%` | `588.9 s → 1,800.2 s` | near-tie (`-0.0017`), TO |
| `frontier-cs-14` | `0.0000` | **`0.1724`** | `1 → 13` | `98.83% → 97.42%` | `1,800.7 s → 500.7 s` | **ok (broke out of 1N Turn-1 MaxTokens trap!)** |
| `frontier-cs-243` | **`0.4937`** | `0.0000` | `17 → 2` | `95.52% → 99.17%` | `1,800.1 s → 1,800.1 s` | ² `stream idle timeout after 1200s` on iter 3 |
| `frontier-cs-5` | **`0.4422`** | `0.0000` | `32 → 1` | `98.92% → 98.86%` | `1,790.3 s → 1,800.2 s` | ² Turn-2 `32K MaxTokens` empty-reply retry → TO |
| `frontier-cs-85` | **`0.3000`** | `0.0000` | `8 → 2` | `96.17% → 90.38%` | `356.6 s → 1,800.2 s` | ² Turn-3 `32K MaxTokens` empty-reply retry → TO |
| `frontier-cs-120` | `0.0000` (ctx err) | `0.0000` | `24 → 17` | `98.62% → 98.46%` | `1,656.3 s → 1,800.2 s` | **0 ctx overflow** (vs 1N `110496>110464`); 300s tool TO |
| `frontier-cs-113` | `0.0000` (ctx err) | `0.0000` | `26 → 12` | `94.54% → 96.34%` | `1,511.4 s → 1,221.3 s` | **0 ctx overflow** (vs 1N `110496>110464`); 3 tool TOs |
| `frontier-cs-11` | `0.0000` | `0.0000` | `25 → 20` | `94.94% → 97.75%` | `1,626.1 s → 1,800.2 s` | TO |
| `frontier-cs-145` | `0.0000` | `0.0000` | `17 → 42` | `95.69% → 98.92%` | `1,800.1 s → 1,361.6 s` | ok (empty response after 4 retries) |
| `frontier-cs-25` | `0.0000` | `0.0000` | `1 → 4` | `98.84% → 95.77%` | `1,800.2 s → 1,800.2 s` | TO |
| `frontier-cs-27` | `0.0000` | `0.0000` | `4 → 1` | `96.93% → 98.86%` | `1,800.1 s → 1,800.2 s` | ² Turn-2 `32K MaxTokens` empty-reply retry → TO |
| `frontier-cs-54` | `0.0000` | `0.0000` | `1 → 5` | `98.84% → 85.96%` | `1,800.1 s → 1,800.2 s` | ² `stream idle timeout after 1200s` → TO |
| `frontier-cs-6` | `0.0000` | `0.0000` | `8 → 1` | `97.34% → 98.85%` | `1,800.2 s → 1,800.1 s` | ² Turn-2 `32K MaxTokens` empty-reply retry → TO |
| `frontier-cs-68` | `0.0000` | `0.0000` | `1 → 1` | `98.84% → 98.84%` | `1,800.2 s → 1,800.1 s` | ² Turn-2 `32K MaxTokens` empty-reply retry → TO |
| `frontier-cs-249` | `0.0000` | `0.0000` | `1 → 1` | `98.84% → 98.84%` | `1,800.1 s → 1,800.1 s` | ² `stream idle timeout after 1200s` → TO |

> ² **FCS20 Harness Interaction Audit:** Just as on 1-node `1214`, `8` of the `17` FCS20 timeouts were caused by `octos 2.1.0` + `1214` exhausting the `32,768`-token `<think>` cap on Turn 1–3 (`frontier-cs-5, 6, 27, 68, 85`) or hitting the `1,200 s` stream-idle watchdog during unbroken reasoning (`frontier-cs-54, 243, 249`). Where the agent iterated past Turn 2, 2-node scored substantially higher (`+0.2325` on `151`, `+0.4174` on `50`, `+0.0600` on `187`, `0.3330` on `158`, `0.1724` in `501 s` on `14`), with `0` context-length errors (vs `2` on 1-node) and `0` backend errors.

---

## 6. Controlled 1-Node vs. 2-Node Hardware Micro-Benchmarks (Round 2, `bms-910b-01/02`)

Measured directly on `127.0.0.1:8000` (`dsv41-bench`, `max_tokens=256`, `effort=low`, `HCCL_DETERMINISTIC=true`, `HCCL_OP_EXPANSION_MODE=AIV`, zero WAN latency):

### 6.1 Shared-Prefix Concurrency Sweep (`~2,956` prompt tok, `94.7%` APC Hit)

| Concurrency | 1-Node `throughput` (`DP2/TP4/EP8`) | **2-Node `cluster-throughput` (`DP2/TP8/EP16`)** | **2-Node `cluster-dp4` (`DP4/TP4/EP16`)** | Speedup vs. 1-Node |
| :---: | :---: | :---: | :---: | :---: |
| **C=1** | `61.22 tok/s` (`62.93/u`, TTFT `129.1 ms`) | **`76.48 tok/s`** (**`78.49/u`**, TTFT **`98.6 ms`**) | `62.27 tok/s` (`63.72/u`, TTFT `108.9 ms`) | **`1.25×`** (`ct`) |
| **C=8** | `273.18 tok/s` (`43.75/u`, TTFT `389.9 ms`) | **`402.13 tok/s`** (**`55.51/u`**, TTFT **`299.6 ms`**) | `383.85 tok/s` (`54.96/u`, TTFT `298.9 ms`) | **`1.47×`** (`ct`) |
| **C=16** | `426.64 tok/s` (`31.93/u`, TTFT `506.9 ms`) | `554.55 tok/s` (`41.78/u`, TTFT `376.1 ms`) | **`584.63 tok/s`** (`42.11/u`, TTFT **`326.1 ms`**) | **`1.37×`** (`dp4`) |
| **C=32** | `667.42 tok/s` (`24.58/u`, TTFT `654.5 ms`) | **`903.30 tok/s`** (`32.69/u`, TTFT **`448.5 ms`**) | `864.25 tok/s` (`33.51/u`, TTFT `561.3 ms`) | **`1.35×`** (`ct`) |
| **C=64** | `1,153.72 tok/s` (`21.31/u`, TTFT `1,055.8 ms`) | `1,461.53 tok/s` (`27.20/u`, TTFT `769.1 ms`) | **`1,476.67 tok/s`** (**`29.40/u`**, TTFT **`754.8 ms`**) | **`1.28×`** (`dp4`) |
| **C=96** | *(exceeds 1N 64-seq cap)* | *(exceeds DP2 64-seq cap)* | **`2,171.11 tok/s`** (`27.95/u`, TTFT `843.7 ms`) | **`1.88×`** vs 1N peak |
| **C=128** | *(exceeds 1N 64-seq cap)* | *(exceeds DP2 64-seq cap)* | **`2,549.08 tok/s`** (`24.85/u`, TTFT `1,310.0 ms`) | **`2.21×`** vs 1N peak |

### 6.2 Long-Context Prefill & Decode (`~29.7K` and `~59.3K` Prompt Tokens, Zero APC)

| Workload | 1-Node `throughput` (`DP2/TP4/EP8`) | **2-Node `cluster-throughput` (`DP2/TP8/EP16`)** | **2-Node `cluster-dp4` (`zs1024`, `DP4/TP4/EP16`)** | Best Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **29.7K, C=1** | `4,451 tok/s` (TTFT `6.67 s`, `96.4 tok/s/u`) | **`6,041 tok/s`** (TTFT **`4.91 s`**, `101.6 tok/s/u`) | `3,438 tok/s` (TTFT `8.63 s`, `97.7 tok/s/u`) | **`1.36×` prefill (`ct`)** |
| **29.7K, C=4** | `9,034 tok/s` (TTFT avg `9.94 s`, `44.0 tok/s/u`) | `11,778 tok/s` (TTFT avg `7.55 s`, `52.5 tok/s/u`) | **`14,316 tok/s`** (TTFT avg `8.22 s`, **`85.1 tok/s/u`**) | **`1.58×` prefill / `1.94×` dec (`dp4`)** |
| **59.3K, C=1** | `4,484 tok/s` (TTFT `13.22 s`, `101.2 tok/s/u`) | **`6,014 tok/s`** (TTFT **`9.86 s`**, `103.6 tok/s/u`) | `3,441 tok/s` (TTFT `17.23 s`, `110.5 tok/s/u`) | **`1.34×` prefill (`ct`)** |
| **59.3K, C=4** | `9,183 tok/s` (TTFT avg `19.43 s`, `40.9 tok/s/u`) | `11,943 tok/s` (TTFT avg `14.80 s`, `48.0 tok/s/u`) | **`14,665 tok/s`** (TTFT avg `16.11 s`, **`84.3 tok/s/u`**) | **`1.60×` prefill / `2.06×` dec (`dp4`)** |

---

## 7. Raw Per-Trial Reference CSVs (`20261222-0936`)

- **Terminal-Bench 2.1 (`87`):** [tb21_1214_2node_native_oasp_low_20261222.csv](tb21_1214_2node_native_oasp_low_20261222.csv) (vs. 1-node [tb21_1214_native_oasp_low_20261214.csv](tb21_1214_native_oasp_low_20261214.csv))
- **AlgoTune `algo20` (`20`):** [algo20_1214_2node_native_oasp_low_20261222.csv](algo20_1214_2node_native_oasp_low_20261222.csv) (vs. 1-node [algo20_1214_native_oasp_low_20261214.csv](algo20_1214_native_oasp_low_20261214.csv))
- **Frontier-CS `fcs20` (`20`):** [fcs20_1214_2node_native_oasp_low_20261222.csv](fcs20_1214_2node_native_oasp_low_20261222.csv) (vs. 1-node [fcs20_1214_native_oasp_low_20261214.csv](fcs20_1214_native_oasp_low_20261214.csv))
