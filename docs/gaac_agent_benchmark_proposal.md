# Proposal to GAAC (Grand Agentic AI Challenge): Adopting the OminiX Unified Agent Test Suite for the Agent & Foundation Evaluation Tracks

**Submitted to:** Grand Agentic AI Challenge (GAAC / 智能体大奖赛) Organizing Committee · GOSIM & Open Agentic Industry Consortium (OAIC) (`https://gaac.gosim.org/`)  
**Submitted by:** OminiX-AI & Octos Open-Source Benchmark Contributors  
**Public Proposal Website:** `https://www.ominix.ai/gaac/` (EN) · `https://www.ominix.ai/gaac/zh/` (中文)  
**Open-Source Repositories:** [`OminiX-Ascend`](https://github.com/OminiX-ai/OminiX-Ascend) · [`OminiX-API`](https://github.com/OminiX-ai/OminiX-API) · [`OminiX-Agent-Report`](https://github.com/OminiX-ai/OminiX-Agent-Report) · [`octos-org/benchmark`](https://github.com/octos-org/benchmark) · [`octos-org/octos`](https://github.com/octos-org/octos) · [`SemiAnalysisAI/agentx-harness`](https://github.com/SemiAnalysisAI/agentx-harness)

---

## 1. Executive Summary

The **Grand Agentic AI Challenge (GAAC)** (`gaac.gosim.org`) sets a high bar for evaluating real-world agentic systems: **168 hours per team, two phases, 100 formal points (Phase 1: 25 pts + Phase 2: 3 × 25 pts across Editable PPT, Financial Analysis, and Deep Research) plus up to +20 optional points for reusable platform optimization (Engineering Agentic Systems)**.

While Phase 2 defines clear enterprise deliverable acceptance criteria for PPTX, XLSX, and Deep Research artifacts, the **agent-engineering and serving foundation track**—covering **Phase 1's 25-point Foundation & Engineering exam**, **Phase 2's Technical Perspective** (planning, tool calling, state/KV reuse, recovery, token efficiency, cost per qualified task), and **the +20-point ASE Platform Optimization bonus**—requires a battle-tested, vendor-neutral, open-source, reproducible **Agent Test Suite** that cannot be gamed by synthetic single-turn benchmarks or web-search leakage.

We propose that GAAC adopt the **OminiX Unified Agent Test Suite**—a five-pillar, open-source evaluation harness already proven across **2,500+ real agent trials** on both **NVIDIA H200 (CUDA/SGLang)** and **8× Huawei Ascend 910B1 (Pure-Rust CANN 9.3 & vLLM-Ascend)** across **DeepSeek-V4.1-Flash (492 GiB)** and **GLM-5.3 (753B)**:

1. **AgentX Long-Context Session Replay** (`SemiAnalysisAI/agentx-harness`, 256K traces) — realistic multi-turn coding-agent replay (`16–64` concurrent sessions, `~83K` median context) for inference concurrency and scheduler verification.
2. **OASP KV-Eviction Pressure & State Harness** (`bench_oasp_kv_pressure.py`) — deterministic multi-tenant `tool_wait` + `176K` KV-churn benchmark verifying KV retention, pinning, isolation, cancellation, and zero-leak release.
3. **Octos Multi-Agent Concurrency Suite** (`bench_octos.py`) — 8 self-contained offline Python engineering tasks (`C=1..16`), stdlib `unittest`-verified, enforcing *Quality before Efficiency* in 2–5 minutes.
4. **Harbor 3-Stage Autonomous Coding Agent Suite** (`octos-org/benchmark`) — Docker-isolated real-world tasks spanning **Terminal-Bench 2.1** (87 tasks), **AlgoTune `algo20`** (20 optimization tasks), and **Frontier-CS `fcs20`** (20 algorithmic problems, offline/`NO_WEB=1`).
5. **Automated Audit, Evidence & Anti-Trap Verification Layer** — paired bootstrap 95% CIs, append-only trajectory ledgers, unified token/cost accounting, offline allowlist isolation, and automated cheat/regression detectors proven against **9 real measurement traps**.

---

## 2. Direct 1-to-1 Alignment with GAAC's Official Rubric

GAAC's published assessment framework (`gaac.gosim.org/resources/`) defines exact scoring dimensions. Below is how the five pillars map directly onto every GAAC requirement without replacing Phase 2's three application deliverables:

### A. Phase 1 — Foundation & Engineering Capability (Hours 0–30 · 25 Formal Points)

| GAAC Phase 1 Criterion | Proposed Points | Test Module(s) Used | Automated Pass / Scoring Evidence |
| :--- | :---: | :--- | :--- |
| **1. Rebuild & Deploy** (`系统重建与部署`) | 4 pts | Clean-env build + `bench_octos.py` (`C=1`, smoke) | Reproducible fresh bring-up by independent reviewer + `8/8` offline `unittest` pass |
| **2. Inference & Concurrency** (`推理服务与并发能力`) | 5 pts | **AgentX** 256K replay (`16/48` sessions) + **Octos** (`C=8/16`) | Sustained throughput, p90/p99 TTFT, graceful quota & stream cancellation, `0` backend errors |
| **3. KV & State Management** (`KV 与状态管理`) | 5 pts | **OASP KV-Eviction Pressure** (`2 × 30K` + `176K` churn) | Prefix retention under churn, state save/restore, cross-tenant isolation, **`0` leaked blocks** post-`ctx.drop` |
| **4. Inference & Scheduling Optimization** (`推理与调度优化`) | 4 pts | **AgentX** controlled A/B (e.g., FCFS vs SJF vs prefix-aware) + **Octos** `C=4..16` | Measured delta in completed requests, TTFT tail, decode tok/s, and unit cost under identical seed & warmup |
| **5. Reliability & Recovery** (`可靠性与恢复`) | 4 pts | **Harbor TB2.1 Curated Gate (`tb20` / `image14`)** + fault injection | Clean recovery from tool errors, context-window compaction (`context_length_exceeded` / `-32022`), lossless KV preemption |
| **6. Evidence & Measurement** (`完整证据与资源计量`) | 3 pts | **Audit Toolkit** (`export_trials.py` + append-only JSONL + `/metrics`) | 100% reconciliation of tasks, LLM calls, tool invocations, cached vs uncached tokens, wall clock, and NPU/GPU telemetry |

### B. Phase 2 — Technical Perspective Inside Applications (Hours 30–168 · Technical Evaluation of 3 × 25 pts)

Per GAAC rules, *"Phase-one benchmark results do not substitute for application results."* In Phase 2, the **Audit & Telemetry Layer** wraps each team's sealed application run (PPTX / XLSX / Deep Research) to objectively measure:
- **Quality before Efficiency:** Only tasks passing independent artifact acceptance enter the efficiency ranking (6 pts/app).
- **Agent Execution Quality:** Tool-call validity, streaming responsiveness (zero silent tool-call idle timeouts), multi-turn reasoning continuity, and context-compaction stability.
- **Cost per Qualified Task:** Unified accounting of uncached input, cached input, output tokens, wall time, and accelerator utilization—preventing skewed comparisons from differing provider cache-hit definitions.

### C. Optional Bonus — Engineering Agentic Systems (+20 Points Max · ASE 6-Stage Lifecycle)

GAAC requires platform improvements to run in an **isolated copy under uniform offline quotas** with **real baseline-vs-improved evidence** and **independent verification** without double-counting single-artifact repairs.
- **Standardized A/B Protocol:** Teams run the **exact same sealed baseline vs. optimized platform** through **AgentX** (long-context serving), **OASP KV-Eviction Pressure** (KV/state engineering), and **Octos `C=8/16` + TB2.1 paired subset** (end-to-end agent quality & latency).
- **Statistical Rigor:** Paired per-task bootstrap 95% confidence intervals (`summarize.py`) prove whether a claimed platform optimization (e.g., KV pinning, speculative decoding, prefix-aware routing, kernel fusion, or agent loop improvements) delivers a statistically genuine gain across all 6 ASE stages (*Definition → Design → Construction → Verification → Release & Operation → Evolution & Retirement*).

---

## 3. The Five Pillars of the OminiX Unified Agent Test Suite

### Pillar 1: AgentX Long-Context Session Replay (`SemiAnalysisAI/agentx-harness`)
Synthetic prompt-length benchmarks fail to expose real agentic serving bottlenecks (high prefix reuse interleaved with sudden 20K+ fresh-read tool outputs and multi-turn KV growth). **AgentX** replays recorded multi-turn coding-agent sessions (256K variant, 8-minute measured window after warmup, median context ~83K tokens, 85–89% prefix hit).
- **Why GAAC needs it:** Our H200 SGLang trials ([OminiX-Agent-Report](https://github.com/OminiX-ai/OminiX-Agent-Report)) showed that scheduling policies that look promising on small contexts (e.g., *Shortest Prefill First* or *chunked interval 96*) **degraded real long-context AgentX throughput by 25–41%** (`411` FCFS vs `370` SJF vs `244` interval-96 at 16 sessions; `529` FCFS vs `399` SJF at 48 sessions). AgentX prevents GAAC teams from earning platform-optimization points for policies that fail under realistic 80K–256K multi-turn agent load.

### Pillar 2: OASP KV-Eviction Pressure & State Harness (`bench_oasp_kv_pressure.py`)
Tests Phase 1 #3 (*KV & State Management*) deterministically in ~2 minutes: `2` long-context coding agents (`~30.4K` tokens each) run 4 turns separated by `tool_wait` waves of `8 × 22K`-token stateless background churn (`176K` churn > physical KV pool).
- **Empirical baseline (8× Ascend 910B1, DeepSeek-V4.1-Flash):** Native HBM KV pinning preserved **`99.43%` vs. `0.00%`** cache hit under eviction pressure, achieving **`42.98×` faster resumed TTFT (`118.7 ms` vs. `5,101.6 ms`)**, **`8.62×` faster resumed turn latency**, **`158.8×` smaller wire payload (`2.6 KB` vs. `412.9 KB`)**, and **`0` leaked blocks** after `ctx.drop`.

### Pillar 3: Octos Concurrent Multi-Agent Coding Suite (`bench_octos.py`)
Eight self-contained, fully offline Python coding tasks (`taskflow`: feature additions, bug fixes, tests, docs) checked by deterministic stdlib `unittest` suites at `C=1, 4, 8, 16` concurrent autonomous agents.
- **Empirical baseline:**
  - **8× Ascend 910B1 · DeepSeek-V4.1-Flash (Pure-Rust CANN 9.3):** `16/16` pass at `C=16` (`79.47 s` wall, `717.5 tok/s`, `12.08 tasks/min`, `90.3%` cache hit); **`1.85×` faster wall** than `vLLM-Ascend` (`67.59 s` vs `125.08 s` at `C=8`).
  - **8× Ascend 910B1 · GLM-5.3 753B (Pure-Rust CANN 9.3, `MTP K=3`):** `8/8` (`100%`) pass at `C=8` (`145.6 s` wall, `91.3%` cache hit, `3.56 tok/step` MTP, `0` timeouts, `0` leaked pins).
  - **Real engineering value:** Running this 2-minute `C=8` test immediately caught a silent XML `<tool_call>` buffering pause that caused 40-second client stream timeouts on large `write_file` edits; switching to incremental streaming tool deltas lifted `C=8` pass rate from `75%` (7 timeouts) to `100%` (`0` timeouts).

### Pillar 4: Harbor 3-Stage Autonomous Coding Agent Suite (`octos-org/benchmark`)
Docker-isolated, Harbor 0.24 real-world tasks spanning three complementary difficulty profiles (runtable in full 127-trial form for post-event Testbed or curated 20-task subsets for 30-hour Phase 1):
- **Terminal-Bench 2.1 (`87` non-QEMU tasks, `N=4`):** Real Linux systems, debugging, compilers, networking, security, and scientific stacks. Verified on 8× Ascend 910B1 (`51/87` Native OASP, `51/80` clean paired vs `47/80` OpenAI, `1.275×` faster wall, `1.85×` faster median agent time, `0` backend errors across 2,000+ calls) and on the Harness Leaderboard (`75.5%` / 261 trials).
- **AlgoTune `algo20` (`20` tasks, `N=1`):** Scientific algorithm optimization scored by verified speedup over reference solvers (clipped HMean/GMean; `2.658×` mean / `21.57×` max on 8×910B1), paired with `algo_cache.py` anti-cheat detection.
- **Frontier-CS `fcs20` (`20` problems, `N=2`, `30m`/trial, `NO_WEB=1`):** Hard competitive algorithmic problems graded by official problem judges (`0–100`).

### Pillar 5: Automated Audit, Evidence & 9 Anti-Trap Safeguards
Across **2,500+ real agent trials**, our team documented and solved **9 concrete measurement traps** that silently invalidate agent competitions if not engineered out of the harness:

1. **Online Editorial & Test Leakage:** Agents fetch contest editorials/GitHub solutions when egress is unrestricted → Enforced via Harbor `network_mode="allowlist"` (`mk_offline.py`) + `OCTOS_HLB_NO_WEB=1`.
2. **CDN Host-Header Egress Bypass:** `curl --resolve pypi.org:443:<ip> -H "Host: ..."` bypasses TLS-SNI allowlists → Pre-install dependencies into frozen container images; block public CDN hosts.
3. **Answer-Caching Exploits (AlgoTune):** Solvers that memoize repeated verifier calls score up to `65,000×` → Automated AST/runtime detector (`algo_cache.py`) flags and clips cached solvers to `1.0×`.
4. **Upstream Apt/Setup Failures:** Transient archive outages masquerade as agent failures → Local mirror pinning + `export_trials.py` cleanly separates infra setup failures from agent scores.
5. **Quota/HTTP-402 Silent Zero-Call Fails:** Exhausted API balances look like failed tasks → Automated `quota_hits.py` audit gate before scoring.
6. **Build-Cache Identity Collisions:** Shared build directories produce identical binaries across A/B arms → Mandatory SHA-256 binary provenance (`OCTOS_BIN_SHA`) logged on every trial.
7. **Container CPU-Count Judge Rejections:** High vCPU counts trigger multithreaded solutions killed by single-process judges → Standardized container CPU/memory quotas.
8. **Incompatible Provider Cache Accounting:** Comparing uncached tokens across different cache-hit definitions skews cost → Unified token ledger + fixed reference pricing + paired bootstrap 95% CIs (`summarize.py`).
9. **Silent Tool-Call Buffering & Context Overflow Cascades:** Non-streaming tool parsers trip client idle timeouts under concurrency; non-standard 400 errors break client context compaction → Enforced via streaming tool-call deltas + OpenAI/OASP standard `context_length_exceeded` (`-32022`) compliance checks.

---

## 4. Recommended Deployment Blueprint for GAAC

| GAAC Window | Recommended Suite Configuration | Est. Runtime | Purpose |
| :--- | :--- | :---: | :--- |
| **Pre-Event Qualification & Sandbox Dry Run** | `bench_octos.py` (`C=1, 8`) + `bench_oasp_kv_pressure.py` | ~10 min | Verify team container rebuild, streaming tool calls, KV zero-leak, and telemetry export |
| **Phase 1 Formal Exam (Hours 0–30 · 25 pts)** | **AgentX** 256K (`16` & `48` sessions, 8m each) + **OASP KV Pressure** + **Octos** (`C=8, 16`) + **Curated TB2.1 (`tb20`)** (`N=4`) | ~90–120 min | Objective, fully automated, reproducible scoring of all 6 Phase 1 criteria |
| **Phase 2 Technical & Evidence Layer (Hours 30–168)** | Append-only audit ledger + OASP/Prometheus collector wrapping PPTX / XLSX / Deep Research | Continuous | Unified token/cost/latency/recovery evidence for Technical Perspective & 4-pt Evidence rubric |
| **Optional Platform Bonus (+20 pts · Isolated Copy)** | Sealed Baseline vs. Optimized paired A/B on **AgentX** + **OASP KV Pressure** + **Octos `C=8/16`** + **TB2.1 paired subset** | ~2–3 hours | Verifies genuine, reusable ASE platform gains with 95% bootstrap CIs (zero double-counting) |
| **Post-Event Open Testbed (Days 0–90)** | Full **127-trial 3-Stage Harbor Suite** (`TB2.1` 87 + `Algo20` + `FCS20`) + **AgentX 256K** across NVIDIA, Ascend, & Apple Silicon | ~12–15 hours | Continuous cross-hardware, cross-engine public leaderboard & OAIC reference packages |

---

## 5. Commitments & 90-Day Co-Development Plan (Aligned with GAAC Ecosystem)

We offer to contribute the complete harness, scripts, container recipes, and reference baselines to GAAC under permissive open-source licenses, aligned directly with GAAC's published 90-day post-event roadmap:

- **Days 0–30 (Pre-Event Integration & Freeze):** Package a single-command `gaac-agent-bench` runner combining AgentX, OASP KV Pressure, Octos `C=1..16`, and offline Harbor TB2.1/Algo20/FCS20; freeze Docker images and publish reference scores across CUDA (H200/SGLang) and Ascend 910B1 (`OminiX-Ascend` / `vLLM-Ascend`).
- **Days 31–60 (First-Edition Execution & Independent Audit):** Support the 5 selected GAAC teams with dry-run validation, maintain independent verification scripts, and publish full paired CSV/JSON evidence packages.
- **Days 61–90 (GAAC Open Testbed & OAIC Specification Input):** Transition the suite into the permanent **GAAC / OAIC Open Testbed**, feeding empirical findings into the *Agentic Software Engineering Industry White Paper* and open session-protocol specifications (OASP).
