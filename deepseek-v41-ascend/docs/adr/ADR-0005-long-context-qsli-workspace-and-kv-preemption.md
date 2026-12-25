# ADR-0005: Production Agent Long-Context Stability — QSLI Dirty-Workspace Fix, Lossless KV-OOM Preemption & Multi-NPU Fail-Fast

- **Status:** Accepted & Production-Verified (15h 15m continuous full-suite run, 18.69M tokens, 0 errors)
- **Date:** 2026-12-07
- **Commits:** `OminiX-Ascend` `4fb846d`, `38a8771`, `132ad30` | `OminiX-ds4f-ascend` `a871dc8`, `04c037c`, `ee32364`

---

## 1. Context

Running multi-hour, high-context agentic coding benchmarks (Terminal-Bench 2.1, AlgoTune `algo20`, Frontier-CS `fcs20` via `octos` + `OminiX-API` OASP over 8× Ascend 910B1 `throughput` DP2/TP4/EP8) uncovered three distinct long-horizon production failure modes that never appear in short synthetic `C=1..64` benchmarks:

1. **Large JSON request payloads (`>2 MiB`):** Multi-turn coding-agent conversations with tool outputs exceed Axum's default 2 MiB `DefaultBodyLimit`.
2. **KV-OOM dummy-step livelock & SSE disconnect leak:** When two concurrent long-context sequences on the same DP replica grew past physical KV capacity (`624` blocks/DP = `79,744` tokens), `build_step_batch` / `build_verify_batch` could silently emit all-dummy batches while disconnected HTTP clients held KV blocks until the next token emission, causing a zero-progress spin loop.
3. **CANN 9.3.0.P257 `QuantSparseLightningIndexer` AI Core Exception (`retCode=0x26`) on `>65,536`-token prompts:** On any chunked prefill crossing `65,536` tokens (`>512` blocks, `swa_bt_cols > 512`), Layer 24 (the first `QSLI` consumer layer) deterministically faulted on all 4 chips of the active DP group with `errcode:(0, 0x1000, 0)` ("The VEC instruction parameter is invalid", `vec error info: 0x96000004e5`). Because only one DP group errored while the peer DP group entered an EP8 HCCL collective, the server silently wedged while `/health` still returned `200 OK`.

---

## 2. Root-Cause Analysis & Decisions

### 2.1 Axum Request Body Limit (`server.rs`)
- Raised Axum `DefaultBodyLimit` to **128 MiB** (`128 * 1024 * 1024`) to accommodate full 128k-context agent transcripts without HTTP `413`.

### 2.2 Lossless LIFO KV Preemption, Exact `PrefixBlockManager`, & Immediate Disconnect Pruning (`kv_cache.rs`, `scheduler.rs`, `server.rs`)
- **Exact block accounting (`PrefixBlockManager`):** Added tracked `free_swa_count` / `free_c2_count` and deduplicated eviction queues so `free_*_blocks()` is exact and `O(1)`.
- **Immediate SSE disconnect reclamation:** `prune_disconnected()` runs every scheduler iteration across both `waiting` and `active` queues, immediately returning KV blocks and slots when clients cancel/disconnect (including during multi-chunk prefill).
- **Lossless LIFO recompute preemption (`ensure_active_kv_or_preempt`):** Before every step, verifies physical KV availability for all active sequences; under pressure, preempts the newest active sequence back to the front of `waiting` with all streaming/detok state preserved (re-using APC cached prefix chunks upon resume). If a single sequence alone reaches physical DP capacity, drops drafts first and cleanly terminates with `finish_reason="length"`.
- **Head-of-line rejection & zero-livelock guard:** Rejects single requests exceeding physical DP KV capacity immediately with an error instead of blocking `waiting`, and refuses to launch all-dummy NPU steps.
- **Accurate APC metrics under KV backpressure:** While `admit_blocked_by_kv` is set, skips redundant `admit_waiting()` / `match_prefix()` hashing on every decode step and rolls back `(prefix_cache_queries, prefix_cache_hits)` if admission fails allocation, unblocking immediately on any sequence retirement or front waiting-client disconnect.

### 2.3 CANN 9.3.0.P257 `QuantSparseLightningIndexer` Dirty-Workspace Fault (`cann/mod.rs`)
- Disassembly of `QuantSparseLightningIndexer_a4122f50dadbeb28e9e4c25d13488a6b.o` (`1124270594_mix_aiv` + CANN `msaicerr` `pc_corrector.py`) pinpointed exact faulting PC **`0x25b94` (`VMS4V2.f32 [X1], [X4], X9, X5`)** inside the split-K (`>512` blocks) cross-core Top-K merge epilogue reading from `args[18]` (`workspace`, `ws_size = 158.6 MiB = 16 MiB SysWorkspace + 141.8 MiB` merge scratch).
- Controlled A/B testing on a deterministic 15-second `66,743`-token live reproducer ruled out AclGraph capture (`DSV41_PRE_CAPTURE=0`), HCCL determinism (`HCCL_DETERMINISTIC=false`), `aux_stream` races (`ctx.join_aux()`), and metadata corruption — and proved **zeroing `ctx.workspace_ptr` asynchronously via `aclrtMemsetAsync` eliminates the fault 100% across all 4 QSLI layers (`24, 28, 32, 36`)**.
- **Zero decode-path and short-prefill overhead:** Performing `aclrtMemsetAsync(ws, ctx.workspace_cap, 0, len as usize, ctx.stream)` inside `ops::quant_sparse_lightning_indexer` **strictly on the eager split-K path (`!ctx.use_graph_arena && block_table.shape[1] > 512`, i.e., `>65,536` tokens)** eliminates both the `+8 ms/step` SDMA memset inside `long-qli` AclGraphs AND the `+326 ms` `C=8` eager-prefill TTFT regression on `<=65,536`-token prompts (restoring `C=1 TTFT = 64.9 ms`, `C=8 TTFT = 207.8 ms`, `663.5 agg_tok/s`), while keeping both `>65k` eager prefill (`68k–78.9k` tokens) and `>65k` `long-qli` AclGraph decode/verify 100% fault-free.

### 2.4 Multi-NPU Worker Fail-Fast (`model.rs`)
- In `worker_loop`, any `Err` returned from a rank step now logs `FATAL` and exits immediately (`std::process::exit(1)`), preventing partial-DP HCCL deadlocks where peer ranks block indefinitely while `/health` stays `200 OK`.

---

## 3. Verification & Full 3-Stage Agent Benchmark Validation

### Unit Tests & Byte-Exact Parity
- `cargo test --release --lib`: **`11/11` passed** (including `kv_oom_lifo_preemption_and_lossless_resume`, `single_seq_kv_capacity_terminates_cleanly_without_livelock`, `prune_disconnected_reclaims_waiting_and_active_kv_immediately`, `oversized_prompt_rejected_without_head_of_line_blocking`, and `kv_blocked_admit_does_not_inflate_prefix_cache_queries`).
- `dsv41-parity-check --byte-exact` (`throughput`): **`det(R1==R2)=6/6`**, **`spec(K5==K0)=6/6`**, **`long_ctx_qli_c2=172.2 tok/s`**, **`avg_K5_tps=189.3 tok/s`** (`0%` decode overhead).
- Live long-context stress (`throughput`, `max_model_len=79744`): `70.1k` (`gen=256`), `75.3k` (`gen=256`), `78.9k` (`gen=128`), and simultaneous dual-DP `69.0k + 69.6k` (`gen=128`) all passed with `0` errors.

### Full 3-Stage Harbor / Octos Agent Performance Suite (`STAMP=20261207-0256`, `EFFORT=low`)
Tested with `octos 2.1.0` (`505513520`) + `octoscode 0.4.0-rc.1` (`a506060a5`) over OASP (`ominix-api` → `dsv41-ascend-serve` `throughput` DP2/TP4/EP8):

| Stage | Benchmark Suite | Trials | Wall Runtime | Headline Result | Backend Errors |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **1/3** | **Terminal-Bench 2.1** (`N=4`) | 87 / 87 | `4h 30m 51s` | **`50/87` passed (`57.47%`)**, mean `0.575` | **0** |
| **2/3** | **AlgoTune `algo20`** (`N=1`) | 20 / 20 | `6h 26m 24s` | **Mean `2.658x`** (`11/20` valid `>=1x`, `5/20` faster; clipped HMean **`1.229x`**, GMean **`1.552x`**, max **`21.57x`**) | **0** |
| **3/3** | **Frontier-CS `fcs20`** (`N=2`) | 20 / 20 | `4h 17m 42s` | **Mean `0.2333` (`23.33/100`)**, `11/20` non-zero (max `0.603`) | **0** |
| **Total** | **3-Stage Full Suite** | **127 / 127** | **`15h 15m 12s`** | **`18,688,687` tokens served (`11.60M` prompt + `7.09M` gen), `98.97%` APC hit rate, `3.423 tok/step` DSpark accept, `14` lossless KV preemptions** | **0** |
