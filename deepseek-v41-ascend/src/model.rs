use crate::cann::{ops, AclGraph, AclRuntime, DType, DeviceCtx, HcclHandle, Tensor};
use crate::config::{ModelConfig, ParallelMode};
use crate::dspark::{
    run_rank_dspark_propose, store_dspark_context_kv, DsparkGraphManager, DsparkProposeBatch,
    DSPARK_ORI_TOPK,
};
use crate::engram::{EngramHasher, EngramTables, ENGRAM_OUT_DIM, ENGRAM_ROWS_PER_TOK};
use crate::kv_cache::{c2_source_slot, kv_source_slot, KvCachePool, KV_BLOCK_SIZE};
use crate::rope::RopeTables;
use crate::safetensors::SafeTensorsStore;
use crate::weights::{load_rank_weights, LayerWeights, RankWeights};
use anyhow::{Context, Result};
use half::bf16;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::time::Instant;

/// Static batch-size buckets captured as full 40-layer `AclGraph`s for decode/verify (`FULL_DECODE_ONLY`).
const DECODE_BUCKETS: [usize; 10] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
/// Fixed block-table width inside captured decode graphs (`1024 * 128 = 131,072` tokens = full 131K context!).
pub(crate) const MAX_GRAPH_BT_COLS: usize = 1024;
/// Maximum global EP8 tokens (`8 * t_local_ep`) for eager zero-sync AllGather+MoeInitRoutingV3+ReduceScatter MoE.
/// Captured decode/verify `AclGraph`s always use zero-sync directly; eager prefills above this threshold
/// use `AlltoAllV` so large chunks avoid 8x padded MoE work (17x faster TTFT!).
const ZEROSYNC_MOE_MAX_T_EP: usize = 128;

/// Pin each NPU worker thread to a dedicated core on its exact Kunpeng-920 PCIe NUMA node:
/// NPU 0,1 -> NUMA 0 (CPUs 0..24), NPU 2,3 -> NUMA 2 (CPUs 48..72),
/// NPU 4,5 -> NUMA 4 (CPUs 96..120), NPU 6,7 -> NUMA 6 (CPUs 144..168).
fn pin_worker_to_numa_core(rank: usize) {
    const NUMA_CORES: [usize; 8] = [0, 12, 48, 60, 96, 108, 144, 156];
    let core = NUMA_CORES[rank % 8];
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Input batch for ONE Data-Parallel replica (DP0 or DP1) on a single forward step.
#[derive(Clone, Debug)]
pub struct StepBatch {
    /// Input token IDs concatenated across all requests in this batch (`[T]`).
    pub token_ids: Vec<i32>,
    /// Absolute token positions (`[T]`).
    pub positions: Vec<i32>,
    /// 3 preceding token IDs `[t-3, t-2, t-1]` for Engram hashing (`-1` when before start or image).
    pub lookbacks: Vec<[i32; 3]>,
    /// Sequence slot IDs (`0..max_seqs`) for C2 compressor carry state (`[B]`).
    pub seq_slots: Vec<usize>,
    /// Prefix sum of query lengths (`[B + 1]`, starts at 0, ends at `T`).
    pub cu_seqlens_q: Vec<i32>,
    /// Total sequence lengths INCLUDING the tokens processed in this step (`[B]`).
    pub seq_lens: Vec<i32>,
    /// Physical SWA/C1 block tables per request (`[B]`, block_size = 128).
    pub swa_block_tables: Vec<Vec<i32>>,
    /// Physical C2 block tables per request (`[B]`, block_size = 128 compressed rows = 256 tokens).
    pub c2_block_tables: Vec<Vec<i32>>,
    /// Row indices in `0..T` for which to compute LM head logits (typically last token of each request).
    pub logit_token_indices: Vec<usize>,
    /// If > 0, return exact full-vocab top-K `(token_id, logprob)` pairs for each logit row.
    pub return_top_logprobs: usize,
    /// If true, also return full FP32 logits (`[M_out][vocab_size]`) for temperature/top-p sampling.
    pub return_full_logits: bool,
    /// True when this DP replica has no active work and runs a 1-token dummy step in lockstep for EP8.
    pub is_dummy: bool,
}

impl StepBatch {
    pub fn dummy() -> Self {
        Self {
            token_ids: vec![0],
            positions: vec![0],
            lookbacks: vec![[-1, -1, -1]],
            seq_slots: vec![0],
            cu_seqlens_q: vec![0, 1],
            seq_lens: vec![1],
            swa_block_tables: vec![vec![0]],
            c2_block_tables: vec![vec![0]],
            logit_token_indices: vec![0],
            return_top_logprobs: 0,
            return_full_logits: false,
            is_dummy: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StepOutput {
    /// Greedy argmax token ID for each requested row in `logit_token_indices`.
    pub greedy_tokens: Vec<i32>,
    /// Optional exact top-K `(token_id, logprob)` for each requested row.
    pub top_logprobs: Vec<Vec<(i32, f32)>>,
    /// Optional full-vocab FP32 logits (`[M_out][vocab_size]`).
    pub full_logits: Option<Vec<Vec<f32>>>,
    /// True if this step executed on the static `AclGraph` path (so `dspark_ctx_hidden` awaits commit).
    /// False if it ran on eager path (which already stores DSpark context KV inline!).
    pub ran_graphed: bool,
}

/// Precomputed per-DP-replica host metadata & CPU-gathered Engram tensors shared across all TP ranks in that DP group.
struct PreparedDpBatch {
    batch: StepBatch,
    t: usize,
    b: usize,
    max_q_len: i64,
    max_swa_seq_len: i64,
    max_c2_seq_len: i64,
    min_c2_seq_len: i64,
    swa_flat_slots: Vec<i32>,
    swa_bt_rect: Vec<i32>,
    swa_bt_cols: usize,
    c2_bt_rect: Vec<i32>,
    c2_bt_cols: usize,
    c2_seq_lens: Vec<i32>,
    c2_residual: Vec<i32>,
    /// C2 compressor pairs produced in this step (eager path):
    /// `(src0_from_carry, src0_idx, src1_row_idx, out_c2_flat_slot, source_rope_pos)`
    c2_pairs: Vec<(bool, i32, i32, i32, i32)>,
    /// C2 trailing even tokens to save into `c2_carry` (eager path): `(src_row_idx, dst_seq_slot)`
    c2_carries: Vec<(i32, i32)>,
    /// Engram CPU lookup buffers `[T * 6144]` BF16 for layers 1 (slot 0) and 14 (slot 1)
    engram_bufs: [Vec<bf16>; 2],
    /// Engram valid token mask `[T]` as F32 (1.0 valid, 0.0 masked)
    engram_mask_f32: Vec<f32>,
    /// Short-sequence fallback sparse indices `[T * 512]` I32 when `max_cmp <= 512` (unused when QLI runs)
    short_c2_indices: Option<Vec<i32>>,
    short_c1_indices: Option<Vec<i32>>,
}

fn prepare_dp_batch(
    batch: StepBatch,
    hasher: &EngramHasher,
    engram_tables: &EngramTables,
) -> PreparedDpBatch {
    let t = batch.token_ids.len();
    let b = batch.seq_lens.len();
    let mut max_q_len = 0i64;
    for i in 0..b {
        let ql = (batch.cu_seqlens_q[i + 1] - batch.cu_seqlens_q[i]) as i64;
        if ql > max_q_len {
            max_q_len = ql;
        }
    }
    let max_swa_seq_len = batch.seq_lens.iter().copied().max().unwrap_or(1) as i64;
    let c2_seq_lens: Vec<i32> = batch.seq_lens.iter().map(|&l| l / 2).collect();
    let c2_residual: Vec<i32> = batch.seq_lens.iter().map(|&l| l % 2).collect();
    let max_c2_seq_len = c2_seq_lens.iter().copied().max().unwrap_or(0) as i64;
    let min_c2_seq_len = c2_seq_lens.iter().copied().min().unwrap_or(0) as i64;

    let swa_bt_cols = batch
        .swa_block_tables
        .iter()
        .map(|v| v.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut swa_bt_rect = vec![0i32; b * swa_bt_cols];
    for (req_i, bt) in batch.swa_block_tables.iter().enumerate() {
        for (c, &bid) in bt.iter().enumerate() {
            swa_bt_rect[req_i * swa_bt_cols + c] = bid;
        }
    }

    let c2_bt_cols = batch
        .c2_block_tables
        .iter()
        .map(|v| v.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut c2_bt_rect = vec![0i32; b * c2_bt_cols];
    for (req_i, bt) in batch.c2_block_tables.iter().enumerate() {
        for (c, &bid) in bt.iter().enumerate() {
            c2_bt_rect[req_i * c2_bt_cols + c] = bid;
        }
    }

    let mut swa_flat_slots = vec![0i32; t];
    let mut c2_pairs = Vec::new();
    let mut c2_carries = Vec::new();

    for req_i in 0..b {
        let row_start = batch.cu_seqlens_q[req_i] as usize;
        let row_end = batch.cu_seqlens_q[req_i + 1] as usize;
        let seq_slot = batch.seq_slots[req_i] as i32;
        for row in row_start..row_end {
            let pos = batch.positions[row] as usize;
            if batch.is_dummy {
                swa_flat_slots[row] = 0;
                continue;
            }
            let swa_bid = batch.swa_block_tables[req_i][pos / KV_BLOCK_SIZE];
            swa_flat_slots[row] = swa_bid * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;

            if pos % 2 == 0 {
                if row + 1 < row_end {
                    let k = pos / 2;
                    let c2_bid = batch.c2_block_tables[req_i][k / KV_BLOCK_SIZE];
                    let out_slot = c2_bid * (KV_BLOCK_SIZE as i32) + (k % KV_BLOCK_SIZE) as i32;
                    c2_pairs.push((false, row as i32, (row + 1) as i32, out_slot, pos as i32));
                } else {
                    c2_carries.push((row as i32, seq_slot));
                }
            } else if row == row_start {
                // Odd token at start of chunk pairs with carry from previous even step!
                let k = pos / 2;
                let c2_bid = batch.c2_block_tables[req_i][k / KV_BLOCK_SIZE];
                let out_slot = c2_bid * (KV_BLOCK_SIZE as i32) + (k % KV_BLOCK_SIZE) as i32;
                c2_pairs.push((true, seq_slot, row as i32, out_slot, (pos - 1) as i32));
            }
        }
    }

    // Engram CPU lookup (once per DP replica, parallelized via rayon across Kunpeng cores!)
    let mut engram_bufs = [
        vec![bf16::ZERO; t * ENGRAM_OUT_DIM],
        vec![bf16::ZERO; t * ENGRAM_OUT_DIM],
    ];
    let mut engram_mask_f32 = vec![0.0f32; t];
    if !batch.is_dummy {
        let mut rows0 = vec![[0usize; ENGRAM_ROWS_PER_TOK]; t];
        let mut rows1 = vec![[0usize; ENGRAM_ROWS_PER_TOK]; t];
        for i in 0..t {
            let tid = batch.token_ids[i];
            let valid = tid >= 0
                && tid != hasher.image_token_id
                && tid != hasher.image_pad_token_id;
            if valid {
                engram_mask_f32[i] = 1.0;
                let cur = hasher.compress_token(tid);
                let lb = [
                    hasher.compress_token(batch.lookbacks[i][0]),
                    hasher.compress_token(batch.lookbacks[i][1]),
                    hasher.compress_token(batch.lookbacks[i][2]),
                ];
                hasher.hash_one(0, cur, lb, &mut rows0[i]);
                hasher.hash_one(1, cur, lb, &mut rows1[i]);
            }
        }
        engram_tables.lookup_batch_bf16(0, &rows0, &mut engram_bufs[0]);
        engram_tables.lookup_batch_bf16(1, &rows1, &mut engram_bufs[1]);
    }

    // For short sequences (<= 512 compressed entries), every visible compressed KV token fits in topk=512!
    let short_c2_indices = if max_c2_seq_len <= 512 {
        let mut idx = vec![-1i32; t * 512];
        for req_i in 0..b {
            let row_start = batch.cu_seqlens_q[req_i] as usize;
            let row_end = batch.cu_seqlens_q[req_i + 1] as usize;
            let max_avail = c2_seq_lens[req_i] as usize;
            for row in row_start..row_end {
                let pos = batch.positions[row] as usize;
                let vis = ((pos + 1) / 2).min(max_avail).min(512);
                let base = row * 512;
                for k in 0..vis {
                    idx[base + k] = k as i32;
                }
            }
        }
        Some(idx)
    } else {
        None
    };

    let short_c1_indices = if max_swa_seq_len <= 512 {
        let mut idx = vec![-1i32; t * 512];
        for req_i in 0..b {
            let row_start = batch.cu_seqlens_q[req_i] as usize;
            let row_end = batch.cu_seqlens_q[req_i + 1] as usize;
            let max_avail = batch.seq_lens[req_i] as usize;
            for row in row_start..row_end {
                let pos = batch.positions[row] as usize;
                let vis = (pos + 1).min(max_avail).min(512);
                let base = row * 512;
                for k in 0..vis {
                    idx[base + k] = k as i32;
                }
            }
        }
        Some(idx)
    } else {
        None
    };

    PreparedDpBatch {
        batch,
        t,
        b,
        max_q_len,
        max_swa_seq_len,
        max_c2_seq_len,
        min_c2_seq_len,
        swa_flat_slots,
        swa_bt_rect,
        swa_bt_cols,
        c2_bt_rect,
        c2_bt_cols,
        c2_seq_lens,
        c2_residual,
        c2_pairs,
        c2_carries,
        engram_bufs,
        engram_mask_f32,
        short_c2_indices,
        short_c1_indices,
    }
}

/// Shared lock-step synchronization mailbox across all 8 NPU worker threads in the same Rust process.
pub(crate) struct SharedSync {
    pub(crate) barrier_all: Barrier,
    /// Per-rank `[384]` routed expert counts exchanged in <2 µs in shared RAM (only for AlltoAllV fallback).
    ep_expert_counts: Mutex<[[i32; 384]; 8]>,
    /// Per-rank flag indicating whether an AclGraph capture is needed on this step.
    pub(crate) graph_capture_flags: Mutex<[bool; 8]>,
    /// One-time startup lock serializing CANN custom AICPU `.so` registration (`SMLA + QLI + QSLI`).
    aicpu_init_lock: Mutex<()>,
    /// Per-rank vocab-parallel logits/top-1 results collected at step end.
    logit_shards: Mutex<Vec<Option<LogitShardResult>>>,
    /// Per-DP-replica DSpark proposed draft tokens (`[dp_size][B][k_draft]`).
    pub(crate) dspark_draft_results: Mutex<Vec<Option<Vec<Vec<i32>>>>>,
    /// Per-DP flag recording whether the latest `forward_step` ran on the `AclGraph` path.
    step_ran_graphed: Mutex<bool>,
}

#[derive(Clone)]
struct LogitShardResult {
    vocab_start: usize,
    vocab_len: usize,
    greedy_vals: Vec<f32>,
    greedy_ids: Vec<i32>,
    full_logits: Option<Vec<f32>>, // [M_out * vocab_len]
}

enum WorkerCmd {
    Step {
        dp_batches: Vec<Arc<PreparedDpBatch>>,
    },
    DsparkPropose {
        dp_reqs: Vec<Arc<DsparkProposeBatch>>,
        b_cap: usize,
        k_draft: usize,
    },
    Shutdown,
}

struct CmdChannel {
    state: Mutex<(u64, Option<WorkerCmd>)>,
    cv: Condvar,
    done_state: Mutex<(u64, usize, Vec<Option<Result<()>>>)>,
    done_cv: Condvar,
}

/// Multi-card 8× Ascend 910B1 Pure-Rust DeepSeek-V4.1-Flash Engine.
/// Runs 8 persistent OS worker threads pinned to local PCIe NUMA cores, supporting both:
/// - `ParallelMode::Perf` (`DP1 / TP8 / EP8`)
/// - `ParallelMode::Throughput` (`DP2 / TP4 / EP8`)
pub struct DeepSeekV41Engine {
    pub cfg: Arc<ModelConfig>,
    pub mode: ParallelMode,
    pub load_mtp: bool,
    pub hasher: Arc<EngramHasher>,
    pub engram_tables: Arc<EngramTables>,
    pub num_kv_blocks: usize,
    pub max_seqs: usize,
    cmd: Arc<CmdChannel>,
    sync: Arc<SharedSync>,
    workers: Vec<std::thread::JoinHandle<()>>,
    _runtime: AclRuntime,
}

impl DeepSeekV41Engine {
    pub fn load(
        model_dir: &str,
        mode: ParallelMode,
        load_mtp: bool,
        max_kv_blocks_override: Option<usize>,
        max_seqs: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = Arc::new(ModelConfig::load(model_dir)?);
        let hasher = Arc::new(EngramHasher::build(
            model_dir,
            &cfg.text_config,
            cfg.image_token_id,
        )?);
        let engram_tables = Arc::new(EngramTables::open(model_dir, cfg.text_config.hidden_size)?);
        let runtime = AclRuntime::init()?;
        // Touch global rayon pool on the unpinned main thread first so all 192 Kunpeng cores
        // are available to parallel weight loading & Engram lookups!
        let _ = rayon::current_num_threads();
        let ndev = AclRuntime::device_count()? as usize;
        anyhow::ensure!(ndev >= 8, "Need 8 Ascend 910B1 NPUs, found {ndev}");

        let t_hccl = Instant::now();
        let ep_comms = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?;
        let tp_comms: Vec<HcclHandle> = match mode {
            ParallelMode::Perf => HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?,
            ParallelMode::Throughput => {
                let mut g0 = HcclHandle::init_all(&[0, 1, 2, 3])?;
                let mut g1 = HcclHandle::init_all(&[4, 5, 6, 7])?;
                g0.append(&mut g1);
                g0
            }
        };
        tracing::info!(
            "HCCL initialized in {:.2}s (mode={}, DP={} TP={} EP=8)",
            t_hccl.elapsed().as_secs_f64(),
            mode.name(),
            mode.dp_size(),
            mode.tp_size()
        );

        let store = Arc::new(SafeTensorsStore::open(model_dir)?);
        let cmd = Arc::new(CmdChannel {
            state: Mutex::new((0, None)),
            cv: Condvar::new(),
            done_state: Mutex::new((0, 0, (0..8).map(|_| None).collect())),
            done_cv: Condvar::new(),
        });
        let sync = Arc::new(SharedSync {
            barrier_all: Barrier::new(8),
            ep_expert_counts: Mutex::new([[0i32; 384]; 8]),
            graph_capture_flags: Mutex::new([false; 8]),
            aicpu_init_lock: Mutex::new(()),
            logit_shards: Mutex::new(vec![None; 8]),
            dspark_draft_results: Mutex::new(vec![None; mode.dp_size()]),
            step_ran_graphed: Mutex::new(false),
        });

        let init_done = Arc::new((Mutex::new(Vec::<Result<usize>>::new()), Condvar::new()));

        let mut workers = Vec::with_capacity(8);
        let ep_iter = ep_comms.into_iter();
        let tp_iter = tp_comms.into_iter();
        for (rank, (ep_comm, tp_comm)) in ep_iter.zip(tp_iter).enumerate() {
            let store_c = Arc::clone(&store);
            let cfg_c = Arc::clone(&cfg);
            let eng_c = Arc::clone(&engram_tables);
            let cmd_c = Arc::clone(&cmd);
            let sync_c = Arc::clone(&sync);
            let init_c = Arc::clone(&init_done);
            let handle = std::thread::Builder::new()
                .name(format!("dsv41-npu-{rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    let init_res = (|| -> Result<(DeviceCtx, RankWeights, RopeTables, KvCachePool)> {
                        // 256 MiB persistent workspace prevents workspace reallocation during AclGraph capture!
                        let mut ctx = DeviceCtx::new(rank as i32, 256 * 1024 * 1024)?;
                        let weights = load_rank_weights(
                            &store_c,
                            &cfg_c,
                            &eng_c,
                            mode,
                            rank,
                            load_mtp,
                            &mut ctx,
                        )?;
                        let rope = RopeTables::build(rank as i32, &cfg_c.text_config, 131_072)?;
                        ctx.init_arena(1536 * 1024 * 1024)?; // 1.5 GiB eager bump arena
                        ctx.init_graph_arena(256 * 1024 * 1024)?; // 256 MiB static AclGraph scratch arena
                        // Warm up BOTH HCCL communicators AND register all 3 custom AICPU metadata kernels
                        // (SMLA + QLI + QSLI share one `.so` that must register serially once per device!).
                        {
                            let _g = sync_c.aicpu_init_lock.lock().unwrap();
                            let cu_q = ctx.arena_from_slice(&[2], DType::I32, &[0i32, 1])?;
                            let sk_c2 = ctx.arena_from_slice(&[1], DType::I32, &[600i32])?;
                            let sk_c1 = ctx.arena_from_slice(&[1], DType::I32, &[1200i32])?;
                            let mut m_smla = ctx.arena_zeros(&[1024], DType::I32)?;
                            let mut m1 = ctx.arena_zeros(&[1024], DType::I32)?;
                            let mut m2 = ctx.arena_zeros(&[1024], DType::I32)?;
                            let mut m3 = ctx.arena_zeros(&[1024], DType::I32)?;
                            let n_lh = (cfg_c.text_config.num_attention_heads / mode.tp_size()) as i64;
                            ops::sparse_flash_mla_metadata(
                                &mut ctx, &cu_q, &sk_c1, None, None, n_lh, 512, 1, 1, 1200, 0, 0, 0, 4, 0, 127, 0, false, &mut m_smla,
                            )?;
                            ops::quant_lightning_indexer_v3_metadata(
                                &mut ctx, &cu_q, &sk_c2, None, 32, 128, 512, 1, 1, 600, 1, -1, -1, &mut m1,
                            )?;
                            ops::quant_lightning_indexer_v3_metadata(
                                &mut ctx, &cu_q, &sk_c1, None, 32, 128, 512, 1, 1, 1200, 1, 2048, 8, &mut m2,
                            )?;
                            ops::quant_sparse_lightning_indexer_metadata(
                                &mut ctx, &cu_q, &sk_c1, None, 32, 128, 512, 1, 1, 1200, 1, 8, &mut m3,
                            )?;
                            if load_mtp {
                                let cu_q6 = ctx.arena_from_slice(&[2], DType::I32, &[0i32, 6])?;
                                let res_c2 = ctx.arena_from_slice(&[1], DType::I32, &[0i32])?;
                                let otl = ctx.arena_from_slice(&[6, 1], DType::I32, &[6i32; 6])?;
                                ops::quant_lightning_indexer_v3_metadata(
                                    &mut ctx, &cu_q6, &sk_c2, Some(&res_c2), 64, 128, 512, 1, 6, 600, 2, -1, -1, &mut m1,
                                )?;
                                ops::sparse_flash_mla_metadata_dspark(
                                    &mut ctx, &cu_q6, &sk_c1, &otl, n_lh, 512, 1, 6, 1200, DSPARK_ORI_TOPK as i64, 127, &mut m_smla,
                                )?;
                            }
                            ctx.sync()?;
                            ctx.arena_reset_to(0);
                        }
                        sync_c.barrier_all.wait();
                        {
                            let s1 = ctx.arena_zeros(&[16], DType::BF16)?;
                            let r8 = ctx.arena_zeros(&[128], DType::BF16)?;
                            ep_comm.all_gather(s1.buf.ptr, r8.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            ep_comm.reduce_scatter_sum(r8.buf.ptr, s1.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            let rtp = ctx.arena_zeros(&[16 * (mode.tp_size() as i64)], DType::BF16)?;
                            tp_comm.all_gather(s1.buf.ptr, rtp.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            tp_comm.reduce_scatter_sum(rtp.buf.ptr, s1.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            ctx.sync()?;
                            ctx.arena_reset_to(0);
                        }
                        let (free_b, _) = ctx.mem_info()?;
                        let (rec_swa, rec_long) = KvCachePool::recommend_blocks(
                            free_b,
                            if load_mtp { 4 * 1024 * 1024 * 1024 } else { 3 * 1024 * 1024 * 1024 },
                            load_mtp,
                        );
                        let n_blocks = max_kv_blocks_override.unwrap_or((rec_swa.min(rec_long) / 64) * 64);
                        let kv = KvCachePool::allocate(
                            &ctx,
                            &cfg_c.text_config,
                            n_blocks,
                            n_blocks,
                            max_seqs,
                            load_mtp,
                        )?;
                        Ok((ctx, weights, rope, kv))
                    })();

                    let (mut ctx, weights, rope, mut kv) = match init_res {
                        Ok(tuple) => {
                            let nb = tuple.3.num_swa_blocks;
                            let mut g = init_c.0.lock().unwrap();
                            g.push(Ok(nb));
                            if g.len() == 8 {
                                init_c.1.notify_all();
                            }
                            tuple
                        }
                        Err(e) => {
                            let mut g = init_c.0.lock().unwrap();
                            g.push(Err(e));
                            if g.len() == 8 {
                                init_c.1.notify_all();
                            }
                            return;
                        }
                    };

                    worker_loop(
                        rank,
                        &cfg_c,
                        mode,
                        &mut ctx,
                        &weights,
                        &rope,
                        &mut kv,
                        &ep_comm,
                        &tp_comm,
                        &cmd_c,
                        &sync_c,
                    );
                })?;
            workers.push(handle);
        }

        // Wait for all 8 NPU workers to finish loading weights + KV cache!
        let mut num_kv_blocks = usize::MAX;
        {
            let mut g = init_done.0.lock().unwrap();
            while g.len() < 8 {
                g = init_done.1.wait(g).unwrap();
            }
            for r in g.drain(..) {
                let nb = r?;
                num_kv_blocks = num_kv_blocks.min(nb);
            }
        }
        store.drop_non_engram_shards();
        tracing::info!(
            "DeepSeekV41Engine ready in {:.2}s | KV blocks/DP={} ({} tokens/DP)",
            t0.elapsed().as_secs_f64(),
            num_kv_blocks,
            num_kv_blocks * KV_BLOCK_SIZE
        );

        Ok(Self {
            cfg,
            mode,
            load_mtp,
            hasher,
            engram_tables,
            num_kv_blocks,
            max_seqs,
            cmd,
            sync,
            workers,
            _runtime: runtime,
        })
    }

    /// Execute one synchronous forward step across all DP replicas (`len == mode.dp_size()`).
    pub fn forward_step(&self, dp_batches: Vec<StepBatch>) -> Result<Vec<StepOutput>> {
        anyhow::ensure!(
            dp_batches.len() == self.mode.dp_size(),
            "Expected {} DP batches, got {}",
            self.mode.dp_size(),
            dp_batches.len()
        );
        let prepared: Vec<Arc<PreparedDpBatch>> = dp_batches
            .into_par_iter()
            .map(|b| Arc::new(prepare_dp_batch(b, &self.hasher, &self.engram_tables)))
            .collect();

        // Dispatch command to all 8 NPU worker threads
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::Step {
                dp_batches: prepared.clone(),
            });
            self.cmd.cv.notify_all();
            st.0
        };

        // Wait for all 8 NPU worker threads to finish
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < 8 {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for slot in dg.2.iter_mut() {
                if let Some(res) = slot.take() {
                    res?;
                }
            }
        }

        // Assemble outputs per DP replica from vocab-parallel TP shards
        let shards = self.sync.logit_shards.lock().unwrap();
        let tp_size = self.mode.tp_size();
        let vocab_size = self.cfg.text_config.vocab_size;
        let mut outputs = Vec::with_capacity(self.mode.dp_size());

        for dp in 0..self.mode.dp_size() {
            let pb = &prepared[dp];
            let m_out = pb.batch.logit_token_indices.len();
            if pb.batch.is_dummy {
                let ran_graphed = *self.sync.step_ran_graphed.lock().unwrap();
                outputs.push(StepOutput {
                    greedy_tokens: vec![0; m_out],
                    top_logprobs: Vec::new(),
                    full_logits: None,
                    ran_graphed,
                });
                continue;
            }
            let r0 = dp * tp_size;
            let mut greedy_tokens = vec![0i32; m_out];
            let mut best_vals = vec![f32::NEG_INFINITY; m_out];

            for tp in 0..tp_size {
                let sh = shards[r0 + tp].as_ref().expect("missing logit shard");
                for row in 0..m_out {
                    if sh.greedy_vals[row] > best_vals[row] {
                        best_vals[row] = sh.greedy_vals[row];
                        greedy_tokens[row] = sh.greedy_ids[row];
                    }
                }
            }

            let mut top_logprobs = Vec::new();
            let mut full_logits_out = None;
            if pb.batch.return_top_logprobs > 0 || pb.batch.return_full_logits {
                let mut rows_full = vec![vec![0.0f32; vocab_size]; m_out];
                for tp in 0..tp_size {
                    let sh = shards[r0 + tp].as_ref().expect("missing logit shard");
                    let fl = sh.full_logits.as_ref().expect("missing full_logits");
                    for row in 0..m_out {
                        let src = &fl[row * sh.vocab_len..(row + 1) * sh.vocab_len];
                        rows_full[row][sh.vocab_start..sh.vocab_start + sh.vocab_len]
                            .copy_from_slice(src);
                    }
                }
                if pb.batch.return_top_logprobs > 0 {
                    let k = pb.batch.return_top_logprobs;
                    for row in 0..m_out {
                        let logits = &rows_full[row];
                        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum_exp: f64 = logits.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
                        let log_z = max_v as f64 + sum_exp.ln();
                        let mut top: Vec<(i32, f32)> = Vec::with_capacity(k + 1);
                        for (tid, &v) in logits.iter().enumerate() {
                            if top.len() < k || v > top.last().unwrap().1 {
                                let pos = top
                                    .iter()
                                    .position(|&(_, tv)| v > tv)
                                    .unwrap_or(top.len());
                                top.insert(pos, (tid as i32, v));
                                if top.len() > k {
                                    top.pop();
                                }
                            }
                        }
                        for item in &mut top {
                            item.1 = (item.1 as f64 - log_z) as f32;
                        }
                        greedy_tokens[row] = top[0].0;
                        top_logprobs.push(top);
                    }
                }
                if pb.batch.return_full_logits {
                    full_logits_out = Some(rows_full);
                }
            }

            let ran_graphed = *self.sync.step_ran_graphed.lock().unwrap();
            outputs.push(StepOutput {
                greedy_tokens,
                top_logprobs,
                full_logits: full_logits_out,
                ran_graphed,
            });
        }

        Ok(outputs)
    }

    /// Execute one synchronized DSpark 3-layer parallel block MTP commit + draft propose step across all 8 NPUs.
    /// Returns `[dp_size][B_dp][k_draft]` proposed draft token IDs.
    pub fn dspark_propose(&self, dp_reqs: Vec<DsparkProposeBatch>) -> Result<Vec<Vec<Vec<i32>>>> {
        anyhow::ensure!(self.load_mtp, "dspark_propose called without load_mtp=true");
        anyhow::ensure!(
            dp_reqs.len() == self.mode.dp_size(),
            "Expected {} DP propose batches, got {}",
            self.mode.dp_size(),
            dp_reqs.len()
        );
        let k_draft = dp_reqs
            .iter()
            .find(|r| !r.is_dummy)
            .map(|r| r.k_draft)
            .unwrap_or_else(|| dp_reqs[0].k_draft)
            .clamp(1, self.cfg.text_config.dspark_block_size);
        let max_b = dp_reqs
            .iter()
            .filter(|r| !r.is_dummy)
            .map(|r| r.anchor_tokens.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let b_cap = DECODE_BUCKETS
            .iter()
            .copied()
            .find(|&cap| cap >= max_b)
            .unwrap_or(max_b);
        let arc_reqs: Vec<Arc<DsparkProposeBatch>> = dp_reqs.into_iter().map(Arc::new).collect();

        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::DsparkPropose {
                dp_reqs: arc_reqs,
                b_cap,
                k_draft,
            });
            self.cmd.cv.notify_all();
            st.0
        };
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < 8 {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        let mut g = self.sync.dspark_draft_results.lock().unwrap();
        let mut out = Vec::with_capacity(self.mode.dp_size());
        for d in 0..self.mode.dp_size() {
            out.push(g[d].take().unwrap_or_default());
        }
        Ok(out)
    }

    /// Pre-warm and pre-capture target verify (`q_len = k + 1`) AND DSpark draft (`k_draft = k`) `AclGraph`s
    /// for all `(b_cap, k)` pairs using permanently reserved null block 0.
    pub fn warmup_dspark_graphs(&self, bucket_k_pairs: &[(usize, usize)]) -> Result<()> {
        if !self.load_mtp {
            return Ok(());
        }
        let t0 = Instant::now();
        let dp = self.mode.dp_size();
        for &(b_cap, k) in bucket_k_pairs {
            if b_cap > self.max_seqs || k == 0 {
                continue;
            }
            let q_len = k + 1;
            for &(tag, seq_len) in &[("short", (q_len as i32) + 8), ("long-qli", 1200i32)] {
                let n_swa_bt = ((seq_len as usize) + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                let n_c2_bt = (((seq_len as usize) / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
                let t = b_cap * q_len;
                let mut positions = Vec::with_capacity(t);
                let mut cu_q = Vec::with_capacity(b_cap + 1);
                cu_q.push(0);
                for r in 0..b_cap {
                    let start_p = seq_len - (q_len as i32);
                    for j in 0..q_len {
                        positions.push(start_p + (j as i32));
                    }
                    cu_q.push(((r + 1) * q_len) as i32);
                }
                let batch = StepBatch {
                    token_ids: vec![1; t],
                    positions,
                    lookbacks: vec![[-1, -1, -1]; t],
                    seq_slots: (0..b_cap).collect(),
                    cu_seqlens_q: cu_q,
                    seq_lens: vec![seq_len; b_cap],
                    swa_block_tables: vec![vec![0; n_swa_bt]; b_cap],
                    c2_block_tables: vec![vec![0; n_c2_bt]; b_cap],
                    logit_token_indices: (0..t).collect(),
                    return_top_logprobs: 0,
                    return_full_logits: false,
                    is_dummy: false,
                };
                self.forward_step(vec![batch; dp])?;
                tracing::info!("Pre-captured verify AclGraph ({tag}, b_cap={b_cap}, q_len={q_len})");
            }
            // Also pre-capture the matching DSpark 3-layer + Markov draft AclGraph!
            let prop = DsparkProposeBatch {
                commit_ctx: false,
                ctx_positions: Vec::new(),
                ctx_swa_slots: Vec::new(),
                c2_carry_commits: Vec::new(),
                k_draft: k,
                anchor_tokens: vec![1; b_cap],
                anchor_positions: vec![10; b_cap],
                swa_block_tables: vec![vec![0; 2]; b_cap],
                is_dummy: false,
            };
            let _ = self.dspark_propose(vec![prop; dp])?;
            tracing::info!("Pre-captured DSpark draft AclGraph (b_cap={b_cap}, k={k})");
        }
        tracing::info!(
            "All DSpark verify + draft AclGraphs pre-captured in {:.2}s!",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Pre-warm CANN kernels and pre-capture 40-layer decode `AclGraph`s for standard batch buckets
    /// using permanently reserved null block 0 (never touches real KV blocks!).
    /// Eliminates cold multi-second JIT stalls on the first live requests.
    pub fn warmup_decode_graphs(&self, buckets: &[usize]) -> Result<()> {
        let t0 = Instant::now();
        let dp = self.mode.dp_size();
        // Warm short-context graphs (`seq_len = 10`) AND long-context QLI V3 + QSLI graphs (`seq_len = 1200`)
        for &(tag, seq_len) in &[("short", 10i32), ("long-qli", 1200i32)] {
            let n_swa_bt = ((seq_len as usize) + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            let n_c2_bt = (((seq_len as usize) / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
            for &b_cap in buckets {
                if b_cap > self.max_seqs {
                    continue;
                }
                let batch = StepBatch {
                    token_ids: vec![1; b_cap],
                    positions: vec![seq_len - 1; b_cap],
                    lookbacks: vec![[-1, -1, -1]; b_cap],
                    seq_slots: (0..b_cap).collect(),
                    cu_seqlens_q: (0..=(b_cap as i32)).collect(),
                    seq_lens: vec![seq_len; b_cap],
                    swa_block_tables: vec![vec![0; n_swa_bt]; b_cap],
                    c2_block_tables: vec![vec![0; n_c2_bt]; b_cap],
                    logit_token_indices: (0..b_cap).collect(),
                    return_top_logprobs: 0,
                    return_full_logits: false,
                    is_dummy: false,
                };
                let dp_batches = vec![batch; dp];
                self.forward_step(dp_batches)?;
                tracing::info!("Pre-captured decode AclGraph ({tag}, b_cap={b_cap})");
            }
        }
        tracing::info!(
            "All decode AclGraphs pre-captured in {:.2}s!",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

impl Drop for DeepSeekV41Engine {
    fn drop(&mut self) {
        {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::Shutdown);
            self.cmd.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Native 40-Layer AclGraph Decode Manager (Per-Worker, Zero-Alloc Replay)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DecodeGraphKey {
    b_cap: usize,
    q_len: usize,
    has_c2: bool,
    use_qli_c2: bool,
    use_qli_c1: bool,
}

/// Persistent fixed-address NPU input/output buffers for one static decode/verify bucket `(b_cap, q_len)`.
/// Shared across all `(has_c2, use_qli_c2, use_qli_c1)` graphs for the same `(b_cap, q_len)`!
struct DecodeGraphBufs {
    b_cap: usize,
    q_len: usize,
    t_cap: usize, // = b_cap * q_len
    t_local_ep: usize,
    // SP inputs (`[t_local_ep, ...]`)
    token_ids_sp: Tensor,      // [t_local_ep] I32
    engram_l1_sp: Tensor,      // [t_local_ep, 6144] BF16
    engram_l14_sp: Tensor,     // [t_local_ep, 6144] BF16
    engram_mask_sp: Tensor,    // [t_local_ep, 1, 1] F32
    pre_mix_init_sp: Tensor,   // [t_local_ep, 4] F32 (constant [1,0,0,0])
    // Full-DP attention inputs (`[t_cap, ...]` and `[b_cap, ...]`)
    positions: Tensor,         // [t_cap] I32
    cu_seqlens_q: Tensor,      // [b_cap + 1] I32 (constant [0, q_len, 2*q_len, ...])
    swa_seq_lens: Tensor,      // [b_cap] I32
    swa_bt: Tensor,            // [b_cap, MAX_GRAPH_BT_COLS] I32
    swa_slots: Tensor,         // [t_cap, 1] I32
    c2_seq_lens: Tensor,       // [b_cap] I32
    c2_residual: Tensor,       // [b_cap] I32
    c2_bt: Tensor,             // [b_cap, MAX_GRAPH_BT_COLS] I32
    // Static zero-branch C2 compressor inputs (`[t_cap]`)
    c2_carry_read_idx: Tensor,     // [t_cap] I32
    c2_out_slots: Tensor,          // [t_cap, 1] I32 (real C2 slot or 0)
    c2_rope_pos: Tensor,           // [t_cap] I32 (pos-1 or 0)
    c2_carry_write_slots: Tensor,  // [t_cap, 1] I32 (only used when q_len == 1)
    // Multi-token verify C2 carry staging (`3 × [t_cap, 512]` F32 when `q_len > 1`)
    c2_step_kv: Vec<Tensor>,
    c2_step_gate: Vec<Tensor>,
    // Short-sequence sparse indices (used when !use_qli_*)
    short_c2_idx: Tensor,      // [t_cap, 1, 512] I32
    short_c1_idx: Tensor,      // [t_cap, 1, 512] I32
    // Precomputed metadata (filled eagerly on stream right before `graph.replay()`)
    smla_meta_swa: Tensor,     // [1024] I32
    smla_meta_c2: Tensor,      // [1024] I32
    smla_meta_c1: Tensor,      // [1024] I32
    qli_meta_c2: Tensor,       // [1024] I32
    qli_meta_c1_cand: Tensor,  // [1024] I32
    qsli_meta_c1: Tensor,      // [1024] I32
    // Constant helper tensors
    zeros_ep_6_f32: Tensor,    // [8 * t_local_ep, 6] F32
    // Fixed-address outputs read after `ctx.sync()`
    top1_val_out: Tensor,      // [t_cap, 1] F32
    top1_idx_out: Tensor,      // [t_cap, 1] I64
    logits_f32_out: Tensor,    // [t_cap, vocab_shard_len] F32
    /// Optional combined DSpark context hidden states `[t_cap, 5120]` BF16 captured inside AclGraph
    dspark_ctx_hidden: Option<Tensor>,
    // Reusable host staging vectors (zero heap alloc per decode step!)
    h_token_ids_sp: Vec<i32>,
    h_engram_l1_sp: Vec<bf16>,
    h_engram_l14_sp: Vec<bf16>,
    h_engram_mask_sp: Vec<f32>,
    h_positions: Vec<i32>,
    h_swa_seq_lens: Vec<i32>,
    h_swa_bt: Vec<i32>,
    h_swa_slots: Vec<i32>,
    h_c2_seq_lens: Vec<i32>,
    h_c2_residual: Vec<i32>,
    h_c2_bt: Vec<i32>,
    h_c2_carry_read_idx: Vec<i32>,
    h_c2_out_slots: Vec<i32>,
    h_c2_rope_pos: Vec<i32>,
    h_c2_carry_write_slots: Vec<i32>,
    h_short_c2_idx: Vec<i32>,
    h_short_c1_idx: Vec<i32>,
}

impl DecodeGraphBufs {
    fn new(
        ctx: &DeviceCtx,
        b_cap: usize,
        q_len: usize,
        tp_size: usize,
        head_dim: usize,
        hidden_size: usize,
        vocab_shard_len: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        let dev = ctx.device_id;
        let t_cap = b_cap * q_len;
        let t_local_ep = (t_cap + tp_size - 1) / tp_size;
        let t_ep = t_local_ep * 8;
        let bc = b_cap as i64;
        let tc_i = t_cap as i64;
        let tl = t_local_ep as i64;

        let mut pre_mix_init_h = vec![0.0f32; t_local_ep * 4];
        for i in 0..t_local_ep {
            pre_mix_init_h[i * 4] = 1.0;
        }
        let cu_q_h: Vec<i32> = (0..=b_cap).map(|i| (i * q_len) as i32).collect();

        let mut c2_step_kv = Vec::new();
        let mut c2_step_gate = Vec::new();
        if q_len > 1 {
            for _ in 0..3 {
                c2_step_kv.push(Tensor::zeros(ctx, &[tc_i, head_dim as i64], DType::F32)?);
                c2_step_gate.push(Tensor::zeros(ctx, &[tc_i, head_dim as i64], DType::F32)?);
            }
        }
        let dspark_ctx_hidden = if load_mtp {
            Some(Tensor::zeros(ctx, &[tc_i, hidden_size as i64], DType::BF16)?)
        } else {
            None
        };

        let bufs = Self {
            b_cap,
            q_len,
            t_cap,
            t_local_ep,
            token_ids_sp: Tensor::zeros(ctx, &[tl], DType::I32)?,
            engram_l1_sp: Tensor::zeros(ctx, &[tl, ENGRAM_OUT_DIM as i64], DType::BF16)?,
            engram_l14_sp: Tensor::zeros(ctx, &[tl, ENGRAM_OUT_DIM as i64], DType::BF16)?,
            engram_mask_sp: Tensor::zeros(ctx, &[tl, 1, 1], DType::F32)?,
            pre_mix_init_sp: Tensor::from_slice(dev, &[tl, 4], DType::F32, &pre_mix_init_h)?,
            positions: Tensor::zeros(ctx, &[tc_i], DType::I32)?,
            cu_seqlens_q: Tensor::from_slice(dev, &[bc + 1], DType::I32, &cu_q_h)?,
            swa_seq_lens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            swa_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_BT_COLS as i64], DType::I32)?,
            swa_slots: Tensor::zeros(ctx, &[tc_i, 1], DType::I32)?,
            c2_seq_lens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            c2_residual: Tensor::zeros(ctx, &[bc], DType::I32)?,
            c2_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_BT_COLS as i64], DType::I32)?,
            c2_carry_read_idx: Tensor::zeros(ctx, &[tc_i], DType::I32)?,
            c2_out_slots: Tensor::zeros(ctx, &[tc_i, 1], DType::I32)?,
            c2_rope_pos: Tensor::zeros(ctx, &[tc_i], DType::I32)?,
            c2_carry_write_slots: Tensor::zeros(ctx, &[tc_i, 1], DType::I32)?,
            c2_step_kv,
            c2_step_gate,
            short_c2_idx: Tensor::zeros(ctx, &[tc_i, 1, 512], DType::I32)?,
            short_c1_idx: Tensor::zeros(ctx, &[tc_i, 1, 512], DType::I32)?,
            smla_meta_swa: Tensor::zeros(ctx, &[1024], DType::I32)?,
            smla_meta_c2: Tensor::zeros(ctx, &[1024], DType::I32)?,
            smla_meta_c1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qli_meta_c2: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qli_meta_c1_cand: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qsli_meta_c1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            zeros_ep_6_f32: Tensor::zeros(ctx, &[t_ep as i64, 6], DType::F32)?,
            top1_val_out: Tensor::zeros(ctx, &[tc_i, 1], DType::F32)?,
            top1_idx_out: Tensor::zeros(ctx, &[tc_i, 1], DType::I64)?,
            logits_f32_out: Tensor::zeros(ctx, &[tc_i, vocab_shard_len as i64], DType::F32)?,
            dspark_ctx_hidden,
            h_token_ids_sp: vec![0; t_local_ep],
            h_engram_l1_sp: vec![bf16::ZERO; t_local_ep * ENGRAM_OUT_DIM],
            h_engram_l14_sp: vec![bf16::ZERO; t_local_ep * ENGRAM_OUT_DIM],
            h_engram_mask_sp: vec![0.0; t_local_ep],
            h_positions: vec![0; t_cap],
            h_swa_seq_lens: vec![q_len as i32; b_cap],
            h_swa_bt: vec![0; b_cap * MAX_GRAPH_BT_COLS],
            h_swa_slots: vec![0; t_cap],
            h_c2_seq_lens: vec![0; b_cap],
            h_c2_residual: vec![0; b_cap],
            h_c2_bt: vec![0; b_cap * MAX_GRAPH_BT_COLS],
            h_c2_carry_read_idx: vec![0; t_cap],
            h_c2_out_slots: vec![0; t_cap],
            h_c2_rope_pos: vec![0; t_cap],
            h_c2_carry_write_slots: vec![0; t_cap],
            h_short_c2_idx: vec![-1; t_cap * 512],
            h_short_c1_idx: vec![-1; t_cap * 512],
        };
        ctx.sync()?;
        Ok(bufs)
    }

    /// Populate host staging buffers from `pb` and upload to NPU (stream is idle after previous step sync).
    fn upload_step_inputs(
        &mut self,
        pb: &PreparedDpBatch,
        tp_rank: usize,
        max_seqs: usize,
        key: DecodeGraphKey,
    ) -> Result<()> {
        let b_real = if pb.batch.is_dummy { 0 } else { pb.b };
        let t_real = b_real * self.q_len;
        let null_carry = max_seqs as i32;
        let fallback_tid = pb.batch.token_ids.first().copied().unwrap_or(0);

        // 1. Sequence-parallel slice owned by this TP rank (`t_local_ep` rows)
        for i in 0..self.t_local_ep {
            let g = tp_rank * self.t_local_ep + i;
            let dst_off = i * ENGRAM_OUT_DIM;
            if g < t_real {
                self.h_token_ids_sp[i] = pb.batch.token_ids[g];
                let src_off = g * ENGRAM_OUT_DIM;
                self.h_engram_l1_sp[dst_off..dst_off + ENGRAM_OUT_DIM]
                    .copy_from_slice(&pb.engram_bufs[0][src_off..src_off + ENGRAM_OUT_DIM]);
                self.h_engram_l14_sp[dst_off..dst_off + ENGRAM_OUT_DIM]
                    .copy_from_slice(&pb.engram_bufs[1][src_off..src_off + ENGRAM_OUT_DIM]);
                self.h_engram_mask_sp[i] = pb.engram_mask_f32[g];
            } else {
                // Padded/dummy row copies real token 0 so MoE router hits same 6 experts (zero extra HBM weight reads!)
                self.h_token_ids_sp[i] = fallback_tid;
                self.h_engram_l1_sp[dst_off..dst_off + ENGRAM_OUT_DIM].fill(bf16::ZERO);
                self.h_engram_l14_sp[dst_off..dst_off + ENGRAM_OUT_DIM].fill(bf16::ZERO);
                self.h_engram_mask_sp[i] = 0.0;
            }
        }

        // 2. Full-DP attention & static C2 compressor inputs (`b_cap` reqs × `q_len` tokens)
        let carry_base = if self.q_len > 1 { self.t_cap as i32 } else { 0 };
        for r in 0..self.b_cap {
            let bt_base = r * MAX_GRAPH_BT_COLS;
            if r < b_real {
                let seq_slot = pb.batch.seq_slots[r] as i32;
                self.h_swa_seq_lens[r] = pb.batch.seq_lens[r];
                self.h_c2_seq_lens[r] = pb.c2_seq_lens[r];
                self.h_c2_residual[r] = pb.c2_residual[r];

                let swa_bt_row = &pb.batch.swa_block_tables[r];
                self.h_swa_bt[bt_base..bt_base + swa_bt_row.len()].copy_from_slice(swa_bt_row);
                let c2_bt_row = &pb.batch.c2_block_tables[r];
                self.h_c2_bt[bt_base..bt_base + c2_bt_row.len()].copy_from_slice(c2_bt_row);

                for j in 0..self.q_len {
                    let row = r * self.q_len + j;
                    let pos = pb.batch.positions[row];
                    self.h_positions[row] = pos;
                    self.h_swa_slots[row] = pb.swa_flat_slots[row];

                    if pos % 2 == 0 {
                        // Even token: discard C2 pair output to null block 0; if q_len==1 save carry directly
                        self.h_c2_carry_read_idx[row] = carry_base + null_carry;
                        self.h_c2_out_slots[row] = 0;
                        self.h_c2_rope_pos[row] = 0;
                        self.h_c2_carry_write_slots[row] = seq_slot;
                    } else {
                        // Odd token: pair with carry (j==0) or preceding even row in c_kv (j>0)
                        let k = (pos as usize) / 2;
                        let c2_bid = pb.batch.c2_block_tables[r][k / KV_BLOCK_SIZE];
                        self.h_c2_carry_read_idx[row] = if j == 0 {
                            carry_base + seq_slot
                        } else {
                            (row - 1) as i32
                        };
                        self.h_c2_out_slots[row] =
                            c2_bid * (KV_BLOCK_SIZE as i32) + (k % KV_BLOCK_SIZE) as i32;
                        self.h_c2_rope_pos[row] = pos - 1;
                        self.h_c2_carry_write_slots[row] = null_carry;
                    }
                }
            } else {
                // Padded/dummy request: writes ONLY to permanently reserved block 0 and null carry `max_seqs`!
                let pad_ql = self.q_len as i32;
                self.h_swa_seq_lens[r] = pad_ql;
                self.h_swa_bt[bt_base] = 0;
                self.h_c2_seq_lens[r] = if key.has_c2 { (pad_ql / 2).max(1) } else { 0 };
                self.h_c2_residual[r] = if key.has_c2 { pad_ql % 2 } else { 0 };
                self.h_c2_bt[bt_base] = 0;
                for j in 0..self.q_len {
                    let row = r * self.q_len + j;
                    self.h_positions[row] = j as i32;
                    self.h_swa_slots[row] = 0;
                    self.h_c2_carry_read_idx[row] = carry_base + null_carry;
                    self.h_c2_out_slots[row] = 0;
                    self.h_c2_rope_pos[row] = 0;
                    self.h_c2_carry_write_slots[row] = null_carry;
                }
            }
        }

        // Upload compact vectors to fixed-address NPU buffers
        self.token_ids_sp.buf.copy_from_host(&self.h_token_ids_sp)?;
        self.engram_l1_sp.buf.copy_from_host(&self.h_engram_l1_sp)?;
        self.engram_l14_sp.buf.copy_from_host(&self.h_engram_l14_sp)?;
        self.engram_mask_sp.buf.copy_from_host(&self.h_engram_mask_sp)?;
        self.positions.buf.copy_from_host(&self.h_positions)?;
        self.swa_seq_lens.buf.copy_from_host(&self.h_swa_seq_lens)?;
        self.swa_bt.buf.copy_from_host(&self.h_swa_bt)?;
        self.swa_slots.buf.copy_from_host(&self.h_swa_slots)?;
        self.c2_seq_lens.buf.copy_from_host(&self.h_c2_seq_lens)?;
        self.c2_residual.buf.copy_from_host(&self.h_c2_residual)?;
        self.c2_bt.buf.copy_from_host(&self.h_c2_bt)?;
        self.c2_carry_read_idx.buf.copy_from_host(&self.h_c2_carry_read_idx)?;
        self.c2_out_slots.buf.copy_from_host(&self.h_c2_out_slots)?;
        self.c2_rope_pos.buf.copy_from_host(&self.h_c2_rope_pos)?;
        self.c2_carry_write_slots.buf.copy_from_host(&self.h_c2_carry_write_slots)?;

        if key.has_c2 && !key.use_qli_c2 {
            self.h_short_c2_idx.fill(-1);
            if let Some(ref src) = pb.short_c2_indices {
                let copy_n = t_real * 512;
                self.h_short_c2_idx[..copy_n].copy_from_slice(&src[..copy_n]);
            }
            for row in t_real..self.t_cap {
                self.h_short_c2_idx[row * 512] = 0;
            }
            self.short_c2_idx.buf.copy_from_host(&self.h_short_c2_idx)?;
        }
        if !key.use_qli_c1 {
            self.h_short_c1_idx.fill(-1);
            if let Some(ref src) = pb.short_c1_indices {
                let copy_n = t_real * 512;
                self.h_short_c1_idx[..copy_n].copy_from_slice(&src[..copy_n]);
            }
            for row in t_real..self.t_cap {
                self.h_short_c1_idx[row * 512] = 0;
            }
            self.short_c1_idx.buf.copy_from_host(&self.h_short_c1_idx)?;
        }

        Ok(())
    }
}

struct DecodeGraphManager {
    bufs: HashMap<(usize, usize), DecodeGraphBufs>,
    graphs: HashMap<DecodeGraphKey, AclGraph>,
    workspace_gen: u64,
    disabled: bool,
}

impl DecodeGraphManager {
    fn new(workspace_gen: u64) -> Self {
        let disabled = std::env::var("DSV41_DISABLE_ACLGRAPH")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self {
            bufs: HashMap::new(),
            graphs: HashMap::new(),
            workspace_gen,
            disabled,
        }
    }
}

/// Select static `(b_cap, q_len)` decode/verify AclGraph bucket when all non-dummy DP replicas have uniform `q_len <= 6`.
fn select_decode_bucket(dp_batches: &[Arc<PreparedDpBatch>]) -> Option<(usize, usize)> {
    let mut max_b = 0usize;
    let mut uniform_q: Option<usize> = None;
    for pb in dp_batches {
        if pb.batch.is_dummy {
            continue;
        }
        if pb.max_q_len < 1 || pb.max_q_len > 6 {
            return None;
        }
        let q = pb.max_q_len as usize;
        if let Some(uq) = uniform_q {
            if uq != q {
                return None;
            }
        } else {
            uniform_q = Some(q);
        }
        if pb.t != pb.b * q {
            return None;
        }
        for r in 0..pb.b {
            let ql = (pb.batch.cu_seqlens_q[r + 1] - pb.batch.cu_seqlens_q[r]) as usize;
            if ql != q {
                return None;
            }
        }
        if pb.swa_bt_cols > MAX_GRAPH_BT_COLS || pb.c2_bt_cols > MAX_GRAPH_BT_COLS {
            return None;
        }
        // Require logit_token_indices == [0, 1, ..., t-1] (standard for decode & speculative verify)
        if pb.batch.logit_token_indices.len() != pb.t {
            return None;
        }
        for (i, &idx) in pb.batch.logit_token_indices.iter().enumerate() {
            if idx != i {
                return None;
            }
        }
        // If QLI V3 runs on C2, ensure every real request in the batch has c2_seq_len >= 1
        if pb.short_c2_indices.is_none() && pb.min_c2_seq_len < 1 {
            return None;
        }
        max_b = max_b.max(pb.b);
    }
    let q_len = uniform_q.unwrap_or(1);
    let b_cap = DECODE_BUCKETS.iter().copied().find(|&cap| cap >= max_b.max(1))?;
    // Cap total tokens per DP in graph arena (`b_cap * q_len <= 256`)
    if b_cap * q_len > 256 {
        return None;
    }
    Some((b_cap, q_len))
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    rank: usize,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    cmd: &CmdChannel,
    sync: &SharedSync,
) {
    // Pin worker thread to its local PCIe NUMA core AFTER weight loading & CANN/rayon thread init!
    pin_worker_to_numa_core(rank);
    let mut graph_mgr = DecodeGraphManager::new(ctx.workspace_gen);
    let mut dspark_mgr = DsparkGraphManager::new();
    let mut last_graph_buf_key: Option<(usize, usize)> = None;
    let mut last_gen = 0u64;
    loop {
        enum WorkItem {
            Step(Vec<Arc<PreparedDpBatch>>),
            Dspark(Vec<Arc<DsparkProposeBatch>>, usize, usize),
            Shutdown,
        }
        let work = {
            let mut st = cmd.state.lock().unwrap();
            while st.0 == last_gen {
                st = cmd.cv.wait(st).unwrap();
            }
            last_gen = st.0;
            match st.1.as_ref() {
                Some(WorkerCmd::Step { dp_batches }) => WorkItem::Step(dp_batches.clone()),
                Some(WorkerCmd::DsparkPropose { dp_reqs, b_cap, k_draft }) => {
                    WorkItem::Dspark(dp_reqs.clone(), *b_cap, *k_draft)
                }
                Some(WorkerCmd::Shutdown) | None => WorkItem::Shutdown,
            }
        };
        let dp_rank = mode.dp_rank_of(rank);
        let res = match work {
            WorkItem::Shutdown => break,
            WorkItem::Step(dp_batches) => {
                if !graph_mgr.disabled {
                    if let Some((b_cap, q_len)) = select_decode_bucket(&dp_batches) {
                        if rank == 0 {
                            *sync.step_ran_graphed.lock().unwrap() = true;
                        }
                        last_graph_buf_key = Some((b_cap, q_len));
                        run_rank_decode_graphed(
                            rank,
                            b_cap,
                            q_len,
                            cfg,
                            mode,
                            ctx,
                            weights,
                            rope,
                            kv,
                            ep_comm,
                            tp_comm,
                            &dp_batches[dp_rank],
                            sync,
                            &mut graph_mgr,
                        )
                    } else {
                        if rank == 0 {
                            *sync.step_ran_graphed.lock().unwrap() = false;
                        }
                        last_graph_buf_key = None;
                        let tp_size = mode.tp_size();
                        let t_local_ep = dp_batches
                            .iter()
                            .map(|pb| (pb.t + tp_size - 1) / tp_size)
                            .max()
                            .unwrap_or(1)
                            .max(1);
                        run_rank_step_eager(
                            rank,
                            t_local_ep,
                            cfg,
                            mode,
                            ctx,
                            weights,
                            rope,
                            kv,
                            ep_comm,
                            tp_comm,
                            &dp_batches[dp_rank],
                            sync,
                        )
                    }
                } else {
                    if rank == 0 {
                        *sync.step_ran_graphed.lock().unwrap() = false;
                    }
                    last_graph_buf_key = None;
                    let tp_size = mode.tp_size();
                    let t_local_ep = dp_batches
                        .iter()
                        .map(|pb| (pb.t + tp_size - 1) / tp_size)
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    run_rank_step_eager(
                        rank,
                        t_local_ep,
                        cfg,
                        mode,
                        ctx,
                        weights,
                        rope,
                        kv,
                        ep_comm,
                        tp_comm,
                        &dp_batches[dp_rank],
                        sync,
                    )
                }
            }
            WorkItem::Dspark(dp_reqs, b_cap, k_draft) => {
                let (last_ctx, last_c2_kv, last_c2_g) = if let Some(k) = last_graph_buf_key {
                    if let Some(gb) = graph_mgr.bufs.get(&k) {
                        (
                            gb.dspark_ctx_hidden.as_ref(),
                            if gb.c2_step_kv.is_empty() { None } else { Some(gb.c2_step_kv.as_slice()) },
                            if gb.c2_step_gate.is_empty() { None } else { Some(gb.c2_step_gate.as_slice()) },
                        )
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                };
                run_rank_dspark_propose(
                    rank,
                    b_cap,
                    k_draft,
                    cfg,
                    mode,
                    ctx,
                    weights,
                    rope,
                    kv,
                    ep_comm,
                    tp_comm,
                    &dp_reqs[dp_rank],
                    last_ctx,
                    last_c2_kv,
                    last_c2_g,
                    sync,
                    &mut dspark_mgr,
                )
            }
        };

        let mut dg = cmd.done_state.lock().unwrap();
        if dg.0 < last_gen {
            dg.0 = last_gen;
            dg.1 = 0;
        }
        dg.2[rank] = Some(res);
        dg.1 += 1;
        if dg.1 == 8 {
            cmd.done_cv.notify_all();
        }
    }
}

// ---------------------------------------------------------------------------
// Core Reusable NPU Primitives (Shared Between Eager Prefill & AclGraph Decode)
// ---------------------------------------------------------------------------

/// Apply interleaved RoPE to `[.., start..start+64]` of `x` (`[T, H, D]` BF16) in place via fused
/// `aclnnInplacePartialRotaryMul` (`rotary_mode = 1`, F32 `cos`/`sin`, zero copy, zero temp buffer!).
#[inline]
pub(crate) fn apply_partial_rope_inplace(
    ctx: &mut DeviceCtx,
    x: &mut Tensor,
    cos_t11d: &Tensor, // [T, 1, 1, 64] F32
    sin_t11d: &Tensor, // [T, 1, 1, 64] F32
    start: i64,
) -> Result<()> {
    let t = x.shape[0];
    let h = x.shape[1];
    let d = x.shape[2];
    let rope_dim = cos_t11d.shape[3];
    let x_4d = x.reshape_acl(&[t, 1, h, d])?;
    let cos_acl = cos_t11d.to_acl()?;
    let sin_acl = sin_t11d.to_acl()?;
    ops::inplace_partial_rotary_mul(ctx, &x_4d, &cos_acl, &sin_acl, start, start + rope_dim)
}

/// Scatter `[M, D]` updates into paged cache `[num_blocks, 128, 1, D]` at flat slots `[M, 1]` I32.
#[inline]
pub(crate) fn scatter_flat_kv(
    ctx: &mut DeviceCtx,
    cache: &mut Tensor,
    flat_slots_i32: &Tensor, // [M, 1] I32
    updates: &Tensor,        // [M, D] matching cache.dtype
) -> Result<()> {
    let total_slots = cache.shape[0] * cache.shape[1];
    let d = *cache.shape.last().unwrap();
    let mut flat_view = cache.borrowed_view(&[total_slots, d]);
    ops::scatter_nd_update(ctx, &mut flat_view, flat_slots_i32, updates)
}

/// Scatter `[M, 1]` F16 indexer scales into `[num_blocks, 128, 1]` F16 cache at flat slots `[M, 1]` I32.
#[inline]
fn scatter_flat_scale(
    ctx: &mut DeviceCtx,
    cache: &mut Tensor,
    flat_slots_i32: &Tensor, // [M, 1] I32
    updates_f16: &Tensor,    // [M, 1] F16
) -> Result<()> {
    let total_slots = cache.shape[0] * cache.shape[1];
    let mut flat_view = cache.borrowed_view(&[total_slots, 1]);
    ops::scatter_nd_update(ctx, &mut flat_view, flat_slots_i32, updates_f16)
}

/// Execute exact `engram_gate` with QuaRot block-32 unrotation on sequence-parallel `hidden_sp` (`[t_local, 4, 5120]`).
fn run_engram_layer(
    ctx: &mut DeviceCtx,
    hidden: &mut Tensor,     // [t_local, 4, 5120] BF16
    lookup_bf16: &Tensor,    // [t_local, 6144] BF16
    token_mask_f32: &Tensor, // [t_local, 1, 1] F32
    weights: &RankWeights,
    layer: &LayerWeights,
    eps: f64,
) -> Result<()> {
    let eng = layer.engram.as_ref().unwrap();
    let t = hidden.shape[0];
    let hc = 4i64;
    let d = 5120i64;

    let mut kv_all = ctx.arena_alloc(&[t, (hc + 1) * d], DType::BF16)?;
    ops::matmul(ctx, lookup_bf16, &eng.wkv_nz, &mut kv_all)?;

    let key_bf16 = ctx.arena_alloc(&[t, hc * d], DType::BF16)?;
    ops::inplace_copy_acl(
        ctx,
        &key_bf16.to_acl()?,
        &kv_all.slice_last_dim_acl(0, hc * d)?,
    )?;
    let val_bf16 = ctx.arena_alloc(&[t, d], DType::BF16)?;
    ops::inplace_copy_acl(
        ctx,
        &val_bf16.to_acl()?,
        &kv_all.slice_last_dim_acl(hc * d, d)?,
    )?;

    let mut hidden_f32 = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    ops::cast(ctx, hidden, &mut hidden_f32)?;

    let mut key_f32 = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    ops::cast(ctx, &key_bf16.borrowed_view(&[t, hc, d]), &mut key_f32)?;

    let mut val_f32 = ctx.arena_alloc(&[t, 1, d], DType::F32)?;
    ops::cast(ctx, &val_bf16.borrowed_view(&[t, 1, d]), &mut val_f32)?;

    let orig_f32 = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    if weights.quarot_uniform {
        let rows32 = t * hc * (d / 32);
        let h_2d = hidden_f32.borrowed_view(&[rows32, 32]);
        let mut o_2d = orig_f32.borrowed_view(&[rows32, 32]);
        ops::matmul(ctx, &h_2d, &weights.quarot_t, &mut o_2d)?;
    } else {
        ops::inplace_copy_acl(ctx, &orig_f32.to_acl()?, &hidden_f32.to_acl()?)?;
    }

    let mut sq = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    let mut m_orig = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut m_key = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut r_orig = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut r_key = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut rstd = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;

    ops::mul(ctx, &orig_f32, &orig_f32, &mut sq)?;
    ops::mean(ctx, &sq, &[-1], true, &mut m_orig)?;
    ops::adds(ctx, &m_orig, eps as f32, &mut r_orig)?;
    ops::rsqrt(ctx, &r_orig, &mut m_orig)?;

    ops::mul(ctx, &key_f32, &key_f32, &mut sq)?;
    ops::mean(ctx, &sq, &[-1], true, &mut m_key)?;
    ops::adds(ctx, &m_key, eps as f32, &mut r_key)?;
    ops::rsqrt(ctx, &r_key, &mut m_key)?;

    ops::mul(ctx, &m_orig, &m_key, &mut rstd)?;

    let mut tmp = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    ops::mul(ctx, &orig_f32, &eng.qk_weight_f32, &mut tmp)?;
    ops::mul(ctx, &tmp, &key_f32, &mut sq)?;
    let mut dot_raw = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut dot = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    ops::reduce_sum(ctx, &sq, &[-1], true, &mut dot_raw)?;
    ops::mul(ctx, &dot_raw, &rstd, &mut dot)?;
    ops::inplace_muls(ctx, &mut dot, (d as f32).powf(-0.5))?;

    let mut abs_d = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut clamped = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut mag = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut neg_mag = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut is_neg = ctx.arena_alloc(&[t, hc, 1], DType::Bool)?;
    let mut signed = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut gate = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;
    let mut gate_masked = ctx.arena_alloc(&[t, hc, 1], DType::F32)?;

    ops::abs(ctx, &dot, &mut abs_d)?;
    ops::clamp_min(ctx, &abs_d, 1e-6, &mut clamped)?;
    ops::sqrt(ctx, &clamped, &mut mag)?;
    ops::neg(ctx, &mag, &mut neg_mag)?;
    ops::lt_scalar(ctx, &dot, 0.0, &mut is_neg)?;
    ops::s_where(ctx, &is_neg, &neg_mag, &mag, &mut signed)?;
    ops::sigmoid(ctx, &signed, &mut gate)?;
    ops::mul(ctx, &gate, token_mask_f32, &mut gate_masked)?;

    ops::mul(ctx, &gate_masked, &val_f32, &mut tmp)?;
    ops::inplace_add(ctx, &mut hidden_f32, &tmp, 1.0)?;
    ops::cast(ctx, &hidden_f32, hidden)?;
    Ok(())
}

/// Pre-uploaded C2 compressor indices for eager prefill (identical across C2 layers 2, 8, 14!).
struct EagerC2Indices {
    m_pairs: i64,
    idx0_dev: Option<Tensor>,
    idx1_dev: Option<Tensor>,
    slots_dev: Option<Tensor>,
    rpos_dev: Option<Tensor>,
    m_carry: i64,
    carry_src_dev: Option<Tensor>,
    carry_dst_dev: Option<Tensor>,
}

/// Execute C1 or C2 compression in eager prefill mode (ZERO host H2D inside 40-layer loop!).
#[allow(clippy::too_many_arguments)]
fn run_compressor_eager(
    ctx: &mut DeviceCtx,
    x_bf16: &Tensor, // [T, 5120] BF16
    layer: &LayerWeights,
    rope: &RopeTables,
    yarn_cos_q: &Tensor,    // [T, 1, 1, 64] F32
    yarn_sin_q: &Tensor,    // [T, 1, 1, 64] F32
    swa_slots_dev: &Tensor, // [T, 1] I32
    c2_idx: &EagerC2Indices,
    kv: &mut KvCachePool,
    eps: f64,
) -> Result<()> {
    let comp = layer.compressor.as_ref().unwrap();
    let idx_w = layer.indexer.as_ref().unwrap();
    let src_slot = kv_source_slot(layer.role.layer_idx).unwrap();
    let hd = 512i64;
    let ihd = 128i64;

    if comp.ratio == 1 {
        let t = x_bf16.shape[0];
        let mut proj = ctx.arena_alloc(&[t, hd], DType::BF16)?;
        let mut latent = ctx.arena_alloc(&[t, hd], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[t, 1], DType::F32)?;
        ops::matmul(ctx, x_bf16, &comp.wkv, &mut proj)?;
        ops::rms_norm(ctx, &proj, &comp.norm, eps, &mut latent, &mut rstd)?;

        let mut idx_k_raw = ctx.arena_alloc(&[t, ihd], DType::BF16)?;
        let mut idx_k = ctx.arena_alloc(&[t, ihd], DType::BF16)?;
        let mut rstd_k = ctx.arena_alloc(&[t, 1], DType::F32)?;
        ops::matmul(ctx, &latent, idx_w.wk_nz.as_ref().unwrap(), &mut idx_k_raw)?;
        ops::rms_norm(
            ctx,
            &idx_k_raw,
            idx_w.k_norm.as_ref().unwrap(),
            eps,
            &mut idx_k,
            &mut rstd_k,
        )?;
        let mut idx_k_3d = idx_k.borrowed_view(&[t, 1, ihd]);
        apply_partial_rope_inplace(ctx, &mut idx_k_3d, yarn_cos_q, yarn_sin_q, ihd - 64)?;

        let mut idx_k_i8 = ctx.arena_alloc(&[t, ihd], DType::I8)?;
        let mut idx_k_sc_f32 = ctx.arena_alloc(&[t], DType::F32)?;
        let mut idx_k_sc_f16 = ctx.arena_alloc(&[t, 1], DType::F16)?;
        ops::dynamic_quant(ctx, &idx_k, &mut idx_k_i8, &mut idx_k_sc_f32)?;
        ops::cast(ctx, &idx_k_sc_f32.borrowed_view(&[t, 1]), &mut idx_k_sc_f16)?;
        scatter_flat_kv(ctx, &mut kv.index_k[src_slot], swa_slots_dev, &idx_k_i8)?;
        scatter_flat_scale(ctx, &mut kv.index_k_scale[src_slot], swa_slots_dev, &idx_k_sc_f16)?;

        let mut lat_3d = latent.borrowed_view(&[t, 1, hd]);
        apply_partial_rope_inplace(ctx, &mut lat_3d, yarn_cos_q, yarn_sin_q, hd - 64)?;
        scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], swa_slots_dev, &latent)?;
        return Ok(());
    }

    // Ratio == 2 (layers 2, 8, 14)
    let c2_slot = c2_source_slot(layer.role.layer_idx).unwrap();
    let t = x_bf16.shape[0];
    let mut x_f32 = ctx.arena_alloc(&[t, 5120], DType::F32)?;
    let mut c_kv = ctx.arena_alloc(&[t, hd], DType::F32)?;
    let mut c_gate = ctx.arena_alloc(&[t, hd], DType::F32)?;
    ops::cast(ctx, x_bf16, &mut x_f32)?;
    ops::matmul(ctx, &x_f32, &comp.wkv, &mut c_kv)?;
    ops::matmul(ctx, &x_f32, comp.wgate.as_ref().unwrap(), &mut c_gate)?;

    if c2_idx.m_pairs > 0 {
        let mp = c2_idx.m_pairs;
        let carry_rows = kv.c2_carry_kv[c2_slot].shape[0];
        let mut all_kv = ctx.arena_alloc(&[carry_rows + t, hd], DType::F32)?;
        let mut all_gate = ctx.arena_alloc(&[carry_rows + t, hd], DType::F32)?;
        ops::cat(
            ctx,
            vec![kv.c2_carry_kv[c2_slot].to_acl()?, c_kv.to_acl()?],
            0,
            &mut all_kv,
        )?;
        ops::cat(
            ctx,
            vec![kv.c2_carry_gate[c2_slot].to_acl()?, c_gate.to_acl()?],
            0,
            &mut all_gate,
        )?;

        let idx0_dev = c2_idx.idx0_dev.as_ref().unwrap();
        let idx1_dev = c2_idx.idx1_dev.as_ref().unwrap();
        let slots_dev = c2_idx.slots_dev.as_ref().unwrap();
        let rpos_dev = c2_idx.rpos_dev.as_ref().unwrap();

        let mut kv0 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut kv1 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut g0 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut g1 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        ops::index_select(ctx, &all_kv, 0, idx0_dev, &mut kv0)?;
        ops::index_select(ctx, &all_kv, 0, idx1_dev, &mut kv1)?;
        ops::index_select(ctx, &all_gate, 0, idx0_dev, &mut g0)?;
        ops::index_select(ctx, &all_gate, 0, idx1_dev, &mut g1)?;

        let mut diff_g = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut w0 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut diff_kv = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut scaled = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut pooled_f32 = ctx.arena_alloc(&[mp, hd], DType::F32)?;
        let mut pooled_bf16 = ctx.arena_alloc(&[mp, hd], DType::BF16)?;
        let mut latent = ctx.arena_alloc(&[mp, hd], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[mp, 1], DType::F32)?;

        ops::sub(ctx, &g0, &g1, &mut diff_g)?;
        ops::sigmoid(ctx, &diff_g, &mut w0)?;
        ops::sub(ctx, &kv0, &kv1, &mut diff_kv)?;
        ops::mul(ctx, &w0, &diff_kv, &mut scaled)?;
        ops::add(ctx, &kv1, &scaled, 1.0, &mut pooled_f32)?;
        ops::cast(ctx, &pooled_f32, &mut pooled_bf16)?;
        ops::rms_norm(ctx, &pooled_bf16, &comp.norm, eps, &mut latent, &mut rstd)?;

        // Gather F32 source YaRN RoPE cos/sin for `rope_pos` (`[mp, 1, 1, 64]`)
        let mut src_cos_2d = ctx.arena_alloc(&[mp, 64], DType::F32)?;
        let mut src_sin_2d = ctx.arena_alloc(&[mp, 64], DType::F32)?;
        ops::index_select(ctx, &rope.yarn_cos, 0, rpos_dev, &mut src_cos_2d)?;
        ops::index_select(ctx, &rope.yarn_sin, 0, rpos_dev, &mut src_sin_2d)?;
        let src_cos_4d = src_cos_2d.borrowed_view(&[mp, 1, 1, 64]);
        let src_sin_4d = src_sin_2d.borrowed_view(&[mp, 1, 1, 64]);

        let mut idx_k_raw = ctx.arena_alloc(&[mp, ihd], DType::BF16)?;
        let mut idx_k = ctx.arena_alloc(&[mp, ihd], DType::BF16)?;
        let mut rstd_k = ctx.arena_alloc(&[mp, 1], DType::F32)?;
        ops::matmul(ctx, &latent, idx_w.wk_nz.as_ref().unwrap(), &mut idx_k_raw)?;
        ops::rms_norm(
            ctx,
            &idx_k_raw,
            idx_w.k_norm.as_ref().unwrap(),
            eps,
            &mut idx_k,
            &mut rstd_k,
        )?;
        let mut idx_k_3d = idx_k.borrowed_view(&[mp, 1, ihd]);
        apply_partial_rope_inplace(ctx, &mut idx_k_3d, &src_cos_4d, &src_sin_4d, ihd - 64)?;

        let mut idx_k_i8 = ctx.arena_alloc(&[mp, ihd], DType::I8)?;
        let mut idx_k_sc_f32 = ctx.arena_alloc(&[mp], DType::F32)?;
        let mut idx_k_sc_f16 = ctx.arena_alloc(&[mp, 1], DType::F16)?;
        ops::dynamic_quant(ctx, &idx_k, &mut idx_k_i8, &mut idx_k_sc_f32)?;
        ops::cast(ctx, &idx_k_sc_f32.borrowed_view(&[mp, 1]), &mut idx_k_sc_f16)?;
        scatter_flat_kv(ctx, &mut kv.index_k[src_slot], slots_dev, &idx_k_i8)?;
        scatter_flat_scale(ctx, &mut kv.index_k_scale[src_slot], slots_dev, &idx_k_sc_f16)?;

        let mut lat_3d = latent.borrowed_view(&[mp, 1, hd]);
        apply_partial_rope_inplace(ctx, &mut lat_3d, &src_cos_4d, &src_sin_4d, hd - 64)?;
        scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], slots_dev, &latent)?;
    }

    if c2_idx.m_carry > 0 {
        let mc = c2_idx.m_carry;
        let src_dev = c2_idx.carry_src_dev.as_ref().unwrap();
        let dst_dev = c2_idx.carry_dst_dev.as_ref().unwrap();
        let mut sel_kv = ctx.arena_alloc(&[mc, hd], DType::F32)?;
        let mut sel_g = ctx.arena_alloc(&[mc, hd], DType::F32)?;
        ops::index_select(ctx, &c_kv, 0, src_dev, &mut sel_kv)?;
        ops::index_select(ctx, &c_gate, 0, src_dev, &mut sel_g)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_kv[c2_slot], dst_dev, &sel_kv)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_gate[c2_slot], dst_dev, &sel_g)?;
    }
    Ok(())
}

/// Static zero-branch C1/C2 compressor for `AclGraph` decode (`b_cap` rows, ZERO host calls, 100% capturable!).
#[allow(clippy::too_many_arguments)]
fn run_compressor_decode_static(
    ctx: &mut DeviceCtx,
    x_bf16: &Tensor, // [b_cap, 5120] BF16
    layer: &LayerWeights,
    rope: &RopeTables,
    yarn_cos_q: &Tensor, // [b_cap, 1, 1, 64] F32
    yarn_sin_q: &Tensor, // [b_cap, 1, 1, 64] F32
    gbuf: &DecodeGraphBufs,
    kv: &mut KvCachePool,
    eps: f64,
) -> Result<()> {
    let comp = layer.compressor.as_ref().unwrap();
    let idx_w = layer.indexer.as_ref().unwrap();
    let src_slot = kv_source_slot(layer.role.layer_idx).unwrap();
    let bc = gbuf.t_cap as i64;
    let hd = 512i64;
    let ihd = 128i64;

    if comp.ratio == 1 {
        let mut proj = ctx.arena_alloc(&[bc, hd], DType::BF16)?;
        let mut latent = ctx.arena_alloc(&[bc, hd], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[bc, 1], DType::F32)?;
        ops::matmul(ctx, x_bf16, &comp.wkv, &mut proj)?;
        ops::rms_norm(ctx, &proj, &comp.norm, eps, &mut latent, &mut rstd)?;

        let mut idx_k_raw = ctx.arena_alloc(&[bc, ihd], DType::BF16)?;
        let mut idx_k = ctx.arena_alloc(&[bc, ihd], DType::BF16)?;
        let mut rstd_k = ctx.arena_alloc(&[bc, 1], DType::F32)?;
        ops::matmul(ctx, &latent, idx_w.wk_nz.as_ref().unwrap(), &mut idx_k_raw)?;
        ops::rms_norm(
            ctx,
            &idx_k_raw,
            idx_w.k_norm.as_ref().unwrap(),
            eps,
            &mut idx_k,
            &mut rstd_k,
        )?;
        let mut idx_k_3d = idx_k.borrowed_view(&[bc, 1, ihd]);
        apply_partial_rope_inplace(ctx, &mut idx_k_3d, yarn_cos_q, yarn_sin_q, ihd - 64)?;

        let mut idx_k_i8 = ctx.arena_alloc(&[bc, ihd], DType::I8)?;
        let mut idx_k_sc_f32 = ctx.arena_alloc(&[bc], DType::F32)?;
        let mut idx_k_sc_f16 = ctx.arena_alloc(&[bc, 1], DType::F16)?;
        ops::dynamic_quant(ctx, &idx_k, &mut idx_k_i8, &mut idx_k_sc_f32)?;
        ops::cast(ctx, &idx_k_sc_f32.borrowed_view(&[bc, 1]), &mut idx_k_sc_f16)?;
        scatter_flat_kv(ctx, &mut kv.index_k[src_slot], &gbuf.swa_slots, &idx_k_i8)?;
        scatter_flat_scale(ctx, &mut kv.index_k_scale[src_slot], &gbuf.swa_slots, &idx_k_sc_f16)?;

        let mut lat_3d = latent.borrowed_view(&[bc, 1, hd]);
        apply_partial_rope_inplace(ctx, &mut lat_3d, yarn_cos_q, yarn_sin_q, hd - 64)?;
        scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], &gbuf.swa_slots, &latent)?;
        return Ok(());
    }

    // Ratio == 2 static zero-branch decode: every row reads carry (`seq_slot` or null `max_seqs`),
    // pools with `(c_kv, c_gate)`, writes to `c2_out_slots` (real or null block 0), and saves
    // `(c_kv, c_gate)` to `c2_carry_write_slots` (`seq_slot` for even pos or null `max_seqs`)!
    let c2_slot = c2_source_slot(layer.role.layer_idx).unwrap();
    let mut x_f32 = ctx.arena_alloc(&[bc, 5120], DType::F32)?;
    let mut c_kv = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut c_gate = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    ops::cast(ctx, x_bf16, &mut x_f32)?;
    ops::matmul(ctx, &x_f32, &comp.wkv, &mut c_kv)?;
    ops::matmul(ctx, &x_f32, comp.wgate.as_ref().unwrap(), &mut c_gate)?;

    let mut kv0 = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut g0 = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    if gbuf.q_len == 1 {
        ops::index_select(ctx, &kv.c2_carry_kv[c2_slot], 0, &gbuf.c2_carry_read_idx, &mut kv0)?;
        ops::index_select(ctx, &kv.c2_carry_gate[c2_slot], 0, &gbuf.c2_carry_read_idx, &mut g0)?;
    } else {
        // Multi-token verify: save full step (c_kv, c_gate) for exact post-verify carry commit,
        // and index from `cat([c_kv, kv.c2_carry_kv[c2_slot]], dim=0)`!
        ops::inplace_copy_acl(ctx, &gbuf.c2_step_kv[c2_slot].to_acl()?, &c_kv.to_acl()?)?;
        ops::inplace_copy_acl(ctx, &gbuf.c2_step_gate[c2_slot].to_acl()?, &c_gate.to_acl()?)?;
        let carry_rows = kv.c2_carry_kv[c2_slot].shape[0];
        let mut all_kv = ctx.arena_alloc(&[bc + carry_rows, hd], DType::F32)?;
        let mut all_gate = ctx.arena_alloc(&[bc + carry_rows, hd], DType::F32)?;
        ops::cat(ctx, vec![c_kv.to_acl()?, kv.c2_carry_kv[c2_slot].to_acl()?], 0, &mut all_kv)?;
        ops::cat(ctx, vec![c_gate.to_acl()?, kv.c2_carry_gate[c2_slot].to_acl()?], 0, &mut all_gate)?;
        ops::index_select(ctx, &all_kv, 0, &gbuf.c2_carry_read_idx, &mut kv0)?;
        ops::index_select(ctx, &all_gate, 0, &gbuf.c2_carry_read_idx, &mut g0)?;
    }

    let mut diff_g = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut w0 = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut diff_kv = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut scaled = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut pooled_f32 = ctx.arena_alloc(&[bc, hd], DType::F32)?;
    let mut pooled_bf16 = ctx.arena_alloc(&[bc, hd], DType::BF16)?;
    let mut latent = ctx.arena_alloc(&[bc, hd], DType::BF16)?;
    let mut rstd = ctx.arena_alloc(&[bc, 1], DType::F32)?;

    ops::sub(ctx, &g0, &c_gate, &mut diff_g)?;
    ops::sigmoid(ctx, &diff_g, &mut w0)?;
    ops::sub(ctx, &kv0, &c_kv, &mut diff_kv)?;
    ops::mul(ctx, &w0, &diff_kv, &mut scaled)?;
    ops::add(ctx, &c_kv, &scaled, 1.0, &mut pooled_f32)?;
    ops::cast(ctx, &pooled_f32, &mut pooled_bf16)?;
    ops::rms_norm(ctx, &pooled_bf16, &comp.norm, eps, &mut latent, &mut rstd)?;

    let mut src_cos_2d = ctx.arena_alloc(&[bc, 64], DType::F32)?;
    let mut src_sin_2d = ctx.arena_alloc(&[bc, 64], DType::F32)?;
    ops::index_select(ctx, &rope.yarn_cos, 0, &gbuf.c2_rope_pos, &mut src_cos_2d)?;
    ops::index_select(ctx, &rope.yarn_sin, 0, &gbuf.c2_rope_pos, &mut src_sin_2d)?;
    let src_cos_4d = src_cos_2d.borrowed_view(&[bc, 1, 1, 64]);
    let src_sin_4d = src_sin_2d.borrowed_view(&[bc, 1, 1, 64]);

    let mut idx_k_raw = ctx.arena_alloc(&[bc, ihd], DType::BF16)?;
    let mut idx_k = ctx.arena_alloc(&[bc, ihd], DType::BF16)?;
    let mut rstd_k = ctx.arena_alloc(&[bc, 1], DType::F32)?;
    ops::matmul(ctx, &latent, idx_w.wk_nz.as_ref().unwrap(), &mut idx_k_raw)?;
    ops::rms_norm(
        ctx,
        &idx_k_raw,
        idx_w.k_norm.as_ref().unwrap(),
        eps,
        &mut idx_k,
        &mut rstd_k,
    )?;
    let mut idx_k_3d = idx_k.borrowed_view(&[bc, 1, ihd]);
    apply_partial_rope_inplace(ctx, &mut idx_k_3d, &src_cos_4d, &src_sin_4d, ihd - 64)?;

    let mut idx_k_i8 = ctx.arena_alloc(&[bc, ihd], DType::I8)?;
    let mut idx_k_sc_f32 = ctx.arena_alloc(&[bc], DType::F32)?;
    let mut idx_k_sc_f16 = ctx.arena_alloc(&[bc, 1], DType::F16)?;
    ops::dynamic_quant(ctx, &idx_k, &mut idx_k_i8, &mut idx_k_sc_f32)?;
    ops::cast(ctx, &idx_k_sc_f32.borrowed_view(&[bc, 1]), &mut idx_k_sc_f16)?;
    scatter_flat_kv(ctx, &mut kv.index_k[src_slot], &gbuf.c2_out_slots, &idx_k_i8)?;
    scatter_flat_scale(ctx, &mut kv.index_k_scale[src_slot], &gbuf.c2_out_slots, &idx_k_sc_f16)?;

    let mut lat_3d = latent.borrowed_view(&[bc, 1, hd]);
    apply_partial_rope_inplace(ctx, &mut lat_3d, &src_cos_4d, &src_sin_4d, hd - 64)?;
    scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], &gbuf.c2_out_slots, &latent)?;

    // Save even tokens' carry for q_len == 1 (for q_len > 1, DSparkPropose commits exact accepted carry!)
    if gbuf.q_len == 1 {
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_kv[c2_slot], &gbuf.c2_carry_write_slots, &c_kv)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_gate[c2_slot], &gbuf.c2_carry_write_slots, &c_gate)?;
    }
    Ok(())
}

/// Zero-Sync Sequence-Parallel EP8 MoE with **Single-Collective Packed `AllGather(I8)`**
/// AND **`aux_stream` Concurrent `shared_experts` Overlap**!
/// ZERO `ctx.sync()`, ZERO D2H, ZERO CPU barrier, ZERO extra TP AllGather, 100% `AclGraph`-capturable!
#[allow(clippy::too_many_arguments)]
fn run_moe_ep8_zerosync(
    rank: usize,
    ctx: &mut DeviceCtx,
    x_norm_sp: &Tensor,      // [t_local, 5120] BF16
    zeros_ep_6_f32: &Tensor, // [8 * t_local, 6] F32 (pre-zeroed)
    layer: &LayerWeights,
    ep_comm: &HcclHandle,
    routed_scaling_factor: f32,
    swiglu_limit: f64,
    ffn_out_sp: &mut Tensor, // [t_local, 5120] BF16
) -> Result<()> {
    let t_local = x_norm_sp.shape[0];
    let t_ep = t_local * 8;
    let h = 5120i64;
    let k = 6i64;
    let pack_bytes = h + 52; // 5120 (x_i8) + 4 (x_sc) + 24 (topk_ids) + 24 (norm_w) = 5172 B (4B aligned!)
    let num_pairs = t_ep * k;
    let first_exp = (rank * 48) as i64;
    let last_exp = ((rank + 1) * 48) as i64;

    // 1. Single DynamicQuant shared by BOTH W8A8 shared experts AND EP8 routed experts!
    let mut x_i8_sp = ctx.arena_alloc(&[t_local, h], DType::I8)?;
    let mut x_sc_sp = ctx.arena_alloc(&[t_local], DType::F32)?;
    ops::dynamic_quant(ctx, x_norm_sp, &mut x_i8_sp, &mut x_sc_sp)?;

    // 2. Fork `aux_stream` to run W8A8 `shared_experts` CONCURRENTLY with Router + EP8 AllGather + Routed + ReduceScatter!
    let mut sh_gu = ctx.arena_alloc(&[t_local, 4608], DType::BF16)?;
    let mut sh_act = ctx.arena_alloc(&[t_local, 2304], DType::BF16)?;
    let mut sh_i8 = ctx.arena_alloc(&[t_local, 2304], DType::I8)?;
    let mut sh_sc = ctx.arena_alloc(&[t_local], DType::F32)?;
    let mut shared_out_sp = ctx.arena_alloc(&[t_local, h], DType::BF16)?;
    ctx.fork_aux()?;
    ctx.with_aux_stream(|ac| {
        ops::quant_matmul_w8a8(
            ac,
            &x_i8_sp,
            &layer.shared_experts.w13.weight_nz,
            &x_sc_sp,
            &layer.shared_experts.w13.weight_scale,
            &mut sh_gu,
        )?;
        ops::clipped_swiglu(ac, &sh_gu, swiglu_limit, &mut sh_act)?;
        ops::dynamic_quant(ac, &sh_act, &mut sh_i8, &mut sh_sc)?;
        ops::quant_matmul_w8a8(
            ac,
            &sh_i8,
            &layer.shared_experts.w2.weight_nz,
            &sh_sc,
            &layer.shared_experts.w2.weight_scale,
            &mut shared_out_sp,
        )
    })?;

    // 3. MoE Router (`sqrtsoftplus` + `gate_bias` -> top-6 -> gather -> renorm * 1.5)
    let mut logits_bf16 = ctx.arena_alloc(&[t_local, 384], DType::BF16)?;
    let mut logits_f32 = ctx.arena_alloc(&[t_local, 384], DType::F32)?;
    let mut sp = ctx.arena_alloc(&[t_local, 384], DType::F32)?;
    let mut scores = ctx.arena_alloc(&[t_local, 384], DType::F32)?;
    let mut choice = ctx.arena_alloc(&[t_local, 384], DType::F32)?;

    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;
    ops::cast(ctx, &logits_bf16, &mut logits_f32)?;
    ops::softplus(ctx, &logits_f32, &mut sp)?;
    ops::sqrt(ctx, &sp, &mut scores)?;
    ops::add(ctx, &scores, &layer.gate_bias, 1.0, &mut choice)?;

    let mut topk_dummy_v = ctx.arena_alloc(&[t_local, k], DType::F32)?;
    let mut topk_ids_i64 = ctx.arena_alloc(&[t_local, k], DType::I64)?;
    ops::topk(ctx, &choice, k, -1, true, true, &mut topk_dummy_v, &mut topk_ids_i64)?;

    let mut raw_w = ctx.arena_alloc(&[t_local, k], DType::F32)?;
    let mut sum_w = ctx.arena_alloc(&[t_local, 1], DType::F32)?;
    let mut norm_w = ctx.arena_alloc(&[t_local, k], DType::F32)?;
    ops::gather(ctx, &scores, -1, &topk_ids_i64, &mut raw_w)?;
    ops::reduce_sum(ctx, &raw_w, &[-1], true, &mut sum_w)?;
    ops::div(ctx, &raw_w, &sum_w, &mut norm_w)?;
    ops::inplace_muls(ctx, &mut norm_w, routed_scaling_factor)?;

    let mut topk_ids_i32 = ctx.arena_alloc(&[t_local, k], DType::I32)?;
    ops::cast(ctx, &topk_ids_i64, &mut topk_ids_i32)?;

    // 4. Pack `(x_i8_sp [5120], x_sc_sp [4], topk_ids_i32 [24], norm_w [24])` into ONE `[t_local, 5172]` I8 buffer
    // -> ONE SINGLE EP8 AllGather collective per layer (eliminates 40 HCCL launches per step!!)!
    let sc_b = x_sc_sp.borrowed_view_dtype(&[t_local, 4], DType::I8);
    let id_b = topk_ids_i32.borrowed_view_dtype(&[t_local, 24], DType::I8);
    let nw_b = norm_w.borrowed_view_dtype(&[t_local, 24], DType::I8);
    let mut pack_sp = ctx.arena_alloc(&[t_local, pack_bytes], DType::I8)?;
    ops::cat(
        ctx,
        vec![x_i8_sp.to_acl()?, sc_b.to_acl()?, id_b.to_acl()?, nw_b.to_acl()?],
        1,
        &mut pack_sp,
    )?;

    let pack_ep = ctx.arena_alloc(&[t_ep, pack_bytes], DType::I8)?;
    ep_comm.all_gather(
        pack_sp.buf.ptr,
        pack_ep.buf.ptr,
        (t_local * pack_bytes) as u64,
        DType::I8,
        ctx.stream,
    )?;

    // Unpack `pack_ep` -> `x_i8_ep [t_ep, 5120] I8` + `meta_ep [t_ep, 13] I32`
    let x_i8_ep = ctx.arena_alloc(&[t_ep, h], DType::I8)?;
    ops::inplace_copy_acl(ctx, &x_i8_ep.to_acl()?, &pack_ep.slice_last_dim_acl(0, h)?)?;
    let meta_ep_bytes = ctx.arena_alloc(&[t_ep, 52], DType::I8)?;
    ops::inplace_copy_acl(ctx, &meta_ep_bytes.to_acl()?, &pack_ep.slice_last_dim_acl(h, 52)?)?;
    let meta_ep = meta_ep_bytes.borrowed_view_dtype(&[t_ep, 13], DType::I32);

    let x_sc_ep_i32 = ctx.arena_alloc(&[t_ep, 1], DType::I32)?;
    ops::inplace_copy_acl(ctx, &x_sc_ep_i32.to_acl()?, &meta_ep.slice_last_dim_acl(0, 1)?)?;
    let x_sc_ep = x_sc_ep_i32.borrowed_view_dtype(&[t_ep], DType::F32);

    let topk_ids_ep = ctx.arena_alloc(&[t_ep, k], DType::I32)?;
    ops::inplace_copy_acl(ctx, &topk_ids_ep.to_acl()?, &meta_ep.slice_last_dim_acl(1, k)?)?;

    let norm_w_ep_i32 = ctx.arena_alloc(&[t_ep, k], DType::I32)?;
    ops::inplace_copy_acl(ctx, &norm_w_ep_i32.to_acl()?, &meta_ep.slice_last_dim_acl(7, k)?)?;
    let norm_w_ep = norm_w_ep_i32.borrowed_view_dtype(&[t_ep, k], DType::F32);

    // 5. On-device local-expert weight masking (`[first_exp, last_exp)`)
    let mut ge_lo = ctx.arena_alloc(&[t_ep, k], DType::Bool)?;
    let mut lt_hi = ctx.arena_alloc(&[t_ep, k], DType::Bool)?;
    let mut local_mask = ctx.arena_alloc(&[t_ep, k], DType::Bool)?;
    let mut masked_w_f32 = ctx.arena_alloc(&[t_ep, k], DType::F32)?;
    let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, k], DType::BF16)?;
    ops::ge_scalar_i32(ctx, &topk_ids_ep, first_exp as i32, &mut ge_lo)?;
    ops::lt_scalar_i32(ctx, &topk_ids_ep, last_exp as i32, &mut lt_hi)?;
    ops::bitwise_and(ctx, &ge_lo, &lt_hi, &mut local_mask)?;
    ops::s_where(ctx, &local_mask, &norm_w_ep, zeros_ep_6_f32, &mut masked_w_f32)?;
    ops::cast(ctx, &masked_w_f32, &mut masked_w_bf16)?;

    // 6. On-device local routing (`I8 -> I8`, `quant_mode = -1`, `expert_tokens` = I64 counts)
    let mut expanded_x_i8 = ctx.arena_alloc(&[num_pairs, h], DType::I8)?;
    let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
    let mut expert_tokens = ctx.arena_alloc(&[48], DType::I64)?;
    let mut expanded_scale = ctx.arena_alloc(&[num_pairs], DType::F32)?;
    ops::moe_init_routing_v3(
        ctx,
        &x_i8_ep,
        &topk_ids_ep,
        Some(&x_sc_ep),
        num_pairs,
        384,
        1,
        -1,
        [first_exp, last_exp],
        &mut expanded_x_i8,
        &mut expanded_row_idx,
        &mut expert_tokens,
        Some(&mut expanded_scale),
    )?;

    // 7. Local 48-expert Fused W4A8 NZ GMM1+SwiGLU+Quant (`aclnnGroupedMatmulSwigluQuantWeightNzV2`) -> W4A8 NZ GMM2!
    // Processes ONLY active local rows (`expert_tokens` counts), eliminating 2x zero_tensor + gmm1_bf16 + mid_bf16
    // + 87.5% zero-row elementwise work (~65 ms/step saved at C=32)!
    let mut mid_i8 = ctx.arena_alloc(&[num_pairs, 2304], DType::I8)?;
    let mut mid_sc = ctx.arena_alloc(&[num_pairs], DType::F32)?;
    ops::grouped_matmul_swiglu_quant_w4a8_nz(
        ctx,
        &expanded_x_i8,
        &layer.routed_experts.w13_nz,
        &layer.routed_experts.w13_scale_i64,
        &layer.routed_experts.w13_scale_bias,
        &expanded_scale,
        &expert_tokens,
        1,
        &mut mid_i8,
        &mut mid_sc,
    )?;

    let mut gmm2_out = ctx.arena_alloc(&[num_pairs, h], DType::BF16)?;
    ops::grouped_matmul_w4a8_nz(
        ctx,
        &mid_i8,
        &layer.routed_experts.w2_nz,
        &layer.routed_experts.w2_scale_i64,
        &layer.routed_experts.w2_scale_bias,
        &mid_sc,
        &expert_tokens,
        1,
        &mut gmm2_out,
    )?;

    // 8. Local unpermute with masked weights -> EP8 ReduceScatter(BF16) -> join `aux_stream` -> += shared_out_sp!
    let mut routed_ep = ctx.arena_alloc(&[t_ep, h], DType::BF16)?;
    ops::moe_token_unpermute(
        ctx,
        &gmm2_out,
        &expanded_row_idx,
        Some(&masked_w_bf16),
        &mut routed_ep,
    )?;
    ep_comm.reduce_scatter_sum(
        routed_ep.buf.ptr,
        ffn_out_sp.buf.ptr,
        (t_local * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    ctx.join_aux()?;
    ops::inplace_add(ctx, ffn_out_sp, &shared_out_sp, 1.0)?;
    Ok(())
}

/// Persistent buffers below `loop_mark` for `AlltoAllV` fallback (only used when `t_ep > ZEROSYNC_MOE_MAX_T_EP`).
struct AlltoAllFallbackBufs {
    permuted_send: Tensor,
    sorted_idx_send: Tensor,
    topk_w_bf16: Tensor,
    shared_out: Tensor,
}

/// Sequence-parallel `AlltoAllV` EP8 MoE fallback for huge prefill chunks (`t_ep > 1536`).
#[allow(clippy::too_many_arguments)]
fn run_moe_ep8_alltoallv(
    rank: usize,
    ctx: &mut DeviceCtx,
    loop_mark: usize,
    fb: &mut AlltoAllFallbackBufs,
    x_norm_sp: &Tensor, // [t_local, 5120] BF16
    layer: &LayerWeights,
    ep_comm: &HcclHandle,
    sync: &SharedSync,
    routed_scaling_factor: f32,
    swiglu_limit: f64,
    ffn_out_sp: &mut Tensor, // [t_local, 5120] BF16
) -> Result<()> {
    let t_local = x_norm_sp.shape[0] as usize;
    let h = 5120usize;

    let mut x_i8 = ctx.arena_alloc(&[t_local as i64, h as i64], DType::I8)?;
    let mut x_sc = ctx.arena_alloc(&[t_local as i64], DType::F32)?;
    ops::dynamic_quant(ctx, x_norm_sp, &mut x_i8, &mut x_sc)?;

    let mut sh_gu = ctx.arena_alloc(&[t_local as i64, 4608], DType::BF16)?;
    ops::quant_matmul_w8a8(
        ctx,
        &x_i8,
        &layer.shared_experts.w13.weight_nz,
        &x_sc,
        &layer.shared_experts.w13.weight_scale,
        &mut sh_gu,
    )?;
    let mut sh_act = ctx.arena_alloc(&[t_local as i64, 2304], DType::BF16)?;
    ops::clipped_swiglu(ctx, &sh_gu, swiglu_limit, &mut sh_act)?;

    let mut sh_i8 = ctx.arena_alloc(&[t_local as i64, 2304], DType::I8)?;
    let mut sh_sc = ctx.arena_alloc(&[t_local as i64], DType::F32)?;
    ops::dynamic_quant(ctx, &sh_act, &mut sh_i8, &mut sh_sc)?;

    ops::quant_matmul_w8a8(
        ctx,
        &sh_i8,
        &layer.shared_experts.w2.weight_nz,
        &sh_sc,
        &layer.shared_experts.w2.weight_scale,
        &mut fb.shared_out,
    )?;

    let mut logits_bf16 = ctx.arena_alloc(&[t_local as i64, 384], DType::BF16)?;
    let mut logits_f32 = ctx.arena_alloc(&[t_local as i64, 384], DType::F32)?;
    let mut sp = ctx.arena_alloc(&[t_local as i64, 384], DType::F32)?;
    let mut scores = ctx.arena_alloc(&[t_local as i64, 384], DType::F32)?;
    let mut choice = ctx.arena_alloc(&[t_local as i64, 384], DType::F32)?;

    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;
    ops::cast(ctx, &logits_bf16, &mut logits_f32)?;
    ops::softplus(ctx, &logits_f32, &mut sp)?;
    ops::sqrt(ctx, &sp, &mut scores)?;
    ops::add(ctx, &scores, &layer.gate_bias, 1.0, &mut choice)?;

    let mut topk_dummy_v = ctx.arena_alloc(&[t_local as i64, 6], DType::F32)?;
    let mut topk_ids_i64 = ctx.arena_alloc(&[t_local as i64, 6], DType::I64)?;
    ops::topk(ctx, &choice, 6, -1, true, true, &mut topk_dummy_v, &mut topk_ids_i64)?;

    let mut raw_w = ctx.arena_alloc(&[t_local as i64, 6], DType::F32)?;
    let mut sum_w = ctx.arena_alloc(&[t_local as i64, 1], DType::F32)?;
    let mut norm_w = ctx.arena_alloc(&[t_local as i64, 6], DType::F32)?;
    ops::gather(ctx, &scores, -1, &topk_ids_i64, &mut raw_w)?;
    ops::reduce_sum(ctx, &raw_w, &[-1], true, &mut sum_w)?;
    ops::div(ctx, &raw_w, &sum_w, &mut norm_w)?;
    ops::inplace_muls(ctx, &mut norm_w, routed_scaling_factor)?;
    ops::cast(ctx, &norm_w, &mut fb.topk_w_bf16)?;

    let mut topk_ids_i32 = ctx.arena_alloc(&[t_local as i64, 6], DType::I32)?;
    ops::cast(ctx, &topk_ids_i64, &mut topk_ids_i32)?;

    let num_pairs = t_local * 6;
    ops::moe_token_permute(
        ctx,
        x_norm_sp,
        &topk_ids_i32,
        num_pairs as i64,
        &mut fb.permuted_send,
        &mut fb.sorted_idx_send,
    )?;

    ctx.sync()?;
    let mut host_ids = vec![0i32; num_pairs];
    topk_ids_i32.buf.copy_to_host(&mut host_ids)?;
    ctx.arena_reset_to(loop_mark);

    let mut my_counts = [0i32; 384];
    for &eid in &host_ids {
        if (0..384).contains(&eid) {
            my_counts[eid as usize] += 1;
        }
    }
    {
        let mut g = sync.ep_expert_counts.lock().unwrap();
        g[rank] = my_counts;
    }
    sync.barrier_all.wait();
    let all_counts = *sync.ep_expert_counts.lock().unwrap();
    sync.barrier_all.wait();

    let mut send_counts_el = [0u64; 8];
    let mut recv_counts_el = [0u64; 8];
    let mut sdispls = [0u64; 8];
    let mut rdispls = [0u64; 8];
    let mut s_acc = 0u64;
    let mut r_acc = 0u64;
    let mut recv_local_eids: Vec<i32> = Vec::new();
    let mut group_list_host = [0i64; 48];

    for peer in 0..8 {
        let mut st = 0u64;
        for e in (peer * 48)..((peer + 1) * 48) {
            st += all_counts[rank][e] as u64;
        }
        send_counts_el[peer] = st * (h as u64);
        sdispls[peer] = s_acc;
        s_acc += send_counts_el[peer];

        let mut rt = 0u64;
        for le in 0..48 {
            let c = all_counts[peer][rank * 48 + le] as u64;
            rt += c;
            group_list_host[le] += c as i64;
            for _ in 0..c {
                recv_local_eids.push(le as i32);
            }
        }
        recv_counts_el[peer] = rt * (h as u64);
        rdispls[peer] = r_acc;
        r_acc += recv_counts_el[peer];
    }

    let m_recv = recv_local_eids.len();
    let alloc_recv = m_recv.max(1);
    let recv_buf = ctx.arena_alloc(&[alloc_recv as i64, h as i64], DType::BF16)?;

    ep_comm.all_to_all_v(
        fb.permuted_send.buf.ptr,
        &send_counts_el,
        &sdispls,
        recv_buf.buf.ptr,
        &recv_counts_el,
        &rdispls,
        DType::BF16,
        ctx.stream,
    )?;

    let mut send_back_buf = ctx.arena_alloc(&[alloc_recv as i64, h as i64], DType::BF16)?;
    if m_recv > 0 {
        let recv_eids_dev = ctx.arena_from_slice(&[m_recv as i64, 1], DType::I32, &recv_local_eids)?;
        let group_list_dev = ctx.arena_from_slice(&[48], DType::I64, &group_list_host)?;

        let mut sorted_recv = ctx.arena_alloc(&[m_recv as i64, h as i64], DType::BF16)?;
        let mut recv_sorted_idx = ctx.arena_alloc(&[m_recv as i64], DType::I32)?;
        ops::moe_token_permute(
            ctx,
            &recv_buf,
            &recv_eids_dev,
            m_recv as i64,
            &mut sorted_recv,
            &mut recv_sorted_idx,
        )?;

        let mut sorted_i8 = ctx.arena_alloc(&[m_recv as i64, h as i64], DType::I8)?;
        let mut sorted_sc = ctx.arena_alloc(&[m_recv as i64], DType::F32)?;
        ops::dynamic_quant(ctx, &sorted_recv, &mut sorted_i8, &mut sorted_sc)?;

        let mut mid_i8 = ctx.arena_alloc(&[m_recv as i64, 2304], DType::I8)?;
        let mut mid_sc = ctx.arena_alloc(&[m_recv as i64], DType::F32)?;
        ops::grouped_matmul_swiglu_quant_w4a8_nz(
            ctx,
            &sorted_i8,
            &layer.routed_experts.w13_nz,
            &layer.routed_experts.w13_scale_i64,
            &layer.routed_experts.w13_scale_bias,
            &sorted_sc,
            &group_list_dev,
            1,
            &mut mid_i8,
            &mut mid_sc,
        )?;

        let mut gmm2_out = ctx.arena_alloc(&[m_recv as i64, h as i64], DType::BF16)?;
        ops::grouped_matmul_w4a8_nz(
            ctx,
            &mid_i8,
            &layer.routed_experts.w2_nz,
            &layer.routed_experts.w2_scale_i64,
            &layer.routed_experts.w2_scale_bias,
            &mid_sc,
            &group_list_dev,
            1,
            &mut gmm2_out,
        )?;
        ops::moe_token_unpermute(ctx, &gmm2_out, &recv_sorted_idx, None, &mut send_back_buf)?;
    }

    let combined_perm = ctx.arena_alloc(&[num_pairs as i64, h as i64], DType::BF16)?;
    ep_comm.all_to_all_v(
        send_back_buf.buf.ptr,
        &recv_counts_el,
        &rdispls,
        combined_perm.buf.ptr,
        &send_counts_el,
        &sdispls,
        DType::BF16,
        ctx.stream,
    )?;

    ops::moe_token_unpermute(
        ctx,
        &combined_perm,
        &fb.sorted_idx_send,
        Some(&fb.topk_w_bf16),
        ffn_out_sp,
    )?;
    ops::inplace_add(ctx, ffn_out_sp, &fb.shared_out, 1.0)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Path 1: Native 40-Layer AclGraph Decode (`FULL_DECODE_ONLY`, Zero-Sync!)
// ---------------------------------------------------------------------------

/// Recordable 40-layer + final-norm + LM-head + top-1 decode body.
/// Uses ONLY `gbuf.*`, `weights.*`, `rope.*`, `kv.*`, and `ctx.graph_arena` — ZERO host calls!
#[allow(clippy::too_many_arguments)]
fn run_decode_graph_body(
    rank: usize,
    key: DecodeGraphKey,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    gbuf: &mut DecodeGraphBufs,
) -> Result<()> {
    ctx.set_use_graph_arena(true);
    let tc = &cfg.text_config;
    let bc = gbuf.t_cap as i64; // total token count = b_cap * q_len
    let ql = key.q_len as i64;
    let tl = gbuf.t_local_ep as i64;
    let tp_size = mode.tp_size();
    let t_dp_pad = tl * (tp_size as i64);
    let h = tc.hidden_size as i64; // 5120
    let hc = tc.hc_mult as i64; // 4
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let n_local_groups = (tc.o_groups / tp_size) as i64;
    let head_dim = tc.head_dim as i64; // 512
    let eps = tc.rms_norm_eps;
    let hc_eps = tc.hc_eps;
    let sinkhorn_iters = tc.hc_sinkhorn_iters as i64;
    let softmax_scale = (tc.head_dim as f64).powf(-0.5);
    let idx_w_scale = (tc.index_head_dim as f32).powf(-0.5) * (tc.index_n_heads as f32).powf(-0.5);

    // Pre-gather F32 RoPE tables `[bc, 1, 1, 64]` (below `loop_mark`)
    let gather_rope = |ctx: &mut DeviceCtx, tbl: &Tensor| -> Result<Tensor> {
        let mut r2d = ctx.arena_alloc(&[bc, 64], DType::F32)?;
        ops::index_select(ctx, tbl, 0, &gbuf.positions, &mut r2d)?;
        Ok(r2d.borrowed_view(&[bc, 1, 1, 64]))
    };
    let swa_cos = gather_rope(ctx, &rope.swa_cos)?;
    let swa_sin = gather_rope(ctx, &rope.swa_sin)?;
    let swa_neg_sin = gather_rope(ctx, &rope.swa_neg_sin)?;
    let yarn_cos = gather_rope(ctx, &rope.yarn_cos)?;
    let yarn_sin = gather_rope(ctx, &rope.yarn_sin)?;
    let yarn_neg_sin = gather_rope(ctx, &rope.yarn_neg_sin)?;

    // Shared sparse index buffers across layers (below `loop_mark`)
    let mut shared_topk_idx = ctx.arena_alloc(&[bc, 1, tc.index_topk as i64], DType::I32)?;
    ops::inplace_fill_i32(ctx, &mut shared_topk_idx, -1)?;
    let mut shared_cand_blocks =
        ctx.arena_alloc(&[bc, 1, tc.candidate_topk_blocks as i64], DType::I32)?;
    ops::inplace_fill_i32(ctx, &mut shared_cand_blocks, -1)?;
    let mut shared_cand_len = ctx.arena_alloc(&[bc, 1], DType::I32)?;
    ops::zero_tensor(ctx, &mut shared_cand_len)?;

    // 1. Sequence-Parallel Embedding (`[tl, 4, 5120]`) + initial `pre_mix_sp` (`[tl, 4]`)
    let mut emb_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    ops::embedding(ctx, &weights.embed, &gbuf.token_ids_sp, &mut emb_sp)?;

    let mut hidden_sp = ctx.arena_alloc(&[tl, hc, h], DType::BF16)?;
    let mut hidden_next_sp = ctx.arena_alloc(&[tl, hc, h], DType::BF16)?;
    {
        let emb_3d = emb_sp.borrowed_view(&[tl, 1, h]);
        ops::cat(
            ctx,
            vec![emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?],
            1,
            &mut hidden_sp,
        )?;
    }
    let mut pre_mix_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;
    let mut next_pre_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;
    ops::inplace_copy_acl(ctx, &pre_mix_sp.to_acl()?, &gbuf.pre_mix_init_sp.to_acl()?)?;

    // Persistent working buffers below `loop_mark`
    let mut x_in_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut x_norm_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut rstd_sp = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    let mut h_post_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;
    let mut h_res_sp = ctx.arena_alloc(&[tl, hc * hc], DType::F32)?;
    let mut hc_bn_sp = ctx.arena_alloc(&[tl, (2 + hc) * hc], DType::F32)?;
    let mut inv_rms_sp = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    let mut sum_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc], DType::F32)?;
    let mut norm_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc, hc], DType::F32)?;

    let x_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    let mut o_b_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    ops::zero_tensor(ctx, &mut o_b_pad)?;
    let o_b_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut ffn_out_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;

    let mut q_a = ctx.arena_alloc(&[bc, tc.q_lora_rank as i64], DType::BF16)?;
    let mut qr_i8 = ctx.arena_alloc(&[bc, tc.q_lora_rank as i64], DType::I8)?;
    let mut qr_sc = ctx.arena_alloc(&[bc], DType::F32)?;
    let mut q_flat = ctx.arena_alloc(&[bc, n_local_heads * head_dim], DType::BF16)?;
    let mut kv_raw = ctx.arena_alloc(&[bc, head_dim], DType::BF16)?;
    let mut kv_normed = ctx.arena_alloc(&[bc, head_dim], DType::BF16)?;
    let mut rstd_kv = ctx.arena_alloc(&[bc, 1], DType::F32)?;
    let mut attn_out = ctx.arena_alloc(&[bc, n_local_heads, head_dim], DType::BF16)?;
    let mut o_a_3d = ctx.arena_alloc(&[bc, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?;

    // Optional DSpark target aux hidden state capture buffers (layers 37, 38, 39, `[tl, 5120]` BF16)
    let mut dspark_aux_sp: Vec<Tensor> = if weights.dspark.is_some() {
        vec![
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
        ]
    } else {
        Vec::new()
    };

    let loop_mark = ctx.arena_mark();

    // 2. All 40 layers (stream-ordered scratch reset to `loop_mark` every layer -> < 50 MiB total!)
    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        ctx.arena_reset_to(loop_mark);
        let role = &layer.role;

        // Capture mean-pooled HC residual entering target layers 37, 38, 39 for DSpark MTP!
        if !dspark_aux_sp.is_empty() && (37..=39).contains(&layer_idx) {
            ops::mean(ctx, &hidden_sp, &[1], false, &mut dspark_aux_sp[layer_idx - 37])?;
        }

        // 2a. Engram on SP rows `[tl, 4, 5120]`
        if let Some(slot) = role.engram_slot {
            let lookup = if slot == 0 {
                &gbuf.engram_l1_sp
            } else {
                &gbuf.engram_l14_sp
            };
            run_engram_layer(
                ctx,
                &mut hidden_sp,
                lookup,
                &gbuf.engram_mask_sp,
                weights,
                layer,
                eps,
            )?;
        }

        // 2b. Attention mHC Pre + RMSNorm on SP rows `[tl]` -> TP AllGather -> `[bc, 5120]`
        ops::mhc_pre_sinkhorn_v2(
            ctx,
            &hidden_sp,
            &layer.hc_attn.fn_w,
            &layer.hc_attn.scale,
            &layer.hc_attn.base,
            Some(&pre_mix_sp),
            hc,
            sinkhorn_iters,
            hc_eps,
            eps,
            &mut x_in_sp,
            &mut h_post_sp,
            &mut h_res_sp,
            &mut next_pre_sp,
            &mut hc_bn_sp,
            &mut inv_rms_sp,
            &mut sum_out_sp,
            &mut norm_out_sp,
        )?;
        ops::rms_norm(ctx, &x_in_sp, &layer.attn_norm, eps, &mut x_norm_sp, &mut rstd_sp)?;

        tp_comm.all_gather(
            x_norm_sp.buf.ptr,
            x_norm_pad.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        let x_norm = x_norm_pad.borrowed_view(&[bc, h]);

        // 2c. Q & SWA KV projections (overlapped across `main_stream` + `aux_stream`, fused `rms_norm_dynamic_quant`!)
        let (cos_cur, sin_cur, nsin_cur) = if role.compress_ratio > 0 {
            (&yarn_cos, &yarn_sin, &yarn_neg_sin)
        } else {
            (&swa_cos, &swa_sin, &swa_neg_sin)
        };

        // Fork `aux_stream` for SWA KV (`wkv -> kv_norm -> RoPE -> scatter`) concurrently with Q projections!
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::matmul(ac, &x_norm, &layer.wkv_nz, &mut kv_raw)?;
            ops::rms_norm(ac, &kv_raw, &layer.kv_norm, eps, &mut kv_normed, &mut rstd_kv)?;
            let mut kv_3d = kv_normed.borrowed_view(&[bc, 1, head_dim]);
            apply_partial_rope_inplace(ac, &mut kv_3d, cos_cur, sin_cur, head_dim - 64)?;
            scatter_flat_kv(ac, &mut kv.swa_kv[layer_idx], &gbuf.swa_slots, &kv_normed)
        })?;

        ops::matmul(ctx, &x_norm, &layer.wq_a_nz, &mut q_a)?;
        ops::rms_norm_dynamic_quant(ctx, &q_a, &layer.q_norm, eps, &mut qr_i8, &mut qr_sc)?;
        ops::quant_matmul_w8a8(
            ctx,
            &qr_i8,
            &layer.wq_b.weight_nz,
            &qr_sc,
            &layer.wq_b.weight_scale,
            &mut q_flat,
        )?;
        // DeepSeek-V4.1 has NO post-wq_b Q RMSNorm (unlike V4.0) — apply RoPE directly to q_flat!
        let mut q_3d = q_flat.borrowed_view(&[bc, n_local_heads, head_dim]);
        apply_partial_rope_inplace(ctx, &mut q_3d, cos_cur, sin_cur, head_dim - 64)?;
        ctx.join_aux()?;

        // 2d. Static zero-branch Compressor & Long KV / Indexer K cache updates
        if role.is_kv_source {
            run_compressor_decode_static(
                ctx,
                &x_norm,
                layer,
                rope,
                &yarn_cos,
                &yarn_sin,
                gbuf,
                kv,
                eps,
            )?;
        }

        // 2e. Sparse index selection
        let active_cmp_indices: Option<&Tensor> = if role.compress_ratio == 0 {
            None
        } else if role.compress_ratio == 2 && !key.has_c2 {
            None
        } else {
            if role.is_index_source {
                if role.compress_ratio == 2 {
                    if !key.use_qli_c2 {
                        ops::inplace_copy_acl(
                            ctx,
                            &shared_topk_idx.to_acl()?,
                            &gbuf.short_c2_idx.to_acl()?,
                        )?;
                    } else {
                        let idx_w = layer.indexer.as_ref().unwrap();
                        let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                        let mut iq_flat = ctx.arena_alloc(&[bc, 32 * 128], DType::BF16)?;
                        ops::quant_matmul_w8a8(
                            ctx,
                            &qr_i8,
                            &idx_w.wq_b.weight_nz,
                            &qr_sc,
                            &idx_w.wq_b.weight_scale,
                            &mut iq_flat,
                        )?;
                        let mut iq_3d = iq_flat.borrowed_view(&[bc, 32, 128]);
                        apply_partial_rope_inplace(ctx, &mut iq_3d, &yarn_cos, &yarn_sin, 64)?;
                        let iq_2d_rows = iq_flat.borrowed_view(&[bc * 32, 128]);
                        let mut iq_i8_2d = ctx.arena_alloc(&[bc * 32, 128], DType::I8)?;
                        let mut iq_sc_f32 = ctx.arena_alloc(&[bc * 32], DType::F32)?;
                        ops::dynamic_quant(ctx, &iq_2d_rows, &mut iq_i8_2d, &mut iq_sc_f32)?;
                        let iq_i8 = iq_i8_2d.borrowed_view(&[bc, 32, 128]);
                        let mut iq_sc_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                        ops::cast(ctx, &iq_sc_f32.borrowed_view(&[bc, 32]), &mut iq_sc_f16)?;

                        let mut iw_bf16 = ctx.arena_alloc(&[bc, 32], DType::BF16)?;
                        let mut iw_f32 = ctx.arena_alloc(&[bc, 32], DType::F32)?;
                        let mut iw_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                        ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;
                        ops::cast(ctx, &iw_bf16, &mut iw_f32)?;
                        ops::inplace_muls(ctx, &mut iw_f32, idx_w_scale)?;
                        ops::cast(ctx, &iw_f32, &mut iw_f16)?;

                        if key.q_len == 1 {
                            // For q_len=1 decode, every entry in `c2_seq_lens` is strictly causal -> cmp_ratio=1, None!
                            ops::quant_lightning_indexer_v3(
                                ctx,
                                &iq_i8,
                                &kv.index_k[src_slot],
                                &iw_f16,
                                &iq_sc_f16,
                                &kv.index_k_scale[src_slot],
                                &gbuf.cu_seqlens_q,
                                &gbuf.c2_seq_lens,
                                None,
                                &gbuf.c2_bt,
                                &gbuf.qli_meta_c2,
                                tc.index_topk as i64,
                                1,
                                1,
                                -1,
                                -1,
                                &mut shared_topk_idx,
                                None,
                                None,
                            )?;
                        } else {
                            // Multi-token verify (`q_len > 1`): exact causal C2 QLI with `cmp_ratio=2` + zero-padded 64 heads!
                            let mut z_iq = ctx.arena_alloc(&[bc, 32, 128], DType::I8)?;
                            ops::zero_tensor(ctx, &mut z_iq)?;
                            let mut iq_64 = ctx.arena_alloc(&[bc, 64, 128], DType::I8)?;
                            ops::cat(ctx, vec![iq_i8.to_acl()?, z_iq.to_acl()?], 1, &mut iq_64)?;
                            let mut z_16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                            ops::zero_tensor(ctx, &mut z_16)?;
                            let mut iq_sc_64 = ctx.arena_alloc(&[bc, 64], DType::F16)?;
                            ops::cat(ctx, vec![iq_sc_f16.to_acl()?, z_16.to_acl()?], 1, &mut iq_sc_64)?;
                            let mut iw_64 = ctx.arena_alloc(&[bc, 64], DType::F16)?;
                            ops::cat(ctx, vec![iw_f16.to_acl()?, z_16.to_acl()?], 1, &mut iw_64)?;

                            ops::quant_lightning_indexer_v3(
                                ctx,
                                &iq_64,
                                &kv.index_k[src_slot],
                                &iw_64,
                                &iq_sc_64,
                                &kv.index_k_scale[src_slot],
                                &gbuf.cu_seqlens_q,
                                &gbuf.c2_seq_lens,
                                Some(&gbuf.c2_residual),
                                &gbuf.c2_bt,
                                &gbuf.qli_meta_c2,
                                tc.index_topk as i64,
                                ql,
                                2,
                                -1,
                                -1,
                                &mut shared_topk_idx,
                                None,
                                None,
                            )?;
                        }
                    }
                } else if !key.use_qli_c1 {
                    ops::inplace_copy_acl(
                        ctx,
                        &shared_topk_idx.to_acl()?,
                        &gbuf.short_c1_idx.to_acl()?,
                    )?;
                } else {
                    let idx_w = layer.indexer.as_ref().unwrap();
                    let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                    let mut iq_flat = ctx.arena_alloc(&[bc, 32 * 128], DType::BF16)?;
                    ops::quant_matmul_w8a8(
                        ctx,
                        &qr_i8,
                        &idx_w.wq_b.weight_nz,
                        &qr_sc,
                        &idx_w.wq_b.weight_scale,
                        &mut iq_flat,
                    )?;
                    let mut iq_3d = iq_flat.borrowed_view(&[bc, 32, 128]);
                    apply_partial_rope_inplace(ctx, &mut iq_3d, &yarn_cos, &yarn_sin, 64)?;
                    let iq_2d_rows = iq_flat.borrowed_view(&[bc * 32, 128]);
                    let mut iq_i8_2d = ctx.arena_alloc(&[bc * 32, 128], DType::I8)?;
                    let mut iq_sc_f32 = ctx.arena_alloc(&[bc * 32], DType::F32)?;
                    ops::dynamic_quant(ctx, &iq_2d_rows, &mut iq_i8_2d, &mut iq_sc_f32)?;
                    let iq_i8 = iq_i8_2d.borrowed_view(&[bc, 32, 128]);
                    let mut iq_sc_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                    ops::cast(ctx, &iq_sc_f32.borrowed_view(&[bc, 32]), &mut iq_sc_f16)?;

                    let mut iw_bf16 = ctx.arena_alloc(&[bc, 32], DType::BF16)?;
                    let mut iw_f32 = ctx.arena_alloc(&[bc, 32], DType::F32)?;
                    let mut iw_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                    ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;
                    ops::cast(ctx, &iw_bf16, &mut iw_f32)?;
                    ops::inplace_muls(ctx, &mut iw_f32, idx_w_scale)?;
                    ops::cast(ctx, &iw_f32, &mut iw_f16)?;

                    if role.is_candidate_source {
                        ops::quant_lightning_indexer_v3(
                            ctx,
                            &iq_i8,
                            &kv.index_k[src_slot],
                            &iw_f16,
                            &iq_sc_f16,
                            &kv.index_k_scale[src_slot],
                            &gbuf.cu_seqlens_q,
                            &gbuf.swa_seq_lens,
                            None,
                            &gbuf.swa_bt,
                            &gbuf.qli_meta_c1_cand,
                            tc.index_topk as i64,
                            ql,
                            1,
                            tc.candidate_topk_blocks as i64,
                            tc.candidate_block_size as i64,
                            &mut shared_topk_idx,
                            Some(&mut shared_cand_blocks),
                            Some(&mut shared_cand_len),
                        )?;
                    } else {
                        ops::quant_sparse_lightning_indexer(
                            ctx,
                            &iq_i8,
                            &kv.index_k[src_slot],
                            &iw_f16,
                            &iq_sc_f16,
                            &kv.index_k_scale[src_slot],
                            &gbuf.cu_seqlens_q,
                            &gbuf.swa_seq_lens,
                            None,
                            &gbuf.swa_bt,
                            &gbuf.qsli_meta_c1,
                            &shared_cand_blocks,
                            Some(&shared_cand_len),
                            tc.index_topk as i64,
                            ql,
                            1,
                            tc.candidate_block_size as i64,
                            &mut shared_topk_idx,
                        )?;
                    }
                }
            }
            Some(&shared_topk_idx)
        };

        // 2f. Sparse Flash MLA Attention
        if let Some(cmp_idx) = active_cmp_indices {
            let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
            let (cmp_bt, cmp_sl, cmp_res_opt, meta_t) = if role.compress_ratio == 2 {
                (&gbuf.c2_bt, &gbuf.c2_seq_lens, Some(&gbuf.c2_residual), &gbuf.smla_meta_c2)
            } else {
                (&gbuf.swa_bt, &gbuf.swa_seq_lens, None, &gbuf.smla_meta_c1)
            };
            ops::sparse_flash_mla(
                ctx,
                &q_3d,
                &kv.swa_kv[layer_idx],
                Some(&kv.long_kv[src_slot]),
                Some(cmp_idx),
                &gbuf.swa_bt,
                Some(cmp_bt),
                &gbuf.cu_seqlens_q,
                &gbuf.swa_seq_lens,
                Some(cmp_sl),
                cmp_res_opt,
                &layer.attn_sink,
                meta_t,
                softmax_scale,
                role.compress_ratio as i64,
                4,
                3,
                127,
                0,
                &mut attn_out,
            )?;
        } else {
            ops::sparse_flash_mla(
                ctx,
                &q_3d,
                &kv.swa_kv[layer_idx],
                None,
                None,
                &gbuf.swa_bt,
                None,
                &gbuf.cu_seqlens_q,
                &gbuf.swa_seq_lens,
                None,
                None,
                &layer.attn_sink,
                &gbuf.smla_meta_swa,
                softmax_scale,
                0,
                4,
                0,
                127,
                0,
                &mut attn_out,
            )?;
        }

        // 2g. Inverse RoPE
        apply_partial_rope_inplace(ctx, &mut attn_out, cos_cur, nsin_cur, head_dim - 64)?;

        // 2h. Grouped O-projection -> TP ReduceScatter (`[t_dp_pad, 5120] -> [tl, 5120]`)
        if let Some(ref wo_a_2d) = layer.wo_a_2d_nz {
            let o_in_2d = attn_out.borrowed_view(&[bc, 4096]);
            let mut o_a_2d = o_a_3d.borrowed_view(&[bc, tc.o_lora_rank as i64]);
            ops::matmul(ctx, &o_in_2d, wo_a_2d, &mut o_a_2d)?;
        } else {
            let o_in_3d = attn_out.borrowed_view(&[bc, n_local_groups, 4096]);
            ops::transpose_batch_matmul(
                ctx,
                &o_in_3d,
                &layer.wo_a,
                &[1, 0, 2],
                &[0, 1, 2],
                &[1, 0, 2],
                &mut o_a_3d,
            )?;
        }
        let o_a_flat = o_a_3d.borrowed_view(&[bc, n_local_groups * (tc.o_lora_rank as i64)]);
        let mut o_b_partial = o_b_pad.borrowed_view(&[bc, h]);
        ops::matmul(ctx, &o_a_flat, &layer.wo_b_nz, &mut o_b_partial)?;
        tp_comm.reduce_scatter_sum(
            o_b_pad.buf.ptr,
            o_b_sp.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;

        // 2i. Attention mHC Post on SP rows `[tl]`
        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &o_b_sp, &h_post_sp, &mut hidden_next_sp)?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        // 2j. FFN mHC Pre + RMSNorm on SP rows `[tl]`
        ops::mhc_pre_sinkhorn_v2(
            ctx,
            &hidden_sp,
            &layer.hc_ffn.fn_w,
            &layer.hc_ffn.scale,
            &layer.hc_ffn.base,
            Some(&pre_mix_sp),
            hc,
            sinkhorn_iters,
            hc_eps,
            eps,
            &mut x_in_sp,
            &mut h_post_sp,
            &mut h_res_sp,
            &mut next_pre_sp,
            &mut hc_bn_sp,
            &mut inv_rms_sp,
            &mut sum_out_sp,
            &mut norm_out_sp,
        )?;
        ops::rms_norm(ctx, &x_in_sp, &layer.ffn_norm, eps, &mut x_norm_sp, &mut rstd_sp)?;

        // 2k. Zero-Sync EP8 MoE (AllGather I8 + MoeInitRoutingV3 + W4A8 GMM1/2 + ReduceScatter BF16)
        run_moe_ep8_zerosync(
            rank,
            ctx,
            &x_norm_sp,
            &gbuf.zeros_ep_6_f32,
            layer,
            ep_comm,
            tc.routed_scaling_factor as f32,
            tc.swiglu_limit,
            &mut ffn_out_sp,
        )?;

        // 2l. FFN mHC Post on SP rows `[tl]`
        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &ffn_out_sp, &h_post_sp, &mut hidden_next_sp)?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);
    }

    // 3. Combine DSpark target aux hidden states `[37, 38, 39]` -> `gbuf.dspark_ctx_hidden` (`[bc, 5120]`)!
    ctx.arena_reset_to(loop_mark);
    if let (Some(ref dspark), Some(ref mut ctx_out)) = (&weights.dspark, &mut gbuf.dspark_ctx_hidden) {
        let mut aux_cat_sp = ctx.arena_alloc(&[tl, 3 * h], DType::BF16)?;
        ops::cat(
            ctx,
            vec![
                dspark_aux_sp[0].to_acl()?,
                dspark_aux_sp[1].to_acl()?,
                dspark_aux_sp[2].to_acl()?,
            ],
            1,
            &mut aux_cat_sp,
        )?;
        let mut main_proj_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
        let mut main_x_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
        let mut rstd_m = ctx.arena_alloc(&[tl, 1], DType::F32)?;
        ops::matmul(ctx, &aux_cat_sp, &dspark.main_proj_nz, &mut main_proj_sp)?;
        ops::rms_norm(ctx, &main_proj_sp, &dspark.main_norm, eps, &mut main_x_sp, &mut rstd_m)?;
        let main_x_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
        tp_comm.all_gather(
            main_x_sp.buf.ptr,
            main_x_pad.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        let main_x_bc = main_x_pad.borrowed_view(&[bc, h]);
        ops::inplace_copy_acl(ctx, &ctx_out.to_acl()?, &main_x_bc.to_acl()?)?;
        ctx.arena_reset_to(loop_mark);
    }

    // 4. Final Delayed mHC Collapse + Final RMSNorm on SP rows `[tl]`, then ONE tiny TP AllGather!
    let mut h_f32 = ctx.arena_alloc(&[tl, hc, h], DType::F32)?;
    ops::cast(ctx, &hidden_sp, &mut h_f32)?;
    let pm_3d = pre_mix_sp.borrowed_view(&[tl, hc, 1]);
    let mut h_weighted = ctx.arena_alloc(&[tl, hc, h], DType::F32)?;
    ops::mul(ctx, &h_f32, &pm_3d, &mut h_weighted)?;

    let mut y_f32 = ctx.arena_alloc(&[tl, h], DType::F32)?;
    let mut y_bf16 = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut y_norm_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut rstd_f = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    ops::reduce_sum(ctx, &h_weighted, &[1], false, &mut y_f32)?;
    ops::cast(ctx, &y_f32, &mut y_bf16)?;
    ops::rms_norm(ctx, &y_bf16, &weights.norm, eps, &mut y_norm_sp, &mut rstd_f)?;

    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    tp_comm.all_gather(
        y_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm = y_norm_pad.borrowed_view(&[bc, h]);

    // 4. Vocab-Parallel LM Head `[bc, vocab/TP]` + Local Top-1 into fixed-address outputs
    let v_len = weights.vocab_shard_len as i64;
    let mut logits_bf16 = ctx.arena_alloc(&[bc, v_len], DType::BF16)?;
    ops::matmul(ctx, &y_norm, &weights.head_nz, &mut logits_bf16)?;
    ops::cast(ctx, &logits_bf16, &mut gbuf.logits_f32_out)?;
    ops::topk(
        ctx,
        &gbuf.logits_f32_out,
        1,
        -1,
        true,
        true,
        &mut gbuf.top1_val_out,
        &mut gbuf.top1_idx_out,
    )?;

    ctx.set_use_graph_arena(false);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_rank_decode_graphed(
    rank: usize,
    b_cap: usize,
    q_len: usize,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    pb: &PreparedDpBatch,
    sync: &SharedSync,
    graph_mgr: &mut DecodeGraphManager,
) -> Result<()> {
    ctx.set_current()?;
    if graph_mgr.workspace_gen != ctx.workspace_gen {
        graph_mgr.graphs.clear();
        graph_mgr.workspace_gen = ctx.workspace_gen;
    }

    let tc = &cfg.text_config;
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(rank);
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let head_dim = tc.head_dim as i64;
    let bc = b_cap as i64;
    let ql = q_len as i64;

    // Treat dummy DP batches as `has_c2 = true` so C=1 on DP2 reuses the pre-captured `has_c2: true` graph!
    let has_c2 = pb.batch.is_dummy || pb.max_c2_seq_len > 0;
    let use_qli_c2 = !pb.batch.is_dummy && has_c2 && pb.short_c2_indices.is_none();
    let use_qli_c1 = !pb.batch.is_dummy && pb.short_c1_indices.is_none();
    let key = DecodeGraphKey {
        b_cap,
        q_len,
        has_c2,
        use_qli_c2,
        use_qli_c1,
    };

    // Allocate persistent fixed-address bucket buffers once per `(b_cap, q_len)`
    let buf_key = (b_cap, q_len);
    if !graph_mgr.bufs.contains_key(&buf_key) {
        let b = DecodeGraphBufs::new(
            ctx,
            b_cap,
            q_len,
            tp_size,
            tc.head_dim,
            tc.hidden_size,
            weights.vocab_shard_len,
            weights.dspark.is_some(),
        )?;
        graph_mgr.bufs.insert(buf_key, b);
    }

    // Lockstep check across all 8 ranks: if ANY rank misses its graph cache, ALL 8 ranks
    // run Phase A (eager real step) + Phase B (symmetric AclGraph::capture) so HCCL never deadlocks!
    let my_need = !graph_mgr.graphs.contains_key(&key);
    {
        let mut f = sync.graph_capture_flags.lock().unwrap();
        f[rank] = my_need;
    }
    sync.barrier_all.wait();
    let any_need = sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
    sync.barrier_all.wait();

    let gbuf = graph_mgr.bufs.get_mut(&buf_key).unwrap();
    gbuf.upload_step_inputs(pb, tp_rank, kv.max_seqs, key)?;

    // Run the dynamic-seqlen metadata kernels EAGERLY into `gbuf.*` (< 0.1 ms total!)
    let max_swa_sl = pb.max_swa_seq_len.max(ql);
    let max_c2_sl = pb.max_c2_seq_len.max(1);
    ops::sparse_flash_mla_metadata(
        ctx,
        &gbuf.cu_seqlens_q,
        &gbuf.swa_seq_lens,
        None,
        None,
        n_local_heads,
        head_dim,
        bc,
        ql,
        max_swa_sl,
        0,
        0,
        0,
        4,
        0,
        127,
        0,
        false,
        &mut gbuf.smla_meta_swa,
    )?;
    if key.has_c2 {
        ops::sparse_flash_mla_metadata(
            ctx,
            &gbuf.cu_seqlens_q,
            &gbuf.swa_seq_lens,
            Some(&gbuf.c2_seq_lens),
            Some(&gbuf.c2_residual),
            n_local_heads,
            head_dim,
            bc,
            ql,
            max_swa_sl,
            max_c2_sl,
            tc.index_topk as i64,
            2,
            4,
            3,
            127,
            0,
            true,
            &mut gbuf.smla_meta_c2,
        )?;
    }
    ops::sparse_flash_mla_metadata(
        ctx,
        &gbuf.cu_seqlens_q,
        &gbuf.swa_seq_lens,
        Some(&gbuf.swa_seq_lens),
        None, // C1 has cmp_residual_kv = None
        n_local_heads,
        head_dim,
        bc,
        ql,
        max_swa_sl,
        max_swa_sl,
        tc.index_topk as i64,
        1,
        4,
        3,
        127,
        0,
        true,
        &mut gbuf.smla_meta_c1,
    )?;
    if key.use_qli_c2 {
        let (c2_heads, c2_ratio, c2_res_opt) = if key.q_len == 1 {
            (tc.index_n_heads as i64, 1i64, None)
        } else {
            (64i64, 2i64, Some(&gbuf.c2_residual))
        };
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            &gbuf.cu_seqlens_q,
            &gbuf.c2_seq_lens,
            c2_res_opt,
            c2_heads,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            bc,
            ql,
            max_c2_sl,
            c2_ratio,
            -1,
            -1,
            &mut gbuf.qli_meta_c2,
        )?;
    }
    if key.use_qli_c1 {
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            &gbuf.cu_seqlens_q,
            &gbuf.swa_seq_lens,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            bc,
            ql,
            max_swa_sl,
            1,
            tc.candidate_topk_blocks as i64,
            tc.candidate_block_size as i64,
            &mut gbuf.qli_meta_c1_cand,
        )?;
        ops::quant_sparse_lightning_indexer_metadata(
            ctx,
            &gbuf.cu_seqlens_q,
            &gbuf.swa_seq_lens,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            bc,
            ql,
            max_swa_sl,
            1,
            tc.candidate_block_size as i64,
            &mut gbuf.qsli_meta_c1,
        )?;
    }

    if !any_need {
        // FAST PATH: single async AclGraph replay for all 40 layers + LM head + top-1!
        let graph = graph_mgr.graphs.get(&key).unwrap();
        graph.replay(ctx)?;
        ctx.sync()?;
    } else {
        // FIRST-HIT PATH:
        // Phase A: Execute eagerly ONCE (computes real KV cache updates + real logits + warms workspaces!)
        run_decode_graph_body(
            rank, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
        )?;
        ctx.sync()?;
    }

    // Read real outputs (`0..pb.t`) right after `ctx.sync()`
    let m_out = pb.t;
    let v_len = weights.vocab_shard_len;
    let mut gv = vec![0.0f32; m_out];
    let mut gi64 = vec![0i64; m_out];
    if !pb.batch.is_dummy {
        gbuf.top1_val_out.buf.copy_to_host(&mut gv)?;
        gbuf.top1_idx_out.buf.copy_to_host(&mut gi64)?;
    }
    let greedy_ids: Vec<i32> = gi64
        .into_iter()
        .map(|i| (weights.vocab_shard_start as i64 + i) as i32)
        .collect();

    let full_logits = if !pb.batch.is_dummy
        && (pb.batch.return_top_logprobs > 0 || pb.batch.return_full_logits)
    {
        let mut fl = vec![0.0f32; m_out * v_len];
        gbuf.logits_f32_out.buf.copy_to_host(&mut fl)?;
        Some(fl)
    } else {
        None
    };

    if any_need {
        // Phase B: Symmetric 8-card AclGraph capture (records kernels ONLY — does NOT re-execute or mutate KV!)
        sync.barrier_all.wait();
        let t_cap = Instant::now();
        let graph = AclGraph::capture(ctx, |ctx| {
            run_decode_graph_body(
                rank, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
            )
        })
        .with_context(|| format!("rank {rank} AclGraph capture {key:?}"))?;
        ctx.set_use_graph_arena(false);
        graph_mgr.graphs.insert(key, graph);
        graph_mgr.workspace_gen = ctx.workspace_gen;
        sync.barrier_all.wait();
        if rank == 0 {
            tracing::info!(
                "Captured 40-layer AclGraph {:?} in {:.1}ms (total cached={})",
                key,
                t_cap.elapsed().as_secs_f64() * 1000.0,
                graph_mgr.graphs.len()
            );
        }
    }

    {
        let mut g = sync.logit_shards.lock().unwrap();
        g[rank] = Some(LogitShardResult {
            vocab_start: weights.vocab_shard_start,
            vocab_len: weights.vocab_shard_len,
            greedy_vals: gv,
            greedy_ids,
            full_logits,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Path 2: Eager True-Sequence-Parallel Zero-Sync Forward (Prefill / Chunked)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_rank_step_eager(
    rank: usize,
    t_local_ep: usize,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    pb: &PreparedDpBatch,
    sync: &SharedSync,
) -> Result<()> {
    ctx.set_current()?;
    ctx.set_use_graph_arena(false);
    ctx.arena_reset_to(0);

    let tc = &cfg.text_config;
    let t = pb.t as i64;
    let b = pb.b as i64;
    let h = tc.hidden_size as i64; // 5120
    let hc = tc.hc_mult as i64; // 4
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(rank);
    let tl = t_local_ep as i64;
    let t_dp_pad = tl * (tp_size as i64);
    let t_ep = t_local_ep * 8;
    let zerosync_max_t_ep = std::env::var("DSV41_ZEROSYNC_MAX_T_EP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(ZEROSYNC_MOE_MAX_T_EP);
    let use_zerosync_moe = t_ep <= zerosync_max_t_ep;
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let n_local_groups = (tc.o_groups / tp_size) as i64;
    let head_dim = tc.head_dim as i64; // 512
    let eps = tc.rms_norm_eps;
    let hc_eps = tc.hc_eps;
    let sinkhorn_iters = tc.hc_sinkhorn_iters as i64;
    let softmax_scale = (tc.head_dim as f64).powf(-0.5);
    let idx_w_scale = (tc.index_head_dim as f32).powf(-0.5) * (tc.index_n_heads as f32).powf(-0.5);

    // 1. Build & upload sequence-parallel inputs (`t_local_ep` rows owned by this TP rank)
    let fallback_tid = pb.batch.token_ids.first().copied().unwrap_or(0);
    let mut token_ids_sp_h = vec![fallback_tid; t_local_ep];
    let mut eng_l1_sp_h = vec![bf16::ZERO; t_local_ep * ENGRAM_OUT_DIM];
    let mut eng_l14_sp_h = vec![bf16::ZERO; t_local_ep * ENGRAM_OUT_DIM];
    let mut eng_mask_sp_h = vec![0.0f32; t_local_ep];
    for i in 0..t_local_ep {
        let g = tp_rank * t_local_ep + i;
        if g < pb.t {
            token_ids_sp_h[i] = pb.batch.token_ids[g];
            let src = g * ENGRAM_OUT_DIM;
            let dst = i * ENGRAM_OUT_DIM;
            eng_l1_sp_h[dst..dst + ENGRAM_OUT_DIM]
                .copy_from_slice(&pb.engram_bufs[0][src..src + ENGRAM_OUT_DIM]);
            eng_l14_sp_h[dst..dst + ENGRAM_OUT_DIM]
                .copy_from_slice(&pb.engram_bufs[1][src..src + ENGRAM_OUT_DIM]);
            eng_mask_sp_h[i] = pb.engram_mask_f32[g];
        }
    }

    let token_ids_sp_dev = ctx.arena_from_slice(&[tl], DType::I32, &token_ids_sp_h)?;
    let engram_l1_sp_dev =
        ctx.arena_from_slice(&[tl, ENGRAM_OUT_DIM as i64], DType::BF16, &eng_l1_sp_h)?;
    let engram_l14_sp_dev =
        ctx.arena_from_slice(&[tl, ENGRAM_OUT_DIM as i64], DType::BF16, &eng_l14_sp_h)?;
    let engram_mask_sp_dev = ctx.arena_from_slice(&[tl, 1, 1], DType::F32, &eng_mask_sp_h)?;

    let positions_dev = ctx.arena_from_slice(&[t], DType::I32, &pb.batch.positions)?;
    let cu_seqlens_q_dev = ctx.arena_from_slice(&[b + 1], DType::I32, &pb.batch.cu_seqlens_q)?;
    let swa_seq_lens_dev = ctx.arena_from_slice(&[b], DType::I32, &pb.batch.seq_lens)?;
    let swa_bt_dev = ctx.arena_from_slice(
        &[b, pb.swa_bt_cols as i64],
        DType::I32,
        &pb.swa_bt_rect,
    )?;
    let swa_slots_dev = ctx.arena_from_slice(&[t, 1], DType::I32, &pb.swa_flat_slots)?;

    let c2_seq_lens_dev = ctx.arena_from_slice(&[b], DType::I32, &pb.c2_seq_lens)?;
    let c2_residual_dev = ctx.arena_from_slice(&[b], DType::I32, &pb.c2_residual)?;
    let c2_bt_dev = ctx.arena_from_slice(
        &[b, pb.c2_bt_cols as i64],
        DType::I32,
        &pb.c2_bt_rect,
    )?;

    // Pre-upload C2 compressor index vectors ONCE below `loop_mark` (shared across C2 layers 2, 8, 14!)
    let carry_rows = kv.c2_carry_kv[0].shape[0] as i32;
    let c2_idx = {
        let m_pairs = pb.c2_pairs.len();
        let (idx0_dev, idx1_dev, slots_dev, rpos_dev) = if m_pairs > 0 {
            let mut idx0_h = Vec::with_capacity(m_pairs);
            let mut idx1_h = Vec::with_capacity(m_pairs);
            let mut slots_h = Vec::with_capacity(m_pairs);
            let mut rpos_h = Vec::with_capacity(m_pairs);
            for &(from_carry, s0, s1, slot, rpos) in &pb.c2_pairs {
                idx0_h.push(if from_carry { s0 } else { carry_rows + s0 });
                idx1_h.push(carry_rows + s1);
                slots_h.push(slot);
                rpos_h.push(rpos);
            }
            let mp = m_pairs as i64;
            (
                Some(ctx.arena_from_slice(&[mp], DType::I32, &idx0_h)?),
                Some(ctx.arena_from_slice(&[mp], DType::I32, &idx1_h)?),
                Some(ctx.arena_from_slice(&[mp, 1], DType::I32, &slots_h)?),
                Some(ctx.arena_from_slice(&[mp], DType::I32, &rpos_h)?),
            )
        } else {
            (None, None, None, None)
        };
        let m_carry = pb.c2_carries.len();
        let (carry_src_dev, carry_dst_dev) = if m_carry > 0 {
            let src_rows: Vec<i32> = pb.c2_carries.iter().map(|&(r, _)| r).collect();
            let dst_slots: Vec<i32> = pb.c2_carries.iter().map(|&(_, s)| s).collect();
            let mc = m_carry as i64;
            (
                Some(ctx.arena_from_slice(&[mc], DType::I32, &src_rows)?),
                Some(ctx.arena_from_slice(&[mc, 1], DType::I32, &dst_slots)?),
            )
        } else {
            (None, None)
        };
        EagerC2Indices {
            m_pairs: m_pairs as i64,
            idx0_dev,
            idx1_dev,
            slots_dev,
            rpos_dev,
            m_carry: m_carry as i64,
            carry_src_dev,
            carry_dst_dev,
        }
    };

    // Pre-gather F32 RoPE cos/sin/neg_sin `[T, 1, 1, 64]`
    let gather_rope = |ctx: &mut DeviceCtx, tbl: &Tensor| -> Result<Tensor> {
        let mut r2d = ctx.arena_alloc(&[t, 64], DType::F32)?;
        ops::index_select(ctx, tbl, 0, &positions_dev, &mut r2d)?;
        Ok(r2d.borrowed_view(&[t, 1, 1, 64]))
    };
    let swa_cos = gather_rope(ctx, &rope.swa_cos)?;
    let swa_sin = gather_rope(ctx, &rope.swa_sin)?;
    let swa_neg_sin = gather_rope(ctx, &rope.swa_neg_sin)?;
    let yarn_cos = gather_rope(ctx, &rope.yarn_cos)?;
    let yarn_sin = gather_rope(ctx, &rope.yarn_sin)?;
    let yarn_neg_sin = gather_rope(ctx, &rope.yarn_neg_sin)?;

    // Precompute SparseFlashMla metadata buffers ONCE per step
    let mut smla_meta_swa = ctx.arena_zeros(&[1024], DType::I32)?;
    ops::sparse_flash_mla_metadata(
        ctx,
        &cu_seqlens_q_dev,
        &swa_seq_lens_dev,
        None,
        None,
        n_local_heads,
        head_dim,
        b,
        pb.max_q_len,
        pb.max_swa_seq_len,
        0,
        0,
        0,
        4,
        0,
        127,
        0,
        false,
        &mut smla_meta_swa,
    )?;

    let has_c2_data = pb.max_c2_seq_len > 0;
    let mut smla_meta_c2 = ctx.arena_zeros(&[1024], DType::I32)?;
    if has_c2_data {
        ops::sparse_flash_mla_metadata(
            ctx,
            &cu_seqlens_q_dev,
            &swa_seq_lens_dev,
            Some(&c2_seq_lens_dev),
            Some(&c2_residual_dev),
            n_local_heads,
            head_dim,
            b,
            pb.max_q_len,
            pb.max_swa_seq_len,
            pb.max_c2_seq_len,
            tc.index_topk as i64,
            2,
            4,
            3,
            127,
            0,
            true,
            &mut smla_meta_c2,
        )?;
    }

    let mut smla_meta_c1 = ctx.arena_zeros(&[1024], DType::I32)?;
    ops::sparse_flash_mla_metadata(
        ctx,
        &cu_seqlens_q_dev,
        &swa_seq_lens_dev,
        Some(&swa_seq_lens_dev),
        None, // C1 requires null cmp_residual_kv
        n_local_heads,
        head_dim,
        b,
        pb.max_q_len,
        pb.max_swa_seq_len,
        pb.max_swa_seq_len,
        tc.index_topk as i64,
        1,
        4,
        3,
        127,
        0,
        true,
        &mut smla_meta_c1,
    )?;

    // Precompute QLI V3 metadata when long sequences require real quantized lightning indexing
    let mut qli_meta_c2 = ctx.arena_zeros(&[1024], DType::I32)?;
    let c2_qli_ratio = if pb.max_q_len == 1 { 1 } else { 2 };
    // On Ascend 910B1, QLI V3 with `cmp_ratio=2` requires `gSize=64` (zero-pad heads 32..64 with w=0 -> bit-exact!).
    let c2_qli_heads: i64 = if c2_qli_ratio == 2 { 64 } else { tc.index_n_heads as i64 };
    if pb.short_c2_indices.is_none() && has_c2_data {
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            &cu_seqlens_q_dev,
            &c2_seq_lens_dev,
            if c2_qli_ratio == 1 { None } else { Some(&c2_residual_dev) },
            c2_qli_heads,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b,
            pb.max_q_len,
            pb.max_c2_seq_len,
            c2_qli_ratio,
            -1,
            -1,
            &mut qli_meta_c2,
        )?;
    }
    let mut qli_meta_c1_cand = ctx.arena_zeros(&[1024], DType::I32)?;
    let mut qsli_meta_c1 = ctx.arena_zeros(&[1024], DType::I32)?;
    if pb.short_c1_indices.is_none() {
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            &cu_seqlens_q_dev,
            &swa_seq_lens_dev,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b,
            pb.max_q_len,
            pb.max_swa_seq_len,
            1,
            tc.candidate_topk_blocks as i64,
            tc.candidate_block_size as i64,
            &mut qli_meta_c1_cand,
        )?;
        ops::quant_sparse_lightning_indexer_metadata(
            ctx,
            &cu_seqlens_q_dev,
            &swa_seq_lens_dev,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b,
            pb.max_q_len,
            pb.max_swa_seq_len,
            1,
            tc.candidate_block_size as i64,
            &mut qsli_meta_c1,
        )?;
    }

    let mut shared_topk_idx = ctx.arena_alloc(&[t, 1, tc.index_topk as i64], DType::I32)?;
    ops::inplace_fill_i32(ctx, &mut shared_topk_idx, -1)?;
    let mut shared_cand_blocks =
        ctx.arena_alloc(&[t, 1, tc.candidate_topk_blocks as i64], DType::I32)?;
    ops::inplace_fill_i32(ctx, &mut shared_cand_blocks, -1)?;
    let mut shared_cand_len = ctx.arena_zeros(&[t, 1], DType::I32)?;

    let short_c2_dev = match &pb.short_c2_indices {
        Some(v) => Some(ctx.arena_from_slice(&[t, 1, 512], DType::I32, v)?),
        None => None,
    };
    let short_c1_dev = match &pb.short_c1_indices {
        Some(v) => Some(ctx.arena_from_slice(&[t, 1, 512], DType::I32, v)?),
        None => None,
    };

    // Upload `logit_token_indices` BEFORE `loop_mark` so ZERO host H2D inside 40 layers!
    let m_out = pb.batch.logit_token_indices.len() as i64;
    let sel_ids_host: Vec<i32> = pb.batch.logit_token_indices.iter().map(|&i| i as i32).collect();
    let sel_ids_dev = ctx.arena_from_slice(&[m_out], DType::I32, &sel_ids_host)?;

    // Sequence-parallel Embedding -> `[tl, 4, 5120]` + `pre_mix_sp` `[tl, 4]`
    let mut emb_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    ops::embedding(ctx, &weights.embed, &token_ids_sp_dev, &mut emb_sp)?;

    let mut hidden_sp = ctx.arena_alloc(&[tl, hc, h], DType::BF16)?;
    let mut hidden_next_sp = ctx.arena_alloc(&[tl, hc, h], DType::BF16)?;
    {
        let emb_3d = emb_sp.borrowed_view(&[tl, 1, h]);
        ops::cat(
            ctx,
            vec![emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?],
            1,
            &mut hidden_sp,
        )?;
    }

    let mut pre_mix_init = vec![0.0f32; (tl * hc) as usize];
    for i in 0..t_local_ep {
        pre_mix_init[i * 4] = 1.0;
    }
    let mut pre_mix_sp = ctx.arena_from_slice(&[tl, hc], DType::F32, &pre_mix_init)?;
    let mut next_pre_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;

    // Persistent working buffers below `loop_mark`
    let mut x_in_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut x_norm_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut rstd_sp = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    let mut h_post_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;
    let mut h_res_sp = ctx.arena_alloc(&[tl, hc * hc], DType::F32)?;
    let mut hc_bn_sp = ctx.arena_alloc(&[tl, (2 + hc) * hc], DType::F32)?;
    let mut inv_rms_sp = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    let mut sum_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc], DType::F32)?;
    let mut norm_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc, hc], DType::F32)?;

    let x_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    let o_b_pad = ctx.arena_zeros(&[t_dp_pad, h], DType::BF16)?;
    let o_b_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut ffn_out_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;

    let mut q_a = ctx.arena_alloc(&[t, tc.q_lora_rank as i64], DType::BF16)?;
    let mut qr_i8 = ctx.arena_alloc(&[t, tc.q_lora_rank as i64], DType::I8)?;
    let mut qr_sc = ctx.arena_alloc(&[t], DType::F32)?;
    let mut q_flat = ctx.arena_alloc(&[t, n_local_heads * head_dim], DType::BF16)?;
    let mut kv_raw = ctx.arena_alloc(&[t, head_dim], DType::BF16)?;
    let mut kv_normed = ctx.arena_alloc(&[t, head_dim], DType::BF16)?;
    let mut rstd_kv = ctx.arena_alloc(&[t, 1], DType::F32)?;
    let mut attn_out = ctx.arena_alloc(&[t, n_local_heads, head_dim], DType::BF16)?;
    let mut o_a_3d = ctx.arena_alloc(&[t, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?;

    let zeros_ep_6_f32 = if use_zerosync_moe {
        Some(ctx.arena_zeros(&[t_ep as i64, 6], DType::F32)?)
    } else {
        None
    };
    let mut fallback_bufs = if !use_zerosync_moe {
        let num_pairs = (t_local_ep * 6) as i64;
        Some(AlltoAllFallbackBufs {
            permuted_send: ctx.arena_alloc(&[num_pairs, h], DType::BF16)?,
            sorted_idx_send: ctx.arena_alloc(&[num_pairs], DType::I32)?,
            topk_w_bf16: ctx.arena_alloc(&[tl, 6], DType::BF16)?,
            shared_out: ctx.arena_alloc(&[tl, h], DType::BF16)?,
        })
    } else {
        None
    };

    let mut dspark_aux_sp: Vec<Tensor> = if weights.dspark.is_some() {
        vec![
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
            ctx.arena_alloc(&[tl, h], DType::BF16)?,
        ]
    } else {
        Vec::new()
    };

    let loop_mark = ctx.arena_mark();

    // 2. Run all 40 DeepSeek-V4.1-Flash layers
    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        // Safe stream-ordered arena reuse across layers (all H2D above `loop_mark` happens after `ctx.sync()` inside AlltoAllV!)
        ctx.arena_reset_to(loop_mark);
        let role = &layer.role;

        if !dspark_aux_sp.is_empty() && (37..=39).contains(&layer_idx) {
            ops::mean(ctx, &hidden_sp, &[1], false, &mut dspark_aux_sp[layer_idx - 37])?;
        }

        if let Some(slot) = role.engram_slot {
            let lookup = if slot == 0 {
                &engram_l1_sp_dev
            } else {
                &engram_l14_sp_dev
            };
            run_engram_layer(
                ctx,
                &mut hidden_sp,
                lookup,
                &engram_mask_sp_dev,
                weights,
                layer,
                eps,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} engram"))?;
        }

        ops::mhc_pre_sinkhorn_v2(
            ctx,
            &hidden_sp,
            &layer.hc_attn.fn_w,
            &layer.hc_attn.scale,
            &layer.hc_attn.base,
            Some(&pre_mix_sp),
            hc,
            sinkhorn_iters,
            hc_eps,
            eps,
            &mut x_in_sp,
            &mut h_post_sp,
            &mut h_res_sp,
            &mut next_pre_sp,
            &mut hc_bn_sp,
            &mut inv_rms_sp,
            &mut sum_out_sp,
            &mut norm_out_sp,
        )
        .with_context(|| format!("rank {rank} layer {layer_idx} attn mhc_pre"))?;
        ops::rms_norm(ctx, &x_in_sp, &layer.attn_norm, eps, &mut x_norm_sp, &mut rstd_sp)?;

        tp_comm.all_gather(
            x_norm_sp.buf.ptr,
            x_norm_pad.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        let x_norm = x_norm_pad.borrowed_view(&[t, h]);

        let (cos_cur, sin_cur, nsin_cur) = if role.compress_ratio > 0 {
            (&yarn_cos, &yarn_sin, &yarn_neg_sin)
        } else {
            (&swa_cos, &swa_sin, &swa_neg_sin)
        };

        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::matmul(ac, &x_norm, &layer.wkv_nz, &mut kv_raw)?;
            ops::rms_norm(ac, &kv_raw, &layer.kv_norm, eps, &mut kv_normed, &mut rstd_kv)?;
            let mut kv_3d = kv_normed.borrowed_view(&[t, 1, head_dim]);
            apply_partial_rope_inplace(ac, &mut kv_3d, cos_cur, sin_cur, head_dim - 64)?;
            scatter_flat_kv(ac, &mut kv.swa_kv[layer_idx], &swa_slots_dev, &kv_normed)
        })?;

        ops::matmul(ctx, &x_norm, &layer.wq_a_nz, &mut q_a)?;
        ops::rms_norm_dynamic_quant(ctx, &q_a, &layer.q_norm, eps, &mut qr_i8, &mut qr_sc)?;
        ops::quant_matmul_w8a8(
            ctx,
            &qr_i8,
            &layer.wq_b.weight_nz,
            &qr_sc,
            &layer.wq_b.weight_scale,
            &mut q_flat,
        )?;
        // DeepSeek-V4.1 has NO post-wq_b Q RMSNorm (unlike V4.0) — apply RoPE directly to q_flat!
        let mut q_3d = q_flat.borrowed_view(&[t, n_local_heads, head_dim]);
        apply_partial_rope_inplace(ctx, &mut q_3d, cos_cur, sin_cur, head_dim - 64)?;
        ctx.join_aux()?;

        if role.is_kv_source {
            run_compressor_eager(
                ctx,
                &x_norm,
                layer,
                rope,
                &yarn_cos,
                &yarn_sin,
                &swa_slots_dev,
                &c2_idx,
                kv,
                eps,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} compressor"))?;
        }

        let active_cmp_indices: Option<&Tensor> = if role.compress_ratio == 0 {
            None
        } else if role.compress_ratio == 2 && !has_c2_data {
            None
        } else {
            if role.is_index_source {
                if role.compress_ratio == 2 {
                    if let Some(ref sc2) = short_c2_dev {
                        ops::inplace_copy_acl(ctx, &shared_topk_idx.to_acl()?, &sc2.to_acl()?)?;
                    } else {
                        let idx_w = layer.indexer.as_ref().unwrap();
                        let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                        let mut iq_flat = ctx.arena_alloc(&[t, 32 * 128], DType::BF16)?;
                        ops::quant_matmul_w8a8(
                            ctx,
                            &qr_i8,
                            &idx_w.wq_b.weight_nz,
                            &qr_sc,
                            &idx_w.wq_b.weight_scale,
                            &mut iq_flat,
                        )?;
                        let mut iq_3d = iq_flat.borrowed_view(&[t, 32, 128]);
                        apply_partial_rope_inplace(ctx, &mut iq_3d, &yarn_cos, &yarn_sin, 64)?;
                        let iq_2d_rows = iq_flat.borrowed_view(&[t * 32, 128]);
                        let mut iq_i8_2d = ctx.arena_alloc(&[t * 32, 128], DType::I8)?;
                        let mut iq_sc_f32 = ctx.arena_alloc(&[t * 32], DType::F32)?;
                        ops::dynamic_quant(ctx, &iq_2d_rows, &mut iq_i8_2d, &mut iq_sc_f32)?;
                        let iq_i8 = iq_i8_2d.borrowed_view(&[t, 32, 128]);
                        let mut iq_sc_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                        ops::cast(ctx, &iq_sc_f32.borrowed_view(&[t, 32]), &mut iq_sc_f16)?;

                        let mut iw_bf16 = ctx.arena_alloc(&[t, 32], DType::BF16)?;
                        let mut iw_f32 = ctx.arena_alloc(&[t, 32], DType::F32)?;
                        let mut iw_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                        ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;
                        ops::cast(ctx, &iw_bf16, &mut iw_f32)?;
                        ops::inplace_muls(ctx, &mut iw_f32, idx_w_scale)?;
                        ops::cast(ctx, &iw_f32, &mut iw_f16)?;

                        if c2_qli_ratio == 2 {
                            // Zero-pad heads 32..64 (`w=0` -> exact 0 contribution) for 910B1 `cmp_ratio=2` binary!
                            let mut z_iq = ctx.arena_alloc(&[t, 32, 128], DType::I8)?;
                            ops::zero_tensor(ctx, &mut z_iq)?;
                            let mut iq_64 = ctx.arena_alloc(&[t, 64, 128], DType::I8)?;
                            ops::cat(ctx, vec![iq_i8.to_acl()?, z_iq.to_acl()?], 1, &mut iq_64)?;

                            let mut z_16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                            ops::zero_tensor(ctx, &mut z_16)?;
                            let mut iq_sc_64 = ctx.arena_alloc(&[t, 64], DType::F16)?;
                            ops::cat(ctx, vec![iq_sc_f16.to_acl()?, z_16.to_acl()?], 1, &mut iq_sc_64)?;
                            let mut iw_64 = ctx.arena_alloc(&[t, 64], DType::F16)?;
                            ops::cat(ctx, vec![iw_f16.to_acl()?, z_16.to_acl()?], 1, &mut iw_64)?;

                            ops::quant_lightning_indexer_v3(
                                ctx,
                                &iq_64,
                                &kv.index_k[src_slot],
                                &iw_64,
                                &iq_sc_64,
                                &kv.index_k_scale[src_slot],
                                &cu_seqlens_q_dev,
                                &c2_seq_lens_dev,
                                Some(&c2_residual_dev),
                                &c2_bt_dev,
                                &qli_meta_c2,
                                tc.index_topk as i64,
                                pb.max_q_len,
                                2,
                                -1,
                                -1,
                                &mut shared_topk_idx,
                                None,
                                None,
                            )?;
                        } else {
                            ops::quant_lightning_indexer_v3(
                                ctx,
                                &iq_i8,
                                &kv.index_k[src_slot],
                                &iw_f16,
                                &iq_sc_f16,
                                &kv.index_k_scale[src_slot],
                                &cu_seqlens_q_dev,
                                &c2_seq_lens_dev,
                                None,
                                &c2_bt_dev,
                                &qli_meta_c2,
                                tc.index_topk as i64,
                                pb.max_q_len,
                                1,
                                -1,
                                -1,
                                &mut shared_topk_idx,
                                None,
                                None,
                            )?;
                        }
                    }
                } else if let Some(ref sc1) = short_c1_dev {
                    ops::inplace_copy_acl(ctx, &shared_topk_idx.to_acl()?, &sc1.to_acl()?)?;
                } else {
                    let idx_w = layer.indexer.as_ref().unwrap();
                    let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                    let mut iq_flat = ctx.arena_alloc(&[t, 32 * 128], DType::BF16)?;
                    ops::quant_matmul_w8a8(
                        ctx,
                        &qr_i8,
                        &idx_w.wq_b.weight_nz,
                        &qr_sc,
                        &idx_w.wq_b.weight_scale,
                        &mut iq_flat,
                    )?;
                    let mut iq_3d = iq_flat.borrowed_view(&[t, 32, 128]);
                    apply_partial_rope_inplace(ctx, &mut iq_3d, &yarn_cos, &yarn_sin, 64)?;
                    let iq_2d_rows = iq_flat.borrowed_view(&[t * 32, 128]);
                    let mut iq_i8_2d = ctx.arena_alloc(&[t * 32, 128], DType::I8)?;
                    let mut iq_sc_f32 = ctx.arena_alloc(&[t * 32], DType::F32)?;
                    ops::dynamic_quant(ctx, &iq_2d_rows, &mut iq_i8_2d, &mut iq_sc_f32)?;
                    let iq_i8 = iq_i8_2d.borrowed_view(&[t, 32, 128]);
                    let mut iq_sc_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                    ops::cast(ctx, &iq_sc_f32.borrowed_view(&[t, 32]), &mut iq_sc_f16)?;

                    let mut iw_bf16 = ctx.arena_alloc(&[t, 32], DType::BF16)?;
                    let mut iw_f32 = ctx.arena_alloc(&[t, 32], DType::F32)?;
                    let mut iw_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                    ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;
                    ops::cast(ctx, &iw_bf16, &mut iw_f32)?;
                    ops::inplace_muls(ctx, &mut iw_f32, idx_w_scale)?;
                    ops::cast(ctx, &iw_f32, &mut iw_f16)?;

                    if role.is_candidate_source {
                        ops::quant_lightning_indexer_v3(
                            ctx,
                            &iq_i8,
                            &kv.index_k[src_slot],
                            &iw_f16,
                            &iq_sc_f16,
                            &kv.index_k_scale[src_slot],
                            &cu_seqlens_q_dev,
                            &swa_seq_lens_dev,
                            None,
                            &swa_bt_dev,
                            &qli_meta_c1_cand,
                            tc.index_topk as i64,
                            pb.max_q_len,
                            1,
                            tc.candidate_topk_blocks as i64,
                            tc.candidate_block_size as i64,
                            &mut shared_topk_idx,
                            Some(&mut shared_cand_blocks),
                            Some(&mut shared_cand_len),
                        )?;
                    } else {
                        ops::quant_sparse_lightning_indexer(
                            ctx,
                            &iq_i8,
                            &kv.index_k[src_slot],
                            &iw_f16,
                            &iq_sc_f16,
                            &kv.index_k_scale[src_slot],
                            &cu_seqlens_q_dev,
                            &swa_seq_lens_dev,
                            None,
                            &swa_bt_dev,
                            &qsli_meta_c1,
                            &shared_cand_blocks,
                            Some(&shared_cand_len),
                            tc.index_topk as i64,
                            pb.max_q_len,
                            1,
                            tc.candidate_block_size as i64,
                            &mut shared_topk_idx,
                        )?;
                    }
                }
            }
            Some(&shared_topk_idx)
        };

        let smla_res = if let Some(cmp_idx) = active_cmp_indices {
            let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
            let (cmp_bt, cmp_sl, cmp_res_opt, meta_t) = if role.compress_ratio == 2 {
                (&c2_bt_dev, &c2_seq_lens_dev, Some(&c2_residual_dev), &smla_meta_c2)
            } else {
                (&swa_bt_dev, &swa_seq_lens_dev, None, &smla_meta_c1)
            };
            ops::sparse_flash_mla(
                ctx,
                &q_3d,
                &kv.swa_kv[layer_idx],
                Some(&kv.long_kv[src_slot]),
                Some(cmp_idx),
                &swa_bt_dev,
                Some(cmp_bt),
                &cu_seqlens_q_dev,
                &swa_seq_lens_dev,
                Some(cmp_sl),
                cmp_res_opt,
                &layer.attn_sink,
                meta_t,
                softmax_scale,
                role.compress_ratio as i64,
                4,
                3,
                127,
                0,
                &mut attn_out,
            )
        } else {
            ops::sparse_flash_mla(
                ctx,
                &q_3d,
                &kv.swa_kv[layer_idx],
                None,
                None,
                &swa_bt_dev,
                None,
                &cu_seqlens_q_dev,
                &swa_seq_lens_dev,
                None,
                None,
                &layer.attn_sink,
                &smla_meta_swa,
                softmax_scale,
                0,
                4,
                0,
                127,
                0,
                &mut attn_out,
            )
        };
        smla_res.with_context(|| format!("rank {rank} layer {layer_idx} sparse_flash_mla"))?;

        apply_partial_rope_inplace(ctx, &mut attn_out, cos_cur, nsin_cur, head_dim - 64)?;

        if let Some(ref wo_a_2d) = layer.wo_a_2d_nz {
            let o_in_2d = attn_out.borrowed_view(&[t, 4096]);
            let mut o_a_2d = o_a_3d.borrowed_view(&[t, tc.o_lora_rank as i64]);
            ops::matmul(ctx, &o_in_2d, wo_a_2d, &mut o_a_2d)?;
        } else {
            let o_in_3d = attn_out.borrowed_view(&[t, n_local_groups, 4096]);
            ops::transpose_batch_matmul(
                ctx,
                &o_in_3d,
                &layer.wo_a,
                &[1, 0, 2],
                &[0, 1, 2],
                &[1, 0, 2],
                &mut o_a_3d,
            )?;
        }
        let o_a_flat = o_a_3d.borrowed_view(&[t, n_local_groups * (tc.o_lora_rank as i64)]);
        let mut o_b_partial = o_b_pad.borrowed_view(&[t, h]);
        ops::matmul(ctx, &o_a_flat, &layer.wo_b_nz, &mut o_b_partial)?;
        tp_comm.reduce_scatter_sum(
            o_b_pad.buf.ptr,
            o_b_sp.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;

        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &o_b_sp, &h_post_sp, &mut hidden_next_sp)
            .with_context(|| format!("rank {rank} layer {layer_idx} attn mhc_post"))?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        ops::mhc_pre_sinkhorn_v2(
            ctx,
            &hidden_sp,
            &layer.hc_ffn.fn_w,
            &layer.hc_ffn.scale,
            &layer.hc_ffn.base,
            Some(&pre_mix_sp),
            hc,
            sinkhorn_iters,
            hc_eps,
            eps,
            &mut x_in_sp,
            &mut h_post_sp,
            &mut h_res_sp,
            &mut next_pre_sp,
            &mut hc_bn_sp,
            &mut inv_rms_sp,
            &mut sum_out_sp,
            &mut norm_out_sp,
        )
        .with_context(|| format!("rank {rank} layer {layer_idx} ffn mhc_pre"))?;
        ops::rms_norm(ctx, &x_in_sp, &layer.ffn_norm, eps, &mut x_norm_sp, &mut rstd_sp)?;

        if let Some(ref z_ep) = zeros_ep_6_f32 {
            run_moe_ep8_zerosync(
                rank,
                ctx,
                &x_norm_sp,
                z_ep,
                layer,
                ep_comm,
                tc.routed_scaling_factor as f32,
                tc.swiglu_limit,
                &mut ffn_out_sp,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} moe_zerosync"))?;
        } else {
            run_moe_ep8_alltoallv(
                rank,
                ctx,
                loop_mark,
                fallback_bufs.as_mut().unwrap(),
                &x_norm_sp,
                layer,
                ep_comm,
                sync,
                tc.routed_scaling_factor as f32,
                tc.swiglu_limit,
                &mut ffn_out_sp,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} moe_alltoallv"))?;
        }

        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &ffn_out_sp, &h_post_sp, &mut hidden_next_sp)
            .with_context(|| format!("rank {rank} layer {layer_idx} ffn mhc_post"))?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);
    }

    // 3. Populate DSpark context KV caches (`dspark_kv[0..3]`) inline during eager prefill/chunked step!
    ctx.arena_reset_to(loop_mark);
    if let Some(ref dspark) = weights.dspark {
        let mut aux_cat_sp = ctx.arena_alloc(&[tl, 3 * h], DType::BF16)?;
        ops::cat(
            ctx,
            vec![
                dspark_aux_sp[0].to_acl()?,
                dspark_aux_sp[1].to_acl()?,
                dspark_aux_sp[2].to_acl()?,
            ],
            1,
            &mut aux_cat_sp,
        )?;
        let mut main_proj_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
        let mut main_x_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
        let mut rstd_m = ctx.arena_alloc(&[tl, 1], DType::F32)?;
        ops::matmul(ctx, &aux_cat_sp, &dspark.main_proj_nz, &mut main_proj_sp)?;
        ops::rms_norm(ctx, &main_proj_sp, &dspark.main_norm, eps, &mut main_x_sp, &mut rstd_m)?;
        let main_x_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
        tp_comm.all_gather(
            main_x_sp.buf.ptr,
            main_x_pad.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        let main_x_t = main_x_pad.borrowed_view(&[t, h]);
        store_dspark_context_kv(ctx, dspark, rope, kv, &main_x_t, &positions_dev, &swa_slots_dev, eps)?;
        ctx.arena_reset_to(loop_mark);
    }

    // 4. Final Delayed mHC Collapse + Final RMSNorm on SP rows `[tl]` -> TP AllGather -> select `m_out` rows
    let mut h_f32 = ctx.arena_alloc(&[tl, hc, h], DType::F32)?;
    ops::cast(ctx, &hidden_sp, &mut h_f32)?;
    let pm_3d = pre_mix_sp.borrowed_view(&[tl, hc, 1]);
    let mut h_weighted = ctx.arena_alloc(&[tl, hc, h], DType::F32)?;
    ops::mul(ctx, &h_f32, &pm_3d, &mut h_weighted)?;

    let mut y_f32 = ctx.arena_alloc(&[tl, h], DType::F32)?;
    let mut y_bf16 = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut y_norm_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut rstd_f = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    ops::reduce_sum(ctx, &h_weighted, &[1], false, &mut y_f32)?;
    ops::cast(ctx, &y_f32, &mut y_bf16)?;
    ops::rms_norm(ctx, &y_bf16, &weights.norm, eps, &mut y_norm_sp, &mut rstd_f)?;

    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    tp_comm.all_gather(
        y_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm_full = y_norm_pad.borrowed_view(&[t, h]);
    let mut y_norm = ctx.arena_alloc(&[m_out, h], DType::BF16)?;
    ops::index_select(ctx, &y_norm_full, 0, &sel_ids_dev, &mut y_norm)?;

    // 4. Vocab-Parallel LM Head `[m_out, vocab/TP]` + Local Top-1
    let v_len = weights.vocab_shard_len as i64;
    let mut logits_bf16 = ctx.arena_alloc(&[m_out, v_len], DType::BF16)?;
    let mut logits_f32 = ctx.arena_alloc(&[m_out, v_len], DType::F32)?;
    ops::matmul(ctx, &y_norm, &weights.head_nz, &mut logits_bf16)?;
    ops::cast(ctx, &logits_bf16, &mut logits_f32)?;

    let mut top1_val = ctx.arena_alloc(&[m_out, 1], DType::F32)?;
    let mut top1_idx = ctx.arena_alloc(&[m_out, 1], DType::I64)?;
    ops::topk(ctx, &logits_f32, 1, -1, true, true, &mut top1_val, &mut top1_idx)?;

    ctx.sync()?;

    let mut gv = vec![0.0f32; m_out as usize];
    let mut gi64 = vec![0i64; m_out as usize];
    top1_val.buf.copy_to_host(&mut gv)?;
    top1_idx.buf.copy_to_host(&mut gi64)?;
    let greedy_ids: Vec<i32> = gi64
        .into_iter()
        .map(|i| (weights.vocab_shard_start as i64 + i) as i32)
        .collect();

    let full_logits = if pb.batch.return_top_logprobs > 0 || pb.batch.return_full_logits {
        let mut fl = vec![0.0f32; (m_out * v_len) as usize];
        logits_f32.buf.copy_to_host(&mut fl)?;
        Some(fl)
    } else {
        None
    };

    ctx.arena_reset_to(0);

    {
        let mut g = sync.logit_shards.lock().unwrap();
        g[rank] = Some(LogitShardResult {
            vocab_start: weights.vocab_shard_start,
            vocab_len: weights.vocab_shard_len,
            greedy_vals: gv,
            greedy_ids,
            full_logits,
        });
    }

    Ok(())
}
