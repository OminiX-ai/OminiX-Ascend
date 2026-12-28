#[path = "../../ascend_kernels/logits.rs"]
mod logits;
#[path = "../../ascend_kernels/worker_start.rs"]
mod worker_start;
use worker_start::{Report, Starting};

use crate::cann::ffi::AclrtStream;
use crate::cann::{ops, AclGraph, AclRuntime, DType, DeviceCtx, HcclHandle, PinnedBuf, Tensor};
use crate::cluster::{ClusterMaster, ClusterStepCmd, ClusterStepResp, ClusterWorker, ModelFingerprint};
use crate::config::{ClusterConfig, ModelConfig, ParallelPlan};
use crate::dspark::{
    run_rank_dspark_propose, store_dspark_context_kv, DsparkGraphKey, DsparkGraphManager,
    DsparkProposeBatch, DSPARK_ORI_TOPK,
};
use crate::engram::{EngramHasher, EngramTables, ENGRAM_OUT_DIM, ENGRAM_ROWS_PER_TOK};
use crate::kdn_bridge::{
    decode_staging_slab_bin, encode_staging_slab_bin, gather_ascend_hbm_chunk,
    scatter_ascend_hbm_chunk, AscendChunkBlocks, AscendHbmIo,
};
use crate::kv_cache::{c2_source_slot, kv_source_slot, KvCachePool, KV_BLOCK_SIZE};
use crate::ram_kv::{build_ram_gather_plan, RamLongKvPool, LONG_KV_ROW_BYTES};
use lmkdn::adapters::PinnedStagingSlab;
use crate::rope::RopeTables;
use crate::safetensors::SafeTensorsStore;
use crate::vision::{PreprocessedImage, VisionConfig, VisionEmbeds, VisionEncoder};
use crate::weights::{load_rank_weights, LayerWeights, RankWeights, RoutedExpertsWeights};
use anyhow::{bail, Context, Result};
use half::bf16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Barrier, Condvar, Mutex};
use std::time::Instant;

/// Static batch-size buckets captured as full 40-layer `AclGraph`s for decode/verify (`FULL_DECODE_ONLY`).
const DECODE_BUCKETS: [usize; 10] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
/// Fixed SWA/C1 block-table width inside captured decode graphs (`8208 * 128 = 1,050,624` tokens > 1M + 128!).
pub(crate) const MAX_GRAPH_BT_COLS: usize = 8208;
/// Fixed C2 block-table width inside captured decode graphs (`4112 * 256 = 1,052,672` tokens > 1M + 128!).
pub(crate) const MAX_GRAPH_C2_BT_COLS: usize = 4112;
/// Maximum global EP8 tokens (`8 * t_local_ep`) for eager zero-sync AllGather+MoeInitRoutingV3+ReduceScatter MoE.
/// Hardware-measured on 8× Ascend 910B1 (`dsv41-ascend-smoke --sw-mc2-bench`): ZeroSync beats `AlltoAllV`
/// (which requires 40 host syncs + D2H count exchanges) by -8.0 to -21.5 ms all the way up to `t_ep = 2048`
/// (`DP2_t = 1024`, `TP8_t = 2048`) while using only ~310 MiB of the 1.5 GiB eager arena!
const ZEROSYNC_MOE_MAX_T_EP: usize = 2048;

/// Pin each NPU worker thread to a dedicated core on its exact Atlas 800T A2 PCIe NUMA node
/// (verified via `npu-smi info -t board` + `/sys/bus/pci/devices/*/numa_node`):
/// NPU 0 -> 0000:C1:00.0 -> NUMA 6 (144-167), NPU 1 -> 0000:01:00.0 -> NUMA 0 (0-23),
/// NPU 2 -> 0000:C2:00.0 -> NUMA 6 (144-167), NPU 3 -> 0000:02:00.0 -> NUMA 0 (0-23),
/// NPU 4 -> 0000:81:00.0 -> NUMA 4 (96-119),  NPU 5 -> 0000:41:00.0 -> NUMA 2 (48-71),
/// NPU 6 -> 0000:82:00.0 -> NUMA 4 (96-119),  NPU 7 -> 0000:42:00.0 -> NUMA 2 (48-71).
fn pin_worker_to_numa_core(rank: usize) {
    #[cfg(target_os = "linux")]
    {
        if std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0) < 192 {
            return;
        }
        const NUMA_CORES: [usize; 8] = [144, 0, 156, 12, 96, 48, 108, 60];
        let core = NUMA_CORES[rank % 8];
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(core, &mut set);
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

/// Input batch for ONE Data-Parallel replica on a single forward step.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
    /// Physical SWA ring block tables per request (`[B]`, block_size = 128; retired older blocks = 0).
    pub swa_block_tables: Vec<Vec<i32>>,
    /// Physical C1 (Layer 20) Long KV block tables per request (`[B]`, block_size = 128, full 1M history).
    #[serde(default)]
    pub c1_block_tables: Vec<Vec<i32>>,
    /// Physical C2 (Layers 2, 8, 14) Long KV block tables per request (`[B]`, block_size = 128 compressed rows = 256 tokens).
    pub c2_block_tables: Vec<Vec<i32>>,
    /// Row indices in `0..T` for which to compute LM head logits (typically last token of each request).
    pub logit_token_indices: Vec<usize>,
    /// If > 0, return exact full-vocab top-K `(token_id, logprob)` pairs for each logit row.
    pub return_top_logprobs: usize,
    /// If true, also return full FP32 logits (`[M_out][vocab_size]`) for temperature/top-p sampling.
    pub return_full_logits: bool,
    /// True when this DP replica has no active work and runs a 1-token dummy step in lockstep for EP8.
    pub is_dummy: bool,
    /// Optional multimodal vision token indices in `0..T` whose embeddings should be replaced
    /// with the corresponding `[5120]` BF16 rows from `vision_embeds_bf16` (empty on text-only steps).
    #[serde(default)]
    pub vision_row_indices: Vec<usize>,
    /// Packed BF16 vision embeddings (`vision_row_indices.len() * 5120` u16 values; empty on text-only steps).
    #[serde(default)]
    pub vision_embeds_bf16: Vec<u16>,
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
            c1_block_tables: vec![vec![0]],
            c2_block_tables: vec![vec![0]],
            logit_token_indices: vec![0],
            return_top_logprobs: 0,
            return_full_logits: false,
            is_dummy: true,
            vision_row_indices: Vec::new(),
            vision_embeds_bf16: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    _min_c2_seq_len: i64,
    swa_flat_slots: Vec<i32>,
    swa_bt_rect: Vec<i32>,
    swa_bt_cols: usize,
    c1_flat_slots: Vec<i32>,
    c1_bt_rect: Vec<i32>,
    c1_bt_cols: usize,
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

    let c1_source: &[Vec<i32>] = if batch.c1_block_tables.len() == b {
        &batch.c1_block_tables
    } else {
        &batch.swa_block_tables
    };
    let c1_bt_cols = c1_source
        .iter()
        .map(|v| v.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut c1_bt_rect = vec![0i32; b * c1_bt_cols];
    for (req_i, bt) in c1_source.iter().enumerate() {
        for (c, &bid) in bt.iter().enumerate() {
            c1_bt_rect[req_i * c1_bt_cols + c] = bid;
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
    let mut c1_flat_slots = vec![0i32; t];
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
                c1_flat_slots[row] = 0;
                continue;
            }
            let blk_idx = pos / KV_BLOCK_SIZE;
            let blk_off = (pos % KV_BLOCK_SIZE) as i32;
            let swa_bid = batch.swa_block_tables[req_i].get(blk_idx).copied().unwrap_or(0);
            swa_flat_slots[row] = if swa_bid > 0 {
                swa_bid * (KV_BLOCK_SIZE as i32) + blk_off
            } else {
                0
            };
            let c1_bid = c1_source[req_i].get(blk_idx).copied().unwrap_or(0);
            c1_flat_slots[row] = if c1_bid > 0 {
                c1_bid * (KV_BLOCK_SIZE as i32) + blk_off
            } else {
                0
            };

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

    // Engram CPU lookup (once per DP replica; Layer 1 & Layer 14 execute concurrently via rayon::join!)
    let engram_n = t * ENGRAM_OUT_DIM;
    let mut engram_mask_f32 = vec![0.0f32; t];
    let engram_bufs = if !batch.is_dummy {
        let mut b0: Vec<bf16> = Vec::with_capacity(engram_n);
        let mut b1: Vec<bf16> = Vec::with_capacity(engram_n);
        unsafe {
            b0.set_len(engram_n);
            b1.set_len(engram_n);
        }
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
        rayon::join(
            || engram_tables.lookup_batch_bf16(0, &rows0, &mut b0),
            || engram_tables.lookup_batch_bf16(1, &rows1, &mut b1),
        );
        [b0, b1]
    } else {
        [vec![bf16::ZERO; engram_n], vec![bf16::ZERO; engram_n]]
    };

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
        _min_c2_seq_len: min_c2_seq_len,
        swa_flat_slots,
        swa_bt_rect,
        swa_bt_cols,
        c1_flat_slots,
        c1_bt_rect,
        c1_bt_cols,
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

/// Shared lock-step synchronization mailbox across all local NPU worker threads in the same Rust process.
pub(crate) struct SharedSync {
    pub(crate) barrier_all: Barrier,
    /// Per-local-DP TP synchronization barriers (used after `tp_rank == 0` writes Active Host RAM Long KV).
    pub(crate) dp_tp_barriers: Vec<Arc<Barrier>>,
    /// Per-local-rank flag indicating whether an AclGraph capture is needed on this step.
    pub(crate) graph_capture_flags: Mutex<Vec<bool>>,
    /// All eight workers must agree before using a different collective sequence.
    replicated_decode: AtomicBool,
    /// One-time startup lock serializing CANN custom AICPU `.so` registration (`SMLA + QLI + QSLI`).
    aicpu_init_lock: Mutex<()>,
    /// Per-local-rank vocab-parallel logits/top-1 results collected at step end.
    logit_shards: Mutex<Vec<Option<LogitShardResult>>>,
    /// Per-DP-replica DSpark proposed draft tokens (`[dp_size][B][k_draft]`).
    pub(crate) dspark_draft_results: Mutex<Vec<Option<Vec<Vec<i32>>>>>,
    /// Rows in the last AclGraph context and carry buffers. Zero after an eager step.
    last_graph_rows: Mutex<usize>,
    /// Result mailbox for rank-0 NPU `VisionEncoder::encode` calls.
    vision_result: Mutex<Option<Result<VisionEmbeds>>>,
    /// Result mailbox for rank-0-of-DP NPU `gather_ascend_hbm_chunk` KDN D2H exports.
    kdn_gather_result: Mutex<Option<Result<PinnedStagingSlab>>>,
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
        dp_batches: Vec<Option<Arc<PreparedDpBatch>>>,
        bucket: Option<(usize, usize)>,
        t_local_ep: usize,
        force_graph_capture: bool,
    },
    DsparkPropose {
        dp_reqs: Vec<Option<Arc<DsparkProposeBatch>>>,
        b_cap: usize,
        k_draft: usize,
        force_graph_capture: bool,
    },
    EncodeVision {
        img: Arc<PreprocessedImage>,
    },
    KdnGatherChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
    },
    KdnScatterChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        slab: Arc<PinnedStagingSlab>,
    },
    Shutdown,
}

struct CmdChannel {
    state: Mutex<(u64, Option<WorkerCmd>)>,
    cv: Condvar,
    done_state: Mutex<(u64, usize, Vec<Option<Result<()>>>)>,
    done_cv: Condvar,
}

// Only used during startup. A rank which cannot load its image or weights
// must release its peers before they issue the first local warmup collective.
struct WarmupGate {
    remaining: Mutex<Option<usize>>,
    changed: Condvar,
}

impl WarmupGate {
    fn new(n: usize) -> Self {
        Self {
            remaining: Mutex::new(Some(n)),
            changed: Condvar::new(),
        }
    }

    fn wait(&self) -> Result<()> {
        let mut left = self.remaining.lock().unwrap();
        if let Some(n) = left.as_mut() {
            *n -= 1;
            if *n == 0 {
                self.changed.notify_all();
            }
        }
        let left = self
            .changed
            .wait_while(left, |n| matches!(n,Some(v) if *v>0))
            .unwrap();
        anyhow::ensure!(left.is_some(), "local rank failed before HCCL warmup");
        Ok(())
    }

    fn cancel(&self) {
        let mut left = self.remaining.lock().unwrap();
        // Once released, every rank must call the same collectives.
        if *left != Some(0) {
            *left = None;
            self.changed.notify_all();
        }
    }
}

impl CmdChannel {
    fn shutdown(&self) {
        let mut st = self.state.lock().unwrap();
        st.0 += 1;
        st.1 = Some(WorkerCmd::Shutdown);
        self.cv.notify_all();
    }
}

#[test]
fn cancelled_warmup_releases_all_arrivals() {
    for failed in [true, false] {
        let gate = Arc::new(WarmupGate::new(8));
        let workers = (0..7)
            .map(|_| {
                let gate = gate.clone();
                std::thread::spawn(move || gate.wait().is_ok())
            })
            .collect::<Vec<_>>();
        if failed {
            gate.cancel();
        } else {
            gate.wait().unwrap();
            gate.cancel();
        }
        for w in workers {
            assert_ne!(w.join().unwrap(), failed);
        }
    }
}

/// Handle for an in-flight asynchronous DSpark MTP commit + propose command running across all NPUs.
/// Allows the scheduler CPU thread to run detokenization, `<think>` splitting, SSE streaming,
/// and APC prefix-block sealing concurrently while the Ascend 910B NPUs execute DSpark!
pub struct DsparkPending {
    gen: u64,
    key: DsparkGraphKey,
}

/// Multi-card Ascend 910B1 Pure-Rust DeepSeek-V4.1-Flash Engine.
/// Runs `plan.local_npus` persistent local OS worker threads pinned to PCIe NUMA cores, supporting
/// any valid single-node or multi-node `ParallelPlan { nnodes, local_npus, dp, tp, ep, dspark_ep }`
/// (including all 4 legacy presets plus `auto` and explicit `DP × TP = EP` topologies).
pub struct DeepSeekV41Engine {
    pub cfg: Arc<ModelConfig>,
    pub mode: ParallelPlan,
    pub cluster: ClusterConfig,
    pub load_mtp: bool,
    pub hasher: Arc<EngramHasher>,
    pub engram_tables: Arc<EngramTables>,
    pub num_kv_blocks: usize,
    pub num_swa_blocks: usize,
    pub num_c1_blocks: usize,
    pub num_c2_blocks: usize,
    /// Active Host RAM Long KV C1 block count per DP replica (Plan B sparse-gather).
    pub num_ram_c1_blocks: usize,
    /// Active Host RAM Long KV C2 block count per DP replica (Plan B sparse-gather).
    pub num_ram_c2_blocks: usize,
    pub rope_max_pos: usize,
    pub max_seqs: usize,
    /// Loaded DeepSeek-V4.1 multimodal vision configuration when vision weights are active on Device 0.
    pub vision_config: Option<VisionConfig>,
    cmd: Arc<CmdChannel>,
    sync: Arc<SharedSync>,
    cluster_master: Option<Mutex<ClusterMaster>>,
    cluster_worker: Option<Mutex<ClusterWorker>>,
    /// Cluster-wide lockstep AclGraph key registry (tracked on master so ALL 16 ranks enter
    /// Phase A eager + Phase B symmetric capture together whenever ANY DP replica misses!).
    captured_decode_keys: Mutex<Vec<HashSet<DecodeGraphKey>>>,
    captured_dspark_keys: Mutex<HashSet<DsparkGraphKey>>,
    graph_disabled: bool,
    tbo_enabled: bool,
    tbo_min_b: usize,
    /// Retained read-only weight shard `mmap`s (0 open FDs, 0 anonymous RAM): keeping them mapped
    /// until process exit eliminates BOTH ~21s of synchronous boot `munmap` TLB shootdowns AND
    /// any background `mm->mmap_lock` stalls on first-request Engram page faults!
    _retained_shards: Vec<Arc<crate::safetensors::MmapShard>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    _runtime: AclRuntime,
}

/// Pin each NPU worker thread (and CANN/HCCL threads it spawns) to its PCIe-local
/// Kunpeng-920 NUMA node on Atlas 800T A2 (verified via `/sys/bus/pci/devices/*/local_cpulist`):
/// NPU {0,2}->node 6 (144..168), {1,3}->node 0 (0..24), {4,6}->node 4 (96..120), {5,7}->node 2 (48..72).
fn pin_thread_to_numa_node(rank: usize) {
    #[cfg(target_os = "linux")]
    {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0);
        if avail < 192 {
            return;
        }
        const ATLAS_800T_A2_NPU_NUMA: [usize; 8] = [6, 0, 6, 0, 4, 2, 4, 2];
        let node = ATLAS_800T_A2_NPU_NUMA[rank % 8];
        let base_cpu = node * 24;
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for cpu in base_cpu..(base_cpu + 24) {
                if cpu < avail {
                    libc::CPU_SET(cpu, &mut set);
                }
            }
            let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            if rc != 0 && rank == 0 {
                eprintln!("[dsv41-numa] warning: sched_setaffinity failed for rank {rank}");
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = rank;
}

/// Partition `local_devices` into contiguous intra-node HCCS communicator groups of size `group_size`.
fn init_intra_node_groups(local_devices: &[i32], group_size: usize) -> Result<Vec<HcclHandle>> {
    anyhow::ensure!(
        group_size >= 1 && local_devices.len() % group_size == 0,
        "Invalid intra-node HCCL group_size={group_size} for {} local devices",
        local_devices.len()
    );
    let mut out = Vec::with_capacity(local_devices.len());
    for chunk in local_devices.chunks(group_size) {
        let mut group = HcclHandle::init_all(chunk)?;
        out.append(&mut group);
    }
    Ok(out)
}

/// Choose dynamic per-NPU eager scratch arena size from `ep_size` and current free HBM headroom
/// (or honor explicit `DSV41_EAGER_ARENA_MIB` override).
fn compute_eager_arena_bytes(ep_size: usize, free_hbm_bytes: usize) -> usize {
    const MIB: usize = 1024 * 1024;
    if let Some(mib) = std::env::var("DSV41_EAGER_ARENA_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return mib * MIB;
    }
    // 192 MiB * EP matches exact validated baselines (EP8 -> 1.5 GiB, EP16 -> 3.0 GiB) and scales
    // smoothly up to 4.0 GiB on 3/4/8+ node EP clusters while clamping to <=15% of free HBM.
    let target_bytes = (ep_size.saturating_mul(192)).clamp(1536, 4096) * MIB;
    let hbm_cap = (free_hbm_bytes / 100).saturating_mul(15).max(512 * MIB);
    let aligned_cap = (hbm_cap / (64 * MIB)) * (64 * MIB);
    target_bytes.min(aligned_cap.max(512 * MIB))
}

impl DeepSeekV41Engine {
    pub fn load(
        model_dir: &str,
        mode: ParallelPlan,
        load_mtp: bool,
        max_kv_blocks_override: Option<usize>,
        max_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_cluster(
            model_dir,
            mode,
            load_mtp,
            max_kv_blocks_override,
            max_seqs,
            ClusterConfig::single_node(),
        )
    }

    pub fn load_with_cluster(
        model_dir: &str,
        mode: ParallelPlan,
        load_mtp: bool,
        max_kv_blocks_override: Option<usize>,
        max_seqs: usize,
        cluster: ClusterConfig,
    ) -> Result<Self> {
        cluster.validate_for_plan(mode)?;
        let t0 = Instant::now();
        let cfg = Arc::new(ModelConfig::load(model_dir)?);
        mode.validate_for_model(&cfg, load_mtp)?;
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
        let local_n = mode.local_world_size();
        anyhow::ensure!(ndev >= local_n, "Need {local_n} Ascend 910B NPUs, found {ndev}");

        let local_devices: Vec<i32> = (0..local_n as i32).collect();
        let mut cluster_master: Option<ClusterMaster> = None;
        let mut cluster_worker: Option<ClusterWorker> = None;

        let t_hccl = Instant::now();
        let ep_comms: Vec<HcclHandle> = if cluster.is_multinode() {
            let model_fp = ModelFingerprint::from_cfg(&cfg, load_mtp, max_seqs);
            let rank_offset = mode.global_rank(cluster.node_rank, 0);
            if let Some(ref rt_path) = cluster.rank_table_file {
                // On CANN 9.3.0, HcclCommInitClusterInfo binds port 60000 and may only be called
                // ONCE per NPU device: initialize the cross-node EP communicator first and reuse
                // `comms[0].comm` strictly between lockstep forward steps for pure-RoCE control.
                tracing::info!(
                    "Node {}/{}: joining {}-rank cross-node RoCE EP communicator via rank_table '{}' (rank_offset={rank_offset})...",
                    cluster.node_rank,
                    cluster.nnodes,
                    mode.ep_size(),
                    rt_path
                );
                let comms = HcclHandle::init_cluster_info_parallel(
                    &local_devices,
                    mode.ep_size(),
                    rank_offset,
                    rt_path,
                )?;
                if cluster.is_master() {
                    let master = ClusterMaster::accept_and_bootstrap_roce(
                        &cluster,
                        mode,
                        &model_fp,
                        comms[0].comm,
                    )?;
                    cluster_master = Some(master);
                } else {
                    let worker = ClusterWorker::connect_and_bootstrap_roce(
                        &cluster,
                        mode,
                        &model_fp,
                        comms[0].comm,
                    )?;
                    cluster_worker = Some(worker);
                }
                comms
            } else {
                let ep_root_info = if cluster.is_master() {
                    let info = if mode.needs_cross_node_ep() {
                        HcclHandle::get_root_info_on_device(local_devices[0])?
                    } else {
                        crate::cann::HcclRootInfo::default()
                    };
                    let master =
                        ClusterMaster::accept_and_bootstrap(&cluster, mode, &model_fp, &info)?;
                    cluster_master = Some(master);
                    info
                } else {
                    let (worker, info) =
                        ClusterWorker::connect_and_bootstrap(&cluster, mode, &model_fp)?;
                    cluster_worker = Some(worker);
                    info
                };

                if mode.needs_cross_node_ep() {
                    tracing::info!(
                        "Node {}/{}: joining {}-rank cross-node RoCE EP communicator (rank_offset={rank_offset})...",
                        cluster.node_rank,
                        cluster.nnodes,
                        mode.ep_size()
                    );
                    HcclHandle::init_root_info_parallel(
                        &local_devices,
                        mode.ep_size(),
                        rank_offset,
                        &ep_root_info,
                    )?
                } else {
                    init_intra_node_groups(&local_devices, mode.ep_size())?
                }
            }
        } else {
            init_intra_node_groups(&local_devices, mode.ep_size())?
        };
        let tp_comms = init_intra_node_groups(&local_devices, mode.tp_size())?;
        let dspark_ep_comms: Vec<Option<HcclHandle>> =
            if load_mtp && mode.dspark_ep != mode.ep && mode.dspark_ep != mode.tp {
                init_intra_node_groups(&local_devices, mode.dspark_ep)?
                    .into_iter()
                    .map(Some)
                    .collect()
            } else {
                (0..local_n).map(|_| None).collect()
            };
        tracing::info!(
            "HCCL initialized in {:.2}s (node={}/{}, mode={}, local_npus={}, DP={} TP={} EP={} DSparkEP={})",
            t_hccl.elapsed().as_secs_f64(),
            cluster.node_rank,
            cluster.nnodes,
            mode.name(),
            mode.local_npus,
            mode.dp_size(),
            mode.tp_size(),
            mode.ep_size(),
            mode.dspark_ep_size()
        );

        let store = Arc::new(SafeTensorsStore::open(model_dir)?);
        let cmd = Arc::new(CmdChannel {
            state: Mutex::new((0, None)),
            cv: Condvar::new(),
            done_state: Mutex::new((0, 0, (0..local_n).map(|_| None).collect())),
            done_cv: Condvar::new(),
        });
        let local_dp_count = mode.local_dp_ranks(cluster.node_rank).len().max(1);
        let dp_tp_barriers: Vec<Arc<Barrier>> = (0..local_dp_count)
            .map(|_| Arc::new(Barrier::new(mode.tp_size())))
            .collect();
        let sync = Arc::new(SharedSync {
            barrier_all: Barrier::new(local_n),
            dp_tp_barriers,
            graph_capture_flags: Mutex::new(vec![false; local_n]),
            replicated_decode: AtomicBool::new(
                mode == ParallelPlan::perf()
                    && cfg.text_config.hidden_size == 5120
                    && cfg.text_config.n_routed_experts == 384
                    && cfg.text_config.num_experts_per_tok == 6
                    && std::env::var_os("DSV41_REPLICATED_DISABLE").is_none()
                    && std::env::var("HCCL_OP_EXPANSION_MODE").as_deref() == Ok("AIV")
                    && std::env::var("HCCL_DETERMINISTIC").as_deref() == Ok("true")
                    && std::env::var_os("HCCL_ALGO").is_none(),
            ),
            aicpu_init_lock: Mutex::new(()),
            logit_shards: Mutex::new(vec![None; local_n]),
            dspark_draft_results: Mutex::new(vec![None; mode.dp_size()]),
            last_graph_rows: Mutex::new(0),
            vision_result: Mutex::new(None),
            kdn_gather_result: Mutex::new(None),
        });

        let enable_vision = std::env::var("DSV41_VISION").map(|v| v != "0").unwrap_or(true)
            && cluster.is_master()
            && VisionEncoder::has_vision_weights(model_dir);
        let vision_config = if enable_vision {
            Some(VisionConfig::from_model_dir(model_dir)?)
        } else {
            None
        };
        let model_dir_owned = model_dir.to_string();

        let target_max_len = std::env::var("DSV41_MAX_MODEL_LEN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| cfg.effective_max_position_embeddings());
        let rope_max_pos = (target_max_len.min(MAX_GRAPH_BT_COLS * KV_BLOCK_SIZE - 128) + 128)
            .max(131_072 + 128);

        let (phase1_tx, phase1_rx) = mpsc::channel();
        let warm = Arc::new(WarmupGate::new(local_n));
        let kv_plan_gate = Arc::new((
            Mutex::new(None::<Result<(usize, usize, usize, usize, usize, Vec<Arc<RamLongKvPool>>)>>),
            Condvar::new(),
        ));
        let (phase2_tx, phase2_rx) = mpsc::channel();

        let node_rank = cluster.node_rank;
        let local_dp_ranks = mode.local_dp_ranks(node_rank);
        let mut workers = Starting::new(local_n, || {
            // Workers may be waiting at any of these points when a peer fails.
            warm.cancel();
            let mut plan = kv_plan_gate.0.lock().unwrap();
            if plan.is_none() {
                *plan = Some(Err(anyhow::anyhow!("cancelled KV allocation")));
                kv_plan_gate.1.notify_all();
            }
            drop(plan);
            cmd.shutdown();
        });
        let ep_iter = ep_comms.into_iter();
        let tp_iter = tp_comms.into_iter();
        let dspark_ep_iter = dspark_ep_comms.into_iter();
        for (local_rank, ((ep_comm, tp_comm), dspark_ep_comm_opt)) in
            ep_iter.zip(tp_iter).zip(dspark_ep_iter).enumerate()
        {
            let global_rank = mode.global_rank(node_rank, local_rank);
            let dp_rank_for_worker = mode.dp_rank_of(global_rank);
            let local_dp_idx = local_dp_ranks
                .iter()
                .position(|&d| d == dp_rank_for_worker)
                .unwrap_or(0);
            let store_c = Arc::clone(&store);
            let cfg_c = Arc::clone(&cfg);
            let eng_c = Arc::clone(&engram_tables);
            let cmd_c = Arc::clone(&cmd);
            let sync_c = Arc::clone(&sync);
            let mut p1_c = Report::new(&phase1_tx, global_rank);
            let warm_c = Arc::clone(&warm);
            let kv_gate_c = Arc::clone(&kv_plan_gate);
            let mut p2_c = Report::new(&phase2_tx, global_rank);
            let model_dir_c = model_dir_owned.clone();
            let load_vision_on_rank = enable_vision && local_rank == 0 && node_rank == 0;
            let handle = std::thread::Builder::new()
                .name(format!("dsv41-npu-{local_rank}-g{global_rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    pin_thread_to_numa_node(local_rank);
                    let phase1_res = (|| -> Result<(DeviceCtx, RankWeights, RopeTables, Option<VisionEncoder>, usize, (usize, usize, usize), (usize, usize), f64, f64, f64, f64)> {
                        let t_r0 = Instant::now();
                        // 512 MiB persistent workspace prevents mid-serving workspace reallocation
                        // during chunked prefill (which would otherwise invalidate all pre-captured AclGraphs!).
                        let mut ctx = DeviceCtx::new(local_rank as i32, 512 * 1024 * 1024)?;
                        let weights = load_rank_weights(
                            &store_c,
                            &cfg_c,
                            &eng_c,
                            mode,
                            global_rank,
                            load_mtp,
                            &mut ctx,
                        )?;
                        // One ineligible worker keeps the whole instance on
                        // sequence parallelism. Phase 1 completes on every rank
                        // before the first capture or replay can start.
                        if !weights.layers.iter().all(|layer| {
                            matches!(&layer.routed_experts, RoutedExpertsWeights::W4A16Group32(w)
                                if w.w13_packed.shape == [48, 36, 5120, 16]
                                && w.w2_packed.shape == [48, 40, 2304, 16])
                        }) {
                            sync_c.replicated_decode.store(false, Ordering::Release);
                        }
                        drop(store_c);
                        let vision_enc = if load_vision_on_rank {
                            let tv = Instant::now();
                            let enc = VisionEncoder::load(&ctx, &model_dir_c)?;
                            tracing::info!(
                                "Node 0 NPU 0 loaded VisionEncoder ({} BF16 tensors) in {:.2}s",
                                enc.loaded_tensors(),
                                tv.elapsed().as_secs_f64()
                            );
                            Some(enc)
                        } else {
                            None
                        };
                        let dt_weights = t_r0.elapsed().as_secs_f64();
                        let t_arena = Instant::now();
                        // Build F32 RoPE tables covering full `rope_max_pos` (e.g. 1,048,576 + 128 = 1,048,704)
                        // so DSpark speculative verification near max_model_len never triggers GatherV3 OOB!
                        let rope = RopeTables::build(local_rank as i32, &cfg_c.text_config, rope_max_pos)?;
                        let (free_before_arena, _) = ctx.mem_info()?;
                        let eager_arena_bytes = compute_eager_arena_bytes(mode.ep_size(), free_before_arena);
                        ctx.init_arena(eager_arena_bytes)?;
                        ctx.init_graph_arena(512 * 1024 * 1024)?; // 512 MiB static AclGraph scratch arena (supports TBO!)
                        let dt_arena = t_arena.elapsed().as_secs_f64();
                        let t_aicpu = Instant::now();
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
                        let dt_aicpu = t_aicpu.elapsed().as_secs_f64();
                        let t_bar = Instant::now();
                        {
                            let s1 = ctx.arena_zeros(&[16], DType::BF16)?;
                            let r_ep = ctx.arena_zeros(&[16 * (mode.ep_size() as i64)], DType::BF16)?;
                            let rtp = ctx.arena_zeros(&[16 * (mode.tp_size() as i64)], DType::BF16)?;
                            let draft = dspark_ep_comm_opt.as_ref().map(|comm| {
                                ctx.arena_zeros(&[16 * comm.world_size as i64], DType::BF16)
                            }).transpose()?;
                            warm_c.wait()?;
                            ep_comm.all_gather(s1.buf.ptr, r_ep.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            ep_comm.reduce_scatter_sum(r_ep.buf.ptr, s1.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            tp_comm.all_gather(s1.buf.ptr, rtp.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            tp_comm.reduce_scatter_sum(rtp.buf.ptr, s1.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            if let (Some(d_comm), Some(rd)) = (&dspark_ep_comm_opt, &draft) {
                                d_comm.all_gather(s1.buf.ptr, rd.buf.ptr, 16, DType::BF16, ctx.stream)?;
                                d_comm.reduce_scatter_sum(rd.buf.ptr, s1.buf.ptr, 16, DType::BF16, ctx.stream)?;
                            }
                            ctx.sync()?;
                            ctx.arena_reset_to(0);
                        }
                        let dt_hccl_warm = t_bar.elapsed().as_secs_f64();
                        let (free_b, _) = ctx.mem_info()?;
                        let (rec_swa, rec_c1, rec_c2, rec_ram_c1, rec_ram_c2) =
                            KvCachePool::recommend_blocks_with_ram(
                                free_b,
                                // Both 512 MiB workspaces + 1.5 GiB arena + 512 MiB graph_arena are already allocated;
                                // pre-captured AclGraphs need ~480 MiB total, leaving >1.5 GiB free headroom at 2.0 GiB reserve!
                                std::env::var("DSV41_RESERVE_HBM_MIB")
                                    .ok()
                                    .and_then(|v| v.trim().parse::<usize>().ok())
                                    .map(|m| m * 1024 * 1024)
                                    .unwrap_or_else(|| if load_mtp { 2048 * 1024 * 1024 } else { 1536 * 1024 * 1024 }),
                                target_max_len,
                                load_mtp,
                                local_dp_count,
                            );
                        Ok((ctx, weights, rope, vision_enc, free_b, (rec_swa, rec_c1, rec_c2), (rec_ram_c1, rec_ram_c2), dt_weights, dt_arena, dt_aicpu, dt_hccl_warm))
                    })();

                    let (mut ctx, weights, rope, vision_enc, dt_weights, dt_arena, dt_aicpu, dt_hccl_warm) = match phase1_res {
                        Ok((ctx, weights, rope, vision_enc, free_b, rec_blocks, rec_ram, dw, da, dai, dhw)) => {
                            p1_c.send(Ok((free_b, rec_blocks, rec_ram)));
                            (ctx, weights, rope, vision_enc, dw, da, dai, dhw)
                        }
                        Err(e) => {
                            p1_c.send(Err(e));
                            return;
                        }
                    };

                    // Wait for cluster-wide agreed 3-pool `(swa, c1, c2)` + Active RAM `(ram_c1, ram_c2)` plan
                    let (agreed_swa, agreed_c1, agreed_c2, agreed_ram_c1, agreed_ram_c2, ram_kv) = {
                        let mut g = kv_gate_c.0.lock().unwrap();
                        while g.is_none() {
                            g = kv_gate_c.1.wait(g).unwrap();
                        }
                        match g.as_ref().unwrap() {
                            Ok((s, c1, c2, rc1, rc2, pools)) => {
                                (*s, *c1, *c2, *rc1, *rc2, Arc::clone(&pools[local_dp_idx]))
                            }
                            Err(_) => return,
                        }
                    };

                    let t_kv = Instant::now();
                    let kv_res = KvCachePool::allocate_with_ram(
                        &ctx,
                        &cfg_c.text_config,
                        agreed_swa,
                        agreed_c1,
                        agreed_c2,
                        agreed_ram_c1,
                        agreed_ram_c2,
                        max_seqs,
                        load_mtp,
                    );
                    let mut kv = match kv_res {
                        Ok(kv) => {
                            if local_rank == 0 {
                                tracing::info!(
                                    "Node {node_rank} NPU 0 (global_rank={global_rank}) init breakdown: \
                                     weights={dt_weights:.2}s arena={dt_arena:.2}s aicpu_reg={dt_aicpu:.2}s \
                                     hccl_warm={dt_hccl_warm:.2}s kv_alloc={:.2}s (swa={agreed_swa}, hbm_c1={agreed_c1}, hbm_c2={agreed_c2}, ram_c1={agreed_ram_c1}, ram_c2={agreed_ram_c2}, rope_max_pos={rope_max_pos})",
                                    t_kv.elapsed().as_secs_f64()
                                );
                            }
                            let nb = (kv.num_swa_blocks, kv.num_c1_blocks, kv.num_c2_blocks);
                            p2_c.send(Ok(nb));
                            kv
                        }
                        Err(e) => {
                            p2_c.send(Err(e));
                            return;
                        }
                    };

                    let dspark_ep_comm = dspark_ep_comm_opt.as_ref().unwrap_or(
                        if mode.dspark_ep == mode.ep {
                            &ep_comm
                        } else {
                            &tp_comm
                        },
                    );
                    worker_loop(
                        local_rank,
                        global_rank,
                        local_dp_idx,
                        &cfg_c,
                        mode,
                        &mut ctx,
                        &weights,
                        &rope,
                        vision_enc.as_ref(),
                        &mut kv,
                        &ram_kv,
                        &ep_comm,
                        &tp_comm,
                        dspark_ep_comm,
                        &cmd_c,
                        &sync_c,
                    );
                })?;
            workers.push(handle);
        }

        // Wait for Phase 1 on all 8 local NPUs
        let mut local_min_free = usize::MAX;
        let mut local_min_swa = usize::MAX;
        let mut local_min_c1 = usize::MAX;
        let mut local_min_c2 = usize::MAX;
        let mut local_min_ram_c1 = usize::MAX;
        let mut local_min_ram_c2 = usize::MAX;
        for _ in 0..local_n {
            let (free_b, (rec_swa, rec_c1, rec_c2), (rec_rc1, rec_rc2)) = phase1_rx.recv()??;
            local_min_free = local_min_free.min(free_b);
            local_min_swa = local_min_swa.min(rec_swa);
            local_min_c1 = local_min_c1.min(rec_c1);
            local_min_c2 = local_min_c2.min(rec_c2);
            local_min_ram_c1 = local_min_ram_c1.min(rec_rc1);
            local_min_ram_c2 = local_min_ram_c2.min(rec_rc2);
        }
        let local_min_blocks = (local_min_swa, local_min_c1, local_min_c2);
        let local_ram_c2 = if local_min_ram_c2 == usize::MAX {
            0
        } else {
            local_min_ram_c2.min(local_min_ram_c1 / 2)
        };

        // All ranks index the same virtual block IDs. Negotiate host RAM as
        // well as HBM before allocating index tensors and host page pools.
        let kv_plan = if let Some(ref mut master) = cluster_master {
            master.negotiate_kv_plan_with_ram(local_min_blocks, local_ram_c2, max_kv_blocks_override)
        } else if let Some(ref mut worker) = cluster_worker {
            worker.report_and_receive_kv_plan_with_ram(local_min_free, local_min_blocks, local_ram_c2)
        } else {
            let (swa, mut c1, mut c2) = local_min_blocks;
            if let Some(ov_c1) = max_kv_blocks_override {
                let aligned_c2 = ((ov_c1 / 2) / 16).max(2) * 16;
                c2 = c2.min(aligned_c2);
                c1 = c2 * 2;
            }
            Ok(((swa, c1, c2), local_ram_c2))
        };

        let (agreed_blocks, agreed_ram_c1, agreed_ram_c2) = match kv_plan {
            Ok(((s, c1, c2), agreed_ram_c2)) => {
                let agreed_ram_c1 = agreed_ram_c2 * 2;
                let dp_ram_pools: Vec<Arc<RamLongKvPool>> = (0..local_dp_count)
                    .map(|_| Arc::new(RamLongKvPool::new(c1, agreed_ram_c1, c2, agreed_ram_c2)))
                    .collect();
                let mut kg = kv_plan_gate.0.lock().unwrap();
                *kg = Some(Ok((s, c1, c2, agreed_ram_c1, agreed_ram_c2, dp_ram_pools)));
                kv_plan_gate.1.notify_all();
                ((s, c1, c2), agreed_ram_c1, agreed_ram_c2)
            }
            Err(e) => return Err(e),
        };

        // Wait for Phase 2 KV allocation across all 8 local NPUs
        let (mut num_swa_blocks, mut num_c1_blocks, mut num_c2_blocks) = agreed_blocks;
        for _ in 0..local_n {
            let (ns, nc1, nc2) = phase2_rx.recv()??;
            num_swa_blocks = num_swa_blocks.min(ns);
            num_c1_blocks = num_c1_blocks.min(nc1);
            num_c2_blocks = num_c2_blocks.min(nc2);
        }
        let workers = workers.finish();
        let num_kv_blocks = num_c1_blocks.min(num_c2_blocks * 2);
        let retained_shards = store.take_all_shards();
        drop(store);
        tracing::info!(
            "DeepSeekV41Engine ready in {:.2}s (node={}/{}, mode={}, retained {} zero-FD shard mmaps) \
             | 3-Pool KV/DP: swa={} ({} SWA-tok), hbm_c1={} ({} tok), hbm_c2={} ({} tok), active_ram_c1={} ({} tok) | cluster Active Long-KV={} tokens | rope_max_pos={}",
            t0.elapsed().as_secs_f64(),
            cluster.node_rank,
            cluster.nnodes,
            mode.name(),
            retained_shards.len(),
            num_swa_blocks,
            num_swa_blocks * KV_BLOCK_SIZE,
            num_c1_blocks,
            num_c1_blocks * KV_BLOCK_SIZE,
            num_c2_blocks,
            num_c2_blocks * 2 * KV_BLOCK_SIZE,
            agreed_ram_c1,
            agreed_ram_c1 * KV_BLOCK_SIZE,
            (num_kv_blocks + agreed_ram_c1) * KV_BLOCK_SIZE * mode.dp_size(),
            rope_max_pos
        );

        let (graph_disabled, tbo_enabled, tbo_min_b) = read_graph_env_flags();
        Ok(Self {
            cfg,
            mode,
            cluster,
            load_mtp,
            hasher,
            engram_tables,
            num_kv_blocks,
            num_swa_blocks,
            num_c1_blocks,
            num_c2_blocks,
            num_ram_c1_blocks: agreed_ram_c1,
            num_ram_c2_blocks: agreed_ram_c2,
            rope_max_pos,
            max_seqs,
            vision_config,
            cmd,
            sync,
            cluster_master: cluster_master.map(Mutex::new),
            cluster_worker: cluster_worker.map(Mutex::new),
            captured_decode_keys: Mutex::new(vec![HashSet::new(); mode.dp_size()]),
            captured_dspark_keys: Mutex::new(HashSet::new()),
            graph_disabled,
            tbo_enabled,
            tbo_min_b,
            _retained_shards: retained_shards,
            workers,
            _runtime: runtime,
        })
    }

    /// Returns true if this engine instance is the master of a multi-node cluster.
    pub fn is_cluster_master(&self) -> bool {
        self.cluster_master.is_some()
    }

    /// Send a lightweight zero-compute keepalive ping over the RoCE/TCP cluster control plane
    /// so idle workers never hit `HCCL_EXEC_TIMEOUT` (`507048`) while waiting in `HcclRecv(hdr)`.
    pub fn cluster_heartbeat(&self) -> Result<()> {
        if let Some(ref master_mtx) = self.cluster_master {
            let mut master = master_mtx.lock().unwrap();
            master.broadcast_cmd(&ClusterStepCmd::Heartbeat)?;
            let _ = master.collect_resps()?;
        }
        Ok(())
    }

    /// Run the lockstep worker loop on non-master cluster nodes (`node_rank > 0`) until master shuts down.
    pub fn serve_cluster_worker(&self) -> Result<()> {
        let worker_mtx = self
            .cluster_worker
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("serve_cluster_worker called on non-worker node"))?;
        let mut worker = worker_mtx.lock().unwrap();
        tracing::info!(
            "Cluster worker node {} entering lockstep serving loop (mode={}, local_dp_ranks={:?}, kv_blocks={}, mtp={})",
            self.cluster.node_rank,
            self.mode.name(),
            self.mode.local_dp_ranks(self.cluster.node_rank),
            self.num_kv_blocks,
            self.load_mtp
        );
        loop {
            let cmd = worker.recv_cmd()?;
            match cmd {
                ClusterStepCmd::ForwardStep {
                    local_dp_batches,
                    bucket,
                    t_local_ep,
                    force_graph_capture,
                } => {
                    let resp = match self.forward_step_local(
                        local_dp_batches,
                        bucket,
                        t_local_ep,
                        force_graph_capture,
                    ) {
                        Ok(outs) => ClusterStepResp::ForwardStep(outs),
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::DsparkPropose {
                    local_dp_reqs,
                    b_cap,
                    k_draft,
                    force_graph_capture,
                } => {
                    let resp = match self.dspark_propose_local(
                        local_dp_reqs,
                        b_cap,
                        k_draft,
                        force_graph_capture,
                    ) {
                        Ok(outs) => ClusterStepResp::DsparkPropose(outs),
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::KdnGatherChunk {
                    dp_idx,
                    blocks,
                    include_swa,
                } => {
                    let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
                    let resp = if local_dps.contains(&dp_idx) {
                        match self.kdn_gather_chunk_local(dp_idx, blocks, include_swa) {
                            Ok(slab) => ClusterStepResp::KdnGatherChunk(encode_staging_slab_bin(&slab)),
                            Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                        }
                    } else {
                        ClusterStepResp::KdnGatherChunk(Vec::new())
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::KdnScatterChunk {
                    dp_idx,
                    blocks,
                    slab_bin,
                } => {
                    let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
                    let resp = if local_dps.contains(&dp_idx) {
                        match decode_staging_slab_bin(&slab_bin)
                            .and_then(|slab| self.kdn_scatter_chunk_local(dp_idx, blocks, Arc::new(slab)))
                        {
                            Ok(()) => ClusterStepResp::Ack,
                            Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                        }
                    } else {
                        ClusterStepResp::Ack
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::KdnGatherBatch { dp_idx, items } => {
                    let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
                    let resp = if local_dps.contains(&dp_idx) {
                        let mut out = Vec::with_capacity(items.len());
                        let mut err_msg: Option<String> = None;
                        for (blocks, include_swa) in items {
                            match self.kdn_gather_chunk_local(dp_idx, blocks, include_swa) {
                                Ok(slab) => out.push(encode_staging_slab_bin(&slab)),
                                Err(e) => {
                                    err_msg = Some(format!("{e:#}"));
                                    break;
                                }
                            }
                        }
                        match err_msg {
                            Some(e) => ClusterStepResp::Err(e),
                            None => ClusterStepResp::KdnGatherBatch(out),
                        }
                    } else {
                        ClusterStepResp::KdnGatherBatch(Vec::new())
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::KdnScatterBatch { dp_idx, items } => {
                    let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
                    let resp = if local_dps.contains(&dp_idx) {
                        let decoded: Result<Vec<(AscendChunkBlocks, PinnedStagingSlab)>> = items
                            .into_par_iter()
                            .map(|(blocks, slab_bin)| {
                                Ok((blocks, decode_staging_slab_bin(&slab_bin)?))
                            })
                            .collect();
                        match decoded {
                            Ok(pairs) => {
                                let mut err_msg: Option<String> = None;
                                for (blocks, slab) in pairs {
                                    if let Err(e) = self.kdn_scatter_chunk_local(
                                        dp_idx,
                                        blocks,
                                        Arc::new(slab),
                                    ) {
                                        err_msg = Some(format!("{e:#}"));
                                        break;
                                    }
                                }
                                match err_msg {
                                    Some(e) => ClusterStepResp::Err(e),
                                    None => ClusterStepResp::Ack,
                                }
                            }
                            Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                        }
                    } else {
                        ClusterStepResp::Ack
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::Heartbeat => {
                    worker.send_resp(&ClusterStepResp::Ack)?;
                }
                ClusterStepCmd::Shutdown => {
                    let _ = worker.send_resp(&ClusterStepResp::Ack);
                    tracing::info!(
                        "Cluster worker node {} received Shutdown from master",
                        self.cluster.node_rank
                    );
                    break;
                }
            }
        }
        Ok(())
    }

    /// Execute local node's portion of `forward_step`, returning `(dp_rank, StepOutput)` for each DP hosted on this node.
    fn forward_step_local(
        &self,
        local_dp_batches: Vec<(usize, StepBatch)>,
        bucket: Option<(usize, usize)>,
        t_local_ep: usize,
        force_graph_capture: bool,
    ) -> Result<Vec<(usize, StepOutput)>> {
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        let tp_size = self.mode.tp_size();

        // Prepare ONLY the DP batches hosted on THIS node (zero remote Engram CPU work!)
        let prepared_local: Vec<(usize, Arc<PreparedDpBatch>)> = local_dp_batches
            .into_par_iter()
            .map(|(dp, b)| (dp, Arc::new(prepare_dp_batch(b, &self.hasher, &self.engram_tables))))
            .collect();
        let mut prepared_slots: Vec<Option<Arc<PreparedDpBatch>>> = vec![None; self.mode.dp_size()];
        for (dp, pb) in prepared_local {
            prepared_slots[dp] = Some(pb);
        }

        // Dispatch command to all 8 local NPU worker threads
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::Step {
                dp_batches: prepared_slots.clone(),
                bucket,
                t_local_ep,
                force_graph_capture,
            });
            self.cmd.cv.notify_all();
            st.0
        };

        // Wait for all 8 local NPU worker threads to finish
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for slot in dg.2.iter_mut() {
                if let Some(res) = slot.take() {
                    res?;
                }
            }
        }

        // Assemble outputs for each local DP replica from its local vocab-parallel TP shards
        let shards = self.sync.logit_shards.lock().unwrap();
        let vocab_size = self.cfg.text_config.vocab_size;
        let node_rank_base = self.cluster.node_rank * local_n;
        let ran_graphed = *self.sync.last_graph_rows.lock().unwrap() > 0;
        let mut outputs = Vec::with_capacity(local_dps.len());

        for dp in local_dps {
            let pb = prepared_slots[dp].as_ref().expect("missing local PreparedDpBatch");
            let m_out = pb.batch.logit_token_indices.len();
            if pb.batch.is_dummy {
                outputs.push((
                    dp,
                    StepOutput {
                        greedy_tokens: vec![0; m_out],
                        top_logprobs: Vec::new(),
                        full_logits: None,
                        ran_graphed,
                    },
                ));
                continue;
            }
            let local_r0 = dp * tp_size - node_rank_base;
            let mut greedy_tokens = vec![0i32; m_out];
            let mut best_vals = vec![f32::NEG_INFINITY; m_out];

            for tp in 0..tp_size {
                let sh = shards[local_r0 + tp].as_ref().expect("missing logit shard");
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
                    let sh = shards[local_r0 + tp].as_ref().expect("missing logit shard");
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

            outputs.push((
                dp,
                StepOutput {
                    greedy_tokens,
                    top_logprobs,
                    full_logits: full_logits_out,
                    ran_graphed,
                },
            ));
        }

        Ok(outputs)
    }

    /// Execute one synchronous forward step across all DP replicas (`len == mode.dp_size()`).
    pub fn forward_step(&self, dp_batches: Vec<StepBatch>) -> Result<Vec<StepOutput>> {
        let dp_size = self.mode.dp_size();
        anyhow::ensure!(
            dp_batches.len() == dp_size,
            "Expected {dp_size} DP batches, got {}",
            dp_batches.len()
        );
        let tp_size = self.mode.tp_size();
        // Validate every replica before any worker enters a collective. Even
        // when an earlier replica needs RAM, later ones can have invalid IDs.
        let mut any_ram_long_kv = false;
        for batch in &dp_batches {
            anyhow::ensure!(
                batch.seq_lens.iter().all(|&len| len as usize <= self.rope_max_pos),
                "target sequence exceeds rotary table capacity of {}",
                self.rope_max_pos
            );
            any_ram_long_kv |= validate_kv_blocks(
                batch,
                self.max_seqs,
                self.num_swa_blocks,
                self.num_c1_blocks,
                self.num_c2_blocks,
                self.num_ram_c1_blocks,
                self.num_ram_c2_blocks,
            )?;
        }
        let bucket = if any_ram_long_kv {
            None
        } else {
            select_decode_bucket_raw(&dp_batches)
        };
        let t_local_ep = dp_batches
            .iter()
            .map(|b| (b.token_ids.len() + tp_size - 1) / tp_size)
            .max()
            .unwrap_or(1)
            .max(1);
        let step_keys: Option<Vec<DecodeGraphKey>> = if !self.graph_disabled {
            bucket.map(|(b_cap, q_len)| {
                dp_batches
                    .iter()
                    .map(|b| {
                        decode_graph_key_from_raw(
                            b,
                            b_cap,
                            q_len,
                            tp_size,
                            self.tbo_enabled,
                            self.tbo_min_b,
                        )
                    })
                    .collect()
            })
        } else {
            None
        };
        let force_graph_capture = if let Some(ref keys) = step_keys {
            let reg = self.captured_decode_keys.lock().unwrap();
            keys.iter().enumerate().any(|(dp, k)| !reg[dp].contains(k))
        } else {
            false
        };

        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_forward_step(
                self.mode,
                &dp_batches,
                bucket,
                t_local_ep,
                force_graph_capture,
            )?;
        }
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        let local_dp_batches: Vec<(usize, StepBatch)> = dp_batches
            .into_iter()
            .enumerate()
            .filter(|(dp, _)| local_dps.contains(dp))
            .collect();
        let local_outs =
            self.forward_step_local(local_dp_batches, bucket, t_local_ep, force_graph_capture)?;
        let mut by_dp: Vec<Option<StepOutput>> = vec![None; dp_size];
        for (dp, out) in local_outs {
            by_dp[dp] = Some(out);
        }
        if let Some(ref mut m) = master_guard {
            for (_node_rank, resp) in m.collect_resps()? {
                match resp {
                    ClusterStepResp::ForwardStep(remote_outs) => {
                        for (dp, out) in remote_outs {
                            by_dp[dp] = Some(out);
                        }
                    }
                    other => bail!("Unexpected cluster ForwardStep response: {other:?}"),
                }
            }
        }
        if force_graph_capture {
            if let Some(keys) = step_keys {
                let mut reg = self.captured_decode_keys.lock().unwrap();
                for (dp, k) in keys.into_iter().enumerate() {
                    reg[dp].insert(k);
                }
            }
        }
        Ok(by_dp
            .into_iter()
            .enumerate()
            .map(|(dp, o)| o.unwrap_or_else(|| panic!("missing StepOutput for dp_rank={dp}")))
            .collect())
    }

    fn dspark_propose_local(
        &self,
        local_dp_reqs: Vec<(usize, DsparkProposeBatch)>,
        b_cap: usize,
        k_draft: usize,
        force_graph_capture: bool,
    ) -> Result<Vec<(usize, Vec<Vec<i32>>)>> {
        let mut req_slots: Vec<Option<Arc<DsparkProposeBatch>>> = vec![None; self.mode.dp_size()];
        for (dp, req) in local_dp_reqs {
            req_slots[dp] = Some(Arc::new(req));
        }
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::DsparkPropose {
                dp_reqs: req_slots,
                b_cap,
                k_draft,
                force_graph_capture,
            });
            self.cmd.cv.notify_all();
            st.0
        };
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        let mut g = self.sync.dspark_draft_results.lock().unwrap();
        let mut out = Vec::with_capacity(local_dps.len());
        for dp in local_dps {
            out.push((dp, g[dp].take().unwrap_or_default()));
        }
        Ok(out)
    }

    /// Launch a DSpark 3-layer parallel block MTP commit + draft propose step asynchronously across all NPUs.
    /// Returns immediately in <5 µs so the host scheduler can overlap detokenization, SSE emission,
    /// and APC chunk sealing with the ~7 ms NPU DSpark execution!
    pub fn dspark_propose_launch(&self, dp_reqs: Vec<DsparkProposeBatch>) -> Result<DsparkPending> {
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
        let graph_rows = *self.sync.last_graph_rows.lock().unwrap();
        let mut max_b = 1;
        for req in dp_reqs.iter().filter(|r| !r.is_dummy) {
            req.validate_addresses(
                k_draft,
                self.max_seqs,
                self.rope_max_pos,
                self.cfg.text_config.sliding_window,
                self.num_swa_blocks,
                graph_rows,
            )?;
            max_b = max_b.max(req.anchor_tokens.len());
        }
        let b_cap = DECODE_BUCKETS
            .iter()
            .copied()
            .find(|&cap| cap >= max_b)
            .unwrap_or(max_b);
        let key = DsparkGraphKey { b_cap, k_draft };
        let force_graph_capture = !self.captured_dspark_keys.lock().unwrap().contains(&key);

        // Broadcast ONLY each worker's local DP reqs in compact binary BEFORE launching local workers!
        if let Some(ref master_mtx) = self.cluster_master {
            let mut m = master_mtx.lock().unwrap();
            m.broadcast_dspark_propose(self.mode, &dp_reqs, b_cap, k_draft, force_graph_capture)?;
        }

        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        let mut req_slots: Vec<Option<Arc<DsparkProposeBatch>>> = vec![None; self.mode.dp_size()];
        for (dp, req) in dp_reqs.into_iter().enumerate() {
            if local_dps.contains(&dp) {
                req_slots[dp] = Some(Arc::new(req));
            }
        }
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::DsparkPropose {
                dp_reqs: req_slots,
                b_cap,
                k_draft,
                force_graph_capture,
            });
            self.cmd.cv.notify_all();
            st.0
        };
        Ok(DsparkPending { gen, key })
    }

    /// Wait for an in-flight `dspark_propose_launch` step to complete and collect `[dp_size][B_dp][k_draft]` drafts.
    pub fn dspark_propose_wait(&self, pending: DsparkPending) -> Result<Vec<Vec<Vec<i32>>>> {
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < pending.gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        let dp_size = self.mode.dp_size();
        let mut by_dp: Vec<Option<Vec<Vec<i32>>>> = vec![None; dp_size];
        {
            let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
            let mut g = self.sync.dspark_draft_results.lock().unwrap();
            for dp in local_dps {
                by_dp[dp] = Some(g[dp].take().unwrap_or_default());
            }
        }
        if let Some(ref master_mtx) = self.cluster_master {
            let mut m = master_mtx.lock().unwrap();
            for (_node_rank, resp) in m.collect_resps()? {
                match resp {
                    ClusterStepResp::DsparkPropose(remote_outs) => {
                        for (dp, drafts) in remote_outs {
                            by_dp[dp] = Some(drafts);
                        }
                    }
                    other => bail!("Unexpected cluster DsparkPropose response: {other:?}"),
                }
            }
        }
        self.captured_dspark_keys.lock().unwrap().insert(pending.key);
        Ok(by_dp.into_iter().map(|o| o.unwrap_or_default()).collect())
    }

    /// Execute one synchronized DSpark 3-layer parallel block MTP commit + draft propose step across all NPUs.
    /// Returns `[dp_size][B_dp][k_draft]` proposed draft token IDs.
    pub fn dspark_propose(&self, dp_reqs: Vec<DsparkProposeBatch>) -> Result<Vec<Vec<Vec<i32>>>> {
        let pending = self.dspark_propose_launch(dp_reqs)?;
        self.dspark_propose_wait(pending)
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
            for &(tag, seq_len) in &[("short", (q_len as i32) + 8), ("mid-c1-qli", 600i32), ("long-qli", 1200i32)] {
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
                    c1_block_tables: vec![vec![0; n_swa_bt]; b_cap],
                    c2_block_tables: vec![vec![0; n_c2_bt]; b_cap],
                    logit_token_indices: (0..t).collect(),
                    return_top_logprobs: 0,
                    return_full_logits: false,
                    is_dummy: false,
                    vision_row_indices: Vec::new(),
                    vision_embeds_bf16: Vec::new(),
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

    /// Encode a preprocessed image on Node 0 Device 0 using the loaded `VisionEncoder`
    /// (32-layer ViT + 3x3 spatial downsample + GELU Aligner + sentinels -> `[num_tokens, 5120]` BF16).
    pub fn encode_vision(&self, img: Arc<PreprocessedImage>) -> Result<VisionEmbeds> {
        anyhow::ensure!(
            self.vision_config.is_some(),
            "image inputs are not enabled on this server (vision weights not loaded)"
        );
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::EncodeVision { img });
            self.cmd.cv.notify_all();
            st.0
        };
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        self.sync
            .vision_result
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing vision encoding result from rank 0"))?
    }

    /// Gather one 256-token paged KV chunk from a DP replica hosted on THIS node via `aclrtMemcpy`
    /// (executed on `tp_rank == 0` of `dp_idx`).
    pub fn kdn_gather_chunk_local(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
    ) -> Result<PinnedStagingSlab> {
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::KdnGatherChunk {
                dp_idx,
                blocks,
                include_swa,
            });
            self.cmd.cv.notify_all();
            st.0
        };
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        self.sync
            .kdn_gather_result
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing KDN HBM gather result for dp_idx={dp_idx} on node {}",
                    self.cluster.node_rank
                )
            })?
    }

    /// Scatter one decoded 256-token KDN chunk into ALL TP ranks of a DP replica hosted on THIS node
    /// via `aclrtMemcpy` H2D.
    pub fn kdn_scatter_chunk_local(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        slab: Arc<PinnedStagingSlab>,
    ) -> Result<()> {
        let gen = {
            let mut st = self.cmd.state.lock().unwrap();
            st.0 += 1;
            st.1 = Some(WorkerCmd::KdnScatterChunk {
                dp_idx,
                blocks,
                slab,
            });
            self.cmd.cv.notify_all();
            st.0
        };
        let local_n = self.mode.local_world_size();
        {
            let mut dg = self.cmd.done_state.lock().unwrap();
            while dg.0 < gen || dg.1 < local_n {
                dg = self.cmd.done_cv.wait(dg).unwrap();
            }
            for r in dg.2.iter_mut() {
                if let Some(res) = r.take() {
                    res?;
                }
            }
        }
        Ok(())
    }

    /// Gather one 256-token paged KV chunk from ANY DP replica across the cluster (local NPU HBM
    /// on Node 0 or remote worker node via cluster control plane).
    pub fn kdn_gather_chunk(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
    ) -> Result<PinnedStagingSlab> {
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        if local_dps.contains(&dp_idx) {
            return self.kdn_gather_chunk_local(dp_idx, blocks, include_swa);
        }
        let master_mtx = self
            .cluster_master
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dp_idx={dp_idx} not hosted locally and no ClusterMaster"))?;
        let mut master = master_mtx.lock().unwrap();
        master.broadcast_cmd(&ClusterStepCmd::KdnGatherChunk {
            dp_idx,
            blocks,
            include_swa,
        })?;
        let resps = master.collect_resps()?;
        for (_rank, resp) in resps {
            if let ClusterStepResp::KdnGatherChunk(bin) = resp {
                if !bin.is_empty() {
                    return decode_staging_slab_bin(&bin);
                }
            }
        }
        bail!("no worker node returned KDN HBM gather payload for dp_idx={dp_idx}")
    }

    /// Scatter one decoded 256-token KDN chunk into ALL TP ranks of ANY DP replica across the cluster.
    pub fn kdn_scatter_chunk(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        slab: &PinnedStagingSlab,
    ) -> Result<()> {
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        if local_dps.contains(&dp_idx) {
            return self.kdn_scatter_chunk_local(dp_idx, blocks, Arc::new(slab.clone()));
        }
        let master_mtx = self
            .cluster_master
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dp_idx={dp_idx} not hosted locally and no ClusterMaster"))?;
        let mut master = master_mtx.lock().unwrap();
        master.broadcast_cmd(&ClusterStepCmd::KdnScatterChunk {
            dp_idx,
            blocks,
            slab_bin: encode_staging_slab_bin(slab),
        })?;
        let _ = master.collect_resps()?;
        Ok(())
    }

    /// Batched cluster-wide KDN HBM gather (collapses N remote per-chunk TCP RPCs into
    /// `ceil(N / 24)` pipelined batch round-trips across 2-node 16×910B clusters).
    pub fn kdn_gather_chunks_batch(
        &self,
        dp_idx: usize,
        items: &[(AscendChunkBlocks, bool)],
    ) -> Result<Vec<PinnedStagingSlab>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        if local_dps.contains(&dp_idx) {
            let mut out = Vec::with_capacity(items.len());
            for &(blocks, include_swa) in items {
                out.push(self.kdn_gather_chunk_local(dp_idx, blocks, include_swa)?);
            }
            return Ok(out);
        }
        let master_mtx = self
            .cluster_master
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dp_idx={dp_idx} not hosted locally and no ClusterMaster"))?;
        const RPC_BATCH: usize = 24;
        let mut all_slabs = Vec::with_capacity(items.len());
        for batch in items.chunks(RPC_BATCH) {
            let resps = {
                let mut master = master_mtx.lock().unwrap();
                master.broadcast_cmd(&ClusterStepCmd::KdnGatherBatch {
                    dp_idx,
                    items: batch.to_vec(),
                })?;
                master.collect_resps()?
            };
            let mut found = false;
            for (_rank, resp) in resps {
                if let ClusterStepResp::KdnGatherBatch(blobs) = resp {
                    if !blobs.is_empty() {
                        let decoded: Result<Vec<PinnedStagingSlab>> = blobs
                            .par_iter()
                            .map(|b| decode_staging_slab_bin(b))
                            .collect();
                        all_slabs.extend(decoded?);
                        found = true;
                        break;
                    }
                }
            }
            if !found {
                bail!("no worker node returned KdnGatherBatch payload for dp_idx={dp_idx}");
            }
        }
        Ok(all_slabs)
    }

    /// Batched cluster-wide KDN HBM scatter (parallel slab encoding + `ceil(N / 24)` batched RPCs).
    pub fn kdn_scatter_chunks_batch(
        &self,
        dp_idx: usize,
        items: &[(AscendChunkBlocks, PinnedStagingSlab)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let local_dps = self.mode.local_dp_ranks(self.cluster.node_rank);
        if local_dps.contains(&dp_idx) {
            for (blocks, slab) in items {
                self.kdn_scatter_chunk_local(dp_idx, *blocks, Arc::new(slab.clone()))?;
            }
            return Ok(());
        }
        let master_mtx = self
            .cluster_master
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dp_idx={dp_idx} not hosted locally and no ClusterMaster"))?;
        const RPC_BATCH: usize = 24;
        for batch in items.chunks(RPC_BATCH) {
            let encoded: Vec<(AscendChunkBlocks, Vec<u8>)> = batch
                .par_iter()
                .map(|(blocks, slab)| (*blocks, encode_staging_slab_bin(slab)))
                .collect();
            let mut master = master_mtx.lock().unwrap();
            master.broadcast_cmd(&ClusterStepCmd::KdnScatterBatch {
                dp_idx,
                items: encoded,
            })?;
            let _ = master.collect_resps()?;
        }
        Ok(())
    }

    /// Pre-warm CANN kernels and pre-capture 40-layer decode `AclGraph`s for standard batch buckets
    /// using permanently reserved null block 0 (never touches real KV blocks!).
    /// Eliminates cold multi-second JIT stalls on the first live requests.
    pub fn warmup_decode_graphs(&self, buckets: &[usize]) -> Result<()> {
        let t0 = Instant::now();
        let dp = self.mode.dp_size();
        // Warm short-context (`seq_len=10`), mid C1-QLI (`seq_len=600`), AND long C2+C1 QLI (`seq_len=1200`) graphs
        for &(tag, seq_len) in &[("short", 10i32), ("mid-c1-qli", 600i32), ("long-qli", 1200i32)] {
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
                    c1_block_tables: vec![vec![0; n_swa_bt]; b_cap],
                    c2_block_tables: vec![vec![0; n_c2_bt]; b_cap],
                    logit_token_indices: (0..b_cap).collect(),
                    return_top_logprobs: 0,
                    return_full_logits: false,
                    is_dummy: false,
                    vision_row_indices: Vec::new(),
                    vision_embeds_bf16: Vec::new(),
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

impl AscendHbmIo for DeepSeekV41Engine {
    fn gather_blocks(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
        dst: &mut PinnedStagingSlab,
    ) -> Result<()> {
        let gathered = self.kdn_gather_chunk(dp_idx, blocks, include_swa)?;
        *dst = gathered;
        Ok(())
    }

    fn scatter_blocks(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        src: &PinnedStagingSlab,
    ) -> Result<()> {
        self.kdn_scatter_chunk(dp_idx, blocks, src)
    }
}

impl Drop for DeepSeekV41Engine {
    fn drop(&mut self) {
        if let Some(ref master_mtx) = self.cluster_master {
            if let Ok(mut m) = master_mtx.lock() {
                let _ = m.broadcast_cmd(&ClusterStepCmd::Shutdown);
                let _ = m.collect_resps();
            }
        }
        self.cmd.shutdown();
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
    use_tbo: bool,
}

/// Keep a small residual stream on every rank to avoid the sequence
/// gathers and router all-gather. The attention and expert weights stay
/// sharded. Both branches use a deterministic BF16 collective.
fn replicate_bucket(mode: ParallelPlan, key: DecodeGraphKey, allowed: bool) -> bool {
    allowed
        && mode == ParallelPlan::perf()
        && !key.use_tbo
        && matches!(key.b_cap, 1 | 2 | 4 | 8)
        && (1..=6).contains(&key.q_len)
        && key.b_cap * key.q_len <= 3
}

/// Persistent fixed-address NPU input/output buffers for one static decode/verify bucket `(b_cap, q_len)`.
/// Shared across all `(has_c2, use_qli_c2, use_qli_c1)` graphs for the same `(b_cap, q_len)`!
struct DecodeGraphBufs {
    b_cap: usize,
    q_len: usize,
    t_cap: usize, // = b_cap * q_len
    t_local_ep: usize,
    // SP inputs (`[t_local_ep, ...]`)
    token_ids_sp: Tensor,      // [t_local_ep + 2] I32. The final two words count active rows.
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
    c1_bt: Tensor,             // [b_cap, MAX_GRAPH_BT_COLS] I32
    c1_slots: Tensor,          // [t_cap, 1] I32
    c2_seq_lens: Tensor,       // [b_cap] I32
    c2_residual: Tensor,       // [b_cap] I32
    c2_bt: Tensor,             // [b_cap, MAX_GRAPH_C2_BT_COLS] I32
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
    // TBO (Two-Batch Overlap) half-batch constant `cu_seqlens_q` + second microbatch (`MB1`) metadata
    cu_seqlens_q_half: Option<Tensor>, // [b_cap/2 + 1] I32
    smla_meta_swa_mb1: Tensor,         // [1024] I32
    smla_meta_c2_mb1: Tensor,          // [1024] I32
    smla_meta_c1_mb1: Tensor,          // [1024] I32
    qli_meta_c2_mb1: Tensor,           // [1024] I32
    qli_meta_c1_cand_mb1: Tensor,      // [1024] I32
    qsli_meta_c1_mb1: Tensor,          // [1024] I32
    // Fixed-address outputs read after `ctx.sync()`
    winners: Tensor,           // [t_cap, 2] I32, (FP32 bits, local ID)
    /// Optional combined DSpark context hidden states `[t_cap, 5120]` BF16 captured inside AclGraph
    dspark_ctx_hidden: Option<Tensor>,
    // Reusable page-locked DMA host staging buffers (zero heap alloc, 2.65x faster async H2D + zero-stall D2H!)
    h_token_ids_sp: PinnedBuf<i32>,
    h_engram_l1_sp: PinnedBuf<bf16>,
    h_engram_l14_sp: PinnedBuf<bf16>,
    h_engram_mask_sp: PinnedBuf<f32>,
    h_positions: PinnedBuf<i32>,
    h_swa_seq_lens: PinnedBuf<i32>,
    h_swa_bt: PinnedBuf<i32>,
    h_swa_slots: PinnedBuf<i32>,
    h_c1_bt: PinnedBuf<i32>,
    h_c1_slots: PinnedBuf<i32>,
    h_c2_seq_lens: PinnedBuf<i32>,
    h_c2_residual: PinnedBuf<i32>,
    h_c2_bt: PinnedBuf<i32>,
    h_c2_carry_read_idx: PinnedBuf<i32>,
    h_c2_out_slots: PinnedBuf<i32>,
    h_c2_rope_pos: PinnedBuf<i32>,
    h_c2_carry_write_slots: PinnedBuf<i32>,
    h_short_c2_idx: PinnedBuf<i32>,
    h_short_c1_idx: PinnedBuf<i32>,
    h_winners: PinnedBuf<[i32; 2]>,
}

impl DecodeGraphBufs {
    fn new(
        ctx: &DeviceCtx,
        b_cap: usize,
        q_len: usize,
        tp_size: usize,
        head_dim: usize,
        hidden_size: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        let dev = ctx.device_id;
        let t_cap = b_cap * q_len;
        let t_local_ep = (t_cap + tp_size - 1) / tp_size;
        let bc = b_cap as i64;
        let tc_i = t_cap as i64;
        let tl = t_local_ep as i64;

        let mut pre_mix_init_h = vec![0.0f32; t_local_ep * 4];
        for i in 0..t_local_ep {
            pre_mix_init_h[i * 4] = 1.0;
        }
        let cu_q_h: Vec<i32> = (0..=b_cap).map(|i| (i * q_len) as i32).collect();
        let cu_seqlens_q_half = if b_cap >= 2 && b_cap % 2 == 0 {
            let bh = b_cap / 2;
            let cu_half_h: Vec<i32> = (0..=bh).map(|i| (i * q_len) as i32).collect();
            Some(Tensor::from_slice(dev, &[(bh + 1) as i64], DType::I32, &cu_half_h)?)
        } else {
            None
        };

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
            token_ids_sp: Tensor::zeros(ctx, &[tl + 2], DType::I32)?,
            engram_l1_sp: Tensor::zeros(ctx, &[tl, ENGRAM_OUT_DIM as i64], DType::BF16)?,
            engram_l14_sp: Tensor::zeros(ctx, &[tl, ENGRAM_OUT_DIM as i64], DType::BF16)?,
            engram_mask_sp: Tensor::zeros(ctx, &[tl, 1, 1], DType::F32)?,
            pre_mix_init_sp: Tensor::from_slice(dev, &[tl, 4], DType::F32, &pre_mix_init_h)?,
            positions: Tensor::zeros(ctx, &[tc_i], DType::I32)?,
            cu_seqlens_q: Tensor::from_slice(dev, &[bc + 1], DType::I32, &cu_q_h)?,
            swa_seq_lens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            swa_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_BT_COLS as i64], DType::I32)?,
            swa_slots: Tensor::zeros(ctx, &[tc_i, 1], DType::I32)?,
            c1_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_BT_COLS as i64], DType::I32)?,
            c1_slots: Tensor::zeros(ctx, &[tc_i, 1], DType::I32)?,
            c2_seq_lens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            c2_residual: Tensor::zeros(ctx, &[bc], DType::I32)?,
            c2_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_C2_BT_COLS as i64], DType::I32)?,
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
            cu_seqlens_q_half,
            smla_meta_swa_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            smla_meta_c2_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            smla_meta_c1_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qli_meta_c2_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qli_meta_c1_cand_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            qsli_meta_c1_mb1: Tensor::zeros(ctx, &[1024], DType::I32)?,
            winners: Tensor::zeros(ctx, &[tc_i, 2], DType::I32)?,
            dspark_ctx_hidden,
            h_token_ids_sp: PinnedBuf::alloc_zeroed(t_local_ep + 2)?,
            h_engram_l1_sp: PinnedBuf::alloc_filled(t_local_ep * ENGRAM_OUT_DIM, bf16::ZERO)?,
            h_engram_l14_sp: PinnedBuf::alloc_filled(t_local_ep * ENGRAM_OUT_DIM, bf16::ZERO)?,
            h_engram_mask_sp: PinnedBuf::alloc_filled(t_local_ep, 0.0)?,
            h_positions: PinnedBuf::alloc_zeroed(t_cap)?,
            h_swa_seq_lens: PinnedBuf::alloc_filled(b_cap, q_len as i32)?,
            h_swa_bt: PinnedBuf::alloc_zeroed(b_cap * MAX_GRAPH_BT_COLS)?,
            h_swa_slots: PinnedBuf::alloc_zeroed(t_cap)?,
            h_c1_bt: PinnedBuf::alloc_zeroed(b_cap * MAX_GRAPH_BT_COLS)?,
            h_c1_slots: PinnedBuf::alloc_zeroed(t_cap)?,
            h_c2_seq_lens: PinnedBuf::alloc_zeroed(b_cap)?,
            h_c2_residual: PinnedBuf::alloc_zeroed(b_cap)?,
            h_c2_bt: PinnedBuf::alloc_zeroed(b_cap * MAX_GRAPH_C2_BT_COLS)?,
            h_c2_carry_read_idx: PinnedBuf::alloc_zeroed(t_cap)?,
            h_c2_out_slots: PinnedBuf::alloc_zeroed(t_cap)?,
            h_c2_rope_pos: PinnedBuf::alloc_zeroed(t_cap)?,
            h_c2_carry_write_slots: PinnedBuf::alloc_zeroed(t_cap)?,
            h_short_c2_idx: PinnedBuf::alloc_filled(t_cap * 512, -1)?,
            h_short_c1_idx: PinnedBuf::alloc_filled(t_cap * 512, -1)?,
            h_winners: PinnedBuf::alloc_zeroed(t_cap)?,
        };
        ctx.sync()?;
        Ok(bufs)
    }

    /// Populate pinned host staging buffers from `pb` and enqueue async H2D DMA on `stream`.
    fn upload_step_inputs(
        &mut self,
        pb: &PreparedDpBatch,
        tp_rank: usize,
        max_seqs: usize,
        key: DecodeGraphKey,
        stream: AclrtStream,
    ) -> Result<()> {
        let b_real = if pb.batch.is_dummy { 0 } else { pb.b };
        let t_real = b_real * self.q_len;
        let null_carry = max_seqs as i32;
        let fallback_tid = pb.batch.token_ids.first().copied().unwrap_or(0);

        // 1. Sequence-parallel slice owned by this TP rank (`t_local_ep` rows).
        //    In TBO mode, `h_*_sp[0..tl_h]` holds MB0's TP slice (`0..bc_h`) and
        //    `h_*_sp[tl_h..t_local_ep]` holds MB1's TP slice (`bc_h..t_cap`) so each half's
        //    TP_AG reconstructs `[0..bc_h)` and `[bc_h..t_cap)` in exact global order!
        let bc_h = if key.use_tbo { self.t_cap / 2 } else { self.t_cap };
        let tl_h = if key.use_tbo { self.t_local_ep / 2 } else { self.t_local_ep };
        // Appended counts travel with the existing IDs. Views of the metadata
        // remain valid when the same captured bucket replays at a smaller B.
        let counts = local_live_counts(t_real, self.t_cap, self.t_local_ep, tp_rank, key.use_tbo);
        self.h_token_ids_sp[self.t_local_ep..].copy_from_slice(&counts);
        for i in 0..self.t_local_ep {
            let g = if key.use_tbo {
                if i < tl_h {
                    tp_rank * tl_h + i
                } else {
                    bc_h + tp_rank * tl_h + (i - tl_h)
                }
            } else {
                tp_rank * self.t_local_ep + i
            };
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
                // Preserve valid inputs for dummy rows, even when they do not enter routed experts.
                self.h_token_ids_sp[i] = fallback_tid;
                self.h_engram_l1_sp[dst_off..dst_off + ENGRAM_OUT_DIM].fill(bf16::ZERO);
                self.h_engram_l14_sp[dst_off..dst_off + ENGRAM_OUT_DIM].fill(bf16::ZERO);
                self.h_engram_mask_sp[i] = 0.0;
            }
        }

        // 2. Full-DP attention & static C2 compressor inputs (`b_cap` reqs × `q_len` tokens)
        let carry_base = if self.q_len > 1 { bc_h as i32 } else { 0 };
        let c1_source: &[Vec<i32>] = if pb.batch.c1_block_tables.len() == b_real {
            &pb.batch.c1_block_tables
        } else {
            &pb.batch.swa_block_tables
        };
        for r in 0..self.b_cap {
            let bt_base = r * MAX_GRAPH_BT_COLS;
            let c2_bt_base = r * MAX_GRAPH_C2_BT_COLS;
            if r < b_real {
                let seq_slot = pb.batch.seq_slots[r] as i32;
                self.h_swa_seq_lens[r] = pb.batch.seq_lens[r];
                self.h_c2_seq_lens[r] = pb.c2_seq_lens[r];
                self.h_c2_residual[r] = pb.c2_residual[r];

                let swa_bt_row = &pb.batch.swa_block_tables[r];
                let swa_n = swa_bt_row.len().min(MAX_GRAPH_BT_COLS);
                self.h_swa_bt[bt_base..bt_base + swa_n].copy_from_slice(&swa_bt_row[..swa_n]);
                let c1_bt_row = &c1_source[r];
                let c1_n = c1_bt_row.len().min(MAX_GRAPH_BT_COLS);
                self.h_c1_bt[bt_base..bt_base + c1_n].copy_from_slice(&c1_bt_row[..c1_n]);
                let c2_bt_row = &pb.batch.c2_block_tables[r];
                let c2_n = c2_bt_row.len().min(MAX_GRAPH_C2_BT_COLS);
                self.h_c2_bt[c2_bt_base..c2_bt_base + c2_n].copy_from_slice(&c2_bt_row[..c2_n]);

                for j in 0..self.q_len {
                    let row = r * self.q_len + j;
                    let row_local = if key.use_tbo { row % bc_h } else { row };
                    let pos = pb.batch.positions[row];
                    self.h_positions[row] = pos;
                    self.h_swa_slots[row] = pb.swa_flat_slots[row];
                    self.h_c1_slots[row] = pb.c1_flat_slots[row];

                    if pos % 2 == 0 {
                        // Even token: discard C2 pair output to null block 0; if q_len==1 save carry directly
                        self.h_c2_carry_read_idx[row] = carry_base + null_carry;
                        self.h_c2_out_slots[row] = 0;
                        self.h_c2_rope_pos[row] = 0;
                        self.h_c2_carry_write_slots[row] = seq_slot;
                    } else {
                        // Odd token: pair with carry (j==0) or preceding even row in local microbatch `c_kv` (j>0)
                        let k = (pos as usize) / 2;
                        let c2_bid = pb.batch.c2_block_tables[r][k / KV_BLOCK_SIZE];
                        self.h_c2_carry_read_idx[row] = if j == 0 {
                            carry_base + seq_slot
                        } else {
                            (row_local - 1) as i32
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
                self.h_c1_bt[bt_base] = 0;
                self.h_c2_seq_lens[r] = if key.has_c2 { (pad_ql / 2).max(1) } else { 0 };
                self.h_c2_residual[r] = if key.has_c2 { pad_ql % 2 } else { 0 };
                self.h_c2_bt[c2_bt_base] = 0;
                for j in 0..self.q_len {
                    let row = r * self.q_len + j;
                    self.h_positions[row] = j as i32;
                    self.h_swa_slots[row] = 0;
                    self.h_c1_slots[row] = 0;
                    self.h_c2_carry_read_idx[row] = carry_base + null_carry;
                    self.h_c2_out_slots[row] = 0;
                    self.h_c2_rope_pos[row] = 0;
                    self.h_c2_carry_write_slots[row] = null_carry;
                }
            }
        }

        // Enqueue pinned async H2D transfers into fixed-address NPU buffers (2.65x faster, zero host sync stalls!)
        self.token_ids_sp.buf.copy_from_host_async(&self.h_token_ids_sp, stream)?;
        self.engram_l1_sp.buf.copy_from_host_async(&self.h_engram_l1_sp, stream)?;
        self.engram_l14_sp.buf.copy_from_host_async(&self.h_engram_l14_sp, stream)?;
        self.engram_mask_sp.buf.copy_from_host_async(&self.h_engram_mask_sp, stream)?;
        self.positions.buf.copy_from_host_async(&self.h_positions, stream)?;
        self.swa_seq_lens.buf.copy_from_host_async(&self.h_swa_seq_lens, stream)?;
        self.swa_bt.buf.copy_from_host_async(&self.h_swa_bt, stream)?;
        self.swa_slots.buf.copy_from_host_async(&self.h_swa_slots, stream)?;
        self.c1_bt.buf.copy_from_host_async(&self.h_c1_bt, stream)?;
        self.c1_slots.buf.copy_from_host_async(&self.h_c1_slots, stream)?;
        self.c2_seq_lens.buf.copy_from_host_async(&self.h_c2_seq_lens, stream)?;
        self.c2_residual.buf.copy_from_host_async(&self.h_c2_residual, stream)?;
        self.c2_bt.buf.copy_from_host_async(&self.h_c2_bt, stream)?;
        self.c2_carry_read_idx.buf.copy_from_host_async(&self.h_c2_carry_read_idx, stream)?;
        self.c2_out_slots.buf.copy_from_host_async(&self.h_c2_out_slots, stream)?;
        self.c2_rope_pos.buf.copy_from_host_async(&self.h_c2_rope_pos, stream)?;
        self.c2_carry_write_slots.buf.copy_from_host_async(&self.h_c2_carry_write_slots, stream)?;

        if key.has_c2 && !key.use_qli_c2 {
            self.h_short_c2_idx.as_mut_slice().fill(-1);
            if let Some(ref src) = pb.short_c2_indices {
                let copy_n = t_real * 512;
                self.h_short_c2_idx[..copy_n].copy_from_slice(&src[..copy_n]);
            }
            for row in t_real..self.t_cap {
                self.h_short_c2_idx[row * 512] = 0;
            }
            self.short_c2_idx.buf.copy_from_host_async(&self.h_short_c2_idx, stream)?;
        }
        if !key.use_qli_c1 {
            self.h_short_c1_idx.as_mut_slice().fill(-1);
            if let Some(ref src) = pb.short_c1_indices {
                let copy_n = t_real * 512;
                self.h_short_c1_idx[..copy_n].copy_from_slice(&src[..copy_n]);
            }
            for row in t_real..self.t_cap {
                self.h_short_c1_idx[row * 512] = 0;
            }
            self.short_c1_idx.buf.copy_from_host_async(&self.h_short_c1_idx, stream)?;
        }

        Ok(())
    }
}

struct CapturedDecode {
    graph: AclGraph,
    // Final BF16 matmul in the graph arena. Its offset can depend on the
    // entire key. Read it before any other replay reuses that memory.
    logits: Tensor,
}

/// The head has already rounded to BF16. Only copy requested rows and
/// widen them while building the host result. Greedy skips this transfer.
fn read_shard_logits(logits: &Tensor, rows: usize) -> Result<Vec<f32>> {
    let mut bits = vec![0u16; rows * logits.shape[1] as usize];
    logits.buf.copy_to_host(&mut bits)?;
    Ok(bits.into_iter().map(logits::widen).collect())
}

fn unpack_winners(pairs: &[[i32; 2]], vocab_offset: usize) -> (Vec<f32>, Vec<i32>) {
    pairs
        .iter()
        .map(|&[bits, token]| (f32::from_bits(bits as u32), token + vocab_offset as i32))
        .unzip()
}

struct DecodeGraphManager {
    bufs: HashMap<(usize, usize), DecodeGraphBufs>,
    graphs: HashMap<DecodeGraphKey, CapturedDecode>,
    workspace_gen: u64,
    disabled: bool,
    tbo_enabled: bool,
    tbo_min_b: usize,
}

// An EP8 packet can skip padded assignments without changing its wire size.
// Use the old packing kernel on every TP slice guaranteed to be full in this
// bucket. With multiple replicas a local batch can be empty even at cap 1.
fn needs_padding_count(
    key: DecodeGraphKey,
    dp_size: usize,
    ep_size: usize,
    tp_rank: usize,
    local: usize,
    half: usize,
) -> bool {
    if ep_size != 8 {
        return false;
    }
    if dp_size > 1 {
        return true;
    }
    let first_batch = DECODE_BUCKETS
        .iter()
        .copied()
        .take_while(|&b| b < key.b_cap)
        .last()
        .unwrap_or(0)
        + 1;
    let cap = key.b_cap * key.q_len;
    // The direct one-row path already shortens its expansion after gathering.
    if !key.use_tbo && local == 1 && tp_rank >= cap {
        return false;
    }
    let end = half * (cap / 2) + (tp_rank + 1) * local;
    end > first_batch * key.q_len
}

fn local_live_counts(real: usize, cap: usize, rows: usize, rank: usize, tbo: bool) -> [i32; 2] {
    let slice = if tbo { rows / 2 } else { rows };
    let active = |offset| real.saturating_sub(offset + rank * slice).min(slice) as i32;
    [active(0), if tbo { active(cap / 2) } else { 0 }]
}

fn read_graph_env_flags() -> (bool, bool, usize) {
    let disabled = std::env::var("DSV41_DISABLE_ACLGRAPH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let tbo_enabled = std::env::var("DSV41_ENABLE_TBO")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let tbo_min_b = std::env::var("DSV41_TBO_MIN_B")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16);
    (disabled, tbo_enabled, tbo_min_b)
}

#[inline]
fn decode_graph_key_from_raw(
    batch: &StepBatch,
    b_cap: usize,
    q_len: usize,
    tp_size: usize,
    tbo_enabled: bool,
    tbo_min_b: usize,
) -> DecodeGraphKey {
    let max_swa_seq_len = batch.seq_lens.iter().copied().max().unwrap_or(1) as i64;
    let max_c2_seq_len = batch.seq_lens.iter().map(|&l| l / 2).max().unwrap_or(0) as i64;
    let has_c2 = batch.is_dummy || max_c2_seq_len > 0;
    let use_qli_c2 = !batch.is_dummy && has_c2 && max_c2_seq_len > 512;
    let use_qli_c1 = !batch.is_dummy && max_swa_seq_len > 512;
    let use_tbo = tbo_enabled
        && b_cap >= tbo_min_b
        && b_cap % 2 == 0
        && ((b_cap / 2) * q_len) % tp_size == 0;
    DecodeGraphKey {
        b_cap,
        q_len,
        has_c2,
        use_qli_c2,
        use_qli_c1,
        use_tbo,
    }
}

impl DecodeGraphManager {
    fn new(workspace_gen: u64) -> Self {
        // Empirically on 8x910B1 (EP8 = 34 GB/card W4A8 MoE weights), decode/verify batches up to
        // b_cap=32,q=6 (M_per_expert=6 << 128 ridge point) are HBM weight-bandwidth-bound, so
        // 2x MoE weight reads in TBO outweigh the ~18 ms HCCL overlap (+26% slower). Keep TBO
        // cleanly opt-in via `DSV41_ENABLE_TBO=1` for compute-bound / high-HCCS-latency workloads!
        let (disabled, tbo_enabled, tbo_min_b) = read_graph_env_flags();
        Self {
            bufs: HashMap::new(),
            graphs: HashMap::new(),
            workspace_gen,
            disabled,
            tbo_enabled,
            tbo_min_b,
        }
    }

    #[inline]
    fn should_use_tbo(&self, b_cap: usize, q_len: usize, tp_size: usize) -> bool {
        self.tbo_enabled
            && b_cap >= self.tbo_min_b
            && b_cap % 2 == 0
            && ((b_cap / 2) * q_len) % tp_size == 0
    }
}

/// Select static `(b_cap, q_len)` decode/verify AclGraph bucket directly from raw `StepBatch`es
/// (deterministic across all nodes without running Engram lookups for remote DP replicas).
fn select_decode_bucket_raw(dp_batches: &[StepBatch]) -> Option<(usize, usize)> {
    let mut max_b = 0usize;
    let mut uniform_q: Option<usize> = None;
    for batch in dp_batches {
        if batch.is_dummy {
            continue;
        }
        if !batch.vision_row_indices.is_empty() {
            return None;
        }
        let b = batch.seq_lens.len();
        let t = batch.token_ids.len();
        let mut max_q_len = 0i64;
        for i in 0..b {
            let ql = (batch.cu_seqlens_q[i + 1] - batch.cu_seqlens_q[i]) as i64;
            if ql > max_q_len {
                max_q_len = ql;
            }
        }
        if max_q_len < 1 || max_q_len > 6 {
            return None;
        }
        let q = max_q_len as usize;
        if let Some(uq) = uniform_q {
            if uq != q {
                return None;
            }
        } else {
            uniform_q = Some(q);
        }
        if t != b * q {
            return None;
        }
        for r in 0..b {
            let ql = (batch.cu_seqlens_q[r + 1] - batch.cu_seqlens_q[r]) as usize;
            if ql != q {
                return None;
            }
        }
        let swa_bt_cols = batch.swa_block_tables.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
        let c1_bt_cols = batch.c1_block_tables.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
        let c2_bt_cols = batch.c2_block_tables.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
        if swa_bt_cols > MAX_GRAPH_BT_COLS
            || c1_bt_cols > MAX_GRAPH_BT_COLS
            || c2_bt_cols > MAX_GRAPH_C2_BT_COLS
        {
            return None;
        }
        if batch.logit_token_indices.len() != t {
            return None;
        }
        for (i, &idx) in batch.logit_token_indices.iter().enumerate() {
            if idx != i {
                return None;
            }
        }
        let max_c2_seq_len = batch.seq_lens.iter().map(|&l| l / 2).max().unwrap_or(0) as i64;
        let min_c2_seq_len = batch.seq_lens.iter().map(|&l| l / 2).min().unwrap_or(0) as i64;
        if max_c2_seq_len > 512 && min_c2_seq_len < 1 {
            return None;
        }
        max_b = max_b.max(b);
    }
    let q_len = uniform_q.unwrap_or(1);
    let b_cap = DECODE_BUCKETS.iter().copied().find(|&cap| cap >= max_b.max(1))?;
    if b_cap * q_len > 256 {
        return None;
    }
    Some((b_cap, q_len))
}

/// Check the physical block IDs before graph capture, replay or eager
/// execution. Block zero is reserved for padding. Long KV uses a contiguous
/// ID space with HBM first, followed by the negotiated RAM blocks.
fn validate_kv_blocks(
    batch: &StepBatch,
    max_seqs: usize,
    num_swa: usize,
    hbm_c1: usize,
    hbm_c2: usize,
    ram_c1: usize,
    ram_c2: usize,
) -> Result<bool> {
    let rows = batch.seq_lens.len();
    anyhow::ensure!(
        batch.swa_block_tables.len() == rows
            && batch.c2_block_tables.len() == rows
            && (batch.c1_block_tables.is_empty() || batch.c1_block_tables.len() == rows),
        "KV table count differs from the batch size {rows}"
    );
    let tokens = batch.token_ids.len();
    anyhow::ensure!(
        rows > 0 && batch.seq_slots.len() == rows
            && batch.positions.len() == tokens
            && batch.cu_seqlens_q.len() == rows + 1
            && batch.cu_seqlens_q[0] == 0
            && batch.cu_seqlens_q[rows] as usize == tokens,
        "inconsistent KV query dimensions for {rows} sequences and {tokens} tokens"
    );
    for (i, &len) in batch.seq_lens.iter().enumerate() {
        let start = batch.cu_seqlens_q[i] as usize;
        let end = batch.cu_seqlens_q[i + 1] as usize;
        anyhow::ensure!(
            len > 0 && start < end && end <= tokens && end - start <= len as usize
                && batch.seq_slots[i] < max_seqs,
            "invalid KV length or carry slot for sequence {i}"
        );
        // Both graph and eager code index the C2 table by absolute position.
        // A final unpaired even token lives in carry until the next step.
        let c1_cols = (len as usize).div_ceil(KV_BLOCK_SIZE);
        let c2_cols = (len as usize / 2).div_ceil(KV_BLOCK_SIZE);
        anyhow::ensure!(
            batch.swa_block_tables[i].len() >= c1_cols
                && (batch.c1_block_tables.is_empty() || batch.c1_block_tables[i].len() >= c1_cols)
                && batch.c2_block_tables[i].len() >= c2_cols,
            "short KV table for sequence {i} of length {len}"
        );
        let first = len - (end - start) as i32;
        anyhow::ensure!(
            batch.positions[start..end].iter().copied().eq(first..len),
            "non-contiguous KV positions in sequence {i}"
        );
    }
    // Unsigned maximum rejects negative IDs too. This replaces the previous
    // RAM detection scan and includes the legacy C1 fallback used in prepare.
    let highest = |tables: &[Vec<i32>]| {
        tables
            .iter()
            .filter_map(|row| row.iter().map(|&id| id as u32).max())
            .max()
            .unwrap_or(0) as usize
    };
    let swa = highest(&batch.swa_block_tables);
    let c1 = if batch.c1_block_tables.is_empty() {
        swa
    } else {
        highest(&batch.c1_block_tables)
    };
    let c2 = highest(&batch.c2_block_tables);
    anyhow::ensure!(swa < num_swa, "SWA block {swa} outside pool of {num_swa}");
    let total_c1 = hbm_c1 + ram_c1;
    let total_c2 = hbm_c2 + ram_c2;
    anyhow::ensure!(c1 < total_c1, "C1 block {c1} outside pool of {total_c1}");
    anyhow::ensure!(c2 < total_c2, "C2 block {c2} outside pool of {total_c2}");
    Ok(!batch.is_dummy && (c1 >= hbm_c1 || c2 >= hbm_c2))
}

#[cfg(test)]
mod kv_address_tests {
    use super::*;

    #[test]
    fn bounds_include_ram_and_retired_slots() {
        let mut b = StepBatch::dummy();
        b.is_dummy = false;
        let check = |b: &StepBatch| validate_kv_blocks(b, 8, 160, 256, 128, 64, 32);
        assert!(!check(&b).unwrap());
        b.swa_block_tables[0] = vec![0, 159];
        b.c1_block_tables[0] = vec![255, 1];
        b.c2_block_tables[0][0] = 127;
        assert!(!check(&b).unwrap());
        b.c1_block_tables[0][1] = 256;
        assert!(check(&b).unwrap());
        b.c1_block_tables[0][1] = 319;
        b.c2_block_tables[0][0] = 159;
        assert!(check(&b).unwrap());
        b.c2_block_tables[0][0] = 160;
        assert!(check(&b).is_err());
        b.c2_block_tables[0][0] = 128;
        b.c1_block_tables[0][1] = 320;
        assert!(check(&b).is_err());
        b.c1_block_tables[0][1] = 0;
        assert!(check(&b).unwrap());
        b.swa_block_tables[0][0] = 160;
        assert!(check(&b).is_err());
        b.swa_block_tables[0][0] = -1;
        assert!(check(&b).is_err());
    }

    #[test]
    fn carry_and_last_pair_stay_inside_their_pools() {
        let mut b = StepBatch::dummy();
        b.is_dummy = false;
        let check = |b: &StepBatch| validate_kv_blocks(b, 8, 12, 12, 12, 0, 0);
        b.swa_block_tables[0] = vec![0, 3, 1];
        b.c1_block_tables[0] = vec![5, 1, 4];
        b.c2_block_tables[0] = vec![7];
        b.positions[0] = 256;
        b.seq_lens[0] = 257;
        assert!(!check(&b).unwrap());
        b.positions[0] = 257;
        b.seq_lens[0] = 258;
        assert!(check(&b).is_err());
        b.c2_block_tables[0].push(2);
        assert!(!check(&b).unwrap());
        b.seq_slots[0] = 8;
        assert!(check(&b).is_err());
        b.seq_slots[0] = 7;
        b.positions[0] = -1;
        assert!(check(&b).is_err());
        b.positions[0] = 257;
        b.cu_seqlens_q[0] = 1;
        assert!(check(&b).is_err());
    }

    #[test]
    fn legacy_c1_table_obeys_both_limits() {
        let mut b = StepBatch::dummy();
        b.is_dummy = false;
        b.c1_block_tables.clear();
        b.swa_block_tables[0][0] = 8;
        assert!(validate_kv_blocks(&b, 8, 16, 8, 4, 0, 0).is_err());
        assert!(validate_kv_blocks(&b, 8, 16, 8, 4, 8, 4).unwrap());
        b.c2_block_tables.clear();
        assert!(validate_kv_blocks(&b, 8, 16, 8, 4, 8, 4).is_err());
    }
}

/// Reusable per-worker device + pinned staging buffers for Active Host RAM Sparse-Gather Long KV.
/// Allocated lazily ONLY when a RAM-backed batch executes (0 bytes overhead on pure-HBM steps)
/// and completely immune to per-layer `ctx.arena_reset_to(loop_mark)`!
struct RamGatherWorkspace {
    pinned_io: Option<PinnedBuf<u8>>,
    scratch_kv_cap_blocks: usize,
    scratch_kv: Option<Tensor>,
    remapped_topk_cap_rows: usize,
    remapped_topk: Option<Tensor>,
    scratch_bt_cap_elems: usize,
    scratch_bt: Option<Tensor>,
    scratch_sl_cap_b: usize,
    scratch_sl: Option<Tensor>,
    scratch_res_cap_b: usize,
    scratch_res: Option<Tensor>,
    smla_meta_ram: Option<Tensor>,
    topk_host: Vec<i32>,
}

impl RamGatherWorkspace {
    fn new() -> Self {
        Self {
            pinned_io: None,
            scratch_kv_cap_blocks: 0,
            scratch_kv: None,
            remapped_topk_cap_rows: 0,
            remapped_topk: None,
            scratch_bt_cap_elems: 0,
            scratch_bt: None,
            scratch_sl_cap_b: 0,
            scratch_sl: None,
            scratch_res_cap_b: 0,
            scratch_res: None,
            smla_meta_ram: None,
            topk_host: Vec::new(),
        }
    }

    fn ensure_pinned(&mut self, bytes: usize) -> Result<&mut PinnedBuf<u8>> {
        let need = bytes.max(64 * 1024);
        if self.pinned_io.as_ref().map(|b| b.len()).unwrap_or(0) < need {
            let alloc_sz = need.next_power_of_two().max(need);
            self.pinned_io = Some(PinnedBuf::alloc_uninit(alloc_sz)?);
        }
        Ok(self.pinned_io.as_mut().unwrap())
    }

    fn ensure_scratch_kv(&mut self, ctx: &DeviceCtx, n_blocks: usize) -> Result<Tensor> {
        if self.scratch_kv_cap_blocks < n_blocks {
            let cap = n_blocks.next_power_of_two().max(4);
            self.scratch_kv = Some(Tensor::zeros(
                ctx,
                &[cap as i64, KV_BLOCK_SIZE as i64, 1, 512],
                DType::BF16,
            )?);
            self.scratch_kv_cap_blocks = cap;
        }
        Ok(self
            .scratch_kv
            .as_ref()
            .unwrap()
            .slice_dim0(0, n_blocks as i64))
    }

    fn ensure_remapped_topk(&mut self, ctx: &DeviceCtx, t: usize, topk: usize) -> Result<Tensor> {
        if self.remapped_topk_cap_rows < t {
            let cap = t.next_power_of_two().max(16);
            self.remapped_topk = Some(Tensor::zeros(
                ctx,
                &[cap as i64, 1, topk as i64],
                DType::I32,
            )?);
            self.remapped_topk_cap_rows = cap;
        }
        Ok(self
            .remapped_topk
            .as_ref()
            .unwrap()
            .slice_dim0(0, t as i64))
    }

    fn ensure_scratch_bt(&mut self, ctx: &DeviceCtx, b: usize, cols: usize) -> Result<Tensor> {
        let need = b * cols;
        if self.scratch_bt_cap_elems < need {
            let cap = need.next_power_of_two().max(256);
            self.scratch_bt = Some(Tensor::zeros(ctx, &[cap as i64], DType::I32)?);
            self.scratch_bt_cap_elems = cap;
        }
        Ok(self
            .scratch_bt
            .as_ref()
            .unwrap()
            .borrowed_view(&[b as i64, cols as i64]))
    }

    fn ensure_scratch_sl(&mut self, ctx: &DeviceCtx, b: usize) -> Result<Tensor> {
        if self.scratch_sl_cap_b < b {
            let cap = b.next_power_of_two().max(32);
            self.scratch_sl = Some(Tensor::zeros(ctx, &[cap as i64], DType::I32)?);
            self.scratch_sl_cap_b = cap;
        }
        Ok(self.scratch_sl.as_ref().unwrap().slice_dim0(0, b as i64))
    }

    fn ensure_scratch_res(&mut self, ctx: &DeviceCtx, b: usize) -> Result<Tensor> {
        if self.scratch_res_cap_b < b {
            let cap = b.next_power_of_two().max(32);
            self.scratch_res = Some(Tensor::zeros(ctx, &[cap as i64], DType::I32)?);
            self.scratch_res_cap_b = cap;
        }
        Ok(self.scratch_res.as_ref().unwrap().slice_dim0(0, b as i64))
    }

    fn ensure_smla_meta(&mut self, ctx: &DeviceCtx) -> Result<Tensor> {
        if self.smla_meta_ram.is_none() {
            self.smla_meta_ram = Some(Tensor::zeros(ctx, &[1024], DType::I32)?);
        }
        Ok(self.smla_meta_ram.as_ref().unwrap().borrowed_view(&[1024]))
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    local_rank: usize,
    global_rank: usize,
    local_dp_idx: usize,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    vision_enc: Option<&VisionEncoder>,
    kv: &mut KvCachePool,
    ram_kv: &RamLongKvPool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    dspark_ep_comm: &HcclHandle,
    cmd: &CmdChannel,
    sync: &SharedSync,
) {
    // Pin worker thread to its local PCIe NUMA core AFTER weight loading & CANN/rayon thread init!
    pin_worker_to_numa_core(local_rank);
    let mut graph_mgr = DecodeGraphManager::new(ctx.workspace_gen);
    let mut dspark_mgr = DsparkGraphManager::new();
    let mut last_graph_buf_key: Option<(usize, usize)> = None;
    let mut kdn_pinned: Option<PinnedBuf<u8>> = None;
    let mut ram_ws = RamGatherWorkspace::new();
    let mut last_gen = 0u64;
    loop {
        enum WorkItem {
            Step {
                dp_batches: Vec<Option<Arc<PreparedDpBatch>>>,
                bucket: Option<(usize, usize)>,
                t_local_ep: usize,
                force_graph_capture: bool,
            },
            Dspark(Vec<Option<Arc<DsparkProposeBatch>>>, usize, usize, bool),
            EncodeVision(Arc<PreprocessedImage>),
            KdnGather {
                dp_idx: usize,
                blocks: AscendChunkBlocks,
                include_swa: bool,
            },
            KdnScatter {
                dp_idx: usize,
                blocks: AscendChunkBlocks,
                slab: Arc<PinnedStagingSlab>,
            },
            Shutdown,
        }
        let work = {
            let mut st = cmd.state.lock().unwrap();
            while st.0 == last_gen {
                st = cmd.cv.wait(st).unwrap();
            }
            last_gen = st.0;
            match st.1.as_ref() {
                Some(WorkerCmd::Step {
                    dp_batches,
                    bucket,
                    t_local_ep,
                    force_graph_capture,
                }) => WorkItem::Step {
                    dp_batches: dp_batches.clone(),
                    bucket: *bucket,
                    t_local_ep: *t_local_ep,
                    force_graph_capture: *force_graph_capture,
                },
                Some(WorkerCmd::DsparkPropose {
                    dp_reqs,
                    b_cap,
                    k_draft,
                    force_graph_capture,
                }) => WorkItem::Dspark(dp_reqs.clone(), *b_cap, *k_draft, *force_graph_capture),
                Some(WorkerCmd::EncodeVision { img }) => WorkItem::EncodeVision(Arc::clone(img)),
                Some(WorkerCmd::KdnGatherChunk {
                    dp_idx,
                    blocks,
                    include_swa,
                }) => WorkItem::KdnGather {
                    dp_idx: *dp_idx,
                    blocks: *blocks,
                    include_swa: *include_swa,
                },
                Some(WorkerCmd::KdnScatterChunk {
                    dp_idx,
                    blocks,
                    slab,
                }) => WorkItem::KdnScatter {
                    dp_idx: *dp_idx,
                    blocks: *blocks,
                    slab: Arc::clone(slab),
                },
                Some(WorkerCmd::Shutdown) | None => WorkItem::Shutdown,
            }
        };
        let dp_rank = mode.dp_rank_of(global_rank);
        let res = match work {
            WorkItem::Shutdown => break,
            WorkItem::EncodeVision(img) => {
                if local_rank == 0 {
                    let enc_res = match vision_enc {
                        Some(enc) => enc.encode(ctx, &img),
                        None => Err(anyhow::anyhow!("VisionEncoder not loaded on rank 0")),
                    };
                    *sync.vision_result.lock().unwrap() = Some(enc_res);
                }
                Ok(())
            }
            WorkItem::KdnGather {
                dp_idx,
                blocks,
                include_swa,
            } => {
                if dp_rank == dp_idx && mode.tp_rank_of(global_rank) == 0 {
                    let mut slab = PinnedStagingSlab::default();
                    let r = gather_ascend_hbm_chunk(
                        ctx,
                        kv,
                        ram_kv.is_enabled().then_some(ram_kv),
                        &mut kdn_pinned,
                        blocks,
                        include_swa,
                        &mut slab,
                    )
                    .map(|()| slab);
                    *sync.kdn_gather_result.lock().unwrap() = Some(r);
                }
                Ok(())
            }
            WorkItem::KdnScatter {
                dp_idx,
                blocks,
                slab,
            } => {
                if dp_rank == dp_idx {
                    let write_ram = mode.tp_rank_of(global_rank) == 0;
                    let r = scatter_ascend_hbm_chunk(
                        ctx,
                        kv,
                        ram_kv.is_enabled().then_some(ram_kv),
                        write_ram,
                        &mut kdn_pinned,
                        blocks,
                        &slab,
                    );
                    if ram_kv.is_enabled() {
                        sync.dp_tp_barriers[local_dp_idx].wait();
                    }
                    r
                } else {
                    Ok(())
                }
            }
            WorkItem::Step {
                dp_batches,
                bucket,
                t_local_ep,
                force_graph_capture,
            } => {
                let pb = dp_batches[dp_rank]
                    .as_ref()
                    .expect("missing local PreparedDpBatch for dp_rank");
                if !graph_mgr.disabled {
                    if let Some((b_cap, q_len)) = bucket {
                        if local_rank == 0 {
                            *sync.last_graph_rows.lock().unwrap() = b_cap * q_len;
                        }
                        last_graph_buf_key = Some((b_cap, q_len));
                        run_rank_decode_graphed(
                            local_rank,
                            global_rank,
                            b_cap,
                            q_len,
                            force_graph_capture,
                            cfg,
                            mode,
                            ctx,
                            weights,
                            rope,
                            kv,
                            ep_comm,
                            tp_comm,
                            pb,
                            sync,
                            &mut graph_mgr,
                        )
                    } else {
                        if local_rank == 0 {
                            *sync.last_graph_rows.lock().unwrap() = 0;
                        }
                        last_graph_buf_key = None;
                        run_rank_step_eager(
                            local_rank,
                            global_rank,
                            local_dp_idx,
                            t_local_ep,
                            cfg,
                            mode,
                            ctx,
                            weights,
                            rope,
                            kv,
                            ram_kv,
                            &mut ram_ws,
                            ep_comm,
                            tp_comm,
                            pb,
                            sync,
                        )
                    }
                } else {
                    if local_rank == 0 {
                        *sync.last_graph_rows.lock().unwrap() = 0;
                    }
                    last_graph_buf_key = None;
                    run_rank_step_eager(
                        local_rank,
                        global_rank,
                        local_dp_idx,
                        t_local_ep,
                        cfg,
                        mode,
                        ctx,
                        weights,
                        rope,
                        kv,
                        ram_kv,
                        &mut ram_ws,
                        ep_comm,
                        tp_comm,
                        pb,
                        sync,
                    )
                }
            }
            WorkItem::Dspark(dp_reqs, b_cap, k_draft, force_graph_capture) => {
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
                    local_rank,
                    global_rank,
                    b_cap,
                    k_draft,
                    force_graph_capture,
                    cfg,
                    mode,
                    ctx,
                    weights,
                    rope,
                    kv,
                    dspark_ep_comm,
                    tp_comm,
                    dp_reqs[dp_rank]
                        .as_ref()
                        .expect("missing local DsparkProposeBatch for dp_rank"),
                    last_ctx,
                    last_c2_kv,
                    last_c2_g,
                    sync,
                    &mut dspark_mgr,
                )
            }
        };

        if let Err(ref e) = res {
            tracing::error!(
                "FATAL: NPU local_rank={local_rank} (global_rank={global_rank}) failed during worker step: {e:#}. \
                 Terminating process immediately to prevent partial-DP HCCL deadlock \
                 and ensure healthchecks detect the failure."
            );
            std::process::exit(1);
        }

        let mut dg = cmd.done_state.lock().unwrap();
        if dg.0 < last_gen {
            dg.0 = last_gen;
            dg.1 = 0;
        }
        dg.2[local_rank] = Some(res);
        dg.1 += 1;
        if dg.1 == mode.local_world_size() {
            cmd.done_cv.notify_all();
        }
    }
}

// ---------------------------------------------------------------------------
// Core Reusable NPU Primitives (Shared Between Eager Prefill & AclGraph Decode)
// ---------------------------------------------------------------------------

/// Apply interleaved RoPE to `[.., start..start+64]` of `x` (`[T, H, D]` BF16) in place.
/// Use a grouped AIV update for contiguous inputs and the ACLNN operator otherwise.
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
    if ops::try_partial_rope(ctx, x, cos_t11d, sin_t11d, start)? {
        return Ok(());
    }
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
/// Uses custom standalone Ascend C (`dav-c220-vec`) `dsv41_fused_engram_gate` (replaces 31 ops with 1 AIV launch!).
fn run_engram_layer(
    ctx: &mut DeviceCtx,
    hidden: &mut Tensor,     // [t_local, 4, 5120] BF16
    lookup_bf16: &Tensor,    // [t_local, 6144] BF16
    token_mask_f32: &Tensor, // [t_local, 1, 1] F32
    weights: &RankWeights,
    layer: &LayerWeights,
    eps: f64,
) -> Result<()> {
    run_engram_layer_inner(ctx, hidden, lookup_bf16, token_mask_f32, weights, layer, eps, true)
}

#[allow(clippy::too_many_arguments)]
fn run_engram_layer_inner(
    ctx: &mut DeviceCtx,
    hidden: &mut Tensor,     // [t_local, 4, 5120] BF16
    lookup_bf16: &Tensor,    // [t_local, 6144] BF16
    token_mask_f32: &Tensor, // [t_local, 1, 1] F32
    weights: &RankWeights,
    layer: &LayerWeights,
    eps: f64,
    use_aux_overlap: bool,
) -> Result<()> {
    let eng = layer.engram.as_ref().unwrap();
    let t = hidden.shape[0];
    let hc = 4i64;
    let d = 5120i64;

    let mut kv_all = ctx.arena_alloc(&[t, (hc + 1) * d], DType::BF16)?;
    let mut hidden_f32 = ctx.arena_alloc(&[t, hc, d], DType::F32)?;
    let orig_f32_opt = if weights.quarot_uniform && !weights.quarot_is_identity {
        Some(ctx.arena_alloc(&[t, hc, d], DType::F32)?)
    } else {
        None
    };

    if use_aux_overlap {
        // Overlap `cast(hidden) + QuaRot block-32 Cube matmul` on `aux_stream` concurrently with `lookup @ wkv_nz`!
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::cast(ac, hidden, &mut hidden_f32)?;
            if let Some(ref o) = orig_f32_opt {
                let rows32 = t * hc * (d / 32);
                let h_2d = hidden_f32.borrowed_view(&[rows32, 32]);
                let mut o_2d = o.borrowed_view(&[rows32, 32]);
                ops::matmul(ac, &h_2d, &weights.quarot_t, &mut o_2d)?;
            }
            Ok(())
        })?;
        ops::matmul(ctx, lookup_bf16, &eng.wkv_nz, &mut kv_all)?;
        ctx.join_aux()?;
    } else {
        // Inline on caller's active stream (used inside TBO where `aux_stream` is already MB1!)
        ops::matmul(ctx, lookup_bf16, &eng.wkv_nz, &mut kv_all)?;
        ops::cast(ctx, hidden, &mut hidden_f32)?;
        if let Some(ref o) = orig_f32_opt {
            let rows32 = t * hc * (d / 32);
            let h_2d = hidden_f32.borrowed_view(&[rows32, 32]);
            let mut o_2d = o.borrowed_view(&[rows32, 32]);
            ops::matmul(ctx, &h_2d, &weights.quarot_t, &mut o_2d)?;
        }
    }

    let orig_f32 = orig_f32_opt.as_ref().unwrap_or(&hidden_f32);

    ops::dsv41_fused_engram_gate(
        ctx,
        hidden,
        orig_f32,
        &kv_all,
        &eng.qk_weight_f32,
        token_mask_f32,
        eps as f32,
    )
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

/// Execute C1 or C2 compression in eager prefill/RAM-decode mode.
/// When a target block resides in Active Host RAM (`slot >= num_hbm_blocks * 128`), `index_k` and
/// `index_k_scale` scatter directly to HBM while `tp_rank == 0` writes the BF16 `long_kv` rows
/// into `ram_kv` followed by `dp_tp_barrier.wait()`.
#[allow(clippy::too_many_arguments)]
fn run_compressor_eager(
    ctx: &mut DeviceCtx,
    x_bf16: &Tensor, // [T, 5120] BF16
    layer: &LayerWeights,
    rope: &RopeTables,
    yarn_cos_q: &Tensor,   // [T, 1, 1, 64] F32
    yarn_sin_q: &Tensor,   // [T, 1, 1, 64] F32
    c1_slots_dev: &Tensor, // [T, 1] I32
    c1_slots_host: &[i32],
    c2_idx: &EagerC2Indices,
    c2_pairs_host: &[(bool, i32, i32, i32, i32)],
    kv: &mut KvCachePool,
    ram_kv: &RamLongKvPool,
    ram_ws: &mut RamGatherWorkspace,
    tp_rank: usize,
    dp_tp_barrier: &Barrier,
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
        scatter_flat_kv(ctx, &mut kv.index_k[src_slot], c1_slots_dev, &idx_k_i8)?;
        scatter_flat_scale(ctx, &mut kv.index_k_scale[src_slot], c1_slots_dev, &idx_k_sc_f16)?;

        let mut lat_3d = latent.borrowed_view(&[t, 1, hd]);
        apply_partial_rope_inplace(ctx, &mut lat_3d, yarn_cos_q, yarn_sin_q, hd - 64)?;

        let hbm_slot_lim = (kv.num_c1_blocks * KV_BLOCK_SIZE) as i32;
        let any_ram = ram_kv.is_enabled() && c1_slots_host.iter().any(|&s| s >= hbm_slot_lim);
        if !any_ram {
            scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], c1_slots_dev, &latent)?;
        } else {
            let masked: Vec<i32> = c1_slots_host
                .iter()
                .map(|&s| if s >= hbm_slot_lim { 0 } else { s })
                .collect();
            let masked_dev = ctx.arena_from_slice_async(&[t, 1], DType::I32, &masked)?;
            scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], &masked_dev, &latent)?;
            if tp_rank == 0 {
                ctx.sync()?;
                let nbytes = (t as usize) * LONG_KV_ROW_BYTES;
                let pinned = ram_ws.ensure_pinned(nbytes)?;
                latent.buf.copy_to_host(&mut pinned.as_mut_slice()[..nbytes])?;
                let bytes = pinned.as_slice();
                for (row_i, &slot) in c1_slots_host.iter().enumerate() {
                    if slot >= hbm_slot_lim {
                        let bid = slot / (KV_BLOCK_SIZE as i32);
                        let row_in_blk = (slot % (KV_BLOCK_SIZE as i32)) as usize;
                        let off = row_i * LONG_KV_ROW_BYTES;
                        unsafe {
                            ram_kv.write_row_bytes(
                                src_slot,
                                bid,
                                row_in_blk,
                                &bytes[off..off + LONG_KV_ROW_BYTES],
                            );
                        }
                    }
                }
            }
            dp_tp_barrier.wait();
        }
        return Ok(());
    }

    // Ratio == 2 (layers 2, 8, 14): single merged F32 matmul `[t, 5120] @ [5120, 1024] -> [c_kv | c_gate]`
    let c2_slot = c2_source_slot(layer.role.layer_idx).unwrap();
    let t = x_bf16.shape[0];
    let mut x_f32 = ctx.arena_alloc(&[t, 5120], DType::F32)?;
    let mut c_kvg = ctx.arena_alloc(&[t, 2 * hd], DType::F32)?;
    let c_kv = ctx.arena_alloc(&[t, hd], DType::F32)?;
    let c_gate = ctx.arena_alloc(&[t, hd], DType::F32)?;
    ops::cast(ctx, x_bf16, &mut x_f32)?;
    ops::matmul(ctx, &x_f32, &comp.wkv, &mut c_kvg)?;
    ops::inplace_copy_acl(ctx, &c_kv.to_acl()?, &c_kvg.slice_last_dim_acl(0, hd)?)?;
    ops::inplace_copy_acl(ctx, &c_gate.to_acl()?, &c_kvg.slice_last_dim_acl(hd, hd)?)?;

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
        let hbm_slot_lim = (kv.num_c2_blocks * KV_BLOCK_SIZE) as i32;
        let any_ram = ram_kv.is_enabled() && c2_pairs_host.iter().any(|p| p.3 >= hbm_slot_lim);
        if !any_ram {
            scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], slots_dev, &latent)?;
        } else {
            let masked: Vec<i32> = c2_pairs_host
                .iter()
                .map(|p| if p.3 >= hbm_slot_lim { 0 } else { p.3 })
                .collect();
            let masked_dev = ctx.arena_from_slice_async(&[mp, 1], DType::I32, &masked)?;
            scatter_flat_kv(ctx, &mut kv.long_kv[src_slot], &masked_dev, &latent)?;
            if tp_rank == 0 {
                ctx.sync()?;
                let nbytes = (mp as usize) * LONG_KV_ROW_BYTES;
                let pinned = ram_ws.ensure_pinned(nbytes)?;
                latent.buf.copy_to_host(&mut pinned.as_mut_slice()[..nbytes])?;
                let bytes = pinned.as_slice();
                for (row_i, &(_, _, _, slot, _)) in c2_pairs_host.iter().enumerate() {
                    if slot >= hbm_slot_lim {
                        let bid = slot / (KV_BLOCK_SIZE as i32);
                        let row_in_blk = (slot % (KV_BLOCK_SIZE as i32)) as usize;
                        let off = row_i * LONG_KV_ROW_BYTES;
                        unsafe {
                            ram_kv.write_row_bytes(
                                src_slot,
                                bid,
                                row_in_blk,
                                &bytes[off..off + LONG_KV_ROW_BYTES],
                            );
                        }
                    }
                }
            }
            dp_tp_barrier.wait();
        }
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

/// Both C1 and C2 finish with the same two partial rotations and index quantizer.
/// The unrotated latent has already fed the index projection at this point.
#[allow(clippy::too_many_arguments)]
fn store_decode_pair(
    ctx: &mut DeviceCtx,
    latent: &Tensor,
    index: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    slots: &Tensor,
    kv: &mut KvCachePool,
    source: usize,
) -> Result<()> {
    let cache = &mut kv.long_kv[source];
    let keys = &mut kv.index_k[source];
    let scales = &mut kv.index_k_scale[source];
    if ops::try_store_compressed(ctx, latent, index, cos, sin, slots, cache, keys, scales)? {
        return Ok(());
    }

    let rows = latent.shape[0];
    let mut index_view = index.borrowed_view(&[rows, 1, 128]);
    apply_partial_rope_inplace(ctx, &mut index_view, cos, sin, 64)?;
    let mut code = ctx.arena_alloc(&[rows, 128], DType::I8)?;
    let mut scale = ctx.arena_alloc(&[rows], DType::F32)?;
    let mut half = ctx.arena_alloc(&[rows, 1], DType::F16)?;
    ops::dynamic_quant(ctx, index, &mut code, &mut scale)?;
    ops::cast(ctx, &scale.borrowed_view(&[rows, 1]), &mut half)?;
    scatter_flat_kv(ctx, keys, slots, &code)?;
    scatter_flat_scale(ctx, scales, slots, &half)?;
    let mut latent_view = latent.borrowed_view(&[rows, 1, 512]);
    apply_partial_rope_inplace(ctx, &mut latent_view, cos, sin, 448)?;
    scatter_flat_kv(ctx, cache, slots, latent)
}

/// Static zero-branch C1/C2 compressor over explicit tensor views (shared by standard & TBO `AclGraph` decode!).
#[allow(clippy::too_many_arguments)]
fn run_compressor_decode_static_views(
    ctx: &mut DeviceCtx,
    x_bf16: &Tensor, // [bc, 5120] BF16
    layer: &LayerWeights,
    rope: &RopeTables,
    yarn_cos_q: &Tensor, // [bc, 1, 1, 64] F32
    yarn_sin_q: &Tensor, // [bc, 1, 1, 64] F32
    c1_slots: &Tensor,
    c2_carry_read_idx: &Tensor,
    c2_out_slots: &Tensor,
    c2_rope_pos: &Tensor,
    c2_carry_write_slots: &Tensor,
    c2_step_kv_slot: Option<&mut Tensor>,
    c2_step_gate_slot: Option<&mut Tensor>,
    q_len: usize,
    kv: &mut KvCachePool,
    eps: f64,
) -> Result<()> {
    let comp = layer.compressor.as_ref().unwrap();
    let idx_w = layer.indexer.as_ref().unwrap();
    let src_slot = kv_source_slot(layer.role.layer_idx).unwrap();
    let bc = x_bf16.shape[0];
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
        return store_decode_pair(
            ctx, &latent, &idx_k, yarn_cos_q, yarn_sin_q, c1_slots, kv, src_slot,
        );
    }

    // Ratio == 2 static zero-branch decode:
    // 1 merged F32 matmul `[bc, 5120] @ [5120, 1024] -> c_kvg` + 1 custom Ascend C kernel
    // `dsv41_fused_c2_pool_norm` (replaces 2nd matmul + 14 carry/cat/pool/norm ops, 0 bit diffs!).
    let c2_slot = c2_source_slot(layer.role.layer_idx).unwrap();
    let mut x_f32 = ctx.arena_alloc(&[bc, 5120], DType::F32)?;
    let mut c_kvg = ctx.arena_alloc(&[bc, 2 * hd], DType::F32)?;
    ops::cast(ctx, x_bf16, &mut x_f32)?;
    ops::matmul(ctx, &x_f32, &comp.wkv, &mut c_kvg)?;

    let mut latent = ctx.arena_alloc(&[bc, hd], DType::BF16)?;
    let mut c_kv_q1 = if q_len == 1 { Some(ctx.arena_alloc(&[bc, hd], DType::F32)?) } else { None };
    let mut c_gate_q1 = if q_len == 1 { Some(ctx.arena_alloc(&[bc, hd], DType::F32)?) } else { None };
    if q_len == 1 {
        ops::dsv41_fused_c2_pool_norm(
            ctx,
            &c_kvg,
            &kv.c2_carry_kv[c2_slot],
            &kv.c2_carry_gate[c2_slot],
            c2_carry_read_idx,
            &comp.norm,
            c_kv_q1.as_mut(),
            c_gate_q1.as_mut(),
            &mut latent,
            false,
            eps as f32,
        )?;
    } else {
        ops::dsv41_fused_c2_pool_norm(
            ctx,
            &c_kvg,
            &kv.c2_carry_kv[c2_slot],
            &kv.c2_carry_gate[c2_slot],
            c2_carry_read_idx,
            &comp.norm,
            c2_step_kv_slot,
            c2_step_gate_slot,
            &mut latent,
            true,
            eps as f32,
        )?;
    }

    let mut src_cos_2d = ctx.arena_alloc(&[bc, 64], DType::F32)?;
    let mut src_sin_2d = ctx.arena_alloc(&[bc, 64], DType::F32)?;
    ops::index_select(ctx, &rope.yarn_cos, 0, c2_rope_pos, &mut src_cos_2d)?;
    ops::index_select(ctx, &rope.yarn_sin, 0, c2_rope_pos, &mut src_sin_2d)?;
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
    store_decode_pair(
        ctx, &latent, &idx_k, &src_cos_4d, &src_sin_4d, c2_out_slots, kv, src_slot,
    )?;

    // Save even tokens' carry for q_len == 1 (for q_len > 1, DSparkPropose commits exact accepted carry!)
    if let (Some(c_kv), Some(c_gate)) = (c_kv_q1.as_ref(), c_gate_q1.as_ref()) {
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_kv[c2_slot], c2_carry_write_slots, c_kv)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_gate[c2_slot], c2_carry_write_slots, c_gate)?;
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
    gbuf: &mut DecodeGraphBufs,
    kv: &mut KvCachePool,
    eps: f64,
) -> Result<()> {
    let (skv, sg) = if gbuf.q_len > 1 {
        if let Some(c2_slot) = c2_source_slot(layer.role.layer_idx) {
            (Some(&mut gbuf.c2_step_kv[c2_slot]), Some(&mut gbuf.c2_step_gate[c2_slot]))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    run_compressor_decode_static_views(
        ctx,
        x_bf16,
        layer,
        rope,
        yarn_cos_q,
        yarn_sin_q,
        &gbuf.c1_slots,
        &gbuf.c2_carry_read_idx,
        &gbuf.c2_out_slots,
        &gbuf.c2_rope_pos,
        &gbuf.c2_carry_write_slots,
        skv,
        sg,
        gbuf.q_len,
        kv,
        eps,
    )
}

/// Ordered BF16 expert scratch, in contiguous elements per expanded row.
/// GMM1 reads [0, H) and writes [H, H+4608). SwiGLU reads that result
/// and writes [0, 2304). GMM2 reads the latter and writes [4608, 4608+H).
/// Offsets below are scaled by all rows. Reserve the entire span until
/// both streams join, even in the two-batch overlap path.
pub(crate) struct ExpertScratch {
    storage: Tensor,
    rows: i64,
    h: i64,
}

impl ExpertScratch {
    pub(crate) fn new(ctx: &mut DeviceCtx, rows: i64, h: i64) -> Result<Self> {
        anyhow::ensure!(h >= 2304, "expert input smaller than the SwiGLU result");
        let storage = ctx.arena_alloc(&[rows * (h + 4608)], DType::BF16)?;
        Ok(Self { storage, rows, h })
    }

    fn view(&self, offset: i64, width: i64) -> Tensor {
        debug_assert!(offset + width <= self.h + 4608);
        self.storage
            .slice_dim0(self.rows * offset, self.rows * width)
            .borrowed_view(&[self.rows, width])
    }

    pub(crate) fn up(&self) -> (Tensor, Tensor) {
        (self.view(0, self.h), self.view(self.h, 4608))
    }

    pub(crate) fn down(&self) -> (Tensor, Tensor) {
        (self.view(0, 2304), self.view(4608, self.h))
    }
}

enum W4Route<'a> {
    Packed(&'a Tensor),
    // Only one replicated row. No inter-rank packet is necessary.
    Single {
        logits: &'a Tensor,
        bias: &'a Tensor,
        hidden: &'a Tensor,
        scale: f32,
    },
}

/// Local W4A16 expert phase shared by ordinary and two-batch overlap
/// execution. The caller owns any padded suffix required by HCCL.
#[allow(clippy::too_many_arguments)]
fn run_w4a16_experts(
    ctx: &mut DeviceCtx,
    w4a16: &crate::weights::W4A16GroupExperts,
    route: W4Route<'_>,
    routed_rows: &mut Tensor,
    k: i64,
    n_experts: i64,
    first_exp: i64,
    last_exp: i64,
) -> Result<()> {
    let t_ep = routed_rows.shape[0];
    let h = routed_rows.shape[1];
    let n_local_experts = last_exp - first_exp;
    let num_pairs = t_ep * k;
    let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, k], DType::BF16)?;
    let scratch = ExpertScratch::new(ctx, num_pairs, h)?;
    let (mut expanded_x_bf16, mut gmm1_out) = scratch.up();
    let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
    let mut expert_tokens = ctx.arena_alloc(&[n_local_experts], DType::I64)?;
    if (1..=ops::MAX_EXPERT_EXPANSION_ROWS).contains(&t_ep) && n_local_experts <= 64 && h == 5120 && k == 6 {
        let mut fallback;
        let packed = match route {
            W4Route::Packed(p) => Some(p),
            W4Route::Single { logits, bias, hidden, scale } => {
                if ops::try_dispatch_one(
                    ctx, logits, bias, hidden, &mut expanded_x_bf16, &mut expanded_row_idx,
                    &mut expert_tokens, &mut masked_w_bf16, first_exp, scale,
                )? {
                    None
                } else {
                    fallback = ctx.arena_alloc(&[1, 10304], DType::I8)?;
                    ops::pack_router_bf16_counted(ctx, logits, bias, hidden, &mut fallback, scale, None)?;
                    Some(&fallback)
                }
            }
        };
        if let Some(pack_ep) = packed {
            ops::dsv41_unpack_route_small_bf16(
                ctx,
                pack_ep,
                &mut expanded_x_bf16,
                &mut expanded_row_idx,
                &mut expert_tokens,
                &mut masked_w_bf16,
                first_exp,
                last_exp,
            )?;
        }
    } else {
        let W4Route::Packed(pack_ep) = route else {
            anyhow::bail!("single-token routing requires a small W4A16 expert bank");
        };
        let mut x_bf16_ep = ctx.arena_alloc(&[t_ep, h], DType::BF16)?;
        let mut topk_ids_ep = ctx.arena_alloc(&[t_ep, k], DType::I32)?;
        ops::dsv41_fused_unpack_mask_bf16_384(
            ctx,
            pack_ep,
            &mut x_bf16_ep,
            &mut topk_ids_ep,
            &mut masked_w_bf16,
            first_exp as i32,
            last_exp as i32,
        )?;

        let mut expanded_scale_dummy = ctx.arena_alloc(&[num_pairs], DType::F32)?;
        ops::moe_init_routing_v3(
            ctx,
            &x_bf16_ep,
            &topk_ids_ep,
            None,
            num_pairs,
            n_experts,
            1,
            -1,
            [first_exp, last_exp],
            &mut expanded_x_bf16,
            &mut expanded_row_idx,
            &mut expert_tokens,
            Some(&mut expanded_scale_dummy),
        )?;
    }

    ops::routed_w4a16(
        ctx,
        &expanded_x_bf16,
        &w4a16.w13_packed,
        &w4a16.w13_scale,
        &expert_tokens,
        &mut gmm1_out,
    )?;

    let (mut sw_out, mut gmm2_out) = scratch.down();
    ops::dsv41_routed_swiglu_bf16(ctx, &gmm1_out, &expert_tokens, &mut sw_out)?;

    ops::routed_w4a16(
        ctx,
        &sw_out,
        &w4a16.w2_packed,
        &w4a16.w2_scale,
        &expert_tokens,
        &mut gmm2_out,
    )?;

    ops::moe_token_unpermute(
        ctx,
        &gmm2_out,
        &expanded_row_idx,
        Some(&masked_w_bf16),
        routed_rows,
    )
}

/// Zero-Sync Sequence-Parallel EP8/EP16 MoE with:
/// - Custom Ascend C (`dav-c220-vec`) fused router + 64B-aligned pack (`dsv41_fused_router_pack_ep8_i8`/`bf16_384`)
/// - Single-Collective Packed `AllGather(I8)` (`5184` B/row W4A8, `10304` B/row W4A16)
/// - Custom Ascend C fused unpack + local-expert mask (`dsv41_fused_unpack_mask_i8`/`bf16_384`)
/// - `aux_stream` concurrent W8A8 `shared_experts` with bit-exact `dsv41_fused_clipped_swiglu_quant_i8(10.0)`
/// ZERO `ctx.sync()`, ZERO D2H, ZERO CPU barrier, ZERO extra TP AllGather, 100% `AclGraph`-capturable!
#[allow(clippy::too_many_arguments)]
fn run_moe_ep_zerosync<F>(
    ctx: &mut DeviceCtx,
    x_norm_sp: &Tensor, // [t_local, H] BF16 (from dsv41_fused_mhc_post_collapse_norm)
    x_i8_sp: &Tensor,   // [t_local, H] I8   (from dsv41_fused_mhc_post_collapse_norm)
    x_sc_sp: &Tensor,   // [t_local] F32     (from dsv41_fused_mhc_post_collapse_norm)
    layer: &LayerWeights,
    ep_comm: &HcclHandle,
    active_rows: Option<i64>,
    local_count: Option<&Tensor>,
    replicated: bool,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    ffn_out_sp: &mut Tensor, // [t_local, H] BF16
    mut aux_tail: F,
) -> Result<Tensor>
where
    F: FnMut(&mut DeviceCtx) -> Result<()>,
{
    let t_local = x_norm_sp.shape[0];
    let ep_size = ep_comm.world_size as i64;
    let ep_rank = ep_comm.rank as i64;
    let n_experts = n_routed_experts as i64;
    let n_local_experts = n_experts / ep_size;
    // Replicas already own the complete batch. A packed W4A8 all-gather
    // into a buffer sized for one replica would be invalid.
    anyhow::ensure!(
        !replicated || (ep_size == 8 && layer.routed_experts.is_w4a16()),
        "replicated decode requires EP8 W4A16 experts"
    );
    let t_ep = if replicated { t_local } else { t_local * ep_size };
    let h = x_norm_sp.shape[1];
    let k = num_experts_per_tok as i64;
    let num_pairs = t_ep * k;
    let first_exp = ep_rank * n_local_experts;
    let last_exp = first_exp + n_local_experts;

    // 1. Fork `aux_stream` to run W8A8 `shared_experts` (with bit-exact `dsv41_fused_clipped_swiglu_quant_i8(10.0)`)
    //    CONCURRENTLY with Router+Pack + EP8 AllGather + Unpack+Mask + Routed GMM1/2 + ReduceScatter!
    let mut sh_gu = ctx.arena_alloc(&[t_local, 4608], DType::BF16)?;
    let mut sh_i8 = ctx.arena_alloc(&[t_local, 2304], DType::I8)?;
    let mut sh_sc = ctx.arena_alloc(&[t_local], DType::F32)?;
    let mut shared_out_sp = ctx.arena_alloc(&[t_local, h], DType::BF16)?;
    ctx.fork_aux()?;
    ctx.with_aux_stream(|ac| {
        ops::quant_matmul_w8a8(
            ac,
            x_i8_sp,
            &layer.shared_experts.w13.weight_nz,
            x_sc_sp,
            &layer.shared_experts.w13.weight_scale,
            &mut sh_gu,
        )?;
        ops::dsv41_fused_clipped_swiglu_quant_i8(ac, &sh_gu, &mut sh_i8, &mut sh_sc, 10.0)?;
        ops::quant_matmul_w8a8(
            ac,
            &sh_i8,
            &layer.shared_experts.w2.weight_nz,
            &sh_sc,
            &layer.shared_experts.w2.weight_scale,
            &mut shared_out_sp,
        )?;
        // Run independent FFN `mhc_pre_sinkhorn_v2` right after `shared_experts` on `aux_stream`,
        // 100% overlapped with Routed MoE + EP8 ReduceScatter on `main_stream`!
        aux_tail(ac)
    })?;

    // 2. Gate projection + Custom Ascend C Fused Router + EP Pack -> AllGather -> Unpack+Mask -> Local Routing -> GMM1/2 -> Unpermute
    let mut logits_bf16 = ctx.arena_alloc(&[t_local, n_experts], DType::BF16)?;
    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;

    let mut routed_ep = ctx.arena_alloc(&[t_ep, h], DType::BF16)?;
    match &layer.routed_experts {
        RoutedExpertsWeights::W4A8(w4a8) => {
            let pack_bytes = 5184i64; // 64B-aligned: 5120 (x_i8) + 4 (x_sc) + 24 (topk_ids) + 24 (norm_w) + 12 pad
            let mut pack_sp = ctx.arena_alloc(&[t_local, pack_bytes], DType::I8)?;
            ops::dsv41_fused_router_pack_ep8_i8(
                ctx,
                &logits_bf16,
                &layer.gate_bias,
                x_i8_sp,
                x_sc_sp,
                &mut pack_sp,
                routed_scaling_factor,
            )?;

            let pack_ep = ctx.arena_alloc(&[t_ep, pack_bytes], DType::I8)?;
            ep_comm.all_gather(
                pack_sp.buf.ptr,
                pack_ep.buf.ptr,
                (t_local * pack_bytes) as u64,
                DType::I8,
                ctx.stream,
            )?;

            let mut x_i8_ep = ctx.arena_alloc(&[t_ep, h], DType::I8)?;
            let mut x_sc_ep = ctx.arena_alloc(&[t_ep], DType::F32)?;
            let mut topk_ids_ep = ctx.arena_alloc(&[t_ep, k], DType::I32)?;
            let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, k], DType::BF16)?;
            ops::dsv41_fused_unpack_mask_i8(
                ctx,
                &pack_ep,
                &mut x_i8_ep,
                &mut x_sc_ep,
                &mut topk_ids_ep,
                &mut masked_w_bf16,
                first_exp as i32,
                last_exp as i32,
            )?;

            let mut expanded_x_i8 = ctx.arena_alloc(&[num_pairs, h], DType::I8)?;
            let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
            let mut expert_tokens = ctx.arena_alloc(&[n_local_experts], DType::I64)?;
            let mut expanded_scale = ctx.arena_alloc(&[num_pairs], DType::F32)?;
            ops::moe_init_routing_v3(
                ctx,
                &x_i8_ep,
                &topk_ids_ep,
                Some(&x_sc_ep),
                num_pairs,
                n_experts,
                1,
                -1,
                [first_exp, last_exp],
                &mut expanded_x_i8,
                &mut expanded_row_idx,
                &mut expert_tokens,
                Some(&mut expanded_scale),
            )?;

            let mut mid_i8 = ctx.arena_alloc(&[num_pairs, 2304], DType::I8)?;
            let mut mid_sc = ctx.arena_alloc(&[num_pairs], DType::F32)?;
            ops::grouped_matmul_swiglu_quant_w4a8_nz(
                ctx,
                &expanded_x_i8,
                &w4a8.w13_nz,
                &w4a8.w13_scale_i64,
                &w4a8.w13_scale_bias,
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
                &w4a8.w2_nz,
                &w4a8.w2_scale_i64,
                &w4a8.w2_scale_bias,
                &mid_sc,
                &expert_tokens,
                1,
                &mut gmm2_out,
            )?;

            ops::moe_token_unpermute(
                ctx,
                &gmm2_out,
                &expanded_row_idx,
                Some(&masked_w_bf16),
                &mut routed_ep,
            )?;
        }
        RoutedExpertsWeights::W4A16Group32(w4a16) => {
            // With one sequence-parallel row per rank, skip trailing TP
            // padding when the EP all-gather is the same contiguous group.
            // HCCL still sends and receives the original number of rows.
            let gathered = t_ep;
            let t_ep = match active_rows {
                Some(n) if t_local == 1 && n > 0 && n < gathered => n,
                _ => gathered,
            };
            let packets;
            let route = if replicated && t_local == 1 && local_count.is_none()
                && n_local_experts == 48 && h == 5120 && k == 6
            {
                W4Route::Single {
                    logits: &logits_bf16,
                    bias: &layer.gate_bias,
                    hidden: x_norm_sp,
                    scale: routed_scaling_factor,
                }
            } else {
                let pack_bytes = 10304i64; // 64B-aligned: 10240 (x_bf16) + 24 (topk_ids) + 24 (norm_w) + 16 pad
                let mut pack_sp = ctx.arena_alloc(&[t_local, pack_bytes], DType::I8)?;
                ops::pack_router_bf16_counted(
                    ctx,
                    &logits_bf16,
                    &layer.gate_bias,
                    x_norm_sp,
                    &mut pack_sp,
                    routed_scaling_factor,
                    local_count.filter(|_| {
                        gathered <= ops::MAX_EXPERT_EXPANSION_ROWS && n_local_experts <= 64 && h == 5120 && k == 6
                    }),
                )?;

                // The gate and its inputs are identical on all eight ranks.
                // Each worker can dispatch locally to its own expert shard.
                let full = if replicated {
                    pack_sp
                } else {
                    let pack_ep = ctx.arena_alloc(&[gathered, pack_bytes], DType::I8)?;
                    ep_comm.all_gather(
                        pack_sp.buf.ptr,
                        pack_ep.buf.ptr,
                        (t_local * pack_bytes) as u64,
                        DType::I8,
                        ctx.stream,
                    )?;
                    pack_ep
                };
                packets = full.slice_dim0(0, t_ep);
                W4Route::Packed(&packets)
            };
            if t_ep < gathered {
                ops::zero_tensor(ctx, &mut routed_ep.slice_dim0(t_ep, gathered - t_ep))?;
            }
            run_w4a16_experts(
                ctx,
                w4a16,
                route,
                &mut routed_ep.slice_dim0(0, t_ep),
                k,
                n_experts,
                first_exp,
                last_exp,
            )?;
        }
    }

    if replicated {
        ep_comm.all_reduce_sum(routed_ep.buf.ptr, ffn_out_sp.buf.ptr, (t_local * h) as u64, DType::BF16, ctx.stream)?;
    } else {
        ep_comm.reduce_scatter_sum(
            routed_ep.buf.ptr,
            ffn_out_sp.buf.ptr,
            (t_local * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
    }
    ctx.join_aux()?;
    // The caller consumes the shared contribution before the next
    // arena reset. A short decode can combine it with the FFN post.
    Ok(shared_out_sp)
}

/// Persistent buffers below `loop_mark` for `AlltoAllV` fallback (only used when `t_ep > ZEROSYNC_MOE_MAX_T_EP`).
struct AlltoAllFallbackBufs {
    permuted_send: Tensor,
    sorted_idx_send: Tensor,
    topk_w_bf16: Tensor,
    shared_out: Tensor,
}

/// Sequence-parallel `AlltoAllV` EP MoE fallback for huge prefill chunks (`t_ep > ZEROSYNC_MOE_MAX_T_EP`).
/// Exchanges `[n_routed_experts]` I32 routing histograms directly via `ep_comm.all_gather` so it works identically
/// across arbitrary single-node and multi-node EP sizes!
#[allow(clippy::too_many_arguments)]
fn run_moe_ep_alltoallv<F>(
    ctx: &mut DeviceCtx,
    fb: &mut AlltoAllFallbackBufs,
    x_norm_sp: &Tensor, // [t_local, H] BF16 (from dsv41_fused_rms_norm_bf16_i8)
    x_i8_sp: &Tensor,   // [t_local, H] I8   (from dsv41_fused_rms_norm_bf16_i8)
    x_sc_sp: &Tensor,   // [t_local] F32     (from dsv41_fused_rms_norm_bf16_i8)
    layer: &LayerWeights,
    ep_comm: &HcclHandle,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    ffn_out_sp: &mut Tensor, // [t_local, H] BF16
    mut aux_tail: F,
) -> Result<()>
where
    F: FnMut(&mut DeviceCtx) -> Result<()>,
{
    let t_local = x_norm_sp.shape[0] as usize;
    let ep_size = ep_comm.world_size;
    let ep_rank = ep_comm.rank;
    let n_experts = n_routed_experts;
    let n_local_experts = n_experts / ep_size;
    let h = x_norm_sp.shape[1] as usize;
    let k = num_experts_per_tok;

    // Keep the gathered I32 histogram across the arena rewind. The
    // receive kernel reads it on the same stream after the exchange.
    let all_counts_dev = ctx.arena_alloc(&[(ep_size * n_experts) as i64], DType::I32)?;
    let hist_mark = ctx.arena_mark();
    let mut sh_gu = ctx.arena_alloc(&[t_local as i64, 4608], DType::BF16)?;
    let mut sh_i8 = ctx.arena_alloc(&[t_local as i64, 2304], DType::I8)?;
    let mut sh_sc = ctx.arena_alloc(&[t_local as i64], DType::F32)?;
    ctx.fork_aux()?;
    ctx.with_aux_stream(|ac| {
        ops::quant_matmul_w8a8(
            ac,
            x_i8_sp,
            &layer.shared_experts.w13.weight_nz,
            x_sc_sp,
            &layer.shared_experts.w13.weight_scale,
            &mut sh_gu,
        )?;
        ops::dsv41_fused_clipped_swiglu_quant_i8(ac, &sh_gu, &mut sh_i8, &mut sh_sc, 10.0)?;
        ops::quant_matmul_w8a8(
            ac,
            &sh_i8,
            &layer.shared_experts.w2.weight_nz,
            &sh_sc,
            &layer.shared_experts.w2.weight_scale,
            &mut fb.shared_out,
        )?;
        aux_tail(ac)
    })?;

    let mut logits_bf16 = ctx.arena_alloc(&[t_local as i64, n_experts as i64], DType::BF16)?;
    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;

    let mut topk_ids_i32 = ctx.arena_alloc(&[t_local as i64, k as i64], DType::I32)?;
    let mut norm_w = ctx.arena_alloc(&[t_local as i64, k as i64], DType::F32)?;
    ops::dsv41_fused_router(
        ctx,
        &logits_bf16,
        &layer.gate_bias,
        &mut topk_ids_i32,
        &mut norm_w,
        routed_scaling_factor,
    )?;
    ops::cast(ctx, &norm_w, &mut fb.topk_w_bf16)?;

    let num_pairs = t_local * k;
    // Expand all experts, including nonlocal ones. The same operation
    // produces the source row map used by MoeTokenUnpermute and a device
    // histogram. The counts can enter HCCL without a first host round trip.
    let mut my_counts_dev = ctx.arena_alloc(&[n_experts as i64], DType::I64)?;
    let mut expanded_scale_dummy = ctx.arena_alloc(&[num_pairs as i64], DType::F32)?;
    ops::moe_init_routing_v3(
        ctx,
        x_norm_sp,
        &topk_ids_i32,
        None,
        num_pairs as i64,
        n_experts as i64,
        1,
        -1,
        [0, n_experts as i64],
        &mut fb.permuted_send,
        &mut fb.sorted_idx_send,
        &mut my_counts_dev,
        Some(&mut expanded_scale_dummy),
    )?;
    // MoeInitRoutingV3 counts in I64. Keep the v2 cross-node exchange
    // format (I32), even when all EP ranks happen to be on one server.
    // The expanded row map already requires num_pairs to fit in I32.
    let mut wire_counts = ctx.arena_alloc(&[n_experts as i64], DType::I32)?;
    ops::cast(ctx, &my_counts_dev, &mut wire_counts)?;
    ep_comm.all_gather(
        wire_counts.buf.ptr,
        all_counts_dev.buf.ptr,
        n_experts as u64,
        DType::I32,
        ctx.stream,
    )?;
    ctx.join_aux()?;
    let mut all_counts = vec![0i32; ep_size * n_experts];
    ctx.sync()?;
    all_counts_dev.buf.copy_to_host(&mut all_counts)?;
    ctx.arena_reset_to(hist_mark);

    // HCCL AllToAllV takes counts and offsets on the host.
    let mut send_counts_el = vec![0u64; ep_size];
    let mut recv_counts_el = vec![0u64; ep_size];
    let mut sdispls = vec![0u64; ep_size];
    let mut rdispls = vec![0u64; ep_size];
    let mut s_acc = 0u64;
    let mut r_acc = 0u64;

    let my_off = ep_rank * n_experts;
    for peer in 0..ep_size {
        let mut st = 0u64;
        for e in (peer * n_local_experts)..((peer + 1) * n_local_experts) {
            st += all_counts[my_off + e] as u64;
        }
        send_counts_el[peer] = st * (h as u64);
        sdispls[peer] = s_acc;
        s_acc += send_counts_el[peer];

        let peer_off = peer * n_experts;
        let mut rt = 0u64;
        for le in 0..n_local_experts {
            let c = all_counts[peer_off + ep_rank * n_local_experts + le] as u64;
            rt += c;
        }
        recv_counts_el[peer] = rt * (h as u64);
        rdispls[peer] = r_acc;
        r_acc += recv_counts_el[peer];
    }

    let m_recv = r_acc as usize / h;
    let alloc_recv = m_recv.max(1);
    let mut recv_buf = ctx.arena_alloc(&[alloc_recv as i64, h as i64], DType::BF16)?;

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

    // AllToAllV, local permute, GMM and the return leg use ctx.stream.
    // Permute consumes recv_buf before unpermute fills it in the reverse
    // direction. Likewise the outbound send buffer is free for the reply.
    if m_recv > 0 {
        let mut recv_eids_dev = ctx.arena_alloc(&[m_recv as i64, 1], DType::I32)?;
        let mut group_list_dev = ctx.arena_alloc(&[n_local_experts as i64], DType::I64)?;
        ops::recv_metadata(
            ctx,
            &all_counts_dev,
            ep_rank,
            ep_size,
            &mut recv_eids_dev,
            &mut group_list_dev,
        )?;

        let scratch = ExpertScratch::new(ctx, m_recv as i64, h as i64)?;
        let (mut sorted_recv, mut gmm1_out) = scratch.up();
        let (mut sw_out, mut gmm2_out) = scratch.down();
        let mut recv_sorted_idx = ctx.arena_alloc(&[m_recv as i64], DType::I32)?;
        ops::moe_token_permute(
            ctx,
            &recv_buf,
            &recv_eids_dev,
            m_recv as i64,
            &mut sorted_recv,
            &mut recv_sorted_idx,
        )?;

        match &layer.routed_experts {
            RoutedExpertsWeights::W4A8(w4a8) => {
                let mut sorted_i8 = ctx.arena_alloc(&[m_recv as i64, h as i64], DType::I8)?;
                let mut sorted_sc = ctx.arena_alloc(&[m_recv as i64], DType::F32)?;
                ops::dynamic_quant(ctx, &sorted_recv, &mut sorted_i8, &mut sorted_sc)?;

                let mut mid_i8 = ctx.arena_alloc(&[m_recv as i64, 2304], DType::I8)?;
                let mut mid_sc = ctx.arena_alloc(&[m_recv as i64], DType::F32)?;
                ops::grouped_matmul_swiglu_quant_w4a8_nz(
                    ctx,
                    &sorted_i8,
                    &w4a8.w13_nz,
                    &w4a8.w13_scale_i64,
                    &w4a8.w13_scale_bias,
                    &sorted_sc,
                    &group_list_dev,
                    1,
                    &mut mid_i8,
                    &mut mid_sc,
                )?;

                ops::grouped_matmul_w4a8_nz(
                    ctx,
                    &mid_i8,
                    &w4a8.w2_nz,
                    &w4a8.w2_scale_i64,
                    &w4a8.w2_scale_bias,
                    &mid_sc,
                    &group_list_dev,
                    1,
                    &mut gmm2_out,
                )?;
            }
            RoutedExpertsWeights::W4A16Group32(w4a16) => {
                ops::routed_w4a16(
                    ctx,
                    &sorted_recv,
                    &w4a16.w13_packed,
                    &w4a16.w13_scale,
                    &group_list_dev,
                    &mut gmm1_out,
                )?;

                ops::clipped_swiglu(ctx, &gmm1_out, 10.0, &mut sw_out)?;

                ops::routed_w4a16(
                    ctx,
                    &sw_out,
                    &w4a16.w2_packed,
                    &w4a16.w2_scale,
                    &group_list_dev,
                    &mut gmm2_out,
                )?;
            }
        }
        ops::moe_token_unpermute(ctx, &gmm2_out, &recv_sorted_idx, None, &mut recv_buf)?;
    }

    ep_comm.all_to_all_v(
        recv_buf.buf.ptr,
        &recv_counts_el,
        &rdispls,
        fb.permuted_send.buf.ptr,
        &send_counts_el,
        &sdispls,
        DType::BF16,
        ctx.stream,
    )?;

    ops::moe_token_unpermute(
        ctx,
        &fb.permuted_send,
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

/// Return the unpadded view consumed by attention, the draft context or
/// the language model head. All storage belongs to the graph arena.
fn decode_rows(
    ctx: &DeviceCtx,
    tp: &HcclHandle,
    local: &Tensor,
    gathered: &Tensor,
    rows: i64,
    replicated: bool,
) -> Result<Tensor> {
    let width = local.shape[1];
    if replicated {
        debug_assert_eq!(local.shape[0], rows);
        return Ok(local.borrowed_view(&[rows, width]));
    }
    tp.all_gather(
        local.buf.ptr,
        gathered.buf.ptr,
        (local.shape[0] * width) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    Ok(gathered.borrowed_view(&[rows, width]))
}

/// Recordable 40-layer + final-norm + LM-head + top-1 decode body.
/// Uses ONLY `gbuf.*`, `weights.*`, `rope.*`, `kv.*`, and `ctx.graph_arena` — ZERO host calls!
#[allow(clippy::too_many_arguments)]
fn run_decode_graph_body(
    replicated: bool,
    key: DecodeGraphKey,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    gbuf: &mut DecodeGraphBufs,
) -> Result<Tensor> {
    ctx.set_use_graph_arena(true);
    let tc = &cfg.text_config;
    let bc = gbuf.t_cap as i64; // total token count = b_cap * q_len
    let ql = key.q_len as i64;
    let tl = gbuf.t_local_ep as i64;
    let tp_size = mode.tp_size();
    debug_assert!(!replicated || (bc <= 8 && tl == bc && mode == ParallelPlan::perf()));
    let t_dp_pad = if replicated { bc } else { tl * tp_size as i64 };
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
    let mut swa_neg_sin = ctx.arena_alloc(&[bc, 1, 1, 64], DType::F32)?;
    ops::neg(ctx, &swa_sin, &mut swa_neg_sin)?;
    let yarn_cos = gather_rope(ctx, &rope.yarn_cos)?;
    let yarn_sin = gather_rope(ctx, &rope.yarn_sin)?;
    let mut yarn_neg_sin = ctx.arena_alloc(&[bc, 1, 1, 64], DType::F32)?;
    ops::neg(ctx, &yarn_sin, &mut yarn_neg_sin)?;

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
    let input_rank = if replicated { 0 } else { tp_comm.rank };
    let mask = needs_padding_count(key, mode.dp_size(), ep_comm.world_size, input_rank, tl as usize, 0);
    let active = gbuf.token_ids_sp.slice_dim0(tl, 1);
    ops::embedding(ctx, &weights.embed, &gbuf.token_ids_sp.slice_dim0(0, tl), &mut emb_sp)?;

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
    let mut x_i8_sp = ctx.arena_alloc(&[tl, h], DType::I8)?;
    let mut x_sc_sp = ctx.arena_alloc(&[tl], DType::F32)?;
    let mut h_post_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;
    let mut h_res_sp = ctx.arena_alloc(&[tl, hc * hc], DType::F32)?;
    let mut hc_bn_sp = ctx.arena_alloc(&[tl, (2 + hc) * hc], DType::F32)?;
    let mut inv_rms_sp = ctx.arena_alloc(&[tl, 1], DType::F32)?;
    let mut sum_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc], DType::F32)?;
    let mut norm_out_sp = ctx.arena_alloc(&[2 * sinkhorn_iters, tl, hc, hc], DType::F32)?;

    let x_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    let mut o_b_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    if !replicated {
        ops::zero_tensor(ctx, &mut o_b_pad)?;
    }
    let mut o_b_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut ffn_out_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;

    let mut q_a = ctx.arena_alloc(&[bc, tc.q_lora_rank as i64], DType::BF16)?;
    let mut qr_i8 = ctx.arena_alloc(&[bc, tc.q_lora_rank as i64], DType::I8)?;
    let mut qr_sc = ctx.arena_alloc(&[bc], DType::F32)?;
    let mut q_flat = ctx.arena_alloc(&[bc, n_local_heads * head_dim], DType::BF16)?;
    let mut kv_raw = ctx.arena_alloc(&[bc, head_dim], DType::BF16)?;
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
    let mut x_norm_ready = false;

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
            x_norm_ready = false;
        }

        // 2b. Attention input collapse + RMSNorm (already produced by prev FFN fused mhc_post_collapse_norm
        //     on all 37 non-Engram layers; only needed on Layers 0, 1, 14!) -> TP AllGather -> `[bc, 5120]`!
        //     `mhc_pre_sinkhorn_v2(hc_attn)` runs 100% overlapped on `aux_stream` during SMLA + TP_RS below!
        if !x_norm_ready {
            ops::dsv41_fused_mhc_collapse_norm(
                ctx,
                &hidden_sp,
                &pre_mix_sp,
                &layer.attn_norm,
                &mut x_norm_sp,
                eps as f32,
            )?;
        }

        let x_norm = decode_rows(ctx, tp_comm, &x_norm_sp, &x_norm_pad, bc, replicated)?;

        // 2c. Q & SWA KV projections (overlapped across `main_stream` + `aux_stream`, single-launch KV norm+RoPE+scatter!)
        let (cos_cur, sin_cur, nsin_cur) = if role.compress_ratio > 0 {
            (&yarn_cos, &yarn_sin, &yarn_neg_sin)
        } else {
            (&swa_cos, &swa_sin, &swa_neg_sin)
        };

        // Fork `aux_stream` for SWA KV (`wkv -> dsv41_fused_kv_norm_rope_scatter`) AND C1/C2 Compressor
        // (on KV-source layers 2, 8, 14, 20) CONCURRENTLY with Q projections (`wq_a -> wq_b -> RoPE`)!
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::matmul(ac, &x_norm, &layer.wkv_nz, &mut kv_raw)?;
            ops::dsv41_fused_kv_norm_rope_scatter(
                ac,
                &kv_raw,
                &layer.kv_norm,
                cos_cur,
                sin_cur,
                &gbuf.swa_slots,
                &mut kv.swa_kv[layer_idx],
                eps as f32,
            )?;
            if role.is_kv_source {
                run_compressor_decode_static(
                    ac,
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
            Ok(())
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

        // Fork `aux_stream` for Attention `mhc_pre_sinkhorn_v2` (computes h_post, h_res, next_pre)
        // 100% OVERLAPPED with QLI + SMLA + InvRoPE + wo_a + wo_b + TP_RS on `main_stream`!
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::mhc_pre_sinkhorn_v2(
                ac,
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
        })?;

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
                        let iq_3d = iq_flat.borrowed_view(&[bc, 32, 128]);
                        let mut iw_bf16 = ctx.arena_alloc(&[bc, 32], DType::BF16)?;
                        ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                        if key.q_len == 1 {
                            let mut iq_i8 = ctx.arena_alloc(&[bc, 32, 128], DType::I8)?;
                            let mut iq_sc_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                            let mut iw_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                            ops::dsv41_fused_qli_prep(
                                ctx,
                                &iq_3d,
                                &yarn_cos,
                                &yarn_sin,
                                &iw_bf16,
                                &mut iq_i8,
                                &mut iq_sc_f16,
                                &mut iw_f16,
                                false,
                                idx_w_scale as f32,
                            )?;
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
                            // Multi-token verify (`q_len > 1`): exact causal C2 QLI with `cmp_ratio=2` + fused 64-head zero-pad!
                            let mut iq_64 = ctx.arena_alloc(&[bc, 64, 128], DType::I8)?;
                            let mut iq_sc_64 = ctx.arena_alloc(&[bc, 64], DType::F16)?;
                            let mut iw_64 = ctx.arena_alloc(&[bc, 64], DType::F16)?;
                            ops::dsv41_fused_qli_prep(
                                ctx,
                                &iq_3d,
                                &yarn_cos,
                                &yarn_sin,
                                &iw_bf16,
                                &mut iq_64,
                                &mut iq_sc_64,
                                &mut iw_64,
                                true,
                                idx_w_scale as f32,
                            )?;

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
                    let iq_3d = iq_flat.borrowed_view(&[bc, 32, 128]);
                    let mut iw_bf16 = ctx.arena_alloc(&[bc, 32], DType::BF16)?;
                    ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                    let mut iq_i8 = ctx.arena_alloc(&[bc, 32, 128], DType::I8)?;
                    let mut iq_sc_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                    let mut iw_f16 = ctx.arena_alloc(&[bc, 32], DType::F16)?;
                    ops::dsv41_fused_qli_prep(
                        ctx,
                        &iq_3d,
                        &yarn_cos,
                        &yarn_sin,
                        &iw_bf16,
                        &mut iq_i8,
                        &mut iq_sc_f16,
                        &mut iw_f16,
                        false,
                        idx_w_scale as f32,
                    )?;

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
                            &gbuf.c1_bt,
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
                        // CANN 9.3.0 `aclnnQuantSparseLightningIndexerMetadata` rejects non-null
                        // `candidateBlockLengthOptional`, and passing `Some(&shared_cand_len)` to
                        // `aclnnQuantSparseLightningIndexer` at `seq_len >= 131,072` & `q_len > 1`
                        // silently zeroes query rows in `sparse_indices_out` (breaking 768K-1M
                        // verify/prefill!). Passing `None` uses the `-1` sentinels written by
                        // `QLI V3` into `shared_cand_blocks` and gives 100% exact recall 600..1M!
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
                            &gbuf.c1_bt,
                            &gbuf.qsli_meta_c1,
                            &shared_cand_blocks,
                            None,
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
                (&gbuf.c1_bt, &gbuf.swa_seq_lens, None, &gbuf.smla_meta_c1)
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
        // TP8 uses single 2D Fractal-NZ matmul; TP4 uses selective 2×2D Fractal-NZ when `bc <= 12`
        // (1.64-1.82x faster than TBMM on 910B1) and TBMM when `bc > 12`!
        if let Some(ref wo_a_2d) = layer.wo_a_2d_nz {
            let o_in_2d = attn_out.borrowed_view(&[bc, 4096]);
            let mut o_a_2d = o_a_3d.borrowed_view(&[bc, tc.o_lora_rank as i64]);
            ops::matmul(ctx, &o_in_2d, wo_a_2d, &mut o_a_2d)?;
        } else if bc <= 12 {
            if let Some([ref w0, ref w1]) = layer.wo_a_tp4_nz {
                let o_in_2d = attn_out.borrowed_view(&[bc, 8192]);
                let a0 = ctx.arena_alloc(&[bc, 4096], DType::BF16)?;
                let a1 = ctx.arena_alloc(&[bc, 4096], DType::BF16)?;
                let mut o0 = ctx.arena_alloc(&[bc, tc.o_lora_rank as i64], DType::BF16)?;
                let mut o1 = ctx.arena_alloc(&[bc, tc.o_lora_rank as i64], DType::BF16)?;
                ops::inplace_copy_acl(ctx, &a0.to_acl()?, &o_in_2d.slice_last_dim_acl(0, 4096)?)?;
                ops::inplace_copy_acl(ctx, &a1.to_acl()?, &o_in_2d.slice_last_dim_acl(4096, 4096)?)?;
                ops::matmul(ctx, &a0, w0, &mut o0)?;
                ops::matmul(ctx, &a1, w1, &mut o1)?;
                let mut o_a_2d = o_a_3d.borrowed_view(&[bc, 2 * (tc.o_lora_rank as i64)]);
                ops::cat(ctx, vec![o0.to_acl()?, o1.to_acl()?], 1, &mut o_a_2d)?;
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
        if replicated {
            tp_comm.all_reduce_sum(o_b_pad.buf.ptr, o_b_sp.buf.ptr, (tl * h) as u64, DType::BF16, ctx.stream)?;
        } else {
            tp_comm.reduce_scatter_sum(
                o_b_pad.buf.ptr,
                o_b_sp.buf.ptr,
                (tl * h) as u64,
                DType::BF16,
                ctx.stream,
            )?;
        }

        // 2i+2j. Join attention and update the mHC streams, FFN norm and INT8 inputs.
        ctx.join_aux()?;
        ops::decode_post(
            ctx,
            &hidden_sp,
            &h_res_sp,
            &mut o_b_sp,
            None,
            &h_post_sp,
            &next_pre_sp,
            &layer.ffn_norm,
            &mut hidden_next_sp,
            &mut x_norm_sp,
            Some((&mut x_i8_sp, &mut x_sc_sp)),
            eps as f32,
        )?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        // Attention has joined. MoE inputs and the residuals precede loop_mark.
        ctx.arena_reset_to(loop_mark);
        // 2k. Zero-Sync EP MoE (with FFN `mhc_pre_sinkhorn_v2` overlapped on `aux_stream` right after `shared_experts`!)
        let shared = run_moe_ep_zerosync(
            ctx,
            &x_norm_sp,
            &x_i8_sp,
            &x_sc_sp,
            layer,
            ep_comm,
            (mode.dp_size() == 1 && mode.ep_size() == tp_size).then_some(bc),
            mask.then_some(&active),
            replicated,
            tc.n_routed_experts,
            tc.num_experts_per_tok,
            tc.routed_scaling_factor as f32,
            &mut ffn_out_sp,
            |ac| {
                ops::mhc_pre_sinkhorn_v2(
                    ac,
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
            },
        )?;

        // 2l. Fused FFN `mhc_post + next-layer attn collapse + next attn_norm` (or final `weights.norm` on L39!)
        if layer_idx + 1 < weights.layers.len() {
            if weights.layers[layer_idx + 1].role.engram_slot.is_some() {
                ops::inplace_add(ctx, &mut ffn_out_sp, &shared, 1.0)?;
                let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
                ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &ffn_out_sp, &h_post_sp, &mut hidden_next_sp)?;
                x_norm_ready = false;
            } else {
                ops::decode_post(
                    ctx,
                    &hidden_sp,
                    &h_res_sp,
                    &mut ffn_out_sp,
                    Some(&shared),
                    &h_post_sp,
                    &next_pre_sp,
                    &weights.layers[layer_idx + 1].attn_norm,
                    &mut hidden_next_sp,
                    &mut x_norm_sp,
                    None,
                    eps as f32,
                )?;
                x_norm_ready = true;
            }
        } else {
            ops::decode_post(
                ctx,
                &hidden_sp,
                &h_res_sp,
                &mut ffn_out_sp,
                Some(&shared),
                &h_post_sp,
                &next_pre_sp,
                &weights.norm,
                &mut hidden_next_sp,
                &mut x_norm_sp,
                None,
                eps as f32,
            )?;
            x_norm_ready = true;
        }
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
        let main_x_bc = decode_rows(ctx, tp_comm, &main_x_sp, &main_x_pad, bc, replicated)?;
        ops::inplace_copy_acl(ctx, &ctx_out.to_acl()?, &main_x_bc.to_acl()?)?;
        ctx.arena_reset_to(loop_mark);
    }

    // 4. Final Delayed mHC Collapse + Final RMSNorm already produced in `x_norm_sp` by Layer 39's fused mHC post!
    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    let y_norm = decode_rows(ctx, tp_comm, &x_norm_sp, &y_norm_pad, bc, replicated)?;

    // Leave the BF16 head product live in graph scratch until readout.
    let v_len = weights.vocab_shard_len as i64;
    let mut logits_bf16 = ctx.arena_alloc(&[bc, v_len], DType::BF16)?;
    ops::matmul(ctx, &y_norm, &weights.head_nz, &mut logits_bf16)?;
    ops::top1_bf16(ctx, &logits_bf16, &mut gbuf.winners)?;

    ctx.set_use_graph_arena(false);
    Ok(logits_bf16)
}

// ---------------------------------------------------------------------------
// Tier 1 #1: TBO Ping-Pong (Two-Batch Overlap) 40-Layer AclGraph Decode/Verify
// ---------------------------------------------------------------------------
// Splits `b_cap` requests into two symmetric microbatches MB0 `[0..b_cap/2)` on
// `ctx.stream` and MB1 `[b_cap/2..b_cap)` on `ctx.aux_stream` (with its own
// dedicated 128 MiB `aux_workspace`), ping-ponging TP_AG / TP_RS / EP_AG / EP_RS
// collectives against Attention & W4A8 MoE Cube compute across all 40 layers!
// Strict event ordering (`ev_tbo[0..6]`) guarantees zero communicator conflicts,
// 100% deterministic HCCL ordering, and bit-exact equivalence to non-TBO!

struct TboMbViews {
    token_ids_sp: Tensor,
    engram_l1_sp: Tensor,
    engram_l14_sp: Tensor,
    engram_mask_sp: Tensor,
    pre_mix_init_sp: Tensor,
    positions: Tensor,
    cu_seqlens_q: Tensor,
    swa_seq_lens: Tensor,
    swa_bt: Tensor,
    swa_slots: Tensor,
    c1_bt: Tensor,
    c1_slots: Tensor,
    c2_seq_lens: Tensor,
    c2_residual: Tensor,
    c2_bt: Tensor,
    c2_carry_read_idx: Tensor,
    c2_out_slots: Tensor,
    c2_rope_pos: Tensor,
    c2_carry_write_slots: Tensor,
    c2_step_kv: Vec<Tensor>,
    c2_step_gate: Vec<Tensor>,
    short_c2_idx: Tensor,
    short_c1_idx: Tensor,
    smla_meta_swa: Tensor,
    smla_meta_c2: Tensor,
    smla_meta_c1: Tensor,
    qli_meta_c2: Tensor,
    qli_meta_c1_cand: Tensor,
    qsli_meta_c1: Tensor,
    dspark_ctx_hidden: Option<Tensor>,
    winners: Tensor,
}

impl TboMbViews {
    fn from_gbuf(gbuf: &DecodeGraphBufs, mb: usize) -> Self {
        let b_half = (gbuf.b_cap / 2) as i64;
        let bc_h = (gbuf.t_cap / 2) as i64;
        let tl_h = (gbuf.t_local_ep / 2) as i64;
        let b_off = (mb as i64) * b_half;
        let t_off = (mb as i64) * bc_h;
        let tl_off = (mb as i64) * tl_h;

        let cu_q = gbuf
            .cu_seqlens_q_half
            .as_ref()
            .expect("cu_seqlens_q_half required for TBO");
        let (mswa, mc2, mc1, qc2, qc1c, qsc1) = if mb == 0 {
            (
                &gbuf.smla_meta_swa,
                &gbuf.smla_meta_c2,
                &gbuf.smla_meta_c1,
                &gbuf.qli_meta_c2,
                &gbuf.qli_meta_c1_cand,
                &gbuf.qsli_meta_c1,
            )
        } else {
            (
                &gbuf.smla_meta_swa_mb1,
                &gbuf.smla_meta_c2_mb1,
                &gbuf.smla_meta_c1_mb1,
                &gbuf.qli_meta_c2_mb1,
                &gbuf.qli_meta_c1_cand_mb1,
                &gbuf.qsli_meta_c1_mb1,
            )
        };

        Self {
            token_ids_sp: gbuf.token_ids_sp.slice_dim0(tl_off, tl_h),
            engram_l1_sp: gbuf.engram_l1_sp.slice_dim0(tl_off, tl_h),
            engram_l14_sp: gbuf.engram_l14_sp.slice_dim0(tl_off, tl_h),
            engram_mask_sp: gbuf.engram_mask_sp.slice_dim0(tl_off, tl_h),
            pre_mix_init_sp: gbuf.pre_mix_init_sp.slice_dim0(tl_off, tl_h),
            positions: gbuf.positions.slice_dim0(t_off, bc_h),
            cu_seqlens_q: cu_q.borrowed_view(&cu_q.shape),
            swa_seq_lens: gbuf.swa_seq_lens.slice_dim0(b_off, b_half),
            swa_bt: gbuf.swa_bt.slice_dim0(b_off, b_half),
            swa_slots: gbuf.swa_slots.slice_dim0(t_off, bc_h),
            c1_bt: gbuf.c1_bt.slice_dim0(b_off, b_half),
            c1_slots: gbuf.c1_slots.slice_dim0(t_off, bc_h),
            c2_seq_lens: gbuf.c2_seq_lens.slice_dim0(b_off, b_half),
            c2_residual: gbuf.c2_residual.slice_dim0(b_off, b_half),
            c2_bt: gbuf.c2_bt.slice_dim0(b_off, b_half),
            c2_carry_read_idx: gbuf.c2_carry_read_idx.slice_dim0(t_off, bc_h),
            c2_out_slots: gbuf.c2_out_slots.slice_dim0(t_off, bc_h),
            c2_rope_pos: gbuf.c2_rope_pos.slice_dim0(t_off, bc_h),
            c2_carry_write_slots: gbuf.c2_carry_write_slots.slice_dim0(t_off, bc_h),
            c2_step_kv: gbuf
                .c2_step_kv
                .iter()
                .map(|t| t.slice_dim0(t_off, bc_h))
                .collect(),
            c2_step_gate: gbuf
                .c2_step_gate
                .iter()
                .map(|t| t.slice_dim0(t_off, bc_h))
                .collect(),
            short_c2_idx: gbuf.short_c2_idx.slice_dim0(t_off, bc_h),
            short_c1_idx: gbuf.short_c1_idx.slice_dim0(t_off, bc_h),
            smla_meta_swa: mswa.borrowed_view(&mswa.shape),
            smla_meta_c2: mc2.borrowed_view(&mc2.shape),
            smla_meta_c1: mc1.borrowed_view(&mc1.shape),
            qli_meta_c2: qc2.borrowed_view(&qc2.shape),
            qli_meta_c1_cand: qc1c.borrowed_view(&qc1c.shape),
            qsli_meta_c1: qsc1.borrowed_view(&qsc1.shape),
            dspark_ctx_hidden: gbuf
                .dspark_ctx_hidden
                .as_ref()
                .map(|t| t.slice_dim0(t_off, bc_h)),
            winners: gbuf.winners.slice_dim0(t_off, bc_h),
        }
    }
}

struct TboMbState {
    swa_cos: Tensor,
    swa_sin: Tensor,
    swa_neg_sin: Tensor,
    yarn_cos: Tensor,
    yarn_sin: Tensor,
    yarn_neg_sin: Tensor,
    shared_topk_idx: Tensor,
    shared_cand_blocks: Tensor,
    shared_cand_len: Tensor,
    hidden_sp: Tensor,
    hidden_next_sp: Tensor,
    pre_mix_sp: Tensor,
    next_pre_sp: Tensor,
    x_in_sp: Tensor,
    x_norm_sp: Tensor,
    x_i8_sp: Tensor,
    x_sc_sp: Tensor,
    rstd_sp: Tensor,
    h_post_sp: Tensor,
    h_res_sp: Tensor,
    hc_bn_sp: Tensor,
    inv_rms_sp: Tensor,
    sum_out_sp: Tensor,
    norm_out_sp: Tensor,
    x_norm_pad: Tensor,
    o_b_pad: Tensor,
    o_b_sp: Tensor,
    ffn_out_sp: Tensor,
    shared_out_sp: Tensor,
    q_a: Tensor,
    qr_i8: Tensor,
    qr_sc: Tensor,
    q_flat: Tensor,
    kv_raw: Tensor,
    kv_normed: Tensor,
    rstd_kv: Tensor,
    attn_out: Tensor,
    o_a_3d: Tensor,
    dspark_aux_sp: Vec<Tensor>,
}

impl TboMbState {
    #[allow(clippy::too_many_arguments)]
    fn init(
        ctx: &mut DeviceCtx,
        views: &TboMbViews,
        weights: &RankWeights,
        rope: &RopeTables,
        cfg: &ModelConfig,
        tp_size: usize,
        bc_h: i64,
        tl_h: i64,
    ) -> Result<Self> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size as i64;
        let hc = tc.hc_mult as i64;
        let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
        let n_local_groups = (tc.o_groups / tp_size) as i64;
        let head_dim = tc.head_dim as i64;
        let sinkhorn_iters = tc.hc_sinkhorn_iters as i64;
        let t_dp_pad_h = tl_h * (tp_size as i64);

        let gather_rope = |ctx: &mut DeviceCtx, tbl: &Tensor| -> Result<Tensor> {
            let mut r2d = ctx.arena_alloc(&[bc_h, 64], DType::F32)?;
            ops::index_select(ctx, tbl, 0, &views.positions, &mut r2d)?;
            Ok(r2d.borrowed_view(&[bc_h, 1, 1, 64]))
        };
        let swa_cos = gather_rope(ctx, &rope.swa_cos)?;
        let swa_sin = gather_rope(ctx, &rope.swa_sin)?;
        let mut swa_neg_sin = ctx.arena_alloc(&[bc_h, 1, 1, 64], DType::F32)?;
        ops::neg(ctx, &swa_sin, &mut swa_neg_sin)?;
        let yarn_cos = gather_rope(ctx, &rope.yarn_cos)?;
        let yarn_sin = gather_rope(ctx, &rope.yarn_sin)?;
        let mut yarn_neg_sin = ctx.arena_alloc(&[bc_h, 1, 1, 64], DType::F32)?;
        ops::neg(ctx, &yarn_sin, &mut yarn_neg_sin)?;

        let mut shared_topk_idx = ctx.arena_alloc(&[bc_h, 1, tc.index_topk as i64], DType::I32)?;
        ops::inplace_fill_i32(ctx, &mut shared_topk_idx, -1)?;
        let mut shared_cand_blocks =
            ctx.arena_alloc(&[bc_h, 1, tc.candidate_topk_blocks as i64], DType::I32)?;
        ops::inplace_fill_i32(ctx, &mut shared_cand_blocks, -1)?;
        let mut shared_cand_len = ctx.arena_alloc(&[bc_h, 1], DType::I32)?;
        ops::zero_tensor(ctx, &mut shared_cand_len)?;

        let mut emb_sp = ctx.arena_alloc(&[tl_h, h], DType::BF16)?;
        ops::embedding(ctx, &weights.embed, &views.token_ids_sp, &mut emb_sp)?;
        let mut hidden_sp = ctx.arena_alloc(&[tl_h, hc, h], DType::BF16)?;
        let hidden_next_sp = ctx.arena_alloc(&[tl_h, hc, h], DType::BF16)?;
        {
            let emb_3d = emb_sp.borrowed_view(&[tl_h, 1, h]);
            ops::cat(
                ctx,
                vec![emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?, emb_3d.to_acl()?],
                1,
                &mut hidden_sp,
            )?;
        }
        let pre_mix_sp = ctx.arena_alloc(&[tl_h, hc], DType::F32)?;
        let next_pre_sp = ctx.arena_alloc(&[tl_h, hc], DType::F32)?;
        ops::inplace_copy_acl(ctx, &pre_mix_sp.to_acl()?, &views.pre_mix_init_sp.to_acl()?)?;

        let mut o_b_pad = ctx.arena_alloc(&[t_dp_pad_h, h], DType::BF16)?;
        ops::zero_tensor(ctx, &mut o_b_pad)?;

        let dspark_aux_sp = if weights.dspark.is_some() {
            vec![
                ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
                ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
                ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            ]
        } else {
            Vec::new()
        };

        Ok(Self {
            swa_cos,
            swa_sin,
            swa_neg_sin,
            yarn_cos,
            yarn_sin,
            yarn_neg_sin,
            shared_topk_idx,
            shared_cand_blocks,
            shared_cand_len,
            hidden_sp,
            hidden_next_sp,
            pre_mix_sp,
            next_pre_sp,
            x_in_sp: ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            x_norm_sp: ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            x_i8_sp: ctx.arena_alloc(&[tl_h, h], DType::I8)?,
            x_sc_sp: ctx.arena_alloc(&[tl_h], DType::F32)?,
            rstd_sp: ctx.arena_alloc(&[tl_h, 1], DType::F32)?,
            h_post_sp: ctx.arena_alloc(&[tl_h, hc], DType::F32)?,
            h_res_sp: ctx.arena_alloc(&[tl_h, hc * hc], DType::F32)?,
            hc_bn_sp: ctx.arena_alloc(&[tl_h, (2 + hc) * hc], DType::F32)?,
            inv_rms_sp: ctx.arena_alloc(&[tl_h, 1], DType::F32)?,
            sum_out_sp: ctx.arena_alloc(&[2 * sinkhorn_iters, tl_h, hc], DType::F32)?,
            norm_out_sp: ctx.arena_alloc(&[2 * sinkhorn_iters, tl_h, hc, hc], DType::F32)?,
            x_norm_pad: ctx.arena_alloc(&[t_dp_pad_h, h], DType::BF16)?,
            o_b_pad,
            o_b_sp: ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            ffn_out_sp: ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            shared_out_sp: ctx.arena_alloc(&[tl_h, h], DType::BF16)?,
            q_a: ctx.arena_alloc(&[bc_h, tc.q_lora_rank as i64], DType::BF16)?,
            qr_i8: ctx.arena_alloc(&[bc_h, tc.q_lora_rank as i64], DType::I8)?,
            qr_sc: ctx.arena_alloc(&[bc_h], DType::F32)?,
            q_flat: ctx.arena_alloc(&[bc_h, n_local_heads * head_dim], DType::BF16)?,
            kv_raw: ctx.arena_alloc(&[bc_h, head_dim], DType::BF16)?,
            kv_normed: ctx.arena_alloc(&[bc_h, head_dim], DType::BF16)?,
            rstd_kv: ctx.arena_alloc(&[bc_h, 1], DType::F32)?,
            attn_out: ctx.arena_alloc(&[bc_h, n_local_heads, head_dim], DType::BF16)?,
            o_a_3d: ctx.arena_alloc(&[bc_h, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?,
            dspark_aux_sp,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_pre_attn(
    ctx: &mut DeviceCtx,
    layer_idx: usize,
    layer: &LayerWeights,
    weights: &RankWeights,
    cfg: &ModelConfig,
    views: &TboMbViews,
    st: &mut TboMbState,
) -> Result<()> {
    let tc = &cfg.text_config;
    let hc = tc.hc_mult as i64;
    let eps = tc.rms_norm_eps;
    let hc_eps = tc.hc_eps;
    let sinkhorn_iters = tc.hc_sinkhorn_iters as i64;

    if !st.dspark_aux_sp.is_empty() && (37..=39).contains(&layer_idx) {
        ops::mean(ctx, &st.hidden_sp, &[1], false, &mut st.dspark_aux_sp[layer_idx - 37])?;
    }
    if let Some(slot) = layer.role.engram_slot {
        let lookup = if slot == 0 {
            &views.engram_l1_sp
        } else {
            &views.engram_l14_sp
        };
        run_engram_layer_inner(
            ctx,
            &mut st.hidden_sp,
            lookup,
            &views.engram_mask_sp,
            weights,
            layer,
            eps,
            false,
        )?;
    }
    ops::mhc_pre_sinkhorn_v2(
        ctx,
        &st.hidden_sp,
        &layer.hc_attn.fn_w,
        &layer.hc_attn.scale,
        &layer.hc_attn.base,
        Some(&st.pre_mix_sp),
        hc,
        sinkhorn_iters,
        hc_eps,
        eps,
        &mut st.x_in_sp,
        &mut st.h_post_sp,
        &mut st.h_res_sp,
        &mut st.next_pre_sp,
        &mut st.hc_bn_sp,
        &mut st.inv_rms_sp,
        &mut st.sum_out_sp,
        &mut st.norm_out_sp,
    )?;
    ops::rms_norm(ctx, &st.x_in_sp, &layer.attn_norm, eps, &mut st.x_norm_sp, &mut st.rstd_sp)
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_attn_core(
    ctx: &mut DeviceCtx,
    key: DecodeGraphKey,
    layer_idx: usize,
    layer: &LayerWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    cfg: &ModelConfig,
    tp_size: usize,
    bc_h: i64,
    views: &mut TboMbViews,
    st: &mut TboMbState,
) -> Result<()> {
    let tc = &cfg.text_config;
    let role = &layer.role;
    let h = tc.hidden_size as i64;
    let ql = key.q_len as i64;
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let n_local_groups = (tc.o_groups / tp_size) as i64;
    let head_dim = tc.head_dim as i64;
    let eps = tc.rms_norm_eps;
    let softmax_scale = (tc.head_dim as f64).powf(-0.5);
    let idx_w_scale = (tc.index_head_dim as f32).powf(-0.5) * (tc.index_n_heads as f32).powf(-0.5);

    let x_norm = st.x_norm_pad.borrowed_view(&[bc_h, h]);
    let (cos_cur, sin_cur, nsin_cur) = if role.compress_ratio > 0 {
        (&st.yarn_cos, &st.yarn_sin, &st.yarn_neg_sin)
    } else {
        (&st.swa_cos, &st.swa_sin, &st.swa_neg_sin)
    };

    // SWA KV inline on this microbatch's active stream
    ops::matmul(ctx, &x_norm, &layer.wkv_nz, &mut st.kv_raw)?;
    ops::rms_norm(ctx, &st.kv_raw, &layer.kv_norm, eps, &mut st.kv_normed, &mut st.rstd_kv)?;
    let mut kv_3d = st.kv_normed.borrowed_view(&[bc_h, 1, head_dim]);
    apply_partial_rope_inplace(ctx, &mut kv_3d, cos_cur, sin_cur, head_dim - 64)?;
    scatter_flat_kv(ctx, &mut kv.swa_kv[layer_idx], &views.swa_slots, &st.kv_normed)?;

    // Q projections
    ops::matmul(ctx, &x_norm, &layer.wq_a_nz, &mut st.q_a)?;
    ops::rms_norm_dynamic_quant(ctx, &st.q_a, &layer.q_norm, eps, &mut st.qr_i8, &mut st.qr_sc)?;
    ops::quant_matmul_w8a8(
        ctx,
        &st.qr_i8,
        &layer.wq_b.weight_nz,
        &st.qr_sc,
        &layer.wq_b.weight_scale,
        &mut st.q_flat,
    )?;
    let mut q_3d = st.q_flat.borrowed_view(&[bc_h, n_local_heads, head_dim]);
    apply_partial_rope_inplace(ctx, &mut q_3d, cos_cur, sin_cur, head_dim - 64)?;

    // Static zero-branch Compressor & Long KV / Indexer K cache updates
    if role.is_kv_source {
        let (skv, sg) = if key.q_len > 1 {
            if let Some(c2_slot) = c2_source_slot(layer_idx) {
                (Some(&mut views.c2_step_kv[c2_slot]), Some(&mut views.c2_step_gate[c2_slot]))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        run_compressor_decode_static_views(
            ctx,
            &x_norm,
            layer,
            rope,
            &st.yarn_cos,
            &st.yarn_sin,
            &views.c1_slots,
            &views.c2_carry_read_idx,
            &views.c2_out_slots,
            &views.c2_rope_pos,
            &views.c2_carry_write_slots,
            skv,
            sg,
            key.q_len,
            kv,
            eps,
        )?;
    }

    // Sparse index selection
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
                        &st.shared_topk_idx.to_acl()?,
                        &views.short_c2_idx.to_acl()?,
                    )?;
                } else {
                    let idx_w = layer.indexer.as_ref().unwrap();
                    let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                    let mut iq_flat = ctx.arena_alloc(&[bc_h, 32 * 128], DType::BF16)?;
                    ops::quant_matmul_w8a8(
                        ctx,
                        &st.qr_i8,
                        &idx_w.wq_b.weight_nz,
                        &st.qr_sc,
                        &idx_w.wq_b.weight_scale,
                        &mut iq_flat,
                    )?;
                    let iq_3d = iq_flat.borrowed_view(&[bc_h, 32, 128]);
                    let mut iw_bf16 = ctx.arena_alloc(&[bc_h, 32], DType::BF16)?;
                    ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                    if key.q_len == 1 {
                        let mut iq_i8 = ctx.arena_alloc(&[bc_h, 32, 128], DType::I8)?;
                        let mut iq_sc_f16 = ctx.arena_alloc(&[bc_h, 32], DType::F16)?;
                        let mut iw_f16 = ctx.arena_alloc(&[bc_h, 32], DType::F16)?;
                        ops::dsv41_fused_qli_prep(
                            ctx,
                            &iq_3d,
                            &st.yarn_cos,
                            &st.yarn_sin,
                            &iw_bf16,
                            &mut iq_i8,
                            &mut iq_sc_f16,
                            &mut iw_f16,
                            false,
                            idx_w_scale,
                        )?;
                        ops::quant_lightning_indexer_v3(
                            ctx,
                            &iq_i8,
                            &kv.index_k[src_slot],
                            &iw_f16,
                            &iq_sc_f16,
                            &kv.index_k_scale[src_slot],
                            &views.cu_seqlens_q,
                            &views.c2_seq_lens,
                            None,
                            &views.c2_bt,
                            &views.qli_meta_c2,
                            tc.index_topk as i64,
                            1,
                            1,
                            -1,
                            -1,
                            &mut st.shared_topk_idx,
                            None,
                            None,
                        )?;
                    } else {
                        let mut iq_64 = ctx.arena_alloc(&[bc_h, 64, 128], DType::I8)?;
                        let mut iq_sc_64 = ctx.arena_alloc(&[bc_h, 64], DType::F16)?;
                        let mut iw_64 = ctx.arena_alloc(&[bc_h, 64], DType::F16)?;
                        ops::dsv41_fused_qli_prep(
                            ctx,
                            &iq_3d,
                            &st.yarn_cos,
                            &st.yarn_sin,
                            &iw_bf16,
                            &mut iq_64,
                            &mut iq_sc_64,
                            &mut iw_64,
                            true,
                            idx_w_scale,
                        )?;
                        ops::quant_lightning_indexer_v3(
                            ctx,
                            &iq_64,
                            &kv.index_k[src_slot],
                            &iw_64,
                            &iq_sc_64,
                            &kv.index_k_scale[src_slot],
                            &views.cu_seqlens_q,
                            &views.c2_seq_lens,
                            Some(&views.c2_residual),
                            &views.c2_bt,
                            &views.qli_meta_c2,
                            tc.index_topk as i64,
                            ql,
                            2,
                            -1,
                            -1,
                            &mut st.shared_topk_idx,
                            None,
                            None,
                        )?;
                    }
                }
            } else if !key.use_qli_c1 {
                ops::inplace_copy_acl(
                    ctx,
                    &st.shared_topk_idx.to_acl()?,
                    &views.short_c1_idx.to_acl()?,
                )?;
            } else {
                let idx_w = layer.indexer.as_ref().unwrap();
                let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
                let mut iq_flat = ctx.arena_alloc(&[bc_h, 32 * 128], DType::BF16)?;
                ops::quant_matmul_w8a8(
                    ctx,
                    &st.qr_i8,
                    &idx_w.wq_b.weight_nz,
                    &st.qr_sc,
                    &idx_w.wq_b.weight_scale,
                    &mut iq_flat,
                )?;
                let iq_3d = iq_flat.borrowed_view(&[bc_h, 32, 128]);
                let mut iw_bf16 = ctx.arena_alloc(&[bc_h, 32], DType::BF16)?;
                ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                let mut iq_i8 = ctx.arena_alloc(&[bc_h, 32, 128], DType::I8)?;
                let mut iq_sc_f16 = ctx.arena_alloc(&[bc_h, 32], DType::F16)?;
                let mut iw_f16 = ctx.arena_alloc(&[bc_h, 32], DType::F16)?;
                ops::dsv41_fused_qli_prep(
                    ctx,
                    &iq_3d,
                    &st.yarn_cos,
                    &st.yarn_sin,
                    &iw_bf16,
                    &mut iq_i8,
                    &mut iq_sc_f16,
                    &mut iw_f16,
                    false,
                    idx_w_scale,
                )?;

                if role.is_candidate_source {
                    ops::quant_lightning_indexer_v3(
                        ctx,
                        &iq_i8,
                        &kv.index_k[src_slot],
                        &iw_f16,
                        &iq_sc_f16,
                        &kv.index_k_scale[src_slot],
                        &views.cu_seqlens_q,
                        &views.swa_seq_lens,
                        None,
                        &views.c1_bt,
                        &views.qli_meta_c1_cand,
                        tc.index_topk as i64,
                        ql,
                        1,
                        tc.candidate_topk_blocks as i64,
                        tc.candidate_block_size as i64,
                        &mut st.shared_topk_idx,
                        Some(&mut st.shared_cand_blocks),
                        Some(&mut st.shared_cand_len),
                    )?;
                } else {
                    // Pass `None` for `candidate_block_len` (see non-TBO path comment: CANN 9.3.0
                    // QSLI corrupts rows >=131K when non-null `candidateBlockLengthOptional` is set).
                    ops::quant_sparse_lightning_indexer(
                        ctx,
                        &iq_i8,
                        &kv.index_k[src_slot],
                        &iw_f16,
                        &iq_sc_f16,
                        &kv.index_k_scale[src_slot],
                        &views.cu_seqlens_q,
                        &views.swa_seq_lens,
                        None,
                        &views.c1_bt,
                        &views.qsli_meta_c1,
                        &st.shared_cand_blocks,
                        None,
                        tc.index_topk as i64,
                        ql,
                        1,
                        tc.candidate_block_size as i64,
                        &mut st.shared_topk_idx,
                    )?;
                }
            }
        }
        Some(&st.shared_topk_idx)
    };

    // Sparse Flash MLA Attention
    if let Some(cmp_idx) = active_cmp_indices {
        let src_slot = kv_source_slot(role.kv_source_layer.unwrap()).unwrap();
        let (cmp_bt, cmp_sl, cmp_res_opt, meta_t) = if role.compress_ratio == 2 {
            (&views.c2_bt, &views.c2_seq_lens, Some(&views.c2_residual), &views.smla_meta_c2)
        } else {
            (&views.c1_bt, &views.swa_seq_lens, None, &views.smla_meta_c1)
        };
        ops::sparse_flash_mla(
            ctx,
            &q_3d,
            &kv.swa_kv[layer_idx],
            Some(&kv.long_kv[src_slot]),
            Some(cmp_idx),
            &views.swa_bt,
            Some(cmp_bt),
            &views.cu_seqlens_q,
            &views.swa_seq_lens,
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
            &mut st.attn_out,
        )?;
    } else {
        ops::sparse_flash_mla(
            ctx,
            &q_3d,
            &kv.swa_kv[layer_idx],
            None,
            None,
            &views.swa_bt,
            None,
            &views.cu_seqlens_q,
            &views.swa_seq_lens,
            None,
            None,
            &layer.attn_sink,
            &views.smla_meta_swa,
            softmax_scale,
            0,
            4,
            0,
            127,
            0,
            &mut st.attn_out,
        )?;
    }

    // Inverse RoPE + Grouped O-projection (`wo_a` + `wo_b`)
    apply_partial_rope_inplace(ctx, &mut st.attn_out, cos_cur, nsin_cur, head_dim - 64)?;
    if let Some(ref wo_a_2d) = layer.wo_a_2d_nz {
        let o_in_2d = st.attn_out.borrowed_view(&[bc_h, 4096]);
        let mut o_a_2d = st.o_a_3d.borrowed_view(&[bc_h, tc.o_lora_rank as i64]);
        ops::matmul(ctx, &o_in_2d, wo_a_2d, &mut o_a_2d)?;
    } else if bc_h <= 12 {
        if let Some([ref w0, ref w1]) = layer.wo_a_tp4_nz {
            let o_in_2d = st.attn_out.borrowed_view(&[bc_h, 8192]);
            let a0 = ctx.arena_alloc(&[bc_h, 4096], DType::BF16)?;
            let a1 = ctx.arena_alloc(&[bc_h, 4096], DType::BF16)?;
            let mut o0 = ctx.arena_alloc(&[bc_h, tc.o_lora_rank as i64], DType::BF16)?;
            let mut o1 = ctx.arena_alloc(&[bc_h, tc.o_lora_rank as i64], DType::BF16)?;
            ops::inplace_copy_acl(ctx, &a0.to_acl()?, &o_in_2d.slice_last_dim_acl(0, 4096)?)?;
            ops::inplace_copy_acl(ctx, &a1.to_acl()?, &o_in_2d.slice_last_dim_acl(4096, 4096)?)?;
            ops::matmul(ctx, &a0, w0, &mut o0)?;
            ops::matmul(ctx, &a1, w1, &mut o1)?;
            let mut o_a_2d = st.o_a_3d.borrowed_view(&[bc_h, 2 * (tc.o_lora_rank as i64)]);
            ops::cat(ctx, vec![o0.to_acl()?, o1.to_acl()?], 1, &mut o_a_2d)?;
        } else {
            let o_in_3d = st.attn_out.borrowed_view(&[bc_h, n_local_groups, 4096]);
            ops::transpose_batch_matmul(
                ctx,
                &o_in_3d,
                &layer.wo_a,
                &[1, 0, 2],
                &[0, 1, 2],
                &[1, 0, 2],
                &mut st.o_a_3d,
            )?;
        }
    } else {
        let o_in_3d = st.attn_out.borrowed_view(&[bc_h, n_local_groups, 4096]);
        ops::transpose_batch_matmul(
            ctx,
            &o_in_3d,
            &layer.wo_a,
            &[1, 0, 2],
            &[0, 1, 2],
            &[1, 0, 2],
            &mut st.o_a_3d,
        )?;
    }
    let o_a_flat = st.o_a_3d.borrowed_view(&[bc_h, n_local_groups * (tc.o_lora_rank as i64)]);
    let mut o_b_partial = st.o_b_pad.borrowed_view(&[bc_h, h]);
    ops::matmul(ctx, &o_a_flat, &layer.wo_b_nz, &mut o_b_partial)
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_pre_moe(
    ctx: &mut DeviceCtx,
    layer: &LayerWeights,
    cfg: &ModelConfig,
    tl_h: i64,
    st: &mut TboMbState,
    pack_sp: &mut Tensor,
    active: Option<&Tensor>,
) -> Result<()> {
    let tc = &cfg.text_config;
    let hc = tc.hc_mult as i64;
    let eps = tc.rms_norm_eps;
    let hc_eps = tc.hc_eps;
    let sinkhorn_iters = tc.hc_sinkhorn_iters as i64;

    // Attention mHC Post
    let h_res_3d = st.h_res_sp.borrowed_view(&[tl_h, hc, hc]);
    ops::mhc_post(ctx, &st.hidden_sp, &h_res_3d, &st.o_b_sp, &st.h_post_sp, &mut st.hidden_next_sp)?;
    std::mem::swap(&mut st.hidden_sp, &mut st.hidden_next_sp);
    std::mem::swap(&mut st.pre_mix_sp, &mut st.next_pre_sp);

    // FFN mHC Pre + Fused RMSNorm (BF16 + I8 + scale)
    ops::mhc_pre_sinkhorn_v2(
        ctx,
        &st.hidden_sp,
        &layer.hc_ffn.fn_w,
        &layer.hc_ffn.scale,
        &layer.hc_ffn.base,
        Some(&st.pre_mix_sp),
        hc,
        sinkhorn_iters,
        hc_eps,
        eps,
        &mut st.x_in_sp,
        &mut st.h_post_sp,
        &mut st.h_res_sp,
        &mut st.next_pre_sp,
        &mut st.hc_bn_sp,
        &mut st.inv_rms_sp,
        &mut st.sum_out_sp,
        &mut st.norm_out_sp,
    )?;
    ops::dsv41_fused_rms_norm_bf16_i8(
        ctx,
        &st.x_in_sp,
        &layer.ffn_norm,
        &mut st.x_norm_sp,
        &mut st.x_i8_sp,
        &mut st.x_sc_sp,
        eps as f32,
    )?;

    // Gate projection + Fused Router + 64B-aligned EP Pack
    let mut logits_bf16 = ctx.arena_alloc(&[tl_h, tc.n_routed_experts as i64], DType::BF16)?;
    ops::matmul(ctx, &st.x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;
    if layer.routed_experts.is_w4a16() {
        ops::pack_router_bf16_counted(
            ctx,
            &logits_bf16,
            &layer.gate_bias,
            &st.x_norm_sp,
            pack_sp,
            tc.routed_scaling_factor as f32,
            active,
        )
    } else {
        ops::dsv41_fused_router_pack_ep8_i8(
            ctx,
            &logits_bf16,
            &layer.gate_bias,
            &st.x_i8_sp,
            &st.x_sc_sp,
            pack_sp,
            tc.routed_scaling_factor as f32,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_moe_compute(
    ep_rank: usize,
    ep_size: i64,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    ctx: &mut DeviceCtx,
    layer: &LayerWeights,
    tl_h: i64,
    pack_ep: &Tensor,
    routed_ep: &mut Tensor,
    st: &mut TboMbState,
) -> Result<()> {
    let t_ep = tl_h * ep_size;
    let h = routed_ep.shape[1];
    let k = num_experts_per_tok as i64;
    let num_pairs = t_ep * k;
    let n_experts = n_routed_experts as i64;
    let n_local_experts = n_experts / ep_size;
    let first_exp = (ep_rank as i64) * n_local_experts;
    let last_exp = first_exp + n_local_experts;

    // 1-2. Unpack + Local-Expert Mask + Local Routing + Local-Expert GMM1/2 + Unpermute
    match &layer.routed_experts {
        RoutedExpertsWeights::W4A8(w4a8) => {
            let mut x_i8_ep = ctx.arena_alloc(&[t_ep, h], DType::I8)?;
            let mut x_sc_ep = ctx.arena_alloc(&[t_ep], DType::F32)?;
            let mut topk_ids_ep = ctx.arena_alloc(&[t_ep, k], DType::I32)?;
            let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, k], DType::BF16)?;
            ops::dsv41_fused_unpack_mask_i8(
                ctx,
                pack_ep,
                &mut x_i8_ep,
                &mut x_sc_ep,
                &mut topk_ids_ep,
                &mut masked_w_bf16,
                first_exp as i32,
                last_exp as i32,
            )?;

            let mut expanded_x_i8 = ctx.arena_alloc(&[num_pairs, h], DType::I8)?;
            let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
            let mut expert_tokens = ctx.arena_alloc(&[n_local_experts], DType::I64)?;
            let mut expanded_scale = ctx.arena_alloc(&[num_pairs], DType::F32)?;
            ops::moe_init_routing_v3(
                ctx,
                &x_i8_ep,
                &topk_ids_ep,
                Some(&x_sc_ep),
                num_pairs,
                n_experts,
                1,
                -1,
                [first_exp, last_exp],
                &mut expanded_x_i8,
                &mut expanded_row_idx,
                &mut expert_tokens,
                Some(&mut expanded_scale),
            )?;

            let mut mid_i8 = ctx.arena_alloc(&[num_pairs, 2304], DType::I8)?;
            let mut mid_sc = ctx.arena_alloc(&[num_pairs], DType::F32)?;
            ops::grouped_matmul_swiglu_quant_w4a8_nz(
                ctx,
                &expanded_x_i8,
                &w4a8.w13_nz,
                &w4a8.w13_scale_i64,
                &w4a8.w13_scale_bias,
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
                &w4a8.w2_nz,
                &w4a8.w2_scale_i64,
                &w4a8.w2_scale_bias,
                &mid_sc,
                &expert_tokens,
                1,
                &mut gmm2_out,
            )?;

            ops::moe_token_unpermute(
                ctx,
                &gmm2_out,
                &expanded_row_idx,
                Some(&masked_w_bf16),
                routed_ep,
            )?;
        }
        RoutedExpertsWeights::W4A16Group32(w4a16) => {
            run_w4a16_experts(
                ctx,
                w4a16,
                W4Route::Packed(pack_ep),
                routed_ep,
                k,
                n_experts,
                first_exp,
                last_exp,
            )?;
        }
    }

    // 3. Inline W8A8 shared experts on this microbatch's stream (overlaps with peer microbatch's HCCL!)
    let mut sh_gu = ctx.arena_alloc(&[tl_h, 4608], DType::BF16)?;
    let mut sh_i8 = ctx.arena_alloc(&[tl_h, 2304], DType::I8)?;
    let mut sh_sc = ctx.arena_alloc(&[tl_h], DType::F32)?;
    ops::quant_matmul_w8a8(
        ctx,
        &st.x_i8_sp,
        &layer.shared_experts.w13.weight_nz,
        &st.x_sc_sp,
        &layer.shared_experts.w13.weight_scale,
        &mut sh_gu,
    )?;
    ops::dsv41_fused_clipped_swiglu_quant_i8(ctx, &sh_gu, &mut sh_i8, &mut sh_sc, 10.0)?;
    ops::quant_matmul_w8a8(
        ctx,
        &sh_i8,
        &layer.shared_experts.w2.weight_nz,
        &sh_sc,
        &layer.shared_experts.w2.weight_scale,
        &mut st.shared_out_sp,
    )
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_post_moe(
    ctx: &mut DeviceCtx,
    cfg: &ModelConfig,
    tl_h: i64,
    st: &mut TboMbState,
) -> Result<()> {
    let hc = cfg.text_config.hc_mult as i64;
    ops::inplace_add(ctx, &mut st.ffn_out_sp, &st.shared_out_sp, 1.0)?;
    let h_res_3d = st.h_res_sp.borrowed_view(&[tl_h, hc, hc]);
    ops::mhc_post(ctx, &st.hidden_sp, &h_res_3d, &st.ffn_out_sp, &st.h_post_sp, &mut st.hidden_next_sp)?;
    std::mem::swap(&mut st.hidden_sp, &mut st.hidden_next_sp);
    std::mem::swap(&mut st.pre_mix_sp, &mut st.next_pre_sp);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tbo_mb_tail(
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    cfg: &ModelConfig,
    tp_comm: &HcclHandle,
    tp_size: usize,
    bc_h: i64,
    tl_h: i64,
    loop_mark: usize,
    views: &mut TboMbViews,
    st: &TboMbState,
    logits: &mut Tensor,
) -> Result<()> {
    let h = cfg.text_config.hidden_size as i64;
    let eps = cfg.text_config.rms_norm_eps;
    let t_dp_pad_h = tl_h * (tp_size as i64);

    ctx.arena_reset_to(loop_mark);
    if let (Some(ref dspark), Some(ref mut ctx_out)) = (&weights.dspark, &mut views.dspark_ctx_hidden) {
        let mut aux_cat_sp = ctx.arena_alloc(&[tl_h, 3 * h], DType::BF16)?;
        ops::cat(
            ctx,
            vec![
                st.dspark_aux_sp[0].to_acl()?,
                st.dspark_aux_sp[1].to_acl()?,
                st.dspark_aux_sp[2].to_acl()?,
            ],
            1,
            &mut aux_cat_sp,
        )?;
        let mut main_proj_sp = ctx.arena_alloc(&[tl_h, h], DType::BF16)?;
        let mut main_x_sp = ctx.arena_alloc(&[tl_h, h], DType::BF16)?;
        let mut rstd_m = ctx.arena_alloc(&[tl_h, 1], DType::F32)?;
        ops::matmul(ctx, &aux_cat_sp, &dspark.main_proj_nz, &mut main_proj_sp)?;
        ops::rms_norm(ctx, &main_proj_sp, &dspark.main_norm, eps, &mut main_x_sp, &mut rstd_m)?;
        let main_x_pad = ctx.arena_alloc(&[t_dp_pad_h, h], DType::BF16)?;
        tp_comm.all_gather(
            main_x_sp.buf.ptr,
            main_x_pad.buf.ptr,
            (tl_h * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        let main_x_bc = main_x_pad.borrowed_view(&[bc_h, h]);
        ops::inplace_copy_acl(ctx, &ctx_out.to_acl()?, &main_x_bc.to_acl()?)?;
        ctx.arena_reset_to(loop_mark);
    }

    let mut y_bf16 = ctx.arena_alloc(&[tl_h, h], DType::BF16)?;
    let mut y_norm_sp = ctx.arena_alloc(&[tl_h, h], DType::BF16)?;
    let mut rstd_f = ctx.arena_alloc(&[tl_h, 1], DType::F32)?;
    ops::dsv41_fused_mhc_collapse(ctx, &st.hidden_sp, &st.pre_mix_sp, &mut y_bf16)?;
    ops::rms_norm(ctx, &y_bf16, &weights.norm, eps, &mut y_norm_sp, &mut rstd_f)?;

    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad_h, h], DType::BF16)?;
    tp_comm.all_gather(
        y_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl_h * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm = y_norm_pad.borrowed_view(&[bc_h, h]);

    ops::matmul(ctx, &y_norm, &weights.head_nz, logits)?;
    ops::top1_bf16(ctx, logits, &mut views.winners)
}

#[allow(clippy::too_many_arguments)]
fn run_decode_graph_body_tbo(
    _rank: usize,
    key: DecodeGraphKey,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    gbuf: &mut DecodeGraphBufs,
) -> Result<Tensor> {
    ctx.set_use_graph_arena(true);
    let tp_size = mode.tp_size();
    let ep_size = ep_comm.world_size as i64;
    let ep_rank = ep_comm.rank;
    let n_routed_experts = cfg.text_config.n_routed_experts;
    let num_experts_per_tok = cfg.text_config.num_experts_per_tok;
    let bc_h = (gbuf.t_cap / 2) as i64;
    let tl_h = (gbuf.t_local_ep / 2) as i64;
    let h = cfg.text_config.hidden_size as i64;
    let pack_bytes = if weights.layers[0].routed_experts.is_w4a16() { 10304i64 } else { 5184i64 };
    let t_ep_h = tl_h * ep_size;
    let mask_padding = |half| {
        t_ep_h <= ops::MAX_EXPERT_EXPANSION_ROWS
            && n_routed_experts as i64 / ep_size <= 64
            && h == 5120
            && num_experts_per_tok == 6
            && needs_padding_count(key, mode.dp_size(), ep_comm.world_size, tp_comm.rank, tl_h as usize, half)
    };
    let active0 = gbuf.token_ids_sp.slice_dim0(2 * tl_h, 1);
    let active1 = gbuf.token_ids_sp.slice_dim0(2 * tl_h + 1, 1);

    let mut mb0_v = TboMbViews::from_gbuf(gbuf, 0);
    let mut mb1_v = TboMbViews::from_gbuf(gbuf, 1);

    let mut mb0_s = TboMbState::init(ctx, &mb0_v, weights, rope, cfg, tp_size, bc_h, tl_h)?;
    let mut mb1_s = TboMbState::init(ctx, &mb1_v, weights, rope, cfg, tp_size, bc_h, tl_h)?;

    let loop_mark = ctx.arena_mark();

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        ctx.arena_reset_to(loop_mark);

        // Pre-allocate strictly disjoint per-layer MoE comm buffers for MB0 & MB1 from graph_arena!
        let mut mb0_pack_sp = ctx.arena_alloc(&[tl_h, pack_bytes], DType::I8)?;
        let mb0_pack_ep = ctx.arena_alloc(&[t_ep_h, pack_bytes], DType::I8)?;
        let mut mb0_routed_ep = ctx.arena_alloc(&[t_ep_h, h], DType::BF16)?;

        let mut mb1_pack_sp = ctx.arena_alloc(&[tl_h, pack_bytes], DType::I8)?;
        let mb1_pack_ep = ctx.arena_alloc(&[t_ep_h, pack_bytes], DType::I8)?;
        let mut mb1_routed_ep = ctx.arena_alloc(&[t_ep_h, h], DType::BF16)?;

        // Fork `aux_stream` from `stream` at layer boundary (safe arena reset + previous join done!)
        ctx.fork_aux()?;

        // Stage 1: Engram + Attention mHC Pre + RMSNorm (MB0 on stream, MB1 on aux concurrently!)
        tbo_mb_pre_attn(ctx, layer_idx, layer, weights, cfg, &mb0_v, &mut mb0_s)?;
        ctx.with_aux_stream(|ac| {
            tbo_mb_pre_attn(ac, layer_idx, layer, weights, cfg, &mb1_v, &mut mb1_s)
        })?;

        // Stage 2: TP_AG_0 -> ev0 -> TP_AG_1 (overlapped with MB0 Attention Cube!)
        tp_comm.all_gather(
            mb0_s.x_norm_sp.buf.ptr,
            mb0_s.x_norm_pad.buf.ptr,
            (tl_h * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        ctx.tbo_record_main(0)?;
        ctx.tbo_wait_aux(0)?;
        ctx.with_aux_stream(|ac| {
            tp_comm.all_gather(
                mb1_s.x_norm_sp.buf.ptr,
                mb1_s.x_norm_pad.buf.ptr,
                (tl_h * h) as u64,
                DType::BF16,
                ac.stream,
            )
        })?;
        ctx.tbo_record_aux(1)?;

        // MB0 Attention Cube+SMLA+O runs on `stream` CONCURRENTLY with MB1 TP_AG_1 on `aux_stream`!
        tbo_mb_attn_core(
            ctx, key, layer_idx, layer, rope, kv, cfg, tp_size, bc_h, &mut mb0_v, &mut mb0_s,
        )?;

        // Stage 3: MB0 TP_RS_0 (waits ev1) -> ev2, overlapped with MB1 Attention Cube!
        ctx.tbo_wait_main(1)?;
        tp_comm.reduce_scatter_sum(
            mb0_s.o_b_pad.buf.ptr,
            mb0_s.o_b_sp.buf.ptr,
            (tl_h * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        ctx.tbo_record_main(2)?;

        // MB1 Attention Cube+SMLA+O runs on `aux_stream` CONCURRENTLY with MB0 TP_RS_0 + Pre-MoE + EP_AG_0!
        ctx.with_aux_stream(|ac| {
            tbo_mb_attn_core(
                ac, key, layer_idx, layer, rope, kv, cfg, tp_size, bc_h, &mut mb1_v, &mut mb1_s,
            )
        })?;

        // MB0 Post-Attn mHC + FFN Pre-mHC + FusedNorm + Gate + Pack + EP_AG_0 -> ev3
        tbo_mb_pre_moe(ctx, layer, cfg, tl_h, &mut mb0_s, &mut mb0_pack_sp, mask_padding(0).then_some(&active0))?;
        ep_comm.all_gather(
            mb0_pack_sp.buf.ptr,
            mb0_pack_ep.buf.ptr,
            (tl_h * pack_bytes) as u64,
            DType::I8,
            ctx.stream,
        )?;
        ctx.tbo_record_main(3)?;

        // Stage 4: MB1 TP_RS_1 (waits ev2) + Pre-MoE + EP_AG_1 (waits ev3) -> ev4, overlapped with MB0 MoE Cube!
        ctx.tbo_wait_aux(2)?;
        ctx.with_aux_stream(|ac| -> Result<()> {
            tp_comm.reduce_scatter_sum(
                mb1_s.o_b_pad.buf.ptr,
                mb1_s.o_b_sp.buf.ptr,
                (tl_h * h) as u64,
                DType::BF16,
                ac.stream,
            )?;
            tbo_mb_pre_moe(ac, layer, cfg, tl_h, &mut mb1_s, &mut mb1_pack_sp, mask_padding(1).then_some(&active1))
        })?;
        ctx.tbo_wait_aux(3)?;
        ctx.with_aux_stream(|ac| {
            ep_comm.all_gather(
                mb1_pack_sp.buf.ptr,
                mb1_pack_ep.buf.ptr,
                (tl_h * pack_bytes) as u64,
                DType::I8,
                ac.stream,
            )
        })?;
        ctx.tbo_record_aux(4)?;

        // MB0 MoE Cube (Unpack + Routing + GMM1/2 + Unpermute + W8A8 Shared) runs CONCURRENTLY with MB1 TP_RS_1 + EP_AG_1!
        tbo_mb_moe_compute(
            ep_rank,
            ep_size,
            n_routed_experts,
            num_experts_per_tok,
            ctx,
            layer,
            tl_h,
            &mb0_pack_ep,
            &mut mb0_routed_ep,
            &mut mb0_s,
        )?;

        // Stage 5: MB0 EP_RS_0 (waits ev4) -> ev5 + Post-MoE, overlapped with MB1 MoE Cube!
        ctx.tbo_wait_main(4)?;
        ep_comm.reduce_scatter_sum(
            mb0_routed_ep.buf.ptr,
            mb0_s.ffn_out_sp.buf.ptr,
            (tl_h * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;
        ctx.tbo_record_main(5)?;
        tbo_mb_post_moe(ctx, cfg, tl_h, &mut mb0_s)?;

        // MB1 MoE Cube runs on `aux_stream` CONCURRENTLY with MB0 EP_RS_0 + Post-MoE!
        ctx.with_aux_stream(|ac| {
            tbo_mb_moe_compute(
                ep_rank,
                ep_size,
                n_routed_experts,
                num_experts_per_tok,
                ac,
                layer,
                tl_h,
                &mb1_pack_ep,
                &mut mb1_routed_ep,
                &mut mb1_s,
            )
        })?;

        // Stage 6: MB1 EP_RS_1 (waits ev5) + Post-MoE -> join `aux_stream` back into `stream`!
        ctx.tbo_wait_aux(5)?;
        ctx.with_aux_stream(|ac| -> Result<()> {
            ep_comm.reduce_scatter_sum(
                mb1_routed_ep.buf.ptr,
                mb1_s.ffn_out_sp.buf.ptr,
                (tl_h * h) as u64,
                DType::BF16,
                ac.stream,
            )?;
            tbo_mb_post_moe(ac, cfg, tl_h, &mut mb1_s)
        })?;
        ctx.join_aux()?;
    }

    // Both halves run on the joined stream. Keep their product below the
    // tail mark so that MB1 can recycle MB0's temporaries without losing it.
    ctx.arena_reset_to(loop_mark);
    let logits = ctx.arena_alloc(&[2 * bc_h, weights.vocab_shard_len as i64], DType::BF16)?;
    let tail_mark = ctx.arena_mark();
    tbo_mb_tail(
        ctx, weights, cfg, tp_comm, tp_size, bc_h, tl_h, tail_mark,
        &mut mb0_v, &mb0_s, &mut logits.slice_dim0(0, bc_h),
    )?;
    tbo_mb_tail(
        ctx, weights, cfg, tp_comm, tp_size, bc_h, tl_h, tail_mark,
        &mut mb1_v, &mb1_s, &mut logits.slice_dim0(bc_h, bc_h),
    )?;

    ctx.set_use_graph_arena(false);
    Ok(logits)
}

#[allow(clippy::too_many_arguments)]
fn build_smla_qli_metadata(
    ctx: &mut DeviceCtx,
    key: DecodeGraphKey,
    tc: &crate::config::TextConfig,
    n_local_heads: i64,
    head_dim: i64,
    b_cnt: i64,
    ql: i64,
    max_swa_sl: i64,
    max_c2_sl: i64,
    cu_seqlens_q: &Tensor,
    swa_seq_lens: &Tensor,
    c2_seq_lens: &Tensor,
    c2_residual: &Tensor,
    smla_meta_swa: &mut Tensor,
    smla_meta_c2: &mut Tensor,
    smla_meta_c1: &mut Tensor,
    qli_meta_c2: &mut Tensor,
    qli_meta_c1_cand: &mut Tensor,
    qsli_meta_c1: &mut Tensor,
) -> Result<()> {
    ops::sparse_flash_mla_metadata(
        ctx,
        cu_seqlens_q,
        swa_seq_lens,
        None,
        None,
        n_local_heads,
        head_dim,
        b_cnt,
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
        smla_meta_swa,
    )?;
    if key.has_c2 {
        ops::sparse_flash_mla_metadata(
            ctx,
            cu_seqlens_q,
            swa_seq_lens,
            Some(c2_seq_lens),
            Some(c2_residual),
            n_local_heads,
            head_dim,
            b_cnt,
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
            smla_meta_c2,
        )?;
    }
    ops::sparse_flash_mla_metadata(
        ctx,
        cu_seqlens_q,
        swa_seq_lens,
        Some(swa_seq_lens),
        None,
        n_local_heads,
        head_dim,
        b_cnt,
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
        smla_meta_c1,
    )?;
    if key.use_qli_c2 {
        let (c2_heads, c2_ratio, c2_res_opt) = if key.q_len == 1 {
            (tc.index_n_heads as i64, 1i64, None)
        } else {
            (64i64, 2i64, Some(c2_residual))
        };
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            cu_seqlens_q,
            c2_seq_lens,
            c2_res_opt,
            c2_heads,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b_cnt,
            ql,
            max_c2_sl,
            c2_ratio,
            -1,
            -1,
            qli_meta_c2,
        )?;
    }
    if key.use_qli_c1 {
        ops::quant_lightning_indexer_v3_metadata(
            ctx,
            cu_seqlens_q,
            swa_seq_lens,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b_cnt,
            ql,
            max_swa_sl,
            1,
            tc.candidate_topk_blocks as i64,
            tc.candidate_block_size as i64,
            qli_meta_c1_cand,
        )?;
        ops::quant_sparse_lightning_indexer_metadata(
            ctx,
            cu_seqlens_q,
            swa_seq_lens,
            None,
            tc.index_n_heads as i64,
            tc.index_head_dim as i64,
            tc.index_topk as i64,
            b_cnt,
            ql,
            max_swa_sl,
            1,
            tc.candidate_block_size as i64,
            qsli_meta_c1,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_rank_decode_graphed(
    local_rank: usize,
    global_rank: usize,
    b_cap: usize,
    q_len: usize,
    force_graph_capture: bool,
    cfg: &ModelConfig,
    mode: ParallelPlan,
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
    let tp_rank = mode.tp_rank_of(global_rank);
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let head_dim = tc.head_dim as i64;
    let bc = b_cap as i64;
    let ql = q_len as i64;

    // Treat dummy DP batches as `has_c2 = true` so C=1 on DP2 reuses the pre-captured `has_c2: true` graph!
    let has_c2 = pb.batch.is_dummy || pb.max_c2_seq_len > 0;
    let use_qli_c2 = !pb.batch.is_dummy && has_c2 && pb.short_c2_indices.is_none();
    let use_qli_c1 = !pb.batch.is_dummy && pb.short_c1_indices.is_none();
    let use_tbo = graph_mgr.should_use_tbo(b_cap, q_len, tp_size);
    let key = DecodeGraphKey {
        b_cap,
        q_len,
        has_c2,
        use_qli_c2,
        use_qli_c1,
        use_tbo,
    };

    // This choice remains fixed for the lifetime of the buffer and
    // all graph keys sharing its (b_cap, q_len) pair.
    let replicated = replicate_bucket(mode, key, sync.replicated_decode.load(Ordering::Acquire));
    // Allocate persistent fixed-address bucket buffers once per `(b_cap, q_len)`
    let buf_key = (b_cap, q_len);
    if !graph_mgr.bufs.contains_key(&buf_key) {
        let b = DecodeGraphBufs::new(
            ctx,
            b_cap,
            q_len,
            if replicated { 1 } else { tp_size },
            tc.head_dim,
            tc.hidden_size,
            weights.dspark.is_some(),
        )?;
        graph_mgr.bufs.insert(buf_key, b);
    }

    // Lockstep check across all local ranks: if ANY rank misses its graph cache, ALL local ranks
    // run Phase A (eager real step) + Phase B (symmetric AclGraph::capture) so HCCL never deadlocks!
    let my_need = !graph_mgr.graphs.contains_key(&key);
    {
        let mut f = sync.graph_capture_flags.lock().unwrap();
        f[local_rank] = my_need;
    }
    sync.barrier_all.wait();
    let any_need = force_graph_capture || sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
    sync.barrier_all.wait();

    let gbuf = graph_mgr.bufs.get_mut(&buf_key).unwrap();
    // Every worker has the same batch. Stage the live tokens and both
    // Engram inputs on each rank, including the ranks that held padding.
    let input_rank = if replicated { 0 } else { tp_rank };
    gbuf.upload_step_inputs(pb, input_rank, kv.max_seqs, key, ctx.stream)?;

    // Run the dynamic-seqlen metadata kernels EAGERLY into `gbuf.*` (< 0.1 ms total!)
    if key.use_tbo {
        let b_half = b_cap / 2;
        let bh_i = b_half as i64;
        let cu_half = gbuf.cu_seqlens_q_half.as_ref().unwrap().borrowed_view(&[bh_i + 1]);
        let swa_sl_0 = gbuf.swa_seq_lens.slice_dim0(0, bh_i);
        let c2_sl_0 = gbuf.c2_seq_lens.slice_dim0(0, bh_i);
        let c2_res_0 = gbuf.c2_residual.slice_dim0(0, bh_i);
        let max_swa_0 = gbuf.h_swa_seq_lens[..b_half]
            .iter()
            .copied()
            .max()
            .unwrap_or(ql as i32)
            .max(ql as i32) as i64;
        let max_c2_0 = gbuf.h_c2_seq_lens[..b_half]
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1) as i64;
        build_smla_qli_metadata(
            ctx,
            key,
            tc,
            n_local_heads,
            head_dim,
            bh_i,
            ql,
            max_swa_0,
            max_c2_0,
            &cu_half,
            &swa_sl_0,
            &c2_sl_0,
            &c2_res_0,
            &mut gbuf.smla_meta_swa,
            &mut gbuf.smla_meta_c2,
            &mut gbuf.smla_meta_c1,
            &mut gbuf.qli_meta_c2,
            &mut gbuf.qli_meta_c1_cand,
            &mut gbuf.qsli_meta_c1,
        )?;

        let swa_sl_1 = gbuf.swa_seq_lens.slice_dim0(bh_i, bh_i);
        let c2_sl_1 = gbuf.c2_seq_lens.slice_dim0(bh_i, bh_i);
        let c2_res_1 = gbuf.c2_residual.slice_dim0(bh_i, bh_i);
        let max_swa_1 = gbuf.h_swa_seq_lens[b_half..b_cap]
            .iter()
            .copied()
            .max()
            .unwrap_or(ql as i32)
            .max(ql as i32) as i64;
        let max_c2_1 = gbuf.h_c2_seq_lens[b_half..b_cap]
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1) as i64;
        build_smla_qli_metadata(
            ctx,
            key,
            tc,
            n_local_heads,
            head_dim,
            bh_i,
            ql,
            max_swa_1,
            max_c2_1,
            &cu_half,
            &swa_sl_1,
            &c2_sl_1,
            &c2_res_1,
            &mut gbuf.smla_meta_swa_mb1,
            &mut gbuf.smla_meta_c2_mb1,
            &mut gbuf.smla_meta_c1_mb1,
            &mut gbuf.qli_meta_c2_mb1,
            &mut gbuf.qli_meta_c1_cand_mb1,
            &mut gbuf.qsli_meta_c1_mb1,
        )?;
    } else {
        let max_swa_sl = pb.max_swa_seq_len.max(ql);
        let max_c2_sl = pb.max_c2_seq_len.max(1);
        build_smla_qli_metadata(
            ctx,
            key,
            tc,
            n_local_heads,
            head_dim,
            bc,
            ql,
            max_swa_sl,
            max_c2_sl,
            &gbuf.cu_seqlens_q,
            &gbuf.swa_seq_lens,
            &gbuf.c2_seq_lens,
            &gbuf.c2_residual,
            &mut gbuf.smla_meta_swa,
            &mut gbuf.smla_meta_c2,
            &mut gbuf.smla_meta_c1,
            &mut gbuf.qli_meta_c2,
            &mut gbuf.qli_meta_c1_cand,
            &mut gbuf.qsli_meta_c1,
        )?;
    }

    let m_out = pb.t;

    let first_logits;
    let logits = if !any_need {
        let capture = graph_mgr.graphs.get(&key).unwrap();
        capture.graph.replay(ctx)?;
        &capture.logits
    } else {
        // First hit runs the real step before recording a reusable graph.
        first_logits = if key.use_tbo {
            run_decode_graph_body_tbo(
                global_rank, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
            )?
        } else {
            run_decode_graph_body(
                replicated, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
            )?
        };
        &first_logits
    };
    if !pb.batch.is_dummy {
        gbuf.winners.buf.copy_to_host_async(&mut gbuf.h_winners[..m_out], ctx.stream)?;
    }
    ctx.sync()?;

    // Read real outputs (`0..pb.t`) straight from already-synced pinned buffers (ZERO post-sync D2H stall!)
    let (gv, greedy_ids) = if pb.batch.is_dummy {
        (
            vec![0.0f32; m_out],
            vec![weights.vocab_shard_start as i32; m_out],
        )
    } else {
        unpack_winners(&gbuf.h_winners[..m_out], weights.vocab_shard_start)
    };

    let full_logits = if !pb.batch.is_dummy
        && (pb.batch.return_top_logprobs > 0 || pb.batch.return_full_logits)
    {
        Some(read_shard_logits(logits, m_out)?)
    } else {
        None
    };

    if any_need {
        // Phase B: Symmetric local AclGraph capture (records kernels ONLY — does NOT re-execute or mutate KV!)
        sync.barrier_all.wait();
        let t_cap = Instant::now();
        let (graph, logits) = AclGraph::capture_with(ctx, |ctx| {
            if key.use_tbo {
                run_decode_graph_body_tbo(
                    global_rank, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
                )
            } else {
                run_decode_graph_body(
                    replicated, key, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
                )
            }
        })
        .with_context(|| format!("rank {global_rank} AclGraph capture {key:?}"))?;
        ctx.set_use_graph_arena(false);
        graph_mgr.graphs.insert(key, CapturedDecode { graph, logits });
        graph_mgr.workspace_gen = ctx.workspace_gen;
        sync.barrier_all.wait();
        if global_rank == 0 {
            tracing::info!(
                "Captured 40-layer AclGraph {:?} in {:.1}ms (total cached={}, replicated={replicated})",
                key,
                t_cap.elapsed().as_secs_f64() * 1000.0,
                graph_mgr.graphs.len()
            );
        }
    }

    {
        let mut g = sync.logit_shards.lock().unwrap();
        g[local_rank] = Some(LogitShardResult {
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
    local_rank: usize,
    global_rank: usize,
    local_dp_idx: usize,
    t_local_ep: usize,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ram_kv: &RamLongKvPool,
    ram_ws: &mut RamGatherWorkspace,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    pb: &PreparedDpBatch,
    sync: &SharedSync,
) -> Result<()> {
    let rank = global_rank;
    ctx.set_current()?;
    ctx.set_use_graph_arena(false);
    ctx.arena_reset_to(0);
    ctx.reset_eager_pinned();

    let tc = &cfg.text_config;
    let t = pb.t as i64;
    let b = pb.b as i64;
    let h = tc.hidden_size as i64; // 5120
    let hc = tc.hc_mult as i64; // 4
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(rank);
    let tl = t_local_ep as i64;
    let t_dp_pad = tl * (tp_size as i64);
    let t_ep = t_local_ep * mode.ep_size();
    let default_zerosync_max_t_ep = (mode.ep_size().saturating_mul(256)).clamp(ZEROSYNC_MOE_MAX_T_EP, 8192);
    let zerosync_max_t_ep = std::env::var("DSV41_ZEROSYNC_MAX_T_EP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_zerosync_max_t_ep);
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

    let token_ids_sp_dev = ctx.arena_from_slice_async(&[tl], DType::I32, &token_ids_sp_h)?;
    let engram_l1_sp_dev =
        ctx.arena_from_slice_async(&[tl, ENGRAM_OUT_DIM as i64], DType::BF16, &eng_l1_sp_h)?;
    let engram_l14_sp_dev =
        ctx.arena_from_slice_async(&[tl, ENGRAM_OUT_DIM as i64], DType::BF16, &eng_l14_sp_h)?;
    let engram_mask_sp_dev = ctx.arena_from_slice_async(&[tl, 1, 1], DType::F32, &eng_mask_sp_h)?;

    let positions_dev = ctx.arena_from_slice_async(&[t], DType::I32, &pb.batch.positions)?;
    let cu_seqlens_q_dev = ctx.arena_from_slice_async(&[b + 1], DType::I32, &pb.batch.cu_seqlens_q)?;
    let swa_seq_lens_dev = ctx.arena_from_slice_async(&[b], DType::I32, &pb.batch.seq_lens)?;
    let swa_bt_dev = ctx.arena_from_slice_async(
        &[b, pb.swa_bt_cols as i64],
        DType::I32,
        &pb.swa_bt_rect,
    )?;
    let swa_slots_dev = ctx.arena_from_slice_async(&[t, 1], DType::I32, &pb.swa_flat_slots)?;
    let c1_bt_dev = ctx.arena_from_slice_async(
        &[b, pb.c1_bt_cols as i64],
        DType::I32,
        &pb.c1_bt_rect,
    )?;
    let c1_slots_dev = ctx.arena_from_slice_async(&[t, 1], DType::I32, &pb.c1_flat_slots)?;

    let c2_seq_lens_dev = ctx.arena_from_slice_async(&[b], DType::I32, &pb.c2_seq_lens)?;
    let c2_residual_dev = ctx.arena_from_slice_async(&[b], DType::I32, &pb.c2_residual)?;
    let c2_bt_dev = ctx.arena_from_slice_async(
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
                Some(ctx.arena_from_slice_async(&[mp], DType::I32, &idx0_h)?),
                Some(ctx.arena_from_slice_async(&[mp], DType::I32, &idx1_h)?),
                Some(ctx.arena_from_slice_async(&[mp, 1], DType::I32, &slots_h)?),
                Some(ctx.arena_from_slice_async(&[mp], DType::I32, &rpos_h)?),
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
                Some(ctx.arena_from_slice_async(&[mc], DType::I32, &src_rows)?),
                Some(ctx.arena_from_slice_async(&[mc, 1], DType::I32, &dst_slots)?),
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
    let mut swa_neg_sin = ctx.arena_alloc(&[t, 1, 1, 64], DType::F32)?;
    ops::neg(ctx, &swa_sin, &mut swa_neg_sin)?;
    let yarn_cos = gather_rope(ctx, &rope.yarn_cos)?;
    let yarn_sin = gather_rope(ctx, &rope.yarn_sin)?;
    let mut yarn_neg_sin = ctx.arena_alloc(&[t, 1, 1, 64], DType::F32)?;
    ops::neg(ctx, &yarn_sin, &mut yarn_neg_sin)?;

    // Precompute SparseFlashMla metadata buffers ONCE per step (`24 cores * 9 = 216` i32s used -> `1024` has 4.7x headroom)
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
        Some(v) => Some(ctx.arena_from_slice_async(&[t, 1, 512], DType::I32, v)?),
        None => None,
    };
    let short_c1_dev = match &pb.short_c1_indices {
        Some(v) => Some(ctx.arena_from_slice_async(&[t, 1, 512], DType::I32, v)?),
        None => None,
    };

    // Upload `logit_token_indices` BEFORE `loop_mark` so ZERO host H2D inside 40 layers!
    let m_out = pb.batch.logit_token_indices.len() as i64;
    let sel_ids_host: Vec<i32> = pb.batch.logit_token_indices.iter().map(|&i| i as i32).collect();
    let sel_ids_dev = ctx.arena_from_slice_async(&[m_out], DType::I32, &sel_ids_host)?;

    // Sequence-parallel Embedding -> `[tl, 4, 5120]` + `pre_mix_sp` `[tl, 4]`
    let mut emb_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    ops::embedding(ctx, &weights.embed, &token_ids_sp_dev, &mut emb_sp)?;

    // Multimodal vision splice: replace `IMAGE_TOKEN_ID` rows owned by this TP rank with
    // precomputed BF16 embeddings from `VisionEncoder` via stream-ordered async D2D copies.
    if !pb.batch.vision_row_indices.is_empty() {
        let sp_lo = tp_rank * t_local_ep;
        let sp_hi = sp_lo + t_local_ep;
        let h_usize = h as usize;
        let mut local_u16: Vec<u16> = Vec::new();
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (k, &g_idx) in pb.batch.vision_row_indices.iter().enumerate() {
            if g_idx >= sp_lo && g_idx < sp_hi {
                let l_row = g_idx - sp_lo;
                let v_row = local_u16.len() / h_usize;
                let src_off = k * h_usize;
                local_u16.extend_from_slice(&pb.batch.vision_embeds_bf16[src_off..src_off + h_usize]);
                if let Some(last) = runs.last_mut() {
                    if last.0 + last.2 == l_row && last.1 + last.2 == v_row {
                        last.2 += 1;
                        continue;
                    }
                }
                runs.push((l_row, v_row, 1));
            }
        }
        if !runs.is_empty() {
            let n_vis = (local_u16.len() / h_usize) as i64;
            let vis_dev = ctx.arena_from_slice_async(&[n_vis, h], DType::BF16, &local_u16)?;
            let row_bytes = h_usize * 2;
            for (l_start, v_start, r_len) in runs {
                ops::copy_d2d_bytes_async(
                    ctx,
                    &mut emb_sp,
                    l_start * row_bytes,
                    &vis_dev,
                    v_start * row_bytes,
                    r_len * row_bytes,
                )?;
            }
        }
    }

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
    let mut pre_mix_sp = ctx.arena_from_slice_async(&[tl, hc], DType::F32, &pre_mix_init)?;
    let mut next_pre_sp = ctx.arena_alloc(&[tl, hc], DType::F32)?;

    // Persistent working buffers below `loop_mark`
    let mut x_in_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut x_norm_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let mut x_i8_sp = ctx.arena_alloc(&[tl, h], DType::I8)?;
    let mut x_sc_sp = ctx.arena_alloc(&[tl], DType::F32)?;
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
    let mut attn_out = ctx.arena_alloc(&[t, n_local_heads, head_dim], DType::BF16)?;
    let mut o_a_3d = ctx.arena_alloc(&[t, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?;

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
    let mut x_norm_ready = false;
    let batch_has_ram_c1 = ram_kv.is_enabled()
        && !pb.batch.is_dummy
        && pb
            .batch
            .c1_block_tables
            .iter()
            .any(|bt| bt.iter().any(|&bid| bid >= kv.num_c1_blocks as i32));
    let batch_has_ram_c2 = ram_kv.is_enabled()
        && !pb.batch.is_dummy
        && pb
            .batch
            .c2_block_tables
            .iter()
            .any(|bt| bt.iter().any(|&bid| bid >= kv.num_c2_blocks as i32));
    // Cached sparse-gather state reused across consecutive layers sharing the same `(src_slot, shared_topk_idx)`.
    // `Some((src_slot, total_unique, total_scratch_blocks, max_seq_scratch_blocks))` when valid.
    let mut cached_ram_gather: Option<(usize, usize, usize, usize)> = None;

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
            x_norm_ready = false;
        }

        if !x_norm_ready {
            ops::dsv41_fused_mhc_collapse_norm(
                ctx,
                &hidden_sp,
                &pre_mix_sp,
                &layer.attn_norm,
                &mut x_norm_sp,
                eps as f32,
            )?;
        }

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
            ops::dsv41_fused_kv_norm_rope_scatter(
                ac,
                &kv_raw,
                &layer.kv_norm,
                cos_cur,
                sin_cur,
                &swa_slots_dev,
                &mut kv.swa_kv[layer_idx],
                eps as f32,
            )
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

        // Overlap Attention `mhc_pre_sinkhorn_v2` on `aux_stream` concurrently with Compressor + QLI + SMLA + TP_RS!
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::mhc_pre_sinkhorn_v2(
                ac,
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
        })
        .with_context(|| format!("rank {rank} layer {layer_idx} attn mhc_pre"))?;

        if role.is_kv_source {
            run_compressor_eager(
                ctx,
                &x_norm,
                layer,
                rope,
                &yarn_cos,
                &yarn_sin,
                &c1_slots_dev,
                &pb.c1_flat_slots,
                &c2_idx,
                &pb.c2_pairs,
                kv,
                ram_kv,
                ram_ws,
                tp_rank,
                &sync.dp_tp_barriers[local_dp_idx],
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
                cached_ram_gather = None;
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
                        let iq_3d = iq_flat.borrowed_view(&[t, 32, 128]);
                        let mut iw_bf16 = ctx.arena_alloc(&[t, 32], DType::BF16)?;
                        ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                        if c2_qli_ratio == 2 {
                            // Fused QLI prep with 64-head zero-pad (`w=0` -> exact 0 contribution) for 910B1 `cmp_ratio=2` binary!
                            let mut iq_64 = ctx.arena_alloc(&[t, 64, 128], DType::I8)?;
                            let mut iq_sc_64 = ctx.arena_alloc(&[t, 64], DType::F16)?;
                            let mut iw_64 = ctx.arena_alloc(&[t, 64], DType::F16)?;
                            ops::dsv41_fused_qli_prep(
                                ctx,
                                &iq_3d,
                                &yarn_cos,
                                &yarn_sin,
                                &iw_bf16,
                                &mut iq_64,
                                &mut iq_sc_64,
                                &mut iw_64,
                                true,
                                idx_w_scale as f32,
                            )?;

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
                            let mut iq_i8 = ctx.arena_alloc(&[t, 32, 128], DType::I8)?;
                            let mut iq_sc_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                            let mut iw_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                            ops::dsv41_fused_qli_prep(
                                ctx,
                                &iq_3d,
                                &yarn_cos,
                                &yarn_sin,
                                &iw_bf16,
                                &mut iq_i8,
                                &mut iq_sc_f16,
                                &mut iw_f16,
                                false,
                                idx_w_scale as f32,
                            )?;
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
                    let iq_3d = iq_flat.borrowed_view(&[t, 32, 128]);
                    let mut iw_bf16 = ctx.arena_alloc(&[t, 32], DType::BF16)?;
                    ops::matmul(ctx, &x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

                    let mut iq_i8 = ctx.arena_alloc(&[t, 32, 128], DType::I8)?;
                    let mut iq_sc_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                    let mut iw_f16 = ctx.arena_alloc(&[t, 32], DType::F16)?;
                    ops::dsv41_fused_qli_prep(
                        ctx,
                        &iq_3d,
                        &yarn_cos,
                        &yarn_sin,
                        &iw_bf16,
                        &mut iq_i8,
                        &mut iq_sc_f16,
                        &mut iw_f16,
                        false,
                        idx_w_scale as f32,
                    )?;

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
                            &c1_bt_dev,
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
                        // Pass `None` for `candidate_block_len`: CANN 9.3.0 QSLI silently zeroes
                        // query rows at `seq_len >= 131,072` & `q_len > 1` when `Some(&shared_cand_len)`
                        // is provided, whereas `None` honors `-1` sentinels with 100% recall up to 1M!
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
                            &c1_bt_dev,
                            &qsli_meta_c1,
                            &shared_cand_blocks,
                            None,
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
            let use_ram_sparse_gather = if role.compress_ratio == 2 {
                batch_has_ram_c2
            } else {
                batch_has_ram_c1
            };
            if use_ram_sparse_gather {
                let (total_unique, total_scratch_blocks, max_seq_scratch_blocks) =
                    if let Some((_cs, tu, tsb, msb)) =
                        cached_ram_gather.filter(|&(cs, _, _, _)| cs == src_slot)
                    {
                        (tu, tsb, msb)
                    } else {
                        let topk_n = tc.index_topk;
                        let need_i32 = (t as usize) * topk_n;
                        if ram_ws.topk_host.len() != need_i32 {
                            ram_ws.topk_host.resize(need_i32, -1);
                        }
                        ctx.sync()?;
                        cmp_idx.buf.copy_to_host(&mut ram_ws.topk_host)?;
                        let (bt_ref, orig_sl_ref, orig_res_ref, num_hbm_b) =
                            if role.compress_ratio == 2 {
                                (
                                    &pb.batch.c2_block_tables,
                                    pb.c2_seq_lens.as_slice(),
                                    pb.c2_residual.as_slice(),
                                    kv.num_c2_blocks,
                                )
                            } else if pb.batch.c1_block_tables.len() == pb.b {
                                (
                                    &pb.batch.c1_block_tables,
                                    pb.batch.seq_lens.as_slice(),
                                    &[][..],
                                    kv.num_c1_blocks,
                                )
                            } else {
                                (
                                    &pb.batch.swa_block_tables,
                                    pb.batch.seq_lens.as_slice(),
                                    &[][..],
                                    kv.num_c1_blocks,
                                )
                            };
                        let plan = build_ram_gather_plan(
                            &ram_ws.topk_host,
                            topk_n,
                            &pb.batch.cu_seqlens_q,
                            &pb.batch.positions,
                            orig_sl_ref,
                            orig_res_ref,
                            bt_ref,
                            role.compress_ratio,
                            num_hbm_b,
                        );
                        if plan.total_unique > 0 {
                            let scratch_kv =
                                ram_ws.ensure_scratch_kv(ctx, plan.total_scratch_blocks)?;
                            let mut scratch_flat = scratch_kv.borrowed_view(&[
                                (plan.total_scratch_blocks * KV_BLOCK_SIZE) as i64,
                                head_dim,
                            ]);
                            let n_ram = plan.ram_coords.len();
                            let n_hbm = plan.hbm_flat_rows.len();
                            if n_ram > 0 {
                                let nbytes = n_ram * LONG_KV_ROW_BYTES;
                                let pinned = ram_ws.ensure_pinned(nbytes)?;
                                ram_kv.gather_rows_into_bytes(
                                    src_slot,
                                    &plan.ram_coords,
                                    &mut pinned.as_mut_slice()[..nbytes],
                                );
                                if plan.ram_dst_contiguous {
                                    // Zero-scatter fast path (pure-RAM single-seq or contiguous block 0!)
                                    scratch_flat
                                        .slice_dim0(0, n_ram as i64)
                                        .buf
                                        .copy_from_host_async(
                                            &pinned.as_slice()[..nbytes],
                                            ctx.stream,
                                        )?;
                                } else {
                                    let ram_stage = ctx.arena_alloc(&[n_ram as i64, head_dim], DType::BF16)?;
                                    ram_stage.buf.copy_from_host_async(
                                        &pinned.as_slice()[..nbytes],
                                        ctx.stream,
                                    )?;
                                    let dst_ids_dev = ctx.arena_from_slice_async(
                                        &[n_ram as i64, 1],
                                        DType::I32,
                                        &plan.ram_dst_rows,
                                    )?;
                                    ops::scatter_nd_update(
                                        ctx,
                                        &mut scratch_flat,
                                        &dst_ids_dev,
                                        &ram_stage,
                                    )?;
                                }
                            }
                            if n_hbm > 0 {
                                let hbm_ids_dev = ctx.arena_from_slice_async(
                                    &[n_hbm as i64],
                                    DType::I32,
                                    &plan.hbm_flat_rows,
                                )?;
                                let flat_hbm_kv = kv.long_kv[src_slot].borrowed_view(&[
                                    (num_hbm_b * KV_BLOCK_SIZE) as i64,
                                    head_dim,
                                ]);
                                let mut hbm_gathered =
                                    ctx.arena_alloc(&[n_hbm as i64, head_dim], DType::BF16)?;
                                ops::index_select(
                                    ctx,
                                    &flat_hbm_kv,
                                    0,
                                    &hbm_ids_dev,
                                    &mut hbm_gathered,
                                )?;
                                let dst_ids_dev = ctx.arena_from_slice_async(
                                    &[n_hbm as i64, 1],
                                    DType::I32,
                                    &plan.hbm_dst_rows,
                                )?;
                                ops::scatter_nd_update(
                                    ctx,
                                    &mut scratch_flat,
                                    &dst_ids_dev,
                                    &hbm_gathered,
                                )?;
                            }
                            let remapped_dev = ram_ws.ensure_remapped_topk(ctx, t as usize, topk_n)?;
                            remapped_dev.buf.copy_from_host(&plan.remapped_topk)?;

                            let scratch_bt = ram_ws.ensure_scratch_bt(
                                ctx,
                                pb.b,
                                plan.max_seq_scratch_blocks,
                            )?;
                            scratch_bt.buf.copy_from_host(&plan.scratch_bt_rect)?;

                            let sl_vec: Vec<i32> =
                                plan.seq_scratch_lens.iter().map(|&v| v.max(1)).collect();
                            let scratch_sl = ram_ws.ensure_scratch_sl(ctx, pb.b)?;
                            scratch_sl.buf.copy_from_host(&sl_vec)?;

                            let scratch_res = if role.compress_ratio == 2 {
                                let r_dev = ram_ws.ensure_scratch_res(ctx, pb.b)?;
                                r_dev.buf.copy_from_host(&plan.scratch_cmp_residual)?;
                                Some(r_dev)
                            } else {
                                None
                            };
                            let mut smla_meta_ram = ram_ws.ensure_smla_meta(ctx)?;
                            ops::zero_tensor(ctx, &mut smla_meta_ram)?;
                            ops::sparse_flash_mla_metadata(
                                ctx,
                                &cu_seqlens_q_dev,
                                &swa_seq_lens_dev,
                                Some(&scratch_sl),
                                scratch_res.as_ref(),
                                n_local_heads,
                                head_dim,
                                b,
                                pb.max_q_len,
                                pb.max_swa_seq_len,
                                (plan.max_seq_unique.max(1)) as i64,
                                tc.index_topk as i64,
                                role.compress_ratio as i64,
                                4,
                                3,
                                127,
                                0,
                                true,
                                &mut smla_meta_ram,
                            )?;
                        }
                        cached_ram_gather = Some((
                            src_slot,
                            plan.total_unique,
                            plan.total_scratch_blocks,
                            plan.max_seq_scratch_blocks,
                        ));
                        (
                            plan.total_unique,
                            plan.total_scratch_blocks,
                            plan.max_seq_scratch_blocks,
                        )
                    };

                if total_unique == 0 {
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
                } else {
                    let scratch_kv = ram_ws.ensure_scratch_kv(ctx, total_scratch_blocks)?;
                    let remapped_dev = ram_ws.ensure_remapped_topk(ctx, t as usize, tc.index_topk)?;
                    let scratch_bt = ram_ws.ensure_scratch_bt(ctx, pb.b, max_seq_scratch_blocks)?;
                    let scratch_sl = ram_ws.ensure_scratch_sl(ctx, pb.b)?;
                    let scratch_res = if role.compress_ratio == 2 {
                        Some(ram_ws.ensure_scratch_res(ctx, pb.b)?)
                    } else {
                        None
                    };
                    let smla_meta_ram = ram_ws.ensure_smla_meta(ctx)?;
                    ops::sparse_flash_mla(
                        ctx,
                        &q_3d,
                        &kv.swa_kv[layer_idx],
                        Some(&scratch_kv),
                        Some(&remapped_dev),
                        &swa_bt_dev,
                        Some(&scratch_bt),
                        &cu_seqlens_q_dev,
                        &swa_seq_lens_dev,
                        Some(&scratch_sl),
                        scratch_res.as_ref(),
                        &layer.attn_sink,
                        &smla_meta_ram,
                        softmax_scale,
                        role.compress_ratio as i64,
                        4,
                        3,
                        127,
                        0,
                        &mut attn_out,
                    )
                }
            } else {
                let (cmp_bt, cmp_sl, cmp_res_opt, meta_t) = if role.compress_ratio == 2 {
                    (&c2_bt_dev, &c2_seq_lens_dev, Some(&c2_residual_dev), &smla_meta_c2)
                } else {
                    (&c1_bt_dev, &swa_seq_lens_dev, None, &smla_meta_c1)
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
            }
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

        ctx.join_aux()?;
        ops::dsv41_fused_mhc_post_collapse_norm(
            ctx,
            &hidden_sp,
            &h_res_sp,
            &o_b_sp,
            &h_post_sp,
            &next_pre_sp,
            &layer.ffn_norm,
            &mut hidden_next_sp,
            &mut x_norm_sp,
            Some((&mut x_i8_sp, &mut x_sc_sp)),
            eps as f32,
        )
        .with_context(|| format!("rank {rank} layer {layer_idx} attn fused mhc_post_collapse_norm"))?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        // All attention scratch has been consumed on ctx.stream, including
        // the temporary gather indices. Persistent gather data lives in ram_ws.
        ctx.arena_reset_to(loop_mark);
        let pre_ffn = |ac: &mut DeviceCtx| {
            ops::mhc_pre_sinkhorn_v2(
                ac,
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
        };
        if use_zerosync_moe {
            let shared = run_moe_ep_zerosync(
                ctx,
                &x_norm_sp,
                &x_i8_sp,
                &x_sc_sp,
                layer,
                ep_comm,
                (mode.dp_size() == 1 && mode.ep_size() == tp_size).then_some(t),
                None,
                false,
                tc.n_routed_experts,
                tc.num_experts_per_tok,
                tc.routed_scaling_factor as f32,
                &mut ffn_out_sp,
                pre_ffn,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} moe_zerosync"))?;
            ops::inplace_add(ctx, &mut ffn_out_sp, &shared, 1.0)?;
        } else {
            run_moe_ep_alltoallv(
                ctx,
                fallback_bufs.as_mut().unwrap(),
                &x_norm_sp,
                &x_i8_sp,
                &x_sc_sp,
                layer,
                ep_comm,
                tc.n_routed_experts,
                tc.num_experts_per_tok,
                tc.routed_scaling_factor as f32,
                &mut ffn_out_sp,
                pre_ffn,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} moe_alltoallv"))?;
        }

        if layer_idx + 1 < weights.layers.len() {
            if weights.layers[layer_idx + 1].role.engram_slot.is_some() {
                let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
                ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &ffn_out_sp, &h_post_sp, &mut hidden_next_sp)
                    .with_context(|| format!("rank {rank} layer {layer_idx} ffn mhc_post"))?;
                x_norm_ready = false;
            } else {
                ops::dsv41_fused_mhc_post_collapse_norm(
                    ctx,
                    &hidden_sp,
                    &h_res_sp,
                    &ffn_out_sp,
                    &h_post_sp,
                    &next_pre_sp,
                    &weights.layers[layer_idx + 1].attn_norm,
                    &mut hidden_next_sp,
                    &mut x_norm_sp,
                    None,
                    eps as f32,
                )
                .with_context(|| format!("rank {rank} layer {layer_idx} ffn fused mhc_post_collapse_norm"))?;
                x_norm_ready = true;
            }
        } else {
            ops::dsv41_fused_mhc_post_collapse_norm(
                ctx,
                &hidden_sp,
                &h_res_sp,
                &ffn_out_sp,
                &h_post_sp,
                &next_pre_sp,
                &weights.norm,
                &mut hidden_next_sp,
                &mut x_norm_sp,
                None,
                eps as f32,
            )
            .with_context(|| format!("rank {rank} layer {layer_idx} final fused mhc_post_collapse_norm"))?;
            x_norm_ready = true;
        }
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

    // 4. Final Delayed mHC Collapse + Final RMSNorm already produced in `x_norm_sp` by Layer 39's fused mHC post!
    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    tp_comm.all_gather(
        x_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm_full = y_norm_pad.borrowed_view(&[t, h]);
    let mut y_norm = ctx.arena_alloc(&[m_out, h], DType::BF16)?;
    ops::index_select(ctx, &y_norm_full, 0, &sel_ids_dev, &mut y_norm)?;

    // Vocab-parallel head and local top-1.
    let v_len = weights.vocab_shard_len as i64;
    let mut logits_bf16 = ctx.arena_alloc(&[m_out, v_len], DType::BF16)?;
    let mut winners = ctx.arena_alloc(&[m_out, 2], DType::I32)?;
    ops::matmul(ctx, &y_norm, &weights.head_nz, &mut logits_bf16)?;
    ops::top1_bf16(ctx, &logits_bf16, &mut winners)?;
    ctx.sync()?;

    let mut host = vec![[0i32; 2]; m_out as usize];
    winners.buf.copy_to_host(&mut host)?;
    let (gv, greedy_ids) = unpack_winners(&host, weights.vocab_shard_start);
    let full_logits = if pb.batch.return_top_logprobs > 0 || pb.batch.return_full_logits {
        Some(read_shard_logits(&logits_bf16, m_out as usize)?)
    } else {
        None
    };

    ctx.arena_reset_to(0);

    {
        let mut g = sync.logit_shards.lock().unwrap();
        g[local_rank] = Some(LogitShardResult {
            vocab_start: weights.vocab_shard_start,
            vocab_len: weights.vocab_shard_len,
            greedy_vals: gv,
            greedy_ids,
            full_logits,
        });
    }

    Ok(())
}

#[cfg(test)]
mod lm_head_tests {
    #[test]
    fn unpack_winners_preserves_negative_zero_and_shard_indices() {
        let pairs = [[i32::MIN, 0], [(-9.5f32).to_bits() as i32, 32319]];
        let (scores, ids) = super::unpack_winners(&pairs, 32320);
        assert_eq!(scores[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(scores[1], -9.5);
        assert_eq!(ids, [32320, 64639]);
    }
}

#[cfg(test)]
mod padding_count_tests {
    use super::*;

    #[test]
    fn replicated_rows_follow_the_bucket_and_match_the_live_prefix() {
        for &cap in &DECODE_BUCKETS {
            for q_len in 1..=6 {
                let rows = cap * q_len;
                let key = DecodeGraphKey {
                    b_cap: cap,
                    q_len,
                    has_c2: true,
                    use_qli_c2: false,
                    use_qli_c1: false,
                    use_tbo: false,
                };
                let perf = ParallelPlan::perf();
                assert!(!replicate_bucket(perf, key, false));
                assert!(!replicate_bucket(ParallelPlan::throughput(), key, true));
                assert!(!replicate_bucket(perf, DecodeGraphKey { use_tbo: true, ..key }, true));
                assert_eq!(replicate_bucket(perf, key, true), rows <= 3);
                if !replicate_bucket(perf, key, true) {
                    continue;
                }
                let min = DECODE_BUCKETS.iter().copied().take_while(|&b| b < cap).last().unwrap_or(0) + 1;
                for b in min..=cap {
                    let live = b * q_len;
                    let [n, _] = local_live_counts(live, rows, rows, 0, false);
                    assert_eq!(n as usize, live);
                    if live < rows {
                        assert!(needs_padding_count(key, 1, 8, 0, rows, 0));
                    }
                }
            }
        }
    }

    #[test]
    fn local_counts_cover_every_bucket_and_dummy_replica() {
        for tp in [4, 8] {
            for (i, &cap) in DECODE_BUCKETS.iter().enumerate() {
                let minimum = if tp == 4 {
                    0
                } else if i == 0 {
                    1
                } else {
                    DECODE_BUCKETS[i - 1] + 1
                };
                for q in 1..=6 {
                    let t = cap * q;
                    let rows = t.div_ceil(tp);
                    for tbo in [false, true] {
                        if tbo && (cap % 2 != 0 || (t / 2) % tp != 0) {
                            continue;
                        }
                        let key = DecodeGraphKey {
                            b_cap: cap,
                            q_len: q,
                            has_c2: true,
                            use_qli_c2: false,
                            use_qli_c1: false,
                            use_tbo: tbo,
                        };
                        let parts = if tbo { 2 } else { 1 };
                        let local = rows / parts;
                        for b in minimum..=cap {
                            let mut total = 0;
                            for rank in 0..tp {
                                let counts = local_live_counts(b * q, t, rows, rank, tbo);
                                for (half, &n) in counts.iter().enumerate().take(parts) {
                                    let start = half * (t / parts) + rank * local;
                                    let actual =
                                        (start..start + local).filter(|&p| p < b * q).count();
                                    assert_eq!(n as usize, actual);
                                    total += actual;
                                    if actual < local && (tp < 8 || rows != 1 || rank < t) {
                                        assert!(needs_padding_count(
                                            key,
                                            8 / tp,
                                            8,
                                            rank,
                                            local,
                                            half
                                        ));
                                    }
                                    assert!(!needs_padding_count(key, 2, 16, rank, local, half));
                                }
                            }
                            assert_eq!(total, b * q);
                        }
                    }
                }
            }
        }
    }
}
