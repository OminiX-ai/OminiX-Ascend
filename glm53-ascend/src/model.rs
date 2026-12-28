//! Full 78-layer GLM-5.3 (`GlmMoeDsaForCausalLM`) + Layer 78 Recursive MTP Engine
//! for single-node 8× and multi-node 2×8× (RoCE HCCL) Huawei Ascend 910B1 (`CANN 9.3.0`, zero Python, zero `llama.cpp`).
//!
//! Features:
//! - Four parallelism modes:
//!   - Single-node 8×910B1: `Perf` (`DP1/TP8/EP8`) & `Throughput` (`DP2/TP4/EP8`).
//!   - Multi-node 2×8×910B1 RoCE HCCL: `ClusterPerf` (`DP1/TP16/EP16`, >350K KV pool)
//!     & `ClusterThroughput` (`DP2/TP8/EP16`, intra-node HCCS TP8 per DP replica + cross-node RoCE EP16).
//! - Lossless Group-128 W4A16 routed experts (`aclnnGroupedMatmulV5`) + W8A8 `FRACTAL_NZ` dense/attention/shared.
//! - Absorbed MLA (`H=64, D_nope=512, D_rope=64`) with `aclnnSparseFlashAttention(attentionMode=2)`
//!   and 21-layer IndexShare DSA (`aclnnQuantLightningIndexerV3`, zero QLI overhead when `S <= 2048`).
//! - Full 78-layer `AclGraph` (`aclmdlRI`) decode/verify capture + Layer 78 recursive MTP `K=1..3` draft graphs.
//! - `aux_stream` compute/memory overlap for KV+Indexer K scatter AND TP-sharded shared experts.

use crate::cann::{ops, AclGraph, AclRuntime, DType, DeviceCtx, HcclHandle, PinnedBuf, Tensor};
use crate::cluster::{ClusterMaster, ClusterStepCmd, ClusterStepResp, ClusterWorker, ModelFingerprint};
use crate::config::{ClusterConfig, Glm53Config, ParallelMode};
use crate::kv_cache::{KvCachePool, KV_BLOCK_SIZE};
use crate::rope::RopeTables;
use crate::safetensors::SafeTensorsStore;
use crate::weights::{LayerFfnWeights, LayerWeights, RankWeights, W8A8Linear};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

pub const DECODE_BUCKETS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
pub const BT_COLS_BUCKETS: [usize; 7] = [16, 32, 64, 128, 256, 512, 1024];

#[inline]
pub fn pick_decode_bucket(b: usize) -> usize {
    for &cap in &DECODE_BUCKETS {
        if b <= cap {
            return cap;
        }
    }
    ((b + 31) / 32) * 32
}

#[inline]
pub fn pick_bt_cols_bucket(cols: usize) -> usize {
    for &cap in &BT_COLS_BUCKETS {
        if cols <= cap {
            return cap;
        }
    }
    ((cols + 127) / 128) * 128
}

#[inline]
fn pad_dp_tokens(max_t_dp: usize, mode: ParallelMode) -> usize {
    let align = if mode.uses_ep_allgather() {
        mode.tp_size()
    } else {
        4
    };
    ((max_t_dp + align - 1) / align) * align
}

/// One sequence's input slice for a batched Prefill call.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefillSeqInput {
    pub token_ids: Vec<i32>,
    pub start_pos: usize,
    pub block_table: Vec<i32>,
    /// If true, also return the last token's pre-norm hidden state `[6144]` BF16 (for MTP!).
    pub want_hidden: bool,
    /// If true, return full `[vocab_size]` F32 logits for temperature sampling.
    pub want_logits: bool,
    /// For non-final prefill chunks (`start_pos + len < full_prompt.len()`), the next prompt token
    /// `prompt[start_pos + len]` so Layer 78 MTP KV stays 100% contiguous across chunk boundaries!
    pub next_token_hint: Option<i32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefillSeqOutput {
    pub greedy_token: i32,
    pub greedy_logit: f32,
    /// Full `[vocab_size]` F32 logits (populated only when `want_logits == true`).
    pub logits: Option<Vec<f32>>,
    /// Pre-norm hidden states `[L, 6144]` BF16 (u16 bits) when `want_hidden == true` (only last token `[6144]` or full prompt).
    pub last_hidden_bf16: Option<Vec<u16>>,
}

/// One sequence's decode/verify input (`q_len = 1` for K=0, `q_len = 1 + K` for MTP verify).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecodeSeqInput {
    pub token_ids: Vec<i32>, // length == q_len
    pub start_pos: usize,    // position of token_ids[0]
    pub block_table: Vec<i32>,
    pub want_logits: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecodeSeqOutput {
    /// Greedy token per query position (`len == q_len`)
    pub greedy_tokens: Vec<i32>,
    pub greedy_logits: Vec<f32>,
    /// Optional `[q_len, vocab_size]` F32 logits when `want_logits == true`
    pub logits: Option<Vec<Vec<f32>>>,
}

/// One sequence's input to Layer 78 MTP draft step.
#[derive(Clone, Debug)]
pub struct MtpDraftSeqInput {
    /// Token IDs to pair with hidden states (`len == q_len`, e.g. `1` for recursive draft or `m+1` for verify sync)
    pub token_ids: Vec<i32>,
    /// RoPE/KV cache position of `token_ids[0]`
    pub start_pos: usize,
    pub block_table: Vec<i32>,
    /// Which rows in the previous target/MTP hidden cache to gather (per sequence index `seq_slot`)
    /// `hidden_source`: `0` = from `target_last_hidden[batch_idx, sub_idx]`, `1` = from `mtp_last_hidden[batch_idx]`
    pub use_mtp_prev_hidden: bool,
    pub target_sub_offset: usize,
}

#[derive(Clone, Debug)]
pub struct MtpDraftOutput {
    pub draft_tokens: Vec<i32>, // 1 drafted next token per sequence (for the last query pos of each seq)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpConfig {
    /// Offset of MTP RoPE/KV position relative to target hidden state position (`0` or `1`).
    pub pos_offset: usize,
    /// Feed post-`model.norm` target hidden states (`x_norm`) instead of pre-norm `hidden`.
    pub target_post_norm: bool,
    /// Recycle post-`shared_head.norm` MTP hidden states instead of pre-norm MTP `hidden` on recursive steps `j >= 1`.
    pub mtp_post_norm: bool,
    /// Swap `[enorm(embed), hnorm(hidden)]` -> `[hnorm(hidden), enorm(embed)]` before `eh_proj`.
    pub swap_eh: bool,
    /// Zero out `inputs_embeds` at `pos == 0` (matches vLLM `deepseek_mtp.py`).
    pub zero_pos0_embed: bool,
}

impl Default for MtpConfig {
    fn default() -> Self {
        let pos_offset = std::env::var("GLM53_MTP_POS_OFFSET")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        // Empirically verified on live 8x910B1 GLM-5.3 (753B):
        // target_post_norm=true + mtp_post_norm=true + zero_pos0_embed=true jumps MTP acceptance
        // from 1.79 -> 3.23 tok/step (d1=95.0%, d2=72.5%, d3=55.0%) with 100% byte-exact parity!
        let target_post_norm = std::env::var("GLM53_MTP_TARGET_POST_NORM")
            .map(|v| v != "0")
            .unwrap_or(true);
        let mtp_post_norm = std::env::var("GLM53_MTP_POST_NORM")
            .map(|v| v != "0")
            .unwrap_or(true);
        let swap_eh = std::env::var("GLM53_MTP_SWAP_EH")
            .map(|v| v == "1")
            .unwrap_or(false);
        let zero_pos0_embed = std::env::var("GLM53_MTP_ZERO_POS0")
            .map(|v| v != "0")
            .unwrap_or(true);
        Self {
            pos_offset,
            target_post_norm,
            mtp_post_norm,
            swap_eh,
            zero_pos0_embed,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MoeAmaxStats {
    pub exp_x_max: f32,
    pub gmm1_max: f32,
    pub sw_out_max: f32,
    pub gmm2_max: f32,
}

#[derive(Clone, Debug, Default)]
pub struct StepProfile {
    pub total_ms: f64,
    pub embed_ms: f64,
    pub attn_qkv_ms: f64,
    pub attn_sfa_ms: f64,
    pub attn_qli_ms: f64,
    pub attn_o_hccl_ms: f64,
    pub dense_ffn_ms: f64,
    pub moe_router_ms: f64,
    pub moe_gmm1_ms: f64,
    pub moe_swiglu_ms: f64,
    pub moe_gmm2_ms: f64,
    pub moe_comm_shared_ms: f64,
    pub lm_head_ms: f64,
    pub probe_amax: bool,
    pub moe_amax: MoeAmaxStats,
}

fn float16_tensor_amax_first_rows(ctx: &DeviceCtx, t: &Tensor, n_rows: usize) -> Result<f32> {
    if n_rows == 0 {
        return Ok(0.0);
    }
    ctx.sync()?;
    let cols = t.shape[1] as usize;
    let mut raw = vec![0u16; n_rows * cols];
    let sub = t.slice_dim0(0, n_rows as i64);
    sub.buf.copy_to_host(&mut raw)?;
    let is_f16 = t.dtype == DType::F16;
    let mut m = 0.0f32;
    for &bits in &raw {
        let v = if is_f16 {
            half::f16::from_bits(bits).to_f32().abs()
        } else {
            half::bf16::from_bits(bits).to_f32().abs()
        };
        if v.is_finite() && v > m {
            m = v;
        }
    }
    Ok(m)
}

enum WorkerCmd {
    Prefill {
        /// Per DP group (`len == mode.dp_size()`)
        dp_batches: Vec<Vec<PrefillSeqInput>>,
        /// If true, store per-seq last hidden state `[B, 6144]` in worker `target_hidden_cache` for immediate MTP!
        save_hidden_for_mtp: bool,
        reply: Option<mpsc::Sender<Result<Vec<Vec<PrefillSeqOutput>>>>>,
    },
    DecodeStep {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        /// If true, keep `[B_cap, q_len, 6144]` target pre-norm hidden states in worker for MTP!
        save_hidden_for_mtp: bool,
        reply: Option<mpsc::Sender<Result<Vec<Vec<DecodeSeqOutput>>>>>,
    },
    MtpSyncAndDraft {
        /// For each DP group: per sequence `(seq_batch_idx_in_prev_step, accepted_tokens, start_pos_of_first_pair, block_table, k_draft)`
        /// Runs Layer 78 MTP over the verified `(h_target, v_tok)` pairs to sync MTP KV cache & produce `d_1`,
        /// then runs `k_draft - 1` recursive single-token MTP steps to produce `d_2 .. d_k`!
        dp_seqs: Vec<Vec<MtpSeqSpec>>,
        k_draft: usize,
        reply: Option<mpsc::Sender<Result<Vec<Vec<Vec<i32>>>>>>,
    },
    ProfileDecode {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        reply: Option<mpsc::Sender<Result<StepProfile>>>,
    },
    SetMtpConfig {
        cfg: MtpConfig,
        reply: Option<mpsc::Sender<Result<()>>>,
    },
    SetDisableGraph {
        disable: bool,
        reply: Option<mpsc::Sender<Result<()>>>,
    },
    ProbeMoeAmax {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        reply: Option<mpsc::Sender<Result<MoeAmaxStats>>>,
    },
    Shutdown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MtpSeqSpec {
    /// Index of this sequence in the immediately preceding `Prefill` or `DecodeStep` batch
    pub prev_batch_idx: usize,
    /// Verified next tokens paired with the target hidden states (`len = m + 1`, where `m` is # accepted drafts).
    /// E.g., after Prefill: `[sampled_first_tok]` paired with `h_{L-1}` at `mtp_start_pos = L - 1` (or `L` with `mtp_pos_offset`).
    /// After Decode verify with `m` accepted: `[v_1, ..., v_{m+1}]` paired with `[h_0, ..., h_m]`.
    pub next_tokens: Vec<i32>,
    /// Starting position for the first `(h, next_token)` pair in MTP KV cache
    pub mtp_start_pos: usize,
    pub block_table: Vec<i32>,
}

// =============================================================================
// Core Layer Forward Helpers
// =============================================================================

#[inline]
fn w8a8_linear(
    ctx: &mut DeviceCtx,
    x_i8: &Tensor,
    x_sc: &Tensor,
    w: &W8A8Linear,
    out: &mut Tensor,
) -> Result<()> {
    ops::quant_matmul_w8a8(ctx, x_i8, &w.weight_nz, x_sc, &w.weight_scale, out)
}

/// Map global token IDs into TP-local vocab shard IDs (`vocab_shard_len` = zero row for out-of-shard tokens).
#[inline]
fn map_local_embed_ids(ids: &[i32], shard_start: usize, shard_len: usize) -> Vec<i32> {
    let start = shard_start as i32;
    let end = (shard_start + shard_len) as i32;
    let zero_row = shard_len as i32;
    ids.iter()
        .map(|&id| if id >= start && id < end { id - start } else { zero_row })
        .collect()
}

/// Compute slot IDs (`block_table[pos / 128] * 128 + pos % 128`) for a sequence of positions.
#[inline]
fn compute_slots(start_pos: usize, len: usize, block_table: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let pos = start_pos + i;
        let blk = block_table[pos / KV_BLOCK_SIZE];
        out.push(blk * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32);
    }
    out
}

/// Execute ONE complete GLM-5.3 transformer layer (`l in 0..78` OR Layer 78 MTP) on `ctx.stream` + `ctx.aux_stream`.
///
/// Precondition: `hidden [T, 6144]` holds residual; `x_norm [T, 6144]`, `x_i8 [T, 6144]`, `x_sc [T]` hold
/// `RMSNorm(hidden, layer.input_layernorm)` + INT8 dynamic quant!
/// Postcondition: `hidden` updated with Attention + FFN residuals; `x_norm` (+ optional `x_i8, x_sc`) updated
/// with `RMSNorm(hidden, next_norm_gamma)`!
#[allow(clippy::too_many_arguments)]
fn run_layer_forward(
    ctx: &mut DeviceCtx,
    layer: &LayerWeights,
    cfg: &Glm53Config,
    mode: ParallelMode,
    global_rank: usize,
    tp_rank: usize,
    tp_comm: &HcclHandle,
    ep_comm: &HcclHandle,
    kv_nope_cache: &mut Tensor,
    kv_rope_cache: &mut Tensor,
    idx_k_cache: Option<(&mut Tensor, &mut Tensor)>,
    cos32: &Tensor,
    sin32: &Tensor,
    slots: &Tensor,
    block_table: &Tensor,
    cu_q_sfa: &Tensor,
    cu_q_qli: &Tensor,
    seq_kv: &Tensor,
    max_seq_q: i64,
    need_sparse: bool,
    sparse_indices_buf: &mut Tensor,
    qli_meta: Option<&Tensor>,
    hidden: &mut Tensor,
    x_norm: &mut Tensor,
    x_i8: &mut Tensor,
    x_sc: &mut Tensor,
    next_norm_gamma: &Tensor,
    next_do_quant: bool,
    t_dp_pad: usize,
    mut prof: Option<&mut StepProfile>,
) -> Result<()> {
    let t = hidden.shape[0];
    let h = cfg.hidden_size as i64; // 6144
    let q_lora = cfg.q_lora_rank as i64; // 2048
    let kv_lora = cfg.kv_lora_rank as i64; // 512
    let qk_nope = cfg.qk_nope_head_dim as i64; // 192
    let qk_rope = cfg.qk_rope_head_dim as i64; // 64
    let v_dim = cfg.v_head_dim as i64; // 256
    let h_local = (cfg.num_attention_heads / mode.tp_size()) as i64;
    let eps = cfg.rms_norm_eps as f32;
    let softmax_scale = cfg.softmax_scale(); // 0.0625

    let mark = ctx.arena_mark();
    let do_prof = prof.is_some();
    let mut attn_proj = ctx.arena_alloc(&[t, h], DType::BF16)?;
    let attn_scratch = ctx.arena_mark();

    // =========================================================================
    // 1. MLA Attention + IndexShare DSA (KV + Indexer K overlapped on aux_stream!)
    // =========================================================================
    let t_qkv = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };

    // Pre-allocate aux_stream scratch BEFORE forking (disjoint HBM addresses)
    let mut kv_raw = ctx.arena_alloc(&[t, kv_lora + qk_rope], DType::BF16)?;
    let mut idx_wk_out = if layer.indexer.is_some() {
        Some(ctx.arena_alloc(&[t, cfg.index_head_dim as i64], DType::BF16)?)
    } else {
        None
    };

    ctx.fork_aux()?;
    ctx.with_aux_stream(|aux| {
        w8a8_linear(aux, x_i8, x_sc, &layer.kv_a_proj, &mut kv_raw)?;
        ops::glm53_fused_kv_norm_rope_scatter(
            aux,
            &kv_raw,
            &layer.kv_a_layernorm,
            cos32,
            sin32,
            slots,
            kv_nope_cache,
            kv_rope_cache,
            eps,
        )?;
        if let (Some(idx_w), Some((ik_cache, ik_sc_cache)), Some(ref mut wk_buf)) =
            (layer.indexer.as_ref(), idx_k_cache, idx_wk_out.as_mut())
        {
            w8a8_linear(aux, x_i8, x_sc, &idx_w.wk, wk_buf)?;
            ops::glm53_fused_qli_k_norm_rope_scatter(
                aux,
                wk_buf,
                &idx_w.k_norm_w,
                &idx_w.k_norm_b,
                cos32,
                sin32,
                slots,
                ik_cache,
                ik_sc_cache,
                1e-6,
            )?;
        }
        Ok(())
    })?;

    // Main stream: Q LoRA -> RMSNorm+I8 -> Q_B -> K4 split/RoPE -> absorbed Q_nope [T, H_local, 512]
    let mut q_a = ctx.arena_alloc(&[t, q_lora], DType::BF16)?;
    w8a8_linear(ctx, x_i8, x_sc, &layer.q_a_proj, &mut q_a)?;

    let mut q_a_norm = ctx.arena_alloc(&[t, q_lora], DType::BF16)?;
    let mut q_a_i8 = ctx.arena_alloc(&[t, q_lora], DType::I8)?;
    let mut q_a_sc = ctx.arena_alloc(&[t], DType::F32)?;
    ops::glm53_fused_rms_norm_bf16_i8(
        ctx,
        &q_a,
        &layer.q_a_layernorm,
        &mut q_a_norm,
        Some((&mut q_a_i8, &mut q_a_sc)),
        eps,
    )?;

    let mut q_raw_2d = ctx.arena_alloc(&[t, h_local * (qk_nope + qk_rope)], DType::BF16)?;
    w8a8_linear(ctx, &q_a_i8, &q_a_sc, &layer.q_b_proj, &mut q_raw_2d)?;

    let mut q_nope_htd = ctx.arena_alloc(&[h_local, t, qk_nope], DType::BF16)?;
    let mut q_rope_thd = ctx.arena_alloc(&[t, h_local, qk_rope], DType::BF16)?;
    let q_raw_3d = q_raw_2d.borrowed_view(&[t, h_local, qk_nope + qk_rope]);
    ops::glm53_fused_q_split_rope(
        ctx,
        &q_raw_3d,
        cos32,
        sin32,
        &mut q_nope_htd,
        &mut q_rope_thd,
        h_local,
    )?;

    // Absorbed Q_nope: [H_local, T, 192] @ [H_local, 192, 512] -> perm_y=[1,0,2] -> [T, H_local, 512]!
    let mut q_abs_nope = ctx.arena_alloc(&[t, h_local, kv_lora], DType::BF16)?;
    ops::transpose_batch_matmul(
        ctx,
        &q_nope_htd,
        &layer.w_uk,
        &[0, 1, 2],
        &[0, 1, 2],
        &[1, 0, 2],
        &mut q_abs_nope,
    )?;

    // Join aux_stream so kv_nope_cache, kv_rope_cache, and index_k_cache are all committed!
    ctx.join_aux()?;
    if let (Some(ts), Some(p)) = (t_qkv, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_qkv_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // IndexShare DSA Indexer (ONLY on full-indexer layers AND ONLY when `need_sparse == true`, i.e. S > 2048!)
    if need_sparse {
        if let (Some(idx_w), Some(meta)) = (layer.indexer.as_ref(), qli_meta) {
            let t_qli = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
            let n_ih = cfg.index_n_heads as i64; // 32
            let ihd = cfg.index_head_dim as i64; // 128
            let mut iq_2d = ctx.arena_alloc(&[t, n_ih * ihd], DType::BF16)?;
            w8a8_linear(ctx, &q_a_i8, &q_a_sc, &idx_w.wq_b, &mut iq_2d)?;
            let mut iw_bf16 = ctx.arena_alloc(&[t, n_ih], DType::BF16)?;
            ops::matmul(ctx, x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

            let iq_3d = iq_2d.borrowed_view(&[t, n_ih, ihd]);
            let mut iq_i8 = ctx.arena_alloc(&[t, n_ih, ihd], DType::I8)?;
            let mut iq_sc = ctx.arena_alloc(&[t, n_ih], DType::F16)?;
            let mut iw_f16 = ctx.arena_alloc(&[t, n_ih], DType::F16)?;
            // GLM-5.3 indexer scale = (index_n_heads^-0.5) * (index_head_dim^-0.5) = 32^-0.5 * 128^-0.5 = 1/64!
            let iw_scale = 1.0f32 / ((cfg.index_n_heads * cfg.index_head_dim) as f32).sqrt();
            ops::glm53_fused_qli_q_prep(
                ctx,
                &iq_3d,
                cos32,
                sin32,
                &iw_bf16,
                &mut iq_i8,
                &mut iq_sc,
                &mut iw_f16,
                false,
                iw_scale,
            )?;

            // Note: we pass `idx_k_cache` via separate immutable borrow re-passed? Wait: idx_k_cache was moved into aux_stream closure!
            // We re-borrow from caller via `idx_k_ref` below — see signature fix!
            let _ = (meta, iq_i8, iq_sc, iw_f16);
            if let (Some(ts), Some(p)) = (t_qli, prof.as_deref_mut()) {
                ctx.sync()?;
                p.attn_qli_ms += ts.elapsed().as_secs_f64() * 1e3;
            }
        }
    }

    // Wait — clean up borrow of `idx_k_cache` so we can BOTH write in aux_stream AND read in QLI V3!
    // (See below: we pass `idx_k_cache` as `Option<(&mut Tensor, &mut Tensor)>` and re-borrow inside `with_aux_stream`!)
    let _ = (cu_q_qli, max_seq_q);

    // SparseFlashAttention (attentionMode=2, TND x PA_BSND): [T, H_local, 512]
    let t_sfa = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let mut attn_out = ctx.arena_alloc(&[t, h_local, kv_lora], DType::BF16)?;
    ops::sparse_flash_attention(
        ctx,
        &q_abs_nope,
        kv_nope_cache,
        kv_nope_cache,
        sparse_indices_buf,
        block_table,
        cu_q_sfa,
        seq_kv,
        &q_rope_thd,
        kv_rope_cache,
        softmax_scale,
        1,
        "TND",
        "PA_BSND",
        3,
        2,
        &mut attn_out,
    )?;
    if let (Some(ts), Some(p)) = (t_sfa, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_sfa_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // Absorbed V output: [T, H_local, 512] -> perm_x1=[1,0,2] @ w_uv [H_local, 512, 256] -> perm_y=[1,0,2] -> [T, H_local, 256]!
    let t_oh = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let mut o_in_3d = ctx.arena_alloc(&[t, h_local, v_dim], DType::BF16)?;
    ops::transpose_batch_matmul(
        ctx,
        &attn_out,
        &layer.w_uv,
        &[1, 0, 2],
        &[0, 1, 2],
        &[1, 0, 2],
        &mut o_in_3d,
    )?;

    let o_in_2d = o_in_3d.borrowed_view(&[t, h_local * v_dim]);
    let mut o_i8 = ctx.arena_alloc(&[t, h_local * v_dim], DType::I8)?;
    let mut o_sc = ctx.arena_alloc(&[t], DType::F32)?;
    ops::dynamic_quant(ctx, &o_in_2d, &mut o_i8, &mut o_sc)?;

    w8a8_linear(ctx, &o_i8, &o_sc, &layer.o_proj, &mut attn_proj)?;
    tp_comm.all_reduce_sum(
        attn_proj.buf.ptr,
        attn_proj.buf.ptr,
        (t * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    if let (Some(ts), Some(p)) = (t_oh, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_o_hccl_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // Shared post-attention residual add + RMSNorm + Dense/FP16-MoE FFN + exit Add+RMSNorm
    // The auxiliary stream joined before attention. Only attn_proj and
    // caller-owned KV/index buffers survive the projection on ctx.stream.
    ctx.arena_reset_to(attn_scratch);
    run_layer_ffn_and_exit(
        ctx,
        layer,
        cfg,
        mode,
        global_rank,
        tp_rank,
        tp_comm,
        ep_comm,
        &attn_proj,
        hidden,
        x_norm,
        x_i8,
        x_sc,
        next_norm_gamma,
        next_do_quant,
        t_dp_pad,
        prof,
    )?;

    ctx.arena_reset_to(mark);
    Ok(())
}

/// Complete GLM-5.3 layer forward WITH full IndexShare QLI V3 wired cleanly (fixes borrow split cleanly).
#[allow(clippy::too_many_arguments)]
fn run_layer_forward_full(
    ctx: &mut DeviceCtx,
    layer: &LayerWeights,
    cfg: &Glm53Config,
    mode: ParallelMode,
    global_rank: usize,
    tp_rank: usize,
    tp_comm: &HcclHandle,
    ep_comm: &HcclHandle,
    kv_nope_cache: &mut Tensor,
    kv_rope_cache: &mut Tensor,
    mut idx_k_cache: Option<(&mut Tensor, &mut Tensor)>,
    cos32: &Tensor,
    sin32: &Tensor,
    slots: &Tensor,
    block_table: &Tensor,
    cu_q_sfa: &Tensor,
    cu_q_qli: &Tensor,
    seq_kv: &Tensor,
    max_seq_q: i64,
    need_sparse: bool,
    sparse_indices_buf: &mut Tensor,
    qli_meta: Option<&Tensor>,
    hidden: &mut Tensor,
    x_norm: &mut Tensor,
    x_i8: &mut Tensor,
    x_sc: &mut Tensor,
    next_norm_gamma: &Tensor,
    next_do_quant: bool,
    t_dp_pad: usize,
    mut prof: Option<&mut StepProfile>,
) -> Result<()> {
    // If `need_sparse == false` OR this layer is a shared-indexer layer, delegate directly!
    if !need_sparse || layer.indexer.is_none() {
        return run_layer_forward(
            ctx,
            layer,
            cfg,
            mode,
            global_rank,
            tp_rank,
            tp_comm,
            ep_comm,
            kv_nope_cache,
            kv_rope_cache,
            idx_k_cache,
            cos32,
            sin32,
            slots,
            block_table,
            cu_q_sfa,
            cu_q_qli,
            seq_kv,
            max_seq_q,
            false,
            sparse_indices_buf,
            None,
            hidden,
            x_norm,
            x_i8,
            x_sc,
            next_norm_gamma,
            next_do_quant,
            t_dp_pad,
            prof,
        );
    }

    // Full-indexer layer with `need_sparse == true` (`S > 2048`):
    // Compute Indexer K scatter + QLI V3 -> fills `sparse_indices_buf`, then delegates Attention+FFN!
    let t = hidden.shape[0];
    let h = cfg.hidden_size as i64;
    let q_lora = cfg.q_lora_rank as i64;
    let kv_lora = cfg.kv_lora_rank as i64;
    let qk_nope = cfg.qk_nope_head_dim as i64;
    let qk_rope = cfg.qk_rope_head_dim as i64;
    let v_dim = cfg.v_head_dim as i64;
    let h_local = (cfg.num_attention_heads / mode.tp_size()) as i64;
    let eps = cfg.rms_norm_eps as f32;
    let softmax_scale = cfg.softmax_scale();
    let idx_w = layer.indexer.as_ref().unwrap();
    let meta = qli_meta.expect("qli_meta required when need_sparse==true");
    let mark = ctx.arena_mark();
    let do_prof = prof.is_some();
    let mut attn_proj = ctx.arena_alloc(&[t, h], DType::BF16)?;
    let attn_scratch = ctx.arena_mark();

    let t_qkv = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let mut kv_raw = ctx.arena_alloc(&[t, kv_lora + qk_rope], DType::BF16)?;
    let mut wk_buf = ctx.arena_alloc(&[t, cfg.index_head_dim as i64], DType::BF16)?;

    ctx.fork_aux()?;
    ctx.with_aux_stream(|aux| {
        w8a8_linear(aux, x_i8, x_sc, &layer.kv_a_proj, &mut kv_raw)?;
        ops::glm53_fused_kv_norm_rope_scatter(
            aux,
            &kv_raw,
            &layer.kv_a_layernorm,
            cos32,
            sin32,
            slots,
            kv_nope_cache,
            kv_rope_cache,
            eps,
        )?;
        if let Some((ref mut ik_c, ref mut ik_s)) = idx_k_cache {
            w8a8_linear(aux, x_i8, x_sc, &idx_w.wk, &mut wk_buf)?;
            ops::glm53_fused_qli_k_norm_rope_scatter(
                aux,
                &wk_buf,
                &idx_w.k_norm_w,
                &idx_w.k_norm_b,
                cos32,
                sin32,
                slots,
                ik_c,
                ik_s,
                1e-6,
            )?;
        }
        Ok(())
    })?;

    let mut q_a = ctx.arena_alloc(&[t, q_lora], DType::BF16)?;
    w8a8_linear(ctx, x_i8, x_sc, &layer.q_a_proj, &mut q_a)?;
    let mut q_a_norm = ctx.arena_alloc(&[t, q_lora], DType::BF16)?;
    let mut q_a_i8 = ctx.arena_alloc(&[t, q_lora], DType::I8)?;
    let mut q_a_sc = ctx.arena_alloc(&[t], DType::F32)?;
    ops::glm53_fused_rms_norm_bf16_i8(
        ctx,
        &q_a,
        &layer.q_a_layernorm,
        &mut q_a_norm,
        Some((&mut q_a_i8, &mut q_a_sc)),
        eps,
    )?;

    let mut q_raw_2d = ctx.arena_alloc(&[t, h_local * (qk_nope + qk_rope)], DType::BF16)?;
    w8a8_linear(ctx, &q_a_i8, &q_a_sc, &layer.q_b_proj, &mut q_raw_2d)?;
    let mut q_nope_htd = ctx.arena_alloc(&[h_local, t, qk_nope], DType::BF16)?;
    let mut q_rope_thd = ctx.arena_alloc(&[t, h_local, qk_rope], DType::BF16)?;
    let q_raw_3d = q_raw_2d.borrowed_view(&[t, h_local, qk_nope + qk_rope]);
    ops::glm53_fused_q_split_rope(ctx, &q_raw_3d, cos32, sin32, &mut q_nope_htd, &mut q_rope_thd, h_local)?;
    let mut q_abs_nope = ctx.arena_alloc(&[t, h_local, kv_lora], DType::BF16)?;
    ops::transpose_batch_matmul(ctx, &q_nope_htd, &layer.w_uk, &[0, 1, 2], &[0, 1, 2], &[1, 0, 2], &mut q_abs_nope)?;

    ctx.join_aux()?;
    if let (Some(ts), Some(p)) = (t_qkv, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_qkv_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // Run QLI V3 on this full-indexer layer -> updates `sparse_indices_buf` for this + next 3 shared layers!
    let t_qli = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let n_ih = cfg.index_n_heads as i64;
    let ihd = cfg.index_head_dim as i64;
    let mut iq_2d = ctx.arena_alloc(&[t, n_ih * ihd], DType::BF16)?;
    w8a8_linear(ctx, &q_a_i8, &q_a_sc, &idx_w.wq_b, &mut iq_2d)?;
    let mut iw_bf16 = ctx.arena_alloc(&[t, n_ih], DType::BF16)?;
    ops::matmul(ctx, x_norm, &idx_w.weights_proj_nz, &mut iw_bf16)?;

    let iq_3d = iq_2d.borrowed_view(&[t, n_ih, ihd]);
    let mut iq_i8 = ctx.arena_alloc(&[t, n_ih, ihd], DType::I8)?;
    let mut iq_sc = ctx.arena_alloc(&[t, n_ih], DType::F16)?;
    let mut iw_f16 = ctx.arena_alloc(&[t, n_ih], DType::F16)?;
    let iw_scale = 1.0f32 / ((cfg.index_n_heads * cfg.index_head_dim) as f32).sqrt();
    ops::glm53_fused_qli_q_prep(ctx, &iq_3d, cos32, sin32, &iw_bf16, &mut iq_i8, &mut iq_sc, &mut iw_f16, false, iw_scale)?;

    let (ik_c, ik_s) = idx_k_cache.as_ref().expect("idx_k_cache required on full-indexer layer");
    ops::quant_lightning_indexer_v3(
        ctx,
        &iq_i8,
        ik_c,
        &iw_f16,
        &iq_sc,
        ik_s,
        cu_q_qli,
        seq_kv,
        None,
        block_table,
        meta,
        cfg.index_topk as i64,
        max_seq_q,
        1,
        -1,
        -1,
        sparse_indices_buf,
        None,
        None,
    )?;
    if let (Some(ts), Some(p)) = (t_qli, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_qli_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // SparseFlashAttention using freshly computed `sparse_indices_buf`
    let t_sfa = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let mut attn_out = ctx.arena_alloc(&[t, h_local, kv_lora], DType::BF16)?;
    ops::sparse_flash_attention(
        ctx,
        &q_abs_nope,
        kv_nope_cache,
        kv_nope_cache,
        sparse_indices_buf,
        block_table,
        cu_q_sfa,
        seq_kv,
        &q_rope_thd,
        kv_rope_cache,
        softmax_scale,
        1,
        "TND",
        "PA_BSND",
        3,
        2,
        &mut attn_out,
    )?;
    if let (Some(ts), Some(p)) = (t_sfa, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_sfa_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    let t_oh = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
    let mut o_in_3d = ctx.arena_alloc(&[t, h_local, v_dim], DType::BF16)?;
    ops::transpose_batch_matmul(ctx, &attn_out, &layer.w_uv, &[1, 0, 2], &[0, 1, 2], &[1, 0, 2], &mut o_in_3d)?;
    let o_in_2d = o_in_3d.borrowed_view(&[t, h_local * v_dim]);
    let mut o_i8 = ctx.arena_alloc(&[t, h_local * v_dim], DType::I8)?;
    let mut o_sc = ctx.arena_alloc(&[t], DType::F32)?;
    ops::dynamic_quant(ctx, &o_in_2d, &mut o_i8, &mut o_sc)?;
    w8a8_linear(ctx, &o_i8, &o_sc, &layer.o_proj, &mut attn_proj)?;
    tp_comm.all_reduce_sum(attn_proj.buf.ptr, attn_proj.buf.ptr, (t * h) as u64, DType::BF16, ctx.stream)?;
    if let (Some(ts), Some(p)) = (t_oh, prof.as_deref_mut()) {
        ctx.sync()?;
        p.attn_o_hccl_ms += ts.elapsed().as_secs_f64() * 1e3;
    }

    // Post-attention norm + FFN (shared helper with `run_layer_forward`!)
    // The auxiliary stream joined before attention. Only attn_proj and
    // caller-owned KV/index buffers survive the projection on ctx.stream.
    ctx.arena_reset_to(attn_scratch);
    run_layer_ffn_and_exit(
        ctx,
        layer,
        cfg,
        mode,
        global_rank,
        tp_rank,
        tp_comm,
        ep_comm,
        &attn_proj,
        hidden,
        x_norm,
        x_i8,
        x_sc,
        next_norm_gamma,
        next_do_quant,
        t_dp_pad,
        prof,
    )?;

    ctx.arena_reset_to(mark);
    Ok(())
}

/// Shared post-attention residual add + RMSNorm + Dense/MoE FFN + exit Add+RMSNorm.
#[allow(clippy::too_many_arguments)]
fn run_layer_ffn_and_exit(
    ctx: &mut DeviceCtx,
    layer: &LayerWeights,
    cfg: &Glm53Config,
    mode: ParallelMode,
    global_rank: usize,
    tp_rank: usize,
    tp_comm: &HcclHandle,
    ep_comm: &HcclHandle,
    attn_proj: &Tensor,
    hidden: &mut Tensor,
    x_norm: &mut Tensor,
    x_i8: &mut Tensor,
    x_sc: &mut Tensor,
    next_norm_gamma: &Tensor,
    next_do_quant: bool,
    t_dp_pad: usize,
    mut prof: Option<&mut StepProfile>,
) -> Result<()> {
    let t = hidden.shape[0];
    let h = cfg.hidden_size as i64;
    let eps = cfg.rms_norm_eps as f32;
    let do_prof = prof.is_some();

    let is_moe = matches!(layer.ffn, LayerFfnWeights::Moe(_));
    let ffn_dtype = if is_moe { DType::F16 } else { DType::BF16 };

    let mut x_ffn = ctx.arena_alloc(&[t, h], ffn_dtype)?;
    let mut x_ffn_i8 = ctx.arena_alloc(&[t, h], DType::I8)?;
    let mut x_ffn_sc = ctx.arena_alloc(&[t], DType::F32)?;
    ops::glm53_fused_add_rms_norm_inplace_bf16_i8(
        ctx,
        hidden,
        attn_proj,
        &layer.post_attention_layernorm,
        &mut x_ffn,
        Some((&mut x_ffn_i8, &mut x_ffn_sc)),
        eps,
    )?;

    // The auxiliary stream reads only the quantized input and scales.
    // After routing on ctx.stream, x_ffn can hold the same-dtype FFN output.
    let mut ffn_out;
    match &layer.ffn {
        LayerFfnWeights::Dense(dense) => {
            let t_df = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
            let inter_local = (cfg.intermediate_size / mode.tp_size()) as i64;
            let mut gu = ctx.arena_alloc(&[t, 2 * inter_local], DType::BF16)?;
            w8a8_linear(ctx, &x_ffn_i8, &x_ffn_sc, &dense.w13, &mut gu)?;
            let mut act_i8 = ctx.arena_alloc(&[t, inter_local], DType::I8)?;
            let mut act_sc = ctx.arena_alloc(&[t], DType::F32)?;
            ops::glm53_fused_swiglu(ctx, &gu, None, Some((&mut act_i8, &mut act_sc)))?;
            ffn_out = x_ffn;
            w8a8_linear(ctx, &act_i8, &act_sc, &dense.w2, &mut ffn_out)?;
            tp_comm.all_reduce_sum(ffn_out.buf.ptr, ffn_out.buf.ptr, (t * h) as u64, DType::BF16, ctx.stream)?;
            if let (Some(ts), Some(p)) = (t_df, prof.as_deref_mut()) {
                ctx.sync()?;
                p.dense_ffn_ms += ts.elapsed().as_secs_f64() * 1e3;
            }
        }
        LayerFfnWeights::Moe(moe) => {
            let e_total = cfg.n_routed_experts as i64;
            let e_local = (cfg.n_routed_experts / mode.ep_size()) as i64;
            let k_top = cfg.num_experts_per_tok as i64;
            let first_exp = (global_rank * (e_local as usize)) as i32;
            let last_exp = first_exp + (e_local as i32);
            let inter_moe = cfg.moe_intermediate_size as i64;
            let sh_inter_local = (cfg.moe_intermediate_size / mode.tp_size()) as i64;

            let mut sh_gu = ctx.arena_alloc(&[t, 2 * sh_inter_local], DType::BF16)?;
            let mut sh_i8 = ctx.arena_alloc(&[t, sh_inter_local], DType::I8)?;
            let mut sh_sc = ctx.arena_alloc(&[t], DType::F32)?;
            let mut sh_partial = ctx.arena_alloc(&[t, h], DType::F16)?;

            ctx.fork_aux()?;
            ctx.with_aux_stream(|aux| {
                w8a8_linear(aux, &x_ffn_i8, &x_ffn_sc, &moe.shared_w13, &mut sh_gu)?;
                ops::glm53_fused_swiglu(aux, &sh_gu, None, Some((&mut sh_i8, &mut sh_sc)))?;
                w8a8_linear(aux, &sh_i8, &sh_sc, &moe.shared_w2, &mut sh_partial)
            })?;

            match mode {
                ParallelMode::Perf | ParallelMode::ClusterPerf => {
                    // 1. Ultra-fast FP16 FRACTAL_NZ Router (2-3.7x faster vs F32 ND, cos=1.0000000) + K8 exact FP32 sigmoid
                    let t_rt = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
                    let mut router_logits = ctx.arena_alloc(&[t, e_total], DType::F16)?;
                    ops::matmul(ctx, &x_ffn, &moe.gate_w_f16_nz, &mut router_logits)?;

                    let mut topk_ids = ctx.arena_alloc(&[t, k_top], DType::I32)?;
                    let mut masked_w = ctx.arena_alloc(&[t, k_top], DType::F16)?;
                    ops::glm53_fused_router_sigmoid(
                        ctx,
                        &router_logits,
                        &moe.gate_bias_f32,
                        &mut topk_ids,
                        None,
                        Some((&mut masked_w, first_exp, last_exp)),
                        cfg.routed_scaling_factor as f32,
                    )?;

                    // 2. Native FP16 ZeroSync local routing (`MoeInitRoutingV3`, quant_mode=-1 keeps F16)
                    let m_act = t * k_top;
                    let mut exp_row_idx = ctx.arena_alloc(&[m_act], DType::I32)?;
                    let mut group_list = ctx.arena_alloc(&[e_local], DType::I64)?;
                    let expert_scratch = ctx.arena_mark();
                    let mut exp_x = ctx.arena_alloc(&[m_act, h], DType::F16)?;
                    if (1..=ops::MAX_EXPERT_EXPANSION_ROWS).contains(&t) && e_local <= 64 && h == 6144 && k_top == 8 {
                        ops::glm53_expand_small_f16(
                            ctx, &x_ffn, Some(&topk_ids), &mut exp_x, &mut exp_row_idx,
                            &mut group_list, &mut masked_w, first_exp,
                        )?;
                    } else {
                        ops::moe_init_routing_v3(
                            ctx, &x_ffn, &topk_ids, None, m_act, e_total, 1, -1,
                            [first_exp as i64, last_exp as i64], &mut exp_x, &mut exp_row_idx,
                            &mut group_list, None,
                        )?;
                    }
                    if let (Some(ts), Some(p)) = (t_rt, prof.as_deref_mut()) {
                        ctx.sync()?;
                        p.moe_router_ms += ts.elapsed().as_secs_f64() * 1e3;
                    }

                    let mut n_local_rows = 0usize;
                    if global_rank == 0 && prof.as_ref().map(|p| p.probe_amax).unwrap_or(false) {
                        ctx.sync()?;
                        let mut gl = vec![0i64; e_local as usize];
                        group_list.buf.copy_to_host(&mut gl)?;
                        n_local_rows = gl.iter().map(|&v| v.max(0) as usize).sum::<usize>().min(m_act as usize);
                        let mx = float16_tensor_amax_first_rows(ctx, &exp_x, n_local_rows)?;
                        if let Some(p) = prof.as_deref_mut() {
                            p.moe_amax.exp_x_max = p.moe_amax.exp_x_max.max(mx);
                        }
                    }

                    // 3. Native FP16 Group-128 W4A16 GMM1 -> SwiGLU(F16) -> GMM2 -> Unpermute(F16)
                    let t_g1 = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
                    let mut gmm1_out = ctx.arena_alloc(&[m_act, 2 * inter_moe], DType::F16)?;
                    ops::grouped_matmul_w4a16_v5(
                        ctx, &exp_x, moe.routed.w13_packed.to_acl()?, &moe.routed.w13_scale, None, &group_list, 1, None, &mut gmm1_out,
                    )?;
                    if let (Some(ts), Some(p)) = (t_g1, prof.as_deref_mut()) {
                        ctx.sync()?;
                        p.moe_gmm1_ms += ts.elapsed().as_secs_f64() * 1e3;
                        if global_rank == 0 && p.probe_amax && n_local_rows > 0 {
                            let mx = float16_tensor_amax_first_rows(ctx, &gmm1_out, n_local_rows)?;
                            p.moe_amax.gmm1_max = p.moe_amax.gmm1_max.max(mx);
                        }
                    }

                    let t_sw = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
                    // GMM1 consumed exp_x on ctx.stream. Fit SwiGLU's output
                    // inside that buffer, leaving its input (gmm1_out) intact.
                    // GMM2 can then overwrite gmm1_out after SwiGLU reads it.
                    if inter_moe <= h {
                        ctx.arena_reset_to(expert_scratch);
                    }
                    let mut sw_out = ctx.arena_alloc(&[m_act, inter_moe], DType::F16)?;
                    ops::glm53_routed_swiglu_f16(ctx, &gmm1_out, &group_list, &mut sw_out)?;
                    if let (Some(ts), Some(p)) = (t_sw, prof.as_deref_mut()) {
                        ctx.sync()?;
                        p.moe_swiglu_ms += ts.elapsed().as_secs_f64() * 1e3;
                        if global_rank == 0 && p.probe_amax && n_local_rows > 0 {
                            let mx = float16_tensor_amax_first_rows(ctx, &sw_out, n_local_rows)?;
                            p.moe_amax.sw_out_max = p.moe_amax.sw_out_max.max(mx);
                        }
                    }

                    let t_g2 = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
                    let mut gmm2_out = ctx.arena_alloc(&[m_act, h], DType::F16)?;
                    ops::grouped_matmul_w4a16_v5(
                        ctx, &sw_out, moe.routed.w2_packed.to_acl()?, &moe.routed.w2_scale, None, &group_list, 1, None, &mut gmm2_out,
                    )?;
                    if let (Some(ts), Some(p)) = (t_g2, prof.as_deref_mut()) {
                        ctx.sync()?;
                        p.moe_gmm2_ms += ts.elapsed().as_secs_f64() * 1e3;
                        if global_rank == 0 && p.probe_amax && n_local_rows > 0 {
                            let mx = float16_tensor_amax_first_rows(ctx, &gmm2_out, n_local_rows)?;
                            p.moe_amax.gmm2_max = p.moe_amax.gmm2_max.max(mx);
                        }
                    }

                    let t_cm = if do_prof { ctx.sync()?; Some(Instant::now()) } else { None };
                    ffn_out = x_ffn;
                    ops::moe_token_unpermute(ctx, &gmm2_out, &exp_row_idx, Some(&masked_w), &mut ffn_out)?;
                    ctx.join_aux()?;
                    ops::inplace_add(ctx, &mut ffn_out, &sh_partial, 1.0)?;
                    ep_comm.all_reduce_sum(ffn_out.buf.ptr, ffn_out.buf.ptr, (t * h) as u64, DType::F16, ctx.stream)?;
                    if let (Some(ts), Some(p)) = (t_cm, prof.as_deref_mut()) {
                        ctx.sync()?;
                        p.moe_comm_shared_ms += ts.elapsed().as_secs_f64() * 1e3;
                    }
                }
                ParallelMode::Throughput | ParallelMode::ClusterThroughput => {
                    let tp_sz = mode.tp_size() as i64;
                    let ep_sz = mode.ep_size() as i64;
                    let t_pad = t_dp_pad.max(mode.tp_size()) as i64;
                    let t_sp = t_pad / tp_sz;
                    let t_ep = t_sp * ep_sz;
                    let m_act = t_ep * k_top;
                    let mut mw_ep = ctx.arena_alloc(&[t_ep, k_top], DType::F16)?;
                    let mut exp_row_idx = ctx.arena_alloc(&[m_act], DType::I32)?;
                    let mut group_list = ctx.arena_alloc(&[e_local], DType::I64)?;
                    let expert_scratch = ctx.arena_mark();
                    let mut exp_x = ctx.arena_alloc(&[m_act, h], DType::F16)?;
                    let route_scratch = ctx.arena_mark();
                    let sp_start = (tp_rank as i64) * t_sp;
                    let x_sp = if t == t_pad {
                        x_ffn.slice_dim0(sp_start, t_sp)
                    } else {
                        let x_padded = ctx.arena_zeros(&[t_pad, h], DType::F16)?;
                        if t > 0 {
                            let dst_v = x_padded.slice_rows_acl(t)?;
                            let src_v = x_ffn.to_acl()?;
                            ops::inplace_copy_acl(ctx, &dst_v, &src_v)?;
                        }
                        x_padded.slice_dim0(sp_start, t_sp)
                    };

                    let mut router_logits = ctx.arena_alloc(&[t_sp, e_total], DType::F16)?;
                    ops::matmul(ctx, &x_sp, &moe.gate_w_f16_nz, &mut router_logits)?;

                    let mut pack_local = ctx.arena_alloc(&[t_sp, 12352], DType::I8)?;
                    ops::glm53_fused_router_pack_ep8_bf16(
                        ctx, &router_logits, &moe.gate_bias_f32, &x_sp, &mut pack_local, cfg.routed_scaling_factor as f32,
                    )?;
                    let pack_ep = ctx.arena_alloc(&[t_ep, 12352], DType::I8)?;
                    ep_comm.all_gather(pack_local.buf.ptr, pack_ep.buf.ptr, (t_sp * 12352) as u64, DType::I8, ctx.stream)?;

                    if (1..=ops::MAX_EXPERT_EXPANSION_ROWS).contains(&t_ep) && e_local <= 64 && h == 6144 && k_top == 8 {
                        ops::glm53_expand_small_f16(
                            ctx, &pack_ep, None, &mut exp_x, &mut exp_row_idx,
                            &mut group_list, &mut mw_ep, first_exp,
                        )?;
                    } else {
                        let mut x_ep = ctx.arena_alloc(&[t_ep, h], DType::F16)?;
                        let mut ids_ep = ctx.arena_alloc(&[t_ep, k_top], DType::I32)?;
                        ops::glm53_fused_unpack_mask_ep8_bf16(
                            ctx, &pack_ep, &mut x_ep, &mut ids_ep, &mut mw_ep, first_exp, last_exp,
                        )?;
                        ops::moe_init_routing_v3(
                            ctx, &x_ep, &ids_ep, None, m_act, e_total, 1, -1,
                            [first_exp as i64, last_exp as i64], &mut exp_x, &mut exp_row_idx,
                            &mut group_list, None,
                        )?;
                    }

                    // All packed inputs were consumed on ctx.stream. The live
                    // expansion, routing weights and indices precede this mark.
                    ctx.arena_reset_to(route_scratch);
                    let mut gmm1_out = ctx.arena_alloc(&[m_act, 2 * inter_moe], DType::F16)?;
                    ops::grouped_matmul_w4a16_v5(
                        ctx, &exp_x, moe.routed.w13_packed.to_acl()?, &moe.routed.w13_scale, None, &group_list, 1, None, &mut gmm1_out,
                    )?;
                    // GMM1 consumed exp_x on ctx.stream. Fit SwiGLU's output
                    // inside that buffer, leaving its input (gmm1_out) intact.
                    // GMM2 can then overwrite gmm1_out after SwiGLU reads it.
                    if inter_moe <= h {
                        ctx.arena_reset_to(expert_scratch);
                    }
                    let mut sw_out = ctx.arena_alloc(&[m_act, inter_moe], DType::F16)?;
                    ops::glm53_routed_swiglu_f16(ctx, &gmm1_out, &group_list, &mut sw_out)?;
                    let mut gmm2_out = ctx.arena_alloc(&[m_act, h], DType::F16)?;
                    ops::grouped_matmul_w4a16_v5(
                        ctx, &sw_out, moe.routed.w2_packed.to_acl()?, &moe.routed.w2_scale, None, &group_list, 1, None, &mut gmm2_out,
                    )?;
                    let mut routed_ep = ctx.arena_alloc(&[t_ep, h], DType::F16)?;
                    ops::moe_token_unpermute(ctx, &gmm2_out, &exp_row_idx, Some(&mw_ep), &mut routed_ep)?;

                    let routed_sp = ctx.arena_alloc(&[t_sp, h], DType::F16)?;
                    ep_comm.reduce_scatter_sum(routed_ep.buf.ptr, routed_sp.buf.ptr, (t_sp * h) as u64, DType::F16, ctx.stream)?;
                    let routed_dp = ctx.arena_alloc(&[t_pad, h], DType::F16)?;
                    tp_comm.all_gather(routed_sp.buf.ptr, routed_dp.buf.ptr, (t_sp * h) as u64, DType::F16, ctx.stream)?;

                    ctx.join_aux()?;
                    tp_comm.all_reduce_sum(sh_partial.buf.ptr, sh_partial.buf.ptr, (t * h) as u64, DType::F16, ctx.stream)?;
                    ffn_out = x_ffn;
                    if t == t_pad {
                        ops::add(ctx, &routed_dp, &sh_partial, 1.0, &mut ffn_out)?;
                    } else {
                        let r_slice = routed_dp.slice_dim0(0, t);
                        ops::add(ctx, &r_slice, &sh_partial, 1.0, &mut ffn_out)?;
                    }
                }
            }
        }
    }

    if next_do_quant {
        ops::glm53_fused_add_rms_norm_inplace_bf16_i8(ctx, hidden, &ffn_out, next_norm_gamma, x_norm, Some((x_i8, x_sc)), eps)?;
    } else {
        ops::glm53_fused_add_rms_norm_inplace_bf16_i8(ctx, hidden, &ffn_out, next_norm_gamma, x_norm, None, eps)?;
    }
    Ok(())
}

/// Vocab-parallel LM head + local Top-1 argmax + TP AllGather of `(top1_val, top1_idx)`.
/// Returns `(local_logits_f32 [rows, V_local], all_vals [tp_size, rows], all_idxs [tp_size, rows])`.
fn run_lm_head_and_top1(
    ctx: &mut DeviceCtx,
    x_norm: &Tensor, // [rows, 6144] BF16
    head_nz: &Tensor, // [6144, V_local] BF16 NZ
    tp_comm: &HcclHandle,
    logits_f32_out: &mut Tensor, // [rows, V_local] F32
    all_vals_out: &mut Tensor,   // [tp_size, rows] F32
    all_idxs_out: &mut Tensor,   // [tp_size, rows] I32
) -> Result<()> {
    let rows = x_norm.shape[0];
    let v_local = head_nz.shape[1];
    let mark = ctx.arena_mark();
    let mut logits_bf16 = ctx.arena_alloc(&[rows, v_local], DType::BF16)?;
    ops::matmul(ctx, x_norm, head_nz, &mut logits_bf16)?;
    let mut local_val = ctx.arena_alloc(&[rows], DType::F32)?;
    let mut local_idx = ctx.arena_alloc(&[rows], DType::I32)?;
    ops::glm53_fused_cast_f32_argmax(ctx, &logits_bf16, logits_f32_out, &mut local_val, &mut local_idx)?;
    tp_comm.all_gather(local_val.buf.ptr, all_vals_out.buf.ptr, rows as u64, DType::F32, ctx.stream)?;
    tp_comm.all_gather(local_idx.buf.ptr, all_idxs_out.buf.ptr, rows as u64, DType::I32, ctx.stream)?;
    ctx.arena_reset_to(mark);
    Ok(())
}

#[inline]
fn reduce_tp_top1(
    all_vals: &[f32],
    all_idxs: &[i32],
    tp_size: usize,
    rows: usize,
    v_local: usize,
) -> (Vec<i32>, Vec<f32>) {
    let mut best_tok = vec![0i32; rows];
    let mut best_val = vec![f32::NEG_INFINITY; rows];
    for r in 0..rows {
        let mut bv = f32::NEG_INFINITY;
        let mut bt = 0i32;
        for tr in 0..tp_size {
            let v = all_vals[tr * rows + r];
            if v > bv {
                bv = v;
                bt = (tr * v_local) as i32 + all_idxs[tr * rows + r];
            }
        }
        best_tok[r] = bt;
        best_val[r] = bv;
    }
    (best_tok, best_val)
}

// =============================================================================
// Captured AclGraph Bucket for 78-Layer Target Decode/Verify
// =============================================================================

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct DecodeGraphKey {
    b_cap: usize,
    q_len: usize,
    bt_cols: usize,
    need_sparse: bool,
}

struct CapturedDecodeGraph {
    graph: AclGraph,
    // Persistent static HBM input buffers
    local_ids_d: Tensor,      // [T_cap] I32
    cos32_d: Tensor,          // [T_cap, 32] F32
    sin32_d: Tensor,          // [T_cap, 32] F32
    slots_d: Tensor,          // [T_cap] I32
    pos_d: Tensor,            // [T_cap] I32 (used by K13 on-NPU dense sparse_indices fill)
    block_table_d: Tensor,    // [B_cap, bt_cols] I32
    _cu_q_sfa_d: Tensor,      // [B_cap] I32
    _cu_q_qli_d: Tensor,      // [B_cap + 1] I32
    seq_kv_d: Tensor,         // [B_cap] I32
    _sparse_indices_d: Tensor, // [T_cap, 1, 2048] I32 (filled on-NPU by K13 or QLI V3)
    _qli_meta_d: Tensor,      // [1024] I32
    // Persistent static HBM output buffers
    out_hidden_d: Tensor,     // [T_cap, 6144] BF16 (pre-norm last hidden)
    out_xnorm_d: Tensor,      // [T_cap, 6144] BF16 (post-`model.norm` last hidden)
    out_logits_f32_d: Tensor, // [T_cap, V_local] F32
    out_all_vals_d: Tensor,   // [TP, T_cap] F32
    out_all_idxs_d: Tensor,   // [TP, T_cap] I32
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct MtpGraphKey {
    b_cap: usize,
    q_len: usize,
    bt_cols: usize,
    need_sparse: bool,
    from_target: bool,
}

struct CapturedMtpGraph {
    graph: AclGraph,
    local_ids_d: Tensor,       // [T_cap] I32
    h_idx_d: Tensor,           // [T_cap] I32
    cos32_d: Tensor,           // [T_cap, 32] F32
    sin32_d: Tensor,           // [T_cap, 32] F32
    slots_d: Tensor,           // [T_cap] I32
    pos_d: Tensor,             // [T_cap] I32
    block_table_d: Tensor,     // [B_cap, bt_cols] I32
    _cu_sfa_d: Tensor,         // [B_cap] I32
    _cu_qli_d: Tensor,         // [B_cap + 1] I32
    seq_kv_d: Tensor,          // [B_cap] I32
    _last_idx_d: Tensor,       // [B_cap] I32
    _sparse_indices_d: Tensor, // [T_cap, 1, 2048] I32
    _qli_meta_d: Tensor,       // [1024] I32
    out_all_vals_d: Tensor,    // [TP, B_cap] F32
    out_all_idxs_d: Tensor,    // [TP, B_cap] I32
}

// =============================================================================
// Per-Rank Worker State
// =============================================================================

struct RankWorker {
    cfg: Glm53Config,
    mode: ParallelMode,
    global_rank: usize,
    dp_rank: usize,
    tp_rank: usize,
    ctx: DeviceCtx,
    weights: RankWeights,
    kv: KvCachePool,
    tp_comm: Arc<HcclHandle>,
    ep_comm: Arc<HcclHandle>,
    graphs: HashMap<DecodeGraphKey, CapturedDecodeGraph>,
    mtp_graphs: HashMap<MtpGraphKey, CapturedMtpGraph>,
    disable_graph: bool,
    /// Persistent host pinned buffer for fast D2H top-1 reads
    pin_vals: PinnedBuf<f32>,
    pin_idxs: PinnedBuf<i32>,
    /// Persistent device cache of last step's target pre-norm hidden states `[max_rows, 6144]` BF16
    /// (`target_hidden_stride` rows per sequence in last batch, so MTP can read directly on-device with ZERO D2H/H2D!)
    last_target_hidden: Tensor,
    last_target_q_len: usize,
    /// Persistent device cache of MTP hidden states `[64, 6144]` BF16 for recursive K=2..3 drafts
    mtp_hidden_buf: Tensor,
    /// MTP alignment & normalization configuration.
    mtp_cfg: MtpConfig,
    /// Whether to run `aclnnQuantLightningIndexerV3Metadata` outside AclGraph before replay.
    qli_meta_outside_graph: bool,
}

impl RankWorker {
    fn execute_prefill(
        &mut self,
        dp_batches: &[Vec<PrefillSeqInput>],
        save_hidden_for_mtp: bool,
    ) -> Result<Option<Vec<PrefillSeqOutput>>> {
        self.ctx.set_current()?;
        self.ctx.set_use_graph_arena(false);
        self.ctx.arena_reset_to(0);
        self.ctx.reset_eager_pinned();

        let my_batch = &dp_batches[self.dp_rank];
        let b = my_batch.len();
        let h = self.cfg.hidden_size as i64;
        let tp_size = self.mode.tp_size();
        let topk = self.cfg.index_topk;

        // Compute max total tokens across DP groups so EP AllGather/ReduceScatter padding matches across all ranks!
        let max_t_dp: usize = dp_batches
            .iter()
            .map(|seqs| seqs.iter().map(|s| s.token_ids.len()).sum::<usize>().max(1))
            .max()
            .unwrap_or(1);
        let t_dp_pad = pad_dp_tokens(max_t_dp, self.mode);

        // Handle idle DP replica cleanly in Throughput mode (1 dummy token at block 0!)
        let is_idle = b == 0;
        let (all_toks, all_pos, all_slots, bt_flat, bt_cols, cu_q_sfa, cu_q_qli, seq_kv_vec, seq_last_idx, max_q, max_kv) =
            if is_idle {
                (
                    vec![0i32],
                    vec![0usize],
                    vec![0i32],
                    vec![0i32],
                    1usize,
                    vec![1i32],
                    vec![0i32, 1],
                    vec![1i32],
                    vec![0usize],
                    1i64,
                    1i64,
                )
            } else {
                let mut toks = Vec::new();
                let mut pos = Vec::new();
                let mut slots = Vec::new();
                let mut cu_sfa = Vec::with_capacity(b);
                let mut cu_qli = Vec::with_capacity(b + 1);
                cu_qli.push(0i32);
                let mut skv = Vec::with_capacity(b);
                let mut last_idx = Vec::with_capacity(b);
                let mut bt_cols = 1usize;
                let mut max_q = 1usize;
                let mut max_kv = 1usize;
                for s in my_batch {
                    let ql = s.token_ids.len();
                    max_q = max_q.max(ql);
                    let end_kv = s.start_pos + ql;
                    max_kv = max_kv.max(end_kv);
                    bt_cols = bt_cols.max(s.block_table.len());
                    toks.extend_from_slice(&s.token_ids);
                    for i in 0..ql {
                        pos.push(s.start_pos + i);
                    }
                    slots.extend(compute_slots(s.start_pos, ql, &s.block_table));
                    cu_sfa.push(toks.len() as i32);
                    cu_qli.push(toks.len() as i32);
                    skv.push(end_kv as i32);
                    last_idx.push(toks.len() - 1);
                }
                let mut bt_flat = vec![0i32; b * bt_cols];
                for (bi, s) in my_batch.iter().enumerate() {
                    bt_flat[bi * bt_cols..bi * bt_cols + s.block_table.len()].copy_from_slice(&s.block_table);
                }
                (toks, pos, slots, bt_flat, bt_cols, cu_sfa, cu_qli, skv, last_idx, max_q as i64, max_kv as i64)
            };

        let t_tot = all_toks.len();
        let b_eff = cu_q_sfa.len();
        let need_sparse = max_kv as usize > topk;

        let local_ids = map_local_embed_ids(&all_toks, self.weights.vocab_shard_start, self.weights.vocab_shard_len);
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&all_pos, self.cfg.rope_theta_val());

        let local_ids_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &local_ids)?;
        let cos32_d = self.ctx.arena_from_slice_async(&[t_tot as i64, 32], DType::F32, &cos_h)?;
        let sin32_d = self.ctx.arena_from_slice_async(&[t_tot as i64, 32], DType::F32, &sin_h)?;
        let slots_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &all_slots)?;
        let bt_d = self.ctx.arena_from_slice_async(&[b_eff as i64, bt_cols as i64], DType::I32, &bt_flat)?;
        let cu_sfa_d = self.ctx.arena_from_slice_async(&[b_eff as i64], DType::I32, &cu_q_sfa)?;
        let cu_qli_d = self.ctx.arena_from_slice_async(&[(b_eff + 1) as i64], DType::I32, &cu_q_qli)?;
        let seq_kv_d = self.ctx.arena_from_slice_async(&[b_eff as i64], DType::I32, &seq_kv_vec)?;

        let mut sparse_indices_d = self.ctx.arena_alloc(&[t_tot as i64, 1, topk as i64], DType::I32)?;
        if !need_sparse {
            let pos_i32: Vec<i32> = all_pos.iter().map(|&p| p as i32).collect();
            let pos_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &pos_i32)?;
            ops::glm53_fill_dense_sparse_indices(&self.ctx, &pos_d, &mut sparse_indices_d, topk as i64)?;
        }

        let qli_meta_d = if need_sparse {
            let mut m = self.ctx.arena_zeros(&[1024], DType::I32)?;
            ops::quant_lightning_indexer_v3_metadata(
                &mut self.ctx,
                &cu_qli_d,
                &seq_kv_d,
                None,
                self.cfg.index_n_heads as i64,
                self.cfg.index_head_dim as i64,
                topk as i64,
                b_eff as i64,
                max_q,
                max_kv,
                1,
                -1,
                -1,
                &mut m,
            )?;
            Some(m)
        } else {
            None
        };

        // Embedding + TP AllReduce
        let mut hidden = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
        ops::embedding(&mut self.ctx, &self.weights.embed_shard, &local_ids_d, &mut hidden)?;
        self.tp_comm.all_reduce_sum(
            hidden.buf.ptr,
            hidden.buf.ptr,
            (t_tot as u64) * (h as u64),
            DType::BF16,
            self.ctx.stream,
        )?;

        let mut x_norm = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
        let mut x_i8 = self.ctx.arena_alloc(&[t_tot as i64, h], DType::I8)?;
        let mut x_sc = self.ctx.arena_alloc(&[t_tot as i64], DType::F32)?;
        ops::glm53_fused_rms_norm_bf16_i8(
            &self.ctx,
            &hidden,
            &self.weights.layers[0].input_layernorm,
            &mut x_norm,
            Some((&mut x_i8, &mut x_sc)),
            self.cfg.rms_norm_eps as f32,
        )?;

        let n_layers = self.weights.layers.len();
        for l in 0..n_layers {
            let layer = &self.weights.layers[l];
            let (next_gamma, next_quant) = if l + 1 < n_layers {
                (&self.weights.layers[l + 1].input_layernorm, true)
            } else {
                (&self.weights.norm, false)
            };
            let idx_cache = match layer.meta.indexer_slot {
                Some(slot) => Some((&mut self.kv.index_k[slot], &mut self.kv.index_k_scale[slot])),
                None => None,
            };
            run_layer_forward_full(
                &mut self.ctx,
                layer,
                &self.cfg,
                self.mode,
                self.global_rank,
                self.tp_rank,
                &self.tp_comm,
                &self.ep_comm,
                &mut self.kv.mla_kv_nope[l],
                &mut self.kv.mla_kv_rope[l],
                idx_cache,
                &cos32_d,
                &sin32_d,
                &slots_d,
                &bt_d,
                &cu_sfa_d,
                &cu_qli_d,
                &seq_kv_d,
                max_q,
                need_sparse,
                &mut sparse_indices_d,
                qli_meta_d.as_ref(),
                &mut hidden,
                &mut x_norm,
                &mut x_i8,
                &mut x_sc,
                next_gamma,
                next_quant,
                t_dp_pad,
                None,
            )?;
        }

        let all_dp_b_le64 = dp_batches.iter().all(|v| v.len() <= 64);
        if save_hidden_for_mtp && all_dp_b_le64 {
            let h_src_target = if self.mtp_cfg.target_post_norm { &x_norm } else { &hidden };
            if !is_idle {
                let last_idx_i32: Vec<i32> = seq_last_idx.iter().map(|&i| i as i32).collect();
                let last_idx_d = self.ctx.arena_from_slice_async(&[b as i64], DType::I32, &last_idx_i32)?;
                let mut h_last_dst = self.last_target_hidden.slice_dim0(0, b as i64);
                ops::index_select(&mut self.ctx, h_src_target, 0, &last_idx_d, &mut h_last_dst)?;
                self.last_target_q_len = 1;
            }

            // Populate Layer 78 MTP KV & Indexer K caches for all prompt tokens `[0 .. L-2]`
            // paired with shifted next tokens `[tok[1] .. tok[L-1]]`! (Runs in EP8 lockstep even for idle DP!)
            if let (Some(ref mtp_w), Some(ref mut mtp_kv_nope), Some(ref mut mtp_kv_rope), Some(ref mut mtp_ik), Some(ref mut mtp_iks)) = (
                self.weights.mtp.as_ref(),
                self.kv.mtp_kv_nope.as_mut(),
                self.kv.mtp_kv_rope.as_mut(),
                self.kv.mtp_index_k.as_mut(),
                self.kv.mtp_index_k_scale.as_mut(),
            ) {
                let pos_off = self.mtp_cfg.pos_offset;
                let mut m_toks = Vec::new();
                let mut m_pos = Vec::new();
                let mut m_slots = Vec::new();
                let mut m_hidx = Vec::new();
                let mut m_cu_sfa = Vec::new();
                let mut m_cu_qli = vec![0i32];
                let mut m_skv = Vec::new();
                let mut m_bt_rows: Vec<&[i32]> = Vec::new();
                let mut m_bt_cols = 1usize;
                let mut m_max_q = 1usize;
                let mut m_max_kv = 1usize;
                let mut tok_off = 0usize;
                for s in my_batch {
                    let ql = s.token_ids.len();
                    let extra_hint = usize::from(s.next_token_hint.is_some());
                    let m_len = if ql >= 1 && (ql - 1 + extra_hint) >= 1 {
                        ql - 1 + extra_hint
                    } else {
                        0
                    };
                    if m_len >= 1 {
                        m_max_q = m_max_q.max(m_len);
                        m_bt_cols = m_bt_cols.max(s.block_table.len());
                        m_bt_rows.push(&s.block_table);
                        for i in 0..m_len {
                            let p = s.start_pos + i + pos_off;
                            let next_tok = if i + 1 < ql {
                                s.token_ids[i + 1]
                            } else {
                                s.next_token_hint.unwrap()
                            };
                            m_toks.push(next_tok);
                            m_pos.push(p);
                            let blk = s.block_table[p / KV_BLOCK_SIZE];
                            m_slots.push(blk * (KV_BLOCK_SIZE as i32) + (p % KV_BLOCK_SIZE) as i32);
                            m_hidx.push((tok_off + i) as i32);
                        }
                        let end_kv = s.start_pos + m_len + pos_off;
                        m_max_kv = m_max_kv.max(end_kv);
                        m_cu_sfa.push(m_toks.len() as i32);
                        m_cu_qli.push(m_toks.len() as i32);
                        m_skv.push(end_kv as i32);
                    }
                    tok_off += ql;
                }
                // Check if ANY DP group has MTP prefill tokens so Throughput EP8 stays lockstep!
                let any_dp_mtp = dp_batches
                    .iter()
                    .any(|bs| bs.iter().any(|s| s.token_ids.len() + usize::from(s.next_token_hint.is_some()) >= 2));
                if any_dp_mtp {
                    let m_max_t_dp: usize = dp_batches
                        .iter()
                        .map(|bs| {
                            bs.iter()
                                .map(|s| (s.token_ids.len() + usize::from(s.next_token_hint.is_some())).saturating_sub(1))
                                .sum::<usize>()
                                .max(1)
                        })
                        .max()
                        .unwrap_or(1);
                    let m_t_pad = pad_dp_tokens(m_max_t_dp, self.mode);
                    if m_toks.is_empty() {
                        m_toks.push(0);
                        m_pos.push(0);
                        m_slots.push(0);
                        m_hidx.push(0);
                        m_cu_sfa.push(1);
                        m_cu_qli.push(1);
                        m_skv.push(1);
                    }
                    let mb = m_cu_sfa.len();
                    let mt = m_toks.len();
                    let mut m_bt_flat = vec![0i32; mb * m_bt_cols];
                    for (bi, row) in m_bt_rows.iter().enumerate() {
                        m_bt_flat[bi * m_bt_cols..bi * m_bt_cols + row.len()].copy_from_slice(row);
                    }
                    let m_need_sparse = m_max_kv > topk;
                    let m_mark = self.ctx.arena_mark();
                    let mut m_lids = map_local_embed_ids(&m_toks, self.weights.vocab_shard_start, self.weights.vocab_shard_len);
                    if self.mtp_cfg.zero_pos0_embed {
                        let zrow = self.weights.vocab_shard_len as i32;
                        for (idx, &p) in m_pos.iter().enumerate() {
                            if p == 0 {
                                m_lids[idx] = zrow;
                            }
                        }
                    }
                    let (m_cos, m_sin) = RopeTables::compute_host_cos_sin(&m_pos, self.cfg.rope_theta_val());
                    let m_lids_d = self.ctx.arena_from_slice_async(&[mt as i64], DType::I32, &m_lids)?;
                    let m_hidx_d = self.ctx.arena_from_slice_async(&[mt as i64], DType::I32, &m_hidx)?;
                    let m_cos_d = self.ctx.arena_from_slice_async(&[mt as i64, 32], DType::F32, &m_cos)?;
                    let m_sin_d = self.ctx.arena_from_slice_async(&[mt as i64, 32], DType::F32, &m_sin)?;
                    let m_slots_d = self.ctx.arena_from_slice_async(&[mt as i64], DType::I32, &m_slots)?;
                    let m_bt_d = self.ctx.arena_from_slice_async(&[mb as i64, m_bt_cols as i64], DType::I32, &m_bt_flat)?;
                    let m_cusfa_d = self.ctx.arena_from_slice_async(&[mb as i64], DType::I32, &m_cu_sfa)?;
                    let m_cuqli_d = self.ctx.arena_from_slice_async(&[(mb + 1) as i64], DType::I32, &m_cu_qli)?;
                    let m_skv_d = self.ctx.arena_from_slice_async(&[mb as i64], DType::I32, &m_skv)?;
                    let mut m_sidx_d = self.ctx.arena_alloc(&[mt as i64, 1, topk as i64], DType::I32)?;
                    if !m_need_sparse {
                        let mp_i32: Vec<i32> = m_pos.iter().map(|&p| p as i32).collect();
                        let mp_d = self.ctx.arena_from_slice_async(&[mt as i64], DType::I32, &mp_i32)?;
                        ops::glm53_fill_dense_sparse_indices(&self.ctx, &mp_d, &mut m_sidx_d, topk as i64)?;
                    }
                    let m_meta_d = if m_need_sparse {
                        let mut mm = self.ctx.arena_zeros(&[1024], DType::I32)?;
                        ops::quant_lightning_indexer_v3_metadata(
                            &mut self.ctx, &m_cuqli_d, &m_skv_d, None, self.cfg.index_n_heads as i64,
                            self.cfg.index_head_dim as i64, topk as i64, mb as i64, m_max_q as i64,
                            m_max_kv as i64, 1, -1, -1, &mut mm,
                        )?;
                        Some(mm)
                    } else {
                        None
                    };
                    let mut m_emb = self.ctx.arena_alloc(&[mt as i64, h], DType::BF16)?;
                    ops::embedding(&mut self.ctx, &self.weights.embed_shard, &m_lids_d, &mut m_emb)?;
                    self.tp_comm.all_reduce_sum(m_emb.buf.ptr, m_emb.buf.ptr, (mt as u64) * (h as u64), DType::BF16, self.ctx.stream)?;
                    let mut m_prev_h = self.ctx.arena_alloc(&[mt as i64, h], DType::BF16)?;
                    ops::index_select(&mut self.ctx, h_src_target, 0, &m_hidx_d, &mut m_prev_h)?;
                    let mut m_cat = self.ctx.arena_alloc(&[mt as i64, 2 * h], DType::BF16)?;
                    if self.mtp_cfg.swap_eh {
                        ops::glm53_fused_mtp_eh_norm_cat(&self.ctx, &m_prev_h, &mtp_w.hnorm, &m_emb, &mtp_w.enorm, &mut m_cat, self.cfg.rms_norm_eps as f32)?;
                    } else {
                        ops::glm53_fused_mtp_eh_norm_cat(&self.ctx, &m_emb, &mtp_w.enorm, &m_prev_h, &mtp_w.hnorm, &mut m_cat, self.cfg.rms_norm_eps as f32)?;
                    }
                    let mut m_hid = self.ctx.arena_alloc(&[mt as i64, h], DType::BF16)?;
                    ops::matmul(&mut self.ctx, &m_cat, &mtp_w.eh_proj_nz, &mut m_hid)?;
                    let mut m_xn = self.ctx.arena_alloc(&[mt as i64, h], DType::BF16)?;
                    let mut m_xi8 = self.ctx.arena_alloc(&[mt as i64, h], DType::I8)?;
                    let mut m_xsc = self.ctx.arena_alloc(&[mt as i64], DType::F32)?;
                    ops::glm53_fused_rms_norm_bf16_i8(
                        &self.ctx, &m_hid, &mtp_w.layer.input_layernorm, &mut m_xn, Some((&mut m_xi8, &mut m_xsc)),
                        self.cfg.rms_norm_eps as f32,
                    )?;
                    run_layer_forward_full(
                        &mut self.ctx, &mtp_w.layer, &self.cfg, self.mode, self.global_rank, self.tp_rank,
                        &self.tp_comm, &self.ep_comm, mtp_kv_nope, mtp_kv_rope, Some((mtp_ik, mtp_iks)),
                        &m_cos_d, &m_sin_d, &m_slots_d, &m_bt_d, &m_cusfa_d, &m_cuqli_d, &m_skv_d,
                        m_max_q as i64, m_need_sparse, &mut m_sidx_d, m_meta_d.as_ref(),
                        &mut m_hid, &mut m_xn, &mut m_xi8, &mut m_xsc, &mtp_w.shared_head_norm, false, m_t_pad, None,
                    )?;
                    self.ctx.arena_reset_to(m_mark);
                }
            }
        }

        if is_idle {
            self.ctx.sync()?;
            return Ok(None);
        }

        // Gather ONLY the last token of each sequence for LM Head (uses only TP comm, safe to skip on idle DP!)
        let last_idx_i32: Vec<i32> = seq_last_idx.iter().map(|&i| i as i32).collect();
        let last_idx_d = self.ctx.arena_from_slice_async(&[b as i64], DType::I32, &last_idx_i32)?;
        let mut x_last_norm = self.ctx.arena_alloc(&[b as i64, h], DType::BF16)?;
        ops::index_select(&mut self.ctx, &x_norm, 0, &last_idx_d, &mut x_last_norm)?;

        let v_local = self.weights.vocab_shard_len as i64;
        let mut logits_f32_d = self.ctx.arena_alloc(&[b as i64, v_local], DType::F32)?;
        let mut all_vals_d = self.ctx.arena_alloc(&[tp_size as i64, b as i64], DType::F32)?;
        let mut all_idxs_d = self.ctx.arena_alloc(&[tp_size as i64, b as i64], DType::I32)?;
        run_lm_head_and_top1(
            &mut self.ctx,
            &x_last_norm,
            &self.weights.head_nz,
            &self.tp_comm,
            &mut logits_f32_d,
            &mut all_vals_d,
            &mut all_idxs_d,
        )?;

        let want_any_logits = my_batch.iter().any(|s| s.want_logits);
        let full_logits_d = if want_any_logits {
            let full = self.ctx.arena_alloc(&[tp_size as i64, b as i64, v_local], DType::F32)?;
            self.tp_comm.all_gather(
                logits_f32_d.buf.ptr,
                full.buf.ptr,
                (b as u64) * (v_local as u64),
                DType::F32,
                self.ctx.stream,
            )?;
            Some(full)
        } else {
            None
        };

        self.ctx.sync()?;

        if self.tp_rank != 0 {
            return Ok(None);
        }

        let mut all_vals = vec![0.0f32; tp_size * b];
        let mut all_idxs = vec![0i32; tp_size * b];
        all_vals_d.buf.copy_to_host(&mut all_vals)?;
        all_idxs_d.buf.copy_to_host(&mut all_idxs)?;
        let (greedy_toks, greedy_vals) = reduce_tp_top1(&all_vals, &all_idxs, tp_size, b, v_local as usize);

        let full_logits_host = if let Some(fl_d) = full_logits_d {
            let mut buf = vec![0.0f32; tp_size * b * (v_local as usize)];
            fl_d.buf.copy_to_host(&mut buf)?;
            Some(buf)
        } else {
            None
        };

        let mut outs = Vec::with_capacity(b);
        for (bi, seq) in my_batch.iter().enumerate() {
            let logits = if seq.want_logits {
                let fl = full_logits_host.as_ref().unwrap();
                let mut v = vec![0.0f32; self.cfg.vocab_size];
                let vl = v_local as usize;
                for tr in 0..tp_size {
                    let src_off = (tr * b + bi) * vl;
                    v[tr * vl..(tr + 1) * vl].copy_from_slice(&fl[src_off..src_off + vl]);
                }
                Some(v)
            } else {
                None
            };
            let last_hidden_bf16 = if seq.want_hidden {
                let mut hb = vec![0u16; self.cfg.hidden_size];
                let row_slice = hidden.slice_dim0(seq_last_idx[bi] as i64, 1);
                row_slice.buf.copy_to_host(&mut hb)?;
                Some(hb)
            } else {
                None
            };
            outs.push(PrefillSeqOutput {
                greedy_token: greedy_toks[bi],
                greedy_logit: greedy_vals[bi],
                logits,
                last_hidden_bf16,
            });
        }
        Ok(Some(outs))
    }

    fn get_or_capture_decode_graph(&mut self, key: DecodeGraphKey) -> Result<()> {
        if self.graphs.contains_key(&key) {
            return Ok(());
        }
        let b_cap = key.b_cap;
        let q_len = key.q_len;
        let t_cap = (b_cap * q_len) as i64;
        let bt_cols = key.bt_cols as i64;
        let h = self.cfg.hidden_size as i64;
        let v_local = self.weights.vocab_shard_len as i64;
        let tp_size = self.mode.tp_size() as i64;
        let topk = self.cfg.index_topk as i64;
        let t_dp_pad = pad_dp_tokens(b_cap * q_len, self.mode);

        let local_ids_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let cos32_d = Tensor::zeros(&self.ctx, &[t_cap, 32], DType::F32)?;
        let sin32_d = Tensor::zeros(&self.ctx, &[t_cap, 32], DType::F32)?;
        let slots_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let pos_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let block_table_d = Tensor::zeros(&self.ctx, &[b_cap as i64, bt_cols], DType::I32)?;
        let cu_q_sfa_h: Vec<i32> = (0..b_cap).map(|i| ((i + 1) * q_len) as i32).collect();
        let mut cu_q_qli_h = Vec::with_capacity(b_cap + 1);
        cu_q_qli_h.push(0i32);
        for i in 0..b_cap {
            cu_q_qli_h.push(((i + 1) * q_len) as i32);
        }
        let cu_q_sfa_d = Tensor::from_slice(self.ctx.device_id, &[b_cap as i64], DType::I32, &cu_q_sfa_h)?;
        let cu_q_qli_d = Tensor::from_slice(self.ctx.device_id, &[(b_cap + 1) as i64], DType::I32, &cu_q_qli_h)?;
        let seq_kv_init = vec![q_len as i32; b_cap];
        let seq_kv_d = Tensor::from_slice(self.ctx.device_id, &[b_cap as i64], DType::I32, &seq_kv_init)?;
        let mut sparse_indices_d = Tensor::zeros(&self.ctx, &[t_cap, 1, topk], DType::I32)?;
        let mut qli_meta_d = Tensor::zeros(&self.ctx, &[1024], DType::I32)?;

        let mut out_hidden_d = Tensor::zeros(&self.ctx, &[t_cap, h], DType::BF16)?;
        let mut out_xnorm_d = Tensor::zeros(&self.ctx, &[t_cap, h], DType::BF16)?;
        let mut out_logits_f32_d = Tensor::zeros(&self.ctx, &[t_cap, v_local], DType::F32)?;
        let mut out_all_vals_d = Tensor::zeros(&self.ctx, &[tp_size, t_cap], DType::F32)?;
        let mut out_all_idxs_d = Tensor::zeros(&self.ctx, &[tp_size, t_cap], DType::I32)?;

        self.ctx.sync()?;
        self.ctx.set_use_graph_arena(true);

        // Warmup 1 eager pass on graph_arena so all ACLNN workspaces stabilize before capture!
        let max_kv_cap = bt_cols * (KV_BLOCK_SIZE as i64);
        let qli_meta_outside = self.qli_meta_outside_graph;
        let run_body = |ctx: &mut DeviceCtx,
                        weights: &RankWeights,
                        kv: &mut KvCachePool,
                        cfg: &Glm53Config,
                        mode: ParallelMode,
                        global_rank: usize,
                        tp_rank: usize,
                        tp_comm: &HcclHandle,
                        ep_comm: &HcclHandle,
                        sparse_indices_d: &mut Tensor,
                        qli_meta_d: &mut Tensor,
                        out_hidden_d: &mut Tensor,
                        out_xnorm_d: &mut Tensor,
                        out_logits_f32_d: &mut Tensor,
                        out_all_vals_d: &mut Tensor,
                        out_all_idxs_d: &mut Tensor|
         -> Result<()> {
            ctx.arena_reset_to(0);
            if key.need_sparse {
                if !qli_meta_outside {
                    ops::quant_lightning_indexer_v3_metadata(
                        ctx,
                        &cu_q_qli_d,
                        &seq_kv_d,
                        None,
                        cfg.index_n_heads as i64,
                        cfg.index_head_dim as i64,
                        topk,
                        b_cap as i64,
                        q_len as i64,
                        max_kv_cap,
                        1,
                        -1,
                        -1,
                        qli_meta_d,
                    )?;
                }
            } else {
                // On-NPU K13 fill (`~1.5 us`): eliminates CPU alloc & up to 2 MiB H2D per decode step!
                ops::glm53_fill_dense_sparse_indices(ctx, &pos_d, sparse_indices_d, topk)?;
            }
            ops::embedding(ctx, &weights.embed_shard, &local_ids_d, out_hidden_d)?;
            tp_comm.all_reduce_sum(
                out_hidden_d.buf.ptr,
                out_hidden_d.buf.ptr,
                (t_cap * h) as u64,
                DType::BF16,
                ctx.stream,
            )?;

            let mut x_i8 = ctx.arena_alloc(&[t_cap, h], DType::I8)?;
            let mut x_sc = ctx.arena_alloc(&[t_cap], DType::F32)?;
            ops::glm53_fused_rms_norm_bf16_i8(
                ctx,
                out_hidden_d,
                &weights.layers[0].input_layernorm,
                out_xnorm_d,
                Some((&mut x_i8, &mut x_sc)),
                cfg.rms_norm_eps as f32,
            )?;

            let n_layers = weights.layers.len();
            for l in 0..n_layers {
                let layer = &weights.layers[l];
                let (next_gamma, next_quant) = if l + 1 < n_layers {
                    (&weights.layers[l + 1].input_layernorm, true)
                } else {
                    (&weights.norm, false)
                };
                let idx_cache = match layer.meta.indexer_slot {
                    Some(slot) => Some((&mut kv.index_k[slot], &mut kv.index_k_scale[slot])),
                    None => None,
                };
                run_layer_forward_full(
                    ctx,
                    layer,
                    cfg,
                    mode,
                    global_rank,
                    tp_rank,
                    tp_comm,
                    ep_comm,
                    &mut kv.mla_kv_nope[l],
                    &mut kv.mla_kv_rope[l],
                    idx_cache,
                    &cos32_d,
                    &sin32_d,
                    &slots_d,
                    &block_table_d,
                    &cu_q_sfa_d,
                    &cu_q_qli_d,
                    &seq_kv_d,
                    q_len as i64,
                    key.need_sparse,
                    sparse_indices_d,
                    if key.need_sparse { Some(qli_meta_d) } else { None },
                    out_hidden_d,
                    out_xnorm_d,
                    &mut x_i8,
                    &mut x_sc,
                    next_gamma,
                    next_quant,
                    t_dp_pad,
                    None,
                )?;
            }

            run_lm_head_and_top1(
                ctx,
                out_xnorm_d,
                &weights.head_nz,
                tp_comm,
                out_logits_f32_d,
                out_all_vals_d,
                out_all_idxs_d,
            )?;
            Ok(())
        };

        // Pre-populate qli_meta_d if outside graph before warmup/capture
        if key.need_sparse && qli_meta_outside {
            ops::quant_lightning_indexer_v3_metadata(
                &mut self.ctx,
                &cu_q_qli_d,
                &seq_kv_d,
                None,
                self.cfg.index_n_heads as i64,
                self.cfg.index_head_dim as i64,
                topk,
                b_cap as i64,
                q_len as i64,
                max_kv_cap,
                1,
                -1,
                -1,
                &mut qli_meta_d,
            )?;
            self.ctx.sync()?;
        }

        // Warmup eager pass
        run_body(
            &mut self.ctx,
            &self.weights,
            &mut self.kv,
            &self.cfg,
            self.mode,
            self.global_rank,
            self.tp_rank,
            &self.tp_comm,
            &self.ep_comm,
            &mut sparse_indices_d,
            &mut qli_meta_d,
            &mut out_hidden_d,
            &mut out_xnorm_d,
            &mut out_logits_f32_d,
            &mut out_all_vals_d,
            &mut out_all_idxs_d,
        )?;
        self.ctx.sync()?;

        // Capture AclGraph!
        let weights_ref = &self.weights;
        let kv_ref = &mut self.kv;
        let cfg_ref = &self.cfg;
        let mode = self.mode;
        let gr = self.global_rank;
        let tr = self.tp_rank;
        let tp_c = &self.tp_comm;
        let ep_c = &self.ep_comm;
        let graph = AclGraph::capture(&mut self.ctx, |ctx| {
            run_body(
                ctx,
                weights_ref,
                kv_ref,
                cfg_ref,
                mode,
                gr,
                tr,
                tp_c,
                ep_c,
                &mut sparse_indices_d,
                &mut qli_meta_d,
                &mut out_hidden_d,
                &mut out_xnorm_d,
                &mut out_logits_f32_d,
                &mut out_all_vals_d,
                &mut out_all_idxs_d,
            )
        })?;
        self.ctx.sync()?;
        self.ctx.set_use_graph_arena(false);

        if self.global_rank == 0 {
            tracing::info!(
                "Captured 78-layer GLM-5.3 AclGraph bucket (b_cap={}, q_len={}, bt_cols={}, sparse={})",
                key.b_cap,
                key.q_len,
                key.bt_cols,
                key.need_sparse
            );
        }

        self.graphs.insert(
            key,
            CapturedDecodeGraph {
                graph,
                local_ids_d,
                cos32_d,
                sin32_d,
                slots_d,
                pos_d,
                block_table_d,
                _cu_q_sfa_d: cu_q_sfa_d,
                _cu_q_qli_d: cu_q_qli_d,
                seq_kv_d,
                _sparse_indices_d: sparse_indices_d,
                _qli_meta_d: qli_meta_d,
                out_hidden_d,
                out_xnorm_d,
                out_logits_f32_d,
                out_all_vals_d,
                out_all_idxs_d,
            },
        );
        Ok(())
    }

    fn execute_decode_step(
        &mut self,
        dp_batches: &[Vec<DecodeSeqInput>],
        q_len: usize,
        save_hidden_for_mtp: bool,
        mut prof_out: Option<&mut StepProfile>,
    ) -> Result<Option<Vec<DecodeSeqOutput>>> {
        self.ctx.set_current()?;
        let my_batch = &dp_batches[self.dp_rank];
        let b = my_batch.len();
        let topk = self.cfg.index_topk;
        let tp_size = self.mode.tp_size();
        let v_local = self.weights.vocab_shard_len;

        // Unified bucket across DP groups so EP8 collectives match identically across all 8 cards!
        let max_b_dp = dp_batches.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
        let max_bt_dp = dp_batches
            .iter()
            .flat_map(|v| v.iter().map(|s| s.block_table.len()))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_kv_dp = dp_batches
            .iter()
            .flat_map(|v| v.iter().map(|s| s.start_pos + q_len))
            .max()
            .unwrap_or(q_len);

        let b_cap = pick_decode_bucket(max_b_dp);
        let bt_cols = pick_bt_cols_bucket(max_bt_dp);
        let need_sparse = max_kv_dp > topk;
        let t_cap = b_cap * q_len;

        // Prepare padded host arrays
        let mut all_toks = vec![0i32; t_cap];
        let mut all_pos = vec![0usize; t_cap];
        let mut all_slots = vec![0i32; t_cap];
        let mut bt_flat = vec![0i32; b_cap * bt_cols];
        let mut seq_kv_vec = vec![q_len as i32; b_cap];

        for (bi, s) in my_batch.iter().enumerate() {
            debug_assert_eq!(s.token_ids.len(), q_len);
            for qi in 0..q_len {
                let row = bi * q_len + qi;
                let pos = s.start_pos + qi;
                all_toks[row] = s.token_ids[qi];
                all_pos[row] = pos;
                let blk = s.block_table[pos / KV_BLOCK_SIZE];
                all_slots[row] = blk * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;
            }
            bt_flat[bi * bt_cols..bi * bt_cols + s.block_table.len()].copy_from_slice(&s.block_table);
            seq_kv_vec[bi] = (s.start_pos + q_len) as i32;
        }
        // Dummy padded rows write safely to block 0 slots `0..q_len`!
        for bi in b..b_cap {
            for qi in 0..q_len {
                all_slots[bi * q_len + qi] = qi as i32;
                all_pos[bi * q_len + qi] = qi;
            }
        }

        let local_ids = map_local_embed_ids(&all_toks, self.weights.vocab_shard_start, v_local);
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&all_pos, self.cfg.rope_theta_val());

        let use_graph = !self.disable_graph && prof_out.is_none() && b_cap <= 64 && bt_cols <= 1024;
        if use_graph {
            let key = DecodeGraphKey {
                b_cap,
                q_len,
                bt_cols,
                need_sparse,
            };
            self.get_or_capture_decode_graph(key)?;
            self.ctx.reset_eager_pinned();
            let cg = self.graphs.get(&key).unwrap();

            // Zero-sync async pinned H2D upload of tiny step inputs (no 2 MiB dense_idx upload!)
            self.ctx.copy_slice_to_buf_async(&cg.local_ids_d.buf, &local_ids)?;
            self.ctx.copy_slice_to_buf_async(&cg.cos32_d.buf, &cos_h)?;
            self.ctx.copy_slice_to_buf_async(&cg.sin32_d.buf, &sin_h)?;
            self.ctx.copy_slice_to_buf_async(&cg.slots_d.buf, &all_slots)?;
            self.ctx.copy_slice_to_buf_async(&cg.block_table_d.buf, &bt_flat)?;
            self.ctx.copy_slice_to_buf_async(&cg.seq_kv_d.buf, &seq_kv_vec)?;
            if !need_sparse {
                let all_pos_i32: Vec<i32> = all_pos.iter().map(|&p| p as i32).collect();
                self.ctx.copy_slice_to_buf_async(&cg.pos_d.buf, &all_pos_i32)?;
            } else if self.qli_meta_outside_graph {
                let cg_mut = self.graphs.get_mut(&key).unwrap();
                ops::quant_lightning_indexer_v3_metadata(
                    &mut self.ctx,
                    &cg_mut._cu_q_qli_d,
                    &cg_mut.seq_kv_d,
                    None,
                    self.cfg.index_n_heads as i64,
                    self.cfg.index_head_dim as i64,
                    topk as i64,
                    b_cap as i64,
                    q_len as i64,
                    (bt_cols * KV_BLOCK_SIZE) as i64,
                    1,
                    -1,
                    -1,
                    &mut cg_mut._qli_meta_d,
                )?;
            }
            let cg = self.graphs.get(&key).unwrap();

            // Replay 78-layer captured AclGraph in ONE single driver call!
            cg.graph.replay(&self.ctx)?;

            if save_hidden_for_mtp && b > 0 {
                let copy_rows = (b * q_len) as i64;
                let dst_v = self.last_target_hidden.slice_rows_acl(copy_rows)?;
                let src_t = if self.mtp_cfg.target_post_norm { &cg.out_xnorm_d } else { &cg.out_hidden_d };
                let src_v = src_t.slice_rows_acl(copy_rows)?;
                ops::inplace_copy_acl(&mut self.ctx, &dst_v, &src_v)?;
                self.last_target_q_len = q_len;
            }

            let want_any_logits = my_batch.iter().any(|s| s.want_logits);
            let full_logits_d = if want_any_logits {
                self.ctx.set_use_graph_arena(false);
                self.ctx.arena_reset_to(0);
                let fl = self.ctx.arena_alloc(&[tp_size as i64, (b * q_len) as i64, v_local as i64], DType::F32)?;
                self.tp_comm.all_gather(
                    cg.out_logits_f32_d.buf.ptr,
                    fl.buf.ptr,
                    ((b * q_len) * v_local) as u64,
                    DType::F32,
                    self.ctx.stream,
                )?;
                Some(fl)
            } else {
                None
            };

            let n_top = tp_size * t_cap;
            let cg_ref = self.graphs.get(&key).unwrap();
            cg_ref.out_all_vals_d.buf.copy_to_host_async(&mut self.pin_vals.as_mut_slice()[..n_top], self.ctx.stream)?;
            cg_ref.out_all_idxs_d.buf.copy_to_host_async(&mut self.pin_idxs.as_mut_slice()[..n_top], self.ctx.stream)?;
            self.ctx.sync()?;

            if self.tp_rank != 0 || b == 0 {
                return Ok(None);
            }
            let (gtoks, gvals) = reduce_tp_top1(
                &self.pin_vals.as_slice()[..n_top],
                &self.pin_idxs.as_slice()[..n_top],
                tp_size,
                t_cap,
                v_local,
            );
            let full_logits_h = if let Some(fl) = full_logits_d {
                let mut buf = vec![0.0f32; tp_size * b * q_len * v_local];
                fl.buf.copy_to_host(&mut buf)?;
                Some(buf)
            } else {
                None
            };
            let mut outs = Vec::with_capacity(b);
            for (bi, s) in my_batch.iter().enumerate() {
                let r0 = bi * q_len;
                let logits = if s.want_logits {
                    let fl = full_logits_h.as_ref().unwrap();
                    let mut per_q = Vec::with_capacity(q_len);
                    for qi in 0..q_len {
                        let mut v = vec![0.0f32; self.cfg.vocab_size];
                        for tr in 0..tp_size {
                            let src_off = (tr * (b * q_len) + r0 + qi) * v_local;
                            v[tr * v_local..(tr + 1) * v_local].copy_from_slice(&fl[src_off..src_off + v_local]);
                        }
                        per_q.push(v);
                    }
                    Some(per_q)
                } else {
                    None
                };
                outs.push(DecodeSeqOutput {
                    greedy_tokens: gtoks[r0..r0 + q_len].to_vec(),
                    greedy_logits: gvals[r0..r0 + q_len].to_vec(),
                    logits,
                });
            }
            return Ok(Some(outs));
        }

        // Eager fallback (used when GLM53_DISABLE_GRAPH=1 or during ProfileDecode!)
        self.ctx.set_use_graph_arena(false);
        self.ctx.arena_reset_to(0);
        self.ctx.reset_eager_pinned();
        let h = self.cfg.hidden_size as i64;
        let t_dp_pad = pad_dp_tokens(t_cap, self.mode);
        let t_tot_step = Instant::now();

        let cu_q_sfa_h: Vec<i32> = (0..b_cap).map(|i| ((i + 1) * q_len) as i32).collect();
        let mut cu_q_qli_h = Vec::with_capacity(b_cap + 1);
        cu_q_qli_h.push(0i32);
        for i in 0..b_cap {
            cu_q_qli_h.push(((i + 1) * q_len) as i32);
        }

        let local_ids_d = self.ctx.arena_from_slice_async(&[t_cap as i64], DType::I32, &local_ids)?;
        let cos32_d = self.ctx.arena_from_slice_async(&[t_cap as i64, 32], DType::F32, &cos_h)?;
        let sin32_d = self.ctx.arena_from_slice_async(&[t_cap as i64, 32], DType::F32, &sin_h)?;
        let slots_d = self.ctx.arena_from_slice_async(&[t_cap as i64], DType::I32, &all_slots)?;
        let bt_d = self.ctx.arena_from_slice_async(&[b_cap as i64, bt_cols as i64], DType::I32, &bt_flat)?;
        let cu_sfa_d = self.ctx.arena_from_slice_async(&[b_cap as i64], DType::I32, &cu_q_sfa_h)?;
        let cu_qli_d = self.ctx.arena_from_slice_async(&[(b_cap + 1) as i64], DType::I32, &cu_q_qli_h)?;
        let seq_kv_d = self.ctx.arena_from_slice_async(&[b_cap as i64], DType::I32, &seq_kv_vec)?;

        let mut sparse_indices_d = self.ctx.arena_alloc(&[t_cap as i64, 1, topk as i64], DType::I32)?;
        if !need_sparse {
            let pos_i32: Vec<i32> = all_pos.iter().map(|&p| p as i32).collect();
            let pos_d = self.ctx.arena_from_slice_async(&[t_cap as i64], DType::I32, &pos_i32)?;
            ops::glm53_fill_dense_sparse_indices(&self.ctx, &pos_d, &mut sparse_indices_d, topk as i64)?;
        }
        let qli_meta_d = if need_sparse {
            let mut m = self.ctx.arena_zeros(&[1024], DType::I32)?;
            ops::quant_lightning_indexer_v3_metadata(
                &mut self.ctx, &cu_qli_d, &seq_kv_d, None, self.cfg.index_n_heads as i64,
                self.cfg.index_head_dim as i64, topk as i64, b_cap as i64, q_len as i64,
                (bt_cols * KV_BLOCK_SIZE) as i64, 1, -1, -1, &mut m,
            )?;
            Some(m)
        } else {
            None
        };

        let t_emb = if prof_out.is_some() { self.ctx.sync()?; Some(Instant::now()) } else { None };
        let mut hidden = self.ctx.arena_alloc(&[t_cap as i64, h], DType::BF16)?;
        ops::embedding(&mut self.ctx, &self.weights.embed_shard, &local_ids_d, &mut hidden)?;
        self.tp_comm.all_reduce_sum(hidden.buf.ptr, hidden.buf.ptr, (t_cap as u64) * (h as u64), DType::BF16, self.ctx.stream)?;
        let mut x_norm = self.ctx.arena_alloc(&[t_cap as i64, h], DType::BF16)?;
        let mut x_i8 = self.ctx.arena_alloc(&[t_cap as i64, h], DType::I8)?;
        let mut x_sc = self.ctx.arena_alloc(&[t_cap as i64], DType::F32)?;
        ops::glm53_fused_rms_norm_bf16_i8(
            &self.ctx, &hidden, &self.weights.layers[0].input_layernorm, &mut x_norm, Some((&mut x_i8, &mut x_sc)),
            self.cfg.rms_norm_eps as f32,
        )?;
        if let (Some(ts), Some(p)) = (t_emb, prof_out.as_deref_mut()) {
            self.ctx.sync()?;
            p.embed_ms = ts.elapsed().as_secs_f64() * 1e3;
        }

        let n_layers = self.weights.layers.len();
        for l in 0..n_layers {
            let layer = &self.weights.layers[l];
            let (next_gamma, next_quant) = if l + 1 < n_layers {
                (&self.weights.layers[l + 1].input_layernorm, true)
            } else {
                (&self.weights.norm, false)
            };
            let idx_cache = match layer.meta.indexer_slot {
                Some(slot) => Some((&mut self.kv.index_k[slot], &mut self.kv.index_k_scale[slot])),
                None => None,
            };
            run_layer_forward_full(
                &mut self.ctx, layer, &self.cfg, self.mode, self.global_rank, self.tp_rank,
                &self.tp_comm, &self.ep_comm, &mut self.kv.mla_kv_nope[l], &mut self.kv.mla_kv_rope[l],
                idx_cache, &cos32_d, &sin32_d, &slots_d, &bt_d, &cu_sfa_d, &cu_qli_d, &seq_kv_d,
                q_len as i64, need_sparse, &mut sparse_indices_d, qli_meta_d.as_ref(),
                &mut hidden, &mut x_norm, &mut x_i8, &mut x_sc, next_gamma, next_quant, t_dp_pad,
                prof_out.as_deref_mut(),
            )?;
        }

        if save_hidden_for_mtp && b > 0 {
            let copy_rows = (b * q_len) as i64;
            let dst_v = self.last_target_hidden.slice_rows_acl(copy_rows)?;
            let src_t = if self.mtp_cfg.target_post_norm { &x_norm } else { &hidden };
            let src_v = src_t.slice_rows_acl(copy_rows)?;
            ops::inplace_copy_acl(&mut self.ctx, &dst_v, &src_v)?;
            self.last_target_q_len = q_len;
        }

        let t_lm = if prof_out.is_some() { self.ctx.sync()?; Some(Instant::now()) } else { None };
        let mut logits_f32_d = self.ctx.arena_alloc(&[t_cap as i64, v_local as i64], DType::F32)?;
        let mut all_vals_d = self.ctx.arena_alloc(&[tp_size as i64, t_cap as i64], DType::F32)?;
        let mut all_idxs_d = self.ctx.arena_alloc(&[tp_size as i64, t_cap as i64], DType::I32)?;
        run_lm_head_and_top1(&mut self.ctx, &x_norm, &self.weights.head_nz, &self.tp_comm, &mut logits_f32_d, &mut all_vals_d, &mut all_idxs_d)?;
        if let (Some(ts), Some(p)) = (t_lm, prof_out.as_deref_mut()) {
            self.ctx.sync()?;
            p.lm_head_ms = ts.elapsed().as_secs_f64() * 1e3;
            p.total_ms = t_tot_step.elapsed().as_secs_f64() * 1e3;
        }

        let want_any_logits = my_batch.iter().any(|s| s.want_logits);
        let full_logits_d = if want_any_logits && b > 0 {
            let fl = self.ctx.arena_alloc(&[tp_size as i64, (b * q_len) as i64, v_local as i64], DType::F32)?;
            self.tp_comm.all_gather(logits_f32_d.buf.ptr, fl.buf.ptr, ((b * q_len) * v_local) as u64, DType::F32, self.ctx.stream)?;
            Some(fl)
        } else {
            None
        };

        self.ctx.sync()?;
        if self.tp_rank != 0 || b == 0 {
            return Ok(None);
        }

        let n_top = tp_size * t_cap;
        all_vals_d.buf.copy_to_host(&mut self.pin_vals.as_mut_slice()[..n_top])?;
        all_idxs_d.buf.copy_to_host(&mut self.pin_idxs.as_mut_slice()[..n_top])?;
        let (gtoks, gvals) = reduce_tp_top1(
            &self.pin_vals.as_slice()[..n_top],
            &self.pin_idxs.as_slice()[..n_top],
            tp_size,
            t_cap,
            v_local,
        );
        let full_logits_h = if let Some(fl) = full_logits_d {
            let mut buf = vec![0.0f32; tp_size * b * q_len * v_local];
            fl.buf.copy_to_host(&mut buf)?;
            Some(buf)
        } else {
            None
        };
        let mut outs = Vec::with_capacity(b);
        for (bi, s) in my_batch.iter().enumerate() {
            let r0 = bi * q_len;
            let logits = if s.want_logits {
                let fl = full_logits_h.as_ref().unwrap();
                let mut per_q = Vec::with_capacity(q_len);
                for qi in 0..q_len {
                    let mut v = vec![0.0f32; self.cfg.vocab_size];
                    for tr in 0..tp_size {
                        let src_off = (tr * (b * q_len) + r0 + qi) * v_local;
                        v[tr * v_local..(tr + 1) * v_local].copy_from_slice(&fl[src_off..src_off + v_local]);
                    }
                    per_q.push(v);
                }
                Some(per_q)
            } else {
                None
            };
            outs.push(DecodeSeqOutput {
                greedy_tokens: gtoks[r0..r0 + q_len].to_vec(),
                greedy_logits: gvals[r0..r0 + q_len].to_vec(),
                logits,
            });
        }
        Ok(Some(outs))
    }

    fn get_or_capture_mtp_graph(&mut self, key: MtpGraphKey) -> Result<()> {
        if self.mtp_graphs.contains_key(&key) {
            return Ok(());
        }
        if self.weights.mtp.is_none() || self.kv.mtp_kv_nope.is_none() {
            bail!("MTP graph capture requested without MTP weights/KV");
        }
        let b_cap = key.b_cap;
        let q_len = key.q_len;
        let t_cap = (b_cap * q_len) as i64;
        let bt_cols = key.bt_cols as i64;
        let h = self.cfg.hidden_size as i64;
        let v_local = self.weights.vocab_shard_len as i64;
        let tp_size = self.mode.tp_size() as i64;
        let topk = self.cfg.index_topk as i64;
        let eps = self.cfg.rms_norm_eps as f32;
        let t_dp_pad = pad_dp_tokens(b_cap * q_len, self.mode);
        let max_kv_cap = bt_cols * (KV_BLOCK_SIZE as i64);

        let local_ids_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let h_idx_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let cos32_d = Tensor::zeros(&self.ctx, &[t_cap, 32], DType::F32)?;
        let sin32_d = Tensor::zeros(&self.ctx, &[t_cap, 32], DType::F32)?;
        let slots_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let pos_d = Tensor::zeros(&self.ctx, &[t_cap], DType::I32)?;
        let block_table_d = Tensor::zeros(&self.ctx, &[b_cap as i64, bt_cols], DType::I32)?;

        let cu_sfa_h: Vec<i32> = (0..b_cap).map(|i| ((i + 1) * q_len) as i32).collect();
        let mut cu_qli_h = Vec::with_capacity(b_cap + 1);
        cu_qli_h.push(0i32);
        for i in 0..b_cap {
            cu_qli_h.push(((i + 1) * q_len) as i32);
        }
        let last_idx_h: Vec<i32> = (0..b_cap).map(|i| ((i + 1) * q_len - 1) as i32).collect();
        let seq_kv_init = vec![q_len as i32; b_cap];

        let cu_sfa_d = Tensor::from_slice(self.ctx.device_id, &[b_cap as i64], DType::I32, &cu_sfa_h)?;
        let cu_qli_d = Tensor::from_slice(self.ctx.device_id, &[(b_cap + 1) as i64], DType::I32, &cu_qli_h)?;
        let last_idx_d = Tensor::from_slice(self.ctx.device_id, &[b_cap as i64], DType::I32, &last_idx_h)?;
        let seq_kv_d = Tensor::from_slice(self.ctx.device_id, &[b_cap as i64], DType::I32, &seq_kv_init)?;
        let mut sparse_indices_d = Tensor::zeros(&self.ctx, &[t_cap, 1, topk], DType::I32)?;
        let mut qli_meta_d = Tensor::zeros(&self.ctx, &[1024], DType::I32)?;
        let mut out_all_vals_d = Tensor::zeros(&self.ctx, &[tp_size, b_cap as i64], DType::F32)?;
        let mut out_all_idxs_d = Tensor::zeros(&self.ctx, &[tp_size, b_cap as i64], DType::I32)?;

        self.ctx.sync()?;
        self.ctx.set_use_graph_arena(true);

        let mtp_swap_eh = self.mtp_cfg.swap_eh;
        let mtp_post_norm = self.mtp_cfg.mtp_post_norm;
        let run_body = |ctx: &mut DeviceCtx,
                        weights: &RankWeights,
                        kv: &mut KvCachePool,
                        cfg: &Glm53Config,
                        mode: ParallelMode,
                        global_rank: usize,
                        tp_rank: usize,
                        tp_comm: &HcclHandle,
                        ep_comm: &HcclHandle,
                        last_target_hidden: &Tensor,
                        mtp_hidden_buf: &mut Tensor,
                        sparse_indices_d: &mut Tensor,
                        qli_meta_d: &mut Tensor,
                        out_all_vals_d: &mut Tensor,
                        out_all_idxs_d: &mut Tensor|
         -> Result<()> {
            let mtp_w = weights.mtp.as_ref().unwrap();
            let mtp_kv_nope = kv.mtp_kv_nope.as_mut().unwrap();
            let mtp_kv_rope = kv.mtp_kv_rope.as_mut().unwrap();
            let mtp_ik = kv.mtp_index_k.as_mut().unwrap();
            let mtp_iks = kv.mtp_index_k_scale.as_mut().unwrap();

            ctx.arena_reset_to(0);
            if key.need_sparse {
                ops::quant_lightning_indexer_v3_metadata(
                    ctx,
                    &cu_qli_d,
                    &seq_kv_d,
                    None,
                    cfg.index_n_heads as i64,
                    cfg.index_head_dim as i64,
                    topk,
                    b_cap as i64,
                    q_len as i64,
                    max_kv_cap,
                    1,
                    -1,
                    -1,
                    qli_meta_d,
                )?;
            } else {
                ops::glm53_fill_dense_sparse_indices(ctx, &pos_d, sparse_indices_d, topk)?;
            }

            let mut emb = ctx.arena_alloc(&[t_cap, h], DType::BF16)?;
            ops::embedding(ctx, &weights.embed_shard, &local_ids_d, &mut emb)?;
            tp_comm.all_reduce_sum(emb.buf.ptr, emb.buf.ptr, (t_cap * h) as u64, DType::BF16, ctx.stream)?;

            let mut prev_h = ctx.arena_alloc(&[t_cap, h], DType::BF16)?;
            let h_src = if key.from_target { last_target_hidden } else { &*mtp_hidden_buf };
            ops::index_select(ctx, h_src, 0, &h_idx_d, &mut prev_h)?;

            let mut cat_eh = ctx.arena_alloc(&[t_cap, 2 * h], DType::BF16)?;
            if mtp_swap_eh {
                ops::glm53_fused_mtp_eh_norm_cat(ctx, &prev_h, &mtp_w.hnorm, &emb, &mtp_w.enorm, &mut cat_eh, eps)?;
            } else {
                ops::glm53_fused_mtp_eh_norm_cat(ctx, &emb, &mtp_w.enorm, &prev_h, &mtp_w.hnorm, &mut cat_eh, eps)?;
            }

            let mut hidden = ctx.arena_alloc(&[t_cap, h], DType::BF16)?;
            ops::matmul(ctx, &cat_eh, &mtp_w.eh_proj_nz, &mut hidden)?;

            let mut x_norm = ctx.arena_alloc(&[t_cap, h], DType::BF16)?;
            let mut x_i8 = ctx.arena_alloc(&[t_cap, h], DType::I8)?;
            let mut x_sc = ctx.arena_alloc(&[t_cap], DType::F32)?;
            ops::glm53_fused_rms_norm_bf16_i8(
                ctx, &hidden, &mtp_w.layer.input_layernorm, &mut x_norm, Some((&mut x_i8, &mut x_sc)), eps,
            )?;

            run_layer_forward_full(
                ctx,
                &mtp_w.layer,
                cfg,
                mode,
                global_rank,
                tp_rank,
                tp_comm,
                ep_comm,
                mtp_kv_nope,
                mtp_kv_rope,
                Some((mtp_ik, mtp_iks)),
                &cos32_d,
                &sin32_d,
                &slots_d,
                &block_table_d,
                &cu_sfa_d,
                &cu_qli_d,
                &seq_kv_d,
                q_len as i64,
                key.need_sparse,
                sparse_indices_d,
                if key.need_sparse { Some(qli_meta_d) } else { None },
                &mut hidden,
                &mut x_norm,
                &mut x_i8,
                &mut x_sc,
                &mtp_w.shared_head_norm,
                false,
                t_dp_pad,
                None,
            )?;

            let mut x_last_norm = ctx.arena_alloc(&[b_cap as i64, h], DType::BF16)?;
            ops::index_select(ctx, &x_norm, 0, &last_idx_d, &mut x_last_norm)?;
            let mut dst_mh = mtp_hidden_buf.slice_dim0(0, b_cap as i64);
            let h_recycle = if mtp_post_norm { &x_norm } else { &hidden };
            ops::index_select(ctx, h_recycle, 0, &last_idx_d, &mut dst_mh)?;

            let mut logits_f32_d = ctx.arena_alloc(&[b_cap as i64, v_local], DType::F32)?;
            run_lm_head_and_top1(ctx, &x_last_norm, &weights.head_nz, tp_comm, &mut logits_f32_d, out_all_vals_d, out_all_idxs_d)?;
            Ok(())
        };

        // Warmup eager pass on graph_arena
        run_body(
            &mut self.ctx,
            &self.weights,
            &mut self.kv,
            &self.cfg,
            self.mode,
            self.global_rank,
            self.tp_rank,
            &self.tp_comm,
            &self.ep_comm,
            &self.last_target_hidden,
            &mut self.mtp_hidden_buf,
            &mut sparse_indices_d,
            &mut qli_meta_d,
            &mut out_all_vals_d,
            &mut out_all_idxs_d,
        )?;
        self.ctx.sync()?;

        // Capture Layer 78 MTP AclGraph!
        let weights_ref = &self.weights;
        let kv_ref = &mut self.kv;
        let cfg_ref = &self.cfg;
        let mode = self.mode;
        let gr = self.global_rank;
        let tr = self.tp_rank;
        let tp_c = &self.tp_comm;
        let ep_c = &self.ep_comm;
        let lth_ref = &self.last_target_hidden;
        let mhb_ref = &mut self.mtp_hidden_buf;
        let graph = AclGraph::capture(&mut self.ctx, |ctx| {
            run_body(
                ctx,
                weights_ref,
                kv_ref,
                cfg_ref,
                mode,
                gr,
                tr,
                tp_c,
                ep_c,
                lth_ref,
                mhb_ref,
                &mut sparse_indices_d,
                &mut qli_meta_d,
                &mut out_all_vals_d,
                &mut out_all_idxs_d,
            )
        })?;
        self.ctx.sync()?;
        self.ctx.set_use_graph_arena(false);

        if self.global_rank == 0 {
            tracing::info!(
                "Captured Layer 78 MTP AclGraph (b_cap={}, q_len={}, bt_cols={}, sparse={}, from_target={})",
                key.b_cap, key.q_len, key.bt_cols, key.need_sparse, key.from_target
            );
        }

        self.mtp_graphs.insert(
            key,
            CapturedMtpGraph {
                graph,
                local_ids_d,
                h_idx_d,
                cos32_d,
                sin32_d,
                slots_d,
                pos_d,
                block_table_d,
                _cu_sfa_d: cu_sfa_d,
                _cu_qli_d: cu_qli_d,
                seq_kv_d,
                _last_idx_d: last_idx_d,
                _sparse_indices_d: sparse_indices_d,
                _qli_meta_d: qli_meta_d,
                out_all_vals_d,
                out_all_idxs_d,
            },
        );
        Ok(())
    }

    /// Run Layer 78 recursive MTP (`k_draft = 1..3`)!
    /// Step 0 syncs MTP KV cache with verified `(target_hidden, next_token)` pairs and produces `d_1`.
    /// Steps `1..k_draft` feed `(mtp_hidden, d_j)` recursively into Layer 78 to produce `d_2 .. d_k`!
    fn execute_mtp_sync_and_draft(
        &mut self,
        dp_seqs: &[Vec<MtpSeqSpec>],
        k_draft: usize,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        if self.weights.mtp.is_none() || self.kv.mtp_kv_nope.is_none() {
            bail!("MTP requested but Layer 78 MTP weights or KV cache were not loaded");
        }

        self.ctx.set_current()?;
        self.ctx.set_use_graph_arena(false);

        let my_seqs = &dp_seqs[self.dp_rank];
        let b = my_seqs.len();
        let h = self.cfg.hidden_size as i64;
        let tp_size = self.mode.tp_size();
        let v_local = self.weights.vocab_shard_len;
        let topk = self.cfg.index_topk;
        let eps = self.cfg.rms_norm_eps as f32;
        let pos_off = self.mtp_cfg.pos_offset;

        let mut all_drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(k_draft); b];
        let mut prev_draft_toks = vec![0i32; b];
        let mut cur_mtp_pos: Vec<usize> = my_seqs
            .iter()
            .map(|s| s.mtp_start_pos + s.next_tokens.len() + pos_off)
            .collect();

        // Compute uniform EP8 padding across DP groups for each MTP sub-step.
        // Right-aligned fixed `q_pad` lets ALL mixed-acceptance batches (`B=1..64`) run 100% inside
        // ONE captured Layer 78 AclGraph with ZERO eager fallback and exact bottom-right causal masks!
        for step_j in 0..k_draft {
            let max_ql_dp: usize = if step_j >= 1 {
                1
            } else {
                dp_seqs
                    .iter()
                    .flat_map(|v| v.iter().map(|s| s.next_tokens.len()))
                    .max()
                    .unwrap_or(1)
            };
            let q_pad_opt: Option<usize> = if step_j >= 1 {
                Some(1)
            } else if max_ql_dp == 1 {
                Some(1)
            } else if max_ql_dp <= 1 + k_draft && (1 + k_draft) <= 5 {
                Some(1 + k_draft)
            } else {
                None
            };

            let max_b_dp = dp_seqs.iter().map(|v| v.len()).max().unwrap_or(1).max(1);
            let max_bt_dp = dp_seqs
                .iter()
                .flat_map(|v| v.iter().map(|s| s.block_table.len()))
                .max()
                .unwrap_or(1)
                .max(1);
            let max_kv_dp = dp_seqs
                .iter()
                .flat_map(|v| v.iter().map(|s| s.mtp_start_pos + s.next_tokens.len() + pos_off + step_j))
                .max()
                .unwrap_or(1);

            let b_cap = pick_decode_bucket(max_b_dp);
            let bt_cols_g = pick_bt_cols_bucket(max_bt_dp);
            let need_sparse_g = max_kv_dp > topk;

            let can_graph = !self.disable_graph
                && q_pad_opt.is_some()
                && b_cap <= 64
                && bt_cols_g <= 1024;

            if can_graph {
                let q_len = q_pad_opt.unwrap();
                let t_cap = b_cap * q_len;
                let mut all_toks = vec![0i32; t_cap];
                let mut all_pos = vec![0usize; t_cap];
                let mut all_slots = vec![0i32; t_cap];
                let mut h_idx = vec![0i32; t_cap];
                let mut bt_flat = vec![0i32; b_cap * bt_cols_g];
                let mut skv = vec![q_len as i32; b_cap];

                if step_j == 0 {
                    for (bi, s) in my_seqs.iter().enumerate() {
                        let ql = s.next_tokens.len();
                        let pad_lead = q_len - ql;
                        // Leading dummy rows write safely to scratch block 0 (`slot = 0..pad_lead`)
                        for qi_d in 0..pad_lead {
                            let row = bi * q_len + qi_d;
                            all_slots[row] = qi_d as i32;
                            all_pos[row] = 0;
                            h_idx[row] = 0;
                        }
                        // Right-aligned real verified tokens -> exact bottom-right causal mask for K13, QLI V3 & SFA!
                        for qi in 0..ql {
                            let row = bi * q_len + pad_lead + qi;
                            let p = s.mtp_start_pos + qi + pos_off;
                            all_toks[row] = s.next_tokens[qi];
                            all_pos[row] = p;
                            let blk = s.block_table[p / KV_BLOCK_SIZE];
                            all_slots[row] = blk * (KV_BLOCK_SIZE as i32) + (p % KV_BLOCK_SIZE) as i32;
                            h_idx[row] = (s.prev_batch_idx * self.last_target_q_len + qi) as i32;
                        }
                        bt_flat[bi * bt_cols_g..bi * bt_cols_g + s.block_table.len()].copy_from_slice(&s.block_table);
                        skv[bi] = (s.mtp_start_pos + ql + pos_off) as i32;
                    }
                } else {
                    for (bi, s) in my_seqs.iter().enumerate() {
                        let p = cur_mtp_pos[bi];
                        all_toks[bi] = prev_draft_toks[bi];
                        all_pos[bi] = p;
                        let blk = s.block_table[p / KV_BLOCK_SIZE];
                        all_slots[bi] = blk * (KV_BLOCK_SIZE as i32) + (p % KV_BLOCK_SIZE) as i32;
                        h_idx[bi] = bi as i32;
                        bt_flat[bi * bt_cols_g..bi * bt_cols_g + s.block_table.len()].copy_from_slice(&s.block_table);
                        skv[bi] = (p + 1) as i32;
                        cur_mtp_pos[bi] += 1;
                    }
                }
                // Safe scratch block 0 for padded rows `b..b_cap`
                for bi in b..b_cap {
                    for qi in 0..q_len {
                        all_slots[bi * q_len + qi] = qi as i32;
                        all_pos[bi * q_len + qi] = qi;
                        h_idx[bi * q_len + qi] = 0;
                    }
                }

                let mut local_ids = map_local_embed_ids(&all_toks, self.weights.vocab_shard_start, v_local);
                if self.mtp_cfg.zero_pos0_embed {
                    for (idx, &p) in all_pos.iter().enumerate() {
                        if p == 0 {
                            local_ids[idx] = v_local as i32;
                        }
                    }
                }
                let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&all_pos, self.cfg.rope_theta_val());

                let key = MtpGraphKey {
                    b_cap,
                    q_len,
                    bt_cols: bt_cols_g,
                    need_sparse: need_sparse_g,
                    from_target: step_j == 0,
                };
                self.get_or_capture_mtp_graph(key)?;
                self.ctx.reset_eager_pinned();
                let mg = self.mtp_graphs.get(&key).unwrap();

                self.ctx.copy_slice_to_buf_async(&mg.local_ids_d.buf, &local_ids)?;
                self.ctx.copy_slice_to_buf_async(&mg.h_idx_d.buf, &h_idx)?;
                self.ctx.copy_slice_to_buf_async(&mg.cos32_d.buf, &cos_h)?;
                self.ctx.copy_slice_to_buf_async(&mg.sin32_d.buf, &sin_h)?;
                self.ctx.copy_slice_to_buf_async(&mg.slots_d.buf, &all_slots)?;
                self.ctx.copy_slice_to_buf_async(&mg.block_table_d.buf, &bt_flat)?;
                self.ctx.copy_slice_to_buf_async(&mg.seq_kv_d.buf, &skv)?;
                if !need_sparse_g {
                    let pos_i32: Vec<i32> = all_pos.iter().map(|&p| p as i32).collect();
                    self.ctx.copy_slice_to_buf_async(&mg.pos_d.buf, &pos_i32)?;
                }

                mg.graph.replay(&self.ctx)?;

                let n_top = tp_size * b_cap;
                mg.out_all_vals_d.buf.copy_to_host_async(&mut self.pin_vals.as_mut_slice()[..n_top], self.ctx.stream)?;
                mg.out_all_idxs_d.buf.copy_to_host_async(&mut self.pin_idxs.as_mut_slice()[..n_top], self.ctx.stream)?;
                self.ctx.sync()?;

                if b > 0 {
                    let (dtoks, _) = reduce_tp_top1(
                        &self.pin_vals.as_slice()[..n_top],
                        &self.pin_idxs.as_slice()[..n_top],
                        tp_size,
                        b_cap,
                        v_local,
                    );
                    for bi in 0..b {
                        prev_draft_toks[bi] = dtoks[bi];
                        all_drafts[bi].push(dtoks[bi]);
                    }
                }
                continue;
            }

            // Eager fallback (mixed accepted lengths at B > 1 on step_j == 0, or GLM53_DISABLE_GRAPH=1)
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let mtp_kv_nope = self.kv.mtp_kv_nope.as_mut().unwrap();
            let mtp_kv_rope = self.kv.mtp_kv_rope.as_mut().unwrap();
            let mtp_ik = self.kv.mtp_index_k.as_mut().unwrap();
            let mtp_iks = self.kv.mtp_index_k_scale.as_mut().unwrap();

            self.ctx.arena_reset_to(0);
            self.ctx.reset_eager_pinned();

            let max_t_dp: usize = if step_j == 0 {
                dp_seqs
                    .iter()
                    .map(|v| v.iter().map(|s| s.next_tokens.len()).sum::<usize>().max(1))
                    .max()
                    .unwrap_or(1)
            } else {
                dp_seqs.iter().map(|v| v.len().max(1)).max().unwrap_or(1)
            };
            let t_dp_pad = pad_dp_tokens(max_t_dp, self.mode);
            let is_idle = b == 0;

            let mut toks = Vec::new();
            let mut pos = Vec::new();
            let mut slots = Vec::new();
            let mut h_gather_idx = Vec::new();
            let mut cu_sfa = Vec::new();
            let mut cu_qli = vec![0i32];
            let mut skv = Vec::new();
            let mut last_idx = Vec::new();
            let mut bt_cols = 1usize;
            let mut max_q = 1usize;
            let mut max_kv = 1usize;

            if is_idle {
                toks.push(0);
                pos.push(0);
                slots.push(0);
                h_gather_idx.push(0i32);
                cu_sfa.push(1);
                cu_qli.push(1);
                skv.push(1);
                last_idx.push(0);
            } else if step_j == 0 {
                for s in my_seqs {
                    let ql = s.next_tokens.len();
                    max_q = max_q.max(ql);
                    bt_cols = bt_cols.max(s.block_table.len());
                    for qi in 0..ql {
                        let p = s.mtp_start_pos + qi + pos_off;
                        toks.push(s.next_tokens[qi]);
                        pos.push(p);
                        let blk = s.block_table[p / KV_BLOCK_SIZE];
                        slots.push(blk * (KV_BLOCK_SIZE as i32) + (p % KV_BLOCK_SIZE) as i32);
                        h_gather_idx.push((s.prev_batch_idx * self.last_target_q_len + qi) as i32);
                    }
                    let end_kv = s.mtp_start_pos + ql + pos_off;
                    max_kv = max_kv.max(end_kv);
                    cu_sfa.push(toks.len() as i32);
                    cu_qli.push(toks.len() as i32);
                    skv.push(end_kv as i32);
                    last_idx.push(toks.len() - 1);
                }
            } else {
                for (bi, s) in my_seqs.iter().enumerate() {
                    let p = cur_mtp_pos[bi];
                    bt_cols = bt_cols.max(s.block_table.len());
                    toks.push(prev_draft_toks[bi]);
                    pos.push(p);
                    let blk = s.block_table[p / KV_BLOCK_SIZE];
                    slots.push(blk * (KV_BLOCK_SIZE as i32) + (p % KV_BLOCK_SIZE) as i32);
                    h_gather_idx.push(bi as i32);
                    let end_kv = p + 1;
                    max_kv = max_kv.max(end_kv);
                    cu_sfa.push(toks.len() as i32);
                    cu_qli.push(toks.len() as i32);
                    skv.push(end_kv as i32);
                    last_idx.push(toks.len() - 1);
                    cur_mtp_pos[bi] += 1;
                }
            }

            let b_eff = cu_sfa.len();
            let t_tot = toks.len();
            let mut bt_flat = vec![0i32; b_eff * bt_cols];
            if !is_idle {
                for (bi, s) in my_seqs.iter().enumerate() {
                    bt_flat[bi * bt_cols..bi * bt_cols + s.block_table.len()].copy_from_slice(&s.block_table);
                }
            }
            let need_sparse = max_kv > topk;

            let mut local_ids = map_local_embed_ids(&toks, self.weights.vocab_shard_start, v_local);
            if self.mtp_cfg.zero_pos0_embed {
                for (idx, &p) in pos.iter().enumerate() {
                    if p == 0 {
                        local_ids[idx] = v_local as i32;
                    }
                }
            }
            let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&pos, self.cfg.rope_theta_val());

            let local_ids_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &local_ids)?;
            let h_idx_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &h_gather_idx)?;
            let cos32_d = self.ctx.arena_from_slice_async(&[t_tot as i64, 32], DType::F32, &cos_h)?;
            let sin32_d = self.ctx.arena_from_slice_async(&[t_tot as i64, 32], DType::F32, &sin_h)?;
            let slots_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &slots)?;
            let bt_d = self.ctx.arena_from_slice_async(&[b_eff as i64, bt_cols as i64], DType::I32, &bt_flat)?;
            let cu_sfa_d = self.ctx.arena_from_slice_async(&[b_eff as i64], DType::I32, &cu_sfa)?;
            let cu_qli_d = self.ctx.arena_from_slice_async(&[(b_eff + 1) as i64], DType::I32, &cu_qli)?;
            let seq_kv_d = self.ctx.arena_from_slice_async(&[b_eff as i64], DType::I32, &skv)?;

            let mut sparse_indices_d = self.ctx.arena_alloc(&[t_tot as i64, 1, topk as i64], DType::I32)?;
            if !need_sparse {
                let pos_i32: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
                let pos_d = self.ctx.arena_from_slice_async(&[t_tot as i64], DType::I32, &pos_i32)?;
                ops::glm53_fill_dense_sparse_indices(&self.ctx, &pos_d, &mut sparse_indices_d, topk as i64)?;
            }
            let qli_meta_d = if need_sparse {
                let mut m = self.ctx.arena_zeros(&[1024], DType::I32)?;
                ops::quant_lightning_indexer_v3_metadata(
                    &mut self.ctx, &cu_qli_d, &seq_kv_d, None, self.cfg.index_n_heads as i64,
                    self.cfg.index_head_dim as i64, topk as i64, b_eff as i64, max_q as i64,
                    max_kv as i64, 1, -1, -1, &mut m,
                )?;
                Some(m)
            } else {
                None
            };

            // 1. Embed next tokens (vocab-sharded + TP AllReduce) + gather prev hidden
            let mut emb = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
            ops::embedding(&mut self.ctx, &self.weights.embed_shard, &local_ids_d, &mut emb)?;
            self.tp_comm.all_reduce_sum(emb.buf.ptr, emb.buf.ptr, (t_tot as u64) * (h as u64), DType::BF16, self.ctx.stream)?;

            let mut prev_h = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
            let h_src = if step_j == 0 {
                &self.last_target_hidden
            } else {
                &self.mtp_hidden_buf
            };
            ops::index_select(&mut self.ctx, h_src, 0, &h_idx_d, &mut prev_h)?;

            // 2. K12 fused `cat(RMSNorm(emb, enorm), RMSNorm(prev_h, hnorm))` -> `eh_proj` -> `[T, 6144]`
            let mut cat_eh = self.ctx.arena_alloc(&[t_tot as i64, 2 * h], DType::BF16)?;
            if self.mtp_cfg.swap_eh {
                ops::glm53_fused_mtp_eh_norm_cat(&self.ctx, &prev_h, &mtp_w.hnorm, &emb, &mtp_w.enorm, &mut cat_eh, eps)?;
            } else {
                ops::glm53_fused_mtp_eh_norm_cat(&self.ctx, &emb, &mtp_w.enorm, &prev_h, &mtp_w.hnorm, &mut cat_eh, eps)?;
            }

            let mut hidden = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
            ops::matmul(&mut self.ctx, &cat_eh, &mtp_w.eh_proj_nz, &mut hidden)?;

            // 3. Layer 78 Transformer Block (full-indexer MoE)
            let mut x_norm = self.ctx.arena_alloc(&[t_tot as i64, h], DType::BF16)?;
            let mut x_i8 = self.ctx.arena_alloc(&[t_tot as i64, h], DType::I8)?;
            let mut x_sc = self.ctx.arena_alloc(&[t_tot as i64], DType::F32)?;
            ops::glm53_fused_rms_norm_bf16_i8(
                &self.ctx, &hidden, &mtp_w.layer.input_layernorm, &mut x_norm, Some((&mut x_i8, &mut x_sc)), eps,
            )?;

            run_layer_forward_full(
                &mut self.ctx,
                &mtp_w.layer,
                &self.cfg,
                self.mode,
                self.global_rank,
                self.tp_rank,
                &self.tp_comm,
                &self.ep_comm,
                mtp_kv_nope,
                mtp_kv_rope,
                Some((mtp_ik, mtp_iks)),
                &cos32_d,
                &sin32_d,
                &slots_d,
                &bt_d,
                &cu_sfa_d,
                &cu_qli_d,
                &seq_kv_d,
                max_q as i64,
                need_sparse,
                &mut sparse_indices_d,
                qli_meta_d.as_ref(),
                &mut hidden,
                &mut x_norm,
                &mut x_i8,
                &mut x_sc,
                &mtp_w.shared_head_norm,
                false,
                t_dp_pad,
                None,
            )?;

            // 4. Gather last token per seq -> save MTP hidden for next recursive step + shared target `lm_head`!
            let last_idx_i32: Vec<i32> = last_idx.iter().map(|&i| i as i32).collect();
            let last_idx_d = self.ctx.arena_from_slice_async(&[b_eff as i64], DType::I32, &last_idx_i32)?;
            let mut x_last_norm = self.ctx.arena_alloc(&[b_eff as i64, h], DType::BF16)?;
            ops::index_select(&mut self.ctx, &x_norm, 0, &last_idx_d, &mut x_last_norm)?;
            if !is_idle && b <= 64 {
                let mut dst_mh = self.mtp_hidden_buf.slice_dim0(0, b as i64);
                let h_recycle = if self.mtp_cfg.mtp_post_norm { &x_norm } else { &hidden };
                ops::index_select(&mut self.ctx, h_recycle, 0, &last_idx_d, &mut dst_mh)?;
            }

            let mut logits_f32_d = self.ctx.arena_alloc(&[b_eff as i64, v_local as i64], DType::F32)?;
            let mut all_vals_d = self.ctx.arena_alloc(&[tp_size as i64, b_eff as i64], DType::F32)?;
            let mut all_idxs_d = self.ctx.arena_alloc(&[tp_size as i64, b_eff as i64], DType::I32)?;
            run_lm_head_and_top1(&mut self.ctx, &x_last_norm, &self.weights.head_nz, &self.tp_comm, &mut logits_f32_d, &mut all_vals_d, &mut all_idxs_d)?;

            let n_top = tp_size * b_eff;
            all_vals_d.buf.copy_to_host_async(&mut self.pin_vals.as_mut_slice()[..n_top], self.ctx.stream)?;
            all_idxs_d.buf.copy_to_host_async(&mut self.pin_idxs.as_mut_slice()[..n_top], self.ctx.stream)?;
            self.ctx.sync()?;

            if !is_idle {
                let (dtoks, _) = reduce_tp_top1(
                    &self.pin_vals.as_slice()[..n_top],
                    &self.pin_idxs.as_slice()[..n_top],
                    tp_size,
                    b_eff,
                    v_local,
                );
                for bi in 0..b {
                    prev_draft_toks[bi] = dtoks[bi];
                    all_drafts[bi].push(dtoks[bi]);
                }
            }
        }

        if self.tp_rank == 0 {
            Ok(Some(all_drafts))
        } else {
            Ok(None)
        }
    }
}

// =============================================================================
// Top-Level Glm53Engine (Single-Node 8× & Multi-Node 2×8× RoCE HCCL)
// =============================================================================

pub struct Glm53Engine {
    pub cfg: Glm53Config,
    pub mode: ParallelMode,
    pub cluster: ClusterConfig,
    pub num_kv_blocks: usize,
    pub mtp_enabled: bool,
    _acl_rt: AclRuntime,
    cmd_txs: Vec<mpsc::Sender<WorkerCmd>>,
    workers: Vec<JoinHandle<()>>,
    cluster_master: Option<Mutex<ClusterMaster>>,
    cluster_worker: Option<Mutex<ClusterWorker>>,
}

impl Glm53Engine {
    pub fn load(model_dir: &str, mode: ParallelMode, load_mtp: bool) -> Result<Self> {
        Self::load_with_cluster(model_dir, mode, load_mtp, ClusterConfig::single_node())
    }

    pub fn load_with_cluster(
        model_dir: &str,
        mode: ParallelMode,
        load_mtp: bool,
        cluster: ClusterConfig,
    ) -> Result<Self> {
        let t_start = Instant::now();
        cluster.validate_for_mode(mode)?;
        let cfg = Glm53Config::from_model_dir(model_dir)?;
        cfg.validate_sharding(mode)?;
        let store = Arc::new(SafeTensorsStore::open(model_dir)?);
        let acl_rt = AclRuntime::init()?;
        let ndev = AclRuntime::device_count()? as usize;
        let local_world = mode.local_world_size();
        if ndev < local_world {
            bail!(
                "GLM-5.3 ({}) requires {local_world} local Ascend 910B1 NPUs per node, detected {ndev}",
                mode.name()
            );
        }

        let disable_graph = std::env::var("GLM53_DISABLE_GRAPH").map(|v| v == "1").unwrap_or(false);
        let mtp_cfg = MtpConfig::default();
        let qli_meta_outside_graph = std::env::var("GLM53_QLI_META_OUTSIDE_GRAPH")
            .map(|v| v == "1")
            .unwrap_or(false);

        let local_devs = [0i32, 1, 2, 3, 4, 5, 6, 7];
        let mut cluster_master: Option<ClusterMaster> = None;
        let mut cluster_worker: Option<ClusterWorker> = None;

        // Initialize HCCL communicators:
        // - Single-node Perf (DP1/TP8/EP8): single shared 8-card HCCS communicator
        // - Single-node Throughput (DP2/TP4/EP8): 8-card EP + two 4-card TP communicators ([0..4], [4..8])
        // - Multi-node ClusterPerf (DP1/TP16/EP16): single shared 16-card RoCE HCCL communicator via HcclCommInitRootInfo
        // - Multi-node ClusterThroughput (DP2/TP8/EP16): 16-card RoCE EP communicator + intra-node 8-card HCCS TP8 per node!
        let (ep_comms, tp_comms): (Vec<Arc<HcclHandle>>, Vec<Arc<HcclHandle>>) = if !mode.is_multinode() {
            tracing::info!("Initializing single-node HCCL communicators ({mode:?}) across 8x Ascend 910B1...");
            let ep: Vec<Arc<HcclHandle>> = HcclHandle::init_all(&local_devs)?
                .into_iter()
                .map(Arc::new)
                .collect();
            let tp = if mode.dp_size() == 1 {
                ep.clone()
            } else {
                let mut v: Vec<Arc<HcclHandle>> = HcclHandle::init_all(&[0, 1, 2, 3])?
                    .into_iter()
                    .map(Arc::new)
                    .collect();
                v.extend(
                    HcclHandle::init_all(&[4, 5, 6, 7])?
                        .into_iter()
                        .map(Arc::new),
                );
                v
            };
            (ep, tp)
        } else {
            let model_fp = ModelFingerprint::from_cfg(&cfg, load_mtp);
            let rank_offset = mode.global_rank(cluster.node_rank, 0);
            let ep_root_info = if cluster.is_master() {
                let info = HcclHandle::get_root_info_on_device(0)?;
                let master = ClusterMaster::accept_and_bootstrap(&cluster, mode, &model_fp, &info)?;
                cluster_master = Some(master);
                info
            } else {
                let (worker, info) = ClusterWorker::connect_and_bootstrap(&cluster, mode, &model_fp)?;
                cluster_worker = Some(worker);
                info
            };

            tracing::info!(
                "Node {}/{} initializing {}-rank RoCE HCCL EP communicator (global ranks {}..{})...",
                cluster.node_rank,
                cluster.nnodes,
                mode.world_size(),
                rank_offset,
                rank_offset + local_world
            );
            let ep: Vec<Arc<HcclHandle>> = HcclHandle::init_root_info_parallel(
                &local_devs,
                mode.world_size(),
                rank_offset,
                &ep_root_info,
            )?
            .into_iter()
            .map(Arc::new)
            .collect();

            let tp = if mode.tp_is_intranode() {
                tracing::info!(
                    "Node {}/{} initializing intra-node HCCS TP{} communicator for DP replica {}...",
                    cluster.node_rank,
                    cluster.nnodes,
                    mode.tp_size(),
                    mode.dp_rank(rank_offset)
                );
                HcclHandle::init_all(&local_devs)?
                    .into_iter()
                    .map(Arc::new)
                    .collect()
            } else {
                ep.clone()
            };
            (ep, tp)
        };

        let mut cmd_txs = Vec::with_capacity(local_world);
        let mut cmd_rxs = Vec::with_capacity(local_world);
        let mut phase2_txs = Vec::with_capacity(local_world);
        let mut phase2_rxs = Vec::with_capacity(local_world);
        for _ in 0..local_world {
            let (tx, rx) = mpsc::channel::<WorkerCmd>();
            cmd_txs.push(tx);
            cmd_rxs.push(rx);
            let (p2_tx, p2_rx) = mpsc::channel::<Result<(usize, bool)>>();
            phase2_txs.push(p2_tx);
            phase2_rxs.push(p2_rx);
        }

        let (phase1_tx, phase1_rx) = mpsc::channel::<Result<(usize, usize, bool)>>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(usize, usize, bool)>>();
        let mut workers = Vec::with_capacity(local_world);

        let eager_arena_bytes = 960 * 1024 * 1024usize;
        let graph_arena_bytes = 256 * 1024 * 1024usize;
        let driver_headroom = match mode {
            ParallelMode::Perf => 1408 * 1024 * 1024usize,
            ParallelMode::ClusterPerf => 1664 * 1024 * 1024usize,
            ParallelMode::Throughput => 2176 * 1024 * 1024usize,
            ParallelMode::ClusterThroughput => 2432 * 1024 * 1024usize,
        };
        let reserve_bytes = eager_arena_bytes + graph_arena_bytes + driver_headroom;
        let node_rank = cluster.node_rank;

        for local_rank in 0..local_world {
            let global_rank = mode.global_rank(node_rank, local_rank);
            let rx = cmd_rxs.remove(0);
            let p2_rx = phase2_rxs.remove(0);
            let cfg_c = cfg.clone();
            let store_c = Arc::clone(&store);
            let ep_comm = Arc::clone(&ep_comms[local_rank]);
            let tp_comm = Arc::clone(&tp_comms[local_rank]);
            let dp_rank = mode.dp_rank(global_rank);
            let tp_rank = mode.tp_rank(global_rank);
            let phase1_tx_c = phase1_tx.clone();
            let init_tx_c = init_tx.clone();

            let handle = std::thread::Builder::new()
                .name(format!("glm53-n{node_rank}-npu{local_rank}-r{global_rank}"))
                .spawn(move || {
                    let res = (|| -> Result<RankWorker> {
                        let mut ctx = DeviceCtx::new(local_rank as i32, 256 * 1024 * 1024)?;

                        let weights = RankWeights::load(&store_c, &cfg_c, mode, global_rank, load_mtp, &mut ctx)?;
                        let has_mtp = weights.mtp.is_some();

                        // Phase 1: measure local free HBM on this card and report to coordinator for
                        // cluster-wide uniform KV block count agreement before allocating KV pool!
                        let (free_b, _total_b) = ctx.mem_info()?;
                        let _ = phase1_tx_c.send(Ok((local_rank, free_b, has_mtp)));

                        let (num_blocks, agreed_mtp) = p2_rx
                            .recv()
                            .map_err(|_| anyhow::anyhow!("Phase 2 KV plan channel closed on rank {global_rank}"))??;

                        let kv = KvCachePool::allocate(&ctx, &cfg_c, num_blocks, agreed_mtp)?;
                        ctx.init_arena(eager_arena_bytes)?;
                        ctx.init_graph_arena(graph_arena_bytes)?;

                        // Persistent MTP hidden caches (`[320, 6144]` = 3.75 MiB, `[64, 6144]` = 0.75 MiB)
                        let last_target_hidden = Tensor::zeros(&ctx, &[320, cfg_c.hidden_size as i64], DType::BF16)?;
                        let mtp_hidden_buf = Tensor::zeros(&ctx, &[64, cfg_c.hidden_size as i64], DType::BF16)?;

                        // Pre-warm QLI V3 AICPU metadata `.so` once on each device
                        {
                            let cu_q = ctx.arena_from_slice(&[2], DType::I32, &[0i32, 1])?;
                            let sk = ctx.arena_from_slice(&[1], DType::I32, &[256i32])?;
                            let mut m = ctx.arena_zeros(&[1024], DType::I32)?;
                            ops::quant_lightning_indexer_v3_metadata(
                                &mut ctx, &cu_q, &sk, None, cfg_c.index_n_heads as i64,
                                cfg_c.index_head_dim as i64, cfg_c.index_topk as i64, 1, 1, 256, 1, -1, -1, &mut m,
                            )?;
                            ctx.sync()?;
                            ctx.arena_reset_to(0);
                        }

                        if local_rank == 0 {
                            let (f2, t2) = ctx.mem_info()?;
                            tracing::info!(
                                "Node {node_rank} (global rank {global_rank}) ready: KV blocks={} ({} tokens/DP), HBM free={:.2}/{:.2} GiB, graph={}, mtp={}",
                                num_blocks,
                                num_blocks * KV_BLOCK_SIZE,
                                f2 as f64 / (1024.0 * 1024.0 * 1024.0),
                                t2 as f64 / (1024.0 * 1024.0 * 1024.0),
                                !disable_graph,
                                agreed_mtp
                            );
                        }

                        let pin_cap = mode.tp_size().max(8) * 512;
                        let pin_vals = PinnedBuf::alloc_zeroed(pin_cap)?;
                        let pin_idxs = PinnedBuf::alloc_zeroed(pin_cap)?;

                        Ok(RankWorker {
                            cfg: cfg_c,
                            mode,
                            global_rank,
                            dp_rank,
                            tp_rank,
                            ctx,
                            weights,
                            kv,
                            tp_comm,
                            ep_comm,
                            graphs: HashMap::new(),
                            mtp_graphs: HashMap::new(),
                            disable_graph,
                            pin_vals,
                            pin_idxs,
                            last_target_hidden,
                            last_target_q_len: 1,
                            mtp_hidden_buf,
                            mtp_cfg,
                            qli_meta_outside_graph,
                        })
                    })();

                    let mut worker = match res {
                        Ok(w) => {
                            let _ = init_tx_c.send(Ok((global_rank, w.kv.num_blocks, w.kv.mtp_kv_nope.is_some())));
                            w
                        }
                        Err(e) => {
                            let _ = phase1_tx_c.send(Err(anyhow::anyhow!("{e:#}")));
                            let _ = init_tx_c.send(Err(e));
                            return;
                        }
                    };

                    // Persistent command loop
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            WorkerCmd::Prefill { dp_batches, save_hidden_for_mtp, reply } => {
                                let r = worker.execute_prefill(&dp_batches, save_hidden_for_mtp);
                                if let Some(tx) = reply {
                                    let _ = tx.send(r.map(|o| vec![o.unwrap_or_default()]));
                                } else if let Err(e) = r {
                                    tracing::error!("Rank {} Prefill error: {e:#}", worker.global_rank);
                                }
                            }
                            WorkerCmd::DecodeStep { dp_batches, q_len, save_hidden_for_mtp, reply } => {
                                let r = worker.execute_decode_step(&dp_batches, q_len, save_hidden_for_mtp, None);
                                if let Some(tx) = reply {
                                    let _ = tx.send(r.map(|o| vec![o.unwrap_or_default()]));
                                } else if let Err(e) = r {
                                    tracing::error!("Rank {} DecodeStep error: {e:#}", worker.global_rank);
                                }
                            }
                            WorkerCmd::MtpSyncAndDraft { dp_seqs, k_draft, reply } => {
                                let r = worker.execute_mtp_sync_and_draft(&dp_seqs, k_draft);
                                if let Some(tx) = reply {
                                    let _ = tx.send(r.map(|o| vec![o.unwrap_or_default()]));
                                } else if let Err(e) = r {
                                    tracing::error!("Rank {} MtpSyncAndDraft error: {e:#}", worker.global_rank);
                                }
                            }
                            WorkerCmd::ProfileDecode { dp_batches, q_len, reply } => {
                                let mut p = StepProfile::default();
                                let r = worker.execute_decode_step(&dp_batches, q_len, false, Some(&mut p));
                                if let Some(tx) = reply {
                                    let _ = tx.send(r.map(|_| p));
                                }
                            }
                            WorkerCmd::SetMtpConfig { cfg, reply } => {
                                worker.mtp_cfg = cfg;
                                worker.mtp_graphs.clear();
                                if let Some(tx) = reply {
                                    let _ = tx.send(Ok(()));
                                }
                            }
                            WorkerCmd::SetDisableGraph { disable, reply } => {
                                worker.disable_graph = disable;
                                if let Some(tx) = reply {
                                    let _ = tx.send(Ok(()));
                                }
                            }
                            WorkerCmd::ProbeMoeAmax { dp_batches, q_len, reply } => {
                                let mut p = StepProfile {
                                    probe_amax: true,
                                    ..Default::default()
                                };
                                let r = worker.execute_decode_step(&dp_batches, q_len, false, Some(&mut p));
                                if let Some(tx) = reply {
                                    let _ = tx.send(r.map(|_| p.moe_amax));
                                }
                            }
                            WorkerCmd::Shutdown => break,
                        }
                    }
                })?;
            workers.push(handle);
        }

        // Collect Phase 1 memory reports from all 8 local NPUs
        let mut local_min_free = usize::MAX;
        let mut local_all_mtp = true;
        for _ in 0..local_world {
            let (_lr, free_b, has_mtp) = phase1_rx.recv()??;
            local_min_free = local_min_free.min(free_b);
            local_all_mtp &= has_mtp;
        }

        let local_recommended = KvCachePool::recommend_blocks(&cfg, local_min_free, reserve_bytes, local_all_mtp);
        let env_kv_override = std::env::var("GLM53_KV_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());

        // Negotiate cluster-wide uniform (num_kv_blocks, mtp_enabled) before Phase 2 KV allocation
        let kv_plan: Result<(usize, bool)> = if let Some(ref mut master) = cluster_master {
            master.negotiate_kv_plan(local_recommended, local_all_mtp, env_kv_override)
        } else if let Some(ref mut worker) = cluster_worker {
            worker.report_and_receive_kv_plan(local_min_free, local_recommended, local_all_mtp)
        } else {
            Ok((env_kv_override.unwrap_or(local_recommended), local_all_mtp))
        };

        let (agreed_blocks, agreed_mtp) = match kv_plan {
            Ok(p) => {
                for tx in &phase2_txs {
                    let _ = tx.send(Ok(p));
                }
                p
            }
            Err(e) => {
                for tx in &phase2_txs {
                    let _ = tx.send(Err(anyhow::anyhow!("{e:#}")));
                }
                return Err(e);
            }
        };

        let mut num_kv_blocks = agreed_blocks;
        let mut mtp_enabled = agreed_mtp;
        for _ in 0..local_world {
            let (_rank, nb, hm) = init_rx.recv()??;
            num_kv_blocks = nb;
            mtp_enabled = hm;
        }
        tracing::info!(
            "GLM-5.3 Engine node {}/{} initialized ({}, world={}, kv_blocks={}, mtp={}) in {:.2}s",
            cluster.node_rank,
            cluster.nnodes,
            mode.name(),
            mode.world_size(),
            num_kv_blocks,
            mtp_enabled,
            t_start.elapsed().as_secs_f64()
        );

        Ok(Self {
            cfg,
            mode,
            cluster,
            num_kv_blocks,
            mtp_enabled,
            _acl_rt: acl_rt,
            cmd_txs,
            workers,
            cluster_master: cluster_master.map(Mutex::new),
            cluster_worker: cluster_worker.map(Mutex::new),
        })
    }

    fn prefill_local(
        &self,
        dp_batches: Vec<Vec<PrefillSeqInput>>,
        save_hidden_for_mtp: bool,
    ) -> Result<Vec<(usize, Vec<PrefillSeqOutput>)>> {
        let local_world = self.mode.local_world_size();
        let leaders = self.mode.local_dp_leaders(self.cluster.node_rank);
        let mut rxs: Vec<(Option<usize>, mpsc::Receiver<Result<Vec<Vec<PrefillSeqOutput>>>>)> =
            Vec::with_capacity(leaders.len().max(1));
        for lr in 0..local_world {
            let leader_dp = leaders.iter().find(|&&(l, _)| l == lr).map(|&(_, dp)| dp);
            let need_reply = leader_dp.is_some() || (leaders.is_empty() && lr == 0);
            let reply = if need_reply {
                let (tx, rx) = mpsc::channel();
                rxs.push((leader_dp, rx));
                Some(tx)
            } else {
                None
            };
            self.cmd_txs[lr].send(WorkerCmd::Prefill {
                dp_batches: dp_batches.clone(),
                save_hidden_for_mtp,
                reply,
            })?;
        }
        let mut out = Vec::with_capacity(leaders.len());
        for (dp_opt, rx) in rxs {
            let mut v = rx.recv()??;
            if let Some(dp_rank) = dp_opt {
                out.push((dp_rank, v.pop().unwrap_or_default()));
            }
        }
        Ok(out)
    }

    fn decode_step_local(
        &self,
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        save_hidden_for_mtp: bool,
    ) -> Result<Vec<(usize, Vec<DecodeSeqOutput>)>> {
        let local_world = self.mode.local_world_size();
        let leaders = self.mode.local_dp_leaders(self.cluster.node_rank);
        let mut rxs: Vec<(Option<usize>, mpsc::Receiver<Result<Vec<Vec<DecodeSeqOutput>>>>)> =
            Vec::with_capacity(leaders.len().max(1));
        for lr in 0..local_world {
            let leader_dp = leaders.iter().find(|&&(l, _)| l == lr).map(|&(_, dp)| dp);
            let need_reply = leader_dp.is_some() || (leaders.is_empty() && lr == 0);
            let reply = if need_reply {
                let (tx, rx) = mpsc::channel();
                rxs.push((leader_dp, rx));
                Some(tx)
            } else {
                None
            };
            self.cmd_txs[lr].send(WorkerCmd::DecodeStep {
                dp_batches: dp_batches.clone(),
                q_len,
                save_hidden_for_mtp,
                reply,
            })?;
        }
        let mut out = Vec::with_capacity(leaders.len());
        for (dp_opt, rx) in rxs {
            let mut v = rx.recv()??;
            if let Some(dp_rank) = dp_opt {
                out.push((dp_rank, v.pop().unwrap_or_default()));
            }
        }
        Ok(out)
    }

    fn mtp_sync_and_draft_local(
        &self,
        dp_seqs: Vec<Vec<MtpSeqSpec>>,
        k_draft: usize,
    ) -> Result<Vec<(usize, Vec<Vec<i32>>)>> {
        let local_world = self.mode.local_world_size();
        let leaders = self.mode.local_dp_leaders(self.cluster.node_rank);
        let mut rxs: Vec<(Option<usize>, mpsc::Receiver<Result<Vec<Vec<Vec<i32>>>>>)> =
            Vec::with_capacity(leaders.len().max(1));
        for lr in 0..local_world {
            let leader_dp = leaders.iter().find(|&&(l, _)| l == lr).map(|&(_, dp)| dp);
            let need_reply = leader_dp.is_some() || (leaders.is_empty() && lr == 0);
            let reply = if need_reply {
                let (tx, rx) = mpsc::channel();
                rxs.push((leader_dp, rx));
                Some(tx)
            } else {
                None
            };
            self.cmd_txs[lr].send(WorkerCmd::MtpSyncAndDraft {
                dp_seqs: dp_seqs.clone(),
                k_draft,
                reply,
            })?;
        }
        let mut out = Vec::with_capacity(leaders.len());
        for (dp_opt, rx) in rxs {
            let mut v = rx.recv()??;
            if let Some(dp_rank) = dp_opt {
                out.push((dp_rank, v.pop().unwrap_or_default()));
            }
        }
        Ok(out)
    }

    fn profile_decode_local(&self, dp_batches: Vec<Vec<DecodeSeqInput>>, q_len: usize) -> Result<StepProfile> {
        let (tx0, rx0) = mpsc::channel();
        for lr in 0..self.mode.local_world_size() {
            self.cmd_txs[lr].send(WorkerCmd::ProfileDecode {
                dp_batches: dp_batches.clone(),
                q_len,
                reply: if lr == 0 { Some(tx0.clone()) } else { None },
            })?;
        }
        rx0.recv()?
    }

    fn set_mtp_config_local(&self, cfg: MtpConfig) -> Result<()> {
        let local_world = self.mode.local_world_size();
        let mut rxs = Vec::with_capacity(local_world);
        for lr in 0..local_world {
            let (tx, rx) = mpsc::channel();
            rxs.push(rx);
            self.cmd_txs[lr].send(WorkerCmd::SetMtpConfig { cfg, reply: Some(tx) })?;
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    fn set_disable_graph_local(&self, disable: bool) -> Result<()> {
        let local_world = self.mode.local_world_size();
        let mut rxs = Vec::with_capacity(local_world);
        for lr in 0..local_world {
            let (tx, rx) = mpsc::channel();
            rxs.push(rx);
            self.cmd_txs[lr].send(WorkerCmd::SetDisableGraph { disable, reply: Some(tx) })?;
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    fn probe_moe_amax_local(&self, dp_batches: Vec<Vec<DecodeSeqInput>>, q_len: usize) -> Result<MoeAmaxStats> {
        let (tx0, rx0) = mpsc::channel();
        for lr in 0..self.mode.local_world_size() {
            self.cmd_txs[lr].send(WorkerCmd::ProbeMoeAmax {
                dp_batches: dp_batches.clone(),
                q_len,
                reply: if lr == 0 { Some(tx0.clone()) } else { None },
            })?;
        }
        rx0.recv()?
    }

    /// Run the lockstep worker loop on non-master cluster nodes (`node_rank > 0`) until master shuts down.
    pub fn serve_cluster_worker(&self) -> Result<()> {
        let worker_mtx = self
            .cluster_worker
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("serve_cluster_worker called on non-worker node"))?;
        let mut worker = worker_mtx.lock().unwrap();
        tracing::info!(
            "Cluster worker node {} entering lockstep serving loop (mode={}, kv_blocks={}, mtp={})",
            self.cluster.node_rank,
            self.mode.name(),
            self.num_kv_blocks,
            self.mtp_enabled
        );
        loop {
            let cmd = worker.recv_cmd()?;
            match cmd {
                ClusterStepCmd::Prefill {
                    dp_batches,
                    save_hidden_for_mtp,
                } => {
                    let resp = match self.prefill_local(dp_batches, save_hidden_for_mtp) {
                        Ok(outs) => ClusterStepResp::Prefill(outs),
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::DecodeStep {
                    dp_batches,
                    q_len,
                    save_hidden_for_mtp,
                } => {
                    let resp = match self.decode_step_local(dp_batches, q_len, save_hidden_for_mtp) {
                        Ok(outs) => ClusterStepResp::DecodeStep(outs),
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::MtpSyncAndDraft { dp_seqs, k_draft } => {
                    let resp = match self.mtp_sync_and_draft_local(dp_seqs, k_draft) {
                        Ok(outs) => ClusterStepResp::MtpSyncAndDraft(outs),
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::ProfileDecode { dp_batches, q_len } => {
                    let resp = match self.profile_decode_local(dp_batches, q_len) {
                        Ok(_) => ClusterStepResp::Ack,
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::SetMtpConfig { cfg } => {
                    let resp = match self.set_mtp_config_local(cfg) {
                        Ok(()) => ClusterStepResp::Ack,
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::SetDisableGraph { disable } => {
                    let resp = match self.set_disable_graph_local(disable) {
                        Ok(()) => ClusterStepResp::Ack,
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
                }
                ClusterStepCmd::ProbeMoeAmax { dp_batches, q_len } => {
                    let resp = match self.probe_moe_amax_local(dp_batches, q_len) {
                        Ok(_) => ClusterStepResp::Ack,
                        Err(e) => ClusterStepResp::Err(format!("{e:#}")),
                    };
                    worker.send_resp(&resp)?;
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

    pub fn prefill(
        &self,
        dp_batches: Vec<Vec<PrefillSeqInput>>,
        save_hidden_for_mtp: bool,
    ) -> Result<Vec<Vec<PrefillSeqOutput>>> {
        let dp_size = self.mode.dp_size();
        assert_eq!(dp_batches.len(), dp_size);
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::Prefill {
                dp_batches: dp_batches.clone(),
                save_hidden_for_mtp,
            })?;
        }
        let local_outs = self.prefill_local(dp_batches, save_hidden_for_mtp)?;
        let mut by_dp: Vec<Option<Vec<PrefillSeqOutput>>> = vec![None; dp_size];
        for (dp_rank, outs) in local_outs {
            by_dp[dp_rank] = Some(outs);
        }
        if let Some(ref mut m) = master_guard {
            for (_node_rank, resp) in m.collect_resps()? {
                match resp {
                    ClusterStepResp::Prefill(remote_outs) => {
                        for (dp_rank, outs) in remote_outs {
                            by_dp[dp_rank] = Some(outs);
                        }
                    }
                    other => bail!("Unexpected cluster prefill response: {other:?}"),
                }
            }
        }
        Ok(by_dp.into_iter().map(|o| o.unwrap_or_default()).collect())
    }

    pub fn decode_step(
        &self,
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        save_hidden_for_mtp: bool,
    ) -> Result<Vec<Vec<DecodeSeqOutput>>> {
        let dp_size = self.mode.dp_size();
        assert_eq!(dp_batches.len(), dp_size);
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::DecodeStep {
                dp_batches: dp_batches.clone(),
                q_len,
                save_hidden_for_mtp,
            })?;
        }
        let local_outs = self.decode_step_local(dp_batches, q_len, save_hidden_for_mtp)?;
        let mut by_dp: Vec<Option<Vec<DecodeSeqOutput>>> = vec![None; dp_size];
        for (dp_rank, outs) in local_outs {
            by_dp[dp_rank] = Some(outs);
        }
        if let Some(ref mut m) = master_guard {
            for (_node_rank, resp) in m.collect_resps()? {
                match resp {
                    ClusterStepResp::DecodeStep(remote_outs) => {
                        for (dp_rank, outs) in remote_outs {
                            by_dp[dp_rank] = Some(outs);
                        }
                    }
                    other => bail!("Unexpected cluster decode response: {other:?}"),
                }
            }
        }
        Ok(by_dp.into_iter().map(|o| o.unwrap_or_default()).collect())
    }

    pub fn mtp_sync_and_draft(
        &self,
        dp_seqs: Vec<Vec<MtpSeqSpec>>,
        k_draft: usize,
    ) -> Result<Vec<Vec<Vec<i32>>>> {
        let dp_size = self.mode.dp_size();
        assert_eq!(dp_seqs.len(), dp_size);
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::MtpSyncAndDraft {
                dp_seqs: dp_seqs.clone(),
                k_draft,
            })?;
        }
        let local_outs = self.mtp_sync_and_draft_local(dp_seqs, k_draft)?;
        let mut by_dp: Vec<Option<Vec<Vec<i32>>>> = vec![None; dp_size];
        for (dp_rank, outs) in local_outs {
            by_dp[dp_rank] = Some(outs);
        }
        if let Some(ref mut m) = master_guard {
            for (_node_rank, resp) in m.collect_resps()? {
                match resp {
                    ClusterStepResp::MtpSyncAndDraft(remote_outs) => {
                        for (dp_rank, outs) in remote_outs {
                            by_dp[dp_rank] = Some(outs);
                        }
                    }
                    other => bail!("Unexpected cluster MTP response: {other:?}"),
                }
            }
        }
        Ok(by_dp.into_iter().map(|o| o.unwrap_or_default()).collect())
    }

    pub fn profile_decode(&self, dp_batches: Vec<Vec<DecodeSeqInput>>, q_len: usize) -> Result<StepProfile> {
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::ProfileDecode {
                dp_batches: dp_batches.clone(),
                q_len,
            })?;
        }
        let prof = self.profile_decode_local(dp_batches, q_len)?;
        if let Some(ref mut m) = master_guard {
            let _ = m.collect_resps()?;
        }
        Ok(prof)
    }

    pub fn set_mtp_config(&self, cfg: MtpConfig) -> Result<()> {
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::SetMtpConfig { cfg })?;
        }
        self.set_mtp_config_local(cfg)?;
        if let Some(ref mut m) = master_guard {
            let _ = m.collect_resps()?;
        }
        Ok(())
    }

    pub fn set_disable_graph(&self, disable: bool) -> Result<()> {
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::SetDisableGraph { disable })?;
        }
        self.set_disable_graph_local(disable)?;
        if let Some(ref mut m) = master_guard {
            let _ = m.collect_resps()?;
        }
        Ok(())
    }

    pub fn probe_moe_amax(&self, dp_batches: Vec<Vec<DecodeSeqInput>>, q_len: usize) -> Result<MoeAmaxStats> {
        let mut master_guard = self.cluster_master.as_ref().map(|m| m.lock().unwrap());
        if let Some(ref mut m) = master_guard {
            m.broadcast_cmd(&ClusterStepCmd::ProbeMoeAmax {
                dp_batches: dp_batches.clone(),
                q_len,
            })?;
        }
        let stats = self.probe_moe_amax_local(dp_batches, q_len)?;
        if let Some(ref mut m) = master_guard {
            let _ = m.collect_resps()?;
        }
        Ok(stats)
    }

    /// Pre-capture critical `B=1` decode & Layer 78 MTP `AclGraph` buckets into scratch block 0
    /// so the very first user request runs at full warmed-up peak tok/s with zero cold-capture spike!
    pub fn warmup_graphs(&self, spec_k: usize) -> Result<()> {
        let t0 = Instant::now();
        let dp_size = self.mode.dp_size();
        let make_dec = |q_len: usize| -> Vec<Vec<DecodeSeqInput>> {
            (0..dp_size)
                .map(|_| {
                    vec![DecodeSeqInput {
                        token_ids: vec![100; q_len],
                        start_pos: 16,
                        block_table: vec![0i32; 2],
                        want_logits: false,
                    }]
                })
                .collect()
        };
        let _ = self.decode_step(make_dec(1), 1, self.mtp_enabled && spec_k > 0)?;
        if self.mtp_enabled && spec_k > 0 {
            let q_ver = 1 + spec_k;
            let _ = self.decode_step(make_dec(q_ver), q_ver, true)?;
            for m_len in [1usize, q_ver] {
                let dp_specs: Vec<Vec<MtpSeqSpec>> = (0..dp_size)
                    .map(|_| {
                        vec![MtpSeqSpec {
                            prev_batch_idx: 0,
                            next_tokens: vec![100; m_len],
                            mtp_start_pos: 16,
                            block_table: vec![0i32; 2],
                        }]
                    })
                    .collect();
                let _ = self.mtp_sync_and_draft(dp_specs, spec_k)?;
            }
        }
        tracing::info!(
            "Pre-captured B=1 target + MTP (K={spec_k}) AclGraph buckets in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

impl Drop for Glm53Engine {
    fn drop(&mut self) {
        if let Some(ref master_mtx) = self.cluster_master {
            if let Ok(mut m) = master_mtx.lock() {
                let _ = m.broadcast_cmd(&ClusterStepCmd::Shutdown);
                let _ = m.collect_resps();
            }
        }
        for tx in &self.cmd_txs {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
