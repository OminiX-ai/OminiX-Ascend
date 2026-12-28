//! Pure-Rust Huawei Ascend 910B Inference Engine for Mistral 5 Flash
//! (`NemoChonk-Flash-422B-A24B-Preview`) — 52-Block Wide-Residual Hybrid GDP + DSA +
//! Latent MXFP4 MoE + Depth-3 Sequential MTP Speculative Decoding.

#[path = "../../ascend_kernels/worker_start.rs"]
mod worker_start;
use worker_start::{Report, Starting};

use anyhow::{bail, Result};
use half::bf16;
use std::collections::HashMap;
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::cann::AclGraph;
use crate::cache::{BlockCache, DsaCache, GdpState, ModelCache, SeqDecodeGraph};
use crate::cann::{ops, AclRuntime, DType, DeviceCtx, Tensor};
use crate::cluster::{init_rank_comms, maybe_all_reduce_sum, ClusterConfig, RankComms};
use crate::config::Mistral5Config;
use crate::vision::Mistral5Vision;
use crate::weights::{
    load_config_and_index, load_host_embedding, load_rank_weights, DecoderBlockWeights,
    DenseFfnWeights, DsaWeights, FfnWeights, GdpWeights, HostEmbedding, LatentMoeWeights,
    MixerWeights, MtpWeights, RankWeights, WideResidualConn,
};

// =============================================================================
// Per-Rank NPU Execution Core (owns 1 NPU's DeviceCtx, Weights, Comms, Caches)
// =============================================================================

const DENSE_GRAPH_KEYS: usize = 1024;

// The static graph computes dense Cube attention. Eager attention uses
// vector kernels below 32 keys and the Lightning Indexer above top-k.
// Never replay the dense graph across either boundary.
fn dense_graph_range(end: usize, index_topk: Option<usize>) -> bool {
    (32..=DENSE_GRAPH_KEYS).contains(&end) && index_topk.is_none_or(|k| end <= k)
}

static GRAPH_REPLAYS: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

/// T=1 and T=4 replay counts on the TP leader for the hardware parity test.
#[doc(hidden)]
pub fn graph_replays() -> [usize; 2] {
    std::array::from_fn(|i| GRAPH_REPLAYS[i].load(std::sync::atomic::Ordering::Relaxed))
}

static MXFP4_GEMV: std::sync::Once = std::sync::Once::new();

/// Whether this process has submitted both fused MXFP4 expert projections.
/// The isolated hardware test checks this to catch silently skipped dispatch.
#[doc(hidden)]
pub fn mxfp4_gemv_launched() -> bool {
    MXFP4_GEMV.is_completed()
}

fn use_mxfp4_gemv(tp_sharded: bool, t: usize, limit: usize, top: usize, h: i64, k: i64) -> bool {
    tp_sharded && t > 0 && t <= limit && top == 10 && h == 896 && k == 1536
}

/// W1 and W2 occupy the same number of elements. Their dequantization
/// and matrix multiplies are ordered on ctx.stream. Each step chooses
/// either the top-k or grouped layout, so all four views can share a bank.
struct RankScratch {
    deq_topk_w1: Tensor,
    deq_topk_w2: Tensor,
    bank: Tensor,
}

impl RankScratch {
    fn new(device_id: i32, local_experts: i64, local_hidden: i64, e_latent: i64, k_top: i64, alloc_topk: bool) -> Result<Self> {
        let tk = if alloc_topk { k_top } else { 1 };
        let bank = Tensor::empty(device_id, &[local_experts.max(tk), local_hidden, e_latent], DType::BF16)?;
        let top = bank.slice_dim0(0, tk);
        tracing::debug!("Device {device_id} MXFP4 expert scratch = {} bytes", bank.buf.bytes);
        Ok(Self {
            deq_topk_w1: top.borrowed_view(&[tk * local_hidden, e_latent]),
            deq_topk_w2: top.borrowed_view(&[e_latent, tk * local_hidden]),
            bank,
        })
    }
}

struct ExpertBatch {
    experts: Vec<i32>,
    ends: Vec<i64>,
    tokens: Vec<i32>,
    slots: Vec<i32>,
}

/// Counting sort by local expert. Preserve the original token and top-k
/// order within each expert, including duplicate assignments.
fn group_experts(ids: &[i32], top_k: usize, first: usize, local: usize) -> ExpertBatch {
    let mut offsets = vec![0usize; local];
    for &id in ids {
        if let Some(size) = offsets.get_mut((id as usize).wrapping_sub(first)) {
            *size += 1;
        }
    }
    let capacity = local.min(ids.len());
    let mut experts = Vec::with_capacity(capacity);
    let mut ends = Vec::with_capacity(capacity);
    let mut total = 0;
    for (expert, offset) in offsets.iter_mut().enumerate() {
        if *offset > 0 {
            let count = *offset;
            *offset = total;
            total += count;
            experts.push(expert as i32);
            ends.push(total as i64);
        }
    }
    let mut tokens = vec![0; total];
    let mut slots = vec![-1; ids.len()];
    for (pair, &id) in ids.iter().enumerate() {
        if let Some(next) = offsets.get_mut((id as usize).wrapping_sub(first)) {
            tokens[*next] = (pair / top_k) as i32;
            slots[pair] = *next as i32;
            *next += 1;
        }
    }
    ExpertBatch { experts, ends, tokens, slots }
}

#[derive(Default)]
struct StepProfile {
    enabled: bool,
    gdp_ms: f64,
    dsa_ms: f64,
    dense_ms: f64,
    moe_router_shared_ms: f64,
    moe_experts_ms: f64,
    moe_ar_up_ms: f64,
    lm_head_ms: f64,
    local_experts_run: usize,
    steps: usize,
}

struct RankEngine {
    ctx: DeviceCtx,
    weights: RankWeights,
    comms: RankComms,
    scratch: RankScratch,
    cfg: Arc<Mistral5Config>,
    host_embed: Arc<HostEmbedding>,
    mxfp4_gemv_max_m: usize,
    caches: HashMap<u64, ModelCache>,
    cache_pool: Vec<ModelCache>,
    init_kv_cap: usize,
    vision: Option<Mistral5Vision>,
    use_acl_graph: bool,
    prof: StepProfile,
}

/// Extract columns `[col_start .. col_start + col_len]` from a 2D `[T, total_cols]` BF16 tensor
/// into a contiguous `[T, col_len]` BF16 tensor. The input belongs to the
/// current arena frame. Keep the projection and its views live together.
fn extract_cols_2d(
    ctx: &mut DeviceCtx,
    src: &Tensor,
    col_start: i64,
    col_len: i64,
) -> Result<Tensor> {
    anyhow::ensure!(
        src.shape.len() == 2 && col_len > 0 && col_start >= 0 && col_start <= src.shape[1] - col_len,
        "invalid column range"
    );
    let t = src.shape[0];
    if t == 1 {
        let elem = src.dtype.elem_bytes();
        let offset = col_start as usize * elem;
        if (src.buf.ptr as usize + offset) % 32 == 0 && (col_len as usize * elem) % 32 == 0 {
            let row = src.borrowed_view(&[src.shape[1]]);
            return Ok(row.slice_dim0(col_start, col_len).borrowed_view(&[1, col_len]));
        }
    }
    let mut dst = ctx.arena_alloc(&[t, col_len], src.dtype)?;
    if t == 1 {
        let eb = src.dtype.elem_bytes();
        ops::copy_d2d_bytes_async(ctx, &mut dst, 0, src, (col_start as usize) * eb, (col_len as usize) * eb)?;
    } else {
        let src_view = src.slice_last_dim_acl(col_start, col_len)?;
        let dst_view = dst.to_acl()?;
        ops::inplace_copy_acl(ctx, &dst_view, &src_view)?;
    }
    Ok(dst)
}

/// High-speed Cube Lightning Indexer scores `[T, N]` F32 (tiled over Q_BLK=256 so peak arena <= 16 MiB).
/// Uses 910B1 Cube `matmul_nt` + vectorized 48-core `#23 m5_dsa_indexer_reduce_f32` (~1000x faster than scalar AIV!).
fn compute_dsa_indexer_scores_cube(
    ctx: &mut DeviceCtx,
    q_idx_flat: &Tensor, // [T, 8 * 128] BF16
    keys_view: &Tensor,  // [N, 128] BF16
    w_idx_raw: &Tensor,  // [T, 8] BF16
    scores_out: &mut Tensor, // [T, N] F32
    p0: i64,
) -> Result<()> {
    let t = q_idx_flat.shape[0];
    let n = keys_view.shape[0];
    const Q_BLK: i64 = 256;
    let mut q0 = 0i64;
    while q0 < t {
        let qlen = (t - q0).min(Q_BLK);
        let mark = ctx.arena_mark();
        let q_sub = q_idx_flat.slice_dim0(q0, qlen).borrowed_view(&[qlen * 8, 128]);
        let w_sub = w_idx_raw.slice_dim0(q0, qlen);
        let mut dots_bf = ctx.arena_alloc(&[qlen * 8, n], DType::BF16)?;
        ops::matmul_nt(ctx, &q_sub, keys_view, &mut dots_bf)?;
        let mut sc_sub = scores_out.slice_dim0(q0, qlen);
        ops::m5_dsa_indexer_reduce_f32(ctx, &dots_bf, &w_sub, &mut sc_sub, qlen, n, p0 + q0)?;
        ctx.arena_reset_to(mark);
        q0 += qlen;
    }
    Ok(())
}

/// Cube attention for dense prompts and single-token sparse decode.
/// Keep the vector kernel for short contexts and multi-token sparse queries.
#[allow(clippy::too_many_arguments)]
fn run_mqa_attn_fast(
    ctx: &mut DeviceCtx,
    q: &Tensor,                 // [T, Hq, 256] BF16
    k_view: &Tensor,            // [N, 256] BF16
    v_view: &Tensor,            // [N, 256] BF16
    topk_idx: Option<&Tensor>,  // [T, K_len] I64
    attn_out: &mut Tensor,      // [T, Hq, 256] BF16
    p0: i64,
    scale: f32,
) -> Result<()> {
    let t = q.shape[0];
    let hq = q.shape[1];
    let d = q.shape[2]; // 256
    let n = k_view.shape[0];

    if t == 1 && (n >= 32 || topk_idx.is_some()) {
        // All visible entries are causal for the final token, including
        // every entry selected by the sparse indexer.
        let mark = ctx.arena_mark();
        let (k, v) = match topk_idx {
            Some(idx) => {
                let mut k = ctx.arena_alloc(&[idx.shape[1], d], DType::BF16)?;
                let mut v = ctx.arena_alloc(&[idx.shape[1], d], DType::BF16)?;
                if d == 256 {
                    ops::m5_gather_kv_bf16(ctx, k_view, v_view, idx, &mut k, &mut v)?;
                } else {
                    let len = idx.shape[1];
                    let mut ids = ctx.arena_alloc(&idx.shape, DType::I32)?;
                    ops::cast(ctx, idx, &mut ids)?;
                    ops::m5_gather_rows_bf16(ctx, k_view, &ids, &mut k, 0, len, d)?;
                    ops::m5_gather_rows_bf16(ctx, v_view, &ids, &mut v, 0, len, d)?;
                }
                (k, v)
            }
            None => (k_view.borrowed_view(&[n, d]), v_view.borrowed_view(&[n, d])),
        };
        let len = k.shape[0];
        let q2d = q.borrowed_view(&[hq, d]);
        let mut sc_bf = ctx.arena_alloc(&[hq, len], DType::BF16)?;
        ops::matmul_nt(ctx, &q2d, &k, &mut sc_bf)?;
        let mut sc_f32 = ctx.arena_alloc(&[hq, len], DType::F32)?;
        // Every column is valid, so the scale pass may share a long
        // row across cores without changing the subsequent softmax axes.
        let tile = match len {
            512..=4096 if len % 256 == 0 => 256,
            4097.. if len % 1024 == 0 => 1024,
            _ => len,
        };
        ops::m5_scale_causal_mask_f32(ctx, &sc_bf, None, &mut sc_f32, 1, hq * (len / tile), tile, tile - 1, scale)?;
        let mut pr_f32 = ctx.arena_alloc(&[hq, len], DType::F32)?;
        ops::softmax(ctx, &sc_f32, -1, &mut pr_f32)?;
        let mut pr_bf = ctx.arena_alloc(&[hq, len], DType::BF16)?;
        ops::cast(ctx, &pr_f32, &mut pr_bf)?;
        let mut o2d = attn_out.borrowed_view(&[hq, d]);
        ops::matmul(ctx, &pr_bf, &v, &mut o2d)?;
        ctx.arena_reset_to(mark);
        return Ok(());
    }

    if topk_idx.is_none() && n >= 32 {
        // Prefill / MTP verify dense: tiled Cube MQA over Q_BLK=256 + fused #22 scale_causal_mask!
        const Q_BLK: i64 = 256;
        let mut q0 = 0i64;
        while q0 < t {
            let qlen = (t - q0).min(Q_BLK);
            let mark = ctx.arena_mark();
            let q_sub = q.slice_dim0(q0, qlen).borrowed_view(&[qlen * hq, d]);
            let mut sc_bf = ctx.arena_alloc(&[qlen * hq, n], DType::BF16)?;
            ops::matmul_nt(ctx, &q_sub, k_view, &mut sc_bf)?;
            let mut sc_f32 = ctx.arena_alloc(&[qlen * hq, n], DType::F32)?;
            ops::m5_scale_causal_mask_f32(ctx, &sc_bf, None, &mut sc_f32, qlen, hq, n, p0 + q0, scale)?;
            let mut pr_f32 = ctx.arena_alloc(&[qlen * hq, n], DType::F32)?;
            ops::softmax(ctx, &sc_f32, -1, &mut pr_f32)?;
            let mut pr_bf = ctx.arena_alloc(&[qlen * hq, n], DType::BF16)?;
            ops::cast(ctx, &pr_f32, &mut pr_bf)?;
            let mut o_sub = attn_out.slice_dim0(q0, qlen).borrowed_view(&[qlen * hq, d]);
            ops::matmul(ctx, &pr_bf, v_view, &mut o_sub)?;
            ctx.arena_reset_to(mark);
            q0 += qlen;
        }
        return Ok(());
    }

    // The tiled multi-token attention kernel takes I32 indices.
    let indices = match topk_idx {
        Some(idx) => {
            let mut out = ctx.arena_alloc(&idx.shape, DType::I32)?;
            ops::cast(ctx, idx, &mut out)?;
            Some(out)
        }
        None => None,
    };
    ops::m5_mqa_attn_vec_pos(ctx, q, k_view, v_view, indices.as_ref(), None, attn_out, n, p0, scale)
}

impl RankEngine {
    fn get_or_create_cache(&mut self, seq_id: u64) -> Result<&mut ModelCache> {
        if !self.caches.contains_key(&seq_id) {
            let c = if let Some(mut recycled) = self.cache_pool.pop() {
                recycled.reset_keep_graphs(&self.ctx)?;
                recycled
            } else {
                let num_blocks = self.weights.blocks.len();
                let has_mtp = self.weights.mtp.is_some();
                ModelCache::new(
                    &self.ctx,
                    &self.cfg,
                    self.comms.tp_world,
                    num_blocks,
                    self.init_kv_cap,
                    has_mtp,
                )?
            };
            self.caches.insert(seq_id, c);
        }
        Ok(self.caches.get_mut(&seq_id).unwrap())
    }

    fn forward_gdp(
        ctx: &mut DeviceCtx,
        comms: &RankComms,
        gdp: &GdpWeights,
        x_in: &Tensor,      // [T, 5632] BF16
        state: &mut GdpState,
        save_spec_snaps: bool,
        norm_eps: f32,
    ) -> Result<Tensor> {
        let t = x_in.shape[0] as usize;
        let h = gdp.local_heads;
        let packed_dim = 772 * h;
        let conv_dim = 704 * h;

        // 1. Single fused GEMM: [T, 5632] @ [5632, 772*H] -> [T, 772*H] BF16
        let mut qkv_gate_db = ctx.arena_alloc(&[t as i64, packed_dim as i64], DType::BF16)?;
        ops::matmul(ctx, x_in, &gdp.wqkv_gate_db, &mut qkv_gate_db)?;

        if save_spec_snaps {
            state.save_spec_conv_history(ctx, &qkv_gate_db, t)?;
        } else {
            state.has_spec_snaps = false;
        }

        // 2. Fused causal depthwise conv1d (K=4) + SiLU + conv_state update
        let mut conv_qkv = ctx.arena_alloc(&[t as i64, conv_dim as i64], DType::BF16)?;
        ops::m5_causal_conv1d_silu_inplace(
            ctx,
            &mut state.conv_state,
            &qkv_gate_db,
            &gdp.conv1d_weight,
            &mut conv_qkv,
        )?;

        // 3. Fused Gated Delta Product (3 Householder steps, UB-resident S[H, 64, 128] F32)
        let mut core_out = ctx.arena_alloc(&[t as i64, h as i64, 64], DType::BF16)?;
        let q_scale = (128.0f32).powf(-0.5);
        if save_spec_snaps {
            state.ensure_spec_bufs(ctx.device_id, t)?;
            let snaps_sub = state.spec_ssm_buf.as_ref().unwrap().slice_dim0(0, t as i64);
            let mut snaps_v = snaps_sub.borrowed_view(&[t as i64, h as i64, 64, 128]);
            ops::m5_gdp_step_packed(
                ctx, &conv_qkv, &qkv_gate_db, &gdp.a_log, &gdp.dt_bias, &state.ssm_state,
                &mut core_out, &mut snaps_v, true, gdp.decay_lower_bound, q_scale,
            )?;
            let snap_bytes = h * 64 * 128 * 4;
            ops::copy_d2d_bytes_async(ctx, &mut state.ssm_state, 0, &snaps_v, (t - 1) * snap_bytes, snap_bytes)?;
            state.has_spec_snaps = true;
        } else {
            let mut next_state = ctx.arena_alloc(&[h as i64, 64, 128], DType::F32)?;
            ops::m5_gdp_step_packed(
                ctx, &conv_qkv, &qkv_gate_db, &gdp.a_log, &gdp.dt_bias, &state.ssm_state,
                &mut core_out, &mut next_state, false, gdp.decay_lower_bound, q_scale,
            )?;
            ops::copy_d2d_bytes_async(ctx, &mut state.ssm_state, 0, &next_state, 0, h * 64 * 128 * 4)?;
            state.has_spec_snaps = false;
        }

        // 4. Fused Gated RMSNorm reading gate directly from packed qkv_gate_db at offset 704*H
        let mut normed = ctx.arena_alloc(&[t as i64, h as i64, 64], DType::BF16)?;
        ops::m5_gated_rms_norm(
            ctx,
            &core_out,
            &qkv_gate_db,
            &gdp.o_norm_weight,
            &mut normed,
            packed_dim as i64,
            conv_dim as i64,
            norm_eps,
        )?;

        // 5. Output projection [T, 64*H] @ [64*H, 5632] + TP AllReduce
        let normed_2d = normed.borrowed_view(&[t as i64, (64 * h) as i64]);
        let mut out = ctx.arena_alloc(&[t as i64, gdp.wo.shape[1]], DType::BF16)?;
        ops::matmul(ctx, &normed_2d, &gdp.wo, &mut out)?;
        maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut out)?;
        Ok(out)
    }

    fn forward_dsa(
        ctx: &mut DeviceCtx,
        comms: &RankComms,
        dsa: &DsaWeights,
        x_in: &Tensor, // [T, 5632] BF16
        cache: &mut DsaCache,
    ) -> Result<Tensor> {
        let t = x_in.shape[0] as usize;
        let q_dim = (dsa.local_q_heads * dsa.head_dim) as i64;
        let kv_dim = dsa.head_dim as i64;
        let qkv_end = q_dim + 2 * kv_dim;
        let p0 = cache.offset as i64;

        // 1. Single fused GEMM for Q_local, K, V (+ indexer K & weights if present)
        let proj_dim = dsa.qkv_idx_proj.shape[1];
        let mut proj = ctx.arena_alloc(&[t as i64, proj_dim], DType::BF16)?;
        ops::matmul(ctx, x_in, &dsa.qkv_idx_proj, &mut proj)?;

        let q_flat = extract_cols_2d(ctx, &proj, 0, q_dim)?;
        let q = q_flat.borrowed_view(&[t as i64, dsa.local_q_heads as i64, kv_dim]);
        let k_new = extract_cols_2d(ctx, &proj, q_dim, kv_dim)?;
        let v_new = extract_cols_2d(ctx, &proj, q_dim + kv_dim, kv_dim)?;

        cache.write_kv(ctx, &k_new, &v_new, t)?;
        let n_keys = cache.offset + t;

        // 2. Lightning Indexer (always updates indexer_k cache; only scores when n_keys > topk)
        let topk_idx_i64 = if let Some(idx) = &dsa.indexer {
            let k_idx_raw = extract_cols_2d(ctx, &proj, qkv_end, idx.head_dim as i64)?;
            let mut k_normed = ctx.arena_alloc(&[t as i64, idx.head_dim as i64], DType::BF16)?;
            ops::m5_layer_norm_bf16(ctx, &k_idx_raw, &idx.k_norm_w, &idx.k_norm_b, &mut k_normed, idx.norm_eps)?;
            cache.write_indexer_k(ctx, &k_normed, t)?;

            if n_keys > idx.topk {
                let w_idx_raw = extract_cols_2d(ctx, &proj, qkv_end + idx.head_dim as i64, idx.n_heads as i64)?;
                let mut q_in = ctx.arena_alloc(&[t as i64, x_in.shape[1]], DType::BF16)?;
                ops::m5_layer_norm_bf16(ctx, x_in, &idx.q_input_norm_w, &idx.q_input_norm_b, &mut q_in, idx.norm_eps)?;
                let mut q_idx_flat = ctx.arena_alloc(&[t as i64, (idx.n_heads * idx.head_dim) as i64], DType::BF16)?;
                ops::matmul(ctx, &q_in, &idx.wq_b, &mut q_idx_flat)?;
                let keys_view = cache.indexer_k_view(n_keys).unwrap();
                let mut scores = ctx.arena_alloc(&[t as i64, n_keys as i64], DType::F32)?;
                compute_dsa_indexer_scores_cube(ctx, &q_idx_flat, &keys_view, &w_idx_raw, &mut scores, p0)?;

                let mut vals_out = ctx.arena_alloc(&[t as i64, idx.topk as i64], DType::F32)?;
                let mut idx_i64 = ctx.arena_alloc(&[t as i64, idx.topk as i64], DType::I64)?;
                ops::topk(ctx, &scores, idx.topk as i64, 1, true, false, &mut vals_out, &mut idx_i64)?;
                Some(idx_i64)
            } else {
                None
            }
        } else {
            None
        };

        // 3. MQA NoPE Attention (exact dense causal when n_keys <= 2048, sparse top-2048 otherwise)
        let k_view = cache.k_view(n_keys);
        let v_view = cache.v_view(n_keys);
        let mut attn_out = ctx.arena_alloc(&[t as i64, dsa.local_q_heads as i64, kv_dim], DType::BF16)?;
        run_mqa_attn_fast(
            ctx, &q, &k_view, &v_view, topk_idx_i64.as_ref(), &mut attn_out, p0, dsa.scale,
        )?;
        cache.advance(t);

        // 4. Output projection + TP AllReduce
        let attn_2d = attn_out.borrowed_view(&[t as i64, q_dim]);
        let mut out = ctx.arena_alloc(&[t as i64, dsa.wo.shape[1]], DType::BF16)?;
        ops::matmul(ctx, &attn_2d, &dsa.wo, &mut out)?;
        maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut out)?;
        Ok(out)
    }

    /// Static-address, zero-sync DSA block for 52-block `AclGraph` (`aclmdlRI`) capture & replay (`offset + t <= 1024`).
    fn forward_dsa_graph(
        ctx: &mut DeviceCtx,
        comms: &RankComms,
        dsa: &DsaWeights,
        x_in: &Tensor,
        cache: &mut DsaCache,
        pos_i32: &Tensor,
    ) -> Result<Tensor> {
        let t = x_in.shape[0] as usize;
        let q_dim = (dsa.local_q_heads * dsa.head_dim) as i64;
        let kv_dim = dsa.head_dim as i64;
        let qkv_end = q_dim + 2 * kv_dim;
        let proj_dim = dsa.qkv_idx_proj.shape[1];

        let mut proj = ctx.arena_alloc(&[t as i64, proj_dim], DType::BF16)?;
        ops::matmul(ctx, x_in, &dsa.qkv_idx_proj, &mut proj)?;

        let q_flat = extract_cols_2d(ctx, &proj, 0, q_dim)?;
        let q = q_flat.borrowed_view(&[t as i64, dsa.local_q_heads as i64, kv_dim]);
        let k_new = extract_cols_2d(ctx, &proj, q_dim, kv_dim)?;
        let v_new = extract_cols_2d(ctx, &proj, q_dim + kv_dim, kv_dim)?;

        let ik_normed = if let Some(idx) = &dsa.indexer {
            let k_idx_raw = extract_cols_2d(ctx, &proj, qkv_end, idx.head_dim as i64)?;
            let mut kn = ctx.arena_alloc(&[t as i64, idx.head_dim as i64], DType::BF16)?;
            ops::m5_layer_norm_bf16(ctx, &k_idx_raw, &idx.k_norm_w, &idx.k_norm_b, &mut kn, idx.norm_eps)?;
            Some(kn)
        } else {
            None
        };

        ops::m5_dsa_write_kv_at_pos(
            ctx, &k_new, &v_new, ik_normed.as_ref(),
            &mut cache.k, &mut cache.v, cache.indexer_k.as_mut(),
            pos_i32, t as i64,
        )?;

        // The eligibility check keeps all visible keys in this dense bucket.
        const N_BUCK: i64 = DENSE_GRAPH_KEYS as i64;
        let hq = dsa.local_q_heads as i64;
        let k_buck = cache.k.slice_dim0(0, N_BUCK);
        let v_buck = cache.v.slice_dim0(0, N_BUCK);
        let q2d = q.borrowed_view(&[(t as i64) * hq, kv_dim]);
        let mut sc_bf = ctx.arena_alloc(&[(t as i64) * hq, N_BUCK], DType::BF16)?;
        ops::matmul_nt(ctx, &q2d, &k_buck, &mut sc_bf)?;
        let mut sc_f32 = ctx.arena_alloc(&[(t as i64) * hq, N_BUCK], DType::F32)?;
        ops::m5_scale_causal_mask_f32(ctx, &sc_bf, Some(pos_i32), &mut sc_f32, t as i64, hq, N_BUCK, 0, dsa.scale)?;
        let mut pr_f32 = ctx.arena_alloc(&[(t as i64) * hq, N_BUCK], DType::F32)?;
        ops::softmax(ctx, &sc_f32, -1, &mut pr_f32)?;
        let mut pr_bf = ctx.arena_alloc(&[(t as i64) * hq, N_BUCK], DType::BF16)?;
        ops::cast(ctx, &pr_f32, &mut pr_bf)?;
        let attn_out = ctx.arena_alloc(&[t as i64, hq, kv_dim], DType::BF16)?;
        let mut o2d = attn_out.borrowed_view(&[(t as i64) * hq, kv_dim]);
        ops::matmul(ctx, &pr_bf, &v_buck, &mut o2d)?;

        let attn_2d = attn_out.borrowed_view(&[t as i64, q_dim]);
        let mut out = ctx.arena_alloc(&[t as i64, dsa.wo.shape[1]], DType::BF16)?;
        ops::matmul(ctx, &attn_2d, &dsa.wo, &mut out)?;
        maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut out)?;
        Ok(out)
    }

    fn forward_dense_ffn(
        ctx: &mut DeviceCtx,
        comms: &RankComms,
        ffn: &DenseFfnWeights,
        x_in: &Tensor,
        clamp_scale: f32,
    ) -> Result<Tensor> {
        let t = x_in.shape[0];
        let h_dim = ffn.w1.shape[1];
        let mut h = ctx.arena_alloc(&[t, h_dim], DType::BF16)?;
        ops::matmul(ctx, x_in, &ffn.w1, &mut h)?;
        let mut act = ctx.arena_alloc(&[t, h_dim], DType::BF16)?;
        ops::m5_clamped_relu2(ctx, &h, &mut act, clamp_scale)?;
        let mut out = ctx.arena_alloc(&[t, ffn.w2.shape[1]], DType::BF16)?;
        ops::matmul(ctx, &act, &ffn.w2, &mut out)?;
        maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_moe(
        ctx: &mut DeviceCtx,
        comms: &RankComms,
        scratch: &mut RankScratch,
        moe: &LatentMoeWeights,
        ffn_in: &Tensor,      // [T, 5632] BF16 (post-mixer normed, feeds shared expert)
        shortcut_in: &Tensor, // [T, 5632] BF16 (pre-mixer shortcut normed, feeds router + routed experts)
        clamp_scale: f32,
        norm_eps: f32,
        gemv_max_m: usize,
        mut prof: Option<&mut StepProfile>,
    ) -> Result<(Tensor, Tensor)> {
        let t = ffn_in.shape[0] as usize;
        let dim = ffn_in.shape[1];
        let latent_dim = moe.down_proj.shape[1]; // 1536
        let e_hidden = moe.experts_w1_u8.shape[1]; // 7168
        let k_top = moe.top_k; // 10
        let p_en = prof.as_ref().map(|p| p.enabled).unwrap_or(false);
        let tp0 = if p_en { ctx.sync()?; Some(Instant::now()) } else { None };

        // 1. Exact FP32 router logits + fused top-10 normalized sigmoid routing
        let mut sc_f32 = ctx.arena_alloc(&[t as i64, dim], DType::F32)?;
        ops::cast(ctx, shortcut_in, &mut sc_f32)?;
        let mut router_logits = ctx.arena_alloc(&[t as i64, 512], DType::F32)?;
        ops::matmul(ctx, &sc_f32, &moe.gate_f32, &mut router_logits)?;

        let mut topk_ids = ctx.arena_alloc(&[t as i64, k_top as i64], DType::I32)?;
        let mut topk_w = ctx.arena_alloc(&[t as i64, k_top as i64], DType::F32)?;
        ops::m5_moe_router_topk512(
            ctx,
            &router_logits,
            &moe.router_biases,
            &mut topk_ids,
            &mut topk_w,
            moe.bias_on_logits,
            moe.routed_scale,
        )?;

        // 2. Enqueue down_proj AND shared expert BEFORE host D2H sync of topk_ids
        //    so Cube executes all dense work in parallel!
        let mut routed_in = ctx.arena_alloc(&[t as i64, latent_dim], DType::BF16)?;
        ops::matmul(ctx, shortcut_in, &moe.down_proj, &mut routed_in)?;

        let sh_hidden = moe.shared_w1.shape[1];
        let mut sh_h = ctx.arena_alloc(&[t as i64, sh_hidden], DType::BF16)?;
        ops::matmul(ctx, ffn_in, &moe.shared_w1, &mut sh_h)?;
        let mut sh_act = ctx.arena_alloc(&[t as i64, sh_hidden], DType::BF16)?;
        ops::m5_clamped_relu2(ctx, &sh_h, &mut sh_act, clamp_scale)?;
        let mut sh_partial = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
        ops::matmul(ctx, &sh_act, &moe.shared_w2, &mut sh_partial)?;

        let fused = use_mxfp4_gemv(moe.tp_sharded, t, gemv_max_m, k_top, e_hidden, latent_dim);
        let mut routed_latent_partial = if fused || (moe.tp_sharded && t <= 4) {
            let tp1 = if p_en { ctx.sync()?; if let (Some(t0), Some(pr)) = (tp0, prof.as_deref_mut()) { pr.moe_router_shared_ms += t0.elapsed().as_secs_f64() * 1e3; pr.local_experts_run += t * k_top; } Some(Instant::now()) } else { None };
            let mut out_rl = ctx.arena_alloc(&[t as i64, latent_dim], DType::BF16)?;
            if fused {
                // Optional comparison path for TP8. The default uses Cube.
                let mut h1 = ctx.arena_alloc(&[t as i64, k_top as i64, e_hidden], DType::BF16)?;
                ops::m5_mxfp4_topk_w1_gemv(
                    ctx, &routed_in, &moe.experts_w1_u8, &moe.experts_w1_scale,
                    &topk_ids, &topk_w, &mut h1, t as i64, k_top as i64,
                    e_hidden, latent_dim, clamp_scale,
                )?;
                ops::m5_mxfp4_topk_w2_gemv(
                    ctx, &h1, &moe.experts_w2_u8, &moe.experts_w2_scale,
                    &topk_ids, &mut out_rl, t as i64, k_top as i64, latent_dim, e_hidden,
                )?;
                MXFP4_GEMV.call_once(|| {
                    tracing::warn!("Opt-in MXFP4 GEMV active. Its reduction order can change rounding versus Cube.");
                });
            } else {
                let k_total = (k_top as i64) * e_hidden;
                let mut h1_tok = ctx.arena_alloc(&[1, k_total], DType::BF16)?;
                let mut h1_w = ctx.arena_alloc(&[1, k_total], DType::BF16)?;
                for ti in 0..t {
                    ops::m5_mxfp4_dequant_topk_rows(
                        ctx, &moe.experts_w1_u8, &moe.experts_w1_scale, &topk_ids, &mut scratch.deq_topk_w1,
                        ti as i64, k_top as i64, e_hidden, latent_dim,
                    )?;
                    let x_tok = routed_in.slice_dim0(ti as i64, 1);
                    ops::matmul_nt(ctx, &x_tok, &scratch.deq_topk_w1, &mut h1_tok)?;
                    ops::m5_clamped_relu2_weighted(
                        ctx, &h1_tok, &topk_w, &mut h1_w, ti as i64, k_top as i64, e_hidden, clamp_scale,
                    )?;
                    ops::m5_mxfp4_dequant_topk_w2_concat(
                        ctx, &moe.experts_w2_u8, &moe.experts_w2_scale, &topk_ids, &mut scratch.deq_topk_w2,
                        ti as i64, k_top as i64, latent_dim, e_hidden,
                    )?;
                    let mut dst_tok = out_rl.slice_dim0(ti as i64, 1);
                    ops::matmul_nt(ctx, &h1_w, &scratch.deq_topk_w2, &mut dst_tok)?;
                }
            }
            if p_en { ctx.sync()?; if let (Some(t1), Some(pr)) = (tp1, prof.as_deref_mut()) { pr.moe_experts_ms += t1.elapsed().as_secs_f64() * 1e3; } }
            out_rl
        } else {
            // Grouped projections for longer batches and expert sharding.
            let mut h_ids = vec![0i32; t * k_top];
            topk_ids.buf.copy_to_host_async(&mut h_ids, ctx.stream)?;
            ctx.sync()?;

            let ExpertBatch {
                experts: exp_ids_h, ends: gl_cumsum_h, tokens: gather_idx_h, slots: slots_h,
            } = group_experts(&h_ids, k_top, moe.expert_start, moe.local_experts);
            let g_cnt = exp_ids_h.len();
            let tp1 = if p_en {
                if let (Some(t0), Some(pr)) = (tp0, prof.as_deref_mut()) {
                    pr.moe_router_shared_ms += t0.elapsed().as_secs_f64() * 1e3;
                    pr.local_experts_run += g_cnt;
                }
                Some(Instant::now())
            } else {
                None
            };
            let out_rl = if g_cnt == 0 {
                ctx.arena_zeros(&[t as i64, latent_dim], DType::BF16)?
            } else {
                let m_tot = gather_idx_h.len() as i64;
                let exp_ids_dev = ctx.arena_from_slice(&[g_cnt as i64], DType::I32, &exp_ids_h)?;
                let gl_dev = ctx.arena_from_slice(&[g_cnt as i64], DType::I64, &gl_cumsum_h)?;
                let gather_idx_dev = ctx.arena_from_slice(&[m_tot], DType::I32, &gather_idx_h)?;
                let slots_dev = ctx.arena_from_slice(&[t as i64, k_top as i64], DType::I32, &slots_h)?;

                let mut w1_v = scratch.bank.slice_dim0(0, g_cnt as i64);

                let mut x_gath = ctx.arena_alloc(&[m_tot, latent_dim], DType::BF16)?;
                ops::m5_gather_rows_bf16(ctx, &routed_in, &gather_idx_dev, &mut x_gath, 0, m_tot, latent_dim)?;
                ops::m5_mxfp4_dequant_expert_list_bf16(
                    ctx, &moe.experts_w1_u8, &moe.experts_w1_scale, &exp_ids_dev, &mut w1_v, g_cnt as i64, e_hidden, latent_dim,
                )?;
                let mut h1 = ctx.arena_alloc(&[m_tot, e_hidden], DType::BF16)?;
                ops::grouped_matmul_v4_bf16_nt(ctx, &x_gath, &w1_v, &gl_dev, 0, &mut h1)?;
                let mut h1_act = ctx.arena_alloc(&[m_tot, e_hidden], DType::BF16)?;
                ops::m5_clamped_relu2(ctx, &h1, &mut h1_act, clamp_scale)?;
                // GMM1 finished using w1_v and x_gath on this stream.
                let mut w2_v = w1_v.borrowed_view(&[g_cnt as i64, latent_dim, e_hidden]);
                ops::m5_mxfp4_dequant_expert_list_bf16(
                    ctx, &moe.experts_w2_u8, &moe.experts_w2_scale, &exp_ids_dev, &mut w2_v, g_cnt as i64, latent_dim, e_hidden,
                )?;
                let mut h2 = x_gath;
                ops::grouped_matmul_v4_bf16_nt(ctx, &h1_act, &w2_v, &gl_dev, 0, &mut h2)?;
                let mut out = ctx.arena_alloc(&[t as i64, latent_dim], DType::BF16)?;
                ops::m5_reduce_topk_outputs_bf16(ctx, &h2, &slots_dev, &topk_w, &mut out, t as i64, k_top as i64, latent_dim)?;
                out
            };
            if p_en { ctx.sync()?; if let (Some(t1), Some(pr)) = (tp1, prof.as_deref_mut()) { pr.moe_experts_ms += t1.elapsed().as_secs_f64() * 1e3; } }
            out_rl
        };

        let tp2 = if p_en { Some(Instant::now()) } else { None };
        // 5. Fused Single AllReduce on TP8/EP8 (`[T, 1536] + [T, 5632] = [T, 7168]`) — cuts 37 HCCS barriers!
        let (routed_latent, shared_out) = if comms.ep_reuses_tp && comms.tp_world > 1 {
            let mut comb = ctx.arena_alloc(&[t as i64, latent_dim + dim], DType::BF16)?;
            if t == 1 {
                ops::copy_d2d_bytes_async(ctx, &mut comb, 0, &routed_latent_partial, 0, (latent_dim as usize) * 2)?;
                ops::copy_d2d_bytes_async(ctx, &mut comb, (latent_dim as usize) * 2, &sh_partial, 0, (dim as usize) * 2)?;
            } else {
                ops::cat(ctx, vec![routed_latent_partial.to_acl()?, sh_partial.to_acl()?], 1, &mut comb)?;
            }
            maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut comb)?;
            let rl = extract_cols_2d(ctx, &comb, 0, latent_dim)?;
            let so = extract_cols_2d(ctx, &comb, latent_dim, dim)?;
            (rl, so)
        } else {
            maybe_all_reduce_sum(ctx, comms.ep_comm.as_ref(), &mut routed_latent_partial)?;
            maybe_all_reduce_sum(ctx, comms.tp_comm.as_ref(), &mut sh_partial)?;
            (routed_latent_partial, sh_partial)
        };

        // 6. Latent RMSNorm + up_proj [T, 1536] @ [1536, 5632] -> [T, 5632]
        let mut routed_normed = ctx.arena_alloc(&[t as i64, latent_dim], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[t as i64, 1], DType::F32)?;
        ops::rms_norm(ctx, &routed_latent, &moe.latent_norm, norm_eps as f64, &mut routed_normed, &mut rstd)?;
        let mut routed_out = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
        ops::matmul(ctx, &routed_normed, &moe.up_proj, &mut routed_out)?;

        if p_en { ctx.sync()?; if let (Some(t2), Some(pr)) = (tp2, prof.as_deref_mut()) { pr.moe_ar_up_ms += t2.elapsed().as_secs_f64() * 1e3; } }
        Ok((routed_out, shared_out))
    }

    fn shortcut_read(blk: &DecoderBlockWeights) -> Option<(&Tensor, &Tensor)> {
        match &blk.ffn {
            FfnWeights::Moe(m) => match (&m.shortcut_read_logit, &m.shortcut_norm) {
                (Some(rl), Some(sn)) => Some((rl, sn)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Run all loaded blocks for `token_ids` on `seq_id`, returning final hidden `[T, 5632]` BF16
    /// (plus optional per-block debug norms/samples when `tap_blocks` is true).
    fn forward_hidden_inner(
        &mut self,
        seq_id: u64,
        token_ids: &[i32],
        vision_patches: &[(usize, Vec<u16>)],
        save_spec_snaps: bool,
        tap_blocks: bool,
    ) -> Result<(Tensor, Vec<(usize, Vec<f32>)>)> {
        let t = token_ids.len();
        let dim = self.cfg.params.dim as i64;
        let max_forget = self.cfg.wide_residual_max_forget();
        let eps = self.cfg.params.norm_eps;
        let clamp_scale = self.cfg.params.squared_relu_tanh_clamp_scale;
        let n_blocks = self.weights.blocks.len();

        // Ensure cache exists before borrowing ctx + weights + cache separately
        self.get_or_create_cache(seq_id)?;

        // Host embedding lookup + optional multimodal vision patch injection
        let mut emb_u16 = self.host_embed.lookup_bf16(token_ids)?;
        let d_usize = dim as usize;
        for (pos, vec_bf16) in vision_patches {
            if *pos < t && vec_bf16.len() == d_usize {
                emb_u16[*pos * d_usize..(*pos + 1) * d_usize].copy_from_slice(vec_bf16);
            }
        }

        // === 52-Block Static ACL Graph (`aclmdlRI`) Fast Path for T=1 & T=4 (MTP-3 Verify)! ===
        // Collapses ~950 host ACLNN/AscendC/HCCS launches per step into ONE `aclmdlRIExecuteAsync`!
        let graph_eligible = self.use_acl_graph
            && n_blocks > 0
            && vision_patches.is_empty()
            && !tap_blocks
            && ((t == 1 && !save_spec_snaps) || (t == 4 && save_spec_snaps));
        if graph_eligible {
            let can_use = {
                let c = self.caches.get(&seq_id).unwrap();
                let end = c.offset.saturating_add(t);
                let topk = self.cfg.params.dsa.topk.max(0) as usize;
                // Growing either cache can replace addresses baked into a graph.
                !c.graph_disabled && end <= DENSE_GRAPH_KEYS && c.blocks.iter().all(|b| match b {
                    BlockCache::Dsa(d) => {
                        d.cap == self.init_kv_cap && d.cap >= DENSE_GRAPH_KEYS
                            && dense_graph_range(end, d.indexer_k.as_ref().map(|_| topk))
                    }
                    BlockCache::Gdp(g) => !save_spec_snaps || g.spec_cap_t <= 4,
                })
            };
            if can_use {
                let has_graph = {
                    let c = self.caches.get(&seq_id).unwrap();
                    let graph = if t == 1 { &c.graph_t1 } else { &c.graph_t4 };
                    graph.as_ref().is_some_and(|g| g.workspace_gen == self.ctx.workspace_gen)
                };
                let is_warmed = {
                    let c = self.caches.get(&seq_id).unwrap();
                    if t == 1 { c.graph_warm_t1 } else { c.graph_warm_t4 }
                };
                if has_graph {
                    // Instant Graph Replay!
                    let c = self.caches.get_mut(&seq_id).unwrap();
                    let p0 = c.offset as i32;
                    let sg = if t == 1 { c.graph_t1.as_mut().unwrap() } else { c.graph_t4.as_mut().unwrap() };
                    self.ctx.upload_pinned(&sg.in_embeds, &emb_u16)?;
                    self.ctx.upload_pinned(&sg.pos_i32, &[p0])?;
                    sg.graph.replay(&self.ctx)?;
                    if self.comms.tp_rank == 0 {
                        GRAPH_REPLAYS[usize::from(save_spec_snaps)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    // Mirror device-side state updates on host metadata
                    c.offset += t;
                    for blk in &mut c.blocks {
                        match blk {
                            BlockCache::Dsa(d) => d.advance(t),
                            BlockCache::Gdp(g) => g.has_spec_snaps = save_spec_snaps,
                        }
                    }
                    let mut lh = Tensor::empty(self.ctx.device_id, &[1, dim], DType::BF16)?;
                    ops::copy_d2d_bytes_async(&self.ctx, &mut lh, 0, &sg.out_hidden, (t - 1) * d_usize * 2, d_usize * 2)?;
                    c.last_hidden = Some(lh);
                    let mut out_owned = Tensor::empty(self.ctx.device_id, &[t as i64, dim], DType::BF16)?;
                    ops::copy_d2d_bytes_async(&self.ctx, &mut out_owned, 0, &sg.out_hidden, 0, t * d_usize * 2)?;
                    return Ok((out_owned, Vec::new()));
                } else if is_warmed {
                    // Pre-allocate all GDP spec buffers BEFORE entering AclGraph::capture!
                    if save_spec_snaps {
                        let c = self.caches.get_mut(&seq_id).unwrap();
                        for blk in &mut c.blocks {
                            if let BlockCache::Gdp(g) = blk {
                                g.ensure_spec_bufs(self.ctx.device_id, t)?;
                            }
                        }
                    }
                    // Capture 52-block static graph into SeqDecodeGraph!
                    let dev = self.ctx.device_id;
                    let in_embeds = Tensor::from_slice(dev, &[t as i64, dim], DType::BF16, &emb_u16)?;
                    let p0 = self.caches.get(&seq_id).unwrap().offset as i32;
                    let pos_i32 = Tensor::from_slice(dev, &[1], DType::I32, &[p0])?;
                    let mut out_hidden = Tensor::empty(dev, &[t as i64, dim], DType::BF16)?;
                    self.ctx.sync()?;

                    let weights = &self.weights;
                    let comms = &self.comms;
                    let scratch = &mut self.scratch;
                    let cache = self.caches.get_mut(&seq_id).unwrap();
                    // Cube reads a full bucket, including unused rows. Prevent
                    // masked entries from contributing 0 * NaN via uninitialized V.
                    for block in &mut cache.blocks {
                        if let BlockCache::Dsa(d) = block {
                            let tail = DENSE_GRAPH_KEYS - cache.offset;
                            let mut v = d.v.slice_dim0(cache.offset as i64, tail as i64);
                            let mut k = d.k.slice_dim0(cache.offset as i64, tail as i64);
                            ops::zero_tensor(&self.ctx, &mut k)?;
                            ops::zero_tensor(&self.ctx, &mut v)?;
                        }
                    }
                    let cap_mark = self.ctx.arena_mark();
                    let gemv_max_m = self.mxfp4_gemv_max_m;
                    let cap_res = AclGraph::capture(&mut self.ctx, |ctx| {
                        let mut streams_cur = ctx.arena_alloc(&[t as i64, 3, dim], DType::BF16)?;
                        let mut streams_nxt = ctx.arena_alloc(&[t as i64, 3, dim], DType::BF16)?;
                        ops::m5_init_wide_streams(ctx, &in_embeds, &mut streams_cur)?;
                        let mut cur_attn_in = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                        let mut cur_shortcut_in = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                        let mut has_shortcut_cur = false;
                        {
                            let b0 = &weights.blocks[0];
                            if let Some((s_rl, s_w)) = Self::shortcut_read(b0) {
                                ops::m5_wide_residual_fused(
                                    ctx, &streams_cur, None, None, None, None,
                                    &b0.attn_conn.read_logit, &b0.attn_norm,
                                    Some(s_rl), Some(s_w), None, &mut cur_attn_in, Some(&mut cur_shortcut_in),
                                    0.0, eps,
                                )?;
                                has_shortcut_cur = true;
                            } else {
                                ops::m5_wide_residual_fused(
                                    ctx, &streams_cur, None, None, None, None,
                                    &b0.attn_conn.read_logit, &b0.attn_norm,
                                    None, None, None, &mut cur_attn_in, None,
                                    0.0, eps,
                                )?;
                            }
                        }
                        let blk_mark = ctx.arena_mark();
                        for idx in 0..n_blocks {
                            ctx.arena_reset_to(blk_mark);
                            let blk = &weights.blocks[idx];
                            let mixer_out = match (&blk.mixer, &mut cache.blocks[idx]) {
                                (MixerWeights::Gdp(gdp), BlockCache::Gdp(st)) => {
                                    Self::forward_gdp(ctx, comms, gdp, &cur_attn_in, st, save_spec_snaps, eps)?
                                }
                                (MixerWeights::Dsa(dsa), BlockCache::Dsa(dc)) => {
                                    Self::forward_dsa_graph(ctx, comms, dsa, &cur_attn_in, dc, &pos_i32)?
                                }
                                _ => bail!("Block {idx} mixer/cache kind mismatch"),
                            };
                            let (final_conn, final_u1, final_u2): (&WideResidualConn, Tensor, Option<Tensor>) = match &blk.ffn {
                                FfnWeights::None => (&blk.attn_conn, mixer_out, None),
                                FfnWeights::Dense(dense) => {
                                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                                    let mut ffn_in = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                                    ops::m5_wide_residual_fused(
                                        ctx, &streams_cur, Some(&mixer_out), None,
                                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                                        &ffn_conn.read_logit, ffn_norm, None, None,
                                        Some(&mut streams_nxt), &mut ffn_in, None, max_forget, eps,
                                    )?;
                                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                                    let ffn_out = Self::forward_dense_ffn(ctx, comms, dense, &ffn_in, clamp_scale)?;
                                    (ffn_conn, ffn_out, None)
                                }
                                FfnWeights::Moe(moe) => {
                                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                                    let mut ffn_in = ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                                    ops::m5_wide_residual_fused(
                                        ctx, &streams_cur, Some(&mixer_out), None,
                                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                                        &ffn_conn.read_logit, ffn_norm, None, None,
                                        Some(&mut streams_nxt), &mut ffn_in, None, max_forget, eps,
                                    )?;
                                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                                    anyhow::ensure!(has_shortcut_cur, "Graph block {idx} MoE missing shortcut");
                                    let (routed, shared) = Self::forward_moe(
                                        ctx, comms, scratch, moe, &ffn_in, &cur_shortcut_in, clamp_scale, eps, gemv_max_m, None,
                                    )?;
                                    (ffn_conn, routed, Some(shared))
                                }
                            };
                            if idx + 1 < n_blocks {
                                let next_blk = &weights.blocks[idx + 1];
                                if let Some((s_rl, s_w)) = Self::shortcut_read(next_blk) {
                                    ops::m5_wide_residual_fused(
                                        ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                                        Some(s_rl), Some(s_w), Some(&mut streams_nxt), &mut cur_attn_in, Some(&mut cur_shortcut_in),
                                        max_forget, eps,
                                    )?;
                                    has_shortcut_cur = true;
                                } else {
                                    ops::m5_wide_residual_fused(
                                        ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                                        None, None, Some(&mut streams_nxt), &mut cur_attn_in, None,
                                        max_forget, eps,
                                    )?;
                                    has_shortcut_cur = false;
                                }
                                std::mem::swap(&mut streams_cur, &mut streams_nxt);
                            } else {
                                ops::m5_wide_residual_fused(
                                    ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                                    Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                                    &weights.wide_readout_logit, &weights.final_norm,
                                    None, None, Some(&mut streams_nxt), &mut cur_attn_in, None,
                                    max_forget, eps,
                                )?;
                                std::mem::swap(&mut streams_cur, &mut streams_nxt);
                            }
                        }
                        ops::copy_d2d_bytes_async(ctx, &mut out_hidden, 0, &cur_attn_in, 0, t * d_usize * 2)?;
                        Ok(())
                    });
                    self.ctx.arena_reset_to(cap_mark);
                    match cap_res {
                        Ok(graph) => {
                            if self.comms.tp_rank == 0 {
                                tracing::info!("Captured {n_blocks}-block AclGraph (seq={seq_id}, T={t}, spec={save_spec_snaps})!");
                            }
                            // Tensor::from_slice already uploaded both inputs before capture.
                            graph.replay(&self.ctx)?;
                            cache.offset += t;
                            for blk in &mut cache.blocks {
                                match blk {
                                    BlockCache::Dsa(d) => d.advance(t),
                                    BlockCache::Gdp(g) => g.has_spec_snaps = save_spec_snaps,
                                }
                            }
                            let mut lh = Tensor::empty(dev, &[1, dim], DType::BF16)?;
                            ops::copy_d2d_bytes_async(&self.ctx, &mut lh, 0, &out_hidden, (t - 1) * d_usize * 2, d_usize * 2)?;
                            cache.last_hidden = Some(lh);
                            let mut out_owned = Tensor::empty(dev, &[t as i64, dim], DType::BF16)?;
                            ops::copy_d2d_bytes_async(&self.ctx, &mut out_owned, 0, &out_hidden, 0, t * d_usize * 2)?;
                            let sg = SeqDecodeGraph {
                                in_embeds, pos_i32, out_hidden, graph, workspace_gen: self.ctx.workspace_gen,
                            };
                            if t == 1 { cache.graph_t1 = Some(sg); } else { cache.graph_t4 = Some(sg); }
                            return Ok((out_owned, Vec::new()));
                        }
                        Err(e) => {
                            if self.comms.tp_rank == 0 {
                                tracing::warn!("AclGraph capture (T={t}) fallback to eager: {e:#}");
                            }
                            cache.graph_disabled = true;
                        }
                    }
                } else {
                    // Mark warmed after this eager step completes (so workspace & ACLNN JIT are ready!)
                    let c = self.caches.get_mut(&seq_id).unwrap();
                    if t == 1 { c.graph_warm_t1 = true; } else { c.graph_warm_t4 = true; }
                }
            }
        }
        let embeds = self.ctx.arena_from_slice(&[t as i64, dim], DType::BF16, &emb_u16)?;

        // Persistent inter-block buffers (allocated BEFORE block arena mark!)
        let mut streams_cur = self.ctx.arena_alloc(&[t as i64, 3, dim], DType::BF16)?;
        let mut streams_nxt = self.ctx.arena_alloc(&[t as i64, 3, dim], DType::BF16)?;
        ops::m5_init_wide_streams(&self.ctx, &embeds, &mut streams_cur)?;

        let mut cur_attn_in = self.ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
        let mut cur_shortcut_in = self.ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
        let mut has_shortcut_cur = false;

        let mut taps: Vec<(usize, Vec<f32>)> = Vec::new();

        if n_blocks == 0 {
            ops::m5_wide_residual_fused(
                &self.ctx, &streams_cur, None, None, None, None,
                &self.weights.wide_readout_logit, &self.weights.final_norm,
                None, None, None, &mut cur_attn_in, None, 0.0, eps,
            )?;
            return Ok((cur_attn_in, taps));
        }

        // Initial read before block 0
        {
            let b0 = &self.weights.blocks[0];
            if let Some((s_rl, s_w)) = Self::shortcut_read(b0) {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur, None, None, None, None,
                    &b0.attn_conn.read_logit, &b0.attn_norm,
                    Some(s_rl), Some(s_w), None, &mut cur_attn_in, Some(&mut cur_shortcut_in),
                    0.0, eps,
                )?;
                has_shortcut_cur = true;
            } else {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur, None, None, None, None,
                    &b0.attn_conn.read_logit, &b0.attn_norm,
                    None, None, None, &mut cur_attn_in, None,
                    0.0, eps,
                )?;
            }
        }

        let cache = self.caches.get_mut(&seq_id).unwrap();
        let blk_mark = self.ctx.arena_mark();

        for idx in 0..n_blocks {
            self.ctx.arena_reset_to(blk_mark);
            let blk = &self.weights.blocks[idx];

            let p_en = self.prof.enabled && t == 1;
            let tm0 = if p_en { self.ctx.sync()?; Some(Instant::now()) } else { None };
            // 1. Mixer (GDP or DSA)
            let mixer_out = match (&blk.mixer, &mut cache.blocks[idx]) {
                (MixerWeights::Gdp(gdp), BlockCache::Gdp(st)) => {
                    let o = Self::forward_gdp(&mut self.ctx, &self.comms, gdp, &cur_attn_in, st, save_spec_snaps, eps)?;
                    if let Some(t0) = tm0 { self.ctx.sync()?; self.prof.gdp_ms += t0.elapsed().as_secs_f64() * 1e3; }
                    o
                }
                (MixerWeights::Dsa(dsa), BlockCache::Dsa(dc)) => {
                    let o = Self::forward_dsa(&mut self.ctx, &self.comms, dsa, &cur_attn_in, dc)?;
                    if let Some(t0) = tm0 { self.ctx.sync()?; self.prof.dsa_ms += t0.elapsed().as_secs_f64() * 1e3; }
                    o
                }
                _ => bail!("Block {idx} mixer/cache kind mismatch"),
            };

            // 2. Optional FFN / LatentMoE
            let (final_conn, final_u1, final_u2): (&WideResidualConn, Tensor, Option<Tensor>) = match &blk.ffn {
                FfnWeights::None => (&blk.attn_conn, mixer_out, None),
                FfnWeights::Dense(dense) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                    let mut ffn_in = self.ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur,
                        Some(&mixer_out), None,
                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                        &ffn_conn.read_logit, ffn_norm,
                        None, None,
                        Some(&mut streams_nxt), &mut ffn_in, None,
                        max_forget, eps,
                    )?;
                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                    let td0 = if p_en { self.ctx.sync()?; Some(Instant::now()) } else { None };
                    let ffn_out = Self::forward_dense_ffn(&mut self.ctx, &self.comms, dense, &ffn_in, clamp_scale)?;
                    if let Some(t0) = td0 { self.ctx.sync()?; self.prof.dense_ms += t0.elapsed().as_secs_f64() * 1e3; }
                    (ffn_conn, ffn_out, None)
                }
                FfnWeights::Moe(moe) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                    let mut ffn_in = self.ctx.arena_alloc(&[t as i64, dim], DType::BF16)?;
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur,
                        Some(&mixer_out), None,
                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                        &ffn_conn.read_logit, ffn_norm,
                        None, None,
                        Some(&mut streams_nxt), &mut ffn_in, None,
                        max_forget, eps,
                    )?;
                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                    anyhow::ensure!(has_shortcut_cur, "Block {idx} MoE missing shortcut input");
                    let (routed, shared) = Self::forward_moe(
                        &mut self.ctx, &self.comms, &mut self.scratch, moe,
                        &ffn_in, &cur_shortcut_in, clamp_scale, eps, self.mxfp4_gemv_max_m, Some(&mut self.prof),
                    )?;
                    (ffn_conn, routed, Some(shared))
                }
            };

            // 3. Fused write of this block + read of next block (or final readout on last block!)
            if idx + 1 < n_blocks {
                let next_blk = &self.weights.blocks[idx + 1];
                if let Some((s_rl, s_w)) = Self::shortcut_read(next_blk) {
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur,
                        Some(&final_u1), final_u2.as_ref(),
                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                        Some(s_rl), Some(s_w),
                        Some(&mut streams_nxt), &mut cur_attn_in, Some(&mut cur_shortcut_in),
                        max_forget, eps,
                    )?;
                    has_shortcut_cur = true;
                } else {
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur,
                        Some(&final_u1), final_u2.as_ref(),
                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                        None, None,
                        Some(&mut streams_nxt), &mut cur_attn_in, None,
                        max_forget, eps,
                    )?;
                    has_shortcut_cur = false;
                }
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
            } else {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur,
                    Some(&final_u1), final_u2.as_ref(),
                    Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                    &self.weights.wide_readout_logit, &self.weights.final_norm,
                    None, None,
                    Some(&mut streams_nxt), &mut cur_attn_in, None,
                    max_forget, eps,
                )?;
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
            }

            if tap_blocks && self.comms.tp_rank == 0 {
                // Capture first 8 values of last token of cur_attn_in for exact layer-by-layer parity check
                self.ctx.sync()?;
                let mut row_u16 = vec![0u16; dim as usize];
                let last_row = cur_attn_in.slice_dim0((t - 1) as i64, 1);
                last_row.buf.copy_to_host(&mut row_u16)?;
                let sample: Vec<f32> = row_u16.iter().take(16).map(|&u| bf16::from_bits(u).to_f32()).collect();
                taps.push((idx, sample));
            }
        }

        cache.offset += t;
        if self.prof.enabled && t == 1 {
            self.prof.steps += 1;
            if self.prof.steps == 30 {
                let n = self.prof.steps as f64;
                tracing::info!(
                    "[PROFILE avg over {} T=1 steps] GDP(40L)={:.2}ms | DSA(12L)={:.2}ms | Dense(4L)={:.2}ms | MoE_router+shared={:.2}ms | MoE_experts={:.2}ms (avg {:.1} local exp/step) | MoE_AR+up={:.2}ms | lm_head={:.2}ms",
                    self.prof.steps,
                    self.prof.gdp_ms / n,
                    self.prof.dsa_ms / n,
                    self.prof.dense_ms / n,
                    self.prof.moe_router_shared_ms / n,
                    self.prof.moe_experts_ms / n,
                    self.prof.local_experts_run as f64 / n,
                    self.prof.moe_ar_up_ms / n,
                    self.prof.lm_head_ms / n,
                );
            }
        }
        // Save last token hidden state [1, dim] BF16 for MTP drafting
        let mut last_h = Tensor::empty(self.ctx.device_id, &[1, dim], DType::BF16)?;
        let last_src = cur_attn_in.slice_dim0((t - 1) as i64, 1);
        ops::copy_d2d_bytes_async(&self.ctx, &mut last_h, 0, &last_src, 0, (dim as usize) * 2)?;
        cache.last_hidden = Some(last_h);

        // Copy output out of arena into owned Tensor before caller resets arena
        let mut out_owned = Tensor::empty(self.ctx.device_id, &[t as i64, dim], DType::BF16)?;
        ops::copy_d2d_bytes_async(&self.ctx, &mut out_owned, 0, &cur_attn_in, 0, t * (dim as usize) * 2)?;
        Ok((out_owned, taps))
    }


    /// True Continuous Batching across `B` concurrent sequences packed along axis 0 (`T_tot = sum(t_i)`).
    /// Streams all dense/GDP/DSA/MoE projection weights ONCE and executes ALL HCCS/RoCE AllReduces ONCE!
    fn forward_batch_hidden_inner(
        &mut self,
        seq_ids: &[u64],
        token_seqs: &[Vec<i32>],
        vision_seqs: &[Vec<(usize, Vec<u16>)>],
        save_spec_snaps: bool,
    ) -> Result<Tensor> {
        let b = seq_ids.len();
        anyhow::ensure!(b == token_seqs.len() && b > 0, "Invalid continuous batch");
        if b == 1 {
            let v = vision_seqs.first().map(|x| x.as_slice()).unwrap_or(&[]);
            return Ok(self.forward_hidden_inner(seq_ids[0], &token_seqs[0], v, save_spec_snaps, false)?.0);
        }

        let dim = self.cfg.params.dim as i64;
        let d_usize = dim as usize;
        let max_forget = self.cfg.wide_residual_max_forget();
        let eps = self.cfg.params.norm_eps;
        let clamp_scale = self.cfg.params.squared_relu_tanh_clamp_scale;
        let n_blocks = self.weights.blocks.len();

        let mut offsets = Vec::with_capacity(b + 1);
        offsets.push(0usize);
        let mut flat_tokens = Vec::new();
        for (si, &sid) in seq_ids.iter().enumerate() {
            self.get_or_create_cache(sid)?;
            flat_tokens.extend_from_slice(&token_seqs[si]);
            offsets.push(flat_tokens.len());
        }
        let t_tot = flat_tokens.len();

        let mut emb_u16 = self.host_embed.lookup_bf16(&flat_tokens)?;
        for (si, v_list) in vision_seqs.iter().enumerate() {
            let base = offsets[si];
            let slen = token_seqs[si].len();
            for (pos, vec_bf16) in v_list {
                if *pos < slen && vec_bf16.len() == d_usize {
                    let gpos = base + *pos;
                    emb_u16[gpos * d_usize..(gpos + 1) * d_usize].copy_from_slice(vec_bf16);
                }
            }
        }
        let embeds = self.ctx.arena_from_slice(&[t_tot as i64, dim], DType::BF16, &emb_u16)?;

        let mut streams_cur = self.ctx.arena_alloc(&[t_tot as i64, 3, dim], DType::BF16)?;
        let mut streams_nxt = self.ctx.arena_alloc(&[t_tot as i64, 3, dim], DType::BF16)?;
        ops::m5_init_wide_streams(&self.ctx, &embeds, &mut streams_cur)?;

        let mut cur_attn_in = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
        let mut cur_shortcut_in = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
        let mut has_shortcut_cur = false;

        if n_blocks == 0 {
            ops::m5_wide_residual_fused(
                &self.ctx, &streams_cur, None, None, None, None,
                &self.weights.wide_readout_logit, &self.weights.final_norm,
                None, None, None, &mut cur_attn_in, None, 0.0, eps,
            )?;
            let mut out_owned = Tensor::empty(self.ctx.device_id, &[t_tot as i64, dim], DType::BF16)?;
            ops::copy_d2d_bytes_async(&self.ctx, &mut out_owned, 0, &cur_attn_in, 0, t_tot * d_usize * 2)?;
            return Ok(out_owned);
        }

        // Initial read before block 0
        {
            let b0 = &self.weights.blocks[0];
            if let Some((s_rl, s_w)) = Self::shortcut_read(b0) {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur, None, None, None, None,
                    &b0.attn_conn.read_logit, &b0.attn_norm,
                    Some(s_rl), Some(s_w), None, &mut cur_attn_in, Some(&mut cur_shortcut_in),
                    0.0, eps,
                )?;
                has_shortcut_cur = true;
            } else {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur, None, None, None, None,
                    &b0.attn_conn.read_logit, &b0.attn_norm,
                    None, None, None, &mut cur_attn_in, None,
                    0.0, eps,
                )?;
            }
        }

        let blk_mark = self.ctx.arena_mark();
        for idx in 0..n_blocks {
            self.ctx.arena_reset_to(blk_mark);
            let blk = &self.weights.blocks[idx];

            // 1. Packed Mixer: ONE input GEMM -> per-seq stateful core -> ONE output GEMM + ONE TP AllReduce!
            let mixer_out = match &blk.mixer {
                MixerWeights::Gdp(gdp) => {
                    let h = gdp.local_heads;
                    let packed_dim = 772 * h;
                    let conv_dim = 704 * h;
                    let q_scale = (128.0f32).powf(-0.5);

                    let mut qkv_all = self.ctx.arena_alloc(&[t_tot as i64, packed_dim as i64], DType::BF16)?;
                    ops::matmul(&mut self.ctx, &cur_attn_in, &gdp.wqkv_gate_db, &mut qkv_all)?;
                    let core_all = self.ctx.arena_alloc(&[t_tot as i64, h as i64, 64], DType::BF16)?;

                    for (si, &sid) in seq_ids.iter().enumerate() {
                        let off = offsets[si];
                        let ti = offsets[si + 1] - off;
                        if ti == 0 { continue; }
                        let qkv_sub = qkv_all.slice_dim0(off as i64, ti as i64);
                        let mut core_sub = core_all.slice_dim0(off as i64, ti as i64);
                        let cache = self.caches.get_mut(&sid).unwrap();
                        let st = match &mut cache.blocks[idx] {
                            BlockCache::Gdp(g) => g,
                            _ => bail!("Batch GDP cache mismatch"),
                        };
                        if save_spec_snaps {
                            st.save_spec_conv_history(&self.ctx, &qkv_sub, ti)?;
                        } else {
                            st.has_spec_snaps = false;
                        }
                        let mut conv_qkv = self.ctx.arena_alloc(&[ti as i64, conv_dim as i64], DType::BF16)?;
                        ops::m5_causal_conv1d_silu_inplace(
                            &self.ctx, &mut st.conv_state, &qkv_sub, &gdp.conv1d_weight, &mut conv_qkv,
                        )?;

                        if save_spec_snaps {
                            st.ensure_spec_bufs(self.ctx.device_id, ti)?;
                            let snaps_sub = st.spec_ssm_buf.as_ref().unwrap().slice_dim0(0, ti as i64);
                            let mut snaps_v = snaps_sub.borrowed_view(&[ti as i64, h as i64, 64, 128]);
                            ops::m5_gdp_step_packed(
                                &self.ctx, &conv_qkv, &qkv_sub, &gdp.a_log, &gdp.dt_bias, &st.ssm_state,
                                &mut core_sub, &mut snaps_v, true, gdp.decay_lower_bound, q_scale,
                            )?;
                            let snap_bytes = h * 64 * 128 * 4;
                            ops::copy_d2d_bytes_async(&self.ctx, &mut st.ssm_state, 0, &snaps_v, (ti - 1) * snap_bytes, snap_bytes)?;
                            st.has_spec_snaps = true;
                        } else {
                            let mut next_s = self.ctx.arena_alloc(&[h as i64, 64, 128], DType::F32)?;
                            ops::m5_gdp_step_packed(
                                &self.ctx, &conv_qkv, &qkv_sub, &gdp.a_log, &gdp.dt_bias, &st.ssm_state,
                                &mut core_sub, &mut next_s, false, gdp.decay_lower_bound, q_scale,
                            )?;
                            ops::copy_d2d_bytes_async(&self.ctx, &mut st.ssm_state, 0, &next_s, 0, h * 64 * 128 * 4)?;
                            st.has_spec_snaps = false;
                        }
                    }

                    let mut normed = self.ctx.arena_alloc(&[t_tot as i64, h as i64, 64], DType::BF16)?;
                    ops::m5_gated_rms_norm(
                        &self.ctx, &core_all, &qkv_all, &gdp.o_norm_weight, &mut normed,
                        packed_dim as i64, conv_dim as i64, eps,
                    )?;
                    let normed_2d = normed.borrowed_view(&[t_tot as i64, (64 * h) as i64]);
                    let mut out = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
                    ops::matmul(&mut self.ctx, &normed_2d, &gdp.wo, &mut out)?;
                    maybe_all_reduce_sum(&self.ctx, self.comms.tp_comm.as_ref(), &mut out)?;
                    out
                }
                MixerWeights::Dsa(dsa) => {
                    let q_dim = (dsa.local_q_heads * dsa.head_dim) as i64;
                    let kv_dim = dsa.head_dim as i64;
                    let qkv_end = q_dim + 2 * kv_dim;
                    let proj_dim = dsa.qkv_idx_proj.shape[1];

                    let mut proj_all = self.ctx.arena_alloc(&[t_tot as i64, proj_dim], DType::BF16)?;
                    ops::matmul(&mut self.ctx, &cur_attn_in, &dsa.qkv_idx_proj, &mut proj_all)?;
                    let attn_all = self.ctx.arena_alloc(&[t_tot as i64, dsa.local_q_heads as i64, kv_dim], DType::BF16)?;

                    for (si, &sid) in seq_ids.iter().enumerate() {
                        let off = offsets[si];
                        let ti = offsets[si + 1] - off;
                        if ti == 0 { continue; }
                        let proj_sub = proj_all.slice_dim0(off as i64, ti as i64);
                        let x_sub = cur_attn_in.slice_dim0(off as i64, ti as i64);
                        let mut attn_sub = attn_all.slice_dim0(off as i64, ti as i64);

                        let q_flat = extract_cols_2d(&mut self.ctx, &proj_sub, 0, q_dim)?;
                        let q = q_flat.borrowed_view(&[ti as i64, dsa.local_q_heads as i64, kv_dim]);
                        let k_new = extract_cols_2d(&mut self.ctx, &proj_sub, q_dim, kv_dim)?;
                        let v_new = extract_cols_2d(&mut self.ctx, &proj_sub, q_dim + kv_dim, kv_dim)?;

                        let cache = self.caches.get_mut(&sid).unwrap();
                        let dc = match &mut cache.blocks[idx] {
                            BlockCache::Dsa(d) => d,
                            _ => bail!("Batch DSA cache mismatch"),
                        };
                        let p0 = dc.offset as i64;
                        dc.write_kv(&self.ctx, &k_new, &v_new, ti)?;
                        let n_keys = dc.offset + ti;

                        let topk_idx_i64 = if let Some(idx_w) = &dsa.indexer {
                            let k_idx_raw = extract_cols_2d(&mut self.ctx, &proj_sub, qkv_end, idx_w.head_dim as i64)?;
                            let mut k_normed = self.ctx.arena_alloc(&[ti as i64, idx_w.head_dim as i64], DType::BF16)?;
                            ops::m5_layer_norm_bf16(&self.ctx, &k_idx_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, &mut k_normed, idx_w.norm_eps)?;
                            dc.write_indexer_k(&self.ctx, &k_normed, ti)?;

                            if n_keys > idx_w.topk {
                                let w_idx_raw = extract_cols_2d(&mut self.ctx, &proj_sub, qkv_end + idx_w.head_dim as i64, idx_w.n_heads as i64)?;
                                let mut q_in = self.ctx.arena_alloc(&[ti as i64, dim], DType::BF16)?;
                                ops::m5_layer_norm_bf16(&self.ctx, &x_sub, &idx_w.q_input_norm_w, &idx_w.q_input_norm_b, &mut q_in, idx_w.norm_eps)?;
                                let mut q_idx_flat = self.ctx.arena_alloc(&[ti as i64, (idx_w.n_heads * idx_w.head_dim) as i64], DType::BF16)?;
                                ops::matmul(&mut self.ctx, &q_in, &idx_w.wq_b, &mut q_idx_flat)?;
                                let keys_view = dc.indexer_k_view(n_keys).unwrap();
                                let mut scores = self.ctx.arena_alloc(&[ti as i64, n_keys as i64], DType::F32)?;
                                compute_dsa_indexer_scores_cube(&mut self.ctx, &q_idx_flat, &keys_view, &w_idx_raw, &mut scores, p0)?;
                                let mut vals_out = self.ctx.arena_alloc(&[ti as i64, idx_w.topk as i64], DType::F32)?;
                                let mut idx_i64 = self.ctx.arena_alloc(&[ti as i64, idx_w.topk as i64], DType::I64)?;
                                ops::topk(&mut self.ctx, &scores, idx_w.topk as i64, 1, true, false, &mut vals_out, &mut idx_i64)?;
                                Some(idx_i64)
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        let k_view = dc.k_view(n_keys);
                        let v_view = dc.v_view(n_keys);
                        run_mqa_attn_fast(
                            &mut self.ctx, &q, &k_view, &v_view, topk_idx_i64.as_ref(), &mut attn_sub, p0, dsa.scale,
                        )?;
                        dc.advance(ti);
                    }

                    let attn_2d = attn_all.borrowed_view(&[t_tot as i64, q_dim]);
                    let mut out = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
                    ops::matmul(&mut self.ctx, &attn_2d, &dsa.wo, &mut out)?;
                    maybe_all_reduce_sum(&self.ctx, self.comms.tp_comm.as_ref(), &mut out)?;
                    out
                }
            };

            // 2. Packed FFN / LatentMoE across ALL B sequences simultaneously!
            let (final_conn, final_u1, final_u2): (&WideResidualConn, Tensor, Option<Tensor>) = match &blk.ffn {
                FfnWeights::None => (&blk.attn_conn, mixer_out, None),
                FfnWeights::Dense(dense) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                    let mut ffn_in = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur, Some(&mixer_out), None,
                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                        &ffn_conn.read_logit, ffn_norm, None, None,
                        Some(&mut streams_nxt), &mut ffn_in, None, max_forget, eps,
                    )?;
                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                    let ffn_out = Self::forward_dense_ffn(&mut self.ctx, &self.comms, dense, &ffn_in, clamp_scale)?;
                    (ffn_conn, ffn_out, None)
                }
                FfnWeights::Moe(moe) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                    let mut ffn_in = self.ctx.arena_alloc(&[t_tot as i64, dim], DType::BF16)?;
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur, Some(&mixer_out), None,
                        Some(&blk.attn_conn.write_logit), Some(&blk.attn_conn.retention_logit),
                        &ffn_conn.read_logit, ffn_norm, None, None,
                        Some(&mut streams_nxt), &mut ffn_in, None, max_forget, eps,
                    )?;
                    std::mem::swap(&mut streams_cur, &mut streams_nxt);
                    anyhow::ensure!(has_shortcut_cur, "Batch block {idx} MoE missing shortcut input");
                    let (routed, shared) = Self::forward_moe(
                        &mut self.ctx, &self.comms, &mut self.scratch, moe,
                        &ffn_in, &cur_shortcut_in, clamp_scale, eps, self.mxfp4_gemv_max_m, Some(&mut self.prof),
                    )?;
                    (ffn_conn, routed, Some(shared))
                }
            };

            // 3. Packed fused WideResidual write + next block read (or final readout)
            if idx + 1 < n_blocks {
                let next_blk = &self.weights.blocks[idx + 1];
                if let Some((s_rl, s_w)) = Self::shortcut_read(next_blk) {
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                        Some(s_rl), Some(s_w),
                        Some(&mut streams_nxt), &mut cur_attn_in, Some(&mut cur_shortcut_in),
                        max_forget, eps,
                    )?;
                    has_shortcut_cur = true;
                } else {
                    ops::m5_wide_residual_fused(
                        &self.ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                        Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                        &next_blk.attn_conn.read_logit, &next_blk.attn_norm,
                        None, None,
                        Some(&mut streams_nxt), &mut cur_attn_in, None,
                        max_forget, eps,
                    )?;
                    has_shortcut_cur = false;
                }
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
            } else {
                ops::m5_wide_residual_fused(
                    &self.ctx, &streams_cur, Some(&final_u1), final_u2.as_ref(),
                    Some(&final_conn.write_logit), Some(&final_conn.retention_logit),
                    &self.weights.wide_readout_logit, &self.weights.final_norm,
                    None, None,
                    Some(&mut streams_nxt), &mut cur_attn_in, None,
                    max_forget, eps,
                )?;
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
            }
        }

        // Update each sequence's offset & last_hidden
        for (si, &sid) in seq_ids.iter().enumerate() {
            let off = offsets[si];
            let ti = offsets[si + 1] - off;
            if ti == 0 { continue; }
            let c = self.caches.get_mut(&sid).unwrap();
            c.offset += ti;
            let mut lh = Tensor::empty(self.ctx.device_id, &[1, dim], DType::BF16)?;
            let src = cur_attn_in.slice_dim0((off + ti - 1) as i64, 1);
            ops::copy_d2d_bytes_async(&self.ctx, &mut lh, 0, &src, 0, d_usize * 2)?;
            c.last_hidden = Some(lh);
        }

        let mut out_owned = Tensor::empty(self.ctx.device_id, &[t_tot as i64, dim], DType::BF16)?;
        ops::copy_d2d_bytes_async(&self.ctx, &mut out_owned, 0, &cur_attn_in, 0, t_tot * d_usize * 2)?;
        Ok(out_owned)
    }

    /// Compute exact FP32 local logits on `hidden_rows [M, 5632]` BF16 -> local `(max_val, global_tok_id)` per row
    /// (plus optional full local FP32 logits when `return_full` is true).
    fn compute_local_logits(
        &mut self,
        hidden_rows: &Tensor,
        return_full: bool,
    ) -> Result<(Vec<(f32, i32)>, Option<Vec<f32>>)> {
        let m = hidden_rows.shape[0] as usize;
        let dim = hidden_rows.shape[1];
        let v_loc = self.weights.vocab_local;
        let v_start = self.weights.vocab_start;

        let t_lm0 = if self.prof.enabled && m == 1 { self.ctx.sync()?; Some(Instant::now()) } else { None };
        let mark = self.ctx.arena_mark();
        let mut h_f32 = self.ctx.arena_alloc(&[m as i64, dim], DType::F32)?;
        ops::cast(&mut self.ctx, hidden_rows, &mut h_f32)?;
        let mut logits = self.ctx.arena_alloc(&[m as i64, v_loc as i64], DType::F32)?;
        ops::matmul(&mut self.ctx, &h_f32, &self.weights.lm_head_f32, &mut logits)?;

        if !return_full && v_loc % 4096 == 0 {
            let bests = ops::m5_greedy_top1(&mut self.ctx, &logits, v_start)?;
            self.ctx.reset_eager_pinned();
            if let Some(t0) = t_lm0 { self.prof.lm_head_ms += t0.elapsed().as_secs_f64() * 1e3; }
            self.ctx.arena_reset_to(mark);
            return Ok((bests, None));
        }

        let mut host_logits = vec![0.0f32; m * v_loc];
        logits.buf.copy_to_host_async(&mut host_logits, self.ctx.stream)?;
        self.ctx.sync()?;
        self.ctx.reset_eager_pinned();
        if let Some(t0) = t_lm0 { self.prof.lm_head_ms += t0.elapsed().as_secs_f64() * 1e3; }
        self.ctx.arena_reset_to(mark);

        let mut bests = Vec::with_capacity(m);
        for r in 0..m {
            let row = &host_logits[r * v_loc..(r + 1) * v_loc];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            bests.push((best_v, (v_start + best_i) as i32));
        }
        let full = if return_full { Some(host_logits) } else { None };
        Ok((bests, full))
    }

    /// Single-step Depth-3 Sequential MTP forward on `(input_ids [L], prev_hidden [L, 5632])`.
    fn forward_mtp(
        &mut self,
        seq_id: u64,
        input_ids: &[i32],
        prev_hidden: &Tensor,
    ) -> Result<Tensor> {
        let mtp: &MtpWeights = self.weights.mtp.as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
        let l = input_ids.len();
        let dim = self.cfg.params.dim as i64;
        let eps = self.cfg.params.norm_eps;
        let clamp_scale = self.cfg.params.squared_relu_tanh_clamp_scale;

        let mark = self.ctx.arena_mark();
        let emb_u16 = self.host_embed.lookup_bf16(input_ids)?;
        let emb = self.ctx.arena_from_slice(&[l as i64, dim], DType::BF16, &emb_u16)?;

        let mut e_n = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        let mut h_n = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        let mut rstd = self.ctx.arena_alloc(&[l as i64, 1], DType::F32)?;
        ops::rms_norm(&mut self.ctx, &emb, &mtp.norm_e, eps as f64, &mut e_n, &mut rstd)?;
        ops::rms_norm(&mut self.ctx, prev_hidden, &mtp.norm_h, eps as f64, &mut h_n, &mut rstd)?;

        let mut cat = self.ctx.arena_alloc(&[l as i64, dim * 2], DType::BF16)?;
        ops::cat(&mut self.ctx, vec![e_n.to_acl()?, h_n.to_acl()?], 1, &mut cat)?;
        let mut x = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        ops::matmul(&mut self.ctx, &cat, &mtp.linear, &mut x)?;

        let mut normed_attn = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        ops::rms_norm(&mut self.ctx, &x, &mtp.attn_norm, eps as f64, &mut normed_attn, &mut rstd)?;

        let cache = self.caches.get_mut(&seq_id).unwrap();
        let mtp_cache = cache.mtp_dsa.as_mut().unwrap();
        let attn_out = Self::forward_dsa(&mut self.ctx, &self.comms, &mtp.dsa, &normed_attn, mtp_cache)?;

        let mut res = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        ops::add(&mut self.ctx, &x, &attn_out, 1.0, &mut res)?;

        let mut normed_ffn = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        ops::rms_norm(&mut self.ctx, &res, &mtp.ffn_norm, eps as f64, &mut normed_ffn, &mut rstd)?;

        let (routed, shared) = Self::forward_moe(
            &mut self.ctx, &self.comms, &mut self.scratch, &mtp.moe,
            &normed_ffn, &normed_ffn, clamp_scale, eps, self.mxfp4_gemv_max_m, None,
        )?;

        let mut out_sum = self.ctx.arena_alloc(&[l as i64, dim], DType::BF16)?;
        ops::add(&mut self.ctx, &res, &routed, 1.0, &mut out_sum)?;
        ops::inplace_add(&mut self.ctx, &mut out_sum, &shared, 1.0)?;

        let mut final_h = Tensor::empty(self.ctx.device_id, &[l as i64, dim], DType::BF16)?;
        ops::rms_norm(&mut self.ctx, &out_sum, &mtp.norm, eps as f64, &mut final_h, &mut rstd)?;
        self.ctx.arena_reset_to(mark);
        Ok(final_h)
    }
}

// =============================================================================
// Multi-NPU Persistent Thread-Pool Engine (`Mistral5Engine`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct SpecCommitItem {
    pub seq_id: u64,
    pub base_offset: usize,
    pub n_commit: usize,
    pub mtp_rollback_offset: usize,
    pub sync_mtp_tokens: Vec<i32>,
    pub sync_h_rows: Vec<usize>,
}

enum WorkerCmd {
    ForwardStep {
        seq_id: u64,
        token_ids: Vec<i32>,
        vision_patches: Vec<(usize, Vec<u16>)>,
        logit_rows: Vec<usize>,
        save_spec_snaps: bool,
        return_full_logits: bool,
        tap_blocks: bool,
        reply: mpsc::SyncSender<Result<WorkerStepReply>>,
    },
    ForwardBatchStep {
        seq_ids: Vec<u64>,
        token_seqs: Vec<Vec<i32>>,
        vision_seqs: Vec<Vec<(usize, Vec<u16>)>>,
        logit_rows: Vec<usize>,
        save_spec_snaps: bool,
        return_full_logits: bool,
        reply: mpsc::SyncSender<Result<WorkerStepReply>>,
    },
    MtpDraftBatchStep {
        seq_ids: Vec<u64>,
        draft_toks: Vec<i32>,
        use_cache_last_h: bool,
        reply: mpsc::SyncSender<Result<Vec<(f32, i32)>>>,
    },
    CommitSpecAcceptBatch {
        items: Vec<SpecCommitItem>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    CloneSeq {
        src_seq_id: u64,
        dst_seq_id: u64,
        reply: mpsc::SyncSender<Result<()>>,
    },
    EncodeImage {
        bytes: Vec<u8>,
        low_detail: bool,
        reply: mpsc::SyncSender<Result<(Vec<u16>, Vec<i32>, usize, usize)>>,
    },
    MtpDraftOne {
        seq_id: u64,
        draft_tok: i32,
        use_cache_last_h: bool,
        reply: mpsc::SyncSender<Result<(f32, i32)>>,
    },
    MtpRollback {
        seq_id: u64,
        new_mtp_offset: usize,
        reply: mpsc::SyncSender<Result<()>>,
    },
    CommitSpecAccept {
        seq_id: u64,
        base_offset: usize,
        n_commit: usize,
        sync_mtp_tokens: Vec<i32>,
        sync_h_rows: Vec<usize>, // indices into last_verify_hidden
        reply: mpsc::SyncSender<Result<()>>,
    },
    ResetSeq {
        seq_id: u64,
        reply: mpsc::SyncSender<Result<()>>,
    },
    FreeSeq {
        seq_id: u64,
        reply: mpsc::SyncSender<Result<()>>,
    },
    Shutdown,
}

struct WorkerStepReply {
    local_bests: Vec<(f32, i32)>,
    full_logits: Option<Vec<f32>>,
    taps: Vec<(usize, Vec<f32>)>,
}

pub struct StepResult {
    pub argmax_tokens: Vec<i32>,
    pub full_logits: Option<Vec<Vec<f32>>>,
    pub taps: Vec<(usize, Vec<f32>)>,
}

pub struct Mistral5Engine {
    pub cfg: Arc<Mistral5Config>,
    pub cluster: ClusterConfig,
    pub has_mtp: bool,
    pub has_vision: bool,
    _runtime: AclRuntime,
    txs: Vec<mpsc::SyncSender<WorkerCmd>>,
    handles: Vec<JoinHandle<()>>,
}

impl Mistral5Engine {
    pub fn load(model_dir: impl AsRef<std::path::Path>, cluster: ClusterConfig) -> Result<Self> {
        let t_total = Instant::now();
        let runtime = AclRuntime::init()?;
        let (cfg, index) = load_config_and_index(&model_dir)?;
        let cfg = Arc::new(cfg);
        let host_embed = load_host_embedding(&index)?;

        tracing::info!(
            "Initializing Mistral 5 Flash on {} | blocks={} | mtp={} | nz={} | moe_tp={} | gemv_max_m={}",
            cluster.plan.describe(),
            cluster.max_blocks.unwrap_or(cfg.num_blocks()),
            cluster.load_mtp,
            cluster.use_fractal_nz,
            cluster.moe_tp_sharded,
            cluster.mxfp4_gemv_max_m,
        );

        let comms_list = init_rank_comms(&cluster)?;
        let n_local = cluster.devices.len();
        let index_arc = Arc::new(index);
        let has_mtp = cluster.load_mtp && cfg.params.mtp.is_some() && index_arc.contains("mtp_linear.weight");
        let has_vision = cluster.load_vision && cfg.params.vision_encoder.is_some() && index_arc.contains("vision_encoder.patch_conv.weight");

        anyhow::ensure!(comms_list.len() == n_local, "wrong number of local rank communicators");
        let (txs, rxs): (Vec<_>, Vec<_>) = (0..n_local)
            .map(|_| mpsc::sync_channel::<WorkerCmd>(4))
            .unzip();
        let (init_tx, init_rx) = mpsc::channel::<Result<()>>();
        let mut workers = Starting::new(n_local, || {
            // No forward commands are issued until every rank has loaded.
            for tx in &txs {
                let _ = tx.send(WorkerCmd::Shutdown);
            }
        });

        for (lr, (comms, rx)) in comms_list.into_iter().zip(rxs).enumerate() {
            let dev_id = cluster.devices[lr];
            let mut ready = Report::new(&init_tx, lr);
            let cfg_c = Arc::clone(&cfg);
            let idx_c = Arc::clone(&index_arc);
            let emb_c = Arc::clone(&host_embed);
            let cl_c = cluster.clone();

            let h = thread::Builder::new()
                .name(format!("m5-npu{dev_id}"))
                .spawn(move || {
                    let res = (|| -> Result<RankEngine> {
                        let mut ctx = DeviceCtx::new(dev_id, 256 * 1024 * 1024)?;
                        ctx.init_arena(1536 * 1024 * 1024)?;
                        let weights = load_rank_weights(
                            &mut ctx, &idx_c, &cfg_c, &cl_c, comms.tp_rank, comms.ep_rank,
                        )?;
                        let e_hidden = cfg_c.params.moe.expert_hidden_dim as i64;
                        let local_hidden = if cl_c.moe_tp_sharded { e_hidden / (cl_c.plan.tp as i64) } else { e_hidden };
                        let e_latent = cfg_c.params.moe.expert_latent_dim as i64;
                        let k_top = cfg_c.params.moe.num_experts_per_tok as i64;
                        let n_loc_exp = if cl_c.moe_tp_sharded {
                            cfg_c.params.moe.num_experts as i64
                        } else {
                            (cfg_c.params.moe.num_experts as usize / cl_c.plan.ep) as i64
                        };
                        let scratch = RankScratch::new(dev_id, n_loc_exp, local_hidden, e_latent, k_top, cl_c.moe_tp_sharded)?;
                        let vision = if lr == 0 && cl_c.load_vision {
                            if let Some(vcfg) = cfg_c.params.vision_encoder.clone() {
                                if idx_c.contains("vision_encoder.patch_conv.weight") {
                                    Some(Mistral5Vision::load(&ctx, &idx_c, vcfg, cfg_c.params.norm_eps)?)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        Ok(RankEngine {
                            ctx,
                            weights,
                            comms,
                            scratch,
                            cfg: cfg_c,
                            host_embed: emb_c,
                            mxfp4_gemv_max_m: cl_c.mxfp4_gemv_max_m,
                            caches: HashMap::new(),
                            cache_pool: Vec::new(),
                            init_kv_cap: 4096,
                            vision,
                            use_acl_graph: cl_c.moe_tp_sharded && std::env::var("MISTRAL5_ACL_GRAPH").map(|v| v == "1").unwrap_or(false) && std::env::var("MISTRAL5_PROFILE").map(|v| v != "1").unwrap_or(true),
                            prof: StepProfile { enabled: lr == 0 && std::env::var("MISTRAL5_PROFILE").map(|v| v == "1").unwrap_or(false), ..Default::default() },
                        })
                    })();

                    let mut eng = match res {
                        Ok(e) => {
                            ready.send(Ok(()));
                            e
                        }
                        Err(e) => {
                            ready.send(Err(e));
                            return;
                        }
                    };

                    let mut last_verify_hidden: HashMap<u64, Tensor> = HashMap::new();
                    let mut mtp_draft_h: HashMap<u64, Tensor> = HashMap::new();

                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            WorkerCmd::ForwardStep {
                                seq_id, token_ids, vision_patches, logit_rows, save_spec_snaps,
                                return_full_logits, tap_blocks, reply,
                            } => {
                                let out = (|| -> Result<WorkerStepReply> {
                                    eng.ctx.set_current()?;
                                    let step_mark = eng.ctx.arena_mark();
                                    let (hidden_all, taps) = eng.forward_hidden_inner(
                                        seq_id, &token_ids, &vision_patches, save_spec_snaps, tap_blocks,
                                    )?;
                                    eng.ctx.arena_reset_to(step_mark);

                                    // Gather requested logit rows
                                    let m = logit_rows.len();
                                    let dim = eng.cfg.params.dim as i64;
                                    let (local_bests, full_logits) = if m == 0 {
                                        (Vec::new(), None)
                                    } else if m == token_ids.len() && logit_rows.iter().enumerate().all(|(i, &r)| i == r) {
                                        eng.compute_local_logits(&hidden_all, return_full_logits)?
                                    } else {
                                        let mut g = eng.ctx.arena_alloc(&[m as i64, dim], DType::BF16)?;
                                        let rb = (dim as usize) * 2;
                                        for (i, &ri) in logit_rows.iter().enumerate() {
                                            ops::copy_d2d_bytes_async(&eng.ctx, &mut g, i * rb, &hidden_all, ri * rb, rb)?;
                                        }
                                        let res = eng.compute_local_logits(&g, return_full_logits)?;
                                        eng.ctx.arena_reset_to(step_mark);
                                        res
                                    };

                                    if save_spec_snaps {
                                        last_verify_hidden.insert(seq_id, hidden_all);
                                    }
                                    Ok(WorkerStepReply { local_bests, full_logits, taps })
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::ForwardBatchStep {
                                seq_ids, token_seqs, vision_seqs, logit_rows, save_spec_snaps, return_full_logits, reply,
                            } => {
                                let out = (|| -> Result<WorkerStepReply> {
                                    eng.ctx.set_current()?;
                                    let step_mark = eng.ctx.arena_mark();
                                    let hidden_all = eng.forward_batch_hidden_inner(
                                        &seq_ids, &token_seqs, &vision_seqs, save_spec_snaps,
                                    )?;
                                    eng.ctx.arena_reset_to(step_mark);
                                    let m = logit_rows.len();
                                    let dim = eng.cfg.params.dim as i64;
                                    let (local_bests, full_logits) = if m == 0 {
                                        (Vec::new(), None)
                                    } else if m == hidden_all.shape[0] as usize && logit_rows.iter().enumerate().all(|(i, &r)| i == r) {
                                        eng.compute_local_logits(&hidden_all, return_full_logits)?
                                    } else {
                                        let mut g = eng.ctx.arena_alloc(&[m as i64, dim], DType::BF16)?;
                                        let rb = (dim as usize) * 2;
                                        for (i, &ri) in logit_rows.iter().enumerate() {
                                            ops::copy_d2d_bytes_async(&eng.ctx, &mut g, i * rb, &hidden_all, ri * rb, rb)?;
                                        }
                                        let res = eng.compute_local_logits(&g, return_full_logits)?;
                                        eng.ctx.arena_reset_to(step_mark);
                                        res
                                    };
                                    if save_spec_snaps {
                                        let rb = (dim as usize) * 2;
                                        let mut off = 0usize;
                                        for (si, &sid) in seq_ids.iter().enumerate() {
                                            let ti = token_seqs[si].len();
                                            let mut vh = Tensor::empty(eng.ctx.device_id, &[ti as i64, dim], DType::BF16)?;
                                            ops::copy_d2d_bytes_async(&eng.ctx, &mut vh, 0, &hidden_all, off * rb, ti * rb)?;
                                            last_verify_hidden.insert(sid, vh);
                                            off += ti;
                                        }
                                        eng.ctx.sync()?;
                                    }
                                    Ok(WorkerStepReply { local_bests, full_logits, taps: Vec::new() })
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::MtpDraftBatchStep { seq_ids, draft_toks, use_cache_last_h, reply } => {
                                let out = (|| -> Result<Vec<(f32, i32)>> {
                                    eng.ctx.set_current()?;
                                    let mut bests_out = Vec::with_capacity(seq_ids.len());
                                    for (&sid, &dtok) in seq_ids.iter().zip(draft_toks.iter()) {
                                        let prev_h = if use_cache_last_h {
                                            let c = eng.caches.get(&sid)
                                                .ok_or_else(|| anyhow::anyhow!("Missing cache for seq {sid}"))?;
                                            let lh = c.last_hidden.as_ref()
                                                .ok_or_else(|| anyhow::anyhow!("Missing last_hidden for seq {sid}"))?;
                                            lh.borrowed_view(&lh.shape)
                                        } else {
                                            let dh = mtp_draft_h.get(&sid)
                                                .ok_or_else(|| anyhow::anyhow!("Missing mtp_draft_h for seq {sid}"))?;
                                            dh.borrowed_view(&dh.shape)
                                        };
                                        let h_next = eng.forward_mtp(sid, &[dtok], &prev_h)?;
                                        let (bests, _) = eng.compute_local_logits(&h_next, false)?;
                                        mtp_draft_h.insert(sid, h_next);
                                        bests_out.push(bests[0]);
                                    }
                                    Ok(bests_out)
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::CommitSpecAcceptBatch { items, reply } => {
                                let out = (|| -> Result<()> {
                                    eng.ctx.set_current()?;
                                    let dim = eng.cfg.params.dim as i64;
                                    let rb = (dim as usize) * 2;
                                    for item in &items {
                                        if let Some(c) = eng.caches.get_mut(&item.seq_id) {
                                            c.commit_spec_accept(&eng.ctx, item.base_offset, item.n_commit)?;
                                            if let Some(m) = &mut c.mtp_dsa {
                                                m.truncate(item.mtp_rollback_offset);
                                            }
                                            if let Some(vh) = last_verify_hidden.get(&item.seq_id) {
                                                let mut lh = Tensor::empty(eng.ctx.device_id, &[1, dim], DType::BF16)?;
                                                let src = vh.slice_dim0((item.n_commit - 1) as i64, 1);
                                                ops::copy_d2d_bytes_async(&eng.ctx, &mut lh, 0, &src, 0, rb)?;
                                                c.last_hidden = Some(lh);
                                            }
                                        }
                                        if !item.sync_mtp_tokens.is_empty() && eng.weights.mtp.is_some() {
                                            if let Some(vh) = last_verify_hidden.get(&item.seq_id) {
                                                let m = item.sync_mtp_tokens.len();
                                                let mut h_cat = Tensor::empty(eng.ctx.device_id, &[m as i64, dim], DType::BF16)?;
                                                for (i, &ri) in item.sync_h_rows.iter().enumerate() {
                                                    ops::copy_d2d_bytes_async(&eng.ctx, &mut h_cat, i * rb, vh, ri * rb, rb)?;
                                                }
                                                let _ = eng.forward_mtp(item.seq_id, &item.sync_mtp_tokens, &h_cat)?;
                                            }
                                        }
                                    }
                                    eng.ctx.sync()?;
                                    Ok(())
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::CloneSeq { src_seq_id, dst_seq_id, reply } => {
                                let out = (|| -> Result<()> {
                                    eng.ctx.set_current()?;
                                    eng.get_or_create_cache(dst_seq_id)?;
                                    // Borrow src and dst cleanly via remove + reinsert (zero extra allocation!)
                                    if let Some(src_c) = eng.caches.remove(&src_seq_id) {
                                        let clone_res = {
                                            let dst_c = eng.caches.get_mut(&dst_seq_id).unwrap();
                                            dst_c.clone_from(&eng.ctx, &src_c)
                                        };
                                        eng.caches.insert(src_seq_id, src_c);
                                        clone_res?;
                                        eng.ctx.sync()?;
                                        Ok(())
                                    } else {
                                        anyhow::bail!("CloneSeq: missing src_seq_id {src_seq_id}")
                                    }
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::EncodeImage { bytes, low_detail, reply } => {
                                let out = (|| -> Result<(Vec<u16>, Vec<i32>, usize, usize)> {
                                    let vis = eng.vision.as_ref()
                                        .ok_or_else(|| anyhow::anyhow!("Pixtral vision encoder not loaded on NPU 0"))?;
                                    vis.encode_image_bytes(&mut eng.ctx, &bytes, low_detail)
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::MtpDraftOne { seq_id, draft_tok, use_cache_last_h, reply } => {
                                let out = (|| -> Result<(f32, i32)> {
                                    eng.ctx.set_current()?;
                                    let prev_h = if use_cache_last_h {
                                        let c = eng.caches.get(&seq_id)
                                            .ok_or_else(|| anyhow::anyhow!("Missing cache for seq {seq_id}"))?;
                                        let lh = c.last_hidden.as_ref()
                                            .ok_or_else(|| anyhow::anyhow!("Missing last_hidden for seq {seq_id}"))?;
                                        lh.borrowed_view(&lh.shape)
                                    } else {
                                        let dh = mtp_draft_h.get(&seq_id)
                                            .ok_or_else(|| anyhow::anyhow!("Missing mtp_draft_h for seq {seq_id}"))?;
                                        dh.borrowed_view(&dh.shape)
                                    };
                                    let h_next = eng.forward_mtp(seq_id, &[draft_tok], &prev_h)?;
                                    let (bests, _) = eng.compute_local_logits(&h_next, false)?;
                                    mtp_draft_h.insert(seq_id, h_next);
                                    Ok(bests[0])
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::MtpRollback { seq_id, new_mtp_offset, reply } => {
                                let out = (|| -> Result<()> {
                                    if let Some(c) = eng.caches.get_mut(&seq_id) {
                                        if let Some(m) = &mut c.mtp_dsa {
                                            m.truncate(new_mtp_offset);
                                        }
                                    }
                                    Ok(())
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::CommitSpecAccept {
                                seq_id, base_offset, n_commit, sync_mtp_tokens, sync_h_rows, reply,
                            } => {
                                let out = (|| -> Result<()> {
                                    eng.ctx.set_current()?;
                                    if let Some(c) = eng.caches.get_mut(&seq_id) {
                                        c.commit_spec_accept(&eng.ctx, base_offset, n_commit)?;
                                        // Update cache.last_hidden to last accepted hidden row
                                        if let Some(vh) = last_verify_hidden.get(&seq_id) {
                                            let dim = eng.cfg.params.dim as i64;
                                            let mut lh = Tensor::empty(eng.ctx.device_id, &[1, dim], DType::BF16)?;
                                            let src = vh.slice_dim0((n_commit - 1) as i64, 1);
                                            ops::copy_d2d_bytes_async(&eng.ctx, &mut lh, 0, &src, 0, (dim as usize) * 2)?;
                                            c.last_hidden = Some(lh);
                                        }
                                    }
                                    if !sync_mtp_tokens.is_empty() && eng.weights.mtp.is_some() {
                                        if let Some(vh) = last_verify_hidden.get(&seq_id) {
                                            let dim = eng.cfg.params.dim as i64;
                                            let m = sync_mtp_tokens.len();
                                            let mut h_cat = Tensor::empty(eng.ctx.device_id, &[m as i64, dim], DType::BF16)?;
                                            let rb = (dim as usize) * 2;
                                            for (i, &ri) in sync_h_rows.iter().enumerate() {
                                                ops::copy_d2d_bytes_async(&eng.ctx, &mut h_cat, i * rb, vh, ri * rb, rb)?;
                                            }
                                            let _ = eng.forward_mtp(seq_id, &sync_mtp_tokens, &h_cat)?;
                                        }
                                    }
                                    eng.ctx.sync()?;
                                    Ok(())
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::ResetSeq { seq_id, reply } => {
                                let out = (|| -> Result<()> {
                                    eng.ctx.set_current()?;
                                    if let Some(c) = eng.caches.get_mut(&seq_id) {
                                        c.reset_keep_graphs(&eng.ctx)?;
                                    }
                                    last_verify_hidden.remove(&seq_id);
                                    mtp_draft_h.remove(&seq_id);
                                    eng.ctx.sync()?;
                                    Ok(())
                                })();
                                let _ = reply.send(out);
                            }
                            WorkerCmd::FreeSeq { seq_id, reply } => {
                                if let Some(c) = eng.caches.remove(&seq_id) {
                                    let has_g = c.graph_t1.is_some() || c.graph_t4.is_some();
                                    let small_cap = c.blocks.iter().all(|b| !matches!(b, BlockCache::Dsa(d) if d.cap > 4096));
                                    if small_cap && (eng.cache_pool.len() < 8 || has_g) {
                                        if eng.cache_pool.len() >= 8 {
                                            eng.cache_pool.remove(0);
                                        }
                                        eng.cache_pool.push(c);
                                    }
                                }
                                last_verify_hidden.remove(&seq_id);
                                mtp_draft_h.remove(&seq_id);
                                let _ = reply.send(Ok(()));
                            }
                            WorkerCmd::Shutdown => break,
                        }
                    }
                })?;
            workers.push(h);
        }

        drop(init_tx);
        for _ in 0..n_local {
            init_rx.recv()??;
        }
        let handles = workers.finish();
        // Release raw shard mmaps asynchronously so host memory frees cleanly
        let stale = index_arc.take_all_shards();
        thread::spawn(move || drop(stale));

        tracing::info!("Mistral 5 Flash Engine READY in {:.2}s!", t_total.elapsed().as_secs_f64());

        Ok(Self { cfg, cluster, has_mtp, has_vision, _runtime: runtime, txs, handles })
    }

    /// Execute one forward step on `seq_id` across all NPU ranks in lockstep.
    pub fn forward_step(
        &self,
        seq_id: u64,
        token_ids: &[i32],
        logit_rows: &[usize],
        save_spec_snaps: bool,
        return_full_logits: bool,
        tap_blocks: bool,
    ) -> Result<StepResult> {
        self.forward_step_mm(seq_id, token_ids, &[], logit_rows, save_spec_snaps, return_full_logits, tap_blocks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_mm(
        &self,
        seq_id: u64,
        token_ids: &[i32],
        vision_patches: &[(usize, Vec<u16>)],
        logit_rows: &[usize],
        save_spec_snaps: bool,
        return_full_logits: bool,
        tap_blocks: bool,
    ) -> Result<StepResult> {
        // Automatic 512-token Chunked Prefill: guarantees zero arena OOM up to 128K context!
        const PREFILL_CHUNK: usize = 512;
        if token_ids.len() > PREFILL_CHUNK && !save_spec_snaps && !tap_blocks {
            let n = token_ids.len();
            let mut pos = 0usize;
            while pos + PREFILL_CHUNK < n {
                let end = pos + PREFILL_CHUNK;
                let sub_vp: Vec<(usize, Vec<u16>)> = vision_patches
                    .iter()
                    .filter(|(p, _)| *p >= pos && *p < end)
                    .map(|(p, v)| (*p - pos, v.clone()))
                    .collect();
                let _ = self.forward_step_mm(seq_id, &token_ids[pos..end], &sub_vp, &[], false, false, false)?;
                pos = end;
            }
            let sub_vp: Vec<(usize, Vec<u16>)> = vision_patches
                .iter()
                .filter(|(p, _)| *p >= pos)
                .map(|(p, v)| (*p - pos, v.clone()))
                .collect();
            let sub_lr: Vec<usize> = logit_rows.iter().filter(|&&r| r >= pos).map(|&r| r - pos).collect();
            return self.forward_step_mm(seq_id, &token_ids[pos..], &sub_vp, &sub_lr, false, return_full_logits, false);
        }

        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::ForwardStep {
                seq_id,
                token_ids: token_ids.to_vec(),
                vision_patches: vision_patches.to_vec(),
                logit_rows: logit_rows.to_vec(),
                save_spec_snaps,
                return_full_logits,
                tap_blocks,
                reply: rtx,
            })?;
            rxs.push(rrx);
        }

        let mut replies = Vec::with_capacity(rxs.len());
        for rx in rxs {
            replies.push(rx.recv()??);
        }

        let m = logit_rows.len();
        let mut argmax_tokens = vec![0i32; m];
        for r in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_tok = 0i32;
            for rep in &replies {
                let (v, tid) = rep.local_bests[r];
                if v > best_v {
                    best_v = v;
                    best_tok = tid;
                }
            }
            argmax_tokens[r] = best_tok;
        }

        let full_logits = if return_full_logits && m > 0 {
            let vocab = self.cfg.params.vocab_size as usize;
            let mut rows = vec![Vec::with_capacity(vocab); m];
            let v_loc = vocab / self.cluster.plan.tp;
            for rep in replies.iter().take(self.cluster.plan.tp) {
                let fl = rep.full_logits.as_ref().unwrap();
                for r in 0..m {
                    rows[r].extend_from_slice(&fl[r * v_loc..(r + 1) * v_loc]);
                }
            }
            Some(rows)
        } else {
            None
        };

        let taps = replies.into_iter().next().map(|r| r.taps).unwrap_or_default();
        Ok(StepResult { argmax_tokens, full_logits, taps })
    }


    /// Execute a continuous batch across `B` concurrent sequences in ONE fused forward pass!
    pub fn forward_batch_step(
        &self,
        seq_ids: &[u64],
        token_seqs: &[Vec<i32>],
        vision_seqs: &[Vec<(usize, Vec<u16>)>],
        logit_rows: &[usize],
        return_full_logits: bool,
    ) -> Result<StepResult> {
        self.forward_batch_step_spec(seq_ids, token_seqs, vision_seqs, logit_rows, false, return_full_logits)
    }

    pub fn forward_batch_step_spec(
        &self,
        seq_ids: &[u64],
        token_seqs: &[Vec<i32>],
        vision_seqs: &[Vec<(usize, Vec<u16>)>],
        logit_rows: &[usize],
        save_spec_snaps: bool,
        return_full_logits: bool,
    ) -> Result<StepResult> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::ForwardBatchStep {
                seq_ids: seq_ids.to_vec(),
                token_seqs: token_seqs.to_vec(),
                vision_seqs: vision_seqs.to_vec(),
                logit_rows: logit_rows.to_vec(),
                save_spec_snaps,
                return_full_logits,
                reply: rtx,
            })?;
            rxs.push(rrx);
        }
        let mut replies = Vec::with_capacity(rxs.len());
        for rx in rxs {
            replies.push(rx.recv()??);
        }
        let m = logit_rows.len();
        let mut argmax_tokens = vec![0i32; m];
        for r in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_tok = 0i32;
            for rep in &replies {
                let (v, tid) = rep.local_bests[r];
                if v > best_v {
                    best_v = v;
                    best_tok = tid;
                }
            }
            argmax_tokens[r] = best_tok;
        }
        let full_logits = if return_full_logits && m > 0 {
            let vocab = self.cfg.params.vocab_size as usize;
            let mut rows = vec![Vec::with_capacity(vocab); m];
            let v_loc = vocab / self.cluster.plan.tp;
            for rep in replies.iter().take(self.cluster.plan.tp) {
                let fl = rep.full_logits.as_ref().unwrap();
                for r in 0..m {
                    rows[r].extend_from_slice(&fl[r * v_loc..(r + 1) * v_loc]);
                }
            }
            Some(rows)
        } else {
            None
        };
        Ok(StepResult { argmax_tokens, full_logits, taps: Vec::new() })
    }

    /// Encode PNG/JPEG/WebP bytes on NPU 0 Pixtral Vision Encoder -> `(embeds_bf16 [mh*mw*5632], placeholder_toks, mh, mw)`.
    pub fn encode_image_bytes(&self, bytes: &[u8], low_detail: bool) -> Result<(Vec<u16>, Vec<i32>, usize, usize)> {
        let (rtx, rrx) = mpsc::sync_channel(1);
        self.txs[0].send(WorkerCmd::EncodeImage {
            bytes: bytes.to_vec(),
            low_detail,
            reply: rtx,
        })?;
        rrx.recv()?
    }

    /// Streaming generation with exact temperature / top-p / top-k / repetition-penalty sampling
    /// (and automatic lossless Depth-3 MTP acceleration when greedy + `use_mtp`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &self,
        seq_id: u64,
        prompt_ids: &[i32],
        vision_patches: &[(usize, Vec<u16>)],
        max_new_tokens: usize,
        eos_ids: &[i32],
        params: &SamplingParams,
        use_mtp: bool,
        mut on_token: F,
    ) -> Result<GenStats>
    where
        F: FnMut(i32) -> bool,
    {
        if params.is_greedy() && vision_patches.is_empty() && use_mtp && self.has_mtp {
            let stats = self.generate_greedy(seq_id, prompt_ids, max_new_tokens, eos_ids, true)?;
            for &t in &stats.generated {
                if !on_token(t) { break; }
            }
            return Ok(stats);
        }

        self.reset_seq(seq_id)?;
        let need_logits = !params.is_greedy();
        let mut rng_state = params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15u64);
        let t_p0 = Instant::now();
        let p_len = prompt_ids.len();
        let prefill = self.forward_step_mm(
            seq_id, prompt_ids, vision_patches, &[p_len - 1], false, need_logits, false,
        )?;
        let prefill_s = t_p0.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut last_tok = if need_logits {
            sample_logits_f32(prefill.full_logits.as_ref().unwrap()[0].as_slice(), &generated, params, &mut rng_state)
        } else {
            prefill.argmax_tokens[0]
        };
        generated.push(last_tok);
        let keep_going = on_token(last_tok);
        if !keep_going || eos_ids.contains(&last_tok) || generated.len() >= max_new_tokens {
            return Ok(GenStats { generated, prefill_s, decode_s: 0.0, verify_steps: 0, drafted: 0, accepted: 0 });
        }

        let t_d0 = Instant::now();
        let mut steps = 0usize;
        while generated.len() < max_new_tokens {
            let step = self.forward_step(seq_id, &[last_tok], &[0], false, need_logits, false)?;
            steps += 1;
            last_tok = if need_logits {
                sample_logits_f32(step.full_logits.as_ref().unwrap()[0].as_slice(), &generated, params, &mut rng_state)
            } else {
                step.argmax_tokens[0]
            };
            generated.push(last_tok);
            let cont = on_token(last_tok);
            if !cont || eos_ids.contains(&last_tok) {
                break;
            }
        }
        let decode_s = t_d0.elapsed().as_secs_f64();
        Ok(GenStats { generated, prefill_s, decode_s, verify_steps: steps, drafted: 0, accepted: 0 })
    }

    fn mtp_draft_one(&self, seq_id: u64, draft_tok: i32, use_cache_last_h: bool) -> Result<i32> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::MtpDraftOne { seq_id, draft_tok, use_cache_last_h, reply: rtx })?;
            rxs.push(rrx);
        }
        let mut best_v = f32::NEG_INFINITY;
        let mut best_tok = 0i32;
        for rx in rxs {
            let (v, tid) = rx.recv()??;
            if v > best_v {
                best_v = v;
                best_tok = tid;
            }
        }
        Ok(best_tok)
    }

    fn mtp_rollback(&self, seq_id: u64, new_mtp_offset: usize) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::MtpRollback { seq_id, new_mtp_offset, reply: rtx })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    fn commit_spec_accept(
        &self,
        seq_id: u64,
        base_offset: usize,
        n_commit: usize,
        sync_mtp_tokens: Vec<i32>,
        sync_h_rows: Vec<usize>,
    ) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::CommitSpecAccept {
                seq_id,
                base_offset,
                n_commit,
                sync_mtp_tokens: sync_mtp_tokens.clone(),
                sync_h_rows: sync_h_rows.clone(),
                reply: rtx,
            })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    pub fn reset_seq(&self, seq_id: u64) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::ResetSeq { seq_id, reply: rtx })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    pub fn free_seq(&self, seq_id: u64) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::FreeSeq { seq_id, reply: rtx })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    pub fn mtp_draft_batch_step(
        &self,
        seq_ids: &[u64],
        draft_toks: &[i32],
        use_cache_last_h: bool,
    ) -> Result<Vec<i32>> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::MtpDraftBatchStep {
                seq_ids: seq_ids.to_vec(),
                draft_toks: draft_toks.to_vec(),
                use_cache_last_h,
                reply: rtx,
            })?;
            rxs.push(rrx);
        }
        let b = seq_ids.len();
        let mut best_v = vec![f32::NEG_INFINITY; b];
        let mut best_tok = vec![0i32; b];
        for rx in rxs {
            let row = rx.recv()??;
            for i in 0..b {
                if row[i].0 > best_v[i] {
                    best_v[i] = row[i].0;
                    best_tok[i] = row[i].1;
                }
            }
        }
        Ok(best_tok)
    }

    pub fn commit_spec_accept_batch(&self, items: &[SpecCommitItem]) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::CommitSpecAcceptBatch { items: items.to_vec(), reply: rtx })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    pub fn clone_seq(&self, src_seq_id: u64, dst_seq_id: u64) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.txs.len());
        for tx in &self.txs {
            let (rtx, rrx) = mpsc::sync_channel(1);
            tx.send(WorkerCmd::CloneSeq { src_seq_id, dst_seq_id, reply: rtx })?;
            rxs.push(rrx);
        }
        for rx in rxs {
            rx.recv()??;
        }
        Ok(())
    }

    /// Greedy autoregressive generation (with optional lossless Depth-3 Sequential MTP!).
    pub fn generate_greedy(
        &self,
        seq_id: u64,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        eos_ids: &[i32],
        use_mtp: bool,
    ) -> Result<GenStats> {
        self.generate_greedy_stream(seq_id, prompt_ids, max_new_tokens, eos_ids, use_mtp, |_| true)
    }

    /// Streaming greedy / lossless Depth-3 MTP generation invoking `on_token(tok)` immediately as each token commits.
    pub fn generate_greedy_stream<F>(
        &self,
        seq_id: u64,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        eos_ids: &[i32],
        use_mtp: bool,
        on_token: F,
    ) -> Result<GenStats>
    where
        F: FnMut(i32) -> bool,
    {
        self.generate_greedy_stream_cached(seq_id, prompt_ids, 0, max_new_tokens, eos_ids, use_mtp, on_token)
    }

    /// Streaming greedy / lossless Depth-3 MTP generation supporting OASP/1.0 warmed KV/GDP caches (`cached_tokens > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream_cached<F>(
        &self,
        seq_id: u64,
        prompt_ids: &[i32],
        cached_tokens: usize,
        max_new_tokens: usize,
        eos_ids: &[i32],
        use_mtp: bool,
        mut on_token: F,
    ) -> Result<GenStats>
    where
        F: FnMut(i32) -> bool,
    {
        if cached_tokens == 0 {
            self.reset_seq(seq_id)?;
        } else if use_mtp && self.has_mtp {
            let _ = self.mtp_rollback(seq_id, 0);
        }
        let t_prefill0 = Instant::now();
        let p_len = prompt_ids.len();
        let prefill = self.forward_step(seq_id, prompt_ids, &[p_len - 1], false, false, false)?;
        let prefill_s = t_prefill0.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut last_tok = prefill.argmax_tokens[0];
        generated.push(last_tok);
        let cont0 = if !eos_ids.contains(&last_tok) { on_token(last_tok) } else { false };
        if !cont0 || eos_ids.contains(&last_tok) || generated.len() >= max_new_tokens {
            return Ok(GenStats {
                generated,
                prefill_s,
                decode_s: 0.0,
                verify_steps: 0,
                drafted: 0,
                accepted: 0,
            });
        }

        let t_dec0 = Instant::now();
        let mut main_offset = cached_tokens + p_len;
        let mut mtp_offset = 0usize;
        let _ = mtp_offset;
        let mut verify_steps = 0usize;
        let mut drafted = 0usize;
        let mut accepted = 0usize;

        let enable_mtp = use_mtp && self.has_mtp;
        let spec_k = 3usize;

        while generated.len() < max_new_tokens {
            if !enable_mtp {
                let step = self.forward_step(seq_id, &[last_tok], &[0], false, false, false)?;
                main_offset += 1;
                verify_steps += 1;
                last_tok = step.argmax_tokens[0];
                generated.push(last_tok);
                if eos_ids.contains(&last_tok) || !on_token(last_tok) {
                    break;
                }
            } else {
                // Depth-3 Sequential MTP draft!
                let base_mtp_off = mtp_offset;
                let mut drafts = Vec::with_capacity(spec_k);
                let mut cur_tok = last_tok;
                for d_idx in 0..spec_k {
                    let next_d = self.mtp_draft_one(seq_id, cur_tok, d_idx == 0)?;
                    drafts.push(next_d);
                    cur_tok = next_d;
                }
                // Rollback extra 2 speculative MTP KV entries (keep base_mtp_off + 1 for last_tok!)
                self.mtp_rollback(seq_id, base_mtp_off + 1)?;
                mtp_offset = base_mtp_off + 1;

                // Verify [last_tok, d0, d1, d2] in ONE target forward pass with exact GDP/DSA snapshots!
                let mut verify_seq = Vec::with_capacity(1 + spec_k);
                verify_seq.push(last_tok);
                verify_seq.extend_from_slice(&drafts);
                let rows: Vec<usize> = (0..verify_seq.len()).collect();
                let vres = self.forward_step(seq_id, &verify_seq, &rows, true, false, false)?;

                let mut n_commit = 1usize;
                let mut hit_stop = false;
                for j in 0..verify_seq.len() {
                    let t_tok = vres.argmax_tokens[j];
                    generated.push(t_tok);
                    last_tok = t_tok;
                    let is_eos = eos_ids.contains(&t_tok);
                    let keep = if !is_eos { on_token(t_tok) } else { false };
                    if is_eos || !keep || generated.len() >= max_new_tokens {
                        n_commit = j + 1;
                        hit_stop = true;
                        break;
                    }
                    if j < spec_k && t_tok == drafts[j] {
                        n_commit = j + 2;
                    } else {
                        n_commit = j + 1;
                        break;
                    }
                }
                n_commit = n_commit.min(verify_seq.len());

                // Sync MTP cache for accepted drafts 1..n_commit (since 0 was already processed in draft step 0!)
                let sync_toks: Vec<i32> = if n_commit > 1 { verify_seq[1..n_commit].to_vec() } else { Vec::new() };
                let sync_h_rows: Vec<usize> = if n_commit > 1 { (0..n_commit - 1).collect() } else { Vec::new() };
                self.commit_spec_accept(seq_id, main_offset, n_commit, sync_toks.clone(), sync_h_rows)?;
                main_offset += n_commit;
                mtp_offset += sync_toks.len();

                verify_steps += 1;
                drafted += spec_k;
                accepted += n_commit.saturating_sub(1);
                if hit_stop {
                    break;
                }
            }
        }

        let decode_s = t_dec0.elapsed().as_secs_f64();
        Ok(GenStats { generated, prefill_s, decode_s, verify_steps, drafted, accepted })
    }
}

impl Drop for Mistral5Engine {
    fn drop(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct GenStats {
    pub generated: Vec<i32>,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub verify_steps: usize,
    pub drafted: usize,
    pub accepted: usize,
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, repetition_penalty: 1.0, seed: None }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6 && (self.repetition_penalty - 1.0).abs() < 1e-6
    }
}

fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 { x = 0x9E37_79B9_7F4A_7C15; }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Exact FP32 temperature + top-k + top-p + repetition-penalty sampler.
pub fn sample_logits_f32(
    logits: &[f32],
    history: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    let mut buf = logits.to_vec();
    if (params.repetition_penalty - 1.0).abs() > 1e-6 {
        let p = params.repetition_penalty;
        for &tid in history {
            let idx = tid as usize;
            if idx < buf.len() {
                if buf[idx] > 0.0 { buf[idx] /= p; } else { buf[idx] *= p; }
            }
        }
    }
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in buf.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        return best_i as i32;
    }
    let inv_t = 1.0 / params.temperature;
    let mut indexed: Vec<(usize, f32)> = buf.iter().enumerate().map(|(i, &v)| (i, v * inv_t)).collect();
    let max_v = indexed.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    // Keep top candidates (default cap 2048 for fast O(V) selection on 262K vocab)
    let k_cap = if params.top_k > 0 { params.top_k.min(indexed.len()) } else { 2048.min(indexed.len()) };
    indexed.select_nth_unstable_by(k_cap - 1, |a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k_cap);
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut probs: Vec<(usize, f32)> = indexed.into_iter().map(|(i, v)| (i, (v - max_v).exp())).collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0 as i32;
    }
    for (_, p) in &mut probs { *p /= sum; }

    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
        let new_sum: f32 = probs.iter().map(|x| x.1).sum();
        for (_, p) in &mut probs { *p /= new_sum; }
    }

    let r = xorshift64(rng_state);
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if r <= acc {
            return idx as i32;
        }
    }
    probs[0].0 as i32
}

#[cfg(test)]
mod expert_dispatch_tests {
    use super::{dense_graph_range, group_experts, use_mxfp4_gemv};

    #[test]
    fn graphs_stay_in_the_dense_cube_range() {
        assert!(!dense_graph_range(31, None));
        assert!(!dense_graph_range(32, Some(4)));
        assert!(dense_graph_range(32, Some(32)));
        assert!(dense_graph_range(128, Some(128)));
        assert!(!dense_graph_range(129, Some(128)));
        assert!(dense_graph_range(1024, Some(2048)));
        assert!(!dense_graph_range(1025, None));
    }

    #[test]
    fn grouping_preserves_order_and_masks_nonlocal_slots() {
        let b = group_experts(&[8, 7, 8, 5, 6, 9, 6, 7, 8], 3, 6, 3);
        assert_eq!(b.experts, [0, 1, 2]);
        assert_eq!(b.ends, [2, 4, 7]);
        assert_eq!(b.tokens, [1, 2, 0, 2, 0, 0, 2]);
        assert_eq!(b.slots, [4, 2, 5, -1, 0, -1, 1, 3, 6]);
        let b = group_experts(&[4, 5, 9, 12], 2, 6, 3);
        assert!(b.experts.is_empty() && b.ends.is_empty() && b.tokens.is_empty());
        assert_eq!(b.slots, [-1; 4]);
    }

    #[test]
    fn grouping_matches_stable_sort_across_shards() {
        for rows in [1, 4, 7, 64, 512] {
            let ids = (0..rows * 10).map(|i| ((i * 47 + i / 3) % 512) as i32).collect::<Vec<_>>();
            for (first, local) in [(0, 512), (0, 64), (128, 64), (448, 64), (4, 1)] {
                let b = group_experts(&ids, 10, first, local);
                let mut sorted = ids.iter().enumerate()
                    .filter(|(_, &id)| (first..first + local).contains(&(id as usize)))
                    .collect::<Vec<_>>();
                sorted.sort_by_key(|(_, &id)| id);
                assert_eq!(b.tokens.len(), sorted.len());
                let mut start = 0;
                for (&expert, &end) in b.experts.iter().zip(&b.ends) {
                    for i in start..end as usize {
                        let (pair, &id) = sorted[i];
                        assert_eq!(id, expert + first as i32);
                        assert_eq!(b.slots[pair], i as i32);
                        assert_eq!(b.tokens[i], (pair / 10) as i32);
                    }
                    start = end as usize;
                }
                assert_eq!(start, sorted.len());
            }
        }
    }


    #[test]
    fn gemv_is_opt_in_and_limited_to_the_checked_shape() {
        assert!(!use_mxfp4_gemv(true, 1, 0, 10, 896, 1536));
        assert!(use_mxfp4_gemv(true, 4, 4, 10, 896, 1536));
        assert!(!use_mxfp4_gemv(true, 5, 4, 10, 896, 1536));
        assert!(!use_mxfp4_gemv(false, 1, 4, 10, 896, 1536));
        assert!(!use_mxfp4_gemv(true, 1, 4, 10, 1792, 1536));
        assert!(!use_mxfp4_gemv(true, 1, 4, 12, 896, 1536));
        assert!(!use_mxfp4_gemv(true, 1, 4, 10, 896, 2048));
    }
}
