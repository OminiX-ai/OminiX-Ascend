//! Direct Parallel Memory-Mapped Safetensors Loader for Mistral 5 Flash
//! (`NemoChonk-Flash-422B-A24B-Preview`) onto 1/4/8/16 Huawei Ascend 910B NPUs.
//!
//! Zero pre-sharding required: opens `consolidated.safetensors.index.json` once,
//! slices TP/EP weights directly per rank in parallel across all local NPUs,
//! packs contiguous MXFP4 expert banks (4 HBM allocations per MoE layer),
//! keeps `tok_embeddings [262144, 5632]` in shared host RAM (saving 2.95 GiB HBM/NPU),
//! and converts static linear weights to transposed `[K, N]` (or optional `FRACTAL_NZ`).

use anyhow::{bail, Result};
use half::bf16;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use rayon::prelude::*;
use std::time::Instant;

use crate::cann::{DType, DeviceCtx, Tensor};
use crate::cluster::ClusterConfig;
use crate::config::{FfnKind, Mistral5Config, MixerKind};
use crate::safetensors::{MmapShard, SafeTensorsStore};

/// Shared host-RAM token embedding table (`[vocab_size, dim]` BF16 = 2.95 GiB once per host, 0 B NPU HBM).
pub struct HostEmbedding {
    pub vocab_size: usize,
    pub dim: usize,
    pub data_u16: Vec<u16>,
}

impl HostEmbedding {
    pub fn lookup_bf16(&self, token_ids: &[i32]) -> Result<Vec<u16>> {
        let mut out = vec![0u16; token_ids.len() * self.dim];
        for (i, &tid) in token_ids.iter().enumerate() {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                bail!("Token id {tid} out of range (vocab_size={})", self.vocab_size);
            }
            let src = &self.data_u16[idx * self.dim..(idx + 1) * self.dim];
            out[i * self.dim..(i + 1) * self.dim].copy_from_slice(src);
        }
        Ok(out)
    }
}

pub struct WideResidualConn {
    pub read_logit: Tensor,      // [3] BF16
    pub write_logit: Tensor,     // [3] BF16
    pub retention_logit: Tensor, // [3] BF16
}

pub struct GdpWeights {
    /// Fused transposed `[5632, 772 * H_local]` BF16/NZ:
    /// `[wq(128*H), wk(384*H), wv(192*H), wo_gate(64*H), w_decay(H), w_beta(3*H)]`.
    pub wqkv_gate_db: Tensor,
    /// Fused `[704 * H_local, 4]` BF16: `[q_conv(128*H), k_conv(384*H), v_conv(192*H)]`.
    pub conv1d_weight: Tensor,
    pub a_log: Tensor,         // [H_local] F32
    pub dt_bias: Tensor,       // [H_local] F32
    pub o_norm_weight: Tensor, // [64 * H_local] BF16
    /// Col-sharded transposed `[64 * H_local, 5632]` BF16/NZ.
    pub wo: Tensor,
    pub local_heads: usize,
    pub decay_lower_bound: f32,
}

pub struct DsaIndexerWeights {
    pub q_input_norm_w: Tensor, // [5632] BF16
    pub q_input_norm_b: Tensor, // [5632] BF16
    pub wq_b: Tensor,           // [5632, 1024] BF16/NZ (transposed)
    pub k_norm_w: Tensor,       // [128] BF16
    pub k_norm_b: Tensor,       // [128] BF16
    pub n_heads: usize,         // 8
    pub head_dim: usize,        // 128
    pub topk: usize,            // 2048
    pub norm_eps: f32,          // 1e-6
}

pub struct DsaWeights {
    /// Fused transposed `[5632, H_q*256 + 512 (+ 136 if indexer)]` BF16/NZ:
    /// `[wq_local(H_q*256), wk(256), wv(256), idx_wk(128), idx_weights_proj(8)]`.
    pub qkv_idx_proj: Tensor,
    /// Col-sharded transposed `[H_q * 256, 5632]` BF16/NZ.
    pub wo: Tensor,
    pub indexer: Option<DsaIndexerWeights>,
    pub local_q_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
}

pub enum MixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

pub struct DenseFfnWeights {
    pub w1: Tensor, // [5632, 22528/tp] BF16/NZ
    pub w2: Tensor, // [22528/tp, 5632] BF16/NZ
}

pub struct LatentMoeWeights {
    pub shortcut_norm: Option<Tensor>,       // [5632] BF16
    pub shortcut_read_logit: Option<Tensor>, // [3] BF16
    /// Replicated FP32 `[5632, 512]` for exact router logits parity.
    pub gate_f32: Tensor,
    pub router_biases: Tensor, // [512] F32
    pub down_proj: Tensor,     // [5632, 1536] BF16/NZ
    pub latent_norm: Tensor,   // [1536] BF16
    pub up_proj: Tensor,       // [1536, 5632] BF16/NZ
    /// TP-sharded shared expert:
    pub shared_w1: Tensor,     // [5632, 7168/tp] BF16/NZ
    pub shared_w2: Tensor,     // [7168/tp, 5632] BF16/NZ
    /// Contiguous EP-sharded OCP MXFP4 expert banks (`local_experts = 512 / ep_world`):
    pub experts_w1_u8: Tensor,     // [local_experts, 7168, 768] U8
    pub experts_w1_scale: Tensor,  // [local_experts, 7168, 48] U8
    pub experts_w2_u8: Tensor,     // [local_experts, 1536, 3584] U8
    pub experts_w2_scale: Tensor,  // [local_experts, 1536, 224] U8
    pub tp_sharded: bool,
    pub local_hidden: usize,
    pub expert_start: usize,
    pub local_experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub bias_on_logits: bool,
}

pub enum FfnWeights {
    None,
    Dense(DenseFfnWeights),
    Moe(LatentMoeWeights),
}

pub struct DecoderBlockWeights {
    pub attn_norm: Tensor, // [5632] BF16
    pub attn_conn: WideResidualConn,
    pub mixer: MixerWeights,
    pub ffn_norm: Option<Tensor>,
    pub ffn_conn: Option<WideResidualConn>,
    pub ffn: FfnWeights,
}

pub struct MtpWeights {
    pub norm_e: Tensor,    // [5632] BF16
    pub norm_h: Tensor,    // [5632] BF16
    pub linear: Tensor,    // [11264, 5632] BF16/NZ (transposed from [5632, 11264])
    pub norm: Tensor,      // [5632] BF16
    pub attn_norm: Tensor, // [5632] BF16
    pub ffn_norm: Tensor,  // [5632] BF16
    pub dsa: DsaWeights,
    pub moe: LatentMoeWeights,
    pub depth: usize,
}

pub struct RankWeights {
    pub blocks: Vec<DecoderBlockWeights>,
    pub wide_readout_logit: Tensor, // [3] BF16
    pub final_norm: Tensor,         // [5632] BF16
    /// Vocab-sharded `[5632, vocab_local]` FP32 for exact `unemb_logits_in_fp32=true`!
    pub lm_head_f32: Tensor,
    pub vocab_start: usize,
    pub vocab_local: usize,
    pub mtp: Option<MtpWeights>,
}

// =============================================================================
// Low-level mmap slicing & transpose helpers
// =============================================================================

struct FastLookup<'a> {
    index: &'a SafeTensorsStore,
    shards: HashMap<String, Arc<MmapShard>>,
}

impl<'a> FastLookup<'a> {
    fn new(index: &'a SafeTensorsStore) -> Self {
        Self { index, shards: index.snapshot_shards() }
    }

    fn get(&self, name: &str) -> Result<(String, Vec<usize>, &[u8])> {
        let fname = self.index.shard_file_of(name)?;
        let shard = self.shards.get(fname)
            .ok_or_else(|| anyhow::anyhow!("Shard '{fname}' not in snapshot for '{name}'"))?;
        let (meta, bytes) = shard.get_bytes(name)?;
        Ok((meta.dtype.clone(), meta.shape.clone(), bytes))
    }
}

fn bytes_to_u16_slice(b: &[u8]) -> &[u16] {
    assert_eq!(b.len() % 2, 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

fn bytes_to_f32_slice(b: &[u8]) -> &[f32] {
    assert_eq!(b.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

/// Transpose `[rows, cols]` u16 -> `[cols, rows]` u16 (cache-blocked).
fn transpose_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    const B: usize = 32;
    for r0 in (0..rows).step_by(B) {
        let r1 = (r0 + B).min(rows);
        for c0 in (0..cols).step_by(B) {
            let c1 = (c0 + B).min(cols);
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    dst[c * rows + r] = src[row_off + c];
                }
            }
        }
    }
    dst
}

/// Transpose BF16 `[rows, cols]` -> F32 `[cols, rows]`!
fn transpose_bf16_to_f32(src: &[u16], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    const B: usize = 32;
    for r0 in (0..rows).step_by(B) {
        let r1 = (r0 + B).min(rows);
        for c0 in (0..cols).step_by(B) {
            let c1 = (c0 + B).min(cols);
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    dst[c * rows + r] = bf16::from_bits(src[row_off + c]).to_f32();
                }
            }
        }
    }
    dst
}

/// Slice rows `[r0..r1]` of a 2D BF16 tensor `[rows, cols]`.
fn slice_rows_bf16(src: &[u16], cols: usize, rank: usize, world: usize, rows: usize) -> (usize, &[u16]) {
    assert_eq!(rows % world, 0, "rows={rows} not divisible by world={world}");
    let chunk = rows / world;
    let start = rank * chunk * cols;
    (chunk, &src[start..start + chunk * cols])
}

/// Slice cols `[c0..c1]` of a 2D BF16 tensor `[rows, cols]`, returning contiguous `[rows, chunk]`.
fn slice_cols_bf16(src: &[u16], rows: usize, cols: usize, rank: usize, world: usize) -> (usize, Vec<u16>) {
    assert_eq!(cols % world, 0, "cols={cols} not divisible by world={world}");
    let chunk = cols / world;
    let c0 = rank * chunk;
    let mut out = vec![0u16; rows * chunk];
    for r in 0..rows {
        out[r * chunk..(r + 1) * chunk].copy_from_slice(&src[r * cols + c0..r * cols + c0 + chunk]);
    }
    (chunk, out)
}

fn upload_bf16_1d(ctx: &DeviceCtx, lk: &FastLookup, key: &str) -> Result<Tensor> {
    let (dt, sh, bytes) = lk.get(key)?;
    anyhow::ensure!(dt == "BF16" && sh.len() == 1, "{key}: expected 1D BF16, got {dt} {sh:?}");
    Tensor::from_slice(ctx.device_id, &[sh[0] as i64], DType::BF16, bytes_to_u16_slice(bytes))
}

fn upload_linear_kn_bf16(
    ctx: &mut DeviceCtx,
    data_nk: &[u16],
    n: usize,
    k: usize,
    use_nz: bool,
) -> Result<Tensor> {
    let transposed = transpose_u16(data_nk, n, k);
    let t = Tensor::from_slice(ctx.device_id, &[k as i64, n as i64], DType::BF16, &transposed)?;
    if use_nz && (k % 16 == 0) && (n % 16 == 0) {
        t.to_fractal_nz(ctx, DType::BF16)
    } else {
        Ok(t)
    }
}

fn load_wide_conn(ctx: &DeviceCtx, lk: &FastLookup, prefix: &str) -> Result<WideResidualConn> {
    Ok(WideResidualConn {
        read_logit: upload_bf16_1d(ctx, lk, &format!("{prefix}.reader.read_logit"))?,
        write_logit: upload_bf16_1d(ctx, lk, &format!("{prefix}.writer.write_logit"))?,
        retention_logit: upload_bf16_1d(ctx, lk, &format!("{prefix}.writer.discount.retention_logit"))?,
    })
}

fn load_gdp(
    ctx: &mut DeviceCtx,
    lk: &FastLookup,
    prefix: &str,
    cfg: &Mistral5Config,
    tp_rank: usize,
    tp_world: usize,
    use_nz: bool,
) -> Result<GdpWeights> {
    let dim = cfg.params.dim as usize;
    let h_local = (cfg.params.gdp.n_qk_heads as usize) / tp_world;

    // Row-slice and fuse [wq, wk, wv, wo_gate, w_decay, w_beta] -> [772 * h_local, dim]
    let mut fused = Vec::with_capacity(772 * h_local * dim);
    for suf in ["wq.weight", "wk.weight", "wv.weight", "wo_gate.weight", "w_decay.weight", "w_beta.weight"] {
        let (_, sh, bytes) = lk.get(&format!("{prefix}.{suf}"))?;
        let (_, sub) = slice_rows_bf16(bytes_to_u16_slice(bytes), sh[1], tp_rank, tp_world, sh[0]);
        fused.extend_from_slice(sub);
    }
    let fused_rows = fused.len() / dim;
    anyhow::ensure!(fused_rows == 772 * h_local, "{prefix}: fused_rows={fused_rows} != {}", 772 * h_local);
    let wqkv_gate_db = upload_linear_kn_bf16(ctx, &fused, fused_rows, dim, use_nz)?;

    // Row-slice and fuse [q_conv1d, k_conv1d, v_conv1d] -> [704 * h_local, 4] BF16
    let mut conv = Vec::with_capacity(704 * h_local * 4);
    for suf in ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"] {
        let (_, sh, bytes) = lk.get(&format!("{prefix}.{suf}"))?;
        let (_, sub) = slice_rows_bf16(bytes_to_u16_slice(bytes), sh[1], tp_rank, tp_world, sh[0]);
        conv.extend_from_slice(sub);
    }
    let conv1d_weight = Tensor::from_slice(ctx.device_id, &[(704 * h_local) as i64, 4], DType::BF16, &conv)?;

    // A_log & dt_bias: BF16 [40] -> slice [h_local] -> F32 [h_local]
    let (_, ash, ab) = lk.get(&format!("{prefix}.decay.A_log"))?;
    let (_, asub) = slice_rows_bf16(bytes_to_u16_slice(ab), 1, tp_rank, tp_world, ash[0]);
    let a_f32: Vec<f32> = asub.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    let a_log = Tensor::from_slice(ctx.device_id, &[h_local as i64], DType::F32, &a_f32)?;

    let (_, dsh, db) = lk.get(&format!("{prefix}.decay.dt_bias"))?;
    let (_, dsub) = slice_rows_bf16(bytes_to_u16_slice(db), 1, tp_rank, tp_world, dsh[0]);
    let d_f32: Vec<f32> = dsub.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    let dt_bias = Tensor::from_slice(ctx.device_id, &[h_local as i64], DType::F32, &d_f32)?;

    let (_, osh, ob) = lk.get(&format!("{prefix}.o_norm.weight"))?;
    let (och, osub) = slice_rows_bf16(bytes_to_u16_slice(ob), 1, tp_rank, tp_world, osh[0]);
    let o_norm_weight = Tensor::from_slice(ctx.device_id, &[och as i64], DType::BF16, osub)?;

    let (_, wosh, wob) = lk.get(&format!("{prefix}.wo.weight"))?;
    let (wo_k, wo_sub) = slice_cols_bf16(bytes_to_u16_slice(wob), wosh[0], wosh[1], tp_rank, tp_world);
    let wo = upload_linear_kn_bf16(ctx, &wo_sub, wosh[0], wo_k, use_nz)?;

    Ok(GdpWeights {
        wqkv_gate_db,
        conv1d_weight,
        a_log,
        dt_bias,
        o_norm_weight,
        wo,
        local_heads: h_local,
        decay_lower_bound: cfg.params.gdp.decay.lower_bound.unwrap_or(-20.0),
    })
}

fn load_dsa(
    ctx: &mut DeviceCtx,
    lk: &FastLookup,
    prefix: &str,
    cfg: &Mistral5Config,
    has_indexer: bool,
    tp_rank: usize,
    tp_world: usize,
    use_nz: bool,
) -> Result<DsaWeights> {
    let dim = cfg.params.dim as usize;
    let head_dim = cfg.params.head_dim as usize;
    let local_q_heads = (cfg.params.n_heads as usize) / tp_world;

    // Fuse [wq_local(local_q_heads*256), wk(256), wv(256), (idx_wk(128), idx_weights_proj(8))]
    let (_, wqsh, wqb) = lk.get(&format!("{prefix}.wq.weight"))?;
    let (wq_rows, wq_sub) = slice_rows_bf16(bytes_to_u16_slice(wqb), wqsh[1], tp_rank, tp_world, wqsh[0]);
    let (_, wksh, wkb) = lk.get(&format!("{prefix}.wk.weight"))?;
    let (_, wvsh, wvb) = lk.get(&format!("{prefix}.wv.weight"))?;

    let mut fused = Vec::with_capacity((wq_rows + wksh[0] + wvsh[0] + 136) * dim);
    fused.extend_from_slice(wq_sub);
    fused.extend_from_slice(bytes_to_u16_slice(wkb));
    fused.extend_from_slice(bytes_to_u16_slice(wvb));

    let indexer = if has_indexer {
        let (_, iksh, ikb) = lk.get(&format!("{prefix}.indexer.wk.weight"))?;
        let (_, iwp_sh, iwpb) = lk.get(&format!("{prefix}.indexer.weights_proj.weight"))?;
        fused.extend_from_slice(bytes_to_u16_slice(ikb));
        fused.extend_from_slice(bytes_to_u16_slice(iwpb));
        let _ = (iksh, iwp_sh);

        let (_, wqb_sh, wqb_b) = lk.get(&format!("{prefix}.indexer.wq_b.weight"))?;
        let wq_b = upload_linear_kn_bf16(ctx, bytes_to_u16_slice(wqb_b), wqb_sh[0], wqb_sh[1], use_nz)?;
        Some(DsaIndexerWeights {
            q_input_norm_w: upload_bf16_1d(ctx, lk, &format!("{prefix}.indexer.q_input_norm.weight"))?,
            q_input_norm_b: upload_bf16_1d(ctx, lk, &format!("{prefix}.indexer.q_input_norm.bias"))?,
            wq_b,
            k_norm_w: upload_bf16_1d(ctx, lk, &format!("{prefix}.indexer.k_norm.weight"))?,
            k_norm_b: upload_bf16_1d(ctx, lk, &format!("{prefix}.indexer.k_norm.bias"))?,
            n_heads: cfg.params.dsa.n_heads as usize,
            head_dim: cfg.params.dsa.head_dim as usize,
            topk: cfg.params.dsa.topk as usize,
            norm_eps: cfg.params.dsa.norm_eps,
        })
    } else {
        None
    };

    let fused_rows = fused.len() / dim;
    let qkv_idx_proj = upload_linear_kn_bf16(ctx, &fused, fused_rows, dim, use_nz)?;

    let (_, wosh, wob) = lk.get(&format!("{prefix}.wo.weight"))?;
    let (wo_k, wo_sub) = slice_cols_bf16(bytes_to_u16_slice(wob), wosh[0], wosh[1], tp_rank, tp_world);
    let wo = upload_linear_kn_bf16(ctx, &wo_sub, wosh[0], wo_k, use_nz)?;

    Ok(DsaWeights {
        qkv_idx_proj,
        wo,
        indexer,
        local_q_heads,
        head_dim,
        scale: (head_dim as f32).powf(-0.5),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_moe(
    ctx: &mut DeviceCtx,
    lk: &FastLookup,
    prefix: &str,
    has_shortcut: bool,
    cfg: &Mistral5Config,
    tp_rank: usize,
    tp_world: usize,
    ep_rank: usize,
    ep_world: usize,
    use_nz: bool,
    moe_tp_sharded: bool,
) -> Result<LatentMoeWeights> {
    let (shortcut_norm, shortcut_read_logit) = if has_shortcut {
        (
            Some(upload_bf16_1d(ctx, lk, &format!("{prefix}.shortcut_moe_pre_norm.weight"))?),
            Some(upload_bf16_1d(ctx, lk, &format!("{prefix}.shortcut_moe_reader.read_logit"))?),
        )
    } else {
        (None, None)
    };

    // Gate in exact FP32 [5632, 512]
    let (_, gsh, gb) = lk.get(&format!("{prefix}.gate.weight"))?;
    let gate_t_f32 = transpose_bf16_to_f32(bytes_to_u16_slice(gb), gsh[0], gsh[1]);
    let gate_f32 = Tensor::from_slice(ctx.device_id, &[gsh[1] as i64, gsh[0] as i64], DType::F32, &gate_t_f32)?;

    let (rb_dt, rb_sh, rb_b) = lk.get(&format!("{prefix}.router_biases"))?;
    anyhow::ensure!(rb_dt == "F32" && rb_sh.len() == 1, "{prefix}.router_biases: expected F32 1D");
    let router_biases = Tensor::from_slice(ctx.device_id, &[rb_sh[0] as i64], DType::F32, bytes_to_f32_slice(rb_b))?;

    let (_, dsh, db) = lk.get(&format!("{prefix}.routed_expert_down_proj.weight"))?;
    let down_proj = upload_linear_kn_bf16(ctx, bytes_to_u16_slice(db), dsh[0], dsh[1], use_nz)?;
    let latent_norm = upload_bf16_1d(ctx, lk, &format!("{prefix}.routed_expert_norm.weight"))?;
    let (_, ush, ub) = lk.get(&format!("{prefix}.routed_expert_up_proj.weight"))?;
    let up_proj = upload_linear_kn_bf16(ctx, bytes_to_u16_slice(ub), ush[0], ush[1], use_nz)?;

    // TP-sharded shared expert
    let (_, sw1_sh, sw1_b) = lk.get(&format!("{prefix}.shared_experts.w1.weight"))?;
    let (sw1_n, sw1_sub) = slice_rows_bf16(bytes_to_u16_slice(sw1_b), sw1_sh[1], tp_rank, tp_world, sw1_sh[0]);
    let shared_w1 = upload_linear_kn_bf16(ctx, sw1_sub, sw1_n, sw1_sh[1], use_nz)?;

    let (_, sw2_sh, sw2_b) = lk.get(&format!("{prefix}.shared_experts.w2.weight"))?;
    let (sw2_k, sw2_sub) = slice_cols_bf16(bytes_to_u16_slice(sw2_b), sw2_sh[0], sw2_sh[1], tp_rank, tp_world);
    let shared_w2 = upload_linear_kn_bf16(ctx, &sw2_sub, sw2_sh[0], sw2_k, use_nz)?;

    // MXFP4 experts packed contiguously (only 4 HBM allocs + 4 DMA transfers per MoE layer!):
    // - TP-sharded mode (`moe_tp_sharded`): all 512 experts sliced to `h_loc = 7168 / tp` (896 on TP8!)
    //   for 100% load balance (ZERO EP straggler!) and ZERO-SYNC NPU-side dispatch!
    // - EP-sharded mode (`!moe_tp_sharded`): `512 / ep` full `[7168, 1536]` experts per NPU (e.g. 2-node EP16).
    let num_experts = cfg.params.moe.num_experts as usize;
    let e_hidden = cfg.params.moe.expert_hidden_dim as usize; // 7168
    let e_latent = cfg.params.moe.expert_latent_dim as usize; // 1536
    let (local_experts, expert_start, local_hidden) = if moe_tp_sharded {
        anyhow::ensure!((e_hidden / tp_world) % 32 == 0, "TP expert hidden {} not div by 32", e_hidden / tp_world);
        (num_experts, 0usize, e_hidden / tp_world)
    } else {
        let le = num_experts / ep_world;
        (le, ep_rank * le, e_hidden)
    };

    let w1_b = local_hidden * (e_latent / 2);
    let w1_s = local_hidden * (e_latent / 32);
    let w2_b = e_latent * (local_hidden / 2);
    let w2_s = e_latent * (local_hidden / 32);

    let mut bank_w1 = vec![0u8; local_experts * w1_b];
    let mut bank_w1s = vec![0u8; local_experts * w1_s];
    let mut bank_w2 = vec![0u8; local_experts * w2_b];
    let mut bank_w2s = vec![0u8; local_experts * w2_s];

    let full_w2_row_b = e_hidden / 2;
    let full_w2_row_s = e_hidden / 32;
    let loc_w2_row_b = local_hidden / 2;
    let loc_w2_row_s = local_hidden / 32;
    let w2_col_b0 = if moe_tp_sharded { tp_rank * loc_w2_row_b } else { 0 };
    let w2_col_s0 = if moe_tp_sharded { tp_rank * loc_w2_row_s } else { 0 };

    // Parallelize mmap slicing across all Kunpeng CPU cores via rayon!
    bank_w1.par_chunks_mut(w1_b)
        .zip(bank_w1s.par_chunks_mut(w1_s))
        .zip(bank_w2.par_chunks_mut(w2_b))
        .zip(bank_w2s.par_chunks_mut(w2_s))
        .enumerate()
        .try_for_each(|(le, (((dst_w1, dst_w1s), dst_w2), dst_w2s))| -> Result<()> {
            let e = expert_start + le;
            let (_, _, b1) = lk.get(&format!("{prefix}.experts.{e}.w1.weight"))?;
            let (_, _, s1) = lk.get(&format!("{prefix}.experts.{e}.w1.weight_scale"))?;
            let (_, _, b2) = lk.get(&format!("{prefix}.experts.{e}.w2.weight"))?;
            let (_, _, s2) = lk.get(&format!("{prefix}.experts.{e}.w2.weight_scale"))?;
            if moe_tp_sharded {
                let r_off_b = tp_rank * w1_b;
                let r_off_s = tp_rank * w1_s;
                dst_w1.copy_from_slice(&b1[r_off_b..r_off_b + w1_b]);
                dst_w1s.copy_from_slice(&s1[r_off_s..r_off_s + w1_s]);
                for r in 0..e_latent {
                    let sb = r * full_w2_row_b + w2_col_b0;
                    dst_w2[r * loc_w2_row_b..(r + 1) * loc_w2_row_b].copy_from_slice(&b2[sb..sb + loc_w2_row_b]);
                    let ss = r * full_w2_row_s + w2_col_s0;
                    dst_w2s[r * loc_w2_row_s..(r + 1) * loc_w2_row_s].copy_from_slice(&s2[ss..ss + loc_w2_row_s]);
                }
            } else {
                dst_w1.copy_from_slice(b1);
                dst_w1s.copy_from_slice(s1);
                dst_w2.copy_from_slice(b2);
                dst_w2s.copy_from_slice(s2);
            }
            Ok(())
        })?;

    let experts_w1_u8 = Tensor::from_slice(ctx.device_id, &[local_experts as i64, local_hidden as i64, (e_latent / 2) as i64], DType::U8, &bank_w1)?;
    let experts_w1_scale = Tensor::from_slice(ctx.device_id, &[local_experts as i64, local_hidden as i64, (e_latent / 32) as i64], DType::U8, &bank_w1s)?;
    let experts_w2_u8 = Tensor::from_slice(ctx.device_id, &[local_experts as i64, e_latent as i64, (local_hidden / 2) as i64], DType::U8, &bank_w2)?;
    let experts_w2_scale = Tensor::from_slice(ctx.device_id, &[local_experts as i64, e_latent as i64, (local_hidden / 32) as i64], DType::U8, &bank_w2s)?;

    Ok(LatentMoeWeights {
        shortcut_norm,
        shortcut_read_logit,
        gate_f32,
        router_biases,
        down_proj,
        latent_norm,
        up_proj,
        shared_w1,
        shared_w2,
        experts_w1_u8,
        experts_w1_scale,
        experts_w2_u8,
        experts_w2_scale,
        tp_sharded: moe_tp_sharded,
        local_hidden,
        expert_start,
        local_experts,
        top_k: cfg.params.moe.num_experts_per_tok as usize,
        routed_scale: cfg.params.moe.routed_scale,
        bias_on_logits: cfg.params.moe.router_bias_space == "logit",
    })
}

/// Load shared `tok_embeddings.weight` once into host RAM (`2.95 GiB`, 0 B NPU HBM).
pub fn load_host_embedding(index: &SafeTensorsStore) -> Result<Arc<HostEmbedding>> {
    let t0 = Instant::now();
    let (vocab_size, dim, data_u16) = index.with_tensor("tok_embeddings.weight", |meta, bytes| {
        anyhow::ensure!(meta.dtype == "BF16" && meta.shape.len() == 2);
        Ok((meta.shape[0], meta.shape[1], bytes_to_u16_slice(bytes).to_vec()))
    })?;
    tracing::info!(
        "Loaded tok_embeddings [{vocab_size}, {dim}] BF16 into host RAM ({:.2} GiB) in {:.2}s",
        (data_u16.len() * 2) as f64 / 1073741824.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(Arc::new(HostEmbedding { vocab_size, dim, data_u16 }))
}

/// Load one NPU rank's exact TP/EP weight shard directly from raw `NemoChonk-Flash-422B-A24B-Preview`.
pub fn load_rank_weights(
    ctx: &mut DeviceCtx,
    index: &SafeTensorsStore,
    cfg: &Mistral5Config,
    cluster: &ClusterConfig,
    tp_rank: usize,
    ep_rank: usize,
) -> Result<RankWeights> {
    let t0 = Instant::now();
    ctx.set_current()?;
    let lk = FastLookup::new(index);
    let tp_world = cluster.plan.tp;
    let ep_world = cluster.plan.ep;
    let use_nz = cluster.use_fractal_nz;

    let num_blocks = cluster.max_blocks.unwrap_or(cfg.num_blocks()).min(cfg.num_blocks());
    let mut blocks = Vec::with_capacity(num_blocks);

    for (bi, spec) in cfg.blocks.iter().take(num_blocks).enumerate() {
        let m_pfx = format!("layers.{}", spec.mixer_layer_idx);
        let attn_norm = upload_bf16_1d(ctx, &lk, &format!("{m_pfx}.attention_norm.weight"))?;
        let attn_conn = load_wide_conn(ctx, &lk, &format!("{m_pfx}.attention_connection"))?;
        let mixer = match spec.mixer {
            MixerKind::Gdp => MixerWeights::Gdp(load_gdp(
                ctx, &lk, &format!("{m_pfx}.attention"), cfg, tp_rank, tp_world, use_nz,
            )?),
            MixerKind::Dsa => MixerWeights::Dsa(load_dsa(
                ctx, &lk, &format!("{m_pfx}.attention"), cfg, spec.has_indexer, tp_rank, tp_world, use_nz,
            )?),
        };

        let (ffn_norm, ffn_conn, ffn) = match spec.ffn {
            FfnKind::None => (None, None, FfnWeights::None),
            FfnKind::Dense => {
                let f_pfx = format!("layers.{}", spec.ffn_layer_idx.unwrap());
                let fn_w = upload_bf16_1d(ctx, &lk, &format!("{f_pfx}.ffn_norm.weight"))?;
                let fc = load_wide_conn(ctx, &lk, &format!("{f_pfx}.ffn_connection"))?;
                let (_, w1sh, w1b) = lk.get(&format!("{f_pfx}.ffn.ffn.w1.weight"))?;
                let (w1_n, w1_sub) = slice_rows_bf16(bytes_to_u16_slice(w1b), w1sh[1], tp_rank, tp_world, w1sh[0]);
                let w1 = upload_linear_kn_bf16(ctx, w1_sub, w1_n, w1sh[1], use_nz)?;
                let (_, w2sh, w2b) = lk.get(&format!("{f_pfx}.ffn.ffn.w2.weight"))?;
                let (w2_k, w2_sub) = slice_cols_bf16(bytes_to_u16_slice(w2b), w2sh[0], w2sh[1], tp_rank, tp_world);
                let w2 = upload_linear_kn_bf16(ctx, &w2_sub, w2sh[0], w2_k, use_nz)?;
                (Some(fn_w), Some(fc), FfnWeights::Dense(DenseFfnWeights { w1, w2 }))
            }
            FfnKind::Moe => {
                let f_pfx = format!("layers.{}", spec.ffn_layer_idx.unwrap());
                let fn_w = upload_bf16_1d(ctx, &lk, &format!("{f_pfx}.ffn_norm.weight"))?;
                let fc = load_wide_conn(ctx, &lk, &format!("{f_pfx}.ffn_connection"))?;
                let moe = load_moe(
                    ctx, &lk, &f_pfx, cfg.params.moe.shortcut_moe_pos1,
                    cfg, tp_rank, tp_world, ep_rank, ep_world, use_nz, cluster.moe_tp_sharded,
                )?;
                (Some(fn_w), Some(fc), FfnWeights::Moe(moe))
            }
        };

        blocks.push(DecoderBlockWeights { attn_norm, attn_conn, mixer, ffn_norm, ffn_conn, ffn });
        if tp_rank == 0 && (bi + 1 == num_blocks || (bi + 1) % 10 == 0) {
            let (free, total) = ctx.mem_info().unwrap_or((0, 0));
            tracing::info!(
                "[rank0] Loaded {}/{num_blocks} blocks in {:.1}s | HBM used {:.2}/{:.2} GiB",
                bi + 1, t0.elapsed().as_secs_f64(),
                (total.saturating_sub(free)) as f64 / 1073741824.0,
                total as f64 / 1073741824.0,
            );
        }
    }

    let wide_readout_logit = upload_bf16_1d(ctx, &lk, "wide_residual_readout.read_logit")?;
    let final_norm = upload_bf16_1d(ctx, &lk, "norm.weight")?;

    // Vocab-sharded lm_head in exact FP32 [5632, vocab_local]
    let (_, osh, ob) = lk.get("output.weight")?;
    let (vocab_local, o_sub) = slice_rows_bf16(bytes_to_u16_slice(ob), osh[1], tp_rank, tp_world, osh[0]);
    let vocab_start = tp_rank * vocab_local;
    let lm_t_f32 = transpose_bf16_to_f32(o_sub, vocab_local, osh[1]);
    let lm_head_f32 = Tensor::from_slice(ctx.device_id, &[osh[1] as i64, vocab_local as i64], DType::F32, &lm_t_f32)?;

    // Optional Depth-3 MTP layer
    let mtp = if cluster.load_mtp && cfg.params.mtp.is_some() && index.contains("mtp_linear.weight") {
        let mtp_cfg = cfg.params.mtp.as_ref().unwrap();
        let (_, lsh, lb) = lk.get("mtp_linear.weight")?;
        let linear = upload_linear_kn_bf16(ctx, bytes_to_u16_slice(lb), lsh[0], lsh[1], use_nz)?;
        let dsa = load_dsa(ctx, &lk, "mtp_layers.0.attention", cfg, true, tp_rank, tp_world, use_nz)?;
        let moe = load_moe(ctx, &lk, "mtp_layers.0", false, cfg, tp_rank, tp_world, ep_rank, ep_world, use_nz, cluster.moe_tp_sharded)?;
        Some(MtpWeights {
            norm_e: upload_bf16_1d(ctx, &lk, "mtp_norm_e.weight")?,
            norm_h: upload_bf16_1d(ctx, &lk, "mtp_norm_h.weight")?,
            linear,
            norm: upload_bf16_1d(ctx, &lk, "mtp_norm.weight")?,
            attn_norm: upload_bf16_1d(ctx, &lk, "mtp_layers.0.attention_norm.weight")?,
            ffn_norm: upload_bf16_1d(ctx, &lk, "mtp_layers.0.ffn_norm.weight")?,
            dsa,
            moe,
            depth: mtp_cfg.depth as usize,
        })
    } else {
        None
    };

    ctx.sync()?;
    let (free, total) = ctx.mem_info().unwrap_or((0, 0));
    tracing::info!(
        "[dev={} tp={}/{} ep={}/{}] Finished loading {} blocks (mtp={}) in {:.2}s | HBM used {:.2}/{:.2} GiB (free {:.2} GiB)",
        ctx.device_id, tp_rank, tp_world, ep_rank, ep_world,
        blocks.len(), mtp.is_some(), t0.elapsed().as_secs_f64(),
        (total.saturating_sub(free)) as f64 / 1073741824.0,
        total as f64 / 1073741824.0,
        free as f64 / 1073741824.0,
    );

    Ok(RankWeights { blocks, wide_readout_logit, final_norm, lm_head_f32, vocab_start, vocab_local, mtp })
}

pub fn load_config_and_index(model_dir: impl AsRef<Path>) -> Result<(Mistral5Config, SafeTensorsStore)> {
    let dir = model_dir.as_ref();
    let cfg = Mistral5Config::from_file(&dir.join("params.json"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let index = SafeTensorsStore::open(dir)?;
    Ok((cfg, index))
}
