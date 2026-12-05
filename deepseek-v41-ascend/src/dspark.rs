use crate::cann::{ops, AclGraph, DType, DeviceCtx, HcclHandle, Tensor};
use crate::config::{ModelConfig, ParallelMode};
use crate::kv_cache::{KvCachePool, KV_BLOCK_SIZE};
use crate::model::{apply_partial_rope_inplace, scatter_flat_kv, SharedSync, MAX_GRAPH_BT_COLS};
use crate::rope::RopeTables;
use crate::weights::{DsparkLayerWeights, DsparkWeights, RankWeights};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::time::Instant;

/// Aligned sparse index width for DSpark non-causal SWA (`round_up(128 + 5, 128) = 256`).
pub const DSPARK_ORI_TOPK: usize = 256;
pub const DSPARK_NOISE_TOKEN_ID: i32 = 128799;

/// Input for ONE DP replica to commit accepted target context KV (+ optional C2 carry)
/// and propose `k_draft` speculative tokens per active request via DSpark 3-layer parallel MTP.
#[derive(Clone, Debug)]
pub struct DsparkProposeBatch {
    /// If true, project and scatter context KV from the just-completed target step (`dspark_ctx_hidden`).
    /// False after eager prefill (which already commits context KV inline) or for dummy batches.
    pub commit_ctx: bool,
    /// Target step positions (`[t_ctx]`) matching `last_dspark_ctx_hidden`.
    pub ctx_positions: Vec<i32>,
    /// Target step physical SWA slots (`[t_ctx]`): real slot for accepted tokens, `0` (null block) for rejected/pad!
    pub ctx_swa_slots: Vec<i32>,
    /// Optional C2 carry commits for accepted even tokens (from `last_c2_step_kv/gate`):
    /// pairs of `(src_row_in_target_step, dst_seq_slot)`.
    pub c2_carry_commits: Vec<(i32, i32)>,

    /// Number of parallel draft tokens per request (`1..=5`).
    pub k_draft: usize,
    /// Last accepted (anchor/bonus) token ID per active request (`[B]`).
    pub anchor_tokens: Vec<i32>,
    /// Position of the anchor token (`last_valid_pos + 1`) per active request (`[B]`).
    pub anchor_positions: Vec<i32>,
    /// SWA block tables per active request (`[B]`, allocated up to `anchor_pos + k_draft`).
    pub swa_block_tables: Vec<Vec<i32>>,
    pub is_dummy: bool,
}

impl DsparkProposeBatch {
    pub fn dummy(k_draft: usize) -> Self {
        Self {
            commit_ctx: false,
            ctx_positions: Vec::new(),
            ctx_swa_slots: Vec::new(),
            c2_carry_commits: Vec::new(),
            k_draft: k_draft.max(1),
            anchor_tokens: vec![1],
            anchor_positions: vec![0],
            swa_block_tables: vec![vec![0]],
            is_dummy: true,
        }
    }
}

/// Project combined target aux hidden states (`main_x = main_norm(main_proj(cat(aux37,38,39)))`)
/// into all 3 DSpark draft SWA KV caches (`kv.dspark_kv[0..3]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_dspark_context_kv(
    ctx: &mut DeviceCtx,
    dspark: &DsparkWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    main_x: &Tensor,        // [T, 5120] BF16
    positions_dev: &Tensor, // [T] I32
    swa_slots_dev: &Tensor, // [T, 1] I32 (slot 0 = null block for rejected/pad)
    eps: f64,
) -> Result<()> {
    let t = main_x.shape[0];
    if t == 0 || kv.dspark_kv.len() < dspark.layers.len() {
        return Ok(());
    }
    let hd = 512i64;
    let n_stages = dspark.layers.len();

    let mut all_kv = ctx.arena_alloc(&[t, (n_stages as i64) * hd], DType::BF16)?;
    ops::matmul(ctx, main_x, &dspark.context_wkv_nz, &mut all_kv)?;

    let mut cos_2d = ctx.arena_alloc(&[t, 64], DType::F32)?;
    let mut sin_2d = ctx.arena_alloc(&[t, 64], DType::F32)?;
    ops::index_select(ctx, &rope.swa_cos, 0, positions_dev, &mut cos_2d)?;
    ops::index_select(ctx, &rope.swa_sin, 0, positions_dev, &mut sin_2d)?;
    let cos_4d = cos_2d.borrowed_view(&[t, 1, 1, 64]);
    let sin_4d = sin_2d.borrowed_view(&[t, 1, 1, 64]);

    let kv_stage = ctx.arena_alloc(&[t, hd], DType::BF16)?;
    let mut kv_normed = ctx.arena_alloc(&[t, hd], DType::BF16)?;
    let mut rstd = ctx.arena_alloc(&[t, 1], DType::F32)?;

    for (stage, layer) in dspark.layers.iter().enumerate() {
        let slice_acl = all_kv.slice_last_dim_acl((stage as i64) * hd, hd)?;
        ops::inplace_copy_acl(ctx, &kv_stage.to_acl()?, &slice_acl)?;
        ops::rms_norm(ctx, &kv_stage, &layer.kv_norm, eps, &mut kv_normed, &mut rstd)?;
        let mut kv_3d = kv_normed.borrowed_view(&[t, 1, hd]);
        apply_partial_rope_inplace(ctx, &mut kv_3d, &cos_4d, &sin_4d, hd - 64)?;
        scatter_flat_kv(ctx, &mut kv.dspark_kv[stage], swa_slots_dev, &kv_normed)?;
    }
    Ok(())
}

/// Commit accepted even-position C2 carries from the just-completed multi-token verify step.
pub(crate) fn commit_accepted_c2_carries(
    ctx: &mut DeviceCtx,
    step_kv: &[Tensor],
    step_gate: &[Tensor],
    commits: &[(i32, i32)],
    kv: &mut KvCachePool,
) -> Result<()> {
    if commits.is_empty() || step_kv.len() < 3 || step_gate.len() < 3 {
        return Ok(());
    }
    let m = commits.len() as i64;
    let src_h: Vec<i32> = commits.iter().map(|&(s, _)| s).collect();
    let dst_h: Vec<i32> = commits.iter().map(|&(_, d)| d).collect();
    let src_dev = ctx.arena_from_slice(&[m], DType::I32, &src_h)?;
    let dst_dev = ctx.arena_from_slice(&[m, 1], DType::I32, &dst_h)?;
    let mut sel_kv = ctx.arena_alloc(&[m, 512], DType::F32)?;
    let mut sel_g = ctx.arena_alloc(&[m, 512], DType::F32)?;
    for c2_slot in 0..3 {
        ops::index_select(ctx, &step_kv[c2_slot], 0, &src_dev, &mut sel_kv)?;
        ops::index_select(ctx, &step_gate[c2_slot], 0, &src_dev, &mut sel_g)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_kv[c2_slot], &dst_dev, &sel_kv)?;
        ops::scatter_nd_update(ctx, &mut kv.c2_carry_gate[c2_slot], &dst_dev, &sel_g)?;
    }
    Ok(())
}

/// Zero-Sync BF16 EP8 MoE for DSpark draft layers (`128` experts = `16`/card, `top_k = 3`,
/// overlapped BF16 `shared_experts` on `aux_stream`, single-collective packed BF16 `EP8 AllGather`).
#[allow(clippy::too_many_arguments)]
fn run_dspark_moe_ep8_zerosync(
    rank: usize,
    ctx: &mut DeviceCtx,
    x_norm_sp: &Tensor,      // [t_local, 5120] BF16
    zeros_ep_3_f32: &Tensor, // [t_ep, 3] F32 all zeros
    layer: &DsparkLayerWeights,
    ep_comm: &HcclHandle,
    routed_scaling_factor: f32,
    swiglu_limit: f64,
    ffn_out_sp: &mut Tensor, // [t_local, 5120] BF16
) -> Result<()> {
    let t_local = x_norm_sp.shape[0];
    let t_ep = t_local * 8;
    let h = 5120i64;
    let top_k = 3i64;
    let n_experts = 128i64;
    let n_local_experts = 16i64;
    let num_pairs = t_ep * top_k;

    // 1. Fork `aux_stream` for BF16 `shared_experts` concurrently with router + EP8 AllGather!
    let mut sh_gu = ctx.arena_alloc(&[t_local, 4608], DType::BF16)?;
    let mut sh_act = ctx.arena_alloc(&[t_local, 2304], DType::BF16)?;
    let mut shared_out_sp = ctx.arena_alloc(&[t_local, h], DType::BF16)?;

    ctx.fork_aux()?;
    ctx.with_aux_stream(|ac| {
        ops::matmul(ac, x_norm_sp, &layer.shared_w13_nz, &mut sh_gu)?;
        ops::clipped_swiglu(ac, &sh_gu, swiglu_limit, &mut sh_act)?;
        ops::matmul(ac, &sh_act, &layer.shared_w2_nz, &mut shared_out_sp)
    })?;

    // 2. Router on `[t_local, 5120]` (softplus + sqrt + bias -> topk=3 -> normalize * 1.5)
    let mut logits_bf16 = ctx.arena_alloc(&[t_local, n_experts], DType::BF16)?;
    let mut logits_f32 = ctx.arena_alloc(&[t_local, n_experts], DType::F32)?;
    let mut sp = ctx.arena_alloc(&[t_local, n_experts], DType::F32)?;
    let mut scores = ctx.arena_alloc(&[t_local, n_experts], DType::F32)?;
    let mut choice = ctx.arena_alloc(&[t_local, n_experts], DType::F32)?;

    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;
    ops::cast(ctx, &logits_bf16, &mut logits_f32)?;
    ops::softplus(ctx, &logits_f32, &mut sp)?;
    ops::sqrt(ctx, &sp, &mut scores)?;
    ops::add(ctx, &scores, &layer.gate_bias, 1.0, &mut choice)?;

    let mut topk_dummy_v = ctx.arena_alloc(&[t_local, top_k], DType::F32)?;
    let mut topk_ids_i64 = ctx.arena_alloc(&[t_local, top_k], DType::I64)?;
    ops::topk(
        ctx,
        &choice,
        top_k,
        -1,
        true,
        true,
        &mut topk_dummy_v,
        &mut topk_ids_i64,
    )?;

    let mut raw_w = ctx.arena_alloc(&[t_local, top_k], DType::F32)?;
    let mut sum_w = ctx.arena_alloc(&[t_local, 1], DType::F32)?;
    let mut norm_w = ctx.arena_alloc(&[t_local, top_k], DType::F32)?;
    ops::gather(ctx, &scores, -1, &topk_ids_i64, &mut raw_w)?;
    ops::reduce_sum(ctx, &raw_w, &[-1], true, &mut sum_w)?;
    ops::div(ctx, &raw_w, &sum_w, &mut norm_w)?;
    ops::inplace_muls(ctx, &mut norm_w, routed_scaling_factor)?;

    let mut topk_ids_i32 = ctx.arena_alloc(&[t_local, top_k], DType::I32)?;
    ops::cast(ctx, &topk_ids_i64, &mut topk_ids_i32)?;

    // 3. Pack `[x_norm_sp (5120 BF16), topk_ids_i32 (6 BF16), norm_w (6 BF16)]` -> ONE EP8 AllGather(BF16)!
    const PACK_COLS_BF16: i64 = 5120 + 6 + 6; // 5132 BF16 = 10264 bytes/row
    let ids_as_bf16 = topk_ids_i32.borrowed_view_dtype(&[t_local, 6], DType::BF16);
    let w_as_bf16 = norm_w.borrowed_view_dtype(&[t_local, 6], DType::BF16);
    let mut packed_sp = ctx.arena_alloc(&[t_local, PACK_COLS_BF16], DType::BF16)?;
    ops::cat(
        ctx,
        vec![x_norm_sp.to_acl()?, ids_as_bf16.to_acl()?, w_as_bf16.to_acl()?],
        1,
        &mut packed_sp,
    )?;

    let packed_ep = ctx.arena_alloc(&[t_ep, PACK_COLS_BF16], DType::BF16)?;
    ep_comm.all_gather(
        packed_sp.buf.ptr,
        packed_ep.buf.ptr,
        (t_local * PACK_COLS_BF16) as u64,
        DType::BF16,
        ctx.stream,
    )?;

    let x_ep = ctx.arena_alloc(&[t_ep, h], DType::BF16)?;
    let ids_ep_bf16 = ctx.arena_alloc(&[t_ep, 6], DType::BF16)?;
    let w_ep_bf16 = ctx.arena_alloc(&[t_ep, 6], DType::BF16)?;
    ops::inplace_copy_acl(ctx, &x_ep.to_acl()?, &packed_ep.slice_last_dim_acl(0, h)?)?;
    ops::inplace_copy_acl(ctx, &ids_ep_bf16.to_acl()?, &packed_ep.slice_last_dim_acl(h, 6)?)?;
    ops::inplace_copy_acl(ctx, &w_ep_bf16.to_acl()?, &packed_ep.slice_last_dim_acl(h + 6, 6)?)?;

    let topk_ids_ep = ids_ep_bf16.borrowed_view_dtype(&[t_ep, top_k], DType::I32);
    let norm_w_ep = w_ep_bf16.borrowed_view_dtype(&[t_ep, top_k], DType::F32);

    // 4. Mask routing weights to this rank's 16 local experts `[rank*16, (rank+1)*16)`
    let first_exp = (rank as i64) * n_local_experts;
    let last_exp = first_exp + n_local_experts;
    let mut ge_lo = ctx.arena_alloc(&[t_ep, top_k], DType::Bool)?;
    let mut lt_hi = ctx.arena_alloc(&[t_ep, top_k], DType::Bool)?;
    let mut local_mask = ctx.arena_alloc(&[t_ep, top_k], DType::Bool)?;
    let mut masked_w_f32 = ctx.arena_alloc(&[t_ep, top_k], DType::F32)?;
    let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, top_k], DType::BF16)?;

    ops::ge_scalar_i32(ctx, &topk_ids_ep, first_exp as i32, &mut ge_lo)?;
    ops::lt_scalar_i32(ctx, &topk_ids_ep, last_exp as i32, &mut lt_hi)?;
    ops::bitwise_and(ctx, &ge_lo, &lt_hi, &mut local_mask)?;
    ops::s_where(ctx, &local_mask, &norm_w_ep, zeros_ep_3_f32, &mut masked_w_f32)?;
    ops::cast(ctx, &masked_w_f32, &mut masked_w_bf16)?;

    // 5. On-device BF16 routing (`quant_mode = -1`, `expert_tokens` = I64 counts `[16]`)
    let mut expanded_x = ctx.arena_alloc(&[num_pairs, h], DType::BF16)?;
    let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
    let mut expert_tokens = ctx.arena_alloc(&[n_local_experts], DType::I64)?;
    let mut expanded_scale_dummy = ctx.arena_alloc(&[num_pairs], DType::F32)?;
    ops::moe_init_routing_v3(
        ctx,
        &x_ep,
        &topk_ids_ep,
        None,
        num_pairs,
        n_experts,
        1,
        -1,
        [first_exp, last_exp],
        &mut expanded_x,
        &mut expanded_row_idx,
        &mut expert_tokens,
        Some(&mut expanded_scale_dummy),
    )?;

    // 6. Local 16-expert BF16 NZ GMM1 -> ClippedSwiglu(10.0) -> BF16 NZ GMM2
    let mut gmm1_bf16 = ctx.arena_alloc(&[num_pairs, 4608], DType::BF16)?;
    ops::grouped_matmul_bf16_nz(
        ctx,
        &expanded_x,
        &layer.experts_w13_nz,
        &expert_tokens,
        1,
        &mut gmm1_bf16,
    )?;

    let mut mid_bf16 = ctx.arena_alloc(&[num_pairs, 2304], DType::BF16)?;
    ops::clipped_swiglu(ctx, &gmm1_bf16, swiglu_limit, &mut mid_bf16)?;

    let mut gmm2_out = ctx.arena_alloc(&[num_pairs, h], DType::BF16)?;
    ops::grouped_matmul_bf16_nz(
        ctx,
        &mid_bf16,
        &layer.experts_w2_nz,
        &expert_tokens,
        1,
        &mut gmm2_out,
    )?;

    // 7. Local unpermute -> EP8 ReduceScatter(BF16) -> join `aux_stream` -> += shared_out_sp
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

// ---------------------------------------------------------------------------
// Native AclGraph DSpark Draft Manager (Per-Worker, Zero-Alloc Replay!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DsparkGraphKey {
    pub b_cap: usize,
    pub k_draft: usize,
}

pub(crate) struct DsparkGraphBufs {
    pub b_cap: usize,
    pub k_draft: usize,
    pub t_tot: usize,
    pub t_local_ep: usize,
    pub _tp_size: usize,

    // Per-step dynamic inputs (fixed device addresses for AclGraph replay)
    pub input_ids_sp: Tensor,      // [t_local_ep] I32
    pub positions: Tensor,         // [t_tot] I32
    pub swa_slots: Tensor,         // [t_tot, 1] I32
    pub swa_bt: Tensor,            // [b_cap, MAX_GRAPH_BT_COLS] I32
    pub cu_seqlens_q: Tensor,      // [b_cap + 1] I32
    pub seq_lens: Tensor,          // [b_cap] I32 (actual seq_len = anchor_pos + k_draft)
    pub ori_sparse_idx: Tensor,    // [t_tot, 1, 256] I32 (logical positions)
    pub ori_topk_len: Tensor,      // [t_tot, 1] I32 (visible len <= 128 + k_draft)
    pub smla_meta: Tensor,         // [1024] I32
    pub anchor_tokens: Tensor,     // [b_cap] I32

    // Static constants
    pub pre_mix_init_sp: Tensor,   // [t_local_ep, 4] F32
    pub zeros_ep_3_f32: Tensor,    // [t_ep, 3] F32
    pub vocab_offset_i32: Tensor,  // [b_cap] I32 (= vocab_shard_start)
    pub step_row_idx: Vec<Tensor>, // k_draft tensors of [b_cap] I32 (= r * k_draft + j)

    // Fixed-address output written inside AclGraph (`[k_draft, b_cap]` I32)
    pub draft_tokens_out: Tensor,
}

impl DsparkGraphBufs {
    fn new(
        ctx: &DeviceCtx,
        b_cap: usize,
        k_draft: usize,
        tp_size: usize,
        vocab_shard_start: usize,
    ) -> Result<Self> {
        let dev = ctx.device_id;
        let t_tot = b_cap * k_draft;
        let t_local_ep = (t_tot + tp_size - 1) / tp_size;
        let t_ep = t_local_ep * 8;
        let bc = b_cap as i64;
        let tt = t_tot as i64;
        let tl = t_local_ep as i64;

        let cu_q_h: Vec<i32> = (0..=b_cap).map(|i| (i * k_draft) as i32).collect();
        let mut pm_h = vec![0.0f32; t_local_ep * 4];
        for i in 0..t_local_ep {
            pm_h[i * 4] = 1.0;
        }
        let voff_h = vec![vocab_shard_start as i32; b_cap];

        let mut step_row_idx = Vec::with_capacity(k_draft);
        for j in 0..k_draft {
            let rows: Vec<i32> = (0..b_cap).map(|r| (r * k_draft + j) as i32).collect();
            step_row_idx.push(Tensor::from_slice(dev, &[bc], DType::I32, &rows)?);
        }

        Ok(Self {
            b_cap,
            k_draft,
            t_tot,
            t_local_ep,
            _tp_size: tp_size,
            input_ids_sp: Tensor::zeros(ctx, &[tl], DType::I32)?,
            positions: Tensor::zeros(ctx, &[tt], DType::I32)?,
            swa_slots: Tensor::zeros(ctx, &[tt, 1], DType::I32)?,
            swa_bt: Tensor::zeros(ctx, &[bc, MAX_GRAPH_BT_COLS as i64], DType::I32)?,
            cu_seqlens_q: Tensor::from_slice(dev, &[bc + 1], DType::I32, &cu_q_h)?,
            seq_lens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            ori_sparse_idx: Tensor::zeros(ctx, &[tt, 1, DSPARK_ORI_TOPK as i64], DType::I32)?,
            ori_topk_len: Tensor::zeros(ctx, &[tt, 1], DType::I32)?,
            smla_meta: Tensor::zeros(ctx, &[1024], DType::I32)?,
            anchor_tokens: Tensor::zeros(ctx, &[bc], DType::I32)?,
            pre_mix_init_sp: Tensor::from_slice(dev, &[tl, 4], DType::F32, &pm_h)?,
            zeros_ep_3_f32: Tensor::zeros(ctx, &[t_ep as i64, 3], DType::F32)?,
            vocab_offset_i32: Tensor::from_slice(dev, &[bc], DType::I32, &voff_h)?,
            step_row_idx,
            draft_tokens_out: Tensor::zeros(ctx, &[k_draft as i64, bc], DType::I32)?,
        })
    }

    /// Upload per-step DSpark draft inputs into persistent graph buffers.
    /// Returns `(max_ori_seq_len)` for `sparse_flash_mla_metadata_dspark`.
    fn upload_inputs(
        &mut self,
        req: &DsparkProposeBatch,
        tp_rank: usize,
        window_size: i32,
    ) -> Result<i64> {
        let b_real = if req.is_dummy { 0 } else { req.anchor_tokens.len().min(self.b_cap) };
        let k = self.k_draft;

        let mut all_ids = vec![DSPARK_NOISE_TOKEN_ID; self.t_tot];
        let mut positions_h = vec![0i32; self.t_tot];
        let mut swa_slots_h = vec![0i32; self.t_tot];
        let mut swa_bt_h = vec![0i32; self.b_cap * MAX_GRAPH_BT_COLS];
        let mut seq_lens_h = vec![k as i32; self.b_cap];
        let mut ori_idx_h = vec![-1i32; self.t_tot * DSPARK_ORI_TOPK];
        let mut ori_len_h = vec![k as i32; self.t_tot];
        let mut anchors_h = vec![1i32; self.b_cap];

        let mut max_seq_len = k as i32;
        for r in 0..self.b_cap {
            if r < b_real {
                let anchor = req.anchor_tokens[r];
                let anchor_pos = req.anchor_positions[r];
                let seq_len = anchor_pos + (k as i32);
                max_seq_len = max_seq_len.max(seq_len);
                anchors_h[r] = anchor;
                seq_lens_h[r] = seq_len;

                let bt = &req.swa_block_tables[r];
                let copy_cols = bt.len().min(MAX_GRAPH_BT_COLS);
                swa_bt_h[r * MAX_GRAPH_BT_COLS..r * MAX_GRAPH_BT_COLS + copy_cols]
                    .copy_from_slice(&bt[..copy_cols]);

                let start_pos = (anchor_pos - window_size).max(0);
                let visible_len = (seq_len - start_pos).min(DSPARK_ORI_TOPK as i32);

                for j in 0..k {
                    let row = r * k + j;
                    let pos = anchor_pos + (j as i32);
                    all_ids[row] = if j == 0 { anchor } else { DSPARK_NOISE_TOKEN_ID };
                    positions_h[row] = pos;
                    let blk_i = (pos as usize) / KV_BLOCK_SIZE;
                    let blk_o = (pos as usize) % KV_BLOCK_SIZE;
                    let bid = if blk_i < bt.len() { bt[blk_i] } else { 0 };
                    swa_slots_h[row] = if bid > 0 {
                        bid * (KV_BLOCK_SIZE as i32) + (blk_o as i32)
                    } else {
                        0
                    };
                    ori_len_h[row] = visible_len;
                    let idx_base = row * DSPARK_ORI_TOPK;
                    for v in 0..(visible_len as usize) {
                        ori_idx_h[idx_base + v] = start_pos + (v as i32);
                    }
                }
            } else {
                // Padding / dummy request: safe null block 0
                for j in 0..k {
                    let row = r * k + j;
                    all_ids[row] = if j == 0 { 1 } else { DSPARK_NOISE_TOKEN_ID };
                    positions_h[row] = j as i32;
                    swa_slots_h[row] = 0;
                    ori_len_h[row] = k as i32;
                    let idx_base = row * DSPARK_ORI_TOPK;
                    for v in 0..k {
                        ori_idx_h[idx_base + v] = v as i32;
                    }
                }
            }
        }

        // Extract TP rank's SP slice of `all_ids`
        let mut ids_sp_h = vec![DSPARK_NOISE_TOKEN_ID; self.t_local_ep];
        for i in 0..self.t_local_ep {
            let g = tp_rank * self.t_local_ep + i;
            if g < self.t_tot {
                ids_sp_h[i] = all_ids[g];
            }
        }

        self.input_ids_sp.buf.copy_from_host(&ids_sp_h)?;
        self.positions.buf.copy_from_host(&positions_h)?;
        self.swa_slots.buf.copy_from_host(&swa_slots_h)?;
        self.swa_bt.buf.copy_from_host(&swa_bt_h)?;
        self.seq_lens.buf.copy_from_host(&seq_lens_h)?;
        self.ori_sparse_idx.buf.copy_from_host(&ori_idx_h)?;
        self.ori_topk_len.buf.copy_from_host(&ori_len_h)?;
        self.anchor_tokens.buf.copy_from_host(&anchors_h)?;

        Ok(max_seq_len.max(1) as i64)
    }
}

pub(crate) struct DsparkGraphManager {
    pub bufs: HashMap<DsparkGraphKey, DsparkGraphBufs>,
    pub graphs: HashMap<DsparkGraphKey, AclGraph>,
    pub workspace_gen: u64,
}

impl DsparkGraphManager {
    pub fn new() -> Self {
        Self {
            bufs: HashMap::new(),
            graphs: HashMap::new(),
            workspace_gen: 0,
        }
    }
}

/// Capturable 3-layer DSpark parallel draft + K-step vocab-parallel Markov head (`AclGraph` body!).
/// ZERO host calls, ZERO D2H syncs between Markov steps!
#[allow(clippy::too_many_arguments)]
fn run_dspark_draft_graph_body(
    rank: usize,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    gbuf: &mut DsparkGraphBufs,
) -> Result<()> {
    ctx.set_use_graph_arena(true);
    let dspark = weights.dspark.as_ref().context("DSpark weights not loaded")?;
    let tc = &cfg.text_config;
    let bc = gbuf.b_cap as i64;
    let k_draft = gbuf.k_draft;
    let tt = gbuf.t_tot as i64;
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
    let ori_win_left = (tc.sliding_window as i64) - 1;

    // Pre-gather SWA RoPE `[tt, 1, 1, 64]`
    let gather_rope = |ctx: &mut DeviceCtx, tbl: &Tensor| -> Result<Tensor> {
        let mut r2d = ctx.arena_alloc(&[tt, 64], DType::F32)?;
        ops::index_select(ctx, tbl, 0, &gbuf.positions, &mut r2d)?;
        Ok(r2d.borrowed_view(&[tt, 1, 1, 64]))
    };
    let swa_cos = gather_rope(ctx, &rope.swa_cos)?;
    let swa_sin = gather_rope(ctx, &rope.swa_sin)?;
    let swa_neg_sin = gather_rope(ctx, &rope.swa_neg_sin)?;

    // 1. Sequence-Parallel Embedding (`dspark.embed`) -> `[tl, 4, 5120]` + `pre_mix_sp`
    let mut emb_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    ops::embedding(ctx, &dspark.embed, &gbuf.input_ids_sp, &mut emb_sp)?;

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

    let mut q_a = ctx.arena_alloc(&[tt, tc.q_lora_rank as i64], DType::BF16)?;
    let mut q_a_norm = ctx.arena_alloc(&[tt, tc.q_lora_rank as i64], DType::BF16)?;
    let mut rstd_qa = ctx.arena_alloc(&[tt, 1], DType::F32)?;
    let mut q_flat = ctx.arena_alloc(&[tt, n_local_heads * head_dim], DType::BF16)?;
    let mut kv_raw = ctx.arena_alloc(&[tt, head_dim], DType::BF16)?;
    let mut kv_normed = ctx.arena_alloc(&[tt, head_dim], DType::BF16)?;
    let mut rstd_kv = ctx.arena_alloc(&[tt, 1], DType::F32)?;
    let mut attn_out = ctx.arena_alloc(&[tt, n_local_heads, head_dim], DType::BF16)?;
    let mut o_a_3d = ctx.arena_alloc(&[tt, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?;

    let loop_mark = ctx.arena_mark();

    // 2. Run all 3 DSpark BF16 SWA-only layers
    for (stage, layer) in dspark.layers.iter().enumerate() {
        ctx.arena_reset_to(loop_mark);

        // 2a. Attention mHC Pre + RMSNorm -> TP AllGather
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
        let x_norm = x_norm_pad.borrowed_view(&[tt, h]);

        // 2b. Overlapped SWA KV (`wkv -> kv_norm -> SWA RoPE -> scatter into dspark_kv[stage]`) & BF16 Q
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::matmul(ac, &x_norm, &layer.wkv_nz, &mut kv_raw)?;
            ops::rms_norm(ac, &kv_raw, &layer.kv_norm, eps, &mut kv_normed, &mut rstd_kv)?;
            let mut kv_3d = kv_normed.borrowed_view(&[tt, 1, head_dim]);
            apply_partial_rope_inplace(ac, &mut kv_3d, &swa_cos, &swa_sin, head_dim - 64)?;
            scatter_flat_kv(ac, &mut kv.dspark_kv[stage], &gbuf.swa_slots, &kv_normed)
        })?;

        ops::matmul(ctx, &x_norm, &layer.wq_a_nz, &mut q_a)?;
        ops::rms_norm(ctx, &q_a, &layer.q_norm, eps, &mut q_a_norm, &mut rstd_qa)?;
        ops::matmul(ctx, &q_a_norm, &layer.wq_b_nz, &mut q_flat)?;
        // DeepSeek-V4.1 DSpark shares DeepseekV41Attention (NO post-wq_b Q RMSNorm)!
        let mut q_3d = q_flat.borrowed_view(&[tt, n_local_heads, head_dim]);
        apply_partial_rope_inplace(ctx, &mut q_3d, &swa_cos, &swa_sin, head_dim - 64)?;
        ctx.join_aux()?;

        // 2c. Non-causal bidirectional SWA Attention via logical `ori_sparse_indices`
        ops::sparse_flash_mla_dspark(
            ctx,
            &q_3d,
            &kv.dspark_kv[stage],
            &gbuf.ori_sparse_idx,
            &gbuf.swa_bt,
            &gbuf.cu_seqlens_q,
            &gbuf.seq_lens,
            &gbuf.ori_topk_len,
            &layer.attn_sink,
            &gbuf.smla_meta,
            softmax_scale,
            ori_win_left,
            &mut attn_out,
        )?;

        // 2d. Inverse SWA RoPE + Grouped O-proj -> TP ReduceScatter
        apply_partial_rope_inplace(ctx, &mut attn_out, &swa_cos, &swa_neg_sin, head_dim - 64)?;
        if let Some(ref wo_a_2d) = layer.wo_a_2d_nz {
            let o_in_2d = attn_out.borrowed_view(&[tt, 4096]);
            let mut o_a_2d = o_a_3d.borrowed_view(&[tt, tc.o_lora_rank as i64]);
            ops::matmul(ctx, &o_in_2d, wo_a_2d, &mut o_a_2d)?;
        } else {
            let o_in_3d = attn_out.borrowed_view(&[tt, n_local_groups, 4096]);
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
        let o_a_flat = o_a_3d.borrowed_view(&[tt, n_local_groups * (tc.o_lora_rank as i64)]);
        let mut o_b_partial = o_b_pad.borrowed_view(&[tt, h]);
        ops::matmul(ctx, &o_a_flat, &layer.wo_b_nz, &mut o_b_partial)?;
        tp_comm.reduce_scatter_sum(
            o_b_pad.buf.ptr,
            o_b_sp.buf.ptr,
            (tl * h) as u64,
            DType::BF16,
            ctx.stream,
        )?;

        // 2e. Attention mHC Post
        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &o_b_sp, &h_post_sp, &mut hidden_next_sp)?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        // 2f. FFN mHC Pre + RMSNorm + Zero-Sync BF16 EP8 MoE (16 experts/card, top_k=3)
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
        run_dspark_moe_ep8_zerosync(
            rank,
            ctx,
            &x_norm_sp,
            &gbuf.zeros_ep_3_f32,
            layer,
            ep_comm,
            tc.routed_scaling_factor as f32,
            tc.swiglu_limit,
            &mut ffn_out_sp,
        )?;

        // 2g. FFN mHC Post
        let h_res_3d = h_res_sp.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(ctx, &hidden_sp, &h_res_3d, &ffn_out_sp, &h_post_sp, &mut hidden_next_sp)?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);
    }

    // 3. Final Delayed mHC Collapse + DSpark Norm -> TP AllGather -> `[tt, 5120]`
    ctx.arena_reset_to(loop_mark);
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
    ops::rms_norm(ctx, &y_bf16, &dspark.norm, eps, &mut y_norm_sp, &mut rstd_f)?;

    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    tp_comm.all_gather(
        y_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm = y_norm_pad.borrowed_view(&[tt, h]);

    // 4. Base Vocab-Parallel LM Head `[tt, vocab/TP]` + K-step Sequential Markov Chain (ZERO D2H syncs!)
    let v_len = weights.vocab_shard_len as i64;
    let mut base_logits_bf16 = ctx.arena_alloc(&[tt, v_len], DType::BF16)?;
    ops::matmul(ctx, &y_norm, &dspark.head_nz, &mut base_logits_bf16)?;

    let prev_tok = ctx.arena_alloc(&[bc], DType::I32)?;
    ops::inplace_copy_acl(ctx, &prev_tok.to_acl()?, &gbuf.anchor_tokens.to_acl()?)?;

    let m_rank = tc.dspark_markov_rank as i64; // 256
    let mut m_emb = ctx.arena_alloc(&[bc, m_rank], DType::BF16)?;
    let mut m_bias = ctx.arena_alloc(&[bc, v_len], DType::BF16)?;
    let mut step_bf16 = ctx.arena_alloc(&[bc, v_len], DType::BF16)?;
    let mut step_f32 = ctx.arena_alloc(&[bc, v_len], DType::F32)?;
    let mut local_val_2d = ctx.arena_alloc(&[bc, 1], DType::F32)?;
    let mut local_idx_i64_2d = ctx.arena_alloc(&[bc, 1], DType::I64)?;
    let mut local_idx_i32 = ctx.arena_alloc(&[bc], DType::I32)?;
    let mut global_idx_i32 = ctx.arena_alloc(&[bc], DType::I32)?;
    let vals_tp_b = ctx.arena_alloc(&[tp_size as i64, bc], DType::F32)?;
    let ids_tp_b = ctx.arena_alloc(&[tp_size as i64, bc], DType::I32)?;
    let mut best_val_1b = ctx.arena_alloc(&[1, bc], DType::F32)?;
    let mut best_rank_1b = ctx.arena_alloc(&[1, bc], DType::I64)?;
    let mut best_id_1b = ctx.arena_alloc(&[1, bc], DType::I32)?;

    for j in 0..k_draft {
        ops::embedding(ctx, &dspark.markov_embed, &prev_tok, &mut m_emb)?;
        ops::matmul(ctx, &m_emb, &dspark.markov_head_nz, &mut m_bias)?;
        ops::index_select(ctx, &base_logits_bf16, 0, &gbuf.step_row_idx[j], &mut step_bf16)?;
        ops::inplace_add(ctx, &mut step_bf16, &m_bias, 1.0)?;
        ops::cast(ctx, &step_bf16, &mut step_f32)?;

        ops::topk(
            ctx,
            &step_f32,
            1,
            -1,
            true,
            true,
            &mut local_val_2d,
            &mut local_idx_i64_2d,
        )?;
        let local_val_1d = local_val_2d.borrowed_view(&[bc]);
        let local_idx_i64_1d = local_idx_i64_2d.borrowed_view(&[bc]);
        ops::cast(ctx, &local_idx_i64_1d, &mut local_idx_i32)?;
        ops::add_i32(ctx, &local_idx_i32, &gbuf.vocab_offset_i32, &mut global_idx_i32)?;

        tp_comm.all_gather(
            local_val_1d.buf.ptr,
            vals_tp_b.buf.ptr,
            bc as u64,
            DType::F32,
            ctx.stream,
        )?;
        tp_comm.all_gather(
            global_idx_i32.buf.ptr,
            ids_tp_b.buf.ptr,
            bc as u64,
            DType::I32,
            ctx.stream,
        )?;

        ops::topk(
            ctx,
            &vals_tp_b,
            1,
            0,
            true,
            true,
            &mut best_val_1b,
            &mut best_rank_1b,
        )?;
        ops::gather(ctx, &ids_tp_b, 0, &best_rank_1b, &mut best_id_1b)?;

        let best_id_1d = best_id_1b.borrowed_view(&[bc]);
        ops::inplace_copy_acl(ctx, &prev_tok.to_acl()?, &best_id_1d.to_acl()?)?;

        // Write into row `j` of `gbuf.draft_tokens_out` (`[k_draft, b_cap]` I32)
        let row_dst = gbuf.draft_tokens_out.view_acl_offset(
            &[bc],
            &[1],
            (j * gbuf.b_cap) as i64,
            &gbuf.draft_tokens_out.storage_shape,
            DType::I32,
            gbuf.draft_tokens_out.format,
        )?;
        ops::inplace_copy_acl(ctx, &row_dst, &best_id_1d.to_acl()?)?;
    }

    ctx.set_use_graph_arena(false);
    Ok(())
}

/// Execute ONE synchronized DSpark commit + propose step on one NPU worker.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rank_dspark_propose(
    rank: usize,
    b_cap: usize,
    k_draft: usize,
    cfg: &ModelConfig,
    mode: ParallelMode,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    ep_comm: &HcclHandle,
    tp_comm: &HcclHandle,
    req: &DsparkProposeBatch,
    last_ctx_hidden: Option<&Tensor>,
    last_c2_step_kv: Option<&[Tensor]>,
    last_c2_step_gate: Option<&[Tensor]>,
    sync: &SharedSync,
    dspark_mgr: &mut DsparkGraphManager,
) -> Result<()> {
    ctx.set_current()?;
    if dspark_mgr.workspace_gen != ctx.workspace_gen {
        dspark_mgr.graphs.clear();
        dspark_mgr.workspace_gen = ctx.workspace_gen;
    }

    let dspark = weights.dspark.as_ref().context("DSpark weights not loaded")?;
    let tc = &cfg.text_config;
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(rank);
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let head_dim = tc.head_dim as i64;
    let eps = tc.rms_norm_eps;

    // 1. Eagerly commit accepted target context KV & accepted even C2 carries (on eager arena, < 0.3 ms!)
    ctx.set_use_graph_arena(false);
    ctx.arena_reset_to(0);
    if !req.is_dummy && !req.c2_carry_commits.is_empty() {
        if let (Some(skv), Some(sg)) = (last_c2_step_kv, last_c2_step_gate) {
            commit_accepted_c2_carries(ctx, skv, sg, &req.c2_carry_commits, kv)?;
        }
    }
    if req.commit_ctx && !req.is_dummy && !req.ctx_positions.is_empty() {
        if let Some(main_x) = last_ctx_hidden {
            let t_ctx = req.ctx_positions.len() as i64;
            let main_x_view = main_x.borrowed_view(&[t_ctx, tc.hidden_size as i64]);
            let pos_dev = ctx.arena_from_slice(&[t_ctx], DType::I32, &req.ctx_positions)?;
            let slots_dev = ctx.arena_from_slice(&[t_ctx, 1], DType::I32, &req.ctx_swa_slots)?;
            store_dspark_context_kv(ctx, dspark, rope, kv, &main_x_view, &pos_dev, &slots_dev, eps)?;
        }
    }

    // 2. Ensure persistent DSpark graph buffers exist for `(b_cap, k_draft)`
    let key = DsparkGraphKey { b_cap, k_draft };
    if !dspark_mgr.bufs.contains_key(&key) {
        let b = DsparkGraphBufs::new(ctx, b_cap, k_draft, tp_size, weights.vocab_shard_start)?;
        dspark_mgr.bufs.insert(key, b);
    }

    let my_need = !dspark_mgr.graphs.contains_key(&key);
    {
        let mut f = sync.graph_capture_flags.lock().unwrap();
        f[rank] = my_need;
    }
    sync.barrier_all.wait();
    let any_need = sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
    sync.barrier_all.wait();

    let gbuf = dspark_mgr.bufs.get_mut(&key).unwrap();
    let max_ori_sl = gbuf.upload_inputs(req, tp_rank, tc.sliding_window as i32)?;

    // 3. Build DSpark non-causal SWA metadata eagerly (< 0.05 ms!)
    ops::sparse_flash_mla_metadata_dspark(
        ctx,
        &gbuf.cu_seqlens_q,
        &gbuf.seq_lens,
        &gbuf.ori_topk_len,
        n_local_heads,
        head_dim,
        b_cap as i64,
        k_draft as i64,
        max_ori_sl,
        DSPARK_ORI_TOPK as i64,
        (tc.sliding_window as i64) - 1,
        &mut gbuf.smla_meta,
    )?;

    // 4. Execute or capture DSpark 3-layer + Markov AclGraph!
    if !any_need {
        let graph = dspark_mgr.graphs.get(&key).unwrap();
        graph.replay(ctx)?;
    } else {
        // Phase A: eager warmup run (also produces real draft tokens for this step!)
        ctx.arena_reset_to(0);
        run_dspark_draft_graph_body(
            rank, cfg, mode, ctx, weights, rope, kv, ep_comm, tp_comm, gbuf,
        )?;
        ctx.sync()?;

        // Check workspace growth across all 8 ranks
        let ws_grew = dspark_mgr.workspace_gen != ctx.workspace_gen;
        if ws_grew {
            dspark_mgr.graphs.clear();
            dspark_mgr.workspace_gen = ctx.workspace_gen;
        }
        {
            let mut f = sync.graph_capture_flags.lock().unwrap();
            f[rank] = ws_grew;
        }
        sync.barrier_all.wait();
        let any_ws_grew = sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
        sync.barrier_all.wait();

        if !any_ws_grew {
            // Save real output before dummy capture overwrites `draft_tokens_out`
            let mut real_draft = vec![0i32; k_draft * b_cap];
            gbuf.draft_tokens_out.buf.copy_to_host(&mut real_draft)?;

            // Capture using null block 0 so real KV blocks are untouched!
            let dummy_req = DsparkProposeBatch::dummy(k_draft);
            let dummy_max = gbuf.upload_inputs(&dummy_req, tp_rank, tc.sliding_window as i32)?;
            ops::sparse_flash_mla_metadata_dspark(
                ctx,
                &gbuf.cu_seqlens_q,
                &gbuf.seq_lens,
                &gbuf.ori_topk_len,
                n_local_heads,
                head_dim,
                b_cap as i64,
                k_draft as i64,
                dummy_max,
                DSPARK_ORI_TOPK as i64,
                (tc.sliding_window as i64) - 1,
                &mut gbuf.smla_meta,
            )?;
            ctx.sync()?;
            sync.barrier_all.wait();

            let t_cap = Instant::now();
            ctx.set_use_graph_arena(true);
            ctx.arena_reset_to(0);
            let captured = AclGraph::capture(ctx, |c| {
                run_dspark_draft_graph_body(
                    rank, cfg, mode, c, weights, rope, kv, ep_comm, tp_comm, gbuf,
                )
            });
            ctx.set_use_graph_arena(false);
            match captured {
                Ok(g) => {
                    dspark_mgr.graphs.insert(key, g);
                    if rank == 0 {
                        tracing::info!(
                            "Captured DSpark 3-layer + Markov AclGraph {key:?} in {:.1}ms (cached={})",
                            t_cap.elapsed().as_secs_f64() * 1000.0,
                            dspark_mgr.graphs.len()
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!("rank {rank} DSpark AclGraph capture failed (continuing eager): {e:#}");
                }
            }
            // Restore real outputs into `draft_tokens_out`
            gbuf.draft_tokens_out.buf.copy_from_host(&real_draft)?;
        }
    }

    // 5. Read back ONLY `[k_draft * b_cap]` I32s (<= 640 bytes!) on `tp_rank == 0`
    ctx.sync()?;
    if tp_rank == 0 {
        let mut flat = vec![0i32; k_draft * b_cap];
        gbuf.draft_tokens_out.buf.copy_to_host(&mut flat)?;
        let b_real = if req.is_dummy { 0 } else { req.anchor_tokens.len().min(b_cap) };
        let mut out = vec![vec![0i32; k_draft]; b_real];
        for r in 0..b_real {
            for j in 0..k_draft {
                out[r][j] = flat[j * b_cap + r];
            }
        }
        let mut g = sync.dspark_draft_results.lock().unwrap();
        g[mode.dp_rank_of(rank)] = Some(out);
    }

    Ok(())
}
