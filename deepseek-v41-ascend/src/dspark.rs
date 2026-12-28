use crate::cann::ffi::AclrtStream;
use crate::cann::{ops, AclGraph, DType, DeviceCtx, HcclHandle, PinnedBuf, Tensor};
use crate::config::{ModelConfig, ParallelPlan};
use crate::kv_cache::{KvCachePool, KV_BLOCK_SIZE};
use crate::model::{apply_partial_rope_inplace, ExpertScratch, SharedSync, MAX_GRAPH_BT_COLS};
use crate::rope::RopeTables;
use crate::weights::{DsparkLayerWeights, DsparkRoutedExperts, DsparkWeights, RankWeights};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

/// Aligned sparse index width for DSpark non-causal SWA (`round_up(128 + 5, 128) = 256`).
pub const DSPARK_ORI_TOPK: usize = 256;
pub const DSPARK_NOISE_TOKEN_ID: i32 = 128799;

/// Input for ONE DP replica to commit accepted target context KV (+ optional C2 carry)
/// and propose `k_draft` speculative tokens per active request via DSpark 3-layer parallel MTP.
#[derive(Clone, Debug, Serialize, Deserialize)]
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

    /// Check the addresses consumed by upload_inputs before any DP worker
    /// receives the command. Expired ring entries need not be resident.
    pub(crate) fn validate_addresses(
        &self,
        k: usize,
        max_seqs: usize,
        rope_len: usize,
        window: usize,
        swa_blocks: usize,
        graph_rows: usize,
    ) -> Result<()> {
        if self.is_dummy {
            return Ok(());
        }
        let n = self.anchor_tokens.len();
        anyhow::ensure!(
            n <= max_seqs && n == self.anchor_positions.len() && n == self.swa_block_tables.len(),
            "inconsistent DSpark batch dimensions for {n} anchors"
        );
        for (i, (&pos, table)) in self.anchor_positions.iter().zip(&self.swa_block_tables).enumerate() {
            let start = pos as usize;
            anyhow::ensure!(
                pos >= 0 && k > 0 && k <= rope_len.saturating_sub(start),
                "DSpark anchor {i} outside rotary table"
            );
            let left = start.saturating_sub(window) / KV_BLOCK_SIZE;
            let right = (start + k).div_ceil(KV_BLOCK_SIZE);
            anyhow::ensure!(
                right <= MAX_GRAPH_BT_COLS && right <= table.len(),
                "short DSpark SWA table for anchor {i}"
            );
            // ID 0 is the reserved warmup and padding block. Cast before
            // comparing to reject negative IDs as well as large positive IDs.
            anyhow::ensure!(
                table[left..right].iter().all(|&id| (id as usize) < swa_blocks),
                "invalid DSpark SWA block for anchor {i}"
            );
        }
        if self.commit_ctx {
            anyhow::ensure!(
                self.ctx_positions.len() <= graph_rows
                    && self.ctx_positions.len() == self.ctx_swa_slots.len()
                    && self.ctx_positions.iter().all(|&pos| (pos as usize) < rope_len)
                    && self.ctx_swa_slots.iter().all(|&slot| (slot as usize) / KV_BLOCK_SIZE < swa_blocks),
                "invalid DSpark context positions or SWA slots"
            );
        }
        // The eager target already committed carries. Only a graph has
        // saved rows for the draft worker to gather.
        for &(row, slot) in &self.c2_carry_commits {
            anyhow::ensure!(
                row >= 0 && (slot as usize) < max_seqs
                    && (graph_rows == 0 || (row as usize) < graph_rows)
                    && (!self.commit_ctx || (row as usize) < self.ctx_positions.len()),
                "invalid DSpark C2 carry row {row} or slot {slot}"
            );
        }
        Ok(())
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

    for (stage, layer) in dspark.layers.iter().enumerate() {
        let slice_acl = all_kv.slice_last_dim_acl((stage as i64) * hd, hd)?;
        ops::inplace_copy_acl(ctx, &kv_stage.to_acl()?, &slice_acl)?;
        ops::dsv41_fused_kv_norm_rope_scatter(
            ctx,
            &kv_stage,
            &layer.kv_norm,
            &cos_4d,
            &sin_4d,
            swa_slots_dev,
            &mut kv.dspark_kv[stage],
            eps as f32,
        )?;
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
    let src_dev = ctx.arena_from_slice_async(&[m], DType::I32, &src_h)?;
    let dst_dev = ctx.arena_from_slice_async(&[m, 1], DType::I32, &dst_h)?;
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

/// Zero-Sync BF16 EP8/EP16 MoE for DSpark draft layers (`128` experts = `16`/card on EP8 or `8`/card on EP16,
/// `top_k = 3`, overlapped BF16 `shared_experts` on `aux_stream`, custom Ascend C fused router+pack & unpack+mask).
#[allow(clippy::too_many_arguments)]
fn run_dspark_moe_ep_zerosync<F>(
    ctx: &mut DeviceCtx,
    x_norm_sp: &Tensor, // [t_local, 5120] BF16
    layer: &DsparkLayerWeights,
    dspark_ep_comm: &HcclHandle,
    n_experts: i64,
    top_k: i64,
    routed_scaling_factor: f32,
    swiglu_limit: f64,
    active_rows: Option<i64>,
    ffn_out_sp: &mut Tensor, // [t_local, 5120] BF16
    mut aux_tail: F,
) -> Result<()>
where
    F: FnMut(&mut DeviceCtx) -> Result<()>,
{
    let t_local = x_norm_sp.shape[0];
    let ep_size = dspark_ep_comm.world_size as i64;
    let ep_rank = dspark_ep_comm.rank as i64;
    let t_ep = t_local * ep_size;
    let h = x_norm_sp.shape[1];
    let n_local_experts = n_experts / ep_size;
    let first_exp = ep_rank * n_local_experts;
    let last_exp = first_exp + n_local_experts;

    // 1. Fork `aux_stream` for BF16 `shared_experts` concurrently with router+pack + EP8 AllGather!
    let mut sh_gu = ctx.arena_alloc(&[t_local, 4608], DType::BF16)?;
    let mut sh_act = ctx.arena_alloc(&[t_local, 2304], DType::BF16)?;
    let mut shared_out_sp = ctx.arena_alloc(&[t_local, h], DType::BF16)?;

    ctx.fork_aux()?;
    ctx.with_aux_stream(|ac| {
        ops::matmul(ac, x_norm_sp, &layer.shared_w13_nz, &mut sh_gu)?;
        ops::clipped_swiglu(ac, &sh_gu, swiglu_limit, &mut sh_act)?;
        ops::matmul(ac, &sh_act, &layer.shared_w2_nz, &mut shared_out_sp)?;
        aux_tail(ac)
    })?;

    // 2. Gate projection + Custom Ascend C Fused Router(E=128,K=3) + 32B-aligned BF16 Pack (replaces 11 ops with 1!)
    let mut logits_bf16 = ctx.arena_alloc(&[t_local, n_experts], DType::BF16)?;
    ops::matmul(ctx, x_norm_sp, &layer.gate_w_nz, &mut logits_bf16)?;

    const PACK_COLS_BF16: i64 = 5136; // 32B-aligned: 5120 (x_bf16) + 6 (ids) + 6 (norm_w) + 4 pad = 10272 B
    let mut packed_sp = ctx.arena_alloc(&[t_local, PACK_COLS_BF16], DType::BF16)?;
    ops::dsv41_fused_router_pack_ep8_bf16(
        ctx,
        &logits_bf16,
        &layer.gate_bias,
        x_norm_sp,
        &mut packed_sp,
        routed_scaling_factor,
    )?;

    // 3. Single DSpark EP AllGather(BF16)
    let packed_ep = ctx.arena_alloc(&[t_ep, PACK_COLS_BF16], DType::BF16)?;
    dspark_ep_comm.all_gather(
        packed_sp.buf.ptr,
        packed_ep.buf.ptr,
        (t_local * PACK_COLS_BF16) as u64,
        DType::BF16,
        ctx.stream,
    )?;

    // TP padding is a contiguous suffix only when the entire gather
    // belongs to the same TP group. Keep collective sizes unchanged.
    let gathered = t_ep;
    let t_ep = match active_rows {
        Some(n) if n > 0 && n < gathered => n,
        _ => gathered,
    };
    let num_pairs = t_ep * top_k;
    let pack = packed_ep.slice_dim0(0, t_ep);
    let mut masked_w_bf16 = ctx.arena_alloc(&[t_ep, top_k], DType::BF16)?;
    let scratch = ExpertScratch::new(ctx, num_pairs, h)?;
    let (mut expanded_x, mut gmm1_bf16) = scratch.up();
    let mut expanded_row_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
    let mut expert_tokens = ctx.arena_alloc(&[n_local_experts], DType::I64)?;
    if (1..=ops::MAX_EXPERT_EXPANSION_ROWS).contains(&t_ep) && n_local_experts <= 64 && h == 5120 && top_k == 3 {
        ops::dsv41_unpack_route_small_bf16(
            ctx,
            &pack,
            &mut expanded_x,
            &mut expanded_row_idx,
            &mut expert_tokens,
            &mut masked_w_bf16,
            first_exp,
            last_exp,
        )?;
    } else {
        let mut x_ep = ctx.arena_alloc(&[t_ep, h], DType::BF16)?;
        let mut topk_ids_ep = ctx.arena_alloc(&[t_ep, top_k], DType::I32)?;
        ops::dsv41_fused_unpack_mask_bf16(
            ctx,
            &pack,
            &mut x_ep,
            &mut topk_ids_ep,
            &mut masked_w_bf16,
            first_exp as i32,
            last_exp as i32,
        )?;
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
    }

    // 6. Local 16-expert GMM1 -> ClippedSwiglu(10.0) -> GMM2 (BF16 NZ on 1017, compact Group-32 W4A16 on 1214!)
    let (mut mid_bf16, mut gmm2_out) = scratch.down();
    let activate = |ctx: &mut DeviceCtx, src: &Tensor, dst: &mut Tensor| {
        if swiglu_limit == 10.0 {
            ops::dsv41_routed_swiglu_bf16(ctx, src, &expert_tokens, dst)
        } else {
            ops::clipped_swiglu(ctx, src, swiglu_limit, dst)
        }
    };
    match &layer.routed_experts {
        DsparkRoutedExperts::Bf16Nz { w13_nz, w2_nz } => {
            ops::grouped_matmul_bf16_nz(ctx, &expanded_x, w13_nz, &expert_tokens, 1, &mut gmm1_bf16)?;
            activate(ctx, &gmm1_bf16, &mut mid_bf16)?;
            ops::grouped_matmul_bf16_nz(ctx, &mid_bf16, w2_nz, &expert_tokens, 1, &mut gmm2_out)?;
        }
        DsparkRoutedExperts::W4A16Group32(w4a16) => {
            ops::grouped_matmul_w4a16_v5(
                ctx,
                &expanded_x,
                &w4a16.w13_packed,
                &w4a16.w13_scale,
                &expert_tokens,
                1,
                &mut gmm1_bf16,
            )?;
            activate(ctx, &gmm1_bf16, &mut mid_bf16)?;
            ops::grouped_matmul_w4a16_v5(
                ctx,
                &mid_bf16,
                &w4a16.w2_packed,
                &w4a16.w2_scale,
                &expert_tokens,
                1,
                &mut gmm2_out,
            )?;
        }
    }

    // 7. Local unpermute -> EP8 ReduceScatter(BF16) -> join `aux_stream` -> += shared_out_sp
    let routed_ep = ctx.arena_alloc(&[gathered, h], DType::BF16)?;
    if t_ep < gathered {
        ops::zero_tensor(ctx, &mut routed_ep.slice_dim0(t_ep, gathered - t_ep))?;
    }
    ops::moe_token_unpermute(
        ctx,
        &gmm2_out,
        &expanded_row_idx,
        Some(&masked_w_bf16),
        &mut routed_ep.slice_dim0(0, t_ep),
    )?;
    dspark_ep_comm.reduce_scatter_sum(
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
    pub pre_mix_init_sp: Tensor, // [t_local_ep, 4] F32

    // Fixed-address output written inside AclGraph (`[k_draft, b_cap]` I32)
    pub draft_tokens_out: Tensor,

    // Persistent pinned DMA host staging buffers (zero per-step allocs, async H2D/D2H!)
    h_all_ids: Vec<i32>,
    h_ids_sp: PinnedBuf<i32>,
    h_positions: PinnedBuf<i32>,
    h_swa_slots: PinnedBuf<i32>,
    h_swa_bt: PinnedBuf<i32>,
    h_seq_lens: PinnedBuf<i32>,
    h_ori_idx: PinnedBuf<i32>,
    h_ori_len: PinnedBuf<i32>,
    h_anchors: PinnedBuf<i32>,
    h_draft_out: PinnedBuf<i32>,
}

impl DsparkGraphBufs {
    fn new(
        ctx: &DeviceCtx,
        b_cap: usize,
        k_draft: usize,
        tp_size: usize,
    ) -> Result<Self> {
        let dev = ctx.device_id;
        let t_tot = b_cap * k_draft;
        let t_local_ep = (t_tot + tp_size - 1) / tp_size;
        let bc = b_cap as i64;
        let tt = t_tot as i64;
        let tl = t_local_ep as i64;

        let cu_q_h: Vec<i32> = (0..=b_cap).map(|i| (i * k_draft) as i32).collect();
        let mut pm_h = vec![0.0f32; t_local_ep * 4];
        for i in 0..t_local_ep {
            pm_h[i * 4] = 1.0;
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
            draft_tokens_out: Tensor::zeros(ctx, &[k_draft as i64, bc], DType::I32)?,
            h_all_ids: vec![DSPARK_NOISE_TOKEN_ID; t_tot],
            h_ids_sp: PinnedBuf::alloc_filled(t_local_ep, DSPARK_NOISE_TOKEN_ID)?,
            h_positions: PinnedBuf::alloc_zeroed(t_tot)?,
            h_swa_slots: PinnedBuf::alloc_zeroed(t_tot)?,
            h_swa_bt: PinnedBuf::alloc_zeroed(b_cap * MAX_GRAPH_BT_COLS)?,
            h_seq_lens: PinnedBuf::alloc_filled(b_cap, k_draft as i32)?,
            h_ori_idx: PinnedBuf::alloc_filled(t_tot * DSPARK_ORI_TOPK, -1)?,
            h_ori_len: PinnedBuf::alloc_filled(t_tot, k_draft as i32)?,
            h_anchors: PinnedBuf::alloc_filled(b_cap, 1)?,
            h_draft_out: PinnedBuf::alloc_zeroed(k_draft * b_cap)?,
        })
    }

    /// Upload per-step DSpark draft inputs into persistent graph buffers via pinned async DMA.
    /// Returns `(max_ori_seq_len)` for `sparse_flash_mla_metadata_dspark`.
    fn upload_inputs(
        &mut self,
        req: &DsparkProposeBatch,
        tp_rank: usize,
        window_size: i32,
        stream: AclrtStream,
    ) -> Result<i64> {
        let b_real = if req.is_dummy { 0 } else { req.anchor_tokens.len().min(self.b_cap) };
        let k = self.k_draft;

        self.h_all_ids.fill(DSPARK_NOISE_TOKEN_ID);

        let mut max_seq_len = k as i32;
        for r in 0..self.b_cap {
            if r < b_real {
                let anchor = req.anchor_tokens[r];
                let anchor_pos = req.anchor_positions[r];
                let seq_len = anchor_pos + (k as i32);
                max_seq_len = max_seq_len.max(seq_len);
                self.h_anchors[r] = anchor;
                self.h_seq_lens[r] = seq_len;

                let bt = &req.swa_block_tables[r];
                let copy_cols = bt.len().min(MAX_GRAPH_BT_COLS);
                self.h_swa_bt[r * MAX_GRAPH_BT_COLS..r * MAX_GRAPH_BT_COLS + copy_cols]
                    .copy_from_slice(&bt[..copy_cols]);

                let start_pos = (anchor_pos - window_size).max(0);
                let visible_len = (seq_len - start_pos).min(DSPARK_ORI_TOPK as i32);

                let base0 = (r * k) * DSPARK_ORI_TOPK;
                let vlen = visible_len as usize;
                {
                    let row0 = &mut self.h_ori_idx.as_mut_slice()[base0..base0 + DSPARK_ORI_TOPK];
                    for v in 0..vlen {
                        row0[v] = start_pos + (v as i32);
                    }
                    row0[vlen..].fill(-1);
                }
                for j in 0..k {
                    let row = r * k + j;
                    let pos = anchor_pos + (j as i32);
                    self.h_all_ids[row] = if j == 0 { anchor } else { DSPARK_NOISE_TOKEN_ID };
                    self.h_positions[row] = pos;
                    let blk_i = (pos as usize) / KV_BLOCK_SIZE;
                    let blk_o = (pos as usize) % KV_BLOCK_SIZE;
                    let bid = if blk_i < bt.len() { bt[blk_i] } else { 0 };
                    self.h_swa_slots[row] = if bid > 0 {
                        bid * (KV_BLOCK_SIZE as i32) + (blk_o as i32)
                    } else {
                        0
                    };
                    self.h_ori_len[row] = visible_len;
                    if j > 0 {
                        let idx_base = row * DSPARK_ORI_TOPK;
                        self.h_ori_idx
                            .as_mut_slice()
                            .copy_within(base0..base0 + DSPARK_ORI_TOPK, idx_base);
                    }
                }
            } else {
                // Padding / dummy request: safe null block 0
                self.h_anchors[r] = 1;
                self.h_seq_lens[r] = k as i32;
                self.h_swa_bt[r * MAX_GRAPH_BT_COLS] = 0;
                let base0 = (r * k) * DSPARK_ORI_TOPK;
                {
                    let row0 = &mut self.h_ori_idx.as_mut_slice()[base0..base0 + DSPARK_ORI_TOPK];
                    for v in 0..k {
                        row0[v] = v as i32;
                    }
                    row0[k..].fill(-1);
                }
                for j in 0..k {
                    let row = r * k + j;
                    self.h_all_ids[row] = if j == 0 { 1 } else { DSPARK_NOISE_TOKEN_ID };
                    self.h_positions[row] = j as i32;
                    self.h_swa_slots[row] = 0;
                    self.h_ori_len[row] = k as i32;
                    if j > 0 {
                        let idx_base = row * DSPARK_ORI_TOPK;
                        self.h_ori_idx
                            .as_mut_slice()
                            .copy_within(base0..base0 + DSPARK_ORI_TOPK, idx_base);
                    }
                }
            }
        }

        // Extract TP rank's SP slice of `h_all_ids`
        for i in 0..self.t_local_ep {
            let g = tp_rank * self.t_local_ep + i;
            self.h_ids_sp[i] = if g < self.t_tot {
                self.h_all_ids[g]
            } else {
                DSPARK_NOISE_TOKEN_ID
            };
        }

        self.input_ids_sp.buf.copy_from_host_async(&self.h_ids_sp, stream)?;
        self.positions.buf.copy_from_host_async(&self.h_positions, stream)?;
        self.swa_slots.buf.copy_from_host_async(&self.h_swa_slots, stream)?;
        self.swa_bt.buf.copy_from_host_async(&self.h_swa_bt, stream)?;
        self.seq_lens.buf.copy_from_host_async(&self.h_seq_lens, stream)?;
        self.ori_sparse_idx.buf.copy_from_host_async(&self.h_ori_idx, stream)?;
        self.ori_topk_len.buf.copy_from_host_async(&self.h_ori_len, stream)?;
        self.anchor_tokens.buf.copy_from_host_async(&self.h_anchors, stream)?;

        Ok(max_seq_len.max(1) as i64)
    }
}

pub(crate) struct DsparkGraphManager {
    pub bufs: HashMap<DsparkGraphKey, DsparkGraphBufs>,
    pub graphs: HashMap<DsparkGraphKey, AclGraph>,
    pub workspace_gen: u64,
    pub h_ctx_pos: Option<PinnedBuf<i32>>,
    pub h_ctx_slots: Option<PinnedBuf<i32>>,
}

impl DsparkGraphManager {
    pub fn new() -> Self {
        Self {
            bufs: HashMap::new(),
            graphs: HashMap::new(),
            workspace_gen: 0,
            h_ctx_pos: None,
            h_ctx_slots: None,
        }
    }
}

/// Capturable 3-layer DSpark parallel draft + K-step vocab-parallel Markov head (`AclGraph` body!).
/// ZERO host calls, ZERO D2H syncs between Markov steps!
#[allow(clippy::too_many_arguments)]
fn run_dspark_draft_graph_body(
    _rank: usize,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    dspark_ep_comm: &HcclHandle,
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
    let mut swa_neg_sin = ctx.arena_alloc(&[tt, 1, 1, 64], DType::F32)?;
    ops::neg(ctx, &swa_sin, &mut swa_neg_sin)?;

    // 1. Sequence-Parallel Embedding (`dspark.embed` or tied backbone `weights.embed`) -> `[tl, 4, 5120]` + `pre_mix_sp`
    let mut emb_sp = ctx.arena_alloc(&[tl, h], DType::BF16)?;
    let dspark_embed = dspark.embed.as_ref().unwrap_or(&weights.embed);
    ops::embedding(ctx, dspark_embed, &gbuf.input_ids_sp, &mut emb_sp)?;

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
    let mut attn_out = ctx.arena_alloc(&[tt, n_local_heads, head_dim], DType::BF16)?;
    let mut o_a_3d = ctx.arena_alloc(&[tt, n_local_groups, tc.o_lora_rank as i64], DType::BF16)?;

    let loop_mark = ctx.arena_mark();
    let mut x_norm_ready = false;

    // 2. Run all 3 DSpark BF16 SWA-only layers (with fused mHC+norm, fused KV norm+RoPE+scatter, and overlapped mhc_pre!)
    for (stage, layer) in dspark.layers.iter().enumerate() {
        ctx.arena_reset_to(loop_mark);

        // 2a. Attention input collapse + RMSNorm (only on stage 0; stages 1..2 already produced by prev FFN fused post!)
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
        let x_norm = x_norm_pad.borrowed_view(&[tt, h]);

        // 2b. Overlapped SWA KV (`wkv -> dsv41_fused_kv_norm_rope_scatter`) & BF16 Q
        ctx.fork_aux()?;
        ctx.with_aux_stream(|ac| {
            ops::matmul(ac, &x_norm, &layer.wkv_nz, &mut kv_raw)?;
            ops::dsv41_fused_kv_norm_rope_scatter(
                ac,
                &kv_raw,
                &layer.kv_norm,
                &swa_cos,
                &swa_sin,
                &gbuf.swa_slots,
                &mut kv.dspark_kv[stage],
                eps as f32,
            )
        })?;

        ops::matmul(ctx, &x_norm, &layer.wq_a_nz, &mut q_a)?;
        ops::rms_norm(ctx, &q_a, &layer.q_norm, eps, &mut q_a_norm, &mut rstd_qa)?;
        ops::matmul(ctx, &q_a_norm, &layer.wq_b_nz, &mut q_flat)?;
        // DeepSeek-V4.1 DSpark shares DeepseekV41Attention (NO post-wq_b Q RMSNorm)!
        let mut q_3d = q_flat.borrowed_view(&[tt, n_local_heads, head_dim]);
        apply_partial_rope_inplace(ctx, &mut q_3d, &swa_cos, &swa_sin, head_dim - 64)?;
        ctx.join_aux()?;

        // Overlap Attention `mhc_pre_sinkhorn_v2` on `aux_stream` concurrently with SMLA + InvRoPE + wo_a + wo_b + TP_RS!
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

        // 2e+2f. Join Attention `mhc_pre_sinkhorn_v2`, then fused Attn mhc_post + FFN collapse + FFN norm!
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
            None,
            eps as f32,
        )?;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);

        // Attention has joined and all live inputs precede loop_mark.
        ctx.arena_reset_to(loop_mark);
        run_dspark_moe_ep_zerosync(
            ctx,
            &x_norm_sp,
            layer,
            dspark_ep_comm,
            tc.dspark_n_routed_experts as i64,
            tc.dspark_num_experts_per_tok as i64,
            tc.routed_scaling_factor as f32,
            tc.swiglu_limit,
            (mode.dp_size() == 1 && mode.dspark_ep_size() == tp_size).then_some(tt),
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

        // 2g. Fused FFN mhc_post + next stage attn collapse + norm (or final `dspark.norm` on last stage!)
        let next_gamma = if stage + 1 < dspark.layers.len() {
            &dspark.layers[stage + 1].attn_norm
        } else {
            &dspark.norm
        };
        ops::dsv41_fused_mhc_post_collapse_norm(
            ctx,
            &hidden_sp,
            &h_res_sp,
            &ffn_out_sp,
            &h_post_sp,
            &next_pre_sp,
            next_gamma,
            &mut hidden_next_sp,
            &mut x_norm_sp,
            None,
            eps as f32,
        )?;
        x_norm_ready = true;
        std::mem::swap(&mut hidden_sp, &mut hidden_next_sp);
        std::mem::swap(&mut pre_mix_sp, &mut next_pre_sp);
    }

    // 3. Final Delayed mHC Collapse + DSpark Norm already produced in `x_norm_sp` by last stage's fused mHC post!
    ctx.arena_reset_to(loop_mark);
    let y_norm_pad = ctx.arena_alloc(&[t_dp_pad, h], DType::BF16)?;
    tp_comm.all_gather(
        x_norm_sp.buf.ptr,
        y_norm_pad.buf.ptr,
        (tl * h) as u64,
        DType::BF16,
        ctx.stream,
    )?;
    let y_norm = y_norm_pad.borrowed_view(&[tt, h]);

    // 4. Base Vocab-Parallel LM Head `[tt, vocab/TP]` + K-step Sequential Markov Chain (ZERO D2H syncs!)
    let v_len = weights.vocab_shard_len as i64;
    let mut base_logits_bf16 = ctx.arena_alloc(&[tt, v_len], DType::BF16)?;
    let dspark_head = dspark.head_nz.as_ref().unwrap_or(&weights.head_nz);
    ops::matmul(ctx, &y_norm, dspark_head, &mut base_logits_bf16)?;

    let prev_tok = ctx.arena_alloc(&[bc], DType::I32)?;
    ops::inplace_copy_acl(ctx, &prev_tok.to_acl()?, &gbuf.anchor_tokens.to_acl()?)?;

    let m_rank = tc.dspark_markov_rank as i64; // 256
    let mut m_emb = ctx.arena_alloc(&[bc, m_rank], DType::BF16)?;
    let mut m_bias = ctx.arena_alloc(&[bc, v_len], DType::BF16)?;
    let mut local_val_1d = ctx.arena_alloc(&[bc], DType::F32)?;
    let mut global_idx_i32 = ctx.arena_alloc(&[bc], DType::I32)?;
    let vals_tp_b = ctx.arena_alloc(&[tp_size as i64, bc], DType::F32)?;
    let ids_tp_b = ctx.arena_alloc(&[tp_size as i64, bc], DType::I32)?;
    let mut best_val_1b = ctx.arena_alloc(&[1, bc], DType::F32)?;
    let mut best_rank_1b = ctx.arena_alloc(&[1, bc], DType::I64)?;
    let mut best_id_1b = ctx.arena_alloc(&[1, bc], DType::I32)?;

    for j in 0..k_draft {
        ops::embedding(ctx, &dspark.markov_embed, &prev_tok, &mut m_emb)?;
        ops::matmul(ctx, &m_emb, &dspark.markov_head_nz, &mut m_bias)?;
        ops::dsv41_fused_markov_local_argmax(
            ctx,
            &base_logits_bf16,
            &m_bias,
            &mut local_val_1d,
            &mut global_idx_i32,
            k_draft,
            j,
            weights.vocab_shard_start,
        )?;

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
    local_rank: usize,
    global_rank: usize,
    b_cap: usize,
    k_draft: usize,
    force_graph_capture: bool,
    cfg: &ModelConfig,
    mode: ParallelPlan,
    ctx: &mut DeviceCtx,
    weights: &RankWeights,
    rope: &RopeTables,
    kv: &mut KvCachePool,
    dspark_ep_comm: &HcclHandle,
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
    let tp_rank = mode.tp_rank_of(global_rank);
    let n_local_heads = (tc.num_attention_heads / tp_size) as i64;
    let head_dim = tc.head_dim as i64;
    let eps = tc.rms_norm_eps;

    // 1. Eagerly commit accepted target context KV & accepted even C2 carries (on eager arena, < 0.3 ms!)
    ctx.set_use_graph_arena(false);
    ctx.arena_reset_to(0);
    ctx.reset_eager_pinned();
    if !req.is_dummy && !req.c2_carry_commits.is_empty() {
        if let (Some(skv), Some(sg)) = (last_c2_step_kv, last_c2_step_gate) {
            commit_accepted_c2_carries(ctx, skv, sg, &req.c2_carry_commits, kv)?;
        }
    }
    if req.commit_ctx && !req.is_dummy && !req.ctx_positions.is_empty() {
        if let Some(main_x) = last_ctx_hidden {
            let n_ctx = req.ctx_positions.len();
            let t_ctx = n_ctx as i64;
            let main_x_view = main_x.borrowed_view(&[t_ctx, tc.hidden_size as i64]);
            let need_realloc = dspark_mgr
                .h_ctx_pos
                .as_ref()
                .map(|b| b.len() < n_ctx)
                .unwrap_or(true);
            if need_realloc {
                let cap = n_ctx.max(256).next_power_of_two();
                dspark_mgr.h_ctx_pos = Some(PinnedBuf::alloc_zeroed(cap)?);
                dspark_mgr.h_ctx_slots = Some(PinnedBuf::alloc_zeroed(cap)?);
            }
            let h_pos = dspark_mgr.h_ctx_pos.as_mut().unwrap();
            let h_sl = dspark_mgr.h_ctx_slots.as_mut().unwrap();
            h_pos[..n_ctx].copy_from_slice(&req.ctx_positions);
            h_sl[..n_ctx].copy_from_slice(&req.ctx_swa_slots);
            let pos_dev = ctx.arena_alloc(&[t_ctx], DType::I32)?;
            let slots_dev = ctx.arena_alloc(&[t_ctx, 1], DType::I32)?;
            pos_dev.buf.copy_from_host_async(&h_pos[..n_ctx], ctx.stream)?;
            slots_dev.buf.copy_from_host_async(&h_sl[..n_ctx], ctx.stream)?;
            store_dspark_context_kv(ctx, dspark, rope, kv, &main_x_view, &pos_dev, &slots_dev, eps)?;
        }
    }

    // 2. Ensure persistent DSpark graph buffers exist for `(b_cap, k_draft)`
    let key = DsparkGraphKey { b_cap, k_draft };
    if !dspark_mgr.bufs.contains_key(&key) {
        let b = DsparkGraphBufs::new(ctx, b_cap, k_draft, tp_size)?;
        dspark_mgr.bufs.insert(key, b);
    }

    let my_need = !dspark_mgr.graphs.contains_key(&key);
    {
        let mut f = sync.graph_capture_flags.lock().unwrap();
        f[local_rank] = my_need;
    }
    sync.barrier_all.wait();
    let any_need = force_graph_capture || sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
    sync.barrier_all.wait();

    let gbuf = dspark_mgr.bufs.get_mut(&key).unwrap();
    let max_ori_sl = gbuf.upload_inputs(req, tp_rank, tc.sliding_window as i32, ctx.stream)?;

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
        if tp_rank == 0 {
            gbuf.draft_tokens_out
                .buf
                .copy_to_host_async(&mut gbuf.h_draft_out, ctx.stream)?;
        }
        ctx.sync()?;
    } else {
        // Phase A: eager warmup run (also produces real draft tokens for this step!)
        ctx.arena_reset_to(0);
        run_dspark_draft_graph_body(
            global_rank, cfg, mode, ctx, weights, rope, kv, dspark_ep_comm, tp_comm, gbuf,
        )?;
        ctx.sync()?;

        // Check workspace growth across all local ranks
        let ws_grew = dspark_mgr.workspace_gen != ctx.workspace_gen;
        if ws_grew {
            dspark_mgr.graphs.clear();
            dspark_mgr.workspace_gen = ctx.workspace_gen;
        }
        {
            let mut f = sync.graph_capture_flags.lock().unwrap();
            f[local_rank] = ws_grew;
        }
        sync.barrier_all.wait();
        let any_ws_grew = sync.graph_capture_flags.lock().unwrap().iter().any(|&v| v);
        sync.barrier_all.wait();

        // Save real output into pinned `h_draft_out` before dummy capture overwrites `draft_tokens_out`
        gbuf.draft_tokens_out
            .buf
            .copy_to_host(&mut gbuf.h_draft_out)?;

        if !any_ws_grew {
            // Capture using null block 0 so real KV blocks are untouched!
            let dummy_req = DsparkProposeBatch::dummy(k_draft);
            let dummy_max =
                gbuf.upload_inputs(&dummy_req, tp_rank, tc.sliding_window as i32, ctx.stream)?;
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
                    global_rank, cfg, mode, c, weights, rope, kv, dspark_ep_comm, tp_comm, gbuf,
                )
            });
            ctx.set_use_graph_arena(false);
            match captured {
                Ok(g) => {
                    dspark_mgr.graphs.insert(key, g);
                    if global_rank == 0 {
                        tracing::info!(
                            "Captured DSpark 3-layer + Markov AclGraph {key:?} in {:.1}ms (cached={})",
                            t_cap.elapsed().as_secs_f64() * 1000.0,
                            dspark_mgr.graphs.len()
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!("rank {global_rank} DSpark AclGraph capture failed (continuing eager): {e:#}");
                }
            }
        }
    }

    // 5. Read back ONLY `[k_draft * b_cap]` I32s from already-synced pinned `h_draft_out` on `tp_rank == 0`!
    if tp_rank == 0 {
        let flat = gbuf.h_draft_out.as_slice();
        let b_real = if req.is_dummy { 0 } else { req.anchor_tokens.len().min(b_cap) };
        let mut out = vec![vec![0i32; k_draft]; b_real];
        for r in 0..b_real {
            for j in 0..k_draft {
                out[r][j] = flat[j * b_cap + r];
            }
        }
        let mut g = sync.dspark_draft_results.lock().unwrap();
        g[mode.dp_rank_of(global_rank)] = Some(out);
    }

    Ok(())
}

#[cfg(test)]
mod address_tests {
    use super::*;

    fn batch() -> DsparkProposeBatch {
        let mut b = DsparkProposeBatch::dummy(5);
        b.is_dummy = false;
        b.anchor_positions[0] = 125;
        b.swa_block_tables[0] = vec![1, 7];
        b
    }

    fn check(b: &DsparkProposeBatch) -> Result<()> {
        b.validate_addresses(5, 8, 4096, 128, 8, 2)
    }

    #[test]
    fn draft_checks_both_sides_of_a_block_boundary() {
        let mut b = batch();
        check(&b).unwrap();
        b.swa_block_tables[0].pop();
        assert!(check(&b).is_err());
        b.swa_block_tables[0].push(8);
        assert!(check(&b).is_err());
        b.swa_block_tables[0] = vec![-1, 2];
        assert!(check(&b).is_err());
        b.swa_block_tables[0] = vec![0, 0];
        check(&b).unwrap();
        b.anchor_positions[0] = -1;
        assert!(check(&b).is_err());
        b.anchor_positions.clear();
        assert!(check(&b).is_err());
    }

    #[test]
    fn only_resident_window_and_draft_need_blocks() {
        let mut b = batch();
        b.anchor_positions[0] = 256;
        b.swa_block_tables[0] = vec![-1, 2, 4];
        check(&b).unwrap();
        b.anchor_positions[0] = 255;
        assert!(check(&b).is_err());
        b.anchor_positions[0] = 4092;
        b.swa_block_tables[0] = vec![1; 33];
        assert!(check(&b).is_err());
        b.anchor_positions[0] = 4091;
        check(&b).unwrap();
    }

    #[test]
    fn saved_target_rows_bound_context_and_carry_reads() {
        let mut b = batch();
        b.commit_ctx = true;
        b.ctx_positions = vec![123, 124, 125];
        b.ctx_swa_slots = vec![0, 0, 0];
        assert!(check(&b).is_err());
        b.commit_ctx = false;
        b.c2_carry_commits = vec![(2, 1)];
        assert!(check(&b).is_err());
        b.validate_addresses(5, 8, 4096, 128, 8, 0).unwrap();
        b.c2_carry_commits = vec![(1, 0)];
        check(&b).unwrap();
    }

    #[test]
    fn draft_commit_respects_pool_and_carry_limits() {
        let mut b = batch();
        b.commit_ctx = true;
        b.ctx_positions = vec![124, 125];
        b.ctx_swa_slots = vec![(8 * KV_BLOCK_SIZE - 1) as i32, 0];
        b.c2_carry_commits = vec![(1, 7)];
        check(&b).unwrap();
        b.c2_carry_commits = vec![(1, 8)];
        assert!(check(&b).is_err());
        b.c2_carry_commits = vec![(2, 0)];
        assert!(check(&b).is_err());
        b.c2_carry_commits.clear();
        b.ctx_swa_slots[0] += 1;
        assert!(check(&b).is_err());
        b.ctx_swa_slots.pop();
        assert!(check(&b).is_err());
        check(&DsparkProposeBatch::dummy(5)).unwrap();
    }
}
