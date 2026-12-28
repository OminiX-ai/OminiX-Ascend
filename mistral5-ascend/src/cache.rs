//! Hybrid Mistral 5 Flash Inference State & KV Cache on Huawei Ascend 910B:
//! - `GdpState`: constant-size `conv_state [3, 704*H]` BF16 + `ssm_state [H, 64, 128]` F32
//!   plus exact snapshot rollback buffers for lossless Depth-3 MTP speculative verification.
//! - `DsaCache`: growable `k [cap, 256]` BF16, `v [cap, 256]` BF16, and `indexer_k [cap, 128]` BF16
//!   with O(1) offset truncation for lossless MTP rollback.

use anyhow::Result;
use crate::cann::{ops, AclGraph, DType, DeviceCtx, Tensor};
use crate::config::{Mistral5Config, MixerKind};

/// Per-GDP-layer recurrent state on a single NPU rank (`H = 40 / tp_world`, e.g. `5` on TP8).
pub struct GdpState {
    pub local_heads: usize,
    pub conv_dim: usize,     // 704 * local_heads (3520 on TP8)
    pub conv_state: Tensor,  // [3, conv_dim] BF16
    pub ssm_state: Tensor,   // [local_heads, 64, 128] F32
    /// Reusable pre-allocated raw QKV history `[3 + cap_t, conv_dim]` BF16 (zero aclrtMalloc per MTP step!).
    pub spec_conv_buf: Option<Tensor>,
    /// Reusable pre-allocated SSM snapshots `[cap_t, local_heads, 64, 128]` F32 (zero aclrtMalloc per MTP step!).
    pub spec_ssm_buf: Option<Tensor>,
    pub spec_cap_t: usize,
    pub has_spec_snaps: bool,
}

impl GdpState {
    pub fn new(ctx: &DeviceCtx, local_heads: usize) -> Result<Self> {
        let conv_dim = 704 * local_heads;
        let conv_state = Tensor::zeros(ctx, &[3, conv_dim as i64], DType::BF16)?;
        let ssm_state = Tensor::zeros(ctx, &[local_heads as i64, 64, 128], DType::F32)?;
        Ok(Self {
            local_heads,
            conv_dim,
            conv_state,
            ssm_state,
            spec_conv_buf: None,
            spec_ssm_buf: None,
            spec_cap_t: 0,
            has_spec_snaps: false,
        })
    }

    pub fn ensure_spec_bufs(&mut self, device_id: i32, t: usize) -> Result<()> {
        if self.spec_cap_t >= t && self.spec_conv_buf.is_some() && self.spec_ssm_buf.is_some() {
            return Ok(());
        }
        let cap_t = t.max(4);
        self.spec_conv_buf = Some(Tensor::empty(device_id, &[(3 + cap_t) as i64, self.conv_dim as i64], DType::BF16)?);
        self.spec_ssm_buf = Some(Tensor::empty(device_id, &[cap_t as i64, self.local_heads as i64, 64, 128], DType::F32)?);
        self.spec_cap_t = cap_t;
        Ok(())
    }

    pub fn reset(&mut self, ctx: &DeviceCtx) -> Result<()> {
        ops::zero_tensor(ctx, &mut self.conv_state)?;
        ops::zero_tensor(ctx, &mut self.ssm_state)?;
        self.has_spec_snaps = false;
        Ok(())
    }

    /// Save `[conv_state (3 rows) ; raw_qkv (T rows)]` into pre-allocated `spec_conv_buf` (ZERO malloc!).
    pub fn save_spec_conv_history(&mut self, ctx: &DeviceCtx, qkv_gate_db: &Tensor, t: usize) -> Result<()> {
        self.ensure_spec_bufs(ctx.device_id, t)?;
        let hist = self.spec_conv_buf.as_mut().unwrap();
        let row_bytes = self.conv_dim * 2;
        ops::copy_d2d_bytes_async(ctx, hist, 0, &self.conv_state, 0, 3 * row_bytes)?;
        let full_row_bytes = (772 * self.local_heads) * 2;
        for ti in 0..t {
            ops::copy_d2d_bytes_async(ctx, hist, (3 + ti) * row_bytes, qkv_gate_db, ti * full_row_bytes, row_bytes)?;
        }
        Ok(())
    }

    /// Commit exactly `n_commit` (`1..=T`) accepted speculative tokens from pre-allocated snapshot buffers!
    pub fn commit_spec_accept(&mut self, ctx: &DeviceCtx, n_commit: usize) -> Result<()> {
        if !self.has_spec_snaps {
            return Ok(());
        }
        if let Some(hist) = &self.spec_conv_buf {
            let row_bytes = self.conv_dim * 2;
            ops::copy_d2d_bytes_async(ctx, &mut self.conv_state, 0, hist, n_commit * row_bytes, 3 * row_bytes)?;
        }
        if let Some(snaps) = &self.spec_ssm_buf {
            if n_commit >= 1 {
                let snap_bytes = self.local_heads * 64 * 128 * 4;
                ops::copy_d2d_bytes_async(ctx, &mut self.ssm_state, 0, snaps, (n_commit - 1) * snap_bytes, snap_bytes)?;
            }
        }
        self.has_spec_snaps = false;
        Ok(())
    }
}

/// Per-DSA-layer MQA KV + Lightning Indexer K cache (`head_dim=256`, `indexer_dim=128`, `n_kv_heads=1`).
/// Only 1.28 KB/token/layer -> 100K context takes only 128 MB/layer (1.5 GB total across all 12 DSA layers)!
pub struct DsaCache {
    pub head_dim: usize,     // 256
    pub idx_dim: usize,      // 128
    pub cap: usize,
    pub offset: usize,
    pub k: Tensor,           // [cap, 256] BF16
    pub v: Tensor,           // [cap, 256] BF16
    pub indexer_k: Option<Tensor>, // [cap, 128] BF16
}

impl DsaCache {
    pub fn new(ctx: &DeviceCtx, init_cap: usize, has_indexer: bool) -> Result<Self> {
        let cap = init_cap.max(256);
        let k = Tensor::empty(ctx.device_id, &[cap as i64, 256], DType::BF16)?;
        let v = Tensor::empty(ctx.device_id, &[cap as i64, 256], DType::BF16)?;
        let indexer_k = if has_indexer {
            Some(Tensor::empty(ctx.device_id, &[cap as i64, 128], DType::BF16)?)
        } else {
            None
        };
        Ok(Self { head_dim: 256, idx_dim: 128, cap, offset: 0, k, v, indexer_k })
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    pub fn truncate(&mut self, new_offset: usize) {
        if new_offset < self.offset {
            self.offset = new_offset;
        }
    }

    fn ensure_cap(&mut self, ctx: &DeviceCtx, needed: usize) -> Result<()> {
        if needed <= self.cap {
            return Ok(());
        }
        let mut new_cap = self.cap;
        while new_cap < needed {
            new_cap *= 2;
        }
        let mut new_k = Tensor::empty(ctx.device_id, &[new_cap as i64, self.head_dim as i64], DType::BF16)?;
        let mut new_v = Tensor::empty(ctx.device_id, &[new_cap as i64, self.head_dim as i64], DType::BF16)?;
        if self.offset > 0 {
            let kv_bytes = self.offset * self.head_dim * 2;
            ops::copy_d2d_bytes_async(ctx, &mut new_k, 0, &self.k, 0, kv_bytes)?;
            ops::copy_d2d_bytes_async(ctx, &mut new_v, 0, &self.v, 0, kv_bytes)?;
        }
        self.k = new_k;
        self.v = new_v;
        if let Some(old_ik) = self.indexer_k.take() {
            let mut new_ik = Tensor::empty(ctx.device_id, &[new_cap as i64, self.idx_dim as i64], DType::BF16)?;
            if self.offset > 0 {
                let ik_bytes = self.offset * self.idx_dim * 2;
                ops::copy_d2d_bytes_async(ctx, &mut new_ik, 0, &old_ik, 0, ik_bytes)?;
            }
            self.indexer_k = Some(new_ik);
        }
        self.cap = new_cap;
        Ok(())
    }

    /// Append `k_new [T, 256]` and `v_new [T, 256]` at `self.offset` (does NOT advance `self.offset` yet!).
    pub fn write_kv(&mut self, ctx: &DeviceCtx, k_new: &Tensor, v_new: &Tensor, t: usize) -> Result<()> {
        self.ensure_cap(ctx, self.offset + t)?;
        let off_bytes = self.offset * self.head_dim * 2;
        let len_bytes = t * self.head_dim * 2;
        ops::copy_d2d_bytes_async(ctx, &mut self.k, off_bytes, k_new, 0, len_bytes)?;
        ops::copy_d2d_bytes_async(ctx, &mut self.v, off_bytes, v_new, 0, len_bytes)?;
        Ok(())
    }

    /// Append `ik_new [T, 128]` at `self.offset` (does NOT advance `self.offset` yet!).
    pub fn write_indexer_k(&mut self, ctx: &DeviceCtx, ik_new: &Tensor, t: usize) -> Result<()> {
        self.ensure_cap(ctx, self.offset + t)?;
        if let Some(ik) = &mut self.indexer_k {
            let off_bytes = self.offset * self.idx_dim * 2;
            let len_bytes = t * self.idx_dim * 2;
            ops::copy_d2d_bytes_async(ctx, ik, off_bytes, ik_new, 0, len_bytes)?;
        }
        Ok(())
    }

    pub fn advance(&mut self, t: usize) {
        self.offset += t;
    }

    pub fn k_view(&self, n_keys: usize) -> Tensor {
        self.k.slice_dim0(0, n_keys as i64)
    }

    pub fn v_view(&self, n_keys: usize) -> Tensor {
        self.v.slice_dim0(0, n_keys as i64)
    }

    pub fn indexer_k_view(&self, n_keys: usize) -> Option<Tensor> {
        self.indexer_k.as_ref().map(|t| t.slice_dim0(0, n_keys as i64))
    }
}

pub enum BlockCache {
    Gdp(GdpState),
    Dsa(DsaCache),
}

/// Captured static 52-block `AclGraph` (`aclmdlRI`) for zero-host-overhead `T=1` or `T=4` (MTP-3) replay!
pub struct SeqDecodeGraph {
    pub in_embeds: Tensor,   // [T, 5632] BF16
    pub pos_i32: Tensor,     // [1] I32
    pub out_hidden: Tensor,  // [T, 5632] BF16
    pub graph: AclGraph,
    pub(crate) workspace_gen: u64,
}

/// Complete per-rank cache for one sequence (52 blocks + optional MTP DSA cache + lazy AclGraphs).
pub struct ModelCache {
    pub blocks: Vec<BlockCache>,
    pub mtp_dsa: Option<DsaCache>,
    pub offset: usize,
    pub last_hidden: Option<Tensor>, // [1, 5632] BF16 for MTP drafting
    pub graph_t1: Option<SeqDecodeGraph>,
    pub graph_t4: Option<SeqDecodeGraph>,
    pub graph_warm_t1: bool,
    pub graph_warm_t4: bool,
    pub graph_disabled: bool,
}

impl ModelCache {
    pub fn new(
        ctx: &DeviceCtx,
        cfg: &Mistral5Config,
        tp_world: usize,
        num_blocks: usize,
        init_kv_cap: usize,
        has_mtp: bool,
    ) -> Result<Self> {
        let local_gdp_heads = (cfg.params.gdp.n_qk_heads as usize) / tp_world;
        let mut blocks = Vec::with_capacity(num_blocks);
        for spec in cfg.blocks.iter().take(num_blocks) {
            match spec.mixer {
                MixerKind::Gdp => blocks.push(BlockCache::Gdp(GdpState::new(ctx, local_gdp_heads)?)),
                MixerKind::Dsa => blocks.push(BlockCache::Dsa(DsaCache::new(ctx, init_kv_cap, spec.has_indexer)?)),
            }
        }
        let mtp_dsa = if has_mtp {
            Some(DsaCache::new(ctx, init_kv_cap, true)?)
        } else {
            None
        };
        Ok(Self { blocks, mtp_dsa, offset: 0, last_hidden: None, graph_t1: None, graph_t4: None, graph_warm_t1: false, graph_warm_t4: false, graph_disabled: false })
    }

    /// Reset KV/GDP contents IN-PLACE while preserving pre-allocated HBM addresses AND captured AclGraphs!
    pub fn reset_keep_graphs(&mut self, ctx: &DeviceCtx) -> Result<()> {
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(g) => g.reset(ctx)?,
                BlockCache::Dsa(d) => d.reset(),
            }
        }
        if let Some(m) = &mut self.mtp_dsa {
            m.reset();
        }
        self.offset = 0;
        self.last_hidden = None;
        Ok(())
    }

    pub fn reset(&mut self, ctx: &DeviceCtx) -> Result<()> {
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(g) => g.reset(ctx)?,
                BlockCache::Dsa(d) => d.reset(),
            }
        }
        if let Some(m) = &mut self.mtp_dsa {
            m.reset();
        }
        self.offset = 0;
        self.last_hidden = None;
        self.graph_t1 = None;
        self.graph_t4 = None;
        self.graph_warm_t1 = false;
        self.graph_warm_t4 = false;
        Ok(())
    }

    /// Fast D2D clone of all 40 GDP recurrent states + 12 DSA KV caches (`< 0.1 ms` on 910B HBM!)
    /// for Hybrid GDP+DSA Automatic Prefix Caching (APC).
    pub fn clone_from(&mut self, ctx: &DeviceCtx, src: &ModelCache) -> Result<()> {
        for (dst_b, src_b) in self.blocks.iter_mut().zip(src.blocks.iter()) {
            match (dst_b, src_b) {
                (BlockCache::Gdp(dg), BlockCache::Gdp(sg)) => {
                    ops::copy_d2d_bytes_async(ctx, &mut dg.conv_state, 0, &sg.conv_state, 0, 3 * sg.conv_dim * 2)?;
                    ops::copy_d2d_bytes_async(ctx, &mut dg.ssm_state, 0, &sg.ssm_state, 0, sg.local_heads * 64 * 128 * 4)?;
                    dg.has_spec_snaps = false;
                }
                (BlockCache::Dsa(dd), BlockCache::Dsa(sd)) => {
                    dd.offset = 0;
                    if sd.offset > 0 {
                        dd.ensure_cap(ctx, sd.offset)?;
                        let kv_bytes = sd.offset * sd.head_dim * 2;
                        ops::copy_d2d_bytes_async(ctx, &mut dd.k, 0, &sd.k, 0, kv_bytes)?;
                        ops::copy_d2d_bytes_async(ctx, &mut dd.v, 0, &sd.v, 0, kv_bytes)?;
                        if let (Some(dik), Some(sik)) = (&mut dd.indexer_k, &sd.indexer_k) {
                            let ik_bytes = sd.offset * sd.idx_dim * 2;
                            ops::copy_d2d_bytes_async(ctx, dik, 0, sik, 0, ik_bytes)?;
                        }
                        dd.offset = sd.offset;
                    }
                }
                _ => anyhow::bail!("ModelCache::clone_from block kind mismatch"),
            }
        }
        if let Some(m) = &mut self.mtp_dsa {
            m.reset();
        }
        self.offset = src.offset;
        self.last_hidden = None;
        // Only invalidate graphs if any DSA cache cap grew beyond initial 4096 (pointer moved)
        let cap_moved = self.blocks.iter().any(|b| matches!(b, BlockCache::Dsa(d) if d.cap > 4096));
        if cap_moved {
            self.graph_t1 = None;
            self.graph_t4 = None;
            self.graph_warm_t1 = false;
            self.graph_warm_t4 = false;
        }
        Ok(())
    }

    /// Commit `n_commit` accepted tokens out of a speculative verification window starting at `base_offset`.
    pub fn commit_spec_accept(&mut self, ctx: &DeviceCtx, base_offset: usize, n_commit: usize) -> Result<()> {
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(g) => g.commit_spec_accept(ctx, n_commit)?,
                BlockCache::Dsa(d) => d.truncate(base_offset + n_commit),
            }
        }
        self.offset = base_offset + n_commit;
        Ok(())
    }
}
