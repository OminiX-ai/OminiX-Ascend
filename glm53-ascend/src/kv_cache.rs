//! Unified 128-token Paged MLA + IndexShare KV Cache Pool, Automatic Prefix Caching (APC),
//! and Native OASP HBM KV Pinning for GLM-5.3 (`GlmMoeDsaForCausalLM`).
//!
//! Per 128-token physical block across 78 target layers + 1 MTP layer:
//! - 79 MLA KV caches (`[num_blocks, 128, 1, 576]` BF16) = `79 * 144 KiB = 11,376 KiB`
//! - 22 IndexShare full-indexer layers (21 target + 1 MTP):
//!   - `index_k`: `[num_blocks, 128, 1, 128]` I8 (`16 KiB`)
//!   - `index_k_scale`: `[num_blocks, 128, 1]` F16 (`256 B`)
//!   = `22 * 16.25 KiB = 357.5 KiB`
//! - Total = `11.46 MiB` / 128-token block (`91.67 KiB/token`).

use crate::cann::{DType, DeviceCtx, Tensor};
use crate::config::Glm53Config;
use anyhow::{bail, Result};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

pub const KV_BLOCK_SIZE: usize = 128;

/// Per-NPU physical paged KV cache pool (`PA_BBND` / `PA_BSND` layout).
pub struct KvCachePool {
    pub block_size: usize,
    pub num_blocks: usize,
    /// 78 target MLA layers: each `[num_blocks, 128, 1, 512]` BF16 (`PA_BSND`, zero-copy for `SparseFlashAttention`)
    pub mla_kv_nope: Vec<Tensor>,
    /// 78 target MLA layers: each `[num_blocks, 128, 1, 64]` BF16 (`PA_BSND`)
    pub mla_kv_rope: Vec<Tensor>,
    /// 21 IndexShare full-indexer target layers: each `[num_blocks, 128, 1, 128]` I8 (`PA_BBND` for `QLI V3`)
    pub index_k: Vec<Tensor>,
    /// 21 IndexShare full-indexer target layers: each `[num_blocks, 128, 1]` F16
    pub index_k_scale: Vec<Tensor>,
    /// Optional Layer 78 MTP MLA KV cache (`[num_blocks, 128, 1, 512]` & `[num_blocks, 128, 1, 64]` BF16)
    pub mtp_kv_nope: Option<Tensor>,
    pub mtp_kv_rope: Option<Tensor>,
    /// Optional Layer 78 MTP Indexer K cache (`[num_blocks, 128, 1, 128]` I8) & scale F16
    pub mtp_index_k: Option<Tensor>,
    pub mtp_index_k_scale: Option<Tensor>,
}

impl KvCachePool {
    pub fn allocate(
        ctx: &DeviceCtx,
        cfg: &Glm53Config,
        num_blocks: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        let bs = KV_BLOCK_SIZE as i64;
        let nope_d = cfg.kv_lora_rank as i64; // 512
        let rope_d = cfg.qk_rope_head_dim as i64; // 64
        let ihd = cfg.index_head_dim as i64; // 128
        let n_idx = cfg.num_full_indexer_layers(); // 21

        let mut mla_kv_nope = Vec::with_capacity(cfg.num_hidden_layers);
        let mut mla_kv_rope = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            mla_kv_nope.push(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, nope_d], DType::BF16)?);
            mla_kv_rope.push(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, rope_d], DType::BF16)?);
        }
        let mut index_k = Vec::with_capacity(n_idx);
        let mut index_k_scale = Vec::with_capacity(n_idx);
        for _ in 0..n_idx {
            index_k.push(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, ihd], DType::I8)?);
            index_k_scale.push(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1], DType::F16)?);
        }

        let (mtp_kv_nope, mtp_kv_rope, mtp_index_k, mtp_index_k_scale) =
            if load_mtp && cfg.num_nextn_predict_layers > 0 {
                (
                    Some(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, nope_d], DType::BF16)?),
                    Some(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, rope_d], DType::BF16)?),
                    Some(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1, ihd], DType::I8)?),
                    Some(Tensor::zeros(ctx, &[num_blocks as i64, bs, 1], DType::F16)?),
                )
            } else {
                (None, None, None, None)
            };
        ctx.sync()?;

        Ok(Self {
            block_size: KV_BLOCK_SIZE,
            num_blocks,
            mla_kv_nope,
            mla_kv_rope,
            index_k,
            index_k_scale,
            mtp_kv_nope,
            mtp_kv_rope,
            mtp_index_k,
            mtp_index_k_scale,
        })
    }

    pub fn bytes_per_block(cfg: &Glm53Config, load_mtp: bool) -> usize {
        let has_mtp = load_mtp && cfg.num_nextn_predict_layers > 0;
        let mla_layers = cfg.num_hidden_layers + usize::from(has_mtp);
        let idx_layers = cfg.num_full_indexer_layers() + usize::from(has_mtp);
        mla_layers * KV_BLOCK_SIZE * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * 2
            + idx_layers * (KV_BLOCK_SIZE * cfg.index_head_dim + KV_BLOCK_SIZE * 2)
    }

    /// Compute recommended `num_blocks` given free HBM bytes (leaving `reserve_bytes` for activations/graph).
    pub fn recommend_blocks(cfg: &Glm53Config, free_bytes: usize, reserve_bytes: usize, load_mtp: bool) -> usize {
        let usable = free_bytes.saturating_sub(reserve_bytes);
        let bpb = Self::bytes_per_block(cfg, load_mtp);
        (usable / bpb).max(32)
    }
}

#[derive(Clone, Debug)]
struct BlockMeta {
    ref_count: usize,
    pin_ref_count: usize,
    hash: Option<u64>,
    in_free_queue: bool,
}

#[derive(Clone, Debug)]
struct PinnedPrefix {
    blocks: Vec<i32>,
    expires_at: Instant,
    seq: u64,
}

/// Content-hashed 128-token Automatic Prefix Cache (APC) + OASP HBM KV Pinning block manager
/// for one DP replica. Block 0 is permanently reserved as a safe scratch/dummy block.
pub struct PrefixBlockManager {
    pub block_size: usize, // 128
    pub total_blocks: usize,
    blocks: Vec<BlockMeta>,
    free_queue: VecDeque<i32>,
    free_count: usize,
    /// Content hash of a 128-token prefix block -> physical block ID
    apc_map: HashMap<u64, i32>,
    /// Active OASP KV-pinned prefixes (`ctx_id` -> pinned blocks + TTL)
    pins: HashMap<String, PinnedPrefix>,
    pin_order: VecDeque<(String, u64)>,
    pin_seq: u64,
    pinned_blocks: usize,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
}

impl PrefixBlockManager {
    pub fn new(total_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(total_blocks);
        // Block 0 reserved as dummy/scratch block for AclGraph padding rows
        blocks.push(BlockMeta {
            ref_count: 1,
            pin_ref_count: 0,
            hash: None,
            in_free_queue: false,
        });
        let usable = total_blocks.saturating_sub(1);
        let mut free_queue = VecDeque::with_capacity(usable);
        for id in 1..total_blocks {
            blocks.push(BlockMeta {
                ref_count: 0,
                pin_ref_count: 0,
                hash: None,
                in_free_queue: true,
            });
            free_queue.push_back(id as i32);
        }
        Self {
            block_size: KV_BLOCK_SIZE,
            total_blocks,
            blocks,
            free_queue,
            free_count: usable,
            apc_map: HashMap::new(),
            pins: HashMap::new(),
            pin_order: VecDeque::new(),
            pin_seq: 0,
            pinned_blocks: 0,
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
        }
    }

    pub fn usable_blocks(&self) -> usize {
        self.total_blocks.saturating_sub(1)
    }

    pub fn free_blocks(&self) -> usize {
        self.free_count
    }

    pub fn pinned_context_count(&self) -> usize {
        self.pins.len()
    }

    pub fn pinned_block_count(&self) -> usize {
        self.pinned_blocks
    }

    pub fn apc_block_count(&self) -> usize {
        self.apc_map.len()
    }

    #[inline]
    pub fn hash_128(parent_hash: u64, tokens: &[i32]) -> u64 {
        let mut h = parent_hash ^ 0xcbf29ce484222325u64;
        for &t in tokens {
            h ^= (t as u32) as u64;
            h = h.wrapping_mul(0x100000001b3u64);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccdu64);
        h ^= h >> 33;
        h
    }

    /// Read-only prefix hit probe (zero state mutation). Returns cached tokens (multiple of 128).
    pub fn probe_prefix_hit_tokens(&self, prompt_tokens: &[i32]) -> usize {
        if prompt_tokens.len() <= 1 {
            return 0;
        }
        let max_chunks = (prompt_tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut parent = 0u64;
        let mut matched = 0usize;
        for c in 0..max_chunks {
            let h = Self::hash_128(parent, &prompt_tokens[c * KV_BLOCK_SIZE..(c + 1) * KV_BLOCK_SIZE]);
            if self.apc_map.contains_key(&h) {
                matched += 1;
                parent = h;
            } else {
                break;
            }
        }
        matched * KV_BLOCK_SIZE
    }

    /// Pin all currently APC-cached 128-token blocks of `prompt_tokens` under `ctx_id` for `ttl`.
    /// Caps pinned residency at 75% of usable blocks so active decode keeps headroom.
    pub fn pin_prefix(
        &mut self,
        ctx_id: String,
        prompt_tokens: &[i32],
        ttl: Duration,
        now: Instant,
    ) -> (usize, usize) {
        self.expire_pins(now);
        self.unpin_ctx(&ctx_id);
        let max_chunks = prompt_tokens.len() / KV_BLOCK_SIZE;
        if max_chunks == 0 {
            return (0, 0);
        }
        let max_pinned = (self.usable_blocks() * 3) / 4;
        let mut out_blocks = Vec::new();
        let mut parent = 0u64;
        for c in 0..max_chunks {
            let h = Self::hash_128(parent, &prompt_tokens[c * KV_BLOCK_SIZE..(c + 1) * KV_BLOCK_SIZE]);
            let Some(&bid) = self.apc_map.get(&h) else {
                break;
            };
            let new_pin = usize::from(self.blocks[bid as usize].pin_ref_count == 0);
            if self.pinned_blocks + new_pin > max_pinned {
                break;
            }
            let m = &mut self.blocks[bid as usize];
            if m.ref_count == 0 {
                self.free_count = self.free_count.saturating_sub(1);
            }
            if m.pin_ref_count == 0 {
                self.pinned_blocks += 1;
            }
            m.ref_count += 1;
            m.pin_ref_count += 1;
            out_blocks.push(bid);
            parent = h;
        }
        if out_blocks.is_empty() {
            return (0, 0);
        }
        let n_blocks = out_blocks.len();
        self.pin_seq = self.pin_seq.wrapping_add(1);
        let seq = self.pin_seq;
        self.pins.insert(
            ctx_id.clone(),
            PinnedPrefix {
                blocks: out_blocks,
                expires_at: now + ttl,
                seq,
            },
        );
        self.pin_order.push_back((ctx_id, seq));
        (n_blocks * KV_BLOCK_SIZE, n_blocks)
    }

    fn release_pinned_entry(&mut self, entry: PinnedPrefix) {
        for &bid in &entry.blocks {
            if bid <= 0 {
                continue;
            }
            let m = &mut self.blocks[bid as usize];
            if m.pin_ref_count > 0 {
                m.pin_ref_count -= 1;
                if m.pin_ref_count == 0 {
                    self.pinned_blocks = self.pinned_blocks.saturating_sub(1);
                }
            }
        }
        self.free_sequence_blocks(&entry.blocks);
    }

    pub fn unpin_ctx(&mut self, ctx_id: &str) -> bool {
        if let Some(entry) = self.pins.remove(ctx_id) {
            self.release_pinned_entry(entry);
            true
        } else {
            false
        }
    }

    pub fn expire_pins(&mut self, now: Instant) -> usize {
        if self.pins.is_empty() {
            return 0;
        }
        let expired: Vec<String> = self
            .pins
            .iter()
            .filter_map(|(k, v)| if now >= v.expires_at { Some(k.clone()) } else { None })
            .collect();
        let n = expired.len();
        for cid in expired {
            self.unpin_ctx(&cid);
        }
        if self.pins.is_empty() {
            self.pin_order.clear();
        }
        n
    }

    pub fn evict_oldest_pin(&mut self) -> bool {
        while let Some((cid, seq)) = self.pin_order.pop_front() {
            if self.pins.get(&cid).is_some_and(|p| p.seq == seq) {
                return self.unpin_ctx(&cid);
            }
        }
        if let Some(cid) = self.pins.keys().next().cloned() {
            return self.unpin_ctx(&cid);
        }
        false
    }

    fn evict_apc_entry(&mut self, h: u64) {
        if let Some(bid) = self.apc_map.remove(&h) {
            if self.blocks[bid as usize].hash == Some(h) {
                self.blocks[bid as usize].hash = None;
            }
        }
    }

    pub fn alloc_block(&mut self) -> Result<i32> {
        loop {
            while let Some(bid) = self.free_queue.pop_front() {
                let m = &mut self.blocks[bid as usize];
                m.in_free_queue = false;
                if m.ref_count > 0 {
                    continue;
                }
                let old_h = m.hash.take();
                m.ref_count = 1;
                self.free_count = self.free_count.saturating_sub(1);
                if let Some(h) = old_h {
                    self.evict_apc_entry(h);
                }
                return Ok(bid);
            }
            if !self.evict_oldest_pin() {
                bail!("KV cache OOM: no free blocks (total={})", self.total_blocks);
            }
        }
    }

    /// Match longest 128-token prefix in APC, bump refcounts, and allocate fresh blocks for the suffix.
    /// Always leaves at least 1 suffix token to prefill so logits are generated.
    /// Returns `(matched_tokens, block_table)`.
    pub fn allocate_for_prompt(&mut self, prompt_tokens: &[i32]) -> Result<(usize, Vec<i32>)> {
        self.prefix_cache_queries += 1;
        let n_tok = prompt_tokens.len().max(1);
        let total_blocks_needed = (n_tok + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let max_cacheable_blocks = (n_tok.saturating_sub(1)) / KV_BLOCK_SIZE;

        let mut bt = Vec::with_capacity(total_blocks_needed);
        let mut parent = 0u64;
        let mut matched_blocks = 0usize;

        for c in 0..max_cacheable_blocks {
            let h = Self::hash_128(parent, &prompt_tokens[c * KV_BLOCK_SIZE..(c + 1) * KV_BLOCK_SIZE]);
            if let Some(&bid) = self.apc_map.get(&h) {
                let m = &mut self.blocks[bid as usize];
                if m.ref_count == 0 {
                    self.free_count = self.free_count.saturating_sub(1);
                }
                m.ref_count += 1;
                bt.push(bid);
                parent = h;
                matched_blocks += 1;
            } else {
                break;
            }
        }

        if matched_blocks > 0 {
            self.prefix_cache_hits += 1;
        }

        while bt.len() < total_blocks_needed {
            match self.alloc_block() {
                Ok(bid) => bt.push(bid),
                Err(e) => {
                    self.free_sequence_blocks(&bt);
                    return Err(e);
                }
            }
        }

        Ok((matched_blocks * KV_BLOCK_SIZE, bt))
    }

    /// Register all full 128-token blocks of `tokens` into the APC map so future turns reuse them.
    pub fn register_prefix_blocks(&mut self, tokens: &[i32], block_table: &[i32]) {
        let full_blocks = (tokens.len() / KV_BLOCK_SIZE).min(block_table.len());
        let mut parent = 0u64;
        for c in 0..full_blocks {
            let h = Self::hash_128(parent, &tokens[c * KV_BLOCK_SIZE..(c + 1) * KV_BLOCK_SIZE]);
            let bid = block_table[c];
            if bid > 0 && !self.apc_map.contains_key(&h) {
                let m = &mut self.blocks[bid as usize];
                if m.hash.is_none() {
                    m.hash = Some(h);
                    self.apc_map.insert(h, bid);
                }
            }
            parent = h;
        }
    }

    /// Ensure `block_table` has enough blocks for `target_len` tokens.
    pub fn ensure_capacity(&mut self, block_table: &mut Vec<i32>, target_len: usize) -> Result<()> {
        let needed = (target_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        while block_table.len() < needed {
            let bid = self.alloc_block()?;
            block_table.push(bid);
        }
        Ok(())
    }

    pub fn free_sequence_blocks(&mut self, block_table: &[i32]) {
        for &bid in block_table {
            if bid <= 0 {
                continue;
            }
            let m = &mut self.blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    self.free_count += 1;
                    if !m.in_free_queue {
                        m.in_free_queue = true;
                        self.free_queue.push_back(bid);
                    }
                }
            }
        }
    }
}
