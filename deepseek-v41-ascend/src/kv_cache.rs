use crate::cann::{DType, DeviceCtx, Tensor};
use crate::config::TextConfig;
use crate::kdn_bridge::AscendChunkBlocks;
use anyhow::{bail, Result};
use lmkdn::addressing::{ChunkId, KvDirectoryEntry};
use lmkdn::dsv41::DSV41_DEFAULT_BLOCK_TOKENS;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

pub const KV_BLOCK_SIZE: usize = 128;

/// Indices of the 4 KV source layers: `[2, 8, 14, 20]`.
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];
/// First 3 KV source layers have `compress_ratio == 2` (C2 carry state).
pub const C2_SOURCE_LAYERS: [usize; 3] = [2, 8, 14];

#[inline]
pub fn kv_source_slot(layer_idx: usize) -> Option<usize> {
    KV_SOURCE_LAYERS.iter().position(|&l| l == layer_idx)
}

#[inline]
pub fn c2_source_slot(layer_idx: usize) -> Option<usize> {
    C2_SOURCE_LAYERS.iter().position(|&l| l == layer_idx)
}

/// Per-NPU physical paged KV cache pool (PA_BBND layout for `aclnnSparseFlashMla` & `aclnnQuantLightningIndexerV3`).
///
/// Memory footprint per logical block (128 tokens) across the entire 40-layer model:
/// - 40 SWA layers × `[128, 1, 512]` BF16 = `40 × 128 KiB = 5.0 MiB`
/// - 4 Long KV source layers × `[128, 1, 512]` BF16 = `0.5 MiB`
/// - 4 Indexer K source layers × (`[128, 1, 128]` I8 + `[128, 1]` F16) = `0.064 MiB`
/// Total: `~5.56 MiB` per unified block -> with `14 GiB` KV budget, supports ~2,560 blocks = **327,680 cached tokens per DP rank** (or **655K tokens across DP2**)!!
/// Note: SWA only keeps the last window (128 tokens = 2 blocks) alive if we separate SWA vs Long pools,
/// yielding **even higher capacity** (up to 1.2M+ long-context tokens)! Here we allocate separate SWA and Long pools
/// with identical `block_size = 128` for maximal simplicity AND high capacity.
pub struct KvCachePool {
    pub block_size: usize,
    pub num_swa_blocks: usize,
    pub num_long_blocks: usize,
    pub max_seqs: usize,
    /// 40 SWA layers: each `[num_swa_blocks, block_size, 1, 512]` BF16
    pub swa_kv: Vec<Tensor>,
    /// 4 Long KV source layers (`[2, 8, 14, 20]`): each `[num_long_blocks, block_size, 1, 512]` BF16
    pub long_kv: Vec<Tensor>,
    /// 4 Indexer K source layers: each `[num_long_blocks, block_size, 1, 128]` I8
    pub index_k: Vec<Tensor>,
    /// 4 Indexer K scale source layers: each `[num_long_blocks, block_size, 1]` F16
    pub index_k_scale: Vec<Tensor>,
    /// C2 compressor odd-token carry buffers for source layers `[2, 8, 14]`:
    /// each `[max_seqs, 512]` F32 on host/device (we keep host F32 carry for parity simplicity and tiny D2H/H2D,
    /// OR device F32 `[max_seqs, 512]` for zero-sync decode!).
    pub c2_carry_kv: Vec<Tensor>,
    pub c2_carry_gate: Vec<Tensor>,
    /// Optional 3 DSpark draft SWA KV caches (sharing `swa_block_tables`!), each `[num_swa_blocks, 128, 1, 512]` BF16.
    pub dspark_kv: Vec<Tensor>,
}

impl KvCachePool {
    /// Allocate KV cache pools on one NPU sized automatically from free HBM (or explicit block counts).
    pub fn allocate(
        ctx: &DeviceCtx,
        tc: &TextConfig,
        num_swa_blocks: usize,
        num_long_blocks: usize,
        max_seqs: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        let bs = KV_BLOCK_SIZE as i64;
        let hd = tc.head_dim as i64;
        let ihd = tc.index_head_dim as i64;

        let mut swa_kv = Vec::with_capacity(tc.num_hidden_layers);
        for _ in 0..tc.num_hidden_layers {
            swa_kv.push(Tensor::zeros(ctx, &[num_swa_blocks as i64, bs, 1, hd], DType::BF16)?);
        }
        let mut long_kv = Vec::with_capacity(4);
        let mut index_k = Vec::with_capacity(4);
        let mut index_k_scale = Vec::with_capacity(4);
        for _ in 0..4 {
            long_kv.push(Tensor::zeros(ctx, &[num_long_blocks as i64, bs, 1, hd], DType::BF16)?);
            index_k.push(Tensor::zeros(ctx, &[num_long_blocks as i64, bs, 1, ihd], DType::I8)?);
            index_k_scale.push(Tensor::zeros(ctx, &[num_long_blocks as i64, bs, 1], DType::F16)?);
        }
        let mut c2_carry_kv = Vec::with_capacity(3);
        let mut c2_carry_gate = Vec::with_capacity(3);
        for _ in 0..3 {
            // Extra row `max_seqs` is the permanent null carry sink for static-shape AclGraph decode!
            c2_carry_kv.push(Tensor::zeros(ctx, &[(max_seqs + 1) as i64, hd], DType::F32)?);
            c2_carry_gate.push(Tensor::zeros(ctx, &[(max_seqs + 1) as i64, hd], DType::F32)?);
        }
        let mut dspark_kv = Vec::new();
        if load_mtp {
            for _ in 0..tc.num_nextn_predict_layers {
                dspark_kv.push(Tensor::zeros(ctx, &[num_swa_blocks as i64, bs, 1, hd], DType::BF16)?);
            }
        }
        ctx.sync()?;

        Ok(Self {
            block_size: KV_BLOCK_SIZE,
            num_swa_blocks,
            num_long_blocks,
            max_seqs,
            swa_kv,
            long_kv,
            index_k,
            index_k_scale,
            c2_carry_kv,
            c2_carry_gate,
            dspark_kv,
        })
    }

    /// Compute recommended `(num_swa_blocks, num_long_blocks)` given free HBM bytes (leaving `reserve_bytes` for activations/graph).
    pub fn recommend_blocks(free_bytes: usize, reserve_bytes: usize, load_mtp: bool) -> (usize, usize) {
        let usable = free_bytes.saturating_sub(reserve_bytes);
        let swa_layers = if load_mtp { 43 } else { 40 };
        let bytes_per_swa_block = swa_layers * 128 * 512 * 2 + 4 * (128 * 512 * 2 + 128 * 128 + 128 * 2);
        let n = (usable / bytes_per_swa_block).max(64);
        let n_even = n & !1;
        (n_even, n_even)
    }
}

/// Content-hashed Automatic Prefix Cache (APC) + paged block allocator for one DP replica.
/// Uses 256-token APC units (2 × 128-token SWA/C1 blocks + 1 × 128-row C2 block) so C2 compressed
/// blocks NEVER alias across divergent continuations and C2 carry is always clean at APC hit boundaries!
/// Block 0 is permanently reserved as a safe scratch/dummy block.
#[derive(Clone, Debug)]
struct BlockMeta {
    ref_count: usize,
    pin_ref_count: usize,
    hash: Option<u64>,
    in_free_queue: bool,
}

#[derive(Clone, Debug)]
struct PinnedPrefix {
    swa_blocks: Vec<i32>,
    c2_blocks: Vec<i32>,
    expires_at: Instant,
    seq: u64,
}

#[derive(Clone, Debug)]
struct KdnResidentEntry {
    chunk_id: ChunkId,
    apc_hash: u64,
    blocks: AscendChunkBlocks,
    prefix_tokens: usize,
    wire_bytes: u64,
    last_hit_unix_ms: u64,
}

pub struct PrefixBlockManager {
    pub block_size: usize, // 128
    pub total_blocks: usize,
    swa_blocks: Vec<BlockMeta>,
    swa_free: VecDeque<i32>,
    free_swa_count: usize,
    c2_blocks: Vec<BlockMeta>,
    c2_free: VecDeque<i32>,
    free_c2_count: usize,
    /// Content hash of a 256-token APC chunk -> `(swa_b0, swa_b1, c2_b)`
    apc_map: HashMap<u64, (i32, i32, i32)>,
    /// Canonical `LMKDN` `ChunkId` -> resident physical block triple & directory metadata
    kdn_map: HashMap<ChunkId, KdnResidentEntry>,
    /// Reverse lookup from `apc_map` hash -> canonical `ChunkId` (for coherent eviction)
    apc_to_kdn: HashMap<u64, ChunkId>,
    /// Active OASP KV-pinned prefixes (`ctx_id` -> pinned block tables + TTL)
    pins: HashMap<String, PinnedPrefix>,
    /// FIFO pin insertion/renewal queue `(ctx_id, seq)` for fast oldest-first eviction/expiry
    pin_order: VecDeque<(String, u64)>,
    pin_seq: u64,
    /// Exact count of unique SWA blocks currently protected by >=1 OASP KV pin
    pinned_swa_blocks: usize,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
}

impl PrefixBlockManager {
    pub fn new(total_blocks: usize) -> Self {
        let mut swa_blocks = Vec::with_capacity(total_blocks);
        let mut c2_blocks = Vec::with_capacity(total_blocks);
        swa_blocks.push(BlockMeta { ref_count: 1, pin_ref_count: 0, hash: None, in_free_queue: false }); // block 0 reserved
        c2_blocks.push(BlockMeta { ref_count: 1, pin_ref_count: 0, hash: None, in_free_queue: false });  // block 0 reserved
        let usable = total_blocks.saturating_sub(1);
        let mut swa_free = VecDeque::with_capacity(usable);
        let mut c2_free = VecDeque::with_capacity(usable);
        for id in 1..total_blocks {
            swa_blocks.push(BlockMeta { ref_count: 0, pin_ref_count: 0, hash: None, in_free_queue: true });
            c2_blocks.push(BlockMeta { ref_count: 0, pin_ref_count: 0, hash: None, in_free_queue: true });
            swa_free.push_back(id as i32);
            c2_free.push_back(id as i32);
        }
        Self {
            block_size: KV_BLOCK_SIZE,
            total_blocks,
            swa_blocks,
            swa_free,
            free_swa_count: usable,
            c2_blocks,
            c2_free,
            free_c2_count: usable,
            apc_map: HashMap::new(),
            kdn_map: HashMap::new(),
            apc_to_kdn: HashMap::new(),
            pins: HashMap::new(),
            pin_order: VecDeque::new(),
            pin_seq: 0,
            pinned_swa_blocks: 0,
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
        }
    }

    pub fn usable_blocks(&self) -> usize {
        self.total_blocks.saturating_sub(1)
    }

    pub fn free_swa_blocks(&self) -> usize {
        self.free_swa_count
    }

    pub fn free_c2_blocks(&self) -> usize {
        self.free_c2_count
    }

    pub fn pinned_context_count(&self) -> usize {
        self.pins.len()
    }

    pub fn pinned_swa_block_count(&self) -> usize {
        self.pinned_swa_blocks
    }

    pub fn apc_chunk_count(&self) -> usize {
        self.apc_map.len()
    }

    /// Read-only deep prefix cache hit probe (zero state mutation, zero metric inflation).
    /// Returns exact cached token count (multiple of 256) currently resident in this DP replica's APC.
    pub fn probe_prefix_hit_tokens(&self, prompt_tokens: &[i32]) -> usize {
        let max_chunks = if prompt_tokens.len() <= 1 {
            0
        } else {
            (prompt_tokens.len() - 1) / 256
        };
        let mut parent = 0u64;
        let mut matched_chunks = 0usize;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            if self.apc_map.contains_key(&h) {
                matched_chunks += 1;
                parent = h;
            } else {
                break;
            }
        }
        matched_chunks * 256
    }

    /// Pin all currently APC-cached 256-token chunks of `prompt_tokens` under `ctx_id` for `ttl`,
    /// preventing FIFO/LRU eviction while an agent is in `tool_wait` or holding an OASP context handle.
    /// Caps pinned residency at 75% of usable blocks so active decode sequences keep headroom.
    /// Returns `(pinned_tokens, pinned_swa_blocks_for_ctx)`.
    pub fn pin_prefix(
        &mut self,
        ctx_id: String,
        prompt_tokens: &[i32],
        ttl: Duration,
        now: Instant,
    ) -> (usize, usize) {
        self.expire_pins(now);
        self.unpin_ctx(&ctx_id);
        let max_chunks = prompt_tokens.len() / 256;
        if max_chunks == 0 {
            return (0, 0);
        }
        let usable = self.usable_blocks();
        let max_pinned_swa = (usable * 3) / 4; // cap at 75% of physical KV blocks
        let mut swa_out = Vec::new();
        let mut c2_out = Vec::new();
        let mut parent = 0u64;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            let Some(&(b0, b1, c2)) = self.apc_map.get(&h) else {
                break;
            };
            let new_pin_swa = usize::from(self.swa_blocks[b0 as usize].pin_ref_count == 0)
                + usize::from(self.swa_blocks[b1 as usize].pin_ref_count == 0);
            if self.pinned_swa_blocks + new_pin_swa > max_pinned_swa {
                break;
            }
            for &b in &[b0, b1] {
                let m = &mut self.swa_blocks[b as usize];
                if m.ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                if m.pin_ref_count == 0 {
                    self.pinned_swa_blocks += 1;
                }
                m.ref_count += 1;
                m.pin_ref_count += 1;
            }
            {
                let mc = &mut self.c2_blocks[c2 as usize];
                if mc.ref_count == 0 {
                    self.free_c2_count = self.free_c2_count.saturating_sub(1);
                }
                mc.ref_count += 1;
                mc.pin_ref_count += 1;
            }
            swa_out.push(b0);
            swa_out.push(b1);
            c2_out.push(c2);
            parent = h;
        }
        if swa_out.is_empty() {
            return (0, 0);
        }
        let pinned_tokens = c2_out.len() * 256;
        let pinned_swa = swa_out.len();
        self.pin_seq = self.pin_seq.wrapping_add(1);
        let seq = self.pin_seq;
        let expires_at = now + ttl;
        self.pins.insert(
            ctx_id.clone(),
            PinnedPrefix {
                swa_blocks: swa_out,
                c2_blocks: c2_out,
                expires_at,
                seq,
            },
        );
        self.pin_order.push_back((ctx_id, seq));
        (pinned_tokens, pinned_swa)
    }

    fn release_pinned_entry(&mut self, entry: PinnedPrefix) {
        for &bid in &entry.swa_blocks {
            if bid <= 0 {
                continue;
            }
            let m = &mut self.swa_blocks[bid as usize];
            if m.pin_ref_count > 0 {
                m.pin_ref_count -= 1;
                if m.pin_ref_count == 0 {
                    self.pinned_swa_blocks = self.pinned_swa_blocks.saturating_sub(1);
                }
            }
        }
        for &bid in &entry.c2_blocks {
            if bid <= 0 {
                continue;
            }
            let m = &mut self.c2_blocks[bid as usize];
            if m.pin_ref_count > 0 {
                m.pin_ref_count -= 1;
            }
        }
        self.free_sequence_blocks(&entry.swa_blocks, &entry.c2_blocks);
    }

    /// Release any OASP KV pin held by `ctx_id`. Returns `true` if a pin existed.
    pub fn unpin_ctx(&mut self, ctx_id: &str) -> bool {
        if let Some(entry) = self.pins.remove(ctx_id) {
            self.release_pinned_entry(entry);
            true
        } else {
            false
        }
    }

    /// Release all OASP KV pins whose TTL has elapsed. Returns number of expired pins released.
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

    /// Gracefully evict the oldest OASP KV pin to satisfy active sequence KV allocation pressure
    /// (ensures pinned idle contexts can NEVER deadlock or OOM active running sequences).
    pub fn evict_oldest_pin(&mut self) -> bool {
        while let Some((cid, seq)) = self.pin_order.pop_front() {
            let matches = self.pins.get(&cid).is_some_and(|p| p.seq == seq);
            if matches {
                return self.unpin_ctx(&cid);
            }
        }
        if let Some(cid) = self.pins.keys().next().cloned() {
            return self.unpin_ctx(&cid);
        }
        false
    }

    #[inline]
    pub fn hash_256(parent_hash: u64, tokens: &[i32]) -> u64 {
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

    fn evict_apc_entry(&mut self, h: u64) {
        if let Some((b0, b1, c2)) = self.apc_map.remove(&h) {
            if self.swa_blocks[b0 as usize].hash == Some(h) {
                self.swa_blocks[b0 as usize].hash = None;
            }
            if self.swa_blocks[b1 as usize].hash == Some(h) {
                self.swa_blocks[b1 as usize].hash = None;
            }
            if self.c2_blocks[c2 as usize].hash == Some(h) {
                self.c2_blocks[c2 as usize].hash = None;
            }
        }
        if let Some(cid) = self.apc_to_kdn.remove(&h) {
            self.kdn_map.remove(&cid);
        }
    }

    pub fn alloc_swa_block(&mut self) -> Result<i32> {
        while let Some(bid) = self.swa_free.pop_front() {
            let m = &mut self.swa_blocks[bid as usize];
            m.in_free_queue = false;
            if m.ref_count > 0 {
                continue;
            }
            let old_h = m.hash.take();
            m.ref_count = 1;
            self.free_swa_count = self.free_swa_count.saturating_sub(1);
            if let Some(h) = old_h {
                self.evict_apc_entry(h);
            }
            return Ok(bid);
        }
        bail!("SWA KV cache OOM: no free blocks (total={})", self.total_blocks)
    }

    pub fn alloc_c2_block(&mut self) -> Result<i32> {
        while let Some(bid) = self.c2_free.pop_front() {
            let m = &mut self.c2_blocks[bid as usize];
            m.in_free_queue = false;
            if m.ref_count > 0 {
                continue;
            }
            let old_h = m.hash.take();
            m.ref_count = 1;
            self.free_c2_count = self.free_c2_count.saturating_sub(1);
            if let Some(h) = old_h {
                self.evict_apc_entry(h);
            }
            return Ok(bid);
        }
        bail!("C2 KV cache OOM: no free blocks (total={})", self.total_blocks)
    }

    /// Match full 256-token APC chunks. Always leaves at least 1 token uncached.
    /// Returns `(matched_swa_blocks, matched_c2_blocks, matched_tokens, last_parent_hash)`.
    pub fn match_prefix(&mut self, prompt_tokens: &[i32]) -> (Vec<i32>, Vec<i32>, usize, u64) {
        let max_chunks = if prompt_tokens.len() <= 1 {
            0
        } else {
            (prompt_tokens.len() - 1) / 256
        };
        let mut swa_out = Vec::new();
        let mut c2_out = Vec::new();
        let mut parent = 0u64;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            self.prefix_cache_queries += 256;
            if let Some(&(b0, b1, c2)) = self.apc_map.get(&h) {
                if self.swa_blocks[b0 as usize].ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                self.swa_blocks[b0 as usize].ref_count += 1;
                if self.swa_blocks[b1 as usize].ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                self.swa_blocks[b1 as usize].ref_count += 1;
                if self.c2_blocks[c2 as usize].ref_count == 0 {
                    self.free_c2_count = self.free_c2_count.saturating_sub(1);
                }
                self.c2_blocks[c2 as usize].ref_count += 1;
                swa_out.push(b0);
                swa_out.push(b1);
                c2_out.push(c2);
                self.prefix_cache_hits += 256;
                parent = h;
            } else {
                break;
            }
        }
        let matched_tokens = c2_out.len() * 256;
        (swa_out, c2_out, matched_tokens, parent)
    }

    /// Seal a newly filled 256-token APC chunk `(swa_b0, swa_b1, c2_b)`.
    pub fn seal_256_chunk(&mut self, b0: i32, b1: i32, c2: i32, hash: u64) {
        if self.apc_map.contains_key(&hash) {
            return;
        }
        if self.swa_blocks[b0 as usize].hash.is_none()
            && self.swa_blocks[b1 as usize].hash.is_none()
            && self.c2_blocks[c2 as usize].hash.is_none()
        {
            self.swa_blocks[b0 as usize].hash = Some(hash);
            self.swa_blocks[b1 as usize].hash = Some(hash);
            self.c2_blocks[c2 as usize].hash = Some(hash);
            self.apc_map.insert(hash, (b0, b1, c2));
        }
    }

    /// Seal a 256-token APC chunk and also index it under its canonical `LMKDN` `ChunkId`
    /// so it is immediately discoverable via `/v1/oasp/kv/directory` and `/v1/oasp/kv/export`.
    #[allow(clippy::too_many_arguments)]
    pub fn seal_256_chunk_with_kdn(
        &mut self,
        b0: i32,
        b1: i32,
        c2: i32,
        hash: u64,
        chunk_id: ChunkId,
        prefix_tokens: usize,
        now_ms: u64,
    ) {
        self.seal_256_chunk(b0, b1, c2, hash);
        if let Some(&(sb0, sb1, sc2)) = self.apc_map.get(&hash) {
            let entry = KdnResidentEntry {
                chunk_id,
                apc_hash: hash,
                blocks: AscendChunkBlocks {
                    swa_b0: sb0,
                    swa_b1: sb1,
                    c2_b: sc2,
                },
                prefix_tokens,
                // Approximate canonical ElideSwaTailLossless wire footprint (~890 B/tok)
                wire_bytes: (DSV41_DEFAULT_BLOCK_TOKENS * 890) as u64,
                last_hit_unix_ms: now_ms,
            };
            self.apc_to_kdn.insert(hash, chunk_id);
            self.kdn_map.insert(chunk_id, entry);
        }
    }

    /// Read-only resolution of contiguous resident 256-token APC blocks for `prompt_tokens`
    /// (zero state mutation, zero metric inflation).
    pub fn resolve_prefix_blocks(
        &self,
        prompt_tokens: &[i32],
    ) -> Vec<(usize, u64, AscendChunkBlocks)> {
        let max_chunks = prompt_tokens.len() / 256;
        let mut parent = 0u64;
        let mut out = Vec::with_capacity(max_chunks);
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            if let Some(&(b0, b1, c2)) = self.apc_map.get(&h) {
                out.push((
                    c,
                    h,
                    AscendChunkBlocks {
                        swa_b0: b0,
                        swa_b1: b1,
                        c2_b: c2,
                    },
                ));
                parent = h;
            } else {
                break;
            }
        }
        out
    }

    /// Look up resident physical KV blocks for a canonical `LMKDN` `ChunkId`.
    pub fn lookup_kdn_chunk(&self, chunk_id: &ChunkId) -> Option<(AscendChunkBlocks, usize)> {
        self.kdn_map
            .get(chunk_id)
            .map(|e| (e.blocks, e.prefix_tokens))
    }

    /// Allocate (or reuse if already cached) physical `(swa_b0, swa_b1, c2_b)` blocks for an
    /// incoming `LMKDN001` chunk, seal it into BOTH `apc_map` (so subsequent requests get an
    /// immediate prefix hit when `apc_hash` matches `hash_256`) and `kdn_map`, and leave its
    /// active `ref_count == 0` in the warm APC pool.
    ///
    /// Returns `(blocks, newly_allocated)` where `newly_allocated == false` indicates dedup hit.
    pub fn allocate_and_seal_kdn_chunk(
        &mut self,
        chunk_id: ChunkId,
        apc_hash: Option<u64>,
        prefix_tokens: usize,
        wire_bytes: u64,
        now_ms: u64,
    ) -> Result<(AscendChunkBlocks, bool)> {
        if let Some(existing) = self.kdn_map.get_mut(&chunk_id) {
            existing.last_hit_unix_ms = now_ms;
            if wire_bytes > 0 {
                existing.wire_bytes = wire_bytes;
            }
            return Ok((existing.blocks, false));
        }
        let hash = apc_hash.unwrap_or_else(|| chunk_id.fast_u64() ^ 0x4b44_4e31_0000_0001u64);
        if let Some(&(b0, b1, c2)) = self.apc_map.get(&hash) {
            let blocks = AscendChunkBlocks {
                swa_b0: b0,
                swa_b1: b1,
                c2_b: c2,
            };
            self.apc_to_kdn.insert(hash, chunk_id);
            self.kdn_map.insert(
                chunk_id,
                KdnResidentEntry {
                    chunk_id,
                    apc_hash: hash,
                    blocks,
                    prefix_tokens,
                    wire_bytes,
                    last_hit_unix_ms: now_ms,
                },
            );
            return Ok((blocks, false));
        }

        let b0 = loop {
            match self.alloc_swa_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        return Err(e);
                    }
                }
            }
        };
        let b1 = loop {
            match self.alloc_swa_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        self.free_sequence_blocks(&[b0], &[]);
                        return Err(e);
                    }
                }
            }
        };
        let c2 = loop {
            match self.alloc_c2_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        self.free_sequence_blocks(&[b0, b1], &[]);
                        return Err(e);
                    }
                }
            }
        };

        self.seal_256_chunk(b0, b1, c2, hash);
        let blocks = AscendChunkBlocks {
            swa_b0: b0,
            swa_b1: b1,
            c2_b: c2,
        };
        self.apc_to_kdn.insert(hash, chunk_id);
        self.kdn_map.insert(
            chunk_id,
            KdnResidentEntry {
                chunk_id,
                apc_hash: hash,
                blocks,
                prefix_tokens,
                wire_bytes,
                last_hit_unix_ms: now_ms,
            },
        );
        // Release active ref_count back to 0 so blocks sit warm in APC (and may be pinned next).
        self.free_sequence_blocks(&[b0, b1], &[c2]);
        Ok((blocks, true))
    }

    /// Pin an explicit list of imported `AscendChunkBlocks` under `ctx_id` for `ttl`, respecting
    /// the 75% usable-block pin cap. Returns number of SWA blocks pinned.
    pub fn pin_kdn_blocks(
        &mut self,
        ctx_id: String,
        blocks: &[AscendChunkBlocks],
        ttl: Duration,
        now: Instant,
    ) -> usize {
        self.expire_pins(now);
        self.unpin_ctx(&ctx_id);
        if blocks.is_empty() {
            return 0;
        }
        let max_pinned_swa = (self.usable_blocks() * 3) / 4;
        let mut swa_out = Vec::with_capacity(blocks.len() * 2);
        let mut c2_out = Vec::with_capacity(blocks.len());
        for &blk in blocks {
            if blk.swa_b0 <= 0
                || blk.swa_b1 <= 0
                || blk.c2_b <= 0
                || (blk.swa_b0 as usize) >= self.total_blocks
                || (blk.swa_b1 as usize) >= self.total_blocks
                || (blk.c2_b as usize) >= self.total_blocks
            {
                continue;
            }
            let new_pin_swa = usize::from(self.swa_blocks[blk.swa_b0 as usize].pin_ref_count == 0)
                + usize::from(self.swa_blocks[blk.swa_b1 as usize].pin_ref_count == 0);
            if self.pinned_swa_blocks + new_pin_swa > max_pinned_swa {
                break;
            }
            for &b in &[blk.swa_b0, blk.swa_b1] {
                let m = &mut self.swa_blocks[b as usize];
                if m.ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                if m.pin_ref_count == 0 {
                    self.pinned_swa_blocks += 1;
                }
                m.ref_count += 1;
                m.pin_ref_count += 1;
            }
            {
                let mc = &mut self.c2_blocks[blk.c2_b as usize];
                if mc.ref_count == 0 {
                    self.free_c2_count = self.free_c2_count.saturating_sub(1);
                }
                mc.ref_count += 1;
                mc.pin_ref_count += 1;
            }
            swa_out.push(blk.swa_b0);
            swa_out.push(blk.swa_b1);
            c2_out.push(blk.c2_b);
        }
        if swa_out.is_empty() {
            return 0;
        }
        let pinned_swa = swa_out.len();
        self.pin_seq = self.pin_seq.wrapping_add(1);
        let seq = self.pin_seq;
        self.pins.insert(
            ctx_id.clone(),
            PinnedPrefix {
                swa_blocks: swa_out,
                c2_blocks: c2_out,
                expires_at: now + ttl,
                seq,
            },
        );
        self.pin_order.push_back((ctx_id, seq));
        pinned_swa
    }

    /// Snapshot live resident canonical `LMKDN` chunks for `GET /v1/oasp/kv/directory`.
    pub fn directory_entries(&self, model_id: &str, profile_id: &str) -> Vec<KvDirectoryEntry> {
        let mut out: Vec<KvDirectoryEntry> = self
            .kdn_map
            .values()
            .filter(|e| self.apc_map.contains_key(&e.apc_hash))
            .map(|e| {
                let pinned = self
                    .swa_blocks
                    .get(e.blocks.swa_b0 as usize)
                    .map(|m| m.pin_ref_count > 0)
                    .unwrap_or(false);
                KvDirectoryEntry {
                    chunk_id: e.chunk_id,
                    model_id: model_id.to_string(),
                    profile_id: profile_id.to_string(),
                    prefix_tokens: e.prefix_tokens,
                    wire_bytes: e.wire_bytes,
                    tier: "hbm".to_string(),
                    pinned,
                    last_hit_unix_ms: e.last_hit_unix_ms,
                }
            })
            .collect();
        out.sort_by(|a, b| a.prefix_tokens.cmp(&b.prefix_tokens).then(a.chunk_id.cmp(&b.chunk_id)));
        out
    }

    pub fn free_sequence_blocks(&mut self, swa_table: &[i32], c2_table: &[i32]) {
        for &bid in swa_table {
            if bid <= 0 { continue; }
            let m = &mut self.swa_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    self.free_swa_count += 1;
                    if !m.in_free_queue {
                        m.in_free_queue = true;
                        self.swa_free.push_back(bid);
                    }
                }
            }
        }
        for &bid in c2_table {
            if bid <= 0 { continue; }
            let m = &mut self.c2_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    self.free_c2_count += 1;
                    if !m.in_free_queue {
                        m.in_free_queue = true;
                        self.c2_free.push_back(bid);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_block_manager_exact_free_counts_and_no_queue_dups() {
        let mut mgr = PrefixBlockManager::new(9); // block 0 reserved, 8 usable
        assert_eq!(mgr.usable_blocks(), 8);
        assert_eq!(mgr.free_swa_blocks(), 8);
        assert_eq!(mgr.free_c2_blocks(), 8);

        let b0 = mgr.alloc_swa_block().unwrap();
        let b1 = mgr.alloc_swa_block().unwrap();
        let c2 = mgr.alloc_c2_block().unwrap();
        assert_eq!(mgr.free_swa_blocks(), 6);
        assert_eq!(mgr.free_c2_blocks(), 7);

        let toks: Vec<i32> = (0..300).collect();
        let h = PrefixBlockManager::hash_256(0, &toks[..256]);
        mgr.seal_256_chunk(b0, b1, c2, h);

        // Release blocks -> ref_count=0, still cached in APC!
        mgr.free_sequence_blocks(&[b0, b1], &[c2]);
        assert_eq!(mgr.free_swa_blocks(), 8);
        assert_eq!(mgr.free_c2_blocks(), 8);

        // Repeatedly match_prefix & release 20 times -> free_queue must NOT accumulate duplicates!
        for _ in 0..20 {
            let (ms, mc, matched, _) = mgr.match_prefix(&toks);
            assert_eq!(matched, 256);
            assert_eq!(ms, vec![b0, b1]);
            assert_eq!(mc, vec![c2]);
            assert_eq!(mgr.free_swa_blocks(), 6);
            assert_eq!(mgr.free_c2_blocks(), 7);
            mgr.free_sequence_blocks(&ms, &mc);
            assert_eq!(mgr.free_swa_blocks(), 8);
            assert_eq!(mgr.free_c2_blocks(), 8);
            assert!(mgr.swa_free.len() <= 8);
            assert!(mgr.c2_free.len() <= 8);
        }

        // Exhaust all 8 SWA blocks (evicting APC) -> 9th must fail cleanly with OOM,
        // then freeing 1 block allows immediate re-allocation.
        let mut held = Vec::new();
        for _ in 0..8 {
            held.push(mgr.alloc_swa_block().unwrap());
        }
        assert_eq!(mgr.free_swa_blocks(), 0);
        assert!(mgr.alloc_swa_block().is_err());

        mgr.free_sequence_blocks(&[held.pop().unwrap()], &[]);
        assert_eq!(mgr.free_swa_blocks(), 1);
        assert!(mgr.alloc_swa_block().is_ok());
        assert_eq!(mgr.free_swa_blocks(), 0);
    }

    #[test]
    fn prefix_block_manager_oasp_kv_pin_survives_eviction_and_yields_on_oom() {
        let mut mgr = PrefixBlockManager::new(13); // 12 usable blocks (75% cap = 9 blocks)
        let now = Instant::now();

        // Agent A seals 1 chunk (2 SWA + 1 C2) -> pins it for 30s
        let a0 = mgr.alloc_swa_block().unwrap();
        let a1 = mgr.alloc_swa_block().unwrap();
        let ac2 = mgr.alloc_c2_block().unwrap();
        let toks_a: Vec<i32> = (1000..1300).collect();
        let ha = PrefixBlockManager::hash_256(0, &toks_a[..256]);
        mgr.seal_256_chunk(a0, a1, ac2, ha);
        let (ptoks, pblks) = mgr.pin_prefix("ctx_a".into(), &toks_a, Duration::from_secs(30), now);
        assert_eq!(ptoks, 256);
        assert_eq!(pblks, 2);
        mgr.free_sequence_blocks(&[a0, a1], &[ac2]);
        assert_eq!(mgr.free_swa_blocks(), 10);
        assert_eq!(mgr.pinned_swa_block_count(), 2);
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_a), 256);

        // Agent B seals 1 chunk WITHOUT pinning -> releases to free queue
        let b0 = mgr.alloc_swa_block().unwrap();
        let b1 = mgr.alloc_swa_block().unwrap();
        let bc2 = mgr.alloc_c2_block().unwrap();
        let toks_b: Vec<i32> = (2000..2300).collect();
        let hb = PrefixBlockManager::hash_256(0, &toks_b[..256]);
        mgr.seal_256_chunk(b0, b1, bc2, hb);
        mgr.free_sequence_blocks(&[b0, b1], &[bc2]);
        assert_eq!(mgr.free_swa_blocks(), 10);

        // Competing churn allocates all 10 unpinned SWA blocks -> evicts B, NEVER evicts pinned A!
        let mut churn = Vec::new();
        for _ in 0..10 {
            churn.push(mgr.alloc_swa_block().unwrap());
        }
        assert_eq!(mgr.free_swa_blocks(), 0);
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_a), 256); // pinned A survived!
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_b), 0);   // unpinned B evicted!

        // Under real active OOM (11th block needed), evict_oldest_pin gracefully yields A's blocks
        assert!(mgr.alloc_swa_block().is_err());
        assert!(mgr.evict_oldest_pin());
        assert_eq!(mgr.pinned_context_count(), 0);
        assert_eq!(mgr.pinned_swa_block_count(), 0);
        assert_eq!(mgr.free_swa_blocks(), 2);

        mgr.free_sequence_blocks(&churn, &[]);
        assert_eq!(mgr.free_swa_blocks(), 12);
        assert_eq!(mgr.free_c2_blocks(), 12);
    }

    #[test]
    fn kdn_import_hydrates_apc_and_directory_with_coherent_eviction() {
        use lmkdn::addressing::PrefixChainHasher;
        use lmkdn::dsv41::DSV41_PROFILE_ID;

        let mut mgr = PrefixBlockManager::new(7); // 6 usable blocks
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, 256).unwrap();
        let toks: Vec<i32> = (100..620).collect(); // 520 tokens -> 2 full 256-token chunks
        let cids = hasher.hash_all_full_blocks(&toks);
        assert_eq!(cids.len(), 2);

        let h0 = PrefixBlockManager::hash_256(0, &toks[0..256]);
        let h1 = PrefixBlockManager::hash_256(h0, &toks[256..512]);
        let (blk0, fresh0) = mgr
            .allocate_and_seal_kdn_chunk(cids[0], Some(h0), 256, 200_000, 1000)
            .unwrap();
        let (blk1, fresh1) = mgr
            .allocate_and_seal_kdn_chunk(cids[1], Some(h1), 512, 200_000, 1001)
            .unwrap();
        assert!(fresh0 && fresh1);

        // Deduplicated re-import returns exact same blocks
        let (blk0_dup, fresh0_dup) = mgr
            .allocate_and_seal_kdn_chunk(cids[0], Some(h0), 256, 200_000, 1002)
            .unwrap();
        assert_eq!(blk0_dup, blk0);
        assert!(!fresh0_dup);

        // Directory advertises both chunks
        let dir = mgr.directory_entries("dsv41", DSV41_PROFILE_ID);
        assert_eq!(dir.len(), 2);
        assert_eq!(dir[0].chunk_id, cids[0]);
        assert_eq!(dir[1].chunk_id, cids[1]);

        // Live match_prefix hits BOTH imported chunks immediately!
        let (swa, c2, matched, _) = mgr.match_prefix(&toks);
        assert_eq!(matched, 512);
        assert_eq!(swa, vec![blk0.swa_b0, blk0.swa_b1, blk1.swa_b0, blk1.swa_b1]);
        assert_eq!(c2, vec![blk0.c2_b, blk1.c2_b]);
        mgr.free_sequence_blocks(&swa, &c2);

        // Exhaust all 6 SWA blocks -> evicts APC AND cleans kdn_map directory coherently!
        let mut held = Vec::new();
        for _ in 0..6 {
            held.push(mgr.alloc_swa_block().unwrap());
        }
        assert!(mgr.directory_entries("dsv41", DSV41_PROFILE_ID).is_empty());
        assert!(mgr.lookup_kdn_chunk(&cids[0]).is_none());
        mgr.free_sequence_blocks(&held, &[]);
    }
}
