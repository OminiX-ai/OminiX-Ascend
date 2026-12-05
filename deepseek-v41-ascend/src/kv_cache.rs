use crate::cann::{DType, DeviceCtx, Tensor};
use crate::config::TextConfig;
use anyhow::{bail, Result};
use std::collections::{HashMap, VecDeque};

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
    hash: Option<u64>,
}

pub struct PrefixBlockManager {
    pub block_size: usize, // 128
    pub total_blocks: usize,
    swa_blocks: Vec<BlockMeta>,
    swa_free: VecDeque<i32>,
    c2_blocks: Vec<BlockMeta>,
    c2_free: VecDeque<i32>,
    /// Content hash of a 256-token APC chunk -> `(swa_b0, swa_b1, c2_b)`
    apc_map: HashMap<u64, (i32, i32, i32)>,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
}

impl PrefixBlockManager {
    pub fn new(total_blocks: usize) -> Self {
        let mut swa_blocks = Vec::with_capacity(total_blocks);
        let mut c2_blocks = Vec::with_capacity(total_blocks);
        swa_blocks.push(BlockMeta { ref_count: 1, hash: None }); // block 0 reserved
        c2_blocks.push(BlockMeta { ref_count: 1, hash: None });  // block 0 reserved
        let mut swa_free = VecDeque::with_capacity(total_blocks.saturating_sub(1));
        let mut c2_free = VecDeque::with_capacity(total_blocks.saturating_sub(1));
        for id in 1..total_blocks {
            swa_blocks.push(BlockMeta { ref_count: 0, hash: None });
            c2_blocks.push(BlockMeta { ref_count: 0, hash: None });
            swa_free.push_back(id as i32);
            c2_free.push_back(id as i32);
        }
        Self {
            block_size: KV_BLOCK_SIZE,
            total_blocks,
            swa_blocks,
            swa_free,
            c2_blocks,
            c2_free,
            apc_map: HashMap::new(),
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
        }
    }

    pub fn free_swa_blocks(&self) -> usize {
        self.swa_free.len()
    }

    pub fn free_c2_blocks(&self) -> usize {
        self.c2_free.len()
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
    }

    pub fn alloc_swa_block(&mut self) -> Result<i32> {
        while let Some(bid) = self.swa_free.pop_front() {
            if self.swa_blocks[bid as usize].ref_count > 0 {
                continue;
            }
            if let Some(old_h) = self.swa_blocks[bid as usize].hash.take() {
                self.evict_apc_entry(old_h);
            }
            self.swa_blocks[bid as usize].ref_count = 1;
            return Ok(bid);
        }
        bail!("SWA KV cache OOM: no free blocks (total={})", self.total_blocks)
    }

    pub fn alloc_c2_block(&mut self) -> Result<i32> {
        while let Some(bid) = self.c2_free.pop_front() {
            if self.c2_blocks[bid as usize].ref_count > 0 {
                continue;
            }
            if let Some(old_h) = self.c2_blocks[bid as usize].hash.take() {
                self.evict_apc_entry(old_h);
            }
            self.c2_blocks[bid as usize].ref_count = 1;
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
                self.swa_blocks[b0 as usize].ref_count += 1;
                self.swa_blocks[b1 as usize].ref_count += 1;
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

    pub fn free_sequence_blocks(&mut self, swa_table: &[i32], c2_table: &[i32]) {
        for &bid in swa_table {
            if bid <= 0 { continue; }
            let m = &mut self.swa_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    self.swa_free.push_back(bid);
                }
            }
        }
        for &bid in c2_table {
            if bid <= 0 { continue; }
            let m = &mut self.c2_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    self.c2_free.push_back(bid);
                }
            }
        }
    }
}
