use crate::cann::{DType, DeviceCtx, Tensor};
use crate::config::TextConfig;
use crate::kdn_bridge::AscendChunkBlocks;
use crate::ram_kv::{recommend_active_ram_blocks, HBM_INDEX_BYTES_PER_256_TOK};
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

/// Decoupled 3-Pool per-NPU physical paged KV cache (PA_BBND layout for `aclnnSparseFlashMla`
/// & `aclnnQuantLightningIndexerV3`), enabling full lossless 1M (`1,048,576`) context on
/// single-node 8× Ascend 910B2 (64 GiB/card):
///
/// - **SWA Ring Pool** (`num_swa_blocks`, 40 target + 3 DSpark layers): `5.375 MiB / 128-tok block`.
///   Because `aclnnSparseFlashMla` uses `sliding_window = 128` (`pre_tokens = 127`), blocks strictly
///   older than the active sliding window are recycled immediately back to `swa_free`, so even a
///   full 1M-token sequence holds only ~2–18 live SWA blocks at a time!
/// - **C1 Long KV Pool** (`num_c1_blocks`, Layer 20, `src_slot = 3`, `compress_ratio = 1`):
///   `144.25 KiB / 128-tok block` → 1M tokens (`8,192` blocks) = only `1.154 GiB / card`!
/// - **C2 Long KV Pool** (`num_c2_blocks`, Layers 2, 8, 14, `src_slot = 0..3`, `compress_ratio = 2`):
///   `432.75 KiB / 256-tok block` → 1M tokens (`4,096` blocks) = only `1.731 GiB / card`!
///
/// Total Long KV (C1 + C2) for 1,048,576 lossless tokens: **`2.885 GiB / card`**!
pub struct KvCachePool {
    pub block_size: usize,
    pub num_swa_blocks: usize,
    /// Number of HBM-backed C1 Long KV blocks (`long_kv[3]`).
    pub num_c1_blocks: usize,
    /// Number of HBM-backed C2 Long KV blocks (`long_kv[0..3]`).
    pub num_c2_blocks: usize,
    /// Optional extra Active Host RAM C1 Long KV blocks (`index_k[3]` covers `num_c1_blocks + num_ram_c1_blocks`!).
    pub num_ram_c1_blocks: usize,
    /// Optional extra Active Host RAM C2 Long KV blocks (`index_k[0..3]` cover `num_c2_blocks + num_ram_c2_blocks`!).
    pub num_ram_c2_blocks: usize,
    pub max_seqs: usize,
    /// 40 SWA layers: each `[num_swa_blocks, block_size, 1, 512]` BF16
    pub swa_kv: Vec<Tensor>,
    /// 4 Long KV source layers (`[2, 8, 14, 20]`):
    /// - slots `0..3` (C2 layers 2, 8, 14): `[num_c2_blocks, block_size, 1, 512]` BF16
    /// - slot `3` (C1 layer 20): `[num_c1_blocks, block_size, 1, 512]` BF16
    pub long_kv: Vec<Tensor>,
    /// 4 Indexer K source layers (`[2, 8, 14]` -> `total_c2_blocks`, `[20]` -> `total_c1_blocks`):
    /// `[total_blocks, block_size, 1, 128]` I8
    pub index_k: Vec<Tensor>,
    /// 4 Indexer K scale source layers (`[2, 8, 14]` -> `total_c2_blocks`, `[20]` -> `total_c1_blocks`):
    /// `[total_blocks, block_size, 1]` F16
    pub index_k_scale: Vec<Tensor>,
    /// C2 compressor odd-token carry buffers for source layers `[2, 8, 14]`:
    /// each `[max_seqs + 1, 512]` F32 (row `max_seqs` is permanent null sink for static AclGraph decode).
    pub c2_carry_kv: Vec<Tensor>,
    pub c2_carry_gate: Vec<Tensor>,
    /// Optional 3 DSpark draft SWA KV caches (sharing `swa_block_tables`!), each `[num_swa_blocks, 128, 1, 512]` BF16.
    pub dspark_kv: Vec<Tensor>,
}

impl KvCachePool {
    #[inline]
    pub fn total_c1_blocks(&self) -> usize {
        self.num_c1_blocks + self.num_ram_c1_blocks
    }

    #[inline]
    pub fn total_c2_blocks(&self) -> usize {
        self.num_c2_blocks + self.num_ram_c2_blocks
    }

    /// Allocate decoupled 3-pool KV caches (`SWA`, `C1`, `C2`) on one NPU (pure HBM).
    pub fn allocate(
        ctx: &DeviceCtx,
        tc: &TextConfig,
        num_swa_blocks: usize,
        num_c1_blocks: usize,
        num_c2_blocks: usize,
        max_seqs: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::allocate_with_ram(
            ctx,
            tc,
            num_swa_blocks,
            num_c1_blocks,
            num_c2_blocks,
            0,
            0,
            max_seqs,
            load_mtp,
        )
    }

    /// Allocate decoupled 3-pool HBM KV caches PLUS extended HBM `index_k` / `index_k_scale`
    /// covering `num_ram_c1_blocks` / `num_ram_c2_blocks` Active Host RAM Long KV blocks!
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_with_ram(
        ctx: &DeviceCtx,
        tc: &TextConfig,
        num_swa_blocks: usize,
        num_c1_blocks: usize,
        num_c2_blocks: usize,
        num_ram_c1_blocks: usize,
        num_ram_c2_blocks: usize,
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
        for src_slot in 0..4 {
            let nb_long = if src_slot < 3 {
                num_c2_blocks as i64
            } else {
                num_c1_blocks as i64
            };
            let nb_idx = if src_slot < 3 {
                (num_c2_blocks + num_ram_c2_blocks) as i64
            } else {
                (num_c1_blocks + num_ram_c1_blocks) as i64
            };
            long_kv.push(Tensor::zeros(ctx, &[nb_long, bs, 1, hd], DType::BF16)?);
            index_k.push(Tensor::zeros(ctx, &[nb_idx, bs, 1, ihd], DType::I8)?);
            index_k_scale.push(Tensor::zeros(ctx, &[nb_idx, bs, 1], DType::F16)?);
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
            num_c1_blocks,
            num_c2_blocks,
            num_ram_c1_blocks,
            num_ram_c2_blocks,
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

    /// Recommend `(swa, hbm_c1, hbm_c2, ram_c1, ram_c2)` reserving exact HBM bytes for extended
    /// Active Host RAM `index_k` / `index_k_scale` so HBM allocation never OOMs.
    pub fn recommend_blocks_with_ram(
        free_bytes: usize,
        reserve_bytes: usize,
        target_max_len: usize,
        load_mtp: bool,
        local_dp_count: usize,
    ) -> (usize, usize, usize, usize, usize) {
        let usable = free_bytes.saturating_sub(reserve_bytes);
        let (ram_c1, ram_c2) = recommend_active_ram_blocks(usable, local_dp_count);
        let idx_hbm_bytes = ram_c2.saturating_mul(HBM_INDEX_BYTES_PER_256_TOK);
        let (swa, c1, c2) = Self::recommend_blocks(
            free_bytes,
            reserve_bytes.saturating_add(idx_hbm_bytes),
            target_max_len,
            load_mtp,
        );
        (swa, c1, c2, ram_c1, ram_c2)
    }

    /// Compute recommended decoupled `(num_swa_blocks, num_c1_blocks, num_c2_blocks)` given free
    /// HBM bytes (leaving `reserve_bytes` for activations/graphs) to maximize lossless long-context
    /// capacity (up to `target_max_len`, e.g. 1M tokens) while keeping an ample SWA ring pool.
    ///
    /// Optional env overrides:
    /// - `DSV41_SWA_BLOCKS`: explicit SWA pool size (aligned down to 16, min 64)
    /// - `DSV41_MAX_SWA_BLOCKS`: cap on auto-sized SWA pool (default `640`, freeing surplus HBM for >1M C1+C2!)
    /// - `DSV41_C1_BLOCKS`: explicit C1 pool size (`c2 = c1 / 2`)
    pub fn recommend_blocks(
        free_bytes: usize,
        reserve_bytes: usize,
        target_max_len: usize,
        load_mtp: bool,
    ) -> (usize, usize, usize) {
        let usable = free_bytes.saturating_sub(reserve_bytes);
        let swa_layers = if load_mtp { 43 } else { 40 };
        let bytes_per_swa = swa_layers * KV_BLOCK_SIZE * 512 * 2; // 5,636,096 B (MTP) / 5,242,880 B
        let bytes_per_c1 = KV_BLOCK_SIZE * 512 * 2 + KV_BLOCK_SIZE * 128 + KV_BLOCK_SIZE * 2; // 147,712 B
        let bytes_per_c2 = 3 * bytes_per_c1; // 443,136 B
        let bytes_per_long_256 = 2 * bytes_per_c1 + bytes_per_c2; // 738,560 B per 256 tokens

        let align16 = |n: usize| (n / 16) * 16;

        let min_swa = 256usize;
        let max_swa_cap = std::env::var("DSV41_MAX_SWA_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
            .unwrap_or(640)
            .max(min_swa);

        let want_c2 = align16((((target_max_len.saturating_add(255)) / 256) + 64).saturating_add(15))
            .max(64);

        let (mut swa, mut c2) = if let Some(explicit_swa) = std::env::var("DSV41_SWA_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
        {
            let s = align16(explicit_swa).max(64);
            let rem = usable.saturating_sub(s.saturating_mul(bytes_per_swa));
            let c2_calc = align16(rem / bytes_per_long_256).max(32);
            (s, c2_calc)
        } else if usable
            >= want_c2
                .saturating_mul(bytes_per_long_256)
                .saturating_add(min_swa.saturating_mul(bytes_per_swa))
        {
            let rem_after_want_long = usable - want_c2 * bytes_per_long_256;
            let s = align16((rem_after_want_long / bytes_per_swa).min(max_swa_cap)).max(min_swa);
            let rem_for_long = usable.saturating_sub(s * bytes_per_swa);
            let c2_calc = align16(rem_for_long / bytes_per_long_256).max(want_c2);
            (s, c2_calc)
        } else {
            let s = align16(((usable / 3) / bytes_per_swa).clamp(64, min_swa)).max(64);
            let rem_for_long = usable.saturating_sub(s * bytes_per_swa);
            let c2_calc = align16(rem_for_long / bytes_per_long_256).max(32);
            (s, c2_calc)
        };

        if let Some(explicit_c1) = std::env::var("DSV41_C1_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
        {
            c2 = align16(explicit_c1 / 2).max(32);
        }

        // Guard total HBM stays <= usable even with explicit overrides
        let max_s = align16(usable.saturating_sub(c2 * bytes_per_long_256) / bytes_per_swa).max(64);
        swa = swa.min(max_s).max(64);
        let c1 = c2 * 2;
        (swa, c1, c2)
    }
}

/// Content-hashed Automatic Prefix Cache (APC) + 3-pool paged block allocator for one DP replica.
///
/// Uses 256-token APC units:
/// - **2 × C1 blocks** (`c1_b0`, `c1_b1`, Layer 20, permanently cached in C1 pool)
/// - **1 × C2 block** (`c2_b`, Layers 2, 8, 14, permanently cached in C2 pool)
/// - **Optional trailing 128-token SWA block** (`swa_b1`, `[128..256)` of the chunk, stored in the
///   smaller SWA ring pool).
///
/// Crucial 1M invariant:
/// - Recycling/evicting an SWA block ONLY clears `swa_b1 = 0` on its APC chunk while leaving
///   `(c1_b0, c1_b1, c2_b)` 100% intact in HBM!
/// - Resuming ANY cached prefix up to chunk `M - 1` (`M * 256` tokens) requires ONLY the single
///   trailing `swa_b1` of chunk `M - 1` (5.375 MiB!), NEVER the SWA blocks of chunks `0..M-1`!
/// - Block 0 in every pool is permanently reserved as a safe scratch/dummy block.
#[derive(Clone, Debug)]
struct BlockMeta {
    ref_count: usize,
    pin_ref_count: usize,
    hash: Option<u64>,
    in_free_queue: bool,
}

#[derive(Clone, Copy, Debug)]
struct ApcChunkEntry {
    c1_b0: i32,
    c1_b1: i32,
    c2_b: i32,
    /// Trailing 128-token SWA block (`[128..256)`); `0` when SWA block was recycled.
    swa_b1: i32,
}

#[derive(Clone, Debug)]
struct PinnedPrefix {
    swa_blocks: Vec<i32>,
    c1_blocks: Vec<i32>,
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
    pub total_swa_blocks: usize,
    /// HBM C1 boundary (`1..hbm_c1_blocks` live in HBM; `hbm_c1_blocks..total_c1_blocks` live in Active RAM).
    pub hbm_c1_blocks: usize,
    pub total_c1_blocks: usize,
    /// HBM C2 boundary (`1..hbm_c2_blocks` live in HBM; `hbm_c2_blocks..total_c2_blocks` live in Active RAM).
    pub hbm_c2_blocks: usize,
    pub total_c2_blocks: usize,
    force_ram_long_kv: bool,
    swa_blocks: Vec<BlockMeta>,
    swa_free: VecDeque<i32>,
    free_swa_count: usize,
    c1_blocks: Vec<BlockMeta>,
    c1_free: VecDeque<i32>,
    c1_ram_free: VecDeque<i32>,
    free_c1_count: usize,
    free_c1_hbm_count: usize,
    free_c1_ram_count: usize,
    c2_blocks: Vec<BlockMeta>,
    c2_free: VecDeque<i32>,
    c2_ram_free: VecDeque<i32>,
    free_c2_count: usize,
    free_c2_hbm_count: usize,
    free_c2_ram_count: usize,
    /// Content hash of a 256-token APC chunk -> `(c1_b0, c1_b1, c2_b, optional swa_b1)`
    apc_map: HashMap<u64, ApcChunkEntry>,
    /// Canonical `LMKDN` `ChunkId` -> resident physical block descriptor & directory metadata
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
    /// Exact count of unique C1 blocks currently protected by >=1 OASP KV pin
    pinned_c1_blocks: usize,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
}

impl PrefixBlockManager {
    /// Convenience constructor when all 3 pools share the same block count (tests / parity tools).
    pub fn new(total_blocks: usize) -> Self {
        Self::new_3pool(total_blocks, total_blocks, total_blocks)
    }

    /// Construct a 3-pool HBM allocator with independent SWA, C1, and C2 block capacities.
    pub fn new_3pool(
        total_swa_blocks: usize,
        total_c1_blocks: usize,
        total_c2_blocks: usize,
    ) -> Self {
        Self::new_3pool_with_ram(total_swa_blocks, total_c1_blocks, 0, total_c2_blocks, 0, false)
    }

    /// Construct a 3-pool HBM + Active Host RAM Long KV allocator.
    pub fn new_3pool_with_ram(
        total_swa_blocks: usize,
        hbm_c1_blocks: usize,
        ram_c1_blocks: usize,
        hbm_c2_blocks: usize,
        ram_c2_blocks: usize,
        force_ram_long_kv: bool,
    ) -> Self {
        let init_pool = |hbm_n: usize, ram_n: usize| -> (Vec<BlockMeta>, VecDeque<i32>, VecDeque<i32>, usize, usize) {
            let total_n = hbm_n + ram_n;
            let mut metas = Vec::with_capacity(total_n);
            metas.push(BlockMeta {
                ref_count: 1,
                pin_ref_count: 0,
                hash: None,
                in_free_queue: false,
            }); // block 0 reserved
            let usable_hbm = hbm_n.saturating_sub(1);
            let mut hbm_free = VecDeque::with_capacity(usable_hbm);
            for id in 1..hbm_n {
                metas.push(BlockMeta {
                    ref_count: 0,
                    pin_ref_count: 0,
                    hash: None,
                    in_free_queue: true,
                });
                hbm_free.push_back(id as i32);
            }
            let mut ram_free = VecDeque::with_capacity(ram_n);
            for id in hbm_n..total_n {
                metas.push(BlockMeta {
                    ref_count: 0,
                    pin_ref_count: 0,
                    hash: None,
                    in_free_queue: true,
                });
                ram_free.push_back(id as i32);
            }
            (metas, hbm_free, ram_free, usable_hbm, ram_n)
        };
        let (swa_blocks, swa_free, _, free_swa_count, _) = init_pool(total_swa_blocks, 0);
        let (c1_blocks, c1_free, c1_ram_free, free_c1_hbm_count, free_c1_ram_count) =
            init_pool(hbm_c1_blocks, ram_c1_blocks);
        let (c2_blocks, c2_free, c2_ram_free, free_c2_hbm_count, free_c2_ram_count) =
            init_pool(hbm_c2_blocks, ram_c2_blocks);
        Self {
            block_size: KV_BLOCK_SIZE,
            total_swa_blocks,
            hbm_c1_blocks,
            total_c1_blocks: hbm_c1_blocks + ram_c1_blocks,
            hbm_c2_blocks,
            total_c2_blocks: hbm_c2_blocks + ram_c2_blocks,
            force_ram_long_kv,
            swa_blocks,
            swa_free,
            free_swa_count,
            c1_blocks,
            c1_free,
            c1_ram_free,
            free_c1_count: free_c1_hbm_count + free_c1_ram_count,
            free_c1_hbm_count,
            free_c1_ram_count,
            c2_blocks,
            c2_free,
            c2_ram_free,
            free_c2_count: free_c2_hbm_count + free_c2_ram_count,
            free_c2_hbm_count,
            free_c2_ram_count,
            apc_map: HashMap::new(),
            kdn_map: HashMap::new(),
            apc_to_kdn: HashMap::new(),
            pins: HashMap::new(),
            pin_order: VecDeque::new(),
            pin_seq: 0,
            pinned_swa_blocks: 0,
            pinned_c1_blocks: 0,
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
        }
    }

    #[inline]
    pub fn is_ram_c1_block(&self, bid: i32) -> bool {
        bid >= self.hbm_c1_blocks as i32
    }

    #[inline]
    pub fn is_ram_c2_block(&self, bid: i32) -> bool {
        bid >= self.hbm_c2_blocks as i32
    }

    #[inline]
    fn dec_free_c1(&mut self, bid: i32) {
        self.free_c1_count = self.free_c1_count.saturating_sub(1);
        if self.is_ram_c1_block(bid) {
            self.free_c1_ram_count = self.free_c1_ram_count.saturating_sub(1);
        } else {
            self.free_c1_hbm_count = self.free_c1_hbm_count.saturating_sub(1);
        }
    }

    #[inline]
    fn inc_free_c1(&mut self, bid: i32) {
        self.free_c1_count += 1;
        if self.is_ram_c1_block(bid) {
            self.free_c1_ram_count += 1;
        } else {
            self.free_c1_hbm_count += 1;
        }
    }

    #[inline]
    fn dec_free_c2(&mut self, bid: i32) {
        self.free_c2_count = self.free_c2_count.saturating_sub(1);
        if self.is_ram_c2_block(bid) {
            self.free_c2_ram_count = self.free_c2_ram_count.saturating_sub(1);
        } else {
            self.free_c2_hbm_count = self.free_c2_hbm_count.saturating_sub(1);
        }
    }

    #[inline]
    fn inc_free_c2(&mut self, bid: i32) {
        self.free_c2_count += 1;
        if self.is_ram_c2_block(bid) {
            self.free_c2_ram_count += 1;
        } else {
            self.free_c2_hbm_count += 1;
        }
    }

    pub fn usable_hbm_c1_blocks(&self) -> usize {
        self.hbm_c1_blocks.saturating_sub(1)
    }

    pub fn usable_ram_c1_blocks(&self) -> usize {
        self.total_c1_blocks.saturating_sub(self.hbm_c1_blocks)
    }

    pub fn usable_hbm_c2_blocks(&self) -> usize {
        self.hbm_c2_blocks.saturating_sub(1)
    }

    pub fn usable_ram_c2_blocks(&self) -> usize {
        self.total_c2_blocks.saturating_sub(self.hbm_c2_blocks)
    }

    pub fn free_hbm_c1_blocks(&self) -> usize {
        self.free_c1_hbm_count
    }

    pub fn free_ram_c1_blocks(&self) -> usize {
        self.free_c1_ram_count
    }

    pub fn free_hbm_c2_blocks(&self) -> usize {
        self.free_c2_hbm_count
    }

    pub fn free_ram_c2_blocks(&self) -> usize {
        self.free_c2_ram_count
    }

    /// Long-context usable block capacity (C1 blocks, 128 tokens each).
    pub fn usable_blocks(&self) -> usize {
        self.usable_c1_blocks()
    }

    pub fn usable_swa_blocks(&self) -> usize {
        self.total_swa_blocks.saturating_sub(1)
    }

    pub fn usable_c1_blocks(&self) -> usize {
        self.total_c1_blocks.saturating_sub(1)
    }

    pub fn usable_c2_blocks(&self) -> usize {
        self.total_c2_blocks.saturating_sub(1)
    }

    pub fn free_swa_blocks(&self) -> usize {
        self.free_swa_count
    }

    pub fn free_c1_blocks(&self) -> usize {
        self.free_c1_count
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

    pub fn pinned_c1_block_count(&self) -> usize {
        self.pinned_c1_blocks
    }

    pub fn apc_chunk_count(&self) -> usize {
        self.apc_map.len()
    }

    /// Read-only deep prefix cache hit probe (zero state mutation, zero metric inflation).
    /// Returns exact resumable cached token count (multiple of 256) where ALL chunks `0..m` are
    /// resident in C1+C2 AND the trailing chunk `m-1` has its live 128-token SWA window resident.
    pub fn probe_prefix_hit_tokens(&self, prompt_tokens: &[i32]) -> usize {
        let max_chunks = if prompt_tokens.len() <= 1 {
            0
        } else {
            (prompt_tokens.len() - 1) / 256
        };
        let mut parent = 0u64;
        let mut last_resumable = 0usize;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            if let Some(entry) = self.apc_map.get(&h) {
                if entry.swa_b1 > 0 {
                    last_resumable = c + 1;
                }
                parent = h;
            } else {
                break;
            }
        }
        last_resumable * 256
    }

    /// Pin all currently APC-cached 256-token chunks of `prompt_tokens` under `ctx_id` for `ttl`,
    /// protecting all C1 + C2 blocks AND the single trailing SWA block (`swa_b1` of the final
    /// matched chunk) so resuming this 1M-scale context needs ONLY 1 pinned SWA block (`5.375 MiB`)!
    /// Caps pinned residency at 75% of usable C1 & SWA blocks so active sequences keep headroom.
    /// Returns `(pinned_tokens, pinned_c1_blocks_for_ctx)`.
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
        let mut matched: Vec<ApcChunkEntry> = Vec::new();
        let mut last_resumable = 0usize;
        let mut parent = 0u64;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            let Some(&entry) = self.apc_map.get(&h) else {
                break;
            };
            matched.push(entry);
            if entry.swa_b1 > 0 {
                last_resumable = c + 1;
            }
            parent = h;
        }
        matched.truncate(last_resumable);
        if matched.is_empty() {
            return (0, 0);
        }

        let max_pinned_c1 = (self.usable_c1_blocks() * 3) / 4;
        let max_pinned_swa = (self.usable_swa_blocks() * 3) / 4;

        // Trim `matched` down to fit within 75% C1 cap while ensuring final chunk still has `swa_b1 > 0`
        let mut allowed_len = 0usize;
        let mut add_c1 = 0usize;
        for (idx, e) in matched.iter().enumerate() {
            let inc = usize::from(self.c1_blocks[e.c1_b0 as usize].pin_ref_count == 0)
                + usize::from(self.c1_blocks[e.c1_b1 as usize].pin_ref_count == 0);
            if self.pinned_c1_blocks + add_c1 + inc > max_pinned_c1 {
                break;
            }
            add_c1 += inc;
            if e.swa_b1 > 0 {
                allowed_len = idx + 1;
            }
        }
        matched.truncate(allowed_len);
        if matched.is_empty() {
            return (0, 0);
        }

        let tail_swa = matched.last().unwrap().swa_b1;
        let new_pin_swa = usize::from(tail_swa > 0 && self.swa_blocks[tail_swa as usize].pin_ref_count == 0);
        if self.pinned_swa_blocks + new_pin_swa > max_pinned_swa {
            return (0, 0);
        }

        let mut c1_out = Vec::with_capacity(matched.len() * 2);
        let mut c2_out = Vec::with_capacity(matched.len());
        let mut swa_out = Vec::with_capacity(1);

        for e in &matched {
            for &b in &[e.c1_b0, e.c1_b1] {
                let was_free = self.c1_blocks[b as usize].ref_count == 0;
                if was_free {
                    self.dec_free_c1(b);
                }
                let m = &mut self.c1_blocks[b as usize];
                if m.pin_ref_count == 0 {
                    self.pinned_c1_blocks += 1;
                }
                m.ref_count += 1;
                m.pin_ref_count += 1;
                c1_out.push(b);
            }
            {
                let b = e.c2_b;
                let was_free = self.c2_blocks[b as usize].ref_count == 0;
                if was_free {
                    self.dec_free_c2(b);
                }
                let mc = &mut self.c2_blocks[b as usize];
                mc.ref_count += 1;
                mc.pin_ref_count += 1;
                c2_out.push(b);
            }
        }
        if tail_swa > 0 {
            let ms = &mut self.swa_blocks[tail_swa as usize];
            if ms.ref_count == 0 {
                self.free_swa_count = self.free_swa_count.saturating_sub(1);
            }
            if ms.pin_ref_count == 0 {
                self.pinned_swa_blocks += 1;
            }
            ms.ref_count += 1;
            ms.pin_ref_count += 1;
            swa_out.push(tail_swa);
        }

        let pinned_tokens = c2_out.len() * 256;
        let pinned_c1 = c1_out.len();
        self.pin_seq = self.pin_seq.wrapping_add(1);
        let seq = self.pin_seq;
        let expires_at = now + ttl;
        self.pins.insert(
            ctx_id.clone(),
            PinnedPrefix {
                swa_blocks: swa_out,
                c1_blocks: c1_out,
                c2_blocks: c2_out,
                expires_at,
                seq,
            },
        );
        self.pin_order.push_back((ctx_id, seq));
        (pinned_tokens, pinned_c1)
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
        for &bid in &entry.c1_blocks {
            if bid <= 0 {
                continue;
            }
            let m = &mut self.c1_blocks[bid as usize];
            if m.pin_ref_count > 0 {
                m.pin_ref_count -= 1;
                if m.pin_ref_count == 0 {
                    self.pinned_c1_blocks = self.pinned_c1_blocks.saturating_sub(1);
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
        self.free_sequence_blocks(&entry.swa_blocks, &entry.c1_blocks, &entry.c2_blocks);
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
        if let Some(entry) = self.apc_map.remove(&h) {
            if self.c1_blocks[entry.c1_b0 as usize].hash == Some(h) {
                self.c1_blocks[entry.c1_b0 as usize].hash = None;
            }
            if self.c1_blocks[entry.c1_b1 as usize].hash == Some(h) {
                self.c1_blocks[entry.c1_b1 as usize].hash = None;
            }
            if self.c2_blocks[entry.c2_b as usize].hash == Some(h) {
                self.c2_blocks[entry.c2_b as usize].hash = None;
            }
            if entry.swa_b1 > 0 && self.swa_blocks[entry.swa_b1 as usize].hash == Some(h) {
                self.swa_blocks[entry.swa_b1 as usize].hash = None;
            }
        }
        if let Some(cid) = self.apc_to_kdn.remove(&h) {
            self.kdn_map.remove(&cid);
        }
    }

    /// Allocate one SWA block from the SWA ring pool.
    /// Reusing an SWA block ONLY detaches `swa_b1` from its old APC chunk without evicting C1+C2!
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
                if let Some(entry) = self.apc_map.get_mut(&h) {
                    if entry.swa_b1 == bid {
                        entry.swa_b1 = 0;
                    }
                }
                if let Some(&cid) = self.apc_to_kdn.get(&h) {
                    if let Some(kdn) = self.kdn_map.get_mut(&cid) {
                        if kdn.blocks.swa_b1 == bid {
                            kdn.blocks.swa_b1 = 0;
                        }
                    }
                }
            }
            return Ok(bid);
        }
        bail!(
            "SWA KV cache OOM: no free blocks (total_swa={})",
            self.total_swa_blocks
        )
    }

    fn pop_c1_from_queue(&mut self, from_ram: bool) -> Option<i32> {
        loop {
            let bid = if from_ram {
                self.c1_ram_free.pop_front()?
            } else {
                self.c1_free.pop_front()?
            };
            let m = &mut self.c1_blocks[bid as usize];
            m.in_free_queue = false;
            if m.ref_count > 0 {
                continue;
            }
            let old_h = m.hash.take();
            m.ref_count = 1;
            self.dec_free_c1(bid);
            if let Some(h) = old_h {
                self.evict_apc_entry(h);
            }
            return Some(bid);
        }
    }

    fn pop_c2_from_queue(&mut self, from_ram: bool) -> Option<i32> {
        loop {
            let bid = if from_ram {
                self.c2_ram_free.pop_front()?
            } else {
                self.c2_free.pop_front()?
            };
            let m = &mut self.c2_blocks[bid as usize];
            m.in_free_queue = false;
            if m.ref_count > 0 {
                continue;
            }
            let old_h = m.hash.take();
            m.ref_count = 1;
            self.dec_free_c2(bid);
            if let Some(h) = old_h {
                self.evict_apc_entry(h);
            }
            return Some(bid);
        }
    }

    pub fn alloc_c1_block(&mut self) -> Result<i32> {
        let first = self.force_ram_long_kv;
        if let Some(bid) = self.pop_c1_from_queue(first) {
            return Ok(bid);
        }
        if let Some(bid) = self.pop_c1_from_queue(!first) {
            return Ok(bid);
        }
        bail!(
            "C1 KV cache OOM: no free blocks (hbm_c1={}, total_c1={})",
            self.hbm_c1_blocks,
            self.total_c1_blocks
        )
    }

    pub fn alloc_c2_block(&mut self) -> Result<i32> {
        let first = self.force_ram_long_kv;
        if let Some(bid) = self.pop_c2_from_queue(first) {
            return Ok(bid);
        }
        if let Some(bid) = self.pop_c2_from_queue(!first) {
            return Ok(bid);
        }
        bail!(
            "C2 KV cache OOM: no free blocks (hbm_c2={}, total_c2={})",
            self.hbm_c2_blocks,
            self.total_c2_blocks
        )
    }

    /// Match full 256-token APC chunks. Always leaves at least 1 token uncached.
    /// Claims ALL matched C1 & C2 blocks AND ONLY the single trailing `swa_b1` of the final
    /// matched chunk (`swa_out` has `0` for earlier retired SWA slots and `swa_b1` at the last slot!).
    /// Returns `(matched_swa_blocks, matched_c1_blocks, matched_c2_blocks, matched_tokens, last_parent_hash)`.
    pub fn match_prefix(&mut self, prompt_tokens: &[i32]) -> (Vec<i32>, Vec<i32>, Vec<i32>, usize, u64) {
        let max_chunks = if prompt_tokens.len() <= 1 {
            0
        } else {
            (prompt_tokens.len() - 1) / 256
        };
        let mut raw_matches: Vec<(u64, ApcChunkEntry)> = Vec::new();
        let mut last_resumable = 0usize;
        let mut parent = 0u64;
        for c in 0..max_chunks {
            let chunk = &prompt_tokens[c * 256..(c + 1) * 256];
            let h = Self::hash_256(parent, chunk);
            self.prefix_cache_queries += 256;
            if let Some(&entry) = self.apc_map.get(&h) {
                raw_matches.push((h, entry));
                if entry.swa_b1 > 0 {
                    last_resumable = c + 1;
                }
                parent = h;
            } else {
                break;
            }
        }
        raw_matches.truncate(last_resumable);
        if raw_matches.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new(), 0, 0);
        }

        let n = raw_matches.len();
        let mut swa_out = vec![0i32; n * 2];
        let mut c1_out = Vec::with_capacity(n * 2);
        let mut c2_out = Vec::with_capacity(n);
        let mut last_hash = 0u64;

        for (idx, &(h, entry)) in raw_matches.iter().enumerate() {
            for &b in &[entry.c1_b0, entry.c1_b1] {
                if self.c1_blocks[b as usize].ref_count == 0 {
                    self.dec_free_c1(b);
                }
                self.c1_blocks[b as usize].ref_count += 1;
                c1_out.push(b);
            }
            if self.c2_blocks[entry.c2_b as usize].ref_count == 0 {
                self.dec_free_c2(entry.c2_b);
            }
            self.c2_blocks[entry.c2_b as usize].ref_count += 1;
            c2_out.push(entry.c2_b);

            if idx + 1 == n && entry.swa_b1 > 0 {
                let sb = entry.swa_b1;
                if self.swa_blocks[sb as usize].ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                self.swa_blocks[sb as usize].ref_count += 1;
                swa_out[2 * idx + 1] = sb;
            }
            self.prefix_cache_hits += 256;
            last_hash = h;
        }
        let matched_tokens = n * 256;
        (swa_out, c1_out, c2_out, matched_tokens, last_hash)
    }

    /// Seal a newly filled 256-token APC chunk `(c1_b0, c1_b1, c2_b)` plus optional trailing
    /// 128-token SWA block `swa_b1` (`0` if not retained).
    pub fn seal_256_chunk(&mut self, c1_b0: i32, c1_b1: i32, c2_b: i32, swa_b1: i32, hash: u64) {
        if let Some(existing) = self.apc_map.get_mut(&hash) {
            // If an existing APC chunk lost its SWA tail earlier, re-attach the newly computed `swa_b1`!
            if existing.swa_b1 == 0
                && swa_b1 > 0
                && (swa_b1 as usize) < self.total_swa_blocks
                && self.swa_blocks[swa_b1 as usize].hash.is_none()
            {
                self.swa_blocks[swa_b1 as usize].hash = Some(hash);
                existing.swa_b1 = swa_b1;
                if let Some(&cid) = self.apc_to_kdn.get(&hash) {
                    if let Some(kdn) = self.kdn_map.get_mut(&cid) {
                        kdn.blocks.swa_b1 = swa_b1;
                    }
                }
            }
            return;
        }
        if self.c1_blocks[c1_b0 as usize].hash.is_none()
            && self.c1_blocks[c1_b1 as usize].hash.is_none()
            && self.c2_blocks[c2_b as usize].hash.is_none()
        {
            self.c1_blocks[c1_b0 as usize].hash = Some(hash);
            self.c1_blocks[c1_b1 as usize].hash = Some(hash);
            self.c2_blocks[c2_b as usize].hash = Some(hash);
            let attached_swa = if swa_b1 > 0
                && (swa_b1 as usize) < self.total_swa_blocks
                && self.swa_blocks[swa_b1 as usize].hash.is_none()
            {
                self.swa_blocks[swa_b1 as usize].hash = Some(hash);
                swa_b1
            } else {
                0
            };
            self.apc_map.insert(
                hash,
                ApcChunkEntry {
                    c1_b0,
                    c1_b1,
                    c2_b,
                    swa_b1: attached_swa,
                },
            );
        }
    }

    /// Seal a 256-token APC chunk and also index it under its canonical `LMKDN` `ChunkId`
    /// so it is immediately discoverable via `/v1/oasp/kv/directory` and `/v1/oasp/kv/export`.
    #[allow(clippy::too_many_arguments)]
    pub fn seal_256_chunk_with_kdn(
        &mut self,
        c1_b0: i32,
        c1_b1: i32,
        c2_b: i32,
        swa_b1: i32,
        hash: u64,
        chunk_id: ChunkId,
        prefix_tokens: usize,
        now_ms: u64,
    ) {
        self.seal_256_chunk(c1_b0, c1_b1, c2_b, swa_b1, hash);
        if let Some(&e) = self.apc_map.get(&hash) {
            let entry = KdnResidentEntry {
                chunk_id,
                apc_hash: hash,
                blocks: AscendChunkBlocks {
                    c1_b0: e.c1_b0,
                    c1_b1: e.c1_b1,
                    c2_b: e.c2_b,
                    swa_b1: e.swa_b1,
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
            if let Some(&e) = self.apc_map.get(&h) {
                out.push((
                    c,
                    h,
                    AscendChunkBlocks {
                        c1_b0: e.c1_b0,
                        c1_b1: e.c1_b1,
                        c2_b: e.c2_b,
                        swa_b1: e.swa_b1,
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

    /// Allocate (or reuse if already cached) physical `(c1_b0, c1_b1, c2_b, optional swa_b1)` blocks
    /// for an incoming `LMKDN001` chunk, seal it into BOTH `apc_map` and `kdn_map`, and leave its
    /// active `ref_count == 0` in the warm APC pool.
    ///
    /// Pass `need_swa_b1 = true` when the incoming frame carries a trailing 128-token `swa_window`
    /// (typically only the final chunk under `FullLossless`).
    /// Returns `(blocks, needs_scatter)` where `needs_scatter == false` indicates full dedup hit.
    pub fn allocate_and_seal_kdn_chunk(
        &mut self,
        chunk_id: ChunkId,
        apc_hash: Option<u64>,
        prefix_tokens: usize,
        wire_bytes: u64,
        need_swa_b1: bool,
        now_ms: u64,
    ) -> Result<(AscendChunkBlocks, bool)> {
        if let Some(existing) = self.kdn_map.get(&chunk_id).cloned() {
            let mut blks = existing.blocks;
            let mut need_write = false;
            if need_swa_b1 && blks.swa_b1 == 0 {
                let sb = loop {
                    match self.alloc_swa_block() {
                        Ok(b) => break b,
                        Err(e) => {
                            if !self.evict_oldest_pin() {
                                return Err(e);
                            }
                        }
                    }
                };
                self.swa_blocks[sb as usize].hash = Some(existing.apc_hash);
                if let Some(ae) = self.apc_map.get_mut(&existing.apc_hash) {
                    ae.swa_b1 = sb;
                }
                blks.swa_b1 = sb;
                self.free_sequence_blocks(&[sb], &[], &[]);
                need_write = true;
            }
            if let Some(e) = self.kdn_map.get_mut(&chunk_id) {
                e.last_hit_unix_ms = now_ms;
                e.blocks = blks;
                if wire_bytes > 0 {
                    e.wire_bytes = wire_bytes;
                }
            }
            return Ok((blks, need_write));
        }

        let hash = apc_hash.unwrap_or_else(|| chunk_id.fast_u64() ^ 0x4b44_4e31_0000_0001u64);
        if let Some(&ae) = self.apc_map.get(&hash) {
            let mut blks = AscendChunkBlocks {
                c1_b0: ae.c1_b0,
                c1_b1: ae.c1_b1,
                c2_b: ae.c2_b,
                swa_b1: ae.swa_b1,
            };
            let mut need_write = false;
            if need_swa_b1 && blks.swa_b1 == 0 {
                let sb = loop {
                    match self.alloc_swa_block() {
                        Ok(b) => break b,
                        Err(e) => {
                            if !self.evict_oldest_pin() {
                                return Err(e);
                            }
                        }
                    }
                };
                self.swa_blocks[sb as usize].hash = Some(hash);
                if let Some(ae_mut) = self.apc_map.get_mut(&hash) {
                    ae_mut.swa_b1 = sb;
                }
                blks.swa_b1 = sb;
                self.free_sequence_blocks(&[sb], &[], &[]);
                need_write = true;
            }
            self.apc_to_kdn.insert(hash, chunk_id);
            self.kdn_map.insert(
                chunk_id,
                KdnResidentEntry {
                    chunk_id,
                    apc_hash: hash,
                    blocks: blks,
                    prefix_tokens,
                    wire_bytes,
                    last_hit_unix_ms: now_ms,
                },
            );
            return Ok((blks, need_write));
        }

        let c1_b0 = loop {
            match self.alloc_c1_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        return Err(e);
                    }
                }
            }
        };
        let c1_b1 = loop {
            match self.alloc_c1_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        self.free_sequence_blocks(&[], &[c1_b0], &[]);
                        return Err(e);
                    }
                }
            }
        };
        let c2_b = loop {
            match self.alloc_c2_block() {
                Ok(b) => break b,
                Err(e) => {
                    if !self.evict_oldest_pin() {
                        self.free_sequence_blocks(&[], &[c1_b0, c1_b1], &[]);
                        return Err(e);
                    }
                }
            }
        };
        let swa_b1 = if need_swa_b1 {
            loop {
                match self.alloc_swa_block() {
                    Ok(b) => break b,
                    Err(e) => {
                        if !self.evict_oldest_pin() {
                            self.free_sequence_blocks(&[], &[c1_b0, c1_b1], &[c2_b]);
                            return Err(e);
                        }
                    }
                }
            }
        } else {
            0
        };

        self.seal_256_chunk(c1_b0, c1_b1, c2_b, swa_b1, hash);
        let blocks = AscendChunkBlocks {
            c1_b0,
            c1_b1,
            c2_b,
            swa_b1,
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
        if swa_b1 > 0 {
            self.free_sequence_blocks(&[swa_b1], &[c1_b0, c1_b1], &[c2_b]);
        } else {
            self.free_sequence_blocks(&[], &[c1_b0, c1_b1], &[c2_b]);
        }
        Ok((blocks, true))
    }

    /// Pin an explicit list of imported `AscendChunkBlocks` under `ctx_id` for `ttl`, respecting
    /// the 75% usable-block pin cap. Returns number of C1 blocks pinned.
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
        let max_pinned_c1 = (self.usable_c1_blocks() * 3) / 4;
        let max_pinned_swa = (self.usable_swa_blocks() * 3) / 4;
        let mut swa_out = Vec::new();
        let mut c1_out = Vec::with_capacity(blocks.len() * 2);
        let mut c2_out = Vec::with_capacity(blocks.len());
        for &blk in blocks {
            if blk.c1_b0 <= 0
                || blk.c1_b1 <= 0
                || blk.c2_b <= 0
                || (blk.c1_b0 as usize) >= self.total_c1_blocks
                || (blk.c1_b1 as usize) >= self.total_c1_blocks
                || (blk.c2_b as usize) >= self.total_c2_blocks
                || (blk.swa_b1 > 0 && (blk.swa_b1 as usize) >= self.total_swa_blocks)
            {
                continue;
            }
            let new_pin_c1 = usize::from(self.c1_blocks[blk.c1_b0 as usize].pin_ref_count == 0)
                + usize::from(self.c1_blocks[blk.c1_b1 as usize].pin_ref_count == 0);
            if self.pinned_c1_blocks + new_pin_c1 > max_pinned_c1 {
                break;
            }
            let new_pin_swa = usize::from(
                blk.swa_b1 > 0 && self.swa_blocks[blk.swa_b1 as usize].pin_ref_count == 0,
            );
            if self.pinned_swa_blocks + new_pin_swa > max_pinned_swa {
                break;
            }
            for &b in &[blk.c1_b0, blk.c1_b1] {
                let was_free = self.c1_blocks[b as usize].ref_count == 0;
                if was_free {
                    self.dec_free_c1(b);
                }
                let m = &mut self.c1_blocks[b as usize];
                if m.pin_ref_count == 0 {
                    self.pinned_c1_blocks += 1;
                }
                m.ref_count += 1;
                m.pin_ref_count += 1;
                c1_out.push(b);
            }
            {
                let b = blk.c2_b;
                let was_free = self.c2_blocks[b as usize].ref_count == 0;
                if was_free {
                    self.dec_free_c2(b);
                }
                let mc = &mut self.c2_blocks[b as usize];
                mc.ref_count += 1;
                mc.pin_ref_count += 1;
                c2_out.push(b);
            }
            if blk.swa_b1 > 0 {
                let ms = &mut self.swa_blocks[blk.swa_b1 as usize];
                if ms.ref_count == 0 {
                    self.free_swa_count = self.free_swa_count.saturating_sub(1);
                }
                if ms.pin_ref_count == 0 {
                    self.pinned_swa_blocks += 1;
                }
                ms.ref_count += 1;
                ms.pin_ref_count += 1;
                swa_out.push(blk.swa_b1);
            }
        }
        if c1_out.is_empty() {
            return 0;
        }
        let pinned_c1 = c1_out.len();
        self.pin_seq = self.pin_seq.wrapping_add(1);
        let seq = self.pin_seq;
        self.pins.insert(
            ctx_id.clone(),
            PinnedPrefix {
                swa_blocks: swa_out,
                c1_blocks: c1_out,
                c2_blocks: c2_out,
                expires_at: now + ttl,
                seq,
            },
        );
        self.pin_order.push_back((ctx_id, seq));
        pinned_c1
    }

    /// Snapshot live resident canonical `LMKDN` chunks for `GET /v1/oasp/kv/directory`.
    pub fn directory_entries(&self, model_id: &str, profile_id: &str) -> Vec<KvDirectoryEntry> {
        let mut out: Vec<KvDirectoryEntry> = self
            .kdn_map
            .values()
            .filter(|e| self.apc_map.contains_key(&e.apc_hash))
            .map(|e| {
                let pinned = self
                    .c1_blocks
                    .get(e.blocks.c1_b0 as usize)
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

    /// Immediately recycle SWA blocks strictly before `keep_from_blk` in a running sequence's
    /// `swa_table`, returning them to `swa_free` (preserving any APC `hash` so they stay warm in
    /// LRU until needed) and zeroing their retired entries in `swa_table`.
    pub fn recycle_seq_swa_before(&mut self, swa_table: &mut [i32], keep_from_blk: usize) -> usize {
        self.recycle_seq_swa_before_preserving(
            swa_table,
            keep_from_blk,
            &std::collections::HashSet::new(),
        )
    }

    /// Recycle SWA ring blocks strictly before `keep_from_blk`, while preserving trailing `swa_b1`
    /// blocks (`slot_i = chunk_idx * 2 + 1`) of semantic anchor chunks so explicit and auto-detected
    /// semantic boundaries retain lossless 128-token `SwaWindow` snapshots in HBM APC and L2/L3 KV.
    pub fn recycle_seq_swa_before_preserving(
        &mut self,
        swa_table: &mut [i32],
        keep_from_blk: usize,
        preserve_chunks: &std::collections::HashSet<usize>,
    ) -> usize {
        let limit = keep_from_blk.min(swa_table.len());
        let mut recycled = 0usize;
        for (slot_i, slot) in swa_table[..limit].iter_mut().enumerate() {
            if slot_i % 2 == 1 && preserve_chunks.contains(&(slot_i / 2)) {
                continue;
            }
            let bid = *slot;
            if bid > 0 {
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
                *slot = 0;
                recycled += 1;
            }
        }
        recycled
    }

    pub fn free_sequence_blocks(&mut self, swa_table: &[i32], c1_table: &[i32], c2_table: &[i32]) {
        for &bid in swa_table {
            if bid <= 0 {
                continue;
            }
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
        for &bid in c1_table {
            if bid <= 0 {
                continue;
            }
            let is_ram = self.is_ram_c1_block(bid);
            let m = &mut self.c1_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    let push = !m.in_free_queue;
                    m.in_free_queue = true;
                    self.inc_free_c1(bid);
                    if push {
                        if is_ram {
                            self.c1_ram_free.push_back(bid);
                        } else {
                            self.c1_free.push_back(bid);
                        }
                    }
                }
            }
        }
        for &bid in c2_table {
            if bid <= 0 {
                continue;
            }
            let is_ram = self.is_ram_c2_block(bid);
            let m = &mut self.c2_blocks[bid as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                if m.ref_count == 0 {
                    let push = !m.in_free_queue;
                    m.in_free_queue = true;
                    self.inc_free_c2(bid);
                    if push {
                        if is_ram {
                            self.c2_ram_free.push_back(bid);
                        } else {
                            self.c2_free.push_back(bid);
                        }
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
    fn recommend_blocks_3pool_fits_1m_in_8gib_hbm() {
        // 8x910B2 NPU 0 (~9.7 GiB free before KV, 2.0 GiB reserve => ~7.7 GiB usable)
        let free = 9700 * 1024 * 1024usize;
        let reserve = 2048 * 1024 * 1024usize;
        let (swa, c1, c2) = KvCachePool::recommend_blocks(free, reserve, 1_048_576, true);
        assert!(swa >= 256, "swa={swa} too small");
        assert!(c1 >= 8192, "c1={c1} must cover 1M tokens");
        assert!(c2 >= 4096, "c2={c2} must cover 1M tokens");
        assert_eq!(c1, c2 * 2);
        let bytes = swa * (43 * 128 * 512 * 2)
            + c1 * (128 * 512 * 2 + 128 * 128 + 128 * 2)
            + c2 * 3 * (128 * 512 * 2 + 128 * 128 + 128 * 2);
        assert!(bytes <= free - reserve, "bytes={bytes} > usable={}", free - reserve);
    }

    #[test]
    fn prefix_block_manager_exact_free_counts_and_no_queue_dups() {
        let mut mgr = PrefixBlockManager::new_3pool(9, 9, 9); // block 0 reserved, 8 usable each
        assert_eq!(mgr.usable_swa_blocks(), 8);
        assert_eq!(mgr.usable_c1_blocks(), 8);
        assert_eq!(mgr.usable_c2_blocks(), 8);

        let sb1 = mgr.alloc_swa_block().unwrap();
        let c1_0 = mgr.alloc_c1_block().unwrap();
        let c1_1 = mgr.alloc_c1_block().unwrap();
        let c2 = mgr.alloc_c2_block().unwrap();
        assert_eq!(mgr.free_swa_blocks(), 7);
        assert_eq!(mgr.free_c1_blocks(), 6);
        assert_eq!(mgr.free_c2_blocks(), 7);

        let toks: Vec<i32> = (0..300).collect();
        let h = PrefixBlockManager::hash_256(0, &toks[..256]);
        mgr.seal_256_chunk(c1_0, c1_1, c2, sb1, h);

        // Release blocks -> ref_count=0, still cached in APC!
        mgr.free_sequence_blocks(&[0, sb1], &[c1_0, c1_1], &[c2]);
        assert_eq!(mgr.free_swa_blocks(), 8);
        assert_eq!(mgr.free_c1_blocks(), 8);
        assert_eq!(mgr.free_c2_blocks(), 8);

        // Repeatedly match_prefix & release 20 times -> free_queue must NOT accumulate duplicates!
        for _ in 0..20 {
            let (ms, mc1, mc2, matched, _) = mgr.match_prefix(&toks);
            assert_eq!(matched, 256);
            assert_eq!(ms, vec![0, sb1]);
            assert_eq!(mc1, vec![c1_0, c1_1]);
            assert_eq!(mc2, vec![c2]);
            assert_eq!(mgr.free_swa_blocks(), 7);
            assert_eq!(mgr.free_c1_blocks(), 6);
            assert_eq!(mgr.free_c2_blocks(), 7);
            mgr.free_sequence_blocks(&ms, &mc1, &mc2);
            assert_eq!(mgr.free_swa_blocks(), 8);
            assert_eq!(mgr.free_c1_blocks(), 8);
            assert_eq!(mgr.free_c2_blocks(), 8);
            assert!(mgr.swa_free.len() <= 8);
            assert!(mgr.c1_free.len() <= 8);
            assert!(mgr.c2_free.len() <= 8);
        }

        // Exhaust all 8 C1 blocks (evicting APC) -> 9th must fail cleanly with OOM,
        // then freeing 1 block allows immediate re-allocation.
        let mut held = Vec::new();
        for _ in 0..8 {
            held.push(mgr.alloc_c1_block().unwrap());
        }
        assert_eq!(mgr.free_c1_blocks(), 0);
        assert!(mgr.alloc_c1_block().is_err());

        mgr.free_sequence_blocks(&[], &[held.pop().unwrap()], &[]);
        assert_eq!(mgr.free_c1_blocks(), 1);
        assert!(mgr.alloc_c1_block().is_ok());
        assert_eq!(mgr.free_c1_blocks(), 0);
    }

    #[test]
    fn swa_ring_recycling_scales_to_1m_with_tiny_swa_pool_and_1_block_apc_hit() {
        // Tiny SWA pool (17 = 16 usable) + large C1 (8257) + C2 (4129): simulate a 1,048,576-token prefill!
        let mut mgr = PrefixBlockManager::new_3pool(17, 8257, 4129);
        let mut seq_swa: Vec<i32> = Vec::new();
        let mut seq_c1: Vec<i32> = Vec::new();
        let mut seq_c2: Vec<i32> = Vec::new();
        let mut parent = 0u64;
        let total_chunks = 4096usize; // 4096 * 256 = 1,048,576 tokens!
        let mut prompt = Vec::with_capacity(total_chunks * 256 + 1);
        for c in 0..total_chunks {
            for t in 0..256 {
                prompt.push(((c * 256 + t) % 100_000) as i32);
            }
            // Allocate 2 SWA + 2 C1 + 1 C2 for this 256-tok chunk
            let s0 = mgr.alloc_swa_block().unwrap();
            let s1 = mgr.alloc_swa_block().unwrap();
            let c1_0 = mgr.alloc_c1_block().unwrap();
            let c1_1 = mgr.alloc_c1_block().unwrap();
            let c2 = mgr.alloc_c2_block().unwrap();
            seq_swa.push(s0);
            seq_swa.push(s1);
            seq_c1.push(c1_0);
            seq_c1.push(c1_1);
            seq_c2.push(c2);
            let h = PrefixBlockManager::hash_256(parent, &prompt[c * 256..(c + 1) * 256]);
            mgr.seal_256_chunk(c1_0, c1_1, c2, s1, h);
            parent = h;
            let computed = (c + 1) * 256;
            let keep_from = computed.saturating_sub(256) / KV_BLOCK_SIZE;
            mgr.recycle_seq_swa_before(&mut seq_swa, keep_from);
            // Active SWA residency NEVER exceeds 2 blocks even at 1M tokens!
            assert!(mgr.free_swa_blocks() >= 14);
        }
        prompt.push(999);
        // Sequence finishes and frees its remaining 2 SWA blocks + all 8192 C1 + 4096 C2
        mgr.free_sequence_blocks(&seq_swa, &seq_c1, &seq_c2);
        assert_eq!(mgr.free_swa_blocks(), 16);
        assert_eq!(mgr.free_c1_blocks(), 8256);
        assert_eq!(mgr.free_c2_blocks(), 4128);

        // Next request with the exact 1M prefix hits ALL 1,048,576 tokens using ONLY 1 SWA block!!
        let (ms, mc1, mc2, matched, _) = mgr.match_prefix(&prompt);
        assert_eq!(matched, 1_048_576);
        assert_eq!(mc1.len(), 8192);
        assert_eq!(mc2.len(), 4096);
        assert_eq!(ms.len(), 8192);
        assert_eq!(ms.iter().filter(|&&b| b > 0).count(), 1);
        assert!(ms[8191] > 0);
        assert_eq!(mgr.free_swa_blocks(), 15); // only 1 SWA block claimed!
        mgr.free_sequence_blocks(&ms, &mc1, &mc2);
        assert_eq!(mgr.free_swa_blocks(), 16);
    }

    #[test]
    fn prefix_block_manager_oasp_kv_pin_survives_eviction_and_yields_on_oom() {
        let mut mgr = PrefixBlockManager::new_3pool(13, 13, 13); // 12 usable blocks each (75% cap = 9)
        let now = Instant::now();

        // Agent A seals 1 chunk (2 C1 + 1 C2 + 1 SWA tail) -> pins it for 30s
        let as1 = mgr.alloc_swa_block().unwrap();
        let a0 = mgr.alloc_c1_block().unwrap();
        let a1 = mgr.alloc_c1_block().unwrap();
        let ac2 = mgr.alloc_c2_block().unwrap();
        let toks_a: Vec<i32> = (1000..1300).collect();
        let ha = PrefixBlockManager::hash_256(0, &toks_a[..256]);
        mgr.seal_256_chunk(a0, a1, ac2, as1, ha);
        let (ptoks, pblks) = mgr.pin_prefix("ctx_a".into(), &toks_a, Duration::from_secs(30), now);
        assert_eq!(ptoks, 256);
        assert_eq!(pblks, 2);
        mgr.free_sequence_blocks(&[0, as1], &[a0, a1], &[ac2]);
        assert_eq!(mgr.free_c1_blocks(), 10);
        assert_eq!(mgr.free_swa_blocks(), 11);
        assert_eq!(mgr.pinned_c1_block_count(), 2);
        assert_eq!(mgr.pinned_swa_block_count(), 1);
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_a), 256);

        // Agent B seals 1 chunk WITHOUT pinning -> releases to free queue
        let bs1 = mgr.alloc_swa_block().unwrap();
        let b0 = mgr.alloc_c1_block().unwrap();
        let b1 = mgr.alloc_c1_block().unwrap();
        let bc2 = mgr.alloc_c2_block().unwrap();
        let toks_b: Vec<i32> = (2000..2300).collect();
        let hb = PrefixBlockManager::hash_256(0, &toks_b[..256]);
        mgr.seal_256_chunk(b0, b1, bc2, bs1, hb);
        mgr.free_sequence_blocks(&[0, bs1], &[b0, b1], &[bc2]);
        assert_eq!(mgr.free_c1_blocks(), 10);

        // Competing churn allocates all 10 unpinned C1 blocks -> evicts B, NEVER evicts pinned A!
        let mut churn = Vec::new();
        for _ in 0..10 {
            churn.push(mgr.alloc_c1_block().unwrap());
        }
        assert_eq!(mgr.free_c1_blocks(), 0);
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_a), 256); // pinned A survived!
        assert_eq!(mgr.probe_prefix_hit_tokens(&toks_b), 0);   // unpinned B evicted!

        // Under real active OOM (11th block needed), evict_oldest_pin gracefully yields A's blocks
        assert!(mgr.alloc_c1_block().is_err());
        assert!(mgr.evict_oldest_pin());
        assert_eq!(mgr.pinned_context_count(), 0);
        assert_eq!(mgr.pinned_c1_block_count(), 0);
        assert_eq!(mgr.pinned_swa_block_count(), 0);
        assert_eq!(mgr.free_c1_blocks(), 2);

        mgr.free_sequence_blocks(&[], &churn, &[]);
        assert_eq!(mgr.free_swa_blocks(), 12);
        assert_eq!(mgr.free_c1_blocks(), 12);
        assert_eq!(mgr.free_c2_blocks(), 12);
    }

    #[test]
    fn kdn_import_hydrates_apc_and_directory_with_coherent_eviction() {
        use lmkdn::addressing::PrefixChainHasher;
        use lmkdn::dsv41::DSV41_PROFILE_ID;

        let mut mgr = PrefixBlockManager::new_3pool(7, 7, 7); // 6 usable blocks each
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, 256).unwrap();
        let toks: Vec<i32> = (100..620).collect(); // 520 tokens -> 2 full 256-token chunks
        let cids = hasher.hash_all_full_blocks(&toks);
        assert_eq!(cids.len(), 2);

        let h0 = PrefixBlockManager::hash_256(0, &toks[0..256]);
        let h1 = PrefixBlockManager::hash_256(h0, &toks[256..512]);
        // Only the final chunk needs SWA-128 window!
        let (blk0, fresh0) = mgr
            .allocate_and_seal_kdn_chunk(cids[0], Some(h0), 256, 200_000, false, 1000)
            .unwrap();
        let (blk1, fresh1) = mgr
            .allocate_and_seal_kdn_chunk(cids[1], Some(h1), 512, 200_000, true, 1001)
            .unwrap();
        assert!(fresh0 && fresh1);
        assert_eq!(blk0.swa_b1, 0);
        assert!(blk1.swa_b1 > 0);

        // Deduplicated re-import returns exact same blocks
        let (blk0_dup, fresh0_dup) = mgr
            .allocate_and_seal_kdn_chunk(cids[0], Some(h0), 256, 200_000, false, 1002)
            .unwrap();
        assert_eq!(blk0_dup, blk0);
        assert!(!fresh0_dup);

        // Directory advertises both chunks
        let dir = mgr.directory_entries("dsv41", DSV41_PROFILE_ID);
        assert_eq!(dir.len(), 2);
        assert_eq!(dir[0].chunk_id, cids[0]);
        assert_eq!(dir[1].chunk_id, cids[1]);

        // Live match_prefix hits BOTH imported chunks immediately using ONLY 1 SWA block!
        let (swa, c1, c2, matched, _) = mgr.match_prefix(&toks);
        assert_eq!(matched, 512);
        assert_eq!(swa, vec![0, 0, 0, blk1.swa_b1]);
        assert_eq!(c1, vec![blk0.c1_b0, blk0.c1_b1, blk1.c1_b0, blk1.c1_b1]);
        assert_eq!(c2, vec![blk0.c2_b, blk1.c2_b]);
        mgr.free_sequence_blocks(&swa, &c1, &c2);

        // Exhaust all 6 C1 blocks -> evicts APC AND cleans kdn_map directory coherently!
        let mut held = Vec::new();
        for _ in 0..6 {
            held.push(mgr.alloc_c1_block().unwrap());
        }
        assert!(mgr.directory_entries("dsv41", DSV41_PROFILE_ID).is_empty());
        assert!(mgr.lookup_kdn_chunk(&cids[0]).is_none());
        mgr.free_sequence_blocks(&[], &held, &[]);
    }

    #[test]
    fn active_ram_long_kv_spillover_and_force_mode_exact_accounting() {
        // Normal spillover mode: 4 usable HBM C1 (ids 1..5) + 4 Active RAM C1 (ids 5..9)
        let mut mgr = PrefixBlockManager::new_3pool_with_ram(5, 5, 4, 3, 2, false);
        assert_eq!(mgr.usable_hbm_c1_blocks(), 4);
        assert_eq!(mgr.usable_ram_c1_blocks(), 4);
        assert_eq!(mgr.usable_c1_blocks(), 8);
        assert_eq!(mgr.free_hbm_c1_blocks(), 4);
        assert_eq!(mgr.free_ram_c1_blocks(), 4);

        let mut hbm_ids = Vec::new();
        for _ in 0..4 {
            let b = mgr.alloc_c1_block().unwrap();
            assert!(!mgr.is_ram_c1_block(b), "expected HBM block first, got {b}");
            hbm_ids.push(b);
        }
        assert_eq!(mgr.free_hbm_c1_blocks(), 0);
        assert_eq!(mgr.free_ram_c1_blocks(), 4);

        // Next 4 allocations seamlessly spill over into Active RAM C1!
        let mut ram_ids = Vec::new();
        for _ in 0..4 {
            let b = mgr.alloc_c1_block().unwrap();
            assert!(mgr.is_ram_c1_block(b), "expected RAM overflow block, got {b}");
            ram_ids.push(b);
        }
        assert_eq!(mgr.free_c1_blocks(), 0);
        assert!(mgr.alloc_c1_block().is_err());

        // Release both -> exact separate HBM & RAM free counts restored!
        mgr.free_sequence_blocks(&[], &hbm_ids, &[]);
        assert_eq!(mgr.free_hbm_c1_blocks(), 4);
        assert_eq!(mgr.free_ram_c1_blocks(), 0);
        mgr.free_sequence_blocks(&[], &ram_ids, &[]);
        assert_eq!(mgr.free_hbm_c1_blocks(), 4);
        assert_eq!(mgr.free_ram_c1_blocks(), 4);

        // Force-RAM mode: prefers Active RAM blocks FIRST!
        let mut fmgr = PrefixBlockManager::new_3pool_with_ram(5, 5, 4, 3, 2, true);
        let b0 = fmgr.alloc_c1_block().unwrap();
        let c0 = fmgr.alloc_c2_block().unwrap();
        assert!(fmgr.is_ram_c1_block(b0));
        assert!(fmgr.is_ram_c2_block(c0));
        assert_eq!(fmgr.free_ram_c1_blocks(), 3);
        assert_eq!(fmgr.free_hbm_c1_blocks(), 4);
        fmgr.free_sequence_blocks(&[], &[b0], &[c0]);
        assert_eq!(fmgr.free_ram_c1_blocks(), 4);
        assert_eq!(fmgr.free_ram_c2_blocks(), 2);
    }
}
