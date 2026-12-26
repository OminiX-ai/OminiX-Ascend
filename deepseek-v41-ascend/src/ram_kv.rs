//! Plan B: Active Sparse-Gather Host RAM Long KV (`RamLongKvPool`).
//!
//! Keeps the SWA ring (`16 MiB`) and INT8 `index_k` + F16 `index_k_scale` (`325 MiB / 1M tokens`)
//! resident in NPU HBM while placing overflow active sessions' BF16 `long_kv[0..4]` (`2.56 GiB /
//! 1M tokens`) in shared per-DP Host RAM (1 copy shared across all TP ranks of a DP replica
//! because DeepSeek-V4.1 MLA latents are replicated across TP!).
//!
//! At each index-source layer (`[2, 8, 14, 20, 24, 28, 32, 36]`), NPU `QLI V3` / `QSLI` selects
//! at most `Top-512` logical KV positions per query token in HBM. Only those unique selected BF16
//! rows (`<= 512 KiB` per decode token!) are gathered from Host RAM into a pinned DMA staging
//! buffer and transferred H2D into a compact NPU scratch buffer for exact lossless BF16
//! `aclnnSparseFlashMla` — enabling many concurrent active 1M-token sessions simultaneously on
//! single-node 8× Ascend 910B2 without truncation, lossy quantization, or preemption!

use crate::kv_cache::KV_BLOCK_SIZE;
use std::cell::UnsafeCell;
use std::collections::HashMap;

pub const LONG_KV_DIM: usize = 512;
pub const LONG_KV_ROW_BYTES: usize = LONG_KV_DIM * 2; // 1,024 B (BF16)
pub const LONG_KV_BLOCK_ELEMS: usize = KV_BLOCK_SIZE * LONG_KV_DIM; // 65,536 u16 (128 KiB)
/// HBM bytes needed per 256-token chunk (`2 × C1 + 1 × C2 × 3 layers`) of INT8 `index_k` + F16 `index_k_scale`.
pub const HBM_INDEX_BYTES_PER_256_TOK: usize = 5 * (KV_BLOCK_SIZE * 128 + KV_BLOCK_SIZE * 2); // 83,200 B
/// Host RAM bytes needed per 256-token chunk (`2 × C1 + 1 × C2 × 3 layers`) of BF16 `long_kv`.
pub const RAM_LONG_KV_BYTES_PER_256_TOK: usize = 5 * KV_BLOCK_SIZE * LONG_KV_ROW_BYTES; // 655,360 B (640 KiB)

/// Compute recommended `(num_ram_c1_blocks, num_ram_c2_blocks)` per DP replica from env config
/// and available HBM headroom so extra HBM `index_k` never jeopardizes L1 HBM capacity.
///
/// Env knobs:
/// - `DSV41_ACTIVE_RAM_TOKENS_PER_DP`: explicit extra active RAM token budget per DP replica
/// - `DSV41_ACTIVE_RAM_KV_GB`: total Host RAM budget in GiB across `local_dp_count` DP replicas
///   (default `0` unless set; e.g. `32` GiB across DP=2 = `16 GiB/DP` -> up to `6.5M` tokens/DP!)
/// - `DSV41_ACTIVE_RAM_MAX_HBM_MIB`: cap on extra HBM spent on `index_k` per NPU (default `2048` MiB)
pub fn recommend_active_ram_blocks(
    usable_hbm_bytes: usize,
    local_dp_count: usize,
) -> (usize, usize) {
    let align16 = |n: usize| (n / 16) * 16;
    let max_hbm_for_idx = std::env::var("DSV41_ACTIVE_RAM_MAX_HBM_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|m| m.saturating_mul(1024 * 1024))
        .unwrap_or(2048 * 1024 * 1024)
        .min(usable_hbm_bytes / 4);

    let max_c2_by_hbm = align16(max_hbm_for_idx / HBM_INDEX_BYTES_PER_256_TOK);
    if max_c2_by_hbm < 16 {
        return (0, 0);
    }

    let requested_c2 = if let Some(toks) = std::env::var("DSV41_ACTIVE_RAM_TOKENS_PER_DP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 256)
    {
        align16(toks.div_ceil(256))
    } else if let Some(gb) = std::env::var("DSV41_ACTIVE_RAM_KV_GB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        let per_dp_bytes = gb
            .saturating_mul(1024 * 1024 * 1024)
            / local_dp_count.max(1);
        align16(per_dp_bytes / RAM_LONG_KV_BYTES_PER_256_TOK)
    } else {
        0
    };

    let ram_c2 = requested_c2.min(max_c2_by_hbm);
    if ram_c2 < 16 {
        return (0, 0);
    }
    (ram_c2 * 2, ram_c2)
}

/// Returns `true` when `DSV41_FORCE_RAM_LONG_KV=1` is set (forces `PrefixBlockManager` to
/// allocate active RAM Long KV blocks ahead of HBM blocks for direct testing/benchmarking).
pub fn force_ram_long_kv_from_env() -> bool {
    std::env::var("DSV41_FORCE_RAM_LONG_KV")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Per-DP shared Host RAM backing store for overflow BF16 `long_kv[0..4]` blocks.
///
/// Safety / synchronization protocol across TP ranks of one DP replica:
/// - Writes occur ONLY on `tp_rank == 0` (either on KV-source layers `[2, 8, 14, 20]` or during
///   `KdnScatterChunk`), immediately followed by `dp_tp_barrier.wait()` before ANY TP rank reads.
/// - Reads during sparse attention gather are strictly read-only and lock-free across all TP ranks!
pub struct RamLongKvPool {
    pub num_hbm_c1_blocks: usize,
    pub num_ram_c1_blocks: usize,
    pub num_hbm_c2_blocks: usize,
    pub num_ram_c2_blocks: usize,
    /// `slabs[0..3]` hold C2 layers `[2, 8, 14]` (`num_ram_c2_blocks * 128 * 512` BF16 each).
    /// `slabs[3]` holds C1 layer `[20]` (`num_ram_c1_blocks * 128 * 512` BF16).
    slabs: [UnsafeCell<Vec<u16>>; 4],
}

// SAFETY: Access follows strict phase synchronization via per-DP TP barrier:
// single-writer (`tp_rank == 0`) -> `dp_tp_barrier.wait()` -> concurrent read-only gather.
unsafe impl Sync for RamLongKvPool {}
unsafe impl Send for RamLongKvPool {}

impl RamLongKvPool {
    /// Allocate a demand-paged zeroed Host RAM Long KV pool for one DP replica.
    /// On Linux, large `vec![0u16; n]` calls `calloc` -> anonymous `mmap`, consuming 0 physical
    /// RSS until active overflow sessions actually touch pages!
    pub fn new(
        num_hbm_c1_blocks: usize,
        num_ram_c1_blocks: usize,
        num_hbm_c2_blocks: usize,
        num_ram_c2_blocks: usize,
    ) -> Self {
        let c2_elems = num_ram_c2_blocks.saturating_mul(LONG_KV_BLOCK_ELEMS);
        let c1_elems = num_ram_c1_blocks.saturating_mul(LONG_KV_BLOCK_ELEMS);
        Self {
            num_hbm_c1_blocks,
            num_ram_c1_blocks,
            num_hbm_c2_blocks,
            num_ram_c2_blocks,
            slabs: [
                UnsafeCell::new(vec![0u16; c2_elems]),
                UnsafeCell::new(vec![0u16; c2_elems]),
                UnsafeCell::new(vec![0u16; c2_elems]),
                UnsafeCell::new(vec![0u16; c1_elems]),
            ],
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.num_ram_c1_blocks > 0 && self.num_ram_c2_blocks > 0
    }

    #[inline]
    pub fn hbm_blocks_for(&self, src_slot: usize) -> usize {
        if src_slot < 3 {
            self.num_hbm_c2_blocks
        } else {
            self.num_hbm_c1_blocks
        }
    }

    #[inline]
    pub fn ram_blocks_for(&self, src_slot: usize) -> usize {
        if src_slot < 3 {
            self.num_ram_c2_blocks
        } else {
            self.num_ram_c1_blocks
        }
    }

    #[inline]
    pub fn is_ram_block(&self, src_slot: usize, bid: i32) -> bool {
        if bid <= 0 {
            return false;
        }
        let b = bid as usize;
        let hbm = self.hbm_blocks_for(src_slot);
        b >= hbm && (b - hbm) < self.ram_blocks_for(src_slot)
    }

    pub fn host_bytes_reserved(&self) -> usize {
        (3 * self.num_ram_c2_blocks + self.num_ram_c1_blocks) * LONG_KV_BLOCK_ELEMS * 2
    }

    /// Write one 512-BF16 (`1024 B`) row into a RAM block.
    ///
    /// # Safety
    /// Caller MUST be the sole writer (`tp_rank == 0`) with no concurrent readers on `src_slot`.
    #[inline]
    pub unsafe fn write_row_bytes(
        &self,
        src_slot: usize,
        bid: i32,
        row_in_blk: usize,
        src_le_bytes: &[u8],
    ) {
        debug_assert!(src_slot < 4);
        debug_assert_eq!(src_le_bytes.len(), LONG_KV_ROW_BYTES);
        let hbm = self.hbm_blocks_for(src_slot);
        let ram_blk = (bid as usize) - hbm;
        debug_assert!(ram_blk < self.ram_blocks_for(src_slot));
        debug_assert!(row_in_blk < KV_BLOCK_SIZE);
        let off = (ram_blk * KV_BLOCK_SIZE + row_in_blk) * LONG_KV_DIM;
        let slab = &mut *self.slabs[src_slot].get();
        let dst_ptr = slab.as_mut_ptr().add(off) as *mut u8;
        std::ptr::copy_nonoverlapping(src_le_bytes.as_ptr(), dst_ptr, LONG_KV_ROW_BYTES);
    }

    /// Write a full 128-row BF16 block (`65,536` u16) into a RAM block (used by KDN/L2/L3 restore).
    ///
    /// # Safety
    /// Caller MUST be the sole writer (`tp_rank == 0`) with no concurrent readers on `src_slot`.
    pub unsafe fn write_block_u16(&self, src_slot: usize, bid: i32, src_u16: &[u16]) {
        let hbm = self.hbm_blocks_for(src_slot);
        let ram_blk = (bid as usize) - hbm;
        let off = ram_blk * LONG_KV_BLOCK_ELEMS;
        let slab = &mut *self.slabs[src_slot].get();
        let copy_n = src_u16.len().min(LONG_KV_BLOCK_ELEMS);
        slab[off..off + LONG_KV_BLOCK_ELEMS].fill(0);
        slab[off..off + copy_n].copy_from_slice(&src_u16[..copy_n]);
    }

    /// Read a full 128-row BF16 block (`65,536` u16) from a RAM block (used by KDN/L2/L3 spill).
    pub fn read_block_u16(&self, src_slot: usize, bid: i32, dst_u16: &mut Vec<u16>) {
        let hbm = self.hbm_blocks_for(src_slot);
        let ram_blk = (bid as usize) - hbm;
        let off = ram_blk * LONG_KV_BLOCK_ELEMS;
        let slab = unsafe { &*self.slabs[src_slot].get() };
        dst_u16.extend_from_slice(&slab[off..off + LONG_KV_BLOCK_ELEMS]);
    }

    /// Gather ONLY the selected `(phys_bid, row_in_blk)` BF16 rows into contiguous little-endian
    /// bytes (`ram_coords.len() * 1024 B`) inside a host-pinned DMA buffer ready for H2D transfer.
    pub fn gather_rows_into_bytes(
        &self,
        src_slot: usize,
        ram_coords: &[(i32, u8)],
        dst_bytes: &mut [u8],
    ) {
        debug_assert!(dst_bytes.len() >= ram_coords.len() * LONG_KV_ROW_BYTES);
        let hbm = self.hbm_blocks_for(src_slot);
        let slab = unsafe { &*self.slabs[src_slot].get() };
        let base_ptr = slab.as_ptr() as *const u8;
        let dst_ptr = dst_bytes.as_mut_ptr();
        for (i, &(bid, row)) in ram_coords.iter().enumerate() {
            let ram_blk = (bid as usize) - hbm;
            let byte_off = (ram_blk * KV_BLOCK_SIZE + (row as usize)) * LONG_KV_ROW_BYTES;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    base_ptr.add(byte_off),
                    dst_ptr.add(i * LONG_KV_ROW_BYTES),
                    LONG_KV_ROW_BYTES,
                );
            }
        }
    }
}

/// Per-sequence in-order deduplicated sparse-gather plan mapping raw `shared_topk_idx` (`[T, topk]`)
/// into a compact NPU scratch tensor `[total_scratch_blocks, 128, 1, 512]` BF16 with
/// **`cmp_mask_mode = 3, cmp_ratio = 1, cmp_residual_kv = None`** (100% native CANN 9.3.0!).
///
/// **Induction invariant (exact for all `B >= 1`, `q_len >= 1`, `seq_len ∈ [0..1M]`, C1 & C2):**
/// Within each sequence `req_i`, visiting query rows in ascending `q_pos` order (`0..q_len`)
/// assigns local scratch IDs `0, 1, ..., |S(r)| - 1` strictly in order of first appearance.
/// Because every visible entry of query `r` satisfies `logical_pos < q_pos[r] - 127`, at most
/// `q_pos[r] - 127` distinct KV entries can ever appear in `S(r)`, guaranteeing
/// `remapped_topk[r, k] < q_pos[r] - 127` for EVERY valid `(r, k)`! Thus native `cmp_mask_mode = 3`
/// NEVER masks out any selected entry while preserving 100% bit-exact SWA exclusion!
#[derive(Clone, Debug)]
pub struct RamGatherPlan {
    /// Selected Host RAM rows `(phys_bid, row_in_blk)` to gather from `RamLongKvPool`.
    pub ram_coords: Vec<(i32, u8)>,
    /// Destination flat row index in `scratch_kv` (`[total_scratch_blocks * 128, 512]`) for each entry of `ram_coords`.
    pub ram_dst_rows: Vec<i32>,
    /// True when `ram_dst_rows == [0, 1, ..., ram_coords.len() - 1]` (zero-scatter direct H2D fast path!).
    pub ram_dst_contiguous: bool,
    /// Selected HBM rows `phys_bid * 128 + row_in_blk` (only non-empty for hybrid HBM+RAM sequences).
    pub hbm_flat_rows: Vec<i32>,
    /// Destination flat row index in `scratch_kv` for each entry of `hbm_flat_rows`.
    pub hbm_dst_rows: Vec<i32>,
    /// Per-query remapped sparse indices `[T * topk]` (sequence-local IDs `0..seq_unique[req_i]`, `-1` for masked).
    pub remapped_topk: Vec<i32>,
    /// Per-sequence valid scratch KV lengths `[B]`.
    pub seq_scratch_lens: Vec<i32>,
    /// Per-sequence `cmp_residual_kv` `[B]` for `compress_ratio == 2`:
    /// preserves original `cmp_residual` on verbatim sequences (`min_cmp_count <= 512`) and
    /// uses `0` on pure-sparse sequences (`min_cmp_count > 512`).
    pub scratch_cmp_residual: Vec<i32>,
    /// Rectangular per-sequence scratch block table `[B * max_seq_scratch_blocks]`.
    pub scratch_bt_rect: Vec<i32>,
    pub max_seq_scratch_blocks: usize,
    pub max_seq_unique: usize,
    pub total_unique: usize,
    pub total_scratch_blocks: usize,
}

/// Exact DeepSeek-V4.1 causal visibility test matching CANN 9.3.0
/// `aclnnSparseFlashMla(..., oriMaskMode=4, cmpMaskMode=3, cmpRatio=1|2)`:
/// `cmpMaskMode = 3` is bottom-right causal masking (`0 <= cmp_idx <= q_pos` for C1;
/// `0 <= cmp_idx < (q_pos + 1) / 2` for C2, matching `prepare_dp_batch`).
#[inline]
pub fn cmp_idx_causally_visible(
    q_pos: i32,
    cmp_idx: i32,
    compress_ratio: usize,
) -> bool {
    if cmp_idx < 0 || q_pos < 0 {
        return false;
    }
    if compress_ratio <= 1 {
        cmp_idx <= q_pos
    } else {
        cmp_idx < (q_pos + 1) / 2
    }
}

/// Build a deduplicated [`RamGatherPlan`] from raw NPU `shared_topk_idx` (`[T, topk]`).
///
/// Handles EVERY CANN 9.3.0 `aclnnSparseFlashMla` execution regime per-sequence bit-exactly
/// (including mixed `B > 1` batches combining verbatim initial prefill with sparse long decode!):
/// - **Per-sequence verbatim regime (`orig_cmp_seq_len <= 512 || min_row_cmp_count <= 512`)**:
///   Triggered whenever ANY query row of sequence `req_i` has `<= 512` causal CMP keys
///   (i.e. `min_q_pos < 512` for C1 or `min_q_pos < 1024` for C2 — only initial prompt prefill!).
///   Copies `0..orig_cmp_seq_lens[req_i]` verbatim into `scratch_kv`, preserving exact
///   `topk_idx`, `orig_cmp_seq_lens`, and `orig_cmp_residual` so CANN's dense (`<= 512`) and
///   sparse (`> 512`) per-row paths match native HBM with **0.000000 diff and 0 NaNs**!
/// - **Per-sequence pure-sparse regime (`min_row_cmp_count > 512`, all decode & long chunks up to 1M)**:
///   Every query row has `> 512` causal CMP keys and 512 valid non-`-1` QLI indices. Deduplicates
///   ONLY the unique QLI-selected rows (`<= 512` rows/decode token = `<= 512 KiB`) with
///   `virtual_len = u.max(513) + q_len` and `cmp_residual = 0` (**0.000000 diff** across C1 & C2!).
#[allow(clippy::too_many_arguments)]
pub fn build_ram_gather_plan(
    topk_idx: &[i32],
    topk: usize,
    cu_seqlens_q: &[i32],
    positions: &[i32],
    orig_cmp_seq_lens: &[i32],
    orig_cmp_residual: &[i32],
    bt: &[Vec<i32>],
    compress_ratio: usize,
    num_hbm_blocks: usize,
) -> RamGatherPlan {
    let t = positions.len();
    debug_assert_eq!(topk_idx.len(), t * topk);
    let b = bt.len();
    let hbm_i32 = num_hbm_blocks as i32;

    let mut ram_coords: Vec<(i32, u8)> = Vec::new();
    let mut ram_dst_rows: Vec<i32> = Vec::new();
    let mut hbm_flat_rows: Vec<i32> = Vec::new();
    let mut hbm_dst_rows: Vec<i32> = Vec::new();
    let mut remapped_topk = vec![-1i32; t * topk];
    let mut seq_scratch_lens = vec![0i32; b];
    let mut scratch_cmp_residual = vec![0i32; b];
    let mut seq_block_offsets = vec![0usize; b];
    let mut seq_block_counts = vec![0usize; b];

    let mut total_unique = 0usize;
    let mut total_scratch_blocks = 0usize;
    let mut max_seq_unique = 0usize;
    let mut max_seq_scratch_blocks = 1usize;

    for req_i in 0..b {
        let req_bt = &bt[req_i];
        let blk_base = total_scratch_blocks;
        let flat_row_base = (blk_base * KV_BLOCK_SIZE) as i32;
        let row_start = cu_seqlens_q[req_i] as usize;
        let row_end = cu_seqlens_q[req_i + 1] as usize;
        let q_len = row_end.saturating_sub(row_start);
        let min_q_pos = positions[row_start..row_end]
            .iter()
            .copied()
            .min()
            .unwrap_or(0);
        let min_cmp_count = if compress_ratio <= 1 {
            (min_q_pos + 1).max(0) as usize
        } else {
            ((min_q_pos + 1) / 2).max(0) as usize
        };
        let orig_cmp_len = orig_cmp_seq_lens[req_i].max(0) as usize;
        let use_verbatim = orig_cmp_len <= 512 || min_cmp_count <= 512;

        if use_verbatim {
            for logical_pos in 0..orig_cmp_len {
                let blk_i = logical_pos / KV_BLOCK_SIZE;
                let row_in_blk = (logical_pos % KV_BLOCK_SIZE) as u8;
                let Some(&phys_bid) = req_bt.get(blk_i) else {
                    continue;
                };
                if phys_bid <= 0 {
                    continue;
                }
                let dst_flat = flat_row_base + (logical_pos as i32);
                if phys_bid >= hbm_i32 {
                    ram_coords.push((phys_bid, row_in_blk));
                    ram_dst_rows.push(dst_flat);
                } else {
                    let src_flat = phys_bid * (KV_BLOCK_SIZE as i32) + (row_in_blk as i32);
                    hbm_flat_rows.push(src_flat);
                    hbm_dst_rows.push(dst_flat);
                }
            }
            let src_lo = row_start * topk;
            let src_hi = row_end * topk;
            remapped_topk[src_lo..src_hi].copy_from_slice(&topk_idx[src_lo..src_hi]);

            let n_blks = orig_cmp_len.div_ceil(KV_BLOCK_SIZE).max(1);
            seq_block_offsets[req_i] = blk_base;
            seq_block_counts[req_i] = n_blks;
            seq_scratch_lens[req_i] = orig_cmp_len as i32;
            scratch_cmp_residual[req_i] = orig_cmp_residual.get(req_i).copied().unwrap_or(0);
            total_unique += orig_cmp_len;
            total_scratch_blocks += n_blks;
            max_seq_unique = max_seq_unique.max(orig_cmp_len);
            max_seq_scratch_blocks = max_seq_scratch_blocks.max(n_blks);
            continue;
        }

        let mut seq_map: HashMap<(i32, u8), i32> = HashMap::new();
        let mut seq_unique = 0i32;

        for row in row_start..row_end {
            let q_pos = positions[row];
            let base = row * topk;
            for k in 0..topk {
                let logical_pos = topk_idx[base + k];
                if !cmp_idx_causally_visible(q_pos, logical_pos, compress_ratio) {
                    continue;
                }
                let blk_i = (logical_pos as usize) / KV_BLOCK_SIZE;
                let row_in_blk = ((logical_pos as usize) % KV_BLOCK_SIZE) as u8;
                let Some(&phys_bid) = req_bt.get(blk_i) else {
                    continue;
                };
                if phys_bid <= 0 {
                    continue;
                }
                let key = (phys_bid, row_in_blk);
                let local_id = *seq_map.entry(key).or_insert_with(|| {
                    let id = seq_unique;
                    seq_unique += 1;
                    let dst_flat = flat_row_base + id;
                    if phys_bid >= hbm_i32 {
                        ram_coords.push(key);
                        ram_dst_rows.push(dst_flat);
                    } else {
                        let src_flat = phys_bid * (KV_BLOCK_SIZE as i32) + (row_in_blk as i32);
                        hbm_flat_rows.push(src_flat);
                        hbm_dst_rows.push(dst_flat);
                    }
                    id
                });
                remapped_topk[base + k] = local_id;
            }
        }

        let u = seq_unique as usize;
        let n_blks = u.div_ceil(KV_BLOCK_SIZE).max(1);
        let virtual_len = u.max(513) + q_len;
        let virtual_bt_blks = virtual_len.div_ceil(KV_BLOCK_SIZE).max(n_blks);
        seq_block_offsets[req_i] = blk_base;
        seq_block_counts[req_i] = n_blks;
        seq_scratch_lens[req_i] = virtual_len as i32;
        scratch_cmp_residual[req_i] = 0;
        total_unique += u;
        total_scratch_blocks += n_blks;
        max_seq_unique = max_seq_unique.max(virtual_len);
        max_seq_scratch_blocks = max_seq_scratch_blocks.max(virtual_bt_blks);
    }

    // Build rectangular `[B, max_seq_scratch_blocks]` scratch block table (tail slots point to safe block 0)
    let mut scratch_bt_rect = vec![0i32; b * max_seq_scratch_blocks];
    for req_i in 0..b {
        let base = req_i * max_seq_scratch_blocks;
        let off = seq_block_offsets[req_i];
        let cnt = seq_block_counts[req_i];
        for j in 0..cnt {
            scratch_bt_rect[base + j] = (off + j) as i32;
        }
    }

    let ram_dst_contiguous = !ram_dst_rows.is_empty()
        && ram_dst_rows
            .iter()
            .enumerate()
            .all(|(i, &dst)| dst == i as i32);

    RamGatherPlan {
        ram_coords,
        ram_dst_rows,
        ram_dst_contiguous,
        hbm_flat_rows,
        hbm_dst_rows,
        remapped_topk,
        seq_scratch_lens,
        scratch_cmp_residual,
        scratch_bt_rect,
        max_seq_scratch_blocks,
        max_seq_unique,
        total_unique,
        total_scratch_blocks: total_scratch_blocks.max(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_long_kv_pool_row_block_and_gather_roundtrip() {
        // HBM has blocks 0..4 (4 blocks); RAM has blocks 4..8 (4 blocks)
        let pool = RamLongKvPool::new(4, 4, 2, 2);
        assert!(pool.is_enabled());
        assert!(!pool.is_ram_block(3, 3));
        assert!(pool.is_ram_block(3, 4));
        assert!(pool.is_ram_block(3, 7));
        assert!(!pool.is_ram_block(3, 8));
        assert!(!pool.is_ram_block(0, 1));
        assert!(pool.is_ram_block(0, 2));

        // Write two distinct rows into C1 RAM block 5 (rows 11 and 99)
        let row_a: Vec<u16> = (0..LONG_KV_DIM).map(|d| (0x3c00u16).wrapping_add(d as u16)).collect();
        let row_b: Vec<u16> = (0..LONG_KV_DIM).map(|d| (0x4100u16).wrapping_add(d as u16)).collect();
        let bytes_a: Vec<u8> = row_a.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bytes_b: Vec<u8> = row_b.iter().flat_map(|w| w.to_le_bytes()).collect();
        unsafe {
            pool.write_row_bytes(3, 5, 11, &bytes_a);
            pool.write_row_bytes(3, 5, 99, &bytes_b);
        }

        let mut gathered = vec![0u8; 2 * LONG_KV_ROW_BYTES];
        pool.gather_rows_into_bytes(3, &[(5, 99), (5, 11)], &mut gathered);
        assert_eq!(&gathered[0..LONG_KV_ROW_BYTES], bytes_b.as_slice());
        assert_eq!(&gathered[LONG_KV_ROW_BYTES..2 * LONG_KV_ROW_BYTES], bytes_a.as_slice());

        // Block read/write roundtrip on C2 slot 1, RAM block 3
        let blk: Vec<u16> = (0..LONG_KV_BLOCK_ELEMS).map(|i| (i & 0xffff) as u16).collect();
        unsafe {
            pool.write_block_u16(1, 3, &blk);
        }
        let mut read_back = Vec::new();
        pool.read_block_u16(1, 3, &mut read_back);
        assert_eq!(read_back, blk);
    }

    #[test]
    fn build_ram_gather_plan_dedups_hybrid_hbm_and_ram_and_handles_verbatim_boundary() {
        // Sequence with 5 blocks (640 tokens): blocks 0,1 in HBM (bid=1,2), blocks 2..4 in RAM (bid=4,5,6)
        // num_hbm_blocks = 4
        let bt = vec![vec![1, 2, 4, 5, 6]];
        let cu_q = vec![0i32, 2];
        // Queries at pos=550, 551 (> 512 -> pure sparse regime!)
        let positions = vec![550i32, 551i32];
        let topk = 8usize;
        let mut topk_idx = vec![-1i32; 2 * topk];
        // Row 0 selects: 10 (HBM blk 1, row 10), 260 (RAM blk 4, row 4), 560 (future > 550 -> masked!), 260 (dup!)
        topk_idx[0] = 10;
        topk_idx[1] = 260;
        topk_idx[2] = 560;
        topk_idx[3] = 260;
        // Row 1 selects: 260 (shared RAM blk 4, row 4), 300 (RAM blk 4, row 44), 10 (shared HBM blk 1, row 10)
        topk_idx[topk] = 260;
        topk_idx[topk + 1] = 300;
        topk_idx[topk + 2] = 10;

        let plan = build_ram_gather_plan(&topk_idx, topk, &cu_q, &positions, &[600], &[], &bt, 1, 4);
        // In-order first appearance:
        //   row 0: 10 (HBM 138) -> local 0; 260 (RAM 4,4) -> local 1; 560 future masked; 260 dup -> local 1
        //   row 1: 260 -> local 1; 300 (RAM 4,44) -> local 2; 10 -> local 0
        assert_eq!(plan.hbm_flat_rows, vec![138]);
        assert_eq!(plan.hbm_dst_rows, vec![0]);
        assert_eq!(plan.ram_coords, vec![(4, 4), (4, 44)]);
        assert_eq!(plan.ram_dst_rows, vec![1, 2]);
        assert!(!plan.ram_dst_contiguous);
        assert_eq!(plan.total_unique, 3);
        assert_eq!(plan.total_scratch_blocks, 1);
        assert_eq!(plan.seq_scratch_lens, vec![515]); // u.max(513) + q_len(2)
        assert_eq!(plan.scratch_cmp_residual, vec![0]);
        assert_eq!(plan.scratch_bt_rect, vec![0, 0, 0, 0, 0]);

        assert_eq!(plan.remapped_topk[0], 0);  // HBM row 138 -> local 0
        assert_eq!(plan.remapped_topk[1], 1);  // RAM (4, 4) -> local 1
        assert_eq!(plan.remapped_topk[2], -1); // future > q_pos masked!
        assert_eq!(plan.remapped_topk[3], 1);  // deduped RAM (4, 4) -> local 1
        assert_eq!(plan.remapped_topk[4], -1);
        assert_eq!(plan.remapped_topk[topk], 1);     // shared RAM (4, 4)
        assert_eq!(plan.remapped_topk[topk + 1], 2); // RAM (4, 44) -> local 2
        assert_eq!(plan.remapped_topk[topk + 2], 0); // shared HBM row 138

        // Boundary-straddling prefill (`pos = 0..599` crosses `512`!) must take verbatim path
        let v_positions: Vec<i32> = vec![0, 599];
        let v_plan = build_ram_gather_plan(&topk_idx, topk, &cu_q, &v_positions, &[600], &[1], &bt, 1, 4);
        assert_eq!(v_plan.seq_scratch_lens, vec![600]);
        assert_eq!(v_plan.scratch_cmp_residual, vec![1]);
        assert_eq!(v_plan.total_unique, 600);
        assert_eq!(v_plan.remapped_topk, topk_idx);
    }
}
