//! Ascend 910B Paged HBM <-> `LMKDN001` KV-Cache Delivery Network (KDN) Bridge.
//!
//! Bridges `OminiX-ds4f-ascend`'s physical paged `KvCachePool` (`long_kv` BF16 on source layers
//! `[2, 8, 14, 20]`, `index_k` I8 + `index_k_scale` F16 on `[2, 8, 14, 20]`, and `swa_kv` BF16
//! across all `40` layers) with the vendor-neutral `lmkdn` crate (`PagedDeviceBackend`,
//! `PagedPinnedBridge`, `NVFP4_GS16`, `Bitplane Stage-2`, `MXFP4_GS32`, `Int2Asymmetric`,
//! `ElideSwaTailLossless`, `SwaRecomputeHint`, and `TcpKvTransport` / `TcpKvServer`).
//!
//! Mapping of one canonical 256-token APC chunk `(c1_b0, c1_b1, c2_b, swa_b1)` on Ascend 910B:
//! - C2 compressed layers `[2, 8, 14]` (`src_slot 0..3`): `128` rows in physical block `c2_b`.
//! - C1 full-resolution layer `[20]` (`src_slot 3`): `256` rows across blocks `c1_b0` (`0..128`)
//!   and `c1_b1` (`128..256`).
//! - Trailing SWA-128 window (`0..40`): `128` rows in optional physical block `swa_b1` (included
//!   only when `TransferPolicy::FullLossless`; elided under `ElideSwaTailLossless` / `AsymmetricWan`).

use crate::cann::ffi::{
    aclrtMemcpy, ACL_MEMCPY_DEVICE_TO_HOST, ACL_MEMCPY_HOST_TO_DEVICE,
};
use crate::cann::{check_acl, DeviceCtx, PinnedBuf};
use crate::kv_cache::{KvCachePool, KV_BLOCK_SIZE};
use crate::ram_kv::RamLongKvPool;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use lmkdn::adapters::{PagedDeviceBackend, PinnedStagingSlab};
use lmkdn::addressing::ChunkId;
use lmkdn::codec::{bf16_to_f32, f32_to_bf16, KdnChunkFrame};
use lmkdn::dsv41::{
    Dsv41CodecOptions, Dsv41HostChunk, Dsv41LayerTensor, DSV41_C2_LAYERS,
    DSV41_DEFAULT_BLOCK_TOKENS, DSV41_INDEXER_DIM, DSV41_LONG_KV_DIM, DSV41_LONG_SOURCE_LAYERS,
    DSV41_SWA_DIM, DSV41_SWA_LAYER_COUNT, DSV41_SWA_WINDOW_TOKENS,
};
use lmkdn::error::KdnError;
use lmkdn::profile::{KvTensorRole, TransferPolicy};
use lmkdn::transport::SwaRecomputeHint;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const LONG_BLOCK_ELEMS: usize = KV_BLOCK_SIZE * DSV41_LONG_KV_DIM; // 128 * 512 = 65,536 BF16
const LONG_BLOCK_BYTES: usize = LONG_BLOCK_ELEMS * 2; // 131,072 B (128 KiB)
const IDX_K_BLOCK_ELEMS: usize = KV_BLOCK_SIZE * DSV41_INDEXER_DIM; // 128 * 128 = 16,384 I8
const IDX_SCALE_BLOCK_ELEMS: usize = KV_BLOCK_SIZE; // 128 F16
const IDX_SCALE_BLOCK_BYTES: usize = IDX_SCALE_BLOCK_ELEMS * 2; // 256 B
const PINNED_DMA_BYTES: usize = LONG_BLOCK_BYTES; // 128 KiB reusable host-pinned DMA slab

/// Physical Ascend 910B paged KV-cache block IDs backing one canonical 256-token APC/KDN chunk.
/// Decoupled 3-pool layout:
/// - `c1_b0`, `c1_b1`: C1 Long KV pool (Layer 20, `src_slot = 3`, 2 × 128 tokens)
/// - `c2_b`: C2 Long KV pool (Layers 2, 8, 14, `src_slot = 0..3`, 128 compressed rows = 256 tokens)
/// - `swa_b1`: Optional trailing 128-token SWA block (`[128..256)` of this 256-token chunk across
///   the 40 SWA + 3 DSpark layers); `0` when SWA tail was elided/recycled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AscendChunkBlocks {
    pub c1_b0: i32,
    pub c1_b1: i32,
    pub c2_b: i32,
    #[serde(default)]
    pub swa_b1: i32,
}

impl AscendChunkBlocks {
    pub fn validate(&self, num_swa_blocks: usize, num_c1_blocks: usize, num_c2_blocks: usize) -> Result<()> {
        for (name, bid) in [("c1_b0", self.c1_b0), ("c1_b1", self.c1_b1)] {
            ensure!(
                bid > 0 && (bid as usize) < num_c1_blocks,
                "invalid physical C1 KV block {name}={bid} (expected 1..{num_c1_blocks})"
            );
        }
        ensure!(
            self.c2_b > 0 && (self.c2_b as usize) < num_c2_blocks,
            "invalid physical C2 KV block c2_b={} (expected 1..{num_c2_blocks})",
            self.c2_b
        );
        ensure!(
            self.swa_b1 == 0 || (self.swa_b1 > 0 && (self.swa_b1 as usize) < num_swa_blocks),
            "invalid physical SWA KV block swa_b1={} (expected 0 or 1..{num_swa_blocks})",
            self.swa_b1
        );
        Ok(())
    }
}

// =============================================================================
// Ascend Indexer I8 + F16 Scale <-> Canonical BF16 Conversions
// =============================================================================

/// Dequantizes Ascend `aclnnDynamicQuant` per-row symmetric INT8 + F16 scales into canonical
/// row-major BF16 `[rows, dim]` (`u16` IEEE bits) for `LMKDN001` packing.
pub fn dequant_ascend_indexer_i8_to_bf16(
    i8_rows: &[i8],
    scales_f16: &[f16],
    rows: usize,
    dim: usize,
) -> Result<Vec<u16>> {
    ensure!(
        i8_rows.len() == rows * dim,
        "index_k len {} != rows({rows}) * dim({dim})",
        i8_rows.len()
    );
    ensure!(
        scales_f16.len() == rows,
        "index_k_scale len {} != rows({rows})",
        scales_f16.len()
    );
    let mut out = Vec::with_capacity(rows * dim);
    for r in 0..rows {
        let sc = scales_f16[r].to_f32();
        let row = &i8_rows[r * dim..(r + 1) * dim];
        for &q in row {
            out.push(f32_to_bf16((q as f32) * sc));
        }
    }
    Ok(out)
}

/// Quantizes canonical BF16 `[rows, dim]` `IndexerKey` rows into Ascend's native per-row
/// symmetric INT8 + F16 scale representation (matching `aclnnDynamicQuant` + `F16` cast).
pub fn quant_bf16_to_ascend_indexer_i8(
    bf16_rows: &[u16],
    rows: usize,
    dim: usize,
) -> Result<(Vec<i8>, Vec<f16>)> {
    ensure!(
        bf16_rows.len() == rows * dim,
        "bf16 indexer len {} != rows({rows}) * dim({dim})",
        bf16_rows.len()
    );
    let mut q_out = vec![0i8; rows * dim];
    let mut s_out = vec![f16::ZERO; rows];
    for r in 0..rows {
        let row = &bf16_rows[r * dim..(r + 1) * dim];
        let mut amax = 0.0f32;
        for &b in row {
            let a = bf16_to_f32(b).abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            s_out[r] = f16::from_f32(0.0);
            continue;
        }
        let scale_f16 = f16::from_f32(amax / 127.0);
        let sc = scale_f16.to_f32();
        s_out[r] = scale_f16;
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let dst = &mut q_out[r * dim..(r + 1) * dim];
        for (d, &b) in row.iter().enumerate() {
            let v = (bf16_to_f32(b) * inv).round().clamp(-127.0, 127.0);
            dst[d] = v as i8;
        }
    }
    Ok((q_out, s_out))
}

// =============================================================================
// Real CANN `aclrtMemcpy` Paged HBM Gather / Scatter (Single-Device Worker Thread)
// =============================================================================

fn ensure_pinned_dma(pinned: &mut Option<PinnedBuf<u8>>) -> Result<&mut PinnedBuf<u8>> {
    if pinned.as_ref().map(|b| b.len()).unwrap_or(0) < PINNED_DMA_BYTES {
        *pinned = Some(PinnedBuf::alloc_uninit(PINNED_DMA_BYTES)?);
    }
    Ok(pinned.as_mut().unwrap())
}

fn d2h_block_bytes(
    dev_ptr: *mut c_void,
    total_buf_bytes: usize,
    block_idx: usize,
    block_bytes: usize,
    dst_pinned: &mut PinnedBuf<u8>,
) -> Result<()> {
    let off = block_idx
        .checked_mul(block_bytes)
        .ok_or_else(|| anyhow::anyhow!("HBM block offset overflow"))?;
    ensure!(
        off + block_bytes <= total_buf_bytes,
        "HBM D2H block read OOB: off={off} len={block_bytes} buf={total_buf_bytes}"
    );
    ensure!(
        block_bytes <= dst_pinned.len(),
        "pinned staging buffer too small: need {block_bytes}, have {}",
        dst_pinned.len()
    );
    let src = unsafe { (dev_ptr as *const u8).add(off) as *const c_void };
    check_acl(
        unsafe {
            aclrtMemcpy(
                dst_pinned.as_mut_slice().as_mut_ptr() as *mut c_void,
                block_bytes,
                src,
                block_bytes,
                ACL_MEMCPY_DEVICE_TO_HOST,
            )
        },
        "aclrtMemcpy(KDN D2H paged block)",
    )
}

fn h2d_block_bytes(
    dev_ptr: *mut c_void,
    total_buf_bytes: usize,
    block_idx: usize,
    block_bytes: usize,
    src_pinned: &PinnedBuf<u8>,
) -> Result<()> {
    let off = block_idx
        .checked_mul(block_bytes)
        .ok_or_else(|| anyhow::anyhow!("HBM block offset overflow"))?;
    ensure!(
        off + block_bytes <= total_buf_bytes,
        "HBM H2D block write OOB: off={off} len={block_bytes} buf={total_buf_bytes}"
    );
    ensure!(
        block_bytes <= src_pinned.len(),
        "pinned staging buffer too small: need {block_bytes}, have {}",
        src_pinned.len()
    );
    let dst = unsafe { (dev_ptr as *mut u8).add(off) as *mut c_void };
    check_acl(
        unsafe {
            aclrtMemcpy(
                dst,
                block_bytes,
                src_pinned.as_slice().as_ptr() as *const c_void,
                block_bytes,
                ACL_MEMCPY_HOST_TO_DEVICE,
            )
        },
        "aclrtMemcpy(KDN H2D paged block)",
    )
}

fn bytes_to_u16_vec(src: &[u8], out: &mut Vec<u16>) {
    out.reserve(src.len() / 2);
    for pair in src.chunks_exact(2) {
        out.push(u16::from_le_bytes([pair[0], pair[1]]));
    }
}

fn u16_slice_to_bytes(src: &[u16], dst: &mut [u8]) {
    for (i, &w) in src.iter().enumerate() {
        let le = w.to_le_bytes();
        dst[2 * i] = le[0];
        dst[2 * i + 1] = le[1];
    }
}

/// Copies one sealed 256-token paged chunk `(c1_b0, c1_b1, c2_b, swa_b1)` from Ascend 910B HBM
/// (`KvCachePool`) and/or Active Host RAM (`RamLongKvPool`) via `aclrtMemcpy` through a reusable
/// host-pinned staging buffer into `dst`.
pub fn gather_ascend_hbm_chunk(
    ctx: &DeviceCtx,
    kv: &KvCachePool,
    ram_kv: Option<&RamLongKvPool>,
    pinned_opt: &mut Option<PinnedBuf<u8>>,
    blocks: AscendChunkBlocks,
    include_swa: bool,
    dst: &mut PinnedStagingSlab,
) -> Result<()> {
    blocks.validate(kv.num_swa_blocks, kv.total_c1_blocks(), kv.total_c2_blocks())?;
    ctx.set_current()?;
    ctx.sync()?;
    let pinned = ensure_pinned_dma(pinned_opt)?;
    dst.clear();

    // 1) LongKv + IndexerKey across the 4 source layers [2, 8, 14, 20]
    for (src_slot, &layer_idx) in DSV41_LONG_SOURCE_LAYERS.iter().enumerate() {
        let is_c2 = DSV41_C2_LAYERS.contains(&layer_idx);
        let phys_blocks: &[usize] = if is_c2 {
            &[blocks.c2_b as usize]
        } else {
            &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
        };
        let rows = phys_blocks.len() * KV_BLOCK_SIZE;

        // LongKv BF16 [rows, 512] (reads directly from Host RAM if block is RAM-backed, else HBM D2H)
        let mut long_bf16 = Vec::with_capacity(rows * DSV41_LONG_KV_DIM);
        let l_tensor = &kv.long_kv[src_slot];
        for &bid in phys_blocks {
            if let Some(rkv) = ram_kv.filter(|r| r.is_ram_block(src_slot, bid as i32)) {
                rkv.read_block_u16(src_slot, bid as i32, &mut long_bf16);
            } else {
                d2h_block_bytes(
                    l_tensor.buf.ptr,
                    l_tensor.buf.bytes,
                    bid,
                    LONG_BLOCK_BYTES,
                    pinned,
                )?;
                bytes_to_u16_vec(&pinned.as_slice()[..LONG_BLOCK_BYTES], &mut long_bf16);
            }
        }
        dst.long_kv.push(
            Dsv41LayerTensor::new(
                KvTensorRole::LongKv,
                layer_idx,
                rows,
                DSV41_LONG_KV_DIM,
                long_bf16,
            )
            .map_err(|e| anyhow::anyhow!("LongKv layer {layer_idx}: {e}"))?,
        );

        // IndexerKey I8 [rows, 128] + F16 scale [rows] -> canonical BF16 [rows, 128]
        let mut idx_i8 = Vec::with_capacity(rows * DSV41_INDEXER_DIM);
        let mut idx_sc = Vec::with_capacity(rows);
        let ik_tensor = &kv.index_k[src_slot];
        let is_tensor = &kv.index_k_scale[src_slot];
        for &bid in phys_blocks {
            d2h_block_bytes(
                ik_tensor.buf.ptr,
                ik_tensor.buf.bytes,
                bid,
                IDX_K_BLOCK_ELEMS,
                pinned,
            )?;
            idx_i8.extend(pinned.as_slice()[..IDX_K_BLOCK_ELEMS].iter().map(|&b| b as i8));

            d2h_block_bytes(
                is_tensor.buf.ptr,
                is_tensor.buf.bytes,
                bid,
                IDX_SCALE_BLOCK_BYTES,
                pinned,
            )?;
            for pair in pinned.as_slice()[..IDX_SCALE_BLOCK_BYTES].chunks_exact(2) {
                idx_sc.push(f16::from_bits(u16::from_le_bytes([pair[0], pair[1]])));
            }
        }
        let idx_bf16 = dequant_ascend_indexer_i8_to_bf16(&idx_i8, &idx_sc, rows, DSV41_INDEXER_DIM)?;
        dst.indexer_keys.push(
            Dsv41LayerTensor::new(
                KvTensorRole::IndexerKey,
                layer_idx,
                rows,
                DSV41_INDEXER_DIM,
                idx_bf16,
            )
            .map_err(|e| anyhow::anyhow!("IndexerKey layer {layer_idx}: {e}"))?,
        );
    }

    // 2) Optional SWA-128 trailing window across all 40 layers (physical block `swa_b1`)
    if include_swa && blocks.swa_b1 > 0 {
        let bid = blocks.swa_b1 as usize;
        for layer_idx in 0..(kv.swa_kv.len().min(DSV41_SWA_LAYER_COUNT as usize)) {
            let swa_tensor = &kv.swa_kv[layer_idx];
            d2h_block_bytes(
                swa_tensor.buf.ptr,
                swa_tensor.buf.bytes,
                bid,
                LONG_BLOCK_BYTES,
                pinned,
            )?;
            let mut swa_bf16 = Vec::with_capacity(LONG_BLOCK_ELEMS);
            bytes_to_u16_vec(&pinned.as_slice()[..LONG_BLOCK_BYTES], &mut swa_bf16);
            dst.swa_window.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::SwaWindow,
                    layer_idx as u16,
                    DSV41_SWA_WINDOW_TOKENS,
                    DSV41_SWA_DIM,
                    swa_bf16,
                )
                .map_err(|e| anyhow::anyhow!("SwaWindow layer {layer_idx}: {e}"))?,
            );
        }
    }

    Ok(())
}

/// Scatters a decoded `PinnedStagingSlab` into Ascend 910B HBM (`KvCachePool`) and/or Active
/// Host RAM (`RamLongKvPool`) physical blocks `(c1_b0, c1_b1, c2_b, swa_b1)`.
/// Only `write_ram == true` (i.e. `tp_rank == 0`) writes shared Host RAM Long KV blocks.
pub fn scatter_ascend_hbm_chunk(
    ctx: &DeviceCtx,
    kv: &mut KvCachePool,
    ram_kv: Option<&RamLongKvPool>,
    write_ram: bool,
    pinned_opt: &mut Option<PinnedBuf<u8>>,
    blocks: AscendChunkBlocks,
    src: &PinnedStagingSlab,
) -> Result<()> {
    blocks.validate(kv.num_swa_blocks, kv.total_c1_blocks(), kv.total_c2_blocks())?;
    ctx.set_current()?;
    ctx.sync()?;
    let pinned = ensure_pinned_dma(pinned_opt)?;

    // 1) LongKv BF16 -> `kv.long_kv[0..4]` (HBM) or `ram_kv` (Host RAM)
    for t in &src.long_kv {
        let src_slot = DSV41_LONG_SOURCE_LAYERS
            .iter()
            .position(|&l| l == t.layer_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown LongKv source layer {}", t.layer_idx))?;
        let is_c2 = DSV41_C2_LAYERS.contains(&t.layer_idx);
        let phys_blocks: &[usize] = if is_c2 {
            &[blocks.c2_b as usize]
        } else {
            &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
        };
        let l_tensor = &kv.long_kv[src_slot];
        for (bi, &bid) in phys_blocks.iter().enumerate() {
            let start = bi * LONG_BLOCK_ELEMS;
            let end = (start + LONG_BLOCK_ELEMS).min(t.bf16_data.len());
            if let Some(rkv) = ram_kv.filter(|r| r.is_ram_block(src_slot, bid as i32)) {
                if write_ram {
                    let slice = if start < end {
                        &t.bf16_data[start..end]
                    } else {
                        &[]
                    };
                    unsafe {
                        rkv.write_block_u16(src_slot, bid as i32, slice);
                    }
                }
                continue;
            }
            let dst_slice = &mut pinned.as_mut_slice()[..LONG_BLOCK_BYTES];
            dst_slice.fill(0);
            if start < end {
                let slice = &t.bf16_data[start..end];
                u16_slice_to_bytes(slice, &mut dst_slice[..slice.len() * 2]);
            }
            h2d_block_bytes(
                l_tensor.buf.ptr,
                l_tensor.buf.bytes,
                bid,
                LONG_BLOCK_BYTES,
                pinned,
            )?;
        }
    }

    // 2) IndexerKey BF16 -> dynamic per-row I8 + F16 scale -> `kv.index_k` & `kv.index_k_scale`
    for t in &src.indexer_keys {
        let src_slot = DSV41_LONG_SOURCE_LAYERS
            .iter()
            .position(|&l| l == t.layer_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown IndexerKey source layer {}", t.layer_idx))?;
        let (idx_i8, idx_sc) = quant_bf16_to_ascend_indexer_i8(&t.bf16_data, t.rows, t.dim)?;
        let is_c2 = DSV41_C2_LAYERS.contains(&t.layer_idx);
        let phys_blocks: &[usize] = if is_c2 {
            &[blocks.c2_b as usize]
        } else {
            &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
        };
        let ik_tensor = &kv.index_k[src_slot];
        let is_tensor = &kv.index_k_scale[src_slot];
        for (bi, &bid) in phys_blocks.iter().enumerate() {
            let k_start = bi * IDX_K_BLOCK_ELEMS;
            let k_end = (k_start + IDX_K_BLOCK_ELEMS).min(idx_i8.len());
            let k_dst = &mut pinned.as_mut_slice()[..IDX_K_BLOCK_ELEMS];
            k_dst.fill(0);
            if k_start < k_end {
                for (i, &q) in idx_i8[k_start..k_end].iter().enumerate() {
                    k_dst[i] = q as u8;
                }
            }
            h2d_block_bytes(
                ik_tensor.buf.ptr,
                ik_tensor.buf.bytes,
                bid,
                IDX_K_BLOCK_ELEMS,
                pinned,
            )?;

            let s_start = bi * IDX_SCALE_BLOCK_ELEMS;
            let s_end = (s_start + IDX_SCALE_BLOCK_ELEMS).min(idx_sc.len());
            let s_dst = &mut pinned.as_mut_slice()[..IDX_SCALE_BLOCK_BYTES];
            s_dst.fill(0);
            if s_start < s_end {
                for (i, &sc) in idx_sc[s_start..s_end].iter().enumerate() {
                    let le = sc.to_bits().to_le_bytes();
                    s_dst[2 * i] = le[0];
                    s_dst[2 * i + 1] = le[1];
                }
            }
            h2d_block_bytes(
                is_tensor.buf.ptr,
                is_tensor.buf.bytes,
                bid,
                IDX_SCALE_BLOCK_BYTES,
                pinned,
            )?;
        }
    }

    // 3) Optional SwaWindow BF16 -> `kv.swa_kv[layer]` block `swa_b1`
    if blocks.swa_b1 > 0 {
        for t in &src.swa_window {
            let li = t.layer_idx as usize;
            if li >= kv.swa_kv.len() {
                continue;
            }
            let swa_tensor = &kv.swa_kv[li];
            let copy_elems = t.bf16_data.len().min(LONG_BLOCK_ELEMS);
            let dst_slice = &mut pinned.as_mut_slice()[..LONG_BLOCK_BYTES];
            dst_slice.fill(0);
            // Right-align trailing SWA rows when `t.rows < 128`? No: rows are sequential 0..t.rows in swa_b1
            u16_slice_to_bytes(&t.bf16_data[..copy_elems], &mut dst_slice[..copy_elems * 2]);
            h2d_block_bytes(
                swa_tensor.buf.ptr,
                swa_tensor.buf.bytes,
                blocks.swa_b1 as usize,
                LONG_BLOCK_BYTES,
                pinned,
            )?;
        }
    }

    Ok(())
}

// =============================================================================
// Binary Packing for `PinnedStagingSlab` (Multi-Node Cluster Control Plane)
// =============================================================================

fn role_to_u8(role: KvTensorRole) -> u8 {
    match role {
        KvTensorRole::LongKv => 0,
        KvTensorRole::IndexerKey => 1,
        KvTensorRole::IndexerScale => 2,
        KvTensorRole::SwaWindow => 3,
        KvTensorRole::CarryState => 4,
        KvTensorRole::DenseKv => 5,
    }
}

fn role_from_u8(v: u8) -> Result<KvTensorRole> {
    match v {
        0 => Ok(KvTensorRole::LongKv),
        1 => Ok(KvTensorRole::IndexerKey),
        2 => Ok(KvTensorRole::IndexerScale),
        3 => Ok(KvTensorRole::SwaWindow),
        4 => Ok(KvTensorRole::CarryState),
        5 => Ok(KvTensorRole::DenseKv),
        other => bail!("invalid KvTensorRole tag {other}"),
    }
}

/// Compact little-endian binary serialization of `PinnedStagingSlab` for cross-node master<->worker
/// KDN block gather/scatter without JSON overhead.
pub fn encode_staging_slab_bin(slab: &PinnedStagingSlab) -> Vec<u8> {
    let total_tensors =
        slab.long_kv.len() + slab.indexer_keys.len() + slab.swa_window.len() + slab.carry_states.len();
    let mut out = Vec::with_capacity(64 + total_tensors * 4096);
    out.extend_from_slice(&(total_tensors as u32).to_le_bytes());
    let all = slab
        .long_kv
        .iter()
        .chain(slab.indexer_keys.iter())
        .chain(slab.swa_window.iter())
        .chain(slab.carry_states.iter());
    for t in all {
        out.push(role_to_u8(t.role));
        out.extend_from_slice(&t.layer_idx.to_le_bytes());
        out.extend_from_slice(&(t.rows as u32).to_le_bytes());
        out.extend_from_slice(&(t.dim as u32).to_le_bytes());
        out.extend_from_slice(&(t.bf16_data.len() as u32).to_le_bytes());
        out.reserve(t.bf16_data.len() * 2);
        for &w in &t.bf16_data {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

pub fn decode_staging_slab_bin(raw: &[u8]) -> Result<PinnedStagingSlab> {
    ensure!(raw.len() >= 4, "truncated staging slab header");
    let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let mut off = 4usize;
    let mut slab = PinnedStagingSlab::default();
    for _ in 0..count {
        ensure!(off + 15 <= raw.len(), "truncated staging slab tensor header");
        let role = role_from_u8(raw[off])?;
        let layer_idx = u16::from_le_bytes([raw[off + 1], raw[off + 2]]);
        let rows = u32::from_le_bytes([raw[off + 3], raw[off + 4], raw[off + 5], raw[off + 6]]) as usize;
        let dim = u32::from_le_bytes([raw[off + 7], raw[off + 8], raw[off + 9], raw[off + 10]]) as usize;
        let elems = u32::from_le_bytes([raw[off + 11], raw[off + 12], raw[off + 13], raw[off + 14]]) as usize;
        off += 15;
        let nbytes = elems
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("staging slab tensor len overflow"))?;
        ensure!(off + nbytes <= raw.len(), "truncated staging slab tensor data");
        let mut bf16_data = Vec::with_capacity(elems);
        for pair in raw[off..off + nbytes].chunks_exact(2) {
            bf16_data.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        off += nbytes;
        let tensor = Dsv41LayerTensor::new(role, layer_idx, rows, dim, bf16_data)
            .map_err(|e| anyhow::anyhow!("decode staging slab tensor: {e}"))?;
        match role {
            KvTensorRole::LongKv => slab.long_kv.push(tensor),
            KvTensorRole::IndexerKey => slab.indexer_keys.push(tensor),
            KvTensorRole::SwaWindow => slab.swa_window.push(tensor),
            KvTensorRole::CarryState => slab.carry_states.push(tensor),
            other => bail!("unexpected tensor role {other:?} in staging slab"),
        }
    }
    Ok(slab)
}

// =============================================================================
// `lmkdn::PagedDeviceBackend` Implementation (Real Ascend Engine + Host Test IO)
// =============================================================================

/// Low-level block transfer abstraction implemented by both:
/// - `DeepSeekV41Engine` (real CANN `aclrtMemcpy` across local or multi-node Ascend 910B NPUs)
/// - `HostAscendPagedHbmIo` (in-memory host mirror of exact Ascend `KvCachePool` I8/F16/BF16 layout)
pub trait AscendHbmIo: Send + Sync {
    fn gather_blocks(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
        dst: &mut PinnedStagingSlab,
    ) -> Result<()>;

    fn scatter_blocks(
        &self,
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        src: &PinnedStagingSlab,
    ) -> Result<()>;
}

/// Ascend 910B [`PagedDeviceBackend`] bridging logical `PagedPinnedBridge` slots to physical
/// Ascend 910B 3-pool KV-cache descriptors `(c1_b0, c1_b1, c2_b, swa_b1)` on a target DP replica.
pub struct AscendHbmPagedBackend<I: AscendHbmIo> {
    model_id: String,
    dp_idx: usize,
    io: Arc<I>,
    include_swa: AtomicBool,
    slot_blocks: RwLock<HashMap<usize, AscendChunkBlocks>>,
    received_swa_hints: Mutex<Vec<(usize, SwaRecomputeHint)>>,
}

impl<I: AscendHbmIo> AscendHbmPagedBackend<I> {
    pub fn new(model_id: impl Into<String>, dp_idx: usize, io: Arc<I>) -> Self {
        Self {
            model_id: model_id.into(),
            dp_idx,
            io,
            include_swa: AtomicBool::new(false),
            slot_blocks: RwLock::new(HashMap::new()),
            received_swa_hints: Mutex::new(Vec::new()),
        }
    }

    pub fn set_include_swa(&self, include: bool) {
        self.include_swa.store(include, Ordering::Relaxed);
    }

    pub fn bind_slot(&self, slot_id: usize, blocks: AscendChunkBlocks) {
        self.slot_blocks.write().unwrap().insert(slot_id, blocks);
    }

    pub fn slot_blocks(&self, slot_id: usize) -> Option<AscendChunkBlocks> {
        self.slot_blocks.read().unwrap().get(&slot_id).copied()
    }

    pub fn received_swa_hints(&self) -> Vec<(usize, SwaRecomputeHint)> {
        self.received_swa_hints.lock().unwrap().clone()
    }
}

impl<I: AscendHbmIo> PagedDeviceBackend for AscendHbmPagedBackend<I> {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn block_tokens(&self) -> usize {
        DSV41_DEFAULT_BLOCK_TOKENS
    }

    fn d2h_gather_slot(
        &self,
        slot_id: usize,
        _token_start: usize,
        _token_count: usize,
        dst: &mut PinnedStagingSlab,
    ) -> lmkdn::Result<()> {
        let blocks = self.slot_blocks(slot_id).ok_or_else(|| {
            KdnError::InvalidArgument(format!("Ascend slot {slot_id} not bound to physical KV blocks"))
        })?;
        let include_swa = self.include_swa.load(Ordering::Relaxed);
        self.io
            .gather_blocks(self.dp_idx, blocks, include_swa, dst)
            .map_err(|e| KdnError::Transport(format!("Ascend HBM D2H gather failed: {e:#}")))
    }

    fn h2d_scatter_slot(
        &self,
        slot_id: usize,
        src: &PinnedStagingSlab,
        swa_hint: Option<&SwaRecomputeHint>,
    ) -> lmkdn::Result<()> {
        let blocks = self.slot_blocks(slot_id).ok_or_else(|| {
            KdnError::InvalidArgument(format!("Ascend slot {slot_id} not bound to physical KV blocks"))
        })?;
        self.io
            .scatter_blocks(self.dp_idx, blocks, src)
            .map_err(|e| KdnError::Transport(format!("Ascend HBM H2D scatter failed: {e:#}")))?;
        if let Some(hint) = swa_hint {
            self.received_swa_hints
                .lock()
                .unwrap()
                .push((slot_id, hint.clone()));
        }
        Ok(())
    }
}

/// In-memory host mirror of Ascend 910B `KvCachePool` physical layout (`long_kv[4]` BF16,
/// `index_k[4]` I8, `index_k_scale[4]` F16, `swa_kv[40]` BF16) for zero-NPU-lock unit tests and
/// `dsv41-kdn-smoke` self-tests.
pub struct HostAscendPagedHbmIo {
    num_blocks: usize,
    long_kv: RwLock<Vec<Vec<u16>>>,
    index_k: RwLock<Vec<Vec<i8>>>,
    index_k_scale: RwLock<Vec<Vec<f16>>>,
    swa_kv: RwLock<Vec<Vec<u16>>>,
}

impl HostAscendPagedHbmIo {
    pub fn new(num_blocks: usize) -> Self {
        let long_kv = (0..4)
            .map(|_| vec![0u16; num_blocks * LONG_BLOCK_ELEMS])
            .collect();
        let index_k = (0..4)
            .map(|_| vec![0i8; num_blocks * IDX_K_BLOCK_ELEMS])
            .collect();
        let index_k_scale = (0..4)
            .map(|_| vec![f16::ZERO; num_blocks * IDX_SCALE_BLOCK_ELEMS])
            .collect();
        let swa_kv = (0..DSV41_SWA_LAYER_COUNT as usize)
            .map(|_| vec![0u16; num_blocks * LONG_BLOCK_ELEMS])
            .collect();
        Self {
            num_blocks,
            long_kv: RwLock::new(long_kv),
            index_k: RwLock::new(index_k),
            index_k_scale: RwLock::new(index_k_scale),
            swa_kv: RwLock::new(swa_kv),
        }
    }

    pub fn write_host_chunk(&self, blocks: AscendChunkBlocks, chunk: &Dsv41HostChunk) -> Result<()> {
        let mut slab = PinnedStagingSlab::default();
        slab.load_from_host_chunk(chunk);
        self.scatter_blocks(0, blocks, &slab)
    }

    pub fn read_host_chunk(
        &self,
        blocks: AscendChunkBlocks,
        chunk_id: ChunkId,
        model_id: &str,
        token_start: usize,
        include_swa: bool,
    ) -> Result<Dsv41HostChunk> {
        let mut slab = PinnedStagingSlab::default();
        self.gather_blocks(0, blocks, include_swa, &mut slab)?;
        Ok(slab.into_host_chunk(chunk_id, model_id, token_start, DSV41_DEFAULT_BLOCK_TOKENS))
    }
}

impl AscendHbmIo for HostAscendPagedHbmIo {
    fn gather_blocks(
        &self,
        _dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
        dst: &mut PinnedStagingSlab,
    ) -> Result<()> {
        blocks.validate(self.num_blocks, self.num_blocks, self.num_blocks)?;
        dst.clear();
        let long_g = self.long_kv.read().unwrap();
        let ik_g = self.index_k.read().unwrap();
        let is_g = self.index_k_scale.read().unwrap();

        for (src_slot, &layer_idx) in DSV41_LONG_SOURCE_LAYERS.iter().enumerate() {
            let is_c2 = DSV41_C2_LAYERS.contains(&layer_idx);
            let phys_blocks: &[usize] = if is_c2 {
                &[blocks.c2_b as usize]
            } else {
                &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
            };
            let rows = phys_blocks.len() * KV_BLOCK_SIZE;

            let mut long_bf16 = Vec::with_capacity(rows * DSV41_LONG_KV_DIM);
            let mut idx_i8 = Vec::with_capacity(rows * DSV41_INDEXER_DIM);
            let mut idx_sc = Vec::with_capacity(rows);
            for &bid in phys_blocks {
                let l_off = bid * LONG_BLOCK_ELEMS;
                long_bf16.extend_from_slice(&long_g[src_slot][l_off..l_off + LONG_BLOCK_ELEMS]);
                let k_off = bid * IDX_K_BLOCK_ELEMS;
                idx_i8.extend_from_slice(&ik_g[src_slot][k_off..k_off + IDX_K_BLOCK_ELEMS]);
                let s_off = bid * IDX_SCALE_BLOCK_ELEMS;
                idx_sc.extend_from_slice(&is_g[src_slot][s_off..s_off + IDX_SCALE_BLOCK_ELEMS]);
            }

            dst.long_kv.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::LongKv,
                    layer_idx,
                    rows,
                    DSV41_LONG_KV_DIM,
                    long_bf16,
                )
                .map_err(|e| anyhow::anyhow!("host LongKv layer {layer_idx}: {e}"))?,
            );
            let idx_bf16 =
                dequant_ascend_indexer_i8_to_bf16(&idx_i8, &idx_sc, rows, DSV41_INDEXER_DIM)?;
            dst.indexer_keys.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::IndexerKey,
                    layer_idx,
                    rows,
                    DSV41_INDEXER_DIM,
                    idx_bf16,
                )
                .map_err(|e| anyhow::anyhow!("host IndexerKey layer {layer_idx}: {e}"))?,
            );
        }

        if include_swa && blocks.swa_b1 > 0 {
            let swa_g = self.swa_kv.read().unwrap();
            let bid = blocks.swa_b1 as usize;
            let off = bid * LONG_BLOCK_ELEMS;
            for layer_idx in 0..DSV41_SWA_LAYER_COUNT as usize {
                dst.swa_window.push(
                    Dsv41LayerTensor::new(
                        KvTensorRole::SwaWindow,
                        layer_idx as u16,
                        DSV41_SWA_WINDOW_TOKENS,
                        DSV41_SWA_DIM,
                        swa_g[layer_idx][off..off + LONG_BLOCK_ELEMS].to_vec(),
                    )
                    .map_err(|e| anyhow::anyhow!("host SwaWindow layer {layer_idx}: {e}"))?,
                );
            }
        }
        Ok(())
    }

    fn scatter_blocks(
        &self,
        _dp_idx: usize,
        blocks: AscendChunkBlocks,
        src: &PinnedStagingSlab,
    ) -> Result<()> {
        blocks.validate(self.num_blocks, self.num_blocks, self.num_blocks)?;
        {
            let mut long_g = self.long_kv.write().unwrap();
            for t in &src.long_kv {
                let src_slot = DSV41_LONG_SOURCE_LAYERS
                    .iter()
                    .position(|&l| l == t.layer_idx)
                    .ok_or_else(|| anyhow::anyhow!("unknown LongKv layer {}", t.layer_idx))?;
                let is_c2 = DSV41_C2_LAYERS.contains(&t.layer_idx);
                let phys_blocks: &[usize] = if is_c2 {
                    &[blocks.c2_b as usize]
                } else {
                    &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
                };
                for (bi, &bid) in phys_blocks.iter().enumerate() {
                    let start = bi * LONG_BLOCK_ELEMS;
                    let end = (start + LONG_BLOCK_ELEMS).min(t.bf16_data.len());
                    let off = bid * LONG_BLOCK_ELEMS;
                    long_g[src_slot][off..off + LONG_BLOCK_ELEMS].fill(0);
                    if start < end {
                        let len = end - start;
                        long_g[src_slot][off..off + len]
                            .copy_from_slice(&t.bf16_data[start..end]);
                    }
                }
            }
        }
        {
            let mut ik_g = self.index_k.write().unwrap();
            let mut is_g = self.index_k_scale.write().unwrap();
            for t in &src.indexer_keys {
                let src_slot = DSV41_LONG_SOURCE_LAYERS
                    .iter()
                    .position(|&l| l == t.layer_idx)
                    .ok_or_else(|| anyhow::anyhow!("unknown IndexerKey layer {}", t.layer_idx))?;
                let (idx_i8, idx_sc) =
                    quant_bf16_to_ascend_indexer_i8(&t.bf16_data, t.rows, t.dim)?;
                let is_c2 = DSV41_C2_LAYERS.contains(&t.layer_idx);
                let phys_blocks: &[usize] = if is_c2 {
                    &[blocks.c2_b as usize]
                } else {
                    &[blocks.c1_b0 as usize, blocks.c1_b1 as usize]
                };
                for (bi, &bid) in phys_blocks.iter().enumerate() {
                    let k_start = bi * IDX_K_BLOCK_ELEMS;
                    let k_end = (k_start + IDX_K_BLOCK_ELEMS).min(idx_i8.len());
                    let k_off = bid * IDX_K_BLOCK_ELEMS;
                    ik_g[src_slot][k_off..k_off + IDX_K_BLOCK_ELEMS].fill(0);
                    if k_start < k_end {
                        let len = k_end - k_start;
                        ik_g[src_slot][k_off..k_off + len]
                            .copy_from_slice(&idx_i8[k_start..k_end]);
                    }

                    let s_start = bi * IDX_SCALE_BLOCK_ELEMS;
                    let s_end = (s_start + IDX_SCALE_BLOCK_ELEMS).min(idx_sc.len());
                    let s_off = bid * IDX_SCALE_BLOCK_ELEMS;
                    is_g[src_slot][s_off..s_off + IDX_SCALE_BLOCK_ELEMS].fill(f16::ZERO);
                    if s_start < s_end {
                        let len = s_end - s_start;
                        is_g[src_slot][s_off..s_off + len]
                            .copy_from_slice(&idx_sc[s_start..s_end]);
                    }
                }
            }
        }
        if !src.swa_window.is_empty() && blocks.swa_b1 > 0 {
            let mut swa_g = self.swa_kv.write().unwrap();
            let bid = blocks.swa_b1 as usize;
            let off = bid * LONG_BLOCK_ELEMS;
            for t in &src.swa_window {
                let li = t.layer_idx as usize;
                if li < swa_g.len() {
                    let len = t.bf16_data.len().min(LONG_BLOCK_ELEMS);
                    swa_g[li][off..off + LONG_BLOCK_ELEMS].fill(0);
                    swa_g[li][off..off + len].copy_from_slice(&t.bf16_data[..len]);
                }
            }
        }
        Ok(())
    }
}

// =============================================================================
// Policy Parsing, Base64 Wire Helpers & Self-Framing `LMKDN001` File I/O
// =============================================================================

pub fn parse_transfer_policy(s: Option<&str>) -> Result<TransferPolicy> {
    let Some(raw) = s.map(|v| v.trim()).filter(|v| !v.is_empty()) else {
        return Ok(TransferPolicy::AsymmetricWan);
    };
    match raw.to_ascii_lowercase().as_str() {
        "full_lossless" | "full-lossless" | "full" | "lossless" => Ok(TransferPolicy::FullLossless),
        "elide_swa_tail_lossless" | "elide-swa-tail-lossless" | "elide_swa" | "elide-swa" | "lan" => {
            Ok(TransferPolicy::ElideSwaTailLossless)
        }
        "asymmetric_wan" | "asymmetric-wan" | "wan" => Ok(TransferPolicy::AsymmetricWan),
        other => bail!(
            "unknown KDN transfer policy '{other}' (expected 'full_lossless', 'elide_swa_tail_lossless', or 'asymmetric_wan')"
        ),
    }
}

pub fn codec_options_for(
    policy: TransferPolicy,
    bitplane_override: Option<bool>,
) -> Dsv41CodecOptions {
    let mut opts = Dsv41CodecOptions::for_policy(policy);
    if let Some(bp) = bitplane_override {
        opts.long_kv_bitplane = bp;
        if policy != TransferPolicy::AsymmetricWan {
            opts.indexer_bitplane = bp;
        }
    }
    opts
}

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    match data.len() - i {
        1 => {
            let n = (data[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    ensure!(
        clean.len() % 4 == 0,
        "invalid base64 length {} (must be multiple of 4)",
        clean.len()
    );
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for quad in clean.chunks_exact(4) {
        let a = val(quad[0]).ok_or_else(|| anyhow::anyhow!("invalid base64 char"))?;
        let b = val(quad[1]).ok_or_else(|| anyhow::anyhow!("invalid base64 char"))?;
        out.push((a << 2) | (b >> 4));
        if quad[2] != b'=' {
            let c = val(quad[2]).ok_or_else(|| anyhow::anyhow!("invalid base64 char"))?;
            out.push((b << 4) | (c >> 2));
            if quad[3] != b'=' {
                let d = val(quad[3]).ok_or_else(|| anyhow::anyhow!("invalid base64 char"))?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Writes 1 or more canonical `LMKDN001` frames sequentially to `path`.
/// Because `LMKDN001` headers are self-delimiting (`24 + hdr_len + payload_len + 4`), a single
/// frame file is an exact raw `LMKDN001` blob and multi-chunk files concatenate cleanly for
/// cross-hardware parity exchange with `OminiX-DS4F-MLX` (`w5`) or any `lmkdn` consumer.
pub fn write_kdn_frames_file(path: impl AsRef<Path>, frames: &[KdnChunkFrame]) -> Result<usize> {
    let mut all = Vec::new();
    for f in frames {
        let bytes = f
            .to_bytes()
            .map_err(|e| anyhow::anyhow!("serialize LMKDN001 frame {}: {e}", f.chunk_id.short_hex()))?;
        all.extend_from_slice(&bytes);
    }
    let p = path.as_ref();
    if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", p.display()))?;
    }
    std::fs::write(p, &all).with_context(|| format!("write LMKDN001 file {}", p.display()))?;
    Ok(all.len())
}

/// Reads and IEEE-CRC32-verifies 1 or more self-delimiting `LMKDN001` frames from `path`.
pub fn read_kdn_frames_file(path: impl AsRef<Path>) -> Result<Vec<KdnChunkFrame>> {
    let p = path.as_ref();
    let raw = std::fs::read(p).with_context(|| format!("read LMKDN001 file {}", p.display()))?;
    parse_kdn_frame_stream(&raw)
}

/// Parses 1 or more concatenated canonical `LMKDN001` frames from a byte slice.
pub fn parse_kdn_frame_stream(raw: &[u8]) -> Result<Vec<KdnChunkFrame>> {
    ensure!(!raw.is_empty(), "empty LMKDN001 byte stream");
    let mut off = 0usize;
    let mut frames = Vec::new();
    while off < raw.len() {
        ensure!(
            off + 28 <= raw.len(),
            "truncated LMKDN001 frame header at byte offset {off}"
        );
        ensure!(
            &raw[off..off + 8] == b"LMKDN001",
            "invalid LMKDN001 magic at offset {off}"
        );
        let hdr_len = u32::from_le_bytes([
            raw[off + 12],
            raw[off + 13],
            raw[off + 14],
            raw[off + 15],
        ]) as usize;
        let payload_len = u64::from_le_bytes([
            raw[off + 16],
            raw[off + 17],
            raw[off + 18],
            raw[off + 19],
            raw[off + 20],
            raw[off + 21],
            raw[off + 22],
            raw[off + 23],
        ]) as usize;
        let frame_len = 24usize
            .checked_add(hdr_len)
            .and_then(|v| v.checked_add(payload_len))
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| anyhow::anyhow!("LMKDN001 frame length overflow at offset {off}"))?;
        ensure!(
            off + frame_len <= raw.len(),
            "truncated LMKDN001 frame at offset {off}: need {frame_len}B, remaining {}B",
            raw.len() - off
        );
        let frame = KdnChunkFrame::from_bytes(&raw[off..off + frame_len])
            .map_err(|e| anyhow::anyhow!("decode LMKDN001 frame at offset {off}: {e}"))?;
        frames.push(frame);
        off += frame_len;
    }
    Ok(frames)
}

/// Deterministic synthetic DeepSeek-V4.1 MLA+C2+SWA chunk generator (snapped onto exact
/// `NVFP4_GS16` LongKv grid with planted Indexer needle) for self-tests and cross-hardware
/// Ascend <-> MLX file parity benchmarks.
pub fn make_synthetic_dsv41_chunk(
    chunk_id: ChunkId,
    model_id: &str,
    token_start: usize,
    token_count: usize,
    query: &[f32],
    needle_row: usize,
    include_swa: bool,
) -> Result<Dsv41HostChunk> {
    use lmkdn::codec::quantize_nvfp4_gs16_bf16;
    use lmkdn::dsv41::dsv41_long_layer_rows;

    let make_nvfp4_grid = |rows: usize, dim: usize, seed: u64| -> Result<Vec<u16>> {
        let mut x = seed ^ 0xd1b5_4a32_d192_ed03;
        let mut next_u32 = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u32
        };
        let n = rows * dim;
        let mut raw = Vec::with_capacity(n);
        for g in 0..(n / 16) {
            let amp = 1.0 + 0.015 * ((g / 32) as f32);
            for k in 0..16 {
                let v = if k == 0 {
                    amp * 5.6
                } else {
                    let mut sum = 0.0f32;
                    for _ in 0..6 {
                        sum += (next_u32() as f32) / (u32::MAX as f32) - 0.5;
                    }
                    sum * amp * 0.42
                };
                raw.push(f32_to_bf16(v));
            }
        }
        quantize_nvfp4_gs16_bf16(&raw).map_err(|e| anyhow::anyhow!("{e}"))
    };

    let mut long_kv = Vec::with_capacity(4);
    let mut indexer_keys = Vec::with_capacity(4);
    for &layer in &DSV41_LONG_SOURCE_LAYERS {
        let rows = dsv41_long_layer_rows(layer, token_count).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ldata = make_nvfp4_grid(rows, DSV41_LONG_KV_DIM, (token_start as u64 + 1) * 101 + layer as u64)?;
        long_kv.push(
            Dsv41LayerTensor::new(KvTensorRole::LongKv, layer, rows, DSV41_LONG_KV_DIM, ldata)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
        );
        let nr = needle_row.min(rows.saturating_sub(1));
        let mut idata = Vec::with_capacity(rows * DSV41_INDEXER_DIM);
        for r in 0..rows {
            for d in 0..DSV41_INDEXER_DIM {
                let qd = query.get(d).copied().unwrap_or(0.5);
                let v = if r == nr {
                    qd * 3.0
                } else {
                    ((r * 29 + d * 13) as f32 * 0.19).cos() * 0.45
                };
                idata.push(f32_to_bf16(v));
            }
        }
        indexer_keys.push(
            Dsv41LayerTensor::new(KvTensorRole::IndexerKey, layer, rows, DSV41_INDEXER_DIM, idata)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
        );
    }

    let swa_window = if include_swa {
        let mut layers = Vec::with_capacity(DSV41_SWA_LAYER_COUNT as usize);
        for layer_idx in 0..DSV41_SWA_LAYER_COUNT {
            let mut data = Vec::with_capacity(DSV41_SWA_WINDOW_TOKENS * DSV41_SWA_DIM);
            for r in 0..DSV41_SWA_WINDOW_TOKENS {
                for d in 0..DSV41_SWA_DIM {
                    let v = (((token_start + r) * 7 + (layer_idx as usize) * 13 + d) % 97) as f32
                        * 0.02
                        - 0.96;
                    data.push(f32_to_bf16(v));
                }
            }
            layers.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::SwaWindow,
                    layer_idx,
                    DSV41_SWA_WINDOW_TOKENS,
                    DSV41_SWA_DIM,
                    data,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
        }
        layers
    } else {
        Vec::new()
    };

    Ok(Dsv41HostChunk {
        chunk_id,
        model_id: model_id.to_string(),
        token_start,
        token_count,
        long_kv,
        indexer_keys,
        swa_window,
        carry_states: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmkdn::adapters::{
        PagedPinnedBridge, SimulatedUnifiedArenaBackend, UnifiedSliceBridge,
    };
    use lmkdn::addressing::{sha256_bytes, vision_cache_sentinel, PrefixChainHasher};
    use lmkdn::dsv41::{extract_swa_recompute_tokens, DSV41_PROFILE_ID};
    use lmkdn::store::MemoryKvStore;
    use lmkdn::tcp_transport::{TcpKvServer, TcpKvTransport, TcpTransportConfig};
    use lmkdn::transport::{KvDeviceBridge, KvTransport};
    use std::net::SocketAddr;

    #[test]
    fn ascend_indexer_i8_f16_roundtrip_preserves_cosine_and_topk() {
        let rows = 128usize;
        let dim = DSV41_INDEXER_DIM;
        let query: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.37).sin()).collect();
        let needle = 41usize;
        let mut src_bf16 = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for (d, &q) in query.iter().enumerate() {
                let v = if r == needle {
                    q * 3.2
                } else {
                    ((r * 17 + d * 11) as f32 * 0.23).cos() * 0.45
                };
                src_bf16.push(f32_to_bf16(v));
            }
        }
        let (q, sc) = quant_bf16_to_ascend_indexer_i8(&src_bf16, rows, dim).unwrap();
        let dec = dequant_ascend_indexer_i8_to_bf16(&q, &sc, rows, dim).unwrap();

        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in src_bf16.iter().zip(dec.iter()) {
            let fa = bf16_to_f32(a) as f64;
            let fb = bf16_to_f32(b) as f64;
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9995, "Ascend I8+F16 indexer cosine too low: {cos}");

        // Verify Top-1 needle row preserved after Ascend I8+F16 quant/dequant
        let best_row = (0..rows)
            .max_by(|&r1, &r2| {
                let score = |r: usize| -> f32 {
                    (0..dim)
                        .map(|d| bf16_to_f32(dec[r * dim + d]) * query[d])
                        .sum()
                };
                score(r1).partial_cmp(&score(r2)).unwrap()
            })
            .unwrap();
        assert_eq!(best_row, needle);
    }

    #[test]
    fn ascend_hbm_layout_to_lmkdn001_to_mlx_unified_parity_roundtrip() {
        let model_id = "DeepSeek-V4.1-Flash-1214";
        let hasher =
            PrefixChainHasher::new(model_id, DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS)
                .unwrap();

        // Multimodal prompt: 512 text + 128 vision sentinels + 128 trailing text = 768 tokens (3 blocks)
        let img_sha = sha256_bytes(b"ascend-kdn-multimodal-frame");
        let mut prompt: Vec<i32> = (1000..1512).collect();
        for r in 0..128 {
            prompt.push(vision_cache_sentinel(&img_sha, r));
        }
        prompt.extend(2000..2128);
        let cids = hasher.hash_all_full_blocks(&prompt);
        assert_eq!(cids.len(), 3);

        let query: Vec<f32> = (0..DSV41_INDEXER_DIM)
            .map(|d| (d as f32 * 0.29).sin())
            .collect();
        let needle_row = 33usize;

        // 1) Origin: Ascend 910B physical HBM layout (I8+F16 indexer, BF16 LongKv/SWA) + PagedPinnedBridge
        let origin_io = Arc::new(HostAscendPagedHbmIo::new(32));
        let origin_backend = Arc::new(AscendHbmPagedBackend::new(
            model_id,
            0,
            Arc::clone(&origin_io),
        ));
        origin_backend.set_include_swa(false); // AsymmetricWan elides SWA
        let origin_bridge = PagedPinnedBridge::new(
            "ascend-910b-origin",
            16,
            Arc::clone(&origin_backend),
        )
        .unwrap();

        let mut ground_truth = Vec::new();
        for (idx, &cid) in cids.iter().enumerate() {
            let blocks = AscendChunkBlocks {
                c1_b0: (idx * 2 + 1) as i32,
                c1_b1: (idx * 2 + 2) as i32,
                c2_b: (idx + 1) as i32,
                swa_b1: if idx == 2 { (idx * 2 + 2) as i32 } else { 0 },
            };
            let chunk = make_synthetic_dsv41_chunk(
                cid,
                model_id,
                idx * DSV41_DEFAULT_BLOCK_TOKENS,
                DSV41_DEFAULT_BLOCK_TOKENS,
                &query,
                needle_row,
                idx == 2,
            )
            .unwrap();
            origin_io.write_host_chunk(blocks, &chunk).unwrap();
            let slot = origin_bridge
                .register_prefilled_chunk(
                    cid,
                    idx * DSV41_DEFAULT_BLOCK_TOKENS,
                    DSV41_DEFAULT_BLOCK_TOKENS,
                )
                .unwrap();
            origin_backend.bind_slot(slot, blocks);
            ground_truth.push(chunk);
        }

        // 2) Edge Decode PoP: Apple Silicon MLX UnifiedSliceBridge (TP=4) behind live TcpKvServer
        let mlx_backend = Arc::new(SimulatedUnifiedArenaBackend::new(
            model_id,
            DSV41_DEFAULT_BLOCK_TOKENS,
            0,
            4,
        ));
        let mlx_bridge = Arc::new(
            UnifiedSliceBridge::new("mlx-ms003-tp4", 16, Arc::clone(&mlx_backend)).unwrap(),
        );
        let edge_store = Arc::new(MemoryKvStore::new(64 * 1024 * 1024));
        let bind: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let server = TcpKvServer::bind_with_bridge(
            bind,
            "mlx-ms003-tp4",
            edge_store,
            Some(Arc::clone(&mlx_bridge) as Arc<dyn KvDeviceBridge>),
            TcpTransportConfig::default(),
        )
        .unwrap();

        let xport = TcpKvTransport::with_defaults();
        xport.register_peer("mlx-ms003-tp4", server.local_addr());

        // 3) Stream AsymmetricWan (NVFP4_GS16 + Bitplane Stage-2 + Int2 Indexer + SWA Elision)
        let swa_hint = SwaRecomputeHint::for_prefix(prompt.len(), DSV41_SWA_WINDOW_TOKENS);
        assert_eq!(swa_hint.tail_start_offset, 640);
        assert_eq!(
            extract_swa_recompute_tokens(&prompt, &swa_hint).unwrap(),
            &prompt[640..768]
        );

        let report = xport
            .push_chunked_prefill(
                "mlx-ms003-tp4",
                &cids,
                true,
                Some(swa_hint.clone()),
                |_idx, cid| origin_bridge.export_chunk(cid, TransferPolicy::AsymmetricWan),
            )
            .unwrap();
        assert_eq!(report.transferred_chunks, 3);
        assert_eq!(report.deduplicated_chunks, 0);
        assert!(report.total_wire_bytes > 0);

        // 4) Second push deduplicates 100% -> 0 bytes transferred!
        let report2 = xport
            .push_chunked_prefill(
                "mlx-ms003-tp4",
                &cids,
                true,
                Some(swa_hint.clone()),
                |_idx, cid| origin_bridge.export_chunk(cid, TransferPolicy::AsymmetricWan),
            )
            .unwrap();
        assert_eq!(report2.transferred_chunks, 0);
        assert_eq!(report2.deduplicated_chunks, 3);
        assert_eq!(report2.total_wire_bytes, 0);

        // 5) Verify 0-bit exact LongKv reconstruction AND Top-1 Indexer needle on MLX Unified Edge!
        for (idx, &cid) in cids.iter().enumerate() {
            let slot = mlx_bridge.slot_of(&cid).expect("MLX slot hydrated");
            let mlx_chunk = mlx_backend
                .get_slot_chunk(slot)
                .expect("MLX slot chunk present");
            for &layer in &DSV41_LONG_SOURCE_LAYERS {
                assert_eq!(
                    mlx_chunk.long_kv_layer(layer).unwrap().bf16_data,
                    ground_truth[idx].long_kv_layer(layer).unwrap().bf16_data,
                    "LongKv mismatch at chunk {idx} layer {layer}"
                );
                let idx_t = mlx_chunk.indexer_layer(layer).unwrap();
                let best_r = (0..idx_t.rows)
                    .max_by(|&r1, &r2| {
                        let score = |r: usize| -> f32 {
                            (0..DSV41_INDEXER_DIM)
                                .map(|d| bf16_to_f32(idx_t.bf16_data[r * DSV41_INDEXER_DIM + d]) * query[d])
                                .sum()
                        };
                        score(r1).partial_cmp(&score(r2)).unwrap()
                    })
                    .unwrap();
                assert_eq!(
                    best_r,
                    needle_row.min(idx_t.rows - 1),
                    "Indexer Top-1 needle mismatch at chunk {idx} layer {layer}"
                );
            }
        }

        // 6) Verify Ascend HBM import path (pull from TcpKvServer -> Ascend H2D scatter -> re-read exact LongKv)
        let dest_io = Arc::new(HostAscendPagedHbmIo::new(32));
        let dest_backend = Arc::new(AscendHbmPagedBackend::new(
            model_id,
            0,
            Arc::clone(&dest_io),
        ));
        let dest_bridge =
            PagedPinnedBridge::new("ascend-910b-import", 16, Arc::clone(&dest_backend)).unwrap();
        let pulled = xport.pull_chunk("mlx-ms003-tp4", &cids[0]).unwrap().unwrap();
        let import_blocks = AscendChunkBlocks {
            c1_b0: 7,
            c1_b1: 8,
            c2_b: 4,
            swa_b1: 0,
        };
        let slot = dest_bridge
            .register_prefilled_chunk(cids[0], 0, DSV41_DEFAULT_BLOCK_TOKENS)
            .unwrap();
        dest_backend.bind_slot(slot, import_blocks);
        dest_bridge.import_chunk(&pulled, Some(&swa_hint)).unwrap();
        let hydrated = dest_io
            .read_host_chunk(import_blocks, cids[0], model_id, 0, false)
            .unwrap();
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            assert_eq!(
                hydrated.long_kv_layer(layer).unwrap().bf16_data,
                ground_truth[0].long_kv_layer(layer).unwrap().bf16_data,
                "Ascend H2D import LongKv mismatch at layer {layer}"
            );
        }
        assert_eq!(dest_backend.received_swa_hints().len(), 1);
        server.shutdown();
    }

    #[test]
    fn kdn_frames_stream_and_base64_roundtrip() {
        let model_id = "dsv41";
        let hasher = PrefixChainHasher::new(model_id, DSV41_PROFILE_ID, 256).unwrap();
        let toks: Vec<i32> = (0..512).collect();
        let cids = hasher.hash_all_full_blocks(&toks);
        let query = vec![0.5f32; DSV41_INDEXER_DIM];
        let mut frames = Vec::new();
        for (i, &cid) in cids.iter().enumerate() {
            let chunk = make_synthetic_dsv41_chunk(cid, model_id, i * 256, 256, &query, 5, false).unwrap();
            let opts = codec_options_for(TransferPolicy::ElideSwaTailLossless, Some(true));
            frames.push(lmkdn::encode_dsv41_chunk(&chunk, opts).unwrap());
        }

        let mut stream = Vec::new();
        for f in &frames {
            let b = f.to_bytes().unwrap();
            let enc = base64_encode(&b);
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(dec, b);
            stream.extend_from_slice(&b);
        }
        let parsed = parse_kdn_frame_stream(&stream).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].chunk_id, cids[0]);
        assert_eq!(parsed[1].chunk_id, cids[1]);
    }

    #[test]
    fn staging_slab_binary_roundtrip() {
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, 256).unwrap();
        let cid = hasher.hash_all_full_blocks(&vec![42i32; 256])[0];
        let query = vec![0.25f32; DSV41_INDEXER_DIM];
        let chunk = make_synthetic_dsv41_chunk(cid, "dsv41", 0, 256, &query, 7, true).unwrap();
        let mut slab = PinnedStagingSlab::default();
        slab.load_from_host_chunk(&chunk);

        let bytes = encode_staging_slab_bin(&slab);
        let dec = decode_staging_slab_bin(&bytes).unwrap();
        assert_eq!(dec.long_kv, slab.long_kv);
        assert_eq!(dec.indexer_keys, slab.indexer_keys);
        assert_eq!(dec.swa_window, slab.swa_window);
        assert_eq!(dec.carry_states, slab.carry_states);
    }
}
