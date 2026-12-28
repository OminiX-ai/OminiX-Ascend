//! Ultra-fast 192-core parallel weight loader for GLM-5.3 (`skyai/GLM-5.3-W4A8` / `gpustack/GLM-5.3-W4A8`).
//!
//! Zero Python, zero `llama.cpp`:
//! - Direct mmap reading of all 141 safetensors shards.
//! - Non-expert FP8 E4M3FN block-128 linears -> 256-entry LUT dequant + per-channel INT8 W8A8 `FRACTAL_NZ`
//!   (and exact BF16 absorption split `w_uk [H_local, 192, 512]` / `w_uv [H_local, 512, 256]` for `kv_b_proj`).
//! - Routed MoE group-128 INT4 experts with BF16 or FP16 input scales. Transpose
//!   and convert to CANN INT4Pack on AIV with FP16 output scales for W4A16.
//!   Layouts outside the native tile sizes use the checked host path.
//! - Vocab-sharded `embed_tokens` + `lm_head` AND TP-sharded `shared_experts` (saves ~4.0 GiB/card HBM!).

use crate::cann::ffi::{
    aclCreateTensor, aclDestroyTensor, aclnnNpuFormatCast,
    aclnnNpuFormatCastCalculateSizeAndFormat, aclnnNpuFormatCastGetWorkspaceSize,
    aclrtCreateEvent, aclrtDestroyEvent, aclrtRecordEvent, aclrtSetDevice, aclrtSynchronizeEvent,
    AclrtEvent, ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND,
};
use crate::cann::{
    check_acl, check_aclnn, contiguous_strides, last_acl_err, DType, DeviceBuf, DeviceCtx,
    PinnedBuf, Tensor,
};
use crate::config::{Glm53Config, LayerMeta, ParallelMode};
use crate::safetensors::{SafeTensorsStore, TensorMeta};
use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::time::Instant;

/// Exact OCP FP8 E4M3FN (`sign:1, exp:4 bias=7, mant:3`) 256-entry lookup table.
fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for b in 0..256usize {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0xF;
            let mant = b & 0x7;
            let mag = if exp == 15 && mant == 7 {
                0.0f32 // NaN -> 0 defensively
            } else if exp == 0 {
                (mant as f32 / 8.0) * 2.0f32.powi(-6)
            } else {
                (1.0 + mant as f32 / 8.0) * 2.0f32.powi((exp as i32) - 7)
            };
            t[b] = sign * mag;
        }
        t
    })
}

pub struct W8A8Linear {
    /// `[K, N]` INT8 in `FRACTAL_NZ` format
    pub weight_nz: Tensor,
    /// `[N]` F32 per-channel weight scale
    pub weight_scale: Tensor,
}

/// Lossless Group-128 W4A16 routed experts for `aclnnGroupedMatmulV5` (32 local experts per EP8 card).
/// Shapes below describe the ACLNN layout. The 910B2 mixed layout uses
/// [E, N/128, K, 16] packed I32 and [E, N/128, K/group, 128] scales.
pub struct W4A16GroupedExperts {
    /// `[32, 6144, 512]` INT32 (8×INT4 LSB-first two's complement, bit-exact with `aclnnConvertWeightToINT4Pack`)
    pub w13_packed: Tensor,
    /// `[32, 48, 4096]` FP16 group-128 scales (`gate` in `0..2048`, `up` in `2048..4096`)
    pub w13_scale: Tensor,
    /// `[32, 2048, 768]` INT32
    pub w2_packed: Tensor,
    /// `[32, 16, 6144]` FP16 group-128 scales
    pub w2_scale: Tensor,
}

/// IndexShare full-indexer weights (present ONLY on the 21 full layers + Layer 78 MTP).
pub struct IndexerWeights {
    /// `[2048, 4096]` W8A8 NZ (replicated across TP, shares `(q_a_i8, q_a_sc)` with `q_b_proj`!)
    pub wq_b: W8A8Linear,
    /// `[6144, 128]` W8A8 NZ (replicated across TP, shares `(x_i8, x_sc)` with `q_a_proj`!)
    pub wk: W8A8Linear,
    /// `[128]` F32 LayerNorm weight
    pub k_norm_w: Tensor,
    /// `[128]` F32 LayerNorm bias
    pub k_norm_b: Tensor,
    /// `[6144, 32]` BF16 NZ (replicated across TP)
    pub weights_proj_nz: Tensor,
}

pub struct DenseMlpWeights {
    /// `[6144, 2 * inter_local]` W8A8 NZ (TP-sharded fused `[gate | up]`)
    pub w13: W8A8Linear,
    /// `[inter_local, 6144]` W8A8 NZ (TP-sharded row-parallel `down_proj`)
    pub w2: W8A8Linear,
}

pub struct MoeMlpWeights {
    /// `[6144, 256]` FP16 `FRACTAL_NZ` (2-3.7x faster Cube GEMM vs F32 ND & saves 236 MiB HBM/card, cos=1.0000000!)
    pub gate_w_f16_nz: Tensor,
    /// `[256]` F32 `e_score_correction_bias`
    pub gate_bias_f32: Tensor,
    /// TP-sharded shared expert (`inter_local = 2048 / TP`: 256 TP8, 512 TP4)
    pub shared_w13: W8A8Linear,
    pub shared_w2: W8A8Linear,
    /// EP8-sharded lossless group-128 routed experts (`32` experts per card)
    pub routed: W4A16GroupedExperts,
}

pub enum LayerFfnWeights {
    Dense(DenseMlpWeights),
    Moe(MoeMlpWeights),
}

pub struct LayerWeights {
    pub meta: LayerMeta,
    pub input_layernorm: Tensor,          // [6144] BF16
    pub post_attention_layernorm: Tensor, // [6144] BF16
    pub q_a_proj: W8A8Linear,             // [6144, 2048] W8A8 NZ
    pub q_a_layernorm: Tensor,            // [2048] BF16
    pub q_b_proj: W8A8Linear,             // [2048, H_local * 256] W8A8 NZ
    pub kv_a_proj: W8A8Linear,            // [6144, 576] W8A8 NZ
    pub kv_a_layernorm: Tensor,           // [512] BF16
    /// MLA absorbed K projection: `[H_local, 192, 512]` BF16 ND (used directly in `BatchMatMul`)
    pub w_uk: Tensor,
    /// MLA absorbed V projection: `[H_local, 512, 256]` BF16 ND (`W_V^T`, used directly in `BatchMatMul`)
    pub w_uv: Tensor,
    pub o_proj: W8A8Linear,               // [H_local * 256, 6144] W8A8 NZ
    pub indexer: Option<IndexerWeights>,
    pub ffn: LayerFfnWeights,
}

/// Layer 78 recursive MTP weights (shares `embed` and `lm_head` with `RankWeights`).
pub struct MtpWeights {
    pub enorm: Tensor,           // [6144] BF16
    pub hnorm: Tensor,           // [6144] BF16
    pub eh_proj_nz: Tensor,      // [12288, 6144] BF16 NZ (or W8A8; BF16 NZ is 144 MiB & bit-exact!)
    pub shared_head_norm: Tensor, // [6144] BF16
    pub layer: LayerWeights,     // Complete Layer 78 full-indexer MoE block
}

pub struct RankWeights {
    pub global_rank: usize,
    pub dp_rank: usize,
    pub tp_rank: usize,
    pub mode: ParallelMode,
    /// Vocab-sharded embedding `[V_local + 1, 6144]` BF16 (row `V_local` is permanent zero row for OOB tokens)
    pub embed_shard: Tensor,
    pub norm: Tensor,     // [6144] BF16
    pub head_nz: Tensor,  // [6144, V_local] BF16 FRACTAL_NZ
    pub vocab_shard_start: usize,
    pub vocab_shard_len: usize,
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpWeights>,
}

// =============================================================================
// Staging Uploader (Double-Buffered Page-Locked PinnedBuf + Async H2D + FormatCast)
// =============================================================================

struct StagingSlot {
    pin_buf: PinnedBuf<u8>,
    dev_buf: DeviceBuf,
    ev: AclrtEvent,
    in_flight: bool,
}

impl StagingSlot {
    fn new(device_id: i32, dev_bytes: usize, pin_bytes: usize) -> Result<Self> {
        let pin_buf = PinnedBuf::alloc_uninit(pin_bytes.max(64))?;
        let dev_buf = DeviceBuf::alloc(device_id, dev_bytes.max(64))?;
        let mut ev: AclrtEvent = ptr::null_mut();
        check_acl(unsafe { aclrtCreateEvent(&mut ev) }, "aclrtCreateEvent(staging)")?;
        Ok(Self {
            pin_buf,
            dev_buf,
            ev,
            in_flight: false,
        })
    }

    fn sync_if_needed(&mut self) -> Result<()> {
        if self.in_flight {
            check_acl(unsafe { aclrtSynchronizeEvent(self.ev) }, "aclrtSynchronizeEvent(staging)")?;
            self.in_flight = false;
        }
        Ok(())
    }

    fn mark_in_flight(&mut self, ctx: &DeviceCtx) -> Result<()> {
        check_acl(unsafe { aclrtRecordEvent(self.ev, ctx.stream) }, "aclrtRecordEvent(staging)")?;
        self.in_flight = true;
        Ok(())
    }

    fn ensure_pin(&mut self, needed: usize) -> Result<()> {
        if needed > self.pin_buf.len() {
            self.sync_if_needed()?;
            self.pin_buf = PinnedBuf::alloc_uninit(needed.next_power_of_two())?;
        }
        Ok(())
    }

    fn ensure_dev(&mut self, needed: usize) -> Result<()> {
        if needed > self.dev_buf.bytes {
            self.sync_if_needed()?;
            let dev_id = self.dev_buf.device_id;
            self.dev_buf = DeviceBuf::alloc(dev_id, needed.next_power_of_two())?;
        }
        Ok(())
    }
}

impl Drop for StagingSlot {
    fn drop(&mut self) {
        let _ = unsafe { aclrtSetDevice(self.dev_buf.device_id) };
        let _ = self.sync_if_needed();
        if !self.ev.is_null() {
            let _ = unsafe { aclrtDestroyEvent(self.ev) };
        }
    }
}

fn format_cast_dev_ptr_to_nz(
    ctx: &mut DeviceCtx,
    src_ptr: *mut c_void,
    shape: &[i64],
    dtype: DType,
    additional_dtype: DType,
) -> Result<Tensor> {
    let strides = contiguous_strides(shape);
    let src_acl = unsafe {
        aclCreateTensor(
            shape.as_ptr(),
            shape.len() as u64,
            dtype.to_acl(),
            strides.as_ptr(),
            0,
            ACL_FORMAT_ND,
            shape.as_ptr(),
            shape.len() as u64,
            src_ptr,
        )
    };
    if src_acl.is_null() {
        bail!("aclCreateTensor(staging) failed: {}", last_acl_err());
    }
    let mut dst_shape_ptr: *mut i64 = ptr::null_mut();
    let mut dst_shape_len: u64 = 0;
    let mut actual_format: i32 = ACL_FORMAT_FRACTAL_NZ;
    let rc = unsafe {
        aclnnNpuFormatCastCalculateSizeAndFormat(
            src_acl,
            ACL_FORMAT_FRACTAL_NZ,
            additional_dtype.to_acl(),
            &mut dst_shape_ptr,
            &mut dst_shape_len,
            &mut actual_format,
        )
    };
    if let Err(e) = check_aclnn(rc, "aclnnNpuFormatCastCalculateSizeAndFormat") {
        unsafe { aclDestroyTensor(src_acl) };
        return Err(e);
    }
    let storage_shape = unsafe {
        let v = std::slice::from_raw_parts(dst_shape_ptr, dst_shape_len as usize).to_vec();
        libc::free(dst_shape_ptr as *mut c_void);
        v
    };
    let storage_numel: i64 = storage_shape.iter().product::<i64>().max(1);
    let dst_bytes = (storage_numel as usize) * dtype.elem_bytes();
    let dst_buf = DeviceBuf::alloc(ctx.device_id, dst_bytes)?;
    let dst = Tensor {
        buf: dst_buf,
        shape: shape.to_vec(),
        strides,
        storage_shape,
        dtype,
        format: actual_format,
    };
    let dst_acl = match dst.to_acl() {
        Ok(g) => g,
        Err(e) => {
            unsafe { aclDestroyTensor(src_acl) };
            return Err(e);
        }
    };
    let mut ws_size = 0u64;
    let mut exec = ptr::null_mut();
    let ws_rc = unsafe { aclnnNpuFormatCastGetWorkspaceSize(src_acl, dst_acl.0, &mut ws_size, &mut exec) };
    if let Err(e) = check_aclnn(ws_rc, "aclnnNpuFormatCastGetWorkspaceSize") {
        unsafe { aclDestroyTensor(src_acl) };
        return Err(e);
    }
    let (ws_ptr, ws_len) = ctx.ensure_workspace(ws_size)?;
    let run_rc = unsafe { aclnnNpuFormatCast(ws_ptr, ws_len, exec, ctx.stream) };
    unsafe { aclDestroyTensor(src_acl) };
    check_aclnn(run_rc, "aclnnNpuFormatCast")?;
    Ok(dst)
}

struct StagingUploader {
    slots: [StagingSlot; 2],
    pack_table: Option<DeviceBuf>,
    fp8_table: Option<DeviceBuf>,
    cur: usize,
}

impl StagingUploader {
    fn new(device_id: i32, dev_bytes: usize, pin_bytes: usize) -> Result<Self> {
        Ok(Self {
            pack_table: None,
            fp8_table: None,
            slots: [
                StagingSlot::new(device_id, dev_bytes, pin_bytes)?,
                StagingSlot::new(device_id, dev_bytes, pin_bytes)?,
            ],
            cur: 0,
        })
    }

    fn sync_all(&mut self) -> Result<()> {
        self.slots[0].sync_if_needed()?;
        self.slots[1].sync_if_needed()?;
        Ok(())
    }

    fn upload_nd_via_pinned<T: Copy, F>(
        &mut self,
        ctx: &DeviceCtx,
        shape: &[i64],
        dtype: DType,
        n_elems: usize,
        fill_fn: F,
    ) -> Result<Tensor>
    where
        F: FnOnce(&mut [T]) -> Result<()>,
    {
        let nbytes = n_elems * std::mem::size_of::<T>();
        let idx = self.cur;
        self.cur ^= 1;
        let slot = &mut self.slots[idx];
        slot.sync_if_needed()?;
        slot.ensure_pin(nbytes)?;
        let dst_typed = unsafe {
            std::slice::from_raw_parts_mut(slot.pin_buf.as_mut_slice().as_mut_ptr() as *mut T, n_elems)
        };
        fill_fn(dst_typed)?;
        let dst = Tensor::empty(ctx.device_id, shape, dtype)?;
        dst.buf.copy_from_host_async(&slot.pin_buf.as_slice()[..nbytes], ctx.stream)?;
        slot.mark_in_flight(ctx)?;
        Ok(dst)
    }

    fn upload_to_nz_via_pinned<T: Copy, F>(
        &mut self,
        ctx: &mut DeviceCtx,
        shape: &[i64],
        dtype: DType,
        additional_dtype: DType,
        n_elems: usize,
        fill_fn: F,
    ) -> Result<Tensor>
    where
        F: FnOnce(&mut [T]) -> Result<()>,
    {
        let nbytes = n_elems * std::mem::size_of::<T>();
        let idx = self.cur;
        self.cur ^= 1;
        let slot = &mut self.slots[idx];
        slot.sync_if_needed()?;
        slot.ensure_pin(nbytes)?;
        slot.ensure_dev(nbytes)?;
        let dst_typed = unsafe {
            std::slice::from_raw_parts_mut(slot.pin_buf.as_mut_slice().as_mut_ptr() as *mut T, n_elems)
        };
        fill_fn(dst_typed)?;
        slot.dev_buf.copy_from_host_async(&slot.pin_buf.as_slice()[..nbytes], ctx.stream)?;
        let dst = format_cast_dev_ptr_to_nz(ctx, slot.dev_buf.ptr, shape, dtype, additional_dtype)?;
        slot.mark_in_flight(ctx)?;
        Ok(dst)
    }
}

// =============================================================================
// Fast Cache-Tiled CPU Helpers
// =============================================================================

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

fn transpose_2d_par<T: Copy + Default + Send + Sync>(
    src: &[T],
    rows: usize,
    cols: usize,
    dst: &mut [T],
    dst_stride: usize,
    dst_col_off: usize,
) {
    const TILE: usize = 32;
    const R_BLK: usize = 128;
    let d_ptr = SendMutPtr(dst.as_mut_ptr());
    let n_blks = rows.div_ceil(R_BLK);
    (0..n_blks).into_par_iter().for_each(|bi| {
        let r_start = bi * R_BLK;
        let r_end = (r_start + R_BLK).min(rows);
        let mut tile = [[T::default(); TILE]; TILE];
        let mut r0 = r_start;
        while r0 < r_end {
            let rl = (r_end - r0).min(TILE);
            let mut c0 = 0;
            while c0 < cols {
                let cl = (cols - c0).min(TILE);
                for r in 0..rl {
                    let srow = (r0 + r) * cols + c0;
                    for c in 0..cl {
                        tile[c][r] = src[srow + c];
                    }
                }
                let d_col = dst_col_off + r0;
                for c in 0..cl {
                    let doff = (c0 + c) * dst_stride + d_col;
                    unsafe {
                        ptr::copy_nonoverlapping(tile[c].as_ptr(), d_ptr.as_ptr().add(doff), rl);
                    }
                }
                c0 += TILE;
            }
            r0 += TILE;
        }
    });
}

fn decode_bf16_1d(meta: &TensorMeta, bytes: &[u8]) -> Result<Vec<u16>> {
    match meta.dtype.as_str() {
        "BF16" => {
            let n = bytes.len() / 2;
            let mut out = vec![0u16; n];
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len()) };
            Ok(out)
        }
        "F32" => {
            let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) };
            Ok(src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect())
        }
        other => bail!("Expected BF16/F32, got {other}"),
    }
}

fn decode_f32_1d(meta: &TensorMeta, bytes: &[u8]) -> Result<Vec<f32>> {
    match meta.dtype.as_str() {
        "F32" => {
            let n = bytes.len() / 4;
            let mut out = vec![0.0f32; n];
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len()) };
            Ok(out)
        }
        "BF16" => {
            let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) };
            Ok(src.iter().map(|&b| bf16::from_bits(b).to_f32()).collect())
        }
        other => bail!("Expected F32/BF16, got {other}"),
    }
}

fn load_bf16_1d(store: &SafeTensorsStore, name: &str, ctx: &DeviceCtx, st: &mut StagingUploader) -> Result<Tensor> {
    let data = store.with_tensor(name, decode_bf16_1d).with_context(|| format!("load {name}"))?;
    let n = data.len();
    st.upload_nd_via_pinned::<u16, _>(ctx, &[n as i64], DType::BF16, n, |dst| {
        dst.copy_from_slice(&data);
        Ok(())
    })
}

fn load_f32_1d(store: &SafeTensorsStore, name: &str, ctx: &DeviceCtx, st: &mut StagingUploader) -> Result<Tensor> {
    let data = store.with_tensor(name, decode_f32_1d).with_context(|| format!("load {name}"))?;
    let n = data.len();
    st.upload_nd_via_pinned::<f32, _>(ctx, &[n as i64], DType::F32, n, |dst| {
        dst.copy_from_slice(&data);
        Ok(())
    })
}

/// Load a BF16/F32 2D weight `[N, K]` -> transposed `[K, N]` BF16 `FRACTAL_NZ` (with optional row slice `[n_start..n_end]`).
fn load_bf16_2d_nz(
    store: &SafeTensorsStore,
    name: &str,
    n_start: usize,
    n_len: usize,
    ctx: &mut DeviceCtx,
    st: &mut StagingUploader,
) -> Result<Tensor> {
    store
        .with_tensor(name, |meta, bytes| {
            let k = meta.shape[1];
            let src_u16: Vec<u16>;
            let slice_u16: &[u16] = match meta.dtype.as_str() {
                "BF16" => {
                    let n = meta.shape[0];
                    anyhow::ensure!(n_start <= n && n_len <= n - n_start
                        && n.checked_mul(k).and_then(|v| v.checked_mul(2)) == Some(bytes.len()),
                        "invalid BF16 slice {name}");
                    let src = &bytes[n_start * k * 2..(n_start + n_len) * k * 2];
                    if let Some(w) = fp8_loader::transpose_bf16(ctx, st, src, n_len, k)? {
                        return Ok(w);
                    }
                    let all = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) };
                    &all[n_start * k..(n_start + n_len) * k]
                }
                "F32" => {
                    let all = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) };
                    src_u16 = all[n_start * k..(n_start + n_len) * k]
                        .par_iter()
                        .map(|&v| bf16::from_f32(v).to_bits())
                        .collect();
                    &src_u16
                }
                other => bail!("load_bf16_2d_nz({name}): unsupported dtype {other}"),
            };
            st.upload_to_nz_via_pinned::<u16, _>(
                ctx,
                &[k as i64, n_len as i64],
                DType::BF16,
                DType::BF16,
                k * n_len,
                |dst| {
                    transpose_2d_par(slice_u16, n_len, k, dst, n_len, 0);
                    Ok(())
                },
            )
        })
        .with_context(|| format!("load_bf16_2d_nz({name})"))
}

/// Load a `[N, K]` BF16/F32 weight (e.g. MoE router `mlp.gate.weight`) -> transposed `[K, N]` FP16 `FRACTAL_NZ`.
fn load_f16_2d_nz(
    store: &SafeTensorsStore,
    name: &str,
    ctx: &mut DeviceCtx,
    st: &mut StagingUploader,
) -> Result<Tensor> {
    store
        .with_tensor(name, |meta, bytes| {
            let n = meta.shape[0];
            let k = meta.shape[1];
            let vals = decode_f32_1d(meta, bytes)?;
            let f16_bits: Vec<u16> = vals.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            st.upload_to_nz_via_pinned::<u16, _>(
                ctx,
                &[k as i64, n as i64],
                DType::F16,
                DType::F16,
                k * n,
                |dst| {
                    transpose_2d_par(&f16_bits, n, k, dst, n, 0);
                    Ok(())
                },
            )
        })
        .with_context(|| format!("load_f16_2d_nz({name})"))
}

/// Dequantize an FP8 E4M3FN block-128 slice `[n_start..n_start+n_len, k_start..k_start+k_len]`
/// into per-channel INT8 (`[n_len, k_len]`) + F32 scales (`[n_len]`).
fn dequant_fp8_slice_to_i8_per_channel(
    store: &SafeTensorsStore,
    prefix: &str,
    n_start: usize,
    n_len: usize,
    k_start: usize,
    k_len: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.weight_scale");
    let lut = fp8_e4m3_lut();

    if store.contains(&s_name) {
        let (k_full, n_blocks_k, scales) = store.with_tensor(&s_name, |meta, bytes| {
            let sc = decode_f32_1d(meta, bytes)?;
            Ok((meta.shape[0], meta.shape[1], sc))
        })?;
        let _ = k_full;
        store.with_tensor(&w_name, |meta, bytes| {
            if meta.dtype != "F8_E4M3" {
                bail!("Expected F8_E4M3 for {w_name}, got {}", meta.dtype);
            }
            let k_stride = meta.shape[1];
            let mut q_out = vec![0i8; n_len * k_len];
            let mut sc_out = vec![0.0f32; n_len];
            q_out
                .par_chunks_mut(k_len)
                .zip(sc_out.par_iter_mut())
                .enumerate()
                .for_each(|(ri, (q_row, sc_slot))| {
                    let r_glob = n_start + ri;
                    let sb_r = r_glob / 128;
                    let w_row = &bytes[r_glob * k_stride + k_start..r_glob * k_stride + k_start + k_len];
                    let mut tmp = vec![0.0f32; k_len];
                    let mut amax = 0.0f32;
                    for ci in 0..k_len {
                        let c_glob = k_start + ci;
                        let s = scales[sb_r * n_blocks_k + (c_glob / 128)];
                        let v = lut[w_row[ci] as usize] * s;
                        tmp[ci] = v;
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let sc = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    *sc_slot = sc;
                    for ci in 0..k_len {
                        q_row[ci] = (tmp[ci] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                });
            Ok((q_out, sc_out))
        })
    } else {
        // Fallback if checkpoint stores BF16 directly
        store.with_tensor(&w_name, |meta, bytes| {
            let k_stride = meta.shape[1];
            let all = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) };
            let mut q_out = vec![0i8; n_len * k_len];
            let mut sc_out = vec![0.0f32; n_len];
            q_out
                .par_chunks_mut(k_len)
                .zip(sc_out.par_iter_mut())
                .enumerate()
                .for_each(|(ri, (q_row, sc_slot))| {
                    let r_glob = n_start + ri;
                    let row = &all[r_glob * k_stride + k_start..r_glob * k_stride + k_start + k_len];
                    let mut amax = 0.0f32;
                    for &b in row {
                        let av = bf16::from_bits(b).to_f32().abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let sc = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    *sc_slot = sc;
                    for ci in 0..k_len {
                        q_row[ci] = (bf16::from_bits(row[ci]).to_f32() * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                });
            Ok((q_out, sc_out))
        })
    }
}

/// Load FP8 linear `[N, K]` slice `[n_start..n_start+n_len, k_start..k_start+k_len]` as W8A8 `FRACTAL_NZ` `[k_len, n_len]`.
fn load_w8a8_linear_slice(
    store: &SafeTensorsStore,
    prefix: &str,
    n_start: usize,
    n_len: usize,
    k_start: usize,
    k_len: usize,
    ctx: &mut DeviceCtx,
    st: &mut StagingUploader,
) -> Result<W8A8Linear> {
    let slice = fp8_loader::Slice {
        prefixes: &[prefix],
        n_start, n: n_len, k_start, k: k_len,
    };
    if let Some(linear) = slice.try_load(store, ctx, st, None)? {
        return Ok(linear);
    }
    let (q_nk, sc_n) = dequant_fp8_slice_to_i8_per_channel(store, prefix, n_start, n_len, k_start, k_len)
        .with_context(|| format!("dequant_fp8({prefix})"))?;
    let weight_nz = st.upload_to_nz_via_pinned::<i8, _>(
        ctx,
        &[k_len as i64, n_len as i64],
        DType::I8,
        DType::I8,
        k_len * n_len,
        |dst| {
            transpose_2d_par(&q_nk, n_len, k_len, dst, n_len, 0);
            Ok(())
        },
    )?;
    let weight_scale = st.upload_nd_via_pinned::<f32, _>(ctx, &[n_len as i64], DType::F32, n_len, |dst| {
        dst.copy_from_slice(&sc_n);
        Ok(())
    })?;
    Ok(W8A8Linear { weight_nz, weight_scale })
}

/// Load fused `[gate_proj | up_proj]` slice `[n_start..n_start+n_len, 0..K]` into ONE W8A8 `FRACTAL_NZ` `[K, 2*n_len]`.
fn load_w8a8_fused_gu(
    store: &SafeTensorsStore,
    gate_prefix: &str,
    up_prefix: &str,
    n_start: usize,
    n_len: usize,
    k_len: usize,
    ctx: &mut DeviceCtx,
    st: &mut StagingUploader,
) -> Result<W8A8Linear> {
    let slice = fp8_loader::Slice {
        prefixes: &[gate_prefix, up_prefix],
        n_start, n: n_len, k_start: 0, k: k_len,
    };
    if let Some(linear) = slice.try_load(store, ctx, st, None)? {
        return Ok(linear);
    }
    let (qg, scg) = dequant_fp8_slice_to_i8_per_channel(store, gate_prefix, n_start, n_len, 0, k_len)?;
    let (qu, scu) = dequant_fp8_slice_to_i8_per_channel(store, up_prefix, n_start, n_len, 0, k_len)?;
    let n2 = 2 * n_len;
    let weight_nz = st.upload_to_nz_via_pinned::<i8, _>(
        ctx,
        &[k_len as i64, n2 as i64],
        DType::I8,
        DType::I8,
        k_len * n2,
        |dst| {
            transpose_2d_par(&qg, n_len, k_len, dst, n2, 0);
            transpose_2d_par(&qu, n_len, k_len, dst, n2, n_len);
            Ok(())
        },
    )?;
    let weight_scale = st.upload_nd_via_pinned::<f32, _>(ctx, &[n2 as i64], DType::F32, n2, |dst| {
        dst[..n_len].copy_from_slice(&scg);
        dst[n_len..].copy_from_slice(&scu);
        Ok(())
    })?;
    Ok(W8A8Linear { weight_nz, weight_scale })
}

/// Load MLA `kv_b_proj` FP8 `[64 * 448, 512]` for local heads `[h_start..h_start+h_local]`
/// and split into exact BF16 absorbed projections:
/// - `w_uk`: `[h_local, 192, 512]` BF16
/// - `w_uv`: `[h_local, 512, 256]` BF16 (transposed `W_V^T`)
fn load_mla_kv_b_absorbed(
    store: &SafeTensorsStore,
    prefix: &str,
    h_start: usize,
    h_local: usize,
    qk_nope: usize,
    v_dim: usize,
    kv_lora: usize,
    ctx: &DeviceCtx,
    st: &mut StagingUploader,
) -> Result<(Tensor, Tensor)> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.weight_scale");
    let lut = fp8_e4m3_lut();
    let head_rows = qk_nope + v_dim; // 192 + 256 = 448

    let (uk_host, uv_host) = if store.contains(&s_name) {
        let (_, sb_cols, scales) = store.with_tensor(&s_name, |meta, bytes| {
            Ok((meta.shape[0], meta.shape[1], decode_f32_1d(meta, bytes)?))
        })?;
        store.with_tensor(&w_name, |_meta, bytes| {
            let mut uk = vec![0u16; h_local * qk_nope * kv_lora];
            let mut uv = vec![0u16; h_local * kv_lora * v_dim];
            let uk_p = SendMutPtr(uk.as_mut_ptr());
            let uv_p = SendMutPtr(uv.as_mut_ptr());
            (0..h_local).into_par_iter().for_each(|hl| {
                let h_glob = h_start + hl;
                let row_base = h_glob * head_rows;
                // W_K: [192, 512] direct copy
                for r in 0..qk_nope {
                    let rg = row_base + r;
                    let sbr = rg / 128;
                    let dst_off = (hl * qk_nope + r) * kv_lora;
                    let src_row = &bytes[rg * kv_lora..(rg + 1) * kv_lora];
                    for c in 0..kv_lora {
                        let v = lut[src_row[c] as usize] * scales[sbr * sb_cols + (c / 128)];
                        unsafe { *uk_p.as_ptr().add(dst_off + c) = bf16::from_f32(v).to_bits() };
                    }
                }
                // W_V^T: [512, 256] transposed from [256, 512]
                for v in 0..v_dim {
                    let rg = row_base + qk_nope + v;
                    let sbr = rg / 128;
                    let src_row = &bytes[rg * kv_lora..(rg + 1) * kv_lora];
                    for c in 0..kv_lora {
                        let val = lut[src_row[c] as usize] * scales[sbr * sb_cols + (c / 128)];
                        let dst_off = (hl * kv_lora + c) * v_dim + v;
                        unsafe { *uv_p.as_ptr().add(dst_off) = bf16::from_f32(val).to_bits() };
                    }
                }
            });
            Ok((uk, uv))
        })?
    } else {
        store.with_tensor(&w_name, |_, bytes| {
            let all = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) };
            let mut uk = vec![0u16; h_local * qk_nope * kv_lora];
            let mut uv = vec![0u16; h_local * kv_lora * v_dim];
            for hl in 0..h_local {
                let row_base = (h_start + hl) * head_rows;
                for r in 0..qk_nope {
                    let rg = row_base + r;
                    uk[(hl * qk_nope + r) * kv_lora..(hl * qk_nope + r + 1) * kv_lora]
                        .copy_from_slice(&all[rg * kv_lora..(rg + 1) * kv_lora]);
                }
                for v in 0..v_dim {
                    let rg = row_base + qk_nope + v;
                    for c in 0..kv_lora {
                        uv[(hl * kv_lora + c) * v_dim + v] = all[rg * kv_lora + c];
                    }
                }
            }
            Ok((uk, uv))
        })?
    };

    let w_uk = st.upload_nd_via_pinned::<u16, _>(
        ctx,
        &[h_local as i64, qk_nope as i64, kv_lora as i64],
        DType::BF16,
        uk_host.len(),
        |dst| {
            dst.copy_from_slice(&uk_host);
            Ok(())
        },
    )?;
    let w_uv = st.upload_nd_via_pinned::<u16, _>(
        ctx,
        &[h_local as i64, kv_lora as i64, v_dim as i64],
        DType::BF16,
        uv_host.len(),
        |dst| {
            dst.copy_from_slice(&uv_host);
            Ok(())
        },
    )?;
    Ok((w_uk, w_uv))
}

#[path = "../../ascend_kernels/fp8_loader.rs"]
mod fp8_loader;

#[path = "../../ascend_kernels/expert_loader.rs"]
mod expert_loader;

fn expert_table() -> Vec<u32> {
    let mut lut = expert_loader::order();
    expert_loader::push_pairs(
        &mut lut,
        (0u16..256).map(|b| {
            let pair = b ^ 0x88;
            (pair & 15) | ((pair >> 4) << 8)
        }),
    );
    lut.extend((0..1024).map(|i| (i / 64 + i % 64 * 16) * 2));
    // Signed int16 lookup after adding 32768. Keep half::f16 rounding
    // and NaN handling identical for every possible BF16 input pattern.
    expert_loader::push_pairs(
        &mut lut,
        (0..=u16::MAX).map(|i| f16::from_f32(bf16::from_bits(i ^ 0x8000).to_f32()).to_bits()),
    );
    assert_eq!(lut.len(), 1152 + 1024 + 32768);
    lut
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertScale {
    Bf16,
    F16,
}

impl ExpertScale {
    fn parse(dtype: &str) -> Result<Self> {
        match dtype {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            _ => bail!("unsupported group-128 expert scale type {dtype}"),
        }
    }

    fn to_fp16(self, bits: u16) -> u16 {
        match self {
            Self::Bf16 => f16::from_f32(bf16::from_bits(bits).to_f32()).to_bits(),
            Self::F16 => bits,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_int4_experts(
    store: &SafeTensorsStore,
    layer: usize,
    start: usize,
    count: usize,
    cfg: &Glm53Config,
    ctx: &DeviceCtx,
    staging: &mut StagingUploader,
    kind: ExpertScale,
) -> Result<W4A16GroupedExperts> {
    let mut load = |names: &[&str], rows: usize, k: usize| {
        let shape = expert_loader::Projection {
            count,
            n: names.len() * rows,
            k,
            scale_kernel: Some(match kind {
                ExpertScale::Bf16 => ctx.custom_aiv.fn_expert_scales,
                ExpertScale::F16 => ctx.custom_aiv.fn_expert_scales_f16,
            }),
        };
        let weights = rows * (k / 2);
        let scales = rows * (k / 128) * 2;
        shape.load(staging, ctx, |i, packed, group_scales| {
            for (j, &name) in names.iter().enumerate() {
                let key = format!("model.layers.{layer}.mlp.experts.{}.{name}", start + i);
                store.with_tensor(&format!("{key}.weight_packed"), |m, src| {
                    anyhow::ensure!(
                        m.dtype == "I32" && m.shape == [rows, k / 8] && src.len() == weights,
                        "invalid packed expert weight {key}"
                    );
                    packed[j * weights..(j + 1) * weights].copy_from_slice(src);
                    Ok(())
                })?;
                store.with_tensor(&format!("{key}.weight_scale"), |m, src| {
                    anyhow::ensure!(
                        ExpertScale::parse(&m.dtype)? == kind && m.shape == [rows, k / 128] && src.len() == scales,
                        "inconsistent group scale {key}, expected {kind:?} [{rows}, {}]", k / 128
                    );
                    group_scales[j * scales..(j + 1) * scales].copy_from_slice(src);
                    Ok(())
                })?;
            }
            Ok(())
        })
    };
    let h = cfg.hidden_size;
    let i = cfg.moe_intermediate_size;
    let (w13_packed, w13_scale) = load(&["gate_proj", "up_proj"], i, h)?;
    let (w2_packed, w2_scale) = load(&["down_proj"], h, i).inspect_err(|_| {
        // The first projection may still be queued on the same stream.
        let _ = ctx.sync();
    })?;
    Ok(W4A16GroupedExperts {
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
    })
}

/// Unpack one expert's `compressed-tensors` `weight_packed` (`I32 [N, K/8]`, unsigned 0..15 with -8 offset)
/// AND transpose `[N, K] -> [K, N]` AND repack 8×INT4 LSB-first two's-complement directly into
/// `dst_packed [K, dst_n_words]` at word column offset `dst_word_off` (`N/8` words wide)!
/// Also transposes `weight_scale` (`BF16` or `F16 [N, K/128]`) -> `dst_scale [K/128, dst_n_cols]` at col offset `dst_col_off`.
///
/// Zero heap allocations! Runs purely in L1 cache (8×8 nibble block transpose) across rayon threads!
#[inline]
fn unpack_transpose_repack_expert(
    wp_i32: &[i32],
    ws_u16: &[u16],
    n: usize,
    k: usize,
    dst_packed: &mut [i32],
    dst_n_words: usize,
    dst_word_off: usize,
    dst_scale: &mut [u16],
    dst_n_cols: usize,
    dst_col_off: usize,
) {
    let k_words = k / 8;
    let n_words = n / 8;
    let g_k = k / 128;

    // 1. 8x8 nibble block unpack -> subtract 8 -> transpose -> LSB-first INT4Pack!
    for nb in 0..n_words {
        let r_base = nb * 8;
        let out_col = dst_word_off + nb;
        for kb in 0..k_words {
            let mut rows_w = [0u32; 8];
            for ri in 0..8 {
                rows_w[ri] = wp_i32[(r_base + ri) * k_words + kb] as u32;
            }
            let k_base = kb * 8;
            for ki in 0..8 {
                let shift = 4 * ki;
                let mut packed_word = 0u32;
                for ri in 0..8 {
                    // Unsigned [0..15] -> signed [-8..+7] two's-complement low 4 bits = (raw ^ 8) & 0xF!!
                    // Wait: verify! raw=0 -> -8 -> 0x8 (0^8=8). raw=7 -> -1 -> 0xF (7^8=15). raw=8 -> 0 -> 0x0 (8^8=0). raw=15 -> +7 -> 0x7 (15^8=7).
                    // `(raw - 8) & 0xF == (raw ^ 8) & 0xF` ALWAYS! Branchless XOR!
                    let q4 = (((rows_w[ri] >> shift) & 0xF) ^ 0x8) & 0xF;
                    packed_word |= q4 << (4 * ri);
                }
                dst_packed[(k_base + ki) * dst_n_words + out_col] = packed_word as i32;
            }
        }
    }

    // 2. Transpose scales `[N, K/128]` -> `[K/128, dst_n_cols]` at `dst_col_off`
    for g in 0..g_k {
        let row_off = g * dst_n_cols + dst_col_off;
        for r in 0..n {
            dst_scale[row_off + r] = ws_u16[r * g_k + g];
        }
    }
}

// Validate the layout before viewing the mmap as typed words. A checkpoint
// with mixed scale types within a local expert bank cannot use a single cast.
fn with_host_expert(
    store: &SafeTensorsStore,
    key: &str,
    n: usize,
    k: usize,
    kind: ExpertScale,
    load: impl FnOnce(&[i32], &[u16]),
) -> Result<()> {
    store.with_tensor(&format!("{key}.weight_packed"), |m, raw| {
        anyhow::ensure!(
            m.dtype == "I32" && m.shape == [n, k / 8] && raw.len() == n * k / 2,
            "invalid packed weight {key}"
        );
        // Every bit pattern is valid for i32 and u16. Reject partial words.
        let (a, weights, b) = unsafe { raw.align_to::<i32>() };
        anyhow::ensure!(a.is_empty() && b.is_empty(), "misaligned weight {key}");
        store.with_tensor(&format!("{key}.weight_scale"), |m, raw| {
            anyhow::ensure!(
                ExpertScale::parse(&m.dtype)? == kind && m.shape == [n, k / 128] && raw.len() == n * k / 64,
                "invalid scale {key}, expected {kind:?} [{n}, {}]", k / 128
            );
            let (a, scales, b) = unsafe { raw.align_to::<u16>() };
            anyhow::ensure!(a.is_empty() && b.is_empty(), "misaligned scale {key}");
            load(weights, scales);
            Ok(())
        })
    })
}

/// Load a routed layer on this EP rank. Keep the host converter for other layouts.
fn load_routed_experts_w4a16(
    store: &SafeTensorsStore,
    layer_idx: usize,
    cfg: &Glm53Config,
    ep_rank: usize,
    ep_size: usize,
    ctx: &DeviceCtx,
    st: &mut StagingUploader,
) -> Result<W4A16GroupedExperts> {
    let e_local = cfg.n_routed_experts / ep_size; // 32
    let e_start = ep_rank * e_local;
    let h = cfg.hidden_size; // 6144
    let inter = cfg.moe_intermediate_size; // 2048
    let scale = format!("model.layers.{layer_idx}.mlp.experts.{e_start}.gate_proj.weight_scale");
    let kind = store.with_tensor(&scale, |meta, _| ExpertScale::parse(&meta.dtype))?;
    if h == 6144 && inter == 2048 {
        return pack_int4_experts(store, layer_idx, e_start, e_local, cfg, ctx, st, kind);
    }
    anyhow::ensure!(h % 128 == 0 && inter % 128 == 0, "invalid group-128 expert shape {h}x{inter}");
    let inter2 = 2 * inter; // 4096
    let g_h = h / 128; // 48
    let g_i = inter / 128; // 16

    // Load & pack w13 ([32, 6144, 512] I32) + w13_scale ([32, 48, 4096] FP16)
    let w13_words_per_e = h * (inter2 / 8); // 6144 * 512
    let w13_sc_per_e = g_h * inter2;        // 48 * 4096
    let mut w13_sc_host = vec![0u16; e_local * w13_sc_per_e];

    let w13_packed = st.upload_nd_via_pinned::<i32, _>(
        ctx,
        &[e_local as i64, h as i64, (inter2 / 8) as i64],
        DType::I32,
        e_local * w13_words_per_e,
        |dst_w13| {
            let sc_p = SendMutPtr(w13_sc_host.as_mut_ptr());
            dst_w13
                .par_chunks_mut(w13_words_per_e)
                .enumerate()
                .try_for_each(|(el, dst_e)| -> Result<()> {
                    let eg = e_start + el;
                    let sc_e = unsafe { std::slice::from_raw_parts_mut(sc_p.as_ptr().add(el * w13_sc_per_e), w13_sc_per_e) };
                    for (proj, word_off, col_off) in [
                        ("gate_proj", 0usize, 0usize),
                        ("up_proj", inter / 8, inter),
                    ] {
                        let key = format!("model.layers.{layer_idx}.mlp.experts.{eg}.{proj}");
                        with_host_expert(store, &key, inter, h, kind, |wp, ws| {
                            unpack_transpose_repack_expert(
                                wp, ws, inter, h, dst_e, inter2 / 8, word_off, sc_e, inter2, col_off,
                            );
                        })?;
                    }
                    Ok(())
                })
        },
    )?;

    let w13_scale = st.upload_nd_via_pinned::<u16, _>(
        ctx,
        &[e_local as i64, g_h as i64, inter2 as i64],
        DType::F16,
        w13_sc_host.len(),
        |dst| {
            dst.par_iter_mut()
                .zip(w13_sc_host.par_iter())
                .for_each(|(d, &s)| *d = kind.to_fp16(s));
            Ok(())
        },
    )?;

    // Load & pack w2 ([32, 2048, 768] I32) + w2_scale ([32, 16, 6144] FP16)
    let w2_words_per_e = inter * (h / 8); // 2048 * 768
    let w2_sc_per_e = g_i * h;            // 16 * 6144
    let mut w2_sc_host = vec![0u16; e_local * w2_sc_per_e];

    let w2_packed = st.upload_nd_via_pinned::<i32, _>(
        ctx,
        &[e_local as i64, inter as i64, (h / 8) as i64],
        DType::I32,
        e_local * w2_words_per_e,
        |dst_w2| {
            let sc_p = SendMutPtr(w2_sc_host.as_mut_ptr());
            dst_w2
                .par_chunks_mut(w2_words_per_e)
                .enumerate()
                .try_for_each(|(el, dst_e)| -> Result<()> {
                    let eg = e_start + el;
                    let sc_e = unsafe { std::slice::from_raw_parts_mut(sc_p.as_ptr().add(el * w2_sc_per_e), w2_sc_per_e) };
                    let key = format!("model.layers.{layer_idx}.mlp.experts.{eg}.down_proj");
                    with_host_expert(store, &key, h, inter, kind, |wp, ws| {
                        unpack_transpose_repack_expert(wp, ws, h, inter, dst_e, h / 8, 0, sc_e, h, 0);
                    })
                })
        },
    )?;

    let w2_scale = st.upload_nd_via_pinned::<u16, _>(
        ctx,
        &[e_local as i64, g_i as i64, h as i64],
        DType::F16,
        w2_sc_host.len(),
        |dst| {
            dst.par_iter_mut()
                .zip(w2_sc_host.par_iter())
                .for_each(|(d, &s)| *d = kind.to_fp16(s));
            Ok(())
        },
    )?;

    Ok(W4A16GroupedExperts {
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
    })
}

fn load_layer(
    store: &SafeTensorsStore,
    cfg: &Glm53Config,
    meta: LayerMeta,
    global_rank: usize,
    tp_rank: usize,
    tp_size: usize,
    ep_size: usize,
    ctx: &mut DeviceCtx,
    st: &mut StagingUploader,
) -> Result<LayerWeights> {
    let l = meta.layer_idx;
    let p = format!("model.layers.{l}");
    let h = cfg.hidden_size; // 6144
    let q_lora = cfg.q_lora_rank; // 2048
    let kv_lora = cfg.kv_lora_rank; // 512
    let qk_nope = cfg.qk_nope_head_dim; // 192
    let qk_rope = cfg.qk_rope_head_dim; // 64
    let q_head = cfg.q_head_dim(); // 256
    let v_dim = cfg.v_head_dim; // 256
    let h_local = cfg.num_attention_heads / tp_size;
    let h_start = tp_rank * h_local;

    let input_layernorm = load_bf16_1d(store, &format!("{p}.input_layernorm.weight"), ctx, st)?;
    let post_attention_layernorm = load_bf16_1d(store, &format!("{p}.post_attention_layernorm.weight"), ctx, st)?;
    let q_a_layernorm = load_bf16_1d(store, &format!("{p}.self_attn.q_a_layernorm.weight"), ctx, st)?;
    let kv_a_layernorm = load_bf16_1d(store, &format!("{p}.self_attn.kv_a_layernorm.weight"), ctx, st)?;

    let q_a_proj = load_w8a8_linear_slice(store, &format!("{p}.self_attn.q_a_proj"), 0, q_lora, 0, h, ctx, st)?;
    let q_b_proj = load_w8a8_linear_slice(
        store,
        &format!("{p}.self_attn.q_b_proj"),
        h_start * q_head,
        h_local * q_head,
        0,
        q_lora,
        ctx,
        st,
    )?;
    let kv_a_proj = load_w8a8_linear_slice(
        store,
        &format!("{p}.self_attn.kv_a_proj_with_mqa"),
        0,
        kv_lora + qk_rope,
        0,
        h,
        ctx,
        st,
    )?;
    let (w_uk, w_uv) = load_mla_kv_b_absorbed(
        store,
        &format!("{p}.self_attn.kv_b_proj"),
        h_start,
        h_local,
        qk_nope,
        v_dim,
        kv_lora,
        ctx,
        st,
    )?;
    let o_proj = load_w8a8_linear_slice(
        store,
        &format!("{p}.self_attn.o_proj"),
        0,
        h,
        h_start * v_dim,
        h_local * v_dim,
        ctx,
        st,
    )?;

    let indexer = if meta.has_full_indexer {
        let ip = format!("{p}.self_attn.indexer");
        let wq_b = load_w8a8_linear_slice(
            store,
            &format!("{ip}.wq_b"),
            0,
            cfg.index_n_heads * cfg.index_head_dim,
            0,
            q_lora,
            ctx,
            st,
        )?;
        let wk = load_w8a8_linear_slice(store, &format!("{ip}.wk"), 0, cfg.index_head_dim, 0, h, ctx, st)?;
        let k_norm_w = load_f32_1d(store, &format!("{ip}.k_norm.weight"), ctx, st)?;
        let k_norm_b = load_f32_1d(store, &format!("{ip}.k_norm.bias"), ctx, st)?;
        let weights_proj_nz = load_bf16_2d_nz(store, &format!("{ip}.weights_proj.weight"), 0, cfg.index_n_heads, ctx, st)?;
        Some(IndexerWeights {
            wq_b,
            wk,
            k_norm_w,
            k_norm_b,
            weights_proj_nz,
        })
    } else {
        None
    };

    let ffn = if !meta.is_moe {
        let inter_local = cfg.intermediate_size / tp_size;
        let inter_start = tp_rank * inter_local;
        let w13 = load_w8a8_fused_gu(
            store,
            &format!("{p}.mlp.gate_proj"),
            &format!("{p}.mlp.up_proj"),
            inter_start,
            inter_local,
            h,
            ctx,
            st,
        )?;
        let w2 = load_w8a8_linear_slice(
            store,
            &format!("{p}.mlp.down_proj"),
            0,
            h,
            inter_start,
            inter_local,
            ctx,
            st,
        )?;
        LayerFfnWeights::Dense(DenseMlpWeights { w13, w2 })
    } else {
        let gate_w_f16_nz = load_f16_2d_nz(store, &format!("{p}.mlp.gate.weight"), ctx, st)?;
        let gate_bias_f32 = load_f32_1d(store, &format!("{p}.mlp.gate.e_score_correction_bias"), ctx, st)?;
        let sh_inter_local = cfg.moe_intermediate_size / tp_size;
        let sh_start = tp_rank * sh_inter_local;
        let shared_w13 = load_w8a8_fused_gu(
            store,
            &format!("{p}.mlp.shared_experts.gate_proj"),
            &format!("{p}.mlp.shared_experts.up_proj"),
            sh_start,
            sh_inter_local,
            h,
            ctx,
            st,
        )?;
        let shared_w2 = load_w8a8_linear_slice(
            store,
            &format!("{p}.mlp.shared_experts.down_proj"),
            0,
            h,
            sh_start,
            sh_inter_local,
            ctx,
            st,
        )?;
        let routed = load_routed_experts_w4a16(store, l, cfg, global_rank, ep_size, ctx, st)?;
        LayerFfnWeights::Moe(MoeMlpWeights {
            gate_w_f16_nz,
            gate_bias_f32,
            shared_w13,
            shared_w2,
            routed,
        })
    };

    Ok(LayerWeights {
        meta,
        input_layernorm,
        post_attention_layernorm,
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        kv_a_proj,
        kv_a_layernorm,
        w_uk,
        w_uv,
        o_proj,
        indexer,
        ffn,
    })
}

impl RankWeights {
    pub fn load(
        store: &SafeTensorsStore,
        cfg: &Glm53Config,
        mode: ParallelMode,
        global_rank: usize,
        load_mtp: bool,
        ctx: &mut DeviceCtx,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let tp_size = mode.tp_size();
        let ep_size = mode.ep_size();
        let dp_rank = mode.dp_rank(global_rank);
        let tp_rank = mode.tp_rank(global_rank);

        // Use the same bounded slots for streamed attention and expert weights.
        let slot_bytes = 64 * 1024 * 1024;
        let mut st = StagingUploader::new(ctx.device_id, slot_bytes, slot_bytes)?;

        // Vocab-sharded embed_tokens `[V_local + 1, 6144]` (extra zero row at index `V_local`) + `lm_head`
        assert_eq!(cfg.vocab_size % tp_size, 0, "vocab_size must be divisible by tp_size");
        let vocab_shard_len = cfg.vocab_size / tp_size;
        let vocab_shard_start = tp_rank * vocab_shard_len;
        let h = cfg.hidden_size;

        let embed_shard = store.with_tensor("model.embed_tokens.weight", |meta, bytes| {
            if meta.dtype != "BF16" {
                bail!("Expected BF16 embed_tokens, got {}", meta.dtype);
            }
            let row_bytes = h * 2;
            anyhow::ensure!(meta.shape == [cfg.vocab_size, h] && bytes.len() == cfg.vocab_size * row_bytes,
                "invalid embedding table");
            let start = vocab_shard_start * row_bytes;
            let size = vocab_shard_len * row_bytes;
            let shard = Tensor::empty(ctx.device_id, &[(vocab_shard_len + 1) as i64, h as i64], DType::BF16)?;
            // Keep the two pinned staging slots bounded. Some ranks spend
            // much longer copying a complete embedding directly from the mmap.
            let rows_per_part = (32 * 1024 * 1024 / row_bytes).max(1);
            for (i, part) in bytes[start..start + size].chunks(rows_per_part * row_bytes).enumerate() {
                let rows = part.len() / row_bytes;
                let view = shard.slice_dim0((i * rows_per_part) as i64, rows as i64);
                let slot = &mut st.slots[st.cur];
                slot.sync_if_needed()?;
                slot.ensure_pin(part.len())?;
                fp8_loader::stage_bf16(&mut slot.pin_buf.as_mut_slice()[..part.len()], part);
                view.buf.copy_from_host_async(&slot.pin_buf.as_slice()[..part.len()], ctx.stream)?;
                if let Err(error) = slot.mark_in_flight(ctx) {
                    ctx.sync()?;
                    return Err(error);
                }
                st.cur ^= 1;
            }
            let tail = unsafe { shard.buf.ptr.cast::<u8>().add(size) };
            check_acl(unsafe {
                crate::cann::ffi::aclrtMemsetAsync(tail.cast(), row_bytes, 0, row_bytes, ctx.stream)
            }, "clear GLM embedding padding row")?;
            Ok(shard)
        })?;

        let norm = load_bf16_1d(store, "model.norm.weight", ctx, &mut st)?;
        let head_nz = load_bf16_2d_nz(store, "lm_head.weight", vocab_shard_start, vocab_shard_len, ctx, &mut st)?;

        let metas = cfg.layer_metas();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for meta in metas {
            let lw = load_layer(store, cfg, meta, global_rank, tp_rank, tp_size, ep_size, ctx, &mut st)?;
            layers.push(lw);
            if global_rank == 0 && (meta.layer_idx == 0 || (meta.layer_idx + 1) % 16 == 0 || meta.layer_idx + 1 == cfg.num_hidden_layers) {
                tracing::info!(
                    "Rank 0 loaded layer {}/{} ({:.1}s)",
                    meta.layer_idx + 1,
                    cfg.num_hidden_layers,
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        let mtp = if load_mtp && cfg.num_nextn_predict_layers > 0 && store.contains("model.layers.78.eh_proj.weight") {
            let l78 = cfg.num_hidden_layers; // 78
            let enorm = load_bf16_1d(store, &format!("model.layers.{l78}.enorm.weight"), ctx, &mut st)?;
            let hnorm = load_bf16_1d(store, &format!("model.layers.{l78}.hnorm.weight"), ctx, &mut st)?;
            let eh_proj_nz = load_bf16_2d_nz(store, &format!("model.layers.{l78}.eh_proj.weight"), 0, h, ctx, &mut st)?;
            let shared_head_norm = load_bf16_1d(store, &format!("model.layers.{l78}.shared_head.norm.weight"), ctx, &mut st)?;
            let mtp_meta = LayerMeta {
                layer_idx: l78,
                is_moe: true,
                has_full_indexer: true,
                indexer_slot: Some(0),
            };
            let layer = load_layer(store, cfg, mtp_meta, global_rank, tp_rank, tp_size, ep_size, ctx, &mut st)?;
            Some(MtpWeights {
                enorm,
                hnorm,
                eh_proj_nz,
                shared_head_norm,
                layer,
            })
        } else {
            None
        };

        st.sync_all()?;
        ctx.sync()?;

        if global_rank == 0 {
            let (free, total) = ctx.mem_info()?;
            tracing::info!(
                "Rank 0 finished loading GLM-5.3 ({} layers, mtp={}) in {:.2}s | HBM used={:.2}/{:.2} GiB, free={:.2} GiB",
                layers.len(),
                mtp.is_some(),
                t0.elapsed().as_secs_f64(),
                (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
                free as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        Ok(Self {
            global_rank,
            dp_rank,
            tp_rank,
            mode,
            embed_shard,
            norm,
            head_nz,
            vocab_shard_start,
            vocab_shard_len,
            layers,
            mtp,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_scale_uses_declared_type() {
        assert!(ExpertScale::parse("F32").is_err());
        let fp = ExpertScale::parse("F16").unwrap();
        let bf = ExpertScale::parse("BF16").unwrap();
        assert_eq!(fp.to_fp16(0x3c00), 0x3c00);
        assert_eq!(bf.to_fp16(0x3f80), 0x3c00);
        assert_ne!(bf.to_fp16(0x3c00), fp.to_fp16(0x3c00));
        for bits in 0..=u16::MAX {
            assert_eq!(fp.to_fp16(bits), bits);
            assert_eq!(bf.to_fp16(bits), f16::from_f32(bf16::from_bits(bits).to_f32()).to_bits());
        }
    }

    #[test]
    fn test_fp8_e4m3_lut_exact() {
        let lut = fp8_e4m3_lut();
        assert_eq!(lut[0x00], 0.0);
        assert_eq!(lut[0x80], -0.0);
        assert_eq!(lut[0x38], 1.0);
        assert_eq!(lut[0xB8], -1.0);
        assert_eq!(lut[0x7E], 448.0);
        assert_eq!(lut[0xFE], -448.0);
        // Subnormal 0x01 = 2^(-9) = 1/512
        assert!((lut[0x01] - (1.0 / 512.0)).abs() < 1e-12);
    }

    #[test]
    fn test_unpack_transpose_repack_expert_bit_exact() {
        let n = 16usize;
        let k = 256usize;
        let g_k = k / 128;
        // Deterministic pseudo-random signed INT4 [-8..+7] matrix W[n, k]
        let mut w_signed = vec![0i8; n * k];
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for v in &mut w_signed {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((state >> 60) as i8) - 8; // [-8..+7]
        }
        // Pack as compressed-tensors unsigned 0..15 [N, K/8]
        let mut wp = vec![0i32; n * (k / 8)];
        for r in 0..n {
            for kw in 0..(k / 8) {
                let mut word = 0u32;
                for i in 0..8 {
                    let u = (w_signed[r * k + kw * 8 + i] + 8) as u32;
                    word |= (u & 0xF) << (4 * i);
                }
                wp[r * (k / 8) + kw] = word as i32;
            }
        }
        let mut ws = vec![0u16; n * g_k];
        for r in 0..n {
            for g in 0..g_k {
                ws[r * g_k + g] = bf16::from_f32((r * 10 + g + 1) as f32 * 0.01).to_bits();
            }
        }

        // Write into the second half (like up_proj in w13) of a 2*N wide destination
        let dst_n = 2 * n;
        let mut dst_p = vec![0i32; k * (dst_n / 8)];
        let mut dst_s = vec![0u16; g_k * dst_n];
        unpack_transpose_repack_expert(
            &wp, &ws, n, k, &mut dst_p, dst_n / 8, n / 8, &mut dst_s, dst_n, n,
        );

        // Verify every single element W^T[k, n] in LSB-first two's-complement 4-bit pack
        for kk in 0..k {
            for rr in 0..n {
                let w = dst_p[kk * (dst_n / 8) + (n / 8) + (rr / 8)] as u32;
                let nib = ((w >> (4 * (rr % 8))) & 0xF) as i8;
                let signed = if nib >= 8 { nib - 16 } else { nib };
                assert_eq!(signed, w_signed[rr * k + kk], "mismatch at k={kk}, n={rr}");
            }
        }
        for g in 0..g_k {
            for rr in 0..n {
                assert_eq!(dst_s[g * dst_n + n + rr], ws[rr * g_k + g]);
            }
        }
    }
}
