use crate::cann::ffi::{
    aclCreateTensor, aclDestroyTensor, aclnnNpuFormatCast,
    aclnnNpuFormatCastCalculateSizeAndFormat, aclnnNpuFormatCastGetWorkspaceSize, ACL_FORMAT_FRACTAL_NZ,
    ACL_FORMAT_ND,
};
use crate::cann::{
    check_aclnn, contiguous_strides, last_acl_err, DType, DeviceBuf, DeviceCtx, Tensor,
};
use crate::config::{LayerRole, ModelConfig, ParallelMode};
use crate::engram::EngramTables;
use crate::safetensors::{SafeTensorsStore, TensorMeta};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::ffi::c_void;
use std::ptr;

pub struct W8A8Linear {
    /// `[K, N]` INT8 in `FRACTAL_NZ` format
    pub weight_nz: Tensor,
    /// `[N]` F32 per-channel weight scale
    pub weight_scale: Tensor,
}

pub struct W4A8GroupedExperts {
    /// `[E_local, K=5120, N_packed=2304]` INT8 in `FRACTAL_NZ` (viewed as `ACL_INT4` `[E_local, 5120, 4608]`)
    pub w13_nz: Tensor,
    /// `[E_local, 4608]` I64 (FP32 bits widened via u32 -> i64) for `GroupedMatmulSwigluQuantWeightNzV2`
    pub w13_scale_i64: Tensor,
    /// `[E_local, 4608]` F32 precomputed A8W4 scale_bias
    pub w13_scale_bias: Tensor,
    /// `[E_local, K=2304, N_packed=2560]` INT8 in `FRACTAL_NZ` (viewed as `ACL_INT4` `[E_local, 2304, 5120]`)
    pub w2_nz: Tensor,
    /// `[E_local, 1, 5120]` I64 (FP32 bits widened via u32 -> i64) for `GroupedMatmulWeightNz`
    pub w2_scale_i64: Tensor,
    /// `[E_local, 5120]` F32 precomputed A8W4 scale_bias (summed across 16 K-partitions)
    pub w2_scale_bias: Tensor,
}

pub struct MhcWeights {
    /// `[24, 20480]` F32
    pub fn_w: Tensor,
    /// `[24]` F32
    pub base: Tensor,
    /// `[3]` F32
    pub scale: Tensor,
}

pub struct CompressorWeights {
    pub ratio: usize,
    /// `[5120, 1024]` F32 merged `[wkv | wgate]` (ratio==2) or `[5120, 512]` BF16 NZ (ratio==1)
    pub wkv: Tensor,
    /// `[512]` BF16
    pub norm: Tensor,
}

pub struct IndexerWeights {
    /// `[1280, 4096]` W8A8 NZ (replicated across TP)
    pub wq_b: W8A8Linear,
    /// `[5120, 32]` BF16 NZ (replicated across TP)
    pub weights_proj_nz: Tensor,
    /// `[512, 128]` BF16 NZ (only on kv source layers 2, 8, 14, 20)
    pub wk_nz: Option<Tensor>,
    /// `[128]` BF16 (only on kv source layers)
    pub k_norm: Option<Tensor>,
}

pub struct EngramLayerWeights {
    /// `[6144, 25600]` BF16 NZ (`4*5120` key + `5120` value)
    pub wkv_nz: Tensor,
    /// `[4, 5120]` F32 pre-multiplied `q_weight.f32 * k_weight.f32`
    pub qk_weight_f32: Tensor,
}

pub struct SharedExpertsWeights {
    /// `[5120, 4608]` W8A8 NZ (fused w1 + w3; replicated across TP for sequence-parallel MoE)
    pub w13: W8A8Linear,
    /// `[2304, 5120]` W8A8 NZ (replicated across TP for sequence-parallel MoE)
    pub w2: W8A8Linear,
}

pub struct LayerWeights {
    pub role: LayerRole,
    pub hc_attn: MhcWeights,
    pub hc_ffn: MhcWeights,
    pub attn_norm: Tensor,        // [5120] BF16
    pub ffn_norm: Tensor,         // [5120] BF16
    pub wq_a_nz: Tensor,          // [5120, 1280] BF16 NZ
    pub q_norm: Tensor,           // [1280] BF16
    pub wq_b: W8A8Linear,         // [1280, 32768/TP] W8A8 NZ
    pub wkv_nz: Tensor,           // [5120, 512] BF16 NZ
    pub kv_norm: Tensor,          // [512] BF16
    pub attn_sink: Tensor,        // [64/TP] F32
    /// `[n_local_groups, 4096, 1024]` BF16 ND (and when `n_local_groups==1` TP8, we also allow 2D NZ)
    pub wo_a: Tensor,
    /// Optional `[4096, 1024]` BF16 NZ when `n_local_groups == 1` (TP8 fast 2D path)
    pub wo_a_2d_nz: Option<Tensor>,
    /// `[8192/TP, 5120]` BF16 NZ (row-parallel across TP)
    pub wo_b_nz: Tensor,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub engram: Option<EngramLayerWeights>,
    /// `[5120, 384]` BF16 (replicated)
    pub gate_w_nz: Tensor,
    /// `[384]` F32 (replicated)
    pub gate_bias: Tensor,
    pub shared_experts: SharedExpertsWeights,
    pub routed_experts: W4A8GroupedExperts,
}

pub struct DsparkLayerWeights {
    pub hc_attn: MhcWeights,
    pub hc_ffn: MhcWeights,
    pub attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub wq_a_nz: Tensor,
    pub q_norm: Tensor,
    pub wq_b_nz: Tensor,   // BF16 NZ [1280, 32768/TP]
    pub wkv_nz: Tensor,    // BF16 NZ [5120, 512]
    pub kv_norm: Tensor,   // BF16 [512]
    pub attn_sink: Tensor, // F32 [64/TP]
    pub wo_a: Tensor,      // BF16 [n_local_groups, 4096, 1024]
    pub wo_a_2d_nz: Option<Tensor>, // Optional [4096, 1024] BF16 NZ when n_local_groups == 1 (TP8)
    pub wo_b_nz: Tensor,   // BF16 NZ [8192/TP, 5120]
    pub gate_w_nz: Tensor, // BF16 NZ [5120, 128]
    pub gate_bias: Tensor, // F32 [128]
    /// `[5120, 4608]` BF16 NZ (packed [w1; w3] shared expert)
    pub shared_w13_nz: Tensor,
    /// `[2304, 5120]` BF16 NZ (shared expert down proj)
    pub shared_w2_nz: Tensor,
    /// `[16, 5120, 4608]` BF16 NZ (128 experts / EP8 = 16/card)
    pub experts_w13_nz: Tensor,
    /// `[16, 2304, 5120]` BF16 NZ
    pub experts_w2_nz: Tensor,
}

pub struct DsparkWeights {
    pub embed: Tensor,           // [129280, 5120] BF16
    pub main_proj_nz: Tensor,    // [15360, 5120] BF16 NZ
    pub main_norm: Tensor,       // [5120] BF16
    pub context_wkv_nz: Tensor,  // [5120, 1536] BF16 NZ (packed 3 layers wkv)
    pub layers: Vec<DsparkLayerWeights>,
    pub norm: Tensor,            // [5120] BF16
    pub head_nz: Tensor,         // [5120, vocab/TP] BF16 NZ
    pub markov_embed: Tensor,    // [129280, 256] BF16
    pub markov_head_nz: Tensor,  // [256, vocab/TP] BF16 NZ
    pub confidence_w: Tensor,    // [5376, 1] BF16
}

pub struct RankWeights {
    pub global_rank: usize,
    pub dp_rank: usize,
    pub tp_rank: usize,
    pub mode: ParallelMode,
    pub embed: Tensor,          // [129280, 5120] BF16
    pub norm: Tensor,           // [5120] BF16
    pub head_nz: Tensor,        // [5120, vocab_size/TP] BF16 NZ
    pub vocab_shard_start: usize,
    pub vocab_shard_len: usize,
    /// QuaRot block-32 transpose (`rotation_block.T`) on NPU for `engram_gate`: `[32, 32]` or `[160, 32, 32]` F32
    pub quarot_t: Tensor,
    pub quarot_uniform: bool,
    pub layers: Vec<LayerWeights>,
    pub dspark: Option<DsparkWeights>,
}

// ---------------------------------------------------------------------------
// Fast CPU conversion / transpose helpers (zero Python, cache-tiled)
// ---------------------------------------------------------------------------

fn decode_bf16_slice(meta: &TensorMeta, bytes: &[u8]) -> Result<Vec<u16>> {
    match meta.dtype.as_str() {
        "BF16" => {
            let n = bytes.len() / 2;
            let mut out = vec![0u16; n];
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
            }
            Ok(out)
        }
        "F32" => {
            let n = bytes.len() / 4;
            let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n) };
            let mut out = Vec::with_capacity(n);
            for &v in src {
                out.push(bf16::from_f32(v).to_bits());
            }
            Ok(out)
        }
        other => bail!("Expected BF16 or F32 tensor, got {other}"),
    }
}

fn decode_f32_slice(meta: &TensorMeta, bytes: &[u8]) -> Result<Vec<f32>> {
    match meta.dtype.as_str() {
        "F32" => {
            let n = bytes.len() / 4;
            let mut out = vec![0.0f32; n];
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
            }
            Ok(out)
        }
        "BF16" => {
            let n = bytes.len() / 2;
            let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, n) };
            let mut out = Vec::with_capacity(n);
            for &bits in src {
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => bail!("Expected F32 or BF16 tensor, got {other}"),
    }
}

/// Cache-tiled 2D transpose `[rows, cols] -> [cols, rows]`.
#[inline]
fn transpose_2d<T: Copy + Default>(src: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut dst = vec![T::default(); rows * cols];
    transpose_2d_into(src, rows, cols, &mut dst);
    dst
}

#[inline]
fn transpose_2d_into<T: Copy>(src: &[T], rows: usize, cols: usize, dst: &mut [T]) {
    const TILE: usize = 32;
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE).min(cols);
            for r in r0..r_end {
                let src_row = r * cols;
                for c in c0..c_end {
                    unsafe {
                        *dst.get_unchecked_mut(c * rows + r) = *src.get_unchecked(src_row + c);
                    }
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

/// Reusable NPU staging buffer so `to_fractal_nz` causes ZERO temporary HBM allocations/fragmentation.
struct StagingUploader {
    buf: DeviceBuf,
}

impl StagingUploader {
    fn new(device_id: i32, initial_bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: DeviceBuf::alloc(device_id, initial_bytes)?,
        })
    }

    fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.buf.bytes {
            let new_cap = bytes.next_power_of_two();
            self.buf = DeviceBuf::alloc(self.buf.device_id, new_cap)?;
        }
        Ok(())
    }

    /// Upload host slice to staging HBM and convert to `FRACTAL_NZ` directly on NPU.
    fn upload_to_nz<T>(
        &mut self,
        ctx: &mut DeviceCtx,
        shape: &[i64],
        dtype: DType,
        additional_dtype: DType,
        data: &[T],
    ) -> Result<Tensor> {
        let nbytes = std::mem::size_of_val(data);
        self.ensure(nbytes)?;
        self.buf.copy_from_host(data)?;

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
                self.buf.ptr,
            )
        };
        if src_acl.is_null() {
            bail!("aclCreateTensor(staging) failed: {}", last_acl_err());
        }

        let mut dst_shape_ptr: *mut i64 = ptr::null_mut();
        let mut dst_shape_len: u64 = 0;
        let mut actual_format: i32 = ACL_FORMAT_FRACTAL_NZ;
        let calc_rc = unsafe {
            aclnnNpuFormatCastCalculateSizeAndFormat(
                src_acl,
                ACL_FORMAT_FRACTAL_NZ,
                additional_dtype.to_acl(),
                &mut dst_shape_ptr,
                &mut dst_shape_len,
                &mut actual_format,
            )
        };
        if let Err(e) = check_aclnn(calc_rc, "aclnnNpuFormatCastCalculateSizeAndFormat") {
            unsafe { aclDestroyTensor(src_acl) };
            return Err(e);
        }
        let storage_shape = unsafe {
            let slice = std::slice::from_raw_parts(dst_shape_ptr, dst_shape_len as usize);
            let v = slice.to_vec();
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
        let ws_rc = unsafe {
            aclnnNpuFormatCastGetWorkspaceSize(src_acl, dst_acl.0, &mut ws_size, &mut exec)
        };
        if let Err(e) = check_aclnn(ws_rc, "aclnnNpuFormatCastGetWorkspaceSize") {
            unsafe { aclDestroyTensor(src_acl) };
            return Err(e);
        }
        let (ws_ptr, ws_len) = ctx.ensure_workspace(ws_size)?;
        let run_rc = unsafe { aclnnNpuFormatCast(ws_ptr, ws_len, exec, ctx.stream) };
        unsafe { aclDestroyTensor(src_acl) };
        check_aclnn(run_rc, "aclnnNpuFormatCast")?;
        // Sync before reusing staging buffer on the next upload!
        ctx.sync()?;
        Ok(dst)
    }
}

fn load_bf16_1d(store: &SafeTensorsStore, name: &str, device_id: i32) -> Result<Tensor> {
    store.with_tensor(name, |meta, bytes| {
        let data = decode_bf16_slice(meta, bytes)?;
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        Tensor::from_slice(device_id, &shape, DType::BF16, &data)
    })
}

fn load_f32_tensor(store: &SafeTensorsStore, name: &str, device_id: i32) -> Result<Tensor> {
    store.with_tensor(name, |meta, bytes| {
        let data = decode_f32_slice(meta, bytes)?;
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        Tensor::from_slice(device_id, &shape, DType::F32, &data)
    })
}

/// Load `[N, K]` BF16 checkpoint weight, optionally slice rows `[row_start..row_start+row_len]`
/// or cols `[col_start..col_start+col_len]`, transpose to `[K_sub, N_sub]`, upload as `FRACTAL_NZ`.
fn load_bf16_linear_nz(
    store: &SafeTensorsStore,
    name: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    row_slice: Option<(usize, usize)>,
    col_slice: Option<(usize, usize)>,
) -> Result<Tensor> {
    let (k_sub, n_sub, transposed) = store.with_tensor(name, |meta, bytes| {
        if meta.shape.len() != 2 {
            bail!("{name}: expected 2D tensor, got {:?}", meta.shape);
        }
        let n_full = meta.shape[0];
        let k_full = meta.shape[1];
        let (r0, rn) = row_slice.unwrap_or((0, n_full));
        let (c0, cn) = col_slice.unwrap_or((0, k_full));

        let full_u16 = decode_bf16_slice(meta, bytes)?;
        let mut sub = Vec::with_capacity(rn * cn);
        if c0 == 0 && cn == k_full {
            sub.extend_from_slice(&full_u16[r0 * k_full..(r0 + rn) * k_full]);
        } else {
            for r in r0..(r0 + rn) {
                let base = r * k_full + c0;
                sub.extend_from_slice(&full_u16[base..base + cn]);
            }
        }
        let t = transpose_2d(&sub, rn, cn);
        Ok((cn, rn, t))
    })?;
    staging.upload_to_nz(
        ctx,
        &[k_sub as i64, n_sub as i64],
        DType::BF16,
        DType::BF16,
        &transposed,
    )
}

/// Load `[N, K]` F32 (or BF16->F32) transposed to `[K, N]` F32 ND (for ratio==2 C2 compressor).
/// Load and column-merge two F32 linear weights `[N, K]` (`wkv` + `wgate`) -> `[K, 2*N]` F32 ND.
fn load_f32_pair_linear_nd(
    store: &SafeTensorsStore,
    name_a: &str,
    name_b: &str,
    device_id: i32,
) -> Result<Tensor> {
    let (n, k, mut combined) = store.with_tensor(name_a, |meta, bytes| {
        let n = meta.shape[0];
        let k = meta.shape[1];
        let a = decode_f32_slice(meta, bytes)?;
        Ok((n, k, a))
    })?;
    store.with_tensor(name_b, |meta, bytes| {
        if meta.shape[0] != n || meta.shape[1] != k {
            bail!("{name_b}: shape mismatch {:?} vs [{n}, {k}]", meta.shape);
        }
        let b = decode_f32_slice(meta, bytes)?;
        combined.extend_from_slice(&b);
        Ok(())
    })?;
    let t = transpose_2d(&combined, 2 * n, k);
    Tensor::from_slice(device_id, &[k as i64, (2 * n) as i64], DType::F32, &t)
}

/// Load W8A8_DYNAMIC linear (`weight: I8 [N, K]`, `weight_scale: F32 [N, 1]`),
/// optionally column-sharded along N (`row_slice`).
fn load_w8a8_linear(
    store: &SafeTensorsStore,
    prefix: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    row_slice: Option<(usize, usize)>,
) -> Result<W8A8Linear> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.weight_scale");

    let (k, n_sub, w_kn) = store.with_tensor(&w_name, |meta, bytes| {
        if meta.dtype != "I8" || meta.shape.len() != 2 {
            bail!("{w_name}: expected I8 2D, got {} {:?}", meta.dtype, meta.shape);
        }
        let n_full = meta.shape[0];
        let k_full = meta.shape[1];
        let (r0, rn) = row_slice.unwrap_or((0, n_full));
        let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n_full * k_full) };
        let sub = &src[r0 * k_full..(r0 + rn) * k_full];
        let t = transpose_2d(sub, rn, k_full);
        Ok((k_full, rn, t))
    })?;

    let scale_sub = store.with_tensor(&s_name, |meta, bytes| {
        let full = decode_f32_slice(meta, bytes)?;
        let (r0, rn) = row_slice.unwrap_or((0, full.len()));
        Ok(full[r0..r0 + rn].to_vec())
    })?;

    let weight_nz = staging.upload_to_nz(ctx, &[k as i64, n_sub as i64], DType::I8, DType::I8, &w_kn)?;
    let weight_scale = Tensor::from_slice(ctx.device_id, &[n_sub as i64], DType::F32, &scale_sub)?;
    Ok(W8A8Linear {
        weight_nz,
        weight_scale,
    })
}

/// Load fused W8A8 shared_experts (`w1` + `w3` concatenated along N -> `[K=5120, 2*2304=4608]`, and `w2` `[2304, 5120]`).
fn load_w8a8_shared_experts(
    store: &SafeTensorsStore,
    prefix: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<SharedExpertsWeights> {
    let (k, n_half, w1_bytes_kn) = store.with_tensor(&format!("{prefix}.w1.weight"), |meta, bytes| {
        let n = meta.shape[0];
        let k = meta.shape[1];
        let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n * k) };
        Ok((k, n, src.to_vec()))
    })?;
    let w3_bytes = store.with_tensor(&format!("{prefix}.w3.weight"), |meta, bytes| {
        let n = meta.shape[0];
        let k = meta.shape[1];
        let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n * k) };
        Ok(src.to_vec())
    })?;
    // Concatenate w1 and w3 along dim 0 -> [2*n_half, k], then transpose -> [k, 2*n_half]
    let n_full = n_half * 2;
    let mut w13_nk = Vec::with_capacity(n_full * k);
    w13_nk.extend_from_slice(&w1_bytes_kn);
    w13_nk.extend_from_slice(&w3_bytes);
    let w13_kn = transpose_2d(&w13_nk, n_full, k);
    let w13_nz = staging.upload_to_nz(ctx, &[k as i64, n_full as i64], DType::I8, DType::I8, &w13_kn)?;

    let mut s13 = store.with_tensor(&format!("{prefix}.w1.weight_scale"), |m, b| decode_f32_slice(m, b))?;
    let s3 = store.with_tensor(&format!("{prefix}.w3.weight_scale"), |m, b| decode_f32_slice(m, b))?;
    s13.extend_from_slice(&s3);
    let w13_scale = Tensor::from_slice(ctx.device_id, &[n_full as i64], DType::F32, &s13)?;

    let w2 = load_w8a8_linear(store, &format!("{prefix}.w2"), ctx, staging, None)?;

    Ok(SharedExpertsWeights {
        w13: W8A8Linear {
            weight_nz: w13_nz,
            weight_scale: w13_scale,
        },
        w2,
    })
}

#[inline]
fn f32_to_cann_scale_i64(v: f32) -> i64 {
    v.to_bits() as i64
}

/// Load `n_local` W4A8_DYNAMIC routed experts (`e_start..e_start+n_local`) for one layer onto one NPU.
fn load_w4a8_routed_experts(
    store: &SafeTensorsStore,
    layer_idx: usize,
    e_start: usize,
    n_local: usize,
    hidden_size: usize,
    inter_size: usize,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<W4A8GroupedExperts> {
    let n13_packed = inter_size; // w1: [inter/2, K], w3: [inter/2, K] -> concat: [inter, K] -> transpose: [K, inter] (2*inter INT4!)
    let n13_full = 2 * inter_size;
    let n2_packed = hidden_size / 2; // w2: [K/2, inter] -> transpose: [inter, K/2] (K INT4!)

    let mut w13_ekn = vec![0i8; n_local * hidden_size * n13_packed];
    let mut w13_scale = vec![0i64; n_local * n13_full];
    let mut w13_bias = vec![0.0f32; n_local * n13_full];

    let mut w2_ekn = vec![0i8; n_local * inter_size * n2_packed];
    let mut w2_scale = vec![0i64; n_local * hidden_size];
    let mut w2_bias = vec![0.0f32; n_local * hidden_size];

    use rayon::prelude::*;
    let w13_stride = hidden_size * n13_packed;
    let w2_stride = inter_size * n2_packed;

    // Parallelize across all 48 local experts using rayon (leverages all 192 Kunpeng cores!)
    w13_ekn
        .par_chunks_exact_mut(w13_stride)
        .zip(w13_scale.par_chunks_exact_mut(n13_full))
        .zip(w13_bias.par_chunks_exact_mut(n13_full))
        .zip(w2_ekn.par_chunks_exact_mut(w2_stride))
        .zip(w2_scale.par_chunks_exact_mut(hidden_size))
        .zip(w2_bias.par_chunks_exact_mut(hidden_size))
        .enumerate()
        .try_for_each(|(local_e, (((((dst_w13, dst_s13), dst_b13), dst_w2), dst_s2), dst_b2))| -> Result<()> {
            let e = e_start + local_e;
            let base = format!("layers.{layer_idx}.ffn.experts.{e}");
            let half_bytes = (inter_size / 2) * hidden_size;
            let mut tmp_w13_nk = vec![0i8; n13_packed * hidden_size];

            store.with_tensor(&format!("{base}.w1.weight"), |meta, bytes| {
                if meta.shape != [inter_size / 2, hidden_size] || meta.dtype != "I8" {
                    bail!("{base}.w1.weight unexpected: {} {:?}", meta.dtype, meta.shape);
                }
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), tmp_w13_nk.as_mut_ptr() as *mut u8, half_bytes);
                }
                Ok(())
            })?;
            store.with_tensor(&format!("{base}.w3.weight"), |meta, bytes| {
                if meta.shape != [inter_size / 2, hidden_size] || meta.dtype != "I8" {
                    bail!("{base}.w3.weight unexpected: {} {:?}", meta.dtype, meta.shape);
                }
                unsafe {
                    ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        tmp_w13_nk.as_mut_ptr().add(half_bytes) as *mut u8,
                        half_bytes,
                    );
                }
                Ok(())
            })?;
            transpose_2d_into(&tmp_w13_nk, n13_packed, hidden_size, dst_w13);

            let s1 = store.with_tensor(&format!("{base}.w1.weight_scale"), |m, b| decode_f32_slice(m, b))?;
            let s3 = store.with_tensor(&format!("{base}.w3.weight_scale"), |m, b| decode_f32_slice(m, b))?;
            for i in 0..inter_size {
                dst_s13[i] = f32_to_cann_scale_i64(s1[i]);
                dst_s13[inter_size + i] = f32_to_cann_scale_i64(s3[i]);
            }

            let b1 = store.with_tensor(&format!("{base}.w1.scale_bias"), |m, b| decode_f32_slice(m, b))?;
            let b3 = store.with_tensor(&format!("{base}.w3.scale_bias"), |m, b| decode_f32_slice(m, b))?;
            dst_b13[..inter_size].copy_from_slice(&b1[..inter_size]);
            dst_b13[inter_size..].copy_from_slice(&b3[..inter_size]);

            store.with_tensor(&format!("{base}.w2.weight"), |meta, bytes| {
                if meta.shape != [n2_packed, inter_size] || meta.dtype != "I8" {
                    bail!("{base}.w2.weight unexpected: {} {:?}", meta.dtype, meta.shape);
                }
                let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n2_packed * inter_size) };
                transpose_2d_into(src, n2_packed, inter_size, dst_w2);
                Ok(())
            })?;

            let s2 = store.with_tensor(&format!("{base}.w2.weight_scale"), |m, b| decode_f32_slice(m, b))?;
            for i in 0..hidden_size {
                dst_s2[i] = f32_to_cann_scale_i64(s2[i]);
            }

            store.with_tensor(&format!("{base}.w2.scale_bias"), |meta, bytes| {
                let b2 = decode_f32_slice(meta, bytes)?;
                let cols = if meta.shape.len() == 2 { meta.shape[1] } else { 1 };
                for r in 0..hidden_size {
                    let mut acc = 0.0f32;
                    let off = r * cols;
                    for c in 0..cols {
                        acc += b2[off + c];
                    }
                    dst_b2[r] = acc;
                }
                Ok(())
            })?;
            Ok(())
        })?;

    let w13_nz = staging.upload_to_nz(
        ctx,
        &[n_local as i64, hidden_size as i64, n13_packed as i64],
        DType::I8,
        DType::I8,
        &w13_ekn,
    )?;
    let w13_scale_i64 = Tensor::from_slice(
        ctx.device_id,
        &[n_local as i64, n13_full as i64],
        DType::I64,
        &w13_scale,
    )?;
    let w13_scale_bias = Tensor::from_slice(
        ctx.device_id,
        &[n_local as i64, n13_full as i64],
        DType::F32,
        &w13_bias,
    )?;

    let w2_nz = staging.upload_to_nz(
        ctx,
        &[n_local as i64, inter_size as i64, n2_packed as i64],
        DType::I8,
        DType::I8,
        &w2_ekn,
    )?;
    let w2_scale_i64 = Tensor::from_slice(
        ctx.device_id,
        &[n_local as i64, 1, hidden_size as i64],
        DType::I64,
        &w2_scale,
    )?;
    let w2_scale_bias = Tensor::from_slice(
        ctx.device_id,
        &[n_local as i64, hidden_size as i64],
        DType::F32,
        &w2_bias,
    )?;

    Ok(W4A8GroupedExperts {
        w13_nz,
        w13_scale_i64,
        w13_scale_bias,
        w2_nz,
        w2_scale_i64,
        w2_scale_bias,
    })
}

fn load_mhc(store: &SafeTensorsStore, prefix: &str, device_id: i32) -> Result<MhcWeights> {
    Ok(MhcWeights {
        fn_w: load_f32_tensor(store, &format!("{prefix}_fn"), device_id)?,
        base: load_f32_tensor(store, &format!("{prefix}_base"), device_id)?,
        scale: load_f32_tensor(store, &format!("{prefix}_scale"), device_id)?,
    })
}

/// Load `wo_a` `[8192, 4096]` BF16 -> TP-sharded `[n_local_groups, 4096, 1024]` BF16 ND
/// (plus optional 2D NZ `[4096, 1024]` when `n_local_groups == 1`).
fn load_wo_a(
    store: &SafeTensorsStore,
    name: &str,
    tp_rank: usize,
    tp_size: usize,
    o_groups: usize,
    o_lora_rank: usize,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<(Tensor, Option<Tensor>)> {
    let n_local_groups = o_groups / tp_size;
    let group_rows = n_local_groups * o_lora_rank;
    let row_start = tp_rank * group_rows;

    let (group_hidden, data_gkn) = store.with_tensor(name, |meta, bytes| {
        let k_group = meta.shape[1]; // 4096
        let full = decode_bf16_slice(meta, bytes)?;
        let mut out = vec![0u16; n_local_groups * k_group * o_lora_rank];
        for g in 0..n_local_groups {
            let r_off = (row_start + g * o_lora_rank) * k_group;
            let src_g = &full[r_off..r_off + o_lora_rank * k_group];
            let dst_g = &mut out[g * k_group * o_lora_rank..(g + 1) * k_group * o_lora_rank];
            transpose_2d_into(src_g, o_lora_rank, k_group, dst_g);
        }
        Ok((k_group, out))
    })?;

    let wo_a = Tensor::from_slice(
        ctx.device_id,
        &[n_local_groups as i64, group_hidden as i64, o_lora_rank as i64],
        DType::BF16,
        &data_gkn,
    )?;
    let wo_a_2d_nz = if n_local_groups == 1 {
        Some(staging.upload_to_nz(
            ctx,
            &[group_hidden as i64, o_lora_rank as i64],
            DType::BF16,
            DType::BF16,
            &data_gkn,
        )?)
    } else {
        None
    };
    Ok((wo_a, wo_a_2d_nz))
}

fn load_dspark(
    store: &SafeTensorsStore,
    cfg: &ModelConfig,
    global_rank: usize,
    tp_rank: usize,
    tp_size: usize,
    vocab_start: usize,
    vocab_len: usize,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<DsparkWeights> {
    let tc = &cfg.text_config;
    let embed = load_bf16_1d(store, "mtp.0.embed.weight", ctx.device_id)?;
    let main_proj_nz = load_bf16_linear_nz(store, "mtp.0.main_proj.weight", ctx, staging, None, None)?;
    let main_norm = load_bf16_1d(store, "mtp.0.main_norm.weight", ctx.device_id)?;

    // Pack all 3 draft layers' wkv into one `[5120, 3*512]` BF16 NZ matrix for context KV precompute
    let mut ctx_wkv_nk = Vec::with_capacity(tc.num_nextn_predict_layers * tc.head_dim * tc.hidden_size);
    for stage in 0..tc.num_nextn_predict_layers {
        store.with_tensor(&format!("mtp.{stage}.attn.wkv.weight"), |m, b| {
            ctx_wkv_nk.extend_from_slice(&decode_bf16_slice(m, b)?);
            Ok(())
        })?;
    }
    let ctx_wkv_kn = transpose_2d(
        &ctx_wkv_nk,
        tc.num_nextn_predict_layers * tc.head_dim,
        tc.hidden_size,
    );
    let context_wkv_nz = staging.upload_to_nz(
        ctx,
        &[tc.hidden_size as i64, (tc.num_nextn_predict_layers * tc.head_dim) as i64],
        DType::BF16,
        DType::BF16,
        &ctx_wkv_kn,
    )?;

    let local_heads = tc.num_attention_heads / tp_size;
    let head_start = tp_rank * local_heads;
    let q_out_per_tp = (tc.num_attention_heads * tc.head_dim) / tp_size;
    let wo_b_k_per_tp = (tc.o_groups * tc.o_lora_rank) / tp_size;

    let n_local_experts = tc.dspark_n_routed_experts / 8; // 128 / 8 = 16
    let e_start = global_rank * n_local_experts;

    let mut layers = Vec::with_capacity(tc.num_nextn_predict_layers);
    for stage in 0..tc.num_nextn_predict_layers {
        let p = format!("mtp.{stage}");
        let hc_attn = load_mhc(store, &format!("{p}.hc_attn"), ctx.device_id)?;
        let hc_ffn = load_mhc(store, &format!("{p}.hc_ffn"), ctx.device_id)?;
        let attn_norm = load_bf16_1d(store, &format!("{p}.attn_norm.weight"), ctx.device_id)?;
        let ffn_norm = load_bf16_1d(store, &format!("{p}.ffn_norm.weight"), ctx.device_id)?;
        let wq_a_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wq_a.weight"), ctx, staging, None, None)?;
        let q_norm = load_bf16_1d(store, &format!("{p}.attn.q_norm.weight"), ctx.device_id)?;
        let wq_b_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.attn.wq_b.weight"),
            ctx,
            staging,
            Some((tp_rank * q_out_per_tp, q_out_per_tp)),
            None,
        )?;
        let wkv_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wkv.weight"), ctx, staging, None, None)?;
        let kv_norm = load_bf16_1d(store, &format!("{p}.attn.kv_norm.weight"), ctx.device_id)?;
        let attn_sink = store.with_tensor(&format!("{p}.attn.attn_sink"), |m, b| {
            let full = decode_f32_slice(m, b)?;
            Tensor::from_slice(
                ctx.device_id,
                &[local_heads as i64],
                DType::F32,
                &full[head_start..head_start + local_heads],
            )
        })?;
        let (wo_a, wo_a_2d_nz) = load_wo_a(
            store,
            &format!("{p}.attn.wo_a.weight"),
            tp_rank,
            tp_size,
            tc.o_groups,
            tc.o_lora_rank,
            ctx,
            staging,
        )?;
        let wo_b_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.attn.wo_b.weight"),
            ctx,
            staging,
            None,
            Some((tp_rank * wo_b_k_per_tp, wo_b_k_per_tp)),
        )?;
        let gate_w_nz = load_bf16_linear_nz(store, &format!("{p}.ffn.gate.weight"), ctx, staging, None, None)?;
        let gate_bias = load_f32_tensor(store, &format!("{p}.ffn.gate.bias"), ctx.device_id)?;

        // BF16 shared experts (packed [w1; w3] -> [5120, 4608] NZ, w2 -> [2304, 5120] NZ)
        let n13 = 2 * tc.moe_intermediate_size;
        let half = tc.moe_intermediate_size * tc.hidden_size;
        let mut sh_tmp_nk = vec![0u16; n13 * tc.hidden_size];
        store.with_tensor(&format!("{p}.ffn.shared_experts.w1.weight"), |m, b| {
            let v = decode_bf16_slice(m, b)?;
            sh_tmp_nk[..half].copy_from_slice(&v);
            Ok(())
        })?;
        store.with_tensor(&format!("{p}.ffn.shared_experts.w3.weight"), |m, b| {
            let v = decode_bf16_slice(m, b)?;
            sh_tmp_nk[half..].copy_from_slice(&v);
            Ok(())
        })?;
        let sh_w13_kn = transpose_2d(&sh_tmp_nk, n13, tc.hidden_size);
        let shared_w13_nz = staging.upload_to_nz(
            ctx,
            &[tc.hidden_size as i64, n13 as i64],
            DType::BF16,
            DType::BF16,
            &sh_w13_kn,
        )?;
        let shared_w2_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.ffn.shared_experts.w2.weight"),
            ctx,
            staging,
            None,
            None,
        )?;

        // BF16 routed experts (16 local experts)
        let mut w13_ekn = vec![0u16; n_local_experts * tc.hidden_size * n13];
        let mut w2_ekn = vec![0u16; n_local_experts * tc.moe_intermediate_size * tc.hidden_size];
        let mut tmp_nk = vec![0u16; n13 * tc.hidden_size];
        for le in 0..n_local_experts {
            let e = e_start + le;
            let ep = format!("{p}.ffn.experts.{e}");
            let half = tc.moe_intermediate_size * tc.hidden_size;
            store.with_tensor(&format!("{ep}.w1.weight"), |m, b| {
                let v = decode_bf16_slice(m, b)?;
                tmp_nk[..half].copy_from_slice(&v);
                Ok(())
            })?;
            store.with_tensor(&format!("{ep}.w3.weight"), |m, b| {
                let v = decode_bf16_slice(m, b)?;
                tmp_nk[half..].copy_from_slice(&v);
                Ok(())
            })?;
            transpose_2d_into(
                &tmp_nk,
                n13,
                tc.hidden_size,
                &mut w13_ekn[le * tc.hidden_size * n13..(le + 1) * tc.hidden_size * n13],
            );
            store.with_tensor(&format!("{ep}.w2.weight"), |m, b| {
                let v = decode_bf16_slice(m, b)?;
                transpose_2d_into(
                    &v,
                    tc.hidden_size,
                    tc.moe_intermediate_size,
                    &mut w2_ekn[le * tc.moe_intermediate_size * tc.hidden_size..(le + 1) * tc.moe_intermediate_size * tc.hidden_size],
                );
                Ok(())
            })?;
        }
        let experts_w13_nz = staging.upload_to_nz(
            ctx,
            &[n_local_experts as i64, tc.hidden_size as i64, n13 as i64],
            DType::BF16,
            DType::BF16,
            &w13_ekn,
        )?;
        let experts_w2_nz = staging.upload_to_nz(
            ctx,
            &[n_local_experts as i64, tc.moe_intermediate_size as i64, tc.hidden_size as i64],
            DType::BF16,
            DType::BF16,
            &w2_ekn,
        )?;

        layers.push(DsparkLayerWeights {
            hc_attn,
            hc_ffn,
            attn_norm,
            ffn_norm,
            wq_a_nz,
            q_norm,
            wq_b_nz,
            wkv_nz,
            kv_norm,
            attn_sink,
            wo_a,
            wo_a_2d_nz,
            wo_b_nz,
            gate_w_nz,
            gate_bias,
            shared_w13_nz,
            shared_w2_nz,
            experts_w13_nz,
            experts_w2_nz,
        });
    }

    let last = tc.num_nextn_predict_layers - 1;
    let norm = load_bf16_1d(store, &format!("mtp.{last}.norm.weight"), ctx.device_id)?;
    let head_nz = load_bf16_linear_nz(
        store,
        &format!("mtp.{last}.head.weight"),
        ctx,
        staging,
        Some((vocab_start, vocab_len)),
        None,
    )?;
    let markov_embed = load_bf16_1d(store, &format!("mtp.{last}.markov_head.embed.weight"), ctx.device_id)?;
    let markov_head_nz = load_bf16_linear_nz(
        store,
        &format!("mtp.{last}.markov_head.head.weight"),
        ctx,
        staging,
        Some((vocab_start, vocab_len)),
        None,
    )?;
    let confidence_w = store.with_tensor(&format!("mtp.{last}.confidence_head.proj.weight"), |m, b| {
        let v = decode_bf16_slice(m, b)?;
        Tensor::from_slice(ctx.device_id, &[v.len() as i64, 1], DType::BF16, &v)
    })?;

    Ok(DsparkWeights {
        embed,
        main_proj_nz,
        main_norm,
        context_wkv_nz,
        layers,
        norm,
        head_nz,
        markov_embed,
        markov_head_nz,
        confidence_w,
    })
}

/// Load all weights for one NPU rank (`global_rank` in `0..8`) into its HBM.
/// Designed to run across 8 parallel OS threads (16 MiB stack each), sharing one zero-copy `SafeTensorsStore`.
pub fn load_rank_weights(
    store: &SafeTensorsStore,
    cfg: &ModelConfig,
    engram_tables: &EngramTables,
    mode: ParallelMode,
    global_rank: usize,
    load_mtp: bool,
    ctx: &mut DeviceCtx,
) -> Result<RankWeights> {
    ctx.set_current()?;
    let tc = &cfg.text_config;
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(global_rank);
    let dp_rank = mode.dp_rank_of(global_rank);

    // 576 MiB staging buffer covers the largest single W4A8 grouped tensor (48 * 5120 * 2304 = 566.2 MB)!
    let mut staging = StagingUploader::new(ctx.device_id, 600 * 1024 * 1024)?;

    let vocab_shard_len = tc.vocab_size / tp_size;
    let vocab_shard_start = tp_rank * vocab_shard_len;

    let embed = load_bf16_1d(store, "embed.weight", ctx.device_id)?;
    let norm = load_bf16_1d(store, "norm.weight", ctx.device_id)?;
    let head_nz = load_bf16_linear_nz(
        store,
        "head.weight",
        ctx,
        &mut staging,
        Some((vocab_shard_start, vocab_shard_len)),
        None,
    )?;

    // Upload pre-transposed QuaRot block32 matrix (`rotation_block.T`) to NPU for `engram_gate`
    let quarot_t = if engram_tables.quarot_uniform {
        let t = transpose_2d(&engram_tables.quarot_block, 32, 32);
        Tensor::from_slice(ctx.device_id, &[32, 32], DType::F32, &t)?
    } else {
        let nb = tc.hidden_size / 32;
        let mut all_t = vec![0.0f32; nb * 1024];
        for b in 0..nb {
            transpose_2d_into(
                &engram_tables.quarot_block[b * 1024..(b + 1) * 1024],
                32,
                32,
                &mut all_t[b * 1024..(b + 1) * 1024],
            );
        }
        Tensor::from_slice(ctx.device_id, &[nb as i64, 32, 32], DType::F32, &all_t)?
    };

    let roles = cfg.layer_roles();
    let local_heads = tc.num_attention_heads / tp_size;
    let head_start = tp_rank * local_heads;
    let q_out_per_tp = (tc.num_attention_heads * tc.head_dim) / tp_size;
    let wo_b_k_per_tp = (tc.o_groups * tc.o_lora_rank) / tp_size;

    let n_local_experts = tc.n_routed_experts / 8; // 384 / 8 = 48
    let e_start = global_rank * n_local_experts;

    let mut layers = Vec::with_capacity(tc.num_hidden_layers);
    for role in roles {
        let i = role.layer_idx;
        let p = format!("layers.{i}");

        let hc_attn = load_mhc(store, &format!("{p}.hc_attn"), ctx.device_id)
            .with_context(|| format!("rank {global_rank} layer {i} hc_attn"))?;
        let hc_ffn = load_mhc(store, &format!("{p}.hc_ffn"), ctx.device_id)
            .with_context(|| format!("rank {global_rank} layer {i} hc_ffn"))?;
        let attn_norm = load_bf16_1d(store, &format!("{p}.attn_norm.weight"), ctx.device_id)?;
        let ffn_norm = load_bf16_1d(store, &format!("{p}.ffn_norm.weight"), ctx.device_id)?;

        let wq_a_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wq_a.weight"), ctx, &mut staging, None, None)?;
        let q_norm = load_bf16_1d(store, &format!("{p}.attn.q_norm.weight"), ctx.device_id)?;
        let wq_b = load_w8a8_linear(
            store,
            &format!("{p}.attn.wq_b"),
            ctx,
            &mut staging,
            Some((tp_rank * q_out_per_tp, q_out_per_tp)),
        )?;
        let wkv_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wkv.weight"), ctx, &mut staging, None, None)?;
        let kv_norm = load_bf16_1d(store, &format!("{p}.attn.kv_norm.weight"), ctx.device_id)?;
        let attn_sink = store.with_tensor(&format!("{p}.attn.attn_sink"), |m, b| {
            let full = decode_f32_slice(m, b)?;
            Tensor::from_slice(
                ctx.device_id,
                &[local_heads as i64],
                DType::F32,
                &full[head_start..head_start + local_heads],
            )
        })?;
        let (wo_a, wo_a_2d_nz) = load_wo_a(
            store,
            &format!("{p}.attn.wo_a.weight"),
            tp_rank,
            tp_size,
            tc.o_groups,
            tc.o_lora_rank,
            ctx,
            &mut staging,
        )?;
        let wo_b_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.attn.wo_b.weight"),
            ctx,
            &mut staging,
            None,
            Some((tp_rank * wo_b_k_per_tp, wo_b_k_per_tp)),
        )?;

        let compressor = if role.is_kv_source {
            let cp = format!("{p}.attn.compressor");
            let wkv = if role.compress_ratio == 2 {
                load_f32_pair_linear_nd(
                    store,
                    &format!("{cp}.wkv.weight"),
                    &format!("{cp}.wgate.weight"),
                    ctx.device_id,
                )?
            } else {
                load_bf16_linear_nz(store, &format!("{cp}.wkv.weight"), ctx, &mut staging, None, None)?
            };
            let c_norm = load_bf16_1d(store, &format!("{cp}.norm.weight"), ctx.device_id)?;
            Some(CompressorWeights {
                ratio: role.compress_ratio,
                wkv,
                norm: c_norm,
            })
        } else {
            None
        };

        let indexer = if role.is_index_source {
            let ip = format!("{p}.attn.indexer");
            let idx_wq_b = load_w8a8_linear(store, &format!("{ip}.wq_b"), ctx, &mut staging, None)?;
            let weights_proj_nz =
                load_bf16_linear_nz(store, &format!("{ip}.weights_proj.weight"), ctx, &mut staging, None, None)?;
            let (wk_nz, k_norm) = if role.is_kv_source {
                (
                    Some(load_bf16_linear_nz(store, &format!("{ip}.wk.weight"), ctx, &mut staging, None, None)?),
                    Some(load_bf16_1d(store, &format!("{ip}.k_norm.weight"), ctx.device_id)?),
                )
            } else {
                (None, None)
            };
            Some(IndexerWeights {
                wq_b: idx_wq_b,
                weights_proj_nz,
                wk_nz,
                k_norm,
            })
        } else {
            None
        };

        let engram = if role.engram_slot.is_some() {
            let ep = format!("{p}.engram");
            let wkv_nz = load_bf16_linear_nz(store, &format!("{ep}.wkv.weight"), ctx, &mut staging, None, None)?;
            let qw = store.with_tensor(&format!("{ep}.q_weight"), |m, b| decode_f32_slice(m, b))?;
            let kw = store.with_tensor(&format!("{ep}.k_weight"), |m, b| decode_f32_slice(m, b))?;
            let qk: Vec<f32> = qw.iter().zip(kw.iter()).map(|(&a, &b)| a * b).collect();
            let qk_weight_f32 = Tensor::from_slice(
                ctx.device_id,
                &[tc.hc_mult as i64, tc.hidden_size as i64],
                DType::F32,
                &qk,
            )?;
            Some(EngramLayerWeights {
                wkv_nz,
                qk_weight_f32,
            })
        } else {
            None
        };

        let gate_w_nz = load_bf16_linear_nz(store, &format!("{p}.ffn.gate.weight"), ctx, &mut staging, None, None)?;
        let gate_bias = load_f32_tensor(store, &format!("{p}.ffn.gate.bias"), ctx.device_id)?;
        let shared_experts = load_w8a8_shared_experts(store, &format!("{p}.ffn.shared_experts"), ctx, &mut staging)?;
        let routed_experts = load_w4a8_routed_experts(
            store,
            i,
            e_start,
            n_local_experts,
            tc.hidden_size,
            tc.moe_intermediate_size,
            ctx,
            &mut staging,
        )
        .with_context(|| format!("rank {global_rank} layer {i} routed_experts"))?;

        layers.push(LayerWeights {
            role,
            hc_attn,
            hc_ffn,
            attn_norm,
            ffn_norm,
            wq_a_nz,
            q_norm,
            wq_b,
            wkv_nz,
            kv_norm,
            attn_sink,
            wo_a,
            wo_a_2d_nz,
            wo_b_nz,
            compressor,
            indexer,
            engram,
            gate_w_nz,
            gate_bias,
            shared_experts,
            routed_experts,
        });
    }

    let dspark = if load_mtp {
        Some(load_dspark(
            store,
            cfg,
            global_rank,
            tp_rank,
            tp_size,
            vocab_shard_start,
            vocab_shard_len,
            ctx,
            &mut staging,
        )?)
    } else {
        None
    };

    // Explicitly drop staging buffer so HBM mem_info reflects only persistent model weights!
    drop(staging);
    ctx.sync()?;

    Ok(RankWeights {
        global_rank,
        dp_rank,
        tp_rank,
        mode,
        embed,
        norm,
        head_nz,
        vocab_shard_start,
        vocab_shard_len,
        quarot_t,
        quarot_uniform: engram_tables.quarot_uniform,
        layers,
        dspark,
    })
}
