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
use crate::config::{LayerRole, ModelConfig, ParallelPlan};
use crate::engram::{build_fp8_e4m3_lut, EngramTables};
use crate::safetensors::{MmapShard, SafeTensorsStore, TensorMeta};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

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

/// Native `1214` MXFP4 (`E2M1` + `F8_E8M0` group-32) repacked to MSE-optimal Group-32 INT4 W4A16
/// for `aclnnGroupedMatmulV5` (`cos = 0.9986` vs MXFP4, zero BF16 scale underflow).
/// Shapes below describe the ACLNN layout. The 910B2 mixed layout uses
/// [E, N/128, K, 16] packed I32 and [E, N/128, K/group, 128] scales.
pub struct W4A16GroupExperts {
    /// `[E_local, K=5120, N/8=576]` INT32 packed (8× signed INT4 LSB-first) ND
    pub w13_packed: Tensor,
    /// `[E_local, K/32=160, 4608]` BF16 ND group-32 antiquant_scale
    pub w13_scale: Tensor,
    /// `[E_local, K=2304, N/8=640]` INT32 packed (8× signed INT4 LSB-first) ND
    pub w2_packed: Tensor,
    /// `[E_local, K/32=72, 5120]` BF16 ND group-32 antiquant_scale
    pub w2_scale: Tensor,
}

pub enum RoutedExpertsWeights {
    W4A8(W4A8GroupedExperts),
    W4A16Group32(W4A16GroupExperts),
}

impl RoutedExpertsWeights {
    #[inline]
    pub fn is_w4a16(&self) -> bool {
        matches!(self, Self::W4A16Group32(_))
    }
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
    /// Optional 2× `[4096, 1024]` BF16 NZ when `n_local_groups == 2` (TP4 selective `bc <= 12` fast path: 1.64-1.82x!)
    pub wo_a_tp4_nz: Option<[Tensor; 2]>,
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
    pub routed_experts: RoutedExpertsWeights,
}

pub enum DsparkRoutedExperts {
    /// `1017-w4a8`: `[16, 5120, 4608]` & `[16, 2304, 5120]` BF16 NZ
    Bf16Nz { w13_nz: Tensor, w2_nz: Tensor },
    /// Native `1214`: MSE-optimal Group-32 W4A16 (`aclnnGroupedMatmulV5`), saves 2.27 GiB/card HBM!
    W4A16Group32(W4A16GroupExperts),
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
    /// 16 local routed experts (128 / EP8): BF16 NZ (`1017`) or Group-32 W4A16 (`1214`)
    pub routed_experts: DsparkRoutedExperts,
}

pub struct DsparkWeights {
    /// Optional untied DSpark embed (`1017-w4a8`); `None` in `1214` (tied to backbone `RankWeights::embed`).
    pub embed: Option<Tensor>,   // [129280, 5120] BF16
    pub main_proj_nz: Tensor,    // [15360, 5120] BF16 NZ
    pub main_norm: Tensor,       // [5120] BF16
    pub context_wkv_nz: Tensor,  // [5120, 1536] BF16 NZ (packed 3 layers wkv)
    pub layers: Vec<DsparkLayerWeights>,
    pub norm: Tensor,            // [5120] BF16
    /// Optional untied DSpark head (`1017-w4a8`); `None` in `1214` (tied to backbone `RankWeights::head_nz`).
    pub head_nz: Option<Tensor>, // [5120, vocab/TP] BF16 NZ
    pub markov_embed: Tensor,    // [129280, 256] BF16
    pub markov_head_nz: Tensor,  // [256, vocab/TP] BF16 NZ
    pub confidence_w: Tensor,    // [5376, 1] BF16
}

pub struct RankWeights {
    pub global_rank: usize,
    pub dp_rank: usize,
    pub tp_rank: usize,
    pub mode: ParallelPlan,
    pub embed: Tensor,          // [129280, 5120] BF16
    pub norm: Tensor,           // [5120] BF16
    pub head_nz: Tensor,        // [5120, vocab_size/TP] BF16 NZ
    pub vocab_shard_start: usize,
    pub vocab_shard_len: usize,
    /// QuaRot block-32 transpose (`rotation_block.T`) on NPU for `engram_gate`: `[32, 32]` or `[160, 32, 32]` F32
    pub quarot_t: Tensor,
    pub quarot_uniform: bool,
    /// True when checkpoint has no QuaRot rotation (`1214`), skipping the no-op block-32 matmul.
    pub quarot_is_identity: bool,
    pub layers: Vec<LayerWeights>,
    pub dspark: Option<DsparkWeights>,
}

// ---------------------------------------------------------------------------
// Native 1214 FP8_E4M3 / E8M0 / MXFP4_E2M1 -> BF16 / W8A8 / Group-32 INT4 LUTs
// ---------------------------------------------------------------------------

fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(build_fp8_e4m3_lut)
}

fn e8m0_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for e in 0..255usize {
            lut[e] = 2.0f32.powi(e as i32 - 127);
        }
        lut[255] = 0.0;
        lut
    })
}

const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

struct Mxfp4ToInt4Tables {
    cands: [f32; 8],
    err2_mag: [[f32; 8]; 8],
    q_nib: [[u8; 16]; 8],
}

fn mxfp4_to_int4_tables() -> &'static Mxfp4ToInt4Tables {
    static TBL: OnceLock<Mxfp4ToInt4Tables> = OnceLock::new();
    TBL.get_or_init(|| {
        let cands = [0.5f32, 4.0 / 7.0, 0.625, 2.0 / 3.0, 5.0 / 7.0, 0.75, 0.80, 6.0 / 7.0];
        let mut err2_mag = [[0.0f32; 8]; 8];
        let mut q_nib = [[0u8; 16]; 8];
        for (m, &cs) in cands.iter().enumerate() {
            for nib in 0..16usize {
                let x = FP4_E2M1_TABLE[nib];
                let q = (x / cs).round().clamp(-7.0, 7.0) as i32;
                q_nib[m][nib] = (q & 0xF) as u8;
                if nib < 8 {
                    let diff = x - (q as f32) * cs;
                    err2_mag[m][nib] = diff * diff;
                }
            }
        }
        Mxfp4ToInt4Tables {
            cands,
            err2_mag,
            q_nib,
        }
    })
}

fn scale_name_for_weight(weight_name: &str) -> String {
    if let Some(base) = weight_name.strip_suffix(".weight") {
        format!("{base}.scale")
    } else {
        format!("{weight_name}.scale")
    }
}

/// Parallel cache-tiled dequant of `[N_full, K_full]` F8_E4M3 + F8_E8M0 `[N_full/br, K_full/bc]`
/// slice `[r0..r0+rn, c0..c0+cn]` -> transposed `[cn, dst_stride]` BF16 at column offset `dst_col_off`.
#[allow(clippy::too_many_arguments)]
fn dequant_fp8_e8m0_to_bf16_transposed(
    w_bytes: &[u8],
    s_bytes: &[u8],
    n_full: usize,
    k_full: usize,
    s_cols: usize,
    br: usize,
    bc: usize,
    r0: usize,
    rn: usize,
    c0: usize,
    cn: usize,
    dst: &mut [u16],
    dst_stride: usize,
    dst_col_off: usize,
) {
    use rayon::prelude::*;
    assert!(r0 + rn <= n_full && c0 + cn <= k_full);
    let fp8 = fp8_e4m3_lut();
    let e8m0 = e8m0_lut();
    const R_BLOCK: usize = 64;
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    let n_blocks = rn.div_ceil(R_BLOCK);
    (0..n_blocks).into_par_iter().for_each(|bi| {
        let r_start = bi * R_BLOCK;
        let r_rows = (rn - r_start).min(R_BLOCK);
        let d_base = dst_ptr.as_ptr();
        const TILE: usize = 32;
        let mut tile = [[0u16; TILE]; TILE];
        let mut rr = 0;
        while rr < r_rows {
            let r_len = (r_rows - rr).min(TILE);
            let mut cc = 0;
            while cc < cn {
                let c_len = (cn - cc).min(TILE);
                for r in 0..r_len {
                    let rg = r0 + r_start + rr + r;
                    let w_row = rg * k_full;
                    let s_row = (rg / br) * s_cols;
                    for c in 0..c_len {
                        let cg = c0 + cc + c;
                        let wv = unsafe { *fp8.get_unchecked(*w_bytes.get_unchecked(w_row + cg) as usize) };
                        let sv = unsafe { *e8m0.get_unchecked(*s_bytes.get_unchecked(s_row + cg / bc) as usize) };
                        tile[c][r] = bf16::from_f32(wv * sv).to_bits();
                    }
                }
                let d_col = dst_col_off + r_start + rr;
                for c in 0..c_len {
                    let d_off = (cc + c) * dst_stride + d_col;
                    unsafe {
                        ptr::copy_nonoverlapping(tile.get_unchecked(c).as_ptr(), d_base.add(d_off), r_len);
                    }
                }
                cc += TILE;
            }
            rr += TILE;
        }
    });
}

/// Parallel row-wise dequant of `[N_full, K_full]` F8_E4M3 + F8_E8M0 block `[br, bc]` slice `[r0..r0+rn, 0..K_full]`
/// -> per-channel symmetric `INT8` `[rn, K_full]` + `F32` scales `[rn]`.
#[allow(clippy::too_many_arguments)]
fn dequant_fp8_e8m0_to_w8a8(
    w_bytes: &[u8],
    s_bytes: &[u8],
    k_full: usize,
    s_cols: usize,
    br: usize,
    bc: usize,
    r0: usize,
    rn: usize,
) -> (Vec<i8>, Vec<f32>) {
    use rayon::prelude::*;
    let fp8 = fp8_e4m3_lut();
    let e8m0 = e8m0_lut();
    let mut q_out = vec![0i8; rn * k_full];
    let mut sc_out = vec![0.0f32; rn];
    q_out
        .par_chunks_exact_mut(k_full)
        .zip(sc_out.par_iter_mut())
        .enumerate()
        .for_each(|(ri, (q_row, sc_slot))| {
            let rg = r0 + ri;
            let w_off = rg * k_full;
            let s_off = (rg / br) * s_cols;
            let mut tmp = vec![0.0f32; k_full];
            let mut amax = 0.0f32;
            for c in 0..k_full {
                let wv = unsafe { *fp8.get_unchecked(*w_bytes.get_unchecked(w_off + c) as usize) };
                let sv = unsafe { *e8m0.get_unchecked(*s_bytes.get_unchecked(s_off + c / bc) as usize) };
                let v = wv * sv;
                tmp[c] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let sc = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            *sc_slot = sc;
            for c in 0..k_full {
                q_row[c] = (tmp[c] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        });
    (q_out, sc_out)
}

/// Exact dequant of 2D MXFP4 (`I8 [n_rows, k_cols/2]`, low nibble = even k, high nibble = odd k)
/// + `F8_E8M0 [n_rows, k_cols/32]` -> transposed `[k_cols, dst_stride]` BF16 at column offset `dst_col_off`.
/// Used for DSpark MTP BF16 routed experts (`16` experts/card, zero quantization loss!).
#[allow(clippy::too_many_arguments, dead_code)]
fn dequant_mxfp4_to_bf16_transposed(
    w_bytes: &[u8],
    s_bytes: &[u8],
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u16],
    dst_stride: usize,
    dst_col_off: usize,
) {
    let e8m0 = e8m0_lut();
    let k_half = k_cols / 2;
    let n_groups = k_cols / 32;
    const TILE: usize = 32;
    let mut tile = [[0u16; TILE]; TILE]; // tile[kk][rr]
    let mut r0 = 0;
    while r0 < n_rows {
        let r_len = (n_rows - r0).min(TILE);
        for g in 0..n_groups {
            for rr in 0..r_len {
                let r = r0 + rr;
                let sc = unsafe { *e8m0.get_unchecked(*s_bytes.get_unchecked(r * n_groups + g) as usize) };
                let b_base = r * k_half + g * 16;
                for j in 0..16usize {
                    let b = unsafe { *w_bytes.get_unchecked(b_base + j) };
                    let v0 = FP4_E2M1_TABLE[(b & 0x0F) as usize] * sc;
                    let v1 = FP4_E2M1_TABLE[((b >> 4) & 0x0F) as usize] * sc;
                    tile[2 * j][rr] = bf16::from_f32(v0).to_bits();
                    tile[2 * j + 1][rr] = bf16::from_f32(v1).to_bits();
                }
            }
            let k_base = g * 32;
            let d_col = dst_col_off + r0;
            for kk in 0..32usize {
                let d_off = (k_base + kk) * dst_stride + d_col;
                unsafe {
                    ptr::copy_nonoverlapping(tile[kk].as_ptr(), dst.as_mut_ptr().add(d_off), r_len);
                }
            }
        }
        r0 += TILE;
    }
}

/// L1-resident, zero-alloc MSE-optimal Group-32 MXFP4 -> CANN `INT4Pack` (`i32` LSB-first) + `BF16` scale packer!
/// Converts `[n_rows, k_cols/2]` MXFP4 + `[n_rows, k_cols/32]` E8M0 directly into:
/// - `dst_packed`: `[k_cols, dst_nw_stride]` `i32` at word column offset `dst_nw_off` (`n_rows / 8` words)
/// - `dst_scale`: `[k_cols/32, dst_n_stride]` `u16` (BF16) at column offset `dst_n_off` (`n_rows` cols)
/// Achieves `cos = 0.9986` (`rel_L2 = 5.26%`, >3.3x better than per-channel W4A8) with zero BF16 scale underflow!
#[allow(clippy::too_many_arguments)]
fn repack_mxfp4_to_int4_g32_transposed(
    w_bytes: &[u8],
    s_bytes: &[u8],
    n_rows: usize,
    k_cols: usize,
    dst_packed: &mut [i32],
    dst_nw_stride: usize,
    dst_nw_off: usize,
    dst_scale: &mut [u16],
    dst_n_stride: usize,
    dst_n_off: usize,
) {
    debug_assert_eq!(n_rows % 8, 0);
    debug_assert_eq!(k_cols % 32, 0);
    let tbl = mxfp4_to_int4_tables();
    let e8m0 = e8m0_lut();
    let k_half = k_cols / 2;
    let n_groups = k_cols / 32;
    let n_words = n_rows / 8;

    let mut q_buf = [[0u8; 32]; 8];
    for nw in 0..n_words {
        let r_base = nw * 8;
        for g in 0..n_groups {
            let s_row_dst = g * dst_n_stride + dst_n_off + r_base;
            for j in 0..8usize {
                let r = r_base + j;
                let b_base = r * k_half + g * 16;
                // 8-bin magnitude histogram (sign-symmetric!) -> 56 FLOPs per 32 elements!
                let mut cnt = [0u32; 8];
                for p in 0..16usize {
                    let b = unsafe { *w_bytes.get_unchecked(b_base + p) };
                    cnt[(b & 0x07) as usize] += 1;
                    cnt[((b >> 4) & 0x07) as usize] += 1;
                }
                let mut best_m = 0usize;
                let mut best_err = f32::INFINITY;
                for m in 0..8usize {
                    let em = &tbl.err2_mag[m];
                    let err = (cnt[1] as f32) * em[1]
                        + (cnt[2] as f32) * em[2]
                        + (cnt[3] as f32) * em[3]
                        + (cnt[4] as f32) * em[4]
                        + (cnt[5] as f32) * em[5]
                        + (cnt[6] as f32) * em[6]
                        + (cnt[7] as f32) * em[7];
                    if err < best_err {
                        best_err = err;
                        best_m = m;
                    }
                }
                let sc_raw = unsafe { *e8m0.get_unchecked(*s_bytes.get_unchecked(r * n_groups + g) as usize) };
                unsafe {
                    *dst_scale.get_unchecked_mut(s_row_dst + j) =
                        bf16::from_f32(sc_raw * tbl.cands[best_m]).to_bits();
                }
                let qmap = &tbl.q_nib[best_m];
                let qrow = &mut q_buf[j];
                for p in 0..16usize {
                    let b = unsafe { *w_bytes.get_unchecked(b_base + p) };
                    qrow[2 * p] = unsafe { *qmap.get_unchecked((b & 0x0F) as usize) };
                    qrow[2 * p + 1] = unsafe { *qmap.get_unchecked(((b >> 4) & 0x0F) as usize) };
                }
            }
            // Pack 8 rows' nibbles LSB-first into one i32 word per k in [g*32 .. g*32+32)
            let k_base = g * 32;
            for kk in 0..32usize {
                let word: u32 = (q_buf[0][kk] as u32)
                    | ((q_buf[1][kk] as u32) << 4)
                    | ((q_buf[2][kk] as u32) << 8)
                    | ((q_buf[3][kk] as u32) << 12)
                    | ((q_buf[4][kk] as u32) << 16)
                    | ((q_buf[5][kk] as u32) << 20)
                    | ((q_buf[6][kk] as u32) << 24)
                    | ((q_buf[7][kk] as u32) << 28);
                unsafe {
                    *dst_packed.get_unchecked_mut((k_base + kk) * dst_nw_stride + dst_nw_off + nw) =
                        word as i32;
                }
            }
        }
    }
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

/// Cache-tiled strided 2D transpose with contiguous 32-element (32B/64B) cache-line writes!
/// Eliminates L1 set-aliasing (power-of-2 strides like 4096/5120/6144/8192/25600/32320) and scattered
/// 1B/2B writes into `PinnedBuf` (`aclrtMallocHost`), boosting fill throughput >10x!
#[inline]
fn transpose_2d_strided_into<T: Copy + Default>(
    src: &[T],
    rows: usize,
    cols: usize,
    src_stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    dst_col_off: usize,
) {
    const TILE: usize = 32;
    let mut tile = [[T::default(); TILE]; TILE];
    let mut r0 = 0;
    while r0 < rows {
        let r_len = (rows - r0).min(TILE);
        let mut c0 = 0;
        while c0 < cols {
            let c_len = (cols - c0).min(TILE);
            // 1. Gather transposed into L1-resident stack tile `tile[c][r]`
            for r in 0..r_len {
                let s_row = (r0 + r) * src_stride + c0;
                for c in 0..c_len {
                    unsafe {
                        *tile.get_unchecked_mut(c).get_unchecked_mut(r) = *src.get_unchecked(s_row + c);
                    }
                }
            }
            // 2. Contiguous 32-element burst store per output row (zero scattered writes to PinnedBuf!)
            let d_col = dst_col_off + r0;
            for c in 0..c_len {
                let d_off = (c0 + c) * dst_stride + d_col;
                dst[d_off..d_off + r_len].copy_from_slice(&tile[c][..r_len]);
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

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

/// Parallel cache-tiled strided transpose `[rows, cols]` -> `[cols, dst_stride]` across `rayon`.
/// Parallelizes over DISJOINT contiguous source row bands (`R_BLOCK = 128`) with a 32×32 stack tile
/// for contiguous cache-line stores into `PinnedBuf` — eliminates multi-thread Linux `mmap_lock`
/// page-fault contention and hardware-prefetch thrashing (27.8× faster on fresh mmap shards!).
fn transpose_2d_par_strided<T: Copy + Default + Send + Sync>(
    src: &[T],
    rows: usize,
    cols: usize,
    src_stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    dst_col_off: usize,
) {
    assert!(dst_col_off + rows <= dst_stride);
    assert!(rows == 0 || (rows - 1) * src_stride + cols <= src.len());
    assert!(cols == 0 || (cols - 1) * dst_stride + dst_col_off + rows <= dst.len());
    if rows * cols < 262_144 || rows < 128 {
        transpose_2d_strided_into(src, rows, cols, src_stride, dst, dst_stride, dst_col_off);
        return;
    }
    use rayon::prelude::*;
    const R_BLOCK: usize = 128;
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    let n_blocks = rows.div_ceil(R_BLOCK);
    (0..n_blocks).into_par_iter().for_each(|bi| {
        let r_start = bi * R_BLOCK;
        let r_rows = (rows - r_start).min(R_BLOCK);
        let d_base = dst_ptr.as_ptr();
        const TILE: usize = 32;
        let mut tile = [[T::default(); TILE]; TILE];
        let mut r0 = 0;
        while r0 < r_rows {
            let r_len = (r_rows - r0).min(TILE);
            let mut c0 = 0;
            while c0 < cols {
                let c_len = (cols - c0).min(TILE);
                for r in 0..r_len {
                    let s_row = (r_start + r0 + r) * src_stride + c0;
                    for c in 0..c_len {
                        unsafe {
                            *tile.get_unchecked_mut(c).get_unchecked_mut(r) =
                                *src.get_unchecked(s_row + c);
                        }
                    }
                }
                let d_col = dst_col_off + r_start + r0;
                for c in 0..c_len {
                    let d_off = (c0 + c) * dst_stride + d_col;
                    unsafe {
                        ptr::copy_nonoverlapping(
                            tile.get_unchecked(c).as_ptr(),
                            d_base.add(d_off),
                            r_len,
                        );
                    }
                }
                c0 += TILE;
            }
            r0 += TILE;
        }
    });
}

#[inline]
fn transpose_2d_par_into<T: Copy + Default + Send + Sync>(src: &[T], rows: usize, cols: usize, dst: &mut [T]) {
    transpose_2d_par_strided(src, rows, cols, cols, dst, rows, 0);
}

#[inline]
fn transpose_2d_into<T: Copy + Default>(src: &[T], rows: usize, cols: usize, dst: &mut [T]) {
    transpose_2d_strided_into(src, rows, cols, cols, dst, rows, 0);
}

/// One slot in the double-buffered pinned host + HBM staging ring.
struct StagingSlot {
    dev_buf: DeviceBuf,
    pin_buf: PinnedBuf<u8>,
    ev: AclrtEvent,
    in_flight: bool,
}

impl StagingSlot {
    fn new(device_id: i32, dev_bytes: usize, pin_bytes: usize) -> Result<Self> {
        let mut ev: AclrtEvent = ptr::null_mut();
        check_acl(unsafe { aclrtCreateEvent(&mut ev) }, "aclrtCreateEvent(staging)")?;
        Ok(Self {
            dev_buf: DeviceBuf::alloc(device_id, dev_bytes)?,
            pin_buf: PinnedBuf::alloc_uninit(pin_bytes)?,
            ev,
            in_flight: false,
        })
    }

    #[inline]
    fn sync_if_needed(&mut self) -> Result<()> {
        if self.in_flight {
            check_acl(unsafe { aclrtSynchronizeEvent(self.ev) }, "aclrtSynchronizeEvent(staging)")?;
            self.in_flight = false;
        }
        Ok(())
    }

    #[inline]
    fn ensure_dev(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.dev_buf.bytes {
            self.sync_if_needed()?;
            let new_cap = bytes.next_power_of_two();
            self.dev_buf = DeviceBuf::alloc(self.dev_buf.device_id, new_cap)?;
        }
        Ok(())
    }

    #[inline]
    fn ensure_pin(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.pin_buf.len() {
            self.sync_if_needed()?;
            let new_cap = bytes.next_power_of_two();
            self.pin_buf = PinnedBuf::alloc_uninit(new_cap)?;
        }
        Ok(())
    }

    #[inline]
    fn mark_in_flight(&mut self, ctx: &DeviceCtx) -> Result<()> {
        check_acl(unsafe { aclrtRecordEvent(self.ev, ctx.stream) }, "aclrtRecordEvent(staging)")?;
        self.in_flight = true;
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

/// Convert an already-resident ND device pointer (`src_ptr`) on `ctx.stream` into `FRACTAL_NZ`!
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
    Ok(dst)
}

/// Double-buffered page-locked (`PinnedBuf`) + HBM staging ring (ADR-0004 #4):
/// Overlaps CPU transpose (slot B) with 21.7 GB/s async PCIe H2D + `aclnnNpuFormatCast` (slot A)
/// with ZERO heap `Vec` alloc/free storms and ZERO synchronous PCIe stalls!
struct StagingUploader {
    slots: [StagingSlot; 2],
    pack_table: Option<DeviceBuf>,
    fp8_table: Option<DeviceBuf>,
    cur: usize,
    prof_sync: f64,
    prof_fill: f64,
    prof_dma: f64,
    prof_cast: f64,
}

impl StagingUploader {
    fn new(device_id: i32, slot0_dev_bytes: usize, slot1_dev_bytes: usize, pin_bytes: usize) -> Result<Self> {
        Ok(Self {
            pack_table: None,
            fp8_table: None,
            slots: [
                StagingSlot::new(device_id, slot0_dev_bytes, pin_bytes)?,
                StagingSlot::new(device_id, slot1_dev_bytes, pin_bytes)?,
            ],
            cur: 0,
            prof_sync: 0.0,
            prof_fill: 0.0,
            prof_dma: 0.0,
            prof_cast: 0.0,
        })
    }

    fn reset_prof(&mut self) {
        self.prof_sync = 0.0;
        self.prof_fill = 0.0;
        self.prof_dma = 0.0;
        self.prof_cast = 0.0;
    }

    fn sync_all(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.slots[0].sync_if_needed()?;
        self.slots[1].sync_if_needed()?;
        self.prof_sync += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// Fill page-locked staging slot via `fill_fn` (zero `Vec` alloc!), DMA async at 21.7 GB/s,
    /// and launch `FRACTAL_NZ` conversion overlapped with the other slot!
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
        let t0 = std::time::Instant::now();
        slot.sync_if_needed()?;
        slot.ensure_pin(nbytes)?;
        slot.ensure_dev(nbytes)?;
        let t1 = std::time::Instant::now();
        let dst_typed = unsafe {
            std::slice::from_raw_parts_mut(slot.pin_buf.as_mut_slice().as_mut_ptr() as *mut T, n_elems)
        };
        fill_fn(dst_typed)?;
        let t2 = std::time::Instant::now();
        let src_bytes = &slot.pin_buf.as_slice()[..nbytes];
        slot.dev_buf.copy_from_host_async(src_bytes, ctx.stream)?;
        let t3 = std::time::Instant::now();
        let dst = format_cast_dev_ptr_to_nz(ctx, slot.dev_buf.ptr, shape, dtype, additional_dtype)?;
        slot.mark_in_flight(ctx)?;
        let t4 = std::time::Instant::now();
        self.prof_sync += t1.duration_since(t0).as_secs_f64();
        self.prof_fill += t2.duration_since(t1).as_secs_f64();
        self.prof_dma += t3.duration_since(t2).as_secs_f64();
        self.prof_cast += t4.duration_since(t3).as_secs_f64();
        Ok(dst)
    }

    /// Fill page-locked staging slot via `fill_fn` and DMA async into a newly allocated ND HBM `Tensor`
    /// (zero synchronous `aclrtMemcpy` stall mid-stream!).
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
        let t0 = std::time::Instant::now();
        slot.sync_if_needed()?;
        slot.ensure_pin(nbytes)?;
        let t1 = std::time::Instant::now();
        let dst_typed = unsafe {
            std::slice::from_raw_parts_mut(slot.pin_buf.as_mut_slice().as_mut_ptr() as *mut T, n_elems)
        };
        fill_fn(dst_typed)?;
        let t2 = std::time::Instant::now();
        let dst = Tensor::empty(ctx.device_id, shape, dtype)?;
        let src_bytes = &slot.pin_buf.as_slice()[..nbytes];
        dst.buf.copy_from_host_async(src_bytes, ctx.stream)?;
        slot.mark_in_flight(ctx)?;
        let t3 = std::time::Instant::now();
        self.prof_sync += t1.duration_since(t0).as_secs_f64();
        self.prof_fill += t2.duration_since(t1).as_secs_f64();
        self.prof_dma += t3.duration_since(t2).as_secs_f64();
        Ok(dst)
    }

    /// Async DMA variant for external page-locked (`PinnedBuf`) host buffers (e.g. ping-pong `RoutedHostScratch`).
    fn upload_to_nz_pinned<T>(
        &mut self,
        ctx: &mut DeviceCtx,
        shape: &[i64],
        dtype: DType,
        additional_dtype: DType,
        data: &[T],
    ) -> Result<Tensor> {
        let nbytes = std::mem::size_of_val(data);
        let idx = self.cur;
        self.cur ^= 1;
        let slot = &mut self.slots[idx];
        let t0 = std::time::Instant::now();
        slot.sync_if_needed()?;
        slot.ensure_dev(nbytes)?;
        let t1 = std::time::Instant::now();
        slot.dev_buf.copy_from_host_async(data, ctx.stream)?;
        let t2 = std::time::Instant::now();
        let dst = format_cast_dev_ptr_to_nz(ctx, slot.dev_buf.ptr, shape, dtype, additional_dtype)?;
        slot.mark_in_flight(ctx)?;
        let t3 = std::time::Instant::now();
        self.prof_sync += t1.duration_since(t0).as_secs_f64();
        self.prof_dma += t2.duration_since(t1).as_secs_f64();
        self.prof_cast += t3.duration_since(t2).as_secs_f64();
        Ok(dst)
    }
}

fn load_bf16_1d(store: &SafeTensorsStore, name: &str, ctx: &DeviceCtx, staging: &mut StagingUploader) -> Result<Tensor> {
    let (shape, n_elems, is_bf16) = store.with_tensor(name, |meta, _| {
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        let n: usize = meta.shape.iter().product();
        Ok((shape, n, meta.dtype == "BF16"))
    })?;
    if is_bf16 && n_elems * 2 >= 256 * 1024 * 1024 {
        // Huge 1.32 GB embeddings: zero-copy direct DMA straight from mmap (no 1.32 GB host copy!)
        staging.sync_all()?;
        store.with_tensor(name, |_meta, bytes| {
            let raw = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, n_elems) };
            Tensor::from_slice(ctx.device_id, &shape, DType::BF16, raw)
        })
    } else {
        staging.upload_nd_via_pinned::<u16, _>(ctx, &shape, DType::BF16, n_elems, |dst| {
            store.with_tensor(name, |meta, bytes| {
                if meta.dtype == "BF16" {
                    let raw = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, n_elems) };
                    dst.copy_from_slice(raw);
                } else {
                    let data = decode_bf16_slice(meta, bytes)?;
                    dst.copy_from_slice(&data);
                }
                Ok(())
            })
        })
    }
}

fn load_f32_tensor(store: &SafeTensorsStore, name: &str, ctx: &DeviceCtx, staging: &mut StagingUploader) -> Result<Tensor> {
    let (shape, n_elems) = store.with_tensor(name, |meta, _| {
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        let n: usize = meta.shape.iter().product();
        Ok((shape, n))
    })?;
    staging.upload_nd_via_pinned::<f32, _>(ctx, &shape, DType::F32, n_elems, |dst| {
        store.with_tensor(name, |meta, bytes| {
            if meta.dtype == "F32" {
                let raw = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n_elems) };
                dst.copy_from_slice(raw);
            } else {
                let data = decode_f32_slice(meta, bytes)?;
                dst.copy_from_slice(&data);
            }
            Ok(())
        })
    })
}

/// Load `[N, K]` BF16 checkpoint weight, optionally slice rows/cols, transpose directly into
/// double-buffered `PinnedBuf` (zero `Vec` alloc!), and upload as `FRACTAL_NZ`!
fn load_bf16_linear_nz(
    store: &SafeTensorsStore,
    name: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    row_slice: Option<(usize, usize)>,
    col_slice: Option<(usize, usize)>,
) -> Result<Tensor> {
    let (n_full, k_full, r0, rn, c0, cn, is_bf16) = store.with_tensor(name, |meta, _| {
        if meta.shape.len() != 2 {
            bail!("{name}: expected 2D tensor, got {:?}", meta.shape);
        }
        let nf = meta.shape[0];
        let kf = meta.shape[1];
        let (r0, rn) = row_slice.unwrap_or((0, nf));
        let (c0, cn) = col_slice.unwrap_or((0, kf));
        Ok((nf, kf, r0, rn, c0, cn, meta.dtype == "BF16"))
    })?;
    if is_bf16 && c0 == 0 && cn == k_full {
        let packed = store.with_tensor(name, |_, bytes| {
            anyhow::ensure!(r0 <= n_full && rn <= n_full - r0
                && n_full.checked_mul(cn).and_then(|v| v.checked_mul(2)) == Some(bytes.len()),
                "invalid BF16 slice {name}");
            let src = &bytes[r0 * cn * 2..(r0 + rn) * cn * 2];
            fp8_loader::transpose_bf16(ctx, staging, src, rn, cn)
        })?;
        if let Some(w) = packed {
            return Ok(w);
        }
    } else if let Some(nz) = fp8_bf16::try_load(store, name, (r0, rn), (c0, cn), 0, ctx, staging)? {
        return Ok(nz);
    }
    staging.upload_to_nz_via_pinned::<u16, _>(
        ctx,
        &[cn as i64, rn as i64],
        DType::BF16,
        DType::BF16,
        rn * cn,
        |dst| {
            store.with_tensor(name, |meta, bytes| {
                let start = r0 * k_full + c0;
                if meta.dtype == "BF16" {
                    let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, n_full * k_full) };
                    transpose_2d_par_strided(&src[start..], rn, cn, k_full, dst, rn, 0);
                } else if meta.dtype == "F8_E4M3" {
                    let s_name = scale_name_for_weight(name);
                    store.with_tensor(&s_name, |s_meta, s_bytes| {
                        let s_rows = s_meta.shape[0];
                        let s_cols = s_meta.shape[1];
                        let br = n_full / s_rows;
                        let bc = k_full / s_cols;
                        dequant_fp8_e8m0_to_bf16_transposed(
                            bytes, s_bytes, n_full, k_full, s_cols, br, bc, r0, rn, c0, cn, dst, rn, 0,
                        );
                        Ok(())
                    })?;
                } else if meta.dtype == "F32" {
                    // Row-parallel zero-alloc sliced F32 -> BF16 + tiled transpose (zero mmap_lock contention!)
                    use rayon::prelude::*;
                    let src_f32 = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n_full * k_full) };
                    let sub_f32 = &src_f32[start..];
                    assert!(rn == 0 || (rn - 1) * k_full + cn <= sub_f32.len());
                    assert!(cn * rn <= dst.len());
                    const R_BLOCK: usize = 128;
                    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
                    let n_blocks = rn.div_ceil(R_BLOCK);
                    (0..n_blocks).into_par_iter().for_each(|bi| {
                        let r_start = bi * R_BLOCK;
                        let r_rows = (rn - r_start).min(R_BLOCK);
                        let d_base = dst_ptr.as_ptr();
                        const TILE: usize = 32;
                        let mut tile = [[0u16; TILE]; TILE];
                        let mut rr = 0;
                        while rr < r_rows {
                            let r_len = (r_rows - rr).min(TILE);
                            let mut cc = 0;
                            while cc < cn {
                                let c_len = (cn - cc).min(TILE);
                                for r in 0..r_len {
                                    let s_row = (r_start + rr + r) * k_full + cc;
                                    for c in 0..c_len {
                                        let f = unsafe { *sub_f32.get_unchecked(s_row + c) };
                                        tile[c][r] = bf16::from_f32(f).to_bits();
                                    }
                                }
                                let d_col = r_start + rr;
                                for c in 0..c_len {
                                    let d_off = (cc + c) * rn + d_col;
                                    unsafe {
                                        ptr::copy_nonoverlapping(
                                            tile.get_unchecked(c).as_ptr(),
                                            d_base.add(d_off),
                                            r_len,
                                        );
                                    }
                                }
                                cc += TILE;
                            }
                            rr += TILE;
                        }
                    });
                } else {
                    let full_u16 = decode_bf16_slice(meta, bytes)?;
                    transpose_2d_par_strided(&full_u16[start..], rn, cn, k_full, dst, rn, 0);
                }
                Ok(())
            })
        },
    )
}

/// Load and column-merge two F32 linear weights `[N, K]` (`wkv` + `wgate`) -> `[K, 2*N]` F32 ND asynchronously.
fn load_f32_pair_linear_nd(
    store: &SafeTensorsStore,
    name_a: &str,
    name_b: &str,
    ctx: &DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<Tensor> {
    let (n, k) = store.with_tensor(name_a, |meta, _| Ok((meta.shape[0], meta.shape[1])))?;
    staging.upload_nd_via_pinned::<f32, _>(ctx, &[k as i64, (2 * n) as i64], DType::F32, 2 * n * k, |dst| {
        store.with_tensor(name_a, |meta, bytes| {
            let a = decode_f32_slice(meta, bytes)?;
            transpose_2d_par_strided(&a, n, k, k, dst, 2 * n, 0);
            Ok(())
        })?;
        store.with_tensor(name_b, |meta, bytes| {
            if meta.shape[0] != n || meta.shape[1] != k {
                bail!("{name_b}: shape mismatch {:?} vs [{n}, {k}]", meta.shape);
            }
            let b = decode_f32_slice(meta, bytes)?;
            transpose_2d_par_strided(&b, n, k, k, dst, 2 * n, n);
            Ok(())
        })
    })
}

/// Load W8A8_DYNAMIC linear (`weight: I8 [N, K]` + `weight_scale: F32 [N, 1]`, OR native `1214`
/// `weight: F8_E4M3 [N, K]` + `scale: F8_E8M0 [N/32, K/32]` converted on-the-fly to per-channel W8A8),
/// transposed in parallel directly into double-buffered `PinnedBuf`!
fn load_w8a8_linear(
    store: &SafeTensorsStore,
    prefix: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    row_slice: Option<(usize, usize)>,
) -> Result<W8A8Linear> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.weight_scale");

    let (n_full, k_full, r0, rn, is_fp8) = store.with_tensor(&w_name, |meta, _| {
        if (meta.dtype != "I8" && meta.dtype != "F8_E4M3") || meta.shape.len() != 2 {
            bail!("{w_name}: expected I8 or F8_E4M3 2D, got {} {:?}", meta.dtype, meta.shape);
        }
        let nf = meta.shape[0];
        let kf = meta.shape[1];
        let (r0, rn) = row_slice.unwrap_or((0, nf));
        Ok((nf, kf, r0, rn, meta.dtype == "F8_E4M3"))
    })?;

    if is_fp8 {
        let slice = fp8_loader::Slice { prefixes: &[prefix], n_start: r0, n: rn, k_start: 0, k: k_full };
        if let Some(linear) = slice.try_load(store, ctx, staging, Some(e8m0_lut()))? {
            return Ok(linear);
        }
        let fp8_s_name = format!("{prefix}.scale");
        let (q_i8, q_sc) = store.with_tensor(&w_name, |_wm, w_bytes| {
            store.with_tensor(&fp8_s_name, |sm, s_bytes| {
                let s_rows = sm.shape[0];
                let s_cols = sm.shape[1];
                let br = n_full / s_rows;
                let bc = k_full / s_cols;
                Ok(dequant_fp8_e8m0_to_w8a8(w_bytes, s_bytes, k_full, s_cols, br, bc, r0, rn))
            })
        })?;
        let weight_nz = staging.upload_to_nz_via_pinned::<i8, _>(
            ctx,
            &[k_full as i64, rn as i64],
            DType::I8,
            DType::I8,
            rn * k_full,
            |dst| {
                transpose_2d_par_into(&q_i8, rn, k_full, dst);
                Ok(())
            },
        )?;
        let weight_scale = staging.upload_nd_via_pinned::<f32, _>(ctx, &[rn as i64], DType::F32, rn, |dst| {
            dst.copy_from_slice(&q_sc);
            Ok(())
        })?;
        return Ok(W8A8Linear {
            weight_nz,
            weight_scale,
        });
    }

    let weight_nz = staging.upload_to_nz_via_pinned::<i8, _>(
        ctx,
        &[k_full as i64, rn as i64],
        DType::I8,
        DType::I8,
        rn * k_full,
        |dst| {
            store.with_tensor(&w_name, |_meta, bytes| {
                let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n_full * k_full) };
                let sub = &src[r0 * k_full..(r0 + rn) * k_full];
                transpose_2d_par_into(sub, rn, k_full, dst);
                Ok(())
            })
        },
    )?;

    let weight_scale = staging.upload_nd_via_pinned::<f32, _>(ctx, &[rn as i64], DType::F32, rn, |dst| {
        store.with_tensor(&s_name, |meta, bytes| {
            let full = decode_f32_slice(meta, bytes)?;
            dst.copy_from_slice(&full[r0..r0 + rn]);
            Ok(())
        })
    })?;

    Ok(W8A8Linear {
        weight_nz,
        weight_scale,
    })
}

/// Load fused W8A8 shared_experts (`w1` + `w3` concatenated along N -> `[K=5120, 4608]`, and `w2` `[2304, 5120]`).
/// Supports both `I8 + weight_scale` (`1017-w4a8`) and `F8_E4M3 + scale` (`1214`).
fn load_w8a8_shared_experts(
    store: &SafeTensorsStore,
    prefix: &str,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<SharedExpertsWeights> {
    let (k, n_half, is_fp8) = store.with_tensor(&format!("{prefix}.w1.weight"), |meta, _| {
        Ok((meta.shape[1], meta.shape[0], meta.dtype == "F8_E4M3"))
    })?;
    let n_full = n_half * 2;
    let w13_device = if is_fp8 {
        let slice = fp8_loader::Slice {
            prefixes: &[&format!("{prefix}.w1"), &format!("{prefix}.w3")],
            n_start: 0, n: n_half, k_start: 0, k,
        };
        slice.try_load(store, ctx, staging, Some(e8m0_lut()))?
    } else {
        None
    };
    let (w13_nz, w13_scale) = if let Some(linear) = w13_device {
        (linear.weight_nz, linear.weight_scale)
    } else if is_fp8 {
        let (q1, s1) = store.with_tensor(&format!("{prefix}.w1.weight"), |_wm, wb| {
            store.with_tensor(&format!("{prefix}.w1.scale"), |sm, sb| {
                Ok(dequant_fp8_e8m0_to_w8a8(wb, sb, k, sm.shape[1], n_half / sm.shape[0], k / sm.shape[1], 0, n_half))
            })
        })?;
        let (q3, s3) = store.with_tensor(&format!("{prefix}.w3.weight"), |_wm, wb| {
            store.with_tensor(&format!("{prefix}.w3.scale"), |sm, sb| {
                Ok(dequant_fp8_e8m0_to_w8a8(wb, sb, k, sm.shape[1], n_half / sm.shape[0], k / sm.shape[1], 0, n_half))
            })
        })?;
        let w13_nz = staging.upload_to_nz_via_pinned::<i8, _>(
            ctx,
            &[k as i64, n_full as i64],
            DType::I8,
            DType::I8,
            k * n_full,
            |dst| {
                transpose_2d_par_strided(&q1, n_half, k, k, dst, n_full, 0);
                transpose_2d_par_strided(&q3, n_half, k, k, dst, n_full, n_half);
                Ok(())
            },
        )?;
        let w13_scale = staging.upload_nd_via_pinned::<f32, _>(ctx, &[n_full as i64], DType::F32, n_full, |dst| {
            dst[..n_half].copy_from_slice(&s1);
            dst[n_half..].copy_from_slice(&s3);
            Ok(())
        })?;
        (w13_nz, w13_scale)
    } else {
        let w13_nz = staging.upload_to_nz_via_pinned::<i8, _>(
            ctx,
            &[k as i64, n_full as i64],
            DType::I8,
            DType::I8,
            k * n_full,
            |dst| {
                store.with_tensor(&format!("{prefix}.w1.weight"), |_meta, bytes| {
                    let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n_half * k) };
                    transpose_2d_par_strided(src, n_half, k, k, dst, n_full, 0);
                    Ok(())
                })?;
                store.with_tensor(&format!("{prefix}.w3.weight"), |_meta, bytes| {
                    let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, n_half * k) };
                    transpose_2d_par_strided(src, n_half, k, k, dst, n_full, n_half);
                    Ok(())
                })
            },
        )?;
        let w13_scale = staging.upload_nd_via_pinned::<f32, _>(ctx, &[n_full as i64], DType::F32, n_full, |dst| {
            store.with_tensor(&format!("{prefix}.w1.weight_scale"), |m, b| {
                let s1 = decode_f32_slice(m, b)?;
                dst[..n_half].copy_from_slice(&s1[..n_half]);
                Ok(())
            })?;
            store.with_tensor(&format!("{prefix}.w3.weight_scale"), |m, b| {
                let s3 = decode_f32_slice(m, b)?;
                dst[n_half..].copy_from_slice(&s3[..n_half]);
                Ok(())
            })
        })?;
        (w13_nz, w13_scale)
    };

    let w2 = load_w8a8_linear(store, &format!("{prefix}.w2"), ctx, staging, None)?;

    Ok(SharedExpertsWeights {
        w13: W8A8Linear {
            weight_nz: w13_nz,
            weight_scale: w13_scale,
        },
        w2,
    })
}

/// Reusable per-rank ALL-PINNED host scratch buffer shared across BOTH 40-layer routed experts
/// (`1017-w4a8` W4A8 or `1214` W4A16Group32) AND 3-layer BF16 DSpark routed experts
/// (one allocation + one free, 100% async DMA!).
struct RoutedHostScratch {
    device_id: i32,
    w13_raw: PinnedBuf<u8>,
    w13_scale: PinnedBuf<i64>,
    w13_bias: PinnedBuf<f32>,
    w2_raw: PinnedBuf<u8>,
    w2_scale: PinnedBuf<i64>,
    w2_bias: PinnedBuf<f32>,
    w13_scale_g32: Option<PinnedBuf<u16>>,
    w2_scale_g32: Option<PinnedBuf<u16>>,
    done_ev: AclrtEvent,
    in_flight: bool,
}

impl RoutedHostScratch {
    fn new(
        device_id: i32,
        n_local: usize,
        hidden_size: usize,
        inter_size: usize,
        min_w13_bytes: usize,
        min_w2_bytes: usize,
        is_w4a16: bool,
    ) -> Result<Self> {
        let n13_packed = inter_size;
        let n13_full = 2 * inter_size;
        let n2_packed = hidden_size / 2;
        let w13_bytes = (n_local * hidden_size * n13_packed).max(min_w13_bytes);
        let w2_bytes = (n_local * inter_size * n2_packed).max(min_w2_bytes);
        let (w13_sc_len, w2_sc_len, w13_scale_g32, w2_scale_g32) = if is_w4a16 {
            (
                1,
                1,
                Some(PinnedBuf::alloc_uninit(n_local * (hidden_size / 32) * n13_full)?),
                Some(PinnedBuf::alloc_uninit(n_local * (inter_size / 32) * hidden_size)?),
            )
        } else {
            (n_local * n13_full, n_local * hidden_size, None, None)
        };
        let mut done_ev: AclrtEvent = ptr::null_mut();
        check_acl(unsafe { aclrtCreateEvent(&mut done_ev) }, "aclrtCreateEvent(routed)")?;
        Ok(Self {
            device_id,
            w13_raw: PinnedBuf::alloc_uninit(w13_bytes)?,
            w13_scale: PinnedBuf::alloc_uninit(w13_sc_len)?,
            w13_bias: PinnedBuf::alloc_uninit(w13_sc_len)?,
            w2_raw: PinnedBuf::alloc_uninit(w2_bytes)?,
            w2_scale: PinnedBuf::alloc_uninit(w2_sc_len)?,
            w2_bias: PinnedBuf::alloc_uninit(w2_sc_len)?,
            w13_scale_g32,
            w2_scale_g32,
            done_ev,
            in_flight: false,
        })
    }

    #[inline]
    fn w13_i8(&self, n_elems: usize) -> &[i8] {
        assert!(n_elems <= self.w13_raw.len());
        unsafe { std::slice::from_raw_parts(self.w13_raw.as_slice().as_ptr() as *const i8, n_elems) }
    }

    #[inline]
    fn w2_i8(&self, n_elems: usize) -> &[i8] {
        assert!(n_elems <= self.w2_raw.len());
        unsafe { std::slice::from_raw_parts(self.w2_raw.as_slice().as_ptr() as *const i8, n_elems) }
    }

    #[inline]
    fn w13_i32(&self, n_elems: usize) -> &[i32] {
        assert!(n_elems * 4 <= self.w13_raw.len());
        unsafe { std::slice::from_raw_parts(self.w13_raw.as_slice().as_ptr() as *const i32, n_elems) }
    }

    #[inline]
    fn w2_i32(&self, n_elems: usize) -> &[i32] {
        assert!(n_elems * 4 <= self.w2_raw.len());
        unsafe { std::slice::from_raw_parts(self.w2_raw.as_slice().as_ptr() as *const i32, n_elems) }
    }

    #[inline]
    fn w13_u16(&self, n_elems: usize) -> &[u16] {
        assert!(n_elems * 2 <= self.w13_raw.len());
        unsafe { std::slice::from_raw_parts(self.w13_raw.as_slice().as_ptr() as *const u16, n_elems) }
    }

    #[inline]
    fn w2_u16(&self, n_elems: usize) -> &[u16] {
        assert!(n_elems * 2 <= self.w2_raw.len());
        unsafe { std::slice::from_raw_parts(self.w2_raw.as_slice().as_ptr() as *const u16, n_elems) }
    }

    fn sync_if_needed(&mut self) -> Result<()> {
        if self.in_flight {
            check_acl(unsafe { aclrtSynchronizeEvent(self.done_ev) }, "aclrtSynchronizeEvent(routed)")?;
            self.in_flight = false;
        }
        Ok(())
    }

    fn mark_in_flight(&mut self, ctx: &DeviceCtx) -> Result<()> {
        check_acl(unsafe { aclrtRecordEvent(self.done_ev, ctx.stream) }, "aclrtRecordEvent(routed)")?;
        self.in_flight = true;
        Ok(())
    }
}

impl Drop for RoutedHostScratch {
    fn drop(&mut self) {
        let _ = unsafe { aclrtSetDevice(self.device_id) };
        if !self.done_ev.is_null() {
            let _ = unsafe { aclrtDestroyEvent(self.done_ev) };
        }
    }
}

#[inline]
fn f32_to_cann_scale_i64(v: f32) -> i64 {
    v.to_bits() as i64
}

/// Load `n_local` W4A8_DYNAMIC routed experts (`e_start..e_start+n_local`) for one layer onto one NPU.
#[allow(clippy::too_many_arguments)]
fn load_w4a8_routed_experts(
    store: &SafeTensorsStore,
    shards: &std::collections::HashMap<String, std::sync::Arc<crate::safetensors::MmapShard>>,
    layer_idx: usize,
    e_start: usize,
    n_local: usize,
    hidden_size: usize,
    inter_size: usize,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    scratch: &mut RoutedHostScratch,
) -> Result<W4A8GroupedExperts> {
    let n13_packed = inter_size;
    let n13_half = inter_size / 2;
    let n13_full = 2 * inter_size;
    let n2_packed = hidden_size / 2;

    use rayon::prelude::*;
    let w13_stride = hidden_size * n13_packed;
    let w2_stride = inter_size * n2_packed;

    let get_tensor = |name: &str| -> Result<(&TensorMeta, &[u8])> {
        let fname = store.shard_file_of(name)?;
        let sh = shards
            .get(fname)
            .ok_or_else(|| anyhow::anyhow!("Shard '{fname}' missing from snapshot"))?;
        sh.get_bytes(name)
    };

    // Ensure THIS ping-pong scratch's previous layer (layer i-2) async DMA has completed before overwriting!
    scratch.sync_if_needed()?;

    // Parallelize across all 48 local experts with ZERO locks, ZERO Vec allocs, ZERO mmap/munmap!
    let w13_total = n_local * w13_stride;
    let w2_total = n_local * w2_stride;
    let w13_slice = unsafe {
        std::slice::from_raw_parts_mut(scratch.w13_raw.as_mut_slice().as_mut_ptr() as *mut i8, w13_total)
    };
    let w2_slice = unsafe {
        std::slice::from_raw_parts_mut(scratch.w2_raw.as_mut_slice().as_mut_ptr() as *mut i8, w2_total)
    };
    w13_slice
        .par_chunks_exact_mut(w13_stride)
        .zip(scratch.w13_scale.as_mut_slice().par_chunks_exact_mut(n13_full))
        .zip(scratch.w13_bias.as_mut_slice().par_chunks_exact_mut(n13_full))
        .zip(w2_slice.par_chunks_exact_mut(w2_stride))
        .zip(scratch.w2_scale.as_mut_slice().par_chunks_exact_mut(hidden_size))
        .zip(scratch.w2_bias.as_mut_slice().par_chunks_exact_mut(hidden_size))
        .enumerate()
        .try_for_each(|(local_e, (((((dst_w13, dst_s13), dst_b13), dst_w2), dst_s2), dst_b2))| -> Result<()> {
            let e = e_start + local_e;
            let base = format!("layers.{layer_idx}.ffn.experts.{e}");

            // Direct-from-mmap strided transpose of w1 (0..n13_half) and w3 (n13_half..n13_packed)!
            let (m1, b1_bytes) = get_tensor(&format!("{base}.w1.weight"))?;
            if m1.shape != [n13_half, hidden_size] || m1.dtype != "I8" {
                bail!("{base}.w1.weight unexpected: {} {:?}", m1.dtype, m1.shape);
            }
            let w1_src = unsafe { std::slice::from_raw_parts(b1_bytes.as_ptr() as *const i8, n13_half * hidden_size) };
            transpose_2d_strided_into(w1_src, n13_half, hidden_size, hidden_size, dst_w13, n13_packed, 0);

            let (m3, b3_bytes) = get_tensor(&format!("{base}.w3.weight"))?;
            if m3.shape != [n13_half, hidden_size] || m3.dtype != "I8" {
                bail!("{base}.w3.weight unexpected: {} {:?}", m3.dtype, m3.shape);
            }
            let w3_src = unsafe { std::slice::from_raw_parts(b3_bytes.as_ptr() as *const i8, n13_half * hidden_size) };
            transpose_2d_strided_into(w3_src, n13_half, hidden_size, hidden_size, dst_w13, n13_packed, n13_half);

            let copy_scale = |m: &TensorMeta, b: &[u8], dst: &mut [i64]| -> Result<()> {
                if m.dtype == "F32" {
                    let s = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, dst.len()) };
                    for (d, &v) in dst.iter_mut().zip(s.iter()) {
                        *d = f32_to_cann_scale_i64(v);
                    }
                } else {
                    let s = decode_f32_slice(m, b)?;
                    for (d, &v) in dst.iter_mut().zip(s.iter()) {
                        *d = f32_to_cann_scale_i64(v);
                    }
                }
                Ok(())
            };
            let copy_bias = |m: &TensorMeta, b: &[u8], dst: &mut [f32]| -> Result<()> {
                if m.dtype == "F32" {
                    let s = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, dst.len()) };
                    dst.copy_from_slice(s);
                } else {
                    let s = decode_f32_slice(m, b)?;
                    dst.copy_from_slice(&s[..dst.len()]);
                }
                Ok(())
            };

            let (ms1, bs1) = get_tensor(&format!("{base}.w1.weight_scale"))?;
            copy_scale(ms1, bs1, &mut dst_s13[..inter_size])?;
            let (ms3, bs3) = get_tensor(&format!("{base}.w3.weight_scale"))?;
            copy_scale(ms3, bs3, &mut dst_s13[inter_size..])?;

            let (mb1, bb1) = get_tensor(&format!("{base}.w1.scale_bias"))?;
            copy_bias(mb1, bb1, &mut dst_b13[..inter_size])?;
            let (mb3, bb3) = get_tensor(&format!("{base}.w3.scale_bias"))?;
            copy_bias(mb3, bb3, &mut dst_b13[inter_size..])?;

            let (m2, b2_bytes) = get_tensor(&format!("{base}.w2.weight"))?;
            if m2.shape != [n2_packed, inter_size] || m2.dtype != "I8" {
                bail!("{base}.w2.weight unexpected: {} {:?}", m2.dtype, m2.shape);
            }
            let w2_src = unsafe { std::slice::from_raw_parts(b2_bytes.as_ptr() as *const i8, n2_packed * inter_size) };
            transpose_2d_into(w2_src, n2_packed, inter_size, dst_w2);

            let (ms2, bs2) = get_tensor(&format!("{base}.w2.weight_scale"))?;
            copy_scale(ms2, bs2, dst_s2)?;

            let (mb2, bb2) = get_tensor(&format!("{base}.w2.scale_bias"))?;
            let cols = if mb2.shape.len() == 2 { mb2.shape[1] } else { 1 };
            if mb2.dtype == "F32" {
                let b2 = unsafe { std::slice::from_raw_parts(bb2.as_ptr() as *const f32, hidden_size * cols) };
                for r in 0..hidden_size {
                    let mut acc = 0.0f32;
                    let off = r * cols;
                    for c in 0..cols {
                        acc += b2[off + c];
                    }
                    dst_b2[r] = acc;
                }
            } else {
                let b2 = decode_f32_slice(mb2, bb2)?;
                for r in 0..hidden_size {
                    let mut acc = 0.0f32;
                    let off = r * cols;
                    for c in 0..cols {
                        acc += b2[off + c];
                    }
                    dst_b2[r] = acc;
                }
            }
            Ok(())
        })?;

    let w13_nz = staging.upload_to_nz_pinned(
        ctx,
        &[n_local as i64, hidden_size as i64, n13_packed as i64],
        DType::I8,
        DType::I8,
        scratch.w13_i8(w13_total),
    )?;
    let w13_scale_i64 = Tensor::empty(ctx.device_id, &[n_local as i64, n13_full as i64], DType::I64)?;
    w13_scale_i64.buf.copy_from_host_async(scratch.w13_scale.as_slice(), ctx.stream)?;
    let w13_scale_bias = Tensor::empty(ctx.device_id, &[n_local as i64, n13_full as i64], DType::F32)?;
    w13_scale_bias.buf.copy_from_host_async(scratch.w13_bias.as_slice(), ctx.stream)?;

    let w2_nz = staging.upload_to_nz_pinned(
        ctx,
        &[n_local as i64, inter_size as i64, n2_packed as i64],
        DType::I8,
        DType::I8,
        scratch.w2_i8(w2_total),
    )?;
    let w2_scale_i64 = Tensor::empty(ctx.device_id, &[n_local as i64, 1, hidden_size as i64], DType::I64)?;
    w2_scale_i64.buf.copy_from_host_async(scratch.w2_scale.as_slice(), ctx.stream)?;
    let w2_scale_bias = Tensor::empty(ctx.device_id, &[n_local as i64, hidden_size as i64], DType::F32)?;
    w2_scale_bias.buf.copy_from_host_async(scratch.w2_bias.as_slice(), ctx.stream)?;
    scratch.mark_in_flight(ctx)?;

    Ok(W4A8GroupedExperts {
        w13_nz,
        w13_scale_i64,
        w13_scale_bias,
        w2_nz,
        w2_scale_i64,
        w2_scale_bias,
    })
}

#[path = "../../ascend_kernels/fp8_loader.rs"]
mod fp8_loader;

#[path = "fp8_bf16.rs"]
mod fp8_bf16;

#[path = "../../ascend_kernels/expert_loader.rs"]
mod expert_loader;

fn expert_table() -> Vec<u32> {
    let mut lut = expert_loader::order();
    // Four base-64 counters per FP32 value. These sums are exact for
    // all 16 bytes of a group. Bin zero has no effect on the error.
    for half in 0..2 {
        for byte in 0..256 {
            let mut count = 0u32;
            for mag in [byte & 7, byte >> 4 & 7] {
                if mag > 0 && (mag - 1) / 4 == half {
                    count += 1 << (6 * ((mag - 1) % 4));
                }
            }
            lut.push((count as f32).to_bits());
        }
    }
    let t = mxfp4_to_int4_tables();
    lut.extend(t.err2_mag.iter().flatten().map(|x| x.to_bits()));
    // Compact four exponent bytes per input row, then transpose [64,4].
    lut.extend((0..256).map(|b| (b / 4 * 32 + b % 4) * 2));
    lut.extend((0..256).map(|b| (b / 64 + b % 64 * 4) * 2));
    for map in &t.q_nib {
        expert_loader::push_pairs(
            &mut lut,
            (0..256).map(|b| u16::from(map[b & 15]) | (u16::from(map[b >> 4]) << 8)),
        );
    }
    for &step in &t.cands {
        expert_loader::push_pairs(
            &mut lut,
            e8m0_lut()
                .iter()
                .map(|&s| bf16::from_f32(s * step).to_bits()),
        );
    }
    assert_eq!(lut.len(), 4160);
    lut
}

#[allow(clippy::too_many_arguments)]
fn pack_mx_experts(
    store: &SafeTensorsStore,
    prefix: &str,
    e_start: usize,
    count: usize,
    hidden: usize,
    inter: usize,
    ctx: &DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<W4A16GroupExperts> {
    let mut load = |names: &[&str], rows: usize, k: usize| {
        let shape = expert_loader::Projection {
            count,
            n: names.len() * rows,
            k,
            scale_kernel: None,
        };
        let weights = rows * (k / 2);
        let scales = rows * (k / 32);
        shape.load(staging, ctx, |i, values, exponents| {
            for (j, &name) in names.iter().enumerate() {
                let key = format!("{prefix}.ffn.experts.{}.{name}", e_start + i);
                store.with_tensor(&format!("{key}.weight"), |m, src| {
                    anyhow::ensure!(
                        m.dtype == "I8" && m.shape == [rows, k / 2] && src.len() == weights,
                        "invalid MXFP4 weight {key}"
                    );
                    values[j * weights..(j + 1) * weights].copy_from_slice(src);
                    Ok(())
                })?;
                store.with_tensor(&format!("{key}.scale"), |m, src| {
                    anyhow::ensure!(
                        m.shape == [rows, k / 32] && src.len() == scales,
                        "invalid E8M0 scale {key}"
                    );
                    exponents[j * scales..(j + 1) * scales].copy_from_slice(src);
                    Ok(())
                })?;
            }
            Ok(())
        })
    };
    let (w13_packed, w13_scale) = load(&["w1", "w3"], inter, hidden)?;
    let (w2_packed, w2_scale) = load(&["w2"], hidden, inter).inspect_err(|_| {
        // The first projection may still be queued on the same stream.
        let _ = ctx.sync();
    })?;
    Ok(W4A16GroupExperts {
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
    })
}

/// Load `n_local` native `1214` MXFP4 (`E2M1` + `F8_E8M0` group-32) routed experts for one layer onto one NPU,
/// repacking in parallel on CPU directly into pinned MSE-optimal Group-32 `INT4Pack` (`I32` ND) + `BF16` scales
/// for `aclnnGroupedMatmulV5` (zero `FormatCast`, 100% async ping-pong DMA!).
#[allow(clippy::too_many_arguments)]
fn load_w4a16_g32_routed_experts(
    store: &SafeTensorsStore,
    shards: &std::collections::HashMap<String, std::sync::Arc<MmapShard>>,
    layer_prefix: &str,
    e_start: usize,
    n_local: usize,
    hidden_size: usize,
    inter_size: usize,
    ctx: &mut DeviceCtx,
    scratch: &mut RoutedHostScratch,
) -> Result<W4A16GroupExperts> {
    use rayon::prelude::*;

    let n13_full = 2 * inter_size;
    let n13_words = n13_full / 8;
    let n13_half_words = inter_size / 8;
    let n2_words = hidden_size / 8;
    let g13 = hidden_size / 32;
    let g2 = inter_size / 32;

    let w13_w_stride = hidden_size * n13_words;
    let w13_s_stride = g13 * n13_full;
    let w2_w_stride = inter_size * n2_words;
    let w2_s_stride = g2 * hidden_size;

    let get_tensor = |name: &str| -> Result<(&TensorMeta, &[u8])> {
        let fname = store.shard_file_of(name)?;
        let sh = shards
            .get(fname)
            .ok_or_else(|| anyhow::anyhow!("Shard '{fname}' missing from snapshot"))?;
        sh.get_bytes(name)
    };

    scratch.sync_if_needed()?;

    let w13_total_words = n_local * w13_w_stride;
    let w2_total_words = n_local * w2_w_stride;
    let w13_total_scales = n_local * w13_s_stride;
    let w2_total_scales = n_local * w2_s_stride;
    let w13_words_slice = unsafe {
        std::slice::from_raw_parts_mut(scratch.w13_raw.as_mut_slice().as_mut_ptr() as *mut i32, w13_total_words)
    };
    let w2_words_slice = unsafe {
        std::slice::from_raw_parts_mut(scratch.w2_raw.as_mut_slice().as_mut_ptr() as *mut i32, w2_total_words)
    };
    let w13_scale_slice = &mut scratch
        .w13_scale_g32
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("RoutedHostScratch missing w13_scale_g32"))?
        .as_mut_slice()[..w13_total_scales];
    let w2_scale_slice = &mut scratch
        .w2_scale_g32
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("RoutedHostScratch missing w2_scale_g32"))?
        .as_mut_slice()[..w2_total_scales];

    w13_words_slice
        .par_chunks_exact_mut(w13_w_stride)
        .zip(w13_scale_slice.par_chunks_exact_mut(w13_s_stride))
        .zip(w2_words_slice.par_chunks_exact_mut(w2_w_stride))
        .zip(w2_scale_slice.par_chunks_exact_mut(w2_s_stride))
        .enumerate()
        .try_for_each(|(local_e, (((dst_w13, dst_s13), dst_w2), dst_s2))| -> Result<()> {
            let e = e_start + local_e;
            let base = format!("{layer_prefix}.ffn.experts.{e}");

            let (m1, b1) = get_tensor(&format!("{base}.w1.weight"))?;
            let (ms1, bs1) = get_tensor(&format!("{base}.w1.scale"))?;
            if m1.dtype != "I8" || m1.shape != [inter_size, hidden_size / 2] || ms1.shape != [inter_size, g13] {
                bail!("{base}.w1 unexpected: {} {:?} scale={:?}", m1.dtype, m1.shape, ms1.shape);
            }
            repack_mxfp4_to_int4_g32_transposed(
                b1,
                bs1,
                inter_size,
                hidden_size,
                dst_w13,
                n13_words,
                0,
                dst_s13,
                n13_full,
                0,
            );

            let (m3, b3) = get_tensor(&format!("{base}.w3.weight"))?;
            let (ms3, bs3) = get_tensor(&format!("{base}.w3.scale"))?;
            if m3.dtype != "I8" || m3.shape != [inter_size, hidden_size / 2] || ms3.shape != [inter_size, g13] {
                bail!("{base}.w3 unexpected: {} {:?} scale={:?}", m3.dtype, m3.shape, ms3.shape);
            }
            repack_mxfp4_to_int4_g32_transposed(
                b3,
                bs3,
                inter_size,
                hidden_size,
                dst_w13,
                n13_words,
                n13_half_words,
                dst_s13,
                n13_full,
                inter_size,
            );

            let (m2, b2) = get_tensor(&format!("{base}.w2.weight"))?;
            let (ms2, bs2) = get_tensor(&format!("{base}.w2.scale"))?;
            if m2.dtype != "I8" || m2.shape != [hidden_size, inter_size / 2] || ms2.shape != [hidden_size, g2] {
                bail!("{base}.w2 unexpected: {} {:?} scale={:?}", m2.dtype, m2.shape, ms2.shape);
            }
            repack_mxfp4_to_int4_g32_transposed(
                b2,
                bs2,
                hidden_size,
                inter_size,
                dst_w2,
                n2_words,
                0,
                dst_s2,
                hidden_size,
                0,
            );
            Ok(())
        })?;

    let w13_packed = Tensor::empty(
        ctx.device_id,
        &[n_local as i64, hidden_size as i64, n13_words as i64],
        DType::I32,
    )?;
    w13_packed.buf.copy_from_host_async(scratch.w13_i32(w13_total_words), ctx.stream)?;
    let w13_scale = Tensor::empty(
        ctx.device_id,
        &[n_local as i64, g13 as i64, n13_full as i64],
        DType::BF16,
    )?;
    w13_scale.buf.copy_from_host_async(
        &scratch.w13_scale_g32.as_ref().unwrap().as_slice()[..w13_total_scales],
        ctx.stream,
    )?;

    let w2_packed = Tensor::empty(
        ctx.device_id,
        &[n_local as i64, inter_size as i64, n2_words as i64],
        DType::I32,
    )?;
    w2_packed.buf.copy_from_host_async(scratch.w2_i32(w2_total_words), ctx.stream)?;
    let w2_scale = Tensor::empty(
        ctx.device_id,
        &[n_local as i64, g2 as i64, hidden_size as i64],
        DType::BF16,
    )?;
    w2_scale.buf.copy_from_host_async(
        &scratch.w2_scale_g32.as_ref().unwrap().as_slice()[..w2_total_scales],
        ctx.stream,
    )?;

    scratch.mark_in_flight(ctx)?;

    Ok(W4A16GroupExperts {
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
    })
}

fn load_mhc(store: &SafeTensorsStore, prefix: &str, ctx: &DeviceCtx, staging: &mut StagingUploader) -> Result<MhcWeights> {
    Ok(MhcWeights {
        fn_w: load_f32_tensor(store, &format!("{prefix}_fn"), ctx, staging)?,
        base: load_f32_tensor(store, &format!("{prefix}_base"), ctx, staging)?,
        scale: load_f32_tensor(store, &format!("{prefix}_scale"), ctx, staging)?,
    })
}

/// Transpose `wo_a` to TP-sharded `[n_local_groups, 4096, 1024]` BF16 ND,
/// then convert optional 2D NZ (`TP8`) or 2× 2D NZ (`TP4`) directly on-device (ZERO 2nd PCIe transfer!).
#[allow(clippy::too_many_arguments)]
fn load_wo_a(
    store: &SafeTensorsStore,
    name: &str,
    tp_rank: usize,
    tp_size: usize,
    o_groups: usize,
    o_lora_rank: usize,
    build_tp4_nz: bool,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
) -> Result<(Tensor, Option<Tensor>, Option<[Tensor; 2]>)> {
    let n_local_groups = o_groups / tp_size;
    let group_rows = n_local_groups * o_lora_rank;
    let row_start = tp_rank * group_rows;

    let group_hidden = store.with_tensor(name, |meta, _| Ok(meta.shape[1]))?;
    let total_elems = n_local_groups * group_hidden * o_lora_rank;

    let wo_a = if let Some(weight) = fp8_bf16::try_load(
        store, name, (row_start, group_rows), (0, group_hidden), o_lora_rank, ctx, staging,
    )? {
        weight
    } else {
        staging.upload_nd_via_pinned::<u16, _>(
            ctx,
            &[n_local_groups as i64, group_hidden as i64, o_lora_rank as i64],
            DType::BF16,
            total_elems,
            |out| {
                store.with_tensor(name, |meta, bytes| {
                    let k_group = meta.shape[1];
                    if meta.dtype == "BF16" {
                        let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, meta.shape[0] * k_group) };
                        for g in 0..n_local_groups {
                            let r_off = (row_start + g * o_lora_rank) * k_group;
                            let src_g = &src[r_off..r_off + o_lora_rank * k_group];
                            let dst_g = &mut out[g * k_group * o_lora_rank..(g + 1) * k_group * o_lora_rank];
                            transpose_2d_par_into(src_g, o_lora_rank, k_group, dst_g);
                        }
                    } else if meta.dtype == "F8_E4M3" {
                        let s_name = scale_name_for_weight(name);
                        let n_full = meta.shape[0];
                        store.with_tensor(&s_name, |s_meta, s_bytes| {
                            let br = n_full / s_meta.shape[0];
                            let bc = k_group / s_meta.shape[1];
                            for g in 0..n_local_groups {
                                let dst_g = &mut out[g * k_group * o_lora_rank..(g + 1) * k_group * o_lora_rank];
                                dequant_fp8_e8m0_to_bf16_transposed(
                                    bytes,
                                    s_bytes,
                                    n_full,
                                    k_group,
                                    s_meta.shape[1],
                                    br,
                                    bc,
                                    row_start + g * o_lora_rank,
                                    o_lora_rank,
                                    0,
                                    k_group,
                                    dst_g,
                                    o_lora_rank,
                                    0,
                                );
                            }
                            Ok(())
                        })?;
                    } else {
                        let full = decode_bf16_slice(meta, bytes)?;
                        for g in 0..n_local_groups {
                            let r_off = (row_start + g * o_lora_rank) * k_group;
                            let src_g = &full[r_off..r_off + o_lora_rank * k_group];
                            let dst_g = &mut out[g * k_group * o_lora_rank..(g + 1) * k_group * o_lora_rank];
                            transpose_2d_par_into(src_g, o_lora_rank, k_group, dst_g);
                        }
                    }
                    Ok(())
                })
            },
        )?
    };

    // On-device FormatCast straight from `wo_a` HBM (eliminates 2nd PCIe transfer across all 40 layers!)
    let wo_a_2d_nz = if n_local_groups == 1 {
        Some(format_cast_dev_ptr_to_nz(
            ctx,
            wo_a.buf.ptr,
            &[group_hidden as i64, o_lora_rank as i64],
            DType::BF16,
            DType::BF16,
        )?)
    } else {
        None
    };
    let wo_a_tp4_nz = if build_tp4_nz && n_local_groups == 2 {
        let half_bytes = group_hidden * o_lora_rank * 2;
        let p0 = wo_a.buf.ptr;
        let p1 = unsafe { (wo_a.buf.ptr as *mut u8).add(half_bytes) as *mut c_void };
        let w0 = format_cast_dev_ptr_to_nz(
            ctx,
            p0,
            &[group_hidden as i64, o_lora_rank as i64],
            DType::BF16,
            DType::BF16,
        )?;
        let w1 = format_cast_dev_ptr_to_nz(
            ctx,
            p1,
            &[group_hidden as i64, o_lora_rank as i64],
            DType::BF16,
            DType::BF16,
        )?;
        Some([w0, w1])
    } else {
        None
    };
    Ok((wo_a, wo_a_2d_nz, wo_a_tp4_nz))
}

#[allow(clippy::too_many_arguments)]
fn load_dspark(
    store: &SafeTensorsStore,
    shards: &std::collections::HashMap<String, std::sync::Arc<crate::safetensors::MmapShard>>,
    cfg: &ModelConfig,
    dspark_ep_rank: usize,
    tp_rank: usize,
    tp_size: usize,
    dspark_ep_size: usize,
    vocab_start: usize,
    vocab_len: usize,
    ctx: &mut DeviceCtx,
    staging: &mut StagingUploader,
    routed_scratches: &mut [RoutedHostScratch],
) -> Result<DsparkWeights> {
    let tc = &cfg.text_config;
    let embed = if store.contains("mtp.0.embed.weight") {
        Some(load_bf16_1d(store, "mtp.0.embed.weight", ctx, staging)?)
    } else {
        None
    };
    let main_proj_nz = load_bf16_linear_nz(store, "mtp.0.main_proj.weight", ctx, staging, None, None)?;
    let main_norm = load_bf16_1d(store, "mtp.0.main_norm.weight", ctx, staging)?;

    // Pack all 3 draft layers' wkv into one `[5120, 3*512]` BF16 NZ matrix directly in pinned staging
    let n_ctx_wkv = tc.num_nextn_predict_layers * tc.head_dim;
    let names: Vec<_> = (0..tc.num_nextn_predict_layers).map(|i| format!("mtp.{i}.attn.wkv")).collect();
    let prefixes: Vec<_> = names.iter().map(String::as_str).collect();
    let context_wkv_nz = if let Some(weight) = fp8_bf16::try_projections(
        store, &prefixes, (0, tc.head_dim), (0, tc.hidden_size), 0, ctx, staging,
    )? {
        weight
    } else {
        staging.upload_to_nz_via_pinned::<u16, _>(
            ctx,
            &[tc.hidden_size as i64, n_ctx_wkv as i64],
            DType::BF16,
            DType::BF16,
            tc.hidden_size * n_ctx_wkv,
            |dst| {
                for stage in 0..tc.num_nextn_predict_layers {
                    let w_name = format!("mtp.{stage}.attn.wkv.weight");
                    store.with_tensor(&w_name, |m, b| {
                        if m.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, tc.head_dim * tc.hidden_size) };
                            transpose_2d_par_strided(src, tc.head_dim, tc.hidden_size, tc.hidden_size, dst, n_ctx_wkv, stage * tc.head_dim);
                        } else if m.dtype == "F8_E4M3" {
                            let s_name = scale_name_for_weight(&w_name);
                            store.with_tensor(&s_name, |sm, sb| {
                                dequant_fp8_e8m0_to_bf16_transposed(
                                    b,
                                    sb,
                                    tc.head_dim,
                                    tc.hidden_size,
                                    sm.shape[1],
                                    tc.head_dim / sm.shape[0],
                                    tc.hidden_size / sm.shape[1],
                                    0,
                                    tc.head_dim,
                                    0,
                                    tc.hidden_size,
                                    dst,
                                    n_ctx_wkv,
                                    stage * tc.head_dim,
                                );
                                Ok(())
                            })?;
                        } else {
                            let v = decode_bf16_slice(m, b)?;
                            transpose_2d_par_strided(&v, tc.head_dim, tc.hidden_size, tc.hidden_size, dst, n_ctx_wkv, stage * tc.head_dim);
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            },
        )?
    };

    let local_heads = tc.num_attention_heads / tp_size;
    let head_start = tp_rank * local_heads;
    let q_out_per_tp = (tc.num_attention_heads * tc.head_dim) / tp_size;
    let wo_b_k_per_tp = (tc.o_groups * tc.o_lora_rank) / tp_size;

    let n_local_experts = tc.dspark_n_routed_experts / dspark_ep_size; // e.g. 128 / 8 = 16 (EP8), 128 / 16 = 8 (EP16)
    let e_start = dspark_ep_rank * n_local_experts;
    let n13_dspark = 2 * tc.moe_intermediate_size;
    let dspark_w13_elems = n_local_experts * tc.hidden_size * n13_dspark;
    let dspark_w2_elems = n_local_experts * tc.moe_intermediate_size * tc.hidden_size;

    let mut layers = Vec::with_capacity(tc.num_nextn_predict_layers);
    for stage in 0..tc.num_nextn_predict_layers {
        let p = format!("mtp.{stage}");
        let hc_attn = load_mhc(store, &format!("{p}.hc_attn"), ctx, staging)?;
        let hc_ffn = load_mhc(store, &format!("{p}.hc_ffn"), ctx, staging)?;
        let attn_norm = load_bf16_1d(store, &format!("{p}.attn_norm.weight"), ctx, staging)?;
        let ffn_norm = load_bf16_1d(store, &format!("{p}.ffn_norm.weight"), ctx, staging)?;
        let wq_a_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wq_a.weight"), ctx, staging, None, None)?;
        let q_norm = load_bf16_1d(store, &format!("{p}.attn.q_norm.weight"), ctx, staging)?;
        let wq_b_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.attn.wq_b.weight"),
            ctx,
            staging,
            Some((tp_rank * q_out_per_tp, q_out_per_tp)),
            None,
        )?;
        let wkv_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wkv.weight"), ctx, staging, None, None)?;
        let kv_norm = load_bf16_1d(store, &format!("{p}.attn.kv_norm.weight"), ctx, staging)?;
        let attn_sink = staging.upload_nd_via_pinned::<f32, _>(ctx, &[local_heads as i64], DType::F32, local_heads, |dst| {
            store.with_tensor(&format!("{p}.attn.attn_sink"), |m, b| {
                let full = decode_f32_slice(m, b)?;
                dst.copy_from_slice(&full[head_start..head_start + local_heads]);
                Ok(())
            })
        })?;
        let (wo_a, wo_a_2d_nz, _) = load_wo_a(
            store,
            &format!("{p}.attn.wo_a.weight"),
            tp_rank,
            tp_size,
            tc.o_groups,
            tc.o_lora_rank,
            false,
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
        let gate_bias = load_f32_tensor(store, &format!("{p}.ffn.gate.bias"), ctx, staging)?;

        // Convert both shared projections together to [5120, 4608] BF16 NZ.
        let n13 = 2 * tc.moe_intermediate_size;
        let shared_w13_nz = if let Some(weight) = fp8_bf16::try_projections(
            store, &[&format!("{p}.ffn.shared_experts.w1"), &format!("{p}.ffn.shared_experts.w3")],
            (0, tc.moe_intermediate_size), (0, tc.hidden_size), 0, ctx, staging,
        )? {
            weight
        } else {
            staging.upload_to_nz_via_pinned::<u16, _>(
                ctx,
                &[tc.hidden_size as i64, n13 as i64],
                DType::BF16,
                DType::BF16,
                tc.hidden_size * n13,
                |dst| {
                    let w1_name = format!("{p}.ffn.shared_experts.w1.weight");
                    store.with_tensor(&w1_name, |m, b| {
                        if m.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, tc.moe_intermediate_size * tc.hidden_size) };
                            transpose_2d_par_strided(src, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst, n13, 0);
                        } else if m.dtype == "F8_E4M3" {
                            let s_name = scale_name_for_weight(&w1_name);
                            store.with_tensor(&s_name, |sm, sb| {
                                dequant_fp8_e8m0_to_bf16_transposed(
                                    b,
                                    sb,
                                    tc.moe_intermediate_size,
                                    tc.hidden_size,
                                    sm.shape[1],
                                    tc.moe_intermediate_size / sm.shape[0],
                                    tc.hidden_size / sm.shape[1],
                                    0,
                                    tc.moe_intermediate_size,
                                    0,
                                    tc.hidden_size,
                                    dst,
                                    n13,
                                    0,
                                );
                                Ok(())
                            })?;
                        } else {
                            let v = decode_bf16_slice(m, b)?;
                            transpose_2d_par_strided(&v, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst, n13, 0);
                        }
                        Ok(())
                    })?;
                    let w3_name = format!("{p}.ffn.shared_experts.w3.weight");
                    store.with_tensor(&w3_name, |m, b| {
                        if m.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, tc.moe_intermediate_size * tc.hidden_size) };
                            transpose_2d_par_strided(src, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst, n13, tc.moe_intermediate_size);
                        } else if m.dtype == "F8_E4M3" {
                            let s_name = scale_name_for_weight(&w3_name);
                            store.with_tensor(&s_name, |sm, sb| {
                                dequant_fp8_e8m0_to_bf16_transposed(
                                    b,
                                    sb,
                                    tc.moe_intermediate_size,
                                    tc.hidden_size,
                                    sm.shape[1],
                                    tc.moe_intermediate_size / sm.shape[0],
                                    tc.hidden_size / sm.shape[1],
                                    0,
                                    tc.moe_intermediate_size,
                                    0,
                                    tc.hidden_size,
                                    dst,
                                    n13,
                                    tc.moe_intermediate_size,
                                );
                                Ok(())
                            })?;
                        } else {
                            let v = decode_bf16_slice(m, b)?;
                            transpose_2d_par_strided(&v, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst, n13, tc.moe_intermediate_size);
                        }
                        Ok(())
                    })
                },
            )?
        };
        let shared_w2_nz = load_bf16_linear_nz(
            store,
            &format!("{p}.ffn.shared_experts.w2.weight"),
            ctx,
            staging,
            None,
            None,
        )?;

        // DSpark routed experts (16 local experts):
        // - Native `1214` (`I8` MXFP4 + `.scale`): keep compact Group-32 W4A16 (`aclnnGroupedMatmulV5`), saving 2.27 GiB/card HBM!
        // - `1017-w4a8` (`BF16`): BF16 NZ via ping-pong `routed_scratches` PinnedBuf.
        let is_mxfp4_dspark = store.contains(&format!("{p}.ffn.experts.{e_start}.w1.scale"));
        let routed_experts = if is_mxfp4_dspark && routed_scratches.is_empty() {
            DsparkRoutedExperts::W4A16Group32(pack_mx_experts(
                store, &p, e_start, n_local_experts, tc.hidden_size,
                tc.moe_intermediate_size, ctx, staging,
            )?)
        } else if is_mxfp4_dspark {
            DsparkRoutedExperts::W4A16Group32(load_w4a16_g32_routed_experts(
                store,
                shards,
                &p,
                e_start,
                n_local_experts,
                tc.hidden_size,
                tc.moe_intermediate_size,
                ctx,
                &mut routed_scratches[stage & 1],
            )?)
        } else {
            let scratch = routed_scratches.get_mut(stage & 1).context("missing DSpark host buffers")?;
            scratch.sync_if_needed()?;
            {
                use rayon::prelude::*;
                let w13_stride = tc.hidden_size * n13;
                let w2_stride = tc.moe_intermediate_size * tc.hidden_size;
                let w13_buf = unsafe {
                    std::slice::from_raw_parts_mut(scratch.w13_raw.as_mut_slice().as_mut_ptr() as *mut u16, dspark_w13_elems)
                };
                let w2_buf = unsafe {
                    std::slice::from_raw_parts_mut(scratch.w2_raw.as_mut_slice().as_mut_ptr() as *mut u16, dspark_w2_elems)
                };
                w13_buf
                    .par_chunks_exact_mut(w13_stride)
                    .zip(w2_buf.par_chunks_exact_mut(w2_stride))
                    .enumerate()
                    .try_for_each(|(le, (dst_w13, dst_w2))| -> Result<()> {
                        let e = e_start + le;
                        let ep = format!("{p}.ffn.experts.{e}");
                        let fetch = |name: &str| -> Result<(&TensorMeta, &[u8])> {
                            let fname = store.shard_file_of(name)?;
                            shards.get(fname).ok_or_else(|| anyhow::anyhow!("missing shard {fname}"))?.get_bytes(name)
                        };
                        let (m1, b1) = fetch(&format!("{ep}.w1.weight"))?;
                        if m1.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b1.as_ptr() as *const u16, tc.moe_intermediate_size * tc.hidden_size) };
                            transpose_2d_strided_into(src, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst_w13, n13, 0);
                        } else {
                            let v = decode_bf16_slice(m1, b1)?;
                            transpose_2d_strided_into(&v, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst_w13, n13, 0);
                        }
                        let (m3, b3) = fetch(&format!("{ep}.w3.weight"))?;
                        if m3.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b3.as_ptr() as *const u16, tc.moe_intermediate_size * tc.hidden_size) };
                            transpose_2d_strided_into(src, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst_w13, n13, tc.moe_intermediate_size);
                        } else {
                            let v = decode_bf16_slice(m3, b3)?;
                            transpose_2d_strided_into(&v, tc.moe_intermediate_size, tc.hidden_size, tc.hidden_size, dst_w13, n13, tc.moe_intermediate_size);
                        }
                        let (m2, b2) = fetch(&format!("{ep}.w2.weight"))?;
                        if m2.dtype == "BF16" {
                            let src = unsafe { std::slice::from_raw_parts(b2.as_ptr() as *const u16, tc.hidden_size * tc.moe_intermediate_size) };
                            transpose_2d_into(src, tc.hidden_size, tc.moe_intermediate_size, dst_w2);
                        } else {
                            let v = decode_bf16_slice(m2, b2)?;
                            transpose_2d_into(&v, tc.hidden_size, tc.moe_intermediate_size, dst_w2);
                        }
                        Ok(())
                    })?;
            }
            let experts_w13_nz = staging.upload_to_nz_pinned(
                ctx,
                &[n_local_experts as i64, tc.hidden_size as i64, n13 as i64],
                DType::BF16,
                DType::BF16,
                scratch.w13_u16(dspark_w13_elems),
            )?;
            let experts_w2_nz = staging.upload_to_nz_pinned(
                ctx,
                &[n_local_experts as i64, tc.moe_intermediate_size as i64, tc.hidden_size as i64],
                DType::BF16,
                DType::BF16,
                scratch.w2_u16(dspark_w2_elems),
            )?;
            scratch.mark_in_flight(ctx)?;
            DsparkRoutedExperts::Bf16Nz {
                w13_nz: experts_w13_nz,
                w2_nz: experts_w2_nz,
            }
        };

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
            routed_experts,
        });
    }

    let last = tc.num_nextn_predict_layers - 1;
    let norm = load_bf16_1d(store, &format!("mtp.{last}.norm.weight"), ctx, staging)?;
    let head_nz = if store.contains(&format!("mtp.{last}.head.weight")) {
        Some(load_bf16_linear_nz(
            store,
            &format!("mtp.{last}.head.weight"),
            ctx,
            staging,
            Some((vocab_start, vocab_len)),
            None,
        )?)
    } else {
        None
    };
    let markov_embed = load_bf16_1d(store, &format!("mtp.{last}.markov_head.embed.weight"), ctx, staging)?;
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
        Ok(v)
    })?;
    let confidence_w = staging.upload_nd_via_pinned::<u16, _>(
        ctx,
        &[confidence_w.len() as i64, 1],
        DType::BF16,
        confidence_w.len(),
        |dst| {
            dst.copy_from_slice(&confidence_w);
            Ok(())
        },
    )?;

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

/// Load all weights for one NPU rank (`global_rank` in `0..plan.world_size()`) into its HBM.
/// Designed to run across `plan.local_npus` parallel OS threads (16 MiB stack each), sharing one zero-copy `SafeTensorsStore`.
pub fn load_rank_weights(
    store: &SafeTensorsStore,
    cfg: &ModelConfig,
    engram_tables: &EngramTables,
    mode: ParallelPlan,
    global_rank: usize,
    load_mtp: bool,
    ctx: &mut DeviceCtx,
) -> Result<RankWeights> {
    ctx.set_current()?;
    let tc = &cfg.text_config;
    let tp_size = mode.tp_size();
    let tp_rank = mode.tp_rank_of(global_rank);
    let dp_rank = mode.dp_rank_of(global_rank);

    let prof = global_rank == 0 && std::env::var_os("DSV41_PROFILE_LOAD").is_some();
    let t_start = std::time::Instant::now();
    // Experts and vocabulary stripes use at most 64 MiB per transfer.
    // Larger legacy conversions and Engram can still grow a slot on demand.
    let slot_bytes = 64 * 1024 * 1024;
    let mut staging = StagingUploader::new(ctx.device_id, slot_bytes, slot_bytes, slot_bytes)?;
    if prof {
        eprintln!("[LOAD-PROF r0] StagingUploader::new: {:.2}s", t_start.elapsed().as_secs_f64());
    }
    let vocab_shard_len = tc.vocab_size / tp_size;
    let vocab_shard_start = tp_rank * vocab_shard_len;

    let embed = load_bf16_1d(store, "embed.weight", ctx, &mut staging)?;
    let norm = load_bf16_1d(store, "norm.weight", ctx, &mut staging)?;
    let head_nz = load_bf16_linear_nz(
        store,
        "head.weight",
        ctx,
        &mut staging,
        Some((vocab_shard_start, vocab_shard_len)),
        None,
    )?;
    if prof {
        eprintln!("[LOAD-PROF r0] embed+norm+head: {:.2}s", t_start.elapsed().as_secs_f64());
    }

    // Upload pre-transposed QuaRot block32 matrix (`rotation_block.T`) to NPU for `engram_gate`
    let quarot_t = if engram_tables.quarot_uniform {
        staging.upload_nd_via_pinned::<f32, _>(ctx, &[32, 32], DType::F32, 1024, |dst| {
            transpose_2d_into(&engram_tables.quarot_block, 32, 32, dst);
            Ok(())
        })?
    } else {
        let nb = tc.hidden_size / 32;
        staging.upload_nd_via_pinned::<f32, _>(ctx, &[nb as i64, 32, 32], DType::F32, nb * 1024, |dst| {
            for b in 0..nb {
                transpose_2d_into(
                    &engram_tables.quarot_block[b * 1024..(b + 1) * 1024],
                    32,
                    32,
                    &mut dst[b * 1024..(b + 1) * 1024],
                );
            }
            Ok(())
        })?
    };

    let roles = cfg.layer_roles();
    let local_heads = tc.num_attention_heads / tp_size;
    let head_start = tp_rank * local_heads;
    let q_out_per_tp = (tc.num_attention_heads * tc.head_dim) / tp_size;
    let wo_b_k_per_tp = (tc.o_groups * tc.o_lora_rank) / tp_size;

    let ep_size = mode.ep_size();
    let ep_rank = mode.ep_rank_of(global_rank);
    let n_local_experts = tc.n_routed_experts / ep_size;
    let e_start = ep_rank * n_local_experts;
    let dspark_ep_size = mode.dspark_ep_size();
    let dspark_ep_rank = mode.dspark_ep_rank_of(global_rank);

    // Detect routed expert checkpoint format: `1017-w4a8` (`weight_scale`) vs native `1214` (`scale` MXFP4)
    let is_w4a16_routed = !store.contains(&format!("layers.0.ffn.experts.{e_start}.w1.weight_scale"));

    // The tiled packer uses the existing dense loader slots. Only the
    // host converters need separate page-locked buffers for entire layers.
    let shards_snap = store.snapshot_shards();
    let ds_local = tc.dspark_n_routed_experts / dspark_ep_size;
    let ds_start = dspark_ep_rank * ds_local;
    let host_draft = load_mtp && (0..tc.num_nextn_predict_layers).any(|stage| {
        !store.contains(&format!("mtp.{stage}.ffn.experts.{ds_start}.w1.scale"))
    });
    let t_rs = std::time::Instant::now();
    let mut routed_scratches = Vec::new();
    if !is_w4a16_routed || host_draft || tc.hidden_size != 5120 || tc.moe_intermediate_size != 2304 {
        let bytes = if host_draft { ds_local * tc.hidden_size * tc.moe_intermediate_size * 2 } else { 0 };
        for _ in 0..2 {
            routed_scratches.push(RoutedHostScratch::new(
                ctx.device_id, n_local_experts, tc.hidden_size, tc.moe_intermediate_size,
                2 * bytes, bytes, is_w4a16_routed,
            )?);
        }
    }
    if prof {
        eprintln!("[LOAD-PROF r0] Routed host setup: {:.2}s", t_rs.elapsed().as_secs_f64());
    }

    let mut t_non_routed = 0.0f64;
    let mut t_routed = 0.0f64;
    let mut layers = Vec::with_capacity(tc.num_hidden_layers);
    for role in roles {
        let t_l0 = std::time::Instant::now();
        let i = role.layer_idx;
        let p = format!("layers.{i}");

        let hc_attn = load_mhc(store, &format!("{p}.hc_attn"), ctx, &mut staging)
            .with_context(|| format!("rank {global_rank} layer {i} hc_attn"))?;
        let hc_ffn = load_mhc(store, &format!("{p}.hc_ffn"), ctx, &mut staging)
            .with_context(|| format!("rank {global_rank} layer {i} hc_ffn"))?;
        let attn_norm = load_bf16_1d(store, &format!("{p}.attn_norm.weight"), ctx, &mut staging)?;
        let ffn_norm = load_bf16_1d(store, &format!("{p}.ffn_norm.weight"), ctx, &mut staging)?;

        let wq_a_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wq_a.weight"), ctx, &mut staging, None, None)?;
        let q_norm = load_bf16_1d(store, &format!("{p}.attn.q_norm.weight"), ctx, &mut staging)?;
        let wq_b = load_w8a8_linear(
            store,
            &format!("{p}.attn.wq_b"),
            ctx,
            &mut staging,
            Some((tp_rank * q_out_per_tp, q_out_per_tp)),
        )?;
        let wkv_nz = load_bf16_linear_nz(store, &format!("{p}.attn.wkv.weight"), ctx, &mut staging, None, None)?;
        let kv_norm = load_bf16_1d(store, &format!("{p}.attn.kv_norm.weight"), ctx, &mut staging)?;
        let attn_sink = staging.upload_nd_via_pinned::<f32, _>(ctx, &[local_heads as i64], DType::F32, local_heads, |dst| {
            store.with_tensor(&format!("{p}.attn.attn_sink"), |m, b| {
                let full = decode_f32_slice(m, b)?;
                dst.copy_from_slice(&full[head_start..head_start + local_heads]);
                Ok(())
            })
        })?;
        let (wo_a, wo_a_2d_nz, wo_a_tp4_nz) = load_wo_a(
            store,
            &format!("{p}.attn.wo_a.weight"),
            tp_rank,
            tp_size,
            tc.o_groups,
            tc.o_lora_rank,
            true,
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
                    ctx,
                    &mut staging,
                )?
            } else {
                load_bf16_linear_nz(store, &format!("{cp}.wkv.weight"), ctx, &mut staging, None, None)?
            };
            let c_norm = load_bf16_1d(store, &format!("{cp}.norm.weight"), ctx, &mut staging)?;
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
                    Some(load_bf16_1d(store, &format!("{ip}.k_norm.weight"), ctx, &mut staging)?),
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

        let engram = if let Some(slot) = role.engram_slot {
            let ep = format!("{p}.engram");
            let wkv_name = format!("{ep}.wkv.weight");
            let eng_shard = engram_tables.shard(slot);
            let (wkv_nz, qk_weight_f32) = if eng_shard.tensors.contains_key(&wkv_name) {
                // Native `1214`: read directly from already-mmapped `engram_tables.shard(slot)` (avoids 2nd 94.5 GiB mmap!)
                let (m_wkv, b_wkv) = eng_shard.get_bytes(&wkv_name)?;
                let (n_full, k_full) = (m_wkv.shape[0], m_wkv.shape[1]);
                let wkv_nz = if let Some(weight) = fp8_bf16::try_load(
                    eng_shard, &wkv_name, (0, n_full), (0, k_full), 0, ctx, &mut staging,
                )? {
                    weight
                } else {
                    staging.upload_to_nz_via_pinned::<u16, _>(
                        ctx,
                        &[k_full as i64, n_full as i64],
                        DType::BF16,
                        DType::BF16,
                        n_full * k_full,
                        |dst| {
                            if m_wkv.dtype == "F8_E4M3" {
                                let (ms, bs) = eng_shard.get_bytes(&format!("{ep}.wkv.scale"))?;
                                dequant_fp8_e8m0_to_bf16_transposed(
                                    b_wkv,
                                    bs,
                                    n_full,
                                    k_full,
                                    ms.shape[1],
                                    n_full / ms.shape[0],
                                    k_full / ms.shape[1],
                                    0,
                                    n_full,
                                    0,
                                    k_full,
                                    dst,
                                    n_full,
                                    0,
                                );
                            } else if m_wkv.dtype == "BF16" {
                                let src = unsafe { std::slice::from_raw_parts(b_wkv.as_ptr() as *const u16, n_full * k_full) };
                                transpose_2d_par_strided(src, n_full, k_full, k_full, dst, n_full, 0);
                            } else {
                                let v = decode_bf16_slice(m_wkv, b_wkv)?;
                                transpose_2d_par_strided(&v, n_full, k_full, k_full, dst, n_full, 0);
                            }
                            Ok(())
                        },
                    )?
                };
                let qk_weight_f32 = staging.upload_nd_via_pinned::<f32, _>(
                    ctx,
                    &[tc.hc_mult as i64, tc.hidden_size as i64],
                    DType::F32,
                    tc.hc_mult * tc.hidden_size,
                    |dst| {
                        let (mq, bq) = eng_shard.get_bytes(&format!("{ep}.q_weight"))?;
                        let (mk, bk) = eng_shard.get_bytes(&format!("{ep}.k_weight"))?;
                        let qw = decode_f32_slice(mq, bq)?;
                        let kw = decode_f32_slice(mk, bk)?;
                        for (o, (&a, &b)) in dst.iter_mut().zip(qw.iter().zip(kw.iter())) {
                            *o = a * b;
                        }
                        Ok(())
                    },
                )?;
                (wkv_nz, qk_weight_f32)
            } else {
                let wkv_nz = load_bf16_linear_nz(store, &wkv_name, ctx, &mut staging, None, None)?;
                let qk_weight_f32 = staging.upload_nd_via_pinned::<f32, _>(
                    ctx,
                    &[tc.hc_mult as i64, tc.hidden_size as i64],
                    DType::F32,
                    tc.hc_mult * tc.hidden_size,
                    |dst| {
                        let qw = store.with_tensor(&format!("{ep}.q_weight"), |m, b| decode_f32_slice(m, b))?;
                        let kw = store.with_tensor(&format!("{ep}.k_weight"), |m, b| decode_f32_slice(m, b))?;
                        for (o, (&a, &b)) in dst.iter_mut().zip(qw.iter().zip(kw.iter())) {
                            *o = a * b;
                        }
                        Ok(())
                    },
                )?;
                (wkv_nz, qk_weight_f32)
            };
            Some(EngramLayerWeights {
                wkv_nz,
                qk_weight_f32,
            })
        } else {
            None
        };

        let gate_w_nz = load_bf16_linear_nz(store, &format!("{p}.ffn.gate.weight"), ctx, &mut staging, None, None)?;
        let gate_bias = load_f32_tensor(store, &format!("{p}.ffn.gate.bias"), ctx, &mut staging)?;
        let shared_experts = load_w8a8_shared_experts(store, &format!("{p}.ffn.shared_experts"), ctx, &mut staging)?;
        t_non_routed += t_l0.elapsed().as_secs_f64();
        let t_r0 = std::time::Instant::now();
        let routed_experts = if routed_scratches.is_empty() {
            RoutedExpertsWeights::W4A16Group32(
                pack_mx_experts(
                    store, &p, e_start, n_local_experts, tc.hidden_size,
                    tc.moe_intermediate_size, ctx, &mut staging,
                )
                .with_context(|| format!("rank {global_rank} layer {i} MXFP4 AIV packing"))?,
            )
        } else if is_w4a16_routed {
            RoutedExpertsWeights::W4A16Group32(
                load_w4a16_g32_routed_experts(
                    store,
                    &shards_snap,
                    &p,
                    e_start,
                    n_local_experts,
                    tc.hidden_size,
                    tc.moe_intermediate_size,
                    ctx,
                    &mut routed_scratches[i & 1],
                )
                .with_context(|| format!("rank {global_rank} layer {i} routed_experts(w4a16_g32)"))?,
            )
        } else {
            RoutedExpertsWeights::W4A8(
                load_w4a8_routed_experts(
                    store,
                    &shards_snap,
                    i,
                    e_start,
                    n_local_experts,
                    tc.hidden_size,
                    tc.moe_intermediate_size,
                    ctx,
                    &mut staging,
                    &mut routed_scratches[i & 1],
                )
                .with_context(|| format!("rank {global_rank} layer {i} routed_experts(w4a8)"))?,
            )
        };
        t_routed += t_r0.elapsed().as_secs_f64();
        if prof && (i == 0 || i == 1 || i == 2 || i == 14) {
            eprintln!(
                "[LOAD-PROF r0] layer {i}: non_routed={:.3}s routed={:.3}s",
                t_r0.duration_since(t_l0).as_secs_f64(),
                t_r0.elapsed().as_secs_f64()
            );
        }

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
            wo_a_tp4_nz,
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

    if prof {
        eprintln!(
            "[LOAD-PROF r0] 40L non-routed={t_non_routed:.2}s | 40L routed={t_routed:.2}s | staging(sync={:.2}s fill={:.2}s dma={:.2}s cast={:.2}s)",
            staging.prof_sync,
            staging.prof_fill,
            staging.prof_dma,
            staging.prof_cast
        );
        staging.reset_prof();
    }
    let t_ds0 = std::time::Instant::now();
    let dspark = if load_mtp {
        Some(load_dspark(
            store,
            &shards_snap,
            cfg,
            dspark_ep_rank,
            tp_rank,
            tp_size,
            dspark_ep_size,
            vocab_shard_start,
            vocab_shard_len,
            ctx,
            &mut staging,
            &mut routed_scratches,
        )?)
    } else {
        None
    };

    // Ensure all async DMA + FormatCast complete before dropping pinned & HBM staging!
    let t_drop = std::time::Instant::now();
    for s in &mut routed_scratches {
        s.sync_if_needed()?;
    }
    staging.sync_all()?;
    drop(routed_scratches);
    drop(staging);
    ctx.sync()?;
    if prof {
        eprintln!(
            "[LOAD-PROF r0] dspark={:.2}s | drop_staging={:.2}s | total={:.2}s",
            t_drop.duration_since(t_ds0).as_secs_f64(),
            t_drop.elapsed().as_secs_f64(),
            t_start.elapsed().as_secs_f64()
        );
    }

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
        quarot_is_identity: engram_tables.quarot_is_identity,
        layers,
        dspark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e8m0_block32_dequant_transposed() {
        // 32x64 matrix with two E8M0 scale blocks along K (scale=2^0=1.0 and scale=2^-2=0.25)
        let n = 32usize;
        let k = 64usize;
        let fp8 = fp8_e4m3_lut();
        let mut w = vec![0u8; n * k];
        for r in 0..n {
            for c in 0..k {
                // Avoid NaN 0x7F/0xFF; mix positive & negative finite FP8_E4M3 bytes
                let b = ((r * 7 + c * 3) & 0x7E) as u8 | if (r + c) & 1 == 1 { 0x80 } else { 0 };
                w[r * k + c] = b;
            }
        }
        let s = [127u8, 125u8]; // [1, 2] -> 1.0, 0.25
        let mut dst = vec![0u16; k * n];
        dequant_fp8_e8m0_to_bf16_transposed(&w, &s, n, k, 2, 32, 32, 0, n, 0, k, &mut dst, n, 0);
        for r in 0..n {
            for c in 0..k {
                let sc = if c < 32 { 1.0f32 } else { 0.25f32 };
                let exp = bf16::from_f32(fp8[w[r * k + c] as usize] * sc).to_bits();
                assert_eq!(dst[c * n + r], exp, "mismatch at ({r},{c})");
            }
        }
    }

    #[test]
    fn test_mxfp4_bf16_and_g32_int4_packer_accuracy() {
        // 16 rows x 64 cols (2 groups of 32 along K)
        let n = 16usize;
        let k = 64usize;
        let mut w = vec![0u8; n * (k / 2)];
        let mut s = vec![0u8; n * (k / 32)];
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u8 = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u8
        };
        for b in &mut w {
            *b = next_u8();
        }
        for (i, sb) in s.iter_mut().enumerate() {
            // Test wide E8M0 exponent range including tiny scales (2^-20) that would underflow FP16!
            *sb = if i % 2 == 0 { 121 } else { 107 };
        }

        // 1. Exact BF16 dequant check
        let mut bf16_t = vec![0u16; k * n];
        dequant_mxfp4_to_bf16_transposed(&w, &s, n, k, &mut bf16_t, n, 0);
        let e8m0 = e8m0_lut();
        let mut ref_vals = vec![0.0f32; k * n];
        for r in 0..n {
            for g in 0..(k / 32) {
                let sc = e8m0[s[r * (k / 32) + g] as usize];
                for j in 0..16usize {
                    let b = w[r * (k / 2) + g * 16 + j];
                    let v0 = FP4_E2M1_TABLE[(b & 0x0F) as usize] * sc;
                    let v1 = FP4_E2M1_TABLE[((b >> 4) & 0x0F) as usize] * sc;
                    let k0 = g * 32 + 2 * j;
                    let k1 = k0 + 1;
                    ref_vals[k0 * n + r] = v0;
                    ref_vals[k1 * n + r] = v1;
                    assert_eq!(bf16_t[k0 * n + r], bf16::from_f32(v0).to_bits());
                    assert_eq!(bf16_t[k1 * n + r], bf16::from_f32(v1).to_bits());
                }
            }
        }

        // 2. MSE-optimal Group-32 INT4 packer check (unpack LSB-first signed INT4 * BF16 scale)
        let mut packed = vec![0i32; k * (n / 8)];
        let mut scales = vec![0u16; (k / 32) * n];
        repack_mxfp4_to_int4_g32_transposed(&w, &s, n, k, &mut packed, n / 8, 0, &mut scales, n, 0);

        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut nq = 0.0f64;
        for kk in 0..k {
            let g = kk / 32;
            for r in 0..n {
                let word = packed[kk * (n / 8) + (r / 8)] as u32;
                let nib = ((word >> ((r % 8) * 4)) & 0x0F) as i32;
                let q_signed = if nib >= 8 { nib - 16 } else { nib };
                assert!((-7..=7).contains(&q_signed));
                let sc = bf16::from_bits(scales[g * n + r]).to_f32();
                let recon = (q_signed as f32) * sc;
                let rv = ref_vals[kk * n + r] as f64;
                let qv = recon as f64;
                dot += rv * qv;
                nr += rv * rv;
                nq += qv * qv;
            }
        }
        let cos = dot / (nr.sqrt() * nq.sqrt());
        assert!(cos > 0.996, "expected G32 INT4 cosine > 0.996 on uniform MXFP4, got {cos}");

        // 3. Exact (zero-error) recovery whenever group magnitudes <= 3.0 (cs = 0.5 represents {0,0.5,1,1.5,2,3} exactly!)
        let mut w_small = w.clone();
        for b in &mut w_small {
            let lo = (*b & 0x0F).min(5) | (*b & 0x08);
            let hi = (((*b >> 4) & 0x07).min(5)) | (((*b >> 4) & 0x08));
            *b = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
        repack_mxfp4_to_int4_g32_transposed(&w_small, &s, n, k, &mut packed, n / 8, 0, &mut scales, n, 0);
        for kk in 0..k {
            let g = kk / 32;
            for r in 0..n {
                let b = w_small[r * (k / 2) + kk / 2];
                let nib_in = if kk % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                let exp = FP4_E2M1_TABLE[nib_in as usize] * e8m0[s[r * (k / 32) + g] as usize];
                let word = packed[kk * (n / 8) + (r / 8)] as u32;
                let nib = ((word >> ((r % 8) * 4)) & 0x0F) as i32;
                let q_signed = if nib >= 8 { nib - 16 } else { nib };
                let got = (q_signed as f32) * bf16::from_bits(scales[g * n + r]).to_f32();
                assert!((got - exp).abs() <= exp.abs() * 1e-2 + 1e-12, "exact<=3 mismatch: got={got} exp={exp}");
            }
        }
    }
}
