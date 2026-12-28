//! Launchers for the standalone Ascend C (`dav-c220-vec`) fused AIV kernels for GLM-5.3.

use super::ffi::*;
use super::{check_acl, DType, DeviceCtx, Tensor};
use anyhow::Result;
use std::ffi::c_void;
use std::ptr;

#[inline]
unsafe fn launch_aiv<A>(
    func: AclrtFuncHandle,
    blocks: u32,
    stream: AclrtStream,
    args: &mut A,
    name: &str,
) -> Result<()> {
    check_acl(
        aclrtLaunchKernelWithHostArgs(
            func,
            blocks,
            stream,
            ptr::null_mut(),
            args as *mut A as *mut c_void,
            std::mem::size_of::<A>(),
            ptr::null_mut(),
            0,
        ),
        name,
    )
}

/// Kernel 1: Single-pass UB-resident RMSNorm (`D <= 6144`) -> `y_bf16` + optional dynamic INT8 `(y_i8, y_sc)`.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_rms_norm_bf16_i8(
    ctx: &DeviceCtx,
    x_bf16: &Tensor,
    gamma_bf16: &Tensor,
    y_bf16_out: &mut Tensor,
    y_i8_sc_opt: Option<(&mut Tensor, &mut Tensor)>,
    eps: f32,
) -> Result<()> {
    let t = x_bf16.shape[0];
    let d = *x_bf16.shape.last().unwrap_or(&0);
    if t <= 0 {
        return Ok(());
    }
    let (yi8_ptr, ysc_ptr, flags) = match y_i8_sc_opt {
        Some((yi8, ysc)) => (
            yi8.buf.ptr,
            ysc.buf.ptr,
            ominix_aiv::NORM_BF16_EMIT_BF16
                | ominix_aiv::NORM_BF16_EMIT_I8
                | ominix_aiv::NORM_BF16_ROUND_BEFORE_QUANT,
        ),
        None => (ptr::null_mut(), ptr::null_mut(), ominix_aiv::NORM_BF16_EMIT_BF16),
    };
    unsafe {
        ctx.shared_aiv.launch_rmsnorm_quant_i8_bf16(
            ctx.stream,
            x_bf16.buf.ptr,
            ptr::null_mut(),
            gamma_bf16.buf.ptr,
            y_bf16_out.buf.ptr,
            yi8_ptr,
            ysc_ptr,
            t,
            d,
            eps,
            flags,
        )
    }
    .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Kernel 2: Single-pass residual Add + RMSNorm + optional dynamic INT8 quant (`D <= 6144`).
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_add_rms_norm_bf16_i8(
    ctx: &DeviceCtx,
    res_in_bf16: &Tensor,
    delta_bf16: &Tensor,
    gamma_bf16: &Tensor,
    res_out_bf16: &mut Tensor,
    y_bf16_out: &mut Tensor,
    y_i8_sc_opt: Option<(&mut Tensor, &mut Tensor)>,
    eps: f32,
) -> Result<()> {
    let t = res_in_bf16.shape[0];
    let d = *res_in_bf16.shape.last().unwrap_or(&0);
    if t <= 0 {
        return Ok(());
    }
    let (yi8_ptr, ysc_ptr, mut do_quant) = match y_i8_sc_opt {
        Some((yi8, ysc)) => (yi8.buf.ptr, ysc.buf.ptr, 1i64),
        None => (ptr::null_mut(), ptr::null_mut(), 0i64),
    };
    if delta_bf16.dtype == DType::F16 {
        do_quant |= 2;
    }
    if y_bf16_out.dtype == DType::F16 {
        do_quant |= 4;
    }
    #[repr(C)]
    struct Args {
        res_in: *mut c_void,
        delta: *mut c_void,
        gamma: *mut c_void,
        res_out: *mut c_void,
        y_bf16: *mut c_void,
        y_i8: *mut c_void,
        y_sc: *mut c_void,
        t: i64,
        d: i64,
        do_quant: i64,
        eps_bits: u64,
    }
    let mut args = Args {
        res_in: res_in_bf16.buf.ptr,
        delta: delta_bf16.buf.ptr,
        gamma: gamma_bf16.buf.ptr,
        res_out: res_out_bf16.buf.ptr,
        y_bf16: y_bf16_out.buf.ptr,
        y_i8: yi8_ptr,
        y_sc: ysc_ptr,
        t,
        d,
        do_quant,
        eps_bits: eps.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_add_rms_norm_bf16_i8,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_add_rms_norm_bf16_i8",
        )
    }
}

/// Kernel 2 (in-place residual update): `res_inout = bf16(res_inout + delta)`, `y_bf16 = RMSNorm(res_inout, gamma)`.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_add_rms_norm_inplace_bf16_i8(
    ctx: &DeviceCtx,
    res_inout_bf16: &mut Tensor,
    delta_bf16: &Tensor,
    gamma_bf16: &Tensor,
    y_bf16_out: &mut Tensor,
    y_i8_sc_opt: Option<(&mut Tensor, &mut Tensor)>,
    eps: f32,
) -> Result<()> {
    let t = res_inout_bf16.shape[0];
    let d = *res_inout_bf16.shape.last().unwrap_or(&0);
    if t <= 0 {
        return Ok(());
    }
    let (yi8_ptr, ysc_ptr, mut do_quant) = match y_i8_sc_opt {
        Some((yi8, ysc)) => (yi8.buf.ptr, ysc.buf.ptr, 1i64),
        None => (ptr::null_mut(), ptr::null_mut(), 0i64),
    };
    if delta_bf16.dtype == DType::F16 {
        do_quant |= 2;
    }
    if y_bf16_out.dtype == DType::F16 {
        do_quant |= 4;
    }
    #[repr(C)]
    struct Args {
        res_in: *mut c_void,
        delta: *mut c_void,
        gamma: *mut c_void,
        res_out: *mut c_void,
        y_bf16: *mut c_void,
        y_i8: *mut c_void,
        y_sc: *mut c_void,
        t: i64,
        d: i64,
        do_quant: i64,
        eps_bits: u64,
    }
    let mut args = Args {
        res_in: res_inout_bf16.buf.ptr,
        delta: delta_bf16.buf.ptr,
        gamma: gamma_bf16.buf.ptr,
        res_out: res_inout_bf16.buf.ptr,
        y_bf16: y_bf16_out.buf.ptr,
        y_i8: yi8_ptr,
        y_sc: ysc_ptr,
        t,
        d,
        do_quant,
        eps_bits: eps.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    // MoE inputs and outputs use the two mixed BF16/FP16 layouts.
    // Keep the generic implementation for unquantized and dense calls.
    let (handle, name) = if d == 6144
        && matches!(do_quant, 3 | 5)
        && ctx.enable_add_norm_6144
        && ctx.mixed_w4.is_some()
    {
        if ctx.device_id == 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("GLM fixed residual norm selected on 910B2"));
        }
        (ctx.custom_aiv.fn_add_norm_6144, "glm53_add_norm_6144")
    } else {
        (
            ctx.custom_aiv.fn_add_rms_norm_bf16_i8,
            "glm53_fused_add_rms_norm_inplace_bf16_i8",
        )
    };
    unsafe { launch_aiv(handle, blocks, ctx.stream, &mut args, name) }
}

/// Kernel 3: GLM-5.3 exact MLA KV prep: RMSNorm ONLY on `[0..512)` + interleaved RoPE on `[512..576)`
/// + direct paged scatter into split contiguous `kv_nope_cache [blocks, 128, 1, 512]` and `kv_rope_cache [blocks, 128, 1, 64]`.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_kv_norm_rope_scatter(
    ctx: &DeviceCtx,
    kv_raw_bf16: &Tensor,         // [T, 576] BF16
    kv_gamma_bf16: &Tensor,       // [512] BF16
    cos32_f32: &Tensor,           // [T, 32] F32
    sin32_f32: &Tensor,           // [T, 32] F32
    slots_i32: &Tensor,           // [T] I32
    kv_nope_cache: &mut Tensor,   // [num_blocks, 128, 1, 512] BF16
    kv_rope_cache: &mut Tensor,   // [num_blocks, 128, 1, 64] BF16
    eps: f32,
) -> Result<()> {
    let t = kv_raw_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        kv_raw: *mut c_void,
        kv_gamma: *mut c_void,
        cos32: *mut c_void,
        sin32: *mut c_void,
        slots: *mut c_void,
        kv_nope_cache: *mut c_void,
        kv_rope_cache: *mut c_void,
        t: i64,
        eps_bits: u64,
    }
    let mut args = Args {
        kv_raw: kv_raw_bf16.buf.ptr,
        kv_gamma: kv_gamma_bf16.buf.ptr,
        cos32: cos32_f32.buf.ptr,
        sin32: sin32_f32.buf.ptr,
        slots: slots_i32.buf.ptr,
        kv_nope_cache: kv_nope_cache.buf.ptr,
        kv_rope_cache: kv_rope_cache.buf.ptr,
        t,
        eps_bits: eps.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_kv_norm_rope_scatter,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_kv_norm_rope_scatter",
        )
    }
}

/// Kernel 4 (split mode for `SparseFlashAttention`): single-pass Q split+transpose+RoPE:
///   `q_raw [T, H_local, 256]` -> `q_nope_htd [H_local, T, 192]` + `q_rope_thd [T, H_local, 64]`!
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_q_split_rope(
    ctx: &DeviceCtx,
    q_raw_bf16: &Tensor,          // [T, H_local, 256] BF16
    cos32_f32: &Tensor,           // [T, 32] F32
    sin32_f32: &Tensor,           // [T, 32] F32
    q_nope_htd_out: &mut Tensor,  // [H_local, T, 192] BF16
    q_rope_thd_out: &mut Tensor,  // [T, H_local, 64] BF16
    h_local: i64,
) -> Result<()> {
    let t = q_raw_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        q_nope: *mut c_void,
        q_raw: *mut c_void,
        cos32: *mut c_void,
        sin32: *mut c_void,
        q_out: *mut c_void,
        t: i64,
        h_local: i64,
        concat_mode: i64,
    }
    let mut args = Args {
        q_nope: q_nope_htd_out.buf.ptr,
        q_raw: q_raw_bf16.buf.ptr,
        cos32: cos32_f32.buf.ptr,
        sin32: sin32_f32.buf.ptr,
        q_out: q_rope_thd_out.buf.ptr,
        t,
        h_local,
        concat_mode: 0,
    };
    let blocks = ((t * h_local) as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_q_rope_concat,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_q_split_rope",
        )
    }
}

/// Kernel 4 (concat mode): Interleaved RoPE on `q_raw[..., 192..256)` + optional concat with absorbed `q_abs_nope [T, H, 512]`.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_q_rope_concat(
    ctx: &DeviceCtx,
    q_abs_nope_opt: Option<&Tensor>, // [T, H_local, 512] BF16 (Some -> concat 576; None -> rope-only 64)
    q_raw_bf16: &Tensor,             // [T, H_local, 256] BF16
    cos32_f32: &Tensor,              // [T, 32] F32
    sin32_f32: &Tensor,              // [T, 32] F32
    q_out_bf16: &mut Tensor,         // [T, H_local, 576] or [T, H_local, 64] BF16
    h_local: i64,
) -> Result<()> {
    let t = q_raw_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    let (nope_ptr, concat_mode) = match q_abs_nope_opt {
        Some(n) => (n.buf.ptr, 1i64),
        None => (ptr::null_mut(), 0i64),
    };
    #[repr(C)]
    struct Args {
        q_nope: *mut c_void,
        q_raw: *mut c_void,
        cos32: *mut c_void,
        sin32: *mut c_void,
        q_out: *mut c_void,
        t: i64,
        h_local: i64,
        concat_mode: i64,
    }
    let mut args = Args {
        q_nope: nope_ptr,
        q_raw: q_raw_bf16.buf.ptr,
        cos32: cos32_f32.buf.ptr,
        sin32: sin32_f32.buf.ptr,
        q_out: q_out_bf16.buf.ptr,
        t,
        h_local,
        concat_mode,
    };
    let blocks = ((t * h_local) as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_q_rope_concat,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_q_rope_concat",
        )
    }
}

/// Kernel 5: IndexShare DSA K prep: LayerNorm(128, w, b, eps=1e-6) + first-64 interleaved RoPE + INT8 quant + paged scatter.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_qli_k_norm_rope_scatter(
    ctx: &DeviceCtx,
    wk_bf16: &Tensor,           // [T, 128] BF16
    ln_w_f32: &Tensor,          // [128] F32
    ln_b_f32: &Tensor,          // [128] F32
    cos32_f32: &Tensor,         // [T, 32] F32
    sin32_f32: &Tensor,         // [T, 32] F32
    slots_i32: &Tensor,         // [T] I32
    k_cache_i8: &mut Tensor,    // [num_blocks, 128, 1, 128] I8
    k_scale_f16: &mut Tensor,   // [num_blocks, 128, 1] F16
    eps: f32,
) -> Result<()> {
    let t = wk_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        wk: *mut c_void,
        ln_w: *mut c_void,
        ln_b: *mut c_void,
        cos32: *mut c_void,
        sin32: *mut c_void,
        slots: *mut c_void,
        k_cache: *mut c_void,
        k_scale: *mut c_void,
        t: i64,
        eps_bits: u64,
    }
    let mut args = Args {
        wk: wk_bf16.buf.ptr,
        ln_w: ln_w_f32.buf.ptr,
        ln_b: ln_b_f32.buf.ptr,
        cos32: cos32_f32.buf.ptr,
        sin32: sin32_f32.buf.ptr,
        slots: slots_i32.buf.ptr,
        k_cache: k_cache_i8.buf.ptr,
        k_scale: k_scale_f16.buf.ptr,
        t,
        eps_bits: eps.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_qli_k_norm_rope_scatter,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_qli_k_norm_rope_scatter",
        )
    }
}

/// Kernel 6: IndexShare DSA Q prep: first-64 interleaved RoPE + per-head INT8 quant + `iw * (1/64)` + optional 64-head zero pad.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_qli_q_prep(
    ctx: &DeviceCtx,
    iq_bf16: &Tensor,           // [T, 32, 128] BF16
    cos32_f32: &Tensor,         // [T, 32] F32
    sin32_f32: &Tensor,         // [T, 32] F32
    iw_bf16: &Tensor,           // [T, 32] BF16
    iq_i8_out: &mut Tensor,     // [T, 32|64, 128] I8
    iq_sc_f16_out: &mut Tensor, // [T, 32|64] F16
    iw_f16_out: &mut Tensor,    // [T, 32|64] F16
    pad_to_64: bool,
    iw_scale: f32,
) -> Result<()> {
    let t = iq_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        iq: *mut c_void,
        cos32: *mut c_void,
        sin32: *mut c_void,
        iw: *mut c_void,
        o_iq: *mut c_void,
        o_sc: *mut c_void,
        o_iw: *mut c_void,
        t: i64,
        pad64: i64,
        iw_scale_bits: u64,
    }
    let mut args = Args {
        iq: iq_bf16.buf.ptr,
        cos32: cos32_f32.buf.ptr,
        sin32: sin32_f32.buf.ptr,
        iw: iw_bf16.buf.ptr,
        o_iq: iq_i8_out.buf.ptr,
        o_sc: iq_sc_f16_out.buf.ptr,
        o_iw: iw_f16_out.buf.ptr,
        t,
        pad64: if pad_to_64 { 1 } else { 0 },
        iw_scale_bits: iw_scale.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_qli_q_prep,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_qli_q_prep",
        )
    }
}

/// Only the compact prefix described by the grouped matmul's INT64 counts
/// is valid. Both matmuls must use these same per-expert counts (type 1).
pub(crate) fn glm53_routed_swiglu_f16(
    ctx: &mut DeviceCtx,
    x: &Tensor,
    counts: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let rows = x.shape[0];
    let experts = counts.shape[0];
    if !(144..=16_777_216).contains(&rows)
        || !(1..=64).contains(&experts)
        || experts % 4 != 0
        || x.shape[1] != 4096
    {
        return glm53_fused_swiglu(ctx, x, Some(out), None);
    }
    debug_assert!(x.dtype == DType::F16 && out.dtype == DType::F16);
    debug_assert!(counts.dtype == DType::I64 && out.shape == [rows, 2048]);
    #[repr(C)]
    struct Args {
        src: *mut c_void,
        counts: *mut c_void,
        dst: *mut c_void,
        capacity: i64,
        experts: i64,
    }
    let mut args = Args {
        src: x.buf.ptr,
        counts: counts.buf.ptr,
        dst: out.buf.ptr,
        capacity: rows,
        experts,
    };
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_routed_swiglu,
            (rows as u32).min(48),
            ctx.stream,
            &mut args,
            "glm53_routed_swiglu_f16",
        )
    }
}

/// Kernel 7: Unclipped SwiGLU (`N <= 4096`) outputting BF16 (W4A16 routed) OR dynamic INT8 (W8A8 dense/shared).
pub fn glm53_fused_swiglu(
    ctx: &DeviceCtx,
    x_gu_bf16: &Tensor, // [T, 2*N] BF16
    y_bf16_opt: Option<&mut Tensor>,
    y_i8_sc_opt: Option<(&mut Tensor, &mut Tensor)>,
) -> Result<()> {
    let t = x_gu_bf16.shape[0];
    let n = x_gu_bf16.shape[1] / 2;
    if t <= 0 {
        return Ok(());
    }
    match (y_bf16_opt, y_i8_sc_opt) {
        (_, Some((yi8, ysc))) => unsafe {
            ctx.shared_aiv.launch_swiglu_quant_i8_bf16(
                ctx.stream,
                x_gu_bf16.buf.ptr,
                ptr::null_mut(),
                yi8.buf.ptr,
                ysc.buf.ptr,
                t,
                n,
                0.0,
                ominix_aiv::SWIGLU_EMIT_I8 | ominix_aiv::SWIGLU_ROUND_BEFORE_QUANT,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}")),
        (Some(ybf), None) if x_gu_bf16.dtype == DType::F16 && ybf.dtype == DType::F16 => unsafe {
            ctx.shared_aiv.launch_swiglu_quant_i8_f16(
                ctx.stream,
                x_gu_bf16.buf.ptr,
                ybf.buf.ptr,
                ptr::null_mut(),
                ptr::null_mut(),
                t,
                n,
                ominix_aiv::SWIGLU_EMIT_FLOAT16,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}")),
        (Some(ybf), None) => unsafe {
            ctx.shared_aiv.launch_swiglu_quant_i8_bf16(
                ctx.stream,
                x_gu_bf16.buf.ptr,
                ybf.buf.ptr,
                ptr::null_mut(),
                ptr::null_mut(),
                t,
                n,
                0.0,
                ominix_aiv::SWIGLU_EMIT_FLOAT16,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}")),
        (None, None) => Ok(()),
    }
}

/// Kernel 8: GLM-5.3 sigmoid + `e_score_correction_bias` + Top-K + optional local `[first_exp, last_exp)` BF16 mask.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_router_sigmoid(
    ctx: &DeviceCtx,
    logits_f32: &Tensor,                  // [T, E] F32
    gate_bias_f32: &Tensor,               // [E] F32
    topk_ids_i32: &mut Tensor,            // [T, K] I32
    norm_w_f32_opt: Option<&mut Tensor>,  // Optional [T, K] F32
    masked_w_bf16_opt: Option<(&mut Tensor, i32, i32)>, // Optional ([T, K] BF16, first_exp, last_exp)
    scale: f32,
) -> Result<()> {
    let t = logits_f32.shape[0];
    let e = logits_f32.shape[1];
    let k = topk_ids_i32.shape[1];
    if t <= 0 {
        return Ok(());
    }
    let w_ptr = norm_w_f32_opt.map_or(ptr::null_mut(), |x| x.buf.ptr);
    let (mw_ptr, first_exp, last_exp, mw_is_f16) = match masked_w_bf16_opt {
        Some((mw, fe, le)) => (mw.buf.ptr, fe as i64, le as i64, mw.dtype == DType::F16),
        None => (ptr::null_mut(), 0i64, 0i64, false),
    };
    let mut scale_bits = scale.to_bits() as u64;
    if logits_f32.dtype == DType::F16 {
        scale_bits |= 1u64 << 32;
    }
    if mw_is_f16 {
        scale_bits |= 1u64 << 33;
    }
    #[repr(C)]
    struct Args {
        logits: *mut c_void,
        bias: *mut c_void,
        ids: *mut c_void,
        w: *mut c_void,
        mw: *mut c_void,
        t: i64,
        e: i64,
        k: i64,
        first_exp: i64,
        last_exp: i64,
        scale_bits: u64,
    }
    let mut args = Args {
        logits: logits_f32.buf.ptr,
        bias: gate_bias_f32.buf.ptr,
        ids: topk_ids_i32.buf.ptr,
        w: w_ptr,
        mw: mw_ptr,
        t,
        e,
        k,
        first_exp,
        last_exp,
        scale_bits,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_router_sigmoid,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_router_sigmoid",
        )
    }
}

/// Kernel 9: ZeroSync EP8 fused router + 64B-aligned pack (`[T, 12352] I8` = `[x_bf16(12288) | ids(32) | w(32)]`).
pub fn glm53_fused_router_pack_ep8_bf16(
    ctx: &DeviceCtx,
    logits_f32: &Tensor,    // [T, 256] F32
    gate_bias_f32: &Tensor, // [256] F32
    x_bf16: &Tensor,        // [T, 6144] BF16
    pack_out: &mut Tensor,  // [T, 12352] I8 (or [T, 6176] BF16)
    scale: f32,
) -> Result<()> {
    let t = logits_f32.shape[0];
    if t <= 0 {
        return Ok(());
    }
    let mut scale_bits = scale.to_bits() as u64;
    if logits_f32.dtype == DType::F16 {
        scale_bits |= 1u64 << 32;
    }
    #[repr(C)]
    struct Args {
        logits: *mut c_void,
        bias: *mut c_void,
        x: *mut c_void,
        pack: *mut c_void,
        t: i64,
        scale_bits: u64,
    }
    let mut args = Args {
        logits: logits_f32.buf.ptr,
        bias: gate_bias_f32.buf.ptr,
        x: x_bf16.buf.ptr,
        pack: pack_out.buf.ptr,
        t,
        scale_bits,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_router_pack_ep8_bf16,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_router_pack_ep8_bf16",
        )
    }
}

// Keep in sync with the top-8 specialization in moe_dispatch.h.
pub(crate) const MAX_EXPERT_EXPANSION_ROWS: i64 = 256;

/// Direct mode receives separate [T, 8] IDs. The router has already
/// produced the FP16 mask. Packed mode extracts the mask during expansion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm53_expand_small_f16(
    ctx: &DeviceCtx,
    src: &Tensor,
    ids: Option<&Tensor>,
    expanded: &mut Tensor,
    indices: &mut Tensor,
    counts: &mut Tensor,
    masked: &mut Tensor,
    first: i32,
) -> Result<()> {
    let rows = src.shape[0];
    let local = counts.shape[0];
    debug_assert!((1..=MAX_EXPERT_EXPANSION_ROWS).contains(&rows) && (1..=64).contains(&local));
    debug_assert!(expanded.shape == [rows * 8, 6144] && expanded.dtype == DType::F16);
    debug_assert!(indices.shape == [rows * 8] && counts.dtype == DType::I64);
    debug_assert!(masked.shape == [rows, 8] && masked.dtype == DType::F16);
    if let Some(choices) = ids {
        debug_assert!(src.shape[1] == 6144 && src.dtype == DType::F16);
        debug_assert!(choices.shape == [rows, 8] && choices.dtype == DType::I32);
    } else {
        debug_assert!(src.shape[1] == 12352 && src.dtype == DType::I8);
    }
    #[repr(C)]
    struct Args {
        src: *mut c_void,
        ids: *mut c_void,
        expanded: *mut c_void,
        indices: *mut c_void,
        counts: *mut c_void,
        masked: *mut c_void,
        rows: i64,
        first: i64,
        last: i64,
    }
    let mut args = Args {
        src: src.buf.ptr,
        ids: ids.map_or(ptr::null_mut(), |choices| choices.buf.ptr),
        expanded: expanded.buf.ptr,
        indices: indices.buf.ptr,
        counts: counts.buf.ptr,
        masked: if ids.is_none() { masked.buf.ptr } else { ptr::null_mut() },
        rows,
        first: first as i64,
        last: first as i64 + local,
    };
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_expand_small_f16,
            (rows + (local + 7) / 8).min(48) as u32,
            ctx.stream,
            &mut args,
            "glm53_expand_small_f16",
        )
    }
}

/// Kernel 10: ZeroSync EP8 fused unpack + local `[first_exp, last_exp)` weight mask -> BF16.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_unpack_mask_ep8_bf16(
    ctx: &DeviceCtx,
    pack_ep: &Tensor,           // [T_ep, 12352] I8
    x_bf16_ep: &mut Tensor,     // [T_ep, 6144] BF16
    topk_ids_ep: &mut Tensor,   // [T_ep, 8] I32
    masked_w_bf16: &mut Tensor, // [T_ep, 8] BF16
    first_exp: i32,
    last_exp: i32,
) -> Result<()> {
    let t_ep = pack_ep.shape[0];
    if t_ep <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        pack: *mut c_void,
        x: *mut c_void,
        ids: *mut c_void,
        mw: *mut c_void,
        t_ep: i64,
        first_exp: i64,
        last_exp: i64,
    }
    let mut first_exp_packed = (first_exp as u32) as u64;
    if masked_w_bf16.dtype == DType::F16 {
        first_exp_packed |= 1u64 << 32;
    }
    let mut args = Args {
        pack: pack_ep.buf.ptr,
        x: x_bf16_ep.buf.ptr,
        ids: topk_ids_ep.buf.ptr,
        mw: masked_w_bf16.buf.ptr,
        t_ep,
        first_exp: first_exp_packed as i64,
        last_exp: last_exp as i64,
    };
    let blocks = (t_ep as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_unpack_mask_ep8_bf16,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_unpack_mask_ep8_bf16",
        )
    }
}

/// BF16 logits to one pair of 32-bit words per row. The first word
/// contains the FP32 score bits and the second the local token ID.
pub(crate) fn top1_bf16(ctx: &DeviceCtx, logits: &Tensor, out: &mut Tensor) -> Result<()> {
    anyhow::ensure!(logits.shape.len() == 2, "expected a matrix of logits");
    let rows = logits.shape[0];
    let cols = logits.shape[1];
    anyhow::ensure!(
        logits.dtype == DType::BF16 && (0..=i32::MAX as i64).contains(&rows)
            && (1..=i32::MAX as i64).contains(&cols)
            && out.dtype == DType::I32 && out.shape == [rows, 2],
        "invalid packed top-1 tensors"
    );
    if rows == 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        logits: *mut c_void,
        out: *mut c_void,
        rows: i64,
        cols: i64,
    }
    let mut args = Args { logits: logits.buf.ptr, out: out.buf.ptr, rows, cols };
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_top1_bf16,
            (rows as u32).min(48),
            ctx.stream,
            &mut args,
            "glm53_top1_bf16",
        )
    }
}

/// Kernel 11: Single-pass LM-head `BF16 -> F32` cast + local Top-1 Argmax (`top1_idx_out` is `I32`).
pub fn glm53_fused_cast_f32_argmax(
    ctx: &DeviceCtx,
    logits_bf16: &Tensor,        // [T, V] BF16
    logits_f32_out: &mut Tensor, // [T, V] F32
    top1_val_out: &mut Tensor,   // [T] F32
    top1_idx_i32_out: &mut Tensor, // [T] I32
) -> Result<()> {
    let t = logits_bf16.shape[0];
    let v = logits_bf16.shape[1];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        logits_bf16: *mut c_void,
        logits_f32: *mut c_void,
        val: *mut c_void,
        idx: *mut c_void,
        t: i64,
        v: i64,
    }
    let mut args = Args {
        logits_bf16: logits_bf16.buf.ptr,
        logits_f32: logits_f32_out.buf.ptr,
        val: top1_val_out.buf.ptr,
        idx: top1_idx_i32_out.buf.ptr,
        t,
        v,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_cast_f32_argmax,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_cast_f32_argmax",
        )
    }
}

/// Kernel 12: Layer 78 MTP entry `cat(RMSNorm(embed, enorm, eps), RMSNorm(hidden, hnorm, eps))` -> `[T, 12288] BF16`.
#[allow(clippy::too_many_arguments)]
pub fn glm53_fused_mtp_eh_norm_cat(
    ctx: &DeviceCtx,
    embed_bf16: &Tensor,       // [T, 6144] BF16
    enorm_bf16: &Tensor,       // [6144] BF16
    hidden_bf16: &Tensor,      // [T, 6144] BF16
    hnorm_bf16: &Tensor,       // [6144] BF16
    out_cat_bf16: &mut Tensor, // [T, 12288] BF16
    eps: f32,
) -> Result<()> {
    let t = embed_bf16.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        embed: *mut c_void,
        enorm: *mut c_void,
        hidden: *mut c_void,
        hnorm: *mut c_void,
        out_cat: *mut c_void,
        t: i64,
        eps_bits: u64,
    }
    let mut args = Args {
        embed: embed_bf16.buf.ptr,
        enorm: enorm_bf16.buf.ptr,
        hidden: hidden_bf16.buf.ptr,
        hnorm: hnorm_bf16.buf.ptr,
        out_cat: out_cat_bf16.buf.ptr,
        t,
        eps_bits: eps.to_bits() as u64,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_mtp_eh_norm_cat,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fused_mtp_eh_norm_cat",
        )
    }
}

/// Kernel 13: On-NPU fill of dense causal `sparse_indices [T, topk]` (`out[r, j] = j <= pos[r] ? j : -1`).
pub fn glm53_fill_dense_sparse_indices(
    ctx: &DeviceCtx,
    pos_i32: &Tensor,          // [T] I32
    out_i32: &mut Tensor,      // [T, topk] or [T, 1, topk] I32
    topk: i64,
) -> Result<()> {
    let t = pos_i32.shape[0];
    if t <= 0 {
        return Ok(());
    }
    #[repr(C)]
    struct Args {
        pos: *mut c_void,
        out: *mut c_void,
        t: i64,
        topk: i64,
    }
    let mut args = Args {
        pos: pos_i32.buf.ptr,
        out: out_i32.buf.ptr,
        t,
        topk,
    };
    let blocks = (t as u32).clamp(1, 48);
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_fill_dense_sparse_indices,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_fill_dense_sparse_indices",
        )
    }
}

/// Perf/EP8 can consume the shared projection before the reduction. Keep
/// the FP16 round between restoring the routed rows and adding the shared row.
pub(crate) fn try_restore_add(
    ctx: &mut DeviceCtx,
    routed: &Tensor,
    row_id: &Tensor,
    weights: &Tensor,
    shared: &Tensor,
    out: &mut Tensor,
) -> Result<bool> {
    let &[rows, 6144] = out.shape.as_slice() else {
        return Ok(false);
    };
    if !ctx.enable_restore_add || ctx.mixed_w4.is_none() || !(1..=256).contains(&rows) {
        return Ok(false);
    }
    let id = ctx.device_id;
    if !super::aicore::valid(id, routed, DType::F16, &[rows * 8, 6144])
        || !super::aicore::valid(id, row_id, DType::I32, &[rows * 8])
        || !super::aicore::valid(id, weights, DType::F16, &[rows, 8])
        || !super::aicore::valid(id, shared, DType::F16, &[rows, 6144])
        || !super::aicore::valid(id, out, DType::F16, &[rows, 6144])
    {
        return Ok(false);
    }
    let width = if rows <= 8 { 3072 } else { 6144 };
    let blocks = (rows * (6144 / width)).min(48) as u32;
    let mut args = [
        routed.buf.ptr as u64,
        row_id.buf.ptr as u64,
        weights.buf.ptr as u64,
        shared.buf.ptr as u64,
        out.buf.ptr as u64,
        rows as u64,
        width as u64,
    ];
    ctx.join_aux()?;
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_restore_add,
            blocks,
            ctx.stream,
            &mut args,
            "glm53_restore_add",
        )?;
    }
    if id == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!("GLM restore and add launched on 910B2 (rows={rows})"));
    }
    Ok(true)
}

/// Fuse K=8 selection and local expansion. For one token all selected
/// experts are unique, so no prefix scan or full top-k ID output is needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_dispatch_one(
    ctx: &DeviceCtx,
    logits: &Tensor,
    bias: &Tensor,
    hidden: &Tensor,
    expanded: &mut Tensor,
    row_id: &mut Tensor,
    counts: &mut Tensor,
    masked: &mut Tensor,
    first: i32,
    scale: f32,
) -> Result<bool> {
    let &[length] = counts.shape.as_slice() else {
        return Ok(false);
    };
    let id = ctx.device_id;
    let sparse = length == 36;
    let local = if sparse { length - 4 } else { length };
    let first = i64::from(first);
    if !ctx.enable_dispatch_one
        || ctx.mixed_w4.is_none()
        || !matches!(local, 16 | 32)
        || !(0..=256 - local).contains(&first)
        || !super::aicore::valid(id, logits, DType::F16, &[1, 256])
        || !super::aicore::valid(id, bias, DType::F32, &[256])
        || !super::aicore::valid(id, hidden, DType::F16, &[1, 6144])
        || !super::aicore::valid(id, expanded, DType::F16, &[8, 6144])
        || !super::aicore::valid(id, row_id, DType::I32, &[8])
        || !super::aicore::valid(id, counts, DType::I64, &[length])
        || !super::aicore::valid(id, masked, DType::F16, &[1, 8])
    {
        return Ok(false);
    }
    let mut args = [
        logits.buf.ptr as u64,
        bias.buf.ptr as u64,
        hidden.buf.ptr as u64,
        expanded.buf.ptr as u64,
        row_id.buf.ptr as u64,
        counts.buf.ptr as u64,
        masked.buf.ptr as u64,
        first as u64,
        local as u64,
        scale.to_bits() as u64 | (u64::from(sparse) << 32),
    ];
    unsafe {
        launch_aiv(
            ctx.custom_aiv.fn_dispatch_one,
            2,
            ctx.stream,
            &mut args,
            "glm53_dispatch_one",
        )?;
    }
    if id == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!("GLM one-token expert dispatch launched on 910B2"));
    }
    Ok(true)
}
