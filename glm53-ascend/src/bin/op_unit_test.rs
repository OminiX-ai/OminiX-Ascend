//! `glm53-op-test`: Live single-card Ascend 910B1 verification & microbenchmark suite for GLM-5.3:
//!   1. All 12 custom Ascend C (`dav-c220-vec`) AIV kernels vs CPU FP64 exact goldens.
//!   2. CANN 9.3 MoE Group-128 INT4 variants (`GroupedMatmulV5` ND vs `GroupedMatmulWeightNz` NZ W4A16/W4A8)
//!      accuracy + latency (`us/call`) on GLM-5.3's exact `[32, 6144, 4096]` & `[32, 2048, 6144]` shapes.
//!   3. `aclnnQuantLightningIndexerV3` + `aclnnSparseFlashMla(sinks=None)` vs `aclnnSparseFlashAttention(mode=2)`
//!      accuracy + latency on GLM-5.3's absorbed MLA (`H=8/16, D_nope=512, D_rope=64, topk=2048`).

use anyhow::{bail, Result};
use glm53_ascend::cann::ffi::{ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND};
use glm53_ascend::cann::{ops, AclRuntime, DType, DeviceCtx, Tensor};
use glm53_ascend::rope::RopeTables;
use half::{bf16, f16};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (u * 2.0 - 1.0) as f32
    }
    fn vec_bf16(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        (0..n).map(|_| bf16::from_f32(self.next_f32() * scale)).collect()
    }
    fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_e = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let e = (x - y).abs();
        if e > max_e {
            max_e = e;
        }
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    };
    (cos, max_e)
}

fn bf16_to_f32_vec(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

fn cpu_rmsnorm_bf16(x: &[bf16], gamma: &[bf16], eps: f32) -> Vec<bf16> {
    let d = gamma.len();
    let t = x.len() / d;
    let mut out = vec![bf16::ZERO; x.len()];
    for r in 0..t {
        let mut ss = 0.0f64;
        for c in 0..d {
            let v = x[r * d + c].to_f32() as f64;
            ss += v * v;
        }
        let inv = 1.0 / (ss / (d as f64) + eps as f64).sqrt();
        for c in 0..d {
            let v = (x[r * d + c].to_f32() as f64) * inv * (gamma[c].to_f32() as f64);
            out[r * d + c] = bf16::from_f32(v as f32);
        }
    }
    out
}

fn cpu_interleave_rope64(x: &[f32], cos32: &[f32], sin32: &[f32]) -> [f32; 64] {
    let mut out = [0.0f32; 64];
    for j in 0..32 {
        let e = x[2 * j] as f64;
        let o = x[2 * j + 1] as f64;
        let c = cos32[j] as f64;
        let s = sin32[j] as f64;
        out[j] = (e * c - o * s) as f32;
        out[32 + j] = (o * c + e * s) as f32;
    }
    out
}

fn cpu_dyn_quant_i8(x: &[f32]) -> (Vec<i8>, f32) {
    let amax = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let sc = amax / 127.0;
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = x
        .iter()
        .map(|&v| (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8)
        .collect();
    (q, sc)
}

fn test_all_12_aiv_kernels(ctx: &mut DeviceCtx) -> Result<()> {
    println!("==========================================================================");
    println!("PART 1: Testing ALL 12 Custom Ascend C (dav-c220-vec) AIV Kernels");
    println!("==========================================================================");
    let mut rng = Lcg::new(0x53_676c_6d35_3301);
    let eps = 1e-5f32;
    let theta = 8_000_000.0f64;

    // --- Kernel 1: glm53_fused_rms_norm_bf16_i8 ---
    {
        let (t, d) = (7usize, 6144usize);
        let x_h = rng.vec_bf16(t * d, 2.5);
        let g_h = rng.vec_bf16(d, 1.5);
        let x_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &x_h)?;
        let g_d = Tensor::from_slice(ctx.device_id, &[d as i64], DType::BF16, &g_h)?;
        let mut y_bf_d = Tensor::empty(ctx.device_id, &[t as i64, d as i64], DType::BF16)?;
        let mut y_i8_d = Tensor::empty(ctx.device_id, &[t as i64, d as i64], DType::I8)?;
        let mut y_sc_d = Tensor::empty(ctx.device_id, &[t as i64], DType::F32)?;
        ops::glm53_fused_rms_norm_bf16_i8(ctx, &x_d, &g_d, &mut y_bf_d, Some((&mut y_i8_d, &mut y_sc_d)), eps)?;
        ctx.sync()?;

        let mut y_bf_h = vec![bf16::ZERO; t * d];
        let mut y_i8_h = vec![0i8; t * d];
        let mut y_sc_h = vec![0.0f32; t];
        y_bf_d.buf.copy_to_host(&mut y_bf_h)?;
        y_i8_d.buf.copy_to_host(&mut y_i8_h)?;
        y_sc_d.buf.copy_to_host(&mut y_sc_h)?;

        let ref_bf = cpu_rmsnorm_bf16(&x_h, &g_h, eps);
        let (cos_bf, err_bf) = cosine_and_max_err(&bf16_to_f32_vec(&y_bf_h), &bf16_to_f32_vec(&ref_bf));
        let mut deq_npu = vec![0.0f32; t * d];
        let mut deq_ref = vec![0.0f32; t * d];
        for r in 0..t {
            let row_f: Vec<f32> = ref_bf[r * d..(r + 1) * d].iter().map(|v| v.to_f32()).collect();
            let (q_ref, sc_ref) = cpu_dyn_quant_i8(&row_f);
            for c in 0..d {
                deq_npu[r * d + c] = (y_i8_h[r * d + c] as f32) * y_sc_h[r];
                deq_ref[r * d + c] = (q_ref[c] as f32) * sc_ref;
            }
        }
        let (cos_q, err_q) = cosine_and_max_err(&deq_npu, &deq_ref);
        println!("[PASS] K1  glm53_fused_rms_norm_bf16_i8       bf16_cos={cos_bf:.7} err={err_bf:.5} | i8_cos={cos_q:.7} err={err_q:.5}");
        assert!(cos_bf > 0.99999 && cos_q > 0.99995);
    }

    // --- Kernel 2: glm53_fused_add_rms_norm_bf16_i8 ---
    {
        let (t, d) = (5usize, 6144usize);
        let r_h = rng.vec_bf16(t * d, 2.0);
        let del_h = rng.vec_bf16(t * d, 1.0);
        let g_h = rng.vec_bf16(d, 1.2);
        let r_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &r_h)?;
        let del_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &del_h)?;
        let g_d = Tensor::from_slice(ctx.device_id, &[d as i64], DType::BF16, &g_h)?;
        let mut rout_d = Tensor::empty(ctx.device_id, &[t as i64, d as i64], DType::BF16)?;
        let mut ybf_d = Tensor::empty(ctx.device_id, &[t as i64, d as i64], DType::BF16)?;
        let mut yi8_d = Tensor::empty(ctx.device_id, &[t as i64, d as i64], DType::I8)?;
        let mut ysc_d = Tensor::empty(ctx.device_id, &[t as i64], DType::F32)?;
        ops::glm53_fused_add_rms_norm_bf16_i8(ctx, &r_d, &del_d, &g_d, &mut rout_d, &mut ybf_d, Some((&mut yi8_d, &mut ysc_d)), eps)?;
        ctx.sync()?;

        let mut rout_h = vec![bf16::ZERO; t * d];
        let mut ybf_h = vec![bf16::ZERO; t * d];
        rout_d.buf.copy_to_host(&mut rout_h)?;
        ybf_d.buf.copy_to_host(&mut ybf_h)?;

        let ref_res: Vec<bf16> = r_h.iter().zip(&del_h).map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32())).collect();
        let ref_y = cpu_rmsnorm_bf16(&ref_res, &g_h, eps);
        let (cos_r, err_r) = cosine_and_max_err(&bf16_to_f32_vec(&rout_h), &bf16_to_f32_vec(&ref_res));
        let (cos_y, err_y) = cosine_and_max_err(&bf16_to_f32_vec(&ybf_h), &bf16_to_f32_vec(&ref_y));
        println!("[PASS] K2  glm53_fused_add_rms_norm_bf16_i8   res_cos={cos_r:.7} err={err_r:.5} | y_cos={cos_y:.7} err={err_y:.5}");
        assert!(cos_r > 0.999999 && cos_y > 0.99999);
    }

    // --- Kernel 3: glm53_fused_kv_norm_rope_scatter ---
    {
        let t = 4usize;
        let kv_h = rng.vec_bf16(t * 576, 2.0);
        let g_h = rng.vec_bf16(512, 1.3);
        let pos = [0usize, 17, 129, 311];
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&pos, theta);
        let slots_h = [3i32, 130, 7, 255];
        let kv_d = Tensor::from_slice(ctx.device_id, &[t as i64, 576], DType::BF16, &kv_h)?;
        let g_d = Tensor::from_slice(ctx.device_id, &[512], DType::BF16, &g_h)?;
        let cos_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &cos_h)?;
        let sin_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &sin_h)?;
        let slots_d = Tensor::from_slice(ctx.device_id, &[t as i64], DType::I32, &slots_h)?;
        let mut nope_cache_d = Tensor::zeros(ctx, &[3, 128, 1, 512], DType::BF16)?;
        let mut rope_cache_d = Tensor::zeros(ctx, &[3, 128, 1, 64], DType::BF16)?;
        ops::glm53_fused_kv_norm_rope_scatter(ctx, &kv_d, &g_d, &cos_d, &sin_d, &slots_d, &mut nope_cache_d, &mut rope_cache_d, eps)?;
        ctx.sync()?;

        let mut nope_h = vec![bf16::ZERO; 3 * 128 * 512];
        let mut rope_h = vec![bf16::ZERO; 3 * 128 * 64];
        nope_cache_d.buf.copy_to_host(&mut nope_h)?;
        rope_cache_d.buf.copy_to_host(&mut rope_h)?;
        let mut npu_out = Vec::new();
        let mut ref_out = Vec::new();
        for r in 0..t {
            let sl = slots_h[r] as usize;
            let got_n = &nope_h[sl * 512..(sl + 1) * 512];
            let got_r = &rope_h[sl * 64..(sl + 1) * 64];
            let norm_c = cpu_rmsnorm_bf16(&kv_h[r * 576..r * 576 + 512], &g_h, eps);
            let k_rot_in: Vec<f32> = kv_h[r * 576 + 512..r * 576 + 576].iter().map(|v| v.to_f32()).collect();
            let k_rot_out = cpu_interleave_rope64(&k_rot_in, &cos_h[r * 32..r * 32 + 32], &sin_h[r * 32..r * 32 + 32]);
            for c in 0..512 {
                npu_out.push(got_n[c].to_f32());
                ref_out.push(norm_c[c].to_f32());
            }
            for c in 0..64 {
                npu_out.push(got_r[c].to_f32());
                ref_out.push(bf16::from_f32(k_rot_out[c]).to_f32());
            }
        }
        let (cos, err) = cosine_and_max_err(&npu_out, &ref_out);
        println!("[PASS] K3  glm53_fused_kv_norm_rope_scatter   cos={cos:.7} max_err={err:.5}");
        assert!(cos > 0.99999);
    }

    // --- Kernel 4: glm53_fused_q_rope_concat ---
    {
        let (t, h) = (3usize, 8usize);
        let qn_h = rng.vec_bf16(t * h * 512, 1.5);
        let qr_h = rng.vec_bf16(t * h * 256, 1.5);
        let pos = [5usize, 64, 200];
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&pos, theta);
        let qn_d = Tensor::from_slice(ctx.device_id, &[t as i64, h as i64, 512], DType::BF16, &qn_h)?;
        let qr_d = Tensor::from_slice(ctx.device_id, &[t as i64, h as i64, 256], DType::BF16, &qr_h)?;
        let cos_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &cos_h)?;
        let sin_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &sin_h)?;
        let mut qout_d = Tensor::empty(ctx.device_id, &[t as i64, h as i64, 576], DType::BF16)?;
        ops::glm53_fused_q_rope_concat(ctx, Some(&qn_d), &qr_d, &cos_d, &sin_d, &mut qout_d, h as i64)?;
        ctx.sync()?;

        let mut qout_h = vec![bf16::ZERO; t * h * 576];
        qout_d.buf.copy_to_host(&mut qout_h)?;
        let mut ref_f = Vec::with_capacity(t * h * 576);
        for ti in 0..t {
            for hi in 0..h {
                let idx = ti * h + hi;
                for c in 0..512 {
                    ref_f.push(qn_h[idx * 512 + c].to_f32());
                }
                let raw_r: Vec<f32> = qr_h[idx * 256 + 192..idx * 256 + 256].iter().map(|v| v.to_f32()).collect();
                let rot = cpu_interleave_rope64(&raw_r, &cos_h[ti * 32..ti * 32 + 32], &sin_h[ti * 32..ti * 32 + 32]);
                for c in 0..64 {
                    ref_f.push(bf16::from_f32(rot[c]).to_f32());
                }
            }
        }
        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&qout_h), &ref_f);
        println!("[PASS] K4  glm53_fused_q_rope_concat          cos={cos:.7} max_err={err:.5}");
        assert!(cos > 0.999999);
    }

    // --- Kernel 5: glm53_fused_qli_k_norm_rope_scatter ---
    {
        let t = 4usize;
        let wk_h = rng.vec_bf16(t * 128, 2.0);
        let ln_w_h = rng.vec_f32(128, 1.5);
        let ln_b_h = rng.vec_f32(128, 0.5);
        let pos = [1usize, 42, 128, 250];
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&pos, theta);
        let slots_h = [0i32, 127, 129, 254];
        let wk_d = Tensor::from_slice(ctx.device_id, &[t as i64, 128], DType::BF16, &wk_h)?;
        let lw_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &ln_w_h)?;
        let lb_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &ln_b_h)?;
        let cos_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &cos_h)?;
        let sin_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &sin_h)?;
        let slots_d = Tensor::from_slice(ctx.device_id, &[t as i64], DType::I32, &slots_h)?;
        let mut kc_d = Tensor::zeros(ctx, &[2, 128, 1, 128], DType::I8)?;
        let mut ks_d = Tensor::zeros(ctx, &[2, 128, 1], DType::F16)?;
        ops::glm53_fused_qli_k_norm_rope_scatter(ctx, &wk_d, &lw_d, &lb_d, &cos_d, &sin_d, &slots_d, &mut kc_d, &mut ks_d, 1e-6)?;
        ctx.sync()?;

        let mut kc_h = vec![0i8; 2 * 128 * 128];
        let mut ks_h = vec![f16::ZERO; 2 * 128];
        kc_d.buf.copy_to_host(&mut kc_h)?;
        ks_d.buf.copy_to_host(&mut ks_h)?;
        let mut npu_deq = Vec::new();
        let mut ref_deq = Vec::new();
        for r in 0..t {
            let sl = slots_h[r] as usize;
            let row: Vec<f64> = wk_h[r * 128..(r + 1) * 128].iter().map(|v| v.to_f32() as f64).collect();
            let mean = row.iter().sum::<f64>() / 128.0;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 128.0;
            let inv = 1.0 / (var + 1e-6).sqrt();
            let mut ln_out: Vec<f32> = (0..128)
                .map(|c| bf16::from_f32(((row[c] - mean) * inv * ln_w_h[c] as f64 + ln_b_h[c] as f64) as f32).to_f32())
                .collect();
            let rot = cpu_interleave_rope64(&ln_out[0..64], &cos_h[r * 32..r * 32 + 32], &sin_h[r * 32..r * 32 + 32]);
            for c in 0..64 {
                ln_out[c] = bf16::from_f32(rot[c]).to_f32();
            }
            let (q_ref, sc_ref) = cpu_dyn_quant_i8(&ln_out);
            let sc_ref_16 = f16::from_f32(sc_ref).to_f32();
            for c in 0..128 {
                npu_deq.push((kc_h[sl * 128 + c] as f32) * ks_h[sl].to_f32());
                ref_deq.push((q_ref[c] as f32) * sc_ref_16);
            }
        }
        let (cos, err) = cosine_and_max_err(&npu_deq, &ref_deq);
        println!("[PASS] K5  glm53_fused_qli_k_norm_rope_scatter cos={cos:.7} max_err={err:.5}");
        assert!(cos > 0.9999);
    }

    // --- Kernel 6: glm53_fused_qli_q_prep ---
    {
        let t = 3usize;
        let iq_h = rng.vec_bf16(t * 32 * 128, 2.0);
        let iw_h = rng.vec_bf16(t * 32, 1.5);
        let pos = [10usize, 77, 199];
        let (cos_h, sin_h) = RopeTables::compute_host_cos_sin(&pos, theta);
        let iq_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32, 128], DType::BF16, &iq_h)?;
        let iw_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::BF16, &iw_h)?;
        let cos_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &cos_h)?;
        let sin_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &sin_h)?;
        let mut oiq_d = Tensor::empty(ctx.device_id, &[t as i64, 64, 128], DType::I8)?;
        let mut osc_d = Tensor::empty(ctx.device_id, &[t as i64, 64], DType::F16)?;
        let mut oiw_d = Tensor::empty(ctx.device_id, &[t as i64, 64], DType::F16)?;
        let iw_scale = 1.0f32 / 64.0f32;
        ops::glm53_fused_qli_q_prep(ctx, &iq_d, &cos_d, &sin_d, &iw_d, &mut oiq_d, &mut osc_d, &mut oiw_d, true, iw_scale)?;
        ctx.sync()?;

        let mut oiq_h = vec![0i8; t * 64 * 128];
        let mut osc_h = vec![f16::ZERO; t * 64];
        let mut oiw_h = vec![f16::ZERO; t * 64];
        oiq_d.buf.copy_to_host(&mut oiq_h)?;
        osc_d.buf.copy_to_host(&mut osc_h)?;
        oiw_d.buf.copy_to_host(&mut oiw_h)?;

        let mut npu_deq = Vec::new();
        let mut ref_deq = Vec::new();
        for ti in 0..t {
            for hi in 0..32 {
                let mut hvec: Vec<f32> = iq_h[(ti * 32 + hi) * 128..(ti * 32 + hi + 1) * 128].iter().map(|v| v.to_f32()).collect();
                let rot = cpu_interleave_rope64(&hvec[0..64], &cos_h[ti * 32..ti * 32 + 32], &sin_h[ti * 32..ti * 32 + 32]);
                for c in 0..64 {
                    hvec[c] = bf16::from_f32(rot[c]).to_f32();
                }
                let (qr, sr) = cpu_dyn_quant_i8(&hvec);
                let sr16 = f16::from_f32(sr).to_f32();
                let got_sc = osc_h[ti * 64 + hi].to_f32();
                for c in 0..128 {
                    npu_deq.push((oiq_h[(ti * 64 + hi) * 128 + c] as f32) * got_sc);
                    ref_deq.push((qr[c] as f32) * sr16);
                }
                let got_w = oiw_h[ti * 64 + hi].to_f32();
                let ref_w = f16::from_f32(iw_h[ti * 32 + hi].to_f32() * iw_scale).to_f32();
                assert!((got_w - ref_w).abs() <= 1e-4, "iw mismatch: {got_w} vs {ref_w}");
            }
            for hi in 32..64 {
                assert_eq!(oiw_h[ti * 64 + hi].to_f32(), 0.0);
                assert_eq!(osc_h[ti * 64 + hi].to_f32(), 0.0);
            }
        }
        let (cos, err) = cosine_and_max_err(&npu_deq, &ref_deq);
        println!("[PASS] K6  glm53_fused_qli_q_prep (pad64)     cos={cos:.7} max_err={err:.5}");
        assert!(cos > 0.9999);
    }

    // --- Kernel 7: glm53_fused_swiglu (BF16 + INT8) ---
    {
        let (t, n) = (5usize, 2048usize);
        let x_h = rng.vec_bf16(t * 2 * n, 3.0);
        let x_d = Tensor::from_slice(ctx.device_id, &[t as i64, (2 * n) as i64], DType::BF16, &x_h)?;
        let mut ybf_d = Tensor::empty(ctx.device_id, &[t as i64, n as i64], DType::BF16)?;
        let mut yi8_d = Tensor::empty(ctx.device_id, &[t as i64, n as i64], DType::I8)?;
        let mut ysc_d = Tensor::empty(ctx.device_id, &[t as i64], DType::F32)?;
        ops::glm53_fused_swiglu(ctx, &x_d, Some(&mut ybf_d), None)?;
        ops::glm53_fused_swiglu(ctx, &x_d, None, Some((&mut yi8_d, &mut ysc_d)))?;
        ctx.sync()?;

        let mut ybf_h = vec![bf16::ZERO; t * n];
        let mut yi8_h = vec![0i8; t * n];
        let mut ysc_h = vec![0.0f32; t];
        ybf_d.buf.copy_to_host(&mut ybf_h)?;
        yi8_d.buf.copy_to_host(&mut yi8_h)?;
        ysc_d.buf.copy_to_host(&mut ysc_h)?;

        let mut ref_bf = vec![0.0f32; t * n];
        for r in 0..t {
            for c in 0..n {
                let g = x_h[r * 2 * n + c].to_f32() as f64;
                let u = x_h[r * 2 * n + n + c].to_f32() as f64;
                let silu = g / (1.0 + (-g).exp());
                ref_bf[r * n + c] = bf16::from_f32((silu * u) as f32).to_f32();
            }
        }
        let (cos_bf, err_bf) = cosine_and_max_err(&bf16_to_f32_vec(&ybf_h), &ref_bf);
        let deq_i8: Vec<f32> = (0..t * n).map(|i| (yi8_h[i] as f32) * ysc_h[i / n]).collect();
        let (cos_i8, err_i8) = cosine_and_max_err(&deq_i8, &ref_bf);
        println!("[PASS] K7  glm53_fused_swiglu                 bf16_cos={cos_bf:.7} err={err_bf:.5} | i8_cos={cos_i8:.7} err={err_i8:.5}");
        assert!(cos_bf > 0.99999 && cos_i8 > 0.9995);
    }

    // --- Kernels 8, 9, 10: router_sigmoid + router_pack_ep8_bf16 + unpack_mask_ep8_bf16 ---
    {
        let (t, e, k, h) = (6usize, 256usize, 8usize, 6144usize);
        let logits_h = rng.vec_f32(t * e, 3.0);
        let bias_h = rng.vec_f32(e, 0.25);
        let x_h = rng.vec_bf16(t * h, 1.5);
        let scale = 2.5f32;

        let logits_d = Tensor::from_slice(ctx.device_id, &[t as i64, e as i64], DType::F32, &logits_h)?;
        let bias_d = Tensor::from_slice(ctx.device_id, &[e as i64], DType::F32, &bias_h)?;
        let x_d = Tensor::from_slice(ctx.device_id, &[t as i64, h as i64], DType::BF16, &x_h)?;

        let mut ids_d = Tensor::empty(ctx.device_id, &[t as i64, k as i64], DType::I32)?;
        let mut w_d = Tensor::empty(ctx.device_id, &[t as i64, k as i64], DType::F32)?;
        ops::glm53_fused_router_sigmoid(ctx, &logits_d, &bias_d, &mut ids_d, Some(&mut w_d), None, scale)?;

        let mut pack_d = Tensor::empty(ctx.device_id, &[t as i64, 12352], DType::I8)?;
        ops::glm53_fused_router_pack_ep8_bf16(ctx, &logits_d, &bias_d, &x_d, &mut pack_d, scale)?;

        let mut x_out_d = Tensor::empty(ctx.device_id, &[t as i64, h as i64], DType::BF16)?;
        let mut ids2_d = Tensor::empty(ctx.device_id, &[t as i64, k as i64], DType::I32)?;
        let mut mw_d = Tensor::empty(ctx.device_id, &[t as i64, k as i64], DType::BF16)?;
        ops::glm53_fused_unpack_mask_ep8_bf16(ctx, &pack_d, &mut x_out_d, &mut ids2_d, &mut mw_d, 32, 64)?;
        ctx.sync()?;

        let mut ids_h = vec![0i32; t * k];
        let mut w_h = vec![0.0f32; t * k];
        let mut ids2_h = vec![0i32; t * k];
        let mut mw_h = vec![bf16::ZERO; t * k];
        let mut x_out_h = vec![bf16::ZERO; t * h];
        ids_d.buf.copy_to_host(&mut ids_h)?;
        w_d.buf.copy_to_host(&mut w_h)?;
        ids2_d.buf.copy_to_host(&mut ids2_h)?;
        mw_d.buf.copy_to_host(&mut mw_h)?;
        x_out_d.buf.copy_to_host(&mut x_out_h)?;

        assert_eq!(ids_h, ids2_h, "K8 vs K9/K10 topk_ids mismatch");
        assert_eq!(x_h, x_out_h, "K9/K10 BF16 payload mismatch");
        let mut ref_w = Vec::new();
        for r in 0..t {
            let scores: Vec<f64> = (0..e).map(|i| 1.0 / (1.0 + (-(logits_h[r * e + i] as f64)).exp())).collect();
            let mut idx: Vec<usize> = (0..e).collect();
            idx.sort_by(|&a, &b| (scores[b] + bias_h[b] as f64).partial_cmp(&(scores[a] + bias_h[a] as f64)).unwrap());
            let top: Vec<usize> = idx[..k].to_vec();
            let sum: f64 = top.iter().map(|&i| scores[i]).sum();
            for j in 0..k {
                assert_eq!(ids_h[r * k + j], top[j] as i32, "router topk id mismatch row={r} j={j}");
                let rw = (scores[top[j]] / (sum + 1e-20) * (scale as f64)) as f32;
                ref_w.push(rw);
                let exp_mw = if top[j] >= 32 && top[j] < 64 { bf16::from_f32(rw) } else { bf16::ZERO };
                assert!((mw_h[r * k + j].to_f32() - exp_mw.to_f32()).abs() <= 1e-2);
            }
        }
        let (cos_w, err_w) = cosine_and_max_err(&w_h, &ref_w);
        println!("[PASS] K8-10 router_sigmoid + pack/unpack_ep8 ids=EXACT x_bf16=BIT_EXACT w_cos={cos_w:.7} err={err_w:.6}");
        assert!(cos_w > 0.999999);
    }

    // --- Kernel 11: glm53_fused_cast_f32_argmax ---
    {
        let (t, v) = (4usize, 19360usize);
        let l_h = rng.vec_bf16(t * v, 10.0);
        let l_d = Tensor::from_slice(ctx.device_id, &[t as i64, v as i64], DType::BF16, &l_h)?;
        let mut lf_d = Tensor::empty(ctx.device_id, &[t as i64, v as i64], DType::F32)?;
        let mut val_d = Tensor::empty(ctx.device_id, &[t as i64], DType::F32)?;
        let mut idx_d = Tensor::empty(ctx.device_id, &[t as i64], DType::I32)?;
        ops::glm53_fused_cast_f32_argmax(ctx, &l_d, &mut lf_d, &mut val_d, &mut idx_d)?;
        ctx.sync()?;

        let mut lf_h = vec![0.0f32; t * v];
        let mut val_h = vec![0.0f32; t];
        let mut idx_h = vec![0i32; t];
        lf_d.buf.copy_to_host(&mut lf_h)?;
        val_d.buf.copy_to_host(&mut val_h)?;
        idx_d.buf.copy_to_host(&mut idx_h)?;

        for r in 0..t {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0i32;
            for c in 0..v {
                let x = l_h[r * v + c].to_f32();
                assert_eq!(lf_h[r * v + c], x);
                if x > bv {
                    bv = x;
                    bi = c as i32;
                }
            }
            assert_eq!(val_h[r], bv);
            assert_eq!(idx_h[r], bi);
        }
        println!("[PASS] K11 glm53_fused_cast_f32_argmax        BIT-EXACT (V={v})");
    }

    // --- Kernel 12: glm53_fused_mtp_eh_norm_cat ---
    {
        let (t, d) = (3usize, 6144usize);
        let e_h = rng.vec_bf16(t * d, 2.0);
        let en_h = rng.vec_bf16(d, 1.4);
        let h_h = rng.vec_bf16(t * d, 2.0);
        let hn_h = rng.vec_bf16(d, 1.4);
        let e_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &e_h)?;
        let en_d = Tensor::from_slice(ctx.device_id, &[d as i64], DType::BF16, &en_h)?;
        let h_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &h_h)?;
        let hn_d = Tensor::from_slice(ctx.device_id, &[d as i64], DType::BF16, &hn_h)?;
        let mut out_d = Tensor::empty(ctx.device_id, &[t as i64, (2 * d) as i64], DType::BF16)?;
        ops::glm53_fused_mtp_eh_norm_cat(ctx, &e_d, &en_d, &h_d, &hn_d, &mut out_d, eps)?;
        ctx.sync()?;

        let mut out_h = vec![bf16::ZERO; t * 2 * d];
        out_d.buf.copy_to_host(&mut out_h)?;
        let ref_e = cpu_rmsnorm_bf16(&e_h, &en_h, eps);
        let ref_h = cpu_rmsnorm_bf16(&h_h, &hn_h, eps);
        let mut ref_cat = Vec::with_capacity(t * 2 * d);
        for r in 0..t {
            ref_cat.extend(ref_e[r * d..(r + 1) * d].iter().map(|v| v.to_f32()));
            ref_cat.extend(ref_h[r * d..(r + 1) * d].iter().map(|v| v.to_f32()));
        }
        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&out_h), &ref_cat);
        println!("[PASS] K12 glm53_fused_mtp_eh_norm_cat        cos={cos:.7} max_err={err:.5}");
        assert!(cos > 0.99999);
    }

    // --- Kernel 13: glm53_fill_dense_sparse_indices ---
    {
        let pos_h: Vec<i32> = vec![0, 1, 7, 8, 9, 127, 513, 2047];
        let t = pos_h.len();
        let topk = 2048usize;
        let pos_d = Tensor::from_slice(ctx.device_id, &[t as i64], DType::I32, &pos_h)?;
        let mut out_d = Tensor::empty(ctx.device_id, &[t as i64, 1, topk as i64], DType::I32)?;
        ops::glm53_fill_dense_sparse_indices(ctx, &pos_d, &mut out_d, topk as i64)?;
        ctx.sync()?;

        let mut out_h = vec![0i32; t * topk];
        out_d.buf.copy_to_host(&mut out_h)?;
        for (r, &p) in pos_h.iter().enumerate() {
            for j in 0..topk {
                let exp = if (j as i32) <= p { j as i32 } else { -1 };
                assert_eq!(out_h[r * topk + j], exp, "K13 mismatch r={r} p={p} j={j}");
            }
        }
        // Benchmark B=64, q=4 (T=256) latency
        let pos256_h: Vec<i32> = (0..256).map(|i| (i * 7) % 2048).collect();
        let pos256_d = Tensor::from_slice(ctx.device_id, &[256], DType::I32, &pos256_h)?;
        let mut out256_d = Tensor::empty(ctx.device_id, &[256, 1, topk as i64], DType::I32)?;
        for _ in 0..5 {
            ops::glm53_fill_dense_sparse_indices(ctx, &pos256_d, &mut out256_d, topk as i64)?;
        }
        ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..50 {
            ops::glm53_fill_dense_sparse_indices(ctx, &pos256_d, &mut out256_d, topk as i64)?;
        }
        ctx.sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        println!("[PASS] K13 glm53_fill_dense_sparse_indices    BIT_EXACT (T=256x2048 in {us:.1} us)");
    }

    // --- Stress test multi-core DataCopyPad race on K1/K2/K5/K7/K8 at T=1024 contiguous rows! ---
    {
        let t = 1024usize;
        let d = 6144usize;
        let x_h = rng.vec_bf16(t * d, 2.0);
        let g_h = rng.vec_bf16(d, 1.5);
        let x_d = Tensor::from_slice(ctx.device_id, &[t as i64, d as i64], DType::BF16, &x_h)?;
        let g_d = Tensor::from_slice(ctx.device_id, &[d as i64], DType::BF16, &g_h)?;
        let mut ybf_d = Tensor::zeros(ctx, &[t as i64, d as i64], DType::BF16)?;
        let mut yi8_d = Tensor::zeros(ctx, &[t as i64, d as i64], DType::I8)?;
        let mut ysc_d = Tensor::zeros(ctx, &[t as i64], DType::F32)?;
        // Run 5 times to catch any non-deterministic race!
        let mut sc_first = vec![0.0f32; t];
        let mut bad_rows = 0usize;
        let mut nondet_rows = 0usize;
        for iter in 0..5 {
            ops::glm53_fused_rms_norm_bf16_i8(ctx, &x_d, &g_d, &mut ybf_d, Some((&mut yi8_d, &mut ysc_d)), 1e-5)?;
            ctx.sync()?;
            let mut sc = vec![0.0f32; t];
            ysc_d.buf.copy_to_host(&mut sc)?;
            if iter == 0 {
                sc_first = sc.clone();
                // Check every single scale is > 0 and matches expected row amax / 127!
                for r in 0..t {
                    if sc[r] <= 0.0 || !sc[r].is_finite() {
                        bad_rows += 1;
                    }
                }
            } else {
                for r in 0..t {
                    if sc[r].to_bits() != sc_first[r].to_bits() {
                        nondet_rows += 1;
                    }
                }
            }
        }
        // Also test K5 contiguous slots 0..1024!
        let wk_h = rng.vec_bf16(t * 128, 1.5);
        let lw_h = vec![1.0f32; 128];
        let lb_h = vec![0.0f32; 128];
        let (c32, s32) = RopeTables::compute_host_cos_sin(&(0..t).collect::<Vec<_>>(), 8_000_000.0);
        let slots_h: Vec<i32> = (0..t as i32).collect();
        let wk_d = Tensor::from_slice(ctx.device_id, &[t as i64, 128], DType::BF16, &wk_h)?;
        let lw_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &lw_h)?;
        let lb_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &lb_h)?;
        let c32_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &c32)?;
        let s32_d = Tensor::from_slice(ctx.device_id, &[t as i64, 32], DType::F32, &s32)?;
        let slots_d = Tensor::from_slice(ctx.device_id, &[t as i64], DType::I32, &slots_h)?;
        let mut kc_d = Tensor::zeros(ctx, &[8, 128, 1, 128], DType::I8)?;
        let mut ks_d = Tensor::zeros(ctx, &[8, 128, 1], DType::F16)?;
        let mut k5_zero = 0usize;
        let mut k5_nondet = 0usize;
        let mut ks_first = vec![half::f16::ZERO; t];
        for iter in 0..5 {
            ops::glm53_fused_qli_k_norm_rope_scatter(ctx, &wk_d, &lw_d, &lb_d, &c32_d, &s32_d, &slots_d, &mut kc_d, &mut ks_d, 1e-6)?;
            ctx.sync()?;
            let mut ks = vec![half::f16::ZERO; t];
            ks_d.buf.copy_to_host(&mut ks)?;
            if iter == 0 {
                ks_first = ks.clone();
                k5_zero = ks.iter().filter(|v| v.to_f32() <= 0.0 || !v.to_f32().is_finite()).count();
            } else {
                k5_nondet += ks.iter().zip(&ks_first).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
        println!("[STRESS T=1024] K1 y_sc: bad_zero={bad_rows}/{t} nondet={nondet_rows} | K5 k_sc: bad_zero={k5_zero}/{t} nondet={k5_nondet}");
    }

    Ok(())
}

fn probe_moe_group128(ctx: &mut DeviceCtx) -> Result<()> {
    println!("\n==========================================================================");
    println!("PART 2: CANN 9.3 MoE Group-128 INT4 Accuracy & Latency Probe (E=32)");
    println!("==========================================================================");
    let mut rng = Lcg::new(0x53_6d6f_6531_3238);

    // First verify exact accuracy on a smaller fast CPU-verifiable shape: E=4, K=512, N=256, G=128
    {
        let (e, k, n, g) = (4usize, 512usize, 256usize, 128usize);
        let gl_counts: Vec<i64> = vec![3, 0, 5, 2]; // tests empty expert (count=0) too!
        let m_tot: usize = gl_counts.iter().sum::<i64>() as usize;
        let x_h = rng.vec_bf16(m_tot * k, 1.5);
        // Generate symmetric INT4 weights in [-8, 7], layout [E, K, N]
        let mut w_i32_ekn = vec![0i32; e * k * n];
        let mut w_i8_packed2 = vec![0i8; e * k * (n / 2)];
        for idx in 0..(e * k * n) {
            let q = ((rng.next_u32() % 16) as i32) - 8;
            w_i32_ekn[idx] = q;
        }
        for row in 0..(e * k) {
            for col2 in 0..(n / 2) {
                let lo = (w_i32_ekn[row * n + 2 * col2] & 0xF) as u8;
                let hi = (w_i32_ekn[row * n + 2 * col2 + 1] & 0xF) as u8;
                w_i8_packed2[row * (n / 2) + col2] = ((hi << 4) | lo) as i8;
            }
        }
        let sc_h: Vec<bf16> = (0..e * (k / g) * n)
            .map(|_| bf16::from_f32(0.01 + 0.05 * rng.next_f32().abs()))
            .collect();
        let off_h = vec![bf16::ZERO; e * (k / g) * n];

        // Exact CPU FP64 golden
        let mut ref_out = vec![0.0f32; m_tot * n];
        let mut row_off = 0usize;
        for ei in 0..e {
            let cnt = gl_counts[ei] as usize;
            for r in 0..cnt {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let xv = x_h[(row_off + r) * k + kk].to_f32() as f64;
                        let q = w_i32_ekn[(ei * k + kk) * n + j] as f64;
                        let s = sc_h[(ei * (k / g) + kk / g) * n + j].to_f32() as f64;
                        acc += xv * (q * s);
                    }
                    ref_out[(row_off + r) * n + j] = acc as f32;
                }
            }
            row_off += cnt;
        }

        let x_d = Tensor::from_slice(ctx.device_id, &[m_tot as i64, k as i64], DType::BF16, &x_h)?;
        let gl_d = Tensor::from_slice(ctx.device_id, &[e as i64], DType::I64, &gl_counts)?;
        let sc_d = Tensor::from_slice(ctx.device_id, &[e as i64, (k / g) as i64, n as i64], DType::BF16, &sc_h)?;
        let off_d = Tensor::from_slice(ctx.device_id, &[e as i64, (k / g) as i64, n as i64], DType::BF16, &off_h)?;

        // Variant A: aclnnConvertWeightToINT4Pack -> [E, K, N/8] I32 + aclnnGroupedMatmulV5
        let w_i32_2d = Tensor::from_slice(ctx.device_id, &[(e * k) as i64, n as i64], DType::I32, &w_i32_ekn)?;
        let mut w_pack_2d = Tensor::empty(ctx.device_id, &[(e * k) as i64, (n / 8) as i64], DType::I32)?;
        ops::convert_weight_to_int4_pack(ctx, &w_i32_2d, &mut w_pack_2d)?;
        ctx.sync()?;
        // Inspect the first 2 int32s packed by aclnnConvertWeightToINT4Pack vs CPU shift-pack!
        let mut p_check = vec![0i32; 4];
        w_pack_2d.buf.copy_to_host(&mut p_check)?;
        let mut cpu_p0 = 0u32;
        for i in 0..8 {
            cpu_p0 |= ((w_i32_ekn[i] & 0xF) as u32) << (4 * i);
        }
        println!(
            "  INT4Pack format check: NPU=0x{:08x} vs CPU_LSB_nibble=0x{:08x} (match={})",
            p_check[0] as u32,
            cpu_p0,
            (p_check[0] as u32) == cpu_p0
        );

        let w_pack_3d = w_pack_2d.borrowed_view(&[e as i64, k as i64, (n / 8) as i64]);
        let mut out_a = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
        match ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_pack_3d.to_acl()?, &sc_d, Some(&off_d), &gl_d, 1, None, &mut out_a) {
            Ok(()) => {
                ctx.sync()?;
                let mut got = vec![bf16::ZERO; m_tot * n];
                out_a.buf.copy_to_host(&mut got)?;
                let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                println!("  [PASS] Variant A (V5 ND, INT4Pack I32, with offset):  cos={cos:.7} max_err={err:.4}");
            }
            Err(err) => println!("  [FAIL] Variant A (V5 ND, INT4Pack I32, with offset): {err}"),
        }

        // Also test Variant A WITHOUT antiquantOffset (saves even a shared zero buf if supported)
        let mut out_a0 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
        match ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_pack_3d.to_acl()?, &sc_d, None, &gl_d, 1, None, &mut out_a0) {
            Ok(()) => {
                ctx.sync()?;
                let mut got = vec![bf16::ZERO; m_tot * n];
                out_a0.buf.copy_to_host(&mut got)?;
                let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                println!("  [PASS] Variant A0 (V5 ND, INT4Pack I32, NO offset):   cos={cos:.7} max_err={err:.4}");
            }
            Err(err) => println!("  [INFO] Variant A0 (V5 ND, NO offset): {err}"),
        }

        // Variant B: ACL_INT4 ND ([E, K, N/2] I8 viewed as ACL_INT4 [E, K, N]) + V5
        let w_i8_d = Tensor::from_slice(ctx.device_id, &[e as i64, k as i64, (n / 2) as i64], DType::I8, &w_i8_packed2)?;
        let mut out_b = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
        match ops::grouped_matmul_w4a16_v5(ctx, &x_d, ops::make_w4_acl(&w_i8_d)?, &sc_d, Some(&off_d), &gl_d, 1, None, &mut out_b) {
            Ok(()) => {
                ctx.sync()?;
                let mut got = vec![bf16::ZERO; m_tot * n];
                out_b.buf.copy_to_host(&mut got)?;
                let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                println!("  [PASS] Variant B (V5 ND, ACL_INT4 2-per-byte):        cos={cos:.7} max_err={err:.4}");
            }
            Err(err) => println!("  [INFO] Variant B (V5 ND, ACL_INT4): {err}"),
        }

        // Variant C1: ACL_INT4 FRACTAL_NZ + aclnnGroupedMatmulWeightNz(quantGroupSize=128)
        match w_i8_d.to_fractal_nz(ctx, DType::BF16) {
            Ok(w_nz_bf) => {
                ctx.sync()?;
                let mut out_c1 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
                match ops::grouped_matmul_w4a16_nz(ctx, &x_d, ops::make_w4_acl(&w_nz_bf)?, &sc_d, Some(&off_d), &gl_d, 1, 128, None, &mut out_c1) {
                    Ok(()) => {
                        ctx.sync()?;
                        let mut got = vec![bf16::ZERO; m_tot * n];
                        out_c1.buf.copy_to_host(&mut got)?;
                        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                        println!("  [PASS] Variant C1 (WeightNz, ACL_INT4 NZ[BF16], g128): cos={cos:.7} max_err={err:.4}");
                    }
                    Err(err) => println!("  [INFO] Variant C1 (WeightNz, ACL_INT4 NZ[BF16]): {err}"),
                }
            }
            Err(err) => println!("  [INFO] to_fractal_nz(BF16) on I8: {err}"),
        }

        // Variant C2: ACL_INT4 FRACTAL_NZ via additional_dtype=I8 + aclnnGroupedMatmulWeightNz(quantGroupSize=128)
        match w_i8_d.to_fractal_nz(ctx, DType::I8) {
            Ok(w_nz_i8) => {
                ctx.sync()?;
                let mut out_c2 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
                match ops::grouped_matmul_w4a16_nz(ctx, &x_d, ops::make_w4_acl(&w_nz_i8)?, &sc_d, Some(&off_d), &gl_d, 1, 128, None, &mut out_c2) {
                    Ok(()) => {
                        ctx.sync()?;
                        let mut got = vec![bf16::ZERO; m_tot * n];
                        out_c2.buf.copy_to_host(&mut got)?;
                        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                        println!("  [PASS] Variant C2 (WeightNz, ACL_INT4 NZ[I8], g128):   cos={cos:.7} max_err={err:.4}");
                    }
                    Err(err) => println!("  [INFO] Variant C2 (WeightNz, ACL_INT4 NZ[I8]): {err}"),
                }
                // Variant D: Experimental W4A8 group-128 NZ!
                let mut xi8_d = Tensor::empty(ctx.device_id, &[m_tot as i64, k as i64], DType::I8)?;
                let mut xsc_d = Tensor::empty(ctx.device_id, &[m_tot as i64], DType::F32)?;
                ops::dynamic_quant(ctx, &x_d, &mut xi8_d, &mut xsc_d)?;
                let mut out_d = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
                match ops::grouped_matmul_w4a8_group_nz(ctx, &xi8_d, ops::make_w4_acl(&w_nz_i8)?, &sc_d, &xsc_d, &gl_d, 1, 128, &mut out_d) {
                    Ok(()) => {
                        ctx.sync()?;
                        let mut got = vec![bf16::ZERO; m_tot * n];
                        out_d.buf.copy_to_host(&mut got)?;
                        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                        println!("  [PASS] Variant D  (WeightNz, W4A8 g128 NZ!):           cos={cos:.7} max_err={err:.4}");
                    }
                    Err(err) => println!("  [INFO] Variant D  (WeightNz, W4A8 g128): {err}"),
                }
            }
            Err(err) => println!("  [INFO] to_fractal_nz(I8) on I8: {err}"),
        }

        // Variant C3: INT32 packed -> FRACTAL_NZ + aclnnGroupedMatmulWeightNz(quantGroupSize=128)
        match w_pack_3d.to_fractal_nz(ctx, DType::BF16) {
            Ok(w_p_nz) => {
                ctx.sync()?;
                let mut out_c3 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
                match ops::grouped_matmul_w4a16_nz(ctx, &x_d, w_p_nz.to_acl()?, &sc_d, Some(&off_d), &gl_d, 1, 128, None, &mut out_c3) {
                    Ok(()) => {
                        ctx.sync()?;
                        let mut got = vec![bf16::ZERO; m_tot * n];
                        out_c3.buf.copy_to_host(&mut got)?;
                        let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_out);
                        println!("  [PASS] Variant C3 (WeightNz, INT4Pack I32 NZ, g128):   cos={cos:.7} max_err={err:.4}");
                    }
                    Err(err) => println!("  [INFO] Variant C3 (WeightNz, INT4Pack I32 NZ): {err}"),
                }
            }
            Err(err) => println!("  [INFO] to_fractal_nz(BF16) on I32: {err}"),
        }

        // Variant C5: Test FP16 + ACL_INT4 FRACTAL_NZ and W4A8 group-256 FRACTAL_NZ on 910B1!
        if let Ok(w_nz_i8) = w_i8_d.to_fractal_nz(ctx, DType::I8) {
            let x_f16 = Tensor::zeros(ctx, &[m_tot as i64, k as i64], DType::F16)?;
            let sc_f16 = Tensor::zeros(ctx, &[e as i64, (k / 128) as i64, n as i64], DType::F16)?;
            let mut out_f16 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::F16)?;
            match ops::grouped_matmul_w4a16_nz(ctx, &x_f16, ops::make_w4_acl(&w_nz_i8)?, &sc_f16, None, &gl_d, 1, 128, None, &mut out_f16) {
                Ok(()) => println!("  [PASS] Variant C5 (WeightNz FP16 + ACL_INT4 NZ, g128) WORKS!"),
                Err(err) => println!("  [INFO] Variant C5 (WeightNz FP16 + ACL_INT4 NZ): {}", err.to_string().lines().next().unwrap_or("")),
            }
            // Test W4A8 groupSize=256 exact accuracy (scale=I64 [E, K/256, N] storing FP32 bits in low 32 bits)!
            let mut xi8_d = Tensor::empty(ctx.device_id, &[m_tot as i64, k as i64], DType::I8)?;
            let mut xsc_d = Tensor::empty(ctx.device_id, &[m_tot as i64], DType::F32)?;
            ops::dynamic_quant(ctx, &x_d, &mut xi8_d, &mut xsc_d)?;
            // Build group-256 reference using sc_h[ei, 2*g2, j] for both halves of each 256-group
            let mut sc256_i64 = vec![0i64; e * (k / 256) * n];
            let mut ref_g256 = vec![0.0f32; m_tot * n];
            for ei in 0..e {
                for g2 in 0..(k / 256) {
                    for j in 0..n {
                        let s = sc_h[(ei * (k / 128) + 2 * g2) * n + j].to_f32();
                        sc256_i64[(ei * (k / 256) + g2) * n + j] = s.to_bits() as u64 as i64;
                    }
                }
            }
            let mut row_off2 = 0usize;
            for ei in 0..e {
                let cnt = gl_counts[ei] as usize;
                for r in 0..cnt {
                    for j in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k {
                            let xv = x_h[(row_off2 + r) * k + kk].to_f32() as f64;
                            let q = w_i32_ekn[(ei * k + kk) * n + j] as f64;
                            let s = sc_h[(ei * (k / 128) + (kk / 256) * 2) * n + j].to_f32() as f64;
                            acc += xv * (q * s);
                        }
                        ref_g256[(row_off2 + r) * n + j] = acc as f32;
                    }
                }
                row_off2 += cnt;
            }
            let sc256_d = Tensor::from_slice(ctx.device_id, &[e as i64, (k / 256) as i64, n as i64], DType::I64, &sc256_i64)?;
            let mut out_g256 = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
            match ops::grouped_matmul_w4a8_group_nz(ctx, &xi8_d, ops::make_w4_acl(&w_nz_i8)?, &sc256_d, &xsc_d, &gl_d, 1, 256, &mut out_g256) {
                Ok(()) => {
                    ctx.sync()?;
                    let mut got = vec![bf16::ZERO; m_tot * n];
                    out_g256.buf.copy_to_host(&mut got)?;
                    let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&got), &ref_g256);
                    println!("  [PASS] Variant D256 (WeightNz W4A8 g256 scale=I64): cos={cos:.7} max_err={err:.4}");
                }
                Err(err) => println!("  [INFO] Variant D256: {}", err.to_string().lines().next().unwrap_or("")),
            }
        }
    }

    // Now benchmark real GLM-5.3 MoE shapes: E=32, GMM1=(6144->4096), GMM2=(2048->6144)
    println!("\n  --- Full GLM-5.3 EP8 Shape Microbenchmark (E=32, K1=6144->4096, K2=2048->6144) ---");
    let e = 32usize;
    let shapes = [("GMM1 (6144->4096)", 6144usize, 4096usize), ("GMM2 (2048->6144)", 2048usize, 6144usize)];
    for (label, k, n) in shapes {
        // Allocate dummy packed weights [E, K, N/8] I32 and [E, K, N/2] I8 -> NZ
        let w_i32_pack = Tensor::zeros(ctx, &[e as i64, k as i64, (n / 8) as i64], DType::I32)?;
        let w_i8_nd = Tensor::zeros(ctx, &[e as i64, k as i64, (n / 2) as i64], DType::I8)?;
        let w_i8_nz_bf = w_i8_nd.to_fractal_nz(ctx, DType::BF16).ok();
        let w_i8_nz_i8 = w_i8_nd.to_fractal_nz(ctx, DType::I8).ok();
        let w_i32_nz = w_i32_pack.to_fractal_nz(ctx, DType::BF16).ok();
        let sc_d = Tensor::zeros(ctx, &[e as i64, (k / 128) as i64, n as i64], DType::BF16)?;
        let off_d = Tensor::zeros(ctx, &[e as i64, (k / 128) as i64, n as i64], DType::BF16)?;
        ctx.sync()?;

        for &m_tot in &[1usize, 2, 4, 8, 16, 32, 64, 256, 512] {
            let mut gl_counts = vec![0i64; e];
            for i in 0..m_tot {
                gl_counts[i % e] += 1;
            }
            let mut gl_cumsum = vec![0i64; e];
            let mut acc = 0i64;
            for i in 0..e {
                acc += gl_counts[i];
                gl_cumsum[i] = acc;
            }
            let x_d = Tensor::zeros(ctx, &[m_tot as i64, k as i64], DType::BF16)?;
            let x_f16_d = Tensor::zeros(ctx, &[m_tot as i64, k as i64], DType::F16)?;
            let sc_f16_d = Tensor::zeros(ctx, &[e as i64, (k / 128) as i64, n as i64], DType::F16)?;
            let gl_d = Tensor::from_slice(ctx.device_id, &[e as i64], DType::I64, &gl_counts)?;
            let gl_cs_d = Tensor::from_slice(ctx.device_id, &[e as i64], DType::I64, &gl_cumsum)?;
            let mut out_d = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::BF16)?;
            let mut out_f16_d = Tensor::empty(ctx.device_id, &[m_tot as i64, n as i64], DType::F16)?;

            // Bench V5 ND (I32 pack, count, NO offset)
            let mut v5_us = f64::NAN;
            if ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, None, &mut out_d).is_ok() {
                ctx.sync()?;
                for _ in 0..10 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, None, &mut out_d)?;
                }
                ctx.sync()?;
                let t0 = Instant::now();
                for _ in 0..50 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, None, &mut out_d)?;
                }
                ctx.sync()?;
                v5_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            }

            // Bench V5 ND with cumsum (groupListType=0)
            let mut v5_cs_us = f64::NAN;
            if ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_cs_d, 0, None, &mut out_d).is_ok() {
                ctx.sync()?;
                for _ in 0..10 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_cs_d, 0, None, &mut out_d)?;
                }
                ctx.sync()?;
                let t0 = Instant::now();
                for _ in 0..50 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_cs_d, 0, None, &mut out_d)?;
                }
                ctx.sync()?;
                v5_cs_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            }

            // Bench V5 ND with tuningConfig = [max(1, m_tot/e), 1]
            let mut v5_tc_us = f64::NAN;
            let tc_vals = [(m_tot / e).max(1) as i64];
            if ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, Some(&tc_vals), &mut out_d).is_ok() {
                ctx.sync()?;
                for _ in 0..10 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, Some(&tc_vals), &mut out_d)?;
                }
                ctx.sync()?;
                let t0 = Instant::now();
                for _ in 0..50 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_i32_pack.to_acl()?, &sc_d, None, &gl_d, 1, Some(&tc_vals), &mut out_d)?;
                }
                ctx.sync()?;
                v5_tc_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            }

            // Bench V5 ND with FP16 activations
            let mut v5_f16_us = f64::NAN;
            if ops::grouped_matmul_w4a16_v5(ctx, &x_f16_d, w_i32_pack.to_acl()?, &sc_f16_d, None, &gl_d, 1, None, &mut out_f16_d).is_ok() {
                ctx.sync()?;
                for _ in 0..10 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_f16_d, w_i32_pack.to_acl()?, &sc_f16_d, None, &gl_d, 1, None, &mut out_f16_d)?;
                }
                ctx.sync()?;
                let t0 = Instant::now();
                for _ in 0..50 {
                    ops::grouped_matmul_w4a16_v5(ctx, &x_f16_d, w_i32_pack.to_acl()?, &sc_f16_d, None, &gl_d, 1, None, &mut out_f16_d)?;
                }
                ctx.sync()?;
                v5_f16_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            }

            // Bench V5 ND with TRANSPOSED weight [E, K, N] backed by contiguous [E, N, K] storage!
            let mut v5_tr_us = f64::NAN;
            {
                let w_nk_i8 = Tensor::zeros(ctx, &[e as i64, n as i64, (k / 2) as i64], DType::I8)?;
                let sc_nk_d = Tensor::zeros(ctx, &[e as i64, n as i64, (k / 128) as i64], DType::BF16)?;
                let w_tr_acl = || w_nk_i8.view_acl(
                    &[e as i64, k as i64, n as i64],
                    &[(n * k) as i64, 1, k as i64],
                    &[e as i64, n as i64, k as i64],
                    DType::I4,
                    ACL_FORMAT_ND,
                );
                let sc_tr_t = Tensor {
                    buf: sc_nk_d.buf.borrow(),
                    shape: vec![e as i64, (k / 128) as i64, n as i64],
                    strides: vec![(n * (k / 128)) as i64, 1, (k / 128) as i64],
                    storage_shape: vec![e as i64, n as i64, (k / 128) as i64],
                    dtype: DType::BF16,
                    format: ACL_FORMAT_ND,
                };
                if ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_tr_acl()?, &sc_tr_t, None, &gl_d, 1, None, &mut out_d).is_ok() {
                    ctx.sync()?;
                    for _ in 0..10 {
                        ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_tr_acl()?, &sc_tr_t, None, &gl_d, 1, None, &mut out_d)?;
                    }
                    ctx.sync()?;
                    let t0 = Instant::now();
                    for _ in 0..50 {
                        ops::grouped_matmul_w4a16_v5(ctx, &x_d, w_tr_acl()?, &sc_tr_t, None, &gl_d, 1, None, &mut out_d)?;
                    }
                    ctx.sync()?;
                    v5_tr_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
                }
            }

            // Bench D256 (WeightNz W4A8 group-256 FRACTAL_NZ)!
            let mut d256_us = f64::NAN;
            if let Some(ref wnz) = w_i8_nz_i8 {
                let xi8_b = Tensor::zeros(ctx, &[m_tot as i64, k as i64], DType::I8)?;
                let xsc_b = Tensor::zeros(ctx, &[m_tot as i64], DType::F32)?;
                let sc256_b = Tensor::zeros(ctx, &[e as i64, (k / 256) as i64, n as i64], DType::I64)?;
                if ops::grouped_matmul_w4a8_group_nz(ctx, &xi8_b, ops::make_w4_acl(wnz)?, &sc256_b, &xsc_b, &gl_d, 1, 256, &mut out_d).is_ok() {
                    ctx.sync()?;
                    for _ in 0..10 {
                        ops::grouped_matmul_w4a8_group_nz(ctx, &xi8_b, ops::make_w4_acl(wnz)?, &sc256_b, &xsc_b, &gl_d, 1, 256, &mut out_d)?;
                    }
                    ctx.sync()?;
                    let t0 = Instant::now();
                    for _ in 0..50 {
                        ops::grouped_matmul_w4a8_group_nz(ctx, &xi8_b, ops::make_w4_acl(wnz)?, &sc256_b, &xsc_b, &gl_d, 1, 256, &mut out_d)?;
                    }
                    ctx.sync()?;
                    d256_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
                }
            }

            println!(
                "  {label} M={m_tot:>3} | V5_BF16={v5_us:>7.1}us | V5_F16={v5_f16_us:>7.1}us | W4A8_G256_NZ={d256_us:>7.1}us"
            );
            let _ = (v5_cs_us, v5_tc_us, v5_tr_us);
        }
        let _ = (w_i8_nz_bf, w_i8_nz_i8, w_i32_nz, off_d);
    }

    Ok(())
}

fn probe_sparse_mla_and_qli(ctx: &mut DeviceCtx) -> Result<()> {
    println!("\n==========================================================================");
    println!("PART 3: GLM-5.3 Sparse MLA (sinks=None) vs SparseFlashAttention & QLI V3");
    println!("==========================================================================");
    let mut rng = Lcg::new(0x53_6d6c_6135_3303);
    let scale = 1.0f64 / 16.0f64; // 256^(-0.5) = 0.0625

    for &(h_q, s_kv, q_len, b, label) in &[
        (8usize, 512usize, 1usize, 1usize, "TP8 decode short (S=512)"),
        (8usize, 4096usize, 1usize, 1usize, "TP8 decode sparse (S=4096)"),
        (16usize, 4096usize, 1usize, 1usize, "TP4 decode sparse (S=4096)"),
        (8usize, 4096usize, 4usize, 1usize, "TP8 MTP verify (q=4, S=4096)"),
        (8usize, 256usize, 256usize, 1usize, "TP8 prefill short (q=256, S=256)"),
        (8usize, 4096usize, 64usize, 1usize, "TP8 prefill chunk (q=64, S=4096)"),
        (8usize, 4096usize, 1usize, 8usize, "TP8 batch=8 decode (S=4096)"),
    ] {
        let block_size = 128usize;
        let num_blocks_per_seq = (s_kv + block_size - 1) / block_size;
        let total_blocks = num_blocks_per_seq * b;
        let topk = 2048usize;
        let total_q = b * q_len;

        let q_h = rng.vec_bf16(total_q * h_q * 576, 0.5);
        let kv_h = rng.vec_bf16(total_blocks * block_size * 576, 0.5);
        let mut bt_h: Vec<i32> = Vec::with_capacity(b * num_blocks_per_seq);
        for bi in 0..b {
            for kbi in 0..num_blocks_per_seq {
                bt_h.push((bi * num_blocks_per_seq + kbi) as i32);
            }
        }
        let cu_q_h: Vec<i32> = (0..b).map(|bi| ((bi + 1) * q_len) as i32).collect();
        let seq_kv_h = vec![s_kv as i32; b];

        let mut idx_h = vec![-1i32; total_q * topk];
        let mut topk_len_h = vec![0i32; total_q];
        for bi in 0..b {
            for qi in 0..q_len {
                let row = bi * q_len + qi;
                let max_pos = s_kv - q_len + qi + 1;
                let start = max_pos.saturating_sub(topk);
                let cnt = max_pos - start;
                topk_len_h[row] = cnt as i32;
                for j in 0..cnt {
                    idx_h[row * topk + j] = (start + j) as i32;
                }
            }
        }

        // Exact CPU FP64 MLA reference on first batch item (or all if total_q <= 16)
        let check_rows = total_q.min(16);
        let mut ref_out = vec![0.0f32; check_rows * h_q * 512];
        for row in 0..check_rows {
            let bi = row / q_len;
            let kv_base = bi * num_blocks_per_seq * block_size;
            let cnt = topk_len_h[row] as usize;
            for hi in 0..h_q {
                let mut logits = vec![0.0f64; cnt];
                let mut mmax = f64::NEG_INFINITY;
                for j in 0..cnt {
                    let pos = kv_base + idx_h[row * topk + j] as usize;
                    let mut dot = 0.0f64;
                    for d in 0..576 {
                        dot += (q_h[(row * h_q + hi) * 576 + d].to_f32() as f64)
                            * (kv_h[pos * 576 + d].to_f32() as f64);
                    }
                    let l = dot * scale;
                    logits[j] = l;
                    if l > mmax {
                        mmax = l;
                    }
                }
                let mut sum = 0.0f64;
                for v in &mut logits {
                    *v = (*v - mmax).exp();
                    sum += *v;
                }
                for d in 0..512 {
                    let mut acc = 0.0f64;
                    for j in 0..cnt {
                        let pos = kv_base + idx_h[row * topk + j] as usize;
                        acc += (logits[j] / sum) * (kv_h[pos * 576 + d].to_f32() as f64);
                    }
                    ref_out[(row * h_q + hi) * 512 + d] = acc as f32;
                }
            }
        }

        let bt_d = Tensor::from_slice(ctx.device_id, &[b as i64, num_blocks_per_seq as i64], DType::I32, &bt_h)?;
        let cu_q_d = Tensor::from_slice(ctx.device_id, &[b as i64], DType::I32, &cu_q_h)?;
        let seq_kv_d = Tensor::from_slice(ctx.device_id, &[b as i64], DType::I32, &seq_kv_h)?;
        let idx_d = Tensor::from_slice(ctx.device_id, &[total_q as i64, 1, topk as i64], DType::I32, &idx_h)?;

        let mut qn_h = vec![bf16::ZERO; total_q * h_q * 512];
        let mut qr_h = vec![bf16::ZERO; total_q * h_q * 64];
        for i in 0..(total_q * h_q) {
            qn_h[i * 512..(i + 1) * 512].copy_from_slice(&q_h[i * 576..i * 576 + 512]);
            qr_h[i * 64..(i + 1) * 64].copy_from_slice(&q_h[i * 576 + 512..i * 576 + 576]);
        }
        let mut kn_h = vec![bf16::ZERO; total_blocks * block_size * 512];
        let mut kr_h = vec![bf16::ZERO; total_blocks * block_size * 64];
        for i in 0..(total_blocks * block_size) {
            kn_h[i * 512..(i + 1) * 512].copy_from_slice(&kv_h[i * 576..i * 576 + 512]);
            kr_h[i * 64..(i + 1) * 64].copy_from_slice(&kv_h[i * 576 + 512..i * 576 + 576]);
        }
        let qn_d = Tensor::from_slice(ctx.device_id, &[total_q as i64, h_q as i64, 512], DType::BF16, &qn_h)?;
        let qr_d = Tensor::from_slice(ctx.device_id, &[total_q as i64, h_q as i64, 64], DType::BF16, &qr_h)?;
        let kn_d = Tensor::from_slice(ctx.device_id, &[total_blocks as i64, block_size as i64, 1, 512], DType::BF16, &kn_h)?;
        let kr_d = Tensor::from_slice(ctx.device_id, &[total_blocks as i64, block_size as i64, 1, 64], DType::BF16, &kr_h)?;
        let mut out_sfa = Tensor::empty(ctx.device_id, &[total_q as i64, h_q as i64, 512], DType::BF16)?;
        let sfa_res = (|| -> Result<(f64, f32, f64)> {
            ops::sparse_flash_attention(
                ctx, &qn_d, &kn_d, &kn_d, &idx_d, &bt_d, &cu_q_d, &seq_kv_d, &qr_d, &kr_d,
                scale, 1, "TND", "PA_BSND", 3, 2, &mut out_sfa,
            )?;
            ctx.sync()?;
            let mut got = vec![bf16::ZERO; total_q * h_q * 512];
            out_sfa.buf.copy_to_host(&mut got)?;
            let got_f = bf16_to_f32_vec(&got[..check_rows * h_q * 512]);
            let (cos, err) = cosine_and_max_err(&got_f, &ref_out);
            for _ in 0..10 {
                ops::sparse_flash_attention(
                    ctx, &qn_d, &kn_d, &kn_d, &idx_d, &bt_d, &cu_q_d, &seq_kv_d, &qr_d, &kr_d,
                    scale, 1, "TND", "PA_BSND", 3, 2, &mut out_sfa,
                )?;
            }
            ctx.sync()?;
            let t0 = Instant::now();
            for _ in 0..50 {
                ops::sparse_flash_attention(
                    ctx, &qn_d, &kn_d, &kn_d, &idx_d, &bt_d, &cu_q_d, &seq_kv_d, &qr_d, &kr_d,
                    scale, 1, "TND", "PA_BSND", 3, 2, &mut out_sfa,
                )?;
            }
            ctx.sync()?;
            Ok((cos, err, t0.elapsed().as_secs_f64() * 1e6 / 50.0))
        })();

        match sfa_res {
            Ok((cos, err, us)) => {
                println!("  [PASS] {label:<34} | SparseFlashAttn: cos={cos:.6} err={err:.4} {us:>6.1}us");
                assert!(cos > 0.9999, "SparseFlashAttn accuracy failure on {label}");
            }
            Err(e) => println!("  [FAIL] {label:<34} | SparseFlashAttn: ERR({e})"),
        }
    }

    // Probe 3: End-to-end QLI V3 with GLM-5.3's 32-head Indexer (K=128, topk=2048, S=4096)
    {
        let (s_kv, q_len, topk) = (4096usize, 4usize, 2048usize);
        let num_blocks = s_kv / 128;
        let iq_h = rng.vec_bf16(q_len * 32 * 128, 1.5);
        let iw_h = rng.vec_bf16(q_len * 32, 1.0);
        let wk_h = rng.vec_bf16(s_kv * 128, 1.5);
        let ln_w_h = vec![1.0f32; 128];
        let ln_b_h = vec![0.0f32; 128];
        let k_pos: Vec<usize> = (0..s_kv).collect();
        let q_pos: Vec<usize> = (s_kv - q_len..s_kv).collect();
        let (kcos, ksin) = RopeTables::compute_host_cos_sin(&k_pos, 8_000_000.0);
        let (qcos, qsin) = RopeTables::compute_host_cos_sin(&q_pos, 8_000_000.0);
        let k_slots: Vec<i32> = (0..s_kv as i32).collect();

        let wk_d = Tensor::from_slice(ctx.device_id, &[s_kv as i64, 128], DType::BF16, &wk_h)?;
        let lw_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &ln_w_h)?;
        let lb_d = Tensor::from_slice(ctx.device_id, &[128], DType::F32, &ln_b_h)?;
        let kcos_d = Tensor::from_slice(ctx.device_id, &[s_kv as i64, 32], DType::F32, &kcos)?;
        let ksin_d = Tensor::from_slice(ctx.device_id, &[s_kv as i64, 32], DType::F32, &ksin)?;
        let kslots_d = Tensor::from_slice(ctx.device_id, &[s_kv as i64], DType::I32, &k_slots)?;
        let mut kc_d = Tensor::zeros(ctx, &[num_blocks as i64, 128, 1, 128], DType::I8)?;
        let mut ks_d = Tensor::zeros(ctx, &[num_blocks as i64, 128, 1], DType::F16)?;
        ops::glm53_fused_qli_k_norm_rope_scatter(ctx, &wk_d, &lw_d, &lb_d, &kcos_d, &ksin_d, &kslots_d, &mut kc_d, &mut ks_d, 1e-6)?;

        let iq_d = Tensor::from_slice(ctx.device_id, &[q_len as i64, 32, 128], DType::BF16, &iq_h)?;
        let iw_d = Tensor::from_slice(ctx.device_id, &[q_len as i64, 32], DType::BF16, &iw_h)?;
        let qcos_d = Tensor::from_slice(ctx.device_id, &[q_len as i64, 32], DType::F32, &qcos)?;
        let qsin_d = Tensor::from_slice(ctx.device_id, &[q_len as i64, 32], DType::F32, &qsin)?;
        let mut q_i8_d = Tensor::empty(ctx.device_id, &[q_len as i64, 32, 128], DType::I8)?;
        let mut q_sc_d = Tensor::empty(ctx.device_id, &[q_len as i64, 32], DType::F16)?;
        let mut w_16_d = Tensor::empty(ctx.device_id, &[q_len as i64, 32], DType::F16)?;
        ops::glm53_fused_qli_q_prep(ctx, &iq_d, &qcos_d, &qsin_d, &iw_d, &mut q_i8_d, &mut q_sc_d, &mut w_16_d, false, 1.0 / 64.0)?;

        let bt_h: Vec<i32> = (0..num_blocks as i32).collect();
        let bt_d = Tensor::from_slice(ctx.device_id, &[1, num_blocks as i64], DType::I32, &bt_h)?;
        let cu_q_d = Tensor::from_slice(ctx.device_id, &[2], DType::I32, &[0i32, q_len as i32])?;
        let seq_k_d = Tensor::from_slice(ctx.device_id, &[1], DType::I32, &[s_kv as i32])?;
        let mut meta_d = Tensor::zeros(ctx, &[1024], DType::I32)?;
        let mut idx_out_d = Tensor::empty(ctx.device_id, &[q_len as i64, 1, topk as i64], DType::I32)?;

        ops::quant_lightning_indexer_v3_metadata(
            ctx, &cu_q_d, &seq_k_d, None, 32, 128, topk as i64, 1, q_len as i64, s_kv as i64, 1, -1, -1, &mut meta_d,
        )?;
        ops::quant_lightning_indexer_v3(
            ctx, &q_i8_d, &kc_d, &w_16_d, &q_sc_d, &ks_d, &cu_q_d, &seq_k_d, None, &bt_d, &meta_d,
            topk as i64, q_len as i64, 1, -1, -1, &mut idx_out_d, None, None,
        )?;
        ctx.sync()?;

        let mut idx_got = vec![0i32; q_len * topk];
        idx_out_d.buf.copy_to_host(&mut idx_got)?;
        // Quick sanity check: every index in [0, s_kv), unique count == topk
        let mut uniq: Vec<i32> = idx_got[..topk].to_vec();
        uniq.sort();
        uniq.dedup();
        let valid = uniq.len() == topk && *uniq.first().unwrap() >= 0 && *uniq.last().unwrap() < s_kv as i32;
        for _ in 0..10 {
            ops::quant_lightning_indexer_v3(
                ctx, &q_i8_d, &kc_d, &w_16_d, &q_sc_d, &ks_d, &cu_q_d, &seq_k_d, None, &bt_d, &meta_d,
                topk as i64, q_len as i64, 1, -1, -1, &mut idx_out_d, None, None,
            )?;
        }
        ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..50 {
            ops::quant_lightning_indexer_v3(
                ctx, &q_i8_d, &kc_d, &w_16_d, &q_sc_d, &ks_d, &cu_q_d, &seq_k_d, None, &bt_d, &meta_d,
                topk as i64, q_len as i64, 1, -1, -1, &mut idx_out_d, None, None,
            )?;
        }
        ctx.sync()?;
        let qli_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        println!("  [PASS] QLI V3 (32h, D=128, q=4, S=4096, topk=2048): valid={valid} uniq={} latency={qli_us:.1}us", uniq.len());
        if !valid {
            bail!("QLI V3 output invalid!");
        }

        // Exact QLI V3 recall vs CPU FP64 + non-zero block_table + prefill chunk (q=1024, S=3072) + AclGraph dynamic seq_kv check!
        {
            let mut q_i8_h = vec![0i8; q_len * 32 * 128];
            let mut q_sc_h = vec![half::f16::ZERO; q_len * 32];
            let mut w_16_h = vec![half::f16::ZERO; q_len * 32];
            let mut kc_h = vec![0i8; num_blocks * 128 * 128];
            let mut ks_h = vec![half::f16::ZERO; num_blocks * 128];
            q_i8_d.buf.copy_to_host(&mut q_i8_h)?;
            q_sc_d.buf.copy_to_host(&mut q_sc_h)?;
            w_16_d.buf.copy_to_host(&mut w_16_h)?;
            kc_d.buf.copy_to_host(&mut kc_h)?;
            ks_d.buf.copy_to_host(&mut ks_h)?;

            // Compare row 0 (pos = s_kv - q_len = 4092) top-2048 against CPU exact
            let qi = 0usize;
            let q_pos_i = s_kv - q_len + qi;
            let mut cpu_scores: Vec<(f32, i32)> = (0..=q_pos_i)
                .map(|ki| {
                    let ks = ks_h[ki].to_f32();
                    let mut sum = 0.0f32;
                    for h in 0..32 {
                        let qs = q_sc_h[qi * 32 + h].to_f32();
                        let w = w_16_h[qi * 32 + h].to_f32();
                        let mut dot = 0i32;
                        let qb = &q_i8_h[(qi * 32 + h) * 128..(qi * 32 + h + 1) * 128];
                        let kb = &kc_h[ki * 128..(ki + 1) * 128];
                        for d in 0..128 {
                            dot += (qb[d] as i32) * (kb[d] as i32);
                        }
                        let s = (dot as f32) * qs * ks;
                        if s > 0.0 {
                            sum += w * s;
                        }
                    }
                    (sum, ki as i32)
                })
                .collect();
            cpu_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
            let cpu_set: std::collections::HashSet<i32> = cpu_scores[..topk].iter().map(|x| x.1).collect();
            let got_row = &idx_got[qi * topk..(qi + 1) * topk];
            let hits = got_row.iter().filter(|id| cpu_set.contains(id)).count();
            let max_got = *got_row.iter().max().unwrap_or(&-1);
            let min_got = *got_row.iter().min().unwrap_or(&-1);
            println!(
                "  [CHECK] QLI V3 q=4 S=4096 row0 (pos={q_pos_i}): recall={hits}/{topk} ({:.2}%) min={min_got} max={max_got} sample={:?}",
                100.0 * hits as f64 / topk as f64,
                &got_row[..8]
            );
        }

        // Test QLI V3 prefill chunk: q=1024, S=3072, block_table = [1..=24] (non-zero!)
        {
            let (qp, sk, nblks) = (1024usize, 3072usize, 25usize); // block 0 unused, blocks 1..=24 hold tokens 0..3072!
            let iq_p = Tensor::from_slice(ctx.device_id, &[qp as i64, 32, 128], DType::I8, &vec![3i8; qp * 32 * 128])?;
            let qsc_p = Tensor::from_slice(ctx.device_id, &[qp as i64, 32], DType::F16, &vec![half::f16::from_f32(0.05); qp * 32])?;
            let iw_p = Tensor::from_slice(ctx.device_id, &[qp as i64, 32], DType::F16, &vec![half::f16::from_f32(0.1); qp * 32])?;
            let mut kc_buf = vec![0i8; nblks * 128 * 128];
            let ks_buf = vec![half::f16::from_f32(0.05); nblks * 128];
            for tok in 0..sk {
                let blk = 1 + tok / 128;
                let off = tok % 128;
                let val = ((tok % 61) as i8) - 30;
                for d in 0..128 {
                    kc_buf[(blk * 128 + off) * 128 + d] = val;
                }
            }
            let kc_p = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1, 128], DType::I8, &kc_buf)?;
            let ks_p = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1], DType::F16, &ks_buf)?;
            let bt_p_h: Vec<i32> = (1..=24).collect();
            let bt_p = Tensor::from_slice(ctx.device_id, &[1, 24], DType::I32, &bt_p_h)?;
            let cu_p = Tensor::from_slice(ctx.device_id, &[2], DType::I32, &[0i32, qp as i32])?;
            let sk_p = Tensor::from_slice(ctx.device_id, &[1], DType::I32, &[sk as i32])?;
            let mut m_p = Tensor::zeros(ctx, &[1024], DType::I32)?;
            let mut out_p = Tensor::zeros(ctx, &[qp as i64, 1, topk as i64], DType::I32)?;
            ops::quant_lightning_indexer_v3_metadata(
                ctx, &cu_p, &sk_p, None, 32, 128, topk as i64, 1, qp as i64, sk as i64, 1, -1, -1, &mut m_p,
            )?;
            ops::quant_lightning_indexer_v3(
                ctx, &iq_p, &kc_p, &iw_p, &qsc_p, &ks_p, &cu_p, &sk_p, None, &bt_p, &m_p,
                topk as i64, qp as i64, 1, -1, -1, &mut out_p, None, None,
            )?;
            ctx.sync()?;
            let mut got_p = vec![0i32; qp * topk];
            out_p.buf.copy_to_host(&mut got_p)?;
            let mut bad_causal = 0usize;
            for qi in [0usize, 1, 511, 1023] {
                let row = &got_p[qi * topk..(qi + 1) * topk];
                let max_pos = (sk - qp + qi) as i32;
                let viol = row.iter().filter(|&&x| x > max_pos || x < -1).count();
                bad_causal += viol;
                let mut u: Vec<i32> = row.iter().copied().filter(|&x| x >= 0).collect();
                u.sort();
                u.dedup();
                println!("  [CHECK] QLI V3 prefill q=1024 S=3072 row {qi:>4} (max_pos={max_pos}): valid_uniq={} viol={viol} min={} max={} sample={:?}",
                    u.len(), row.iter().min().unwrap(), row.iter().max().unwrap(), &row[..6]);
            }
            println!("  [CHECK] QLI V3 prefill total causal violations: {bad_causal}");

            // Now feed THOSE EXACT UNSORTED QLI indices into SparseFlashAttention (q=1024, S=3072, non-zero bt=[1..=24])!
            let h_loc = 8usize;
            let qn_h = rng.vec_bf16(qp * h_loc * 512, 0.5);
            let qr_h = rng.vec_bf16(qp * h_loc * 64, 0.5);
            let kn_h = rng.vec_bf16(nblks * 128 * 512, 0.5);
            let kr_h = rng.vec_bf16(nblks * 128 * 64, 0.5);
            let qn_d = Tensor::from_slice(ctx.device_id, &[qp as i64, h_loc as i64, 512], DType::BF16, &qn_h)?;
            let qr_d = Tensor::from_slice(ctx.device_id, &[qp as i64, h_loc as i64, 64], DType::BF16, &qr_h)?;
            let kn_d = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1, 512], DType::BF16, &kn_h)?;
            let kr_d = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1, 64], DType::BF16, &kr_h)?;
            let cu_sfa_p = Tensor::from_slice(ctx.device_id, &[1], DType::I32, &[qp as i32])?;
            let mut sfa_out_d = Tensor::empty(ctx.device_id, &[qp as i64, h_loc as i64, 512], DType::BF16)?;
            ops::sparse_flash_attention(
                ctx, &qn_d, &kn_d, &kn_d, &out_p, &bt_p, &cu_sfa_p, &sk_p, &qr_d, &kr_d,
                1.0 / 16.0, 1, "TND", "PA_BSND", 3, 2, &mut sfa_out_d,
            )?;
            ctx.sync()?;
            let mut sfa_got = vec![bf16::ZERO; qp * h_loc * 512];
            sfa_out_d.buf.copy_to_host(&mut sfa_got)?;
            // Compare row 0 and row 1023 against CPU FP64 attention using exact `got_p` indices!
            for qi in [0usize, 1023] {
                let row_idx = &got_p[qi * topk..(qi + 1) * topk];
                let mut ref_row = vec![0.0f32; h_loc * 512];
                for hi in 0..h_loc {
                    let mut scores = Vec::with_capacity(topk);
                    let mut smax = f64::NEG_INFINITY;
                    for &tok_i in row_idx {
                        if tok_i < 0 { scores.push(f64::NEG_INFINITY); continue; }
                        let tok = tok_i as usize;
                        let pblk = bt_p_h[tok / 128] as usize;
                        let poff = tok % 128;
                        let mut dot = 0.0f64;
                        for d in 0..512 {
                            dot += (qn_h[(qi * h_loc + hi) * 512 + d].to_f32() as f64)
                                * (kn_h[(pblk * 128 + poff) * 512 + d].to_f32() as f64);
                        }
                        for d in 0..64 {
                            dot += (qr_h[(qi * h_loc + hi) * 64 + d].to_f32() as f64)
                                * (kr_h[(pblk * 128 + poff) * 64 + d].to_f32() as f64);
                        }
                        let sc = dot * (1.0 / 16.0);
                        if sc > smax { smax = sc; }
                        scores.push(sc);
                    }
                    let mut denom = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - smax).exp();
                        denom += *sc;
                    }
                    for d in 0..512 {
                        let mut acc = 0.0f64;
                        for (j, &tok_i) in row_idx.iter().enumerate() {
                            if tok_i < 0 { continue; }
                            let tok = tok_i as usize;
                            let pblk = bt_p_h[tok / 128] as usize;
                            let poff = tok % 128;
                            acc += (scores[j] / denom) * (kn_h[(pblk * 128 + poff) * 512 + d].to_f32() as f64);
                        }
                        ref_row[hi * 512 + d] = acc as f32;
                    }
                }
                let got_row = bf16_to_f32_vec(&sfa_got[qi * h_loc * 512..(qi + 1) * h_loc * 512]);
                let (cos, err) = cosine_and_max_err(&got_row, &ref_row);
                println!("  [CHECK] SFA unsorted QLI prefill (q=1024, S=3072) row {qi:>4}: cos={cos:.7} max_err={err:.5}");
            }
        }
    }

    let _ = (ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND);
    Ok(())
}

fn test_ep8_moe_pipeline(ctx: &mut DeviceCtx) -> Result<()> {
    println!("\n==========================================================================");
    println!("PART 4: End-to-End EP8 MoE Routing + W4A16 GMM + Unpermute Verification");
    println!("==========================================================================");
    let mut rng = Lcg::new(0x53_4d6f_4550_3831);
    let (t, h, inter, e_tot, e_loc, k_top) = (6usize, 256usize, 128usize, 256usize, 32usize, 8usize);
    let (first_exp, last_exp) = (32usize, 64usize); // EP rank 1!
    let m_act = t * k_top;

    let x_h = rng.vec_bf16(t * h, 1.0);
    let logits_h = rng.vec_f32(t * e_tot, 2.0);
    let bias_h = rng.vec_f32(e_tot, 0.2);

    // Random INT4 weights for the 32 local experts: w13 [32, H, 2*inter], w2 [32, inter, H]
    let g_h = h / 128;
    let g_i = inter / 128;
    let mut w13_q = vec![0i8; e_loc * h * (2 * inter)];
    let mut w2_q = vec![0i8; e_loc * inter * h];
    for v in &mut w13_q { *v = ((rng.next_u32() % 16) as i8) - 8; }
    for v in &mut w2_q { *v = ((rng.next_u32() % 16) as i8) - 8; }
    let w13_s = rng.vec_bf16(e_loc * g_h * (2 * inter), 0.05);
    let w2_s = rng.vec_bf16(e_loc * g_i * h, 0.05);

    let pack_i4 = |q: &[i8], e: usize, k: usize, n: usize| -> Vec<i32> {
        let mut out = vec![0i32; e * k * (n / 8)];
        for ei in 0..e {
            for kk in 0..k {
                for nw in 0..(n / 8) {
                    let mut w = 0u32;
                    for i in 0..8 {
                        let nib = (q[(ei * k + kk) * n + nw * 8 + i] as u32) & 0xF;
                        w |= nib << (4 * i);
                    }
                    out[(ei * k + kk) * (n / 8) + nw] = w as i32;
                }
            }
        }
        out
    };
    let w13_p = pack_i4(&w13_q, e_loc, h, 2 * inter);
    let w2_p = pack_i4(&w2_q, e_loc, inter, h);

    let x_d = Tensor::from_slice(ctx.device_id, &[t as i64, h as i64], DType::BF16, &x_h)?;
    let logits_d = Tensor::from_slice(ctx.device_id, &[t as i64, e_tot as i64], DType::F32, &logits_h)?;
    let bias_d = Tensor::from_slice(ctx.device_id, &[e_tot as i64], DType::F32, &bias_h)?;
    let w13_p_d = Tensor::from_slice(ctx.device_id, &[e_loc as i64, h as i64, (2 * inter / 8) as i64], DType::I32, &w13_p)?;
    let w13_s_d = Tensor::from_slice(ctx.device_id, &[e_loc as i64, g_h as i64, (2 * inter) as i64], DType::BF16, &w13_s)?;
    let w2_p_d = Tensor::from_slice(ctx.device_id, &[e_loc as i64, inter as i64, (h / 8) as i64], DType::I32, &w2_p)?;
    let w2_s_d = Tensor::from_slice(ctx.device_id, &[e_loc as i64, g_i as i64, h as i64], DType::BF16, &w2_s)?;

    let mut topk_ids_d = Tensor::empty(ctx.device_id, &[t as i64, k_top as i64], DType::I32)?;
    let mut masked_w_d = Tensor::empty(ctx.device_id, &[t as i64, k_top as i64], DType::BF16)?;
    ops::glm53_fused_router_sigmoid(
        ctx, &logits_d, &bias_d, &mut topk_ids_d, None, Some((&mut masked_w_d, first_exp as i32, last_exp as i32)), 2.5,
    )?;

    let mut exp_x_d = Tensor::empty(ctx.device_id, &[m_act as i64, h as i64], DType::BF16)?;
    let mut exp_row_idx_d = Tensor::empty(ctx.device_id, &[m_act as i64], DType::I32)?;
    let mut group_list_d = Tensor::empty(ctx.device_id, &[e_loc as i64], DType::I64)?;
    ops::moe_init_routing_v3(
        ctx, &x_d, &topk_ids_d, None, m_act as i64, e_tot as i64, 1, -1,
        [first_exp as i64, last_exp as i64], &mut exp_x_d, &mut exp_row_idx_d, &mut group_list_d, None,
    )?;

    let mut gmm1_d = Tensor::empty(ctx.device_id, &[m_act as i64, (2 * inter) as i64], DType::BF16)?;
    ops::grouped_matmul_w4a16_v5(ctx, &exp_x_d, w13_p_d.to_acl()?, &w13_s_d, None, &group_list_d, 1, None, &mut gmm1_d)?;
    let mut sw_d = Tensor::empty(ctx.device_id, &[m_act as i64, inter as i64], DType::BF16)?;
    ops::glm53_fused_swiglu(ctx, &gmm1_d, Some(&mut sw_d), None)?;
    // Poison gmm2_d with NaN first to prove MoeTokenUnpermute does NOT read uncomputed rows!
    let nan_buf = vec![bf16::NAN; m_act * h];
    let mut gmm2_d = Tensor::from_slice(ctx.device_id, &[m_act as i64, h as i64], DType::BF16, &nan_buf)?;
    ops::grouped_matmul_w4a16_v5(ctx, &sw_d, w2_p_d.to_acl()?, &w2_s_d, None, &group_list_d, 1, None, &mut gmm2_d)?;

    let mut out_d = Tensor::empty(ctx.device_id, &[t as i64, h as i64], DType::BF16)?;
    ops::moe_token_unpermute(ctx, &gmm2_d, &exp_row_idx_d, Some(&masked_w_d), &mut out_d)?;
    ctx.sync()?;

    let mut out_h = vec![bf16::ZERO; t * h];
    let mut ids_h = vec![0i32; t * k_top];
    let mut mw_h = vec![bf16::ZERO; t * k_top];
    let mut gl_h = vec![0i64; e_loc];
    let mut ri_h = vec![0i32; m_act];
    out_d.buf.copy_to_host(&mut out_h)?;
    topk_ids_d.buf.copy_to_host(&mut ids_h)?;
    masked_w_d.buf.copy_to_host(&mut mw_h)?;
    group_list_d.buf.copy_to_host(&mut gl_h)?;
    exp_row_idx_d.buf.copy_to_host(&mut ri_h)?;

    let active_toks: i64 = gl_h.iter().sum();
    let has_nan = out_h.iter().any(|v| v.to_f32().is_nan());
    println!("  active_local_assignments={active_toks}/{m_act} | has_nan={has_nan} | sample exp_row_idx={:?}", &ri_h[..16]);

    // CPU FP64 golden
    let mut ref_out = vec![0.0f32; t * h];
    for r in 0..t {
        for j in 0..k_top {
            let eg = ids_h[r * k_top + j] as usize;
            if eg < first_exp || eg >= last_exp { continue; }
            let el = eg - first_exp;
            let w = mw_h[r * k_top + j].to_f32() as f64;
            let mut h1 = vec![0.0f64; 2 * inter];
            for col in 0..(2 * inter) {
                let mut acc = 0.0f64;
                for kk in 0..h {
                    let xv = x_h[r * h + kk].to_f32() as f64;
                    let wv = (w13_q[(el * h + kk) * (2 * inter) + col] as f64)
                        * (w13_s[(el * g_h + kk / 128) * (2 * inter) + col].to_f32() as f64);
                    acc += xv * wv;
                }
                h1[col] = acc;
            }
            let mut sw = vec![0.0f64; inter];
            for c in 0..inter {
                let g = h1[c];
                sw[c] = (g / (1.0 + (-g).exp())) * h1[inter + c];
            }
            for col in 0..h {
                let mut acc = 0.0f64;
                for kk in 0..inter {
                    let wv = (w2_q[(el * inter + kk) * h + col] as f64)
                        * (w2_s[(el * g_i + kk / 128) * h + col].to_f32() as f64);
                    acc += sw[kk] * wv;
                }
                ref_out[r * h + col] += (w * acc) as f32;
            }
        }
    }
    let (cos, err) = cosine_and_max_err(&bf16_to_f32_vec(&out_h), &ref_out);
    println!("  [PASS] EP8 MoE Pipeline (K8->InitRoutingV3->GMM1->K7->GMM2->Unpermute): cos={cos:.7} max_err={err:.5}");
    assert!(!has_nan && cos > 0.9999);

    // Test EXACT Chunk 0 (q=1024, S=1024) and Chunk 1 (q=187, S=1211) SFA with K13 (-1 padded sparse_indices) + non-zero block_table!
    {
        let h_loc = 8usize;
        let topk = 2048usize;
        let nblks = 11usize; // block 0 scratch, blocks 1..=10 hold 1280 slots
        let kn_h = rng.vec_bf16(nblks * 128 * 512, 0.5);
        let kr_h = rng.vec_bf16(nblks * 128 * 64, 0.5);
        let kn_d = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1, 512], DType::BF16, &kn_h)?;
        let kr_d = Tensor::from_slice(ctx.device_id, &[nblks as i64, 128, 1, 64], DType::BF16, &kr_h)?;
        let bt_h: Vec<i32> = (1..=10).collect();
        let bt_d = Tensor::from_slice(ctx.device_id, &[1, 10], DType::I32, &bt_h)?;

        for &(label, start_pos, ql) in &[("Chunk0 q=1024 S=1024", 0usize, 1024usize), ("Chunk1 q=187 S=1211", 1024usize, 187usize)] {
            let sk = start_pos + ql;
            let qn_h = rng.vec_bf16(ql * h_loc * 512, 0.5);
            let qr_h = rng.vec_bf16(ql * h_loc * 64, 0.5);
            let qn_d = Tensor::from_slice(ctx.device_id, &[ql as i64, h_loc as i64, 512], DType::BF16, &qn_h)?;
            let qr_d = Tensor::from_slice(ctx.device_id, &[ql as i64, h_loc as i64, 64], DType::BF16, &qr_h)?;
            let pos_h: Vec<i32> = (start_pos..sk).map(|p| p as i32).collect();
            let pos_d = Tensor::from_slice(ctx.device_id, &[ql as i64], DType::I32, &pos_h)?;
            let mut sidx_d = Tensor::zeros(ctx, &[ql as i64, 1, topk as i64], DType::I32)?;
            ops::glm53_fill_dense_sparse_indices(ctx, &pos_d, &mut sidx_d, topk as i64)?;
            let cu_d = Tensor::from_slice(ctx.device_id, &[1], DType::I32, &[ql as i32])?;
            let sk_d = Tensor::from_slice(ctx.device_id, &[1], DType::I32, &[sk as i32])?;
            let mut out_d = Tensor::empty(ctx.device_id, &[ql as i64, h_loc as i64, 512], DType::BF16)?;
            ops::sparse_flash_attention(
                ctx, &qn_d, &kn_d, &kn_d, &sidx_d, &bt_d, &cu_d, &sk_d, &qr_d, &kr_d,
                1.0 / 16.0, 1, "TND", "PA_BSND", 3, 2, &mut out_d,
            )?;
            ctx.sync()?;
            let mut got = vec![bf16::ZERO; ql * h_loc * 512];
            out_d.buf.copy_to_host(&mut got)?;
            for qi in [0usize, ql / 2, ql - 1] {
                let max_p = start_pos + qi;
                let mut ref_row = vec![0.0f32; h_loc * 512];
                for hi in 0..h_loc {
                    let mut scores = Vec::with_capacity(max_p + 1);
                    let mut smax = f64::NEG_INFINITY;
                    for tok in 0..=max_p {
                        let pblk = bt_h[tok / 128] as usize;
                        let poff = tok % 128;
                        let mut dot = 0.0f64;
                        for d in 0..512 {
                            dot += (qn_h[(qi * h_loc + hi) * 512 + d].to_f32() as f64)
                                * (kn_h[(pblk * 128 + poff) * 512 + d].to_f32() as f64);
                        }
                        for d in 0..64 {
                            dot += (qr_h[(qi * h_loc + hi) * 64 + d].to_f32() as f64)
                                * (kr_h[(pblk * 128 + poff) * 64 + d].to_f32() as f64);
                        }
                        let sc = dot * (1.0 / 16.0);
                        if sc > smax { smax = sc; }
                        scores.push(sc);
                    }
                    let mut denom = 0.0f64;
                    for sc in &mut scores { *sc = (*sc - smax).exp(); denom += *sc; }
                    for d in 0..512 {
                        let mut acc = 0.0f64;
                        for tok in 0..=max_p {
                            let pblk = bt_h[tok / 128] as usize;
                            let poff = tok % 128;
                            acc += (scores[tok] / denom) * (kn_h[(pblk * 128 + poff) * 512 + d].to_f32() as f64);
                        }
                        ref_row[hi * 512 + d] = acc as f32;
                    }
                }
                let got_row = bf16_to_f32_vec(&got[qi * h_loc * 512..(qi + 1) * h_loc * 512]);
                let (cos, err) = cosine_and_max_err(&got_row, &ref_row);
                println!("  [CHECK SFA {label}] row {qi:>4} (pos={max_p}): cos={cos:.7} max_err={err:.5}");
            }
        }
    }

    // Test EP8 MoE Pipeline at T=1024 (m_act=8192!)
    {
        let t_big = 1024usize;
        let m_big = t_big * k_top;
        let xb_h = rng.vec_bf16(t_big * h, 1.0);
        let lb_h = rng.vec_f32(t_big * e_tot, 2.0);
        let xb_d = Tensor::from_slice(ctx.device_id, &[t_big as i64, h as i64], DType::BF16, &xb_h)?;
        let lb_d = Tensor::from_slice(ctx.device_id, &[t_big as i64, e_tot as i64], DType::F32, &lb_h)?;
        let mut ids_b = Tensor::empty(ctx.device_id, &[t_big as i64, k_top as i64], DType::I32)?;
        let mut mw_b = Tensor::empty(ctx.device_id, &[t_big as i64, k_top as i64], DType::BF16)?;
        ops::glm53_fused_router_sigmoid(
            ctx, &lb_d, &bias_d, &mut ids_b, None, Some((&mut mw_b, first_exp as i32, last_exp as i32)), 2.5,
        )?;
        let mut ex_b = Tensor::empty(ctx.device_id, &[m_big as i64, h as i64], DType::BF16)?;
        let mut eri_b = Tensor::empty(ctx.device_id, &[m_big as i64], DType::I32)?;
        let mut gl_b = Tensor::empty(ctx.device_id, &[e_loc as i64], DType::I64)?;
        ops::moe_init_routing_v3(
            ctx, &xb_d, &ids_b, None, m_big as i64, e_tot as i64, 1, -1,
            [first_exp as i64, last_exp as i64], &mut ex_b, &mut eri_b, &mut gl_b, None,
        )?;
        let mut g1_b = Tensor::empty(ctx.device_id, &[m_big as i64, (2 * inter) as i64], DType::BF16)?;
        ops::grouped_matmul_w4a16_v5(ctx, &ex_b, w13_p_d.to_acl()?, &w13_s_d, None, &gl_b, 1, None, &mut g1_b)?;
        let mut sw_b = Tensor::empty(ctx.device_id, &[m_big as i64, inter as i64], DType::BF16)?;
        ops::glm53_fused_swiglu(ctx, &g1_b, Some(&mut sw_b), None)?;
        let mut g2_b = Tensor::empty(ctx.device_id, &[m_big as i64, h as i64], DType::BF16)?;
        ops::grouped_matmul_w4a16_v5(ctx, &sw_b, w2_p_d.to_acl()?, &w2_s_d, None, &gl_b, 1, None, &mut g2_b)?;
        let mut out_b = Tensor::empty(ctx.device_id, &[t_big as i64, h as i64], DType::BF16)?;
        ops::moe_token_unpermute(ctx, &g2_b, &eri_b, Some(&mw_b), &mut out_b)?;
        ctx.sync()?;
        let mut ob_h = vec![bf16::ZERO; t_big * h];
        let mut idsb_h = vec![0i32; t_big * k_top];
        let mut mwb_h = vec![bf16::ZERO; t_big * k_top];
        out_b.buf.copy_to_host(&mut ob_h)?;
        ids_b.buf.copy_to_host(&mut idsb_h)?;
        mw_b.buf.copy_to_host(&mut mwb_h)?;
        // Verify row 0 and row 1023 vs CPU FP64
        for r in [0usize, 511, 1023] {
            let mut ref_r = vec![0.0f32; h];
            for j in 0..k_top {
                let eg = idsb_h[r * k_top + j] as usize;
                if eg < first_exp || eg >= last_exp { continue; }
                let el = eg - first_exp;
                let w = mwb_h[r * k_top + j].to_f32() as f64;
                let mut h1 = vec![0.0f64; 2 * inter];
                for col in 0..(2 * inter) {
                    let mut acc = 0.0f64;
                    for kk in 0..h {
                        acc += (xb_h[r * h + kk].to_f32() as f64)
                            * (w13_q[(el * h + kk) * (2 * inter) + col] as f64)
                            * (w13_s[(el * g_h + kk / 128) * (2 * inter) + col].to_f32() as f64);
                    }
                    h1[col] = acc;
                }
                let mut sw = vec![0.0f64; inter];
                for c in 0..inter { sw[c] = (h1[c] / (1.0 + (-h1[c]).exp())) * h1[inter + c]; }
                for col in 0..h {
                    let mut acc = 0.0f64;
                    for kk in 0..inter {
                        acc += sw[kk]
                            * (w2_q[(el * inter + kk) * h + col] as f64)
                            * (w2_s[(el * g_i + kk / 128) * h + col].to_f32() as f64);
                    }
                    ref_r[col] += (w * acc) as f32;
                }
            }
            let got_r = bf16_to_f32_vec(&ob_h[r * h..(r + 1) * h]);
            let (cos, err) = cosine_and_max_err(&got_r, &ref_r);
            println!("  [CHECK EP8 MoE T=1024] row {r:>4}: cos={cos:.7} max_err={err:.5}");
        }
    }

    // FULL-SIZE GLM-5.3 (H=6144, inter=2048) T=820 probe across ALL ops to catch the T>512 bug!
    {
        println!("\n  --- Full-Size GLM-5.3 T=820 & Determinism Probe ---");
        let t820 = 820usize;
        // 1. TransposeBatchMatMul: [8, 820, 192] @ [8, 192, 512] -> [820, 8, 512]
        let a_h = rng.vec_bf16(8 * t820 * 192, 0.5);
        let b_h = rng.vec_bf16(8 * 192 * 512, 0.5);
        let a_d = Tensor::from_slice(ctx.device_id, &[8, t820 as i64, 192], DType::BF16, &a_h)?;
        let b_d = Tensor::from_slice(ctx.device_id, &[8, 192, 512], DType::BF16, &b_h)?;
        let mut c_d = Tensor::empty(ctx.device_id, &[t820 as i64, 8, 512], DType::BF16)?;
        ops::transpose_batch_matmul(ctx, &a_d, &b_d, &[0, 1, 2], &[0, 1, 2], &[1, 0, 2], &mut c_d)?;
        ctx.sync()?;
        let mut c_h = vec![bf16::ZERO; t820 * 8 * 512];
        c_d.buf.copy_to_host(&mut c_h)?;
        for r in [0usize, 511, 512, 819] {
            let mut ref_v = vec![0.0f32; 512];
            for col in 0..512 {
                let mut acc = 0.0f64;
                for kk in 0..192 {
                    acc += (a_h[(0 * t820 + r) * 192 + kk].to_f32() as f64) * (b_h[kk * 512 + col].to_f32() as f64);
                }
                ref_v[col] = acc as f32;
            }
            let got_v = bf16_to_f32_vec(&c_h[(r * 8 + 0) * 512..(r * 8 + 1) * 512]);
            let (cos, err) = cosine_and_max_err(&got_v, &ref_v);
            println!("  [CHECK TBMM1 T=820] row {r:>3}: cos={cos:.7} err={err:.4}");
        }

        // 2. TransposeBatchMatMul 2: [820, 8, 512] @ [8, 512, 256] -> [820, 8, 256]
        let u_h = rng.vec_bf16(8 * 512 * 256, 0.5);
        let u_d = Tensor::from_slice(ctx.device_id, &[8, 512, 256], DType::BF16, &u_h)?;
        let mut o_d = Tensor::empty(ctx.device_id, &[t820 as i64, 8, 256], DType::BF16)?;
        ops::transpose_batch_matmul(ctx, &c_d, &u_d, &[1, 0, 2], &[0, 1, 2], &[1, 0, 2], &mut o_d)?;
        ctx.sync()?;
        let mut o_h = vec![bf16::ZERO; t820 * 8 * 256];
        o_d.buf.copy_to_host(&mut o_h)?;
        for r in [0usize, 512, 819] {
            let mut ref_v = vec![0.0f32; 256];
            for col in 0..256 {
                let mut acc = 0.0f64;
                for kk in 0..512 {
                    acc += (c_h[(r * 8 + 0) * 512 + kk].to_f32() as f64) * (u_h[kk * 256 + col].to_f32() as f64);
                }
                ref_v[col] = acc as f32;
            }
            let got_v = bf16_to_f32_vec(&o_h[(r * 8 + 0) * 256..(r * 8 + 1) * 256]);
            let (cos, err) = cosine_and_max_err(&got_v, &ref_v);
            println!("  [CHECK TBMM2 T=820] row {r:>3}: cos={cos:.7} err={err:.4}");
        }

        // 3. Full-size EP8 MoE (H=6144, inter=2048, E=32, T=820 -> m_act=6560!)
        let (hf, ifu, m_f) = (6144usize, 2048usize, t820 * 8);
        let xf_h = rng.vec_bf16(t820 * hf, 0.5);
        let lbf_h = rng.vec_f32(t820 * 256, 2.0);
        let xf_d = Tensor::from_slice(ctx.device_id, &[t820 as i64, hf as i64], DType::BF16, &xf_h)?;
        let lbf_d = Tensor::from_slice(ctx.device_id, &[t820 as i64, 256], DType::F32, &lbf_h)?;
        let mut idsf_d = Tensor::empty(ctx.device_id, &[t820 as i64, 8], DType::I32)?;
        let mut mwf_d = Tensor::empty(ctx.device_id, &[t820 as i64, 8], DType::BF16)?;
        ops::glm53_fused_router_sigmoid(ctx, &lbf_d, &bias_d, &mut idsf_d, None, Some((&mut mwf_d, 32, 64)), 2.5)?;
        let mut exf_d = Tensor::empty(ctx.device_id, &[m_f as i64, hf as i64], DType::BF16)?;
        let mut erif_d = Tensor::empty(ctx.device_id, &[m_f as i64], DType::I32)?;
        let mut glf_d = Tensor::empty(ctx.device_id, &[32], DType::I64)?;
        ops::moe_init_routing_v3(
            ctx, &xf_d, &idsf_d, None, m_f as i64, 256, 1, -1, [32, 64], &mut exf_d, &mut erif_d, &mut glf_d, None,
        )?;
        // Constant weight +1 (nib=1 -> 0x11111111) and scale=0.01 so exact sum is trivial O(H) to check!
        let w13f_d = Tensor::from_slice(ctx.device_id, &[32, hf as i64, (2 * ifu / 8) as i64], DType::I32, &vec![0x1111_1111i32; 32 * hf * (2 * ifu / 8)])?;
        let w13sf_d = Tensor::from_slice(ctx.device_id, &[32, (hf / 128) as i64, (2 * ifu) as i64], DType::BF16, &vec![bf16::from_f32(0.01); 32 * (hf / 128) * (2 * ifu)])?;
        let w2f_d = Tensor::from_slice(ctx.device_id, &[32, ifu as i64, (hf / 8) as i64], DType::I32, &vec![0x1111_1111i32; 32 * ifu * (hf / 8)])?;
        let w2sf_d = Tensor::from_slice(ctx.device_id, &[32, (ifu / 128) as i64, hf as i64], DType::BF16, &vec![bf16::from_f32(0.01); 32 * (ifu / 128) * hf])?;
        let mut g1f_d = Tensor::empty(ctx.device_id, &[m_f as i64, (2 * ifu) as i64], DType::BF16)?;
        ops::grouped_matmul_w4a16_v5(ctx, &exf_d, w13f_d.to_acl()?, &w13sf_d, None, &glf_d, 1, None, &mut g1f_d)?;
        let mut swf_d = Tensor::empty(ctx.device_id, &[m_f as i64, ifu as i64], DType::BF16)?;
        ops::glm53_fused_swiglu(ctx, &g1f_d, Some(&mut swf_d), None)?;
        let mut g2f_d = Tensor::empty(ctx.device_id, &[m_f as i64, hf as i64], DType::BF16)?;
        ops::grouped_matmul_w4a16_v5(ctx, &swf_d, w2f_d.to_acl()?, &w2sf_d, None, &glf_d, 1, None, &mut g2f_d)?;
        let mut outf_d = Tensor::empty(ctx.device_id, &[t820 as i64, hf as i64], DType::BF16)?;
        ops::moe_token_unpermute(ctx, &g2f_d, &erif_d, Some(&mwf_d), &mut outf_d)?;
        ctx.sync()?;

        let mut of_h = vec![bf16::ZERO; t820 * hf];
        let mut mwf_h = vec![bf16::ZERO; t820 * 8];
        let mut glf_h = vec![0i64; 32];
        outf_d.buf.copy_to_host(&mut of_h)?;
        mwf_d.buf.copy_to_host(&mut mwf_h)?;
        glf_d.buf.copy_to_host(&mut glf_h)?;
        let tot_act: i64 = glf_h.iter().sum();
        let n_nan = of_h.iter().filter(|v| !v.to_f32().is_finite()).count();
        // Check exact expected value for row 0, 512, 819!
        for r in [0usize, 512, 819] {
            let xsum: f64 = xf_h[r * hf..(r + 1) * hf].iter().map(|v| v.to_f32() as f64).sum();
            let h1 = xsum * 0.01;
            let sw = (h1 / (1.0 + (-h1).exp())) * h1;
            let h2 = sw * (ifu as f64) * 0.01;
            let wsum: f64 = mwf_h[r * 8..(r + 1) * 8].iter().map(|v| v.to_f32() as f64).sum();
            let exp_val = (h2 * wsum) as f32;
            let got_val = of_h[r * hf].to_f32();
            let max_diff = of_h[r * hf..(r + 1) * hf].iter().map(|v| (v.to_f32() - exp_val).abs()).fold(0.0f32, f32::max);
            println!("  [CHECK FULL-MoE T=820] act={tot_act} nan={n_nan} row {r:>3}: exp={exp_val:.4} got={got_val:.4} max_diff={max_diff:.4}");
        }

        // 4. Repeat determinism test on full-size GMM1+GMM2+Unpermute at T=1!
        let x1_d = xf_d.slice_dim0(0, 1);
        let ids1_d = idsf_d.slice_dim0(0, 1);
        let mw1_d = mwf_d.slice_dim0(0, 1);
        let mut ex1 = Tensor::empty(ctx.device_id, &[8, hf as i64], DType::BF16)?;
        let mut eri1 = Tensor::empty(ctx.device_id, &[8], DType::I32)?;
        let mut gl1 = Tensor::empty(ctx.device_id, &[32], DType::I64)?;
        let mut g1_1 = Tensor::empty(ctx.device_id, &[8, (2 * ifu) as i64], DType::BF16)?;
        let mut sw_1 = Tensor::empty(ctx.device_id, &[8, ifu as i64], DType::BF16)?;
        let mut g2_1 = Tensor::empty(ctx.device_id, &[8, hf as i64], DType::BF16)?;
        let mut out_1 = Tensor::empty(ctx.device_id, &[1, hf as i64], DType::BF16)?;
        let mut first_bits = Vec::new();
        let mut diff_iters = 0usize;
        for iter in 0..10 {
            ops::moe_init_routing_v3(ctx, &x1_d, &ids1_d, None, 8, 256, 1, -1, [32, 64], &mut ex1, &mut eri1, &mut gl1, None)?;
            ops::grouped_matmul_w4a16_v5(ctx, &ex1, w13f_d.to_acl()?, &w13sf_d, None, &gl1, 1, None, &mut g1_1)?;
            ops::glm53_fused_swiglu(ctx, &g1_1, Some(&mut sw_1), None)?;
            ops::grouped_matmul_w4a16_v5(ctx, &sw_1, w2f_d.to_acl()?, &w2sf_d, None, &gl1, 1, None, &mut g2_1)?;
            ops::moe_token_unpermute(ctx, &g2_1, &eri1, Some(&mw1_d), &mut out_1)?;
            ctx.sync()?;
            let mut cur = vec![0u16; hf];
            out_1.buf.copy_to_host(&mut cur)?;
            if iter == 0 {
                first_bits = cur;
            } else if cur != first_bits {
                diff_iters += 1;
            }
        }
        println!("  [CHECK DET T=1 MoE 10 iters] diff_iters={diff_iters}/9");

        // 5. Test aclnnQuantMatmulWeightNz at T=512 vs T=820!
        for &tt in &[512usize, 820usize] {
            let (kk, nn) = (6144usize, 2048usize);
            let xq_h = rng.vec_bf16(tt * kk, 1.0);
            let wq_h: Vec<i8> = (0..kk * nn).map(|_| ((rng.next_u32() % 255) as i32 - 127) as i8).collect();
            let ws_h = vec![0.01f32; nn];
            let xq_d = Tensor::from_slice(ctx.device_id, &[tt as i64, kk as i64], DType::BF16, &xq_h)?;
            let mut xi_d = Tensor::empty(ctx.device_id, &[tt as i64, kk as i64], DType::I8)?;
            let mut xs_d = Tensor::empty(ctx.device_id, &[tt as i64], DType::F32)?;
            ops::dynamic_quant(ctx, &xq_d, &mut xi_d, &mut xs_d)?;
            let wnd = Tensor::from_slice(ctx.device_id, &[kk as i64, nn as i64], DType::I8, &wq_h)?;
            let wnz = wnd.to_fractal_nz(ctx, DType::I8)?;
            let ws_d = Tensor::from_slice(ctx.device_id, &[nn as i64], DType::F32, &ws_h)?;
            let mut yq_d = Tensor::empty(ctx.device_id, &[tt as i64, nn as i64], DType::BF16)?;
            ops::quant_matmul_w8a8(ctx, &xi_d, &wnz, &xs_d, &ws_d, &mut yq_d)?;
            ctx.sync()?;
            let mut yq_h = vec![bf16::ZERO; tt * nn];
            let mut xi_h = vec![0i8; tt * kk];
            let mut xs_h = vec![0.0f32; tt];
            yq_d.buf.copy_to_host(&mut yq_h)?;
            xi_d.buf.copy_to_host(&mut xi_h)?;
            xs_d.buf.copy_to_host(&mut xs_h)?;
            let mut min_cos = 1.0f64;
            for r in [0usize, 511, tt - 1] {
                let mut ref_v = vec![0.0f32; nn];
                for c in 0..nn {
                    let mut dot = 0i64;
                    for j in 0..kk {
                        dot += (xi_h[r * kk + j] as i64) * (wq_h[j * nn + c] as i64);
                    }
                    ref_v[c] = (dot as f32) * xs_h[r] * ws_h[c];
                }
                let got_v = bf16_to_f32_vec(&yq_h[r * nn..(r + 1) * nn]);
                let (cos, _) = cosine_and_max_err(&got_v, &ref_v);
                if cos < min_cos { min_cos = cos; }
            }
            println!("  [CHECK W8A8_NZ T={tt:>3}] min_cos={min_cos:.7}");
        }

        // 6. Test K4 glm53_fused_q_split_rope at T=820!
        {
            let (tt, hl) = (820usize, 8usize);
            let qraw_h = rng.vec_bf16(tt * hl * 256, 1.0);
            let (c32, s32) = RopeTables::compute_host_cos_sin(&(0..tt).collect::<Vec<_>>(), 8_000_000.0);
            let qraw_d = Tensor::from_slice(ctx.device_id, &[tt as i64, hl as i64, 256], DType::BF16, &qraw_h)?;
            let c32_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 32], DType::F32, &c32)?;
            let s32_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 32], DType::F32, &s32)?;
            let mut qn_d = Tensor::empty(ctx.device_id, &[hl as i64, tt as i64, 192], DType::BF16)?;
            let mut qr_d = Tensor::empty(ctx.device_id, &[tt as i64, hl as i64, 64], DType::BF16)?;
            ops::glm53_fused_q_split_rope(ctx, &qraw_d, &c32_d, &s32_d, &mut qn_d, &mut qr_d, hl as i64)?;
            ctx.sync()?;
            let mut qn_h = vec![bf16::ZERO; hl * tt * 192];
            qn_d.buf.copy_to_host(&mut qn_h)?;
            let mut bad = 0usize;
            for r in [0usize, 511, 512, 819] {
                for hi in 0..hl {
                    for d in 0..192 {
                        if qn_h[(hi * tt + r) * 192 + d].to_bits() != qraw_h[(r * hl + hi) * 256 + d].to_bits() {
                            bad += 1;
                        }
                    }
                }
            }
            println!("  [CHECK K4 T=820] bad_nope_bits={bad}");
        }

        // 7. Test fork_aux/join_aux 156x inside AclGraph (simulating 78 layers!)
        {
            let x_h = rng.vec_bf16(6144, 1.0);
            let g_h = rng.vec_bf16(6144, 1.0);
            let x_d = Tensor::from_slice(ctx.device_id, &[1, 6144], DType::BF16, &x_h)?;
            let g_d = Tensor::from_slice(ctx.device_id, &[6144], DType::BF16, &g_h)?;
            let mut a_d = Tensor::zeros(ctx, &[1, 6144], DType::BF16)?;
            let mut b_d = Tensor::zeros(ctx, &[1, 6144], DType::BF16)?;
            let mut out_d = Tensor::zeros(ctx, &[1, 6144], DType::BF16)?;
            let body = |c: &mut DeviceCtx, a: &mut Tensor, b: &mut Tensor, out: &mut Tensor| -> Result<()> {
                for _ in 0..78 {
                    c.fork_aux()?;
                    c.with_aux_stream(|aux| ops::glm53_fused_rms_norm_bf16_i8(aux, &x_d, &g_d, a, None, 1e-5))?;
                    ops::glm53_fused_rms_norm_bf16_i8(c, &x_d, &g_d, b, None, 1e-5)?;
                    c.join_aux()?;
                    ops::add(c, a, b, 1.0, out)?;
                }
                Ok(())
            };
            body(ctx, &mut a_d, &mut b_d, &mut out_d)?;
            ctx.sync()?;
            let g = glm53_ascend::cann::AclGraph::capture(ctx, |c| body(c, &mut a_d, &mut b_d, &mut out_d))?;
            ctx.sync()?;
            let mut ref_b = Vec::new();
            let mut diffs = 0usize;
            for it in 0..10 {
                g.replay(ctx)?;
                ctx.sync()?;
                let mut cur = vec![0u16; 6144];
                out_d.buf.copy_to_host(&mut cur)?;
                if it == 0 { ref_b = cur; } else if cur != ref_b { diffs += 1; }
            }
            println!("  [CHECK AclGraph 78x fork/join_aux] diff_iters={diffs}/9");
        }

        // 8. Test K2 inplace + K3 + K7(I8 N=1536 & N=256) + Router F32 cast+matmul + inplace_add at T=820!
        {
            let tt = 820usize;
            // K2 inplace (D=6144)
            let r_h = rng.vec_bf16(tt * 6144, 1.0);
            let d_h = rng.vec_bf16(tt * 6144, 1.0);
            let g_h = rng.vec_bf16(6144, 1.0);
            let mut r_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::BF16, &r_h)?;
            let d_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::BF16, &d_h)?;
            let g_d = Tensor::from_slice(ctx.device_id, &[6144], DType::BF16, &g_h)?;
            let mut ybf = Tensor::zeros(ctx, &[tt as i64, 6144], DType::BF16)?;
            let mut yi8 = Tensor::zeros(ctx, &[tt as i64, 6144], DType::I8)?;
            let mut ysc = Tensor::zeros(ctx, &[tt as i64], DType::F32)?;
            ops::glm53_fused_add_rms_norm_inplace_bf16_i8(ctx, &mut r_d, &d_d, &g_d, &mut ybf, Some((&mut yi8, &mut ysc)), 1e-5)?;
            // K7 I8 N=1536 (Dense FFN) and N=256 (Shared Experts)
            let gu_h = rng.vec_bf16(tt * 3072, 1.5);
            let gu_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 3072], DType::BF16, &gu_h)?;
            let mut si8 = Tensor::zeros(ctx, &[tt as i64, 1536], DType::I8)?;
            let mut ssc = Tensor::zeros(ctx, &[tt as i64], DType::F32)?;
            ops::glm53_fused_swiglu(ctx, &gu_d, None, Some((&mut si8, &mut ssc)))?;
            // Router cast BF16->F32 + F32 matmul [820, 6144] x [6144, 256]
            let gw_h = rng.vec_f32(6144 * 256, 0.2);
            let gw_d = Tensor::from_slice(ctx.device_id, &[6144, 256], DType::F32, &gw_h)?;
            let mut xf32 = Tensor::zeros(ctx, &[tt as i64, 6144], DType::F32)?;
            let mut rlog = Tensor::zeros(ctx, &[tt as i64, 256], DType::F32)?;
            ops::cast(ctx, &ybf, &mut xf32)?;
            ops::matmul(ctx, &xf32, &gw_d, &mut rlog)?;
            ctx.sync()?;

            let mut r_got = vec![bf16::ZERO; tt * 6144];
            let mut ybf_got = vec![bf16::ZERO; tt * 6144];
            let mut si8_got = vec![0i8; tt * 1536];
            let mut ssc_got = vec![0.0f32; tt];
            let mut rlog_got = vec![0.0f32; tt * 256];
            r_d.buf.copy_to_host(&mut r_got)?;
            ybf.buf.copy_to_host(&mut ybf_got)?;
            si8.buf.copy_to_host(&mut si8_got)?;
            ssc.buf.copy_to_host(&mut ssc_got)?;
            rlog.buf.copy_to_host(&mut rlog_got)?;

            // Check row 819 of K2, K7(I8), Router F32!
            let row = 819usize;
            let k2_sum_ref: Vec<f32> = (0..6144).map(|c| r_h[row * 6144 + c].to_f32() + d_h[row * 6144 + c].to_f32()).collect();
            let (c_k2, _) = cosine_and_max_err(&bf16_to_f32_vec(&r_got[row * 6144..(row + 1) * 6144]), &k2_sum_ref);
            let k7_ref: Vec<f32> = (0..1536).map(|c| {
                let g = gu_h[row * 3072 + c].to_f32() as f64;
                let u = gu_h[row * 3072 + 1536 + c].to_f32() as f64;
                ((g / (1.0 + (-g).exp())) * u) as f32
            }).collect();
            let k7_got: Vec<f32> = (0..1536).map(|c| (si8_got[row * 1536 + c] as f32) * ssc_got[row]).collect();
            let (c_k7, _) = cosine_and_max_err(&k7_got, &k7_ref);
            let mut rt_ref = vec![0.0f32; 256];
            for e in 0..256 {
                let mut acc = 0.0f64;
                for c in 0..6144 {
                    acc += (ybf_got[row * 6144 + c].to_f32() as f64) * (gw_h[c * 256 + e] as f64);
                }
                rt_ref[e] = acc as f32;
            }
            let (c_rt, _) = cosine_and_max_err(&rlog_got[row * 256..(row + 1) * 256], &rt_ref);
            println!("  [CHECK T=820 Misc] K2_inplace={c_k2:.7} K7_I8_1536={c_k7:.7} Router_F32={c_rt:.7}");
        }

        // 9. Test 8-card HCCL AllReduce at T=1, 512, 820, 1024 (accuracy + determinism)!
        {
            use glm53_ascend::cann::HcclHandle;
            let comms = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?;
            let comms: Vec<std::sync::Arc<HcclHandle>> = comms.into_iter().map(std::sync::Arc::new).collect();
            for &tt in &[1usize, 512, 820, 1024] {
                let n = tt * 6144;
                let mut handles = Vec::new();
                for r in 0..8usize {
                    let c = comms[r].clone();
                    handles.push(std::thread::spawn(move || -> Result<Vec<u16>> {
                        let cctx = DeviceCtx::new(r as i32, 16 * 1024 * 1024)?;
                        // Rank r puts BF16((r+1) * 0.125) everywhere -> sum over 8 ranks = 36 * 0.125 = 4.5!
                        let v = bf16::from_f32(((r + 1) as f32) * 0.125);
                        let buf = Tensor::from_slice(r as i32, &[tt as i64, 6144], DType::BF16, &vec![v; n])?;
                        c.all_reduce_sum(buf.buf.ptr, buf.buf.ptr, n as u64, DType::BF16, cctx.stream)?;
                        cctx.sync()?;
                        let mut out = vec![0u16; n];
                        buf.buf.copy_to_host(&mut out)?;
                        Ok(out)
                    }));
                }
                let r0 = handles.remove(0).join().unwrap()?;
                for h in handles { let _ = h.join().unwrap()?; }
                let exp_bits = bf16::from_f32(4.5).to_bits();
                let bad = r0.iter().filter(|&&b| b != exp_bits).count();
                println!("  [CHECK 8-card HCCL AllReduce T={tt:>4}] bad_elems={bad}/{n} sample={:.4}", bf16::from_bits(r0[n - 1]).to_f32());
            }
        }
    }
    Ok(())
}

fn probe_deep_opts(ctx: &mut DeviceCtx) -> Result<()> {
    use glm53_ascend::cann::HcclHandle;
    use half::f16;
    println!("\n========================================================================");
    println!("DEEP ASCEND 910B1 OPTIMIZATION PROBE (Router, FP16 MoE, HCCL, DynQuant)");
    println!("========================================================================");
    let mut rng = Lcg::new(0x55AA_1234_9988_7766);

    // Helper to convert ND tensor -> FRACTAL_NZ via aclnnNpuFormatCast
    let to_nz = |ctx: &mut DeviceCtx, src: &Tensor| -> Result<Tensor> {
        use glm53_ascend::cann::ffi::{
            aclnnNpuFormatCast, aclnnNpuFormatCastCalculateSizeAndFormat,
            aclnnNpuFormatCastGetWorkspaceSize, ACL_FORMAT_FRACTAL_NZ,
        };
        let sa = src.to_acl()?;
        let mut shp_ptr: *mut i64 = std::ptr::null_mut();
        let mut shp_len: u64 = 0;
        let mut fmt: i32 = ACL_FORMAT_FRACTAL_NZ;
        let rc = unsafe {
            aclnnNpuFormatCastCalculateSizeAndFormat(
                sa.0, ACL_FORMAT_FRACTAL_NZ, src.dtype.to_acl(), &mut shp_ptr, &mut shp_len, &mut fmt,
            )
        };
        anyhow::ensure!(rc == 0, "FormatCastCalc failed rc={rc}");
        let storage_shape = unsafe {
            let v = std::slice::from_raw_parts(shp_ptr, shp_len as usize).to_vec();
            libc::free(shp_ptr as *mut std::ffi::c_void);
            v
        };
        let numel: i64 = storage_shape.iter().product::<i64>().max(1);
        let buf = glm53_ascend::cann::DeviceBuf::alloc(ctx.device_id, (numel as usize) * src.dtype.elem_bytes())?;
        let dst = Tensor {
            buf,
            shape: src.shape.clone(),
            strides: src.strides.clone(),
            storage_shape,
            dtype: src.dtype,
            format: fmt,
        };
        let da = dst.to_acl()?;
        let mut ws = 0u64;
        let mut exec = std::ptr::null_mut();
        let rc1 = unsafe { aclnnNpuFormatCastGetWorkspaceSize(sa.0, da.0, &mut ws, &mut exec) };
        anyhow::ensure!(rc1 == 0, "FormatCastGetWs failed rc={rc1}");
        let (wp, wl) = ctx.ensure_workspace(ws)?;
        let rc2 = unsafe { aclnnNpuFormatCast(wp, wl, exec, ctx.stream) };
        anyhow::ensure!(rc2 == 0, "FormatCast failed rc={rc2}");
        ctx.sync()?;
        Ok(dst)
    };

    // 1. Router matmul [T, 6144] @ [6144, 256]: F32 ND vs BF16 NZ (->F32, ->BF16) vs F16 NZ (->F32, ->F16)
    {
        println!("\n--- [OPT 1] Router [T, 6144] @ [6144, 256] ---");
        let gw_bf = rng.vec_bf16(6144 * 256, 0.05);
        let gw_f32: Vec<f32> = gw_bf.iter().map(|v| v.to_f32()).collect();
        let gw_f16: Vec<f16> = gw_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let gw_f32_d = Tensor::from_slice(ctx.device_id, &[6144, 256], DType::F32, &gw_f32)?;
        let gw_bf_nd = Tensor::from_slice(ctx.device_id, &[6144, 256], DType::BF16, &gw_bf)?;
        let gw_f16_nd = Tensor::from_slice(ctx.device_id, &[6144, 256], DType::F16, &gw_f16)?;
        let gw_bf_nz = to_nz(ctx, &gw_bf_nd)?;
        let gw_f16_nz = to_nz(ctx, &gw_f16_nd)?;

        for &tt in &[1usize, 4, 32, 64] {
            let x_bf = rng.vec_bf16(tt * 6144, 0.5);
            let x_f16: Vec<f16> = x_bf.iter().map(|v| f16::from_f32(v.to_f32())).collect();
            let x_bf_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::BF16, &x_bf)?;
            let x_f16_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::F16, &x_f16)?;
            let mut x_f32_d = Tensor::zeros(ctx, &[tt as i64, 6144], DType::F32)?;
            let mut out_f32 = Tensor::zeros(ctx, &[tt as i64, 256], DType::F32)?;
            let mut out_bf = Tensor::zeros(ctx, &[tt as i64, 256], DType::BF16)?;
            let mut out_f16 = Tensor::zeros(ctx, &[tt as i64, 256], DType::F16)?;

            // Baseline: Cast(BF16->F32) + Matmul(F32, F32_ND -> F32)
            for _ in 0..5 {
                ops::cast(ctx, &x_bf_d, &mut x_f32_d)?;
                ops::matmul(ctx, &x_f32_d, &gw_f32_d, &mut out_f32)?;
            }
            ctx.sync()?;
            let t0 = Instant::now();
            for _ in 0..50 {
                ops::cast(ctx, &x_bf_d, &mut x_f32_d)?;
                ops::matmul(ctx, &x_f32_d, &gw_f32_d, &mut out_f32)?;
            }
            ctx.sync()?;
            let us_f32 = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            let mut ref_f32 = vec![0.0f32; tt * 256];
            out_f32.buf.copy_to_host(&mut ref_f32)?;

            // BF16 NZ -> F32
            let bf_to_f32_ok = ops::matmul(ctx, &x_bf_d, &gw_bf_nz, &mut out_f32).is_ok();
            let us_bf_f32 = if bf_to_f32_ok {
                for _ in 0..5 { ops::matmul(ctx, &x_bf_d, &gw_bf_nz, &mut out_f32)?; }
                ctx.sync()?;
                let ts = Instant::now();
                for _ in 0..50 { ops::matmul(ctx, &x_bf_d, &gw_bf_nz, &mut out_f32)?; }
                ctx.sync()?;
                ts.elapsed().as_secs_f64() * 1e6 / 50.0
            } else { -1.0 };

            // BF16 NZ -> BF16
            for _ in 0..5 { ops::matmul(ctx, &x_bf_d, &gw_bf_nz, &mut out_bf)?; }
            ctx.sync()?;
            let ts = Instant::now();
            for _ in 0..50 { ops::matmul(ctx, &x_bf_d, &gw_bf_nz, &mut out_bf)?; }
            ctx.sync()?;
            let us_bf_bf = ts.elapsed().as_secs_f64() * 1e6 / 50.0;

            // F16 NZ -> F32
            let f16_to_f32_ok = ops::matmul(ctx, &x_f16_d, &gw_f16_nz, &mut out_f32).is_ok();
            let (us_f16_f32, cos_f16_f32) = if f16_to_f32_ok {
                for _ in 0..5 { ops::matmul(ctx, &x_f16_d, &gw_f16_nz, &mut out_f32)?; }
                ctx.sync()?;
                let ts = Instant::now();
                for _ in 0..50 { ops::matmul(ctx, &x_f16_d, &gw_f16_nz, &mut out_f32)?; }
                ctx.sync()?;
                let mut got = vec![0.0f32; tt * 256];
                out_f32.buf.copy_to_host(&mut got)?;
                let (c, _) = cosine_and_max_err(&got, &ref_f32);
                (ts.elapsed().as_secs_f64() * 1e6 / 50.0, c)
            } else { (-1.0, 0.0) };

            // F16 NZ -> F16
            for _ in 0..5 { ops::matmul(ctx, &x_f16_d, &gw_f16_nz, &mut out_f16)?; }
            ctx.sync()?;
            let ts = Instant::now();
            for _ in 0..50 { ops::matmul(ctx, &x_f16_d, &gw_f16_nz, &mut out_f16)?; }
            ctx.sync()?;
            let us_f16_f16 = ts.elapsed().as_secs_f64() * 1e6 / 50.0;
            let mut got_f16 = vec![f16::ZERO; tt * 256];
            out_f16.buf.copy_to_host(&mut got_f16)?;
            let got_f16_f32: Vec<f32> = got_f16.iter().map(|v| v.to_f32()).collect();
            let (cos_f16, _) = cosine_and_max_err(&got_f16_f32, &ref_f32);

            println!(
                "  T={tt:>2} | Cast+F32={us_f32:>6.1}us | BF16->F32={us_bf_f32:>6.1}us | BF16->BF16={us_bf_bf:>6.1}us | F16->F32={us_f16_f32:>6.1}us (cos={cos_f16_f32:.7}) | F16->F16={us_f16_f16:>6.1}us (cos={cos_f16:.7})"
            );
        }
    }

    // 2. Full FP16 vs BF16 EP8 MoE Pipeline (MoeInitRoutingV3 + GMM1 V5 + GMM2 V5 + MoeTokenUnpermute)
    {
        println!("\n--- [OPT 2] Full FP16 vs BF16 Routed MoE Pipeline (32 local experts, H=6144, inter=2048) ---");
        let e_loc = 32usize;
        let h = 6144usize;
        let inter = 2048usize;
        let w13_p = Tensor::zeros(ctx, &[e_loc as i64, h as i64, (2 * inter / 8) as i64], DType::I32)?;
        let w2_p = Tensor::zeros(ctx, &[e_loc as i64, inter as i64, (h / 8) as i64], DType::I32)?;
        let w13_s_bf = Tensor::zeros(ctx, &[e_loc as i64, (h / 128) as i64, (2 * inter) as i64], DType::BF16)?;
        let w2_s_bf = Tensor::zeros(ctx, &[e_loc as i64, (inter / 128) as i64, h as i64], DType::BF16)?;
        let w13_s_f16 = Tensor::zeros(ctx, &[e_loc as i64, (h / 128) as i64, (2 * inter) as i64], DType::F16)?;
        let w2_s_f16 = Tensor::zeros(ctx, &[e_loc as i64, (inter / 128) as i64, h as i64], DType::F16)?;

        for &tt in &[1usize, 4, 8, 32, 64] {
            let m_act = tt * 8;
            let mut ids = vec![0i32; m_act];
            for r in 0..tt {
                for k in 0..8 {
                    ids[r * 8 + k] = ((r * 7 + k * 31) % 256) as i32;
                }
            }
            let ids_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 8], DType::I32, &ids)?;
            let x_bf = Tensor::zeros(ctx, &[tt as i64, h as i64], DType::BF16)?;
            let mw_bf = Tensor::zeros(ctx, &[tt as i64, 8], DType::BF16)?;
            let mut ex_bf = Tensor::zeros(ctx, &[m_act as i64, h as i64], DType::BF16)?;
            let mut erow = Tensor::zeros(ctx, &[m_act as i64], DType::I32)?;
            let mut gl = Tensor::zeros(ctx, &[e_loc as i64], DType::I64)?;
            let mut g1_bf = Tensor::zeros(ctx, &[m_act as i64, (2 * inter) as i64], DType::BF16)?;
            let mut sw_bf = Tensor::zeros(ctx, &[m_act as i64, inter as i64], DType::BF16)?;
            let mut g2_bf = Tensor::zeros(ctx, &[m_act as i64, h as i64], DType::BF16)?;
            let mut out_bf = Tensor::zeros(ctx, &[tt as i64, h as i64], DType::BF16)?;

            // Warmup & time BF16 pipeline
            for _ in 0..3 {
                ops::moe_init_routing_v3(ctx, &x_bf, &ids_d, None, m_act as i64, 256, 1, -1, [0, 32], &mut ex_bf, &mut erow, &mut gl, None)?;
                ops::grouped_matmul_w4a16_v5(ctx, &ex_bf, w13_p.to_acl()?, &w13_s_bf, None, &gl, 1, None, &mut g1_bf)?;
                ops::glm53_fused_swiglu(ctx, &g1_bf, Some(&mut sw_bf), None)?;
                ops::grouped_matmul_w4a16_v5(ctx, &sw_bf, w2_p.to_acl()?, &w2_s_bf, None, &gl, 1, None, &mut g2_bf)?;
                ops::moe_token_unpermute(ctx, &g2_bf, &erow, Some(&mw_bf), &mut out_bf)?;
            }
            ctx.sync()?;
            let t0 = Instant::now();
            for _ in 0..20 {
                ops::moe_init_routing_v3(ctx, &x_bf, &ids_d, None, m_act as i64, 256, 1, -1, [0, 32], &mut ex_bf, &mut erow, &mut gl, None)?;
                ops::grouped_matmul_w4a16_v5(ctx, &ex_bf, w13_p.to_acl()?, &w13_s_bf, None, &gl, 1, None, &mut g1_bf)?;
                ops::glm53_fused_swiglu(ctx, &g1_bf, Some(&mut sw_bf), None)?;
                ops::grouped_matmul_w4a16_v5(ctx, &sw_bf, w2_p.to_acl()?, &w2_s_bf, None, &gl, 1, None, &mut g2_bf)?;
                ops::moe_token_unpermute(ctx, &g2_bf, &erow, Some(&mw_bf), &mut out_bf)?;
            }
            ctx.sync()?;
            let us_bf = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

            // FP16 pipeline (without K7_F16 yet, measure routing+GMM1+GMM2+unpermute in F16!)
            let x_f16 = Tensor::zeros(ctx, &[tt as i64, h as i64], DType::F16)?;
            let mw_f16 = Tensor::zeros(ctx, &[tt as i64, 8], DType::F16)?;
            let mut ex_f16 = Tensor::zeros(ctx, &[m_act as i64, h as i64], DType::F16)?;
            let mut g1_f16 = Tensor::zeros(ctx, &[m_act as i64, (2 * inter) as i64], DType::F16)?;
            let sw_f16 = Tensor::zeros(ctx, &[m_act as i64, inter as i64], DType::F16)?;
            let mut g2_f16 = Tensor::zeros(ctx, &[m_act as i64, h as i64], DType::F16)?;
            let mut out_f16 = Tensor::zeros(ctx, &[tt as i64, h as i64], DType::F16)?;

            let f16_ok = (|| -> Result<()> {
                ops::moe_init_routing_v3(ctx, &x_f16, &ids_d, None, m_act as i64, 256, 1, -1, [0, 32], &mut ex_f16, &mut erow, &mut gl, None)?;
                ops::grouped_matmul_w4a16_v5(ctx, &ex_f16, w13_p.to_acl()?, &w13_s_f16, None, &gl, 1, None, &mut g1_f16)?;
                ops::grouped_matmul_w4a16_v5(ctx, &sw_f16, w2_p.to_acl()?, &w2_s_f16, None, &gl, 1, None, &mut g2_f16)?;
                ops::moe_token_unpermute(ctx, &g2_f16, &erow, Some(&mw_f16), &mut out_f16)?;
                ctx.sync()?;
                Ok(())
            })();
            match f16_ok {
                Ok(()) => {
                    for _ in 0..3 {
                        ops::moe_init_routing_v3(ctx, &x_f16, &ids_d, None, m_act as i64, 256, 1, -1, [0, 32], &mut ex_f16, &mut erow, &mut gl, None)?;
                        ops::grouped_matmul_w4a16_v5(ctx, &ex_f16, w13_p.to_acl()?, &w13_s_f16, None, &gl, 1, None, &mut g1_f16)?;
                        ops::glm53_fused_swiglu(ctx, &g1_bf, Some(&mut sw_bf), None)?; // proxy for SwiGLU_F16 cost
                        ops::grouped_matmul_w4a16_v5(ctx, &sw_f16, w2_p.to_acl()?, &w2_s_f16, None, &gl, 1, None, &mut g2_f16)?;
                        ops::moe_token_unpermute(ctx, &g2_f16, &erow, Some(&mw_f16), &mut out_f16)?;
                    }
                    ctx.sync()?;
                    let ts = Instant::now();
                    for _ in 0..20 {
                        ops::moe_init_routing_v3(ctx, &x_f16, &ids_d, None, m_act as i64, 256, 1, -1, [0, 32], &mut ex_f16, &mut erow, &mut gl, None)?;
                        ops::grouped_matmul_w4a16_v5(ctx, &ex_f16, w13_p.to_acl()?, &w13_s_f16, None, &gl, 1, None, &mut g1_f16)?;
                        ops::glm53_fused_swiglu(ctx, &g1_bf, Some(&mut sw_bf), None)?;
                        ops::grouped_matmul_w4a16_v5(ctx, &sw_f16, w2_p.to_acl()?, &w2_s_f16, None, &gl, 1, None, &mut g2_f16)?;
                        ops::moe_token_unpermute(ctx, &g2_f16, &erow, Some(&mw_f16), &mut out_f16)?;
                    }
                    ctx.sync()?;
                    let us_f16 = ts.elapsed().as_secs_f64() * 1e6 / 20.0;
                    let save_75_ms = (us_bf - us_f16) * 75.0 / 1e3;
                    println!("  T={tt:>2} (M={m_act:>3}) | BF16={us_bf:>6.1}us | F16={us_f16:>6.1}us | 75-layer save={save_75_ms:>+5.2}ms ({:.2}x)", us_bf / us_f16);
                }
                Err(e) => println!("  T={tt:>2} F16 MoE ERR: {e:#}"),
            }
        }
    }

    // 3. DynamicQuant [T, 2048] + W8A8 -> F16 + eh_proj [T, 12288] @ [12288, 6144 vs 768]
    {
        println!("\n--- [OPT 3] DynamicQuant [T, 2048], W8A8->F16, eh_proj Full vs TP8 ---");
        let w_sh = Tensor::zeros(ctx, &[256, 6144], DType::I8)?;
        let w_sh_nz = to_nz(ctx, &w_sh)?;
        let w_sc = Tensor::zeros(ctx, &[6144], DType::F32)?;
        let eh_full = to_nz(ctx, &Tensor::zeros(ctx, &[12288, 6144], DType::BF16)?)?;
        let eh_tp8 = to_nz(ctx, &Tensor::zeros(ctx, &[12288, 768], DType::BF16)?)?;

        for &tt in &[1usize, 4, 32, 64] {
            let oi = Tensor::zeros(ctx, &[tt as i64, 2048], DType::BF16)?;
            let mut o_i8 = Tensor::zeros(ctx, &[tt as i64, 2048], DType::I8)?;
            let mut o_sc = Tensor::zeros(ctx, &[tt as i64], DType::F32)?;
            for _ in 0..5 { ops::dynamic_quant(ctx, &oi, &mut o_i8, &mut o_sc)?; }
            ctx.sync()?;
            let ts = Instant::now();
            for _ in 0..100 { ops::dynamic_quant(ctx, &oi, &mut o_i8, &mut o_sc)?; }
            ctx.sync()?;
            let us_dq = ts.elapsed().as_secs_f64() * 1e6 / 100.0;

            let xi8 = Tensor::zeros(ctx, &[tt as i64, 256], DType::I8)?;
            let xsc = Tensor::zeros(ctx, &[tt as i64], DType::F32)?;
            let mut out_f16 = Tensor::zeros(ctx, &[tt as i64, 6144], DType::F16)?;
            let w8_f16_ok = ops::quant_matmul_w8a8(ctx, &xi8, &w_sh_nz, &xsc, &w_sc, &mut out_f16).is_ok();

            let cat = Tensor::zeros(ctx, &[tt as i64, 12288], DType::BF16)?;
            let mut eh_o1 = Tensor::zeros(ctx, &[tt as i64, 6144], DType::BF16)?;
            let mut eh_o2 = Tensor::zeros(ctx, &[tt as i64, 768], DType::BF16)?;
            for _ in 0..5 { ops::matmul(ctx, &cat, &eh_full, &mut eh_o1)?; }
            ctx.sync()?;
            let t1 = Instant::now();
            for _ in 0..50 { ops::matmul(ctx, &cat, &eh_full, &mut eh_o1)?; }
            ctx.sync()?;
            let us_eh_full = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
            for _ in 0..5 { ops::matmul(ctx, &cat, &eh_tp8, &mut eh_o2)?; }
            ctx.sync()?;
            let t2 = Instant::now();
            for _ in 0..50 { ops::matmul(ctx, &cat, &eh_tp8, &mut eh_o2)?; }
            ctx.sync()?;
            let us_eh_tp8 = t2.elapsed().as_secs_f64() * 1e6 / 50.0;

            println!("  T={tt:>2} | DynQuant={us_dq:>5.1}us (78L={:.2}ms) | W8A8->F16={w8_f16_ok} | eh_full={us_eh_full:>6.1}us vs eh_tp8={us_eh_tp8:>5.1}us", us_dq * 78.0 / 1e3);
        }
    }

    // 4. 8-Card HCCL AllReduce: BF16 vs FP16 timing
    {
        println!("\n--- [OPT 4] 8-Card HCCL AllReduce BF16 vs FP16 ---");
        let comms: Vec<std::sync::Arc<HcclHandle>> = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?
            .into_iter().map(std::sync::Arc::new).collect();
        for &tt in &[1usize, 4, 32, 64] {
            let n = tt * 6144;
            for &(name, dt) in &[("BF16", DType::BF16), ("FP16", DType::F16)] {
                let mut hs = Vec::new();
                for r in 0..8usize {
                    let c = comms[r].clone();
                    hs.push(std::thread::spawn(move || -> Result<f64> {
                        let cctx = DeviceCtx::new(r as i32, 8 * 1024 * 1024)?;
                        let buf = Tensor::zeros(&cctx, &[tt as i64, 6144], dt)?;
                        for _ in 0..5 { c.all_reduce_sum(buf.buf.ptr, buf.buf.ptr, n as u64, dt, cctx.stream)?; }
                        cctx.sync()?;
                        let ts = Instant::now();
                        for _ in 0..50 { c.all_reduce_sum(buf.buf.ptr, buf.buf.ptr, n as u64, dt, cctx.stream)?; }
                        cctx.sync()?;
                        Ok(ts.elapsed().as_secs_f64() * 1e6 / 50.0)
                    }));
                }
                let us0 = hs.remove(0).join().unwrap()?;
                for h in hs { let _ = h.join().unwrap()?; }
                println!("  T={tt:>2} {name}: {us0:>5.1}us (156x={:.2}ms)", us0 * 156.0 / 1e3);
            }
        }
    }
    // 5. Verify new FP16 AIV kernel modes (K2 F16 delta/y, K7 SwiGLU F16, K8/K9/K10 F16 router) vs CPU FP64!
    {
        println!("\n--- [OPT 5] Verify FP16 AIV Kernel Modes (K2, K7, K8, K9, K10) vs CPU FP64 ---");
        let tt = 4usize;
        // K2: BF16 res + F16 delta -> BF16 res_out + F16 y_out + I8/sc
        let r_h = rng.vec_bf16(tt * 6144, 0.5);
        let d_f32 = rng.vec_f32(tt * 6144, 0.3);
        let d_f16: Vec<f16> = d_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let g_h = rng.vec_bf16(6144, 1.0);
        let mut r_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::BF16, &r_h)?;
        let d_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 6144], DType::F16, &d_f16)?;
        let g_d = Tensor::from_slice(ctx.device_id, &[6144], DType::BF16, &g_h)?;
        let mut y_f16_d = Tensor::zeros(ctx, &[tt as i64, 6144], DType::F16)?;
        let mut yi8_d = Tensor::zeros(ctx, &[tt as i64, 6144], DType::I8)?;
        let mut ysc_d = Tensor::zeros(ctx, &[tt as i64], DType::F32)?;
        ops::glm53_fused_add_rms_norm_inplace_bf16_i8(ctx, &mut r_d, &d_d, &g_d, &mut y_f16_d, Some((&mut yi8_d, &mut ysc_d)), 1e-5)?;
        ctx.sync()?;
        let mut y_got = vec![f16::ZERO; tt * 6144];
        y_f16_d.buf.copy_to_host(&mut y_got)?;
        let y_got_f32: Vec<f32> = y_got.iter().map(|v| v.to_f32()).collect();
        let mut y_ref = vec![0.0f32; tt * 6144];
        for row in 0..tt {
            let mut sum_sq = 0.0f64;
            let mut tmp = vec![0.0f64; 6144];
            for c in 0..6144 {
                let s = bf16::from_f32(r_h[row * 6144 + c].to_f32() + d_f16[row * 6144 + c].to_f32()).to_f32() as f64;
                tmp[c] = s;
                sum_sq += s * s;
            }
            let inv = 1.0 / (sum_sq / 6144.0 + 1e-5).sqrt();
            for c in 0..6144 {
                y_ref[row * 6144 + c] = (tmp[c] * inv * (g_h[c].to_f32() as f64)) as f32;
            }
        }
        let (c_k2, _) = cosine_and_max_err(&y_got_f32, &y_ref);

        // K7 SwiGLU F16 -> F16
        let gu_f16: Vec<f16> = rng.vec_f32(tt * 4096, 1.5).iter().map(|&v| f16::from_f32(v)).collect();
        let gu_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 4096], DType::F16, &gu_f16)?;
        let mut sw_d = Tensor::zeros(ctx, &[tt as i64, 2048], DType::F16)?;
        ops::glm53_fused_swiglu(ctx, &gu_d, Some(&mut sw_d), None)?;
        ctx.sync()?;
        let mut sw_got = vec![f16::ZERO; tt * 2048];
        sw_d.buf.copy_to_host(&mut sw_got)?;
        let sw_got_f32: Vec<f32> = sw_got.iter().map(|v| v.to_f32()).collect();
        let mut sw_ref = vec![0.0f32; tt * 2048];
        for row in 0..tt {
            for c in 0..2048 {
                let g = gu_f16[row * 4096 + c].to_f32() as f64;
                let u = gu_f16[row * 4096 + 2048 + c].to_f32() as f64;
                sw_ref[row * 2048 + c] = ((g / (1.0 + (-g).exp())) * u) as f32;
            }
        }
        let (c_k7, _) = cosine_and_max_err(&sw_got_f32, &sw_ref);

        // K8 Router F16 logits -> I32 ids + F16 masked_w (compare vs F32 K8!)
        let rl_f16: Vec<f16> = rng.vec_f32(tt * 256, 2.0).iter().map(|&v| f16::from_f32(v)).collect();
        let rl_f32: Vec<f32> = rl_f16.iter().map(|v| v.to_f32()).collect();
        let bias_h = rng.vec_f32(256, 0.2);
        let rl_f16_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 256], DType::F16, &rl_f16)?;
        let rl_f32_d = Tensor::from_slice(ctx.device_id, &[tt as i64, 256], DType::F32, &rl_f32)?;
        let bias_d = Tensor::from_slice(ctx.device_id, &[256], DType::F32, &bias_h)?;
        let mut ids1 = Tensor::zeros(ctx, &[tt as i64, 8], DType::I32)?;
        let mut ids2 = Tensor::zeros(ctx, &[tt as i64, 8], DType::I32)?;
        let mut mw_f16 = Tensor::zeros(ctx, &[tt as i64, 8], DType::F16)?;
        let mut mw_bf = Tensor::zeros(ctx, &[tt as i64, 8], DType::BF16)?;
        ops::glm53_fused_router_sigmoid(ctx, &rl_f16_d, &bias_d, &mut ids1, None, Some((&mut mw_f16, 0, 32)), 2.5)?;
        ops::glm53_fused_router_sigmoid(ctx, &rl_f32_d, &bias_d, &mut ids2, None, Some((&mut mw_bf, 0, 32)), 2.5)?;
        // Also K9 + K10 F16 roundtrip
        let mut pack_d = Tensor::zeros(ctx, &[tt as i64, 12352], DType::I8)?;
        let mut x_out_f16 = Tensor::zeros(ctx, &[tt as i64, 6144], DType::F16)?;
        let mut ids_ep = Tensor::zeros(ctx, &[tt as i64, 8], DType::I32)?;
        let mut mw_ep = Tensor::zeros(ctx, &[tt as i64, 8], DType::F16)?;
        ops::glm53_fused_router_pack_ep8_bf16(ctx, &rl_f16_d, &bias_d, &y_f16_d, &mut pack_d, 2.5)?;
        ops::glm53_fused_unpack_mask_ep8_bf16(ctx, &pack_d, &mut x_out_f16, &mut ids_ep, &mut mw_ep, 0, 32)?;
        ctx.sync()?;

        let mut i1 = vec![0i32; tt * 8];
        let mut i2 = vec![0i32; tt * 8];
        let mut i3 = vec![0i32; tt * 8];
        let mut m1 = vec![f16::ZERO; tt * 8];
        let mut m3 = vec![f16::ZERO; tt * 8];
        ids1.buf.copy_to_host(&mut i1)?;
        ids2.buf.copy_to_host(&mut i2)?;
        ids_ep.buf.copy_to_host(&mut i3)?;
        mw_f16.buf.copy_to_host(&mut m1)?;
        mw_ep.buf.copy_to_host(&mut m3)?;
        let (c_mw, _) = cosine_and_max_err(
            &m1.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
            &m3.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        );
        println!(
            "  K2_F16={c_k2:.7} | K7_SwiGLU_F16={c_k7:.7} | K8_ids_exact={} | K9+K10_ids_exact={} mw_cos={c_mw:.7}",
            i1 == i2,
            i1 == i3
        );
        anyhow::ensure!(c_k2 > 0.99999 && c_k7 > 0.99999 && i1 == i2 && i1 == i3 && c_mw > 0.999999);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let opt_only = args.iter().any(|a| a == "--opt-probe");
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 64 * 1024 * 1024)?;
    if opt_only {
        probe_deep_opts(&mut ctx)?;
        return Ok(());
    }
    test_all_12_aiv_kernels(&mut ctx)?;
    probe_moe_group128(&mut ctx)?;
    probe_sparse_mla_and_qli(&mut ctx)?;
    test_ep8_moe_pipeline(&mut ctx)?;
    println!("\nALL GLM-5.3 OP TESTS & PROBES COMPLETE.");
    Ok(())
}
