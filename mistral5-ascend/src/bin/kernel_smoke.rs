use anyhow::Result;
use half::bf16;
use mistral5_ascend::cann::{ops, AclRuntime, DType, DeviceCtx, Tensor};
use std::time::Instant;

fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        v.push(u * scale);
    }
    v
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn bf16_round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn read_bf16_as_f32(t: &Tensor) -> Result<Vec<f32>> {
    let mut raw = vec![bf16::ZERO; t.numel()];
    t.buf.copy_to_host(&mut raw)?;
    Ok(raw.into_iter().map(|b| b.to_f32()).collect())
}

fn read_f32(t: &Tensor) -> Result<Vec<f32>> {
    let mut raw = vec![0.0f32; t.numel()];
    t.buf.copy_to_host(&mut raw)?;
    Ok(raw)
}

fn read_i32(t: &Tensor) -> Result<Vec<i32>> {
    let mut raw = vec![0i32; t.numel()];
    t.buf.copy_to_host(&mut raw)?;
    Ok(raw)
}

fn check_close(name: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{name}: len mismatch");
    let mut max_abs = 0.0f32;
    let mut max_idx = 0usize;
    for i in 0..got.len() {
        let d = (got[i] - exp[i]).abs();
        if d > max_abs {
            max_abs = d;
            max_idx = i;
        }
    }
    println!(
        "  [{}] {:34} max_abs={:.6} (tol={:.6}) at {} got={:.5} exp={:.5}",
        if max_abs <= tol { "PASS" } else { "FAIL" },
        name,
        max_abs,
        tol,
        max_idx,
        got[max_idx],
        exp[max_idx]
    );
    assert!(max_abs <= tol, "{name} FAILED: max_abs={max_abs} > {tol}");
}

fn main() -> Result<()> {
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 64 * 1024 * 1024)?;
    println!("=== Mistral 5 Flash Ascend 910B Kernel Parity & Microbenchmark (ALL 12 AIV Kernels) ===");

    // 1. clamped_relu2
    {
        let raw = lcg(4096, 101, 25.0);
        let x = Tensor::from_slice(0, &[4096], DType::BF16, &to_bf16(&raw))?;
        let mut out = Tensor::empty(0, &[4096], DType::BF16)?;
        ops::m5_clamped_relu2(&ctx, &x, &mut out, 16.0)?;
        ctx.sync()?;
        let got = read_bf16_as_f32(&out)?;
        let exp: Vec<f32> = raw.iter().map(|&v| {
            let b = bf16_round(v) as f64;
            let c = 16.0 * (b / 16.0).clamp(-20.0, 20.0).tanh();
            let r = c.max(0.0);
            bf16_round((r * r) as f32)
        }).collect();
        check_close("1. m5_clamped_relu2", &got, &exp, 1.5);
    }

    // 2. wide_residual_fused (write + extra + dual read, D=5632, T=2)
    {
        let (t, d) = (2usize, 5632usize);
        let sv = lcg(t * 3 * d, 201, 0.8);
        let uv = lcg(t * d, 202, 0.4);
        let ev = lcg(t * d, 203, 0.3);
        let wl = [0.2f32, -0.5, 0.7];
        let rl = [1.5f32, 0.8, 2.2];
        let r1 = [-0.3f32, 0.4, 0.9];
        let r2 = [0.6f32, -0.2, 0.1];
        let w1 = lcg(d, 204, 1.0);
        let w2 = lcg(d, 205, 1.0);
        let max_forget = 0.1f32;
        let eps = 1e-5f32;

        let s_in = Tensor::from_slice(0, &[t as i64, 3, d as i64], DType::BF16, &to_bf16(&sv))?;
        let u_t = Tensor::from_slice(0, &[t as i64, d as i64], DType::BF16, &to_bf16(&uv))?;
        let e_t = Tensor::from_slice(0, &[t as i64, d as i64], DType::BF16, &to_bf16(&ev))?;
        let wl_t = Tensor::from_slice(0, &[3], DType::BF16, &to_bf16(&wl))?;
        let rl_t = Tensor::from_slice(0, &[3], DType::BF16, &to_bf16(&rl))?;
        let r1_t = Tensor::from_slice(0, &[3], DType::BF16, &to_bf16(&r1))?;
        let r2_t = Tensor::from_slice(0, &[3], DType::BF16, &to_bf16(&r2))?;
        let w1_t = Tensor::from_slice(0, &[d as i64], DType::BF16, &to_bf16(&w1))?;
        let w2_t = Tensor::from_slice(0, &[d as i64], DType::BF16, &to_bf16(&w2))?;
        let mut s_out = Tensor::empty(0, &[t as i64, 3, d as i64], DType::BF16)?;
        let mut o1 = Tensor::empty(0, &[t as i64, d as i64], DType::BF16)?;
        let mut o2 = Tensor::empty(0, &[t as i64, d as i64], DType::BF16)?;

        ops::m5_wide_residual_fused(
            &ctx, &s_in, Some(&u_t), Some(&e_t), Some(&wl_t), Some(&rl_t),
            &r1_t, &w1_t, Some(&r2_t), Some(&w2_t),
            Some(&mut s_out), &mut o1, Some(&mut o2), max_forget, eps,
        )?;
        ctx.sync()?;

        let mut exp_s = vec![0.0f32; t * 3 * d];
        let mut exp_o1 = vec![0.0f32; t * d];
        let mut exp_o2 = vec![0.0f32; t * d];
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let w_f: [f64; 3] = [2.0 * sig(bf16_round(wl[0]) as f64), 2.0 * sig(bf16_round(wl[1]) as f64), 2.0 * sig(bf16_round(wl[2]) as f64)];
        let r_f: [f64; 3] = [1.0 - max_forget as f64 * sig(-(bf16_round(rl[0]) as f64)), 1.0 - max_forget as f64 * sig(-(bf16_round(rl[1]) as f64)), 1.0 - max_forget as f64 * sig(-(bf16_round(rl[2]) as f64))];
        let f1: [f64; 3] = [bf16_round(sig(bf16_round(r1[0]) as f64) as f32) as f64, bf16_round(sig(bf16_round(r1[1]) as f64) as f32) as f64, bf16_round(sig(bf16_round(r1[2]) as f64) as f32) as f64];
        let f2: [f64; 3] = [bf16_round(sig(bf16_round(r2[0]) as f64) as f32) as f64, bf16_round(sig(bf16_round(r2[1]) as f64) as f32) as f64, bf16_round(sig(bf16_round(r2[2]) as f64) as f32) as f64];

        for ti in 0..t {
            let mut m1 = vec![0.0f64; d];
            let mut m2 = vec![0.0f64; d];
            let (mut ss1, mut ss2) = (0.0f64, 0.0f64);
            for di in 0..d {
                let u = bf16_round(uv[ti * d + di]) as f64 + bf16_round(ev[ti * d + di]) as f64;
                let mut ns = [0.0f64; 3];
                for si in 0..3 {
                    let s0 = bf16_round(sv[(ti * 3 + si) * d + di]) as f64;
                    let nv = bf16_round((s0 * r_f[si] + u * w_f[si]) as f32);
                    exp_s[(ti * 3 + si) * d + di] = nv;
                    ns[si] = nv as f64;
                }
                let mv1 = bf16_round((f1[0] * ns[0] + f1[1] * ns[1] + f1[2] * ns[2]) as f32) as f64;
                let mv2 = bf16_round((f2[0] * ns[0] + f2[1] * ns[1] + f2[2] * ns[2]) as f32) as f64;
                m1[di] = mv1; m2[di] = mv2;
                ss1 += mv1 * mv1; ss2 += mv2 * mv2;
            }
            let rstd1 = 1.0 / (ss1 / d as f64 + eps as f64).sqrt();
            let rstd2 = 1.0 / (ss2 / d as f64 + eps as f64).sqrt();
            for di in 0..d {
                exp_o1[ti * d + di] = bf16_round((m1[di] * rstd1 * bf16_round(w1[di]) as f64) as f32);
                exp_o2[ti * d + di] = bf16_round((m2[di] * rstd2 * bf16_round(w2[di]) as f64) as f32);
            }
        }
        check_close("2a. m5_wide_residual streams", &read_bf16_as_f32(&s_out)?, &exp_s, 0.02);
        check_close("2b. m5_wide_residual out1", &read_bf16_as_f32(&o1)?, &exp_o1, 0.02);
        check_close("2c. m5_wide_residual out2", &read_bf16_as_f32(&o2)?, &exp_o2, 0.02);
    }

    // 3. causal_conv1d_silu (packed strided X_STRIDE=3860, C=3520 -> real TP8 H=5 shape!)
    {
        let (t, h) = (4usize, 5usize);
        let c = 704 * h;
        let x_stride = 772 * h;
        let sv = lcg(3 * c, 301, 0.6);
        let xv = lcg(t * x_stride, 302, 0.6);
        let wv = lcg(c * 4, 303, 0.5);
        let mut s_in = Tensor::from_slice(0, &[3, c as i64], DType::BF16, &to_bf16(&sv))?;
        let x_t = Tensor::from_slice(0, &[t as i64, x_stride as i64], DType::BF16, &to_bf16(&xv))?;
        let w_t = Tensor::from_slice(0, &[c as i64, 4], DType::BF16, &to_bf16(&wv))?;
        let mut out = Tensor::empty(0, &[t as i64, c as i64], DType::BF16)?;
        let mut s_out = Tensor::empty(0, &[3, c as i64], DType::BF16)?;
        ops::m5_causal_conv1d_silu(&ctx, &s_in, &x_t, &w_t, &mut out, &mut s_out)?;
        ctx.sync()?;

        let mut exp_out = vec![0.0f32; t * c];
        let mut exp_st = vec![0.0f32; 3 * c];
        for ci in 0..c {
            let mut st = [
                bf16_round(sv[ci]) as f64,
                bf16_round(sv[c + ci]) as f64,
                bf16_round(sv[2 * c + ci]) as f64,
            ];
            let w = [
                bf16_round(wv[ci * 4]) as f64,
                bf16_round(wv[ci * 4 + 1]) as f64,
                bf16_round(wv[ci * 4 + 2]) as f64,
                bf16_round(wv[ci * 4 + 3]) as f64,
            ];
            for ti in 0..t {
                let xval = bf16_round(xv[ti * x_stride + ci]) as f64;
                let y = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * xval;
                let silu = y / (1.0 + (-y).exp());
                exp_out[ti * c + ci] = bf16_round(silu as f32);
                st[0] = st[1]; st[1] = st[2]; st[2] = xval;
            }
            exp_st[ci] = bf16_round(st[0] as f32);
            exp_st[c + ci] = bf16_round(st[1] as f32);
            exp_st[2 * c + ci] = bf16_round(st[2] as f32);
        }
        check_close("3a. m5_causal_conv1d_silu out", &read_bf16_as_f32(&out)?, &exp_out, 0.02);
        check_close("3b. m5_causal_conv1d_silu state", &read_bf16_as_f32(&s_out)?, &exp_st, 1e-4);

        // Decode one token per launch with aliased state. Compare the actual
        // BF16 bits, including history carried from one launch to the next.
        let step_out = Tensor::empty(0, &[t as i64, c as i64], DType::BF16)?;
        for ti in 0..t {
            let row = x_t.slice_dim0(ti as i64, 1);
            let mut dst = step_out.slice_dim0(ti as i64, 1);
            ops::m5_causal_conv1d_silu_inplace(&ctx, &mut s_in, &row, &w_t, &mut dst)?;
        }
        ctx.sync()?;
        for (name, full, step) in [("output", &out, &step_out), ("state", &s_out, &s_in)] {
            let mut expected = vec![0u16; full.numel()];
            let mut got = vec![0u16; step.numel()];
            full.buf.copy_to_host(&mut expected)?;
            step.buf.copy_to_host(&mut got)?;
            anyhow::ensure!(got == expected, "in-place causal convolution {name} differs from prefill");
        }
        println!("  [PASS] 3c. in-place causal convolution matches prefill (output and state)");
    }

    // 4. gdp_step_packed (T=4, H=5 real TP8 shape, SAVE_SNAPS=true)
    {
        let (t, h, kdim, vdim) = (4usize, 5usize, 128usize, 64usize);
        let conv_stride = 704 * h;
        let proj_stride = 772 * h;
        let conv_v = lcg(t * conv_stride, 401, 0.6);
        let proj_v = lcg(t * proj_stride, 402, 0.6);
        let alog = lcg(h, 403, 0.5);
        let dtb = lcg(h, 404, 0.5);
        let s0v = lcg(h * vdim * kdim, 405, 0.2);
        let q_scale = (kdim as f32).powf(-0.5);

        let conv_t = Tensor::from_slice(0, &[t as i64, conv_stride as i64], DType::BF16, &to_bf16(&conv_v))?;
        let proj_t = Tensor::from_slice(0, &[t as i64, proj_stride as i64], DType::BF16, &to_bf16(&proj_v))?;
        let alog_t = Tensor::from_slice(0, &[h as i64], DType::F32, &alog)?;
        let dtb_t = Tensor::from_slice(0, &[h as i64], DType::F32, &dtb)?;
        let s0_t = Tensor::from_slice(0, &[h as i64, vdim as i64, kdim as i64], DType::F32, &s0v)?;
        let mut out = Tensor::empty(0, &[t as i64, h as i64, vdim as i64], DType::BF16)?;
        let mut snaps = Tensor::empty(0, &[t as i64, h as i64, vdim as i64, kdim as i64], DType::F32)?;

        ops::m5_gdp_step_packed(&ctx, &conv_t, &proj_t, &alog_t, &dtb_t, &s0_t, &mut out, &mut snaps, true, -20.0, q_scale)?;
        ctx.sync()?;

        // Exact FP64 reference
        let mut s: Vec<f64> = s0v.iter().map(|&x| x as f64).collect();
        let mut exp_out = vec![0.0f32; t * h * vdim];
        let mut exp_snap_last = vec![0.0f32; h * vdim * kdim];
        for ti in 0..t {
            for hi in 0..h {
                let x_dec = bf16_round(proj_v[ti * proj_stride + 768 * h + hi]) as f64 + dtb[hi] as f64;
                let sp = if x_dec <= 20.0 { (1.0 + x_dec.exp()).ln() } else { x_dec };
                let g = (-(alog[hi] as f64).exp() * sp).max(-20.0);
                let eg = g.exp();
                let s_off = hi * vdim * kdim;
                for i in 0..vdim * kdim { s[s_off + i] *= eg; }
                for m in 0..3 {
                    let k_off = ti * conv_stride + 128 * h + hi * 384 + m * 128;
                    let mut kv = [0.0f64; 128];
                    let mut kss = 0.0;
                    for j in 0..128 { kv[j] = bf16_round(conv_v[k_off + j]) as f64; kss += kv[j] * kv[j]; }
                    let kinv = 1.0 / (kss + 1e-6).sqrt();
                    for j in 0..128 { kv[j] *= kinv; }
                    let beta = 1.0 / (1.0 + (-(bf16_round(proj_v[ti * proj_stride + 769 * h + hi * 3 + m]) as f64)).exp());
                    let v_off = ti * conv_stride + 512 * h + hi * 192 + m * 64;
                    for r in 0..64 {
                        let mut vp = 0.0;
                        for j in 0..128 { vp += s[s_off + r * 128 + j] * kv[j]; }
                        let delta = beta * (bf16_round(conv_v[v_off + r]) as f64 - vp);
                        for j in 0..128 { s[s_off + r * 128 + j] += delta * kv[j]; }
                    }
                }
                let q_off = ti * conv_stride + hi * 128;
                let mut qv = [0.0f64; 128];
                let mut qss = 0.0;
                for j in 0..128 { qv[j] = bf16_round(conv_v[q_off + j]) as f64; qss += qv[j] * qv[j]; }
                let qinv = (q_scale as f64) / (qss + 1e-6).sqrt();
                for j in 0..128 { qv[j] *= qinv; }
                for r in 0..64 {
                    let mut o = 0.0;
                    for j in 0..128 { o += s[s_off + r * 128 + j] * qv[j]; }
                    exp_out[(ti * h + hi) * 64 + r] = bf16_round(o as f32);
                }
            }
            if ti == t - 1 {
                for i in 0..s.len() { exp_snap_last[i] = s[i] as f32; }
            }
        }
        check_close("4a. m5_gdp_step_packed out", &read_bf16_as_f32(&out)?, &exp_out, 0.02);
        let all_snaps = read_f32(&snaps)?;
        let last_off = (t - 1) * h * vdim * kdim;
        check_close("4b. m5_gdp_step_packed state", &all_snaps[last_off..], &exp_snap_last, 1e-4);

        // Microbench T=1 decode GDP (5 heads, 40 AIV cores!)
        let conv1 = Tensor::from_slice(0, &[1, conv_stride as i64], DType::BF16, &to_bf16(&conv_v[..conv_stride]))?;
        let proj1 = Tensor::from_slice(0, &[1, proj_stride as i64], DType::BF16, &to_bf16(&proj_v[..proj_stride]))?;
        let mut o1 = Tensor::empty(0, &[1, h as i64, vdim as i64], DType::BF16)?;
        let mut s1 = Tensor::empty(0, &[h as i64, vdim as i64, kdim as i64], DType::F32)?;
        for _ in 0..5 {
            ops::m5_gdp_step_packed(&ctx, &conv1, &proj1, &alog_t, &dtb_t, &s0_t, &mut o1, &mut s1, false, -20.0, q_scale)?;
        }
        ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..100 {
            ops::m5_gdp_step_packed(&ctx, &conv1, &proj1, &alog_t, &dtb_t, &s0_t, &mut o1, &mut s1, false, -20.0, q_scale)?;
        }
        ctx.sync()?;
        println!("      -> GDP T=1 (H=5) avg: {:.1} us/layer ({:.2} ms for 40 layers!)", t0.elapsed().as_secs_f64() * 1e4, t0.elapsed().as_secs_f64() * 400.0);
    }

    // 5. gated_rms_norm (packed gate in qkv_gate_db)
    {
        let (t, h) = (3usize, 5usize);
        let proj_stride = 772 * h;
        let xv = lcg(t * h * 64, 501, 1.5);
        let pv = lcg(t * proj_stride, 502, 1.5);
        let wv = lcg(h * 64, 503, 1.0);
        let xt = Tensor::from_slice(0, &[t as i64, h as i64, 64], DType::BF16, &to_bf16(&xv))?;
        let pt = Tensor::from_slice(0, &[t as i64, proj_stride as i64], DType::BF16, &to_bf16(&pv))?;
        let wt = Tensor::from_slice(0, &[(h * 64) as i64], DType::BF16, &to_bf16(&wv))?;
        let mut out = Tensor::empty(0, &[t as i64, h as i64, 64], DType::BF16)?;
        ops::m5_gated_rms_norm(&ctx, &xt, &pt, &wt, &mut out, proj_stride as i64, (704 * h) as i64, 1e-5)?;
        ctx.sync()?;

        let mut exp = vec![0.0f32; t * h * 64];
        for ti in 0..t {
            for hi in 0..h {
                let mut tmp = [0.0f64; 64];
                let mut ss = 0.0;
                for j in 0..64 {
                    let xf = bf16_round(xv[(ti * h + hi) * 64 + j]) as f64;
                    let gf = bf16_round(pv[ti * proj_stride + 704 * h + hi * 64 + j]) as f64;
                    tmp[j] = xf * (gf / (1.0 + (-gf).exp()));
                    ss += tmp[j] * tmp[j];
                }
                let rstd = 1.0 / (ss / 64.0 + 1e-5).sqrt();
                for j in 0..64 {
                    exp[(ti * h + hi) * 64 + j] = bf16_round((tmp[j] * rstd * bf16_round(wv[hi * 64 + j]) as f64) as f32);
                }
            }
        }
        check_close("5. m5_gated_rms_norm (packed)", &read_bf16_as_f32(&out)?, &exp, 0.02);
    }

    // 6. layer_norm_bf16 (D=5632, eps=1e-6)
    {
        let (t, d) = (2usize, 5632usize);
        let xv = lcg(t * d, 601, 1.2);
        let wv = lcg(d, 602, 1.0);
        let bv = lcg(d, 603, 0.5);
        let xt = Tensor::from_slice(0, &[t as i64, d as i64], DType::BF16, &to_bf16(&xv))?;
        let wt = Tensor::from_slice(0, &[d as i64], DType::BF16, &to_bf16(&wv))?;
        let bt = Tensor::from_slice(0, &[d as i64], DType::BF16, &to_bf16(&bv))?;
        let mut out = Tensor::empty(0, &[t as i64, d as i64], DType::BF16)?;
        ops::m5_layer_norm_bf16(&ctx, &xt, &wt, &bt, &mut out, 1e-6)?;
        ctx.sync()?;

        let mut exp = vec![0.0f32; t * d];
        for ti in 0..t {
            let mut mean = 0.0f64;
            for j in 0..d { mean += bf16_round(xv[ti * d + j]) as f64; }
            mean /= d as f64;
            let mut var = 0.0f64;
            for j in 0..d { let z = bf16_round(xv[ti * d + j]) as f64 - mean; var += z * z; }
            let rstd = 1.0 / (var / d as f64 + 1e-6).sqrt();
            for j in 0..d {
                let z = (bf16_round(xv[ti * d + j]) as f64 - mean) * rstd;
                exp[ti * d + j] = bf16_round((z * bf16_round(wv[j]) as f64 + bf16_round(bv[j]) as f64) as f32);
            }
        }
        check_close("6. m5_layer_norm_bf16 (D=5632)", &read_bf16_as_f32(&out)?, &exp, 0.02);
    }

    // 7. dsa_indexer_scores (T=3, N=64, p0=61 -> causal mask)
    {
        let (t, n, p0) = (3usize, 64usize, 61usize);
        let qv = lcg(t * 8 * 128, 701, 0.5);
        let kv = lcg(n * 128, 702, 0.5);
        let wv = lcg(t * 8, 703, 1.0);
        let qt = Tensor::from_slice(0, &[t as i64, 8, 128], DType::BF16, &to_bf16(&qv))?;
        let kt = Tensor::from_slice(0, &[n as i64, 128], DType::BF16, &to_bf16(&kv))?;
        let wt = Tensor::from_slice(0, &[t as i64, 8], DType::BF16, &to_bf16(&wv))?;
        let mut sc = Tensor::empty(0, &[t as i64, n as i64], DType::F32)?;
        ops::m5_dsa_indexer_scores(&ctx, &qt, &kt, &wt, &mut sc, p0 as i64)?;
        ctx.sync()?;

        let got = read_f32(&sc)?;
        for ti in 0..t {
            for j in 0..n {
                if j > p0 + ti {
                    assert!(got[ti * n + j].is_infinite() && got[ti * n + j].is_sign_negative());
                } else {
                    let mut acc = 0.0f64;
                    for hi in 0..8 {
                        let mut d = 0.0f64;
                        for k in 0..128 {
                            d += (bf16_round(qv[(ti * 8 + hi) * 128 + k]) as f64) * (bf16_round(kv[j * 128 + k]) as f64);
                        }
                        acc += (bf16_round(wv[ti * 8 + hi]) as f64 * 0.03125) * d.max(0.0);
                    }
                    assert!((got[ti * n + j] - acc as f32).abs() < 1e-3, "dsa_indexer mismatch at ({ti},{j})");
                }
            }
        }
        println!("  [PASS] 7. m5_dsa_indexer_scores            exact FP32 + causal -inf verified!");
    }

    // 8. moe_router_topk512 (E=512, K=10, NORMALIZED_SIGMOID + router_biases)
    {
        let t = 4usize;
        let lv = lcg(t * 512, 801, 2.0);
        let bv = lcg(512, 802, 0.4);
        let lt = Tensor::from_slice(0, &[t as i64, 512], DType::F32, &lv)?;
        let bt = Tensor::from_slice(0, &[512], DType::F32, &bv)?;
        let mut ids = Tensor::empty(0, &[t as i64, 10], DType::I32)?;
        let mut ws = Tensor::empty(0, &[t as i64, 10], DType::F32)?;
        ops::m5_moe_router_topk512(&ctx, &lt, &bt, &mut ids, &mut ws, true, 3.16)?;
        ctx.sync()?;

        let got_ids = read_i32(&ids)?;
        let got_w = read_f32(&ws)?;
        let mut exp_w = Vec::with_capacity(t * 10);
        for ti in 0..t {
            let mut pairs: Vec<(usize, f64, f64)> = (0..512).map(|e| {
                let l = lv[ti * 512 + e] as f64;
                let s = 1.0 / (1.0 + (-l).exp());
                (e, l + bv[e] as f64, s)
            }).collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let denom: f64 = pairs[..10].iter().map(|p| p.2).sum();
            for j in 0..10 {
                assert_eq!(got_ids[ti * 10 + j] as usize, pairs[j].0, "router id mismatch at t={ti} j={j}");
                exp_w.push(bf16_round(((pairs[j].2 / denom) * 3.16) as f32));
            }
        }
        check_close("8. m5_moe_router_topk512 (E=512)", &got_w, &exp_w, 0.01);
    }

    // 9. MXFP4 dequant + fused GEMV (exact OCP E2M1 + E8M0) + real [7168, 1536] microbenchmark!
    {
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let (t, n, k) = (2usize, 128usize, 1536usize);
        let mut w_u8 = vec![0u8; n * (k / 2)];
        for (i, b) in w_u8.iter_mut().enumerate() {
            let lo = ((i * 7 + 3) & 0x0F) as u8;
            let hi = ((i * 11 + 5) & 0x0F) as u8;
            *b = lo | (hi << 4);
        }
        let mut sc_u8 = vec![127u8; n * (k / 32)];
        for (i, s) in sc_u8.iter_mut().enumerate() {
            *s = (122 + (i % 9)) as u8; // varied E8M0 exponents 2^-5 .. 2^+3!
        }
        let xv = lcg(t * k, 901, 0.5);

        let wt = Tensor::from_slice(0, &[n as i64, (k / 2) as i64], DType::U8, &w_u8)?;
        let st = Tensor::from_slice(0, &[n as i64, (k / 32) as i64], DType::U8, &sc_u8)?;
        let xt = Tensor::from_slice(0, &[t as i64, k as i64], DType::BF16, &to_bf16(&xv))?;
        let mut deq = Tensor::empty(0, &[n as i64, k as i64], DType::BF16)?;
        let mut gemv_out = Tensor::empty(0, &[t as i64, n as i64], DType::BF16)?;

        ops::m5_mxfp4_dequant_bf16(&ctx, &wt, &st, &mut deq)?;
        ops::m5_mxfp4_gemv_fused(&ctx, &xt, &wt, &st, None, &mut gemv_out, 1, 16.0)?; // mode=1: fused clamped_relu2!
        ctx.sync()?;

        let mut exp_deq = vec![0.0f32; n * k];
        let mut exp_gemv = vec![0.0f32; t * n];
        for r in 0..n {
            for c in 0..k {
                let byte = w_u8[r * (k / 2) + c / 2];
                let nib = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let s = f32::from_bits((sc_u8[r * (k / 32) + c / 32] as u32) << 23);
                exp_deq[r * k + c] = bf16_round(LUT[nib as usize] * s);
            }
            for ti in 0..t {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += (bf16_round(xv[ti * k + c]) as f64) * (exp_deq[r * k + c] as f64);
                }
                let v = bf16_round(acc as f32) as f64;
                let cl = 16.0 * (v / 16.0).clamp(-20.0, 20.0).tanh();
                let rl = cl.max(0.0);
                exp_gemv[ti * n + r] = bf16_round((rl * rl) as f32);
            }
        }
        check_close("9a. m5_mxfp4_dequant_bf16 (E8M0)", &read_bf16_as_f32(&deq)?, &exp_deq, 1e-4);
        check_close("9b. m5_mxfp4_gemv+relu2 (fused)", &read_bf16_as_f32(&gemv_out)?, &exp_gemv, 0.5);

        // Real expert [7168, 1536] benchmark!
        let (bn, bk) = (7168usize, 1536usize);
        let bw = Tensor::from_slice(0, &[bn as i64, (bk / 2) as i64], DType::U8, &vec![0x35u8; bn * bk / 2])?;
        let bs = Tensor::from_slice(0, &[bn as i64, (bk / 32) as i64], DType::U8, &vec![125u8; bn * bk / 32])?;
        let bx = Tensor::from_slice(0, &[1, bk as i64], DType::BF16, &to_bf16(&xv[..bk]))?;
        let mut by = Tensor::empty(0, &[1, bn as i64], DType::BF16)?;
        let mut bdeq = Tensor::empty(0, &[bn as i64, bk as i64], DType::BF16)?;
        for _ in 0..3 {
            ops::m5_mxfp4_gemv_fused(&ctx, &bx, &bw, &bs, None, &mut by, 1, 16.0)?;
            ops::m5_mxfp4_dequant_bf16(&ctx, &bw, &bs, &mut bdeq)?;
        }
        ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..20 { ops::m5_mxfp4_gemv_fused(&ctx, &bx, &bw, &bs, None, &mut by, 1, 16.0)?; }
        ctx.sync()?;
        let gemv_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
        let t1 = Instant::now();
        for _ in 0..20 { ops::m5_mxfp4_dequant_bf16(&ctx, &bw, &bs, &mut bdeq)?; }
        ctx.sync()?;
        let deq_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
        // Also verify multi-pass K=2048 mode=2 (alpha accumulation like w2) against FP64 reference!
        {
            const E2M1: [f32; 16] = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0];
            let e8m0 = |s: u8| -> f32 { if s == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits((s as u32) << 23) } };
            let (t2, n2, k2) = (3usize, 192usize, 2048usize);
            let xv2 = lcg(t2 * k2, 9101, 0.25);
            let mut wb2 = vec![0u8; n2 * k2 / 2];
            let mut sb2 = vec![0u8; n2 * k2 / 32];
            for i in 0..wb2.len() { wb2[i] = ((i * 73 + 19) & 0xFF) as u8; }
            for i in 0..sb2.len() { sb2[i] = 124 + ((i * 11) % 6) as u8; }
            let prev_v = lcg(t2 * n2, 9102, 0.5);
            let alpha_v = vec![0.35f32, 0.72f32, 1.15f32];
            let x2_t = Tensor::from_slice(0, &[t2 as i64, k2 as i64], DType::BF16, &to_bf16(&xv2))?;
            let w2_t = Tensor::from_slice(0, &[n2 as i64, (k2 / 2) as i64], DType::U8, &wb2)?;
            let s2_t = Tensor::from_slice(0, &[n2 as i64, (k2 / 32) as i64], DType::U8, &sb2)?;
            let a2_t = Tensor::from_slice(0, &[t2 as i64], DType::F32, &alpha_v)?;
            let mut o2_t = Tensor::from_slice(0, &[t2 as i64, n2 as i64], DType::BF16, &to_bf16(&prev_v))?;
            ops::m5_mxfp4_gemv_fused(&ctx, &x2_t, &w2_t, &s2_t, Some(&a2_t), &mut o2_t, 2, 0.0)?;
            ctx.sync()?;
            let mut exp2 = vec![0.0f32; t2 * n2];
            for ti in 0..t2 {
                for r in 0..n2 {
                    let mut acc = 0.0f64;
                    for j in 0..k2 {
                        let byte = wb2[r * (k2 / 2) + j / 2];
                        let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                        let sc = e8m0(sb2[r * (k2 / 32) + j / 32]) as f64;
                        acc += (bf16_round(xv2[ti * k2 + j]) as f64) * (E2M1[nib as usize] as f64) * sc;
                    }
                    let pr = bf16_round(prev_v[ti * n2 + r]);
                    let val = bf16_round(acc as f32);
                    exp2[ti * n2 + r] = bf16_round(pr + alpha_v[ti] * val);
                }
            }
            check_close("9c. m5_mxfp4_gemv mode=2 (K=2048)", &read_bf16_as_f32(&o2_t)?, &exp2, 0.5);
        }
        // Benchmark T=4 w1 [7168x1536] and T=1 w2 [1536x7168]
        let bx4 = Tensor::from_slice(0, &[4, bk as i64], DType::BF16, &to_bf16(&vec![0.1f32; 4 * bk]))?;
        let mut by4 = Tensor::empty(0, &[4, bn as i64], DType::BF16)?;
        for _ in 0..3 { ops::m5_mxfp4_gemv_fused(&ctx, &bx4, &bw, &bs, None, &mut by4, 1, 16.0)?; }
        ctx.sync()?;
        let t2 = Instant::now();
        for _ in 0..50 { ops::m5_mxfp4_gemv_fused(&ctx, &bx4, &bw, &bs, None, &mut by4, 1, 16.0)?; }
        ctx.sync()?;
        let gemv4_us = t2.elapsed().as_secs_f64() * 1e6 / 50.0;

        let bw2 = Tensor::from_slice(0, &[bk as i64, (bn / 2) as i64], DType::U8, &vec![0x35u8; bk * bn / 2])?;
        let bs2 = Tensor::from_slice(0, &[bk as i64, (bn / 32) as i64], DType::U8, &vec![125u8; bk * bn / 32])?;
        let bx2 = Tensor::from_slice(0, &[1, bn as i64], DType::BF16, &to_bf16(&vec![0.1f32; bn]))?;
        let mut by2 = Tensor::empty(0, &[1, bk as i64], DType::BF16)?;
        for _ in 0..3 { ops::m5_mxfp4_gemv_fused(&ctx, &bx2, &bw2, &bs2, None, &mut by2, 0, 0.0)?; }
        ctx.sync()?;
        let t3 = Instant::now();
        for _ in 0..50 { ops::m5_mxfp4_gemv_fused(&ctx, &bx2, &bw2, &bs2, None, &mut by2, 0, 0.0)?; }
        ctx.sync()?;
        let w2_us = t3.elapsed().as_secs_f64() * 1e6 / 50.0;
        println!("      -> Expert w1 [7168x1536] MXFP4 GEMV(T=1): {:.1} us | GEMV(T=4): {:.1} us | Dequant->BF16: {:.1} us", gemv_us, gemv4_us, deq_us);
        println!("      -> Expert w2 [1536x7168] MXFP4 GEMV(T=1): {:.1} us | Full 1-expert (w1+w2) T=1: {:.1} us", w2_us, gemv_us + w2_us);
    }

    // 10. m5_mqa_attn_bf16 (BOTH Dense & Sparse topk=32, Hq=4, D=256)
    {
        let (t, hq, n, d, p0) = (2usize, 4usize, 128usize, 256usize, 126usize);
        let scale = (d as f32).powf(-0.5);
        let qv = lcg(t * hq * d, 1001, 0.4);
        let kv = lcg(n * d, 1002, 0.4);
        let vv = lcg(n * d, 1003, 0.4);
        let qt = Tensor::from_slice(0, &[t as i64, hq as i64, d as i64], DType::BF16, &to_bf16(&qv))?;
        let kt = Tensor::from_slice(0, &[n as i64, d as i64], DType::BF16, &to_bf16(&kv))?;
        let vt = Tensor::from_slice(0, &[n as i64, d as i64], DType::BF16, &to_bf16(&vv))?;
        let mut out_d = Tensor::empty(0, &[t as i64, hq as i64, d as i64], DType::BF16)?;
        ops::m5_mqa_attn_bf16(&ctx, &qt, &kt, &vt, None, &mut out_d, p0 as i64, scale)?;
        ctx.sync()?;

        let mut exp_d = vec![0.0f32; t * hq * d];
        for ti in 0..t {
            let lim = p0 + ti + 1;
            for hi in 0..hq {
                let mut scs = vec![0.0f64; lim];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..lim {
                    let mut dot = 0.0f64;
                    for k in 0..d {
                        dot += (bf16_round(qv[(ti * hq + hi) * d + k]) as f64) * (bf16_round(kv[j * d + k]) as f64);
                    }
                    scs[j] = dot * scale as f64;
                    if scs[j] > mx { mx = scs[j]; }
                }
                let mut lsum = 0.0f64;
                for s in &mut scs { *s = (*s - mx).exp(); lsum += *s; }
                for k in 0..d {
                    let mut acc = 0.0f64;
                    for j in 0..lim {
                        acc += (scs[j] / lsum) * (bf16_round(vv[j * d + k]) as f64);
                    }
                    exp_d[(ti * hq + hi) * d + k] = bf16_round(acc as f32);
                }
            }
        }
        check_close("10. m5_mqa_attn_bf16 (dense D=256)", &read_bf16_as_f32(&out_d)?, &exp_d, 0.01);
    }

    
    // =========================================================================
    // Suite 11: TP8 MXFP4 MoE Shootout (Exact Parity + Real 910B1 Latency!)
    //   Compare:
    //   A. Old Zero-Sync TP8 (dequant_topk + Cube matmul_nt per token)
    //   B. New Fused Zero-Sync TP8 GEMV (#18 w1_gemv + #19 w2_gemv, ZERO BF16 HBM roundtrip!)
    //   C. New Single-Launch Cube GroupedMatmulV4 (#20 deq_list + GMMv4 + #21 reduce_topk)
    // =========================================================================
    println!("\n=== Suite 11: TP8 MXFP4 MoE Shootout (E=512, K_top=10, H_loc=896, K=1536) ===");
    {
        use std::collections::HashMap;
        let dev = ctx.device_id;
        let e_tot = 512usize;
        let k_top = 10usize;
        let h_loc = 896usize;
        let k_dim = 1536usize;
        let clamp_scale = 16.0f32;

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            (rng >> 32) as u32
        };
        let mut w1_u8_h = vec![0u8; e_tot * h_loc * (k_dim / 2)];
        let mut w1_s_h  = vec![125u8; e_tot * h_loc * (k_dim / 32)];
        let mut w2_u8_h = vec![0u8; e_tot * k_dim * (h_loc / 2)];
        let mut w2_s_h  = vec![125u8; e_tot * k_dim * (h_loc / 32)];
        for b in w1_u8_h.iter_mut().step_by(17) { *b = (next_u32() & 0xFF) as u8; }
        for b in w2_u8_h.iter_mut().step_by(17) { *b = (next_u32() & 0xFF) as u8; }
        for s in w1_s_h.iter_mut().step_by(13)  { *s = 123 + (next_u32() % 5) as u8; }
        for s in w2_s_h.iter_mut().step_by(13)  { *s = 123 + (next_u32() % 5) as u8; }

        let bank_w1_u8 = Tensor::from_slice(dev, &[e_tot as i64, h_loc as i64, (k_dim / 2) as i64], DType::U8, &w1_u8_h)?;
        let bank_w1_s  = Tensor::from_slice(dev, &[e_tot as i64, h_loc as i64, (k_dim / 32) as i64], DType::U8, &w1_s_h)?;
        let bank_w2_u8 = Tensor::from_slice(dev, &[e_tot as i64, k_dim as i64, (h_loc / 2) as i64], DType::U8, &w2_u8_h)?;
        let bank_w2_s  = Tensor::from_slice(dev, &[e_tot as i64, k_dim as i64, (h_loc / 32) as i64], DType::U8, &w2_s_h)?;

        let mut deq_topk_w1 = Tensor::empty(dev, &[(k_top * h_loc) as i64, k_dim as i64], DType::BF16)?;
        let mut deq_topk_w2 = Tensor::empty(dev, &[k_dim as i64, (k_top * h_loc) as i64], DType::BF16)?;
        let gmm_w1_buf = Tensor::empty(dev, &[e_tot as i64, h_loc as i64, k_dim as i64], DType::BF16)?;
        let gmm_w2_buf = Tensor::empty(dev, &[e_tot as i64, k_dim as i64, h_loc as i64], DType::BF16)?;

        for &t in &[1usize, 4, 8, 16, 32, 128, 512] {
            let mut x_h = vec![0u16; t * k_dim];
            for v in &mut x_h {
                let f = ((next_u32() % 2000) as f32 / 1000.0 - 1.0) * 0.25;
                *v = half::bf16::from_f32(f).to_bits();
            }
            let mut ids_h = vec![0i32; t * k_top];
            let mut w_h = vec![0.0f32; t * k_top];
            for ti in 0..t {
                let mut used = Vec::new();
                let mut wsum = 0.0f32;
                for ki in 0..k_top {
                    let mut e = (next_u32() as usize) % e_tot;
                    while used.contains(&e) { e = (e + 1) % e_tot; }
                    used.push(e);
                    ids_h[ti * k_top + ki] = e as i32;
                    let w = 0.05 + (next_u32() % 100) as f32 / 1000.0;
                    w_h[ti * k_top + ki] = w;
                    wsum += w;
                }
                for ki in 0..k_top { w_h[ti * k_top + ki] /= wsum; }
            }

            let x_dev = Tensor::from_slice(dev, &[t as i64, k_dim as i64], DType::BF16, &x_h)?;
            let ids_dev = Tensor::from_slice(dev, &[t as i64, k_top as i64], DType::I32, &ids_h)?;
            let w_dev = Tensor::from_slice(dev, &[t as i64, k_top as i64], DType::F32, &w_h)?;

            let mut active: Vec<(i32, Vec<(usize, usize)>)> = Vec::new();
            let mut bpos: HashMap<i32, usize> = HashMap::new();
            for ti in 0..t {
                for ki in 0..k_top {
                    let e = ids_h[ti * k_top + ki];
                    if let Some(&p) = bpos.get(&e) {
                        active[p].1.push((ti, ki));
                    } else {
                        let p = active.len();
                        bpos.insert(e, p);
                        active.push((e, vec![(ti, ki)]));
                    }
                }
            }
            active.sort_unstable_by_key(|(e, _)| *e);
            let g_cnt = active.len();
            let mut exp_ids_h = Vec::with_capacity(g_cnt);
            let mut gl_cumsum_h = Vec::with_capacity(g_cnt);
            let mut gather_idx_h = Vec::with_capacity(t * k_top);
            let mut slots_h = vec![-1i32; t * k_top];
            let mut cur_slot = 0i32;
            for (e, assigns) in &active {
                exp_ids_h.push(*e);
                for &(ti, ki) in assigns {
                    gather_idx_h.push(ti as i32);
                    slots_h[ti * k_top + ki] = cur_slot;
                    cur_slot += 1;
                }
                gl_cumsum_h.push(cur_slot as i64);
            }
            let exp_ids_dev = Tensor::from_slice(dev, &[g_cnt as i64], DType::I32, &exp_ids_h)?;
            let gl_dev = Tensor::from_slice(dev, &[g_cnt as i64], DType::I64, &gl_cumsum_h)?;
            let gather_idx_dev = Tensor::from_slice(dev, &[(t * k_top) as i64], DType::I32, &gather_idx_h)?;
            let slots_dev = Tensor::from_slice(dev, &[t as i64, k_top as i64], DType::I32, &slots_h)?;

            let out_a = Tensor::empty(dev, &[t as i64, k_dim as i64], DType::BF16)?;
            let mut h1_a = Tensor::empty(dev, &[1, (k_top * h_loc) as i64], DType::BF16)?;
            let mut h1w_a = Tensor::empty(dev, &[1, (k_top * h_loc) as i64], DType::BF16)?;
            let mut h1w_b = Tensor::empty(dev, &[t as i64, k_top as i64, h_loc as i64], DType::BF16)?;
            let mut out_b = Tensor::empty(dev, &[t as i64, k_dim as i64], DType::BF16)?;

            let m_tot = (t * k_top) as i64;
            let mut x_gath = Tensor::empty(dev, &[m_tot, k_dim as i64], DType::BF16)?;
            let mut h1_c = Tensor::empty(dev, &[m_tot, h_loc as i64], DType::BF16)?;
            let mut h1a_c = Tensor::empty(dev, &[m_tot, h_loc as i64], DType::BF16)?;
            let mut h2_c = Tensor::empty(dev, &[m_tot, k_dim as i64], DType::BF16)?;
            let mut out_c = Tensor::empty(dev, &[t as i64, k_dim as i64], DType::BF16)?;

            let iters = if t <= 8 { 20 } else if t <= 32 { 10 } else { 5 };

            let us_a = if t <= 32 {
                for _ in 0..2 {
                    for ti in 0..t {
                        ops::m5_mxfp4_dequant_topk_rows(&ctx, &bank_w1_u8, &bank_w1_s, &ids_dev, &mut deq_topk_w1, ti as i64, k_top as i64, h_loc as i64, k_dim as i64)?;
                        let xt = x_dev.slice_dim0(ti as i64, 1);
                        ops::matmul_nt(&mut ctx, &xt, &deq_topk_w1, &mut h1_a)?;
                        ops::m5_clamped_relu2_weighted(&ctx, &h1_a, &w_dev, &mut h1w_a, ti as i64, k_top as i64, h_loc as i64, clamp_scale)?;
                        ops::m5_mxfp4_dequant_topk_w2_concat(&ctx, &bank_w2_u8, &bank_w2_s, &ids_dev, &mut deq_topk_w2, ti as i64, k_top as i64, k_dim as i64, h_loc as i64)?;
                        let mut dt = out_a.slice_dim0(ti as i64, 1);
                        ops::matmul_nt(&mut ctx, &h1w_a, &deq_topk_w2, &mut dt)?;
                    }
                }
                ctx.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    for ti in 0..t {
                        ops::m5_mxfp4_dequant_topk_rows(&ctx, &bank_w1_u8, &bank_w1_s, &ids_dev, &mut deq_topk_w1, ti as i64, k_top as i64, h_loc as i64, k_dim as i64)?;
                        let xt = x_dev.slice_dim0(ti as i64, 1);
                        ops::matmul_nt(&mut ctx, &xt, &deq_topk_w1, &mut h1_a)?;
                        ops::m5_clamped_relu2_weighted(&ctx, &h1_a, &w_dev, &mut h1w_a, ti as i64, k_top as i64, h_loc as i64, clamp_scale)?;
                        ops::m5_mxfp4_dequant_topk_w2_concat(&ctx, &bank_w2_u8, &bank_w2_s, &ids_dev, &mut deq_topk_w2, ti as i64, k_top as i64, k_dim as i64, h_loc as i64)?;
                        let mut dt = out_a.slice_dim0(ti as i64, 1);
                        ops::matmul_nt(&mut ctx, &h1w_a, &deq_topk_w2, &mut dt)?;
                    }
                }
                ctx.sync()?;
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            } else { 0.0 };

            let us_b = if t <= 32 {
                for _ in 0..2 {
                    ops::m5_mxfp4_topk_w1_gemv(&ctx, &x_dev, &bank_w1_u8, &bank_w1_s, &ids_dev, &w_dev, &mut h1w_b, t as i64, k_top as i64, h_loc as i64, k_dim as i64, clamp_scale)?;
                    ops::m5_mxfp4_topk_w2_gemv(&ctx, &h1w_b, &bank_w2_u8, &bank_w2_s, &ids_dev, &mut out_b, t as i64, k_top as i64, k_dim as i64, h_loc as i64)?;
                }
                ctx.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    ops::m5_mxfp4_topk_w1_gemv(&ctx, &x_dev, &bank_w1_u8, &bank_w1_s, &ids_dev, &w_dev, &mut h1w_b, t as i64, k_top as i64, h_loc as i64, k_dim as i64, clamp_scale)?;
                    ops::m5_mxfp4_topk_w2_gemv(&ctx, &h1w_b, &bank_w2_u8, &bank_w2_s, &ids_dev, &mut out_b, t as i64, k_top as i64, k_dim as i64, h_loc as i64)?;
                }
                ctx.sync()?;
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            } else { 0.0 };

            for _ in 0..2 {
                let mut w1_v = gmm_w1_buf.slice_dim0(0, g_cnt as i64);
                let mut w2_v = gmm_w2_buf.slice_dim0(0, g_cnt as i64);
                ops::m5_gather_rows_bf16(&ctx, &x_dev, &gather_idx_dev, &mut x_gath, 0, m_tot, k_dim as i64)?;
                ops::m5_mxfp4_dequant_expert_list_bf16(&ctx, &bank_w1_u8, &bank_w1_s, &exp_ids_dev, &mut w1_v, g_cnt as i64, h_loc as i64, k_dim as i64)?;
                ops::grouped_matmul_v4_bf16_nt(&mut ctx, &x_gath, &w1_v, &gl_dev, 0, &mut h1_c)?;
                ops::m5_clamped_relu2(&ctx, &h1_c, &mut h1a_c, clamp_scale)?;
                ops::m5_mxfp4_dequant_expert_list_bf16(&ctx, &bank_w2_u8, &bank_w2_s, &exp_ids_dev, &mut w2_v, g_cnt as i64, k_dim as i64, h_loc as i64)?;
                ops::grouped_matmul_v4_bf16_nt(&mut ctx, &h1a_c, &w2_v, &gl_dev, 0, &mut h2_c)?;
                ops::m5_reduce_topk_outputs_bf16(&ctx, &h2_c, &slots_dev, &w_dev, &mut out_c, t as i64, k_top as i64, k_dim as i64)?;
            }
            ctx.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut w1_v = gmm_w1_buf.slice_dim0(0, g_cnt as i64);
                let mut w2_v = gmm_w2_buf.slice_dim0(0, g_cnt as i64);
                ops::m5_gather_rows_bf16(&ctx, &x_dev, &gather_idx_dev, &mut x_gath, 0, m_tot, k_dim as i64)?;
                ops::m5_mxfp4_dequant_expert_list_bf16(&ctx, &bank_w1_u8, &bank_w1_s, &exp_ids_dev, &mut w1_v, g_cnt as i64, h_loc as i64, k_dim as i64)?;
                ops::grouped_matmul_v4_bf16_nt(&mut ctx, &x_gath, &w1_v, &gl_dev, 0, &mut h1_c)?;
                ops::m5_clamped_relu2(&ctx, &h1_c, &mut h1a_c, clamp_scale)?;
                ops::m5_mxfp4_dequant_expert_list_bf16(&ctx, &bank_w2_u8, &bank_w2_s, &exp_ids_dev, &mut w2_v, g_cnt as i64, k_dim as i64, h_loc as i64)?;
                ops::grouped_matmul_v4_bf16_nt(&mut ctx, &h1a_c, &w2_v, &gl_dev, 0, &mut h2_c)?;
                ops::m5_reduce_topk_outputs_bf16(&ctx, &h2_c, &slots_dev, &w_dev, &mut out_c, t as i64, k_top as i64, k_dim as i64)?;
            }
            ctx.sync()?;
            let us_c = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut hb = vec![0u16; t * k_dim];
            let mut hc = vec![0u16; t * k_dim];
            out_c.buf.copy_to_host_async(&mut hc, ctx.stream)?;
            if t <= 32 {
                let mut ha = vec![0u16; t * k_dim];
                out_a.buf.copy_to_host_async(&mut ha, ctx.stream)?;
                out_b.buf.copy_to_host_async(&mut hb, ctx.stream)?;
                ctx.sync()?;
                let diff_ab = ha.iter().zip(&hb).map(|(&x, &y)| (half::bf16::from_bits(x).to_f32() - half::bf16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                let diff_ac = ha.iter().zip(&hc).map(|(&x, &y)| (half::bf16::from_bits(x).to_f32() - half::bf16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("  T={t:3} (G={g_cnt:3}) | Old={us_a:7.1} us | FusedGEMV={us_b:7.1} us ({:4.2}x) | GMMv4={us_c:7.1} us ({:4.2}x) | max_diff(A,B)={diff_ab:.5} max_diff(A,C)={diff_ac:.5}",
                    us_a / us_b, us_a / us_c);
                anyhow::ensure!(diff_ab < 0.5 && diff_ac < 0.5, "MoE Shootout parity mismatch at T={t}: ab={diff_ab} ac={diff_ac}");
            } else {
                ctx.sync()?;
                println!("  T={t:3} (G={g_cnt:3}) | GMMv4={us_c:7.1} us/layer ({:.2} ms for 36L -> {:.0} tok/s MoE ceiling!)",
                    us_c * 36.0 / 1000.0, t as f64 / (us_c * 36.0 / 1e6));
            }
        }
    }

    // Include the actual asynchronous copy and host merge in both timings.
    // Use strict '>' on the original local logits to check first-winner ties.
    ctx.init_arena(4 * 1024 * 1024)?;
    for (rows, cols) in [(1usize, 32768usize), (4, 32768), (16, 32768), (128, 32768),
                         (1, 262144), (4, 131072), (3, 65536)] {
        let mut host = lcg(rows * cols, 187 + rows as u64, 12.);
        host[4095] = 31.;
        host[cols-1] = 31.;
        if rows > 1 {
            host[cols] = f32::NAN;
            host[cols + 3] = 42.;
            host[2*cols - 4] = 42.;
        }
        let start = 3 * 32768;
        let logits = Tensor::from_slice(0, &[rows as i64, cols as i64], DType::F32, &host)?;
        let read_host = |ctx: &DeviceCtx| -> Result<Vec<(f32, i32)>> {
            let mut cpu = vec![0f32; rows * cols];
            logits.buf.copy_to_host_async(&mut cpu, ctx.stream)?;
            ctx.sync()?;
            let mut out = Vec::with_capacity(rows);
            for row in cpu.chunks_exact(cols) {
                let mut best = (f32::NEG_INFINITY, start as i32);
                for (i, &val) in row.iter().enumerate() {
                    if val > best.0 { best = (val, (start + i) as i32); }
                }
                out.push(best);
            }
            Ok(out)
        };
        let expected = read_host(&ctx)?;
        let mut us = [Vec::new(), Vec::new()];
        for iter in 0..23 {
            for side in [iter % 2, (iter + 1) % 2] {
                let t0 = Instant::now();
                let got = if side == 0 { read_host(&ctx)? } else {
                    ops::m5_greedy_top1(&mut ctx, &logits, start)?
                };
                let elapsed = t0.elapsed().as_secs_f64() * 1e6;
                anyhow::ensure!(got == expected, "greedy top-1 mismatch for {rows}x{cols}");
                if iter >= 2 { us[side].push(elapsed); }
            }
        }
        for times in &mut us { times.sort_unstable_by(f64::total_cmp); }
        println!("M5_TOP1,{rows},{cols},0,21,{:.3},{:.3},{:.3}", us[0][10], us[1][10], us[0][10]/us[1][10]);
    }

    println!("=== ALL 11 MISTRAL 5 ASCEND 910B KERNEL SUITES PASSED 100%! ===");
    Ok(())
}
