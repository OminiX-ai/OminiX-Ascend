use anyhow::Result;
use deepseek_v41_ascend::cann::{ops, AclGraph, AclRuntime, DType, DeviceCtx, Tensor};
use half::bf16;
use std::time::Instant;

fn cosine_sim(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 };
    (cos, max_abs)
}

fn bench_graph(ctx: &mut DeviceCtx, g: &AclGraph, iters: usize) -> Result<f64> {
    for _ in 0..5 {
        g.replay(ctx)?;
    }
    ctx.sync()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        g.replay(ctx)?;
    }
    ctx.sync()?;
    Ok(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64))
}

fn main() -> Result<()> {
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 128 * 1024 * 1024)?;
    ctx.init_arena(256 * 1024 * 1024)?;
    ctx.init_graph_arena(128 * 1024 * 1024)?;

    // =========================================================================
    // [1] Vectorized ReduceMax FusedRouter (E=384,K=6 & E=128,K=3)
    // =========================================================================
    for &(t, e, k) in &[(16i64, 384i64, 6i64), (48, 384, 6), (48, 128, 3)] {
        let scale = 1.5f32;
        let logits_h: Vec<bf16> = (0..(t * e) as usize)
            .map(|i| bf16::from_f32((((i * 7919 + 17) % 1000) as f32 - 500.0) * 0.01))
            .collect();
        let bias_h: Vec<f32> = (0..e as usize)
            .map(|i| (((i * 3571 + 13) % 200) as f32 - 100.0) * 0.002)
            .collect();
        let logits = Tensor::from_slice(0, &[t, e], DType::BF16, &logits_h)?;
        let bias = Tensor::from_slice(0, &[e], DType::F32, &bias_h)?;
        let mut ref_ids = Tensor::empty(0, &[t, k], DType::I32)?;
        let mut ref_w = Tensor::empty(0, &[t, k], DType::F32)?;
        let mut fus_ids = Tensor::empty(0, &[t, k], DType::I32)?;
        let mut fus_w = Tensor::empty(0, &[t, k], DType::F32)?;

        let run_ref = |c: &mut DeviceCtx, ids_o: &mut Tensor, w_o: &mut Tensor| -> Result<()> {
            c.arena_reset_to(0);
            let mut lf = c.arena_alloc(&[t, e], DType::F32)?;
            let mut sp = c.arena_alloc(&[t, e], DType::F32)?;
            let mut sc = c.arena_alloc(&[t, e], DType::F32)?;
            let mut ch = c.arena_alloc(&[t, e], DType::F32)?;
            ops::cast(c, &logits, &mut lf)?;
            ops::softplus(c, &lf, &mut sp)?;
            ops::sqrt(c, &sp, &mut sc)?;
            ops::add(c, &sc, &bias, 1.0, &mut ch)?;
            let mut dv = c.arena_alloc(&[t, k], DType::F32)?;
            let mut ids64 = c.arena_alloc(&[t, k], DType::I64)?;
            ops::topk(c, &ch, k, -1, true, true, &mut dv, &mut ids64)?;
            let mut rw = c.arena_alloc(&[t, k], DType::F32)?;
            let mut sw = c.arena_alloc(&[t, 1], DType::F32)?;
            ops::gather(c, &sc, -1, &ids64, &mut rw)?;
            ops::reduce_sum(c, &rw, &[-1], true, &mut sw)?;
            ops::div(c, &rw, &sw, w_o)?;
            ops::inplace_muls(c, w_o, scale)?;
            ops::cast(c, &ids64, ids_o)
        };
        run_ref(&mut ctx, &mut ref_ids, &mut ref_w)?;
        ops::dsv41_fused_router(&ctx, &logits, &bias, &mut fus_ids, &mut fus_w, scale)?;
        ctx.sync()?;

        let mut ri = vec![0i32; (t * k) as usize];
        let mut rw = vec![0.0f32; (t * k) as usize];
        let mut fi = vec![0i32; (t * k) as usize];
        let mut fw = vec![0.0f32; (t * k) as usize];
        ref_ids.buf.copy_to_host(&mut ri)?;
        ref_w.buf.copy_to_host(&mut rw)?;
        fus_ids.buf.copy_to_host(&mut fi)?;
        fus_w.buf.copy_to_host(&mut fw)?;
        let id_mis = ri.iter().zip(fi.iter()).filter(|(a, b)| a != b).count();
        let (cos_w, max_w) = cosine_sim(&rw, &fw);

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 { run_ref(c, &mut ref_ids, &mut ref_w)?; }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 { ops::dsv41_fused_router(c, &logits, &bias, &mut fus_ids, &mut fus_w, scale)?; }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let ref_ms = bench_graph(&mut ctx, &g_ref, 50)?;
        let fus_ms = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[1] VecReduceMax FusedRouter (T={t:2},E={e:3},K={k}): id_mis={id_mis} cos_w={cos_w:.7} max_w={max_w:.2e} | 40L {ref_ms:.3}ms -> {fus_ms:.3}ms ({:.2}x)",
            ref_ms / fus_ms
        );
    }

    // =========================================================================
    // [2] Fused Router+Pack + Unpack+Mask I8 (21 ops -> 2 custom AIV launches!)
    // =========================================================================
    {
        let t_local = 48i64;
        let t_ep = t_local * 8;
        let h = 5120i64;
        let e = 384i64;
        let k = 6i64;
        let scale = 1.5f32;
        let logits_h: Vec<bf16> = (0..(t_local * e) as usize)
            .map(|i| bf16::from_f32((((i * 7919 + 17) % 1000) as f32 - 500.0) * 0.01))
            .collect();
        let bias_h: Vec<f32> = (0..e as usize)
            .map(|i| (((i * 3571 + 13) % 200) as f32 - 100.0) * 0.002)
            .collect();
        let x_h: Vec<i8> = (0..(t_local * h) as usize).map(|i| ((i * 37) % 251) as i8).collect();
        let sc_h: Vec<f32> = (0..t_local as usize).map(|i| 0.01 + (i as f32) * 0.001).collect();

        let logits = Tensor::from_slice(0, &[t_local, e], DType::BF16, &logits_h)?;
        let bias = Tensor::from_slice(0, &[e], DType::F32, &bias_h)?;
        let x_in = Tensor::from_slice(0, &[t_local, h], DType::I8, &x_h)?;
        let sc_in = Tensor::from_slice(0, &[t_local], DType::F32, &sc_h)?;
        let mut pack_sp = Tensor::empty(0, &[t_local, 5184], DType::I8)?;
        let mut x_ep = Tensor::empty(0, &[t_local, h], DType::I8)?;
        let mut sc_ep = Tensor::empty(0, &[t_local], DType::F32)?;
        let mut ids_ep = Tensor::empty(0, &[t_local, k], DType::I32)?;
        let mut mw_ep = Tensor::empty(0, &[t_local, k], DType::BF16)?;

        ops::dsv41_fused_router_pack_ep8_i8(&ctx, &logits, &bias, &x_in, &sc_in, &mut pack_sp, scale)?;
        ops::dsv41_fused_unpack_mask_i8(&ctx, &pack_sp, &mut x_ep, &mut sc_ep, &mut ids_ep, &mut mw_ep, 48, 96)?;
        let mut ref_ids = Tensor::empty(0, &[t_local, k], DType::I32)?;
        let mut ref_w = Tensor::empty(0, &[t_local, k], DType::F32)?;
        ops::dsv41_fused_router(&ctx, &logits, &bias, &mut ref_ids, &mut ref_w, scale)?;
        ctx.sync()?;

        let mut xo = vec![0i8; (t_local * h) as usize];
        let mut sco = vec![0.0f32; t_local as usize];
        let mut idso = vec![0i32; (t_local * k) as usize];
        let mut mwo = vec![bf16::ZERO; (t_local * k) as usize];
        let mut rids = vec![0i32; (t_local * k) as usize];
        let mut rw = vec![0.0f32; (t_local * k) as usize];
        x_ep.buf.copy_to_host(&mut xo)?;
        sc_ep.buf.copy_to_host(&mut sco)?;
        ids_ep.buf.copy_to_host(&mut idso)?;
        mw_ep.buf.copy_to_host(&mut mwo)?;
        ref_ids.buf.copy_to_host(&mut rids)?;
        ref_w.buf.copy_to_host(&mut rw)?;
        let exp_mw: Vec<bf16> = rids.iter().zip(rw.iter()).map(|(&id, &w)| if (48..96).contains(&id) { bf16::from_f32(w) } else { bf16::ZERO }).collect();
        println!(
            "[2] FusedRouterPack+UnpackMask I8: exact=(x:{},sc:{},ids:{},mw:{})",
            xo == x_h, sco == sc_h, idso == rids, mwo == exp_mw
        );

        // Benchmark 40L at full T_ep=384
        let pack_full = Tensor::zeros(&ctx, &[t_ep, 5184], DType::I8)?;
        let mut x_ep_f = Tensor::empty(0, &[t_ep, h], DType::I8)?;
        let mut sc_ep_f = Tensor::empty(0, &[t_ep], DType::F32)?;
        let mut ids_ep_f = Tensor::empty(0, &[t_ep, k], DType::I32)?;
        let mut mw_ep_f = Tensor::empty(0, &[t_ep, k], DType::BF16)?;
        ctx.set_use_graph_arena(true);
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::dsv41_fused_router_pack_ep8_i8(c, &logits, &bias, &x_in, &sc_in, &mut pack_sp, scale)?;
                ops::dsv41_fused_unpack_mask_i8(c, &pack_full, &mut x_ep_f, &mut sc_ep_f, &mut ids_ep_f, &mut mw_ep_f, 48, 96)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let fus_ms = bench_graph(&mut ctx, &g_fus, 50)?;
        println!("    40L FusedRouterPack(48)+UnpackMask(384) = {fus_ms:.3}ms (replaces 21 ops/layer = 840 ops!)");
    }

    // =========================================================================
    // [3] DSpark Fused Router+Pack+Unpack+Mask BF16 (E=128, K=3)
    // =========================================================================
    {
        let t = 48i64;
        let h = 5120i64;
        let e = 128i64;
        let k = 3i64;
        let scale = 1.5f32;
        let logits_h: Vec<bf16> = (0..(t * e) as usize).map(|i| bf16::from_f32((((i * 53 + 7) % 1000) as f32 - 500.0) * 0.01)).collect();
        let bias_h: Vec<f32> = (0..e as usize).map(|i| (((i * 29) % 200) as f32 - 100.0) * 0.002).collect();
        let x_h: Vec<bf16> = (0..(t * h) as usize).map(|i| bf16::from_f32((((i * 19) % 200) as f32 - 100.0) * 0.02)).collect();
        let logits = Tensor::from_slice(0, &[t, e], DType::BF16, &logits_h)?;
        let bias = Tensor::from_slice(0, &[e], DType::F32, &bias_h)?;
        let x_in = Tensor::from_slice(0, &[t, h], DType::BF16, &x_h)?;
        let mut pack = Tensor::empty(0, &[t, 5136], DType::BF16)?;
        let mut x_o = Tensor::empty(0, &[t, h], DType::BF16)?;
        let mut ids_o = Tensor::empty(0, &[t, k], DType::I32)?;
        let mut mw_o = Tensor::empty(0, &[t, k], DType::BF16)?;
        let mut r_ids = Tensor::empty(0, &[t, k], DType::I32)?;
        let mut r_w = Tensor::empty(0, &[t, k], DType::F32)?;

        ops::dsv41_fused_router_pack_ep8_bf16(&ctx, &logits, &bias, &x_in, &mut pack, scale)?;
        ops::dsv41_fused_unpack_mask_bf16(&ctx, &pack, &mut x_o, &mut ids_o, &mut mw_o, 16, 32)?;
        ops::dsv41_fused_router(&ctx, &logits, &bias, &mut r_ids, &mut r_w, scale)?;
        ctx.sync()?;

        let mut xo = vec![bf16::ZERO; (t * h) as usize];
        let mut idso = vec![0i32; (t * k) as usize];
        let mut mwo = vec![bf16::ZERO; (t * k) as usize];
        let mut rids = vec![0i32; (t * k) as usize];
        let mut rw = vec![0.0f32; (t * k) as usize];
        x_o.buf.copy_to_host(&mut xo)?;
        ids_o.buf.copy_to_host(&mut idso)?;
        mw_o.buf.copy_to_host(&mut mwo)?;
        r_ids.buf.copy_to_host(&mut rids)?;
        r_w.buf.copy_to_host(&mut rw)?;
        let exp_mw: Vec<bf16> = rids.iter().zip(rw.iter()).map(|(&id, &w)| if (16..32).contains(&id) { bf16::from_f32(w) } else { bf16::ZERO }).collect();
        println!("[3] DSpark FusedRouterPack+UnpackMask BF16: exact=(x:{},ids:{},mw:{})", xo == x_h, idso == rids, mwo == exp_mw);
    }

    // =========================================================================
    // [4] Fused RMSNorm + DynamicQuant (single UB pass: y_bf16 + y_i8 + y_sc)
    // =========================================================================
    {
        let t = 48i64;
        let d = 5120i64;
        let eps = 1e-6f32;
        let x_h: Vec<bf16> = (0..(t * d) as usize).map(|i| bf16::from_f32((((i * 43 + 11) % 400) as f32 - 200.0) * 0.015)).collect();
        let g_h: Vec<bf16> = (0..d as usize).map(|i| bf16::from_f32(0.8 + ((i % 50) as f32) * 0.01)).collect();
        let x_in = Tensor::from_slice(0, &[t, d], DType::BF16, &x_h)?;
        let gamma = Tensor::from_slice(0, &[d], DType::BF16, &g_h)?;

        let mut ref_bf = Tensor::empty(0, &[t, d], DType::BF16)?;
        let mut ref_rstd = Tensor::empty(0, &[t, 1], DType::F32)?;
        let mut ref_i8 = Tensor::empty(0, &[t, d], DType::I8)?;
        let mut ref_sc = Tensor::empty(0, &[t], DType::F32)?;

        let mut fus_bf = Tensor::empty(0, &[t, d], DType::BF16)?;
        let mut fus_i8 = Tensor::empty(0, &[t, d], DType::I8)?;
        let mut fus_sc = Tensor::empty(0, &[t], DType::F32)?;

        ops::rms_norm(&mut ctx, &x_in, &gamma, eps as f64, &mut ref_bf, &mut ref_rstd)?;
        ops::dynamic_quant(&mut ctx, &ref_bf, &mut ref_i8, &mut ref_sc)?;
        ops::dsv41_fused_rms_norm_bf16_i8(&ctx, &x_in, &gamma, &mut fus_bf, &mut fus_i8, &mut fus_sc, eps)?;
        ctx.sync()?;

        let mut rbf = vec![bf16::ZERO; (t * d) as usize];
        let mut fbf = vec![bf16::ZERO; (t * d) as usize];
        let mut ri8 = vec![0i8; (t * d) as usize];
        let mut fi8 = vec![0i8; (t * d) as usize];
        let mut rsc = vec![0.0f32; t as usize];
        let mut fsc = vec![0.0f32; t as usize];
        ref_bf.buf.copy_to_host(&mut rbf)?;
        fus_bf.buf.copy_to_host(&mut fbf)?;
        ref_i8.buf.copy_to_host(&mut ri8)?;
        fus_i8.buf.copy_to_host(&mut fi8)?;
        ref_sc.buf.copy_to_host(&mut rsc)?;
        fus_sc.buf.copy_to_host(&mut fsc)?;

        let rbf_f: Vec<f32> = rbf.iter().map(|v| v.to_f32()).collect();
        let fbf_f: Vec<f32> = fbf.iter().map(|v| v.to_f32()).collect();
        let (cos_bf, max_bf) = cosine_sim(&rbf_f, &fbf_f);
        let mut rdq = Vec::with_capacity((t * d) as usize);
        let mut fdq = Vec::with_capacity((t * d) as usize);
        for r in 0..t as usize {
            for c in 0..d as usize {
                rdq.push((ri8[r * d as usize + c] as f32) * rsc[r]);
                fdq.push((fi8[r * d as usize + c] as f32) * fsc[r]);
            }
        }
        let (cos_dq, max_dq) = cosine_sim(&rdq, &fdq);

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::rms_norm(c, &x_in, &gamma, eps as f64, &mut ref_bf, &mut ref_rstd)?;
                ops::dynamic_quant(c, &ref_bf, &mut ref_i8, &mut ref_sc)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::dsv41_fused_rms_norm_bf16_i8(c, &x_in, &gamma, &mut fus_bf, &mut fus_i8, &mut fus_sc, eps)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let ref_ms = bench_graph(&mut ctx, &g_ref, 50)?;
        let fus_ms = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[4] FusedRmsNormBf16+I8 (T={t}): cos_bf={cos_bf:.7}(max={max_bf:.2e}) cos_dq={cos_dq:.7}(max={max_dq:.2e}) | 40L {ref_ms:.3}ms -> {fus_ms:.3}ms ({:.2}x)",
            ref_ms / fus_ms
        );
    }

    // =========================================================================
    // [5] Fused Final Delayed mHC Collapse (4 ops -> 1 AIV launch)
    // =========================================================================
    {
        let t = 48i64;
        let hc = 4i64;
        let d = 5120i64;
        let hid_h: Vec<bf16> = (0..(t * hc * d) as usize).map(|i| bf16::from_f32((((i * 29) % 200) as f32 - 100.0) * 0.02)).collect();
        let pm_h: Vec<f32> = (0..(t * hc) as usize).map(|i| 0.1 + ((i % 7) as f32) * 0.15).collect();
        let hid = Tensor::from_slice(0, &[t, hc, d], DType::BF16, &hid_h)?;
        let pm = Tensor::from_slice(0, &[t, hc], DType::F32, &pm_h)?;
        let mut ref_y = Tensor::empty(0, &[t, d], DType::BF16)?;
        let mut fus_y = Tensor::empty(0, &[t, d], DType::BF16)?;

        let run_ref = |c: &mut DeviceCtx, y_o: &mut Tensor| -> Result<()> {
            c.arena_reset_to(0);
            let mut hf = c.arena_alloc(&[t, hc, d], DType::F32)?;
            ops::cast(c, &hid, &mut hf)?;
            let pm3 = pm.borrowed_view(&[t, hc, 1]);
            let mut hw = c.arena_alloc(&[t, hc, d], DType::F32)?;
            ops::mul(c, &hf, &pm3, &mut hw)?;
            let mut yf = c.arena_alloc(&[t, d], DType::F32)?;
            ops::reduce_sum(c, &hw, &[1], false, &mut yf)?;
            ops::cast(c, &yf, y_o)
        };
        run_ref(&mut ctx, &mut ref_y)?;
        ops::dsv41_fused_mhc_collapse(&ctx, &hid, &pm, &mut fus_y)?;
        ctx.sync()?;

        let mut ry = vec![bf16::ZERO; (t * d) as usize];
        let mut fy = vec![bf16::ZERO; (t * d) as usize];
        ref_y.buf.copy_to_host(&mut ry)?;
        fus_y.buf.copy_to_host(&mut fy)?;
        let rf: Vec<f32> = ry.iter().map(|v| v.to_f32()).collect();
        let ff: Vec<f32> = fy.iter().map(|v| v.to_f32()).collect();
        let (cos, max_e) = cosine_sim(&rf, &ff);

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| run_ref(c, &mut ref_y))?;
        let g_fus = AclGraph::capture(&mut ctx, |c| ops::dsv41_fused_mhc_collapse(c, &hid, &pm, &mut fus_y))?;
        ctx.set_use_graph_arena(false);
        let ref_ms = bench_graph(&mut ctx, &g_ref, 50)?;
        let fus_ms = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[5] FusedMhcCollapse (T={t}): cos={cos:.7} max_abs={max_e:.2e} | 1L {ref_ms:.3}ms -> {fus_ms:.3}ms ({:.2}x)",
            ref_ms / fus_ms
        );
    }

    // =========================================================================
    // [6] Shared Expert DequantSwigluQuant BF16 40L latency comparison
    // =========================================================================
    {
        let t = 48i64;
        let sh_h: Vec<bf16> = (0..(t * 4608) as usize).map(|i| bf16::from_f32((((i * 41) % 200) as f32 - 100.0) * 0.03)).collect();
        let sh_gu = Tensor::from_slice(0, &[t, 4608], DType::BF16, &sh_h)?;
        let mut ref_act = Tensor::empty(0, &[t, 2304], DType::BF16)?;
        let mut ref_i8 = Tensor::empty(0, &[t, 2304], DType::I8)?;
        let mut ref_sc = Tensor::empty(0, &[t], DType::F32)?;
        let mut fus_i8 = Tensor::empty(0, &[t, 2304], DType::I8)?;
        let mut fus_sc = Tensor::empty(0, &[t], DType::F32)?;

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::clipped_swiglu(c, &sh_gu, 10.0, &mut ref_act)?;
                ops::dynamic_quant(c, &ref_act, &mut ref_i8, &mut ref_sc)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::dequant_swiglu_quant_bf16(c, &sh_gu, &mut fus_i8, &mut fus_sc)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let ref_ms = bench_graph(&mut ctx, &g_ref, 50)?;
        let fus_ms = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[6] SharedExpert DequantSwigluQuant (T={t}): 40L {ref_ms:.3}ms -> {fus_ms:.3}ms ({:.2}x)",
            ref_ms / fus_ms
        );
    }

    Ok(())
}
