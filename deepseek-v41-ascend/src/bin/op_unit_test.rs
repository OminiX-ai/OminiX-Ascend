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

    // =========================================================================
    // [7] Dirty-buffer 50-repeat determinism stress test (detects DataCopyPad races!)
    // =========================================================================
    {
        for &t in &[6i64, 48i64] {
            let d = 5120i64;
            let eps = 1e-20f32;
            let x_h: Vec<bf16> = (0..(t * d) as usize).map(|i| bf16::from_f32((((i * 37 + 13) % 200) as f32 - 100.0) * 0.05)).collect();
            let g_h: Vec<bf16> = (0..d as usize).map(|i| bf16::from_f32(0.5 + ((i % 19) as f32) * 0.05)).collect();
            let x_in = Tensor::from_slice(0, &[t, d], DType::BF16, &x_h)?;
            let gamma = Tensor::from_slice(0, &[d], DType::BF16, &g_h)?;
            let mut ref_bf = Tensor::empty(0, &[t, d], DType::BF16)?;
            let mut ref_rstd = Tensor::empty(0, &[t, 1], DType::F32)?;
            let mut ref_i8 = Tensor::empty(0, &[t, d], DType::I8)?;
            let mut ref_sc = Tensor::empty(0, &[t], DType::F32)?;
            ops::rms_norm(&mut ctx, &x_in, &gamma, eps as f64, &mut ref_bf, &mut ref_rstd)?;
            ops::dynamic_quant(&mut ctx, &ref_bf, &mut ref_i8, &mut ref_sc)?;
            ctx.sync()?;
            let mut rsc = vec![0.0f32; t as usize];
            ref_sc.buf.copy_to_host(&mut rsc)?;

            let mut fus_bf = Tensor::empty(0, &[t, d], DType::BF16)?;
            let mut fus_i8 = Tensor::empty(0, &[t, d], DType::I8)?;
            let mut fus_sc = Tensor::empty(0, &[t], DType::F32)?;
            let poison = vec![f32::from_bits(0x7fc0_1234); t as usize]; // NaN poison!
            let mut sc_corrupt = 0usize;
            let mut sc_nondet = 0usize;
            let mut first_sc: Option<Vec<u32>> = None;
            for _ in 0..50 {
                fus_sc.buf.copy_from_host(&poison)?;
                ops::dsv41_fused_rms_norm_bf16_i8(&ctx, &x_in, &gamma, &mut fus_bf, &mut fus_i8, &mut fus_sc, eps)?;
                ctx.sync()?;
                let mut got = vec![0.0f32; t as usize];
                fus_sc.buf.copy_to_host(&mut got)?;
                let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                if got.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                    sc_corrupt += 1;
                }
                if let Some(ref f0) = first_sc {
                    if *f0 != bits {
                        sc_nondet += 1;
                    }
                } else {
                    first_sc = Some(bits);
                }
            }
            let max_sc_diff = first_sc.as_ref().unwrap().iter().zip(rsc.iter()).map(|(&b, &r)| (f32::from_bits(b) - r).abs()).fold(0.0f32, f32::max);
            println!(
                "[7a] Stress FusedRmsNormBf16+I8 (T={t}, 50x NaN-poisoned): corrupt={sc_corrupt}/50 nondet={sc_nondet}/50 max_sc_diff={max_sc_diff:.2e}"
            );

            // Also stress unpack_mask_i8 (T_ep = t*8) on NaN-poisoned sc, ids, mw!
            let t_ep = t * 8;
            let logits_h: Vec<bf16> = (0..(t_ep * 384) as usize).map(|i| bf16::from_f32((((i * 23 + 7) % 100) as f32 - 50.0) * 0.1)).collect();
            let bias_h: Vec<f32> = (0..384).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let xi8_h: Vec<i8> = (0..(t_ep * d) as usize).map(|i| ((i % 200) as i32 - 100) as i8).collect();
            let xsc_h: Vec<f32> = (0..t_ep as usize).map(|i| 0.01 * (1 + (i % 17)) as f32).collect();
            let logits_t = Tensor::from_slice(0, &[t_ep, 384], DType::BF16, &logits_h)?;
            let bias_t = Tensor::from_slice(0, &[384], DType::F32, &bias_h)?;
            let xi8_t = Tensor::from_slice(0, &[t_ep, d], DType::I8, &xi8_h)?;
            let xsc_t = Tensor::from_slice(0, &[t_ep], DType::F32, &xsc_h)?;
            let mut pack = Tensor::empty(0, &[t_ep, 5184], DType::I8)?;
            ops::dsv41_fused_router_pack_ep8_i8(&ctx, &logits_t, &bias_t, &xi8_t, &xsc_t, &mut pack, 1.5)?;
            ctx.sync()?;

            let mut out_x = Tensor::empty(0, &[t_ep, d], DType::I8)?;
            let mut out_sc = Tensor::empty(0, &[t_ep], DType::F32)?;
            let mut out_ids = Tensor::empty(0, &[t_ep, 6], DType::I32)?;
            let mut out_mw = Tensor::empty(0, &[t_ep, 6], DType::BF16)?;
            let p_sc = vec![f32::from_bits(0x7fc0_5555); t_ep as usize];
            let p_ids = vec![-99999i32; (t_ep * 6) as usize];
            let p_mw = vec![bf16::from_bits(0x7fc1); (t_ep * 6) as usize];
            let mut u_corrupt = 0usize;
            let mut u_nondet = 0usize;
            let mut first_u: Option<(Vec<u32>, Vec<i32>, Vec<u16>)> = None;
            for _ in 0..50 {
                out_sc.buf.copy_from_host(&p_sc)?;
                out_ids.buf.copy_from_host(&p_ids)?;
                out_mw.buf.copy_from_host(&p_mw)?;
                ops::dsv41_fused_unpack_mask_i8(&ctx, &pack, &mut out_x, &mut out_sc, &mut out_ids, &mut out_mw, 0, 48)?;
                ctx.sync()?;
                let mut gsc = vec![0.0f32; t_ep as usize];
                let mut gids = vec![0i32; (t_ep * 6) as usize];
                let mut gmw = vec![bf16::ZERO; (t_ep * 6) as usize];
                out_sc.buf.copy_to_host(&mut gsc)?;
                out_ids.buf.copy_to_host(&mut gids)?;
                out_mw.buf.copy_to_host(&mut gmw)?;
                let sc_b: Vec<u32> = gsc.iter().map(|v| v.to_bits()).collect();
                let mw_b: Vec<u16> = gmw.iter().map(|v| v.to_bits()).collect();
                if gsc.iter().any(|v| !v.is_finite()) || gids.iter().any(|&v| v < 0 || v >= 384) || gmw.iter().any(|v| v.is_nan()) {
                    u_corrupt += 1;
                }
                let snap = (sc_b, gids, mw_b);
                if let Some(ref f0) = first_u {
                    if *f0 != snap {
                        u_nondet += 1;
                    }
                } else {
                    first_u = Some(snap);
                }
            }
            println!(
                "[7b] Stress FusedUnpackMaskI8 (T_ep={t_ep}, 50x NaN-poisoned): corrupt={u_corrupt}/50 nondet={u_nondet}/50"
            );
        }
    }

    // =========================================================================
    // [8] Probe aclnnClippedSwiglu(10.0) exact clamp formula & wo_a TP4 NZ vs TBMM
    // =========================================================================
    {
        let vals: [f32; 8] = [-15.0, -10.0, -2.0, 0.0, 2.0, 10.0, 15.0, 20.0];
        let mut x_h = vec![bf16::ZERO; 16];
        for i in 0..8 {
            x_h[i] = bf16::from_f32(vals[i]); // gate
            x_h[8 + i] = bf16::from_f32(if i % 2 == 0 { 15.0 } else { -15.0 }); // up
        }
        let x_t = Tensor::from_slice(0, &[1, 16], DType::BF16, &x_h)?;
        let mut y_t = Tensor::empty(0, &[1, 8], DType::BF16)?;
        ops::clipped_swiglu(&mut ctx, &x_t, 10.0, &mut y_t)?;
        ctx.sync()?;
        let mut y_h = vec![bf16::ZERO; 8];
        y_t.buf.copy_to_host(&mut y_h)?;
        print!("[8a] ClippedSwiglu(10.0) probe: ");
        for i in 0..8 {
            let g = vals[i];
            let u = if i % 2 == 0 { 15.0 } else { -15.0 };
            print!("(g={g},u={u}->got={:.4}) ", y_h[i].to_f32());
        }
        println!();

        // Benchmark wo_a TP4: transpose_batch_matmul([bc, 2, 4096], [2, 4096, 1024]) vs 2x NZ matmul!
        let w_nd_h: Vec<bf16> = (0..(2 * 4096 * 1024)).map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.01)).collect();
        let w_tbmm = Tensor::from_slice(0, &[2, 4096, 1024], DType::BF16, &w_nd_h)?;
        let w0_nd = Tensor::from_slice(0, &[4096, 1024], DType::BF16, &w_nd_h[..4096 * 1024])?;
        let w1_nd = Tensor::from_slice(0, &[4096, 1024], DType::BF16, &w_nd_h[4096 * 1024..])?;
        let w0_nz = w0_nd.to_fractal_nz(&mut ctx, DType::BF16)?;
        let w1_nz = w1_nd.to_fractal_nz(&mut ctx, DType::BF16)?;
        ctx.sync()?;
        for &bc in &[6i64, 12i64, 24i64, 48i64, 192i64] {
            let a_h: Vec<bf16> = (0..(bc * 2 * 4096) as usize).map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.02)).collect();
            let a_t = Tensor::from_slice(0, &[bc, 2, 4096], DType::BF16, &a_h)?;
            let mut o_tbmm = Tensor::empty(0, &[bc, 2, 1024], DType::BF16)?;
            let a0 = Tensor::empty(0, &[bc, 4096], DType::BF16)?;
            let a1 = Tensor::empty(0, &[bc, 4096], DType::BF16)?;
            let mut o0 = Tensor::empty(0, &[bc, 1024], DType::BF16)?;
            let mut o1 = Tensor::empty(0, &[bc, 1024], DType::BF16)?;
            let mut o_cat = Tensor::empty(0, &[bc, 2048], DType::BF16)?;

            ctx.set_use_graph_arena(true);
            let g_tbmm = AclGraph::capture(&mut ctx, |c| {
                for _ in 0..40 {
                    ops::transpose_batch_matmul(c, &a_t, &w_tbmm, &[1, 0, 2], &[0, 1, 2], &[1, 0, 2], &mut o_tbmm)?;
                }
                Ok(())
            })?;
            let g_nz = AclGraph::capture(&mut ctx, |c| {
                for _ in 0..40 {
                    let a_2d = a_t.borrowed_view(&[bc, 8192]);
                    ops::inplace_copy_acl(c, &a0.to_acl()?, &a_2d.slice_last_dim_acl(0, 4096)?)?;
                    ops::inplace_copy_acl(c, &a1.to_acl()?, &a_2d.slice_last_dim_acl(4096, 4096)?)?;
                    ops::matmul(c, &a0, &w0_nz, &mut o0)?;
                    ops::matmul(c, &a1, &w1_nz, &mut o1)?;
                    ops::cat(c, vec![o0.to_acl()?, o1.to_acl()?], 1, &mut o_cat)?;
                }
                Ok(())
            })?;
            ctx.set_use_graph_arena(false);
            let t_tbmm = bench_graph(&mut ctx, &g_tbmm, 40)?;
            let t_nz = bench_graph(&mut ctx, &g_nz, 40)?;
            println!("[8b] wo_a TP4 (bc={bc:3}): 40L TBMM={t_tbmm:.3}ms vs 2xNZ+slice/cat={t_nz:.3}ms ({:.2}x)", t_tbmm / t_nz);
        }
    }

    // =========================================================================
    // [9] ADR-0002 Bit-Exact Ascend C Kernels (Kernels 9, 10, 11, 12, 13!)
    // =========================================================================
    {
        // [9a] Kernel 9: dsv41_fused_clipped_swiglu_quant_i8 (T=48, 40L)
        let t = 48i64;
        let sh_h: Vec<bf16> = (0..(t * 4608) as usize)
            .map(|i| bf16::from_f32((((i * 41) % 300) as f32 - 150.0) * 0.12)) // hits [-18, +18] to test clipping at 10.0!
            .collect();
        let sh_gu = Tensor::from_slice(0, &[t, 4608], DType::BF16, &sh_h)?;
        let mut ref_act = Tensor::empty(0, &[t, 2304], DType::BF16)?;
        let mut ref_i8 = Tensor::empty(0, &[t, 2304], DType::I8)?;
        let mut ref_sc = Tensor::empty(0, &[t], DType::F32)?;
        let mut fus_i8 = Tensor::empty(0, &[t, 2304], DType::I8)?;
        let mut fus_sc = Tensor::empty(0, &[t], DType::F32)?;

        ops::clipped_swiglu(&mut ctx, &sh_gu, 10.0, &mut ref_act)?;
        ops::dynamic_quant(&mut ctx, &ref_act, &mut ref_i8, &mut ref_sc)?;
        ops::dsv41_fused_clipped_swiglu_quant_i8(&ctx, &sh_gu, &mut fus_i8, &mut fus_sc, 10.0)?;
        ctx.sync()?;

        let mut ri8 = vec![0i8; (t * 2304) as usize];
        let mut fi8 = vec![0i8; (t * 2304) as usize];
        let mut rsc = vec![0.0f32; t as usize];
        let mut fsc = vec![0.0f32; t as usize];
        ref_i8.buf.copy_to_host(&mut ri8)?;
        fus_i8.buf.copy_to_host(&mut fi8)?;
        ref_sc.buf.copy_to_host(&mut rsc)?;
        fus_sc.buf.copy_to_host(&mut fsc)?;
        let i8_diff = ri8.iter().zip(fi8.iter()).filter(|(a, b)| a != b).count();
        let max_i8_d = ri8.iter().zip(fi8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        let max_sc_d = rsc.iter().zip(fsc.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);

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
                ops::dsv41_fused_clipped_swiglu_quant_i8(c, &sh_gu, &mut fus_i8, &mut fus_sc, 10.0)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let t_ref = bench_graph(&mut ctx, &g_ref, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[9a] FusedClippedSwigluQuant(10.0) (T={t}): i8_diff={i8_diff}/{} (max_d={max_i8_d}) max_sc_d={max_sc_d:.2e} | 40L {t_ref:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            ri8.len(),
            t_ref / t_fus
        );

        // [9b] Kernel 10: dsv41_fused_qli_prep (T=48, pad64=true, 8L)
        let iq_h: Vec<bf16> = (0..(t * 32 * 128) as usize).map(|i| bf16::from_f32((((i * 29) % 200) as f32 - 100.0) * 0.04)).collect();
        let cos_h: Vec<f32> = (0..(t * 64) as usize).map(|i| (((i / 2) as f32) * 0.03).cos()).collect();
        let sin_h: Vec<f32> = (0..(t * 64) as usize).map(|i| (((i / 2) as f32) * 0.03).sin()).collect();
        let iw_h: Vec<bf16> = (0..(t * 32) as usize).map(|i| bf16::from_f32((((i * 17) % 100) as f32 - 50.0) * 0.05)).collect();
        let iq_src = Tensor::from_slice(0, &[t, 32, 128], DType::BF16, &iq_h)?;
        let iq_ref_in = Tensor::from_slice(0, &[t, 32, 128], DType::BF16, &iq_h)?;
        let cos_t = Tensor::from_slice(0, &[t, 1, 1, 64], DType::F32, &cos_h)?;
        let sin_t = Tensor::from_slice(0, &[t, 1, 1, 64], DType::F32, &sin_h)?;
        let iw_src = Tensor::from_slice(0, &[t, 32], DType::BF16, &iw_h)?;
        let iw_scale = 0.08838835f32;

        // Reference QLI prep (pad_to_64 = true)
        let iq_r_copy = iq_ref_in.borrowed_view(&[t, 32, 128]);
        ops::inplace_partial_rotary_mul(
            &mut ctx,
            &iq_r_copy.reshape_acl(&[t, 1, 32, 128])?,
            &cos_t.to_acl()?,
            &sin_t.to_acl()?,
            64,
            128,
        )?;
        let mut r_iqi8_32 = Tensor::empty(0, &[t * 32, 128], DType::I8)?;
        let mut r_sc_f32 = Tensor::empty(0, &[t * 32], DType::F32)?;
        ops::dynamic_quant(&mut ctx, &iq_r_copy.borrowed_view(&[t * 32, 128]), &mut r_iqi8_32, &mut r_sc_f32)?;
        let mut r_sc16_32 = Tensor::empty(0, &[t, 32], DType::F16)?;
        ops::cast(&mut ctx, &r_sc_f32.borrowed_view(&[t, 32]), &mut r_sc16_32)?;
        let mut r_iw_f32 = Tensor::empty(0, &[t, 32], DType::F32)?;
        let mut r_iw16_32 = Tensor::empty(0, &[t, 32], DType::F16)?;
        ops::cast(&mut ctx, &iw_src, &mut r_iw_f32)?;
        ops::inplace_muls(&mut ctx, &mut r_iw_f32, iw_scale)?;
        ops::cast(&mut ctx, &r_iw_f32, &mut r_iw16_32)?;
        let mut z_iq = Tensor::empty(0, &[t, 32, 128], DType::I8)?;
        ops::zero_tensor(&mut ctx, &mut z_iq)?;
        let mut r_iq64 = Tensor::empty(0, &[t, 64, 128], DType::I8)?;
        ops::cat(&mut ctx, vec![r_iqi8_32.borrowed_view(&[t, 32, 128]).to_acl()?, z_iq.to_acl()?], 1, &mut r_iq64)?;
        let mut z_16 = Tensor::empty(0, &[t, 32], DType::F16)?;
        ops::zero_tensor(&mut ctx, &mut z_16)?;
        let mut r_sc64 = Tensor::empty(0, &[t, 64], DType::F16)?;
        ops::cat(&mut ctx, vec![r_sc16_32.to_acl()?, z_16.to_acl()?], 1, &mut r_sc64)?;
        let mut r_iw64 = Tensor::empty(0, &[t, 64], DType::F16)?;
        ops::cat(&mut ctx, vec![r_iw16_32.to_acl()?, z_16.to_acl()?], 1, &mut r_iw64)?;

        let mut f_iq64 = Tensor::empty(0, &[t, 64, 128], DType::I8)?;
        let mut f_sc64 = Tensor::empty(0, &[t, 64], DType::F16)?;
        let mut f_iw64 = Tensor::empty(0, &[t, 64], DType::F16)?;
        ops::dsv41_fused_qli_prep(&ctx, &iq_src, &cos_t, &sin_t, &iw_src, &mut f_iq64, &mut f_sc64, &mut f_iw64, true, iw_scale)?;
        ctx.sync()?;

        let mut riq = vec![0i8; (t * 64 * 128) as usize];
        let mut fiq = vec![0i8; (t * 64 * 128) as usize];
        let mut rsc64 = vec![0u16; (t * 64) as usize];
        let mut fsc64 = vec![0u16; (t * 64) as usize];
        let mut riw64 = vec![0u16; (t * 64) as usize];
        let mut fiw64 = vec![0u16; (t * 64) as usize];
        r_iq64.buf.copy_to_host(&mut riq)?;
        f_iq64.buf.copy_to_host(&mut fiq)?;
        r_sc64.buf.copy_to_host(&mut rsc64)?;
        f_sc64.buf.copy_to_host(&mut fsc64)?;
        r_iw64.buf.copy_to_host(&mut riw64)?;
        f_iw64.buf.copy_to_host(&mut fiw64)?;
        let mut iq_diff = 0usize;
        let mut iq_diff_lo = 0usize;
        let mut iq_diff_hi = 0usize;
        let mut max_iq_d = 0i32;
        for (idx, (&a, &b)) in riq.iter().zip(fiq.iter()).enumerate() {
            if a != b {
                iq_diff += 1;
                if (idx % 128) < 64 { iq_diff_lo += 1; } else { iq_diff_hi += 1; }
                let d = (a as i32 - b as i32).abs();
                if d > max_iq_d { max_iq_d = d; }
            }
        }
        let sc_diff = rsc64.iter().zip(fsc64.iter()).filter(|(a, b)| a != b).count();
        let iw_diff = riw64.iter().zip(fiw64.iter()).filter(|(a, b)| a != b).count();

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..8 {
                let iq_c = iq_ref_in.borrowed_view(&[t, 32, 128]);
                ops::inplace_partial_rotary_mul(
                    c,
                    &iq_c.reshape_acl(&[t, 1, 32, 128])?,
                    &cos_t.to_acl()?,
                    &sin_t.to_acl()?,
                    64,
                    128,
                )?;
                ops::dynamic_quant(c, &iq_c.borrowed_view(&[t * 32, 128]), &mut r_iqi8_32, &mut r_sc_f32)?;
                ops::cast(c, &r_sc_f32.borrowed_view(&[t, 32]), &mut r_sc16_32)?;
                ops::cast(c, &iw_src, &mut r_iw_f32)?;
                ops::inplace_muls(c, &mut r_iw_f32, iw_scale)?;
                ops::cast(c, &r_iw_f32, &mut r_iw16_32)?;
                ops::zero_tensor(c, &mut z_iq)?;
                ops::cat(c, vec![r_iqi8_32.borrowed_view(&[t, 32, 128]).to_acl()?, z_iq.to_acl()?], 1, &mut r_iq64)?;
                ops::zero_tensor(c, &mut z_16)?;
                ops::cat(c, vec![r_sc16_32.to_acl()?, z_16.to_acl()?], 1, &mut r_sc64)?;
                ops::cat(c, vec![r_iw16_32.to_acl()?, z_16.to_acl()?], 1, &mut r_iw64)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..8 {
                ops::dsv41_fused_qli_prep(c, &iq_src, &cos_t, &sin_t, &iw_src, &mut f_iq64, &mut f_sc64, &mut f_iw64, true, iw_scale)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let t_ref = bench_graph(&mut ctx, &g_ref, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[9b] FusedQliPrep(pad64, T={t}): iq_diff={iq_diff} (lo={iq_diff_lo},hi={iq_diff_hi},max={max_iq_d}) sc_diff={sc_diff} iw_diff={iw_diff} | 8L {t_ref:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            t_ref / t_fus
        );

        // [9c] Kernel 11: dsv41_fused_c2_pool_norm (T=48, 3L)
        let c_rows = 33i64;
        let hd = 512i64;
        let kvg_h: Vec<f32> = (0..(t * 1024) as usize).map(|i| (((i * 31) % 200) as f32 - 100.0) * 0.03).collect();
        let ckv_h: Vec<f32> = (0..(c_rows * hd) as usize).map(|i| (((i * 19) % 200) as f32 - 100.0) * 0.03).collect();
        let cg_h: Vec<f32> = (0..(c_rows * hd) as usize).map(|i| (((i * 23) % 200) as f32 - 100.0) * 0.03).collect();
        let ridx_h: Vec<i32> = (0..t as i32).map(|r| if r % 2 == 0 { (t as i32) + (r % 16) } else { r - 1 }).collect();
        let nw_h: Vec<bf16> = (0..hd as usize).map(|i| bf16::from_f32(0.7 + ((i % 13) as f32) * 0.04)).collect();
        let kvg_t = Tensor::from_slice(0, &[t, 1024], DType::F32, &kvg_h)?;
        let carry_kv = Tensor::from_slice(0, &[c_rows, hd], DType::F32, &ckv_h)?;
        let carry_g = Tensor::from_slice(0, &[c_rows, hd], DType::F32, &cg_h)?;
        let ridx_t = Tensor::from_slice(0, &[t], DType::I32, &ridx_h)?;
        let nw_t = Tensor::from_slice(0, &[hd], DType::BF16, &nw_h)?;

        // Split kvg for ref
        let c_kv_ref = Tensor::empty(0, &[t, hd], DType::F32)?;
        let c_g_ref = Tensor::empty(0, &[t, hd], DType::F32)?;
        ops::inplace_copy_acl(&mut ctx, &c_kv_ref.to_acl()?, &kvg_t.slice_last_dim_acl(0, hd)?)?;
        ops::inplace_copy_acl(&mut ctx, &c_g_ref.to_acl()?, &kvg_t.slice_last_dim_acl(hd, hd)?)?;
        let mut all_kv = Tensor::empty(0, &[t + c_rows, hd], DType::F32)?;
        let mut all_g = Tensor::empty(0, &[t + c_rows, hd], DType::F32)?;
        ops::cat(&mut ctx, vec![c_kv_ref.to_acl()?, carry_kv.to_acl()?], 0, &mut all_kv)?;
        ops::cat(&mut ctx, vec![c_g_ref.to_acl()?, carry_g.to_acl()?], 0, &mut all_g)?;
        let mut kv0 = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut g0 = Tensor::empty(0, &[t, hd], DType::F32)?;
        ops::index_select(&mut ctx, &all_kv, 0, &ridx_t, &mut kv0)?;
        ops::index_select(&mut ctx, &all_g, 0, &ridx_t, &mut g0)?;
        let mut dg = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut w0 = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut dkv = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut sc = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut pf = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut pb = Tensor::empty(0, &[t, hd], DType::BF16)?;
        let mut r_lat = Tensor::empty(0, &[t, hd], DType::BF16)?;
        let mut rstd = Tensor::empty(0, &[t, 1], DType::F32)?;
        ops::sub(&mut ctx, &g0, &c_g_ref, &mut dg)?;
        ops::sigmoid(&mut ctx, &dg, &mut w0)?;
        ops::sub(&mut ctx, &kv0, &c_kv_ref, &mut dkv)?;
        ops::mul(&mut ctx, &w0, &dkv, &mut sc)?;
        ops::add(&mut ctx, &c_kv_ref, &sc, 1.0, &mut pf)?;
        ops::cast(&mut ctx, &pf, &mut pb)?;
        ops::rms_norm(&mut ctx, &pb, &nw_t, 1e-20, &mut r_lat, &mut rstd)?;

        let mut f_step_kv = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut f_step_g = Tensor::empty(0, &[t, hd], DType::F32)?;
        let mut f_lat = Tensor::empty(0, &[t, hd], DType::BF16)?;
        ops::dsv41_fused_c2_pool_norm(&ctx, &kvg_t, &carry_kv, &carry_g, &ridx_t, &nw_t, Some(&mut f_step_kv), Some(&mut f_step_g), &mut f_lat, true, 1e-20)?;
        ctx.sync()?;

        let mut rl = vec![bf16::ZERO; (t * hd) as usize];
        let mut fl = vec![bf16::ZERO; (t * hd) as usize];
        r_lat.buf.copy_to_host(&mut rl)?;
        f_lat.buf.copy_to_host(&mut fl)?;
        let rlf: Vec<f32> = rl.iter().map(|v| v.to_f32()).collect();
        let flf: Vec<f32> = fl.iter().map(|v| v.to_f32()).collect();
        let (cos_c2, max_c2) = cosine_sim(&rlf, &flf);
        let lat_diff = rl.iter().zip(fl.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..3 {
                ops::cat(c, vec![c_kv_ref.to_acl()?, carry_kv.to_acl()?], 0, &mut all_kv)?;
                ops::cat(c, vec![c_g_ref.to_acl()?, carry_g.to_acl()?], 0, &mut all_g)?;
                ops::index_select(c, &all_kv, 0, &ridx_t, &mut kv0)?;
                ops::index_select(c, &all_g, 0, &ridx_t, &mut g0)?;
                ops::sub(c, &g0, &c_g_ref, &mut dg)?;
                ops::sigmoid(c, &dg, &mut w0)?;
                ops::sub(c, &kv0, &c_kv_ref, &mut dkv)?;
                ops::mul(c, &w0, &dkv, &mut sc)?;
                ops::add(c, &c_kv_ref, &sc, 1.0, &mut pf)?;
                ops::cast(c, &pf, &mut pb)?;
                ops::rms_norm(c, &pb, &nw_t, 1e-20, &mut r_lat, &mut rstd)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..3 {
                ops::dsv41_fused_c2_pool_norm(c, &kvg_t, &carry_kv, &carry_g, &ridx_t, &nw_t, Some(&mut f_step_kv), Some(&mut f_step_g), &mut f_lat, true, 1e-20)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let t_ref = bench_graph(&mut ctx, &g_ref, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[9c] FusedC2PoolNorm (T={t}): cos={cos_c2:.7} max={max_c2:.2e} bit_diff={lat_diff}/{} | 3L {t_ref:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            rl.len(),
            t_ref / t_fus
        );

        // [9d] Kernel 12: dsv41_fused_cast_f32_argmax (T=192, V=32320)
        let bc_lm = 192i64;
        let v_len = 32320i64;
        let lm_h: Vec<bf16> = (0..(bc_lm * v_len) as usize)
            .map(|i| {
                let r = i / (v_len as usize);
                let c = i % (v_len as usize);
                if c == (r * 137 + 42) % (v_len as usize) {
                    bf16::from_f32(24.5)
                } else {
                    bf16::from_f32((((i * 13) % 200) as f32 - 100.0) * 0.1)
                }
            })
            .collect();
        let lm_bf = Tensor::from_slice(0, &[bc_lm, v_len], DType::BF16, &lm_h)?;
        let mut r_f32 = Tensor::empty(0, &[bc_lm, v_len], DType::F32)?;
        let mut r_val = Tensor::empty(0, &[bc_lm, 1], DType::F32)?;
        let mut r_idx = Tensor::empty(0, &[bc_lm, 1], DType::I64)?;
        let mut f_f32 = Tensor::empty(0, &[bc_lm, v_len], DType::F32)?;
        let mut f_val = Tensor::empty(0, &[bc_lm, 1], DType::F32)?;
        let mut f_idx = Tensor::empty(0, &[bc_lm, 1], DType::I64)?;
        ops::cast(&mut ctx, &lm_bf, &mut r_f32)?;
        ops::topk(&mut ctx, &r_f32, 1, -1, true, true, &mut r_val, &mut r_idx)?;
        ops::dsv41_fused_cast_f32_argmax(&ctx, &lm_bf, &mut f_f32, &mut f_val, &mut f_idx)?;
        ctx.sync()?;

        let mut rv = vec![0.0f32; bc_lm as usize];
        let mut fv = vec![0.0f32; bc_lm as usize];
        let mut ri = vec![0i64; bc_lm as usize];
        let mut fi = vec![0i64; bc_lm as usize];
        r_val.buf.copy_to_host(&mut rv)?;
        f_val.buf.copy_to_host(&mut fv)?;
        r_idx.buf.copy_to_host(&mut ri)?;
        f_idx.buf.copy_to_host(&mut fi)?;
        let exact_lm = rv == fv && ri == fi;

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            ops::cast(c, &lm_bf, &mut r_f32)?;
            ops::topk(c, &r_f32, 1, -1, true, true, &mut r_val, &mut r_idx)
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            ops::dsv41_fused_cast_f32_argmax(c, &lm_bf, &mut f_f32, &mut f_val, &mut f_idx)
        })?;
        ctx.set_use_graph_arena(false);
        let t_ref = bench_graph(&mut ctx, &g_ref, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[9d] FusedCastF32Argmax (T={bc_lm}, V={v_len}): exact={exact_lm} | {t_ref:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            t_ref / t_fus
        );

        // [9e] Kernel 13: dsv41_fused_markov_local_argmax (B=32, K=5, V=32320)
        let b_mk = 32i64;
        let k_mk = 5i64;
        let base_h: Vec<bf16> = (0..(b_mk * k_mk * v_len) as usize)
            .map(|i| bf16::from_f32((((i * 19) % 200) as f32 - 100.0) * 0.1))
            .collect();
        let bias_h: Vec<bf16> = (0..(b_mk * v_len) as usize)
            .map(|i| bf16::from_f32((((i * 29) % 200) as f32 - 100.0) * 0.05))
            .collect();
        let base_t = Tensor::from_slice(0, &[b_mk * k_mk, v_len], DType::BF16, &base_h)?;
        let bias_t = Tensor::from_slice(0, &[b_mk, v_len], DType::BF16, &bias_h)?;
        let row_j_h: Vec<i32> = (0..b_mk as i32).map(|r| r * (k_mk as i32) + 2).collect();
        let row_j = Tensor::from_slice(0, &[b_mk], DType::I32, &row_j_h)?;
        let voff_h = vec![32320i32; b_mk as usize];
        let voff_t = Tensor::from_slice(0, &[b_mk], DType::I32, &voff_h)?;

        let mut step_bf = Tensor::empty(0, &[b_mk, v_len], DType::BF16)?;
        let mut step_f32 = Tensor::empty(0, &[b_mk, v_len], DType::F32)?;
        let mut r_mv = Tensor::empty(0, &[b_mk, 1], DType::F32)?;
        let mut r_mi64 = Tensor::empty(0, &[b_mk, 1], DType::I64)?;
        let mut r_mi32 = Tensor::empty(0, &[b_mk], DType::I32)?;
        let mut r_mg = Tensor::empty(0, &[b_mk], DType::I32)?;

        ops::index_select(&mut ctx, &base_t, 0, &row_j, &mut step_bf)?;
        ops::inplace_add(&mut ctx, &mut step_bf, &bias_t, 1.0)?;
        ops::cast(&mut ctx, &step_bf, &mut step_f32)?;
        ops::topk(&mut ctx, &step_f32, 1, -1, true, true, &mut r_mv, &mut r_mi64)?;
        ops::cast(&mut ctx, &r_mi64.borrowed_view(&[b_mk]), &mut r_mi32)?;
        ops::add_i32(&mut ctx, &r_mi32, &voff_t, &mut r_mg)?;

        let mut f_mv = Tensor::empty(0, &[b_mk], DType::F32)?;
        let mut f_mg = Tensor::empty(0, &[b_mk], DType::I32)?;
        ops::dsv41_fused_markov_local_argmax(&ctx, &base_t, &bias_t, &mut f_mv, &mut f_mg, 5, 2, 32320)?;
        ctx.sync()?;

        let mut rmv = vec![0.0f32; b_mk as usize];
        let mut fmv = vec![0.0f32; b_mk as usize];
        let mut rmg = vec![0i32; b_mk as usize];
        let mut fmg = vec![0i32; b_mk as usize];
        r_mv.buf.copy_to_host(&mut rmv)?;
        f_mv.buf.copy_to_host(&mut fmv)?;
        r_mg.buf.copy_to_host(&mut rmg)?;
        f_mg.buf.copy_to_host(&mut fmg)?;
        let exact_mk = rmv == fmv && rmg == fmg;

        ctx.set_use_graph_arena(true);
        let g_ref = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..5 {
                ops::index_select(c, &base_t, 0, &row_j, &mut step_bf)?;
                ops::inplace_add(c, &mut step_bf, &bias_t, 1.0)?;
                ops::cast(c, &step_bf, &mut step_f32)?;
                ops::topk(c, &step_f32, 1, -1, true, true, &mut r_mv, &mut r_mi64)?;
                ops::cast(c, &r_mi64.borrowed_view(&[b_mk]), &mut r_mi32)?;
                ops::add_i32(c, &r_mi32, &voff_t, &mut r_mg)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for j in 0..5 {
                ops::dsv41_fused_markov_local_argmax(c, &base_t, &bias_t, &mut f_mv, &mut f_mg, 5, j, 32320)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let t_ref = bench_graph(&mut ctx, &g_ref, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[9e] FusedMarkovLocalArgmax (B={b_mk}, 5x, V={v_len}): exact={exact_mk} | 5steps {t_ref:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            t_ref / t_fus
        );
    }

    // =========================================================================
    // [10] ADR-0003 Hardware Probes: Pinned vs Pageable H2D + Engram QuaRot baseline
    // =========================================================================
    {
        use deepseek_v41_ascend::cann::{DeviceBuf, PinnedBuf};
        let bytes = 48usize * 5120 * 2304; // 566.2 MB (1 layer of W4A8 w13)
        let dev_dst = DeviceBuf::alloc(0, bytes)?;
        let pageable = vec![1i8; bytes];
        let mut pinned = PinnedBuf::<i8>::alloc_uninit(bytes)?;
        pinned.as_mut_slice().fill(1i8);

        // Warmup
        dev_dst.copy_from_host(&pageable)?;
        dev_dst.copy_from_host_async(pinned.as_slice(), ctx.stream)?;
        ctx.sync()?;

        let t0 = Instant::now();
        for _ in 0..3 {
            dev_dst.copy_from_host(&pageable)?;
        }
        let dt_page_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;

        let t1 = Instant::now();
        for _ in 0..3 {
            dev_dst.copy_from_host_async(pinned.as_slice(), ctx.stream)?;
        }
        ctx.sync()?;
        let dt_pin_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[10a] H2D 566MB (1L W4A8 w13): pageable={dt_page_ms:.1}ms ({:.2} GB/s) vs pinned_async={dt_pin_ms:.1}ms ({:.2} GB/s, {:.2}x)",
            gb / (dt_page_ms / 1000.0),
            gb / (dt_pin_ms / 1000.0),
            dt_page_ms / dt_pin_ms
        );

        // 17 small graph-step H2D uploads (like DecodeGraphBufs::upload_step_inputs at b_cap=32, q_len=6, tl=48)
        let sizes = [
            48 * 4, 48 * 6144 * 2, 48 * 6144 * 2, 48 * 4,
            192 * 4, 32 * 4, 32 * 1024 * 4, 192 * 4,
            32 * 4, 32 * 4, 32 * 1024 * 4, 192 * 4,
            192 * 4, 192 * 4, 192 * 4, 192 * 512 * 4, 192 * 512 * 4,
        ];
        let devs: Vec<DeviceBuf> = sizes.iter().map(|&sz| DeviceBuf::alloc(0, sz)).collect::<Result<Vec<_>>>()?;
        let pages: Vec<Vec<u8>> = sizes.iter().map(|&sz| vec![0u8; sz]).collect();
        let pins: Vec<PinnedBuf<u8>> = sizes.iter().map(|&sz| PinnedBuf::alloc_zeroed(sz)).collect::<Result<Vec<_>>>()?;

        let t2 = Instant::now();
        for _ in 0..50 {
            for (d, p) in devs.iter().zip(pages.iter()) {
                d.copy_from_host(p)?;
            }
        }
        let step_page_us = t2.elapsed().as_micros() as f64 / 50.0;

        let t3 = Instant::now();
        for _ in 0..50 {
            for (d, p) in devs.iter().zip(pins.iter()) {
                d.copy_from_host_async(p.as_slice(), ctx.stream)?;
            }
            ctx.sync()?;
        }
        let step_pin_us = t3.elapsed().as_micros() as f64 / 50.0;
        println!(
            "[10b] Step 17x H2D (b_cap=32,q=6): pageable_sync={step_page_us:.1}us vs pinned_async={step_pin_us:.1}us ({:.2}x)",
            step_page_us / step_pin_us
        );

        // Engram QuaRot + Gate parity & benchmark (T=48, 2 layers)
        let t_e = 48i64;
        let hid_h: Vec<bf16> = (0..(t_e * 4 * 5120) as usize).map(|i| bf16::from_f32((((i * 37) % 200) as f32 - 100.0) * 0.02)).collect();
        let qt_h: Vec<f32> = (0..1024).map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.03).collect();
        let kv_h: Vec<bf16> = (0..(t_e * 5 * 5120) as usize).map(|i| bf16::from_f32((((i * 23) % 200) as f32 - 100.0) * 0.02)).collect();
        let qkw_h: Vec<f32> = (0..(4 * 5120)).map(|i| 0.5 + ((i % 19) as f32) * 0.05).collect();
        let mask_h = vec![1.0f32; t_e as usize];

        let mut hid_ref = Tensor::from_slice(0, &[t_e, 4, 5120], DType::BF16, &hid_h)?;
        let mut hid_fus = Tensor::from_slice(0, &[t_e, 4, 5120], DType::BF16, &hid_h)?;
        let mut hid_f32 = Tensor::empty(0, &[t_e, 4, 5120], DType::F32)?;
        let orig_f32 = Tensor::empty(0, &[t_e, 4, 5120], DType::F32)?;
        let qt = Tensor::from_slice(0, &[32, 32], DType::F32, &qt_h)?;
        let kv_all = Tensor::from_slice(0, &[t_e, 5 * 5120], DType::BF16, &kv_h)?;
        let qkw = Tensor::from_slice(0, &[4, 5120], DType::F32, &qkw_h)?;
        let mask = Tensor::from_slice(0, &[t_e, 1, 1], DType::F32, &mask_h)?;

        ops::cast(&mut ctx, &hid_ref, &mut hid_f32)?;
        let h_2d = hid_f32.borrowed_view(&[t_e * 4 * 160, 32]);
        let mut o_2d = orig_f32.borrowed_view(&[t_e * 4 * 160, 32]);
        ops::matmul(&mut ctx, &h_2d, &qt, &mut o_2d)?;
        ops::dsv41_fused_engram_gate(&ctx, &mut hid_ref, &orig_f32, &kv_all, &qkw, &mask, 1e-6)?;
        ops::dsv41_fused_engram_gate_quarot(&ctx, &mut hid_fus, &qt, &kv_all, &qkw, &mask, 1e-6)?;
        ctx.sync()?;

        let mut hr = vec![bf16::ZERO; (t_e * 4 * 5120) as usize];
        let mut hf = vec![bf16::ZERO; (t_e * 4 * 5120) as usize];
        hid_ref.buf.copy_to_host(&mut hr)?;
        hid_fus.buf.copy_to_host(&mut hf)?;
        let hrf: Vec<f32> = hr.iter().map(|v| v.to_f32()).collect();
        let hff: Vec<f32> = hf.iter().map(|v| v.to_f32()).collect();
        let (cos_eq, max_eq) = cosine_sim(&hrf, &hff);
        let bit_eq = hr.iter().zip(hf.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();

        ctx.set_use_graph_arena(true);
        let g_eng = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..2 {
                ops::cast(c, &hid_ref, &mut hid_f32)?;
                let h_2d = hid_f32.borrowed_view(&[t_e * 4 * 160, 32]);
                let mut o_2d = orig_f32.borrowed_view(&[t_e * 4 * 160, 32]);
                ops::matmul(c, &h_2d, &qt, &mut o_2d)?;
                ops::dsv41_fused_engram_gate(c, &mut hid_ref, &orig_f32, &kv_all, &qkw, &mask, 1e-6)?;
            }
            Ok(())
        })?;
        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..2 {
                ops::dsv41_fused_engram_gate_quarot(c, &mut hid_fus, &qt, &kv_all, &qkw, &mask, 1e-6)?;
            }
            Ok(())
        })?;
        ctx.set_use_graph_arena(false);
        let t_eng = bench_graph(&mut ctx, &g_eng, 50)?;
        let t_fus = bench_graph(&mut ctx, &g_fus, 50)?;
        println!(
            "[10c] FusedEngramGateQuaRot (2L, T={t_e}): cos={cos_eq:.7} max={max_eq:.2e} bit_diff={bit_eq}/{} | {t_eng:.3}ms -> {t_fus:.3}ms ({:.2}x)",
            hr.len(),
            t_eng / t_fus
        );
    }

    Ok(())
}
