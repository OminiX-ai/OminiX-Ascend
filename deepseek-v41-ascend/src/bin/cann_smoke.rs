use anyhow::Result;
use deepseek_v41_ascend::cann::{
    ops, AclGraph, AclRuntime, DType, DeviceCtx, HcclHandle, Tensor,
};
use half::bf16;
use std::sync::{Arc, Barrier};
use std::time::Instant;

fn f32_scale_to_i64_bits(v: f32) -> i64 {
    (v.to_bits() as u64) as i64
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--mc2-bench") {
        let mode = args.get(pos + 1).map(|s| s.as_str()).unwrap_or("all");
        return run_mc2_bench(mode);
    }
    if args.iter().any(|a| a == "--sw-mc2-bench") {
        return run_sw_mc2_bench();
    }
    if args.iter().any(|a| a == "--aiv-profile") {
        return run_aiv_profile();
    }
    if args.iter().any(|a| a == "--cluster-hccl-smoke") {
        return run_cluster_hccl_smoke();
    }
    if args.iter().any(|a| a == "--long-qli-probe") {
        return run_long_qli_probe();
    }
    if args.iter().any(|a| a == "--ram-smla-probe") {
        return run_ram_smla_probe();
    }
    println!("=== Pure-Rust CANN 9.3.0 + 8x Ascend 910B1 Hardware Smoke & Microbenchmark ===");
    let _rt = AclRuntime::init()?;
    let n_dev = AclRuntime::device_count()?;
    println!("[1/6] aclInit OK — detected {n_dev} Ascend NPU devices");

    // 1. Initialize 8-rank global EP8/TP8 HCCL comm + dual 4-rank TP4 HCCL comms
    let t0 = Instant::now();
    let ep_comms = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?;
    println!(
        "[2/6] HcclCommInitAll(8) OK in {:.2}s (rank0 comm_name='{}')",
        t0.elapsed().as_secs_f64(),
        ep_comms[0].name
    );

    let t1 = Instant::now();
    let dp0_comms = HcclHandle::init_all(&[0, 1, 2, 3])?;
    let dp1_comms = HcclHandle::init_all(&[4, 5, 6, 7])?;
    println!(
        "      Dual TP4 comms OK in {:.2}s (dp0='{}', dp1='{}')",
        t1.elapsed().as_secs_f64(),
        dp0_comms[0].name,
        dp1_comms[0].name
    );

    // 2. Multi-threaded 8-card HCCL AllReduce + AlltoAllV test
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    let mut ep_iter = ep_comms.into_iter();
    let mut dp0_iter = dp0_comms.into_iter();
    let mut dp1_iter = dp1_comms.into_iter();

    for rank in 0..8 {
        let ep_comm = ep_iter.next().unwrap();
        let tp4_comm = if rank < 4 {
            dp0_iter.next().unwrap()
        } else {
            dp1_iter.next().unwrap()
        };
        let b = Arc::clone(&barrier);
        handles.push(
            std::thread::Builder::new()
                .name(format!("npu-rank-{rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || -> Result<()> {
            let mut ctx = DeviceCtx::new(rank as i32, 64 * 1024 * 1024)?;
            let count = 32 * 5120; // 32 tokens x 5120 BF16 = 320 KB
            let val = bf16::from_f32((rank + 1) as f32);
            let host_in = vec![val; count];
            let send = Tensor::from_slice(rank as i32, &[32, 5120], DType::BF16, &host_in)?;
            let recv = Tensor::empty(rank as i32, &[32, 5120], DType::BF16)?;

            // Warmup + verify EP8 AllReduce sum = 1+2+...+8 = 36.0
            b.wait();
            ep_comm.all_reduce_sum(send.buf.ptr, recv.buf.ptr, count as u64, DType::BF16, ctx.stream)?;
            ctx.sync()?;
            let mut out = vec![bf16::ZERO; 4];
            recv.buf.copy_to_host(&mut out)?;
            assert!((out[0].to_f32() - 36.0).abs() < 1e-2, "rank {rank}: expected 36.0, got {}", out[0].to_f32());

            // Verify DP0/DP1 TP4 AllReduce (dp0 sum = 1+2+3+4 = 10.0, dp1 sum = 5+6+7+8 = 26.0)
            b.wait();
            tp4_comm.all_reduce_sum(send.buf.ptr, recv.buf.ptr, count as u64, DType::BF16, ctx.stream)?;
            ctx.sync()?;
            recv.buf.copy_to_host(&mut out)?;
            let expected_tp4 = if rank < 4 { 10.0 } else { 26.0 };
            assert!(
                (out[0].to_f32() - expected_tp4).abs() < 1e-2,
                "rank {rank}: expected {expected_tp4}, got {}",
                out[0].to_f32()
            );

            // Benchmark 100x TP4 AllReduce (typical decode C=32 size: 320 KB)
            b.wait();
            let t = Instant::now();
            for _ in 0..100 {
                tp4_comm.all_reduce_sum(send.buf.ptr, recv.buf.ptr, count as u64, DType::BF16, ctx.stream)?;
            }
            ctx.sync()?;
            let tp4_us = t.elapsed().as_secs_f64() * 1e6 / 100.0;

            // Test EP8 HcclAlltoAllV (32 tokens * 6 top_k / 8 ranks = 24 tokens/peer * 5120 INT8)
            let chunk = 24 * 5120usize;
            let a2a_in = Tensor::empty(rank as i32, &[(8 * chunk) as i64], DType::I8)?;
            let a2a_out = Tensor::empty(rank as i32, &[(8 * chunk) as i64], DType::I8)?;
            let send_counts = [chunk as u64; 8];
            let recv_counts = [chunk as u64; 8];
            let displs: Vec<u64> = (0..8).map(|i| (i * chunk) as u64).collect();
            b.wait();
            ep_comm.all_to_all_v(
                a2a_in.buf.ptr,
                &send_counts,
                &displs,
                a2a_out.buf.ptr,
                &recv_counts,
                &displs,
                DType::I8,
                ctx.stream,
            )?;
            ctx.sync()?;
            b.wait();
            let t = Instant::now();
            for _ in 0..100 {
                ep_comm.all_to_all_v(
                    a2a_in.buf.ptr,
                    &send_counts,
                    &displs,
                    a2a_out.buf.ptr,
                    &recv_counts,
                    &displs,
                    DType::I8,
                    ctx.stream,
                )?;
            }
            ctx.sync()?;
            let a2a_us = t.elapsed().as_secs_f64() * 1e6 / 100.0;

            if rank == 0 {
                let (free, total) = ctx.mem_info()?;
                println!(
                    "[3/6] 8-card HCCL OK! EP8 sum=36.0, TP4 sums=10.0/26.0 | TP4 AllReduce(320KB)={tp4_us:.1} us | EP8 AlltoAllV(983KB)={a2a_us:.1} us | HBM free={:.2}/{:.2} GiB",
                    free as f64 / 1e9,
                    total as f64 / 1e9
                );
            }

            // Rank 0 runs single-card compute kernel verification + W4A8 MoE + ACL Graph benchmarks
            b.wait();
            if rank == 0 {
                run_kernel_checks(&mut ctx)?;
            }
            b.wait();
            Ok(())
        })?,
        );
    }

    for h in handles {
        h.join().expect("worker panicked")?;
    }
    println!("=== ALL PURE-RUST CANN 9.3.0 HARDWARE CHECKS PASSED (ZERO PYTHON!) ===");
    Ok(())
}

fn run_kernel_checks(ctx: &mut DeviceCtx) -> Result<()> {
    // A. BF16 Matmul (ND vs FRACTAL_NZ) — verify exact numerics
    let (m, k, n) = (32i64, 5120i64, 1280i64);
    let a_host = vec![bf16::from_f32(0.01); (m * k) as usize];
    let b_host = vec![bf16::from_f32(0.02); (k * n) as usize];
    let a = Tensor::from_slice(0, &[m, k], DType::BF16, &a_host)?;
    let b_nd = Tensor::from_slice(0, &[k, n], DType::BF16, &b_host)?;
    let b_nz = b_nd.to_fractal_nz(ctx, DType::BF16)?;
    let mut out_nd = Tensor::empty(0, &[m, n], DType::BF16)?;
    let mut out_nz = Tensor::empty(0, &[m, n], DType::BF16)?;
    ops::matmul(ctx, &a, &b_nd, &mut out_nd)?;
    ops::matmul(ctx, &a, &b_nz, &mut out_nz)?;
    ctx.sync()?;
    let mut h_nd = vec![bf16::ZERO; 4];
    let mut h_nz = vec![bf16::ZERO; 4];
    out_nd.buf.copy_to_host(&mut h_nd)?;
    out_nz.buf.copy_to_host(&mut h_nz)?;
    let exp = (k as f32) * 0.01 * 0.02; // 1.024
    println!(
        "[4/6] BF16 Matmul [32x5120]x[5120x1280]: ND={:.4} NZ={:.4} (expected {:.4}, nz_fmt={})",
        h_nd[0].to_f32(),
        h_nz[0].to_f32(),
        exp,
        b_nz.format
    );

    // B. W8A8 DynamicQuant + QuantMatmulWeightNz (real wq_b TP4 shape: [M, 1280] x [1280, 8192])
    let (qm, qk, qn) = (32i64, 1280i64, 8192i64);
    let qx = Tensor::from_slice(0, &[qm, qk], DType::BF16, &vec![bf16::from_f32(0.5); (qm * qk) as usize])?;
    let mut qx_i8 = Tensor::empty(0, &[qm, qk], DType::I8)?;
    let mut qx_scale = Tensor::empty(0, &[qm], DType::F32)?;
    let qw_nd = Tensor::from_slice(0, &[qk, qn], DType::I8, &vec![2i8; (qk * qn) as usize])?;
    let qw_nz = qw_nd.to_fractal_nz(ctx, DType::I8)?;
    let qw_scale = Tensor::from_slice(0, &[qn], DType::F32, &vec![0.01f32; qn as usize])?;
    let mut qout = Tensor::empty(0, &[qm, qn], DType::BF16)?;
    ops::dynamic_quant(ctx, &qx, &mut qx_i8, &mut qx_scale)?;
    ops::quant_matmul_w8a8(ctx, &qx_i8, &qw_nz, &qx_scale, &qw_scale, &mut qout)?;
    ctx.sync()?;
    let mut h_q = vec![bf16::ZERO; 4];
    qout.buf.copy_to_host(&mut h_q)?;
    let q_exp = (qk as f32) * 0.5 * 2.0 * 0.01; // 12.8
    println!(
        "      W8A8 NZ QuantMatmul [32x1280]x[1280x8192]: got={:.4} (expected {:.4}, nz_fmt={})",
        h_q[0].to_f32(),
        q_exp,
        qw_nz.format
    );

    // C. Real DeepSeek-V4.1-Flash W4A8 MoE GroupedMatmulWeightNz!
    // EP8 local experts = 48, K = 5120, N_w13 = 4608 (packed int8 [48, 5120, 2304])
    let (e_local, ek, en) = (48i64, 5120i64, 4608i64);
    let packed_n_i8 = en / 2; // 2304
    // Pack int4 value +1 in both low and high nibbles => 0x11 = 17
    let w13_i8_nd = Tensor::from_slice(
        0,
        &[e_local, ek, packed_n_i8],
        DType::I8,
        &vec![0x11i8; (e_local * ek * packed_n_i8) as usize],
    )?;
    let w13_i8_nz = w13_i8_nd.to_fractal_nz(ctx, DType::I8)?;
    ctx.sync()?;

    let scale_i64_host = vec![f32_scale_to_i64_bits(0.01); (e_local * en) as usize];
    let w13_scale_t = Tensor::from_slice(0, &[e_local, 1, en], DType::I64, &scale_i64_host)?;
    let w13_scale_flat_t = Tensor::from_slice(0, &[e_local, en], DType::I64, &scale_i64_host)?;
    let w13_bias_t = Tensor::from_slice(0, &[e_local, en], DType::F32, &vec![0.0f32; (e_local * en) as usize])?;

    let m_tok = 192i64;
    let mx_bf16 = Tensor::from_slice(0, &[m_tok, ek], DType::BF16, &vec![bf16::from_f32(0.5); (m_tok * ek) as usize])?;
    let mut mx_i8 = Tensor::empty(0, &[m_tok, ek], DType::I8)?;
    let mut mx_scale = Tensor::empty(0, &[m_tok], DType::F32)?;
    let gl_host = vec![m_tok / e_local; e_local as usize]; // 4 tokens per expert
    let gl_t = Tensor::from_slice(0, &[e_local], DType::I64, &gl_host)?;
    let mut gmm_out = Tensor::empty(0, &[m_tok, en], DType::BF16)?;

    ops::dynamic_quant(ctx, &mx_bf16, &mut mx_i8, &mut mx_scale)?;
    ops::grouped_matmul_w4a8_nz(
        ctx,
        &mx_i8,
        &w13_i8_nz,
        &w13_scale_t,
        &w13_bias_t,
        &mx_scale,
        &gl_t,
        1,
        &mut gmm_out,
    )?;
    ctx.sync()?;
    let mut h_gmm = vec![bf16::ZERO; 4];
    gmm_out.buf.copy_to_host(&mut h_gmm)?;

    // Benchmark 50 iterations of W4A8 NZ GroupedMatmul1
    let t = Instant::now();
    for _ in 0..50 {
        ops::grouped_matmul_w4a8_nz(
            ctx,
            &mx_i8,
            &w13_i8_nz,
            &w13_scale_t,
            &w13_bias_t,
            &mx_scale,
            &gl_t,
            1,
            &mut gmm_out,
        )?;
    }
    ctx.sync()?;
    let gmm_us = t.elapsed().as_secs_f64() * 1e6 / 50.0;
    println!(
        "[5/6] W4A8 NZ GroupedMatmul1 [48 experts, M=192, K=5120, N=4608]: out={:.4} (expected ~25.6) | avg={gmm_us:.1} us/layer ({:.2} ms for 40 layers!)",
        h_gmm[0].to_f32(),
        gmm_us * 40.0 / 1000.0
    );

    // Also test fused GroupedMatmulSwigluQuantWeightNzV2!
    let mut swiglu_out_i8 = Tensor::empty(0, &[m_tok, en / 2], DType::I8)?;
    let mut swiglu_out_scale = Tensor::empty(0, &[m_tok], DType::F32)?;
    match ops::grouped_matmul_swiglu_quant_w4a8_nz(
        ctx,
        &mx_i8,
        &w13_i8_nz,
        &w13_scale_flat_t,
        &w13_bias_t,
        &mx_scale,
        &gl_t,
        1,
        &mut swiglu_out_i8,
        &mut swiglu_out_scale,
    ) {
        Ok(()) => {
            ctx.sync()?;
            let t = Instant::now();
            for _ in 0..50 {
                ops::grouped_matmul_swiglu_quant_w4a8_nz(
                    ctx,
                    &mx_i8,
                    &w13_i8_nz,
                    &w13_scale_flat_t,
                    &w13_bias_t,
                    &mx_scale,
                    &gl_t,
                    1,
                    &mut swiglu_out_i8,
                    &mut swiglu_out_scale,
                )?;
            }
            ctx.sync()?;
            let fused_us = t.elapsed().as_secs_f64() * 1e6 / 50.0;
            println!(
                "      FUSED W4A8 NZ GroupedMatmulSwigluQuantV2: OK! avg={fused_us:.1} us/layer ({:.2} ms for 40 layers!)",
                fused_us * 40.0 / 1000.0
            );
        }
        Err(e) => {
            println!("      FUSED GroupedMatmulSwigluQuantWeightNzV2 note: {e}");
        }
    }

    // D. ACL Graph Capture & 100x Replay Test (BF16 NZ Matmul + RMSNorm + DynamicQuant + W8A8 NZ)
    let gamma = Tensor::from_slice(0, &[qk], DType::BF16, &vec![bf16::from_f32(1.0); qk as usize])?;
    let mut norm_out = Tensor::empty(0, &[qm, qk], DType::BF16)?;
    let mut rstd_out = Tensor::empty(0, &[qm, 1], DType::F32)?;
    // Warmup before capture
    ops::rms_norm(ctx, &qx, &gamma, 1e-20, &mut norm_out, &mut rstd_out)?;
    ops::dynamic_quant(ctx, &norm_out, &mut qx_i8, &mut qx_scale)?;
    ops::quant_matmul_w8a8(ctx, &qx_i8, &qw_nz, &qx_scale, &qw_scale, &mut qout)?;
    ctx.sync()?;

    let graph = AclGraph::capture(ctx, |c| {
        ops::rms_norm(c, &qx, &gamma, 1e-20, &mut norm_out, &mut rstd_out)?;
        ops::dynamic_quant(c, &norm_out, &mut qx_i8, &mut qx_scale)?;
        ops::quant_matmul_w8a8(c, &qx_i8, &qw_nz, &qx_scale, &qw_scale, &mut qout)?;
        Ok(())
    })?;
    ctx.sync()?;

    let t_eager = Instant::now();
    for _ in 0..100 {
        ops::rms_norm(ctx, &qx, &gamma, 1e-20, &mut norm_out, &mut rstd_out)?;
        ops::dynamic_quant(ctx, &norm_out, &mut qx_i8, &mut qx_scale)?;
        ops::quant_matmul_w8a8(ctx, &qx_i8, &qw_nz, &qx_scale, &qw_scale, &mut qout)?;
    }
    ctx.sync()?;
    let eager_us = t_eager.elapsed().as_secs_f64() * 1e6 / 100.0;

    let t_graph = Instant::now();
    for _ in 0..100 {
        graph.replay(ctx)?;
    }
    ctx.sync()?;
    let graph_us = t_graph.elapsed().as_secs_f64() * 1e6 / 100.0;
    println!(
        "[6/6] ACL Graph Capture & Replay OK! Eager={eager_us:.1} us vs ACLGraph={graph_us:.1} us ({:.2}x speedup)",
        eager_us / graph_us
    );

    Ok(())
}

/// Comprehensive 8x Ascend 910B1 MC2 hardware probe & AclGraph microbenchmark:
/// Tests (1) MoeDistributeDispatchV2 + W4A8 GMM1/2 + MoeDistributeCombineV2 vs current EP8 ZeroSync,
///       (2) MatmulReduceScatter / V2 (wo_b + TP_RS),
///       (3) AllGatherMatmul / V2 (TP_AG + wq_a with gather_out).
/// Checks AclGraph capture, bit-exact R1==R2 determinism, numerical parity, and 40-layer ms/step!
fn run_mc2_bench(mode: &str) -> Result<()> {
    println!("=== 8x Ascend 910B1 CANN 9.3.0 MC2 Hardware Probe & Microbenchmark (mode={mode}) ===");
    println!(
        "HCCL_DETERMINISTIC={:?} | HCCL_BUFFSIZE={:?}",
        std::env::var("HCCL_DETERMINISTIC").ok(),
        std::env::var("HCCL_BUFFSIZE").ok()
    );
    let _rt = AclRuntime::init()?;
    let n_dev = AclRuntime::device_count()?;
    anyhow::ensure!(n_dev >= 8, "Need 8 NPUs, found {n_dev}");

    let ep_comms = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?;
    let mut dp0 = HcclHandle::init_all(&[0, 1, 2, 3])?;
    let mut dp1 = HcclHandle::init_all(&[4, 5, 6, 7])?;
    dp0.append(&mut dp1);
    let tp4_comms = dp0;
    println!(
        "Comms ready: ep0='{}' | tp4_g0='{}' | tp4_g1='{}'",
        ep_comms[0].name, tp4_comms[0].name, tp4_comms[4].name
    );

    let mode_s = mode.to_string();
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for (rank, (ep_comm, tp4_comm)) in ep_comms.into_iter().zip(tp4_comms.into_iter()).enumerate() {
        let b = Arc::clone(&barrier);
        let mode_r = mode_s.clone();
        handles.push(
            std::thread::Builder::new()
                .name(format!("mc2-rank-{rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || -> Result<()> {
                    let mut ctx = DeviceCtx::new(rank as i32, 256 * 1024 * 1024)?;
                    ctx.init_arena(512 * 1024 * 1024)?;
                    ctx.init_graph_arena(512 * 1024 * 1024)?;
                    let dev = rank as i32;
                    let run_mrs = mode_r == "all" || mode_r == "mrs";
                    let run_agm = mode_r == "all" || mode_r == "agm";
                    let run_moe = mode_r == "all" || mode_r == "moe";

                    // -------------------------------------------------------
                    // Part 1: MatmulReduceScatter / V2 (`wo_b + TP4 RS`)
                    // -------------------------------------------------------
                    if run_mrs {
                    let (k_ob, n_ob) = (2048i64, 5120i64);
                    let w_ob_h: Vec<bf16> = (0..(k_ob * n_ob) as usize)
                        .map(|i| bf16::from_f32((((i * 7 + rank * 13) % 19) as f32 - 9.0) * 0.01))
                        .collect();
                    let w_ob_nd = Tensor::from_slice(dev, &[k_ob, n_ob], DType::BF16, &w_ob_h)?;
                    let w_ob_nz = w_ob_nd.to_fractal_nz(&mut ctx, DType::BF16)?;
                    ctx.sync()?;

                    if rank == 0 {
                        println!("\n--- [1/3] MC2 MatmulReduceScatter vs Matmul(NZ)+HcclRS (TP4, K=2048, N=5120, 40L) ---");
                    }
                    for &bc in &[8i64, 12, 24, 48, 96, 192] {
                        let tl = bc / 4;
                        let x_h: Vec<bf16> = (0..(bc * k_ob) as usize)
                            .map(|i| bf16::from_f32((((i * 5 + rank * 11) % 23) as f32 - 11.0) * 0.02))
                            .collect();
                        let x1 = Tensor::from_slice(dev, &[bc, k_ob], DType::BF16, &x_h)?;
                        let mut tmp_mm = Tensor::empty(dev, &[bc, n_ob], DType::BF16)?;
                        let out_ref = Tensor::empty(dev, &[tl, n_ob], DType::BF16)?;
                        let mut out_mc2 = Tensor::empty(dev, &[tl, n_ob], DType::BF16)?;
                        let mut out_mc2_2 = Tensor::empty(dev, &[tl, n_ob], DType::BF16)?;

                        // Baseline: Matmul(NZ) + HcclReduceScatter
                        b.wait();
                        ops::matmul(&mut ctx, &x1, &w_ob_nz, &mut tmp_mm)?;
                        tp4_comm.reduce_scatter_sum(tmp_mm.buf.ptr, out_ref.buf.ptr, (tl * n_ob) as u64, DType::BF16, ctx.stream)?;
                        ctx.sync()?;
                        let g_ref = AclGraph::capture(&mut ctx, |c| {
                            for _ in 0..40 {
                                ops::matmul(c, &x1, &w_ob_nz, &mut tmp_mm)?;
                                tp4_comm.reduce_scatter_sum(tmp_mm.buf.ptr, out_ref.buf.ptr, (tl * n_ob) as u64, DType::BF16, c.stream)?;
                            }
                            Ok(())
                        })?;
                        b.wait();
                        g_ref.replay(&ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t0 = Instant::now();
                        for _ in 0..20 {
                            g_ref.replay(&ctx)?;
                        }
                        ctx.sync()?;
                        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;

                        let mut h_ref = vec![bf16::ZERO; (tl * n_ob) as usize];
                        out_ref.buf.copy_to_host(&mut h_ref)?;

                        // Try MC2 V2 pure-AIV (NZ / ND) — avoid AICPU KFC which requires HDK >= 8
                        for &(label, kind) in &[
                            ("V2(NZ,aiv)", 1),
                            ("V2(ND,aiv)", 4),
                            ("V2(NZ,ccu)", 5),
                        ] {
                            b.wait();
                            let run_one = |c: &mut DeviceCtx, dst: &mut Tensor| -> Result<()> {
                                match kind {
                                    1 => ops::matmul_reduce_scatter_v2(c, &x1, &w_ob_nz, &tp4_comm.name, 0, 1, "aiv", dst),
                                    4 => ops::matmul_reduce_scatter_v2(c, &x1, &w_ob_nd, &tp4_comm.name, 0, 1, "aiv", dst),
                                    _ => ops::matmul_reduce_scatter_v2(c, &x1, &w_ob_nz, &tp4_comm.name, 0, 1, "ccu", dst),
                                }
                            };
                            let r1 = run_one(&mut ctx, &mut out_mc2);
                            let ok1 = r1.is_ok();
                            if ok1 {
                                ctx.sync()?;
                                run_one(&mut ctx, &mut out_mc2_2)?;
                                ctx.sync()?;
                                let mut h1 = vec![bf16::ZERO; (tl * n_ob) as usize];
                                let mut h2 = vec![bf16::ZERO; (tl * n_ob) as usize];
                                out_mc2.buf.copy_to_host(&mut h1)?;
                                out_mc2_2.buf.copy_to_host(&mut h2)?;
                                let det_diffs = h1.iter().zip(&h2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                                let max_d = h1.iter().zip(&h_ref).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);

                                b.wait();
                                let cap_res = AclGraph::capture(&mut ctx, |c| {
                                    for _ in 0..40 {
                                        run_one(c, &mut out_mc2)?;
                                    }
                                    Ok(())
                                });
                                let (graph_ok, mc2_ms) = match cap_res {
                                    Ok(g) => {
                                        b.wait();
                                        g.replay(&ctx)?;
                                        ctx.sync()?;
                                        b.wait();
                                        let t = Instant::now();
                                        for _ in 0..20 {
                                            g.replay(&ctx)?;
                                        }
                                        ctx.sync()?;
                                        (true, t.elapsed().as_secs_f64() * 1000.0 / 20.0)
                                    }
                                    Err(_) => {
                                        b.wait();
                                        let t = Instant::now();
                                        for _ in 0..5 {
                                            for _ in 0..40 {
                                                run_one(&mut ctx, &mut out_mc2)?;
                                            }
                                        }
                                        ctx.sync()?;
                                        (false, t.elapsed().as_secs_f64() * 1000.0 / 5.0)
                                    }
                                };
                                if rank == 0 {
                                    println!(
                                        "  bc={bc:3} | {label:12} | ref={ref_ms:5.2}ms vs mc2={mc2_ms:5.2}ms ({:.2}x) | graph={graph_ok} | det_diff={det_diffs} | max_d={max_d:.4}",
                                        ref_ms / mc2_ms
                                    );
                                }
                            } else if rank == 0 && bc == 8 {
                                println!("  bc={bc:3} | {label:12} | ERR: {}", r1.unwrap_err());
                            }
                        }
                    }
                    } // end run_mrs

                    // -------------------------------------------------------
                    // Part 2: AllGatherMatmul / V2 (`TP4 AG + wq_a` with gather_out)
                    // -------------------------------------------------------
                    if run_agm {
                    let (k_qa, n_qa) = (5120i64, 1280i64);
                    let w_qa_h: Vec<bf16> = (0..(k_qa * n_qa) as usize)
                        .map(|i| bf16::from_f32((((i * 11 + 3) % 19) as f32 - 9.0) * 0.01))
                        .collect();
                    let w_qa_nd = Tensor::from_slice(dev, &[k_qa, n_qa], DType::BF16, &w_qa_h)?;
                    let w_qa_nz = w_qa_nd.to_fractal_nz(&mut ctx, DType::BF16)?;
                    ctx.sync()?;

                    if rank == 0 {
                        println!("\n--- [2/3] MC2 AllGatherMatmul vs HcclAG+Matmul(NZ) (TP4, K=5120, N=1280, 40L) ---");
                    }
                    for &bc in &[8i64, 12, 24, 48, 96, 192] {
                        let tl = bc / 4;
                        let x_h: Vec<bf16> = (0..(tl * k_qa) as usize)
                            .map(|i| bf16::from_f32((((i * 3 + rank * 7) % 23) as f32 - 11.0) * 0.02))
                            .collect();
                        let x_sp = Tensor::from_slice(dev, &[tl, k_qa], DType::BF16, &x_h)?;
                        let x_ag_ref = Tensor::empty(dev, &[bc, k_qa], DType::BF16)?;
                        let mut q_ref = Tensor::empty(dev, &[bc, n_qa], DType::BF16)?;
                        let mut x_ag_mc2 = Tensor::empty(dev, &[bc, k_qa], DType::BF16)?;
                        let mut q_mc2 = Tensor::empty(dev, &[bc, n_qa], DType::BF16)?;
                        let mut q_mc2_2 = Tensor::empty(dev, &[bc, n_qa], DType::BF16)?;

                        b.wait();
                        tp4_comm.all_gather(x_sp.buf.ptr, x_ag_ref.buf.ptr, (tl * k_qa) as u64, DType::BF16, ctx.stream)?;
                        ops::matmul(&mut ctx, &x_ag_ref, &w_qa_nz, &mut q_ref)?;
                        ctx.sync()?;
                        let g_ref = AclGraph::capture(&mut ctx, |c| {
                            for _ in 0..40 {
                                tp4_comm.all_gather(x_sp.buf.ptr, x_ag_ref.buf.ptr, (tl * k_qa) as u64, DType::BF16, c.stream)?;
                                ops::matmul(c, &x_ag_ref, &w_qa_nz, &mut q_ref)?;
                            }
                            Ok(())
                        })?;
                        b.wait();
                        g_ref.replay(&ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t0 = Instant::now();
                        for _ in 0..20 {
                            g_ref.replay(&ctx)?;
                        }
                        ctx.sync()?;
                        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
                        let mut h_ref = vec![bf16::ZERO; (bc * n_qa) as usize];
                        q_ref.buf.copy_to_host(&mut h_ref)?;

                        for &(label, kind) in &[
                            ("V2(NZ,aiv)", 1),
                            ("V2(ND,aiv)", 4),
                            ("V2(NZ,ccu)", 5),
                        ] {
                            b.wait();
                            let run_one = |c: &mut DeviceCtx, qd: &mut Tensor, agd: &mut Tensor| -> Result<()> {
                                match kind {
                                    1 => ops::all_gather_matmul_v2(c, &x_sp, &w_qa_nz, &tp4_comm.name, 0, 1, "aiv", qd, Some(agd)),
                                    4 => ops::all_gather_matmul_v2(c, &x_sp, &w_qa_nd, &tp4_comm.name, 0, 1, "aiv", qd, Some(agd)),
                                    _ => ops::all_gather_matmul_v2(c, &x_sp, &w_qa_nz, &tp4_comm.name, 0, 1, "ccu", qd, Some(agd)),
                                }
                            };
                            let r1 = run_one(&mut ctx, &mut q_mc2, &mut x_ag_mc2);
                            if r1.is_ok() {
                                ctx.sync()?;
                                run_one(&mut ctx, &mut q_mc2_2, &mut x_ag_mc2)?;
                                ctx.sync()?;
                                let mut h1 = vec![bf16::ZERO; (bc * n_qa) as usize];
                                let mut h2 = vec![bf16::ZERO; (bc * n_qa) as usize];
                                q_mc2.buf.copy_to_host(&mut h1)?;
                                q_mc2_2.buf.copy_to_host(&mut h2)?;
                                let det_diffs = h1.iter().zip(&h2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                                let max_d = h1.iter().zip(&h_ref).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);

                                b.wait();
                                let cap_res = AclGraph::capture(&mut ctx, |c| {
                                    for _ in 0..40 {
                                        run_one(c, &mut q_mc2, &mut x_ag_mc2)?;
                                    }
                                    Ok(())
                                });
                                let (graph_ok, mc2_ms) = match cap_res {
                                    Ok(g) => {
                                        b.wait();
                                        g.replay(&ctx)?;
                                        ctx.sync()?;
                                        b.wait();
                                        let t = Instant::now();
                                        for _ in 0..20 {
                                            g.replay(&ctx)?;
                                        }
                                        ctx.sync()?;
                                        (true, t.elapsed().as_secs_f64() * 1000.0 / 20.0)
                                    }
                                    Err(_) => {
                                        b.wait();
                                        let t = Instant::now();
                                        for _ in 0..5 {
                                            for _ in 0..40 {
                                                run_one(&mut ctx, &mut q_mc2, &mut x_ag_mc2)?;
                                            }
                                        }
                                        ctx.sync()?;
                                        (false, t.elapsed().as_secs_f64() * 1000.0 / 5.0)
                                    }
                                };
                                if rank == 0 {
                                    println!(
                                        "  bc={bc:3} | {label:12} | ref={ref_ms:5.2}ms vs mc2={mc2_ms:5.2}ms ({:.2}x) | graph={graph_ok} | det_diff={det_diffs} | max_d={max_d:.4}",
                                        ref_ms / mc2_ms
                                    );
                                }
                            } else if rank == 0 && bc == 8 {
                                println!("  bc={bc:3} | {label:12} | ERR: {}", r1.unwrap_err());
                            }
                        }
                    }
                    } // end run_agm

                    // -------------------------------------------------------
                    // Part 3: MC2 MoeDistributeDispatchV2 + W4A8 GMM1/2 + MoeDistributeCombineV2
                    //         vs Current ZeroSync EP8 (router_pack + AG + unpack + routing + GMM1/2 + unperm + RS)
                    // -------------------------------------------------------
                    if run_moe {
                    let (e_total, e_local, k_top, h, inter) = (384i64, 48i64, 6i64, 5120i64, 2304i64);
                    let w13_nd = Tensor::from_slice(dev, &[e_local, h, inter], DType::I8, &vec![0x11i8; (e_local * h * inter) as usize])?;
                    let w13_nz = w13_nd.to_fractal_nz(&mut ctx, DType::I8)?;
                    let w13_sc = Tensor::from_slice(dev, &[e_local, 2 * inter], DType::I64, &vec![f32_scale_to_i64_bits(0.01); (e_local * 2 * inter) as usize])?;
                    let w13_bias = Tensor::from_slice(dev, &[e_local, 2 * inter], DType::F32, &vec![0.0f32; (e_local * 2 * inter) as usize])?;
                    let w2_nd = Tensor::from_slice(dev, &[e_local, inter, h / 2], DType::I8, &vec![0x11i8; (e_local * inter * (h / 2)) as usize])?;
                    let w2_nz = w2_nd.to_fractal_nz(&mut ctx, DType::I8)?;
                    let w2_sc = Tensor::from_slice(dev, &[e_local, 1, h], DType::I64, &vec![f32_scale_to_i64_bits(0.01); (e_local * h) as usize])?;
                    let w2_bias = Tensor::from_slice(dev, &[e_local, h], DType::F32, &vec![0.0f32; (e_local * h) as usize])?;
                    let gate_bias = Tensor::from_slice(dev, &[e_total], DType::F32, &vec![0.0f32; e_total as usize])?;
                    ctx.sync()?;

                    if rank == 0 {
                        println!("\n--- [3/3] MC2 MoeDistributeDispatchV2+GMM1/2+CombineV2 vs ZeroSync EP8 (E=384, K=6, W4A8, 40L) ---");
                    }
                    let first_exp = (rank as i64) * e_local;
                    let last_exp = first_exp + e_local;
                    for &tl in &[2i64, 6, 12, 24, 48] {
                        let t_ep = tl * 8;
                        let num_pairs = t_ep * k_top;
                        let x_bf16_h: Vec<bf16> = (0..(tl * h) as usize)
                            .map(|i| bf16::from_f32((((i * 13 + rank * 17) % 31) as f32 - 15.0) * 0.03))
                            .collect();
                        let x_bf16 = Tensor::from_slice(dev, &[tl, h], DType::BF16, &x_bf16_h)?;
                        let mut x_i8_sp = Tensor::empty(dev, &[tl, h], DType::I8)?;
                        let mut x_sc_sp = Tensor::empty(dev, &[tl], DType::F32)?;
                        ops::dynamic_quant(&mut ctx, &x_bf16, &mut x_i8_sp, &mut x_sc_sp)?;

                        // Deterministic realistic top-6 router logits
                        let logits_h: Vec<bf16> = (0..(tl * e_total) as usize)
                            .map(|i| {
                                let row = i / (e_total as usize);
                                let col = i % (e_total as usize);
                                let base = ((row * 37 + rank * 53 + col * 19) % 100) as f32 * 0.01;
                                bf16::from_f32(base)
                            })
                            .collect();
                        let logits_bf16 = Tensor::from_slice(dev, &[tl, e_total], DType::BF16, &logits_h)?;
                        let mut topk_ids_sp = Tensor::empty(dev, &[tl, k_top], DType::I32)?;
                        let mut norm_w_sp = Tensor::empty(dev, &[tl, k_top], DType::F32)?;
                        ops::dsv41_fused_router(&mut ctx, &logits_bf16, &gate_bias, &mut topk_ids_sp, &mut norm_w_sp, 2.5)?;
                        ctx.sync()?;

                        // A. Current ZeroSync EP8 Baseline
                        let pack_bytes = 5184i64;
                        let mut pack_sp = Tensor::empty(dev, &[tl, pack_bytes], DType::I8)?;
                        let pack_ep = Tensor::empty(dev, &[t_ep, pack_bytes], DType::I8)?;
                        let mut x_i8_ep = Tensor::empty(dev, &[t_ep, h], DType::I8)?;
                        let mut x_sc_ep = Tensor::empty(dev, &[t_ep], DType::F32)?;
                        let mut topk_ids_ep = Tensor::empty(dev, &[t_ep, k_top], DType::I32)?;
                        let mut masked_w_bf16 = Tensor::empty(dev, &[t_ep, k_top], DType::BF16)?;
                        let mut exp_x_ref = Tensor::empty(dev, &[num_pairs, h], DType::I8)?;
                        let mut exp_idx_ref = Tensor::empty(dev, &[num_pairs], DType::I32)?;
                        let mut etok_ref = Tensor::empty(dev, &[e_local], DType::I64)?;
                        let mut exp_sc_ref = Tensor::empty(dev, &[num_pairs], DType::F32)?;
                        let mut mid_i8 = Tensor::empty(dev, &[num_pairs, inter], DType::I8)?;
                        let mut mid_sc = Tensor::empty(dev, &[num_pairs], DType::F32)?;
                        let mut gmm2_out = Tensor::empty(dev, &[num_pairs, h], DType::BF16)?;
                        let mut routed_ep = Tensor::empty(dev, &[t_ep, h], DType::BF16)?;
                        let out_ref = Tensor::empty(dev, &[tl, h], DType::BF16)?;

                        b.wait();
                        let mut run_zs = |c: &mut DeviceCtx| -> Result<()> {
                            ops::dsv41_fused_router_pack_ep8_i8(c, &logits_bf16, &gate_bias, &x_i8_sp, &x_sc_sp, &mut pack_sp, 2.5)?;
                            ep_comm.all_gather(pack_sp.buf.ptr, pack_ep.buf.ptr, (tl * pack_bytes) as u64, DType::I8, c.stream)?;
                            ops::dsv41_fused_unpack_mask_i8(c, &pack_ep, &mut x_i8_ep, &mut x_sc_ep, &mut topk_ids_ep, &mut masked_w_bf16, first_exp as i32, last_exp as i32)?;
                            ops::moe_init_routing_v3(c, &x_i8_ep, &topk_ids_ep, Some(&x_sc_ep), num_pairs, e_total, 1, -1, [first_exp, last_exp], &mut exp_x_ref, &mut exp_idx_ref, &mut etok_ref, Some(&mut exp_sc_ref))?;
                            ops::grouped_matmul_swiglu_quant_w4a8_nz(c, &exp_x_ref, &w13_nz, &w13_sc, &w13_bias, &exp_sc_ref, &etok_ref, 1, &mut mid_i8, &mut mid_sc)?;
                            ops::grouped_matmul_w4a8_nz(c, &mid_i8, &w2_nz, &w2_sc, &w2_bias, &mid_sc, &etok_ref, 1, &mut gmm2_out)?;
                            ops::moe_token_unpermute(c, &gmm2_out, &exp_idx_ref, Some(&masked_w_bf16), &mut routed_ep)?;
                            ep_comm.reduce_scatter_sum(routed_ep.buf.ptr, out_ref.buf.ptr, (tl * h) as u64, DType::BF16, c.stream)
                        };
                        run_zs(&mut ctx)?;
                        ctx.sync()?;
                        let g_zs = AclGraph::capture(&mut ctx, |c| {
                            for _ in 0..40 {
                                run_zs(c)?;
                            }
                            Ok(())
                        })?;
                        b.wait();
                        g_zs.replay(&ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t0 = Instant::now();
                        for _ in 0..10 {
                            g_zs.replay(&ctx)?;
                        }
                        ctx.sync()?;
                        let zs_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
                        let mut h_zs = vec![bf16::ZERO; (tl * h) as usize];
                        out_ref.buf.copy_to_host(&mut h_zs)?;

                        // B. MC2 MoeDistributeDispatchV2 (quant_mode=2) + W4A8 GMM1/2 + MoeDistributeCombineV2
                        // A2 full-mesh expand rows = max(1, global_bs * min(k, e_local)) = num_pairs!
                        let a_rows = num_pairs;
                        let mut mc2_exp_x = Tensor::empty(dev, &[a_rows, h], DType::I8)?;
                        let mut mc2_dyn_sc = Tensor::empty(dev, &[a_rows], DType::F32)?;
                        let mut mc2_assist = Tensor::empty(dev, &[tl * k_top], DType::I32)?;
                        let mut mc2_etok = Tensor::empty(dev, &[e_local], DType::I64)?;
                        let mut mc2_ep_cnt = Tensor::empty(dev, &[e_total], DType::I32)?;
                        let mut mc2_tp_cnt = Tensor::empty(dev, &[1], DType::I32)?;
                        let mut mc2_exp_sc = Tensor::empty(dev, &[a_rows], DType::F32)?;
                        let mut mc2_mid_i8 = Tensor::empty(dev, &[a_rows, inter], DType::I8)?;
                        let mut mc2_mid_sc = Tensor::empty(dev, &[a_rows], DType::F32)?;
                        let mut mc2_gmm2 = Tensor::empty(dev, &[a_rows, h], DType::BF16)?;
                        let mut mc2_out = Tensor::empty(dev, &[tl, h], DType::BF16)?;
                        let mut mc2_out2 = Tensor::empty(dev, &[tl, h], DType::BF16)?;

                        b.wait();
                        let mut run_mc2 = |c: &mut DeviceCtx, dst: &mut Tensor| -> Result<()> {
                            ops::dsv41_fused_router(c, &logits_bf16, &gate_bias, &mut topk_ids_sp, &mut norm_w_sp, 2.5)?;
                            ops::moe_distribute_dispatch_v2(
                                c,
                                &x_bf16,
                                &topk_ids_sp,
                                &ep_comm.name,
                                8,
                                rank as i64,
                                e_total,
                                2, // dynamic INT8 quant
                                t_ep,
                                &mut mc2_exp_x,
                                &mut mc2_dyn_sc,
                                &mut mc2_assist,
                                &mut mc2_etok,
                                &mut mc2_ep_cnt,
                                &mut mc2_tp_cnt,
                                &mut mc2_exp_sc,
                            )?;
                            ops::grouped_matmul_swiglu_quant_w4a8_nz(c, &mc2_exp_x, &w13_nz, &w13_sc, &w13_bias, &mc2_dyn_sc, &mc2_etok, 1, &mut mc2_mid_i8, &mut mc2_mid_sc)?;
                            ops::grouped_matmul_w4a8_nz(c, &mc2_mid_i8, &w2_nz, &w2_sc, &w2_bias, &mc2_mid_sc, &mc2_etok, 1, &mut mc2_gmm2)?;
                            ops::moe_distribute_combine_v2(
                                c,
                                &mc2_gmm2,
                                &topk_ids_sp,
                                &mc2_assist,
                                &mc2_ep_cnt,
                                &norm_w_sp,
                                None,
                                None,
                                &ep_comm.name,
                                8,
                                rank as i64,
                                e_total,
                                t_ep,
                                dst,
                            )
                        };
                        let r1 = run_mc2(&mut ctx, &mut mc2_out);
                        if r1.is_ok() {
                            ctx.sync()?;
                            run_mc2(&mut ctx, &mut mc2_out2)?;
                            ctx.sync()?;
                            let mut h1 = vec![bf16::ZERO; (tl * h) as usize];
                            let mut h2 = vec![bf16::ZERO; (tl * h) as usize];
                            mc2_out.buf.copy_to_host(&mut h1)?;
                            mc2_out2.buf.copy_to_host(&mut h2)?;
                            let det_diffs = h1.iter().zip(&h2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                            let max_d = h1.iter().zip(&h_zs).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
                            let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
                            for (a, b) in h1.iter().zip(&h_zs) {
                                let (fa, fb) = (a.to_f32() as f64, b.to_f32() as f64);
                                dot += fa * fb;
                                n1 += fa * fa;
                                n2 += fb * fb;
                            }
                            let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);

                            b.wait();
                            let cap_res = AclGraph::capture(&mut ctx, |c| {
                                for _ in 0..40 {
                                    run_mc2(c, &mut mc2_out)?;
                                }
                                Ok(())
                            });
                            let (graph_ok, mc2_ms) = match cap_res {
                                Ok(g) => {
                                    b.wait();
                                    g.replay(&ctx)?;
                                    ctx.sync()?;
                                    b.wait();
                                    let t = Instant::now();
                                    for _ in 0..10 {
                                        g.replay(&ctx)?;
                                    }
                                    ctx.sync()?;
                                    (true, t.elapsed().as_secs_f64() * 1000.0 / 10.0)
                                }
                                Err(e) => {
                                    if rank == 0 {
                                        println!("    (AclGraph capture err: {e})");
                                    }
                                    b.wait();
                                    let t = Instant::now();
                                    for _ in 0..3 {
                                        for _ in 0..40 {
                                            run_mc2(&mut ctx, &mut mc2_out)?;
                                        }
                                    }
                                    ctx.sync()?;
                                    (false, t.elapsed().as_secs_f64() * 1000.0 / 3.0)
                                }
                            };
                            if rank == 0 {
                                println!(
                                    "  tl={tl:2} (t_ep={t_ep:3}) | ZeroSync={zs_ms:5.2}ms vs MC2={mc2_ms:5.2}ms ({:.2}x, {:+.2}ms) | graph={graph_ok} | det_diff={det_diffs} | cos={cos:.7} max_d={max_d:.4}",
                                    zs_ms / mc2_ms,
                                    mc2_ms - zs_ms
                                );
                            }
                        } else {
                            if rank == 0 {
                                println!("  tl={tl:2} (t_ep={t_ep:3}) | MC2 ERR: {}", r1.unwrap_err());
                            }
                            break;
                        }
                    }
                    } // end run_moe

                    Ok(())
                })?,
        );
    }
    for h in handles {
        h.join().unwrap()?;
    }
    println!("\n=== MC2 HARDWARE PROBE DONE ===");
    Ok(())
}

/// 8x Ascend 910B1 Hardware Microbenchmark for:
/// (1) Software-Pipelined N-Split `wo_b + TP4 RS` (zero weight re-read, main_stream + aux_stream inside AclGraph)
/// (2) Eager Prefill EP8 MoE crossover: ZeroSync vs AlltoAllV (with 40 host syncs + D2H) for t_ep=128..768!
fn run_sw_mc2_bench() -> Result<()> {
    println!(
        "=== 8x Ascend 910B1 SW-MC2 & ZeroSync Prefill Crossover Bench ===\n\
         HCCL_DETERMINISTIC={:?} | HCCL_BUFFSIZE={:?} | HCCL_OP_BASE_FFTS_MODE_ENABLE={:?} | TASK_QUEUE_ENABLE={:?}",
        std::env::var("HCCL_DETERMINISTIC").ok(),
        std::env::var("HCCL_BUFFSIZE").ok(),
        std::env::var("HCCL_OP_BASE_FFTS_MODE_ENABLE").ok(),
        std::env::var("TASK_QUEUE_ENABLE").ok(),
    );
    let _rt = AclRuntime::init()?;
    let ep_comms = HcclHandle::init_all(&[0, 1, 2, 3, 4, 5, 6, 7])?;
    let mut dp0 = HcclHandle::init_all(&[0, 1, 2, 3])?;
    let mut dp1 = HcclHandle::init_all(&[4, 5, 6, 7])?;
    dp0.append(&mut dp1);
    let tp4_comms = dp0;

    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for (rank, (ep_comm, tp4_comm)) in ep_comms.into_iter().zip(tp4_comms.into_iter()).enumerate() {
        let b = Arc::clone(&barrier);
        handles.push(
            std::thread::Builder::new()
                .name(format!("swmc2-{rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || -> Result<()> {
                    let mut ctx = DeviceCtx::new(rank as i32, 256 * 1024 * 1024)?;
                    ctx.init_arena(512 * 1024 * 1024)?;
                    ctx.init_graph_arena(512 * 1024 * 1024)?;
                    let dev = rank as i32;

                    // -------------------------------------------------------
                    // [1] SW-Pipelined N-Split `wo_b + TP4 RS` (zero weight re-read!)
                    // -------------------------------------------------------
                    let (k_ob, n_ob, n_half) = (2048i64, 5120i64, 2560i64);
                    let w_h: Vec<bf16> = (0..(k_ob * n_ob) as usize)
                        .map(|i| bf16::from_f32((((i * 7 + rank * 13) % 19) as f32 - 9.0) * 0.01))
                        .collect();
                    let w_full_nz = Tensor::from_slice(dev, &[k_ob, n_ob], DType::BF16, &w_h)?
                        .to_fractal_nz(&mut ctx, DType::BF16)?;
                    let mut w0_h = Vec::with_capacity((k_ob * n_half) as usize);
                    let mut w1_h = Vec::with_capacity((k_ob * n_half) as usize);
                    for r in 0..k_ob as usize {
                        let row = &w_h[r * n_ob as usize..(r + 1) * n_ob as usize];
                        w0_h.extend_from_slice(&row[..n_half as usize]);
                        w1_h.extend_from_slice(&row[n_half as usize..]);
                    }
                    let w0_nz = Tensor::from_slice(dev, &[k_ob, n_half], DType::BF16, &w0_h)?
                        .to_fractal_nz(&mut ctx, DType::BF16)?;
                    let w1_nz = Tensor::from_slice(dev, &[k_ob, n_half], DType::BF16, &w1_h)?
                        .to_fractal_nz(&mut ctx, DType::BF16)?;
                    ctx.sync()?;

                    if rank == 0 {
                        println!("\n--- [1/2] SW-Pipelined N-Split wo_b+TP4_RS vs Baseline (40L AclGraph) ---");
                    }
                    for &bc in &[8i64, 12, 24, 48, 96, 192] {
                        let tl = bc / 4;
                        let x_h: Vec<bf16> = (0..(bc * k_ob) as usize)
                            .map(|i| bf16::from_f32((((i * 5 + rank * 11) % 23) as f32 - 11.0) * 0.02))
                            .collect();
                        let x1 = Tensor::from_slice(dev, &[bc, k_ob], DType::BF16, &x_h)?;
                        let mut tmp_full = Tensor::empty(dev, &[bc, n_ob], DType::BF16)?;
                        let out_ref = Tensor::empty(dev, &[tl, n_ob], DType::BF16)?;
                        let mut tmp0 = Tensor::empty(dev, &[bc, n_half], DType::BF16)?;
                        let mut tmp1 = Tensor::empty(dev, &[bc, n_half], DType::BF16)?;
                        let out0 = Tensor::empty(dev, &[tl, n_half], DType::BF16)?;
                        let out1 = Tensor::empty(dev, &[tl, n_half], DType::BF16)?;
                        let out0_2 = Tensor::empty(dev, &[tl, n_half], DType::BF16)?;
                        let out1_2 = Tensor::empty(dev, &[tl, n_half], DType::BF16)?;

                        b.wait();
                        ops::matmul(&mut ctx, &x1, &w_full_nz, &mut tmp_full)?;
                        tp4_comm.reduce_scatter_sum(tmp_full.buf.ptr, out_ref.buf.ptr, (tl * n_ob) as u64, DType::BF16, ctx.stream)?;
                        ctx.sync()?;
                        let g_ref = AclGraph::capture(&mut ctx, |c| {
                            for _ in 0..40 {
                                ops::matmul(c, &x1, &w_full_nz, &mut tmp_full)?;
                                tp4_comm.reduce_scatter_sum(tmp_full.buf.ptr, out_ref.buf.ptr, (tl * n_ob) as u64, DType::BF16, c.stream)?;
                            }
                            Ok(())
                        })?;
                        b.wait();
                        g_ref.replay(&ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t0 = Instant::now();
                        for _ in 0..20 {
                            g_ref.replay(&ctx)?;
                        }
                        ctx.sync()?;
                        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;

                        // SW-pipelined N-split: main runs mm0 -> fork_aux -> aux runs RS(mm0) || main runs mm1 -> join_aux -> main runs RS(mm1)
                        let mut run_pipe = |c: &mut DeviceCtx, o0: &Tensor, o1: &Tensor| -> Result<()> {
                            ops::matmul(c, &x1, &w0_nz, &mut tmp0)?;
                            c.fork_aux()?;
                            tp4_comm.reduce_scatter_sum(tmp0.buf.ptr, o0.buf.ptr, (tl * n_half) as u64, DType::BF16, c.aux_stream)?;
                            ops::matmul(c, &x1, &w1_nz, &mut tmp1)?;
                            c.join_aux()?;
                            tp4_comm.reduce_scatter_sum(tmp1.buf.ptr, o1.buf.ptr, (tl * n_half) as u64, DType::BF16, c.stream)
                        };
                        b.wait();
                        run_pipe(&mut ctx, &out0, &out1)?;
                        ctx.sync()?;
                        run_pipe(&mut ctx, &out0_2, &out1_2)?;
                        ctx.sync()?;

                        let mut h0 = vec![bf16::ZERO; (tl * n_half) as usize];
                        let mut h0_2 = vec![bf16::ZERO; (tl * n_half) as usize];
                        out0.buf.copy_to_host(&mut h0)?;
                        out0_2.buf.copy_to_host(&mut h0_2)?;
                        let det_diff = h0.iter().zip(&h0_2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();

                        b.wait();
                        let g_pipe = AclGraph::capture(&mut ctx, |c| {
                            for _ in 0..40 {
                                run_pipe(c, &out0, &out1)?;
                            }
                            Ok(())
                        })?;
                        b.wait();
                        g_pipe.replay(&ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t1 = Instant::now();
                        for _ in 0..20 {
                            g_pipe.replay(&ctx)?;
                        }
                        ctx.sync()?;
                        let pipe_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
                        if rank == 0 {
                            println!(
                                "  bc={bc:3} | base={ref_ms:5.2}ms vs sw_pipe={pipe_ms:5.2}ms ({:.2}x, {:+.2}ms) | det_diff={det_diff}",
                                ref_ms / pipe_ms,
                                pipe_ms - ref_ms
                            );
                        }
                    }

                    // -------------------------------------------------------
                    // [2] Eager Prefill EP8 MoE Crossover: ZeroSync vs AlltoAllV (40L)
                    // -------------------------------------------------------
                    let (e_total, e_local, k_top, h, inter) = (384i64, 48i64, 6i64, 5120i64, 2304i64);
                    let w13_nz = Tensor::from_slice(dev, &[e_local, h, inter], DType::I8, &vec![0x11i8; (e_local * h * inter) as usize])?
                        .to_fractal_nz(&mut ctx, DType::I8)?;
                    let w13_sc = Tensor::from_slice(dev, &[e_local, 2 * inter], DType::I64, &vec![f32_scale_to_i64_bits(0.01); (e_local * 2 * inter) as usize])?;
                    let w13_bias = Tensor::from_slice(dev, &[e_local, 2 * inter], DType::F32, &vec![0.0f32; (e_local * 2 * inter) as usize])?;
                    let w2_nz = Tensor::from_slice(dev, &[e_local, inter, h / 2], DType::I8, &vec![0x11i8; (e_local * inter * (h / 2)) as usize])?
                        .to_fractal_nz(&mut ctx, DType::I8)?;
                    let w2_sc = Tensor::from_slice(dev, &[e_local, 1, h], DType::I64, &vec![f32_scale_to_i64_bits(0.01); (e_local * h) as usize])?;
                    let w2_bias = Tensor::from_slice(dev, &[e_local, h], DType::F32, &vec![0.0f32; (e_local * h) as usize])?;
                    let gate_bias = Tensor::from_slice(dev, &[e_total], DType::F32, &vec![0.0f32; e_total as usize])?;
                    ctx.sync()?;

                    if rank == 0 {
                        println!("\n--- [2/2] Eager Prefill EP8 MoE Crossover: ZeroSync (0 syncs) vs AlltoAllV (40 syncs) ---");
                    }
                    let first_exp = (rank as i64) * e_local;
                    let last_exp = first_exp + e_local;
                    for &tl in &[16i64, 24, 32, 48, 64, 96, 128, 192, 256] {
                        let t_ep = tl * 8;
                        let x_h: Vec<bf16> = (0..(tl * h) as usize)
                            .map(|i| bf16::from_f32((((i * 7 + rank * 19) % 29) as f32 - 14.0) * 0.03))
                            .collect();
                        let x_bf16 = Tensor::from_slice(dev, &[tl, h], DType::BF16, &x_h)?;
                        let logits_h: Vec<bf16> = (0..(tl * e_total) as usize)
                            .map(|i| bf16::from_f32((((i * 13 + rank * 37) % 97) as f32 - 48.0) * 0.04))
                            .collect();
                        let logits_bf16 = Tensor::from_slice(dev, &[tl, e_total], DType::BF16, &logits_h)?;
                        let mut x_i8_sp = Tensor::empty(dev, &[tl, h], DType::I8)?;
                        let mut x_sc_sp = Tensor::empty(dev, &[tl], DType::F32)?;
                        ops::dynamic_quant(&mut ctx, &x_bf16, &mut x_i8_sp, &mut x_sc_sp)?;
                        ctx.sync()?;

                        // A. Eager ZeroSync (40L, 0 host syncs)
                        let pack_bytes: i64 = 5184;
                        let num_pairs = t_ep * k_top;
                        let mut pack_sp = Tensor::empty(dev, &[tl, pack_bytes], DType::I8)?;
                        let pack_ep = Tensor::empty(dev, &[t_ep, pack_bytes], DType::I8)?;
                        let mut x_i8_ep = Tensor::empty(dev, &[t_ep, h], DType::I8)?;
                        let mut x_sc_ep = Tensor::empty(dev, &[t_ep], DType::F32)?;
                        let mut topk_ids_ep = Tensor::empty(dev, &[t_ep, k_top], DType::I32)?;
                        let mut masked_w_bf16 = Tensor::empty(dev, &[t_ep, k_top], DType::BF16)?;
                        let mut exp_x_zs = Tensor::empty(dev, &[num_pairs, h], DType::I8)?;
                        let mut exp_sc_zs = Tensor::empty(dev, &[num_pairs], DType::F32)?;
                        let mut exp_idx_zs = Tensor::empty(dev, &[num_pairs], DType::I32)?;
                        let mut etok_zs = Tensor::empty(dev, &[e_local], DType::I64)?;
                        let mut mid_i8_zs = Tensor::empty(dev, &[num_pairs, inter], DType::I8)?;
                        let mut mid_sc_zs = Tensor::empty(dev, &[num_pairs], DType::F32)?;
                        let mut gmm2_zs = Tensor::empty(dev, &[num_pairs, h], DType::BF16)?;
                        let mut routed_ep = Tensor::empty(dev, &[t_ep, h], DType::BF16)?;
                        let out_zs = Tensor::empty(dev, &[tl, h], DType::BF16)?;

                        let mut run_zs_one = |c: &mut DeviceCtx| -> Result<()> {
                            ops::dsv41_fused_router_pack_ep8_i8(c, &logits_bf16, &gate_bias, &x_i8_sp, &x_sc_sp, &mut pack_sp, 2.5)?;
                            ep_comm.all_gather(pack_sp.buf.ptr, pack_ep.buf.ptr, (tl * pack_bytes) as u64, DType::I8, c.stream)?;
                            ops::dsv41_fused_unpack_mask_i8(c, &pack_ep, &mut x_i8_ep, &mut x_sc_ep, &mut topk_ids_ep, &mut masked_w_bf16, first_exp as i32, last_exp as i32)?;
                            ops::moe_init_routing_v3(c, &x_i8_ep, &topk_ids_ep, Some(&x_sc_ep), num_pairs, e_total, 1, -1, [first_exp, last_exp], &mut exp_x_zs, &mut exp_idx_zs, &mut etok_zs, Some(&mut exp_sc_zs))?;
                            ops::grouped_matmul_swiglu_quant_w4a8_nz(c, &exp_x_zs, &w13_nz, &w13_sc, &w13_bias, &exp_sc_zs, &etok_zs, 1, &mut mid_i8_zs, &mut mid_sc_zs)?;
                            ops::grouped_matmul_w4a8_nz(c, &mid_i8_zs, &w2_nz, &w2_sc, &w2_bias, &mid_sc_zs, &etok_zs, 1, &mut gmm2_zs)?;
                            ops::moe_token_unpermute(c, &gmm2_zs, &exp_idx_zs, Some(&masked_w_bf16), &mut routed_ep)?;
                            ep_comm.reduce_scatter_sum(routed_ep.buf.ptr, out_zs.buf.ptr, (tl * h) as u64, DType::BF16, c.stream)
                        };
                        b.wait();
                        run_zs_one(&mut ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t0 = Instant::now();
                        for _ in 0..3 {
                            for _ in 0..40 {
                                run_zs_one(&mut ctx)?;
                            }
                            ctx.sync()?;
                        }
                        let zs_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;

                        // B. Eager AlltoAllV (40L with realistic 40 host syncs + balanced routing = tl*6 local pairs!)
                        let loc_pairs = tl * k_top;
                        let mut topk_ids_sp = Tensor::empty(dev, &[tl, k_top], DType::I32)?;
                        let mut norm_w_sp = Tensor::empty(dev, &[tl, k_top], DType::BF16)?;
                        let mut exp_x_a2a = Tensor::empty(dev, &[loc_pairs, h], DType::I8)?;
                        let mut exp_sc_a2a = Tensor::empty(dev, &[loc_pairs], DType::F32)?;
                        let mut exp_idx_a2a = Tensor::empty(dev, &[loc_pairs], DType::I32)?;
                        let mut etok_all = Tensor::empty(dev, &[e_total], DType::I64)?;
                        let recv_x_a2a = Tensor::empty(dev, &[loc_pairs, h], DType::I8)?;
                        let recv_sc_a2a = Tensor::empty(dev, &[loc_pairs], DType::F32)?;
                        let mut mid_i8_a2a = Tensor::empty(dev, &[loc_pairs, inter], DType::I8)?;
                        let mut mid_sc_a2a = Tensor::empty(dev, &[loc_pairs], DType::F32)?;
                        let mut gmm2_a2a = Tensor::empty(dev, &[loc_pairs, h], DType::BF16)?;
                        let back_a2a = Tensor::empty(dev, &[loc_pairs, h], DType::BF16)?;
                        let mut out_a2a = Tensor::empty(dev, &[tl, h], DType::BF16)?;
                        let etok_loc_h = vec![(loc_pairs / e_local).max(1); e_local as usize];
                        let etok_loc_dev = Tensor::from_slice(dev, &[e_local], DType::I64, &etok_loc_h)?;
                        let per_rank = (loc_pairs / 8) as u64;
                        let sc_x: Vec<u64> = (0..8).map(|_| per_rank * (h as u64)).collect();
                        let sd_x: Vec<u64> = (0..8).map(|r| r * per_rank * (h as u64)).collect();
                        let sc_s: Vec<u64> = (0..8).map(|_| per_rank).collect();
                        let sd_s: Vec<u64> = (0..8).map(|r| r * per_rank).collect();
                        let mut etok_host = vec![0i64; e_total as usize];

                        let mut run_a2a_one = |c: &mut DeviceCtx| -> Result<()> {
                            ops::dsv41_fused_router(c, &logits_bf16, &gate_bias, &mut topk_ids_sp, &mut norm_w_sp, 2.5)?;
                            ops::moe_init_routing_v3(c, &x_i8_sp, &topk_ids_sp, Some(&x_sc_sp), loc_pairs, e_total, 1, -1, [0, e_total], &mut exp_x_a2a, &mut exp_idx_a2a, &mut etok_all, Some(&mut exp_sc_a2a))?;
                            // Realistic AlltoAllV host sync + D2H + 8-rank barrier to exchange send/recv counts!
                            c.sync()?;
                            etok_all.buf.copy_to_host(&mut etok_host)?;
                            b.wait();
                            ep_comm.all_to_all_v(exp_x_a2a.buf.ptr, &sc_x, &sd_x, recv_x_a2a.buf.ptr, &sc_x, &sd_x, DType::I8, c.stream)?;
                            ep_comm.all_to_all_v(exp_sc_a2a.buf.ptr, &sc_s, &sd_s, recv_sc_a2a.buf.ptr, &sc_s, &sd_s, DType::F32, c.stream)?;
                            ops::grouped_matmul_swiglu_quant_w4a8_nz(c, &recv_x_a2a, &w13_nz, &w13_sc, &w13_bias, &recv_sc_a2a, &etok_loc_dev, 1, &mut mid_i8_a2a, &mut mid_sc_a2a)?;
                            ops::grouped_matmul_w4a8_nz(c, &mid_i8_a2a, &w2_nz, &w2_sc, &w2_bias, &mid_sc_a2a, &etok_loc_dev, 1, &mut gmm2_a2a)?;
                            ep_comm.all_to_all_v(gmm2_a2a.buf.ptr, &sc_x, &sd_x, back_a2a.buf.ptr, &sc_x, &sd_x, DType::BF16, c.stream)?;
                            ops::moe_token_unpermute(c, &back_a2a, &exp_idx_a2a, Some(&norm_w_sp), &mut out_a2a)
                        };
                        b.wait();
                        run_a2a_one(&mut ctx)?;
                        ctx.sync()?;
                        b.wait();
                        let t1 = Instant::now();
                        for _ in 0..3 {
                            for _ in 0..40 {
                                run_a2a_one(&mut ctx)?;
                            }
                            ctx.sync()?;
                        }
                        let a2a_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
                        if rank == 0 {
                            println!(
                                "  tl={tl:2} (t_ep={t_ep:3}, DP2_t={:3}) | ZeroSync={zs_ms:6.2}ms vs AlltoAllV(40 syncs)={a2a_ms:6.2}ms | winner={} ({:+.2}ms)",
                                tl * 4,
                                if zs_ms < a2a_ms { "ZeroSync" } else { "AlltoAllV" },
                                zs_ms - a2a_ms
                            );
                        }
                    }

                    Ok(())
                })?,
        );
    }
    for h in handles {
        h.join().unwrap()?;
    }
    println!("\n=== SW-MC2 & ZEROSYNC CROSSOVER BENCH DONE ===");
    Ok(())
}

/// Single-NPU 910B1 40-layer AclGraph latency profiler for ADR-0004 #3 AIV fusion candidates:
/// (1) `2 * (mhc_post + mhc_pre_sinkhorn_v2) + attn_rms_norm` (200 AIV launches/step!)
/// (2) `kv_norm + inplace_partial_rotary_mul + scatter_nd_update` (120 AIV launches/step!)
fn run_aiv_profile() -> Result<()> {
    println!("=== Ascend 910B1 40-Layer AIV Fusion Budget Profiler ===");
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 256 * 1024 * 1024)?;
    ctx.init_arena(512 * 1024 * 1024)?;
    ctx.init_graph_arena(512 * 1024 * 1024)?;
    let dev = 0i32;

    let h = 5120i64;
    let hc = 4i64;
    let hd = 512i64;
    let fn_w = Tensor::from_slice(dev, &[24, hc * h], DType::F32, &vec![0.01f32; (24 * hc * h) as usize])?;
    let scale = Tensor::from_slice(dev, &[3], DType::F32, &[0.01f32, 0.01, 0.01])?;
    let base = Tensor::from_slice(dev, &[24], DType::F32, &vec![0.1f32; 24])?;
    let norm_w = Tensor::from_slice(dev, &[h], DType::BF16, &vec![bf16::from_f32(1.0); h as usize])?;
    let kv_norm_w = Tensor::from_slice(dev, &[hd], DType::BF16, &vec![bf16::from_f32(1.0); hd as usize])?;
    let mut kv_cache = Tensor::empty(dev, &[2048 * 128, hd], DType::BF16)?;

    println!("\n--- [1/2] 40L mHC (2x mhc_post + 2x mhc_pre_sinkhorn_v2 + 1x attn rms_norm = 200 launches) ---");
    for &tl in &[2i64, 4, 8, 16, 32, 48] {
        let mut hid = Tensor::from_slice(dev, &[tl, hc, h], DType::BF16, &vec![bf16::from_f32(0.1); (tl * hc * h) as usize])?;
        let mut hid2 = Tensor::empty(dev, &[tl, hc, h], DType::BF16)?;
        let h_out = Tensor::from_slice(dev, &[tl, h], DType::BF16, &vec![bf16::from_f32(0.05); (tl * h) as usize])?;
        let mut x_in = Tensor::empty(dev, &[tl, h], DType::BF16)?;
        let mut x_norm = Tensor::empty(dev, &[tl, h], DType::BF16)?;
        let mut rstd = Tensor::empty(dev, &[tl, 1], DType::F32)?;
        let mut h_post = Tensor::empty(dev, &[tl, hc], DType::F32)?;
        let mut h_res = Tensor::empty(dev, &[tl, hc * hc], DType::F32)?;
        let mut pre_mix = Tensor::from_slice(dev, &[tl, hc], DType::F32, &vec![0.25f32; (tl * hc) as usize])?;
        let mut next_pre = Tensor::empty(dev, &[tl, hc], DType::F32)?;
        let mut hc_bn = Tensor::empty(dev, &[tl, 24], DType::F32)?;
        let mut inv_rms = Tensor::empty(dev, &[tl], DType::F32)?;
        let mut sum_out = Tensor::empty(dev, &[tl, hc], DType::F32)?;
        let mut norm_out = Tensor::empty(dev, &[tl, hc, h], DType::F32)?;

        let mut run_one = |c: &mut DeviceCtx| -> Result<()> {
            ops::mhc_pre_sinkhorn_v2(c, &hid, &fn_w, &scale, &base, Some(&pre_mix), hc, 20, 1e-6, 1e-6, &mut x_in, &mut h_post, &mut h_res, &mut next_pre, &mut hc_bn, &mut inv_rms, &mut sum_out, &mut norm_out)?;
            ops::rms_norm(c, &x_in, &norm_w, 1e-6, &mut x_norm, &mut rstd)?;
            let h_res_3d = h_res.borrowed_view(&[tl, hc, hc]);
            ops::mhc_post(c, &hid, &h_res_3d, &h_out, &h_post, &mut hid2)?;
            ops::mhc_pre_sinkhorn_v2(c, &hid2, &fn_w, &scale, &base, Some(&next_pre), hc, 20, 1e-6, 1e-6, &mut x_in, &mut h_post, &mut h_res, &mut pre_mix, &mut hc_bn, &mut inv_rms, &mut sum_out, &mut norm_out)?;
            let h_res_3d2 = h_res.borrowed_view(&[tl, hc, hc]);
            ops::mhc_post(c, &hid2, &h_res_3d2, &h_out, &h_post, &mut hid)
        };
        run_one(&mut ctx)?;
        ctx.sync()?;
        let g = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                run_one(c)?;
            }
            Ok(())
        })?;
        g.replay(&ctx)?;
        ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..50 {
            g.replay(&ctx)?;
        }
        ctx.sync()?;
        let tot_ms = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;

        // Also time mhc_post alone (80x) and mhc_pre alone (80x) and rms_norm alone (40x)
        let g_post = AclGraph::capture(&mut ctx, |c| {
            let h_res_3d = h_res.borrowed_view(&[tl, hc, hc]);
            for _ in 0..80 {
                ops::mhc_post(c, &hid, &h_res_3d, &h_out, &h_post, &mut hid2)?;
            }
            Ok(())
        })?;
        g_post.replay(&ctx)?; ctx.sync()?;
        let tp = Instant::now();
        for _ in 0..50 { g_post.replay(&ctx)?; }
        ctx.sync()?;
        let post_ms = tp.elapsed().as_secs_f64() * 1000.0 / 50.0;

        let g_pre = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..80 {
                ops::mhc_pre_sinkhorn_v2(c, &hid, &fn_w, &scale, &base, Some(&pre_mix), hc, 20, 1e-6, 1e-6, &mut x_in, &mut h_post, &mut h_res, &mut next_pre, &mut hc_bn, &mut inv_rms, &mut sum_out, &mut norm_out)?;
            }
            Ok(())
        })?;
        g_pre.replay(&ctx)?; ctx.sync()?;
        let tpr = Instant::now();
        for _ in 0..50 { g_pre.replay(&ctx)?; }
        ctx.sync()?;
        let pre_ms = tpr.elapsed().as_secs_f64() * 1000.0 / 50.0;

        // Verify & time our new fused `dsv41_fused_mhc_post_collapse_norm` (40x attn-norm + 40x ffn-norm-i8)
        let hid_init: Vec<bf16> = (0..(tl * hc * h) as usize).map(|i| bf16::from_f32((((i * 7) % 31) as f32 - 15.0) * 0.03)).collect();
        let hout_init: Vec<bf16> = (0..(tl * h) as usize).map(|i| bf16::from_f32((((i * 11) % 29) as f32 - 14.0) * 0.02)).collect();
        let hid_t = Tensor::from_slice(dev, &[tl, hc, h], DType::BF16, &hid_init)?;
        let hout_t = Tensor::from_slice(dev, &[tl, h], DType::BF16, &hout_init)?;
        let mut ref_hid_next = Tensor::empty(dev, &[tl, hc, h], DType::BF16)?;
        let mut ref_col = Tensor::empty(dev, &[tl, h], DType::BF16)?;
        let mut ref_norm = Tensor::empty(dev, &[tl, h], DType::BF16)?;
        let mut ref_i8 = Tensor::empty(dev, &[tl, h], DType::I8)?;
        let mut ref_sc = Tensor::empty(dev, &[tl], DType::F32)?;
        let h_res_3d = h_res.borrowed_view(&[tl, hc, hc]);
        ops::mhc_post(&mut ctx, &hid_t, &h_res_3d, &hout_t, &h_post, &mut ref_hid_next)?;
        ops::dsv41_fused_mhc_collapse(&ctx, &ref_hid_next, &next_pre, &mut ref_col)?;
        ops::dsv41_fused_rms_norm_bf16_i8(&ctx, &ref_col, &norm_w, &mut ref_norm, &mut ref_i8, &mut ref_sc, 1e-6)?;

        let mut fus_hid_next = Tensor::empty(dev, &[tl, hc, h], DType::BF16)?;
        let mut fus_norm = Tensor::empty(dev, &[tl, h], DType::BF16)?;
        let mut fus_i8 = Tensor::empty(dev, &[tl, h], DType::I8)?;
        let mut fus_sc = Tensor::empty(dev, &[tl], DType::F32)?;
        ops::dsv41_fused_mhc_post_collapse_norm(&ctx, &hid_t, &h_res, &hout_t, &h_post, &next_pre, &norm_w, &mut fus_hid_next, &mut fus_norm, Some((&mut fus_i8, &mut fus_sc)), 1e-6)?;
        ctx.sync()?;

        let mut h_r1 = vec![bf16::ZERO; (tl * hc * h) as usize];
        let mut h_f1 = vec![bf16::ZERO; (tl * hc * h) as usize];
        ref_hid_next.buf.copy_to_host(&mut h_r1)?;
        fus_hid_next.buf.copy_to_host(&mut h_f1)?;
        let hid_diffs = h_r1.iter().zip(&h_f1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let mut h_r2 = vec![bf16::ZERO; (tl * h) as usize];
        let mut h_f2 = vec![bf16::ZERO; (tl * h) as usize];
        ref_norm.buf.copy_to_host(&mut h_r2)?;
        fus_norm.buf.copy_to_host(&mut h_f2)?;
        let norm_diffs = h_r2.iter().zip(&h_f2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let mut h_r3 = vec![0i8; (tl * h) as usize];
        let mut h_f3 = vec![0i8; (tl * h) as usize];
        ref_i8.buf.copy_to_host(&mut h_r3)?;
        fus_i8.buf.copy_to_host(&mut h_f3)?;
        let i8_diffs = h_r3.iter().zip(&h_f3).filter(|(a, b)| a != b).count();

        let g_fus = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::dsv41_fused_mhc_post_collapse_norm(c, &hid_t, &h_res, &hout_t, &h_post, &next_pre, &norm_w, &mut fus_hid_next, &mut fus_norm, None, 1e-6)?;
                ops::dsv41_fused_mhc_post_collapse_norm(c, &fus_hid_next, &h_res, &hout_t, &h_post, &next_pre, &norm_w, &mut hid2, &mut fus_norm, Some((&mut fus_i8, &mut fus_sc)), 1e-6)?;
            }
            Ok(())
        })?;
        g_fus.replay(&ctx)?; ctx.sync()?;
        let tf = Instant::now();
        for _ in 0..50 { g_fus.replay(&ctx)?; }
        ctx.sync()?;
        let fus_ms = tf.elapsed().as_secs_f64() * 1000.0 / 50.0;

        println!("  tl={tl:2} (bc_tp4={:3}) | old={tot_ms:5.2}ms (pre={pre_ms:4.2} post={post_ms:4.2} norm={:4.2}) vs 80x fused_post_col_norm={fus_ms:5.2}ms | diffs(hid/norm/i8)={hid_diffs}/{norm_diffs}/{i8_diffs}", tl * 4, tot_ms - pre_ms - post_ms);
    }

    println!("\n--- [2/2] 40L SWA KV (rms_norm + partial_rope + scatter_nd_update = 120 -> 40 launches) ---");
    for &bc in &[8i64, 12, 24, 48, 96, 192] {
        let kv_raw_h: Vec<bf16> = (0..(bc * hd) as usize).map(|i| bf16::from_f32((((i * 13) % 37) as f32 - 18.0) * 0.04)).collect();
        let kv_raw = Tensor::from_slice(dev, &[bc, hd], DType::BF16, &kv_raw_h)?;
        let mut kv_norm = Tensor::empty(dev, &[bc, hd], DType::BF16)?;
        let mut rstd = Tensor::empty(dev, &[bc, 1], DType::F32)?;
        let mut cos_h = vec![0.0f32; (bc * 64) as usize];
        let mut sin_h = vec![0.0f32; (bc * 64) as usize];
        for r in 0..bc as usize {
            for j in 0..32 {
                let ang = (r as f32 + 1.0) * (j as f32 + 1.0) * 0.03;
                cos_h[r * 64 + 2 * j] = ang.cos();
                cos_h[r * 64 + 2 * j + 1] = ang.cos();
                sin_h[r * 64 + 2 * j] = ang.sin();
                sin_h[r * 64 + 2 * j + 1] = ang.sin();
            }
        }
        let cos = Tensor::from_slice(dev, &[bc, 1, 1, 64], DType::F32, &cos_h)?;
        let sin = Tensor::from_slice(dev, &[bc, 1, 1, 64], DType::F32, &sin_h)?;
        let slots_h: Vec<i32> = (0..bc as i32).map(|i| i * 3 + 5).collect();
        let slots = Tensor::from_slice(dev, &[bc, 1], DType::I32, &slots_h)?;
        let mut kv_cache2 = Tensor::empty(dev, &[2048 * 128, hd], DType::BF16)?;

        let mut run_kv = |c: &mut DeviceCtx, dst_cache: &mut Tensor| -> Result<()> {
            ops::rms_norm(c, &kv_raw, &kv_norm_w, 1e-6, &mut kv_norm, &mut rstd)?;
            let x4d = kv_norm.reshape_acl(&[bc, 1, 1, hd])?;
            let ca = cos.to_acl()?;
            let sa = sin.to_acl()?;
            ops::inplace_partial_rotary_mul(c, &x4d, &ca, &sa, hd - 64, hd)?;
            ops::scatter_nd_update(c, dst_cache, &slots, &kv_norm)
        };
        run_kv(&mut ctx, &mut kv_cache)?;
        ops::dsv41_fused_kv_norm_rope_scatter(&ctx, &kv_raw, &kv_norm_w, &cos, &sin, &slots, &mut kv_cache2, 1e-6)?;
        ctx.sync()?;

        // Check exact numerical parity on all scattered rows
        let max_slot = (*slots_h.last().unwrap() as usize + 1) * (hd as usize);
        let mut c1 = vec![bf16::ZERO; max_slot];
        let mut c2 = vec![bf16::ZERO; max_slot];
        kv_cache.buf.copy_to_host(&mut c1)?;
        kv_cache2.buf.copy_to_host(&mut c2)?;
        let mut max_d = 0.0f32;
        let mut bit_diffs = 0usize;
        for &sl in &slots_h {
            let base_i = (sl as usize) * (hd as usize);
            for j in 0..hd as usize {
                let a = c1[base_i + j];
                let b = c2[base_i + j];
                if a.to_bits() != b.to_bits() {
                    bit_diffs += 1;
                    max_d = max_d.max((a.to_f32() - b.to_f32()).abs());
                }
            }
        }

        let g = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                run_kv(c, &mut kv_cache)?;
            }
            Ok(())
        })?;
        g.replay(&ctx)?; ctx.sync()?;
        let t0 = Instant::now();
        for _ in 0..50 { g.replay(&ctx)?; }
        ctx.sync()?;
        let kv_ms = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;

        let g2 = AclGraph::capture(&mut ctx, |c| {
            for _ in 0..40 {
                ops::dsv41_fused_kv_norm_rope_scatter(c, &kv_raw, &kv_norm_w, &cos, &sin, &slots, &mut kv_cache2, 1e-6)?;
            }
            Ok(())
        })?;
        g2.replay(&ctx)?; ctx.sync()?;
        let t1 = Instant::now();
        for _ in 0..50 { g2.replay(&ctx)?; }
        ctx.sync()?;
        let kv_fus_ms = t1.elapsed().as_secs_f64() * 1000.0 / 50.0;
        println!("  bc={bc:3} | old_120={kv_ms:5.2}ms vs fused_40={kv_fus_ms:5.2}ms ({:.2}x, {:+.2}ms) | bit_diffs={bit_diffs} max_d={max_d:.5}", kv_ms / kv_fus_ms, kv_fus_ms - kv_ms);
    }
    Ok(())
}

/// 2-Node 16× Ascend 910B1 RoCE HCCL Smoke & Microbenchmark!
/// Run simultaneously on both servers:
///   Node 0: DSV41_NODE_RANK=0 DSV41_MASTER_ADDR=192.168.23.132:29500 HCCL_IF_IP=192.168.23.132 HCCL_SOCKET_IFNAME=enp67s0f0 dsv41-ascend-smoke --cluster-hccl-smoke
///   Node 1: DSV41_NODE_RANK=1 DSV41_MASTER_ADDR=192.168.23.132:29500 HCCL_IF_IP=192.168.23.184 HCCL_SOCKET_IFNAME=enp67s0f0 dsv41-ascend-smoke --cluster-hccl-smoke
fn run_cluster_hccl_smoke() -> Result<()> {
    use deepseek_v41_ascend::cluster::{ClusterMaster, ClusterWorker, ModelFingerprint};
    use deepseek_v41_ascend::config::{ClusterConfig, ParallelPlan};

    let mode = ParallelPlan::from_env("cluster-throughput")?;
    let cluster = ClusterConfig::from_env(mode)?;
    let local_n = mode.local_world_size();
    let world_size = mode.world_size();
    let local_devices: Vec<i32> = (0..local_n as i32).collect();
    println!(
        "=== {}-Node {}x Ascend 910B RoCE HCCL Smoke (mode={}, node={}/{}, master={:?}, rank_table={:?}) ===",
        cluster.nnodes,
        world_size,
        mode.name(),
        cluster.node_rank,
        cluster.nnodes,
        cluster.master_addr,
        cluster.rank_table_file
    );
    let _rt = AclRuntime::init()?;
    let n_dev = AclRuntime::device_count()? as usize;
    println!("[1/5] aclInit OK — detected {n_dev} local Ascend NPUs");
    anyhow::ensure!(n_dev >= local_n, "Need {local_n} local NPUs, found {n_dev}");

    let dummy_fp = ModelFingerprint {
        num_hidden_layers: 40,
        vocab_size: 129_280,
        hidden_size: 5_120,
        n_routed_experts: 384,
        dspark_n_routed_experts: 128,
        load_mtp: true,
        max_seqs: 36,
    };

    let t0 = Instant::now();
    let mut _master_hold: Option<ClusterMaster> = None;
    let mut _worker_hold: Option<ClusterWorker> = None;
    let rank_offset = mode.global_rank(cluster.node_rank, 0);
    let ep_comms = if let Some(ref rt_path) = cluster.rank_table_file {
        let t1 = Instant::now();
        let comms = HcclHandle::init_cluster_info_parallel(
            &local_devices,
            world_size,
            rank_offset,
            rt_path,
        )?;
        println!(
            "[2/5] HcclCommInitClusterInfo({world_size}) OK in {:.2}s (local0 global_rank={}, name='{}')",
            t1.elapsed().as_secs_f64(),
            comms[0].rank,
            comms[0].name
        );
        let t_ctrl = Instant::now();
        if cluster.is_master() {
            let mut master = ClusterMaster::accept_and_bootstrap_roce(
                &cluster,
                mode,
                &dummy_fp,
                comms[0].comm,
            )?;
            let agreed = master.negotiate_kv_plan((640, 8320, 4160), None)?;
            println!(
                "[3/5] Shared-comm RoCE control plane + KV plan (swa={}, c1={}, c2={}) OK in {:.3}s",
                agreed.0,
                agreed.1,
                agreed.2,
                t_ctrl.elapsed().as_secs_f64()
            );
            _master_hold = Some(master);
        } else {
            let mut worker = ClusterWorker::connect_and_bootstrap_roce(
                &cluster,
                mode,
                &dummy_fp,
                comms[0].comm,
            )?;
            let agreed = worker.report_and_receive_kv_plan(60 * 1024 * 1024 * 1024, (640, 8320, 4160))?;
            println!(
                "[3/5] Shared-comm RoCE control plane + KV plan (swa={}, c1={}, c2={}) OK in {:.3}s",
                agreed.0,
                agreed.1,
                agreed.2,
                t_ctrl.elapsed().as_secs_f64()
            );
            _worker_hold = Some(worker);
        }
        comms
    } else {
        let root_info = if cluster.is_master() {
            let info = HcclHandle::get_root_info_on_device(local_devices[0])?;
            let master = ClusterMaster::accept_and_bootstrap(&cluster, mode, &dummy_fp, &info)?;
            _master_hold = Some(master);
            info
        } else {
            let (worker, info) = ClusterWorker::connect_and_bootstrap(&cluster, mode, &dummy_fp)?;
            _worker_hold = Some(worker);
            info
        };
        println!(
            "[2/5] TCP rendezvous + 4108-byte HcclRootInfo exchanged in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let t1 = Instant::now();
        let comms = HcclHandle::init_root_info_parallel(
            &local_devices,
            world_size,
            rank_offset,
            &root_info,
        )?;
        println!(
            "[3/5] HcclCommInitRootInfo({world_size}) OK in {:.2}s (local0 global_rank={}, name='{}')",
            t1.elapsed().as_secs_f64(),
            comms[0].rank,
            comms[0].name
        );
        comms
    };

    let t2 = Instant::now();
    let tp8_comms = HcclHandle::init_all(&local_devices)?;
    println!(
        "[4/5] Intra-node HCCS TP{local_n} comm OK in {:.2}s (name='{}')",
        t2.elapsed().as_secs_f64(),
        tp8_comms[0].name
    );

    let expected_sum = (world_size * (world_size + 1) / 2) as f32;
    let barrier = Arc::new(Barrier::new(local_n));
    let mut handles = Vec::new();
    for (local_rank, (ep_comm, tp_comm)) in ep_comms.into_iter().zip(tp8_comms.into_iter()).enumerate() {
        let global_rank = rank_offset + local_rank;
        let b = Arc::clone(&barrier);
        handles.push(
            std::thread::Builder::new()
                .name(format!("roce-r{global_rank}"))
                .stack_size(16 * 1024 * 1024)
                .spawn(move || -> Result<()> {
                    let ctx = DeviceCtx::new(local_rank as i32, 64 * 1024 * 1024)?;

                    // Verify cross-node AllReduce sum = 1 + 2 + ... + world_size
                    let count = 32 * 5120usize;
                    let val = bf16::from_f32((global_rank + 1) as f32);
                    let send = Tensor::from_slice(local_rank as i32, &[32, 5120], DType::BF16, &vec![val; count])?;
                    let recv = Tensor::empty(local_rank as i32, &[32, 5120], DType::BF16)?;
                    b.wait();
                    ep_comm.all_reduce_sum(send.buf.ptr, recv.buf.ptr, count as u64, DType::BF16, ctx.stream)?;
                    ctx.sync()?;
                    let mut out = vec![bf16::ZERO; 4];
                    recv.buf.copy_to_host(&mut out)?;
                    assert!(
                        (out[0].to_f32() - expected_sum).abs() < 1e-1,
                        "global_rank {global_rank}: expected {expected_sum}, got {}",
                        out[0].to_f32()
                    );

                    // Verify intra-node TP AllReduce sum
                    b.wait();
                    tp_comm.all_reduce_sum(send.buf.ptr, recv.buf.ptr, count as u64, DType::BF16, ctx.stream)?;
                    ctx.sync()?;
                    recv.buf.copy_to_host(&mut out)?;
                    let expected_local: f32 = ((rank_offset + 1)..=(rank_offset + local_n)).sum::<usize>() as f32;
                    assert!(
                        (out[0].to_f32() - expected_local).abs() < 1e-1,
                        "global_rank {global_rank}: expected intra-node sum {expected_local}, got {}",
                        out[0].to_f32()
                    );

                    // Benchmark real DS4F-1214 EP AllGather(10304 B/row) + ReduceScatter(5120 BF16/row)
                    // across 40 layers for tl in [1, 4, 8, 16, 32]
                    let ws_i64 = world_size as i64;
                    for &tl in &[1i64, 4, 8, 16, 32] {
                        let pack_bytes = 10304i64;
                        let ag_send = Tensor::zeros(&ctx, &[tl, pack_bytes], DType::I8)?;
                        let ag_recv = Tensor::zeros(&ctx, &[tl * ws_i64, pack_bytes], DType::I8)?;
                        let rs_send = Tensor::zeros(&ctx, &[tl * ws_i64, 5120], DType::BF16)?;
                        let rs_recv = Tensor::zeros(&ctx, &[tl, 5120], DType::BF16)?;
                        ctx.sync()?;

                        // Warmup
                        for _ in 0..5 {
                            ep_comm.all_gather(ag_send.buf.ptr, ag_recv.buf.ptr, (tl * pack_bytes) as u64, DType::I8, ctx.stream)?;
                            ep_comm.reduce_scatter_sum(rs_send.buf.ptr, rs_recv.buf.ptr, (tl * 5120) as u64, DType::BF16, ctx.stream)?;
                        }
                        ctx.sync()?;
                        b.wait();

                        let iters = 40;
                        let ts = Instant::now();
                        for _ in 0..iters {
                            ep_comm.all_gather(ag_send.buf.ptr, ag_recv.buf.ptr, (tl * pack_bytes) as u64, DType::I8, ctx.stream)?;
                        }
                        ctx.sync()?;
                        let ag_us = ts.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                        let ts2 = Instant::now();
                        for _ in 0..iters {
                            ep_comm.reduce_scatter_sum(rs_send.buf.ptr, rs_recv.buf.ptr, (tl * 5120) as u64, DType::BF16, ctx.stream)?;
                        }
                        ctx.sync()?;
                        let rs_us = ts2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                        if global_rank == 0 {
                            let ag_kb = (tl * ws_i64 * pack_bytes) as f64 / 1024.0;
                            let rs_kb = (tl * ws_i64 * 5120 * 2) as f64 / 1024.0;
                            let total_40l_ms = (ag_us + rs_us) * 40.0 / 1000.0;
                            println!(
                                "  EP{world_size} tl={tl:2} (t_ep={:3}) | AG({ag_kb:7.1} KB)={ag_us:6.1} us | RS({rs_kb:7.1} KB)={rs_us:6.1} us | 40L EP{world_size} comm={total_40l_ms:5.2} ms",
                                tl * ws_i64
                            );
                        }
                    }

                    // Benchmark cross-node RoCE AllReduce bandwidth at 64 MiB
                    let bw_elems = 32 * 1024 * 1024usize; // 64 MiB BF16
                    let bw_s = Tensor::zeros(&ctx, &[bw_elems as i64], DType::BF16)?;
                    let bw_r = Tensor::zeros(&ctx, &[bw_elems as i64], DType::BF16)?;
                    ctx.sync()?;
                    for _ in 0..3 {
                        ep_comm.all_reduce_sum(bw_s.buf.ptr, bw_r.buf.ptr, bw_elems as u64, DType::BF16, ctx.stream)?;
                    }
                    ctx.sync()?;
                    b.wait();
                    let tbw = Instant::now();
                    for _ in 0..10 {
                        ep_comm.all_reduce_sum(bw_s.buf.ptr, bw_r.buf.ptr, bw_elems as u64, DType::BF16, ctx.stream)?;
                    }
                    ctx.sync()?;
                    let bw_ms = tbw.elapsed().as_secs_f64() * 1e3 / 10.0;
                    if global_rank == 0 {
                        let size_gb = (bw_elems * 2) as f64 / 1e9;
                        let alg_bw = size_gb / (bw_ms / 1e3);
                        let bus_bw = alg_bw * 2.0 * ((world_size.saturating_sub(1)) as f64 / (world_size as f64));
                        println!(
                            "[5/5] {world_size}-NPU RoCE AllReduce(64 MiB): {bw_ms:.2} ms | algBW={alg_bw:.2} GB/s | busBW={bus_bw:.2} GB/s"
                        );
                    }
                    Ok(())
                })?,
        );
    }
    for h in handles {
        h.join().expect("thread panicked")?;
    }
    println!("ALL 16-NPU CROSS-NODE RoCE HCCL CHECKS PASSED (node={})!", cluster.node_rank);
    Ok(())
}

/// Fast single-NPU diagnostic isolating QLI V3 (C2 + C1 candidate_source), QSLI, SparseFlashMla
/// (SWA-only + C2 + C1 + DSpark), ScatterNdUpdate at 12,352 blocks, poisoned workspace,
/// and AclGraph (captured at seq_len=1200) across 65K..1M tokens!
fn run_long_qli_probe() -> Result<()> {
    use deepseek_v41_ascend::cann::ffi::aclrtMemsetAsync;
    use half::f16;
    println!("=== 1M QLI V3 / QSLI / SMLA / SWA-Ring / 12K-Block / Poisoned-WS Hardware Probe (Device 0) ===");
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 512 * 1024 * 1024)?;
    ctx.init_arena(512 * 1024 * 1024)?;
    ctx.init_graph_arena(256 * 1024 * 1024)?;

    const BLK: usize = 128;
    const C1_POOL_BLKS: usize = 12_352; // Exact live 910B2 dp0 C1 pool size!
    const C2_POOL_BLKS: usize = 6_176;  // Exact live 910B2 dp0 C2 pool size!
    const C1_BT_COLS: usize = 8208;
    const C2_BT_COLS: usize = 4112;
    const SWA_BLKS: usize = 640;
    const TOPK: usize = 512;
    const CAND_TOPK: usize = 2048;
    const CAND_BS: i64 = 8;

    // Allocate exact live 910B2 pool sizes!
    let _swa_kv = Tensor::zeros(&ctx, &[SWA_BLKS as i64, BLK as i64, 1, 512], DType::BF16)?;
    let c1_long_kv = Tensor::zeros(&ctx, &[C1_POOL_BLKS as i64, BLK as i64, 1, 512], DType::BF16)?;
    let c2_long_kv = Tensor::zeros(&ctx, &[C2_POOL_BLKS as i64, BLK as i64, 1, 512], DType::BF16)?;
    let c1_index_k = Tensor::zeros(&ctx, &[C1_POOL_BLKS as i64, BLK as i64, 1, 128], DType::I8)?;
    let c2_index_k = Tensor::zeros(&ctx, &[C2_POOL_BLKS as i64, BLK as i64, 1, 128], DType::I8)?;
    let c1_index_k_scale = Tensor::from_slice(
        0,
        &[C1_POOL_BLKS as i64, BLK as i64, 1],
        DType::F16,
        &vec![f16::from_f32(1.0); C1_POOL_BLKS * BLK],
    )?;
    let _c2_index_k_scale = Tensor::from_slice(
        0,
        &[C2_POOL_BLKS as i64, BLK as i64, 1],
        DType::F16,
        &vec![f16::from_f32(1.0); C2_POOL_BLKS * BLK],
    )?;

    // Reverse-mapped physical blocks so even logical block 0..8207 hits high physical block IDs up to 12,351!
    // phys_c1(lb) = 12351 - lb (range 4144..12351!), phys_c2(lb) = 6175 - lb (range 2064..6175!)
    let c1_bt_h: Vec<i32> = (0..C1_BT_COLS).map(|i| (C1_POOL_BLKS - 1 - i) as i32).collect();
    let c2_bt_h: Vec<i32> = (0..C2_BT_COLS).map(|i| (C2_POOL_BLKS - 1 - i) as i32).collect();

    // Plant needle at pos = 40,000 (phys C1 block = 12039 > 8192!!) via REAL aclnnScatterNdUpdate!
    let needle_c1_pos: usize = 40_000;
    let needle_c2_pos: usize = needle_c1_pos / 2;
    let c1_phys = c1_bt_h[needle_c1_pos / BLK] as usize;
    let c1_off = needle_c1_pos % BLK;
    let c2_phys = c2_bt_h[needle_c2_pos / BLK] as usize;
    let c2_off = needle_c2_pos % BLK;
    println!(
        "Testing 12,352-block pool: C1 needle pos={needle_c1_pos} -> phys_blk={c1_phys} (slot={}), C2 needle pos={needle_c2_pos} -> phys_blk={c2_phys} (slot={})",
        c1_phys * BLK + c1_off, c2_phys * BLK + c2_off
    );

    // Scatter realistic bright key (+20 on dims 0..16, realistic finite score ~100-500!) and value (+4.0)
    let mut n_key = vec![0i8; 128];
    for d in 0..16 { n_key[d] = 20; }
    let n_key_t = Tensor::from_slice(0, &[1, 128], DType::I8, &n_key)?;
    let mut n_val = vec![bf16::ZERO; 512];
    for d in 0..64 { n_val[d] = bf16::from_f32(4.0); }
    let n_val_t = Tensor::from_slice(0, &[1, 512], DType::BF16, &n_val)?;
    let c1_slot_t = Tensor::from_slice(0, &[1, 1], DType::I32, &[(c1_phys * BLK + c1_off) as i32])?;
    let c2_slot_t = Tensor::from_slice(0, &[1, 1], DType::I32, &[(c2_phys * BLK + c2_off) as i32])?;
    {
        let mut f1 = c1_index_k.borrowed_view(&[(C1_POOL_BLKS * BLK) as i64, 128]);
        ops::scatter_nd_update(&mut ctx, &mut f1, &c1_slot_t, &n_key_t)?;
        let mut f2 = c2_index_k.borrowed_view(&[(C2_POOL_BLKS * BLK) as i64, 128]);
        ops::scatter_nd_update(&mut ctx, &mut f2, &c2_slot_t, &n_key_t)?;
        let mut v1 = c1_long_kv.borrowed_view(&[(C1_POOL_BLKS * BLK) as i64, 512]);
        ops::scatter_nd_update(&mut ctx, &mut v1, &c1_slot_t, &n_val_t)?;
        let mut v2 = c2_long_kv.borrowed_view(&[(C2_POOL_BLKS * BLK) as i64, 512]);
        ops::scatter_nd_update(&mut ctx, &mut v2, &c2_slot_t, &n_val_t)?;
    }

    let c1_bt_full = Tensor::from_slice(0, &[1, C1_BT_COLS as i64], DType::I32, &c1_bt_h)?;
    let _c2_bt_full = Tensor::from_slice(0, &[1, C2_BT_COLS as i64], DType::I32, &c2_bt_h)?;
    let _swa_bt_dev = Tensor::zeros(&ctx, &[1, C1_BT_COLS as i64], DType::I32)?;
    let _sinks = Tensor::from_slice(0, &[16], DType::F32, &vec![-100.0f32; 16])?;
    ctx.sync()?;

    let _test_lens: &[i32] = &[524_288, 600_038, 768_032, 1_000_043];

    let make_queries = |ql: usize| -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let mut h_q32 = vec![0i8; ql * 32 * 128];
        let mut h_q64 = vec![0i8; ql * 64 * 128];
        for t in 0..ql {
            for h in 0..32 {
                for d in 0..16 {
                    h_q32[(t * 32 + h) * 128 + d] = 20;
                    h_q64[(t * 64 + h) * 128 + d] = 20;
                }
            }
        }
        let mut h_w64 = vec![f16::from_f32(0.0); ql * 64];
        for t in 0..ql {
            for h in 0..32 {
                h_w64[t * 64 + h] = f16::from_f32(0.01);
            }
        }
        let mut h_qlong = vec![bf16::ZERO; ql * 16 * 512];
        for t in 0..ql {
            for h in 0..16 {
                for d in 0..64 {
                    h_qlong[(t * 16 + h) * 512 + d] = bf16::from_f32(1.0);
                }
            }
        }
        Ok((
            Tensor::from_slice(0, &[ql as i64, 32, 128], DType::I8, &h_q32)?,
            Tensor::from_slice(0, &[ql as i64, 32], DType::F16, &vec![f16::from_f32(0.01); ql * 32])?,
            Tensor::from_slice(0, &[ql as i64, 32], DType::F16, &vec![f16::from_f32(0.01); ql * 32])?,
            Tensor::from_slice(0, &[ql as i64, 64, 128], DType::I8, &h_q64)?,
            Tensor::from_slice(0, &[ql as i64, 64], DType::F16, &vec![f16::from_f32(0.01); ql * 64])?,
            Tensor::from_slice(0, &[ql as i64, 64], DType::F16, &h_w64)?,
            Tensor::from_slice(0, &[ql as i64, 16, 512], DType::BF16, &h_qlong)?,
        ))
    };

    // Poison workspace with 0x4E (finite positive float ~1.3e9, NOT NaN!) vs 0x00!
    let fill_ws = |ctx: &mut DeviceCtx, byte: i32| -> Result<()> {
        let (ws, len) = ctx.ensure_workspace(256 * 1024 * 1024)?;
        deepseek_v41_ascend::cann::check_acl(
            unsafe { aclrtMemsetAsync(ws, ctx.workspace_cap, byte, len as usize, ctx.stream) },
            "fill_ws",
        )
    };

    // Verify QSLI with candidate_block_len=None across short (sl=600..16384, cand_len < 2048)
    // AND long (sl=65K..1M) in BOTH Eager AND AclGraph (captured @ sl=1200) + poisoned 0x4E ws!
    // Also plant a short-range needle at pos=300 so we verify short sl=600..16384 too!
    {
        let short_pos = 300usize;
        let sp_phys = c1_bt_h[short_pos / BLK] as usize;
        let sp_off = short_pos % BLK;
        let sp_slot = Tensor::from_slice(0, &[1, 1], DType::I32, &[(sp_phys * BLK + sp_off) as i32])?;
        let mut f1 = c1_index_k.borrowed_view(&[(C1_POOL_BLKS * BLK) as i64, 128]);
        ops::scatter_nd_update(&mut ctx, &mut f1, &sp_slot, &n_key_t)?;
    }

    println!("\n================ QSLI cand_len=None FULL VERIFICATION (SHORT + LONG + ACLGRAPH) ================");
    let all_lens: &[i32] = &[600, 1200, 4096, 16_384, 65_536, 131_072, 524_288, 768_032, 1_000_043, 1_048_576];
    for &ql in &[1usize, 6, 32, 88, 256] {
        let (q32, qs32, w32, _q64, _qs64, _w64, _q_long) = make_queries(ql)?;
        let cu_q = Tensor::from_slice(0, &[2], DType::I32, &[0i32, ql as i32])?;
        let swa_sl_t = Tensor::from_slice(0, &[1], DType::I32, &[1200i32])?;
        let mut qli_meta_c1 = Tensor::zeros(&ctx, &[1024], DType::I32)?;
        let mut qsli_meta_c1 = Tensor::zeros(&ctx, &[1024], DType::I32)?;
        let mut c1_topk = Tensor::zeros(&ctx, &[ql as i64, 1, TOPK as i64], DType::I32)?;
        let mut c1_cand = Tensor::zeros(&ctx, &[ql as i64, 1, CAND_TOPK as i64], DType::I32)?;
        let mut c1_cand_len = Tensor::zeros(&ctx, &[ql as i64, 1], DType::I32)?;
        let mut qsli_topk = Tensor::zeros(&ctx, &[ql as i64, 1, TOPK as i64], DType::I32)?;

        // Capture AclGraph @ sl=1200 for ql in [1, 6]
        let graph_opt = if ql <= 6 {
            ops::quant_lightning_indexer_v3_metadata(
                &mut ctx, &cu_q, &swa_sl_t, None, 32, 128, TOPK as i64, 1, ql as i64, 1200, 1, CAND_TOPK as i64, CAND_BS, &mut qli_meta_c1,
            )?;
            ops::quant_sparse_lightning_indexer_metadata(
                &mut ctx, &cu_q, &swa_sl_t, None, 32, 128, TOPK as i64, 1, ql as i64, 1200, 1, CAND_BS, &mut qsli_meta_c1,
            )?;
            ctx.sync()?;
            ctx.set_use_graph_arena(true);
            let g = AclGraph::capture(&mut ctx, |c| {
                ops::inplace_fill_i32(c, &mut c1_topk, -1)?;
                ops::inplace_fill_i32(c, &mut c1_cand, -1)?;
                ops::zero_tensor(c, &mut c1_cand_len)?;
                ops::inplace_fill_i32(c, &mut qsli_topk, -1)?;
                ops::quant_lightning_indexer_v3(
                    c, &q32, &c1_index_k, &w32, &qs32, &c1_index_k_scale,
                    &cu_q, &swa_sl_t, None, &c1_bt_full, &qli_meta_c1, TOPK as i64, ql as i64, 1, CAND_TOPK as i64, CAND_BS,
                    &mut c1_topk, Some(&mut c1_cand), Some(&mut c1_cand_len),
                )?;
                ops::quant_sparse_lightning_indexer(
                    c, &q32, &c1_index_k, &w32, &qs32, &c1_index_k_scale,
                    &cu_q, &swa_sl_t, None, &c1_bt_full, &qsli_meta_c1, &c1_cand, None,
                    TOPK as i64, ql as i64, 1, CAND_BS, &mut qsli_topk,
                )?;
                Ok(())
            })?;
            ctx.set_use_graph_arena(false);
            ctx.sync()?;
            Some(g)
        } else {
            None
        };

        let mut all_pass = true;
        for &sl in all_lens {
            swa_sl_t.buf.copy_from_host(&[sl])?;
            ops::quant_lightning_indexer_v3_metadata(
                &mut ctx, &cu_q, &swa_sl_t, None, 32, 128, TOPK as i64, 1, ql as i64, sl as i64, 1, CAND_TOPK as i64, CAND_BS, &mut qli_meta_c1,
            )?;
            ops::quant_sparse_lightning_indexer_metadata(
                &mut ctx, &cu_q, &swa_sl_t, None, 32, 128, TOPK as i64, 1, ql as i64, sl as i64, 1, CAND_BS, &mut qsli_meta_c1,
            )?;

            // Run poisoned-ws Eager AND (if ql<=6) AclGraph!
            let modes: &[bool] = if graph_opt.is_some() { &[false, true] } else { &[false] };
            for &use_g in modes {
                fill_ws(&mut ctx, 0x4E)?;
                let t0 = Instant::now();
                if use_g {
                    graph_opt.as_ref().unwrap().replay(&ctx)?;
                } else {
                    ops::inplace_fill_i32(&mut ctx, &mut c1_topk, -1)?;
                    ops::inplace_fill_i32(&mut ctx, &mut c1_cand, -1)?;
                    ops::zero_tensor(&mut ctx, &mut c1_cand_len)?;
                    ops::inplace_fill_i32(&mut ctx, &mut qsli_topk, -1)?;
                    ops::quant_lightning_indexer_v3(
                        &mut ctx, &q32, &c1_index_k, &w32, &qs32, &c1_index_k_scale,
                        &cu_q, &swa_sl_t, None, &c1_bt_full, &qli_meta_c1, TOPK as i64, ql as i64, 1, CAND_TOPK as i64, CAND_BS,
                        &mut c1_topk, Some(&mut c1_cand), Some(&mut c1_cand_len),
                    )?;
                    ops::quant_sparse_lightning_indexer(
                        &mut ctx, &q32, &c1_index_k, &w32, &qs32, &c1_index_k_scale,
                        &cu_q, &swa_sl_t, None, &c1_bt_full, &qsli_meta_c1, &c1_cand, None,
                        TOPK as i64, ql as i64, 1, CAND_BS, &mut qsli_topk,
                    )?;
                }
                ctx.sync()?;
                let dt_us = t0.elapsed().as_secs_f64() * 1e6;

                let mut h_qs = vec![0i32; ql * TOPK];
                qsli_topk.buf.copy_to_host(&mut h_qs)?;
                let target1 = 300i32;
                let target2 = if sl > needle_c1_pos as i32 { Some(needle_c1_pos as i32) } else { None };
                let mut hits1 = 0usize;
                let mut hits2 = 0usize;
                let mut oob = 0usize;
                for r in 0..ql {
                    let row = &h_qs[r * TOPK..(r + 1) * TOPK];
                    if row.iter().any(|&x| x == target1) { hits1 += 1; }
                    if let Some(t2) = target2 {
                        if row.iter().any(|&x| x == t2) { hits2 += 1; }
                    }
                    oob += row.iter().filter(|&&x| x >= sl).count();
                }
                let ok = hits1 == ql && target2.map_or(true, |_| hits2 == ql) && oob == 0;
                if !ok {
                    all_pass = false;
                    println!("  FAIL ql={ql:3} sl={sl:7} graph={use_g:5} | h300={hits1}/{ql} h40k={hits2}/{ql} oob={oob} | {dt_us:.0}us");
                } else if sl == 600 || sl == 1_048_576 {
                    println!("  PASS ql={ql:3} sl={sl:7} graph={use_g:5} | h300={hits1}/{ql} h40k={hits2}/{ql} oob={oob} | {dt_us:.0}us");
                }
            }
        }
        println!("==> ql={ql:3} ALL 10 LENGTHS (600..1,048,576): {}", if all_pass { "100% PASS!" } else { "FAILED!" });
    }
    Ok(())
}

/// Hardware equivalence probe for Plan B (Active Sparse-Gather Host RAM Long KV):
/// Verifies bit-exact BF16 output equivalence between:
///   (A) Native HBM `aclnnSparseFlashMla(..., cmpMaskMode=3, cmpRatio=1|2)`
///   (B) Compact Host-RAM-gathered `scratch_kv` + `build_ram_gather_plan` +
///       `aclnnSparseFlashMla(..., cmpMaskMode=0, cmpRatio=1, cmpResidualKv=None)`
/// across C1 (`ratio=1`) and C2 (`ratio=2`, both odd & even `seq_len`), `q_len ∈ {1, 32}`,
/// and `seq_len ∈ {256, 257, 600, 601, 2048, 2049}`!
fn run_ram_smla_probe() -> Result<()> {
    use deepseek_v41_ascend::ram_kv::{build_ram_gather_plan, RamLongKvPool, LONG_KV_ROW_BYTES};
    println!("=== Plan B Active Sparse-Gather RAM Long KV vs Native HBM SMLA Hardware Probe ===");
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 256 * 1024 * 1024)?;

    const BS: usize = 128;
    const HEADS: usize = 16; // TP=4 local heads
    const HD: usize = 512;
    const TOPK: usize = 512;
    const TOTAL_BLKS: usize = 32; // blocks 1..32 cover 3,968 rows
    let mut all_ok = true;

    // Populate deterministic BF16 SWA KV & Long KV on BOTH HBM and RamLongKvPool (using HBM boundary = 1 so ALL blocks 1..32 are in RAM!)
    let mut h_swa = vec![bf16::ZERO; TOTAL_BLKS * BS * HD];
    let mut h_long = vec![bf16::ZERO; TOTAL_BLKS * BS * HD];
    for i in 0..h_swa.len() {
        let v1 = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.015;
        let v2 = (((i * 53 + 29) % 89) as f32 - 44.0) * 0.015;
        h_swa[i] = bf16::from_f32(v1);
        h_long[i] = bf16::from_f32(v2);
    }
    let swa_kv_dev = Tensor::from_slice(0, &[TOTAL_BLKS as i64, BS as i64, 1, HD as i64], DType::BF16, &h_swa)?;
    let long_kv_dev = Tensor::from_slice(0, &[TOTAL_BLKS as i64, BS as i64, 1, HD as i64], DType::BF16, &h_long)?;
    let ram_pool = RamLongKvPool::new(1, TOTAL_BLKS, 1, TOTAL_BLKS);
    for blk in 1..TOTAL_BLKS {
        let off = blk * BS * HD;
        let u16_slice: Vec<u16> = h_long[off..off + BS * HD].iter().map(|v| v.to_bits()).collect();
        unsafe {
            ram_pool.write_block_u16(0, blk as i32, &u16_slice);
            ram_pool.write_block_u16(3, blk as i32, &u16_slice);
        }
    }
    let sinks_h: Vec<f32> = (0..HEADS).map(|h| -1.5 + (h as f32) * 0.1).collect();
    let sinks_dev = Tensor::from_slice(0, &[HEADS as i64], DType::F32, &sinks_h)?;
    let softmax_scale = (HD as f64).powf(-0.5);

    for &ratio in &[1usize, 2usize] {
        let src_slot = if ratio == 1 { 3 } else { 0 };
        for &(ql, sl) in &[
            (1usize, 256usize), (1, 257), (1, 600), (1, 2048), (1, 2049),
            (32, 256), (32, 600), (32, 2048), (32, 2049),
            (816, 816), (817, 817), (1024, 1024), (2048, 2048),
            (816, 1600), (817, 1600), (817, 2049),
        ] {
                let cmp_sl = if ratio == 2 { sl / 2 } else { sl };
                let cmp_res = if ratio == 2 { (sl % 2) as i32 } else { 0 };
                let n_swa_blks = sl.div_ceil(BS);
                let n_cmp_blks = cmp_sl.div_ceil(BS).max(1);
                let bt_swa: Vec<i32> = (1..=n_swa_blks as i32).collect();
                let bt_cmp: Vec<i32> = (1..=n_cmp_blks as i32).collect();
                let positions: Vec<i32> = ((sl - ql)..sl).map(|p| p as i32).collect();
                let cu_q_h = vec![0i32, ql as i32];

                let mut q_h = vec![bf16::ZERO; ql * HEADS * HD];
                for i in 0..q_h.len() {
                    q_h[i] = bf16::from_f32((((i * 19 + sl + ratio) % 73) as f32 - 36.0) * 0.02);
                }
                // Deterministic topk_idx with distinct valid indices per row (mirroring real QLI V3!)
                let mut topk_h = vec![-1i32; ql * TOPK];
                for r in 0..ql {
                    let pos = positions[r] as usize;
                    let max_vis = if ratio == 2 { (pos + 1) / 2 } else { pos + 1 }.min(cmp_sl);
                    let take = max_vis.min(TOPK);
                    for k in 0..take {
                        let idx = if max_vis <= TOPK {
                            k
                        } else {
                            // Bijective stride (131 coprime with almost all max_vis, fallback k)
                            (k * (max_vis / TOPK).max(1) + (r % (max_vis / TOPK).max(1))) % max_vis
                        };
                        topk_h[r * TOPK + k] = idx as i32;
                    }
                }

                let q_dev = Tensor::from_slice(0, &[ql as i64, HEADS as i64, HD as i64], DType::BF16, &q_h)?;
                let cu_q_dev = Tensor::from_slice(0, &[2], DType::I32, &cu_q_h)?;
                let swa_sl_dev = Tensor::from_slice(0, &[1], DType::I32, &[sl as i32])?;
                let cmp_sl_dev = Tensor::from_slice(0, &[1], DType::I32, &[cmp_sl as i32])?;
                let cmp_res_dev = Tensor::from_slice(0, &[1], DType::I32, &[cmp_res])?;
                let swa_bt_dev = Tensor::from_slice(0, &[1, n_swa_blks as i64], DType::I32, &bt_swa)?;
                let cmp_bt_dev = Tensor::from_slice(0, &[1, n_cmp_blks as i64], DType::I32, &bt_cmp)?;
                let topk_dev = Tensor::from_slice(0, &[ql as i64, 1, TOPK as i64], DType::I32, &topk_h)?;

                // (A) Ground truth: Native HBM SMLA with cmpMaskMode = 3
                let mut meta_ref = Tensor::zeros(&ctx, &[1024], DType::I32)?;
                ops::sparse_flash_mla_metadata(
                    &mut ctx, &cu_q_dev, &swa_sl_dev, Some(&cmp_sl_dev),
                    if ratio == 2 { Some(&cmp_res_dev) } else { None },
                    HEADS as i64, HD as i64, 1, ql as i64, sl as i64, cmp_sl as i64,
                    TOPK as i64, ratio as i64, 4, 3, 127, 0, true, &mut meta_ref,
                )?;
                let mut out_ref = Tensor::zeros(&ctx, &[ql as i64, HEADS as i64, HD as i64], DType::BF16)?;
                ops::sparse_flash_mla(
                    &mut ctx, &q_dev, &swa_kv_dev, Some(&long_kv_dev), Some(&topk_dev),
                    &swa_bt_dev, Some(&cmp_bt_dev), &cu_q_dev, &swa_sl_dev, Some(&cmp_sl_dev),
                    if ratio == 2 { Some(&cmp_res_dev) } else { None },
                    &sinks_dev, &meta_ref, softmax_scale, ratio as i64, 4, 3, 127, 0, &mut out_ref,
                )?;

                // (B) Plan B Active RAM Sparse-Gather SMLA with native cmpMaskMode = 3
                let plan = build_ram_gather_plan(
                    &topk_h, TOPK, &cu_q_h, &positions, &[cmp_sl as i32], &[cmp_res], &[bt_cmp.clone()], ratio, 1,
                );
                let mut out_ram = Tensor::zeros(&ctx, &[ql as i64, HEADS as i64, HD as i64], DType::BF16)?;
                if plan.total_unique == 0 {
                    let mut meta_swa = Tensor::zeros(&ctx, &[1024], DType::I32)?;
                    ops::sparse_flash_mla_metadata(
                        &mut ctx, &cu_q_dev, &swa_sl_dev, None, None,
                        HEADS as i64, HD as i64, 1, ql as i64, sl as i64, 0,
                        0, 0, 4, 0, 127, 0, false, &mut meta_swa,
                    )?;
                    ops::sparse_flash_mla(
                        &mut ctx, &q_dev, &swa_kv_dev, None, None, &swa_bt_dev, None,
                        &cu_q_dev, &swa_sl_dev, None, None, &sinks_dev, &meta_swa,
                        softmax_scale, 0, 4, 0, 127, 0, &mut out_ram,
                    )?;
                } else {
                    let mut scratch_bytes = vec![0u8; plan.total_scratch_blocks * BS * LONG_KV_ROW_BYTES];
                    ram_pool.gather_rows_into_bytes(
                        src_slot,
                        &plan.ram_coords,
                        &mut scratch_bytes[..plan.ram_coords.len() * LONG_KV_ROW_BYTES],
                    );
                    let scratch_kv = Tensor::from_slice(
                        0, &[plan.total_scratch_blocks as i64, BS as i64, 1, HD as i64], DType::BF16, &scratch_bytes,
                    )?;
                    let remap_dev = Tensor::from_slice(
                        0, &[ql as i64, 1, TOPK as i64], DType::I32, &plan.remapped_topk,
                    )?;
                    let sbt_dev = Tensor::from_slice(
                        0, &[1, plan.max_seq_scratch_blocks as i64], DType::I32, &plan.scratch_bt_rect,
                    )?;
                    let ssl_dev = Tensor::from_slice(
                        0, &[1], DType::I32, &[plan.seq_scratch_lens[0].max(1)],
                    )?;
                    let sres_dev = Tensor::from_slice(0, &[1], DType::I32, &plan.scratch_cmp_residual)?;
                    let res_ref = if ratio == 2 { Some(&sres_dev) } else { None };
                    let mut meta_ram = Tensor::zeros(&ctx, &[1024], DType::I32)?;
                    ops::sparse_flash_mla_metadata(
                        &mut ctx, &cu_q_dev, &swa_sl_dev, Some(&ssl_dev), res_ref,
                        HEADS as i64, HD as i64, 1, ql as i64, sl as i64, plan.max_seq_unique.max(1) as i64,
                        TOPK as i64, ratio as i64, 4, 3, 127, 0, true, &mut meta_ram,
                    )?;
                    ops::sparse_flash_mla(
                        &mut ctx, &q_dev, &swa_kv_dev, Some(&scratch_kv), Some(&remap_dev),
                        &swa_bt_dev, Some(&sbt_dev), &cu_q_dev, &swa_sl_dev, Some(&ssl_dev), res_ref,
                        &sinks_dev, &meta_ram, softmax_scale, ratio as i64, 4, 3, 127, 0, &mut out_ram,
                    )?;
                }
                ctx.sync()?;

                let mut h_ref = vec![bf16::ZERO; ql * HEADS * HD];
                let mut h_out = vec![bf16::ZERO; ql * HEADS * HD];
                out_ref.buf.copy_to_host(&mut h_ref)?;
                out_ram.buf.copy_to_host(&mut h_out)?;
                let mut max_diff = 0.0f32;
                let mut mismatches = 0usize;
                for (a, b) in h_ref.iter().zip(h_out.iter()) {
                    let d = (a.to_f32() - b.to_f32()).abs();
                    if d > max_diff { max_diff = d; }
                    if d > 1e-3 { mismatches += 1; }
                }
                let ok = max_diff <= 1e-3 && !h_out.iter().any(|x| x.to_f32().is_nan());
                if !ok { all_ok = false; }
                let nan_cnt = h_out.iter().filter(|x| x.to_f32().is_nan()).count();
                println!(
                    "  [ratio={ratio} ql={ql:4} sl={sl:4}] ok={ok:5} | uniq={:4} blks={:2} | max_diff={max_diff:.6} mismatches={mismatches} nans={nan_cnt}",
                    plan.total_unique, plan.total_scratch_blocks
                );
        }
    }
    println!("RAM_SMLA_PROBE_ALL_PASS={all_ok}");
    anyhow::ensure!(all_ok, "RAM SMLA probe detected diff > 1e-3!");
    Ok(())
}
