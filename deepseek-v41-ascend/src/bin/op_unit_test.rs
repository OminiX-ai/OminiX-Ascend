use anyhow::Result;
use deepseek_v41_ascend::cann::{ops, AclGraph, AclRuntime, DType, DeviceCtx, Tensor};
use half::bf16;

fn main() -> Result<()> {
    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(0, 64 * 1024 * 1024)?;
    ctx.init_graph_arena(64 * 1024 * 1024)?;

    let e_local = 48i64;
    let h = 5120i64;
    let inter = 2304i64;
    let n13 = 2 * inter;
    let t_ep = 16i64;
    let num_pairs = t_ep * 6; // 96

    let w13_nz = Tensor::from_slice(0, &[e_local, h, inter], DType::I8, &vec![0x11i8; (e_local * h * inter) as usize])?.to_fractal_nz(&mut ctx, DType::I8)?;
    let w13_sc = Tensor::from_slice(0, &[e_local, n13], DType::I64, &vec![0.001f32.to_bits() as i64; (e_local * n13) as usize])?;
    let w13_b = Tensor::from_slice(0, &[e_local, n13], DType::F32, &vec![0.0f32; (e_local * n13) as usize])?;
    let w2_nz = Tensor::from_slice(0, &[e_local, inter, h / 2], DType::I8, &vec![0x11i8; (e_local * inter * (h / 2)) as usize])?.to_fractal_nz(&mut ctx, DType::I8)?;
    let w2_sc = Tensor::from_slice(0, &[e_local, 1, h], DType::I64, &vec![0.001f32.to_bits() as i64; (e_local * h) as usize])?;
    let w2_b = Tensor::from_slice(0, &[e_local, h], DType::F32, &vec![0.0f32; (e_local * h) as usize])?;

    let x_i8 = Tensor::from_slice(0, &[t_ep, h], DType::I8, &vec![16i8; (t_ep * h) as usize])?;
    let x_sc = Tensor::from_slice(0, &[t_ep], DType::F32, &vec![0.1f32; t_ep as usize])?;
    // Case 1: ALL non-local experts (eids = 100..106) -> expert_tokens = ALL ZEROS!
    let topk_zero = Tensor::from_slice(0, &[t_ep, 6], DType::I32, &vec![100i32; num_pairs as usize])?;
    let mw_zero = Tensor::from_slice(0, &[t_ep, 6], DType::BF16, &vec![bf16::ZERO; num_pairs as usize])?;
    // Case 2: Mixed local & non-local experts
    let topk_mix_h: Vec<i32> = (0..num_pairs as usize).map(|i| ((i * 19) % 384) as i32).collect();
    let mw_mix_h: Vec<bf16> = topk_mix_h.iter().map(|&e| if e < 48 { bf16::from_f32(0.25) } else { bf16::ZERO }).collect();
    let topk_mix = Tensor::from_slice(0, &[t_ep, 6], DType::I32, &topk_mix_h)?;
    let mw_mix = Tensor::from_slice(0, &[t_ep, 6], DType::BF16, &mw_mix_h)?;

    let topk_buf = Tensor::from_slice(0, &[t_ep, 6], DType::I32, &topk_mix_h)?;
    let mw_buf = Tensor::from_slice(0, &[t_ep, 6], DType::BF16, &mw_mix_h)?;
    let mut out = Tensor::empty(0, &[t_ep, h], DType::BF16)?;

    let run_body = |ctx: &mut DeviceCtx, topk_b: &Tensor, mw_b: &Tensor, out_b: &mut Tensor| -> Result<()> {
        ctx.set_use_graph_arena(true);
        ctx.arena_reset_to(0);
        let mut exp_x = ctx.arena_alloc(&[num_pairs, h], DType::I8)?;
        let mut exp_idx = ctx.arena_alloc(&[num_pairs], DType::I32)?;
        let mut exp_toks = ctx.arena_alloc(&[e_local], DType::I64)?;
        let mut exp_sc = ctx.arena_alloc(&[num_pairs], DType::F32)?;
        ops::moe_init_routing_v3(ctx, &x_i8, topk_b, Some(&x_sc), num_pairs, 384, 1, -1, [0, 48], &mut exp_x, &mut exp_idx, &mut exp_toks, Some(&mut exp_sc))?;
        let mut mid_i8 = ctx.arena_alloc(&[num_pairs, inter], DType::I8)?;
        let mut mid_sc = ctx.arena_alloc(&[num_pairs], DType::F32)?;
        ops::grouped_matmul_swiglu_quant_w4a8_nz(ctx, &exp_x, &w13_nz, &w13_sc, &w13_b, &exp_sc, &exp_toks, 1, &mut mid_i8, &mut mid_sc)?;
        let mut gmm2 = ctx.arena_alloc(&[num_pairs, h], DType::BF16)?;
        ops::grouped_matmul_w4a8_nz(ctx, &mid_i8, &w2_nz, &w2_sc, &w2_b, &mid_sc, &exp_toks, 1, &mut gmm2)?;
        ops::moe_token_unpermute(ctx, &gmm2, &exp_idx, Some(mw_b), out_b)?;
        ctx.set_use_graph_arena(false);
        Ok(())
    };

    // Warmup + capture AclGraph!
    run_body(&mut ctx, &topk_buf, &mw_buf, &mut out)?;
    ctx.sync()?;
    let graph = AclGraph::capture(&mut ctx, |c| run_body(c, &topk_buf, &mw_buf, &mut out))?;
    println!("AclGraph captured cleanly!");

    // Replay 1: mixed experts
    graph.replay(&mut ctx)?;
    ctx.sync()?;
    let mut o1 = vec![bf16::ZERO; (t_ep * h) as usize];
    out.buf.copy_to_host(&mut o1)?;
    let nans1 = o1.iter().filter(|v| v.to_f32().is_nan() || v.to_f32().is_infinite()).count();
    let max1 = o1.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
    println!("Replay 1 (mixed):    nans={nans1}, max_abs={max1:.6}");

    // Replay 2: ALL ZERO local experts!
    topk_buf.buf.copy_from_host(&vec![100i32; num_pairs as usize])?;
    mw_buf.buf.copy_from_host(&vec![bf16::ZERO; num_pairs as usize])?;
    graph.replay(&mut ctx)?;
    ctx.sync()?;
    let mut o2 = vec![bf16::ZERO; (t_ep * h) as usize];
    out.buf.copy_to_host(&mut o2)?;
    let nans2 = o2.iter().filter(|v| v.to_f32().is_nan() || v.to_f32().is_infinite()).count();
    let max2 = o2.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
    println!("Replay 2 (all-zero): nans={nans2}, max_abs={max2:.6}");

    // Replay 3: back to mixed
    topk_buf.buf.copy_from_host(&topk_mix_h)?;
    mw_buf.buf.copy_from_host(&mw_mix_h)?;
    graph.replay(&mut ctx)?;
    ctx.sync()?;
    let mut o3 = vec![bf16::ZERO; (t_ep * h) as usize];
    out.buf.copy_to_host(&mut o3)?;
    let eq = o1 == o3;
    println!("Replay 3 (mixed again): exact_match_replay1={eq}");
    let _ = (&topk_zero, &mw_zero, &topk_mix, &mw_mix);
    Ok(())
}
