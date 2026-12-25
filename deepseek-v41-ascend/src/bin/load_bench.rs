use anyhow::Result;
use deepseek_v41_ascend::cann::{AclRuntime, DeviceCtx};
use deepseek_v41_ascend::config::{ModelConfig, ParallelPlan};
use deepseek_v41_ascend::engram::{EngramHasher, EngramTables, ENGRAM_OUT_DIM, ENGRAM_ROWS_PER_TOK};
use deepseek_v41_ascend::safetensors::SafeTensorsStore;
use deepseek_v41_ascend::weights::load_rank_weights;
use half::bf16;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/data/models/DeepSeek-V4.1-Flash-1017-w4a8".to_string());
    let mode_str = args.get(2).map(|s| s.as_str()).unwrap_or("throughput");
    let load_mtp = args.get(3).map(|s| s != "nomtp").unwrap_or(true);
    let only_rank0 = args.get(4).map(|s| s == "rank0").unwrap_or(false);
    let mode = ParallelPlan::from_str_name(mode_str)?;

    println!("=== Pure-Rust DeepSeek-V4.1-Flash {}x910B1 Weight Loader Bench ===", mode.local_world_size());
    println!("model_dir = {model_dir}");
    println!(
        "mode      = {} (DP={} / TP={} / EP={} / DSparkEP={}), load_mtp={load_mtp}",
        mode.name(),
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
        mode.dspark_ep_size()
    );

    // 1. Config + Engram Hasher + Shared-RAM Engram Tables
    let t0 = Instant::now();
    let cfg = Arc::new(ModelConfig::load(&model_dir)?);
    println!(
        "[1/4] Config loaded: {} layers, hidden={}, experts={}, vocab={}",
        cfg.text_config.num_hidden_layers,
        cfg.text_config.hidden_size,
        cfg.text_config.n_routed_experts,
        cfg.text_config.vocab_size
    );

    let t_hash = Instant::now();
    let hasher = EngramHasher::build(&model_dir, &cfg.text_config, cfg.image_token_id)?;
    println!(
        "[2/4] EngramHasher built in {:.2}s: compressed_vocab={} (expected {}), pad_id={}, L1 prime[0]={}, L14 prime[0]={}",
        t_hash.elapsed().as_secs_f64(),
        hasher.compressed_vocab_size,
        cfg.text_config.engram_compressed_vocab_size,
        hasher.pad_id,
        hasher.primes[0][0],
        hasher.primes[1][0],
    );
    anyhow::ensure!(
        hasher.compressed_vocab_size == cfg.text_config.engram_compressed_vocab_size,
        "Engram compressed_vocab_size mismatch: got {} expected {}",
        hasher.compressed_vocab_size,
        cfg.text_config.engram_compressed_vocab_size
    );

    let t_eng = Instant::now();
    let engram_tables = Arc::new(EngramTables::open(&model_dir, cfg.text_config.hidden_size)?);
    let mut rows = vec![[0usize; ENGRAM_ROWS_PER_TOK]; 32];
    for i in 0..32 {
        let cur = hasher.compress_token(100 + i as i32);
        hasher.hash_one(0, cur, [hasher.pad_id, hasher.pad_id, hasher.pad_id], &mut rows[i]);
    }
    let mut out_bf16 = vec![bf16::ZERO; 32 * ENGRAM_OUT_DIM];
    // Warmup + timed batch lookup
    engram_tables.lookup_batch_bf16(0, &rows, &mut out_bf16);
    let t_lut = Instant::now();
    engram_tables.lookup_batch_bf16(0, &rows, &mut out_bf16);
    let lut_us = t_lut.elapsed().as_micros();
    let sum_abs: f32 = out_bf16[..1024].iter().map(|x| x.to_f32().abs()).sum();
    println!(
        "[3/4] EngramTables mmapped (188.8 GiB zero-copy) in {:.3}s | quarot_uniform={} | 32-tok BF16 lookup={lut_us} us (sample sum_abs={sum_abs:.4})",
        t_eng.elapsed().as_secs_f64(),
        engram_tables.quarot_uniform,
    );

    // 2. Init ACL runtime & parallel 8-card weight load!
    let _rt = AclRuntime::init()?;
    let n_dev = AclRuntime::device_count()? as usize;
    let local_n = mode.local_world_size();
    anyhow::ensure!(n_dev >= local_n, "Need {local_n} Ascend NPUs, found {n_dev}");

    let store = Arc::new(SafeTensorsStore::open(&model_dir)?);
    let t_load = Instant::now();

    let n_ranks = if only_rank0 { 1usize } else { local_n };
    let mut handles = Vec::with_capacity(n_ranks);
    for rank in 0..n_ranks {
        let store_c = Arc::clone(&store);
        let cfg_c = Arc::clone(&cfg);
        let eng_c = Arc::clone(&engram_tables);
        let h = std::thread::Builder::new()
            .name(format!("npu-load-{rank}"))
            .stack_size(16 * 1024 * 1024)
            .spawn(move || -> Result<(usize, f64, f64, f64)> {
                let t_r = Instant::now();
                let mut ctx = DeviceCtx::new(rank as i32, 64 * 1024 * 1024)?;
                let (free0, total) = ctx.mem_info()?;
                let weights = load_rank_weights(
                    &store_c,
                    &cfg_c,
                    &eng_c,
                    mode,
                    rank,
                    load_mtp,
                    &mut ctx,
                )?;
                let (free1, _) = ctx.mem_info()?;
                let used_gib = (free0.saturating_sub(free1)) as f64 / (1024.0 * 1024.0 * 1024.0);
                let free_gib = free1 as f64 / (1024.0 * 1024.0 * 1024.0);
                let dt = t_r.elapsed().as_secs_f64();
                let _keep = weights.layers.len();
                let _tot = total;
                Ok((rank, dt, used_gib, free_gib))
            })?;
        handles.push(h);
    }

    let mut results = Vec::with_capacity(8);
    for h in handles {
        results.push(h.join().expect("load thread panicked")?);
    }
    let total_load_s = t_load.elapsed().as_secs_f64();
    let _shards = store.take_all_shards();
    println!("[4/4] ALL 8 NPUs LOADED in {total_load_s:.2}s (total wall {:.2}s):", t0.elapsed().as_secs_f64());
    for (rank, dt, used, free) in &results {
        println!(
            "  NPU {rank}: loaded in {dt:.2}s | weights HBM={used:.2} GiB | FREE HBM={free:.2} GiB"
        );
    }
    println!("=== LOAD BENCH PASSED (ZERO PYTHON) ===");
    Ok(())
}
