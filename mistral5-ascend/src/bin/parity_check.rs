//! Mistral 5 Flash Real-Weight Parity & Generation Benchmark CLI on Huawei Ascend 910B.
//!
//! Usage:
//!   mistral5-parity-check --model-dir /data/models/NemoChonk-Flash-422B-A24B-Preview \
//!     --devices 0,1,2,3,4,5,6,7 --max-tokens 64 --mtp

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use mistral5_ascend::cluster::ClusterConfig;
use mistral5_ascend::model::Mistral5Engine;
use mistral5_ascend::tekken::{ChatMessage, Mistral5Chat};

#[derive(Parser, Debug)]
#[command(name = "mistral5-parity-check")]
struct Args {
    #[arg(long, default_value = "/data/models/NemoChonk-Flash-422B-A24B-Preview")]
    model_dir: PathBuf,
    #[arg(long)]
    devices: Option<String>,
    #[arg(long)]
    max_blocks: Option<usize>,
    #[arg(long, default_value = "Explain why the sky is blue in two concise sentences.")]
    prompt: String,
    #[arg(long)]
    raw_ids: Option<String>,
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    #[arg(long, default_value_t = false)]
    mtp: bool,
    #[arg(long, default_value_t = false)]
    tap_blocks: bool,
    #[arg(long, default_value_t = false)]
    no_vision: bool,
    #[arg(long, default_value_t = false)]
    warmup: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    let devices_override = args.devices.as_ref().map(|s| {
        s.split(',').filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<i32>().expect("bad device id"))
            .collect::<Vec<_>>()
    });

    let mut cluster = ClusterConfig::from_env_with_overrides(devices_override, args.max_blocks, args.mtp)?;
    if args.no_vision { cluster.load_vision = false; }
    let tpl = Mistral5Chat::from_dir(&args.model_dir)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let prompt_ids: Vec<i32> = if let Some(raw) = &args.raw_ids {
        raw.split(',').filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<i32>().expect("bad token id"))
            .collect()
    } else {
        tpl.encode_chat_prompt(&[ChatMessage::text("user", &args.prompt)], &[], None).0
    };
    println!("Prompt ({} tokens): {:?}", prompt_ids.len(), &prompt_ids[..prompt_ids.len().min(24)]);

    let engine = Mistral5Engine::load(&args.model_dir, cluster)?;

    if args.tap_blocks {
        let step = engine.forward_step(1, &prompt_ids, &[prompt_ids.len() - 1], false, false, true)?;
        println!("=== Block Hidden State Taps (last prompt token, first 8 BF16->F32 values) ===");
        for (bi, vals) in &step.taps {
            println!("  block {:2}: {:?}", bi, &vals[..vals.len().min(8)]);
        }
        let t0 = step.argmax_tokens[0];
        println!("  argmax token_id = {t0} ({:?})", tpl.decode(&[t0], false));
        return Ok(());
    }

    let eos_ids = vec![2i32]; // Tekken </s> = 2
    if args.warmup {
        let _ = engine.generate_greedy(99, &prompt_ids, 4, &eos_ids, args.mtp)?;
        let _ = engine.free_seq(99);
    }
    let stats = engine.generate_greedy(1, &prompt_ids, args.max_tokens, &eos_ids, args.mtp)?;
    let n_gen = stats.generated.len();
    let dec_toks = n_gen.saturating_sub(1);
    let prefill_tps = prompt_ids.len() as f64 / stats.prefill_s.max(1e-9);
    let decode_tps = if stats.decode_s > 0.0 { dec_toks as f64 / stats.decode_s } else { 0.0 };

    println!("\n=== Mistral 5 Flash Ascend 910B Generation Result ===");
    println!("Token IDs ({n_gen}): {:?}", stats.generated);
    println!("Decoded text:\n{}", tpl.decode(&stats.generated, false));
    println!(
        "Perf: prefill {} tok in {:.3}s ({:.1} tok/s) | decode {} tok in {:.3}s ({:.2} tok/s)",
        prompt_ids.len(), stats.prefill_s, prefill_tps, dec_toks, stats.decode_s, decode_tps
    );
    if args.mtp && stats.drafted > 0 {
        println!(
            "MTP-3: verify_steps={} drafted={} accepted={} ({:.1}% accept, {:.2} tok/step)",
            stats.verify_steps, stats.drafted, stats.accepted,
            100.0 * stats.accepted as f64 / stats.drafted as f64,
            dec_toks as f64 / stats.verify_steps.max(1) as f64
        );
    }
    Ok(())
}
