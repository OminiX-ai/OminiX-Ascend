//! `glm53-parity-check`: Full 8× Ascend 910B1 live verification & profiling harness for GLM-5.3 (753B):
//!   1. Multi-domain quality verification (English reasoning, Chinese, coding, XML tool calls).
//!   2. Deterministic `MTP K=3 == K=0` byte-exact parity + real MTP acceptance rate & speedup.
//!   3. Long-context (`> 4K / 8K` tokens) DSA + 21-layer IndexShare needle-in-a-haystack verification.
//!   4. Per-phase NPU latency breakdown (`StepProfile`) at `B=1, 8, 32`.

use anyhow::Result;
use glm53_ascend::chat::{ChatRequest, Template, Tokens};
use glm53_ascend::config::{ClusterConfig, ParallelMode};
use glm53_ascend::kv_cache::{PrefixBlockManager, KV_BLOCK_SIZE};
use glm53_ascend::model::{DecodeSeqInput, Glm53Engine, MtpConfig, MtpSeqSpec, PrefillSeqInput};
use glm53_ascend::scheduler::PREFILL_CHUNK_SIZE;
use glm53_ascend::tools::parse_assistant_output;
use serde_json::json;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

struct GenResult {
    tokens: Vec<i32>,
    ttft_ms: f64,
    dec_ms: f64,
    mtp_steps: usize,
    mtp_accepted_total: usize,
    slot_hits: [usize; 4],
}

fn run_greedy_generate_chunked(
    engine: &Glm53Engine,
    bm: &mut PrefixBlockManager,
    prompt_ids: &[i32],
    max_new: usize,
    spec_k: usize,
    eos_ids: &[i32],
    chunk_size: usize,
) -> Result<GenResult> {
    let dp_size = engine.mode.dp_size();
    let (matched, mut bt) = bm.allocate_for_prompt(prompt_ids)?;
    bm.ensure_capacity(&mut bt, prompt_ids.len() + max_new + spec_k + 4)?;

    let t0 = Instant::now();
    let mut pos = matched;
    let mut first_tok = 0i32;
    while pos < prompt_ids.len() {
        let take = (prompt_ids.len() - pos).min(chunk_size);
        let next_token_hint = if pos + take < prompt_ids.len() {
            Some(prompt_ids[pos + take])
        } else {
            None
        };
        let mut dp_in = vec![Vec::new(); dp_size];
        dp_in[0].push(PrefillSeqInput {
            token_ids: prompt_ids[pos..pos + take].to_vec(),
            start_pos: pos,
            block_table: bt.clone(),
            want_hidden: false,
            want_logits: false,
            next_token_hint,
        });
        let outs = engine.prefill(dp_in, spec_k > 0)?;
        first_tok = outs[0][0].greedy_token;
        pos += take;
    }
    let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut generated = Vec::new();
    let mut seq_len = prompt_ids.len();
    if eos_ids.contains(&first_tok) || max_new == 0 {
        bm.free_sequence_blocks(&bt);
        return Ok(GenResult {
            tokens: generated,
            ttft_ms,
            dec_ms: 0.0,
            mtp_steps: 0,
            mtp_accepted_total: 0,
            slot_hits: [0; 4],
        });
    }
    generated.push(first_tok);
    let mut pending = vec![first_tok];

    // Initial MTP draft if spec_k > 0
    if spec_k > 0 {
        let mut dp_specs = vec![Vec::new(); dp_size];
        dp_specs[0].push(MtpSeqSpec {
            prev_batch_idx: 0,
            next_tokens: vec![first_tok],
            mtp_start_pos: seq_len.saturating_sub(1),
            block_table: bt.clone(),
        });
        let drafts = engine.mtp_sync_and_draft(dp_specs, spec_k)?;
        pending.extend_from_slice(&drafts[0][0]);
    }

    let t_dec = Instant::now();
    let mut mtp_steps = 0usize;
    let mut mtp_accepted_total = 0usize;
    let mut slot_hits = [0usize; 4];

    while generated.len() < max_new {
        let q_len = pending.len();
        let mut dp_in = vec![Vec::new(); dp_size];
        dp_in[0].push(DecodeSeqInput {
            token_ids: pending.clone(),
            start_pos: seq_len,
            block_table: bt.clone(),
            want_logits: false,
        });
        let outs = engine.decode_step(dp_in, q_len, spec_k > 0)?;
        let g = &outs[0][0].greedy_tokens;
        let prev_seq_len = seq_len;

        let mut emitted = Vec::new();
        if q_len == 1 {
            emitted.push(g[0]);
        } else {
            let mut n_acc = 0usize;
            for j in 0..(q_len - 1) {
                emitted.push(g[j]);
                if g[j] == pending[j + 1] {
                    if j < 4 {
                        slot_hits[j] += 1;
                    }
                    n_acc += 1;
                } else {
                    break;
                }
            }
            if n_acc == q_len - 1 {
                emitted.push(g[q_len - 1]);
            }
            mtp_steps += 1;
            mtp_accepted_total += emitted.len();
        }
        seq_len += emitted.len();

        let mut stopped = false;
        let mut last_tok = emitted[0];
        for &tok in &emitted {
            if eos_ids.contains(&tok) {
                stopped = true;
                break;
            }
            generated.push(tok);
            last_tok = tok;
            if generated.len() >= max_new {
                break;
            }
        }
        if stopped || generated.len() >= max_new {
            break;
        }

        pending = vec![last_tok];
        if spec_k > 0 {
            let mut dp_specs = vec![Vec::new(); dp_size];
            dp_specs[0].push(MtpSeqSpec {
                prev_batch_idx: 0,
                next_tokens: emitted,
                mtp_start_pos: prev_seq_len,
                block_table: bt.clone(),
            });
            let drafts = engine.mtp_sync_and_draft(dp_specs, spec_k)?;
            pending.extend_from_slice(&drafts[0][0]);
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    bm.free_sequence_blocks(&bt);
    Ok(GenResult {
        tokens: generated,
        ttft_ms,
        dec_ms,
        mtp_steps,
        mtp_accepted_total,
        slot_hits,
    })
}

fn run_greedy_generate(
    engine: &Glm53Engine,
    bm: &mut PrefixBlockManager,
    prompt_ids: &[i32],
    max_new: usize,
    spec_k: usize,
    eos_ids: &[i32],
) -> Result<GenResult> {
    run_greedy_generate_chunked(engine, bm, prompt_ids, max_new, spec_k, eos_ids, PREFILL_CHUNK_SIZE)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = std::env::var("GLM53_MODEL_DIR").unwrap_or_default();
    let mut mode_str = "perf".to_string();
    let mut max_new = 96usize;
    let mut spec_k = 3usize;
    let mut long_ctx_len = 4096usize;
    let mut do_profile = true;
    let mut do_diag = false;
    let mut nnodes_override: Option<usize> = std::env::var("GLM53_NNODES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let mut node_rank: usize = std::env::var("GLM53_NODE_RANK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut master_addr: Option<String> = std::env::var("GLM53_MASTER_ADDR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut connect_timeout_secs: u64 = std::env::var("GLM53_CLUSTER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(300);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_dir = args[i].clone(); }
            "--mode" => { i += 1; mode_str = args[i].clone(); }
            "--max-new" => { i += 1; max_new = args[i].parse()?; }
            "--spec-k" => { i += 1; spec_k = args[i].parse()?; }
            "--long-ctx" => { i += 1; long_ctx_len = args[i].parse()?; }
            "--no-profile" => { do_profile = false; }
            "--diag" => { do_diag = true; }
            "--nnodes" => { i += 1; nnodes_override = Some(args[i].parse()?); }
            "--node-rank" => { i += 1; node_rank = args[i].parse()?; }
            "--master-addr" => { i += 1; master_addr = Some(args[i].clone()); }
            "--connect-timeout-secs" => { i += 1; connect_timeout_secs = args[i].parse()?; }
            other => anyhow::bail!("Unknown arg: {other}"),
        }
        i += 1;
    }

    if model_dir.is_empty() {
        anyhow::bail!("Usage: glm53-parity-check --model <MODEL_DIR> [--mode perf|throughput|cluster-perf|cluster-throughput] [--spec-k 3] [--long-ctx 8192] [--nnodes 1|2] [--node-rank 0|1] [--master-addr HOST:PORT] (or set GLM53_MODEL_DIR)");
    }

    let mode = ParallelMode::from_str_name(&mode_str)?;
    let cluster_cfg = ClusterConfig {
        nnodes: nnodes_override.unwrap_or_else(|| mode.nnodes()),
        node_rank,
        master_addr,
        connect_timeout_secs,
    };
    cluster_cfg.validate_for_mode(mode)?;
    let engine = Glm53Engine::load_with_cluster(&model_dir, mode, spec_k > 0, cluster_cfg.clone())?;
    if !cluster_cfg.is_master() {
        return engine.serve_cluster_worker();
    }
    let template = Template::new().map_err(|e| anyhow::anyhow!(e))?;
    let tokens = Tokens::load(&model_dir, &engine.cfg.eos_ids()).map_err(|e| anyhow::anyhow!(e))?;
    let mut bm = PrefixBlockManager::new(engine.num_kv_blocks);

    if do_diag {
        println!("\n==========================================================================");
        println!("DIAG 1: MTP Alignment & Normalization Sweep (K=3, 128 toks)");
        println!("==========================================================================");
        let req = ChatRequest {
            messages: json!([{"role": "user", "content": "Write a clean Rust function to compute the N-th Fibonacci number iteratively with overflow checking, plus a short explanation."}]),
            tools: None,
            thinking: false,
            effort: None,
            clear_thinking: false,
        };
        let rendered = template.render(&req).map_err(|e| anyhow::anyhow!(e))?;
        let pids = tokens.encode(&rendered.text).map_err(|e| anyhow::anyhow!(e))?;

        // Warmup K=0 & K=3 graphs
        let _ = run_greedy_generate(&engine, &mut bm, &pids, 8, 0, &tokens.eos_ids)?;
        let res_k0 = run_greedy_generate(&engine, &mut bm, &pids, 128, 0, &tokens.eos_ids)?;
        let tps0 = (res_k0.tokens.len().saturating_sub(1)) as f64 / (res_k0.dec_ms / 1e3).max(1e-6);
        println!("  Baseline K=0: {} toks | {tps0:.2} tok/s ({:.2} ms/tok)", res_k0.tokens.len(), res_k0.dec_ms / res_k0.tokens.len().max(1) as f64);

        let variants: &[(&str, MtpConfig)] = &[
            ("base (pre,pre,off=0)", MtpConfig { pos_offset: 0, target_post_norm: false, mtp_post_norm: false, swap_eh: false, zero_pos0_embed: false }),
            ("t_post,m_pre,off=0",   MtpConfig { pos_offset: 0, target_post_norm: true,  mtp_post_norm: false, swap_eh: false, zero_pos0_embed: false }),
            ("t_post,m_post,off=0",  MtpConfig { pos_offset: 0, target_post_norm: true,  mtp_post_norm: true,  swap_eh: false, zero_pos0_embed: false }),
            ("t_post,m_pre,off=0,z0",MtpConfig { pos_offset: 0, target_post_norm: true,  mtp_post_norm: false, swap_eh: false, zero_pos0_embed: true  }),
            ("t_post,m_post,off=0,z0",MtpConfig { pos_offset: 0, target_post_norm: true, mtp_post_norm: true,  swap_eh: false, zero_pos0_embed: true  }),
            ("t_post,m_pre,off=1",   MtpConfig { pos_offset: 1, target_post_norm: true,  mtp_post_norm: false, swap_eh: false, zero_pos0_embed: false }),
            ("t_pre,m_pre,off=1",    MtpConfig { pos_offset: 1, target_post_norm: false, mtp_post_norm: false, swap_eh: false, zero_pos0_embed: false }),
            ("t_pre,m_post,off=0",   MtpConfig { pos_offset: 0, target_post_norm: false, mtp_post_norm: true,  swap_eh: false, zero_pos0_embed: false }),
            ("t_post,m_pre,swap_eh", MtpConfig { pos_offset: 0, target_post_norm: true,  mtp_post_norm: false, swap_eh: true,  zero_pos0_embed: false }),
        ];

        for &(label, cfg) in variants {
            engine.set_mtp_config(cfg)?;
            let _ = run_greedy_generate(&engine, &mut bm, &pids, 8, 3, &tokens.eos_ids)?; // warmup MTP graphs
            let r = run_greedy_generate(&engine, &mut bm, &pids, 128, 3, &tokens.eos_ids)?;
            let tpsm = (r.tokens.len().saturating_sub(1)) as f64 / (r.dec_ms / 1e3).max(1e-6);
            let st = r.mtp_steps.max(1) as f64;
            let mean_acc = r.mtp_accepted_total as f64 / st;
            println!(
                "  [{label:<22}] match={} | dec={tpsm:>5.2} tok/s ({:.2}x) | acc={mean_acc:.2} ({:>2} steps) | d1={:>4.1}% d2={:>4.1}% d3={:>4.1}%",
                r.tokens == res_k0.tokens,
                tpsm / tps0.max(1e-6),
                r.mtp_steps,
                100.0 * r.slot_hits[0] as f64 / st,
                100.0 * r.slot_hits[1] as f64 / st,
                100.0 * r.slot_hits[2] as f64 / st,
            );
        }

        println!("\n==========================================================================");
        println!("DIAG 2: AclGraph == Eager Parity (S=512 & S=4096)");
        println!("==========================================================================");
        engine.set_disable_graph(true)?;
        let res_eager_short = run_greedy_generate(&engine, &mut bm, &pids, 32, 0, &tokens.eos_ids)?;
        engine.set_disable_graph(false)?;
        let res_graph_short = run_greedy_generate(&engine, &mut bm, &pids, 32, 0, &tokens.eos_ids)?;
        println!(
            "  Short (S={}): AclGraph == Eager: {} ({}/32 exact)",
            pids.len(),
            res_eager_short.tokens == res_graph_short.tokens,
            res_eager_short.tokens.iter().zip(&res_graph_short.tokens).filter(|(a, b)| a == b).count()
        );

        let filler_unit = "The quick brown fox jumps over the lazy dog near the quiet mountain river during autumn. ";
        let mut doc = String::with_capacity(14000);
        while doc.len() < 7000 { doc.push_str(filler_unit); }
        doc.push_str("\n[CRITICAL SECRET RECORD]: The launch authorization code for Project Orion is ZETA-9472-OMEGA.\n");
        while doc.len() < 14000 { doc.push_str(filler_unit); }
        let lreq = ChatRequest {
            messages: json!([{"role": "user", "content": format!("Read the document and answer.\n\n{doc}\n\nQuestion: What is the launch authorization code for Project Orion? Reply with ONLY the code.")}]),
            tools: None, thinking: false, effort: None, clear_thinking: false,
        };
        let lpids = tokens.encode(&template.render(&lreq).map_err(|e| anyhow::anyhow!(e))?.text).map_err(|e| anyhow::anyhow!(e))?;
        engine.set_disable_graph(true)?;
        let res_eager_long = run_greedy_generate(&engine, &mut bm, &lpids, 16, 0, &tokens.eos_ids)?;
        engine.set_disable_graph(false)?;
        let res_graph_long = run_greedy_generate(&engine, &mut bm, &lpids, 16, 0, &tokens.eos_ids)?;
        println!(
            "  Long  (S={}): AclGraph == Eager: {} | eager={:?} | graph={:?}",
            lpids.len(),
            res_eager_long.tokens == res_graph_long.tokens,
            tokens.decode(&res_eager_long.tokens).trim(),
            tokens.decode(&res_graph_long.tokens).trim(),
        );

        println!("\n==========================================================================");
        println!("DIAG 3: Warmed-Up AclGraph Steady-State Latency (10-iter avg)");
        println!("==========================================================================");
        let dp_size = engine.mode.dp_size();
        for &(b, q_len, seq_pos) in &[
            (1usize, 1usize, 512usize),
            (1, 4, 512),
            (1, 1, 4096),
            (1, 4, 4096),
            (1, 1, 12288),
            (1, 4, 12288),
            (8, 1, 512),
            (8, 4, 512),
            (32, 1, 512),
            (64, 1, 512),
        ] {
            let n_blks = (seq_pos + q_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            let bt: Vec<i32> = (1..=(n_blks as i32)).collect();
            let mut dp_in = vec![Vec::new(); dp_size];
            for di in 0..dp_size {
                for _ in 0..b {
                    dp_in[di].push(DecodeSeqInput {
                        token_ids: vec![100; q_len],
                        start_pos: seq_pos,
                        block_table: bt.clone(),
                        want_logits: false,
                    });
                }
            }
            // Capture + warmup (2 steps)
            let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            let t0 = Instant::now();
            let iters = 10usize;
            for _ in 0..iters {
                let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let agg_tps = (b * dp_size * q_len) as f64 / (avg_ms / 1e3);
            println!("  AclGraph B={b:>2}/DP (S={seq_pos:>5}, q={q_len}): {avg_ms:>6.2} ms/step | max_agg={agg_tps:>7.1} tok/s");
        }

        println!("\n==========================================================================");
        println!("DIAG 4: Real MoE Activation Dynamic Range (All 75 MoE Layers, FP16 Safety)");
        println!("==========================================================================");
        let (_, mut bt_p) = bm.allocate_for_prompt(&pids)?;
        bm.ensure_capacity(&mut bt_p, pids.len() + 16)?;
        let mut dp_pf = vec![Vec::new(); dp_size];
        dp_pf[0].push(PrefillSeqInput {
            token_ids: pids.clone(), start_pos: 0, block_table: bt_p.clone(), want_hidden: false, want_logits: false, next_token_hint: None,
        });
        let pf_out = engine.prefill(dp_pf, false)?;
        let mut dp_probe = vec![Vec::new(); dp_size];
        dp_probe[0].push(DecodeSeqInput {
            token_ids: vec![pf_out[0][0].greedy_token], start_pos: pids.len(), block_table: bt_p.clone(), want_logits: false,
        });
        let amax = engine.probe_moe_amax(dp_probe, 1)?;
        bm.free_sequence_blocks(&bt_p);
        println!(
            "  MoE 75-layer amax: exp_x={:.2} | gmm1_out={:.2} | sw_out={:.2} | gmm2_out={:.2} (FP16 max = 65504.0)",
            amax.exp_x_max, amax.gmm1_max, amax.sw_out_max, amax.gmm2_max
        );
        return Ok(());
    }

    println!("\n==========================================================================");
    println!("TEST 1: Real Multi-Domain Generation & Reasoning / Tool-Call Quality");
    println!("==========================================================================");
    let prompts: Vec<(&str, ChatRequest)> = vec![
        (
            "Math + Reasoning",
            ChatRequest {
                messages: json!([{"role": "user", "content": "What is 37 * 43? Show your final answer clearly."}]),
                tools: None,
                thinking: true,
                effort: Some(json!("low")),
                clear_thinking: false,
            },
        ),
        (
            "Chinese + Coding",
            ChatRequest {
                messages: json!([{"role": "user", "content": "用Python写一个快速排序函数，并简要说明时间复杂度。"}]),
                tools: None,
                thinking: false,
                effort: None,
                clear_thinking: false,
            },
        ),
        (
            "XML Tool Call",
            ChatRequest {
                messages: json!([{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}]),
                tools: Some(json!([{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                            },
                            "required": ["city"]
                        }
                    }
                }])),
                thinking: false,
                effort: None,
                clear_thinking: false,
            },
        ),
    ];

    for (name, req) in &prompts {
        let rendered = template.render(req).map_err(|e| anyhow::anyhow!(e))?;
        let pids = tokens.encode(&rendered.text).map_err(|e| anyhow::anyhow!(e))?;
        let res = run_greedy_generate(&engine, &mut bm, &pids, max_new, 0, &tokens.eos_ids)?;
        let (gen, ttft, dec_ms) = (res.tokens, res.ttft_ms, res.dec_ms);
        let raw = tokens.decode(&gen);
        let parsed = parse_assistant_output(&raw, rendered.started_in_think);
        let tps = if gen.len() > 1 && dec_ms > 0.0 {
            (gen.len() - 1) as f64 / (dec_ms / 1e3)
        } else {
            0.0
        };
        println!("\n--- [{name}] prompt_toks={} gen_toks={} ttft={ttft:.1}ms dec={tps:.1} tok/s ---", pids.len(), gen.len());
        if let Some(ref r) = parsed.reasoning_content {
            let preview: String = r.chars().take(180).collect();
            println!("  <think>: {preview}...");
        }
        println!("  content: {}", parsed.content.chars().take(280).collect::<String>());
        if !parsed.tool_calls.is_empty() {
            println!("  tool_calls: {:?}", parsed.tool_calls);
        }
    }

    if spec_k > 0 && engine.mtp_enabled {
        engine.warmup_graphs(spec_k)?;
        println!("\n==========================================================================");
        println!("TEST 2: Deterministic MTP K={spec_k} == K=0 Parity & Acceptance Rate");
        println!("==========================================================================");
        let req = ChatRequest {
            messages: json!([{"role": "user", "content": "Write a clean Rust function to compute the N-th Fibonacci number iteratively with overflow checking, plus a short explanation."}]),
            tools: None,
            thinking: false,
            effort: None,
            clear_thinking: false,
        };
        let rendered = template.render(&req).map_err(|e| anyhow::anyhow!(e))?;
        let pids = tokens.encode(&rendered.text).map_err(|e| anyhow::anyhow!(e))?;

        let r0 = run_greedy_generate(&engine, &mut bm, &pids, 128, 0, &tokens.eos_ids)?;
        let r0_b = run_greedy_generate(&engine, &mut bm, &pids, 128, 0, &tokens.eos_ids)?;
        println!("  K=0 repeat determinism (k0_a == k0_b): {}", r0.tokens == r0_b.tokens);
        let (gen_k0, ttft0, dec0) = (r0.tokens, r0.ttft_ms, r0.dec_ms);
        let tps0 = (gen_k0.len().saturating_sub(1)) as f64 / (dec0 / 1e3).max(1e-6);
        println!(
            "  K=0: {} toks | TTFT={ttft0:.1}ms | Decode={tps0:.2} tok/s ({:.2} ms/tok)",
            gen_k0.len(),
            dec0 / gen_k0.len().max(1) as f64
        );

        let k_list: Vec<usize> = if spec_k == 3 { vec![3, 4] } else { vec![spec_k] };
        for &kv in &k_list {
            engine.warmup_graphs(kv)?;
            let rm = run_greedy_generate(&engine, &mut bm, &pids, 128, kv, &tokens.eos_ids)?;
            let exact_match = gen_k0 == rm.tokens;
            let tpsm = (rm.tokens.len().saturating_sub(1)) as f64 / (rm.dec_ms / 1e3).max(1e-6);
            let st = rm.mtp_steps.max(1) as f64;
            let mean_acc = rm.mtp_accepted_total as f64 / st;
            println!(
                "  K={kv}: {} toks | TTFT={:.1}ms | Decode={tpsm:.2} tok/s | mean_accept={mean_acc:.2} ({} steps, d1={:.1}% d2={:.1}% d3={:.1}% d4={:.1}%) | speedup={:.2}x | exact={exact_match}",
                rm.tokens.len(),
                rm.ttft_ms,
                rm.mtp_steps,
                100.0 * rm.slot_hits[0] as f64 / st,
                100.0 * rm.slot_hits[1] as f64 / st,
                100.0 * rm.slot_hits[2] as f64 / st,
                100.0 * rm.slot_hits[3] as f64 / st,
                tpsm / tps0.max(1e-6)
            );
            if !exact_match {
                let first_diff = gen_k0.iter().zip(&rm.tokens).position(|(a, b)| a != b).unwrap_or(gen_k0.len().min(rm.tokens.len()));
                println!("  WARNING: first diff at token {first_diff}: k0={:?} vs km={:?}", gen_k0.get(first_diff), rm.tokens.get(first_diff));
            }
        }
    }

    if long_ctx_len > 2048 {
        println!("\n==========================================================================");
        println!("TEST 3: Long-Context DSA + 21-Layer IndexShare Needle Recall (500 / 1500 / 3000 / ~{long_ctx_len} toks)");
        println!("==========================================================================");
        let filler_unit = "The quick brown fox jumps over the lazy dog near the quiet mountain river during autumn. ";
        for &(target_toks, csize) in &[
            (1000usize, 1024usize),
            (4096, 1024),
            (long_ctx_len, 1024),
            (long_ctx_len * 2, 1024),
        ] {
            let target_chars = target_toks * 4;
            let mut doc = String::with_capacity(target_chars + 512);
            let half = target_chars / 2;
            while doc.len() < half {
                doc.push_str(filler_unit);
            }
            doc.push_str("\n[CRITICAL SECRET RECORD]: The launch authorization code for Project Orion is ZETA-9472-OMEGA.\n");
            while doc.len() < target_chars {
                doc.push_str(filler_unit);
            }
            let req = ChatRequest {
                messages: json!([{
                    "role": "user",
                    "content": format!("Read the document below carefully and answer the question at the end.\n\n{doc}\n\nQuestion: What is the exact launch authorization code for Project Orion? Reply with ONLY the code.")
                }]),
                tools: None,
                thinking: false,
                effort: None,
                clear_thinking: false,
            };
            let rendered = template.render(&req).map_err(|e| anyhow::anyhow!(e))?;
            let pids = tokens.encode(&rendered.text).map_err(|e| anyhow::anyhow!(e))?;
            let rl = run_greedy_generate_chunked(&engine, &mut bm, &pids, 32, 0, &tokens.eos_ids, csize)?;
            let (gen, ttft, dec_ms) = (rl.tokens, rl.ttft_ms, rl.dec_ms);
            let ans = tokens.decode(&gen);
            let hit = ans.contains("ZETA-9472-OMEGA");
            let dec_tps = (gen.len().saturating_sub(1)) as f64 / (dec_ms / 1e3).max(1e-6);
            println!(
                "  [S={:>4} chunk={:>4}] TTFT={ttft:>6.1}ms ({:>5.0} tok/s) | dec={dec_tps:>4.1} tok/s | PASS={hit:<5} | answer={:?}",
                pids.len(),
                csize,
                pids.len() as f64 / (ttft / 1e3).max(1e-6),
                ans.trim()
            );
        }
    }

    if do_profile {
        println!("\n==========================================================================");
        println!("TEST 4: Warmed-Up AclGraph Steady-State Latency (10-iter avg)");
        println!("==========================================================================");
        let dp_size = engine.mode.dp_size();
        for &(b, q_len, seq_pos) in &[
            (1usize, 1usize, 512usize),
            (1, 4, 512),
            (1, 5, 512),
            (1, 1, 4096),
            (1, 4, 4096),
            (1, 1, 12288),
            (1, 4, 12288),
            (8, 1, 512),
            (8, 4, 512),
            (16, 1, 512),
            (16, 4, 512),
            (32, 1, 512),
            (64, 1, 512),
        ] {
            let n_blks = (seq_pos + q_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            let bt: Vec<i32> = (1..=(n_blks as i32)).collect();
            let mut dp_in = vec![Vec::new(); dp_size];
            for di in 0..dp_size {
                for _ in 0..b {
                    dp_in[di].push(DecodeSeqInput {
                        token_ids: vec![100; q_len],
                        start_pos: seq_pos,
                        block_table: bt.clone(),
                        want_logits: false,
                    });
                }
            }
            let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            let t0 = Instant::now();
            let iters = 10usize;
            for _ in 0..iters {
                let _ = engine.decode_step(dp_in.clone(), q_len, false)?;
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let agg_tps = (b * dp_size * q_len) as f64 / (avg_ms / 1e3);
            println!("  AclGraph B={b:>2}/DP (C={:>3}, S={seq_pos:>5}, q={q_len}): {avg_ms:>6.2} ms/step | max_agg={agg_tps:>7.1} tok/s", b * dp_size);
        }
    }

    let _ = KV_BLOCK_SIZE;
    println!("\nGLM-5.3 PARITY CHECK COMPLETE.");
    Ok(())
}
