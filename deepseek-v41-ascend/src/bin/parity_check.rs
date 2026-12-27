use anyhow::Result;
use deepseek_v41_ascend::chat::{ChatRequest, Detok, Template, ThinkSplit, Tokens};
use deepseek_v41_ascend::config::{ClusterConfig, ParallelPlan};
use deepseek_v41_ascend::dspark::DsparkProposeBatch;
use deepseek_v41_ascend::kv_cache::{PrefixBlockManager, KV_BLOCK_SIZE};
use deepseek_v41_ascend::model::{DeepSeekV41Engine, StepBatch};
use serde::Deserialize;
use std::time::Instant;

#[derive(Deserialize)]
#[allow(dead_code)]
struct GoldenLogprobItem {
    token: String,
    logprob: f32,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct GoldenLogprobStep {
    token: String,
    logprob: f32,
    top_logprobs: Vec<GoldenLogprobItem>,
}

#[derive(Deserialize)]
struct GoldenMessage {
    content: Option<String>,
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct GoldenUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
}

#[derive(Deserialize)]
struct GoldenCase {
    name: String,
    prompt: String,
    effort: String,
    max_tokens: usize,
    message: GoldenMessage,
    usage: GoldenUsage,
    logprobs_first8: Vec<GoldenLogprobStep>,
}

fn resolve_golden_ref_path(explicit: Option<&str>) -> Result<std::path::PathBuf> {
    if let Some(p) = explicit {
        let pb = std::path::PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
        anyhow::bail!("Golden reference file not found: {}", pb.display());
    }
    if let Ok(env_p) = std::env::var("DSV41_GOLDEN_REF") {
        let pb = std::path::PathBuf::from(&env_p);
        if pb.exists() {
            return Ok(pb);
        }
        anyhow::bail!("DSV41_GOLDEN_REF file not found: {}", pb.display());
    }
    let candidates = [
        "assets/golden_vllm_ref.json",
        "deepseek-v41-ascend/assets/golden_vllm_ref.json",
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/golden_vllm_ref.json"),
        "/data/gaac/golden_vllm_ref.json",
    ];
    for c in candidates {
        let pb = std::path::PathBuf::from(c);
        if pb.exists() {
            return Ok(pb);
        }
    }
    anyhow::bail!(
        "Could not locate golden_vllm_ref.json (checked assets/ and CARGO_MANIFEST_DIR). \
         Pass path as arg 3 or set DSV41_GOLDEN_REF=/path/to/golden_vllm_ref.json."
    )
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .cloned()
        .or_else(|| std::env::var("DSV41_MODEL_DIR").ok())
        .unwrap_or_else(|| "/data/models/DeepSeek-V4.1-Flash-1017-w4a8".to_string());
    let mode_str = args.get(2).map(|s| s.as_str()).unwrap_or("perf");
    let arg3 = args.get(3).map(|s| s.as_str());
    let spec_k: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mode = ParallelPlan::from_str_name(mode_str)?;
    let cluster = ClusterConfig::from_env(mode)?;

    if arg3 == Some("--diag") {
        return run_diag(&model_dir, mode);
    }
    if arg3 == Some("--byte-exact") {
        return run_byte_exact_suite(&model_dir, mode, cluster);
    }
    if arg3 == Some("--tbo-bench") {
        return run_tbo_bench(&model_dir, mode);
    }

    let load_mtp = spec_k > 0;
    let engine = DeepSeekV41Engine::load_with_cluster(&model_dir, mode, load_mtp, Some(64), 16, cluster.clone())?;
    if !cluster.is_master() {
        return engine.serve_cluster_worker();
    }

    let golden_path = resolve_golden_ref_path(arg3)?;

    let cases: Vec<GoldenCase> = serde_json::from_str(&std::fs::read_to_string(&golden_path)?)?;
    let template = Template::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let tokens = Tokens::load(&model_dir).map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("=== Pure-Rust DeepSeek-V4.1-Flash Ascend 910B1 Golden Parity Check ===");
    println!(
        "mode={} (DP={} TP={} EP={} DSparkEP={}, nnodes={} local_npus={}) | spec_k={spec_k} | {} golden cases",
        mode.name(),
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
        mode.dspark_ep_size(),
        cluster.nnodes,
        mode.local_world_size(),
        cases.len()
    );
    if load_mtp {
        engine.warmup_dspark_graphs(&[(1, spec_k)])?;
    }
    let mut blk_mgr = PrefixBlockManager::new_3pool(
        engine.num_swa_blocks,
        engine.num_c1_blocks,
        engine.num_c2_blocks,
    );

    let mut passed = 0usize;
    for (ci, c) in cases.iter().enumerate() {
        let thinking = c.effort != "none";
        let effort_val = if thinking {
            Some(serde_json::Value::String(c.effort.clone()))
        } else {
            None
        };
        let msgs = serde_json::json!([{"role": "user", "content": c.prompt}]);
        let rendered = template
            .render(&ChatRequest {
                messages: msgs,
                tools: None,
                thinking,
                effort: effort_val,
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let prompt_ids = tokens.encode(&rendered.text).map_err(|e| anyhow::anyhow!("{e}"))?;

        println!(
            "\n--- Case [{}/{}] '{}' (effort={}, prompt_tokens={} vs ref={}) ---",
            ci + 1,
            cases.len(),
            c.name,
            c.effort,
            prompt_ids.len(),
            c.usage.prompt_tokens
        );

        let max_total_len = prompt_ids.len() + c.max_tokens + spec_k + 8;
        let need_swa = (max_total_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let need_c2 = ((max_total_len / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
        let mut swa_bt = Vec::with_capacity(need_swa);
        let mut c1_bt = Vec::with_capacity(need_swa);
        let mut c2_bt = Vec::with_capacity(need_c2);
        for _ in 0..need_swa {
            swa_bt.push(blk_mgr.alloc_swa_block()?);
            c1_bt.push(blk_mgr.alloc_c1_block()?);
        }
        for _ in 0..need_c2 {
            c2_bt.push(blk_mgr.alloc_c2_block()?);
        }

        // Prefill step
        let mut all_ids = prompt_ids.clone();
        let mut lookbacks = Vec::with_capacity(prompt_ids.len());
        for i in 0..prompt_ids.len() {
            lookbacks.push([
                if i >= 3 { prompt_ids[i - 3] } else { -1 },
                if i >= 2 { prompt_ids[i - 2] } else { -1 },
                if i >= 1 { prompt_ids[i - 1] } else { -1 },
            ]);
        }
        let positions: Vec<i32> = (0..prompt_ids.len() as i32).collect();

        let prefill_batch = StepBatch {
            token_ids: prompt_ids.clone(),
            positions,
            lookbacks,
            seq_slots: vec![ci],
            cu_seqlens_q: vec![0, prompt_ids.len() as i32],
            seq_lens: vec![prompt_ids.len() as i32],
            swa_block_tables: vec![swa_bt.clone()],
            c1_block_tables: vec![c1_bt.clone()],
            c2_block_tables: vec![c2_bt.clone()],
            logit_token_indices: vec![prompt_ids.len() - 1],
            return_top_logprobs: 5,
            return_full_logits: false,
            is_dummy: false,
            vision_row_indices: Vec::new(),
            vision_embeds_bf16: Vec::new(),
        };
        let mut dp_batches = vec![prefill_batch];
        while dp_batches.len() < mode.dp_size() {
            dp_batches.push(StepBatch::dummy());
        }

        let t_prefill = Instant::now();
        let out0 = engine.forward_step(dp_batches)?;
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut gen_ids = Vec::new();
        let mut step_top_lps: Vec<Vec<(i32, f32)>> = Vec::new();
        let mut next_tok = out0[0].greedy_tokens[0];
        if !out0[0].top_logprobs.is_empty() {
            step_top_lps.push(out0[0].top_logprobs[0].clone());
        }
        gen_ids.push(next_tok);
        all_ids.push(next_tok);

        let t_dec = Instant::now();
        let mut spec_steps = 0usize;
        let mut spec_accepted_total = 0usize;
        if spec_k == 0 {
            while gen_ids.len() < c.max_tokens && next_tok != tokens.eos {
                let pos = (all_ids.len() - 1) as i32;
                let n = all_ids.len() - 1;
                let lb = [
                    if n >= 3 { all_ids[n - 3] } else { -1 },
                    if n >= 2 { all_ids[n - 2] } else { -1 },
                    if n >= 1 { all_ids[n - 1] } else { -1 },
                ];
                let dec_batch = StepBatch {
                    token_ids: vec![next_tok],
                    positions: vec![pos],
                    lookbacks: vec![lb],
                    seq_slots: vec![ci],
                    cu_seqlens_q: vec![0, 1],
                    seq_lens: vec![all_ids.len() as i32],
                    swa_block_tables: vec![swa_bt.clone()],
                    c1_block_tables: vec![c1_bt.clone()],
                    c2_block_tables: vec![c2_bt.clone()],
                    logit_token_indices: vec![0],
                    return_top_logprobs: if gen_ids.len() < 8 { 5 } else { 0 },
                    return_full_logits: false,
                    is_dummy: false,
                    vision_row_indices: Vec::new(),
                    vision_embeds_bf16: Vec::new(),
                };
                let mut dp_b = vec![dec_batch];
                while dp_b.len() < mode.dp_size() {
                    dp_b.push(StepBatch::dummy());
                }
                let out = engine.forward_step(dp_b)?;
                next_tok = out[0].greedy_tokens[0];
                if !out[0].top_logprobs.is_empty() {
                    step_top_lps.push(out[0].top_logprobs[0].clone());
                }
                gen_ids.push(next_tok);
                all_ids.push(next_tok);
            }
        } else {
            // DSpark 3-layer parallel block MTP speculative decode + exact lossless greedy verify!
            // Initial draft right after prefill (prefill already populated dspark_kv[0..3] inline)
            let mut draft_toks: Vec<i32> = if gen_ids.len() < c.max_tokens && next_tok != tokens.eos {
                let prop = DsparkProposeBatch {
                    commit_ctx: false,
                    ctx_positions: Vec::new(),
                    ctx_swa_slots: Vec::new(),
                    c2_carry_commits: Vec::new(),
                    k_draft: spec_k,
                    anchor_tokens: vec![next_tok],
                    anchor_positions: vec![(all_ids.len() - 1) as i32],
                    swa_block_tables: vec![swa_bt.clone()],
                    is_dummy: false,
                };
                let mut dp_p = vec![prop];
                while dp_p.len() < mode.dp_size() {
                    dp_p.push(DsparkProposeBatch::dummy(spec_k));
                }
                engine.dspark_propose(dp_p)?[0][0].clone()
            } else {
                Vec::new()
            };

            while gen_ids.len() < c.max_tokens && next_tok != tokens.eos {
                let start_pos = all_ids.len() - 1; // position of `next_tok` (anchor)
                let q_len = 1 + spec_k;
                let mut cand_ids = Vec::with_capacity(q_len);
                cand_ids.push(next_tok);
                cand_ids.extend_from_slice(&draft_toks);

                // Build lookbacks for `[anchor, draft_0, ..., draft_{K-1}]`
                let mut positions = Vec::with_capacity(q_len);
                let mut lookbacks = Vec::with_capacity(q_len);
                for j in 0..q_len {
                    let pos = start_pos + j;
                    positions.push(pos as i32);
                    let get_tok = |p: isize| -> i32 {
                        if p < 0 {
                            -1
                        } else if (p as usize) < start_pos {
                            all_ids[p as usize]
                        } else {
                            cand_ids[(p as usize) - start_pos]
                        }
                    };
                    lookbacks.push([
                        get_tok(pos as isize - 3),
                        get_tok(pos as isize - 2),
                        get_tok(pos as isize - 1),
                    ]);
                }

                let verify_batch = StepBatch {
                    token_ids: cand_ids,
                    positions: positions.clone(),
                    lookbacks,
                    seq_slots: vec![ci],
                    cu_seqlens_q: vec![0, q_len as i32],
                    seq_lens: vec![(start_pos + q_len) as i32],
                    swa_block_tables: vec![swa_bt.clone()],
                    c1_block_tables: vec![c1_bt.clone()],
                    c2_block_tables: vec![c2_bt.clone()],
                    logit_token_indices: (0..q_len).collect(),
                    return_top_logprobs: 0,
                    return_full_logits: false,
                    is_dummy: false,
                    vision_row_indices: Vec::new(),
                    vision_embeds_bf16: Vec::new(),
                };
                let mut dp_b = vec![verify_batch];
                while dp_b.len() < mode.dp_size() {
                    dp_b.push(StepBatch::dummy());
                }
                let out = engine.forward_step(dp_b)?;
                let target_toks = &out[0].greedy_tokens;

                // Exact lossless greedy verification
                let mut accepted = 0usize;
                for j in 0..spec_k {
                    let t_tok = target_toks[j];
                    accepted += 1;
                    gen_ids.push(t_tok);
                    all_ids.push(t_tok);
                    next_tok = t_tok;
                    if gen_ids.len() >= c.max_tokens || next_tok == tokens.eos {
                        break;
                    }
                    if t_tok != draft_toks[j] {
                        break;
                    }
                    if j + 1 == spec_k {
                        // All K drafts matched! Also emit bonus token `target_toks[spec_k]`!
                        let bonus = target_toks[spec_k];
                        accepted += 1;
                        gen_ids.push(bonus);
                        all_ids.push(bonus);
                        next_tok = bonus;
                    }
                }
                spec_steps += 1;
                spec_accepted_total += accepted;

                if gen_ids.len() >= c.max_tokens || next_tok == tokens.eos {
                    break;
                }

                // Commit accepted target context KV + optional even C2 carry, then propose next K drafts!
                let mut ctx_swa_slots = vec![0i32; q_len];
                for j in 0..accepted {
                    let pos = start_pos + j;
                    let bid = swa_bt[pos / KV_BLOCK_SIZE];
                    ctx_swa_slots[j] = bid * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;
                }
                let last_valid_pos = start_pos + accepted - 1;
                let c2_carry_commits = if last_valid_pos % 2 == 0 {
                    vec![((accepted - 1) as i32, ci as i32)]
                } else {
                    Vec::new()
                };
                let prop = DsparkProposeBatch {
                    commit_ctx: out[0].ran_graphed,
                    ctx_positions: positions,
                    ctx_swa_slots,
                    c2_carry_commits,
                    k_draft: spec_k,
                    anchor_tokens: vec![next_tok],
                    anchor_positions: vec![(all_ids.len() - 1) as i32],
                    swa_block_tables: vec![swa_bt.clone()],
                    is_dummy: false,
                };
                let mut dp_p = vec![prop];
                while dp_p.len() < mode.dp_size() {
                    dp_p.push(DsparkProposeBatch::dummy(spec_k));
                }
                draft_toks = engine.dspark_propose(dp_p)?[0][0].clone();
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let dec_toks = gen_ids.len().saturating_sub(1);
        let dec_tps = if dec_s > 0.0 { dec_toks as f64 / dec_s } else { 0.0 };
        if spec_steps > 0 {
            println!(
                "  DSpark MTP: steps={spec_steps}, accepted={spec_accepted_total}, avg_accept={:.2} tok/step (K={spec_k})",
                spec_accepted_total as f64 / spec_steps as f64
            );
        }

        blk_mgr.free_sequence_blocks(&swa_bt, &c1_bt, &c2_bt);

        // Decode text via Detok + ThinkSplit
        let mut detok = Detok::default();
        let mut split = ThinkSplit::new(thinking);
        let mut got_reason = String::new();
        let mut got_content = String::new();
        for &tid in &gen_ids {
            if tid == tokens.eos {
                break;
            }
            let piece = detok.push(&tokens, tid);
            let (r, t) = split.push(&piece);
            got_reason.push_str(&r);
            got_content.push_str(&t);
        }
        let (r, t) = split.finish();
        got_reason.push_str(&r);
        got_content.push_str(&t);

        let ref_content = c.message.content.as_deref().unwrap_or("");
        let exact_match = got_content.trim() == ref_content.trim();
        if exact_match {
            passed += 1;
        }
        println!(
            "  TTFT={ttft_ms:.1} ms | decode={dec_toks} toks in {:.2}s ({dec_tps:.2} tok/s) | completion_toks={} (ref={})",
            dec_s,
            gen_ids.len(),
            c.usage.completion_tokens
        );
        println!("  REF content: {:?}", ref_content);
        println!("  GOT content: {:?}", got_content);
        if thinking {
            println!("  REF reason : {:?}", c.message.reasoning.as_deref().unwrap_or(""));
            println!("  GOT reason : {:?}", got_reason);
        }
        // Print first-3 top-1 logprob comparisons
        for s in 0..step_top_lps.len().min(c.logprobs_first8.len()).min(4) {
            let (gid, glp) = step_top_lps[s][0];
            let gtok = tokens.tok.decode(&[gid as u32], false).unwrap_or_default();
            let ref_s = &c.logprobs_first8[s];
            println!(
                "  step[{s}]: GOT {:?} (id={gid}, lp={glp:.4}) vs REF {:?} (lp={:.4})",
                gtok, ref_s.token, ref_s.logprob
            );
        }
        println!("  RESULT: {}", if exact_match { "EXACT PASS" } else { "DIFF" });
    }

    println!("\n=== PARITY SUMMARY: {passed}/{} EXACT MATCH ===", cases.len());
    Ok(())
}

fn run_diag(model_dir: &str, mode: ParallelPlan) -> Result<()> {
    let template = Template::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let tokens = Tokens::load(model_dir).map_err(|e| anyhow::anyhow!("{e}"))?;
    let engine = DeepSeekV41Engine::load(model_dir, mode, false, Some(64), 16)?;
    let mut blk_mgr = PrefixBlockManager::new_3pool(
        engine.num_swa_blocks,
        engine.num_c1_blocks,
        engine.num_c2_blocks,
    );

    let p_115 = "Here is some background context about geometry and physics. A triangle has three sides and three angles whose sum is 180 degrees. A square has four equal sides and four right angles. A circle has circumference 2*pi*r and area pi*r^2. Newton second law says force equals mass times acceleration F=ma. Kinetic energy is 0.5*m*v^2. Potential energy near earth surface is m*g*h. Now answer this simple question in one sentence: What is the capital of Japan and what is 7 times 8?".to_string();
    let p_355 = format!(
        "Background notes: {} Now ignore the notes and answer in one sentence: Who wrote Romeo and Juliet?",
        "Alpha=1, Beta=2, Gamma=3, Delta=4, Epsilon=5. ".repeat(24)
    );

    let run_one = |blk_mgr: &mut PrefixBlockManager, prompt_ids: &[i32], chunk_size: usize, max_gen: usize| -> Result<((i32, f32), String)> {
        let max_total = prompt_ids.len() + max_gen + 8;
        let need_swa = (max_total + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let need_c2 = ((max_total / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
        let mut swa_bt = Vec::with_capacity(need_swa);
        let mut c1_bt = Vec::with_capacity(need_swa);
        let mut c2_bt = Vec::with_capacity(need_c2);
        for _ in 0..need_swa { swa_bt.push(blk_mgr.alloc_swa_block()?); c1_bt.push(blk_mgr.alloc_c1_block()?); }
        for _ in 0..need_c2 { c2_bt.push(blk_mgr.alloc_c2_block()?); }

        let mut all_ids = prompt_ids.to_vec();
        let mut pos_cur = 0usize;
        let mut next_tok = 0i32;
        let mut first_lp = (0i32, 0.0f32);
        while pos_cur < prompt_ids.len() {
            let end = (pos_cur + chunk_size).min(prompt_ids.len());
            let mut tids = Vec::with_capacity(end - pos_cur);
            let mut poss = Vec::with_capacity(end - pos_cur);
            let mut lbs = Vec::with_capacity(end - pos_cur);
            for p in pos_cur..end {
                tids.push(prompt_ids[p]);
                poss.push(p as i32);
                lbs.push([
                    if p >= 3 { prompt_ids[p - 3] } else { -1 },
                    if p >= 2 { prompt_ids[p - 2] } else { -1 },
                    if p >= 1 { prompt_ids[p - 1] } else { -1 },
                ]);
            }
            let is_last = end == prompt_ids.len();
            let batch = StepBatch {
                token_ids: tids,
                positions: poss,
                lookbacks: lbs,
                seq_slots: vec![0],
                cu_seqlens_q: vec![0, (end - pos_cur) as i32],
                seq_lens: vec![end as i32],
                swa_block_tables: vec![swa_bt.clone()],
                c1_block_tables: vec![c1_bt.clone()],
                c2_block_tables: vec![c2_bt.clone()],
                logit_token_indices: vec![end - pos_cur - 1],
                return_top_logprobs: if is_last { 3 } else { 0 },
                return_full_logits: false,
                is_dummy: false,
                vision_row_indices: Vec::new(),
                vision_embeds_bf16: Vec::new(),
            };
            let mut dp_b = vec![batch];
            while dp_b.len() < mode.dp_size() { dp_b.push(StepBatch::dummy()); }
            let out = engine.forward_step(dp_b)?;
            if is_last {
                next_tok = out[0].greedy_tokens[0];
                if let Some(lp) = out[0].top_logprobs.first().and_then(|v| v.first()) {
                    first_lp = *lp;
                }
            }
            pos_cur = end;
        }

        let mut gen_ids = vec![next_tok];
        all_ids.push(next_tok);
        while gen_ids.len() < max_gen && next_tok != tokens.eos {
            let n = all_ids.len() - 1;
            let dec = StepBatch {
                token_ids: vec![next_tok],
                positions: vec![n as i32],
                lookbacks: vec![[
                    if n >= 3 { all_ids[n - 3] } else { -1 },
                    if n >= 2 { all_ids[n - 2] } else { -1 },
                    if n >= 1 { all_ids[n - 1] } else { -1 },
                ]],
                seq_slots: vec![0],
                cu_seqlens_q: vec![0, 1],
                seq_lens: vec![all_ids.len() as i32],
                swa_block_tables: vec![swa_bt.clone()],
                c1_block_tables: vec![c1_bt.clone()],
                c2_block_tables: vec![c2_bt.clone()],
                logit_token_indices: vec![0],
                return_top_logprobs: 0,
                return_full_logits: false,
                is_dummy: false,
                vision_row_indices: Vec::new(),
                vision_embeds_bf16: Vec::new(),
            };
            let mut dp_b = vec![dec];
            while dp_b.len() < mode.dp_size() { dp_b.push(StepBatch::dummy()); }
            next_tok = engine.forward_step(dp_b)?[0].greedy_tokens[0];
            gen_ids.push(next_tok);
            all_ids.push(next_tok);
        }
        blk_mgr.free_sequence_blocks(&swa_bt, &c1_bt, &c2_bt);
        let mut detok = Detok::default();
        let mut text = String::new();
        for &id in &gen_ids {
            if id == tokens.eos { break; }
            text.push_str(&detok.push(&tokens, id));
        }
        Ok((first_lp, text))
    };

    let r115 = template.render(&ChatRequest {
        messages: serde_json::json!([{"role": "user", "content": p_115}]),
        tools: None, thinking: false, effort: None,
    }).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids115 = tokens.encode(&r115.text).map_err(|e| anyhow::anyhow!("{e}"))?;
    println!("\n=== testB_115 (len={}) tail={:?} ===", ids115.len(), &r115.text[r115.text.len().saturating_sub(80)..]);

    // 1. Normal run 1 & run 2 with layer debug (zerosync)
    unsafe {
        std::env::set_var("DSV41_ZEROSYNC_MAX_T_EP", "4096");
        std::env::remove_var("DSV41_NO_AUX");
        std::env::remove_var("DSV41_SYNC_OPS");
        std::env::set_var("DSV41_DEBUG_LAYERS", "1");
    }
    println!("--- Run 1: full t=115 normal (zerosync) ---");
    let (lp1, t1) = run_one(&mut blk_mgr, &ids115, 1024, 32)?;
    println!("  RESULT 1: lp={lp1:?} text={t1:?}");

    println!("--- Run 2: full t=115 normal REPEAT (zerosync) ---");
    let (lp2, t2) = run_one(&mut blk_mgr, &ids115, 1024, 32)?;
    println!("  RESULT 2: lp={lp2:?} text={t2:?}");

    // 2. NO_AUX + SYNC_OPS
    unsafe {
        std::env::set_var("DSV41_NO_AUX", "1");
        std::env::set_var("DSV41_SYNC_OPS", "1");
    }
    println!("--- Run 3: full t=115 NO_AUX + SYNC_OPS (zerosync) ---");
    let (lp3, t3) = run_one(&mut blk_mgr, &ids115, 1024, 32)?;
    println!("  RESULT 3: lp={lp3:?} text={t3:?}");

    // 3. chunk=32 (small t=32!)
    unsafe { std::env::remove_var("DSV41_DEBUG_LAYERS"); }
    println!("--- Run 4: t=115 CHUNK=32 (NO_AUX + SYNC_OPS) ---");
    let (lp4, t4) = run_one(&mut blk_mgr, &ids115, 32, 32)?;
    println!("  RESULT 4: lp={lp4:?} text={t4:?}");

    // 4. chunk=1 (token-by-token AclGraph decode!)
    println!("--- Run 5: t=115 TOKEN-BY-TOKEN (chunk=1) ---");
    let (lp5, t5) = run_one(&mut blk_mgr, &ids115, 1, 32)?;
    println!("  RESULT 5: lp={lp5:?} text={t5:?}");

    // 5. testC_355 with NO_AUX + SYNC_OPS full vs chunk=32
    let r355 = template.render(&ChatRequest {
        messages: serde_json::json!([{"role": "user", "content": p_355}]),
        tools: None, thinking: false, effort: None,
    }).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids355 = tokens.encode(&r355.text).map_err(|e| anyhow::anyhow!("{e}"))?;
    println!("\n=== testC_355 (len={}) ===", ids355.len());
    println!("--- Run 6: testC full NO_AUX + SYNC_OPS (zerosync) ---");
    let (lp6, t6) = run_one(&mut blk_mgr, &ids355, 1024, 32)?;
    println!("  RESULT 6: lp={lp6:?} text={t6:?}");
    println!("--- Run 7: testC CHUNK=32 (NO_AUX + SYNC_OPS) ---");
    let (lp7, t7) = run_one(&mut blk_mgr, &ids355, 32, 32)?;
    println!("  RESULT 7: lp={lp7:?} text={t7:?}");

    // 6. testC full with AlltoAllV + NO_AUX + SYNC_OPS
    unsafe { std::env::set_var("DSV41_ZEROSYNC_MAX_T_EP", "0"); }
    println!("--- Run 8: testC full AlltoAllV + NO_AUX + SYNC_OPS ---");
    let (lp8, t8) = run_one(&mut blk_mgr, &ids355, 1024, 32)?;
    println!("  RESULT 8: lp={lp8:?} text={t8:?}");

    Ok(())
}

fn run_single_greedy(
    engine: &DeepSeekV41Engine,
    blk_mgr: &mut PrefixBlockManager,
    tokens: &Tokens,
    mode: ParallelPlan,
    prompt_ids: &[i32],
    max_tokens: usize,
    spec_k: usize,
    seq_slot: usize,
) -> Result<(Vec<i32>, Vec<Vec<(i32, u32)>>, f64, f64)> {
    let max_total_len = prompt_ids.len() + max_tokens + spec_k + 8;
    let need_swa = (max_total_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
    let need_c2 = ((max_total_len / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
    let mut swa_bt = Vec::with_capacity(need_swa);
    let mut c1_bt = Vec::with_capacity(need_swa);
    let mut c2_bt = Vec::with_capacity(need_c2);
    for _ in 0..need_swa {
        swa_bt.push(blk_mgr.alloc_swa_block()?);
        c1_bt.push(blk_mgr.alloc_c1_block()?);
    }
    for _ in 0..need_c2 {
        c2_bt.push(blk_mgr.alloc_c2_block()?);
    }

    let mut all_ids = prompt_ids.to_vec();
    let lookbacks: Vec<[i32; 3]> = (0..prompt_ids.len())
        .map(|i| [
            if i >= 3 { prompt_ids[i - 3] } else { -1 },
            if i >= 2 { prompt_ids[i - 2] } else { -1 },
            if i >= 1 { prompt_ids[i - 1] } else { -1 },
        ])
        .collect();
    let positions: Vec<i32> = (0..prompt_ids.len() as i32).collect();

    let prefill_batch = StepBatch {
        token_ids: prompt_ids.to_vec(),
        positions,
        lookbacks,
        seq_slots: vec![seq_slot],
        cu_seqlens_q: vec![0, prompt_ids.len() as i32],
        seq_lens: vec![prompt_ids.len() as i32],
        swa_block_tables: vec![swa_bt.clone()],
        c1_block_tables: vec![c1_bt.clone()],
        c2_block_tables: vec![c2_bt.clone()],
        logit_token_indices: vec![prompt_ids.len() - 1],
        return_top_logprobs: 5,
        return_full_logits: false,
        is_dummy: false,
        vision_row_indices: Vec::new(),
        vision_embeds_bf16: Vec::new(),
    };
    let mut dp_b = vec![prefill_batch];
    while dp_b.len() < mode.dp_size() {
        dp_b.push(StepBatch::dummy());
    }
    let out0 = engine.forward_step(dp_b)?;
    let mut gen_ids = Vec::new();
    let mut lp_bits: Vec<Vec<(i32, u32)>> = Vec::new();
    let mut next_tok = out0[0].greedy_tokens[0];
    if !out0[0].top_logprobs.is_empty() {
        lp_bits.push(out0[0].top_logprobs[0].iter().map(|&(id, lp)| (id, lp.to_bits())).collect());
    }
    gen_ids.push(next_tok);
    all_ids.push(next_tok);

    let t_dec = Instant::now();
    let mut spec_steps = 0usize;
    let mut spec_acc = 0usize;
    if spec_k == 0 {
        while gen_ids.len() < max_tokens && next_tok != tokens.eos {
            let pos = (all_ids.len() - 1) as i32;
            let n = all_ids.len() - 1;
            let lb = [
                if n >= 3 { all_ids[n - 3] } else { -1 },
                if n >= 2 { all_ids[n - 2] } else { -1 },
                if n >= 1 { all_ids[n - 1] } else { -1 },
            ];
            let dec_batch = StepBatch {
                token_ids: vec![next_tok],
                positions: vec![pos],
                lookbacks: vec![lb],
                seq_slots: vec![seq_slot],
                cu_seqlens_q: vec![0, 1],
                seq_lens: vec![all_ids.len() as i32],
                swa_block_tables: vec![swa_bt.clone()],
                c1_block_tables: vec![c1_bt.clone()],
                c2_block_tables: vec![c2_bt.clone()],
                logit_token_indices: vec![0],
                return_top_logprobs: if gen_ids.len() < 8 { 5 } else { 0 },
                return_full_logits: false,
                is_dummy: false,
                vision_row_indices: Vec::new(),
                vision_embeds_bf16: Vec::new(),
            };
            let mut dp_d = vec![dec_batch];
            while dp_d.len() < mode.dp_size() {
                dp_d.push(StepBatch::dummy());
            }
            let out = engine.forward_step(dp_d)?;
            next_tok = out[0].greedy_tokens[0];
            if !out[0].top_logprobs.is_empty() {
                lp_bits.push(out[0].top_logprobs[0].iter().map(|&(id, lp)| (id, lp.to_bits())).collect());
            }
            gen_ids.push(next_tok);
            all_ids.push(next_tok);
        }
    } else {
        let mut draft_toks: Vec<i32> = if gen_ids.len() < max_tokens && next_tok != tokens.eos {
            let prop = DsparkProposeBatch {
                commit_ctx: false,
                ctx_positions: Vec::new(),
                ctx_swa_slots: Vec::new(),
                c2_carry_commits: Vec::new(),
                k_draft: spec_k,
                anchor_tokens: vec![next_tok],
                anchor_positions: vec![(all_ids.len() - 1) as i32],
                swa_block_tables: vec![swa_bt.clone()],
                is_dummy: false,
            };
            let mut dp_p = vec![prop];
            while dp_p.len() < mode.dp_size() {
                dp_p.push(DsparkProposeBatch::dummy(spec_k));
            }
            engine.dspark_propose(dp_p)?[0][0].clone()
        } else {
            Vec::new()
        };

        while gen_ids.len() < max_tokens && next_tok != tokens.eos {
            let start_pos = all_ids.len() - 1;
            let q_len = 1 + spec_k;
            let mut cand_ids = Vec::with_capacity(q_len);
            cand_ids.push(next_tok);
            cand_ids.extend_from_slice(&draft_toks);

            let mut vpos = Vec::with_capacity(q_len);
            let mut vlb = Vec::with_capacity(q_len);
            for j in 0..q_len {
                let pos = start_pos + j;
                vpos.push(pos as i32);
                let get_tok = |p: isize| -> i32 {
                    if p < 0 {
                        -1
                    } else if (p as usize) < start_pos {
                        all_ids[p as usize]
                    } else {
                        cand_ids[(p as usize) - start_pos]
                    }
                };
                vlb.push([
                    get_tok(pos as isize - 3),
                    get_tok(pos as isize - 2),
                    get_tok(pos as isize - 1),
                ]);
            }
            let verify_batch = StepBatch {
                token_ids: cand_ids,
                positions: vpos.clone(),
                lookbacks: vlb,
                seq_slots: vec![seq_slot],
                cu_seqlens_q: vec![0, q_len as i32],
                seq_lens: vec![(start_pos + q_len) as i32],
                swa_block_tables: vec![swa_bt.clone()],
                c1_block_tables: vec![c1_bt.clone()],
                c2_block_tables: vec![c2_bt.clone()],
                logit_token_indices: (0..q_len).collect(),
                return_top_logprobs: 0,
                return_full_logits: false,
                is_dummy: false,
                vision_row_indices: Vec::new(),
                vision_embeds_bf16: Vec::new(),
            };
            let mut dp_v = vec![verify_batch];
            while dp_v.len() < mode.dp_size() {
                dp_v.push(StepBatch::dummy());
            }
            let out = engine.forward_step(dp_v)?;
            let target_toks = &out[0].greedy_tokens;

            let mut accepted = 0usize;
            for j in 0..spec_k {
                let t_tok = target_toks[j];
                accepted += 1;
                gen_ids.push(t_tok);
                all_ids.push(t_tok);
                next_tok = t_tok;
                if gen_ids.len() >= max_tokens || next_tok == tokens.eos {
                    break;
                }
                if t_tok != draft_toks[j] {
                    break;
                }
                if j + 1 == spec_k {
                    let bonus = target_toks[spec_k];
                    accepted += 1;
                    gen_ids.push(bonus);
                    all_ids.push(bonus);
                    next_tok = bonus;
                }
            }
            spec_steps += 1;
            spec_acc += accepted;
            if gen_ids.len() >= max_tokens || next_tok == tokens.eos {
                break;
            }

            let mut ctx_swa_slots = vec![0i32; q_len];
            for j in 0..accepted {
                let pos = start_pos + j;
                let bid = swa_bt[pos / KV_BLOCK_SIZE];
                ctx_swa_slots[j] = bid * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;
            }
            let last_valid_pos = start_pos + accepted - 1;
            let c2_carry_commits = if last_valid_pos % 2 == 0 {
                vec![((accepted - 1) as i32, seq_slot as i32)]
            } else {
                Vec::new()
            };
            let prop = DsparkProposeBatch {
                commit_ctx: out[0].ran_graphed,
                ctx_positions: vpos,
                ctx_swa_slots,
                c2_carry_commits,
                k_draft: spec_k,
                anchor_tokens: vec![next_tok],
                anchor_positions: vec![(all_ids.len() - 1) as i32],
                swa_block_tables: vec![swa_bt.clone()],
                is_dummy: false,
            };
            let mut dp_p = vec![prop];
            while dp_p.len() < mode.dp_size() {
                dp_p.push(DsparkProposeBatch::dummy(spec_k));
            }
            draft_toks = engine.dspark_propose(dp_p)?[0][0].clone();
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = if dec_s > 0.0 { gen_ids.len().saturating_sub(1) as f64 / dec_s } else { 0.0 };
    let avg_acc = if spec_steps > 0 { spec_acc as f64 / spec_steps as f64 } else { 1.0 };
    blk_mgr.free_sequence_blocks(&swa_bt, &c1_bt, &c2_bt);
    Ok((gen_ids, lp_bits, dec_tps, avg_acc))
}

fn run_byte_exact_suite(model_dir: &str, mode: ParallelPlan, cluster: ClusterConfig) -> Result<()> {
    let engine = DeepSeekV41Engine::load_with_cluster(model_dir, mode, true, Some(64), 16, cluster.clone())?;
    if !cluster.is_master() {
        return engine.serve_cluster_worker();
    }

    let golden_path = resolve_golden_ref_path(None)?;
    let cases: Vec<GoldenCase> =
        serde_json::from_str(&std::fs::read_to_string(&golden_path)?)?;
    let template = Template::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let tokens = Tokens::load(model_dir).map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("=== ADR-0002 Byte-Identical Verification Suite ({}, nnodes={}) ===", mode.name(), cluster.nnodes);
    println!(
        "HCCL_DETERMINISTIC={:?} | DSV41_ACL_DET={:?} | DSV41_EARLY_START={:?}",
        std::env::var("HCCL_DETERMINISTIC").ok(),
        std::env::var("DSV41_ACL_DET").ok(),
        std::env::var("DSV41_EARLY_START").ok()
    );

    engine.warmup_decode_graphs(&[1])?;
    engine.warmup_dspark_graphs(&[(1, 5)])?;
    let mut blk_mgr = PrefixBlockManager::new_3pool(
        engine.num_swa_blocks,
        engine.num_c1_blocks,
        engine.num_c2_blocks,
    );

    // Build test cases: all 5 golden cases + 1 long-context (>1500 tok) QLI/C2 prompt!
    let long_para = "DeepSeek-V4.1-Flash uses 40 sparse MoE layers with 384 routed experts (top-6), W4A8 grouped matmul, C1/C2 compressed KV caches, QuantLightningIndexerV3 for sparse long-context retrieval, Engram N-gram memory tables, and a 3-layer DSpark parallel block MTP drafter. ";
    let long_prompt = format!(
        "Read the following technical note repeated for context length verification:\n{}\nQuestion: How many routed experts and top-k experts per token does DeepSeek-V4.1-Flash use? Answer concisely in one sentence.",
        long_para.repeat(26)
    );

    struct TestEntry {
        name: String,
        prompt: String,
        effort: String,
        max_tokens: usize,
        ref_content: Option<String>,
        ref_lps: Vec<GoldenLogprobStep>,
    }
    let mut entries: Vec<TestEntry> = cases
        .into_iter()
        .map(|c| TestEntry {
            name: c.name,
            prompt: c.prompt,
            effort: c.effort,
            max_tokens: c.max_tokens,
            ref_content: c.message.content,
            ref_lps: c.logprobs_first8,
        })
        .collect();
    entries.push(TestEntry {
        name: "long_ctx_qli_c2".to_string(),
        prompt: long_prompt,
        effort: "none".to_string(),
        max_tokens: 64,
        ref_content: None,
        ref_lps: Vec::new(),
    });

    let mut det_pass = 0usize;
    let mut spec_pass = 0usize;
    let mut golden_pass = 0usize;
    let mut golden_total = 0usize;
    let mut spec_tps_sum = 0.0f64;
    let mut spec_tps_cnt = 0usize;

    for (ci, e) in entries.iter().enumerate() {
        let thinking = e.effort != "none";
        let effort_val = if thinking { Some(serde_json::Value::String(e.effort.clone())) } else { None };
        let rendered = template
            .render(&ChatRequest {
                messages: serde_json::json!([{"role": "user", "content": e.prompt}]),
                tools: None,
                thinking,
                effort: effort_val,
            })
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        let prompt_ids = tokens.encode(&rendered.text).map_err(|err| anyhow::anyhow!("{err}"))?;

        let (ids_a, lps_a, tps_a, _) = run_single_greedy(&engine, &mut blk_mgr, &tokens, mode, &prompt_ids, e.max_tokens, 0, ci)?;
        let (ids_b, lps_b, _, _) = run_single_greedy(&engine, &mut blk_mgr, &tokens, mode, &prompt_ids, e.max_tokens, 0, ci)?;
        let (ids_c, _, tps_c, acc_c) = run_single_greedy(&engine, &mut blk_mgr, &tokens, mode, &prompt_ids, e.max_tokens, 5, ci)?;

        let det_ok = ids_a == ids_b && lps_a == lps_b;
        let spec_ok = ids_a == ids_c;
        if det_ok { det_pass += 1; }
        if spec_ok { spec_pass += 1; }
        if ids_c.len() >= 16 {
            spec_tps_sum += tps_c;
            spec_tps_cnt += 1;
        }

        // Decode content for golden comparison
        let mut detok = Detok::default();
        let mut split = ThinkSplit::new(thinking);
        let mut got_content = String::new();
        for &tid in &ids_a {
            if tid == tokens.eos { break; }
            let piece = detok.push(&tokens, tid);
            let (_, t) = split.push(&piece);
            got_content.push_str(&t);
        }
        let (_, t) = split.finish();
        got_content.push_str(&t);

        let golden_str = if let Some(ref rc) = e.ref_content {
            golden_total += 1;
            let gm = got_content.trim() == rc.trim();
            if gm { golden_pass += 1; }
            let mut max_lp_d = 0.0f32;
            for (s, rl) in e.ref_lps.iter().enumerate() {
                if s < lps_a.len() && !lps_a[s].is_empty() {
                    let got_lp = f32::from_bits(lps_a[s][0].1);
                    let d = (got_lp - rl.logprob).abs();
                    if d > max_lp_d { max_lp_d = d; }
                }
            }
            format!("golden={} (max_lp_d={max_lp_d:.4})", if gm { "EXACT" } else { "DIFF" })
        } else {
            "golden=N/A (long-ctx QLI/C2)".to_string()
        };

        println!(
            "[{}/{}] {:16} (pt={:4}, gen={:3}) | det(R1==R2)={:5} | spec(K5==K0)={:5} (acc={:.2}, {:.1} vs {:.1} tok/s) | {}",
            ci + 1,
            entries.len(),
            e.name,
            prompt_ids.len(),
            ids_a.len(),
            det_ok,
            spec_ok,
            acc_c,
            tps_c,
            tps_a,
            golden_str
        );
        if !spec_ok {
            let first_diff = ids_a.iter().zip(ids_c.iter()).position(|(a, b)| a != b).unwrap_or(ids_a.len().min(ids_c.len()));
            println!(
                "    SPEC FIRST DIFF at tok {first_diff}: K0={:?} vs K5={:?}",
                &ids_a[first_diff..ids_a.len().min(first_diff + 5)],
                &ids_c[first_diff..ids_c.len().min(first_diff + 5)]
            );
        }
        if let Some(ref rc) = e.ref_content {
            if got_content.trim() != rc.trim() {
                let s0: Vec<(String, f32)> = lps_a[0].iter().take(3).map(|&(id, b)| (tokens.tok.decode(&[id as u32], false).unwrap_or_default(), f32::from_bits(b))).collect();
                println!("    GOLDEN DIFF step0={s0:?} | got={:?} | ref={:?}", &got_content[..got_content.len().min(80)], &rc[..rc.len().min(80)]);
            }
        }
    }

    let avg_spec_tps = if spec_tps_cnt > 0 { spec_tps_sum / spec_tps_cnt as f64 } else { 0.0 };
    println!(
        "\nSUMMARY ({}): det(R1==R2)={}/{} | spec(K5==K0)={}/{} | golden={}/{} | avg_K5_tps={:.1}",
        mode.name(),
        det_pass,
        entries.len(),
        spec_pass,
        entries.len(),
        golden_pass,
        golden_total,
        avg_spec_tps
    );
    Ok(())
}

/// Allocate distinct nonzero IDs within a single physical KV pool. The
/// three pools have different capacities and different tokens per block.
fn replay_tables(rows: usize, columns: usize, pool: usize) -> Result<Vec<Vec<i32>>> {
    anyhow::ensure!(
        columns > 0 && rows <= pool.saturating_sub(1).min(i32::MAX as usize) / columns,
        "replay needs {rows} x {columns} KV blocks plus block zero, pool has {pool}"
    );
    Ok((0..rows)
        .map(|r| (1..=columns).map(|c| (r * columns + c) as i32).collect())
        .collect())
}

#[test]
fn replay_blocks_are_distinct_and_fit_the_pool() {
    let single = replay_tables(64, 1, 128).unwrap();
    assert_eq!(single[63], vec![64]);
    let long = replay_tables(16, 10, 161).unwrap();
    assert_eq!(
        long.into_iter().flatten().collect::<Vec<_>>(),
        (1..=160).collect::<Vec<_>>()
    );
    assert!(replay_tables(16, 10, 160).is_err());
    assert!(replay_tables(1, 1, 0).is_err());
}

/// Measure exact `AclGraph` step latency + bit-exact `R1 == R2` determinism & logit fingerprint
/// across batch sizes `(b_cap, q_len)` to verify TBO Ping-Pong speedup & bit-exact parity!
fn run_tbo_bench(model_dir: &str, mode: ParallelPlan) -> Result<()> {
    let tbo_on = std::env::var("DSV41_ENABLE_TBO").unwrap_or_default();
    let tbo_min = std::env::var("DSV41_TBO_MIN_B").unwrap_or_else(|_| "16".to_string());
    println!("=== TBO Ping-Pong Hardware Bench & Bit-Exact Verification ===");
    println!(
        "mode={} (DP={} TP={} EP={}) | DSV41_ENABLE_TBO={:?} | DSV41_TBO_MIN_B={}",
        mode.name(),
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
        tbo_on,
        tbo_min
    );

    let engine = DeepSeekV41Engine::load(model_dir, mode, false, Some(256), 64)?;
    let dp = mode.dp_size();

    let configs: &[(usize, usize, i32)] = &[
        (8, 6, 64),
        (12, 6, 64),
        (16, 6, 64),
        (24, 6, 64),
        (32, 6, 64),
        (16, 1, 64),
        (32, 1, 64),
        (16, 6, 1200),
    ];

    for &(b_cap, q_len, seq_len) in configs {
        let uncompressed = (seq_len as usize).div_ceil(KV_BLOCK_SIZE);
        let compressed = (seq_len as usize).div_ceil(2 * KV_BLOCK_SIZE);
        let swa_bts = replay_tables(b_cap, uncompressed, engine.num_swa_blocks)?;
        let c1_bts = replay_tables(b_cap, uncompressed, engine.num_c1_blocks)?;
        let c2_bts = replay_tables(b_cap, compressed, engine.num_c2_blocks)?;
        let t = b_cap * q_len;
        let make_batch = |ret_lp: usize| {
            let mut tids = Vec::with_capacity(t);
            let mut poss = Vec::with_capacity(t);
            let mut lbs = Vec::with_capacity(t);
            let mut cu_q = Vec::with_capacity(b_cap + 1);
            cu_q.push(0);
            for r in 0..b_cap {
                let start_p = seq_len - (q_len as i32);
                for j in 0..q_len {
                    let tid = 100 + ((r * 37 + j * 13) % 50000) as i32;
                    tids.push(tid);
                    poss.push(start_p + (j as i32));
                    lbs.push([tid + 1, tid + 2, tid + 3]);
                }
                cu_q.push(((r + 1) * q_len) as i32);
            }
            StepBatch {
                token_ids: tids,
                positions: poss,
                lookbacks: lbs,
                seq_slots: (0..b_cap).collect(),
                cu_seqlens_q: cu_q,
                seq_lens: vec![seq_len; b_cap],
                swa_block_tables: swa_bts.clone(),
                c1_block_tables: c1_bts.clone(),
                c2_block_tables: c2_bts.clone(),
                logit_token_indices: (0..t).collect(),
                return_top_logprobs: ret_lp,
                return_full_logits: false,
                is_dummy: false,
                vision_row_indices: Vec::new(),
                vision_embeds_bf16: Vec::new(),
            }
        };

        // Warmup + graph capture (2 calls)
        let _ = engine.forward_step(vec![make_batch(0); dp])?;
        let out1 = engine.forward_step(vec![make_batch(3); dp])?;
        let out2 = engine.forward_step(vec![make_batch(3); dp])?;

        // Check R1 == R2 bit-exact
        let r1_ids = &out1[0].greedy_tokens;
        let r2_ids = &out2[0].greedy_tokens;
        let mut id_diffs = 0usize;
        let mut lp_bit_diffs = 0usize;
        let mut hash: u64 = 0xcbf29ce484222325;
        for i in 0..t {
            if r1_ids[i] != r2_ids[i] {
                id_diffs += 1;
            }
            hash ^= r1_ids[i] as u64;
            hash = hash.wrapping_mul(0x100000001b3);
            for k in 0..3 {
                let (id1, v1) = out1[0].top_logprobs[i][k];
                let (id2, v2) = out2[0].top_logprobs[i][k];
                if id1 != id2 || v1.to_bits() != v2.to_bits() {
                    lp_bit_diffs += 1;
                }
                hash ^= ((id1 as u64) << 32) | (v1.to_bits() as u64);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }

        // Timed 15-step replay benchmark (no full logits D2H -> pure decode hot path!)
        let iters = 15usize;
        let batch_fast = make_batch(0);
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = engine.forward_step(vec![batch_fast.clone(); dp])?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!(
            "  b_cap={:2} q={:1} sl={:4} | {:6.2} ms/step | det_id_diff={} lp_bit_diff={} | hash={:016x} | tok[0..4]={:?}",
            b_cap,
            q_len,
            seq_len,
            ms,
            id_diffs,
            lp_bit_diffs,
            hash,
            &r1_ids[..4.min(t)]
        );
    }
    Ok(())
}
