use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

struct ReqStats {
    ok: bool,
    ttft_ms: f64,
    #[allow(dead_code)]
    total_ms: f64,
    completion_tokens: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    tps_user: f64,
    err: Option<String>,
}

async fn send_sse_chat(
    host_port: &str,
    path: &str,
    payload: String,
) -> ReqStats {
    let t0 = Instant::now();
    let res: Result<(f64, usize, usize, usize)> = async {
        let mut stream = TcpStream::connect(host_port).await?;
        stream.set_nodelay(true)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {host_port}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).await?;
        let mut reader = BufReader::new(stream);

        // Read HTTP status + headers
        let mut status_line = String::new();
        reader.read_line(&mut status_line).await?;
        if !status_line.contains(" 200 ") {
            bail!("HTTP error: {}", status_line.trim());
        }
        let mut is_chunked = false;
        loop {
            let mut hdr = String::new();
            let n = reader.read_line(&mut hdr).await?;
            if n == 0 || hdr == "\r\n" || hdr == "\n" {
                break;
            }
            if hdr.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                is_chunked = true;
            }
        }

        let mut ttft_ms = -1.0f64;
        let mut completion_tokens = 0usize;
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut chunk_events = 0usize;

        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).await?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if is_chunked && !trimmed.starts_with("data:") {
                continue;
            }
            if let Some(data) = trimmed.strip_prefix("data:") {
                let data = data.trim();
                if data == "[DONE]" {
                    break;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(err) = v.get("error") {
                        bail!("Server error: {err}");
                    }
                    if let Some(choices) = v.get("choices").and_then(|c| c.as_array()) {
                        if let Some(c0) = choices.first() {
                            if let Some(delta) = c0.get("delta") {
                                let has_tok = delta.get("content").and_then(|s| s.as_str()).map_or(false, |s| !s.is_empty())
                                    || delta.get("reasoning_content").and_then(|s| s.as_str()).map_or(false, |s| !s.is_empty());
                                if has_tok {
                                    if ttft_ms < 0.0 {
                                        ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    }
                                    chunk_events += 1;
                                }
                            }
                        }
                    }
                    if let Some(u) = v.get("usage") {
                        if let Some(ct) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                            completion_tokens = ct as usize;
                        }
                        if let Some(pt) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                            prompt_tokens = pt as usize;
                        }
                        if let Some(ca) = u
                            .get("prompt_tokens_details")
                            .and_then(|d| d.get("cached_tokens"))
                            .and_then(|x| x.as_u64())
                        {
                            cached_tokens = ca as usize;
                        }
                    }
                }
            }
        }
        if completion_tokens == 0 {
            completion_tokens = chunk_events;
        }
        if ttft_ms < 0.0 {
            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((ttft_ms, completion_tokens, prompt_tokens, cached_tokens))
    }
    .await;

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok((ttft_ms, ct, pt, cached)) => {
            let dec_s = ((total_ms - ttft_ms) / 1000.0).max(1e-4);
            let tps_user = if ct > 1 {
                (ct - 1) as f64 / dec_s
            } else {
                ct as f64 / (total_ms / 1000.0).max(1e-4)
            };
            ReqStats {
                ok: true,
                ttft_ms,
                total_ms,
                completion_tokens: ct,
                prompt_tokens: pt,
                cached_tokens: cached,
                tps_user,
                err: None,
            }
        }
        Err(e) => ReqStats {
            ok: false,
            ttft_ms: total_ms,
            total_ms,
            completion_tokens: 0,
            prompt_tokens: 0,
            cached_tokens: 0,
            tps_user: 0.0,
            err: Some(e.to_string()),
        },
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn build_shared_system_prompt(repeat_blocks: usize) -> String {
    let mut s = String::from(
        "You are an expert systems engineer working on a high-performance Rust inference runtime. \
         Review the architecture notes below carefully before answering the user's question concisely.\n\n",
    );
    for i in 0..repeat_blocks {
        s.push_str(&format!(
            "Module #{i}: Paged KV block allocator with 128-token SWA pages, 256-token C2 compressed APC blocks, \
             sequence-parallel EP8 routed MoE W4A8 kernels, W8A8 shared experts with clipped SwiGLU limit 10.0, \
             QuaRot block-32 unrotated Engram memory gating, and delayed mHC 20-iter Sinkhorn residual mixing.\n"
        ));
    }
    s
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut host_port = "127.0.0.1:8000".to_string();
    let mut path = "/v1/chat/completions".to_string();
    let mut model = "dsv41".to_string();
    let mut concurrencies = vec![1usize, 4, 8, 16, 32, 64];
    let mut max_tokens = 128usize;
    let mut shared_prefix = true;
    let mut effort = "none".to_string();
    let mut out_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => { i += 1; host_port = args[i].clone(); }
            "--path" => { i += 1; path = args[i].clone(); }
            "--model" => { i += 1; model = args[i].clone(); }
            "--concurrencies" => {
                i += 1;
                concurrencies = args[i].split(',').filter_map(|s| s.parse().ok()).collect();
            }
            "--max-tokens" => { i += 1; max_tokens = args[i].parse()?; }
            "--cold" => { shared_prefix = false; }
            "--shared" => { shared_prefix = true; }
            "--effort" => { i += 1; effort = args[i].clone(); }
            "--out" => { i += 1; out_path = Some(args[i].clone()); }
            _ => {}
        }
        i += 1;
    }

    let sys_prompt = if shared_prefix {
        Some(build_shared_system_prompt(32)) // ~1,800 tokens shared system prompt (tests APC!)
    } else {
        None
    };

    println!(
        "=== Pure-Rust High-Concurrency SSE Benchmark (ZERO PYTHON) ===\n\
         target=http://{host_port}{path} model={model} max_tokens={max_tokens} shared_prefix={shared_prefix} effort={effort}"
    );

    // Warmup 2 concurrent requests so BOTH DP replicas populate APC when `--shared`
    if shared_prefix {
        let mut wfuts = Vec::new();
        for wi in 0..2 {
            let mut msgs = Vec::new();
            if let Some(ref sp) = sys_prompt {
                msgs.push(json!({"role": "system", "content": sp}));
            }
            msgs.push(json!({"role": "user", "content": format!("Warmup #{wi}: summarize the KV cache design in one sentence.")}));
            let body = json!({
                "model": model,
                "messages": msgs,
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": effort,
                "stream": true,
                "stream_options": {"include_usage": true},
            })
            .to_string();
            let hp = host_port.clone();
            let pth = path.clone();
            wfuts.push(tokio::spawn(async move { send_sse_chat(&hp, &pth, body).await }));
        }
        for (wi, f) in wfuts.into_iter().enumerate() {
            let w = f.await?;
            println!(
                "Warmup #{wi}: ok={} prompt_toks={} cached={} ttft={:.1}ms",
                w.ok, w.prompt_tokens, w.cached_tokens, w.ttft_ms
            );
        }
    }

    let mut report_rows = Vec::new();
    for &c in &concurrencies {
        let hp = Arc::new(host_port.clone());
        let pth = Arc::new(path.clone());
        let t_wall = Instant::now();
        let mut futs = Vec::with_capacity(c);
        for k in 0..c {
            let mut msgs = Vec::new();
            if let Some(ref sp) = sys_prompt {
                msgs.push(json!({"role": "system", "content": sp}));
            }
            let user_msg = format!(
                "Task #{k}: Write a concise technical checklist with numbered points explaining how to optimize \
                 attention, KV caching, and MoE communication for concurrent request {k} of {c}."
            );
            msgs.push(json!({"role": "user", "content": user_msg}));
            let payload = json!({
                "model": model,
                "messages": msgs,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": effort,
                "stream": true,
                "stream_options": {"include_usage": true},
            })
            .to_string();
            let hp_c = Arc::clone(&hp);
            let pth_c = Arc::clone(&pth);
            futs.push(tokio::spawn(async move {
                send_sse_chat(&hp_c, &pth_c, payload).await
            }));
        }

        let mut results = Vec::with_capacity(c);
        for f in futs {
            results.push(f.await?);
        }
        let wall_s = t_wall.elapsed().as_secs_f64();
        let ok_res: Vec<&ReqStats> = results.iter().filter(|r| r.ok).collect();
        let ok_cnt = ok_res.len();
        let total_gen: usize = ok_res.iter().map(|r| r.completion_tokens).sum();
        let total_prompt: usize = ok_res.iter().map(|r| r.prompt_tokens).sum();
        let total_cached: usize = ok_res.iter().map(|r| r.cached_tokens).sum();
        let agg_tps = total_gen as f64 / wall_s.max(1e-4);

        let mut ttfts: Vec<f64> = ok_res.iter().map(|r| r.ttft_ms).collect();
        let mut user_tpss: Vec<f64> = ok_res.iter().map(|r| r.tps_user).collect();
        ttfts.sort_by(|a, b| a.total_cmp(b));
        user_tpss.sort_by(|a, b| a.total_cmp(b));

        let ttft_p50 = percentile(&ttfts, 0.50);
        let ttft_p95 = percentile(&ttfts, 0.95);
        let tps_u_p50 = percentile(&user_tpss, 0.50);
        let cache_pct = if total_prompt > 0 {
            100.0 * total_cached as f64 / total_prompt as f64
        } else {
            0.0
        };

        println!(
            "C={c:<2} | ok={ok_cnt}/{c} | wall={wall_s:6.2}s | agg_tok/s={agg_tps:8.2} | \
             tok/s/u(p50)={tps_u_p50:6.2} | TTFT p50={ttft_p50:6.1}ms p95={ttft_p95:6.1}ms | \
             gen_toks={total_gen} | APC={cache_pct:4.1}%"
        );
        if ok_cnt < c {
            for r in &results {
                if let Some(ref e) = r.err {
                    eprintln!("  ERR: {e}");
                    break;
                }
            }
        }
        report_rows.push(json!({
            "concurrency": c,
            "ok": ok_cnt,
            "total": c,
            "wall_s": wall_s,
            "agg_tok_s": agg_tps,
            "user_tok_s_p50": tps_u_p50,
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "total_gen_tokens": total_gen,
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "apc_hit_pct": cache_pct,
        }));
    }

    if let Some(path) = out_path {
        std::fs::write(&path, serde_json::to_string_pretty(&report_rows)?)?;
        println!("Saved results to {path}");
    }
    Ok(())
}
