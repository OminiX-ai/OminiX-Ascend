//! High-Concurrency SSE Benchmark Client (`mistral5-bench`) for `mistral5-ascend-serve`.

use anyhow::{bail, Result};
use clap::Parser;
use serde_json::{json, Value};
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[derive(Parser, Debug)]
#[command(name = "mistral5-bench")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8000")]
    addr: String,
    #[arg(long, default_value_t = 1)]
    concurrency: usize,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    #[arg(long, default_value = "Write a concise technical explanation of how hybrid state-space models and sparse attention complement each other in long-context LLMs.")]
    prompt: String,
    #[arg(long, default_value_t = false)]
    unique_prompts: bool,
    #[arg(long, default_value = "")]
    system_prompt: String,
}

struct ReqResult {
    ttft_ms: f64,
    #[allow(dead_code)]
    total_ms: f64,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    user_tps: f64,
}

async fn run_one(addr: String, system_prompt: String, prompt: String, max_tokens: usize) -> Result<ReqResult> {
    let mut msgs = Vec::new();
    if !system_prompt.is_empty() {
        msgs.push(json!({"role": "system", "content": system_prompt}));
    }
    msgs.push(json!({"role": "user", "content": prompt}));
    let payload = json!({
        "model": "mistral-5-flash",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true
    }).to_string();

    let t0 = Instant::now();
    let mut stream = TcpStream::connect(&addr).await?;
    stream.set_nodelay(true)?;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await?;

    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).await?;
    if !status.contains(" 200 ") {
        bail!("HTTP error: {}", status.trim());
    }
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h).await?;
        if n == 0 || h == "\r\n" || h == "\n" { break; }
    }

    let mut ttft_ms = -1.0f64;
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut events = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 { break; }
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data:") {
            let d = data.trim();
            if d == "[DONE]" { break; }
            if let Ok(v) = serde_json::from_str::<Value>(d) {
                if let Some(delta) = v.pointer("/choices/0/delta") {
                    if delta.get("content").and_then(|s| s.as_str()).map_or(false, |s| !s.is_empty())
                        || delta.get("reasoning_content").and_then(|s| s.as_str()).map_or(false, |s| !s.is_empty())
                    {
                        if ttft_ms < 0.0 { ttft_ms = t0.elapsed().as_secs_f64() * 1000.0; }
                        events += 1;
                    }
                }
                if let Some(ct) = v.pointer("/usage/completion_tokens").and_then(|x| x.as_u64()) {
                    completion_tokens = ct as usize;
                }
                if let Some(pt) = v.pointer("/usage/prompt_tokens").and_then(|x| x.as_u64()) {
                    prompt_tokens = pt as usize;
                }
                if let Some(cch) = v.pointer("/usage/prompt_tokens_details/cached_tokens").and_then(|x| x.as_u64()) {
                    cached_tokens = cch as usize;
                }
            }
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if completion_tokens == 0 { completion_tokens = events; }
    if ttft_ms < 0.0 { ttft_ms = total_ms; }
    let decode_s = ((total_ms - ttft_ms) / 1000.0).max(1e-6);
    let user_tps = completion_tokens.saturating_sub(1) as f64 / decode_s;
    Ok(ReqResult { ttft_ms, total_ms, prompt_tokens, cached_tokens, completion_tokens, user_tps })
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let t_wall = Instant::now();
    let mut futs = Vec::with_capacity(args.concurrency);
    for i in 0..args.concurrency {
        let p = if args.unique_prompts {
            format!("[Query #{:02}] {} Focus specifically on aspect #{}.", i + 1, args.prompt, i + 1)
        } else {
            args.prompt.clone()
        };
        futs.push(tokio::spawn(run_one(args.addr.clone(), args.system_prompt.clone(), p, args.max_tokens)));
    }
    let mut results = Vec::new();
    for f in futs {
        results.push(f.await??);
    }
    let wall_s = t_wall.elapsed().as_secs_f64();
    let total_toks: usize = results.iter().map(|r| r.completion_tokens).sum();
    let avg_ttft = results.iter().map(|r| r.ttft_ms).sum::<f64>() / results.len() as f64;
    let avg_user_tps = results.iter().map(|r| r.user_tps).sum::<f64>() / results.len() as f64;
    let agg_tps = total_toks as f64 / wall_s.max(1e-6);
    let tot_pt: usize = results.iter().map(|r| r.prompt_tokens).sum();
    let tot_cch: usize = results.iter().map(|r| r.cached_tokens).sum();
    let apc_pct = if tot_pt > 0 { 100.0 * tot_cch as f64 / tot_pt as f64 } else { 0.0 };
    println!(
        "C={:2} | wall={:5.2}s | gen={:4} tok | avg_TTFT={:6.1} ms | avg_user={:5.2} tok/s | agg={:6.2} tok/s | APC={:4.1}%",
        args.concurrency, wall_s, total_toks, avg_ttft, avg_user_tps, agg_tps, apc_pct
    );
    Ok(())
}
