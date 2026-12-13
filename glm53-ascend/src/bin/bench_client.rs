//! `glm53-bench`: Pure-Rust async HTTP benchmark client for `glm53-ascend-serve`.
//! Sweeps concurrency `C = 1, 4, 8, 16, 32, 64` (cold & shared prefix) and measures
//! TTFT (p50/p95), single-user tok/s, aggregate tok/s, and OASP `/v1/oasp/warm`+`pin` gains.

use anyhow::Result;
use serde_json::{json, Value};
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

async fn http_post_json(addr: &str, path: &str, body: &Value) -> Result<(f64, Value)> {
    let payload = serde_json::to_vec(body)?;
    let t0 = Instant::now();
    let mut stream = TcpStream::connect(addr).await?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.write_all(&payload).await?;
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let text = String::from_utf8_lossy(&resp);
    let body_str = text.split("\r\n\r\n").nth(1).unwrap_or("{}");
    let v: Value = serde_json::from_str(body_str).unwrap_or_else(|_| json!({"raw": body_str}));
    Ok((elapsed_ms, v))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut addr = "127.0.0.1:8000".to_string();
    let mut max_tokens = 128usize;
    let mut concurrencies = vec![1usize, 4, 8, 16, 32, 64];
    let mut shared = false;
    let mut sys_repeat = 18usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" => { i += 1; addr = args[i].clone(); }
            "--max-tokens" => { i += 1; max_tokens = args[i].parse()?; }
            "--concurrencies" => {
                i += 1;
                concurrencies = args[i].split(',').filter_map(|s| s.parse().ok()).collect();
            }
            "--shared" => { shared = true; }
            "--sys-repeat" => { i += 1; sys_repeat = args[i].parse()?; }
            other => anyhow::bail!("Unknown arg: {other}"),
        }
        i += 1;
    }

    let shared_sys = "You are a senior systems architect specializing in high-performance distributed inference engines, Huawei Ascend NPU CANN optimization, Rust zero-copy systems programming, and Mixture-of-Experts parallelism. ".repeat(sys_repeat);
    if shared {
        let warm_body = json!({
            "context_id": "bench_shared_sys",
            "ttl_seconds": 300,
            "enable_thinking": false,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Warmup"}
            ]
        });
        let (wms, wv) = http_post_json(&addr, "/v1/oasp/warm", &warm_body).await?;
        println!("OASP warm+pin done in {wms:.1}ms: {wv}");
    }

    println!("| Concurrency | Mode | Prompt Toks | Cached Toks | TTFT p50 (ms) | Wall (s) | Per-User tok/s | Aggregate tok/s |");
    println!("|---:|---|---:|---:|---:|---:|---:|---:|");

    for &c in &concurrencies {
        let t_wall = Instant::now();
        let mut futs = Vec::with_capacity(c);
        for k in 0..c {
            let addr_c = addr.clone();
            let sys_c = shared_sys.clone();
            let body = if shared {
                json!({
                    "model": "glm-5.3",
                    "enable_thinking": false,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": sys_c},
                        {"role": "user", "content": format!("Request #{k}: Write a concise technical comparison of EP8 vs TP8 for MoE serving.")}
                    ]
                })
            } else {
                json!({
                    "model": "glm-5.3",
                    "enable_thinking": false,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "user", "content": format!("Unique task #{k} (seed={}): Explain lock-free ring buffers in Rust and provide a short example.", k * 7919 + 17)}
                    ]
                })
            };
            futs.push(tokio::spawn(async move {
                http_post_json(&addr_c, "/v1/chat/completions", &body).await
            }));
        }
        let mut ttfts = Vec::with_capacity(c);
        let mut tot_comp = 0usize;
        let mut tot_prompt = 0usize;
        let mut tot_cached = 0usize;
        let mut per_user_tps = Vec::with_capacity(c);
        for f in futs {
            let (elapsed_ms, v) = f.await??;
            let u = &v["usage"];
            let pt = u["prompt_tokens"].as_u64().unwrap_or(0) as usize;
            let ct = u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
            let comp = u["completion_tokens"].as_u64().unwrap_or(0) as usize;
            let ttft = u["ttft_ms"].as_f64().unwrap_or(elapsed_ms);
            ttfts.push(ttft);
            tot_prompt += pt;
            tot_cached += ct;
            tot_comp += comp;
            let dec_s = ((elapsed_ms - ttft).max(1.0)) / 1e3;
            per_user_tps.push(comp.saturating_sub(1) as f64 / dec_s);
        }
        let wall_s = t_wall.elapsed().as_secs_f64();
        ttfts.sort_by(|a, b| a.total_cmp(b));
        let ttft_p50 = ttfts[ttfts.len() / 2];
        let avg_user_tps = per_user_tps.iter().sum::<f64>() / (per_user_tps.len().max(1) as f64);
        let agg_tps = tot_comp as f64 / wall_s.max(1e-6);
        println!(
            "| {c} | {} | {} | {} | {:.1} | {:.2} | {:.1} | {:.1} |",
            if shared { "shared-OASP" } else { "cold" },
            tot_prompt / c.max(1),
            tot_cached / c.max(1),
            ttft_p50,
            wall_s,
            avg_user_tps,
            agg_tps
        );
    }

    Ok(())
}
