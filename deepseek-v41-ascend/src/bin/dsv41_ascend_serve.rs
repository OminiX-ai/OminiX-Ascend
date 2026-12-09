use anyhow::Result;
use deepseek_v41_ascend::chat::{Template, Tokens};
use deepseek_v41_ascend::config::ParallelMode;
use deepseek_v41_ascend::kv_cache::KV_BLOCK_SIZE;
use deepseek_v41_ascend::model::DeepSeekV41Engine;
use deepseek_v41_ascend::scheduler::ContinuousScheduler;
use deepseek_v41_ascend::server::{build_router, ServerState};
use std::net::SocketAddr;
use std::sync::Arc;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let model_dir = env_or("DSV41_MODEL_DIR", "/data/models/DeepSeek-V4.1-Flash-1017-w4a8");
    let model_name = env_or("DSV41_MODEL_NAME", "dsv41");
    let mode_str = env_or("DSV41_MODE", "throughput");
    let host = env_or("DSV41_HOST", "0.0.0.0");
    let port: u16 = env_or("DSV41_PORT", "8000").parse()?;
    let max_seqs_per_dp: usize = env_or("DSV41_MAX_SEQS_PER_DP", "32").parse()?;
    let max_batched_tokens: usize = env_or("DSV41_MAX_BATCHED_TOKENS", "2048").parse()?;
    let max_model_len: usize = env_or("DSV41_MAX_MODEL_LEN", "131072").parse()?;
    let load_mtp = env_or("DSV41_LOAD_MTP", "1") != "0";
    let max_spec_k: usize = if load_mtp {
        env_or("DSV41_SPEC_K", "5").parse()?
    } else {
        0
    };
    let pre_capture = env_or("DSV41_PRE_CAPTURE", "1") != "0";

    let mode = ParallelMode::from_str_name(&mode_str)?;
    tracing::info!(
        "Starting OminiX-Ascend Pure-Rust DeepSeek-V4.1-Flash Server (ZERO PYTHON): \
         mode={} (DP={} TP={} EP={}), dspark_mtp={} (max_k={}), model_dir={}, listen={}:{}",
        mode.name(),
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
        load_mtp,
        max_spec_k,
        model_dir,
        host,
        port
    );

    let template = Template::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let tokens = Arc::new(Tokens::load(&model_dir).map_err(|e| anyhow::anyhow!("{e}"))?);
    let engine = Arc::new(DeepSeekV41Engine::load(
        &model_dir,
        mode,
        load_mtp,
        None,
        max_seqs_per_dp + 4,
    )?);
    if pre_capture {
        let dec_buckets: Vec<usize> = [1, 2, 4, 8, 12, 16, 24, 32]
            .into_iter()
            .filter(|&b| b <= max_seqs_per_dp)
            .collect();
        engine.warmup_decode_graphs(&dec_buckets)?;
        if load_mtp && max_spec_k > 0 {
            let pairs: Vec<(usize, usize)> = [
                (1, max_spec_k.min(5)),
                (2, max_spec_k.min(5)),
                (4, max_spec_k.min(5)),
                (8, max_spec_k.min(5)),
                (12, max_spec_k.min(5)),
                (16, max_spec_k.min(5)),
                (24, max_spec_k.min(4)),
                (32, max_spec_k.min(3)),
            ]
            .into_iter()
            .filter(|&(b, k)| b <= max_seqs_per_dp && k > 0)
            .collect();
            engine.warmup_dspark_graphs(&pairs)?;
        }
    }
    let physical_max_len = engine.num_kv_blocks.saturating_sub(1) * KV_BLOCK_SIZE;
    let max_model_len = max_model_len.min(physical_max_len).max(KV_BLOCK_SIZE);
    let scheduler = ContinuousScheduler::start(
        engine,
        Arc::clone(&tokens),
        max_seqs_per_dp,
        max_batched_tokens,
        max_spec_k,
    );

    let state = Arc::new(ServerState {
        model_name,
        mode,
        max_model_len,
        template,
        tokens,
        scheduler,
        oasp_ctxs: tokio::sync::RwLock::new(Default::default()),
    });
    let app = build_router(state);
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        "Listening on http://{addr} (max_model_len={max_model_len}, endpoints: /health, /v1/models, /v1/chat/completions, /v1/oasp/{{warm,pin,unpin,chat,kv/stats}}, /metrics)"
    );
    axum::serve(listener, app).await?;
    Ok(())
}
