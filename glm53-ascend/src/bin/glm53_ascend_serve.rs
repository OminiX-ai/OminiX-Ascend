//! `glm53-ascend-serve`: Pure-Rust GLM-5.3 (753B GlmMoeDsaForCausalLM) serving daemon
//! for 8× Huawei Ascend 910B1 (OpenAI + Native OASP HTTP API).

use anyhow::Result;
use glm53_ascend::chat::{Template, Tokens};
use glm53_ascend::config::ParallelMode;
use glm53_ascend::model::Glm53Engine;
use glm53_ascend::scheduler::SchedulerHandle;
use glm53_ascend::server::{build_router, AppState};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = String::new();
    let mut mode_str = "perf".to_string();
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = 8000;
    let mut spec_k: usize = 3;
    let mut load_mtp = true;
    let mut served_model_name = "glm-5.3".to_string();
    let mut default_max_tokens: usize = 2048;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args[i].clone();
            }
            "--mode" => {
                i += 1;
                mode_str = args[i].clone();
            }
            "--host" => {
                i += 1;
                host = args[i].clone();
            }
            "--port" => {
                i += 1;
                port = args[i].parse()?;
            }
            "--spec-k" => {
                i += 1;
                spec_k = args[i].parse()?;
            }
            "--no-mtp" => {
                load_mtp = false;
                spec_k = 0;
            }
            "--served-model-name" => {
                i += 1;
                served_model_name = args[i].clone();
            }
            "--max-tokens" => {
                i += 1;
                default_max_tokens = args[i].parse()?;
            }
            other => anyhow::bail!("Unknown arg: {other}"),
        }
        i += 1;
    }

    if model_dir.is_empty() {
        anyhow::bail!("Usage: glm53-ascend-serve --model <MODEL_DIR> [--mode perf|throughput] [--port 8000] [--spec-k 3]");
    }
    if spec_k == 0 {
        load_mtp = false;
    }

    let mode = ParallelMode::from_str_name(&mode_str)?;
    tracing::info!(
        "Starting glm53-ascend-serve | model={model_dir} | mode={} | spec_k={spec_k} | bind={host}:{port}",
        mode.name()
    );

    let engine = Arc::new(Glm53Engine::load(&model_dir, mode, load_mtp)?);
    if let Err(e) = engine.warmup_graphs(spec_k) {
        tracing::warn!("Graph warmup skipped: {e:#}");
    }
    let template = Template::new().map_err(|e| anyhow::anyhow!(e))?;
    let tokens = Tokens::load(&model_dir, &engine.cfg.eos_ids()).map_err(|e| anyhow::anyhow!(e))?;
    let scheduler = SchedulerHandle::spawn(Arc::clone(&engine), spec_k);

    let state = Arc::new(AppState {
        model_name: served_model_name,
        scheduler,
        template,
        tokens,
        default_max_tokens,
    });

    let app = build_router(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("glm53-ascend-serve listening on http://{addr} (OpenAI + Native OASP ready)");
    axum::serve(listener, app).await?;
    Ok(())
}
