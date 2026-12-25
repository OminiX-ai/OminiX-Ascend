//! Production Pure-Rust HTTP/SSE/OASP Server for Mistral 5 Flash on Huawei Ascend 8x/16x 910B.

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

use mistral5_ascend::cluster::ClusterConfig;
use mistral5_ascend::model::Mistral5Engine;
use mistral5_ascend::server::{build_router, ServerState};
use mistral5_ascend::tekken::Mistral5Chat;

#[derive(Parser, Debug)]
#[command(name = "mistral5-ascend-serve")]
struct Args {
    #[arg(long, default_value = "/data/models/NemoChonk-Flash-422B-A24B-Preview")]
    model_dir: PathBuf,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long)]
    devices: Option<String>,
    #[arg(long)]
    max_blocks: Option<usize>,
    #[arg(long, default_value_t = true)]
    mtp: bool,
    #[arg(long, default_value_t = false)]
    no_mtp: bool,
    #[arg(long, default_value_t = false)]
    no_vision: bool,
    #[arg(long, default_value_t = 32)]
    max_batch: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    let devices_override = args.devices.as_ref().map(|s| {
        s.split(',').filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<i32>().expect("bad device id"))
            .collect::<Vec<_>>()
    });
    let use_mtp = args.mtp && !args.no_mtp;
    let mut cluster = ClusterConfig::from_env_with_overrides(devices_override, args.max_blocks, use_mtp)?;
    if args.no_vision {
        cluster.load_vision = false;
    }

    let chat = Arc::new(
        Mistral5Chat::from_dir(&args.model_dir).map_err(|e| anyhow::anyhow!("{e}"))?,
    );
    let engine = Arc::new(Mistral5Engine::load(&args.model_dir, cluster)?);
    let state = ServerState::new(engine, chat, use_mtp, args.max_batch);
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("OminiX-Mistral5-Ascend listening on http://{addr} (OpenAI + Native OASP/1.0 + LMKDN)");
    axum::serve(listener, app).await?;
    Ok(())
}
