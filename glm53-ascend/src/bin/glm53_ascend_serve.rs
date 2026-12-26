//! `glm53-ascend-serve`: Pure-Rust GLM-5.3 (753B GlmMoeDsaForCausalLM) serving daemon
//! for single-node 8× and multi-node 2×8× (RoCE HCCL) Huawei Ascend 910B1 clusters
//! (OpenAI + Native OASP HTTP API).

use anyhow::Result;
use glm53_ascend::chat::{Template, Tokens};
use glm53_ascend::config::{ClusterConfig, ParallelMode};
use glm53_ascend::model::Glm53Engine;
use glm53_ascend::scheduler::SchedulerHandle;
use glm53_ascend::server::{build_router, AppState, OaspEngineCtxStore};
use std::sync::Arc;
use tokio::sync::RwLock;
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
    let mut default_max_tokens: usize = 16384;
    let mut max_model_len_override: Option<usize> = None;

    // Multi-node RoCE HCCL flags (with env fallbacks)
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
            "--max-model-len" => {
                i += 1;
                max_model_len_override = Some(args[i].parse()?);
            }
            "--nnodes" => {
                i += 1;
                nnodes_override = Some(args[i].parse()?);
            }
            "--node-rank" => {
                i += 1;
                node_rank = args[i].parse()?;
            }
            "--master-addr" => {
                i += 1;
                master_addr = Some(args[i].clone());
            }
            "--connect-timeout-secs" => {
                i += 1;
                connect_timeout_secs = args[i].parse()?;
            }
            other => anyhow::bail!("Unknown arg: {other}"),
        }
        i += 1;
    }

    if model_dir.is_empty() {
        anyhow::bail!(
            "Usage: glm53-ascend-serve --model <MODEL_DIR> [--mode perf|throughput|cluster-perf|cluster-throughput] [--port 8000] [--spec-k 3] [--nnodes 1|2] [--node-rank 0|1] [--master-addr HOST:PORT]"
        );
    }
    if spec_k == 0 {
        load_mtp = false;
    }

    let mode = ParallelMode::from_str_name(&mode_str)?;
    let cluster_cfg = ClusterConfig {
        nnodes: nnodes_override.unwrap_or_else(|| mode.nnodes()),
        node_rank,
        master_addr,
        connect_timeout_secs,
    };
    cluster_cfg.validate_for_mode(mode)?;

    tracing::info!(
        "Starting glm53-ascend-serve | model={model_dir} | mode={} | nnodes={} | node_rank={} | world={} (DP{} TP{} EP{}) | spec_k={spec_k}",
        mode.name(),
        cluster_cfg.nnodes,
        cluster_cfg.node_rank,
        mode.world_size(),
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
    );

    let engine = Arc::new(Glm53Engine::load_with_cluster(
        &model_dir,
        mode,
        load_mtp,
        cluster_cfg.clone(),
    )?);

    // Non-master nodes (node_rank > 0) serve lockstep RoCE HCCL steps from Node 0 without binding HTTP.
    if !cluster_cfg.is_master() {
        return engine.serve_cluster_worker();
    }

    if let Err(e) = engine.warmup_graphs(spec_k) {
        tracing::warn!("Graph warmup skipped: {e:#}");
    }
    let template = Template::new().map_err(|e| anyhow::anyhow!(e))?;
    let tokens = Tokens::load(&model_dir, &engine.cfg.eos_ids()).map_err(|e| anyhow::anyhow!(e))?;
    let scheduler = SchedulerHandle::spawn(Arc::clone(&engine), spec_k);
    let phys_max_len = scheduler.max_model_len();
    let max_model_len = max_model_len_override
        .map(|v| v.min(phys_max_len))
        .unwrap_or(phys_max_len);
    tracing::info!(
        "KV pool ready | num_kv_blocks={} | max_model_len={max_model_len} | default_max_tokens={default_max_tokens}",
        engine.num_kv_blocks
    );

    let semantic_vocab = Arc::new(oasp_semantic::SemanticTokenVocab::from_lookup(|s| {
        tokens.tok.token_to_id(s).map(|id| id as i32)
    }));
    let state = Arc::new(AppState {
        model_name: served_model_name,
        scheduler,
        template,
        tokens,
        default_max_tokens,
        max_model_len,
        oasp_ctxs: RwLock::new(OaspEngineCtxStore::default()),
        semantic_vocab,
        anchor_registry: Arc::new(oasp_semantic::AnchorRegistry::new(4096)),
    });

    let app = build_router(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("glm53-ascend-serve listening on http://{addr} (OpenAI + Native OASP ready)");
    axum::serve(listener, app).await?;
    Ok(())
}
