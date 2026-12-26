use anyhow::Result;
use deepseek_v41_ascend::chat::{Template, Tokens};
use deepseek_v41_ascend::config::{ClusterConfig, ParallelPlan};
use deepseek_v41_ascend::kv_cache::KV_BLOCK_SIZE;
use deepseek_v41_ascend::model::DeepSeekV41Engine;
use deepseek_v41_ascend::scheduler::ContinuousScheduler;
use deepseek_v41_ascend::server::{build_router, ServerState};
use deepseek_v41_ascend::tiered_kv::{LocalTieredKvCache, LocalTieredKvConfig};
use deepseek_v41_ascend::vision::VisionCache;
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

    let model_dir = env_or("DSV41_MODEL_DIR", "/data/models/DeepSeek-V4.1-Flash-1214");
    let model_name = env_or("DSV41_MODEL_NAME", "dsv41");
    let host = env_or("DSV41_HOST", "0.0.0.0");
    let port: u16 = env_or("DSV41_PORT", "8000").parse()?;
    let max_seqs_per_dp: usize = env_or("DSV41_MAX_SEQS_PER_DP", "32").parse()?;
    let max_batched_tokens: usize = env_or("DSV41_MAX_BATCHED_TOKENS", "2048").parse()?;
    let max_model_len_override: Option<usize> = std::env::var("DSV41_MAX_MODEL_LEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .transpose()?;
    let max_kv_blocks_override: Option<usize> = std::env::var("DSV41_MAX_KV_BLOCKS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .transpose()?;
    let tiered_cfg = LocalTieredKvConfig::from_env()?;
    let l2_ram_gb = tiered_cfg.l2_ram_max_bytes / (1024 * 1024 * 1024);
    let tiered_kv = Arc::new(LocalTieredKvCache::open(tiered_cfg.clone())?);
    let load_mtp = env_or("DSV41_LOAD_MTP", "1") != "0";
    let max_spec_k: usize = if load_mtp {
        env_or("DSV41_SPEC_K", "5").parse()?
    } else {
        0
    };
    let pre_capture = env_or("DSV41_PRE_CAPTURE", "1") != "0";

    let mode = ParallelPlan::from_env("throughput")?;
    let cluster = ClusterConfig::from_env(mode)?;
    tracing::info!(
        "Starting OminiX-Ascend Pure-Rust DeepSeek-V4.1-Flash Server (ZERO PYTHON): \
         mode={} (nnodes={} local_npus={} DP={} TP={} EP={} DSparkEP={}, node={}/{} master={:?} rank_table={:?}), \
         dspark_mtp={} (max_k={}), model_dir={}, listen={}:{}",
        mode.name(),
        mode.nnodes,
        mode.local_npus,
        mode.dp_size(),
        mode.tp_size(),
        mode.ep_size(),
        mode.dspark_ep_size(),
        cluster.node_rank,
        cluster.nnodes,
        cluster.master_addr,
        cluster.rank_table_file,
        load_mtp,
        max_spec_k,
        model_dir,
        host,
        port
    );

    let engine = Arc::new(DeepSeekV41Engine::load_with_cluster(
        &model_dir,
        mode,
        load_mtp,
        max_kv_blocks_override,
        max_seqs_per_dp + 4,
        cluster.clone(),
    )?);

    // Non-master cluster nodes run lockstep RoCE HCCL worker daemon (no HTTP listener)
    if !cluster.is_master() {
        return engine.serve_cluster_worker();
    }

    let template = Template::new().map_err(|e| anyhow::anyhow!("{e}"))?;
    let tokens = Arc::new(Tokens::load(&model_dir).map_err(|e| anyhow::anyhow!("{e}"))?);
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
    let physical_c1_max =
        (engine.num_c1_blocks.saturating_sub(1) + engine.num_ram_c1_blocks) * KV_BLOCK_SIZE;
    let physical_c2_max =
        (engine.num_c2_blocks.saturating_sub(1) + engine.num_ram_c2_blocks) * 2 * KV_BLOCK_SIZE;
    let physical_max_len = physical_c1_max.min(physical_c2_max);
    let model_cfg_max_len = engine.cfg.effective_max_position_embeddings();
    let rope_safe_max_len = engine.rope_max_pos.saturating_sub(KV_BLOCK_SIZE);
    let requested_max_len = max_model_len_override.unwrap_or(model_cfg_max_len);
    let max_model_len = requested_max_len
        .min(physical_max_len)
        .min(rope_safe_max_len)
        .max(KV_BLOCK_SIZE);
    let num_kv_blocks = engine.num_kv_blocks;
    let num_swa_blocks = engine.num_swa_blocks;
    let num_c1_blocks = engine.num_c1_blocks;
    let num_c2_blocks = engine.num_c2_blocks;
    let num_ram_c1_blocks = engine.num_ram_c1_blocks;
    let num_ram_c2_blocks = engine.num_ram_c2_blocks;
    let kdn_profile_id = engine.cfg.kdn_profile_id();
    let node_id = std::env::var("DSV41_NODE_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("ascend-910b-{}", mode.name()));
    let vision_config = engine.vision_config.clone();
    let vision_enabled = vision_config.is_some();
    let scheduler = ContinuousScheduler::start(
        engine,
        Arc::clone(&tokens),
        model_name.clone(),
        max_seqs_per_dp,
        max_batched_tokens,
        max_spec_k,
    );

    let semantic_vocab = Arc::new(oasp_semantic::SemanticTokenVocab::from_lookup(|s| {
        tokens.tok.token_to_id(s).map(|id| id as i32)
    }));
    let swa_checkpoint_stride_chunks: usize = std::env::var("DSV41_SWA_CHECKPOINT_STRIDE_CHUNKS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);

    let state = Arc::new(ServerState {
        model_name,
        node_id: node_id.clone(),
        mode,
        max_model_len,
        num_kv_blocks,
        num_swa_blocks,
        num_c1_blocks,
        num_c2_blocks,
        num_ram_c1_blocks,
        num_ram_c2_blocks,
        load_mtp,
        kdn_profile_id: kdn_profile_id.clone(),
        template,
        tokens,
        scheduler,
        oasp_ctxs: tokio::sync::RwLock::new(Default::default()),
        vision_config,
        vision_cache: std::sync::Mutex::new(VisionCache::new(256)),
        tiered_kv: Arc::clone(&tiered_kv),
        auto_spill_sem: Arc::new(tokio::sync::Semaphore::new(1)),
        semantic_vocab,
        anchor_registry: Arc::new(oasp_semantic::AnchorRegistry::new(4096)),
        swa_checkpoint_stride_chunks,
    });
    let app = build_router(state);
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        "Listening on http://{addr} (node_id={node_id}, max_model_len={max_model_len}, vision={vision_enabled}, kdn_profile_id={kdn_profile_id}, l2_ram_gb={l2_ram_gb}, l3_ssd_dir={:?}, l3_hydrated={}, auto_spill={}, swa_stride_chunks={}, endpoints: /health, /v1/models, /v1/chat/completions, /v1/oasp/{{warm,pin,unpin,chat,reprioritize,anchors,anchor/prefetch,anchor/drop,kv/stats,kv/directory,kv/export,kv/import,kv/l2_spill,kv/l2_restore,kv/l3_spill,kv/l3_restore,kv/l3_flush}}, /metrics)",
        tiered_cfg.l3_ssd_dir,
        tiered_kv.hydrated_on_startup(),
        tiered_cfg.auto_spill,
        swa_checkpoint_stride_chunks
    );
    axum::serve(listener, app).await?;
    Ok(())
}
