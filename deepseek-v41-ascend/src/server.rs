use crate::chat::{thinking_of, ChatRequest, Template, Tokens};
use crate::config::ParallelPlan;
use crate::kdn_bridge::parse_transfer_policy;
use crate::kv_cache::KV_BLOCK_SIZE;
use crate::scheduler::{
    ContinuousScheduler, GenerateRequest, KdnExportRequest, KdnImportRequest, SamplingParams,
    StreamEvent,
};
use crate::tiered_kv::{encode_dsv41_chunk_bf16_lossless, LocalTieredKvCache};
use lmkdn::addressing::{ChunkId, KvDirectorySnapshot, PrefixChainHasher};
use lmkdn::dsv41::DSV41_DEFAULT_BLOCK_TOKENS;
use oasp_semantic::{
    build_checkpoint_report, parse_request_semantics, plan_request_semantics, AnchorRegistry,
    SemanticScanPlan, SemanticTokenVocab, SpillTierDirective,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use crate::tools::{parse_dsv41_tool_calls, ToolCallStreamFilter};
use crate::vision::{
    expand_image_tokens, load_image_bytes, preprocess_image_bytes, sha256_bytes, CachedImage,
    PreprocessedImage, VisionCache, VisionConfig, VisionEmbeds,
};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

const MAX_ENGINE_OASP_CTXS: usize = 2048;

#[derive(Clone)]
pub struct StoredEngineCtx {
    pub ctx_id: String,
    pub dp_idx: usize,
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    pub thinking: bool,
    pub effort: Option<Value>,
    pub token_ids: Vec<i32>,
    pub sem_plan: Option<SemanticScanPlan>,
    pub last_used_ms: u64,
}

#[derive(Default)]
pub struct OaspEngineCtxStore {
    entries: HashMap<String, StoredEngineCtx>,
}

impl OaspEngineCtxStore {
    pub fn get(&mut self, ctx_id: &str) -> Option<StoredEngineCtx> {
        let now = unix_ms();
        if let Some(e) = self.entries.get_mut(ctx_id) {
            e.last_used_ms = now;
            return Some(e.clone());
        }
        None
    }

    pub fn insert(&mut self, entry: StoredEngineCtx) {
        if self.entries.len() >= MAX_ENGINE_OASP_CTXS && !self.entries.contains_key(&entry.ctx_id) {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used_ms)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(entry.ctx_id.clone(), entry);
    }

    pub fn remove(&mut self, ctx_id: &str) -> bool {
        self.entries.remove(ctx_id).is_some()
    }
}

pub struct ServerState {
    pub model_name: String,
    pub node_id: String,
    pub mode: ParallelPlan,
    pub max_model_len: usize,
    pub num_kv_blocks: usize,
    pub num_swa_blocks: usize,
    pub num_c1_blocks: usize,
    pub num_c2_blocks: usize,
    pub num_ram_c1_blocks: usize,
    pub num_ram_c2_blocks: usize,
    pub load_mtp: bool,
    pub kdn_profile_id: String,
    pub template: Template,
    pub tokens: Arc<Tokens>,
    pub scheduler: ContinuousScheduler,
    pub oasp_ctxs: RwLock<OaspEngineCtxStore>,
    pub vision_config: Option<VisionConfig>,
    pub vision_cache: std::sync::Mutex<VisionCache>,
    /// LMKDN-compatible L2 Host RAM (`L15HostRam`) + L3 NVMe SSD (`L2LocalNvme`) lossless KV store.
    pub tiered_kv: Arc<LocalTieredKvCache>,
    /// Serializes background auto-spill tasks so DMA/disk I/O never contends with active inference.
    pub auto_spill_sem: Arc<tokio::sync::Semaphore>,
    /// Generic model-agnostic semantic token vocabulary for automatic anchor planning.
    pub semantic_vocab: Arc<SemanticTokenVocab>,
    /// Process-wide OASP semantic anchor registry (`boundary_id` <-> `ctx_id` + prefix tokens).
    pub anchor_registry: Arc<AnchorRegistry>,
    /// Optional periodic lossless SWA checkpoint stride in 256-token chunks (`0` = disabled).
    pub swa_checkpoint_stride_chunks: usize,
}

fn parse_schedule_priority(body: &Value) -> (u8, Option<String>) {
    let sched = body.get("x_ominix_schedule").or_else(|| body.get("schedule"));
    let task_id = sched
        .and_then(|s| s.get("task_id"))
        .or_else(|| body.get("task_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let prio = sched
        .and_then(|s| s.get("priority"))
        .or_else(|| body.get("priority"))
        .and_then(Value::as_u64)
        .map(|p| p.min(255) as u8)
        .unwrap_or_else(|| {
            let cls = sched
                .and_then(|s| s.get("class"))
                .and_then(Value::as_str)
                .unwrap_or("agent");
            match cls.to_ascii_lowercase().as_str() {
                "interactive" => 220,
                "control" => 190,
                "agent" => 140,
                "batch" => 80,
                "background" => 20,
                _ => 140,
            }
        });
    (prio, task_id)
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/oasp/warm", post(oasp_warm))
        .route("/v1/oasp/pin", post(oasp_pin))
        .route("/v1/oasp/unpin", post(oasp_unpin))
        .route("/v1/oasp/chat", post(oasp_chat))
        .route("/v1/oasp/reprioritize", post(oasp_reprioritize))
        .route("/v1/oasp/kv/stats", get(oasp_kv_stats))
        .route("/v1/oasp/kv/directory", get(oasp_kv_directory))
        .route("/v1/oasp/kv/export", post(oasp_kv_export))
        .route("/v1/oasp/kv/import", post(oasp_kv_import))
        .route("/v1/oasp/kv/l2_spill", post(oasp_kv_l2_spill))
        .route("/v1/oasp/kv/l2_restore", post(oasp_kv_l2_restore))
        .route("/v1/oasp/kv/l3_spill", post(oasp_kv_l3_spill))
        .route("/v1/oasp/kv/l3_restore", post(oasp_kv_l3_restore))
        .route("/v1/oasp/kv/l3_flush", post(oasp_kv_l3_flush))
        .route("/v1/oasp/anchors", get(oasp_anchors_list))
        .route("/v1/oasp/anchor/prefetch", post(oasp_anchor_prefetch))
        .route("/v1/oasp/anchor/drop", post(oasp_anchor_drop))
        .route("/v1/oasp/anchor/{boundary_id}", delete(oasp_anchor_delete))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

pub fn build_health_payload(
    model_name: &str,
    plan: ParallelPlan,
    max_model_len: usize,
    num_kv_blocks: usize,
    num_swa_blocks: usize,
    num_c1_blocks: usize,
    num_c2_blocks: usize,
    load_mtp: bool,
    vision_enabled: bool,
    kdn_profile_id: &str,
) -> Value {
    let input_modalities = if vision_enabled {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    json!({
        "status": "ok",
        "engine": "ominix-ascend-rust",
        "oasp_native": true,
        "python": false,
        "model": model_name,
        "mode": plan.name(),
        "nnodes": plan.nnodes,
        "local_npus": plan.local_npus,
        "world_size": plan.world_size(),
        "dp_size": plan.dp_size(),
        "tp_size": plan.tp_size(),
        "ep_size": plan.ep_size(),
        "dspark_ep_size": plan.dspark_ep_size(),
        "parallel_plan": plan,
        "max_model_len": max_model_len,
        "num_kv_blocks_per_dp": num_kv_blocks,
        "num_swa_blocks_per_dp": num_swa_blocks,
        "num_c1_blocks_per_dp": num_c1_blocks,
        "num_c2_blocks_per_dp": num_c2_blocks,
        "cluster_kv_tokens": num_kv_blocks * KV_BLOCK_SIZE * plan.dp_size(),
        "dspark_mtp": load_mtp,
        "vision": vision_enabled,
        "input_modalities": input_modalities,
        "kdn_profile_id": kdn_profile_id,
    })
}

async fn health(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let mut v = build_health_payload(
        &st.model_name,
        st.mode,
        st.max_model_len,
        st.num_kv_blocks,
        st.num_swa_blocks,
        st.num_c1_blocks,
        st.num_c2_blocks,
        st.load_mtp,
        st.vision_config.is_some(),
        &st.kdn_profile_id,
    );
    if let Some(obj) = v.as_object_mut() {
        obj.insert("num_ram_c1_blocks_per_dp".into(), json!(st.num_ram_c1_blocks));
        obj.insert("num_ram_c2_blocks_per_dp".into(), json!(st.num_ram_c2_blocks));
        obj.insert(
            "active_ram_cluster_kv_tokens".into(),
            json!(st.num_ram_c1_blocks * KV_BLOCK_SIZE * st.mode.dp_size()),
        );
        obj.insert("l3_ssd_enabled".into(), json!(st.tiered_kv.ssd_enabled()));
        obj.insert(
            "l3_ssd_hydrated_chunks".into(),
            json!(st.tiered_kv.hydrated_on_startup()),
        );
    }
    Json(v)
}

async fn list_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let vision = st.vision_config.is_some();
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "ominix-ascend-rust",
            "max_model_len": st.max_model_len,
            "vision": vision,
            "input_modalities": if vision { json!(["text", "image"]) } else { json!(["text"]) },
            "kdn_profile_id": st.kdn_profile_id,
        }]
    }))
}

async fn metrics(State(st): State<Arc<ServerState>>) -> Response {
    let body = st.scheduler.metrics.render_prometheus(&st.model_name);
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

fn parse_sampling(body: &Value, max_allowed: usize) -> SamplingParams {
    let default_max = max_allowed.min(32_768).max(1);
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .or_else(|| body.get("max_output_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).clamp(1, max_allowed.max(1)))
        .unwrap_or(default_max);
    let temperature = body
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let top_p = body
        .get("top_p")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let top_k = body
        .get("top_k")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let seed = body.get("seed").and_then(|v| v.as_u64());
    let stop = match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    let want_lp = body.get("logprobs").and_then(|v| v.as_bool()).unwrap_or(false);
    let top_logprobs = if want_lp {
        body.get("top_logprobs")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .clamp(1, 20) as usize
    } else {
        0
    };
    SamplingParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stop,
        top_logprobs,
    }
}

/// Prepared tokenized prompt with optional multimodal image embeddings and collision-free cache key.
struct PreparedPrompt {
    prompt_ids: Vec<i32>,
    cache_ids: Option<Vec<i32>>,
    vision_embeds: Option<Arc<VisionEmbeds>>,
}

impl PreparedPrompt {
    fn cache_key_owned(&self) -> Vec<i32> {
        self.cache_ids
            .clone()
            .unwrap_or_else(|| self.prompt_ids.clone())
    }
}

/// Compute exact cumulative prompt token end offsets for each message when any request
/// declares message-level inline `oasp_boundary` markers (zero overhead when unused).
fn compute_message_end_tokens(
    st: &ServerState,
    messages: &[Value],
    tools: &Option<Value>,
    thinking: bool,
    effort: &Option<Value>,
    explicit_specs: &[oasp_semantic::SemanticBoundarySpec],
) -> Option<Vec<usize>> {
    if messages.is_empty() || !explicit_specs.iter().any(|s| s.message_index.is_some()) {
        return None;
    }
    let mut ends = Vec::with_capacity(messages.len());
    for i in 0..messages.len() {
        let prefix_val = Value::Array(messages[..=i].to_vec());
        let len = st
            .template
            .render_prompt_multimodal(&ChatRequest {
                messages: prefix_val,
                tools: tools.clone(),
                thinking,
                effort: effort.clone(),
            })
            .ok()
            .and_then(|(txt, _)| st.tokens.encode(&txt).ok())
            .map(|ids| ids.len())
            .unwrap_or_else(|| ends.last().copied().unwrap_or(0));
        ends.push(len);
    }
    Some(ends)
}

/// Render chat messages with multimodal `image_url`/`input_image` extraction, tokenize,
/// decode/preprocess/encode any images (with SHA-256 LRU caching on Device 0), and expand
/// each `<｜deepseek_image｜>` placeholder into its exact aligned `num_tokens` embeddings.
async fn prepare_multimodal_prompt(
    st: &Arc<ServerState>,
    messages: &Value,
    tools: &Option<Value>,
    thinking: bool,
    effort: &Option<Value>,
) -> Result<PreparedPrompt, Response> {
    let (rendered_text, image_urls) = st
        .template
        .render_prompt_multimodal(&ChatRequest {
            messages: messages.clone(),
            tools: tools.clone(),
            thinking,
            effort: effort.clone(),
        })
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Template error: {e}")}})),
            )
                .into_response()
        })?;
    let raw_ids = st.tokens.encode(&rendered_text).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("Tokenize error: {e}")}})),
        )
            .into_response()
    })?;

    if raw_ids.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Empty prompt after template rendering", "type": "invalid_request_error", "code": "invalid_request_error"}})),
        )
            .into_response());
    }

    if image_urls.is_empty() {
        if raw_ids.len() >= st.max_model_len {
            return Err(context_length_exceeded_response(
                raw_ids.len(),
                st.max_model_len,
            ));
        }
        return Ok(PreparedPrompt {
            prompt_ids: raw_ids,
            cache_ids: None,
            vision_embeds: None,
        });
    }

    let Some(vcfg) = st.vision_config.clone() else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "image inputs are not enabled on this server (vision weights not loaded)"}})),
        )
            .into_response());
    };

    // Decode raw image bytes + compute SHA-256 on blocking pool; check LRU cache before preprocessing/ViT!
    let decoded_bytes: Vec<(Vec<u8>, [u8; 32])> = tokio::task::spawn_blocking(move || {
        let mut out = Vec::with_capacity(image_urls.len());
        for (idx, url) in image_urls.iter().enumerate() {
            let bytes = load_image_bytes(url)
                .map_err(|e| format!("image[{idx}] decode URL failed: {e}"))?;
            let sha = sha256_bytes(&bytes);
            out.push((bytes, sha));
        }
        Ok::<_, String>(out)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": format!("Image decode task failed: {e}")}})),
        )
            .into_response()
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": e}})),
        )
            .into_response()
    })?;

    let mut resolved: Vec<Option<Arc<CachedImage>>> = vec![None; decoded_bytes.len()];
    let mut miss_positions: Vec<usize> = Vec::new();
    let mut miss_bytes: Vec<Vec<u8>> = Vec::new();
    {
        let mut cache = st.vision_cache.lock().unwrap();
        for (idx, (bytes, sha)) in decoded_bytes.into_iter().enumerate() {
            if let Some(hit) = cache.get(&sha) {
                resolved[idx] = Some(hit);
            } else {
                miss_positions.push(idx);
                miss_bytes.push(bytes);
            }
        }
    }

    if !miss_bytes.is_empty() {
        let vcfg_c = vcfg.clone();
        let preps: Vec<PreprocessedImage> = tokio::task::spawn_blocking(move || {
            let mut out = Vec::with_capacity(miss_bytes.len());
            for (k, bytes) in miss_bytes.iter().enumerate() {
                let prep = preprocess_image_bytes(bytes, &vcfg_c)
                    .map_err(|e| format!("image[{k}] preprocess failed: {e}"))?;
                out.push(prep);
            }
            Ok::<_, String>(out)
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": format!("Image preprocess task failed: {e}")}})),
            )
                .into_response()
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": e}})),
            )
                .into_response()
        })?;

        let encoded = st.scheduler.encode_vision(preps).await.map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": format!("Vision encoding failed: {e}")}})),
            )
                .into_response()
        })?;

        let mut cache = st.vision_cache.lock().unwrap();
        for (pos, img) in miss_positions.into_iter().zip(encoded.into_iter()) {
            cache.insert(Arc::clone(&img));
            resolved[pos] = Some(img);
        }
    }

    let imgs: Vec<Arc<CachedImage>> = resolved
        .into_iter()
        .map(|o| o.expect("all images resolved"))
        .collect();
    let (prompt_ids, cache_ids, embeds) =
        expand_image_tokens(&raw_ids, &imgs, vcfg.image_token_id).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": e}})),
            )
                .into_response()
        })?;

    if prompt_ids.len() >= st.max_model_len {
        return Err(context_length_exceeded_response(
            prompt_ids.len(),
            st.max_model_len,
        ));
    }

    Ok(PreparedPrompt {
        prompt_ids,
        cache_ids: Some(cache_ids),
        vision_embeds: Some(Arc::new(embeds)),
    })
}

async fn chat_completions(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(messages) = body.get("messages").cloned() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Missing 'messages' field"}})),
        )
            .into_response();
    };
    let tools = body.get("tools").cloned();
    let has_tools = tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let (thinking, effort) = thinking_of(&body);
    let prepared = match prepare_multimodal_prompt(&st, &messages, &tools, thinking, &effort).await {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let max_allowed = st.max_model_len.saturating_sub(prepared.prompt_ids.len()).max(1);
    let sampling = parse_sampling(&body, max_allowed);
    let stream_req = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let (priority, task_id) = parse_schedule_priority(&body);
    let base_cache_key = prepared.cache_key_owned();
    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let msg_ends = messages.as_array().and_then(|arr| {
        compute_message_end_tokens(&st, arr, &tools, thinking, &effort, &explicit_specs)
    });
    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let sem_plan = plan_request_semantics(
        Some(&req_id),
        &base_cache_key,
        DSV41_DEFAULT_BLOCK_TOKENS,
        24,
        msg_ends.as_deref(),
        &explicit_specs,
        &semantic_auto,
        &st.semantic_vocab,
        st.swa_checkpoint_stride_chunks,
    );
    let restored_dp = try_restore_from_tiered_kv(
        &st,
        "chat_auto",
        &base_cache_key,
        None,
        None,
        false,
    )
    .await
    .map(|r| r.dp_idx);
    let (tx, mut rx) = mpsc::unbounded_channel();
    st.scheduler.submit(GenerateRequest {
        prompt_ids: prepared.prompt_ids,
        cache_ids: prepared.cache_ids,
        vision_embeds: prepared.vision_embeds,
        thinking,
        sampling: sampling.clone(),
        tx,
        warm_only: false,
        preferred_dp: restored_dp,
        pin_ctx_id: None,
        pin_ttl_ms: None,
        unpin_ctx_id: None,
        priority,
        task_id,
        anchor_swa_chunks: sem_plan.state_anchor_chunks.clone(),
        semantic_auto: semantic_auto.clone(),
    });

    let created = unix_secs();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&st.model_name)
        .to_string();

    if stream_req {
        let stream = async_stream_sse(
            Arc::clone(&st),
            base_cache_key,
            sem_plan,
            rx,
            req_id,
            created,
            model,
            has_tools,
            include_usage,
        );
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut done_dp_idx = restored_dp.unwrap_or(0);
        let mut gen_ids: Vec<i32> = Vec::new();
        let mut lp_steps = Vec::new();

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token {
                    token_id,
                    reasoning_delta,
                    content_delta,
                    top_logprobs,
                } => {
                    if token_id >= 0 {
                        gen_ids.push(token_id);
                    }
                    reasoning.push_str(&reasoning_delta);
                    content.push_str(&content_delta);
                    if let Some(tops) = top_logprobs {
                        let tok_str = st.tokens.tok.decode(&[token_id as u32], false).unwrap_or_default();
                        let tok_lp = tops
                            .iter()
                            .find(|&&(id, _)| id == token_id)
                            .map(|&(_, lp)| lp)
                            .unwrap_or(0.0);
                        let top_arr: Vec<Value> = tops
                            .into_iter()
                            .map(|(id, lp)| {
                                let s = st.tokens.tok.decode(&[id as u32], false).unwrap_or_default();
                                json!({
                                    "token": s,
                                    "logprob": lp,
                                    "bytes": s.as_bytes(),
                                })
                            })
                            .collect();
                        lp_steps.push(json!({
                            "token": tok_str,
                            "logprob": tok_lp,
                            "bytes": tok_str.as_bytes(),
                            "top_logprobs": top_arr,
                        }));
                    }
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    reasoning_tokens: rt,
                    cached_prompt_tokens: cp,
                    dp_idx,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    reasoning_tokens = rt;
                    cached_tokens = cp;
                    done_dp_idx = dp_idx;
                    break;
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": e}})),
                    )
                        .into_response();
                }
            }
        }

        let mut spill_ids = base_cache_key;
        spill_ids.extend_from_slice(&gen_ids);
        st.anchor_registry
            .record_anchors(&req_id, Some(done_dp_idx), &spill_ids, &sem_plan.anchors);
        let cp_report = build_checkpoint_report(prompt_tokens, cached_tokens, &sem_plan.anchors);
        spawn_auto_tiered_spill(Arc::clone(&st), spill_ids, done_dp_idx, sem_plan);

        let (visible_content, tool_calls) = if has_tools {
            parse_dsv41_tool_calls(&content)
        } else {
            (content, Vec::new())
        };
        if !tool_calls.is_empty() {
            finish_reason = "tool_calls".to_string();
        }

        let mut msg = json!({
            "role": "assistant",
            "content": if visible_content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(visible_content) },
        });
        if !reasoning.is_empty() {
            msg["reasoning"] = Value::String(reasoning.clone());
            msg["reasoning_content"] = Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = serde_json::to_value(&tool_calls).unwrap_or(Value::Null);
        }

        let mut choice = json!({
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        });
        if sampling.top_logprobs > 0 {
            choice["logprobs"] = json!({ "content": lp_steps });
        }

        let mut usage = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
            },
            "completion_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            }
        });
        if !cp_report.anchors.is_empty() || cp_report.restored_boundary_id.is_some() {
            usage["semantic_checkpoint"] = serde_json::to_value(&cp_report).unwrap_or(Value::Null);
        }

        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [choice],
            "usage": usage
        }))
        .into_response()
    }
}

#[allow(clippy::too_many_arguments)]
fn async_stream_sse(
    st: Arc<ServerState>,
    base_cache_key: Vec<i32>,
    sem_plan: SemanticScanPlan,
    rx: mpsc::UnboundedReceiver<StreamEvent>,
    req_id: String,
    created: u64,
    model: String,
    has_tools: bool,
    include_usage: bool,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    let (out_tx, out_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let mut rx = rx;
        let mut first = true;
        let mut tc_filter = ToolCallStreamFilter::default();
        let mut gen_ids: Vec<i32> = Vec::new();

        loop {
            let ev = tokio::select! {
                biased;
                _ = out_tx.closed() => break,
                maybe = rx.recv() => match maybe {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                StreamEvent::Token {
                    token_id,
                    reasoning_delta,
                    content_delta,
                    ..
                } => {
                    if token_id >= 0 {
                        gen_ids.push(token_id);
                    }
                    let visible = if has_tools {
                        tc_filter.push(&content_delta)
                    } else {
                        content_delta
                    };
                    if reasoning_delta.is_empty() && visible.is_empty() && !first {
                        continue;
                    }
                    let mut delta = json!({});
                    if first {
                        delta["role"] = json!("assistant");
                        first = false;
                    }
                    if !reasoning_delta.is_empty() {
                        delta["reasoning_content"] = json!(reasoning_delta);
                    }
                    if !visible.is_empty() {
                        delta["content"] = json!(visible);
                    }
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": Value::Null,
                        }]
                    });
                    if out_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                        break;
                    }
                }
                StreamEvent::Done {
                    mut finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    cached_prompt_tokens,
                    dp_idx,
                } => {
                    let mut spill_ids = base_cache_key;
                    spill_ids.extend_from_slice(&gen_ids);
                    st.anchor_registry.record_anchors(
                        &req_id,
                        Some(dp_idx),
                        &spill_ids,
                        &sem_plan.anchors,
                    );
                    spawn_auto_tiered_spill(Arc::clone(&st), spill_ids, dp_idx, sem_plan);
                    if has_tools {
                        let (tail, calls) = tc_filter.finish();
                        if !tail.is_empty() {
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": tail },
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = out_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }
                        if !calls.is_empty() {
                            finish_reason = "tool_calls".to_string();
                            let tc_deltas: Vec<Value> = calls
                                .into_iter()
                                .enumerate()
                                .map(|(idx, c)| {
                                    json!({
                                        "index": idx,
                                        "id": c.id,
                                        "type": c.call_type,
                                        "function": {
                                            "name": c.function.name,
                                            "arguments": c.function.arguments,
                                        }
                                    })
                                })
                                .collect();
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "tool_calls": tc_deltas },
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = out_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }
                    }

                    let final_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }]
                    });
                    let _ = out_tx.send(Ok(Event::default().data(final_chunk.to_string())));

                    if include_usage {
                        let usage_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": cached_prompt_tokens,
                                },
                                "completion_tokens_details": {
                                    "reasoning_tokens": reasoning_tokens,
                                }
                            }
                        });
                        let _ = out_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                    }
                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
                StreamEvent::Error(e) => {
                    let err = json!({"error": {"message": e}});
                    let _ = out_tx.send(Ok(Event::default().data(err.to_string())));
                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
            }
        }
    });
    UnboundedReceiverStream::new(out_rx).map(|item| item)
}

// ============================================================================
// Native Engine-Level OASP Endpoints (`/v1/oasp/*`)
//   - Prefill-only APC warmup (`max_tokens=0`, exact thinking/effort, zero decode)
//   - Physical HBM KV-block pinning & unpinning (`PrefixBlockManager`)
//   - Delta continuation chat (`parent_ctx_id` + `delta_messages`, sticky DP, auto tool_wait pin)
// ============================================================================

async fn oasp_kv_stats(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let replicas = st.scheduler.kv_stats().await;
    let stored_contexts = st.oasp_ctxs.read().await.entries.len();
    let (l2_ram_kv, l3_ssd_kv) = st.tiered_kv.stats_json();
    Json(json!({
        "engine": "ominix-ascend-rust",
        "oasp_native": true,
        "node_id": st.node_id,
        "nnodes": st.mode.nnodes,
        "world_size": st.mode.world_size(),
        "dp_size": st.mode.dp_size(),
        "kdn_profile_id": st.kdn_profile_id,
        "stored_contexts": stored_contexts,
        "replicas": replicas,
        "l2_ram_kv": l2_ram_kv,
        "l3_ssd_kv": l3_ssd_kv,
        "reprioritize_total": st.scheduler.metrics.oasp_reprioritize_total.load(Ordering::Relaxed),
    }))
}

async fn oasp_reprioritize(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(task_id) = body
        .get("task_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Missing 'task_id'"}})),
        )
            .into_response();
    };
    let (priority, _) = parse_schedule_priority(&body);
    let updated = st
        .scheduler
        .reprioritize(task_id.to_string(), priority)
        .await;
    Json(json!({
        "ok": true,
        "task_id": task_id,
        "priority": priority,
        "updated": updated,
    }))
    .into_response()
}

/// Spill resident Ascend HBM KV chunks -> lossless `LMKDN001` (`WireDType::Bf16`) frames in
/// L2 Host RAM (`L15HostRam`) + L3 NVMe SSD (`L2LocalNvme`), honoring semantic anchor SWA retention
/// and per-chunk spillover directives (`SkipSpill`, `RamOnly`, `RamAndSsd`).
async fn perform_tiered_spill(
    st: &Arc<ServerState>,
    prompt_tokens: Vec<i32>,
    preferred_dp: Option<usize>,
    demote_to_ssd_only: bool,
    is_auto: bool,
    sem_plan: Option<&SemanticScanPlan>,
) -> Result<(usize, usize, usize, usize, Vec<String>), String> {
    let hasher = PrefixChainHasher::new(
        &st.model_name,
        &st.kdn_profile_id,
        DSV41_DEFAULT_BLOCK_TOKENS,
    )
    .map_err(|e| format!("{e}"))?;
    let cids = hasher.hash_all_full_blocks(&prompt_tokens);
    if cids.is_empty() {
        return Ok((preferred_dp.unwrap_or(0), 0, 0, 0, Vec::new()));
    }

    let last_c_idx = cids.len().saturating_sub(1);
    let mut swa_chunk_indices: HashSet<usize> = sem_plan
        .map(|p| p.state_anchor_chunks.clone())
        .unwrap_or_default();
    swa_chunk_indices.insert(last_c_idx);

    let mut skip_ids = HashSet::new();
    let mut directive_by_cid: HashMap<ChunkId, SpillTierDirective> = HashMap::with_capacity(cids.len());
    let mut skipped_ephemeral = 0u64;

    for (c_idx, &cid) in cids.iter().enumerate() {
        let directive = sem_plan
            .map(|p| p.spill_directive_for_chunk(c_idx))
            .unwrap_or(SpillTierDirective::Default);
        if is_auto
            && matches!(
                directive,
                SpillTierDirective::SkipSpill | SpillTierDirective::HbmOnly
            )
        {
            skip_ids.insert(cid);
            skipped_ephemeral += 1;
            continue;
        }
        directive_by_cid.insert(cid, directive);
        let want_swa = swa_chunk_indices.contains(&c_idx);
        if let Some((_tier, meta)) = st.tiered_kv.lookup_meta(&cid) {
            if !want_swa || meta.has_swa {
                skip_ids.insert(cid);
            }
        }
    }
    if skipped_ephemeral > 0 {
        st.tiered_kv
            .skipped_ephemeral_chunks
            .fetch_add(skipped_ephemeral, Ordering::Relaxed);
    }

    let gathered = if skip_ids.len() == cids.len() {
        crate::scheduler::TieredSpillGathered {
            dp_idx: preferred_dp.unwrap_or(0),
            total_resident_chunks: cids.len(),
            gathered: Vec::new(),
        }
    } else {
        st.scheduler
            .tiered_spill_gather(
                prompt_tokens,
                preferred_dp,
                skip_ids,
                true,
                swa_chunk_indices,
                st.model_name.clone(),
                st.kdn_profile_id.clone(),
            )
            .await?
    };

    let dp_idx = gathered.dp_idx;
    let total_resident = gathered.total_resident_chunks;
    let host_chunks = gathered.gathered;
    let tiered_kv = Arc::clone(&st.tiered_kv);
    let cids_for_demote = cids.clone();

    let (spilled_chunks, spilled_bytes, chunk_ids_out) =
        tokio::task::spawn_blocking(move || -> Result<(usize, usize, Vec<String>), String> {
            // Parallel lossless BF16 LMKDN001 encoding across CPU cores
            let encoded: Vec<(ChunkId, lmkdn::codec::KdnChunkFrame)> = host_chunks
                .par_iter()
                .map(|host| {
                    encode_dsv41_chunk_bf16_lossless(host)
                        .map(|f| (host.chunk_id, f))
                        .map_err(|e| format!("encode lossless BF16 LMKDN001: {e:#}"))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let mut n_chunks = 0usize;
            let mut n_bytes = 0usize;
            let mut out_ids = Vec::with_capacity(encoded.len());
            for (cid, frame) in encoded {
                let directive = directive_by_cid
                    .get(&cid)
                    .copied()
                    .unwrap_or(SpillTierDirective::Default);
                let written = tiered_kv
                    .put_frame_with_directive(&frame, directive)
                    .map_err(|e| format!("tiered_kv put_frame_with_directive: {e:#}"))?;
                if written > 0 {
                    n_chunks += 1;
                    n_bytes += written;
                    out_ids.push(cid.to_hex());
                }
            }
            if demote_to_ssd_only && tiered_kv.ssd_enabled() {
                for cid in &cids_for_demote {
                    let dir = directive_by_cid
                        .get(cid)
                        .copied()
                        .unwrap_or(SpillTierDirective::Default);
                    if dir != SpillTierDirective::RamOnly && dir != SpillTierDirective::SkipSpill {
                        let _ = tiered_kv.demote_ram_to_ssd(cid);
                    }
                }
            }
            Ok((n_chunks, n_bytes, out_ids))
        })
        .await
        .map_err(|e| format!("tiered spill worker join error: {e}"))??;

    if spilled_chunks > 0 {
        st.tiered_kv.spills.fetch_add(1, Ordering::Relaxed);
        if is_auto {
            st.tiered_kv.auto_spills.fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok((
        dp_idx,
        spilled_chunks,
        total_resident * DSV41_DEFAULT_BLOCK_TOKENS,
        spilled_bytes,
        chunk_ids_out,
    ))
}

/// Non-blocking background spillover hook triggered after request completion so evicted or
/// post-restart prefixes restore transparently from L2 RAM / L3 NVMe SSD without stalling inference.
fn spawn_auto_tiered_spill(
    st: Arc<ServerState>,
    cache_tokens: Vec<i32>,
    dp_idx: usize,
    sem_plan: SemanticScanPlan,
) {
    let cfg = st.tiered_kv.config();
    if !cfg.auto_spill || cache_tokens.len() < cfg.auto_spill_min_tokens {
        return;
    }
    if sem_plan.all_skip_spill() {
        let skipped = (cache_tokens.len() / DSV41_DEFAULT_BLOCK_TOKENS) as u64;
        st.tiered_kv
            .skipped_ephemeral_chunks
            .fetch_add(skipped, Ordering::Relaxed);
        return;
    }
    tokio::spawn(async move {
        let Ok(_permit) = Arc::clone(&st.auto_spill_sem).acquire_owned().await else {
            return;
        };
        if let Err(e) =
            perform_tiered_spill(&st, cache_tokens, Some(dp_idx), false, true, Some(&sem_plan))
                .await
        {
            tracing::debug!("Background auto tiered KV spill skipped: {e}");
        }
    });
}

async fn oasp_kv_tiered_spill_inner(
    st: Arc<ServerState>,
    body: Value,
    demote_to_ssd_only: bool,
) -> Response {
    let t0 = std::time::Instant::now();
    let ctx_id = body
        .get("ctx_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let unpin_after = body.get("unpin").and_then(Value::as_bool).unwrap_or(false);
    let demote = body
        .get("demote_to_ssd")
        .and_then(Value::as_bool)
        .unwrap_or(demote_to_ssd_only);
    let mut dp_hint = body
        .get("dp_idx")
        .or_else(|| body.get("dp_rank"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);

    let mut prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .filter(|v: &Vec<i32>| !v.is_empty());
    let mut stored_sem_plan: Option<SemanticScanPlan> = None;
    let mut stored_messages: Option<Vec<Value>> = None;
    let mut stored_tools: Option<Value> = None;
    let mut stored_thinking = false;
    let mut stored_effort: Option<Value> = None;
    if let Some(ref cid) = ctx_id {
        if let Some(stored) = st.oasp_ctxs.write().await.get(cid) {
            if prompt_tokens.is_none() {
                prompt_tokens = Some(stored.token_ids);
            }
            if dp_hint.is_none() {
                dp_hint = Some(stored.dp_idx);
            }
            stored_sem_plan = stored.sem_plan;
            if !stored.messages.is_empty() {
                stored_messages = Some(stored.messages);
            }
            stored_tools = stored.tools;
            stored_thinking = stored.thinking;
            stored_effort = stored.effort;
        }
    }
    if prompt_tokens.is_none() && body.get("messages").is_some() {
        let msgs_val = body.get("messages").cloned().unwrap_or(Value::Null);
        let tools_val = body.get("tools").cloned();
        let (thinking_req, effort_req) = thinking_of(&body);
        if let Ok(prepared) =
            prepare_multimodal_prompt(&st, &msgs_val, &tools_val, thinking_req, &effort_req).await
        {
            prompt_tokens = Some(prepared.cache_key_owned());
            if let Some(arr) = msgs_val.as_array() {
                stored_messages = Some(arr.clone());
            }
            stored_tools = tools_val;
            stored_thinking = thinking_req;
            stored_effort = effort_req;
        }
    }
    let Some(toks) = prompt_tokens else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Provide 'prompt_tokens', 'messages', or known 'ctx_id'"}})),
        )
            .into_response();
    };

    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let spill_sem_plan = if !explicit_specs.is_empty() {
        let msg_slice = body
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .or(stored_messages.as_deref());
        let msg_ends = msg_slice.and_then(|arr| {
            compute_message_end_tokens(
                &st,
                arr,
                &stored_tools,
                stored_thinking,
                &stored_effort,
                &explicit_specs,
            )
        });
        Some(plan_request_semantics(
            ctx_id.as_deref(),
            &toks,
            DSV41_DEFAULT_BLOCK_TOKENS,
            24,
            msg_ends.as_deref(),
            &explicit_specs,
            &semantic_auto,
            &st.semantic_vocab,
            st.swa_checkpoint_stride_chunks,
        ))
    } else {
        stored_sem_plan
    };

    let (dp_idx, spilled_chunks, spilled_tokens, spilled_bytes, chunk_ids_out) =
        match perform_tiered_spill(&st, toks, dp_hint, demote, false, spill_sem_plan.as_ref()).await
        {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"ok": false, "error": {"message": e}})),
                )
                    .into_response();
            }
        };

    let mut unpinned = false;
    if unpin_after {
        if let Some(ref cid) = ctx_id {
            unpinned = st.scheduler.unpin_ctx(cid.clone()).await;
        }
    }
    let (l2, l3) = st.tiered_kv.stats_json();
    Json(json!({
        "ok": true,
        "ctx_id": ctx_id,
        "dp_idx": dp_idx,
        "spilled_chunks": spilled_chunks,
        "spilled_tokens": spilled_tokens,
        "spilled_bytes": spilled_bytes,
        "demoted_to_ssd": demote && st.tiered_kv.ssd_enabled(),
        "unpinned": unpinned,
        "l2_stored_chunks": l2["stored_chunks"],
        "l2_stored_bytes": l2["stored_bytes"],
        "l2_branch_ram_chunks": l2["branch_ram_chunks"],
        "l3_stored_chunks": l3["stored_chunks"],
        "l3_stored_bytes": l3["stored_bytes"],
        "skipped_ephemeral_chunks": l2["skipped_ephemeral_chunks"],
        "chunk_ids": chunk_ids_out,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
    }))
    .into_response()
}

async fn oasp_kv_l2_spill(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    oasp_kv_tiered_spill_inner(st, body, false).await
}

async fn oasp_kv_l3_spill(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    oasp_kv_tiered_spill_inner(st, body, true).await
}

async fn oasp_kv_l3_flush(State(st): State<Arc<ServerState>>) -> Response {
    let t0 = std::time::Instant::now();
    let tiered_kv = Arc::clone(&st.tiered_kv);
    let res = tokio::task::spawn_blocking(move || tiered_kv.flush_ram_to_ssd())
        .await
        .map_err(|e| format!("flush task failed: {e}"))
        .and_then(|r| r.map_err(|e| format!("{e:#}")));
    match res {
        Ok(flushed) => {
            let (l2, l3) = st.tiered_kv.stats_json();
            Json(json!({
                "ok": true,
                "flushed_chunks": flushed,
                "l2_ram_kv": l2,
                "l3_ssd_kv": l3,
                "elapsed_ms": t0.elapsed().as_millis() as u64,
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": {"message": e}})),
        )
            .into_response(),
    }
}

/// Transparently restore any deeper cached prefix from L2 Host RAM or L3 NVMe SSD into HBM APC
/// (promoting SSD -> RAM -> HBM automatically). Fast-paths out in O(1) when HBM already holds
/// the prefix or when the tiered store is empty.
async fn try_restore_from_tiered_kv(
    st: &Arc<ServerState>,
    ctx_id: &str,
    prompt_tokens: &[i32],
    preferred_dp: Option<usize>,
    pin_ttl_ms: Option<u64>,
    allow_exact_end: bool,
) -> Option<crate::scheduler::KdnImportResponse> {
    let max_chunks = if allow_exact_end {
        prompt_tokens.len() / DSV41_DEFAULT_BLOCK_TOKENS
    } else {
        prompt_tokens.len().saturating_sub(1) / DSV41_DEFAULT_BLOCK_TOKENS
    };
    if max_chunks == 0 || !st.tiered_kv.has_any_objects() {
        return None;
    }

    let Ok(hasher) = PrefixChainHasher::new(
        &st.model_name,
        &st.kdn_profile_id,
        DSV41_DEFAULT_BLOCK_TOKENS,
    ) else {
        return None;
    };
    let cids = hasher.hash_all_full_blocks(&prompt_tokens[..max_chunks * DSV41_DEFAULT_BLOCK_TOKENS]);
    if cids.is_empty() {
        return None;
    }

    let (best_hbm_dp, hbm_hit_tokens) = st
        .scheduler
        .probe_hbm_prefix(prompt_tokens.to_vec(), preferred_dp)
        .await;
    let hbm_chunks = hbm_hit_tokens / DSV41_DEFAULT_BLOCK_TOKENS;

    // Find deepest contiguous prefix `0..target_chunks` available across `HBM ∪ RAM ∪ SSD`
    // whose trailing chunk carries a live `SwaWindow` so HBM APC resume is 100% zero-recompute!
    let mut target_chunks = 0usize;
    for (idx, &cid) in cids.iter().enumerate() {
        if let Some((_tier, meta)) = st.tiered_kv.lookup_meta(&cid) {
            if meta.has_swa {
                target_chunks = idx + 1;
            }
        } else if idx < hbm_chunks {
            // Chunk is already resident in HBM; keep scanning deeper chunks
        } else {
            break;
        }
    }
    if target_chunks <= hbm_chunks {
        return None;
    }

    // Load only the missing suffix chunks (`start_chunk..target_chunks`) on blocking pool!
    let start_chunk = if hbm_chunks > 0 { hbm_chunks } else { 0 };
    let target_dp = if hbm_chunks > 0 {
        Some(best_hbm_dp)
    } else {
        preferred_dp
    };
    let load_cids: Vec<ChunkId> = cids[start_chunk..target_chunks].to_vec();
    let tiered_kv = Arc::clone(&st.tiered_kv);

    let loaded = tokio::task::spawn_blocking(move || {
        tiered_kv
            .get_frames_parallel(&load_cids)
            .unwrap_or_else(|_| (Vec::new(), 0u64, 0u64))
    })
    .await
    .ok()?;

    let (frames, from_ram, from_ssd) = loaded;
    if frames.is_empty() {
        return None;
    }

    match st
        .scheduler
        .tiered_restore_frames(
            ctx_id.to_string(),
            prompt_tokens.to_vec(),
            frames,
            target_dp,
            pin_ttl_ms,
            st.model_name.clone(),
            st.kdn_profile_id.clone(),
            st.node_id.clone(),
        )
        .await
    {
        Ok(resp) => {
            if resp.hydrated_chunks > 0 {
                st.tiered_kv.restores.fetch_add(1, Ordering::Relaxed);
                st.tiered_kv
                    .restored_chunks
                    .fetch_add(resp.hydrated_chunks as u64, Ordering::Relaxed);
                st.tiered_kv
                    .restored_from_ram_chunks
                    .fetch_add(from_ram, Ordering::Relaxed);
                st.tiered_kv
                    .restored_from_ssd_chunks
                    .fetch_add(from_ssd, Ordering::Relaxed);
                tracing::info!(
                    "Auto-restored {} KV chunks ({} tokens, ram={}, ssd={}) -> HBM dp={} in {}ms",
                    resp.hydrated_chunks,
                    resp.hydrated_tokens,
                    from_ram,
                    from_ssd,
                    resp.dp_idx,
                    resp.elapsed_ms
                );
            }
            Some(resp)
        }
        Err(e) => {
            tracing::warn!("Tiered KV auto-restore failed: {e}");
            None
        }
    }
}

async fn oasp_kv_l2_restore(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let t0 = std::time::Instant::now();
    let ctx_id = body
        .get("ctx_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("l2r_{}", Uuid::new_v4().simple()));
    let preferred_dp = body
        .get("dp_idx")
        .or_else(|| body.get("dp_rank"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let pin_ttl_ms = body.get("pin_ttl_ms").and_then(Value::as_u64).or(Some(120_000));

    let mut prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .filter(|v: &Vec<i32>| !v.is_empty());
    let mut dp_hint = preferred_dp;
    if prompt_tokens.is_none() {
        if let Some(stored) = st.oasp_ctxs.write().await.get(&ctx_id) {
            prompt_tokens = Some(stored.token_ids);
            if dp_hint.is_none() {
                dp_hint = Some(stored.dp_idx);
            }
        }
    }
    if prompt_tokens.is_none() && body.get("messages").is_some() {
        let msgs_val = body.get("messages").cloned().unwrap_or(Value::Null);
        let tools_val = body.get("tools").cloned();
        let (thinking_req, effort_req) = thinking_of(&body);
        if let Ok(prepared) =
            prepare_multimodal_prompt(&st, &msgs_val, &tools_val, thinking_req, &effort_req).await
        {
            prompt_tokens = Some(prepared.cache_key_owned());
        }
    }
    let Some(toks) = prompt_tokens else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Provide 'prompt_tokens', 'messages', or known 'ctx_id'"}})),
        )
            .into_response();
    };
    match try_restore_from_tiered_kv(&st, &ctx_id, &toks, dp_hint, pin_ttl_ms, true).await {
        Some(resp) => Json(json!({
            "ok": true,
            "ctx_id": resp.ctx_id,
            "dp_idx": resp.dp_idx,
            "hydrated_chunks": resp.hydrated_chunks,
            "deduplicated_chunks": resp.deduplicated_chunks,
            "hydrated_tokens": resp.hydrated_tokens,
            "wire_bytes_imported": resp.wire_bytes_imported,
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }))
        .into_response(),
        None => Json(json!({
            "ok": false,
            "ctx_id": ctx_id,
            "hydrated_chunks": 0,
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }))
        .into_response(),
    }
}

async fn oasp_kv_l3_restore(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    oasp_kv_l2_restore(State(st), Json(body)).await
}

/// Builds the canonical `GET /v1/oasp/kv/directory` payload: compatible with direct
/// `lmkdn::KvDirectorySnapshot` deserialization AND exposes top-level `kdn_profile_id`.
pub fn build_kdn_directory_payload(snap: &KvDirectorySnapshot, kdn_profile_id: &str) -> Value {
    let mut v = serde_json::to_value(snap).unwrap_or_else(|_| json!({}));
    if let Some(obj) = v.as_object_mut() {
        obj.insert("kdn_profile_id".to_string(), json!(kdn_profile_id));
    }
    v
}

async fn oasp_kv_directory(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let mut snap = st
        .scheduler
        .kdn_directory(
            st.node_id.clone(),
            st.model_name.clone(),
            st.kdn_profile_id.clone(),
        )
        .await;
    let mut seen: HashSet<ChunkId> = snap.entries.iter().map(|e| e.chunk_id).collect();
    for entry in st
        .tiered_kv
        .directory_entries(&st.model_name, &st.kdn_profile_id)
    {
        if seen.insert(entry.chunk_id) {
            snap.entries.push(entry);
        }
    }
    snap.entries.sort_by(|a, b| {
        a.prefix_tokens
            .cmp(&b.prefix_tokens)
            .then(a.chunk_id.cmp(&b.chunk_id))
    });
    Json(build_kdn_directory_payload(&snap, &st.kdn_profile_id))
}

async fn oasp_kv_export(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let ctx_id = body
        .get("ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);
    let mut preferred_dp = body
        .get("dp_idx")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    let mut prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect::<Vec<i32>>()
        })
        .filter(|v| !v.is_empty());

    if prompt_tokens.is_none() {
        if let Some(ref cid) = ctx_id {
            match st.oasp_ctxs.write().await.get(cid) {
                Some(stored) => {
                    if preferred_dp.is_none() {
                        preferred_dp = Some(stored.dp_idx);
                    }
                    prompt_tokens = Some(stored.token_ids);
                }
                None => {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({
                            "ok": false,
                            "error": {
                                "code": "ctx_not_found",
                                "message": format!("ctx_id '{cid}' not found")
                            }
                        })),
                    )
                        .into_response();
                }
            }
        }
    }

    let chunk_ids: Option<Vec<ChunkId>> = match body.get("chunk_ids").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => {
            let mut parsed = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(hex) = item.as_str() else {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"ok": false, "error": {"message": "chunk_ids elements must be 64-char hex strings"}})),
                    )
                        .into_response();
                };
                match ChunkId::from_hex(hex) {
                    Ok(cid) => parsed.push(cid),
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"ok": false, "error": {"message": format!("invalid chunk_id '{hex}': {e}")}})),
                        )
                            .into_response();
                    }
                }
            }
            Some(parsed)
        }
        _ => None,
    };

    if prompt_tokens.is_none() && chunk_ids.is_none() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Provide 'ctx_id', 'prompt_tokens', or 'chunk_ids'"}})),
        )
            .into_response();
    }

    let policy = match parse_transfer_policy(body.get("policy").and_then(|v| v.as_str())) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"ok": false, "error": {"message": format!("{e}")}})),
            )
                .into_response();
        }
    };
    let bitplane = body.get("bitplane").and_then(|v| v.as_bool());
    let target_tcp_addr = body
        .get("target_tcp_addr")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let target_node_id = body
        .get("target_node_id")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let return_base64 = body
        .get("return_base64")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| target_tcp_addr.is_none());

    let req = KdnExportRequest {
        ctx_id,
        prompt_tokens,
        chunk_ids,
        preferred_dp,
        policy,
        bitplane,
        target_tcp_addr,
        target_node_id,
        return_base64,
        model_id: st.model_name.clone(),
        profile_id: st.kdn_profile_id.clone(),
        node_id: st.node_id.clone(),
    };

    match st.scheduler.kdn_export(req).await {
        Ok(resp) => Json(serde_json::to_value(&resp).unwrap_or_else(|_| json!({"ok": true}))).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": e}})),
        )
            .into_response(),
    }
}

async fn oasp_kv_import(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let ctx_id = body
        .get("ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("kdn_{}", Uuid::new_v4().simple()));
    let preferred_dp = body
        .get("dp_idx")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let pin_ttl_ms = body
        .get("pin_ttl_ms")
        .and_then(|v| v.as_u64())
        .or(Some(120_000));

    let prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect::<Vec<i32>>()
        })
        .filter(|v| !v.is_empty());

    let mut chunks_base64: Vec<String> = Vec::new();
    if let Some(arr) = body.get("chunks_base64").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                chunks_base64.push(s.to_string());
            }
        }
    }
    if let Some(arr) = body.get("chunks").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                chunks_base64.push(s.to_string());
            } else if let Some(s) = item.get("frame_base64").and_then(|v| v.as_str()) {
                chunks_base64.push(s.to_string());
            }
        }
    }

    let source_tcp_addr = body
        .get("source_tcp_addr")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut chunk_ids: Vec<ChunkId> = Vec::new();
    if let Some(arr) = body.get("chunk_ids").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(hex) = item.as_str() else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"ok": false, "error": {"message": "chunk_ids elements must be 64-char hex strings"}})),
                )
                    .into_response();
            };
            match ChunkId::from_hex(hex) {
                Ok(cid) => chunk_ids.push(cid),
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"ok": false, "error": {"message": format!("invalid chunk_id '{hex}': {e}")}})),
                    )
                        .into_response();
                }
            }
        }
    }

    if chunks_base64.is_empty() && (source_tcp_addr.is_none() || chunk_ids.is_empty()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": {
                    "message": "Provide 'chunks_base64' / 'chunks' or ('source_tcp_addr' + 'chunk_ids')"
                }
            })),
        )
            .into_response();
    }

    let prompt_tokens_for_store = prompt_tokens.clone();
    let req = KdnImportRequest {
        ctx_id: ctx_id.clone(),
        prompt_tokens,
        chunks_base64,
        source_tcp_addr,
        chunk_ids,
        preferred_dp,
        pin_ttl_ms,
        model_id: st.model_name.clone(),
        profile_id: st.kdn_profile_id.clone(),
        node_id: st.node_id.clone(),
    };

    match st.scheduler.kdn_import(req).await {
        Ok(resp) => {
            if let Some(toks) = prompt_tokens_for_store {
                st.oasp_ctxs.write().await.insert(StoredEngineCtx {
                    ctx_id: resp.ctx_id.clone(),
                    dp_idx: resp.dp_idx,
                    messages: Vec::new(),
                    tools: None,
                    thinking: false,
                    effort: None,
                    token_ids: toks,
                    sem_plan: None,
                    last_used_ms: unix_ms(),
                });
            }
            Json(serde_json::to_value(&resp).unwrap_or_else(|_| json!({"ok": true}))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": e}})),
        )
            .into_response(),
    }
}

async fn oasp_pin(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let Some(ctx_id) = body.get("ctx_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Missing 'ctx_id'"}})),
        )
            .into_response();
    };
    let ttl_ms = body
        .get("ttl_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(60_000)
        .clamp(1_000, 600_000);
    let stored = st.oasp_ctxs.write().await.get(ctx_id);
    let Some(ctx) = stored else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": {"code": "ctx_not_found", "message": format!("ctx_id '{ctx_id}' not found")}})),
        )
            .into_response();
    };
    let res = st
        .scheduler
        .pin_ctx(ctx.ctx_id, ctx.token_ids, Some(ctx.dp_idx), ttl_ms)
        .await;
    Json(json!({
        "ok": res.ok,
        "ctx_id": ctx_id,
        "dp_idx": res.dp_idx,
        "pinned_tokens": res.pinned_tokens,
        "pinned_swa_blocks": res.pinned_swa_blocks,
        "ttl_ms": ttl_ms,
    }))
    .into_response()
}

async fn oasp_unpin(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let Some(ctx_id) = body.get("ctx_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Missing 'ctx_id'"}})),
        )
            .into_response();
    };
    let drop_ctx = body.get("drop").and_then(|v| v.as_bool()).unwrap_or(false);
    let unpinned = st.scheduler.unpin_ctx(ctx_id.to_string()).await;
    let dropped = if drop_ctx {
        st.oasp_ctxs.write().await.remove(ctx_id)
    } else {
        false
    };
    Json(json!({
        "ok": true,
        "ctx_id": ctx_id,
        "unpinned": unpinned,
        "dropped": dropped,
    }))
    .into_response()
}

async fn resolve_oasp_messages(
    st: &ServerState,
    body: &Value,
) -> Result<(Vec<Value>, Option<Value>, Option<usize>, Option<String>, bool, Option<Value>), (StatusCode, Value)> {
    let parent_id = body
        .get("parent_ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);

    let (mut messages, inherited_tools, preferred_dp, inherited_thinking, inherited_effort) =
        if let Some(ref pid) = parent_id {
            let direct = st.oasp_ctxs.write().await.get(pid);
            let resolved = match direct {
                Some(p) => Some(p),
                None => {
                    // Allow agents to fork directly by semantic `boundary_id` (e.g. `parent_ctx_id: "repo_v1"`).
                    if let Some(anchor) = st.anchor_registry.get(pid) {
                        if let Some(ref linked_cid) = anchor.record.ctx_id {
                            st.oasp_ctxs.write().await.get(linked_cid)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };
            match resolved {
                Some(p) => (p.messages, p.tools, Some(p.dp_idx), Some(p.thinking), p.effort),
                None => {
                    // If caller also supplied full fallback `messages`, use them transparently;
                    // otherwise return 409 ctx_not_found so gateway can retry with full history.
                    if let Some(arr) = body.get("messages").and_then(|v| v.as_array()) {
                        (arr.clone(), None, None, None, None)
                    } else {
                        return Err((
                            StatusCode::CONFLICT,
                            json!({"error": {"code": "ctx_not_found", "message": format!("parent_ctx_id '{pid}' not found")}}),
                        ));
                    }
                }
            }
        } else if let Some(arr) = body.get("messages").and_then(|v| v.as_array()) {
            (arr.clone(), None, None, None, None)
        } else {
            (Vec::new(), None, None, None, None)
        };

    if let Some(delta) = body.get("delta_messages").and_then(|v| v.as_array()) {
        messages.extend(delta.iter().cloned());
    }
    if messages.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": "Missing 'messages' or 'delta_messages'"}}),
        ));
    }

    let tools = body
        .get("tools")
        .filter(|v| !v.is_null())
        .cloned()
        .or(inherited_tools);

    let has_explicit_thinking = body.get("thinking").is_some()
        || body.get("thinking_mode").is_some()
        || body.get("enable_thinking").is_some()
        || body.get("reasoning_effort").is_some()
        || body.get("chat_template_kwargs").is_some();

    let (thinking, effort) = if has_explicit_thinking {
        thinking_of(body)
    } else if let Some(t) = inherited_thinking {
        (t, inherited_effort)
    } else {
        thinking_of(body)
    };

    Ok((messages, tools, preferred_dp, parent_id, thinking, effort))
}

/// OpenAI-compatible 400 response when prompt tokens exceed `max_model_len`.
/// Matches client context-compaction triggers (`code: "context_length_exceeded"` + standard message).
fn context_length_exceeded_response(prompt_len: usize, max_model_len: usize) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": format!(
                    "This model's maximum context length is {max_model_len} tokens. However, you requested {prompt_len} tokens ({prompt_len} in the messages, 0 in the completion). Please reduce the length of the messages."
                ),
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }
        })),
    )
        .into_response()
}

async fn oasp_warm(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let direct_prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect::<Vec<i32>>()
        })
        .filter(|v| !v.is_empty());

    let (messages, tools, preferred_dp, parent_id, thinking, effort, prompt_ids, cache_ids, vision_embeds, stored_ids) =
        if let Some(toks) = direct_prompt_tokens {
            let dp = body
                .get("dp_idx")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            let stored = toks.clone();
            (Vec::new(), None, dp, None, false, None, toks, None, None, stored)
        } else {
            let (messages, tools, preferred_dp, parent_id, thinking, effort) =
                match resolve_oasp_messages(&st, &body).await {
                    Ok(v) => v,
                    Err((status, err)) => return (status, Json(err)).into_response(),
                };
            let msg_val = Value::Array(messages.clone());
            let prepared = match prepare_multimodal_prompt(&st, &msg_val, &tools, thinking, &effort).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let stored = prepared.cache_key_owned();
            (
                messages,
                tools,
                preferred_dp,
                parent_id,
                thinking,
                effort,
                prepared.prompt_ids,
                prepared.cache_ids,
                prepared.vision_embeds,
                stored,
            )
        };

    let ctx_id = body
        .get("ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("octx_{}", Uuid::new_v4().simple()));
    let pin_ttl_ms = body
        .get("pin_ttl_ms")
        .and_then(|v| v.as_u64())
        .map(|v| v.clamp(1_000, 600_000));
    let is_async = body.get("async").and_then(|v| v.as_bool()).unwrap_or(false);

    let (priority, task_id) = parse_schedule_priority(&body);
    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let msg_ends = compute_message_end_tokens(&st, &messages, &tools, thinking, &effort, &explicit_specs);
    let sem_plan = plan_request_semantics(
        Some(&ctx_id),
        &stored_ids,
        DSV41_DEFAULT_BLOCK_TOKENS,
        24,
        msg_ends.as_deref(),
        &explicit_specs,
        &semantic_auto,
        &st.semantic_vocab,
        st.swa_checkpoint_stride_chunks,
    );
    let effective_pin_ttl = pin_ttl_ms
        .or(sem_plan.max_boundary_pin_ttl_ms)
        .map(|v| v.clamp(1_000, 600_000));
    let restored_dp = try_restore_from_tiered_kv(
        &st,
        &ctx_id,
        &stored_ids,
        preferred_dp,
        effective_pin_ttl,
        true,
    )
    .await
    .map(|r| r.dp_idx)
    .or(preferred_dp);
    let (tx, mut rx) = mpsc::unbounded_channel();
    st.scheduler.submit(GenerateRequest {
        prompt_ids,
        cache_ids,
        vision_embeds,
        thinking,
        sampling: SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        tx,
        warm_only: true,
        preferred_dp: restored_dp,
        pin_ctx_id: effective_pin_ttl.map(|_| ctx_id.clone()),
        pin_ttl_ms: effective_pin_ttl,
        unpin_ctx_id: None,
        priority,
        task_id,
        anchor_swa_chunks: sem_plan.state_anchor_chunks.clone(),
        semantic_auto: semantic_auto.clone(),
    });

    if is_async {
        let prompt_len_out = stored_ids.len();
        let st_c = Arc::clone(&st);
        let cid_c = ctx_id.clone();
        let anchors_out = sem_plan.anchors.clone();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let StreamEvent::Done { dp_idx, .. } = ev {
                    let spill_ids = stored_ids.clone();
                    st_c.anchor_registry.record_anchors(
                        &cid_c,
                        Some(dp_idx),
                        &spill_ids,
                        &sem_plan.anchors,
                    );
                    st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                        ctx_id: cid_c,
                        dp_idx,
                        messages,
                        tools,
                        thinking,
                        effort,
                        token_ids: stored_ids,
                        sem_plan: Some(sem_plan.clone()),
                        last_used_ms: unix_ms(),
                    });
                    spawn_auto_tiered_spill(Arc::clone(&st_c), spill_ids, dp_idx, sem_plan);
                    break;
                }
            }
        });
        return Json(json!({
            "ok": true,
            "ctx_id": ctx_id,
            "async": true,
            "prompt_tokens": prompt_len_out,
            "anchors": anchors_out,
        }))
        .into_response();
    }

    let mut dp_idx_out = restored_dp.unwrap_or(0);
    let mut prompt_tokens = stored_ids.len();
    let mut cached_tokens = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Done {
                dp_idx,
                prompt_tokens: pt,
                cached_prompt_tokens: cp,
                ..
            } => {
                dp_idx_out = dp_idx;
                prompt_tokens = pt;
                cached_tokens = cp;
                break;
            }
            StreamEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"ok": false, "error": {"message": e}})),
                )
                    .into_response();
            }
            StreamEvent::Token { .. } => {}
        }
    }

    let spill_ids = stored_ids.clone();
    st.anchor_registry
        .record_anchors(&ctx_id, Some(dp_idx_out), &spill_ids, &sem_plan.anchors);
    let cp_report = build_checkpoint_report(prompt_tokens, cached_tokens, &sem_plan.anchors);
    let anchors_out = sem_plan.anchors.clone();
    st.oasp_ctxs.write().await.insert(StoredEngineCtx {
        ctx_id: ctx_id.clone(),
        dp_idx: dp_idx_out,
        messages,
        tools,
        thinking,
        effort,
        token_ids: stored_ids,
        sem_plan: Some(sem_plan.clone()),
        last_used_ms: unix_ms(),
    });
    spawn_auto_tiered_spill(Arc::clone(&st), spill_ids, dp_idx_out, sem_plan);
    if let Some(pid) = parent_id {
        let _ = pid; // parent stays untouched on fork
    }

    Json(json!({
        "ok": true,
        "ctx_id": ctx_id,
        "dp_idx": dp_idx_out,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "pinned": effective_pin_ttl.is_some(),
        "anchors": anchors_out,
        "semantic_checkpoint": cp_report,
    }))
    .into_response()
}

async fn oasp_chat(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let (messages, tools, preferred_dp, parent_id, thinking, effort) =
        match resolve_oasp_messages(&st, &body).await {
            Ok(v) => v,
            Err((status, err)) => return (status, Json(err)).into_response(),
        };

    let has_tools = tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let msg_val = Value::Array(messages.clone());
    let prepared = match prepare_multimodal_prompt(&st, &msg_val, &tools, thinking, &effort).await {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let max_allowed = st.max_model_len.saturating_sub(prepared.prompt_ids.len()).max(1);
    let sampling = parse_sampling(&body, max_allowed);
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let out_ctx_id = body
        .get("ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("octx_{}", Uuid::new_v4().simple()));
    let explicit_pin_ttl = body
        .get("pin_ttl_ms")
        .and_then(|v| v.as_u64())
        .map(|v| v.clamp(1_000, 600_000));
    let tool_wait_pin_ttl = body
        .get("pin_on_tool_calls_ttl_ms")
        .and_then(|v| v.as_u64())
        .map(|v| v.clamp(1_000, 600_000));
    // Pin atomically in scheduler Phase 5c BEFORE releasing active blocks (zero eviction race window!).
    // If finish_reason != "tool_calls" and no explicit_pin_ttl was requested, release immediately after Done.
    let sched_pin_ttl = explicit_pin_ttl.or(tool_wait_pin_ttl);

    let (priority, task_id) = parse_schedule_priority(&body);
    let base_prompt_ids = prepared.cache_key_owned();
    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let msg_ends = compute_message_end_tokens(&st, &messages, &tools, thinking, &effort, &explicit_specs);
    let sem_plan = plan_request_semantics(
        Some(&out_ctx_id),
        &base_prompt_ids,
        DSV41_DEFAULT_BLOCK_TOKENS,
        24,
        msg_ends.as_deref(),
        &explicit_specs,
        &semantic_auto,
        &st.semantic_vocab,
        st.swa_checkpoint_stride_chunks,
    );
    let sched_pin_ttl = sched_pin_ttl.or_else(|| {
        sem_plan
            .max_boundary_pin_ttl_ms
            .map(|v| v.clamp(1_000, 600_000))
    });
    // Transparently restore any matching KV chunks from L2 Host RAM / L3 NVMe SSD into HBM APC!
    let effective_dp = try_restore_from_tiered_kv(
        &st,
        &out_ctx_id,
        &base_prompt_ids,
        preferred_dp,
        sched_pin_ttl,
        false,
    )
    .await
    .map(|r| r.dp_idx)
    .or(preferred_dp);
    let (tx, rx) = mpsc::unbounded_channel();
    st.scheduler.submit(GenerateRequest {
        prompt_ids: prepared.prompt_ids,
        cache_ids: prepared.cache_ids,
        vision_embeds: prepared.vision_embeds,
        thinking,
        sampling,
        tx,
        warm_only: false,
        preferred_dp: effective_dp,
        pin_ctx_id: sched_pin_ttl.map(|_| out_ctx_id.clone()),
        pin_ttl_ms: sched_pin_ttl,
        unpin_ctx_id: parent_id,
        priority,
        task_id,
        anchor_swa_chunks: sem_plan.state_anchor_chunks.clone(),
        semantic_auto: semantic_auto.clone(),
    });

    let req_id = format!("oaspcmpl-{}", Uuid::new_v4().simple());
    let created = unix_secs();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&st.model_name)
        .to_string();

    let (out_tx, out_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st_c = Arc::clone(&st);
    let ctx_id_for_hdr = out_ctx_id.clone();
    tokio::spawn(async move {
        let mut rx = rx;
        let mut first = true;
        let mut tc_filter = ToolCallStreamFilter::default();
        let mut acc_reasoning = String::new();
        let mut acc_visible = String::new();
        let mut gen_ids: Vec<i32> = Vec::new();

        loop {
            let ev = tokio::select! {
                biased;
                _ = out_tx.closed() => break,
                maybe = rx.recv() => match maybe {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                StreamEvent::Token {
                    token_id,
                    reasoning_delta,
                    content_delta,
                    ..
                } => {
                    if token_id >= 0 {
                        gen_ids.push(token_id);
                    }
                    acc_reasoning.push_str(&reasoning_delta);
                    let visible = if has_tools {
                        tc_filter.push(&content_delta)
                    } else {
                        content_delta
                    };
                    acc_visible.push_str(&visible);
                    if reasoning_delta.is_empty() && visible.is_empty() && !first {
                        continue;
                    }
                    let mut delta = json!({});
                    if first {
                        delta["role"] = json!("assistant");
                        first = false;
                    }
                    if !reasoning_delta.is_empty() {
                        delta["reasoning_content"] = json!(reasoning_delta);
                    }
                    if !visible.is_empty() {
                        delta["content"] = json!(visible);
                    }
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": Value::Null,
                        }]
                    });
                    if out_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                        break;
                    }
                }
                StreamEvent::Done {
                    mut finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    cached_prompt_tokens,
                    dp_idx,
                } => {
                    let mut final_tool_calls: Vec<Value> = Vec::new();
                    if has_tools {
                        let (tail, calls) = tc_filter.finish();
                        if !tail.is_empty() {
                            acc_visible.push_str(&tail);
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": tail },
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = out_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }
                        if !calls.is_empty() {
                            finish_reason = "tool_calls".to_string();
                            let tc_deltas: Vec<Value> = calls
                                .into_iter()
                                .enumerate()
                                .map(|(idx, c)| {
                                    final_tool_calls.push(json!({
                                        "id": c.id,
                                        "type": c.call_type,
                                        "function": {
                                            "name": c.function.name,
                                            "arguments": c.function.arguments,
                                        }
                                    }));
                                    json!({
                                        "index": idx,
                                        "id": c.id,
                                        "type": c.call_type,
                                        "function": {
                                            "name": c.function.name,
                                            "arguments": c.function.arguments,
                                        }
                                    })
                                })
                                .collect();
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "tool_calls": tc_deltas },
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = out_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }
                    }

                    // If we speculatively pinned for `tool_calls` only, unpin immediately on final EndTurn!
                    let kept_pinned = if explicit_pin_ttl.is_some() {
                        true
                    } else if tool_wait_pin_ttl.is_some() {
                        if finish_reason == "tool_calls" {
                            true
                        } else {
                            st_c.scheduler.unpin_ctx(out_ctx_id.clone()).await;
                            false
                        }
                    } else {
                        false
                    };

                    // Persist engine-side context for zero-retransmission delta continuation on next turn
                    let mut saved_messages = messages;
                    let mut assistant_msg = json!({
                        "role": "assistant",
                        "content": if acc_visible.is_empty() && !final_tool_calls.is_empty() {
                            Value::Null
                        } else {
                            Value::String(acc_visible)
                        },
                    });
                    if !acc_reasoning.is_empty() {
                        assistant_msg["reasoning_content"] = Value::String(acc_reasoning);
                    }
                    if !final_tool_calls.is_empty() {
                        assistant_msg["tool_calls"] = Value::Array(final_tool_calls);
                    }
                    saved_messages.push(assistant_msg);

                    let mut all_ids = base_prompt_ids;
                    all_ids.extend_from_slice(&gen_ids);
                    let spill_ids = all_ids.clone();
                    st_c.anchor_registry.record_anchors(
                        &out_ctx_id,
                        Some(dp_idx),
                        &spill_ids,
                        &sem_plan.anchors,
                    );
                    let cp_report = build_checkpoint_report(
                        prompt_tokens,
                        cached_prompt_tokens,
                        &sem_plan.anchors,
                    );
                    let anchors_out = sem_plan.anchors.clone();
                    st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                        ctx_id: out_ctx_id.clone(),
                        dp_idx,
                        messages: saved_messages,
                        tools,
                        thinking,
                        effort,
                        token_ids: all_ids,
                        sem_plan: Some(sem_plan.clone()),
                        last_used_ms: unix_ms(),
                    });
                    spawn_auto_tiered_spill(Arc::clone(&st_c), spill_ids, dp_idx, sem_plan);

                    let final_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }]
                    });
                    let _ = out_tx.send(Ok(Event::default().data(final_chunk.to_string())));

                    if include_usage {
                        let usage_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": cached_prompt_tokens,
                                },
                                "completion_tokens_details": {
                                    "reasoning_tokens": reasoning_tokens,
                                },
                                "semantic_checkpoint": cp_report,
                            },
                            "ominix_ctx": {
                                "ctx_id": out_ctx_id,
                                "dp_idx": dp_idx,
                                "pinned": kept_pinned,
                                "anchors": anchors_out,
                            }
                        });
                        let _ = out_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                    }
                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
                StreamEvent::Error(e) => {
                    let err = json!({"error": {"message": e}});
                    let _ = out_tx.send(Ok(Event::default().data(err.to_string())));
                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
            }
        }
    });

    let mut resp = Sse::new(UnboundedReceiverStream::new(out_rx).map(|item| item))
        .keep_alive(KeepAlive::default())
        .into_response();
    if let Ok(hv) = HeaderValue::from_str(&ctx_id_for_hdr) {
        resp.headers_mut().insert("x-ominix-ctx-id", hv);
    }
    resp
}

#[derive(serde::Deserialize, Default)]
struct AnchorListQuery {
    ctx_id: Option<String>,
}

/// `GET /v1/oasp/anchors[?ctx_id=...]` — list registered semantic boundary anchors.
async fn oasp_anchors_list(
    State(st): State<Arc<ServerState>>,
    Query(q): Query<AnchorListQuery>,
) -> Response {
    let anchors = st.anchor_registry.list(q.ctx_id.as_deref());
    Json(json!({ "anchors": anchors })).into_response()
}

/// `POST /v1/oasp/anchor/prefetch` — promote a semantic anchor's KV chunks from L3 SSD / L2 RAM
/// back into L1 HBM APC ahead of the next agent turn (e.g. during tool execution).
async fn oasp_anchor_prefetch(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let t0 = std::time::Instant::now();
    let boundary_id = body
        .get("boundary_id")
        .or_else(|| body.get("anchor_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let req_ctx_id = body
        .get("ctx_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let pin_ttl_ms = body.get("pin_ttl_ms").and_then(Value::as_u64);

    let (resolved_ctx_id, toks, dp_hint) = if let Some(ref bid) = boundary_id {
        if let Some(entry) = st.anchor_registry.get(bid) {
            (
                entry.record.ctx_id.unwrap_or_else(|| bid.clone()),
                entry.token_ids,
                entry.record.dp_idx,
            )
        } else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"ok": false, "error": {"message": format!("anchor '{bid}' not found")}})),
            )
                .into_response();
        }
    } else if let Some(ref cid) = req_ctx_id {
        if let Some(stored) = st.oasp_ctxs.write().await.get(cid) {
            (cid.clone(), stored.token_ids, Some(stored.dp_idx))
        } else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"ok": false, "error": {"message": format!("ctx_id '{cid}' not found")}})),
            )
                .into_response();
        }
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Provide 'boundary_id' or 'ctx_id'"}})),
        )
            .into_response();
    };

    match try_restore_from_tiered_kv(&st, &resolved_ctx_id, &toks, dp_hint, pin_ttl_ms, true).await {
        Some(resp) => Json(json!({
            "ok": true,
            "boundary_id": boundary_id,
            "ctx_id": resolved_ctx_id,
            "dp_idx": resp.dp_idx,
            "hydrated_chunks": resp.hydrated_chunks,
            "hydrated_tokens": resp.hydrated_tokens,
            "tier": "l1",
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }))
        .into_response(),
        None => {
            // Already resident in HBM (or nothing deeper in L2/L3); optionally refresh HBM pin.
            let (best_dp, hbm_hit_tokens) = st.scheduler.probe_hbm_prefix(toks.clone(), dp_hint).await;
            if let Some(ttl) = pin_ttl_ms {
                let _ = st
                    .scheduler
                    .pin_ctx(resolved_ctx_id.clone(), toks, Some(best_dp), ttl)
                    .await;
            }
            Json(json!({
                "ok": true,
                "boundary_id": boundary_id,
                "ctx_id": resolved_ctx_id,
                "dp_idx": best_dp,
                "hydrated_chunks": 0,
                "hydrated_tokens": hbm_hit_tokens,
                "tier": if hbm_hit_tokens > 0 { "l1" } else { "cold" },
                "elapsed_ms": t0.elapsed().as_millis() as u64,
            }))
            .into_response()
        }
    }
}

async fn drop_anchor_inner(st: &Arc<ServerState>, boundary_id: &str, unpin: bool) -> Response {
    let removed = st.anchor_registry.remove(boundary_id);
    if let Some(entry) = removed {
        if unpin {
            if let Some(ref cid) = entry.record.ctx_id {
                let _ = st.scheduler.unpin_ctx(cid.clone()).await;
            }
            let _ = st.scheduler.unpin_ctx(boundary_id.to_string()).await;
        }
        Json(json!({
            "ok": true,
            "deleted": true,
            "boundary_id": boundary_id,
        }))
        .into_response()
    } else {
        Json(json!({
            "ok": true,
            "deleted": false,
            "boundary_id": boundary_id,
        }))
        .into_response()
    }
}

async fn oasp_anchor_drop(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let bid = body
        .get("boundary_id")
        .or_else(|| body.get("anchor_id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let unpin = body.get("unpin").and_then(Value::as_bool).unwrap_or(false);
    drop_anchor_inner(&st, bid, unpin).await
}

async fn oasp_anchor_delete(
    State(st): State<Arc<ServerState>>,
    Path(boundary_id): Path<String>,
) -> Response {
    drop_anchor_inner(&st, &boundary_id, true).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn context_length_exceeded_response_has_openai_standard_code() {
        let resp = context_length_exceeded_response(84_896, 79_744);
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        let msg = body["error"]["message"].as_str().unwrap();
        assert!(msg.contains("maximum context length is 79744 tokens"));
        assert!(msg.contains("84896 tokens"));
    }

    #[test]
    fn health_payload_exposes_full_topology_vision_and_kdn_profile() {
        let plan = ParallelPlan::auto(3, 8).unwrap();
        let v = build_health_payload(
            "dsv41",
            plan,
            1_048_576,
            8320,
            640,
            8320,
            4160,
            true,
            true,
            "dsv41-mla-c2-v1",
        );
        assert_eq!(v["status"], "ok");
        assert_eq!(v["mode"], "dp3-tp8-ep24-dspark8");
        assert_eq!(v["nnodes"], 3);
        assert_eq!(v["local_npus"], 8);
        assert_eq!(v["world_size"], 24);
        assert_eq!(v["dp_size"], 3);
        assert_eq!(v["tp_size"], 8);
        assert_eq!(v["ep_size"], 24);
        assert_eq!(v["dspark_ep_size"], 8);
        assert_eq!(v["parallel_plan"]["dspark_ep"], 8);
        assert_eq!(v["vision"], true);
        assert_eq!(v["input_modalities"], json!(["text", "image"]));
        assert_eq!(v["kdn_profile_id"], "dsv41-mla-c2-v1");
        assert_eq!(v["num_swa_blocks_per_dp"], 640);
        assert_eq!(v["num_c1_blocks_per_dp"], 8320);
        assert_eq!(v["num_c2_blocks_per_dp"], 4160);
        assert_eq!(v["cluster_kv_tokens"], 8320 * KV_BLOCK_SIZE * 3);
    }

    #[test]
    fn kdn_directory_payload_is_valid_lmkdn_snapshot_with_profile_id() {
        let snap = KvDirectorySnapshot {
            node_id: "ascend-910b-cluster-throughput".into(),
            replica_id: "dp2".into(),
            epoch: 7,
            generated_unix_ms: 1_700_000_000_000,
            entries: vec![],
        };
        let v = build_kdn_directory_payload(&snap, "dsv41-mla-c2-v1");
        assert_eq!(v["node_id"], "ascend-910b-cluster-throughput");
        assert_eq!(v["kdn_profile_id"], "dsv41-mla-c2-v1");
        let parsed: KvDirectorySnapshot = serde_json::from_value(v).unwrap();
        assert_eq!(parsed, snap);
    }
}
