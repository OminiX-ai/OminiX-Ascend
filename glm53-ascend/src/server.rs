//! Pure-Rust Axum HTTP server for GLM-5.3 on 8× Ascend 910B1:
//! - OpenAI-compatible: `GET /health`, `GET /v1/models`, `GET /metrics`,
//!   `POST /v1/chat/completions` (SSE streaming + non-streaming, reasoning_content, schema-aware XML tool_calls),
//!   `POST /v1/completions`
//! - Native OASP (OminiX Agent Serving Protocol, 100% compatible with `OminiX-API` `ascend_cluster.rs`):
//!   `POST /v1/oasp/warm`, `POST /v1/oasp/pin`, `POST /v1/oasp/unpin`,
//!   `POST /v1/oasp/chat` (zero-retransmission `parent_ctx_id` + `delta_messages`, sticky DP, atomic `tool_wait` HBM pin),
//!   `GET /v1/oasp/kv/stats`

use crate::chat::{thinking_of, ChatRequest, Detok, Template, Tokens};
use crate::scheduler::{GenerateRequest, SamplingParams, SchedulerHandle, StreamEvent};
use crate::tools::{
    extract_tool_schema_types, parse_assistant_output_with_tools, StreamThinkToolParser,
    StreamToolCallDelta,
};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use oasp_semantic::{
    build_checkpoint_report, parse_request_semantics, plan_request_semantics, AnchorRegistry,
    SemanticTokenVocab,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, RwLock};

const MAX_STORED_OASP_CTXS: usize = 1024;

#[derive(Clone)]
pub struct StoredEngineCtx {
    pub ctx_id: String,
    pub dp_idx: usize,
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    pub thinking: bool,
    pub effort: Option<Value>,
    pub clear_thinking: bool,
    pub token_ids: Vec<i32>,
    pub last_used_ms: u64,
}

#[derive(Default)]
pub struct OaspEngineCtxStore {
    pub entries: HashMap<String, StoredEngineCtx>,
}

impl OaspEngineCtxStore {
    pub fn get(&mut self, ctx_id: &str) -> Option<StoredEngineCtx> {
        let e = self.entries.get_mut(ctx_id)?;
        e.last_used_ms = unix_ms();
        Some(e.clone())
    }

    pub fn insert(&mut self, ctx: StoredEngineCtx) {
        if self.entries.len() >= MAX_STORED_OASP_CTXS && !self.entries.contains_key(&ctx.ctx_id) {
            if let Some(oldest_k) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used_ms)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_k);
            }
        }
        self.entries.insert(ctx.ctx_id.clone(), ctx);
    }

    pub fn remove(&mut self, ctx_id: &str) -> bool {
        self.entries.remove(ctx_id).is_some()
    }
}

pub struct AppState {
    pub model_name: String,
    pub scheduler: SchedulerHandle,
    pub template: Template,
    pub tokens: Tokens,
    pub default_max_tokens: usize,
    pub max_model_len: usize,
    pub oasp_ctxs: RwLock<OaspEngineCtxStore>,
    pub semantic_vocab: Arc<SemanticTokenVocab>,
    pub anchor_registry: Arc<AnchorRegistry>,
}

fn unix_now() -> u64 {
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

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/metrics", get(handle_metrics))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/oasp/warm", post(handle_oasp_warm))
        .route("/v1/oasp/pin", post(handle_oasp_pin))
        .route("/v1/oasp/unpin", post(handle_oasp_unpin))
        .route("/v1/oasp/reprioritize", post(handle_oasp_reprioritize))
        .route("/v1/oasp/chat", post(handle_oasp_chat))
        .route("/v1/oasp/kv/stats", get(handle_oasp_kv_stats))
        .route("/v1/oasp/anchors", get(handle_oasp_anchors_list))
        .route("/v1/oasp/anchor/prefetch", post(handle_oasp_anchor_prefetch))
        .route("/v1/oasp/anchor/drop", post(handle_oasp_anchor_drop))
        .route("/v1/oasp/anchor/{boundary_id}", delete(handle_oasp_anchor_delete))
        .with_state(state)
}

async fn handle_health() -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({"status": "ok", "engine": "glm53-ascend"})),
    )
}

async fn handle_models(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "object": "model",
            "created": unix_now(),
            "owned_by": "ominix-ascend",
            "max_model_len": st.max_model_len,
            "context_length": st.max_model_len
        }]
    }))
}

async fn handle_metrics(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    match st.scheduler.stats().await {
        Ok(s) => {
            let model = &st.model_name;
            let total_blocks = (s.total_blocks_per_dp * s.dp_size).max(1) as f64;
            let free_blocks: usize = s.free_blocks_per_dp.iter().sum();
            let kv_usage = (1.0 - (free_blocks as f64 / total_blocks)).clamp(0.0, 1.0);
            let pinned_blocks: usize = s.pinned_blocks_per_dp.iter().sum();
            let pinned_ctxs: usize = s.pinned_contexts_per_dp.iter().sum();
            let body = format!(
                "# TYPE glm53_active_requests gauge\nglm53_active_requests {}\n\
                 # TYPE glm53_waiting_requests gauge\nglm53_waiting_requests {}\n\
                 # TYPE glm53_prompt_tokens_total counter\nglm53_prompt_tokens_total {}\n\
                 # TYPE glm53_cached_tokens_total counter\nglm53_cached_tokens_total {}\n\
                 # TYPE glm53_decode_tokens_total counter\nglm53_decode_tokens_total {}\n\
                 # TYPE glm53_mtp_mean_accept gauge\nglm53_mtp_mean_accept {:.4}\n\
                 # TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{{engine=\"0\",model_name=\"{model}\"}} {}\n\
                 # TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{{engine=\"0\",model_name=\"{model}\"}} {}\n\
                 # TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"{model}\"}} {:.4}\n\
                 # TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total{{engine=\"0\",model_name=\"{model}\"}} {}\n\
                 # TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total{{engine=\"0\",model_name=\"{model}\"}} {}\n\
                 # TYPE ominix:spec_avg_accept_tokens gauge\nominix:spec_avg_accept_tokens{{model_name=\"{model}\"}} {:.4}\n\
                 # TYPE ominix:kv_preemptions_total counter\nominix:kv_preemptions_total{{model_name=\"{model}\"}} {}\n\
                 # TYPE ominix:pinned_kv_blocks gauge\nominix:pinned_kv_blocks{{model_name=\"{model}\"}} {}\n\
                 # TYPE ominix:pinned_contexts gauge\nominix:pinned_contexts{{model_name=\"{model}\"}} {}\n",
                s.active_requests,
                s.waiting_requests,
                s.total_prompt_tokens,
                s.total_cached_tokens,
                s.total_decode_tokens,
                s.mtp_mean_accept,
                s.active_requests,
                s.waiting_requests,
                kv_usage,
                s.prefix_cache_queries,
                s.prefix_cache_hits,
                s.mtp_mean_accept,
                s.kv_preemptions,
                pinned_blocks,
                pinned_ctxs,
            );
            (StatusCode::OK, body).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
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
                "code": "context_length_exceeded"
            }
        })),
    )
        .into_response()
}

fn class_default_priority(class: &str) -> u8 {
    match class.to_ascii_lowercase().as_str() {
        "control" => 240,
        "interactive" => 200,
        "agent" => 128,
        "batch" => 80,
        "background" => 40,
        _ => 128,
    }
}

fn parse_oasp_schedule(body: &Value) -> (Option<String>, u8) {
    let sched = body.get("x_ominix_schedule");
    let task_id = body
        .get("task_id")
        .or_else(|| sched.and_then(|s| s.get("task_id")))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);
    let priority = sched
        .and_then(|s| s.get("priority"))
        .or_else(|| body.get("priority"))
        .and_then(|v| v.as_u64())
        .map(|p| p.min(255) as u8)
        .or_else(|| {
            sched
                .and_then(|s| s.get("class"))
                .or_else(|| body.get("class"))
                .and_then(|v| v.as_str())
                .map(class_default_priority)
        })
        .unwrap_or(128);
    (task_id, priority)
}

fn parse_sampling(
    body: &Value,
    default_max: usize,
    max_allowed: usize,
    eos_ids: &[i32],
) -> SamplingParams {
    let req_max = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_max);
    let max_tokens = req_max.min(max_allowed).max(1);
    let temperature = body
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let top_p = body
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let top_k = body
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    SamplingParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_token_ids: eos_ids.to_vec(),
        seed,
    }
}

fn render_and_encode_prompt(
    st: &AppState,
    messages: &[Value],
    tools: &Option<Value>,
    thinking: bool,
    effort: &Option<Value>,
    clear_thinking: bool,
) -> Result<(Vec<i32>, bool), Response> {
    let req = ChatRequest {
        messages: Value::Array(messages.to_vec()),
        tools: tools.clone(),
        thinking,
        effort: effort.clone(),
        clear_thinking,
    };
    let rendered = st.template.render(&req).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("template error: {e}")}})),
        )
            .into_response()
    })?;
    let ids = st.tokens.encode(&rendered.text).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("tokenize error: {e}")}})),
        )
            .into_response()
    })?;
    if ids.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "empty prompt after template rendering", "type": "invalid_request_error", "code": "invalid_request_error"}})),
        )
            .into_response());
    }
    if ids.len() >= st.max_model_len {
        return Err(context_length_exceeded_response(ids.len(), st.max_model_len));
    }
    Ok((ids, rendered.started_in_think))
}

fn read_ctx_id(body: &Value) -> Option<String> {
    body.get("ctx_id")
        .or_else(|| body.get("context_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn read_pin_ttl_ms(body: &Value) -> Option<u64> {
    if let Some(ms) = body.get("pin_ttl_ms").or_else(|| body.get("ttl_ms")).and_then(|v| v.as_u64()) {
        return Some(ms.clamp(1_000, 600_000));
    }
    if let Some(secs) = body.get("ttl_seconds").and_then(|v| v.as_u64()) {
        return Some((secs * 1_000).clamp(1_000, 600_000));
    }
    None
}

async fn resolve_oasp_messages(
    st: &AppState,
    body: &Value,
) -> Result<
    (
        Vec<Value>,
        Option<Value>,
        Option<usize>,
        Option<String>,
        bool,
        Option<Value>,
        bool,
    ),
    (StatusCode, Value),
> {
    let parent_id = body
        .get("parent_ctx_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);

    let (
        mut messages,
        inherited_tools,
        preferred_dp,
        inherited_thinking,
        inherited_effort,
        inherited_clear,
    ) = if let Some(ref pid) = parent_id {
        let direct = st.oasp_ctxs.write().await.get(pid);
        let resolved = match direct {
            Some(p) => Some(p),
            None => st
                .anchor_registry
                .get(pid)
                .and_then(|a| a.record.ctx_id)
                .and_then(|cid| {
                    st.oasp_ctxs
                        .try_write()
                        .ok()
                        .and_then(|mut g| g.get(&cid))
                }),
        };
        match resolved {
            Some(p) => (
                p.messages,
                p.tools,
                Some(p.dp_idx),
                Some(p.thinking),
                p.effort,
                Some(p.clear_thinking),
            ),
            None => {
                if let Some(arr) = body.get("messages").and_then(|v| v.as_array()) {
                    (arr.clone(), None, None, None, None, None)
                } else {
                    return Err((
                        StatusCode::CONFLICT,
                        json!({"error": {"code": "ctx_not_found", "message": format!("parent_ctx_id '{pid}' not found")}}),
                    ));
                }
            }
        }
    } else if let Some(arr) = body.get("messages").and_then(|v| v.as_array()) {
        (arr.clone(), None, None, None, None, None)
    } else {
        (Vec::new(), None, None, None, None, None)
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

    let (thinking, effort, clear_thinking) = if has_explicit_thinking {
        thinking_of(body)
    } else if let Some(t) = inherited_thinking {
        (t, inherited_effort, inherited_clear.unwrap_or(false))
    } else {
        thinking_of(body)
    };

    Ok((
        messages,
        tools,
        preferred_dp,
        parent_id,
        thinking,
        effort,
        clear_thinking,
    ))
}

fn encode_tool_call_deltas(
    deltas: Vec<StreamToolCallDelta>,
    acc: Option<&mut Vec<(String, String, String)>>,
    has_any_tc: &mut bool,
) -> Vec<Value> {
    let mut acc = acc;
    deltas
        .into_iter()
        .map(|td| {
            *has_any_tc = true;
            if let Some(ref mut list) = acc {
                while list.len() <= td.index {
                    list.push((String::new(), String::new(), String::new()));
                }
                if let Some(ref id) = td.id {
                    list[td.index].0 = id.clone();
                }
                if let Some(ref name) = td.name {
                    list[td.index].1 = name.clone();
                }
                list[td.index].2.push_str(&td.arguments_delta);
            }
            let mut fn_obj = serde_json::Map::new();
            if let Some(name) = td.name {
                fn_obj.insert("name".into(), json!(name));
            }
            fn_obj.insert("arguments".into(), json!(td.arguments_delta));
            let mut tc_obj = serde_json::Map::new();
            tc_obj.insert("index".into(), json!(td.index));
            if let Some(id) = td.id {
                tc_obj.insert("id".into(), json!(id));
                tc_obj.insert("type".into(), json!("function"));
            }
            tc_obj.insert("function".into(), Value::Object(fn_obj));
            Value::Object(tc_obj)
        })
        .collect()
}

async fn handle_chat_completions(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(messages) = body.get("messages").and_then(|v| v.as_array()).cloned() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "missing 'messages' field"}})),
        )
            .into_response();
    };
    let tools = body.get("tools").filter(|t| !t.is_null()).cloned();
    let (thinking, effort, clear_thinking) = thinking_of(&body);
    let (prompt_ids, started_in_think) = match render_and_encode_prompt(
        &st,
        &messages,
        &tools,
        thinking,
        &effort,
        clear_thinking,
    ) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let has_tools = tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let schemas = extract_tool_schema_types(tools.as_ref());
    let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_allowed = st.max_model_len.saturating_sub(prompt_ids.len()).max(1);
    let sampling = parse_sampling(&body, st.default_max_tokens, max_allowed, &st.tokens.eos_ids);
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&st.model_name)
        .to_string();

    let (task_id, priority) = parse_oasp_schedule(&body);
    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: None,
        warm_only: false,
        preferred_dp: None,
        unpin_ctx_id: None,
        warm_all_dp: false,
        task_id,
        priority,
    }) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": e.to_string()}})),
        )
            .into_response();
    }

    if stream_flag {
        let st_c = Arc::clone(&st);
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut detok = Detok::default();
            let mut parser = StreamThinkToolParser::with_tools(started_in_think, has_tools, schemas);
            let mut sent_role = false;
            let mut has_any_tc = false;
            let mut reasoning_tokens = 0usize;

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe = rx.recv() => match maybe {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let piece = detok.push(&st_c.tokens, token_id);
                        if piece.is_empty() {
                            continue;
                        }
                        let delta = parser.push(&piece);
                        if delta.reasoning_delta.is_some() {
                            reasoning_tokens += 1;
                        }
                        if !delta.is_empty() {
                            let mut d_obj = serde_json::Map::new();
                            if !sent_role {
                                d_obj.insert("role".into(), json!("assistant"));
                                sent_role = true;
                            }
                            if let Some(r) = delta.reasoning_delta {
                                d_obj.insert("reasoning_content".into(), json!(r));
                            }
                            if let Some(c) = delta.content_delta {
                                d_obj.insert("content".into(), json!(c));
                            }
                            if !delta.tool_call_deltas.is_empty() {
                                let tcs = encode_tool_call_deltas(
                                    delta.tool_call_deltas,
                                    None,
                                    &mut has_any_tc,
                                );
                                d_obj.insert("tool_calls".into(), Value::Array(tcs));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(d_obj),
                                    "finish_reason": Value::Null
                                }]
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                break;
                            }
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        ttft_ms,
                        total_ms,
                        ..
                    } => {
                        let tail = detok.flush(&st_c.tokens);
                        let mut d = if !tail.is_empty() {
                            parser.push(&tail)
                        } else {
                            Default::default()
                        };
                        let d2 = parser.flush();
                        if let Some(r) = d2.reasoning_delta {
                            d.reasoning_delta.get_or_insert_with(String::new).push_str(&r);
                        }
                        if let Some(c) = d2.content_delta {
                            d.content_delta.get_or_insert_with(String::new).push_str(&c);
                        }
                        d.tool_call_deltas.extend(d2.tool_call_deltas);
                        if !d.is_empty() {
                            let mut d_obj = serde_json::Map::new();
                            if !sent_role {
                                d_obj.insert("role".into(), json!("assistant"));
                            }
                            if let Some(r) = d.reasoning_delta {
                                d_obj.insert("reasoning_content".into(), json!(r));
                            }
                            if let Some(c) = d.content_delta {
                                d_obj.insert("content".into(), json!(c));
                            }
                            if !d.tool_call_deltas.is_empty() {
                                let tcs = encode_tool_call_deltas(
                                    d.tool_call_deltas,
                                    None,
                                    &mut has_any_tc,
                                );
                                d_obj.insert("tool_calls".into(), Value::Array(tcs));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "delta": Value::Object(d_obj), "finish_reason": Value::Null}]
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }

                        let final_reason = if has_any_tc && finish_reason == "stop" {
                            "tool_calls".to_string()
                        } else {
                            finish_reason
                        };
                        let done_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_reason}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                                "ttft_ms": ttft_ms,
                                "total_ms": total_ms
                            }
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(done_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    StreamEvent::Error(msg) => {
                        let err_chunk = json!({"error": {"message": msg}});
                        let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });
        let sse_stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut gen_ids = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut ttft_ms = 0.0f64;
        let mut total_ms = 0.0f64;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    ttft_ms: tt,
                    total_ms: tm,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    ttft_ms = tt;
                    total_ms = tm;
                    break;
                }
                StreamEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": msg}})),
                    )
                        .into_response();
                }
            }
        }

        let raw_text = st.tokens.decode(&gen_ids);
        let parsed = parse_assistant_output_with_tools(
            &raw_text,
            started_in_think,
            has_tools,
            if schemas.is_empty() { None } else { Some(&schemas) },
        );
        let mut msg = serde_json::Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(parsed.content));
        if let Some(r) = parsed.reasoning_content {
            msg.insert("reasoning_content".into(), json!(r));
        }
        if !parsed.tool_calls.is_empty() {
            if finish_reason == "stop" {
                finish_reason = "tool_calls".to_string();
            }
            let tcs: Vec<Value> = parsed
                .tool_calls
                .into_iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": { "name": tc.name, "arguments": tc.arguments }
                    })
                })
                .collect();
            msg.insert("tool_calls".into(), Value::Array(tcs));
        }

        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens },
                "ttft_ms": ttft_ms,
                "total_ms": total_ms
            }
        }))
        .into_response()
    }
}

async fn handle_completions(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt_str = match body.get("prompt").and_then(|v| v.as_str()) {
        Some(s) => s,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": "missing 'prompt'"}})),
            )
                .into_response()
        }
    };
    let prompt_ids = match st.tokens.encode(prompt_str) {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": e}})),
            )
                .into_response()
        }
    };
    if prompt_ids.len() >= st.max_model_len {
        return context_length_exceeded_response(prompt_ids.len(), st.max_model_len);
    }
    let max_allowed = st.max_model_len.saturating_sub(prompt_ids.len()).max(1);
    let sampling = parse_sampling(&body, st.default_max_tokens, max_allowed, &st.tokens.eos_ids);
    let (tx, mut rx) = mpsc::unbounded_channel();
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: None,
        warm_only: false,
        preferred_dp: None,
        unpin_ctx_id: None,
        warm_all_dp: false,
        task_id: None,
        priority: 128,
    }) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": e.to_string()}})),
        )
            .into_response();
    }

    let mut gen_ids = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut ttft_ms = 0.0;
    let mut total_ms = 0.0;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: cp,
                ttft_ms: tt,
                total_ms: tm,
                ..
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = cp;
                ttft_ms = tt;
                total_ms = tm;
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
    let text = st.tokens.decode(&gen_ids);
    Json(json!({
        "id": format!("cmpl-{}", uuid::Uuid::new_v4().simple()),
        "object": "text_completion",
        "created": unix_now(),
        "model": st.model_name,
        "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": { "cached_tokens": cached_tokens },
            "ttft_ms": ttft_ms,
            "total_ms": total_ms
        }
    }))
    .into_response()
}

// =============================================================================
// Native Engine-Level OASP Endpoints (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`)
// =============================================================================

fn compute_message_end_tokens(
    st: &AppState,
    messages: &[Value],
    tools: &Option<Value>,
    thinking: bool,
    effort: &Option<Value>,
    clear_thinking: bool,
    explicit_specs: &[oasp_semantic::SemanticBoundarySpec],
) -> Option<Vec<usize>> {
    if messages.is_empty() || !explicit_specs.iter().any(|s| s.message_index.is_some()) {
        return None;
    }
    let mut ends = Vec::with_capacity(messages.len());
    for i in 0..messages.len() {
        let len = render_and_encode_prompt(st, &messages[..=i], tools, thinking, effort, clear_thinking)
            .map(|(ids, _)| ids.len())
            .unwrap_or_else(|_| ends.last().copied().unwrap_or(0));
        ends.push(len);
    }
    Some(ends)
}

async fn handle_oasp_warm(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let ctx_id = read_ctx_id(&body).unwrap_or_else(|| format!("octx_{}", uuid::Uuid::new_v4().simple()));
    let pin_ttl_ms = read_pin_ttl_ms(&body);
    let is_async = body.get("async").and_then(|v| v.as_bool()).unwrap_or(false);
    let warm_all_dp = body
        .get("all_dp")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| body.get("context_id").is_some() && body.get("ctx_id").is_none());

    let (messages, tools, preferred_dp, thinking, effort, clear_thinking, prompt_ids) =
        if body.get("messages").is_some()
            || body.get("delta_messages").is_some()
            || body.get("parent_ctx_id").is_some()
        {
            let (msgs, tools, pref_dp, _pid, thinking, effort, clear) =
                match resolve_oasp_messages(&st, &body).await {
                    Ok(v) => v,
                    Err((status, err)) => return (status, Json(err)).into_response(),
                };
            let (ids, _) = match render_and_encode_prompt(&st, &msgs, &tools, thinking, &effort, clear) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            (msgs, tools, pref_dp, thinking, effort, clear, ids)
        } else if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
            let ids = match st.tokens.encode(p) {
                Ok(ids) => ids,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
            };
            if ids.len() >= st.max_model_len {
                return context_length_exceeded_response(ids.len(), st.max_model_len);
            }
            (Vec::new(), None, None, true, None, false, ids)
        } else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": "missing 'messages', 'delta_messages', or 'prompt'"}})),
            )
                .into_response();
        };

    let stored_ids = prompt_ids.clone();
    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let msg_ends = compute_message_end_tokens(
        &st,
        &messages,
        &tools,
        thinking,
        &effort,
        clear_thinking,
        &explicit_specs,
    );
    let sem_plan = plan_request_semantics(
        Some(&ctx_id),
        &stored_ids,
        128,
        32,
        msg_ends.as_deref(),
        &explicit_specs,
        &semantic_auto,
        &st.semantic_vocab,
        0,
    );
    let effective_pin_ttl_ms = pin_ttl_ms.or(sem_plan.max_boundary_pin_ttl_ms);
    let pin_ctx = effective_pin_ttl_ms.map(|ms| (ctx_id.clone(), Duration::from_millis(ms)));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut sampling = SamplingParams::default();
    sampling.max_tokens = 0;

    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: pin_ctx,
        warm_only: true,
        preferred_dp,
        unpin_ctx_id: None,
        warm_all_dp,
        task_id: None,
        priority: 220,
    }) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ok": false, "error": {"message": e.to_string()}})),
        )
            .into_response();
    }

    if is_async {
        let prompt_len_out = stored_ids.len();
        let st_c = Arc::clone(&st);
        let cid_c = ctx_id.clone();
        let anchors_out = sem_plan.anchors.clone();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let StreamEvent::Done { dp_idx, .. } = ev {
                    st_c.anchor_registry.record_anchors(
                        &cid_c,
                        Some(dp_idx),
                        &stored_ids,
                        &sem_plan.anchors,
                    );
                    if !messages.is_empty() {
                        st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                            ctx_id: cid_c,
                            dp_idx,
                            messages,
                            tools,
                            thinking,
                            effort,
                            clear_thinking,
                            token_ids: stored_ids,
                            last_used_ms: unix_ms(),
                        });
                    }
                    break;
                }
            }
        });
        return Json(json!({
            "ok": true,
            "status": "warmed",
            "ctx_id": ctx_id,
            "context_id": ctx_id,
            "async": true,
            "prompt_tokens": prompt_len_out,
            "anchors": anchors_out
        }))
        .into_response();
    }

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Done {
                prompt_tokens,
                cached_tokens,
                total_ms,
                dp_idx,
                ..
            } => {
                st.anchor_registry
                    .record_anchors(&ctx_id, Some(dp_idx), &stored_ids, &sem_plan.anchors);
                let cp_report =
                    build_checkpoint_report(prompt_tokens, cached_tokens, &sem_plan.anchors);
                if !messages.is_empty() {
                    st.oasp_ctxs.write().await.insert(StoredEngineCtx {
                        ctx_id: ctx_id.clone(),
                        dp_idx,
                        messages,
                        tools,
                        thinking,
                        effort,
                        clear_thinking,
                        token_ids: stored_ids,
                        last_used_ms: unix_ms(),
                    });
                }
                return Json(json!({
                    "ok": true,
                    "status": "warmed",
                    "ctx_id": ctx_id,
                    "context_id": ctx_id,
                    "dp_idx": dp_idx,
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "pinned": effective_pin_ttl_ms.is_some(),
                    "warm_ms": total_ms,
                    "anchors": sem_plan.anchors,
                    "semantic_checkpoint": cp_report
                }))
                .into_response();
            }
            StreamEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"ok": false, "error": {"message": e}})),
                )
                    .into_response();
            }
            _ => {}
        }
    }
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({"ok": false, "error": {"message": "warm stream closed"}})),
    )
        .into_response()
}

async fn handle_oasp_pin(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ctx_id) = read_ctx_id(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "missing 'ctx_id'"}})),
        )
            .into_response();
    };
    let ttl_ms = read_pin_ttl_ms(&body).unwrap_or(60_000);
    let ttl = Duration::from_millis(ttl_ms);

    let (token_ids, preferred_dp) = if body.get("messages").is_some() {
        let Some(messages) = body.get("messages").and_then(|v| v.as_array()).cloned() else {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "invalid 'messages'"}}))).into_response();
        };
        let tools = body.get("tools").filter(|t| !t.is_null()).cloned();
        let (thinking, effort, clear) = thinking_of(&body);
        match render_and_encode_prompt(&st, &messages, &tools, thinking, &effort, clear) {
            Ok((ids, _)) => (ids, None),
            Err(resp) => return resp,
        }
    } else if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
        match st.tokens.encode(p) {
            Ok(ids) => (ids, None),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
        }
    } else {
        let stored = st.oasp_ctxs.write().await.get(&ctx_id);
        match stored {
            Some(ctx) => (ctx.token_ids, Some(ctx.dp_idx)),
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({"ok": false, "error": {"code": "ctx_not_found", "message": format!("ctx_id '{ctx_id}' not found")}})),
                )
                    .into_response();
            }
        }
    };

    match st
        .scheduler
        .pin_prefix_on_dp(ctx_id.clone(), token_ids, preferred_dp, ttl)
        .await
    {
        Ok((dp_idx, pinned_tokens, pinned_blocks)) => Json(json!({
            "ok": pinned_blocks > 0,
            "status": "pinned",
            "ctx_id": ctx_id,
            "context_id": ctx_id,
            "dp_idx": dp_idx,
            "dp_rank": dp_idx,
            "pinned_tokens": pinned_tokens,
            "pinned_blocks": pinned_blocks,
            "ttl_ms": ttl_ms,
            "ttl_seconds": ttl_ms / 1000
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn handle_oasp_unpin(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ctx_id) = read_ctx_id(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "missing 'ctx_id'"}})),
        )
            .into_response();
    };
    let drop_ctx = body.get("drop").and_then(|v| v.as_bool()).unwrap_or(false);
    match st.scheduler.unpin_prefix(ctx_id.clone()).await {
        Ok(unpinned) => {
            let dropped = if drop_ctx {
                st.oasp_ctxs.write().await.remove(&ctx_id)
            } else {
                false
            };
            Json(json!({
                "ok": true,
                "status": "ok",
                "ctx_id": ctx_id,
                "context_id": ctx_id,
                "unpinned": unpinned,
                "released": unpinned,
                "dropped": dropped
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn handle_oasp_reprioritize(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(task_id) = body
        .get("task_id")
        .or_else(|| body.get("id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "missing 'task_id' or 'id'"}})),
        )
            .into_response();
    };
    let priority = body
        .get("priority")
        .and_then(|v| v.as_u64())
        .map(|p| p.min(255) as u8)
        .or_else(|| {
            body.get("class")
                .and_then(|v| v.as_str())
                .map(class_default_priority)
        })
        .unwrap_or(210);

    match st.scheduler.reprioritize(task_id.clone(), priority).await {
        Ok(updated) => Json(json!({
            "ok": true,
            "task_id": task_id,
            "priority": priority,
            "updated": updated
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn handle_oasp_chat(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let (messages, tools, preferred_dp, parent_id, thinking, effort, clear_thinking) =
        match resolve_oasp_messages(&st, &body).await {
            Ok(v) => v,
            Err((status, err)) => return (status, Json(err)).into_response(),
        };

    let (prompt_ids, started_in_think) = match render_and_encode_prompt(
        &st,
        &messages,
        &tools,
        thinking,
        &effort,
        clear_thinking,
    ) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let has_tools = tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let schemas = extract_tool_schema_types(tools.as_ref());
    let max_allowed = st.max_model_len.saturating_sub(prompt_ids.len()).max(1);
    let sampling = parse_sampling(&body, st.default_max_tokens, max_allowed, &st.tokens.eos_ids);
    let stream_flag = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| body.get("ctx_id").is_some());
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let out_ctx_id =
        read_ctx_id(&body).unwrap_or_else(|| format!("octx_{}", uuid::Uuid::new_v4().simple()));
    let explicit_pin_ttl = read_pin_ttl_ms(&body);
    let tool_wait_pin_ttl = body
        .get("pin_on_tool_calls_ttl_ms")
        .and_then(|v| v.as_u64())
        .map(|v| v.clamp(1_000, 600_000));
    let sched_pin_ttl = explicit_pin_ttl.or(tool_wait_pin_ttl);

    let (task_id, priority) = parse_oasp_schedule(&body);
    let base_prompt_ids = prompt_ids.clone();
    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: sched_pin_ttl.map(|ms| (out_ctx_id.clone(), Duration::from_millis(ms))),
        warm_only: false,
        preferred_dp,
        unpin_ctx_id: parent_id,
        warm_all_dp: false,
        task_id,
        priority,
    }) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": e.to_string()}})),
        )
            .into_response();
    }

    let req_id = format!("oaspcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&st.model_name)
        .to_string();

    if stream_flag {
        let st_c = Arc::clone(&st);
        let ctx_id_hdr = out_ctx_id.clone();
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

        tokio::spawn(async move {
            let mut detok = Detok::default();
            let mut parser = StreamThinkToolParser::with_tools(started_in_think, has_tools, schemas);
            let mut sent_role = false;
            let mut has_any_tc = false;
            let mut reasoning_tokens = 0usize;
            let mut acc_reasoning = String::new();
            let mut acc_visible = String::new();
            let mut acc_tool_calls: Vec<(String, String, String)> = Vec::new();
            let mut gen_ids: Vec<i32> = Vec::new();

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    maybe = rx.recv() => match maybe {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        gen_ids.push(token_id);
                        let piece = detok.push(&st_c.tokens, token_id);
                        if piece.is_empty() {
                            continue;
                        }
                        let delta = parser.push(&piece);
                        if let Some(ref r) = delta.reasoning_delta {
                            reasoning_tokens += 1;
                            acc_reasoning.push_str(r);
                        }
                        if let Some(ref c) = delta.content_delta {
                            acc_visible.push_str(c);
                        }
                        if !delta.is_empty() {
                            let mut d_obj = serde_json::Map::new();
                            if !sent_role {
                                d_obj.insert("role".into(), json!("assistant"));
                                sent_role = true;
                            }
                            if let Some(r) = delta.reasoning_delta {
                                d_obj.insert("reasoning_content".into(), json!(r));
                            }
                            if let Some(c) = delta.content_delta {
                                d_obj.insert("content".into(), json!(c));
                            }
                            if !delta.tool_call_deltas.is_empty() {
                                let tcs = encode_tool_call_deltas(
                                    delta.tool_call_deltas,
                                    Some(&mut acc_tool_calls),
                                    &mut has_any_tc,
                                );
                                d_obj.insert("tool_calls".into(), Value::Array(tcs));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(d_obj),
                                    "finish_reason": Value::Null
                                }]
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                break;
                            }
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        ttft_ms,
                        total_ms,
                        dp_idx,
                    } => {
                        let tail = detok.flush(&st_c.tokens);
                        let mut d = if !tail.is_empty() {
                            parser.push(&tail)
                        } else {
                            Default::default()
                        };
                        let d2 = parser.flush();
                        if let Some(r) = d2.reasoning_delta {
                            d.reasoning_delta.get_or_insert_with(String::new).push_str(&r);
                        }
                        if let Some(c) = d2.content_delta {
                            d.content_delta.get_or_insert_with(String::new).push_str(&c);
                        }
                        d.tool_call_deltas.extend(d2.tool_call_deltas);
                        if let Some(ref r) = d.reasoning_delta {
                            acc_reasoning.push_str(r);
                        }
                        if let Some(ref c) = d.content_delta {
                            acc_visible.push_str(c);
                        }
                        if !d.is_empty() {
                            let mut d_obj = serde_json::Map::new();
                            if !sent_role {
                                d_obj.insert("role".into(), json!("assistant"));
                            }
                            if let Some(r) = d.reasoning_delta {
                                d_obj.insert("reasoning_content".into(), json!(r));
                            }
                            if let Some(c) = d.content_delta {
                                d_obj.insert("content".into(), json!(c));
                            }
                            if !d.tool_call_deltas.is_empty() {
                                let tcs = encode_tool_call_deltas(
                                    d.tool_call_deltas,
                                    Some(&mut acc_tool_calls),
                                    &mut has_any_tc,
                                );
                                d_obj.insert("tool_calls".into(), Value::Array(tcs));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "delta": Value::Object(d_obj), "finish_reason": Value::Null}]
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }

                        let final_tool_calls: Vec<Value> = acc_tool_calls
                            .into_iter()
                            .filter(|(_, name, _)| !name.is_empty())
                            .map(|(id, name, args)| {
                                json!({
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": args }
                                })
                            })
                            .collect();

                        let final_reason = if has_any_tc && finish_reason == "stop" {
                            "tool_calls".to_string()
                        } else {
                            finish_reason
                        };

                        // If speculatively pinned for `tool_calls` only, unpin immediately on final EndTurn!
                        let kept_pinned = if explicit_pin_ttl.is_some() {
                            true
                        } else if tool_wait_pin_ttl.is_some() {
                            if final_reason == "tool_calls" {
                                true
                            } else {
                                let _ = st_c.scheduler.unpin_prefix(out_ctx_id.clone()).await;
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
                            }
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
                        st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                            ctx_id: out_ctx_id.clone(),
                            dp_idx,
                            messages: saved_messages,
                            tools,
                            thinking,
                            effort,
                            clear_thinking,
                            token_ids: all_ids,
                            last_used_ms: unix_ms(),
                        });

                        let final_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": final_reason}]
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));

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
                                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                                    "ttft_ms": ttft_ms,
                                    "total_ms": total_ms
                                },
                                "ominix_ctx": {
                                    "ctx_id": out_ctx_id,
                                    "dp_idx": dp_idx,
                                    "pinned": kept_pinned
                                }
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    StreamEvent::Error(msg) => {
                        let err_chunk = json!({"error": {"message": msg}});
                        let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });

        let mut resp = Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
        if let Ok(hv) = HeaderValue::from_str(&ctx_id_hdr) {
            resp.headers_mut().insert("x-ominix-ctx-id", hv);
        }
        resp
    } else {
        let mut gen_ids = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut ttft_ms = 0.0f64;
        let mut total_ms = 0.0f64;
        let mut dp_idx_out = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    ttft_ms: tt,
                    total_ms: tm,
                    dp_idx,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    ttft_ms = tt;
                    total_ms = tm;
                    dp_idx_out = dp_idx;
                    break;
                }
                StreamEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": msg}})),
                    )
                        .into_response();
                }
            }
        }

        let raw_text = st.tokens.decode(&gen_ids);
        let parsed = parse_assistant_output_with_tools(
            &raw_text,
            started_in_think,
            has_tools,
            if schemas.is_empty() { None } else { Some(&schemas) },
        );
        let mut msg = serde_json::Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(parsed.content));
        if let Some(ref r) = parsed.reasoning_content {
            msg.insert("reasoning_content".into(), json!(r));
        }
        let mut saved_tcs = Vec::new();
        if !parsed.tool_calls.is_empty() {
            if finish_reason == "stop" {
                finish_reason = "tool_calls".to_string();
            }
            for tc in parsed.tool_calls {
                saved_tcs.push(json!({
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments }
                }));
            }
            msg.insert("tool_calls".into(), Value::Array(saved_tcs.clone()));
        }

        let kept_pinned = if explicit_pin_ttl.is_some() {
            true
        } else if tool_wait_pin_ttl.is_some() {
            if finish_reason == "tool_calls" {
                true
            } else {
                let _ = st.scheduler.unpin_prefix(out_ctx_id.clone()).await;
                false
            }
        } else {
            false
        };

        let mut saved_messages = messages;
        saved_messages.push(Value::Object(msg.clone()));
        let mut all_ids = base_prompt_ids;
        all_ids.extend_from_slice(&gen_ids);
        let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
        let msg_ends = compute_message_end_tokens(
            &st,
            &saved_messages,
            &tools,
            thinking,
            &effort,
            clear_thinking,
            &explicit_specs,
        );
        let sem_plan = plan_request_semantics(
            Some(&out_ctx_id),
            &all_ids,
            128,
            32,
            msg_ends.as_deref(),
            &explicit_specs,
            &semantic_auto,
            &st.semantic_vocab,
            0,
        );
        st.anchor_registry.record_anchors(
            &out_ctx_id,
            Some(dp_idx_out),
            &all_ids,
            &sem_plan.anchors,
        );
        let cp_report = build_checkpoint_report(prompt_tokens, cached_tokens, &sem_plan.anchors);
        st.oasp_ctxs.write().await.insert(StoredEngineCtx {
            ctx_id: out_ctx_id.clone(),
            dp_idx: dp_idx_out,
            messages: saved_messages,
            tools,
            thinking,
            effort,
            clear_thinking,
            token_ids: all_ids,
            last_used_ms: unix_ms(),
        });

        let mut resp = Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens },
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
                "semantic_checkpoint": cp_report
            },
            "ominix_ctx": {
                "ctx_id": out_ctx_id,
                "dp_idx": dp_idx_out,
                "pinned": kept_pinned,
                "anchors": sem_plan.anchors
            }
        }))
        .into_response();
        if let Ok(hv) = HeaderValue::from_str(&out_ctx_id) {
            resp.headers_mut().insert("x-ominix-ctx-id", hv);
        }
        resp
    }
}

#[derive(serde::Deserialize, Default)]
struct AnchorListQuery {
    ctx_id: Option<String>,
}

async fn handle_oasp_anchors_list(
    State(st): State<Arc<AppState>>,
    Query(q): Query<AnchorListQuery>,
) -> Response {
    Json(json!({ "anchors": st.anchor_registry.list(q.ctx_id.as_deref()) })).into_response()
}

async fn handle_oasp_anchor_prefetch(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let t0 = std::time::Instant::now();
    let boundary_id = body
        .get("boundary_id")
        .or_else(|| body.get("anchor_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let pin_ttl_ms = body.get("pin_ttl_ms").and_then(Value::as_u64).unwrap_or(60_000);
    let Some(ref bid) = boundary_id else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": {"message": "Provide 'boundary_id'"}})),
        )
            .into_response();
    };
    let Some(entry) = st.anchor_registry.get(bid) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": {"message": format!("anchor '{bid}' not found")}})),
        )
            .into_response();
    };
    let cid = entry.record.ctx_id.clone().unwrap_or_else(|| bid.clone());
    let (hydrated_tokens, tier) = match st
        .scheduler
        .pin_prefix_on_dp(
            cid.clone(),
            entry.token_ids,
            entry.record.dp_idx,
            Duration::from_millis(pin_ttl_ms.clamp(1_000, 600_000)),
        )
        .await
    {
        Ok((_, pinned_tok, pinned_blks)) if pinned_blks > 0 => (pinned_tok, "l1"),
        _ => (0, "cold"),
    };
    Json(json!({
        "ok": true,
        "boundary_id": bid,
        "ctx_id": cid,
        "hydrated_chunks": hydrated_tokens / 128,
        "hydrated_tokens": hydrated_tokens,
        "tier": tier,
        "elapsed_ms": t0.elapsed().as_millis() as u64
    }))
    .into_response()
}

async fn glm_drop_anchor_inner(st: &Arc<AppState>, boundary_id: &str, unpin: bool) -> Response {
    if let Some(entry) = st.anchor_registry.remove(boundary_id) {
        if unpin {
            if let Some(ref cid) = entry.record.ctx_id {
                let _ = st.scheduler.unpin_prefix(cid.clone()).await;
            }
        }
        Json(json!({"ok": true, "deleted": true, "boundary_id": boundary_id})).into_response()
    } else {
        Json(json!({"ok": true, "deleted": false, "boundary_id": boundary_id})).into_response()
    }
}

async fn handle_oasp_anchor_drop(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let bid = body
        .get("boundary_id")
        .or_else(|| body.get("anchor_id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let unpin = body.get("unpin").and_then(Value::as_bool).unwrap_or(false);
    glm_drop_anchor_inner(&st, bid, unpin).await
}

async fn handle_oasp_anchor_delete(
    State(st): State<Arc<AppState>>,
    Path(boundary_id): Path<String>,
) -> Response {
    glm_drop_anchor_inner(&st, &boundary_id, true).await
}

async fn handle_oasp_kv_stats(State(st): State<Arc<AppState>>) -> Response {
    let stored_contexts = st.oasp_ctxs.read().await.entries.len();
    match st.scheduler.stats().await {
        Ok(s) => {
            let replicas: Vec<Value> = (0..s.dp_size)
                .map(|di| {
                    json!({
                        "dp_idx": di,
                        "total_blocks": s.total_blocks_per_dp,
                        "free_blocks": s.free_blocks_per_dp[di],
                        "apc_blocks": s.apc_blocks_per_dp[di],
                        "pinned_blocks": s.pinned_blocks_per_dp[di],
                        "pinned_contexts": s.pinned_contexts_per_dp[di]
                    })
                })
                .collect();
            Json(json!({
                "engine": "glm53-ascend",
                "oasp_native": true,
                "mode": s.mode,
                "dp_size": s.dp_size,
                "tp_size": s.tp_size,
                "ep_size": s.ep_size,
                "world_size": s.world_size,
                "nnodes": s.nnodes,
                "block_size": s.block_size,
                "total_blocks_per_dp": s.total_blocks_per_dp,
                "max_model_len": s.max_model_len,
                "stored_contexts": stored_contexts,
                "free_blocks_per_dp": s.free_blocks_per_dp,
                "apc_blocks_per_dp": s.apc_blocks_per_dp,
                "pinned_blocks_per_dp": s.pinned_blocks_per_dp,
                "pinned_contexts_per_dp": s.pinned_contexts_per_dp,
                "replicas": replicas,
                "prefix_cache_queries": s.prefix_cache_queries,
                "prefix_cache_hits": s.prefix_cache_hits,
                "active_requests": s.active_requests,
                "waiting_requests": s.waiting_requests,
                "total_prompt_tokens": s.total_prompt_tokens,
                "total_cached_tokens": s.total_cached_tokens,
                "total_decode_tokens": s.total_decode_tokens,
                "kv_preemptions": s.kv_preemptions,
                "mtp": {
                    "enabled": s.mtp_enabled,
                    "spec_k": s.mtp_spec_k,
                    "steps": s.mtp_steps,
                    "accepted_tokens": s.mtp_accepted_tokens,
                    "mean_accept_per_step": s.mtp_mean_accept
                }
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn context_length_exceeded_has_openai_standard_code() {
        let resp = context_length_exceeded_response(95_000, 93_568);
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        let msg = body["error"]["message"].as_str().unwrap();
        assert!(msg.contains("maximum context length is 93568 tokens"));
    }

    #[test]
    fn parses_oasp_schedule_task_id_and_priority() {
        let (tid, prio) = parse_oasp_schedule(&json!({
            "task_id": "tsk_racer_a",
            "x_ominix_schedule": {"class": "interactive", "priority": 210}
        }));
        assert_eq!(tid.as_deref(), Some("tsk_racer_a"));
        assert_eq!(prio, 210);

        let (tid2, prio2) = parse_oasp_schedule(&json!({
            "x_ominix_schedule": {"class": "batch", "task_id": "tsk_bg_1"}
        }));
        assert_eq!(tid2.as_deref(), Some("tsk_bg_1"));
        assert_eq!(prio2, 80);

        let (tid3, prio3) = parse_oasp_schedule(&json!({}));
        assert!(tid3.is_none());
        assert_eq!(prio3, 128);
    }
}
