use crate::chat::{thinking_of, ChatRequest, Template, Tokens};
use crate::config::ParallelMode;
use crate::scheduler::{ContinuousScheduler, GenerateRequest, SamplingParams, StreamEvent};
use crate::tools::{parse_dsv41_tool_calls, ToolCallStreamFilter};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::HashMap;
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
    pub mode: ParallelMode,
    pub max_model_len: usize,
    pub template: Template,
    pub tokens: Arc<Tokens>,
    pub scheduler: ContinuousScheduler,
    pub oasp_ctxs: RwLock<OaspEngineCtxStore>,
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
        .route("/v1/oasp/kv/stats", get(oasp_kv_stats))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

async fn health(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "ominix-ascend-rust",
        "oasp_native": true,
        "python": false,
        "model": st.model_name,
        "mode": st.mode.name(),
        "dp_size": st.mode.dp_size(),
        "tp_size": st.mode.tp_size(),
        "ep_size": st.mode.ep_size(),
    }))
}

async fn list_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "ominix-ascend-rust",
            "max_model_len": st.max_model_len,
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
    let rendered_text = match st.template.render_prompt(&ChatRequest {
        messages,
        tools,
        thinking,
        effort,
    }) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Template error: {e}")}})),
            )
                .into_response();
        }
    };
    let prompt_ids = match st.tokens.encode(&rendered_text) {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Tokenize error: {e}")}})),
            )
                .into_response();
        }
    };
    if prompt_ids.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Empty prompt after template rendering", "type": "invalid_request_error", "code": "invalid_request_error"}})),
        )
            .into_response();
    }
    if prompt_ids.len() >= st.max_model_len {
        return context_length_exceeded_response(prompt_ids.len(), st.max_model_len);
    }

    let max_allowed = st.max_model_len.saturating_sub(prompt_ids.len()).max(1);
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

    let (tx, mut rx) = mpsc::unbounded_channel();
    st.scheduler.submit(GenerateRequest {
        prompt_ids,
        thinking,
        sampling: sampling.clone(),
        tx,
        warm_only: false,
        preferred_dp: None,
        pin_ctx_id: None,
        pin_ttl_ms: None,
        unpin_ctx_id: None,
    });

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_secs();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&st.model_name)
        .to_string();

    if stream_req {
        let stream = async_stream_sse(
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
        let mut lp_steps = Vec::new();

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token {
                    token_id,
                    reasoning_delta,
                    content_delta,
                    top_logprobs,
                } => {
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
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    reasoning_tokens = rt;
                    cached_tokens = cp;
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

        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [choice],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tokens,
                },
                "completion_tokens_details": {
                    "reasoning_tokens": reasoning_tokens,
                }
            }
        }))
        .into_response()
    }
}

fn async_stream_sse(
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
                    reasoning_delta,
                    content_delta,
                    ..
                } => {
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
                    ..
                } => {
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
    Json(json!({
        "engine": "ominix-ascend-rust",
        "oasp_native": true,
        "dp_size": st.mode.dp_size(),
        "stored_contexts": stored_contexts,
        "replicas": replicas,
    }))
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
            match st.oasp_ctxs.write().await.get(pid) {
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

/// Strip `reasoning_content` from the oldest assistant messages while preserving the most recent
/// `keep_recent` turns that have reasoning. Returns the number of assistant messages pruned.
/// Visible `content` and `tool_calls` are never modified.
fn strip_oldest_reasoning_content(messages: &mut [Value], keep_recent: usize) -> usize {
    let idxs: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let is_asst = m.get("role").and_then(|v| v.as_str()) == Some("assistant");
            let has_reasoning = m
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty());
            if is_asst && has_reasoning {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    if idxs.len() <= keep_recent {
        return 0;
    }
    let to_strip = idxs.len() - keep_recent;
    for &i in &idxs[..to_strip] {
        if let Some(obj) = messages[i].as_object_mut() {
            obj.remove("reasoning_content");
        }
    }
    to_strip
}

/// Render and tokenize OASP messages; if stored historical `reasoning_content` pushes the prompt
/// beyond `max_model_len - min_gen_headroom`, prune older turns' `reasoning_content` in place
/// (preserving visible `content` and `tool_calls`, keeping the newest turns first) so long-running
/// agents do not fail prematurely when client-side token estimates exclude server-stored reasoning.
fn render_and_encode_oasp_prompt(
    st: &ServerState,
    messages: &mut Vec<Value>,
    tools: &Option<Value>,
    thinking: bool,
    effort: &Option<Value>,
    min_gen_headroom: usize,
) -> Result<Vec<i32>, Response> {
    let encode_once = |msgs: &[Value]| -> Result<Vec<i32>, Response> {
        let rendered = st
            .template
            .render_prompt(&ChatRequest {
                messages: Value::Array(msgs.to_vec()),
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
        st.tokens.encode(&rendered).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Tokenize error: {e}")}})),
            )
                .into_response()
        })
    };

    let mut prompt_ids = encode_once(messages)?;
    let target_limit = st.max_model_len.saturating_sub(min_gen_headroom);
    if prompt_ids.len() > target_limit {
        let orig_len = prompt_ids.len();
        for keep_recent in [2usize, 0usize] {
            let stripped = strip_oldest_reasoning_content(messages, keep_recent);
            if stripped > 0 {
                prompt_ids = encode_once(messages)?;
                tracing::warn!(
                    "OASP context auto-pruned reasoning_content from {stripped} older assistant turn(s) \
                     (keep_recent={keep_recent}): {orig_len} -> {} prompt tokens (max={})",
                    prompt_ids.len(),
                    st.max_model_len
                );
                if prompt_ids.len() <= target_limit {
                    break;
                }
            }
        }
    }

    if prompt_ids.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Empty prompt after template rendering", "type": "invalid_request_error", "code": "invalid_request_error"}})),
        )
            .into_response());
    }
    if prompt_ids.len() >= st.max_model_len {
        return Err(context_length_exceeded_response(
            prompt_ids.len(),
            st.max_model_len,
        ));
    }
    Ok(prompt_ids)
}

async fn oasp_warm(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let (mut messages, tools, preferred_dp, parent_id, thinking, effort) =
        match resolve_oasp_messages(&st, &body).await {
            Ok(v) => v,
            Err((status, err)) => return (status, Json(err)).into_response(),
        };

    let prompt_ids = match render_and_encode_oasp_prompt(
        &st,
        &mut messages,
        &tools,
        thinking,
        &effort,
        1,
    ) {
        Ok(ids) => ids,
        Err(resp) => return resp,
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

    let (tx, mut rx) = mpsc::unbounded_channel();
    let stored_ids = prompt_ids.clone();
    st.scheduler.submit(GenerateRequest {
        prompt_ids,
        thinking,
        sampling: SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        tx,
        warm_only: true,
        preferred_dp,
        pin_ctx_id: pin_ttl_ms.map(|_| ctx_id.clone()),
        pin_ttl_ms,
        unpin_ctx_id: None,
    });

    if is_async {
        let prompt_len_out = stored_ids.len();
        let st_c = Arc::clone(&st);
        let cid_c = ctx_id.clone();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let StreamEvent::Done { dp_idx, .. } = ev {
                    st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                        ctx_id: cid_c,
                        dp_idx,
                        messages,
                        tools,
                        thinking,
                        effort,
                        token_ids: stored_ids,
                        last_used_ms: unix_ms(),
                    });
                    break;
                }
            }
        });
        return Json(json!({
            "ok": true,
            "ctx_id": ctx_id,
            "async": true,
            "prompt_tokens": prompt_len_out,
        }))
        .into_response();
    }

    let mut dp_idx_out = preferred_dp.unwrap_or(0);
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

    st.oasp_ctxs.write().await.insert(StoredEngineCtx {
        ctx_id: ctx_id.clone(),
        dp_idx: dp_idx_out,
        messages,
        tools,
        thinking,
        effort,
        token_ids: stored_ids,
        last_used_ms: unix_ms(),
    });
    if let Some(pid) = parent_id {
        let _ = pid; // parent stays untouched on fork
    }

    Json(json!({
        "ok": true,
        "ctx_id": ctx_id,
        "dp_idx": dp_idx_out,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "pinned": pin_ttl_ms.is_some(),
    }))
    .into_response()
}

async fn oasp_chat(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let (mut messages, tools, preferred_dp, parent_id, thinking, effort) =
        match resolve_oasp_messages(&st, &body).await {
            Ok(v) => v,
            Err((status, err)) => return (status, Json(err)).into_response(),
        };

    let has_tools = tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let min_gen_headroom = 2048usize.min(st.max_model_len / 4);
    let prompt_ids = match render_and_encode_oasp_prompt(
        &st,
        &mut messages,
        &tools,
        thinking,
        &effort,
        min_gen_headroom,
    ) {
        Ok(ids) => ids,
        Err(resp) => return resp,
    };

    let max_allowed = st.max_model_len.saturating_sub(prompt_ids.len()).max(1);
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

    let (tx, rx) = mpsc::unbounded_channel();
    let base_prompt_ids = prompt_ids.clone();
    st.scheduler.submit(GenerateRequest {
        prompt_ids,
        thinking,
        sampling,
        tx,
        warm_only: false,
        preferred_dp,
        pin_ctx_id: sched_pin_ttl.map(|_| out_ctx_id.clone()),
        pin_ttl_ms: sched_pin_ttl,
        unpin_ctx_id: parent_id,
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
                    st_c.oasp_ctxs.write().await.insert(StoredEngineCtx {
                        ctx_id: out_ctx_id.clone(),
                        dp_idx,
                        messages: saved_messages,
                        tools,
                        thinking,
                        effort,
                        token_ids: all_ids,
                        last_used_ms: unix_ms(),
                    });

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
                            },
                            "ominix_ctx": {
                                "ctx_id": out_ctx_id,
                                "dp_idx": dp_idx,
                                "pinned": kept_pinned,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_oldest_reasoning_preserves_recent_and_tool_calls() {
        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "u1"}),
            json!({"role": "assistant", "content": null, "reasoning_content": "r1", "tool_calls": [{"id": "c1"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "t1"}),
            json!({"role": "assistant", "content": "a2", "reasoning_content": "r2"}),
            json!({"role": "assistant", "content": "a3", "reasoning_content": "r3"}),
            json!({"role": "assistant", "content": "a4", "reasoning_content": "r4"}),
        ];

        let stripped = strip_oldest_reasoning_content(&mut msgs, 2);
        assert_eq!(stripped, 2);
        assert!(msgs[2].get("reasoning_content").is_none());
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "c1");
        assert!(msgs[4].get("reasoning_content").is_none());
        assert_eq!(msgs[4]["content"], "a2");
        assert_eq!(msgs[5]["reasoning_content"], "r3");
        assert_eq!(msgs[6]["reasoning_content"], "r4");

        let stripped_all = strip_oldest_reasoning_content(&mut msgs, 0);
        assert_eq!(stripped_all, 2);
        assert!(msgs[5].get("reasoning_content").is_none());
        assert!(msgs[6].get("reasoning_content").is_none());
        assert_eq!(strip_oldest_reasoning_content(&mut msgs, 0), 0);
    }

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
}
