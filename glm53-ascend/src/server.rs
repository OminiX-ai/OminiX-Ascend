//! Pure-Rust Axum HTTP server for GLM-5.3 on 8× Ascend 910B1:
//! - OpenAI-compatible: `GET /health`, `GET /v1/models`, `GET /metrics`,
//!   `POST /v1/chat/completions` (SSE streaming + non-streaming, reasoning_content, XML tool_calls),
//!   `POST /v1/completions`
//! - Native OASP (OminiX Agent Serving Protocol):
//!   `POST /v1/oasp/warm`, `POST /v1/oasp/pin`, `POST /v1/oasp/unpin`,
//!   `POST /v1/oasp/chat`, `GET /v1/oasp/kv/stats`

use crate::chat::{thinking_of, ChatRequest, Detok, Template, Tokens};
use crate::scheduler::{GenerateRequest, SamplingParams, SchedulerHandle, StreamEvent};
use crate::tools::{parse_assistant_output, StreamThinkToolParser};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub struct AppState {
    pub model_name: String,
    pub scheduler: SchedulerHandle,
    pub template: Template,
    pub tokens: Tokens,
    pub default_max_tokens: usize,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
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
        .route("/v1/oasp/chat", post(handle_oasp_chat))
        .route("/v1/oasp/kv/stats", get(handle_oasp_kv_stats))
        .with_state(state)
}

async fn handle_health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({"status": "ok", "engine": "glm53-ascend"})))
}

async fn handle_models(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "object": "model",
            "created": unix_now(),
            "owned_by": "ominix-ascend"
        }]
    }))
}

async fn handle_metrics(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    match st.scheduler.stats().await {
        Ok(s) => {
            let body = format!(
                "# TYPE glm53_active_requests gauge\nglm53_active_requests {}\n\
                 # TYPE glm53_waiting_requests gauge\nglm53_waiting_requests {}\n\
                 # TYPE glm53_prompt_tokens_total counter\nglm53_prompt_tokens_total {}\n\
                 # TYPE glm53_cached_tokens_total counter\nglm53_cached_tokens_total {}\n\
                 # TYPE glm53_decode_tokens_total counter\nglm53_decode_tokens_total {}\n\
                 # TYPE glm53_mtp_mean_accept gauge\nglm53_mtp_mean_accept {:.4}\n",
                s.active_requests,
                s.waiting_requests,
                s.total_prompt_tokens,
                s.total_cached_tokens,
                s.total_decode_tokens,
                s.mtp_mean_accept
            );
            (StatusCode::OK, body).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

fn parse_sampling(body: &Value, default_max: usize, eos_ids: &[i32]) -> SamplingParams {
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_max);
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

fn render_and_tokenize_chat(st: &AppState, body: &Value) -> Result<(Vec<i32>, bool), (StatusCode, String)> {
    let messages = body
        .get("messages")
        .ok_or((StatusCode::BAD_REQUEST, "missing 'messages' field".to_string()))?;
    let tools = body.get("tools").filter(|t| !t.is_null()).cloned();
    let (thinking, effort, clear_thinking) = thinking_of(body);
    let req = ChatRequest {
        messages: messages.clone(),
        tools,
        thinking,
        effort,
        clear_thinking,
    };
    let rendered = st
        .template
        .render(&req)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("template error: {e}")))?;
    let ids = st
        .tokens
        .encode(&rendered.text)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("tokenize error: {e}")))?;
    Ok((ids, rendered.started_in_think))
}

async fn handle_chat_completions(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    handle_chat_inner(st, body, None).await
}

async fn handle_chat_inner(
    st: Arc<AppState>,
    body: Value,
    oasp_pin_ctx: Option<(String, Duration)>,
) -> Response {
    let (prompt_ids, started_in_think) = match render_and_tokenize_chat(&st, &body) {
        Ok(v) => v,
        Err((code, msg)) => return (code, Json(json!({"error": {"message": msg}}))).into_response(),
    };
    let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let sampling = parse_sampling(&body, st.default_max_tokens, &st.tokens.eos_ids);
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();
    let model = st.model_name.clone();

    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx,
        warm_only: false,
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
            let mut parser = StreamThinkToolParser::new(started_in_think);
            let mut sent_role = false;
            let mut tc_counter = 0usize;

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let piece = detok.push(&st_c.tokens, token_id);
                        if piece.is_empty() {
                            continue;
                        }
                        let delta = parser.push(&piece);
                        if delta.reasoning_delta.is_some()
                            || delta.content_delta.is_some()
                            || !delta.finished_tool_calls.is_empty()
                        {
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
                            if !delta.finished_tool_calls.is_empty() {
                                let tcs: Vec<Value> = delta
                                    .finished_tool_calls
                                    .into_iter()
                                    .map(|tc| {
                                        let idx = tc_counter;
                                        tc_counter += 1;
                                        json!({
                                            "index": idx,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": { "name": tc.name, "arguments": tc.arguments }
                                        })
                                    })
                                    .collect();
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
                        d.finished_tool_calls.extend(d2.finished_tool_calls);
                        if d.reasoning_delta.is_some()
                            || d.content_delta.is_some()
                            || !d.finished_tool_calls.is_empty()
                        {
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
                            if !d.finished_tool_calls.is_empty() {
                                let tcs: Vec<Value> = d
                                    .finished_tool_calls
                                    .into_iter()
                                    .map(|tc| {
                                        let idx = tc_counter;
                                        tc_counter += 1;
                                        json!({
                                            "index": idx,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": { "name": tc.name, "arguments": tc.arguments }
                                        })
                                    })
                                    .collect();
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

                        let final_reason = if tc_counter > 0 && finish_reason == "stop" {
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
        let parsed = parse_assistant_output(&raw_text, started_in_think);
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
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "missing 'prompt'"}}))).into_response(),
    };
    let prompt_ids = match st.tokens.encode(prompt_str) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
    };
    let sampling = parse_sampling(&body, st.default_max_tokens, &st.tokens.eos_ids);
    let (tx, mut rx) = mpsc::unbounded_channel();
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: None,
        warm_only: false,
    }) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": e.to_string()}}))).into_response();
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
            StreamEvent::Done { finish_reason: fr, prompt_tokens: pt, cached_tokens: ct, completion_tokens: cp, ttft_ms: tt, total_ms: tm } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = cp;
                ttft_ms = tt;
                total_ms = tm;
                break;
            }
            StreamEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response();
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
// Native OASP Endpoints (`/v1/oasp/{warm,pin,unpin,chat,kv/stats}`)
// =============================================================================

async fn handle_oasp_warm(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt_ids = if body.get("messages").is_some() {
        match render_and_tokenize_chat(&st, &body) {
            Ok((ids, _)) => ids,
            Err((c, m)) => return (c, Json(json!({"error": m}))).into_response(),
        }
    } else if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
        match st.tokens.encode(p) {
            Ok(ids) => ids,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        }
    } else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing 'messages' or 'prompt'"}))).into_response();
    };

    let pin_ctx = body.get("context_id").and_then(|v| v.as_str()).map(|cid| {
        let ttl_s = body.get("ttl_seconds").and_then(|v| v.as_u64()).unwrap_or(600);
        (cid.to_string(), Duration::from_secs(ttl_s))
    });
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut sampling = SamplingParams::default();
    sampling.max_tokens = 0;
    if let Err(e) = st.scheduler.enqueue(GenerateRequest {
        prompt_tokens: prompt_ids,
        sampling,
        stream_tx: tx,
        oasp_pin_ctx: pin_ctx.clone(),
        warm_only: true,
    }) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": e.to_string()}))).into_response();
    }
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Done { prompt_tokens, cached_tokens, total_ms, .. } => {
                return Json(json!({
                    "status": "warmed",
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "pinned": pin_ctx.is_some(),
                    "context_id": pin_ctx.map(|(c, _)| c),
                    "warm_ms": total_ms
                }))
                .into_response();
            }
            StreamEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
            }
            _ => {}
        }
    }
    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "warm stream closed"}))).into_response()
}

async fn handle_oasp_pin(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ctx_id) = body.get("context_id").and_then(|v| v.as_str()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing 'context_id'"}))).into_response();
    };
    let ttl_s = body.get("ttl_seconds").and_then(|v| v.as_u64()).unwrap_or(600);
    let prompt_ids = if body.get("messages").is_some() {
        match render_and_tokenize_chat(&st, &body) {
            Ok((ids, _)) => ids,
            Err((c, m)) => return (c, Json(json!({"error": m}))).into_response(),
        }
    } else if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
        match st.tokens.encode(p) {
            Ok(ids) => ids,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        }
    } else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing 'messages' or 'prompt'"}))).into_response();
    };
    match st.scheduler.pin_prefix(ctx_id.to_string(), prompt_ids, Duration::from_secs(ttl_s)).await {
        Ok((dp_rank, pinned_tokens, pinned_blocks)) => Json(json!({
            "status": "pinned",
            "context_id": ctx_id,
            "dp_rank": dp_rank,
            "pinned_tokens": pinned_tokens,
            "pinned_blocks": pinned_blocks,
            "ttl_seconds": ttl_s
        }))
        .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn handle_oasp_unpin(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ctx_id) = body.get("context_id").and_then(|v| v.as_str()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing 'context_id'"}))).into_response();
    };
    match st.scheduler.unpin_prefix(ctx_id.to_string()).await {
        Ok(released) => Json(json!({"status": "ok", "context_id": ctx_id, "released": released})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn handle_oasp_chat(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let pin_ctx = body.get("context_id").and_then(|v| v.as_str()).map(|cid| {
        let ttl_s = body.get("ttl_seconds").and_then(|v| v.as_u64()).unwrap_or(600);
        (cid.to_string(), Duration::from_secs(ttl_s))
    });
    handle_chat_inner(st, body, pin_ctx).await
}

async fn handle_oasp_kv_stats(State(st): State<Arc<AppState>>) -> Response {
    match st.scheduler.stats().await {
        Ok(s) => Json(json!({
            "engine": "glm53-ascend",
            "mode": s.mode,
            "dp_size": s.dp_size,
            "block_size": s.block_size,
            "total_blocks_per_dp": s.total_blocks_per_dp,
            "free_blocks_per_dp": s.free_blocks_per_dp,
            "apc_blocks_per_dp": s.apc_blocks_per_dp,
            "pinned_blocks_per_dp": s.pinned_blocks_per_dp,
            "pinned_contexts_per_dp": s.pinned_contexts_per_dp,
            "prefix_cache_queries": s.prefix_cache_queries,
            "prefix_cache_hits": s.prefix_cache_hits,
            "active_requests": s.active_requests,
            "waiting_requests": s.waiting_requests,
            "total_prompt_tokens": s.total_prompt_tokens,
            "total_cached_tokens": s.total_cached_tokens,
            "total_decode_tokens": s.total_decode_tokens,
            "mtp": {
                "enabled": s.mtp_enabled,
                "spec_k": s.mtp_spec_k,
                "steps": s.mtp_steps,
                "accepted_tokens": s.mtp_accepted_tokens,
                "mean_accept_per_step": s.mtp_mean_accept
            }
        }))
        .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}
