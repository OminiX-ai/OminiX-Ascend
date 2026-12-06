use crate::chat::{thinking_of, ChatRequest, Template, Tokens};
use crate::config::ParallelMode;
use crate::scheduler::{ContinuousScheduler, GenerateRequest, SamplingParams, StreamEvent};
use crate::tools::{parse_dsv41_tool_calls, ToolCallStreamFilter};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

pub struct ServerState {
    pub model_name: String,
    pub mode: ParallelMode,
    pub max_model_len: usize,
    pub template: Template,
    pub tokens: Arc<Tokens>,
    pub scheduler: ContinuousScheduler,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

async fn health(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "ominix-ascend-rust",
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
    let rendered = match st.template.render(&ChatRequest {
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
    let prompt_ids = match st.tokens.encode(&rendered.text) {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Tokenize error: {e}")}})),
            )
                .into_response();
        }
    };
    if prompt_ids.is_empty() || prompt_ids.len() >= st.max_model_len {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("Invalid prompt length {} (max {})", prompt_ids.len(), st.max_model_len)}})),
        )
            .into_response();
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
