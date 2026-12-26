use crate::chat::{Detok, ThinkSplit, Tokens};
use crate::dspark::DsparkProposeBatch;
use crate::kdn_bridge::{
    base64_decode, base64_encode, codec_options_for, AscendChunkBlocks, AscendHbmPagedBackend,
};
use crate::kv_cache::{PrefixBlockManager, KV_BLOCK_SIZE};
use crate::model::{DeepSeekV41Engine, StepBatch};
use crate::ram_kv::force_ram_long_kv_from_env;
use crate::vision::{CachedImage, PreprocessedImage, VisionEmbeds, IMAGE_TOKEN_ID};
use lmkdn::adapters::PagedPinnedBridge;
use lmkdn::addressing::{ChunkId, KvDirectorySnapshot, PrefixChainHasher};
use lmkdn::codec::KdnChunkFrame;
use lmkdn::dsv41::{
    decode_dsv41_chunk, encode_dsv41_chunk_with_report, extract_swa_recompute_tokens,
    Dsv41HostChunk, DSV41_DEFAULT_BLOCK_TOKENS, DSV41_PROFILE_ID, DSV41_SWA_WINDOW_TOKENS,
};
use lmkdn::profile::TransferPolicy;
use lmkdn::tcp_transport::{PipelinePushReport, TcpKvTransport};
use lmkdn::transport::{KvDeviceBridge, KvTransport, SwaRecomputeHint};
use oasp_semantic::{SemanticAutoConfig, SemanticTokenVocab};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub top_logprobs: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 1024,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            stop: Vec::new(),
            top_logprobs: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Token {
        token_id: i32,
        reasoning_delta: String,
        content_delta: String,
        top_logprobs: Option<Vec<(i32, f32)>>,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        cached_prompt_tokens: usize,
        dp_idx: usize,
    },
    Error(String),
}

pub struct GenerateRequest {
    pub prompt_ids: Vec<i32>,
    /// Optional collision-free cache-key token IDs (identical length to `prompt_ids`, with
    /// negative SHA-256 sentinels at image token positions). `None` for text-only requests.
    pub cache_ids: Option<Vec<i32>>,
    /// Optional precomputed BF16 vision embeddings aligned 1:1 with `IMAGE_TOKEN_ID` positions in `prompt_ids`.
    pub vision_embeds: Option<Arc<VisionEmbeds>>,
    pub thinking: bool,
    pub sampling: SamplingParams,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
    /// Prefill & seal 256-token APC chunks only (0 decode tokens, `finish_reason="warm"`).
    pub warm_only: bool,
    /// Optional sticky DP replica preference (from OASP `parent_ctx_id`).
    pub preferred_dp: Option<usize>,
    /// Optional OASP `ctx_id` to pin in `PrefixBlockManager` upon completion.
    pub pin_ctx_id: Option<String>,
    /// Optional pin TTL in milliseconds (used with `pin_ctx_id`).
    pub pin_ttl_ms: Option<u64>,
    /// Optional superseded parent `ctx_id` to unpin immediately on arrival.
    pub unpin_ctx_id: Option<String>,
    /// OASP QoS scheduling priority (`0..=255`; higher = higher priority; default `140` = agent).
    pub priority: u8,
    /// Optional OASP `task_id` for live `POST /v1/oasp/reprioritize`.
    pub task_id: Option<String>,
    /// 256-token chunk indices whose trailing 128-token SWA block (`swa_b1`) should be retained
    /// across SWA ring recycling (explicit OASP semantic boundaries + auto anchors + retain gap).
    pub anchor_swa_chunks: HashSet<usize>,
    /// Engine-side FreeToken-style automatic semantic anchor config for live decode tokens.
    pub semantic_auto: SemanticAutoConfig,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct PinResult {
    pub ok: bool,
    pub dp_idx: usize,
    pub pinned_tokens: usize,
    pub pinned_swa_blocks: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct DpKvStats {
    pub dp_idx: usize,
    pub usable_blocks: usize,
    pub usable_swa_blocks: usize,
    pub usable_c1_blocks: usize,
    pub usable_c2_blocks: usize,
    pub usable_hbm_c1_blocks: usize,
    pub usable_ram_c1_blocks: usize,
    pub usable_hbm_c2_blocks: usize,
    pub usable_ram_c2_blocks: usize,
    pub free_swa_blocks: usize,
    pub free_c1_blocks: usize,
    pub free_c2_blocks: usize,
    pub free_hbm_c1_blocks: usize,
    pub free_ram_c1_blocks: usize,
    pub free_hbm_c2_blocks: usize,
    pub free_ram_c2_blocks: usize,
    pub pinned_contexts: usize,
    pub pinned_swa_blocks: usize,
    pub pinned_c1_blocks: usize,
    pub apc_chunks: usize,
    pub active_seqs: usize,
    pub waiting_seqs: usize,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
}

#[derive(Clone, Debug)]
pub struct KdnExportRequest {
    pub ctx_id: Option<String>,
    pub prompt_tokens: Option<Vec<i32>>,
    pub chunk_ids: Option<Vec<ChunkId>>,
    pub preferred_dp: Option<usize>,
    pub policy: TransferPolicy,
    pub bitplane: Option<bool>,
    pub target_tcp_addr: Option<String>,
    pub target_node_id: Option<String>,
    pub return_base64: bool,
    pub model_id: String,
    pub profile_id: String,
    pub node_id: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct KdnExportChunkOut {
    pub chunk_id: String,
    pub token_start: usize,
    pub token_count: usize,
    pub raw_bf16_bytes: usize,
    pub stage1_wire_bytes: usize,
    pub wire_frame_bytes: usize,
    pub bitplane_saved_bytes: usize,
    pub swa_elided: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_base64: Option<String>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct KdnExportResponse {
    pub ok: bool,
    pub node_id: String,
    pub model_id: String,
    pub kdn_profile_id: String,
    pub dp_idx: usize,
    pub policy: TransferPolicy,
    pub exported_chunks: usize,
    pub exported_tokens: usize,
    pub raw_bf16_bytes: usize,
    pub wire_frame_bytes: usize,
    pub compression_ratio: f64,
    pub bitplane_saved_bytes: usize,
    pub swa_elided: bool,
    pub swa_recompute_hint: Option<SwaRecomputeHint>,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tcp_push: Option<PipelinePushReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<Vec<i32>>,
    pub chunks: Vec<KdnExportChunkOut>,
}

#[derive(Clone, Debug)]
pub struct KdnImportRequest {
    pub ctx_id: String,
    pub prompt_tokens: Option<Vec<i32>>,
    pub chunks_base64: Vec<String>,
    pub source_tcp_addr: Option<String>,
    pub chunk_ids: Vec<ChunkId>,
    pub preferred_dp: Option<usize>,
    pub pin_ttl_ms: Option<u64>,
    pub model_id: String,
    pub profile_id: String,
    pub node_id: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct KdnImportResponse {
    pub ok: bool,
    pub ctx_id: String,
    pub node_id: String,
    pub kdn_profile_id: String,
    pub dp_idx: usize,
    pub hydrated_blocks: usize,
    pub hydrated_chunks: usize,
    pub deduplicated_chunks: usize,
    pub hydrated_tokens: usize,
    pub pinned_swa_blocks: usize,
    pub swa_elided: bool,
    pub swa_recompute_tokens: usize,
    pub swa_recompute_hint: Option<SwaRecomputeHint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_recompute_token_ids: Option<Vec<i32>>,
    pub wire_bytes_imported: usize,
    pub elapsed_ms: u64,
    pub chunk_ids: Vec<String>,
}

pub struct TieredSpillGathered {
    pub dp_idx: usize,
    pub total_resident_chunks: usize,
    pub gathered: Vec<Dsv41HostChunk>,
}

enum SchedulerControl {
    PinCtx {
        ctx_id: String,
        prompt_ids: Vec<i32>,
        preferred_dp: Option<usize>,
        ttl_ms: u64,
        reply: oneshot::Sender<PinResult>,
    },
    UnpinCtx {
        ctx_id: String,
        reply: Option<oneshot::Sender<bool>>,
    },
    KvStats {
        reply: oneshot::Sender<Vec<DpKvStats>>,
    },
    EncodeVision {
        preps: Vec<PreprocessedImage>,
        reply: oneshot::Sender<Result<Vec<Arc<CachedImage>>, String>>,
    },
    KdnDirectory {
        node_id: String,
        model_id: String,
        profile_id: String,
        reply: oneshot::Sender<KvDirectorySnapshot>,
    },
    KdnExport {
        req: KdnExportRequest,
        reply: oneshot::Sender<Result<KdnExportResponse, String>>,
    },
    KdnImport {
        req: KdnImportRequest,
        reply: oneshot::Sender<Result<KdnImportResponse, String>>,
    },
    ProbeHbmPrefix {
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
        reply: oneshot::Sender<(usize, usize)>,
    },
    TieredSpillGather {
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
        skip_chunk_ids: HashSet<ChunkId>,
        include_swa_on_last: bool,
        swa_chunk_indices: HashSet<usize>,
        model_id: String,
        profile_id: String,
        reply: oneshot::Sender<Result<TieredSpillGathered, String>>,
    },
    TieredRestoreFrames {
        ctx_id: String,
        prompt_tokens: Vec<i32>,
        frames: Vec<KdnChunkFrame>,
        preferred_dp: Option<usize>,
        pin_ttl_ms: Option<u64>,
        model_id: String,
        profile_id: String,
        node_id: String,
        reply: oneshot::Sender<Result<KdnImportResponse, String>>,
    },
    Reprioritize {
        task_id: String,
        priority: u8,
        reply: oneshot::Sender<bool>,
    },
}

enum InboxItem {
    Generate(GenerateRequest),
    Control(SchedulerControl),
}

/// Prometheus-compatible live metrics (zero-lock atomics).
#[derive(Default)]
pub struct EngineMetrics {
    pub requests_running: AtomicUsize,
    pub requests_waiting: AtomicUsize,
    pub prefix_cache_queries: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub steps_total: AtomicU64,
    pub last_step_us: AtomicU64,
    pub spec_verify_steps_total: AtomicU64,
    pub spec_accepted_tokens_total: AtomicU64,
    pub spec_draft_tokens_total: AtomicU64,
    pub kv_preemptions_total: AtomicU64,
    pub pinned_kv_blocks: AtomicUsize,
    pub pinned_contexts: AtomicUsize,
    pub oasp_warm_requests_total: AtomicU64,
    pub oasp_pin_requests_total: AtomicU64,
    pub oasp_reprioritize_total: AtomicU64,
}

impl EngineMetrics {
    pub fn render_prometheus(&self, model_name: &str) -> String {
        let running = self.requests_running.load(Ordering::Relaxed);
        let waiting = self.requests_waiting.load(Ordering::Relaxed);
        let queries = self.prefix_cache_queries.load(Ordering::Relaxed);
        let hits = self.prefix_cache_hits.load(Ordering::Relaxed);
        let prompt = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen = self.generation_tokens_total.load(Ordering::Relaxed);
        let steps = self.steps_total.load(Ordering::Relaxed);
        let step_us = self.last_step_us.load(Ordering::Relaxed);
        let spec_steps = self.spec_verify_steps_total.load(Ordering::Relaxed);
        let spec_acc = self.spec_accepted_tokens_total.load(Ordering::Relaxed);
        let spec_draft = self.spec_draft_tokens_total.load(Ordering::Relaxed);
        let kv_preempts = self.kv_preemptions_total.load(Ordering::Relaxed);
        let pinned_blocks = self.pinned_kv_blocks.load(Ordering::Relaxed);
        let pinned_ctxs = self.pinned_contexts.load(Ordering::Relaxed);
        let warm_reqs = self.oasp_warm_requests_total.load(Ordering::Relaxed);
        let pin_reqs = self.oasp_pin_requests_total.load(Ordering::Relaxed);
        let avg_acc = if spec_steps > 0 {
            spec_acc as f64 / spec_steps as f64
        } else {
            0.0
        };
        format!(
            "# TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{{model_name=\"{model_name}\"}} {running}\n\
             # TYPE vllm:num_requests_waiting gauge\n\
             vllm:num_requests_waiting{{model_name=\"{model_name}\"}} {waiting}\n\
             # TYPE vllm:prefix_cache_queries_total counter\n\
             vllm:prefix_cache_queries_total{{model_name=\"{model_name}\"}} {queries}\n\
             # TYPE vllm:prefix_cache_hits_total counter\n\
             vllm:prefix_cache_hits_total{{model_name=\"{model_name}\"}} {hits}\n\
             # TYPE vllm:prompt_tokens_total counter\n\
             vllm:prompt_tokens_total{{model_name=\"{model_name}\"}} {prompt}\n\
             # TYPE vllm:generation_tokens_total counter\n\
             vllm:generation_tokens_total{{model_name=\"{model_name}\"}} {gen}\n\
             # TYPE ominix:steps_total counter\n\
             ominix:steps_total{{model_name=\"{model_name}\"}} {steps}\n\
             # TYPE ominix:last_step_latency_us gauge\n\
             ominix:last_step_latency_us{{model_name=\"{model_name}\"}} {step_us}\n\
             # TYPE ominix:spec_verify_steps_total counter\n\
             ominix:spec_verify_steps_total{{model_name=\"{model_name}\"}} {spec_steps}\n\
             # TYPE ominix:spec_accepted_tokens_total counter\n\
             ominix:spec_accepted_tokens_total{{model_name=\"{model_name}\"}} {spec_acc}\n\
             # TYPE ominix:spec_draft_tokens_total counter\n\
             ominix:spec_draft_tokens_total{{model_name=\"{model_name}\"}} {spec_draft}\n\
             # TYPE ominix:spec_avg_accept_tokens gauge\n\
             ominix:spec_avg_accept_tokens{{model_name=\"{model_name}\"}} {avg_acc:.3}\n\
             # TYPE ominix:kv_preemptions_total counter\n\
             ominix:kv_preemptions_total{{model_name=\"{model_name}\"}} {kv_preempts}\n\
             # TYPE ominix:pinned_kv_blocks gauge\n\
             ominix:pinned_kv_blocks{{model_name=\"{model_name}\"}} {pinned_blocks}\n\
             # TYPE ominix:pinned_contexts gauge\n\
             ominix:pinned_contexts{{model_name=\"{model_name}\"}} {pinned_ctxs}\n\
             # TYPE ominix:oasp_warm_requests_total counter\n\
             ominix:oasp_warm_requests_total{{model_name=\"{model_name}\"}} {warm_reqs}\n\
             # TYPE ominix:oasp_pin_requests_total counter\n\
             ominix:oasp_pin_requests_total{{model_name=\"{model_name}\"}} {pin_reqs}\n"
        )
    }
}

/// Fast deterministic SplitMix64 PRNG for pure-Rust top-p/top-k/temperature sampling.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e3779b97f4a7c15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_from_logits(logits: &[f32], params: &SamplingParams, rng: &mut Rng64) -> i32 {
    verify_or_sample_from_logits(logits, None, params, rng).0
}

/// Exact lossless speculative verification + sampling for both greedy (`temperature == 0`)
/// and stochastic (`temperature > 0`, `top_p`, `top_k`) decoding!
/// For a deterministic draft token `d`: accepts `d` with exact probability `p_target(d)`,
/// otherwise resamples from residual `p_target(x) / (1 - p_target(d))` over `x != d`
/// -> marginal output distribution equals `p_target(x)` identically!
fn verify_or_sample_from_logits(
    logits: &[f32],
    draft_tok: Option<i32>,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> (i32, bool) {
    if params.temperature <= 1e-6 {
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        let tok = best_id as i32;
        return (tok, draft_tok == Some(tok));
    }
    let inv_t = 1.0 / params.temperature;
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(256);
    let cutoff = max_v - 18.0 * params.temperature;
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            cands.push((i, ((v - max_v) * inv_t).exp()));
        }
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && cands.len() > params.top_k {
        cands.truncate(params.top_k);
    }
    let sum_all: f32 = cands.iter().map(|&(_, p)| p).sum();
    if params.top_p < 1.0 && cands.len() > 1 {
        let mut cum = 0.0f32;
        let mut keep = 1usize;
        for (idx, &(_, p)) in cands.iter().enumerate() {
            cum += p / sum_all;
            keep = idx + 1;
            if cum >= params.top_p {
                break;
            }
        }
        cands.truncate(keep);
    }
    let total: f32 = cands.iter().map(|&(_, p)| p).sum();
    if let Some(d) = draft_tok {
        let p_d = cands
            .iter()
            .find(|&&(id, _)| id as i32 == d)
            .map_or(0.0, |&(_, w)| w / total.max(1e-30));
        if rng.next_f32() < p_d {
            return (d, true);
        }
        // Rejected: exact residual sample from `p_target(x)` with `d` removed
        let rem_total: f32 = cands
            .iter()
            .filter(|&&(id, _)| id as i32 != d)
            .map(|&(_, w)| w)
            .sum();
        if rem_total > 0.0 {
            let mut r = rng.next_f32() * rem_total;
            for &(id, w) in &cands {
                if id as i32 == d {
                    continue;
                }
                if r <= w {
                    return (id as i32, false);
                }
                r -= w;
            }
        }
        let fallback = cands
            .iter()
            .find(|&&(id, _)| id as i32 != d)
            .or_else(|| cands.first())
            .map_or(0, |&(id, _)| id as i32);
        return (fallback, false);
    }

    let mut r = rng.next_f32() * total;
    for &(id, p) in &cands {
        if r <= p {
            return (id as i32, false);
        }
        r -= p;
    }
    (cands.first().map_or(0, |&(id, _)| id as i32), false)
}

/// Hardware-swept optimal DSpark speculation length `K` on 8× Ascend 910B1 (ADR-0004):
/// - `b_dp <= 16` (`C <= 32` DP2 / `C <= 16` DP1): `K = 5` (lowest latency & highest per-user tok/s)
/// - `16 < b_dp <= 24` (`C = 48` DP2 / `C = 24` DP1): `K = 4` (`+7.3%` agg & `+2.6%` per-user vs K=5)
/// - `b_dp > 24` (`C = 64` DP2 / `C = 32` DP1): `K = 3` (`2,622.8 tok/s` at C=64, `+9.3%` vs K=5, `+13.8%` vs ADR-0003)
#[inline]
fn adaptive_spec_k(max_b_dp: usize, max_spec_k: usize) -> usize {
    if max_spec_k == 0 {
        return 0;
    }
    let cap = if max_b_dp <= 16 {
        5
    } else if max_b_dp <= 24 {
        4
    } else {
        3
    };
    max_spec_k.min(cap)
}

#[inline]
fn adaptive_prefill_chunk_cap(max_batched_tokens: usize, current_computed_len: usize) -> usize {
    if current_computed_len < 131_072 {
        return max_batched_tokens;
    }
    static LONG_CHUNK_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *LONG_CHUNK_OVERRIDE.get_or_init(|| {
        std::env::var("DSV41_LONG_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 128)
    });
    if let Some(c) = ov {
        return max_batched_tokens.min(c);
    }
    if current_computed_len < 262_144 {
        max_batched_tokens.min(1024)
    } else {
        max_batched_tokens.min(512)
    }
}

struct ActiveSeq {
    seq_slot: usize,
    all_ids: Vec<i32>,
    /// Optional collision-free cache-key token IDs (same length as `all_ids`; `None` for text-only).
    cache_ids: Option<Vec<i32>>,
    /// Optional precomputed BF16 vision embeddings for every `IMAGE_TOKEN_ID` in the prompt.
    vision_embeds: Option<Arc<VisionEmbeds>>,
    /// Prefix sum of `IMAGE_TOKEN_ID` counts over `prompt_len` (`len == prompt_len + 1` when multimodal, else empty).
    vision_prefix_counts: Vec<usize>,
    prompt_len: usize,
    cached_prompt_tokens: usize,
    /// Number of tokens whose KV cache has already been computed (starts at `cached_prompt_tokens`).
    computed_len: usize,
    /// Number of 256-token APC chunks already sealed.
    sealed_chunks: usize,
    last_apc_hash: u64,
    kdn_hasher: PrefixChainHasher,
    swa_blocks: Vec<i32>,
    c1_blocks: Vec<i32>,
    c2_blocks: Vec<i32>,
    sampling: SamplingParams,
    rng: Rng64,
    detok: Detok,
    split: ThinkSplit,
    generated_tokens: usize,
    reasoning_tokens: usize,
    emitted_tail: String,
    /// Pending DSpark speculative draft tokens (`len == k_draft` when verify-ready, empty otherwise).
    draft_tokens: Vec<i32>,
    dp_idx: usize,
    warm_only: bool,
    pin_ctx_id: Option<String>,
    pin_ttl_ms: Option<u64>,
    priority: u8,
    task_id: Option<String>,
    anchor_swa_chunks: HashSet<usize>,
    semantic_auto: SemanticAutoConfig,
    semantic_vocab: Arc<SemanticTokenVocab>,
    tx: mpsc::UnboundedSender<StreamEvent>,
}

impl ActiveSeq {
    #[inline]
    fn cache_key(&self) -> &[i32] {
        self.cache_ids.as_deref().unwrap_or(&self.all_ids)
    }

    #[inline]
    fn push_tok(&mut self, tok: i32) {
        let pos = self.all_ids.len();
        self.all_ids.push(tok);
        if let Some(ref mut cids) = self.cache_ids {
            cids.push(tok);
        }
        // FreeToken-style live decode semantic anchor detection (e.g. `<think>`, `</think>`,
        // `<tool_call>` / `<｜DSML｜function_calls>`): preserve the SWA window covering this
        // anchor chunk so subsequent client rewrites / thinking-strips stay 0-recompute!
        if self.anchor_swa_chunks.len() < 32
            && self
                .semantic_vocab
                .classify_decode_token(tok, &self.semantic_auto)
                .is_some()
        {
            let c_idx = pos / 256;
            if c_idx > 0 && pos % 256 < 128 {
                self.anchor_swa_chunks.insert(c_idx - 1);
            }
            self.anchor_swa_chunks.insert(c_idx);
        }
    }
}

struct DeferredEmit {
    seq_idx: usize,
    next_tok: i32,
    lp_opt: Option<Vec<(i32, f32)>>,
    finish_reason: Option<&'static str>,
}

/// Flush one deferred token emission (detok + `<think>` split + SSE channel send) concurrently
/// while the 8 Ascend 910B1 NPUs execute DSpark propose in the background!
/// Returns `true` if the sequence finished (EOS, max_tokens, or disconnected client).
fn flush_deferred_emit(seq: &mut ActiveSeq, ev: DeferredEmit, tokens: &Tokens) -> bool {
    if ev.next_tok == tokens.eos {
        let (r_tail, c_tail) = seq.split.finish();
        if !r_tail.is_empty() || !c_tail.is_empty() {
            let _ = seq.tx.send(StreamEvent::Token {
                token_id: ev.next_tok,
                reasoning_delta: r_tail,
                content_delta: c_tail,
                top_logprobs: ev.lp_opt,
            });
        }
        let _ = seq.tx.send(StreamEvent::Done {
            finish_reason: "stop".to_string(),
            prompt_tokens: seq.prompt_len,
            completion_tokens: seq.generated_tokens,
            reasoning_tokens: seq.reasoning_tokens,
            cached_prompt_tokens: seq.cached_prompt_tokens,
            dp_idx: seq.dp_idx,
        });
        return true;
    }

    let piece = seq.detok.push(tokens, ev.next_tok);
    let was_in_content = seq.split.in_content();
    let (r_delta, c_delta) = seq.split.push(&piece);
    if !was_in_content && (!r_delta.is_empty() || !seq.split.in_content()) {
        seq.reasoning_tokens += 1;
    }

    let send_ok = seq
        .tx
        .send(StreamEvent::Token {
            token_id: ev.next_tok,
            reasoning_delta: r_delta,
            content_delta: c_delta,
            top_logprobs: ev.lp_opt,
        })
        .is_ok();

    if !send_ok {
        return true;
    }
    if let Some(reason) = ev.finish_reason {
        let (r_tail, c_tail) = seq.split.finish();
        if !r_tail.is_empty() || !c_tail.is_empty() {
            let _ = seq.tx.send(StreamEvent::Token {
                token_id: -1,
                reasoning_delta: r_tail,
                content_delta: c_tail,
                top_logprobs: None,
            });
        }
        let _ = seq.tx.send(StreamEvent::Done {
            finish_reason: reason.to_string(),
            prompt_tokens: seq.prompt_len,
            completion_tokens: seq.generated_tokens,
            reasoning_tokens: seq.reasoning_tokens,
            cached_prompt_tokens: seq.cached_prompt_tokens,
            dp_idx: seq.dp_idx,
        });
        return true;
    }
    false
}

/// Emit one verified/sampled token to the client SSE stream inline (used when custom stop strings are configured).
/// Returns `true` if sequence is now finished.
fn emit_token_to_seq(
    seq: &mut ActiveSeq,
    next_tok: i32,
    lp_opt: Option<Vec<(i32, f32)>>,
    tokens: &Tokens,
    metrics: &EngineMetrics,
) -> bool {
    seq.generated_tokens += 1;
    metrics.generation_tokens_total.fetch_add(1, Ordering::Relaxed);

    if next_tok == tokens.eos {
        let (r_tail, c_tail) = seq.split.finish();
        if !r_tail.is_empty() || !c_tail.is_empty() {
            let _ = seq.tx.send(StreamEvent::Token {
                token_id: next_tok,
                reasoning_delta: r_tail,
                content_delta: c_tail,
                top_logprobs: lp_opt,
            });
        }
        let _ = seq.tx.send(StreamEvent::Done {
            finish_reason: "stop".to_string(),
            prompt_tokens: seq.prompt_len,
            completion_tokens: seq.generated_tokens,
            reasoning_tokens: seq.reasoning_tokens,
            cached_prompt_tokens: seq.cached_prompt_tokens,
            dp_idx: seq.dp_idx,
        });
        return true;
    }

    seq.push_tok(next_tok);
    let piece = seq.detok.push(tokens, next_tok);
    let was_in_content = seq.split.in_content();
    let (r_delta, c_delta) = seq.split.push(&piece);
    if !was_in_content && (!r_delta.is_empty() || !seq.split.in_content()) {
        seq.reasoning_tokens += 1;
    }

    let mut hit_stop = false;
    if !seq.sampling.stop.is_empty() && !c_delta.is_empty() {
        seq.emitted_tail.push_str(&c_delta);
        if seq.emitted_tail.len() > 256 {
            let keep = seq.emitted_tail.len() - 128;
            if seq.emitted_tail.is_char_boundary(keep) {
                seq.emitted_tail.drain(..keep);
            }
        }
        for st in &seq.sampling.stop {
            if !st.is_empty() && seq.emitted_tail.ends_with(st) {
                hit_stop = true;
                break;
            }
        }
    }

    let send_ok = seq
        .tx
        .send(StreamEvent::Token {
            token_id: next_tok,
            reasoning_delta: r_delta,
            content_delta: c_delta,
            top_logprobs: lp_opt,
        })
        .is_ok();

    if !send_ok {
        return true;
    }
    if hit_stop || seq.generated_tokens >= seq.sampling.max_tokens {
        let (r_tail, c_tail) = seq.split.finish();
        if !r_tail.is_empty() || !c_tail.is_empty() {
            let _ = seq.tx.send(StreamEvent::Token {
                token_id: -1,
                reasoning_delta: r_tail,
                content_delta: c_tail,
                top_logprobs: None,
            });
        }
        let _ = seq.tx.send(StreamEvent::Done {
            finish_reason: if hit_stop { "stop" } else { "length" }.to_string(),
            prompt_tokens: seq.prompt_len,
            completion_tokens: seq.generated_tokens,
            reasoning_tokens: seq.reasoning_tokens,
            cached_prompt_tokens: seq.cached_prompt_tokens,
            dp_idx: seq.dp_idx,
        });
        return true;
    }
    false
}

fn finish_seq_with_reason(seq: &mut ActiveSeq, reason: &str) {
    let (r_tail, c_tail) = seq.split.finish();
    if !r_tail.is_empty() || !c_tail.is_empty() {
        let _ = seq.tx.send(StreamEvent::Token {
            token_id: -1,
            reasoning_delta: r_tail,
            content_delta: c_tail,
            top_logprobs: None,
        });
    }
    let _ = seq.tx.send(StreamEvent::Done {
        finish_reason: reason.to_string(),
        prompt_tokens: seq.prompt_len,
        completion_tokens: seq.generated_tokens,
        reasoning_tokens: seq.reasoning_tokens,
        cached_prompt_tokens: seq.cached_prompt_tokens,
        dp_idx: seq.dp_idx,
    });
}

enum WaitingItem {
    New(GenerateRequest),
    Preempted(ActiveSeq),
}

impl WaitingItem {
    #[inline]
    fn tx(&self) -> &mpsc::UnboundedSender<StreamEvent> {
        match self {
            WaitingItem::New(r) => &r.tx,
            WaitingItem::Preempted(s) => &s.tx,
        }
    }

    #[inline]
    fn ids(&self) -> &[i32] {
        match self {
            WaitingItem::New(r) => &r.prompt_ids,
            WaitingItem::Preempted(s) => &s.all_ids,
        }
    }

    #[inline]
    fn cache_key(&self) -> &[i32] {
        match self {
            WaitingItem::New(r) => r.cache_ids.as_deref().unwrap_or(&r.prompt_ids),
            WaitingItem::Preempted(s) => s.cache_key(),
        }
    }

    #[inline]
    fn priority(&self) -> u8 {
        match self {
            WaitingItem::New(r) => r.priority,
            WaitingItem::Preempted(s) => s.priority,
        }
    }

    #[inline]
    fn task_id(&self) -> Option<&str> {
        match self {
            WaitingItem::New(r) => r.task_id.as_deref(),
            WaitingItem::Preempted(s) => s.task_id.as_deref(),
        }
    }

    #[inline]
    fn set_priority(&mut self, prio: u8) {
        match self {
            WaitingItem::New(r) => r.priority = prio,
            WaitingItem::Preempted(s) => s.priority = prio,
        }
    }
}

enum SchedBatch {
    Normal(Vec<(usize, bool, usize)>),
    Verify {
        k_ver: usize,
        entries: Vec<(usize, usize)>, // (seq_idx, start_pos)
    },
}

struct DpReplicaState {
    dp_idx: usize,
    kdn_model_id: String,
    kdn_profile_id: String,
    blk_mgr: PrefixBlockManager,
    free_seq_slots: VecDeque<usize>,
    waiting: VecDeque<WaitingItem>,
    active: Vec<ActiveSeq>,
    /// Tracks recent first-256-token prefix hashes cached on this DP replica for affinity routing.
    known_prefix_hashes: HashMap<u64, u64>,
    tick: u64,
    /// True when the last `admit_waiting` stopped due to KV block exhaustion (avoids stalling DSpark!).
    admit_blocked_by_kv: bool,
    semantic_vocab: Arc<SemanticTokenVocab>,
}

impl DpReplicaState {
    #[allow(dead_code)]
    fn new(num_blocks: usize, max_seqs: usize) -> Self {
        Self::new_with_dp(
            0,
            num_blocks,
            num_blocks,
            0,
            num_blocks,
            0,
            false,
            max_seqs,
            "dsv41".into(),
            DSV41_PROFILE_ID.into(),
        )
    }

    #[allow(dead_code)]
    fn new_3pool(
        num_swa_blocks: usize,
        num_c1_blocks: usize,
        num_c2_blocks: usize,
        max_seqs: usize,
    ) -> Self {
        Self::new_with_dp(
            0,
            num_swa_blocks,
            num_c1_blocks,
            0,
            num_c2_blocks,
            0,
            false,
            max_seqs,
            "dsv41".into(),
            DSV41_PROFILE_ID.into(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_dp(
        dp_idx: usize,
        num_swa_blocks: usize,
        num_c1_blocks: usize,
        num_ram_c1_blocks: usize,
        num_c2_blocks: usize,
        num_ram_c2_blocks: usize,
        force_ram_long_kv: bool,
        max_seqs: usize,
        kdn_model_id: String,
        kdn_profile_id: String,
    ) -> Self {
        let mut free_seq_slots = VecDeque::with_capacity(max_seqs);
        for s in 0..max_seqs {
            free_seq_slots.push_back(s);
        }
        Self {
            dp_idx,
            kdn_model_id,
            kdn_profile_id,
            blk_mgr: PrefixBlockManager::new_3pool_with_ram(
                num_swa_blocks,
                num_c1_blocks,
                num_ram_c1_blocks,
                num_c2_blocks,
                num_ram_c2_blocks,
                force_ram_long_kv,
            ),
            free_seq_slots,
            waiting: VecDeque::new(),
            active: Vec::new(),
            known_prefix_hashes: HashMap::new(),
            tick: 0,
            admit_blocked_by_kv: false,
            semantic_vocab: Arc::new(SemanticTokenVocab::default()),
        }
    }

    /// Ensure `active[idx]` holds live physical blocks across all 3 pools for `[start_pos .. end_pos)`:
    /// - `c1_blocks`: `0..ceil(end_pos / 128)`
    /// - `c2_blocks`: `0..(end_pos / 2 / 128 + 1)`
    /// - `swa_blocks`: live (`> 0`) for active window `start_pos / 128 .. ceil(end_pos / 128)` (older retired slots stay `0`!).
    fn ensure_seq_blocks_for_range(&mut self, idx: usize, start_pos: usize, end_pos: usize) -> bool {
        let need_c1 = (end_pos + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let need_c2 = ((end_pos / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;
        let start_swa_blk = start_pos / KV_BLOCK_SIZE;

        while self.active[idx].c1_blocks.len() < need_c1 {
            match self.blk_mgr.alloc_c1_block() {
                Ok(b) => self.active[idx].c1_blocks.push(b),
                Err(_) => {
                    if self.blk_mgr.evict_oldest_pin() {
                        continue;
                    }
                    return false;
                }
            }
        }
        while self.active[idx].c2_blocks.len() < need_c2 {
            match self.blk_mgr.alloc_c2_block() {
                Ok(b) => self.active[idx].c2_blocks.push(b),
                Err(_) => {
                    if self.blk_mgr.evict_oldest_pin() {
                        continue;
                    }
                    return false;
                }
            }
        }
        if self.active[idx].swa_blocks.len() < start_swa_blk {
            self.active[idx].swa_blocks.resize(start_swa_blk, 0);
        }
        for slot_i in start_swa_blk..need_c1 {
            let needs_alloc = slot_i >= self.active[idx].swa_blocks.len()
                || self.active[idx].swa_blocks[slot_i] <= 0;
            if !needs_alloc {
                continue;
            }
            let blk = loop {
                match self.blk_mgr.alloc_swa_block() {
                    Ok(b) => break b,
                    Err(_) => {
                        if self.blk_mgr.evict_oldest_pin() {
                            continue;
                        }
                        return false;
                    }
                }
            };
            if slot_i < self.active[idx].swa_blocks.len() {
                self.active[idx].swa_blocks[slot_i] = blk;
            } else {
                self.active[idx].swa_blocks.push(blk);
            }
        }
        true
    }

    /// Insert into `waiting` ordered by descending OASP `priority` (FIFO within equal priority).
    fn push_waiting_priority(&mut self, item: WaitingItem) {
        let p = item.priority();
        if let Some(pos) = self.waiting.iter().position(|w| w.priority() < p) {
            self.waiting.insert(pos, item);
        } else {
            self.waiting.push_back(item);
        }
    }

    /// Live OASP `task.reprioritize` update across both `waiting` (re-ordered) and `active`.
    fn reprioritize_task(&mut self, task_id: &str, new_prio: u8) -> bool {
        let mut updated = false;
        for seq in &mut self.active {
            if seq.task_id.as_deref() == Some(task_id) {
                seq.priority = new_prio;
                updated = true;
            }
        }
        if let Some(pos) = self.waiting.iter().position(|w| w.task_id() == Some(task_id)) {
            if let Some(mut item) = self.waiting.remove(pos) {
                item.set_priority(new_prio);
                self.push_waiting_priority(item);
                updated = true;
            }
        }
        updated
    }

    fn build_kdn_hasher(&self, prefix_cache_key: &[i32], matched_tokens: usize) -> PrefixChainHasher {
        let mut h = PrefixChainHasher::new(
            &self.kdn_model_id,
            &self.kdn_profile_id,
            DSV41_DEFAULT_BLOCK_TOKENS,
        )
        .expect("DSV41_DEFAULT_BLOCK_TOKENS > 0");
        let n_chunks = matched_tokens / DSV41_DEFAULT_BLOCK_TOKENS;
        for c in 0..n_chunks {
            let start = c * DSV41_DEFAULT_BLOCK_TOKENS;
            let end = start + DSV41_DEFAULT_BLOCK_TOKENS;
            if end <= prefix_cache_key.len() {
                let _ = h.push_block(&prefix_cache_key[start..end]);
            }
        }
        h
    }

    /// Immediately prune disconnected clients from BOTH `waiting` and `active`, freeing KV blocks & slots!
    fn prune_disconnected(&mut self) -> usize {
        let waiting_before = self.waiting.len();
        self.waiting.retain(|item| !item.tx().is_closed());
        let mut freed_active = 0usize;
        for idx in (0..self.active.len()).rev() {
            if self.active[idx].tx.is_closed() {
                let seq = self.active.swap_remove(idx);
                self.blk_mgr
                    .free_sequence_blocks(&seq.swa_blocks, &seq.c1_blocks, &seq.c2_blocks);
                self.free_seq_slots.push_back(seq.seq_slot);
                freed_active += 1;
            }
        }
        if freed_active > 0 || self.waiting.len() < waiting_before {
            self.admit_blocked_by_kv = false;
        }
        freed_active
    }

    #[inline]
    fn can_admit_waiting(
        &self,
        surviving_active: usize,
        max_seqs_per_dp: usize,
        freed_any: bool,
    ) -> bool {
        !self.waiting.is_empty()
            && surviving_active < max_seqs_per_dp
            && (!self.admit_blocked_by_kv || freed_any || surviving_active == 0)
    }

    fn admit_waiting(&mut self, max_seqs_per_dp: usize) {
        let now = Instant::now();
        if self.blk_mgr.expire_pins(now) > 0 {
            self.admit_blocked_by_kv = false;
        }
        let mut dropped_front = false;
        while let Some(front) = self.waiting.front() {
            if front.tx().is_closed() {
                self.waiting.pop_front();
                dropped_front = true;
            } else {
                break;
            }
        }
        if dropped_front || self.active.is_empty() {
            self.admit_blocked_by_kv = false;
        }
        if self.admit_blocked_by_kv {
            return;
        }
        let usable_c1 = self.blk_mgr.usable_c1_blocks();
        let usable_c2 = self.blk_mgr.usable_c2_blocks();
        while self.active.len() < max_seqs_per_dp && !self.waiting.is_empty() {
            if self.waiting.front().unwrap().tx().is_closed() {
                self.waiting.pop_front();
                continue;
            }
            // Fast-path for OASP `warm_only` when every full 256-token chunk is already in APC:
            // zero NPU compute — pin immediately and complete in <50 µs!
            if let Some(WaitingItem::New(req)) = self.waiting.front() {
                if req.warm_only {
                    let ckey = req.cache_ids.as_deref().unwrap_or(&req.prompt_ids);
                    let align_len = (ckey.len() / 256) * 256;
                    let cached_full = if align_len == 0 {
                        0
                    } else {
                        let mut probe = ckey[..align_len].to_vec();
                        probe.push(0);
                        self.blk_mgr.probe_prefix_hit_tokens(&probe)
                    };
                    if align_len == 0 || cached_full >= align_len {
                        let WaitingItem::New(req) = self.waiting.pop_front().unwrap() else { unreachable!() };
                        if let (Some(cid), Some(ttl)) = (req.pin_ctx_id, req.pin_ttl_ms) {
                            if ttl > 0 && align_len > 0 {
                                let ck = req.cache_ids.as_deref().unwrap_or(&req.prompt_ids);
                                self.blk_mgr.pin_prefix(
                                    cid,
                                    &ck[..align_len],
                                    Duration::from_millis(ttl),
                                    now,
                                );
                            }
                        }
                        let _ = req.tx.send(StreamEvent::Done {
                            finish_reason: "warm".to_string(),
                            prompt_tokens: req.prompt_ids.len(),
                            completion_tokens: 0,
                            reasoning_tokens: 0,
                            cached_prompt_tokens: cached_full,
                            dp_idx: self.dp_idx,
                        });
                        continue;
                    }
                }
            }

            let ids_len = match self.waiting.front().unwrap() {
                WaitingItem::New(r) if r.warm_only => (r.prompt_ids.len() / 256) * 256,
                other => other.ids().len(),
            };
            let need_c1 = (ids_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            let need_c2 = ((ids_len / 2) + KV_BLOCK_SIZE) / KV_BLOCK_SIZE;

            // Reject / terminate oversized single requests immediately so they never head-of-line block!
            if need_c1 > usable_c1 || need_c2 > usable_c2 {
                match self.waiting.pop_front().unwrap() {
                    WaitingItem::New(req) => {
                        let _ = req.tx.send(StreamEvent::Error(format!(
                            "Prompt length {} exceeds per-DP KV cache capacity ({} tokens / c1={} c2={})",
                            ids_len,
                            usable_c1.min(usable_c2 * 2) * KV_BLOCK_SIZE,
                            usable_c1,
                            usable_c2,
                        )));
                    }
                    WaitingItem::Preempted(mut seq) => {
                        finish_seq_with_reason(&mut seq, "length");
                    }
                }
                continue;
            }

            // Leave decode headroom when admitting a 2nd+ concurrent sequence to avoid immediate thrash-preemption
            let (headroom_swa, headroom_c1, headroom_c2) = if self.active.is_empty() {
                (0, 0, 0)
            } else {
                (4, 4, 2)
            };
            while !self.active.is_empty()
                && (self.blk_mgr.free_swa_blocks() < headroom_swa
                    || self.blk_mgr.free_c1_blocks() < headroom_c1
                    || self.blk_mgr.free_c2_blocks() < headroom_c2)
            {
                if !self.blk_mgr.evict_oldest_pin() {
                    break;
                }
            }
            if !self.active.is_empty()
                && (self.blk_mgr.free_swa_blocks() < headroom_swa
                    || self.blk_mgr.free_c1_blocks() < headroom_c1
                    || self.blk_mgr.free_c2_blocks() < headroom_c2)
            {
                self.admit_blocked_by_kv = true;
                break;
            }

            let Some(mut item) = self.waiting.pop_front() else { break };
            if let WaitingItem::New(ref mut req) = item {
                if req.warm_only {
                    let align_len = (req.prompt_ids.len() / 256) * 256;
                    req.prompt_ids.truncate(align_len);
                    if let Some(ref mut cids) = req.cache_ids {
                        cids.truncate(align_len);
                    }
                }
            }
            let Some(seq_slot) = self.free_seq_slots.pop_front() else {
                self.waiting.push_front(item);
                break;
            };
            let prev_apc_q = self.blk_mgr.prefix_cache_queries;
            let prev_apc_h = self.blk_mgr.prefix_cache_hits;
            let (swa_blocks, mut c1_blocks, mut c2_blocks, matched_tokens, last_hash) =
                self.blk_mgr.match_prefix(item.cache_key());

            // Pre-reserve C1 + C2 Long KV for the full prompt; SWA ring blocks are allocated lazily
            // per prefill chunk & recycled immediately after each step (enabling 1M context!).
            let mut alloc_ok = true;
            while c1_blocks.len() < need_c1 {
                match self.blk_mgr.alloc_c1_block() {
                    Ok(b) => c1_blocks.push(b),
                    Err(_) => {
                        if self.blk_mgr.evict_oldest_pin() {
                            continue;
                        }
                        alloc_ok = false;
                        break;
                    }
                }
            }
            while alloc_ok && c2_blocks.len() < need_c2 {
                match self.blk_mgr.alloc_c2_block() {
                    Ok(b) => c2_blocks.push(b),
                    Err(_) => {
                        if self.blk_mgr.evict_oldest_pin() {
                            continue;
                        }
                        alloc_ok = false;
                        break;
                    }
                }
            }
            while alloc_ok
                && !self.active.is_empty()
                && (self.blk_mgr.free_swa_blocks() < headroom_swa
                    || self.blk_mgr.free_c1_blocks() < headroom_c1
                    || self.blk_mgr.free_c2_blocks() < headroom_c2)
            {
                if !self.blk_mgr.evict_oldest_pin() {
                    alloc_ok = false;
                    break;
                }
            }
            if !alloc_ok {
                self.blk_mgr
                    .free_sequence_blocks(&swa_blocks, &c1_blocks, &c2_blocks);
                self.blk_mgr.prefix_cache_queries = prev_apc_q;
                self.blk_mgr.prefix_cache_hits = prev_apc_h;
                self.free_seq_slots.push_front(seq_slot);
                self.waiting.push_front(item);
                self.admit_blocked_by_kv = true;
                break;
            }

            if item.cache_key().len() >= 256 {
                let h0 = PrefixBlockManager::hash_256(0, &item.cache_key()[..256]);
                self.tick += 1;
                self.known_prefix_hashes.insert(h0, self.tick);
            }

            let kdn_hasher = self.build_kdn_hasher(item.cache_key(), matched_tokens);
            match item {
                WaitingItem::New(req) => {
                    let prompt_len = req.prompt_ids.len();
                    let seed = req.sampling.seed.unwrap_or(0x5eed_cafe_1234_5678);
                    let vision_prefix_counts = if req.vision_embeds.is_some() {
                        let mut pc = Vec::with_capacity(prompt_len + 1);
                        pc.push(0usize);
                        let mut acc = 0usize;
                        for &id in &req.prompt_ids {
                            if id == IMAGE_TOKEN_ID {
                                acc += 1;
                            }
                            pc.push(acc);
                        }
                        pc
                    } else {
                        Vec::new()
                    };
                    self.active.push(ActiveSeq {
                        seq_slot,
                        all_ids: req.prompt_ids,
                        cache_ids: req.cache_ids,
                        vision_embeds: req.vision_embeds,
                        vision_prefix_counts,
                        prompt_len,
                        cached_prompt_tokens: matched_tokens,
                        computed_len: matched_tokens,
                        sealed_chunks: matched_tokens / 256,
                        last_apc_hash: last_hash,
                        kdn_hasher,
                        swa_blocks,
                        c1_blocks,
                        c2_blocks,
                        sampling: req.sampling,
                        rng: Rng64::new(seed),
                        detok: Detok::default(),
                        split: ThinkSplit::new(req.thinking),
                        generated_tokens: 0,
                        reasoning_tokens: 0,
                        emitted_tail: String::new(),
                        draft_tokens: Vec::new(),
                        dp_idx: self.dp_idx,
                        warm_only: req.warm_only,
                        pin_ctx_id: req.pin_ctx_id,
                        pin_ttl_ms: req.pin_ttl_ms,
                        priority: req.priority,
                        task_id: req.task_id,
                        anchor_swa_chunks: req.anchor_swa_chunks,
                        semantic_auto: req.semantic_auto,
                        semantic_vocab: Arc::clone(&self.semantic_vocab),
                        tx: req.tx,
                    });
                }
                WaitingItem::Preempted(mut seq) => {
                    seq.seq_slot = seq_slot;
                    seq.swa_blocks = swa_blocks;
                    seq.c1_blocks = c1_blocks;
                    seq.c2_blocks = c2_blocks;
                    seq.computed_len = matched_tokens;
                    seq.sealed_chunks = matched_tokens / 256;
                    seq.last_apc_hash = last_hash;
                    seq.kdn_hasher = kdn_hasher;
                    seq.draft_tokens.clear();
                    self.active.push(seq);
                }
            }
        }
    }

    /// Guarantee every active sequence has sufficient KV blocks for the upcoming step.
    /// Under KV cache pressure, performs lossless LIFO recompute preemption (moving the newest
    /// sequence to the front of `waiting` with all streaming state preserved). If a SINGLE
    /// sequence alone reaches physical DP KV capacity, clears drafts first and then terminates
    /// cleanly with `finish_reason = "length"` — eliminating any possibility of KV-OOM livelock!
    fn ensure_active_kv_or_preempt(
        &mut self,
        dp_rank: usize,
        max_batched_tokens: usize,
        metrics: &EngineMetrics,
    ) {
        'retry: loop {
            for idx in 0..self.active.len() {
                let (start_pos, target_end) = {
                    let seq = &self.active[idx];
                    let sp = seq.computed_len;
                    let te = if sp + 1 == seq.all_ids.len() && !seq.draft_tokens.is_empty() {
                        sp + 1 + seq.draft_tokens.len()
                    } else {
                        let cap = adaptive_prefill_chunk_cap(max_batched_tokens, sp);
                        seq.all_ids.len().min(sp + cap)
                    };
                    (sp, te)
                };

                let oom = !self.ensure_seq_blocks_for_range(idx, start_pos, target_end);
                if oom {
                    if self.active.len() > 1 {
                        // Priority-aware lossless preemption: evict the lowest-priority active
                        // sequence (tie-breaking LIFO newest so equal-priority matches LIFO!).
                        let victim_idx = (0..self.active.len())
                            .min_by_key(|&i| (self.active[i].priority, usize::MAX - i))
                            .unwrap_or(self.active.len() - 1);
                        let mut victim = self.active.remove(victim_idx);
                        self.blk_mgr.free_sequence_blocks(
                            &victim.swa_blocks,
                            &victim.c1_blocks,
                            &victim.c2_blocks,
                        );
                        self.free_seq_slots.push_back(victim.seq_slot);
                        let v_len = victim.all_ids.len();
                        let v_gen = victim.generated_tokens;
                        let v_prio = victim.priority;
                        victim.swa_blocks.clear();
                        victim.c1_blocks.clear();
                        victim.c2_blocks.clear();
                        victim.draft_tokens.clear();
                        victim.computed_len = 0;
                        victim.sealed_chunks = 0;
                        victim.last_apc_hash = 0;
                        self.waiting.push_front(WaitingItem::Preempted(victim));
                        self.admit_blocked_by_kv = true;
                        metrics.kv_preemptions_total.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(
                            "DP {dp_rank} KV cache pressure (free_swa={}, free_c1={}, free_c2={}): \
                             preempted seq (priority={v_prio}, total_len={v_len}, generated={v_gen}); \
                             remaining active={}, waiting={}",
                            self.blk_mgr.free_swa_blocks(),
                            self.blk_mgr.free_c1_blocks(),
                            self.blk_mgr.free_c2_blocks(),
                            self.active.len(),
                            self.waiting.len()
                        );
                        continue 'retry;
                    } else {
                        // Single sequence alone exhausted physical DP KV capacity:
                        // First drop speculative drafts so q_len=1 can proceed if it fits.
                        if !self.active[0].draft_tokens.is_empty() {
                            self.active[0].draft_tokens.clear();
                            continue 'retry;
                        }
                        let mut seq = self.active.pop().unwrap();
                        tracing::warn!(
                            "DP {dp_rank} single sequence reached physical KV capacity \
                             (total_len={}, generated={}, usable_swa={}, usable_c1={}, usable_c2={}); finishing with finish_reason=length",
                            seq.all_ids.len(),
                            seq.generated_tokens,
                            self.blk_mgr.usable_swa_blocks(),
                            self.blk_mgr.usable_c1_blocks(),
                            self.blk_mgr.usable_c2_blocks(),
                        );
                        finish_seq_with_reason(&mut seq, "length");
                        self.blk_mgr.free_sequence_blocks(
                            &seq.swa_blocks,
                            &seq.c1_blocks,
                            &seq.c2_blocks,
                        );
                        self.free_seq_slots.push_back(seq.seq_slot);
                        self.admit_blocked_by_kv = false;
                        break 'retry;
                    }
                }
            }
            break;
        }
    }

    fn verify_ready_k(&self) -> Option<usize> {
        if self.active.is_empty() {
            return None;
        }
        let mut k_opt: Option<usize> = None;
        for seq in &self.active {
            if seq.computed_len + 1 != seq.all_ids.len() {
                return None;
            }
            if seq.draft_tokens.is_empty() {
                return None;
            }
            let k = seq.draft_tokens.len();
            if let Some(prev) = k_opt {
                if prev != k {
                    return None;
                }
            } else {
                k_opt = Some(k);
            }
        }
        k_opt
    }

    fn build_verify_batch(&mut self, k_ver: usize) -> (StepBatch, SchedBatch) {
        if self.active.is_empty() {
            return (StepBatch::dummy(), SchedBatch::Verify { k_ver, entries: Vec::new() });
        }
        let q_len = 1 + k_ver;
        let b = self.active.len();
        let mut token_ids = Vec::with_capacity(b * q_len);
        let mut positions = Vec::with_capacity(b * q_len);
        let mut lookbacks = Vec::with_capacity(b * q_len);
        let mut seq_slots = Vec::with_capacity(b);
        let mut cu_seqlens_q = Vec::with_capacity(b + 1);
        cu_seqlens_q.push(0);
        let mut seq_lens = Vec::with_capacity(b);
        let mut swa_block_tables = Vec::with_capacity(b);
        let mut c1_block_tables = Vec::with_capacity(b);
        let mut c2_block_tables = Vec::with_capacity(b);
        let mut need_top_lp = 0usize;
        let mut need_full_logits = false;
        let mut entries = Vec::with_capacity(b);

        for idx in 0..b {
            let start_pos = self.active[idx].computed_len;
            let end_pos = start_pos + q_len;
            if !self.ensure_seq_blocks_for_range(idx, start_pos, end_pos) {
                continue;
            }
            let seq = &self.active[idx];
            let anchor = seq.all_ids[start_pos];
            let mut cand = Vec::with_capacity(q_len);
            cand.push(anchor);
            cand.extend_from_slice(&seq.draft_tokens[..k_ver]);

            for j in 0..q_len {
                let pos = start_pos + j;
                token_ids.push(cand[j]);
                positions.push(pos as i32);
                let get_tok = |p: isize| -> i32 {
                    if p < 0 {
                        -1
                    } else if (p as usize) < start_pos {
                        seq.all_ids[p as usize]
                    } else {
                        cand[(p as usize) - start_pos]
                    }
                };
                lookbacks.push([
                    get_tok(pos as isize - 3),
                    get_tok(pos as isize - 2),
                    get_tok(pos as isize - 1),
                ]);
            }
            seq_slots.push(seq.seq_slot);
            cu_seqlens_q.push(token_ids.len() as i32);
            seq_lens.push(end_pos as i32);
            swa_block_tables.push(seq.swa_blocks.clone());
            c1_block_tables.push(seq.c1_blocks.clone());
            c2_block_tables.push(seq.c2_blocks.clone());
            if seq.sampling.top_logprobs > need_top_lp {
                need_top_lp = seq.sampling.top_logprobs;
            }
            if seq.sampling.temperature > 1e-6 {
                need_full_logits = true;
            }
            entries.push((idx, start_pos));
        }

        if entries.is_empty() {
            return (StepBatch::dummy(), SchedBatch::Verify { k_ver, entries });
        }
        let t_tot = token_ids.len();
        let batch = StepBatch {
            token_ids,
            positions,
            lookbacks,
            seq_slots,
            cu_seqlens_q,
            seq_lens,
            swa_block_tables,
            c1_block_tables,
            c2_block_tables,
            logit_token_indices: (0..t_tot).collect(),
            return_top_logprobs: need_top_lp,
            return_full_logits: need_full_logits,
            is_dummy: false,
            vision_row_indices: Vec::new(),
            vision_embeds_bf16: Vec::new(),
        };
        (batch, SchedBatch::Verify { k_ver, entries })
    }

    fn build_step_batch(
        &mut self,
        max_batched_tokens: usize,
    ) -> (StepBatch, Vec<(usize, bool, usize)>) {
        if self.active.is_empty() {
            return (StepBatch::dummy(), Vec::new());
        }
        // Build continuous batch: include ALL decode-ready sequences (1 token each) first,
        // then fill remaining token budget with chunked prefills!
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut lookbacks = Vec::new();
        let mut seq_slots = Vec::new();
        let mut cu_seqlens_q = vec![0i32];
        let mut seq_lens = Vec::new();
        let mut swa_block_tables = Vec::new();
        let mut c1_block_tables = Vec::new();
        let mut c2_block_tables = Vec::new();
        let mut logit_token_indices = Vec::new();
        let mut vision_row_indices = Vec::new();
        let mut vision_embeds_bf16 = Vec::new();
        let mut need_top_lp = 0usize;
        let mut need_full_logits = false;
        // `(active_idx, produces_next_token, new_computed_len)`
        let mut scheduled = Vec::new();

        // Reserve 1 token per decode sequence first so decode latency never stalls behind long prefill!
        let decode_count = self
            .active
            .iter()
            .filter(|s| s.computed_len + 1 >= s.all_ids.len())
            .count();
        let mut prefill_budget = max_batched_tokens.saturating_sub(decode_count);

        // Priority-ordered active scheduling: decode-ready seqs run first, then chunked prefills
        // receive token budget in strict descending OASP `priority` order (no HoL blocking!).
        let mut order: Vec<usize> = (0..self.active.len()).collect();
        order.sort_by_key(|&i| {
            let s = &self.active[i];
            let is_prefill = s.all_ids.len().saturating_sub(s.computed_len) > 1;
            (is_prefill, std::cmp::Reverse(s.priority), i)
        });

        for idx in order {
            let (start, remaining) = {
                let seq = &self.active[idx];
                (seq.computed_len, seq.all_ids.len().saturating_sub(seq.computed_len))
            };
            if remaining == 0 {
                continue;
            }
            let chunk = if remaining == 1 {
                1
            } else {
                let cap = adaptive_prefill_chunk_cap(prefill_budget, start);
                let take = remaining.min(cap);
                if take == 0 {
                    continue;
                }
                prefill_budget -= take;
                take
            };

            let end = start + chunk;
            if !self.ensure_seq_blocks_for_range(idx, start, end) {
                continue;
            }
            let seq = &self.active[idx];

            let batch_tok_base = token_ids.len();
            for pos in start..end {
                token_ids.push(seq.all_ids[pos]);
                positions.push(pos as i32);
                lookbacks.push([
                    if pos >= 3 { seq.all_ids[pos - 3] } else { -1 },
                    if pos >= 2 { seq.all_ids[pos - 2] } else { -1 },
                    if pos >= 1 { seq.all_ids[pos - 1] } else { -1 },
                ]);
            }
            if let Some(ref vis) = seq.vision_embeds {
                let vis_end = end.min(seq.prompt_len);
                if start < vis_end && vis_end < seq.vision_prefix_counts.len() {
                    let v0 = seq.vision_prefix_counts[start];
                    let v1 = seq.vision_prefix_counts[vis_end];
                    if v1 > v0 {
                        let mut v_cur = v0;
                        vision_row_indices.reserve(v1 - v0);
                        vision_embeds_bf16.reserve((v1 - v0) * vis.dim);
                        for pos in start..vis_end {
                            if seq.all_ids[pos] == IMAGE_TOKEN_ID {
                                vision_row_indices.push(batch_tok_base + (pos - start));
                                vision_embeds_bf16.extend_from_slice(vis.row_slice(v_cur));
                                v_cur += 1;
                            }
                        }
                    }
                }
            }
            seq_slots.push(seq.seq_slot);
            cu_seqlens_q.push(token_ids.len() as i32);
            seq_lens.push(end as i32);
            swa_block_tables.push(seq.swa_blocks.clone());
            c1_block_tables.push(seq.c1_blocks.clone());
            c2_block_tables.push(seq.c2_blocks.clone());

            let produces_token = end == seq.all_ids.len() && !seq.warm_only;
            if produces_token {
                logit_token_indices.push(token_ids.len() - 1);
                if seq.sampling.top_logprobs > need_top_lp {
                    need_top_lp = seq.sampling.top_logprobs;
                }
                if seq.sampling.temperature > 1e-6 {
                    need_full_logits = true;
                }
            }
            scheduled.push((idx, produces_token, end));
        }

        if scheduled.is_empty() {
            return (StepBatch::dummy(), Vec::new());
        }
        if logit_token_indices.is_empty() {
            // Pure chunked-prefill step: compute dummy logit for last token to keep LM head non-empty
            logit_token_indices.push(token_ids.len() - 1);
        }

        let batch = StepBatch {
            token_ids,
            positions,
            lookbacks,
            seq_slots,
            cu_seqlens_q,
            seq_lens,
            swa_block_tables,
            c1_block_tables,
            c2_block_tables,
            logit_token_indices,
            return_top_logprobs: need_top_lp,
            return_full_logits: need_full_logits,
            is_dummy: false,
            vision_row_indices,
            vision_embeds_bf16,
        };
        (batch, scheduled)
    }
}

/// Asynchronous continuous-batching Scheduler driving `DeepSeekV41Engine` on a dedicated engine thread.
pub struct ContinuousScheduler {
    pub metrics: Arc<EngineMetrics>,
    pub tokens: Arc<Tokens>,
    pub dp_size: usize,
    inbox: Arc<(Mutex<(Vec<InboxItem>, bool)>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ContinuousScheduler {
    pub fn start(
        engine: Arc<DeepSeekV41Engine>,
        tokens: Arc<Tokens>,
        model_name: String,
        max_seqs_per_dp: usize,
        max_batched_tokens_per_dp: usize,
        max_spec_k: usize,
    ) -> Self {
        let dp_size = engine.mode.dp_size();
        let metrics = Arc::new(EngineMetrics::default());
        let inbox = Arc::new((Mutex::new((Vec::<InboxItem>::new(), false)), Condvar::new()));

        let m_c = Arc::clone(&metrics);
        let t_c = Arc::clone(&tokens);
        let in_c = Arc::clone(&inbox);
        let eng_c = Arc::clone(&engine);

        let handle = std::thread::Builder::new()
            .name("dsv41-scheduler".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                scheduler_loop(
                    eng_c,
                    t_c,
                    model_name,
                    m_c,
                    in_c,
                    max_seqs_per_dp,
                    max_batched_tokens_per_dp,
                    max_spec_k,
                );
            })
            .expect("spawn scheduler thread");

        Self {
            metrics,
            tokens,
            dp_size,
            inbox,
            thread: Some(handle),
        }
    }

    pub fn submit(&self, req: GenerateRequest) {
        if req.warm_only {
            self.metrics
                .oasp_warm_requests_total
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut g = self.inbox.0.lock().unwrap();
        g.0.push(InboxItem::Generate(req));
        self.inbox.1.notify_one();
    }

    pub async fn pin_ctx(
        &self,
        ctx_id: String,
        prompt_ids: Vec<i32>,
        preferred_dp: Option<usize>,
        ttl_ms: u64,
    ) -> PinResult {
        self.metrics
            .oasp_pin_requests_total
            .fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::PinCtx {
                ctx_id,
                prompt_ids,
                preferred_dp,
                ttl_ms,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or(PinResult {
            ok: false,
            dp_idx: 0,
            pinned_tokens: 0,
            pinned_swa_blocks: 0,
        })
    }

    pub async fn unpin_ctx(&self, ctx_id: String) -> bool {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::UnpinCtx {
                ctx_id,
                reply: Some(tx),
            }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or(false)
    }

    pub async fn kv_stats(&self) -> Vec<DpKvStats> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::KvStats { reply: tx }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or_default()
    }

    /// Encode one or more preprocessed images serially on Node 0 Device 0 (zero interference with LLM steps).
    pub async fn encode_vision(
        &self,
        preps: Vec<PreprocessedImage>,
    ) -> Result<Vec<Arc<CachedImage>>, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::EncodeVision {
                preps,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await
            .unwrap_or_else(|_| Err("vision scheduler channel closed".into()))
    }

    /// Snapshot live resident canonical `LMKDN` chunk IDs across all DP replicas.
    pub async fn kdn_directory(
        &self,
        node_id: String,
        model_id: String,
        profile_id: String,
    ) -> KvDirectorySnapshot {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::KdnDirectory {
                node_id: node_id.clone(),
                model_id,
                profile_id,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or_else(|_| KvDirectorySnapshot {
            node_id,
            replica_id: "dp-all".to_string(),
            epoch: 0,
            generated_unix_ms: now_unix_ms(),
            entries: Vec::new(),
        })
    }

    /// Export resident paged KV blocks from Ascend HBM -> `LMKDN001` frames (and optionally push
    /// via `lmkdn::TcpKvTransport` to `target_tcp_addr`).
    pub async fn kdn_export(&self, req: KdnExportRequest) -> Result<KdnExportResponse, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::KdnExport {
                req,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await
            .unwrap_or_else(|_| Err("kdn export scheduler channel closed".into()))
    }

    /// Import incoming `LMKDN001` frames (inline base64 or pulled from `source_tcp_addr`) ->
    /// hydrate physical Ascend HBM blocks across all TP ranks of the selected DP replica.
    pub async fn kdn_import(&self, req: KdnImportRequest) -> Result<KdnImportResponse, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::KdnImport {
                req,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await
            .unwrap_or_else(|_| Err("kdn import scheduler channel closed".into()))
    }

    /// Lightweight read-only probe of deepest resumable HBM APC hit `(best_dp, matched_tokens)`.
    pub async fn probe_hbm_prefix(
        &self,
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
    ) -> (usize, usize) {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::ProbeHbmPrefix {
                prompt_tokens,
                preferred_dp,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or((preferred_dp.unwrap_or(0), 0))
    }

    /// Gather missing resident HBM KV chunks as host BF16 [`Dsv41HostChunk`]s (zero base64/FP4
    /// overhead on scheduler thread) for asynchronous lossless L2 RAM / L3 NVMe SSD spillover.
    #[allow(clippy::too_many_arguments)]
    pub async fn tiered_spill_gather(
        &self,
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
        skip_chunk_ids: HashSet<ChunkId>,
        include_swa_on_last: bool,
        swa_chunk_indices: HashSet<usize>,
        model_id: String,
        profile_id: String,
    ) -> Result<TieredSpillGathered, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::TieredSpillGather {
                prompt_tokens,
                preferred_dp,
                skip_chunk_ids,
                include_swa_on_last,
                swa_chunk_indices,
                model_id,
                profile_id,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await
            .unwrap_or_else(|_| Err("tiered spill gather channel closed".into()))
    }

    /// Hydrate decoded binary `LMKDN001` frames directly from L2 RAM / L3 NVMe SSD into HBM
    /// without base64 roundtrip overhead.
    #[allow(clippy::too_many_arguments)]
    pub async fn tiered_restore_frames(
        &self,
        ctx_id: String,
        prompt_tokens: Vec<i32>,
        frames: Vec<KdnChunkFrame>,
        preferred_dp: Option<usize>,
        pin_ttl_ms: Option<u64>,
        model_id: String,
        profile_id: String,
        node_id: String,
    ) -> Result<KdnImportResponse, String> {
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::TieredRestoreFrames {
                ctx_id,
                prompt_tokens,
                frames,
                preferred_dp,
                pin_ttl_ms,
                model_id,
                profile_id,
                node_id,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await
            .unwrap_or_else(|_| Err("tiered restore channel closed".into()))
    }

    /// Live OASP `task.reprioritize` update forwarded from `POST /v1/oasp/reprioritize`.
    pub async fn reprioritize(&self, task_id: String, priority: u8) -> bool {
        self.metrics
            .oasp_reprioritize_total
            .fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.0.push(InboxItem::Control(SchedulerControl::Reprioritize {
                task_id,
                priority,
                reply: tx,
            }));
            self.inbox.1.notify_one();
        }
        rx.await.unwrap_or(false)
    }
}

impl Drop for ContinuousScheduler {
    fn drop(&mut self) {
        {
            let mut g = self.inbox.0.lock().unwrap();
            g.1 = true;
            self.inbox.1.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn handle_kdn_export(
    engine: &Arc<DeepSeekV41Engine>,
    replicas: &[DpReplicaState],
    req: KdnExportRequest,
) -> Result<KdnExportResponse, String> {
    let t0 = Instant::now();
    let dp_size = replicas.len();

    // 1) Resolve target DP replica & ordered list of `(chunk_id, token_start, token_count, blocks)`
    let (target_dp, plan_items): (usize, Vec<(ChunkId, usize, usize, AscendChunkBlocks)>) =
        if let Some(ref prompt_tokens) = req.prompt_tokens {
            let dp = if let Some(p) = req.preferred_dp.filter(|&d| d < dp_size) {
                p
            } else {
                (0..dp_size)
                    .max_by_key(|&d| replicas[d].blk_mgr.resolve_prefix_blocks(prompt_tokens).len())
                    .unwrap_or(0)
            };
            let resolved = replicas[dp].blk_mgr.resolve_prefix_blocks(prompt_tokens);
            let hasher = PrefixChainHasher::new(
                &req.model_id,
                &req.profile_id,
                DSV41_DEFAULT_BLOCK_TOKENS,
            )
            .map_err(|e| format!("{e}"))?;
            let cids = hasher.hash_all_full_blocks(prompt_tokens);
            let mut items = Vec::with_capacity(resolved.len());
            for (c_idx, _h, blocks) in resolved {
                if let Some(&cid) = cids.get(c_idx) {
                    items.push((
                        cid,
                        c_idx * DSV41_DEFAULT_BLOCK_TOKENS,
                        DSV41_DEFAULT_BLOCK_TOKENS,
                        blocks,
                    ));
                }
            }
            (dp, items)
        } else if let Some(ref cids) = req.chunk_ids {
            let dp = if let Some(p) = req.preferred_dp.filter(|&d| d < dp_size) {
                p
            } else {
                (0..dp_size)
                    .max_by_key(|&d| {
                        cids.iter()
                            .filter(|cid| replicas[d].blk_mgr.lookup_kdn_chunk(cid).is_some())
                            .count()
                    })
                    .unwrap_or(0)
            };
            let mut items = Vec::with_capacity(cids.len());
            for (idx, &cid) in cids.iter().enumerate() {
                if let Some((blocks, prefix_tokens)) = replicas[dp].blk_mgr.lookup_kdn_chunk(&cid) {
                    let token_start = prefix_tokens.saturating_sub(DSV41_DEFAULT_BLOCK_TOKENS);
                    items.push((
                        cid,
                        if prefix_tokens >= DSV41_DEFAULT_BLOCK_TOKENS {
                            token_start
                        } else {
                            idx * DSV41_DEFAULT_BLOCK_TOKENS
                        },
                        DSV41_DEFAULT_BLOCK_TOKENS,
                        blocks,
                    ));
                }
            }
            (dp, items)
        } else {
            return Err("Missing 'ctx_id', 'prompt_tokens', or 'chunk_ids'".to_string());
        };

    if plan_items.is_empty() {
        return Err(format!(
            "No resident 256-token KV chunks found on dp_idx={target_dp} for export"
        ));
    }

    let opts = codec_options_for(req.policy, req.bitplane);
    let include_swa = req.policy == TransferPolicy::FullLossless;
    let swa_elided = !include_swa;

    // 2) Gather from Ascend HBM via `AscendHbmPagedBackend` + `PagedPinnedBridge` and pack `LMKDN001`
    let backend = Arc::new(AscendHbmPagedBackend::new(
        &req.model_id,
        target_dp,
        Arc::clone(engine),
    ));
    backend.set_include_swa(include_swa);
    let bridge = PagedPinnedBridge::new(
        &req.node_id,
        plan_items.len().max(4),
        Arc::clone(&backend),
    )
    .map_err(|e| format!("init PagedPinnedBridge: {e}"))?;
    bridge.set_codec_override(Some(opts));

    let mut frames: Vec<KdnChunkFrame> = Vec::with_capacity(plan_items.len());
    let mut chunks_out: Vec<KdnExportChunkOut> = Vec::with_capacity(plan_items.len());
    let mut total_raw_bf16 = 0usize;
    let mut total_wire_frame = 0usize;
    let mut total_bitplane_saved = 0usize;

    let mut slab = lmkdn::adapters::PinnedStagingSlab::default();
    for (idx, &(cid, token_start, token_count, blocks)) in plan_items.iter().enumerate() {
        let is_last = idx + 1 == plan_items.len();
        backend.set_include_swa(include_swa && is_last);
        let slot = bridge
            .register_prefilled_chunk(cid, token_start, token_count)
            .map_err(|e| format!("register export slot: {e}"))?;
        backend.bind_slot(slot, blocks);
        // Gather through `PagedDeviceBackend` so real Ascend HBM `aclrtMemcpy` path runs uniformly
        slab.clear();
        lmkdn::adapters::PagedDeviceBackend::d2h_gather_slot(
            backend.as_ref(),
            slot,
            token_start,
            token_count,
            &mut slab,
        )
        .map_err(|e| format!("d2h_gather_slot chunk {}: {e}", cid.short_hex()))?;
        let host = slab.into_host_chunk(cid, &req.model_id, token_start, token_count);
        let (frame, rep) = encode_dsv41_chunk_with_report(&host, opts)
            .map_err(|e| format!("encode_dsv41_chunk {}: {e}", cid.short_hex()))?;
        total_raw_bf16 += rep.raw_bf16_bytes;
        total_wire_frame += rep.wire_frame_bytes;
        total_bitplane_saved += rep.bitplane_saved_bytes;
        let frame_base64 = if req.return_base64 {
            let bytes = frame
                .to_bytes()
                .map_err(|e| format!("serialize frame {}: {e}", cid.short_hex()))?;
            Some(base64_encode(&bytes))
        } else {
            None
        };
        chunks_out.push(KdnExportChunkOut {
            chunk_id: cid.to_hex(),
            token_start,
            token_count,
            raw_bf16_bytes: rep.raw_bf16_bytes,
            stage1_wire_bytes: rep.stage1_wire_bytes,
            wire_frame_bytes: rep.wire_frame_bytes,
            bitplane_saved_bytes: rep.bitplane_saved_bytes,
            swa_elided: rep.swa_elided,
            frame_base64,
        });
        frames.push(frame);
    }

    let exported_tokens = plan_items.len() * DSV41_DEFAULT_BLOCK_TOKENS;
    let swa_recompute_hint = if swa_elided {
        Some(SwaRecomputeHint::for_prefix(
            exported_tokens,
            DSV41_SWA_WINDOW_TOKENS,
        ))
    } else {
        None
    };

    // 3) Optionally stream chunks over `lmkdn::TcpKvTransport` to `target_tcp_addr`
    let tcp_push = if let Some(ref target_addr_str) = req.target_tcp_addr {
        let addr: std::net::SocketAddr = target_addr_str
            .parse()
            .map_err(|e| format!("invalid target_tcp_addr '{target_addr_str}': {e}"))?;
        let peer_id = req
            .target_node_id
            .clone()
            .unwrap_or_else(|| target_addr_str.clone());
        let xport = TcpKvTransport::with_defaults();
        xport.register_peer(&peer_id, addr);
        let cids: Vec<ChunkId> = frames.iter().map(|f| f.chunk_id).collect();
        let report = xport
            .push_chunked_prefill(&peer_id, &cids, true, swa_recompute_hint.clone(), |idx, _| {
                Ok(frames[idx].clone())
            })
            .map_err(|e| format!("TcpKvTransport push to {target_addr_str} failed: {e}"))?;
        Some(report)
    } else {
        None
    };

    let compression_ratio = if total_wire_frame > 0 {
        total_raw_bf16 as f64 / total_wire_frame as f64
    } else {
        1.0
    };

    Ok(KdnExportResponse {
        ok: true,
        node_id: req.node_id,
        model_id: req.model_id,
        kdn_profile_id: req.profile_id,
        dp_idx: target_dp,
        policy: req.policy,
        exported_chunks: chunks_out.len(),
        exported_tokens,
        raw_bf16_bytes: total_raw_bf16,
        wire_frame_bytes: total_wire_frame,
        compression_ratio,
        bitplane_saved_bytes: total_bitplane_saved,
        swa_elided,
        swa_recompute_hint,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        tcp_push,
        prompt_tokens: req.prompt_tokens.map(|t| t[..t.len().min(exported_tokens)].to_vec()),
        chunks: chunks_out,
    })
}

fn handle_kdn_import(
    engine: &Arc<DeepSeekV41Engine>,
    replicas: &mut [DpReplicaState],
    req: KdnImportRequest,
) -> Result<KdnImportResponse, String> {
    let t0 = Instant::now();
    let dp_size = replicas.len();

    // 1) Gather incoming `KdnChunkFrame`s either from inline base64 or pulled from `source_tcp_addr`
    let mut frames: Vec<(KdnChunkFrame, usize)> = Vec::new();
    for (idx, b64) in req.chunks_base64.iter().enumerate() {
        let raw = base64_decode(b64)
            .map_err(|e| format!("decode base64 chunk[{idx}]: {e}"))?;
        let len = raw.len();
        let frame = KdnChunkFrame::from_bytes(&raw)
            .map_err(|e| format!("parse LMKDN001 chunk[{idx}]: {e}"))?;
        frames.push((frame, len));
    }
    if let Some(ref src_addr_str) = req.source_tcp_addr {
        let addr: std::net::SocketAddr = src_addr_str
            .parse()
            .map_err(|e| format!("invalid source_tcp_addr '{src_addr_str}': {e}"))?;
        let xport = TcpKvTransport::with_defaults();
        xport.register_peer(src_addr_str, addr);
        for &cid in &req.chunk_ids {
            let Some(frame) = xport
                .pull_chunk(src_addr_str, &cid)
                .map_err(|e| format!("pull chunk {} from {src_addr_str}: {e}", cid.short_hex()))?
            else {
                return Err(format!(
                    "source_tcp_addr {src_addr_str} does not have chunk {}",
                    cid.to_hex()
                ));
            };
            let len = frame
                .to_bytes()
                .map_err(|e| format!("frame size {}: {e}", cid.short_hex()))?
                .len();
            frames.push((frame, len));
        }
    }
    if frames.is_empty() {
        return Err(
            "No LMKDN001 chunks provided (pass 'chunks_base64' or 'source_tcp_addr' + 'chunk_ids')"
                .to_string(),
        );
    }

    // 2) Pick target DP replica (explicit dp_idx, or DP with most free C1 Long-KV blocks)
    let target_dp = if let Some(p) = req.preferred_dp.filter(|&d| d < dp_size) {
        p
    } else {
        (0..dp_size)
            .max_by_key(|&d| replicas[d].blk_mgr.free_c1_blocks())
            .unwrap_or(0)
    };

    // Compute optional matching FNV-1a APC hashes keyed by each frame's `token_start / 256`
    // so both full-prefix imports AND partial suffix restorations bind to the exact APC chain!
    let mut apc_hashes_by_idx: Vec<u64> = Vec::new();
    if let Some(ref toks) = req.prompt_tokens {
        let mut parent = 0u64;
        let max_chunks = toks.len() / DSV41_DEFAULT_BLOCK_TOKENS;
        apc_hashes_by_idx.reserve(max_chunks);
        for c in 0..max_chunks {
            let start = c * DSV41_DEFAULT_BLOCK_TOKENS;
            let end = start + DSV41_DEFAULT_BLOCK_TOKENS;
            let h = PrefixBlockManager::hash_256(parent, &toks[start..end]);
            apc_hashes_by_idx.push(h);
            parent = h;
        }
    }
    let apc_hashes: Vec<Option<u64>> = frames
        .iter()
        .enumerate()
        .map(|(i, (f, _))| {
            let chunk_idx = if f.token_start % DSV41_DEFAULT_BLOCK_TOKENS == 0 {
                f.token_start / DSV41_DEFAULT_BLOCK_TOKENS
            } else {
                i
            };
            apc_hashes_by_idx.get(chunk_idx).copied()
        })
        .collect();

    let backend = Arc::new(AscendHbmPagedBackend::new(
        &req.model_id,
        target_dp,
        Arc::clone(engine),
    ));
    let bridge = PagedPinnedBridge::new(&req.node_id, frames.len().max(4), Arc::clone(&backend))
        .map_err(|e| format!("init import PagedPinnedBridge: {e}"))?;

    let now_ms = now_unix_ms();
    let mut hydrated_chunks = 0usize;
    let mut deduplicated_chunks = 0usize;
    let mut wire_bytes_imported = 0usize;
    let mut any_swa_elided = false;
    let mut all_blocks: Vec<AscendChunkBlocks> = Vec::with_capacity(frames.len());
    let mut chunk_ids_out: Vec<String> = Vec::with_capacity(frames.len());

    let total_prefix_tokens = frames
        .iter()
        .map(|(f, _)| f.token_start + f.token_count)
        .max()
        .unwrap_or(frames.len() * DSV41_DEFAULT_BLOCK_TOKENS);
    let swa_hint_global = SwaRecomputeHint::for_prefix(total_prefix_tokens, DSV41_SWA_WINDOW_TOKENS);

    for (idx, (frame, wire_len)) in frames.iter().enumerate() {
        let decoded = decode_dsv41_chunk(frame)
            .map_err(|e| format!("decode_dsv41_chunk {}: {e}", frame.chunk_id.short_hex()))?;
        if decoded.swa_elided {
            any_swa_elided = true;
        }
        let prefix_tokens = frame.token_start + frame.token_count;
        let need_swa_b1 = !decoded.host.swa_window.is_empty();
        let (blocks, fresh) = replicas[target_dp]
            .blk_mgr
            .allocate_and_seal_kdn_chunk(
                frame.chunk_id,
                apc_hashes[idx],
                prefix_tokens,
                *wire_len as u64,
                need_swa_b1,
                now_ms,
            )
            .map_err(|e| format!("allocate Ascend KV blocks for {}: {e:#}", frame.chunk_id.short_hex()))?;

        if fresh {
            let slot = bridge
                .register_prefilled_chunk(frame.chunk_id, frame.token_start, frame.token_count)
                .map_err(|e| format!("register import slot: {e}"))?;
            backend.bind_slot(slot, blocks);
            let hint_opt = decoded.swa_elided.then_some(&swa_hint_global);
            bridge
                .import_chunk(frame, hint_opt)
                .map_err(|e| format!("H2D import {}: {e}", frame.chunk_id.short_hex()))?;
            hydrated_chunks += 1;
            wire_bytes_imported += *wire_len;
        } else {
            deduplicated_chunks += 1;
        }
        all_blocks.push(blocks);
        chunk_ids_out.push(frame.chunk_id.to_hex());
    }

    let pinned_swa_blocks = if let Some(ttl_ms) = req.pin_ttl_ms {
        replicas[target_dp].blk_mgr.pin_kdn_blocks(
            req.ctx_id.clone(),
            &all_blocks,
            Duration::from_millis(ttl_ms.clamp(1_000, 600_000)),
            Instant::now(),
        )
    } else {
        0
    };

    let hydrated_tokens = frames.len() * DSV41_DEFAULT_BLOCK_TOKENS;
    let swa_recompute_hint = if any_swa_elided {
        Some(SwaRecomputeHint::for_prefix(
            hydrated_tokens,
            DSV41_SWA_WINDOW_TOKENS,
        ))
    } else {
        None
    };
    let swa_recompute_tokens = swa_recompute_hint
        .as_ref()
        .map(|h| h.swa_tail_tokens)
        .unwrap_or(0);
    let swa_recompute_token_ids = match (&req.prompt_tokens, &swa_recompute_hint) {
        (Some(toks), Some(hint)) => extract_swa_recompute_tokens(toks, hint).ok().map(|s| s.to_vec()),
        _ => None,
    };

    Ok(KdnImportResponse {
        ok: true,
        ctx_id: req.ctx_id,
        node_id: req.node_id,
        kdn_profile_id: req.profile_id,
        dp_idx: target_dp,
        hydrated_blocks: hydrated_chunks * 2,
        hydrated_chunks,
        deduplicated_chunks,
        hydrated_tokens,
        pinned_swa_blocks,
        swa_elided: any_swa_elided,
        swa_recompute_tokens,
        swa_recompute_hint,
        swa_recompute_token_ids,
        wire_bytes_imported,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        chunk_ids: chunk_ids_out,
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_tiered_spill_gather(
    engine: &Arc<DeepSeekV41Engine>,
    replicas: &[DpReplicaState],
    prompt_tokens: &[i32],
    preferred_dp: Option<usize>,
    skip_chunk_ids: &HashSet<ChunkId>,
    include_swa_on_last: bool,
    swa_chunk_indices: &HashSet<usize>,
    model_id: &str,
    profile_id: &str,
) -> Result<TieredSpillGathered, String> {
    let dp_size = replicas.len();
    let target_dp = if let Some(p) = preferred_dp.filter(|&d| d < dp_size) {
        if !replicas[p].blk_mgr.resolve_prefix_blocks(prompt_tokens).is_empty() {
            p
        } else {
            (0..dp_size)
                .max_by_key(|&d| replicas[d].blk_mgr.resolve_prefix_blocks(prompt_tokens).len())
                .unwrap_or(0)
        }
    } else {
        (0..dp_size)
            .max_by_key(|&d| replicas[d].blk_mgr.resolve_prefix_blocks(prompt_tokens).len())
            .unwrap_or(0)
    };
    let resolved = replicas[target_dp].blk_mgr.resolve_prefix_blocks(prompt_tokens);
    let total_resident_chunks = resolved.len();
    if total_resident_chunks == 0 {
        return Ok(TieredSpillGathered {
            dp_idx: target_dp,
            total_resident_chunks: 0,
            gathered: Vec::new(),
        });
    }
    let hasher = PrefixChainHasher::new(model_id, profile_id, DSV41_DEFAULT_BLOCK_TOKENS)
        .map_err(|e| format!("{e}"))?;
    let cids = hasher.hash_all_full_blocks(prompt_tokens);
    let last_swa_idx = resolved.iter().rposition(|(_, _, b)| b.swa_b1 > 0);
    let mut plan: Vec<(usize, ChunkId, AscendChunkBlocks, bool)> = Vec::new();
    for (idx, (c_idx, _h, blocks)) in resolved.into_iter().enumerate() {
        let Some(&cid) = cids.get(c_idx) else {
            continue;
        };
        if skip_chunk_ids.contains(&cid) {
            continue;
        }
        let want_swa = blocks.swa_b1 > 0
            && (swa_chunk_indices.contains(&c_idx)
                || (include_swa_on_last && last_swa_idx == Some(idx)));
        plan.push((c_idx, cid, blocks, want_swa));
    }
    let batch_reqs: Vec<(AscendChunkBlocks, bool)> =
        plan.iter().map(|&(_, _, b, ws)| (b, ws)).collect();
    let slabs = engine
        .kdn_gather_chunks_batch(target_dp, &batch_reqs)
        .map_err(|e| format!("kdn_gather_chunks_batch dp={target_dp}: {e:#}"))?;
    let mut gathered = Vec::with_capacity(slabs.len());
    for ((c_idx, cid, _, _), slab) in plan.into_iter().zip(slabs.into_iter()) {
        let token_start = c_idx * DSV41_DEFAULT_BLOCK_TOKENS;
        gathered.push(slab.into_host_chunk(
            cid,
            model_id,
            token_start,
            DSV41_DEFAULT_BLOCK_TOKENS,
        ));
    }
    Ok(TieredSpillGathered {
        dp_idx: target_dp,
        total_resident_chunks,
        gathered,
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_tiered_restore_frames(
    engine: &Arc<DeepSeekV41Engine>,
    replicas: &mut [DpReplicaState],
    ctx_id: String,
    prompt_tokens: Vec<i32>,
    frames: Vec<KdnChunkFrame>,
    preferred_dp: Option<usize>,
    pin_ttl_ms: Option<u64>,
    _model_id: String,
    profile_id: String,
    node_id: String,
) -> Result<KdnImportResponse, String> {
    let t0 = Instant::now();
    if frames.is_empty() {
        return Err("No tiered KV frames to restore".to_string());
    }
    let dp_size = replicas.len();
    let target_dp = if let Some(p) = preferred_dp.filter(|&d| d < dp_size) {
        p
    } else {
        (0..dp_size)
            .max_by_key(|&d| {
                (
                    replicas[d].blk_mgr.probe_prefix_hit_tokens(&prompt_tokens),
                    replicas[d].blk_mgr.free_c1_blocks(),
                )
            })
            .unwrap_or(0)
    };

    let mut apc_hashes_by_idx: Vec<u64> = Vec::new();
    {
        let mut parent = 0u64;
        let max_chunks = prompt_tokens.len() / DSV41_DEFAULT_BLOCK_TOKENS;
        apc_hashes_by_idx.reserve(max_chunks);
        for c in 0..max_chunks {
            let start = c * DSV41_DEFAULT_BLOCK_TOKENS;
            let end = start + DSV41_DEFAULT_BLOCK_TOKENS;
            let h = PrefixBlockManager::hash_256(parent, &prompt_tokens[start..end]);
            apc_hashes_by_idx.push(h);
            parent = h;
        }
    }

    // Parallel decode of all binary LMKDN001 frames across CPU cores before H2D scatter!
    let decoded_all: Vec<_> = frames
        .par_iter()
        .map(|frame| {
            decode_dsv41_chunk(frame)
                .map_err(|e| format!("decode_dsv41_chunk {}: {e}", frame.chunk_id.short_hex()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let now_ms = now_unix_ms();
    let mut hydrated_chunks = 0usize;
    let mut deduplicated_chunks = 0usize;
    let mut wire_bytes_imported = 0usize;
    let mut any_swa_elided = false;
    let mut all_blocks: Vec<AscendChunkBlocks> = Vec::with_capacity(frames.len());
    let mut chunk_ids_out: Vec<String> = Vec::with_capacity(frames.len());
    let mut scatter_batch: Vec<(AscendChunkBlocks, lmkdn::adapters::PinnedStagingSlab)> =
        Vec::with_capacity(frames.len());
    let last_idx = frames.len().saturating_sub(1);

    for (idx, (frame, decoded)) in frames.iter().zip(decoded_all.into_iter()).enumerate() {
        let is_last = idx == last_idx;
        // Preserve SwaWindow not only on the trailing chunk, but also on any mid-prefix semantic
        // anchor chunk that carries a live `swa_window` (while respecting free SWA headroom).
        let has_swa = !decoded.host.swa_window.is_empty();
        let need_swa_b1 = has_swa && (is_last || replicas[target_dp].blk_mgr.free_swa_blocks() >= 32);
        if is_last && !need_swa_b1 {
            any_swa_elided = true;
        }
        let chunk_idx = frame.token_start / DSV41_DEFAULT_BLOCK_TOKENS;
        let apc_hash = apc_hashes_by_idx.get(chunk_idx).copied();
        let prefix_tokens = frame.token_start + frame.token_count;
        let approx_wire = frame.payload.len() + 256;

        let (blocks, fresh) = replicas[target_dp]
            .blk_mgr
            .allocate_and_seal_kdn_chunk(
                frame.chunk_id,
                apc_hash,
                prefix_tokens,
                approx_wire as u64,
                need_swa_b1,
                now_ms,
            )
            .map_err(|e| {
                format!(
                    "allocate Ascend KV blocks for tiered restore {}: {e:#}",
                    frame.chunk_id.short_hex()
                )
            })?;

        if fresh {
            let mut slab = lmkdn::adapters::PinnedStagingSlab::default();
            slab.load_from_host_chunk(&decoded.host);
            if !need_swa_b1 {
                slab.swa_window.clear();
            }
            scatter_batch.push((blocks, slab));
            hydrated_chunks += 1;
            wire_bytes_imported += approx_wire;
        } else {
            deduplicated_chunks += 1;
        }
        all_blocks.push(blocks);
        chunk_ids_out.push(frame.chunk_id.to_hex());
    }

    if !scatter_batch.is_empty() {
        engine
            .kdn_scatter_chunks_batch(target_dp, &scatter_batch)
            .map_err(|e| format!("H2D batched scatter tiered chunks dp={target_dp}: {e:#}"))?;
    }

    let pinned_swa_blocks = if let Some(ttl_ms) = pin_ttl_ms {
        replicas[target_dp].blk_mgr.pin_kdn_blocks(
            ctx_id.clone(),
            &all_blocks,
            Duration::from_millis(ttl_ms.clamp(1_000, 600_000)),
            Instant::now(),
        )
    } else {
        0
    };

    let hydrated_tokens = frames
        .iter()
        .map(|f| f.token_start + f.token_count)
        .max()
        .unwrap_or(frames.len() * DSV41_DEFAULT_BLOCK_TOKENS);
    let swa_recompute_hint = if any_swa_elided {
        Some(SwaRecomputeHint::for_prefix(
            hydrated_tokens,
            DSV41_SWA_WINDOW_TOKENS,
        ))
    } else {
        None
    };
    let swa_recompute_tokens = swa_recompute_hint
        .as_ref()
        .map(|h| h.swa_tail_tokens)
        .unwrap_or(0);

    Ok(KdnImportResponse {
        ok: true,
        ctx_id,
        node_id,
        kdn_profile_id: profile_id,
        dp_idx: target_dp,
        hydrated_blocks: hydrated_chunks * 2,
        hydrated_chunks,
        deduplicated_chunks,
        hydrated_tokens,
        pinned_swa_blocks,
        swa_elided: any_swa_elided,
        swa_recompute_tokens,
        swa_recompute_hint,
        swa_recompute_token_ids: None,
        wire_bytes_imported,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        chunk_ids: chunk_ids_out,
    })
}

fn scheduler_loop(
    engine: Arc<DeepSeekV41Engine>,
    tokens: Arc<Tokens>,
    model_name: String,
    metrics: Arc<EngineMetrics>,
    inbox: Arc<(Mutex<(Vec<InboxItem>, bool)>, Condvar)>,
    max_seqs_per_dp: usize,
    max_batched_tokens_per_dp: usize,
    max_spec_k: usize,
) {
    let dp_size = engine.mode.dp_size();
    let kdn_profile_id = engine.cfg.kdn_profile_id();
    let use_dspark = engine.load_mtp && max_spec_k > 0;
    let enable_verify_coalesce = std::env::var_os("DSV41_DISABLE_VERIFY_COALESCE").is_none();
    let roce_heartbeat_secs: u64 = std::env::var("DSV41_ROCE_HEARTBEAT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let mut kdn_dir_epoch: u64 = 0;
    let force_ram_long_kv = force_ram_long_kv_from_env();
    let semantic_vocab = Arc::new(SemanticTokenVocab::from_lookup(|s| {
        tokens.tok.token_to_id(s).map(|id| id as i32)
    }));
    let mut replicas: Vec<DpReplicaState> = (0..dp_size)
        .map(|dp| {
            let mut rep = DpReplicaState::new_with_dp(
                dp,
                engine.num_swa_blocks,
                engine.num_c1_blocks,
                engine.num_ram_c1_blocks,
                engine.num_c2_blocks,
                engine.num_ram_c2_blocks,
                force_ram_long_kv,
                engine.max_seqs,
                model_name.clone(),
                kdn_profile_id.clone(),
            );
            rep.semantic_vocab = Arc::clone(&semantic_vocab);
            rep
        })
        .collect();

    loop {
        // 1. Drain incoming requests & OASP control commands (block only when ALL replicas idle)
        let any_busy = replicas
            .iter()
            .any(|r| !r.active.is_empty() || !r.waiting.is_empty());
        let incoming = {
            let mut g = inbox.0.lock().unwrap();
            if !any_busy {
                metrics.requests_running.store(0, Ordering::Relaxed);
                metrics.requests_waiting.store(0, Ordering::Relaxed);
                while g.0.is_empty() && !g.1 {
                    if engine.is_cluster_master() && roce_heartbeat_secs > 0 {
                        let (ng, wait_res) = inbox
                            .1
                            .wait_timeout(g, std::time::Duration::from_secs(roce_heartbeat_secs))
                            .unwrap();
                        g = ng;
                        if wait_res.timed_out() && g.0.is_empty() && !g.1 {
                            drop(g);
                            if let Err(e) = engine.cluster_heartbeat() {
                                tracing::error!("Cluster RoCE idle heartbeat failed: {e:#}");
                            }
                            g = inbox.0.lock().unwrap();
                        }
                    } else {
                        g = inbox.1.wait(g).unwrap();
                    }
                }
            }
            if g.1 && g.0.is_empty() && !any_busy {
                break;
            }
            std::mem::take(&mut g.0)
        };

        // Prune disconnected clients & expire stale KV pins BEFORE DP load-balancing!
        let now = Instant::now();
        for rep in &mut replicas {
            rep.prune_disconnected();
            if rep.blk_mgr.expire_pins(now) > 0 {
                rep.admit_blocked_by_kv = false;
            }
        }

        let mut new_reqs = Vec::new();
        for item in incoming {
            match item {
                InboxItem::Generate(req) => new_reqs.push(req),
                InboxItem::Control(ctrl) => match ctrl {
                    SchedulerControl::PinCtx {
                        ctx_id,
                        prompt_ids,
                        preferred_dp,
                        ttl_ms,
                        reply,
                    } => {
                        let target_dp = if let Some(dp) = preferred_dp.filter(|&d| d < dp_size) {
                            dp
                        } else {
                            // Pick DP with deepest APC residency for this prefix
                            (0..dp_size)
                                .max_by_key(|&d| replicas[d].blk_mgr.probe_prefix_hit_tokens(&prompt_ids))
                                .unwrap_or(0)
                        };
                        let (pinned_tokens, pinned_swa_blocks) = replicas[target_dp]
                            .blk_mgr
                            .pin_prefix(ctx_id, &prompt_ids, Duration::from_millis(ttl_ms), now);
                        let _ = reply.send(PinResult {
                            ok: pinned_tokens > 0,
                            dp_idx: target_dp,
                            pinned_tokens,
                            pinned_swa_blocks,
                        });
                    }
                    SchedulerControl::UnpinCtx { ctx_id, reply } => {
                        let mut removed = false;
                        for rep in &mut replicas {
                            if rep.blk_mgr.unpin_ctx(&ctx_id) {
                                rep.admit_blocked_by_kv = false;
                                removed = true;
                            }
                        }
                        if let Some(r) = reply {
                            let _ = r.send(removed);
                        }
                    }
                    SchedulerControl::KvStats { reply } => {
                        let stats: Vec<DpKvStats> = replicas
                            .iter()
                            .enumerate()
                            .map(|(dp, rep)| DpKvStats {
                                dp_idx: dp,
                                usable_blocks: rep.blk_mgr.usable_blocks(),
                                usable_swa_blocks: rep.blk_mgr.usable_swa_blocks(),
                                usable_c1_blocks: rep.blk_mgr.usable_c1_blocks(),
                                usable_c2_blocks: rep.blk_mgr.usable_c2_blocks(),
                                usable_hbm_c1_blocks: rep.blk_mgr.usable_hbm_c1_blocks(),
                                usable_ram_c1_blocks: rep.blk_mgr.usable_ram_c1_blocks(),
                                usable_hbm_c2_blocks: rep.blk_mgr.usable_hbm_c2_blocks(),
                                usable_ram_c2_blocks: rep.blk_mgr.usable_ram_c2_blocks(),
                                free_swa_blocks: rep.blk_mgr.free_swa_blocks(),
                                free_c1_blocks: rep.blk_mgr.free_c1_blocks(),
                                free_c2_blocks: rep.blk_mgr.free_c2_blocks(),
                                free_hbm_c1_blocks: rep.blk_mgr.free_hbm_c1_blocks(),
                                free_ram_c1_blocks: rep.blk_mgr.free_ram_c1_blocks(),
                                free_hbm_c2_blocks: rep.blk_mgr.free_hbm_c2_blocks(),
                                free_ram_c2_blocks: rep.blk_mgr.free_ram_c2_blocks(),
                                pinned_contexts: rep.blk_mgr.pinned_context_count(),
                                pinned_swa_blocks: rep.blk_mgr.pinned_swa_block_count(),
                                pinned_c1_blocks: rep.blk_mgr.pinned_c1_block_count(),
                                apc_chunks: rep.blk_mgr.apc_chunk_count(),
                                active_seqs: rep.active.len(),
                                waiting_seqs: rep.waiting.len(),
                                prefix_cache_queries: rep.blk_mgr.prefix_cache_queries,
                                prefix_cache_hits: rep.blk_mgr.prefix_cache_hits,
                            })
                            .collect();
                        let _ = reply.send(stats);
                    }
                    SchedulerControl::EncodeVision { preps, reply } => {
                        let mut encoded = Vec::with_capacity(preps.len());
                        let mut err: Option<String> = None;
                        for prep in preps {
                            let sha256 = prep.sha256;
                            let num_tokens = prep.plan.num_tokens;
                            match engine.encode_vision(Arc::new(prep)) {
                                Ok(embeds) => encoded.push(Arc::new(CachedImage {
                                    sha256,
                                    num_tokens,
                                    embeds,
                                })),
                                Err(e) => {
                                    err = Some(format!("{e:#}"));
                                    break;
                                }
                            }
                        }
                        let _ = reply.send(match err {
                            Some(e) => Err(e),
                            None => Ok(encoded),
                        });
                    }
                    SchedulerControl::KdnDirectory {
                        node_id,
                        model_id,
                        profile_id,
                        reply,
                    } => {
                        kdn_dir_epoch = kdn_dir_epoch.wrapping_add(1);
                        let mut seen = std::collections::HashSet::new();
                        let mut entries = Vec::new();
                        for rep in &replicas {
                            for e in rep.blk_mgr.directory_entries(&model_id, &profile_id) {
                                if seen.insert(e.chunk_id) {
                                    entries.push(e);
                                }
                            }
                        }
                        let snap = KvDirectorySnapshot {
                            node_id,
                            replica_id: format!("dp{}", dp_size),
                            epoch: kdn_dir_epoch,
                            generated_unix_ms: now_unix_ms(),
                            entries,
                        };
                        let _ = reply.send(snap);
                    }
                    SchedulerControl::KdnExport { req, reply } => {
                        let res = handle_kdn_export(&engine, &replicas, req);
                        let _ = reply.send(res);
                    }
                    SchedulerControl::KdnImport { req, reply } => {
                        let res = handle_kdn_import(&engine, &mut replicas, req);
                        let _ = reply.send(res);
                    }
                    SchedulerControl::ProbeHbmPrefix {
                        prompt_tokens,
                        preferred_dp,
                        reply,
                    } => {
                        let best = if let Some(p) = preferred_dp.filter(|&d| d < dp_size) {
                            let h = replicas[p].blk_mgr.probe_prefix_hit_tokens(&prompt_tokens);
                            let (best_d, best_h) = (0..dp_size)
                                .map(|d| (d, replicas[d].blk_mgr.probe_prefix_hit_tokens(&prompt_tokens)))
                                .max_by_key(|&(_, hit)| hit)
                                .unwrap_or((p, h));
                            if best_h > h { (best_d, best_h) } else { (p, h) }
                        } else {
                            (0..dp_size)
                                .map(|d| (d, replicas[d].blk_mgr.probe_prefix_hit_tokens(&prompt_tokens)))
                                .max_by_key(|&(d, hit)| (hit, replicas[d].blk_mgr.free_c1_blocks()))
                                .unwrap_or((0, 0))
                        };
                        let _ = reply.send(best);
                    }
                    SchedulerControl::TieredSpillGather {
                        prompt_tokens,
                        preferred_dp,
                        skip_chunk_ids,
                        include_swa_on_last,
                        swa_chunk_indices,
                        model_id,
                        profile_id,
                        reply,
                    } => {
                        let res = handle_tiered_spill_gather(
                            &engine,
                            &replicas,
                            &prompt_tokens,
                            preferred_dp,
                            &skip_chunk_ids,
                            include_swa_on_last,
                            &swa_chunk_indices,
                            &model_id,
                            &profile_id,
                        );
                        let _ = reply.send(res);
                    }
                    SchedulerControl::TieredRestoreFrames {
                        ctx_id,
                        prompt_tokens,
                        frames,
                        preferred_dp,
                        pin_ttl_ms,
                        model_id,
                        profile_id,
                        node_id,
                        reply,
                    } => {
                        let res = handle_tiered_restore_frames(
                            &engine,
                            &mut replicas,
                            ctx_id,
                            prompt_tokens,
                            frames,
                            preferred_dp,
                            pin_ttl_ms,
                            model_id,
                            profile_id,
                            node_id,
                        );
                        let _ = reply.send(res);
                    }
                    SchedulerControl::Reprioritize {
                        task_id,
                        priority,
                        reply,
                    } => {
                        let mut updated = false;
                        for rep in &mut replicas {
                            if rep.reprioritize_task(&task_id, priority) {
                                rep.admit_blocked_by_kv = false;
                                updated = true;
                            }
                        }
                        let _ = reply.send(updated);
                    }
                },
            }
        }

        // Deep-prefix-aware + KV-headroom-aware OASP sticky DP routing:
        // Keeps hot multi-turn conversations on their cached DP while immediately migrating
        // evicted contexts away from congested DPs (preventing same-DP ping-pong eviction).
        for req in new_reqs {
            if req.tx.is_closed() {
                continue;
            }
            if let Some(ref old_cid) = req.unpin_ctx_id {
                for rep in &mut replicas {
                    if rep.blk_mgr.unpin_ctx(old_cid) {
                        rep.admit_blocked_by_kv = false;
                    }
                }
            }
            let target_dp = if dp_size == 1 {
                0
            } else {
                let loads: Vec<usize> = replicas
                    .iter()
                    .map(|r| r.active.len() + r.waiting.len())
                    .collect();
                let ckey = req.cache_ids.as_deref().unwrap_or(&req.prompt_ids);
                let hits: Vec<usize> = replicas
                    .iter()
                    .map(|r| r.blk_mgr.probe_prefix_hit_tokens(ckey))
                    .collect();
                let free_c1: Vec<usize> = replicas
                    .iter()
                    .map(|r| r.blk_mgr.free_c1_blocks())
                    .collect();
                let need_c1 = (req.prompt_ids.len() + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                select_target_dp(&loads, &hits, &free_c1, need_c1, req.preferred_dp)
            };
            if replicas[target_dp].waiting.is_empty() {
                replicas[target_dp].admit_blocked_by_kv = false;
            }
            replicas[target_dp].push_waiting_priority(WaitingItem::New(req));
        }

        // Update live OASP pin metrics
        let total_pinned_blocks: usize = replicas
            .iter()
            .map(|r| r.blk_mgr.pinned_c1_block_count())
            .sum();
        let total_pinned_ctxs: usize = replicas
            .iter()
            .map(|r| r.blk_mgr.pinned_context_count())
            .sum();
        metrics
            .pinned_kv_blocks
            .store(total_pinned_blocks, Ordering::Relaxed);
        metrics
            .pinned_contexts
            .store(total_pinned_ctxs, Ordering::Relaxed);

        // 2. Admit waiting requests on each DP replica.
        //    1-step speculative verify coalescing (ADR-0004 #2): if ALL currently active sequences
        //    already have paid-for DSpark draft tokens ready, execute that 1 verify step FIRST
        //    instead of discarding the drafts, and skip the next DSpark launch so waiting requests
        //    admit + batch-prefill cleanly on the very next step!
        let defer_admit_for_verify = use_dspark && enable_verify_coalesce && {
            let any_active = replicas.iter().any(|r| !r.active.is_empty());
            let any_admittable = replicas
                .iter()
                .any(|r| r.can_admit_waiting(r.active.len(), max_seqs_per_dp, false));
            if any_active && any_admittable {
                let mut k_all: Option<usize> = None;
                let mut ok = true;
                for rep in &replicas {
                    if rep.active.is_empty() {
                        continue;
                    }
                    if let Some(k) = rep.verify_ready_k() {
                        if let Some(prev) = k_all {
                            if prev != k {
                                ok = false;
                                break;
                            }
                        } else {
                            k_all = Some(k);
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok && k_all.is_some()
            } else {
                false
            }
        };

        let mut total_running = 0usize;
        let mut total_waiting = 0usize;
        let mut total_apc_q = 0u64;
        let mut total_apc_h = 0u64;
        for (dp, rep) in replicas.iter_mut().enumerate() {
            if !defer_admit_for_verify {
                rep.admit_waiting(max_seqs_per_dp);
            }
            // Guarantee every active sequence has KV blocks for this step (preempting LIFO
            // under pressure, or cleanly terminating a single seq at physical KV capacity!).
            rep.ensure_active_kv_or_preempt(dp, max_batched_tokens_per_dp, &metrics);
            total_running += rep.active.len();
            total_waiting += rep.waiting.len();
            total_apc_q += rep.blk_mgr.prefix_cache_queries;
            total_apc_h += rep.blk_mgr.prefix_cache_hits;
        }
        metrics.requests_running.store(total_running, Ordering::Relaxed);
        metrics.requests_waiting.store(total_waiting, Ordering::Relaxed);
        metrics.prefix_cache_queries.store(total_apc_q, Ordering::Relaxed);
        metrics.prefix_cache_hits.store(total_apc_h, Ordering::Relaxed);

        if total_running == 0 {
            continue;
        }

        // 3. Decide between synchronized Speculative Verify step (AclGraph q_len=K+1) vs Normal step
        let uniform_verify_k = if use_dspark {
            let mut k_all: Option<usize> = None;
            let mut ok = true;
            for rep in &replicas {
                if rep.active.is_empty() {
                    continue;
                }
                if let Some(k) = rep.verify_ready_k() {
                    if let Some(prev) = k_all {
                        if prev != k {
                            ok = false;
                            break;
                        }
                    } else {
                        k_all = Some(k);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok { k_all } else { None }
        } else {
            None
        };

        let mut dp_batches = Vec::with_capacity(dp_size);
        let mut dp_scheds = Vec::with_capacity(dp_size);
        let mut dp_step_positions: Vec<Vec<i32>> = Vec::with_capacity(dp_size);

        if let Some(k_ver) = uniform_verify_k {
            for rep in &mut replicas {
                let (b, s) = rep.build_verify_batch(k_ver);
                dp_step_positions.push(b.positions.clone());
                dp_batches.push(b);
                dp_scheds.push(s);
            }
        } else {
            for rep in &mut replicas {
                for seq in &mut rep.active {
                    seq.draft_tokens.clear();
                }
                let (b, s) = rep.build_step_batch(max_batched_tokens_per_dp);
                dp_step_positions.push(b.positions.clone());
                dp_batches.push(b);
                dp_scheds.push(SchedBatch::Normal(s));
            }
        }

        // Defense-in-depth zero-livelock guard: never launch an all-dummy NPU step!
        if dp_batches.iter().all(|b| b.is_dummy) {
            tracing::error!(
                "All DP replicas built dummy batches despite total_running={total_running}; \
                 skipping NPU step to prevent livelock"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        }

        // 4. Execute forward step across all 8× Ascend 910B1 NPUs!
        let t_step = Instant::now();
        let step_res = engine.forward_step(dp_batches);
        let step_us = t_step.elapsed().as_micros() as u64;
        metrics.steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.last_step_us.store(step_us, Ordering::Relaxed);

        let outputs = match step_res {
            Ok(o) => o,
            Err(e) => {
                let msg = format!("Engine step error: {e:#}");
                tracing::error!("{msg}");
                for rep in &mut replicas {
                    for seq in rep.active.drain(..) {
                        let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                        rep.blk_mgr.free_sequence_blocks(
                            &seq.swa_blocks,
                            &seq.c1_blocks,
                            &seq.c2_blocks,
                        );
                        rep.free_seq_slots.push_back(seq.seq_slot);
                    }
                }
                continue;
            }
        };

        // 5a. Fast integer verify/sample + state update (< 15 µs) so we can launch NPU DSpark
        //     immediately and overlap CPU detok / `<think>` split / SSE emission / APC sealing!
        let mut dp_ctx_commit: Vec<(bool, Vec<i32>, Vec<i32>, Vec<(i32, i32)>)> =
            Vec::with_capacity(dp_size);
        let mut dp_finished: Vec<Vec<bool>> = Vec::with_capacity(dp_size);
        let mut dp_deferred_emits: Vec<Vec<DeferredEmit>> = Vec::with_capacity(dp_size);
        let mut dp_apc_pending: Vec<Vec<usize>> = Vec::with_capacity(dp_size);

        for (dp, (rep, sched)) in replicas.iter_mut().zip(dp_scheds.into_iter()).enumerate() {
            let out = &outputs[dp];
            let mut finished_flags = vec![false; rep.active.len()];
            let mut deferred_emits = Vec::new();
            let mut apc_pending = Vec::new();
            let mut ctx_swa_slots = vec![0i32; dp_step_positions[dp].len()];
            let mut c2_carry_commits: Vec<(i32, i32)> = Vec::new();
            let mut need_ctx_commit = false;

            match sched {
                SchedBatch::Normal(entries) => {
                    let mut logit_cursor = 0usize;
                    for (e_idx, (seq_idx, produces_token, new_computed_len)) in
                        entries.into_iter().enumerate()
                    {
                        let seq = &mut rep.active[seq_idx];
                        let newly_computed = new_computed_len.saturating_sub(seq.computed_len);
                        if seq.generated_tokens == 0 {
                            metrics
                                .prompt_tokens_total
                                .fetch_add(newly_computed as u64, Ordering::Relaxed);
                        }
                        seq.computed_len = new_computed_len;

                        if (seq.sealed_chunks + 1) * 256 <= seq.computed_len {
                            apc_pending.push(seq_idx);
                        }

                        if seq.warm_only && seq.computed_len >= seq.all_ids.len() {
                            let _ = seq.tx.send(StreamEvent::Done {
                                finish_reason: "warm".to_string(),
                                prompt_tokens: seq.prompt_len,
                                completion_tokens: 0,
                                reasoning_tokens: 0,
                                cached_prompt_tokens: seq.cached_prompt_tokens,
                                dp_idx: seq.dp_idx,
                            });
                            finished_flags[seq_idx] = true;
                            continue;
                        }

                        if out.ran_graphed && e_idx < ctx_swa_slots.len() && new_computed_len > 0 {
                            let pos = new_computed_len - 1;
                            let bid = seq.swa_blocks[pos / KV_BLOCK_SIZE];
                            ctx_swa_slots[e_idx] =
                                bid * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;
                            need_ctx_commit = true;
                        }

                        if !produces_token {
                            continue;
                        }

                        let row_i = logit_cursor;
                        logit_cursor += 1;

                        let next_tok = if let Some(ref fl) = out.full_logits {
                            sample_from_logits(&fl[row_i], &seq.sampling, &mut seq.rng)
                        } else {
                            out.greedy_tokens[row_i]
                        };
                        let lp_opt =
                            if seq.sampling.top_logprobs > 0 && row_i < out.top_logprobs.len() {
                                Some(out.top_logprobs[row_i].clone())
                            } else {
                                None
                            };

                        if !seq.sampling.stop.is_empty() {
                            if emit_token_to_seq(seq, next_tok, lp_opt, &tokens, &metrics) {
                                finished_flags[seq_idx] = true;
                            }
                        } else {
                            seq.generated_tokens += 1;
                            metrics.generation_tokens_total.fetch_add(1, Ordering::Relaxed);
                            if next_tok != tokens.eos {
                                seq.push_tok(next_tok);
                            }
                            let finish_reason = if next_tok == tokens.eos {
                                Some("stop")
                            } else if seq.generated_tokens >= seq.sampling.max_tokens {
                                Some("length")
                            } else {
                                None
                            };
                            let done = finish_reason.is_some() || seq.tx.is_closed();
                            deferred_emits.push(DeferredEmit {
                                seq_idx,
                                next_tok,
                                lp_opt,
                                finish_reason,
                            });
                            if done {
                                finished_flags[seq_idx] = true;
                            }
                        }
                    }
                }
                SchedBatch::Verify { k_ver, entries } => {
                    let q_len = 1 + k_ver;
                    for (e_idx, (seq_idx, start_pos)) in entries.into_iter().enumerate() {
                        let seq = &mut rep.active[seq_idx];
                        let drafts = std::mem::take(&mut seq.draft_tokens);
                        let has_custom_stop = !seq.sampling.stop.is_empty();
                        let row_base = e_idx * q_len;
                        let mut accepted = 0usize;
                        let mut done = false;

                        let mut accept_one = |seq: &mut ActiveSeq,
                                              tok: i32,
                                              lp_opt: Option<Vec<(i32, f32)>>|
                         -> bool {
                            if has_custom_stop {
                                emit_token_to_seq(seq, tok, lp_opt, &tokens, &metrics)
                            } else {
                                seq.generated_tokens += 1;
                                metrics.generation_tokens_total.fetch_add(1, Ordering::Relaxed);
                                if tok != tokens.eos {
                                    seq.push_tok(tok);
                                }
                                let finish_reason = if tok == tokens.eos {
                                    Some("stop")
                                } else if seq.generated_tokens >= seq.sampling.max_tokens {
                                    Some("length")
                                } else {
                                    None
                                };
                                let fin = finish_reason.is_some() || seq.tx.is_closed();
                                deferred_emits.push(DeferredEmit {
                                    seq_idx,
                                    next_tok: tok,
                                    lp_opt,
                                    finish_reason,
                                });
                                fin
                            }
                        };

                        for j in 0..k_ver {
                            let row_i = row_base + j;
                            let lp_opt = if seq.sampling.top_logprobs > 0
                                && row_i < out.top_logprobs.len()
                            {
                                Some(out.top_logprobs[row_i].clone())
                            } else {
                                None
                            };
                            let (tok, matched) = if let Some(ref fl) = out.full_logits {
                                verify_or_sample_from_logits(
                                    &fl[row_i],
                                    Some(drafts[j]),
                                    &seq.sampling,
                                    &mut seq.rng,
                                )
                            } else {
                                let g = out.greedy_tokens[row_i];
                                (g, g == drafts[j])
                            };
                            accepted += 1;
                            if accept_one(seq, tok, lp_opt) {
                                done = true;
                                break;
                            }
                            if !matched {
                                break;
                            }
                            if j + 1 == k_ver {
                                // All K drafts accepted -> emit bonus token from `row_base + k_ver`!
                                let bonus_row = row_base + k_ver;
                                let blp = if seq.sampling.top_logprobs > 0
                                    && bonus_row < out.top_logprobs.len()
                                {
                                    Some(out.top_logprobs[bonus_row].clone())
                                } else {
                                    None
                                };
                                let bonus_tok = if let Some(ref fl) = out.full_logits {
                                    sample_from_logits(&fl[bonus_row], &seq.sampling, &mut seq.rng)
                                } else {
                                    out.greedy_tokens[bonus_row]
                                };
                                accepted += 1;
                                if accept_one(seq, bonus_tok, blp) {
                                    done = true;
                                }
                            }
                        }

                        metrics.spec_verify_steps_total.fetch_add(1, Ordering::Relaxed);
                        metrics
                            .spec_accepted_tokens_total
                            .fetch_add(accepted as u64, Ordering::Relaxed);
                        metrics
                            .spec_draft_tokens_total
                            .fetch_add(k_ver as u64, Ordering::Relaxed);

                        seq.computed_len = start_pos + accepted;

                        if (seq.sealed_chunks + 1) * 256 <= seq.computed_len {
                            apc_pending.push(seq_idx);
                        }

                        if seq.warm_only && seq.computed_len >= seq.all_ids.len() {
                            let _ = seq.tx.send(StreamEvent::Done {
                                finish_reason: "warm".to_string(),
                                prompt_tokens: seq.prompt_len,
                                completion_tokens: 0,
                                reasoning_tokens: 0,
                                cached_prompt_tokens: seq.cached_prompt_tokens,
                                dp_idx: seq.dp_idx,
                            });
                            finished_flags[seq_idx] = true;
                            continue;
                        }

                        if !done {
                            if out.ran_graphed {
                                for j in 0..accepted {
                                    let pos = start_pos + j;
                                    let bid = seq.swa_blocks[pos / KV_BLOCK_SIZE];
                                    ctx_swa_slots[row_base + j] =
                                        bid * (KV_BLOCK_SIZE as i32) + (pos % KV_BLOCK_SIZE) as i32;
                                }
                                need_ctx_commit = true;
                                let last_valid_pos = start_pos + accepted - 1;
                                if last_valid_pos % 2 == 0 {
                                    c2_carry_commits.push((
                                        (row_base + accepted - 1) as i32,
                                        seq.seq_slot as i32,
                                    ));
                                }
                            }
                        } else {
                            finished_flags[seq_idx] = true;
                        }
                    }
                }
            }

            dp_finished.push(finished_flags);
            dp_deferred_emits.push(deferred_emits);
            dp_apc_pending.push(apc_pending);
            dp_ctx_commit.push((
                need_ctx_commit,
                std::mem::take(&mut dp_step_positions[dp]),
                ctx_swa_slots,
                c2_carry_commits,
            ));
        }

        // 6a. Launch NPU DSpark 3-layer parallel block MTP commit + draft proposal ASYNCHRONOUSLY!
        //     All 8 Ascend 910B1 NPUs immediately begin running DSpark while CPU executes Phase 5b.
        let mut dspark_inflight = None;
        if use_dspark {
            let max_dec_b = replicas
                .iter()
                .enumerate()
                .map(|(dp, r)| {
                    r.active
                        .iter()
                        .enumerate()
                        .filter(|&(idx, s)| {
                            !dp_finished[dp][idx]
                                && !s.warm_only
                                && s.computed_len + 1 == s.all_ids.len()
                        })
                        .count()
                })
                .max()
                .unwrap_or(0);
            let any_commit = dp_ctx_commit
                .iter()
                .any(|(c, _, _, cc)| *c || !cc.is_empty());
            // If waiting requests can be admitted immediately on the next step, skip drafting new
            // tokens (only commit DSpark ctx KV / C2 carries if needed!) so we don't waste a DSpark
            // pass that would be discarded by the incoming prefill!
            // NOTE: When waiting is already blocked by KV capacity and no seq is finishing this step,
            // keep DSpark drafting active so running sequences finish 3.5x faster and free KV blocks!
            let waiting_admittable_next = enable_verify_coalesce
                && replicas.iter().enumerate().any(|(dp, r)| {
                    let surviving = r
                        .active
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| !dp_finished[dp][idx])
                        .count();
                    let any_finished = surviving < r.active.len();
                    r.can_admit_waiting(surviving, max_seqs_per_dp, any_finished)
                });

            if (max_dec_b > 0 && !waiting_admittable_next) || any_commit {
                let k_next = adaptive_spec_k(max_dec_b.max(1), max_spec_k);
                let mut dp_props = Vec::with_capacity(dp_size);
                let mut dp_target_idxs: Vec<Vec<usize>> = Vec::with_capacity(dp_size);

                for (dp, rep) in replicas.iter_mut().enumerate() {
                    let (commit_ctx, ctx_positions, ctx_swa_slots, c2_carry_commits) =
                        std::mem::replace(
                            &mut dp_ctx_commit[dp],
                            (false, Vec::new(), Vec::new(), Vec::new()),
                        );

                    // Only draft if ALL surviving active seqs on this replica are decode-ready,
                    // pure-HBM (RAM-backed sequences run exact q_len=1 eager decode so C2 carry
                    // never sees rejected speculative tokens!), no waiting request is about to be
                    // admitted, AND free SWA blocks cover k_next!
                    let mut surviving = 0usize;
                    let mut extra_swa_needed = 0usize;
                    let mut all_decode = !waiting_admittable_next;
                    for (idx, s) in rep.active.iter().enumerate() {
                        if dp_finished[dp][idx] {
                            continue;
                        }
                        surviving += 1;
                        let uses_ram = s.c1_blocks.iter().any(|&b| rep.blk_mgr.is_ram_c1_block(b))
                            || s.c2_blocks.iter().any(|&b| rep.blk_mgr.is_ram_c2_block(b));
                        if uses_ram || s.warm_only || s.computed_len + 1 != s.all_ids.len() {
                            all_decode = false;
                            break;
                        }
                        let ap = s.computed_len;
                        let start_blk = ap / KV_BLOCK_SIZE;
                        let need_swa = (ap + k_next + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                        for bi in start_blk..need_swa {
                            if bi >= s.swa_blocks.len() || s.swa_blocks[bi] <= 0 {
                                extra_swa_needed += 1;
                            }
                        }
                    }
                    let all_decode = surviving > 0
                        && all_decode
                        && extra_swa_needed <= rep.blk_mgr.free_swa_blocks();

                    if all_decode {
                        let mut anchors = Vec::with_capacity(surviving);
                        let mut anchor_pos = Vec::with_capacity(surviving);
                        let mut swa_bts = Vec::with_capacity(surviving);
                        let mut target_idxs = Vec::with_capacity(surviving);

                        for (idx, seq) in rep.active.iter_mut().enumerate() {
                            if dp_finished[dp][idx] {
                                continue;
                            }
                            let ap = seq.computed_len;
                            let start_blk = ap / KV_BLOCK_SIZE;
                            let need_swa = (ap + k_next + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                            if seq.swa_blocks.len() < start_blk {
                                seq.swa_blocks.resize(start_blk, 0);
                            }
                            for bi in start_blk..need_swa {
                                if bi >= seq.swa_blocks.len() || seq.swa_blocks[bi] <= 0 {
                                    let blk = rep
                                        .blk_mgr
                                        .alloc_swa_block()
                                        .expect("pre-checked free_swa_blocks");
                                    if bi < seq.swa_blocks.len() {
                                        seq.swa_blocks[bi] = blk;
                                    } else {
                                        seq.swa_blocks.push(blk);
                                    }
                                }
                            }
                            anchors.push(seq.all_ids[ap]);
                            anchor_pos.push(ap as i32);
                            swa_bts.push(seq.swa_blocks.clone());
                            target_idxs.push(idx);
                        }
                        dp_props.push(DsparkProposeBatch {
                            commit_ctx,
                            ctx_positions,
                            ctx_swa_slots,
                            c2_carry_commits,
                            k_draft: k_next,
                            anchor_tokens: anchors,
                            anchor_positions: anchor_pos,
                            swa_block_tables: swa_bts,
                            is_dummy: false,
                        });
                        dp_target_idxs.push(target_idxs);
                    } else if commit_ctx || !c2_carry_commits.is_empty() {
                        dp_props.push(DsparkProposeBatch {
                            commit_ctx,
                            ctx_positions,
                            ctx_swa_slots,
                            c2_carry_commits,
                            k_draft: k_next,
                            anchor_tokens: vec![1],
                            anchor_positions: vec![0],
                            swa_block_tables: vec![vec![0]],
                            is_dummy: false,
                        });
                        dp_target_idxs.push(Vec::new());
                    } else {
                        dp_props.push(DsparkProposeBatch::dummy(k_next));
                        dp_target_idxs.push(Vec::new());
                    }
                }

                match engine.dspark_propose_launch(dp_props) {
                    Ok(pending) => dspark_inflight = Some((pending, dp_target_idxs)),
                    Err(e) => {
                        tracing::error!("DSpark launch error (falling back to non-spec): {e:#}");
                        for rep in &mut replicas {
                            for seq in &mut rep.active {
                                seq.draft_tokens.clear();
                            }
                        }
                    }
                }
            }
        }

        // 5b. CPU executes detok, `<think>` split, SSE streaming, & APC+KDN chunk sealing
        //     CONCURRENTLY while all Ascend 910B NPUs execute DSpark propose!
        let seal_now_ms = now_unix_ms();
        for (dp, rep) in replicas.iter_mut().enumerate() {
            for &seq_idx in &dp_apc_pending[dp] {
                let seq = &mut rep.active[seq_idx];
                while (seq.sealed_chunks + 1) * 256 <= seq.computed_len {
                    let c = seq.sealed_chunks;
                    let ckey = seq.cache_ids.as_deref().unwrap_or(&seq.all_ids);
                    let chunk_toks = &ckey[c * 256..(c + 1) * 256];
                    let h = PrefixBlockManager::hash_256(seq.last_apc_hash, chunk_toks);
                    let c1_b0 = seq.c1_blocks[c * 2];
                    let c1_b1 = seq.c1_blocks[c * 2 + 1];
                    let c2 = seq.c2_blocks[c];
                    let swa_b1 = seq.swa_blocks.get(c * 2 + 1).copied().unwrap_or(0);
                    if let Ok(cid) = seq.kdn_hasher.push_block(chunk_toks) {
                        rep.blk_mgr.seal_256_chunk_with_kdn(
                            c1_b0,
                            c1_b1,
                            c2,
                            swa_b1,
                            h,
                            cid,
                            (c + 1) * 256,
                            seal_now_ms,
                        );
                    } else {
                        rep.blk_mgr.seal_256_chunk(c1_b0, c1_b1, c2, swa_b1, h);
                    }
                    seq.last_apc_hash = h;
                    seq.sealed_chunks += 1;
                }
            }
            for ev in std::mem::take(&mut dp_deferred_emits[dp]) {
                let seq_idx = ev.seq_idx;
                if flush_deferred_emit(&mut rep.active[seq_idx], ev, &tokens) {
                    dp_finished[dp][seq_idx] = true;
                }
            }
        }

        // 6b. Collect in-flight DSpark draft tokens from all 8 NPUs
        if let Some((pending, dp_target_idxs)) = dspark_inflight {
            match engine.dspark_propose_wait(pending) {
                Ok(dp_drafts) => {
                    for (dp, rep) in replicas.iter_mut().enumerate() {
                        for (slot_i, &seq_idx) in dp_target_idxs[dp].iter().enumerate() {
                            if !dp_finished[dp][seq_idx] && slot_i < dp_drafts[dp].len() {
                                rep.active[seq_idx].draft_tokens = dp_drafts[dp][slot_i].clone();
                            }
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("DSpark propose error (falling back to non-spec): {e:#}");
                    for rep in &mut replicas {
                        for seq in &mut rep.active {
                            seq.draft_tokens.clear();
                        }
                    }
                }
            }
        }

        // 5c. Retire all finished sequences safely AFTER NPU DSpark completes using their KV blocks!
        //     If an OASP sequence requested KV pinning on completion, pin its sealed 256-token chunks
        //     BEFORE releasing the active sequence's block refs so they stay resident in HBM (`ref_count >= 1`).
        let retire_now = Instant::now();
        for (dp, rep) in replicas.iter_mut().enumerate() {
            let mut retired_any = false;
            for idx in (0..rep.active.len()).rev() {
                if dp_finished[dp][idx] {
                    let seq = rep.active.swap_remove(idx);
                    if let (Some(cid), Some(ttl_ms)) = (seq.pin_ctx_id.clone(), seq.pin_ttl_ms) {
                        if ttl_ms > 0 && seq.computed_len >= 256 {
                            let ckey = seq.cache_key();
                            let seal_end = seq.computed_len.min(ckey.len());
                            rep.blk_mgr.pin_prefix(
                                cid,
                                &ckey[..seal_end],
                                Duration::from_millis(ttl_ms),
                                retire_now,
                            );
                        }
                    }
                    rep.blk_mgr.free_sequence_blocks(
                        &seq.swa_blocks,
                        &seq.c1_blocks,
                        &seq.c2_blocks,
                    );
                    rep.free_seq_slots.push_back(seq.seq_slot);
                    retired_any = true;
                }
            }
            // SWA sliding-window ring recycling: immediately return all SWA blocks strictly older
            // than the trailing 256-token window back to `swa_free` AFTER DSpark & APC sealing!
            // Target SWA (`pre_tokens=127`) and DSpark (`window_size=128`) only ever read within
            // `[computed_len - 128 .. computed_len)`, so recycling `< (computed_len - 256) / 128`
            // is 100% lossless and bounds a 1M-token sequence to just 2-3 live SWA blocks!
            let mut recycled_any = false;
            for seq in &mut rep.active {
                let keep_from = seq.computed_len.saturating_sub(256) / KV_BLOCK_SIZE;
                if keep_from > 0 {
                    let n_rec = if !seq.anchor_swa_chunks.is_empty()
                        && rep.blk_mgr.free_swa_blocks() >= 32
                    {
                        rep.blk_mgr.recycle_seq_swa_before_preserving(
                            &mut seq.swa_blocks,
                            keep_from,
                            &seq.anchor_swa_chunks,
                        )
                    } else {
                        rep.blk_mgr
                            .recycle_seq_swa_before(&mut seq.swa_blocks, keep_from)
                    };
                    if n_rec > 0 {
                        recycled_any = true;
                    }
                }
            }
            if retired_any || recycled_any {
                rep.admit_blocked_by_kv = false;
            }
        }
    }
}

/// Select the target DP replica balancing exclusive prefix-cache residency, physical KV headroom,
/// and active queue depth.
///
/// Key invariant: `preferred_dp` is ONLY sticky when that replica either holds an *exclusive*
/// prefix-cache advantage (`hits[pref] >= min_hit + 512`) or is unloaded with ample free KV blocks.
/// When a large context has been evicted down to the shared system prompt (`max_hit < min_hit + 512`)
/// on a congested DP, this immediately migrates it to the DP with the most free KV headroom instead
/// of trapping two 60K+ contexts in a same-DP eviction ping-pong.
pub(crate) fn select_target_dp(
    loads: &[usize],
    hits: &[usize],
    free_swa: &[usize],
    need_swa: usize,
    preferred_dp: Option<usize>,
) -> usize {
    let dp_size = loads.len();
    if dp_size <= 1 {
        return 0;
    }
    let min_load = *loads.iter().min().unwrap();
    let max_hit = *hits.iter().max().unwrap();
    let min_hit = *hits.iter().min().unwrap();
    let max_free = *free_swa.iter().max().unwrap();
    let fits = |d: usize| -> bool {
        let cached_blocks = hits[d] / KV_BLOCK_SIZE;
        free_swa[d] >= need_swa.saturating_sub(cached_blocks)
    };
    let pref = preferred_dp.filter(|&d| d < dp_size);

    if max_hit >= min_hit + 512 {
        // Exclusive prefix-cache advantage exists on at least one DP.
        // Scale queue-depth slack with exclusive cached tokens saved (`2..=16`) so parallel
        // branch fan-out and concurrent L2/L3 anchor restores stay sticky on the warm DP instead
        // of spilling branch 4+ onto a cold DP for a full 20K-64K re-prefill.
        // IMPORTANT: Prioritize `fits(d)` (does not evict pinned/active KV) ahead of small shared
        // system-prompt hits so a new 40K context does not land on a congested DP just to save a
        // 1K-8K system prompt at the cost of evicting a 45K pinned context! Returning warm contexts
        // need very few *new* blocks (`need_swa - hits[d]/128`), so `fits(d)` stays true for them.
        let slack_for =
            |d: usize| oasp_semantic::dp_cache_affinity_slack(hits[d].saturating_sub(min_hit));
        if let Some(p) = pref {
            let pref_has_exclusive = hits[p] >= min_hit + 512 && hits[p] + 512 >= max_hit;
            let any_fits =
                (0..dp_size).any(|d| d != p && loads[d] <= min_load + slack_for(d) && fits(d));
            if pref_has_exclusive && loads[p] <= min_load + slack_for(p) && (fits(p) || !any_fits)
            {
                return p;
            }
        }
        return (0..dp_size)
            .filter(|&d| loads[d] <= min_load + slack_for(d))
            .max_by_key(|&d| (fits(d), hits[d], free_swa[d], usize::MAX - loads[d]))
            .unwrap_or_else(|| loads.iter().position(|&l| l == min_load).unwrap());
    }

    // Equal prefix hits across DPs (cold request OR evicted down to shared system prompt):
    // honor preferred_dp only if it is at min_load, fits the request, and is not KV-starved vs peers.
    if let Some(p) = pref {
        if loads[p] == min_load && fits(p) && free_swa[p] + 32 >= max_free {
            return p;
        }
    }

    // Otherwise prefer the DP that physically fits the request without evicting pins,
    // breaking ties by lowest active load, highest free KV blocks, and sticky preference.
    (0..dp_size)
        .filter(|&d| loads[d] <= min_load + 1)
        .max_by_key(|&d| {
            (
                fits(d),
                free_swa[d] >= need_swa / 2,
                if fits(d) { usize::MAX - loads[d] } else { 0 },
                free_swa[d],
                usize::MAX - loads[d],
                pref == Some(d),
            )
        })
        .unwrap_or_else(|| loads.iter().position(|&l| l == min_load).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_req(prompt_len: usize) -> (GenerateRequest, mpsc::UnboundedReceiver<StreamEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let req = GenerateRequest {
            prompt_ids: (1..=prompt_len as i32).collect(),
            cache_ids: None,
            vision_embeds: None,
            thinking: false,
            sampling: SamplingParams {
                max_tokens: 10000,
                ..SamplingParams::default()
            },
            tx,
            warm_only: false,
            preferred_dp: None,
            pin_ctx_id: None,
            pin_ttl_ms: None,
            unpin_ctx_id: None,
            priority: 140,
            task_id: None,
            anchor_swa_chunks: HashSet::new(),
            semantic_auto: SemanticAutoConfig::default_agentic(),
        };
        (req, rx)
    }

    #[test]
    fn oasp_priority_queue_reprioritize_and_prefill_order() {
        let mut rep = DpReplicaState::new(64, 2);
        let (mut r_low, _rx1) = make_req(2048);
        r_low.priority = 60;
        r_low.task_id = Some("tsk_low".into());
        let (mut r_mid, _rx2) = make_req(2048);
        r_mid.priority = 140;
        r_mid.task_id = Some("tsk_mid".into());
        let (mut r_hi, _rx3) = make_req(512);
        r_hi.priority = 220;
        r_hi.task_id = Some("tsk_hi".into());

        rep.push_waiting_priority(WaitingItem::New(r_low));
        rep.push_waiting_priority(WaitingItem::New(r_mid));
        rep.push_waiting_priority(WaitingItem::New(r_hi));
        // Order must be: tsk_hi (220), tsk_mid (140), tsk_low (60)
        assert_eq!(rep.waiting[0].task_id(), Some("tsk_hi"));
        assert_eq!(rep.waiting[1].task_id(), Some("tsk_mid"));
        assert_eq!(rep.waiting[2].task_id(), Some("tsk_low"));

        // Reprioritize tsk_low to 240 -> must jump to front of waiting!
        assert!(rep.reprioritize_task("tsk_low", 240));
        assert_eq!(rep.waiting[0].task_id(), Some("tsk_low"));
        assert_eq!(rep.waiting[0].priority(), 240);

        // Admit max_seqs=2 -> tsk_low (240) and tsk_hi (220) admitted; tsk_mid waits!
        rep.admit_waiting(2);
        assert_eq!(rep.active.len(), 2);
        assert_eq!(rep.waiting.len(), 1);
        assert_eq!(rep.waiting[0].task_id(), Some("tsk_mid"));

        // With 1024-token prefill budget, tsk_low (priority 240) gets chunked prefill FIRST!
        let (_batch, sched) = rep.build_step_batch(1024);
        assert_eq!(sched.len(), 1);
        assert_eq!(rep.active[sched[0].0].task_id.as_deref(), Some("tsk_low"));
    }

    #[test]
    fn kv_oom_lifo_preemption_and_lossless_resume() {
        // 13 total blocks = 12 usable blocks (1536 tokens)
        let mut rep = DpReplicaState::new(13, 8);
        let metrics = EngineMetrics::default();

        // Seq A: 4 C1 blocks (512 tokens), Seq B: 4 C1 blocks (512 tokens) -> leaves 4 headroom C1 blocks!
        let (req_a, _rx_a) = make_req(512);
        let (req_b, _rx_b) = make_req(512);
        rep.waiting.push_back(WaitingItem::New(req_a));
        rep.waiting.push_back(WaitingItem::New(req_b));
        rep.admit_waiting(8);
        assert_eq!(rep.active.len(), 2);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 4);

        // Simulate both seqs decoding until all 12 C1 blocks are consumed:
        // Grow Seq A by 256 tokens (needs 2 more C1 blocks -> 6 total) and Seq B by 256 tokens (needs 2 more -> 6 total)
        for s in &mut rep.active {
            for t in 0..256 {
                s.all_ids.push(1000 + t);
            }
            s.generated_tokens = 256;
            s.computed_len = s.all_ids.len() - 1;
        }
        rep.ensure_active_kv_or_preempt(0, 2048, &metrics);
        assert_eq!(rep.active.len(), 2);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 0);
        assert_eq!(metrics.kv_preemptions_total.load(Ordering::Relaxed), 0);

        // Now Seq A generates 1 more token crossing a 128-token block boundary -> OOM triggers LIFO preemption of B!
        rep.active[0].all_ids.push(9999);
        rep.active[0].computed_len = rep.active[0].all_ids.len() - 1;
        rep.active[0].generated_tokens += 1;

        rep.ensure_active_kv_or_preempt(0, 2048, &metrics);
        assert_eq!(rep.active.len(), 1, "newest seq B should be preempted");
        assert_eq!(rep.waiting.len(), 1, "preempted seq B queued at front of waiting");
        assert_eq!(metrics.kv_preemptions_total.load(Ordering::Relaxed), 1);
        assert!(rep.admit_blocked_by_kv);
        // Active seq A must now build a real non-dummy batch!
        let (batch, sched) = rep.build_step_batch(2048);
        assert!(!batch.is_dummy);
        assert_eq!(sched.len(), 1);

        // Retire seq A -> frees its blocks -> preempted seq B resumes with full state preserved!
        let seq_a = rep.active.pop().unwrap();
        rep.blk_mgr
            .free_sequence_blocks(&seq_a.swa_blocks, &seq_a.c1_blocks, &seq_a.c2_blocks);
        rep.free_seq_slots.push_back(seq_a.seq_slot);
        rep.admit_waiting(8);
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.waiting.len(), 0);
        assert_eq!(rep.active[0].generated_tokens, 256);
        assert_eq!(rep.active[0].all_ids.len(), 512 + 256);
        assert_eq!(rep.active[0].computed_len, 0);
    }

    #[test]
    fn single_seq_kv_capacity_terminates_cleanly_without_livelock() {
        // 5 total blocks = 4 usable blocks (512 tokens max)
        let mut rep = DpReplicaState::new(5, 4);
        let metrics = EngineMetrics::default();

        let (req, mut rx) = make_req(512);
        rep.waiting.push_back(WaitingItem::New(req));
        rep.admit_waiting(4);
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 0);

        // Attach drafts that would push over 512 -> ensure_active_kv_or_preempt first clears drafts!
        rep.active[0].computed_len = 511;
        rep.active[0].draft_tokens = vec![1, 2, 3, 4, 5];
        rep.ensure_active_kv_or_preempt(0, 2048, &metrics);
        assert_eq!(rep.active.len(), 1);
        assert!(rep.active[0].draft_tokens.is_empty());

        // Now token 513 (block #5) exceeds physical capacity -> must terminate cleanly with finish_reason="length"!
        rep.active[0].all_ids.push(42);
        rep.active[0].computed_len = 512;
        rep.active[0].generated_tokens = 1;
        rep.ensure_active_kv_or_preempt(0, 2048, &metrics);
        assert_eq!(rep.active.len(), 0);
        assert_eq!(rep.blk_mgr.free_swa_blocks(), 4);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 4);
        assert_eq!(rep.blk_mgr.free_c2_blocks(), 4);

        match rx.try_recv().unwrap() {
            StreamEvent::Done { finish_reason, .. } => assert_eq!(finish_reason, "length"),
            other => panic!("expected Done(length), got {other:?}"),
        }
    }

    #[test]
    fn prune_disconnected_reclaims_waiting_and_active_kv_immediately() {
        let mut rep = DpReplicaState::new(9, 4); // 8 usable blocks
        let (req1, rx1) = make_req(256);
        let (req2, rx2) = make_req(256);
        rep.waiting.push_back(WaitingItem::New(req1));
        rep.admit_waiting(4);
        rep.waiting.push_back(WaitingItem::New(req2));
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.waiting.len(), 1);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 6);

        // Drop BOTH receivers (simulating HTTP disconnect!)
        drop(rx1);
        drop(rx2);
        let freed = rep.prune_disconnected();
        assert_eq!(freed, 1);
        assert_eq!(rep.active.len(), 0);
        assert_eq!(rep.waiting.len(), 0);
        assert_eq!(rep.blk_mgr.free_swa_blocks(), 8);
        assert_eq!(rep.blk_mgr.free_c1_blocks(), 8);
        assert_eq!(rep.blk_mgr.free_c2_blocks(), 8);
    }

    #[test]
    fn swa_ring_scheduler_prefills_16k_prompt_with_only_16_swa_blocks() {
        // Tiny SWA pool (17 = 16 usable = 2048 SWA tokens) vs 256 C1 + 128 C2 (32K Long KV!)
        let mut rep = DpReplicaState::new_3pool(17, 257, 129, 4);
        let metrics = EngineMetrics::default();
        let (req, _rx) = make_req(16_384);
        rep.waiting.push_back(WaitingItem::New(req));
        rep.admit_waiting(4);
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.active[0].c1_blocks.len(), 128);
        assert_eq!(rep.active[0].c2_blocks.len(), 65);
        assert_eq!(rep.blk_mgr.free_swa_blocks(), 16); // SWA not pre-allocated!

        // Chunked prefill 1024 tokens per step (8 blocks/step) + SWA ring recycle after every step!
        while rep.active[0].computed_len < 16_384 {
            rep.ensure_active_kv_or_preempt(0, 1024, &metrics);
            let (batch, sched) = rep.build_step_batch(1024);
            assert!(!batch.is_dummy);
            assert_eq!(sched.len(), 1);
            let new_len = sched[0].2;
            assert_eq!(batch.c1_block_tables[0].len(), 128);
            // Verify every token in the active chunk has a live (>0) SWA block!
            for &pos in &batch.positions {
                let bid = batch.swa_block_tables[0][(pos as usize) / KV_BLOCK_SIZE];
                assert!(bid > 0, "pos={pos} had non-live SWA block {bid}");
            }
            rep.active[0].computed_len = new_len;
            let keep_from = new_len.saturating_sub(256) / KV_BLOCK_SIZE;
            rep.blk_mgr
                .recycle_seq_swa_before(&mut rep.active[0].swa_blocks, keep_from);
            // Only trailing 2 blocks remain live after recycle!
            assert!(rep.blk_mgr.free_swa_blocks() >= 14);
        }
        assert_eq!(rep.active[0].computed_len, 16_384);
        assert_eq!(metrics.kv_preemptions_total.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn oversized_prompt_rejected_without_head_of_line_blocking() {
        let mut rep = DpReplicaState::new(5, 4); // 4 usable blocks = 512 tokens max
        let (huge, mut rx_huge) = make_req(1024); // needs 8 blocks > 4!
        let (small, _rx_small) = make_req(128);
        rep.waiting.push_back(WaitingItem::New(huge));
        rep.waiting.push_back(WaitingItem::New(small));

        rep.admit_waiting(4);
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.active[0].prompt_len, 128);
        assert_eq!(rep.waiting.len(), 0);
        match rx_huge.try_recv().unwrap() {
            StreamEvent::Error(msg) => assert!(msg.contains("exceeds per-DP KV cache capacity")),
            other => panic!("expected Error for oversized prompt, got {other:?}"),
        }
    }

    #[test]
    fn kv_blocked_admit_does_not_inflate_prefix_cache_queries() {
        // 13 total blocks = 12 usable SWA blocks (1536 tokens).
        let mut rep = DpReplicaState::new(13, 8);
        // Active seq uses 8 blocks (1024 tokens) -> leaves 4 blocks free (exact headroom).
        let (req_a, _rx_a) = make_req(1024);
        rep.waiting.push_back(WaitingItem::New(req_a));
        rep.admit_waiting(8);
        assert_eq!(rep.active.len(), 1);
        let q_after_a = rep.blk_mgr.prefix_cache_queries;
        let h_after_a = rep.blk_mgr.prefix_cache_hits;
        assert_eq!(q_after_a, 256); // cold cache misses on first 256-token chunk
        assert_eq!(h_after_a, 0);

        // Seal chunk 0 of req_a so req_b hits APC before rolling back on KV headroom!
        let h0 = PrefixBlockManager::hash_256(0, &rep.active[0].all_ids[..256]);
        let swa_b1 = rep.blk_mgr.alloc_swa_block().unwrap();
        rep.active[0].swa_blocks = vec![0, swa_b1];
        let (c1_0, c1_1, c2) = (
            rep.active[0].c1_blocks[0],
            rep.active[0].c1_blocks[1],
            rep.active[0].c2_blocks[0],
        );
        rep.blk_mgr.seal_256_chunk(c1_0, c1_1, c2, swa_b1, h0);

        // Waiting seq shares chunk 0 (256 tokens) and needs 4 more blocks (768 tokens total),
        // which would leave 0 < 4 headroom -> fails admission and rolls back queries & hits!
        let (req_b, rx_b) = make_req(768);
        rep.waiting.push_back(WaitingItem::New(req_b));
        rep.admit_waiting(8);
        assert_eq!(rep.active.len(), 1);
        assert_eq!(rep.waiting.len(), 1);
        assert!(rep.admit_blocked_by_kv);
        assert_eq!(rep.blk_mgr.prefix_cache_queries, q_after_a);
        assert_eq!(rep.blk_mgr.prefix_cache_hits, h_after_a);

        // Calling admit_waiting repeatedly across 100 decode steps while KV-blocked must add 0 queries!
        for _ in 0..100 {
            rep.admit_waiting(8);
        }
        assert_eq!(rep.blk_mgr.prefix_cache_queries, q_after_a);
        assert_eq!(rep.blk_mgr.prefix_cache_hits, h_after_a);
        assert!(rep.admit_blocked_by_kv);

        // If the blocked front client disconnects, admit_waiting immediately unblocks and drops it!
        drop(rx_b);
        rep.admit_waiting(8);
        assert_eq!(rep.waiting.len(), 0);
        assert!(!rep.admit_blocked_by_kv);
    }

    #[test]
    fn select_target_dp_breaks_same_dp_eviction_ping_pong() {
        // Two 60K+ OASP contexts collided on DP0: DP0 has only 100 free SWA blocks (other ctx pinned),
        // DP1 has 520 free SWA blocks. Both only match the shared 8,448-token system prompt.
        // Request needs 470 blocks (~60K tokens) and carries preferred_dp=Some(0).
        // Must migrate to DP1 instead of staying trapped on DP0!
        let dp = select_target_dp(&[0, 0], &[8448, 8448], &[100, 520], 470, Some(0));
        assert_eq!(dp, 1);

        // Even when DP0 has active load=1 and DP1 is idle (load=0), evicted request migrates to DP1.
        let dp_busy = select_target_dp(&[1, 0], &[8448, 8448], &[150, 600], 200, Some(0));
        assert_eq!(dp_busy, 1);

        // New 40K context sharing only a 1,280-token system prompt on DP1 (where a 45K context is
        // pinned, leaving 269 free blocks < 302 needed) must route to empty DP0 instead of evicting
        // the 45K pinned context just to save 1,280 system-prompt tokens!
        let dp_spread = select_target_dp(&[0, 0], &[0, 1280], &[623, 269], 312, None);
        assert_eq!(dp_spread, 0);
    }

    #[test]
    fn select_target_dp_honors_exclusive_prefix_hit_and_idle_affinity() {
        // Exclusive prefix hit on DP0 (32K vs 8.4K): stays sticky on DP0 even when DP1 is idle.
        let dp_hit = select_target_dp(&[1, 0], &[32768, 8448], &[250, 600], 260, Some(0));
        assert_eq!(dp_hit, 0);

        // Unloaded, ample free KV on both DPs with equal shared hits: stays sticky on preferred_dp=Some(1).
        let dp_idle = select_target_dp(&[0, 0], &[8448, 8448], &[600, 590], 100, Some(1));
        assert_eq!(dp_idle, 1);

        // OpenAI (preferred_dp=None) deep prefix affinity picks DP1 when DP1 holds cached conversation.
        let dp_oai = select_target_dp(&[0, 1], &[8448, 40960], &[600, 300], 330, None);
        assert_eq!(dp_oai, 1);

        // Cold request with preferred_dp=None load-balances onto idle DP1 with more KV headroom.
        let dp_cold = select_target_dp(&[1, 0], &[0, 0], &[500, 623], 80, None);
        assert_eq!(dp_cold, 1);

        // Parallel 6-way branch fan-out on a warm 27K prefix: even when 5 branches are already
        // queued on DP0 (`loads=[5, 0]`), branch 6 stays sticky on warm DP0 instead of being
        // banished to cold DP1 for a 27K re-prefill (fits(0)=true because only ~2 new blocks needed).
        for queued in 0..=12 {
            let dp_burst = select_target_dp(&[queued, 0], &[27_136, 0], &[200, 500], 215, None);
            assert_eq!(dp_burst, 0, "branch {queued} must stay sticky on warm DP0");
        }

        // Small exclusive prefix (<2K tokens) retains tight slack=2 so 3+ queued requests spill over.
        let dp_small = select_target_dp(&[3, 0], &[1_024, 0], &[500, 500], 20, None);
        assert_eq!(dp_small, 1);

        // Beyond max burst cap (slack=16), overflow safely spills to idle DP1.
        let dp_overflow = select_target_dp(&[17, 0], &[32_768, 0], &[500, 500], 260, None);
        assert_eq!(dp_overflow, 1);
    }
}
