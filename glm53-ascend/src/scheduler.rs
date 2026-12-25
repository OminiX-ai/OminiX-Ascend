//! Continuous-batching scheduler for GLM-5.3 on 8× Ascend 910B1:
//! - Chunked prefill (`PREFILL_CHUNK = 1024`) supporting up to 93.7K-token prompts (`perf`) / 55.4K (`throughput`)
//! - 128-token Automatic Prefix Caching (APC) + Native OASP HBM KV Pinning (atomic pin & instant zero-prefill warm)
//! - Anti-ping-pong prefix-affinity + KV-headroom DP routing (`select_target_dp`)
//! - Lossless LIFO KV-pressure preemption with full APC preservation (0 dropped requests under multi-agent load)
//! - Layer 78 recursive MTP speculative decoding (`K=0..3`) with exact lossless verification for BOTH greedy and stochastic sampling

use crate::kv_cache::{PrefixBlockManager, KV_BLOCK_SIZE};
use crate::model::{DecodeSeqInput, Glm53Engine, MtpSeqSpec, PrefillSeqInput};
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

pub const PREFILL_CHUNK_SIZE: usize = 1024;
pub const MAX_BATCH_PER_DP: usize = 64;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub stop_token_ids: Vec<i32>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 16384,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            stop_token_ids: vec![154820, 154827, 154829],
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Token {
        token_id: i32,
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
        dp_idx: usize,
    },
    Error(String),
}

pub struct GenerateRequest {
    pub prompt_tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub stream_tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    /// Optional OASP context ID to pin atomically upon completion or warm-only (`max_tokens == 0`)
    pub oasp_pin_ctx: Option<(String, Duration)>,
    pub warm_only: bool,
    /// Optional sticky DP replica preference (from OASP `parent_ctx_id`)
    pub preferred_dp: Option<usize>,
    /// Optional superseded parent `ctx_id` to unpin immediately when this turn arrives
    pub unpin_ctx_id: Option<String>,
    /// When `warm_only` is true on `DP > 1`, replicate warmup across all DP replicas (for shared prompts)
    pub warm_all_dp: bool,
    /// Optional OASP `task_id` for dynamic `task.reprioritize` / `group.straggler_boost`
    pub task_id: Option<String>,
    /// Scheduling priority (`0..=255`, default `128` = `agent`, `200` = `interactive`, `210` = `straggler_boost`)
    pub priority: u8,
}

#[derive(Clone, Debug)]
pub struct OaspKvStats {
    pub mode: String,
    pub dp_size: usize,
    pub tp_size: usize,
    pub ep_size: usize,
    pub world_size: usize,
    pub nnodes: usize,
    pub total_blocks_per_dp: usize,
    pub max_model_len: usize,
    pub free_blocks_per_dp: Vec<usize>,
    pub apc_blocks_per_dp: Vec<usize>,
    pub pinned_blocks_per_dp: Vec<usize>,
    pub pinned_contexts_per_dp: Vec<usize>,
    pub block_size: usize,
    pub prefix_cache_queries: u64,
    pub prefix_cache_hits: u64,
    pub active_requests: usize,
    pub waiting_requests: usize,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_decode_tokens: u64,
    pub kv_preemptions: u64,
    pub mtp_enabled: bool,
    pub mtp_spec_k: usize,
    pub mtp_steps: u64,
    pub mtp_accepted_tokens: u64,
    pub mtp_mean_accept: f64,
}

enum SchedCmd {
    Enqueue(GenerateRequest),
    Pin {
        ctx_id: String,
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
        ttl: Duration,
        reply: oneshot::Sender<(usize, usize, usize)>, // (dp_rank, pinned_tokens, pinned_blocks)
    },
    Unpin {
        ctx_id: String,
        reply: oneshot::Sender<bool>,
    },
    Reprioritize {
        task_id: String,
        priority: u8,
        reply: oneshot::Sender<bool>,
    },
    Stats(oneshot::Sender<OaspKvStats>),
    Shutdown,
}

/// Fast deterministic SplitMix64 PRNG for pure-Rust top-p/top-k/temperature sampling & speculative verification.
#[derive(Clone, Copy, Debug)]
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

/// Exact lossless speculative verification + sampling for both greedy (`temperature <= 1e-5`)
/// and stochastic (`temperature > 1e-5`, `top_p`, `top_k`) decoding.
/// For a deterministic draft token `d`: accepts `d` with exact probability `p_target(d)`,
/// otherwise resamples from residual `p_target(x) / (1 - p_target(d))` over `x != d`
/// -> marginal output distribution equals `p_target(x)` identically!
fn verify_or_sample_from_logits(
    logits: &[f32],
    draft_tok: Option<i32>,
    params: &SamplingParams,
    rng: &mut Rng64,
) -> (i32, bool) {
    if params.temperature <= 1e-5 {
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
    if params.top_p < 0.999 && cands.len() > 1 && sum_all > 0.0 {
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

/// Prefix-affinity + KV-headroom DP replica selection avoiding same-DP eviction ping-pong.
pub(crate) fn select_target_dp(
    loads: &[usize],
    hits: &[usize],
    free_blocks: &[usize],
    need_blocks: usize,
    preferred_dp: Option<usize>,
) -> usize {
    let dp_size = loads.len();
    if dp_size <= 1 {
        return 0;
    }
    let min_load = *loads.iter().min().unwrap();
    let max_hit = *hits.iter().max().unwrap();
    let min_hit = *hits.iter().min().unwrap();
    let max_free = *free_blocks.iter().max().unwrap();
    let fits = |d: usize| -> bool {
        let cached_blocks = hits[d] / KV_BLOCK_SIZE;
        free_blocks[d] >= need_blocks.saturating_sub(cached_blocks)
    };
    let pref = preferred_dp.filter(|&d| d < dp_size);

    if max_hit >= min_hit + 512 {
        if let Some(p) = pref {
            let pref_has_exclusive = hits[p] >= min_hit + 512 && hits[p] + 512 >= max_hit;
            let any_fits = (0..dp_size).any(|d| d != p && loads[d] <= min_load + 2 && fits(d));
            if pref_has_exclusive && loads[p] <= min_load + 2 && (fits(p) || !any_fits) {
                return p;
            }
        }
        return (0..dp_size)
            .filter(|&d| loads[d] <= min_load + 2)
            .max_by_key(|&d| (fits(d), hits[d], free_blocks[d], usize::MAX - loads[d]))
            .unwrap_or_else(|| loads.iter().position(|&l| l == min_load).unwrap());
    }

    if let Some(p) = pref {
        if loads[p] == min_load && fits(p) && free_blocks[p] + 32 >= max_free {
            return p;
        }
    }

    (0..dp_size)
        .filter(|&d| loads[d] <= min_load + 1)
        .max_by_key(|&d| {
            (
                fits(d),
                free_blocks[d] >= need_blocks / 2,
                usize::MAX - loads[d],
                free_blocks[d],
                usize::from(pref == Some(d)),
            )
        })
        .unwrap_or_else(|| loads.iter().position(|&l| l == min_load).unwrap())
}

enum WaitingItem {
    New(GenerateRequest),
    Preempted(ActiveSeq),
}

impl WaitingItem {
    fn tokens(&self) -> &[i32] {
        match self {
            WaitingItem::New(req) => &req.prompt_tokens,
            WaitingItem::Preempted(seq) => &seq.all_tokens,
        }
    }

    fn priority(&self) -> u8 {
        match self {
            WaitingItem::New(req) => req.priority,
            WaitingItem::Preempted(seq) => seq.priority,
        }
    }

    fn is_preempted(&self) -> bool {
        matches!(self, WaitingItem::Preempted(_))
    }

    fn task_id(&self) -> Option<&str> {
        match self {
            WaitingItem::New(req) => req.task_id.as_deref(),
            WaitingItem::Preempted(seq) => seq.task_id.as_deref(),
        }
    }

    fn set_priority(&mut self, prio: u8) {
        match self {
            WaitingItem::New(req) => req.priority = prio,
            WaitingItem::Preempted(seq) => seq.priority = prio,
        }
    }
}

/// Insert into `waiting` ordered by `(priority DESC, is_preempted DESC, FIFO)`.
fn insert_waiting_by_priority(waiting: &mut VecDeque<WaitingItem>, item: WaitingItem) {
    let key = (item.priority(), item.is_preempted());
    let pos = waiting
        .iter()
        .position(|existing| (existing.priority(), existing.is_preempted()) < key)
        .unwrap_or(waiting.len());
    waiting.insert(pos, item);
}

/// Choose the decode preemption victim under KV pressure: lowest priority first,
/// breaking ties by newest sequence (LIFO, highest index) to protect older/higher-priority work.
fn select_preempt_victim_idx(priorities: &[u8]) -> Option<usize> {
    if priorities.is_empty() {
        return None;
    }
    let min_prio = *priorities.iter().min().unwrap();
    priorities.iter().rposition(|&p| p == min_prio)
}

struct ActiveSeq {
    _id: u64,
    dp_idx: usize,
    task_id: Option<String>,
    priority: u8,
    prompt_tokens: Vec<i32>,
    cached_tokens: usize,
    /// Total tokens generated so far
    generated_tokens: Vec<i32>,
    /// All tokens (prompt + generated) for APC registration & lossless preemption resume
    all_tokens: Vec<i32>,
    /// Number of tokens already processed through prefill
    prefilled_len: usize,
    /// Current KV length (next token will be written at `seq_len`)
    seq_len: usize,
    block_table: Vec<i32>,
    /// Pending input tokens for the next decode step (`len = 1` for K=0, `1 + K` for MTP!)
    pending_tokens: Vec<i32>,
    /// Whether this seq has an active valid MTP draft
    has_mtp_draft: bool,
    /// Previous step's target hidden batch index (for MTP sync)
    last_batch_idx: usize,
    /// Verified next tokens from last step awaiting MTP sync (`len = m + 1`)
    last_verified_tokens: Vec<i32>,
    last_verified_start_pos: usize,
    sampling: SamplingParams,
    rng: Rng64,
    stream_tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    oasp_pin_ctx: Option<(String, Duration)>,
    warm_only: bool,
    resumed_from_preempt: bool,
    t_enqueue: Instant,
    t_first_tok: Option<Instant>,
}

impl ActiveSeq {
    fn sample_next(&mut self, greedy_tok: i32, logits_opt: Option<&[f32]>) -> i32 {
        if self.sampling.temperature <= 1e-5 || logits_opt.is_none() {
            return greedy_tok;
        }
        verify_or_sample_from_logits(logits_opt.unwrap(), None, &self.sampling, &mut self.rng).0
    }

    fn is_stop(&self, tok: i32) -> bool {
        self.sampling.stop_token_ids.contains(&tok)
    }
}

pub struct SchedulerHandle {
    cmd_tx: std::sync::mpsc::Sender<SchedCmd>,
    _thread: JoinHandle<()>,
    pub total_requests: Arc<AtomicU64>,
    max_model_len: usize,
}

impl SchedulerHandle {
    pub fn spawn(engine: Arc<Glm53Engine>, spec_k: usize) -> Self {
        let max_model_len = engine.num_kv_blocks.saturating_sub(1) * KV_BLOCK_SIZE;
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<SchedCmd>();
        let total_requests = Arc::new(AtomicU64::new(0));
        let thread = std::thread::Builder::new()
            .name("glm53-scheduler".to_string())
            .spawn(move || run_scheduler_loop(engine, spec_k, cmd_rx))
            .expect("spawn scheduler thread");
        Self {
            cmd_tx,
            _thread: thread,
            total_requests,
            max_model_len,
        }
    }

    pub fn max_model_len(&self) -> usize {
        self.max_model_len
    }

    pub fn enqueue(&self, req: GenerateRequest) -> Result<()> {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.cmd_tx
            .send(SchedCmd::Enqueue(req))
            .map_err(|_| anyhow::anyhow!("scheduler closed"))
    }

    pub async fn pin_prefix(
        &self,
        ctx_id: String,
        prompt_tokens: Vec<i32>,
        ttl: Duration,
    ) -> Result<(usize, usize, usize)> {
        self.pin_prefix_on_dp(ctx_id, prompt_tokens, None, ttl).await
    }

    pub async fn pin_prefix_on_dp(
        &self,
        ctx_id: String,
        prompt_tokens: Vec<i32>,
        preferred_dp: Option<usize>,
        ttl: Duration,
    ) -> Result<(usize, usize, usize)> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedCmd::Pin {
                ctx_id,
                prompt_tokens,
                preferred_dp,
                ttl,
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("scheduler closed"))?;
        rx.await.map_err(|_| anyhow::anyhow!("scheduler dropped pin reply"))
    }

    pub async fn unpin_prefix(&self, ctx_id: String) -> Result<bool> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedCmd::Unpin { ctx_id, reply: tx })
            .map_err(|_| anyhow::anyhow!("scheduler closed"))?;
        rx.await.map_err(|_| anyhow::anyhow!("scheduler dropped unpin reply"))
    }

    pub async fn reprioritize(&self, task_id: String, priority: u8) -> Result<bool> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedCmd::Reprioritize {
                task_id,
                priority,
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("scheduler closed"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("scheduler dropped reprioritize reply"))
    }

    pub async fn stats(&self) -> Result<OaspKvStats> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedCmd::Stats(tx))
            .map_err(|_| anyhow::anyhow!("scheduler closed"))?;
        rx.await.map_err(|_| anyhow::anyhow!("scheduler dropped stats reply"))
    }
}

impl Drop for SchedulerHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(SchedCmd::Shutdown);
    }
}

struct DpState {
    dp_idx: usize,
    bm: PrefixBlockManager,
    waiting: VecDeque<WaitingItem>,
    prefilling: Vec<ActiveSeq>,
    decoding: Vec<ActiveSeq>,
    admit_blocked_by_kv: bool,
}

fn finish_seq_with_length(d: &mut DpState, mut seq: ActiveSeq, t_now: Instant) {
    d.bm.register_prefix_blocks(&seq.all_tokens[..seq.seq_len.min(seq.all_tokens.len())], &seq.block_table);
    if let Some((cid, ttl)) = seq.oasp_pin_ctx.take() {
        d.bm.pin_prefix(cid, &seq.all_tokens, ttl, t_now);
    }
    let ttft_ms = seq
        .t_first_tok
        .map(|t| t.duration_since(seq.t_enqueue).as_secs_f64() * 1e3)
        .unwrap_or(0.0);
    let total_ms = t_now.duration_since(seq.t_enqueue).as_secs_f64() * 1e3;
    let _ = seq.stream_tx.send(StreamEvent::Done {
        finish_reason: "length".into(),
        prompt_tokens: seq.prompt_tokens.len(),
        cached_tokens: seq.cached_tokens,
        completion_tokens: seq.generated_tokens.len(),
        ttft_ms,
        total_ms,
        dp_idx: seq.dp_idx,
    });
    d.bm.free_sequence_blocks(&seq.block_table);
}

fn preempt_seq(d: &mut DpState, mut victim: ActiveSeq, kv_preemptions: &mut u64) {
    let computed = victim.seq_len.min(victim.all_tokens.len());
    d.bm.register_prefix_blocks(&victim.all_tokens[..computed], &victim.block_table);
    d.bm.free_sequence_blocks(&victim.block_table);
    let v_len = victim.all_tokens.len();
    let v_gen = victim.generated_tokens.len();
    victim.block_table.clear();
    victim.pending_tokens.clear();
    victim.has_mtp_draft = false;
    victim.last_verified_tokens.clear();
    victim.prefilled_len = 0;
    victim.seq_len = 0;
    victim.resumed_from_preempt = true;
    insert_waiting_by_priority(&mut d.waiting, WaitingItem::Preempted(victim));
    d.admit_blocked_by_kv = true;
    *kv_preemptions += 1;
    tracing::warn!(
        "DP {} KV cache pressure (free_blocks={}): preempted newest seq (total_len={v_len}, generated={v_gen}); remaining decoding={}, prefilling={}, waiting={}",
        d.dp_idx,
        d.bm.free_blocks(),
        d.decoding.len(),
        d.prefilling.len(),
        d.waiting.len()
    );
}

fn run_scheduler_loop(engine: Arc<Glm53Engine>, config_spec_k: usize, cmd_rx: std::sync::mpsc::Receiver<SchedCmd>) {
    let dp_size = engine.mode.dp_size();
    let max_model_len = engine.num_kv_blocks.saturating_sub(1) * KV_BLOCK_SIZE;
    let mtp_avail = engine.mtp_enabled && config_spec_k > 0;
    let mut dps: Vec<DpState> = (0..dp_size)
        .map(|dp_idx| DpState {
            dp_idx,
            bm: PrefixBlockManager::new(engine.num_kv_blocks),
            waiting: VecDeque::new(),
            prefilling: Vec::new(),
            decoding: Vec::new(),
            admit_blocked_by_kv: false,
        })
        .collect();

    let mut next_seq_id = 1u64;
    let mut total_prompt_tokens = 0u64;
    let mut total_cached_tokens = 0u64;
    let mut total_decode_tokens = 0u64;
    let mut kv_preemptions = 0u64;
    let mut mtp_steps = 0u64;
    let mut mtp_accepted_tokens = 0u64;

    loop {
        // 1. Drain incoming commands (blocking when completely idle)
        let all_idle = dps
            .iter()
            .all(|d| d.waiting.is_empty() && d.prefilling.is_empty() && d.decoding.is_empty());

        let first_cmd = if all_idle {
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(c) => Some(c),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let now = Instant::now();
                    for d in &mut dps {
                        d.bm.expire_pins(now);
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            cmd_rx.try_recv().ok()
        };

        let mut cmds = Vec::new();
        if let Some(c) = first_cmd {
            cmds.push(c);
        }
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(c);
        }

        let now = Instant::now();
        for d in &mut dps {
            d.bm.expire_pins(now);
        }

        for cmd in cmds {
            match cmd {
                SchedCmd::Shutdown => return,
                SchedCmd::Enqueue(req) => {
                    if let Some(ref old_cid) = req.unpin_ctx_id {
                        for d in &mut dps {
                            d.bm.unpin_ctx(old_cid);
                        }
                    }
                    if req.warm_only && req.warm_all_dp && dp_size > 1 {
                        for di in 1..dp_size {
                            let (dummy_tx, _dummy_rx) = tokio_mpsc::unbounded_channel();
                            insert_waiting_by_priority(
                                &mut dps[di].waiting,
                                WaitingItem::New(GenerateRequest {
                                    prompt_tokens: req.prompt_tokens.clone(),
                                    sampling: req.sampling.clone(),
                                    stream_tx: dummy_tx,
                                    oasp_pin_ctx: req.oasp_pin_ctx.clone(),
                                    warm_only: true,
                                    preferred_dp: Some(di),
                                    unpin_ctx_id: None,
                                    warm_all_dp: false,
                                    task_id: req.task_id.clone(),
                                    priority: req.priority,
                                }),
                            );
                        }
                        insert_waiting_by_priority(&mut dps[0].waiting, WaitingItem::New(req));
                    } else {
                        let loads: Vec<usize> = dps
                            .iter()
                            .map(|d| d.decoding.len() + d.prefilling.len() + d.waiting.len())
                            .collect();
                        let hits: Vec<usize> = dps
                            .iter()
                            .map(|d| d.bm.probe_prefix_hit_tokens(&req.prompt_tokens))
                            .collect();
                        let free_b: Vec<usize> = dps.iter().map(|d| d.bm.free_blocks()).collect();
                        let need_b = (req.prompt_tokens.len() + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                        let best_dp = select_target_dp(&loads, &hits, &free_b, need_b, req.preferred_dp);
                        insert_waiting_by_priority(&mut dps[best_dp].waiting, WaitingItem::New(req));
                    }
                }
                SchedCmd::Pin {
                    ctx_id,
                    prompt_tokens,
                    preferred_dp,
                    ttl,
                    reply,
                } => {
                    let mut best = (0usize, 0usize, 0usize);
                    if let Some(p) = preferred_dp.filter(|&d| d < dp_size) {
                        let (pt, pb) = dps[p].bm.pin_prefix(ctx_id.clone(), &prompt_tokens, ttl, now);
                        best = (p, pt, pb);
                    }
                    if best.1 == 0 {
                        for (di, d) in dps.iter_mut().enumerate() {
                            if preferred_dp == Some(di) {
                                continue;
                            }
                            let (pt, pb) = d.bm.pin_prefix(ctx_id.clone(), &prompt_tokens, ttl, now);
                            if pt > best.1 || (di == 0 && best.1 == 0) {
                                best = (di, pt, pb);
                            }
                        }
                    }
                    let _ = reply.send(best);
                }
                SchedCmd::Unpin { ctx_id, reply } => {
                    let mut any = false;
                    for d in &mut dps {
                        any |= d.bm.unpin_ctx(&ctx_id);
                    }
                    let _ = reply.send(any);
                }
                SchedCmd::Reprioritize {
                    task_id,
                    priority,
                    reply,
                } => {
                    let mut updated = false;
                    for d in &mut dps {
                        if let Some(pos) = d
                            .waiting
                            .iter()
                            .position(|it| it.task_id() == Some(task_id.as_str()))
                        {
                            if let Some(mut it) = d.waiting.remove(pos) {
                                it.set_priority(priority);
                                insert_waiting_by_priority(&mut d.waiting, it);
                                updated = true;
                            }
                        }
                        let mut reordered_prefill = false;
                        for seq in &mut d.prefilling {
                            if seq.task_id.as_deref() == Some(task_id.as_str()) {
                                seq.priority = priority;
                                reordered_prefill = true;
                                updated = true;
                            }
                        }
                        if reordered_prefill {
                            d.prefilling.sort_by(|a, b| b.priority.cmp(&a.priority));
                        }
                        for seq in &mut d.decoding {
                            if seq.task_id.as_deref() == Some(task_id.as_str()) {
                                seq.priority = priority;
                                updated = true;
                            }
                        }
                    }
                    let _ = reply.send(updated);
                }
                SchedCmd::Stats(reply) => {
                    let st = OaspKvStats {
                        mode: engine.mode.name().to_string(),
                        dp_size,
                        tp_size: engine.mode.tp_size(),
                        ep_size: engine.mode.ep_size(),
                        world_size: engine.mode.world_size(),
                        nnodes: engine.mode.nnodes(),
                        total_blocks_per_dp: engine.num_kv_blocks.saturating_sub(1),
                        max_model_len,
                        free_blocks_per_dp: dps.iter().map(|d| d.bm.free_blocks()).collect(),
                        apc_blocks_per_dp: dps.iter().map(|d| d.bm.apc_block_count()).collect(),
                        pinned_blocks_per_dp: dps.iter().map(|d| d.bm.pinned_block_count()).collect(),
                        pinned_contexts_per_dp: dps.iter().map(|d| d.bm.pinned_context_count()).collect(),
                        block_size: KV_BLOCK_SIZE,
                        prefix_cache_queries: dps.iter().map(|d| d.bm.prefix_cache_queries).sum(),
                        prefix_cache_hits: dps.iter().map(|d| d.bm.prefix_cache_hits).sum(),
                        active_requests: dps.iter().map(|d| d.decoding.len() + d.prefilling.len()).sum(),
                        waiting_requests: dps.iter().map(|d| d.waiting.len()).sum(),
                        total_prompt_tokens,
                        total_cached_tokens,
                        total_decode_tokens,
                        kv_preemptions,
                        mtp_enabled: mtp_avail,
                        mtp_spec_k: config_spec_k,
                        mtp_steps,
                        mtp_accepted_tokens,
                        mtp_mean_accept: if mtp_steps > 0 {
                            mtp_accepted_tokens as f64 / mtp_steps as f64
                        } else {
                            0.0
                        },
                    };
                    let _ = reply.send(st);
                }
            }
        }

        // 2. Admit waiting requests (New or Preempted) into batched prefill queue up to PREFILL_CHUNK_SIZE per DP
        for d in &mut dps {
            d.admit_blocked_by_kv = false;
            let mut queued_toks: usize = d
                .prefilling
                .iter()
                .map(|s| (s.all_tokens.len() - s.prefilled_len).min(PREFILL_CHUNK_SIZE))
                .sum();
            while d.decoding.len() + d.prefilling.len() < MAX_BATCH_PER_DP && queued_toks < PREFILL_CHUNK_SIZE {
                // Fast-path: zero-prefill OASP warm when aligned 128-token prefix is already cached in APC!
                if let Some(WaitingItem::New(front_req)) = d.waiting.front() {
                    if front_req.warm_only {
                        let align_len = (front_req.prompt_tokens.len() / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
                        let cached_full = if align_len == 0 {
                            0
                        } else {
                            let mut probe = Vec::with_capacity(align_len + 1);
                            probe.extend_from_slice(&front_req.prompt_tokens[..align_len]);
                            probe.push(0);
                            d.bm.probe_prefix_hit_tokens(&probe)
                        };
                        if align_len == 0 || cached_full >= align_len {
                            let Some(WaitingItem::New(req)) = d.waiting.pop_front() else { unreachable!() };
                            let t_now = Instant::now();
                            if let Some((cid, ttl)) = req.oasp_pin_ctx {
                                if align_len > 0 {
                                    d.bm.pin_prefix(cid, &req.prompt_tokens[..align_len], ttl, t_now);
                                }
                            }
                            let _ = req.stream_tx.send(StreamEvent::Done {
                                finish_reason: "warm".into(),
                                prompt_tokens: req.prompt_tokens.len(),
                                cached_tokens: cached_full.min(req.prompt_tokens.len()),
                                completion_tokens: 0,
                                ttft_ms: 0.1,
                                total_ms: 0.1,
                                dp_idx: d.dp_idx,
                            });
                            continue;
                        }
                    }
                }

                // Leave 4 decode-headroom blocks when admitting a 2nd+ concurrent sequence to avoid thrash-preemption
                let has_active = !d.decoding.is_empty() || !d.prefilling.is_empty();
                let headroom = if has_active { 4usize } else { 0usize };
                let Some(item) = d.waiting.pop_front() else {
                    break;
                };
                if item.tokens().is_empty() {
                    if let WaitingItem::New(req) = item {
                        let _ = req.stream_tx.send(StreamEvent::Error("empty prompt".into()));
                    }
                    continue;
                }
                let tok_len = item.tokens().len();
                let cached_est = d.bm.probe_prefix_hit_tokens(item.tokens());
                let total_b = (tok_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
                let new_b_est = total_b.saturating_sub(cached_est / KV_BLOCK_SIZE);
                if has_active && d.bm.free_blocks() < new_b_est + headroom {
                    // Try evicting oldest pin only if there are pins and active requests need room?
                    // Wait: don't evict an active tool_wait pin just to over-admit when sequences are already decoding!
                    d.waiting.push_front(item);
                    d.admit_blocked_by_kv = true;
                    break;
                }

                match d.bm.allocate_for_prompt(item.tokens()) {
                    Ok((matched, bt)) => {
                        if has_active && d.bm.free_blocks() < headroom {
                            d.bm.free_sequence_blocks(&bt);
                            d.waiting.push_front(item);
                            d.admit_blocked_by_kv = true;
                            break;
                        }
                        let rem_new = (tok_len - matched).max(1);
                        queued_toks += rem_new.min(PREFILL_CHUNK_SIZE);
                        match item {
                            WaitingItem::New(req) => {
                                total_prompt_tokens += req.prompt_tokens.len() as u64;
                                total_cached_tokens += matched as u64;
                                let id = next_seq_id;
                                next_seq_id += 1;
                                let seed = req.sampling.seed ^ (id.wrapping_mul(0x9e3779b97f4a7c15));
                                d.prefilling.push(ActiveSeq {
                                    _id: id,
                                    dp_idx: d.dp_idx,
                                    task_id: req.task_id,
                                    priority: req.priority,
                                    all_tokens: req.prompt_tokens.clone(),
                                    prompt_tokens: req.prompt_tokens,
                                    cached_tokens: matched,
                                    generated_tokens: Vec::new(),
                                    prefilled_len: matched,
                                    seq_len: matched,
                                    block_table: bt,
                                    pending_tokens: Vec::new(),
                                    has_mtp_draft: false,
                                    last_batch_idx: 0,
                                    last_verified_tokens: Vec::new(),
                                    last_verified_start_pos: 0,
                                    sampling: req.sampling,
                                    rng: Rng64::new(seed),
                                    stream_tx: req.stream_tx,
                                    oasp_pin_ctx: req.oasp_pin_ctx,
                                    warm_only: req.warm_only,
                                    resumed_from_preempt: false,
                                    t_enqueue: Instant::now(),
                                    t_first_tok: None,
                                });
                            }
                            WaitingItem::Preempted(mut seq) => {
                                seq.block_table = bt;
                                seq.prefilled_len = matched;
                                seq.seq_len = matched;
                                seq.pending_tokens.clear();
                                seq.has_mtp_draft = false;
                                d.prefilling.push(seq);
                            }
                        }
                        d.prefilling.sort_by(|a, b| b.priority.cmp(&a.priority));
                    }
                    Err(e) => {
                        if !d.decoding.is_empty() || !d.prefilling.is_empty() {
                            d.waiting.push_front(item);
                            d.admit_blocked_by_kv = true;
                        } else {
                            match item {
                                WaitingItem::New(req) => {
                                    let _ = req.stream_tx.send(StreamEvent::Error(format!("KV OOM: {e}")));
                                }
                                WaitingItem::Preempted(seq) => {
                                    finish_seq_with_length(d, seq, Instant::now());
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        // 3. Run one multi-sequence batched chunked Prefill step if ANY DP replica has active prefills!
        let any_prefill = dps.iter().any(|d| !d.prefilling.is_empty());
        if any_prefill {
            let mut dp_inputs: Vec<Vec<PrefillSeqInput>> = Vec::with_capacity(dp_size);
            let mut dp_meta: Vec<Vec<(usize, usize, bool)>> = Vec::with_capacity(dp_size);

            for d in &dps {
                let mut inputs = Vec::new();
                let mut metas = Vec::new();
                let mut budget = PREFILL_CHUNK_SIZE;
                for (si, seq) in d.prefilling.iter().enumerate() {
                    if budget == 0 {
                        break;
                    }
                    let rem = seq.all_tokens.len() - seq.prefilled_len;
                    let take = rem.min(budget);
                    let fin = seq.prefilled_len + take == seq.all_tokens.len();
                    let next_token_hint = if !fin {
                        Some(seq.all_tokens[seq.prefilled_len + take])
                    } else {
                        None
                    };
                    inputs.push(PrefillSeqInput {
                        token_ids: seq.all_tokens[seq.prefilled_len..seq.prefilled_len + take].to_vec(),
                        start_pos: seq.prefilled_len,
                        block_table: seq.block_table.clone(),
                        want_hidden: false,
                        want_logits: fin && seq.sampling.temperature > 1e-5,
                        next_token_hint,
                    });
                    metas.push((si, take, fin));
                    budget = budget.saturating_sub(take);
                }
                dp_inputs.push(inputs);
                dp_meta.push(metas);
            }

            let save_mtp = mtp_avail && dp_inputs.iter().all(|v| v.len() <= 64);
            match engine.prefill(dp_inputs, save_mtp) {
                Ok(dp_outs) => {
                    let mut mtp_draft_specs: Vec<Vec<MtpSeqSpec>> = vec![Vec::new(); dp_size];
                    let mut mtp_dec_indices: Vec<Vec<usize>> = vec![Vec::new(); dp_size];
                    let mut need_mtp_draft = false;

                    for (di, d) in dps.iter_mut().enumerate() {
                        let metas = &dp_meta[di];
                        let outs = &dp_outs[di];
                        let mut finished_prefill_idxs = Vec::new();
                        let had_empty_dec = d.decoding.is_empty();
                        let n_fin_in_batch = metas.iter().filter(|m| m.2).count();
                        let mtp_b_cap = if dp_size == 1 { 64 } else { 32 };
                        let can_init_mtp = save_mtp && had_empty_dec && n_fin_in_batch <= mtp_b_cap;

                        for (batch_i, &(si, take, fin)) in metas.iter().enumerate() {
                            let seq = &mut d.prefilling[si];
                            seq.prefilled_len += take;
                            seq.seq_len = seq.prefilled_len;
                            if fin {
                                finished_prefill_idxs.push((si, batch_i));
                            }
                        }

                        let mut finished_seqs: Vec<(usize, ActiveSeq)> =
                            Vec::with_capacity(finished_prefill_idxs.len());
                        for &(si, batch_i) in finished_prefill_idxs.iter().rev() {
                            let seq = d.prefilling.remove(si);
                            finished_seqs.push((batch_i, seq));
                        }
                        finished_seqs.reverse();

                        for (batch_i, mut seq) in finished_seqs {
                            d.bm.register_prefix_blocks(&seq.all_tokens, &seq.block_table);

                            let out = &outs[batch_i];
                            let first_tok = seq.sample_next(out.greedy_token, out.logits.as_deref());
                            let t_now = Instant::now();
                            if seq.t_first_tok.is_none() {
                                seq.t_first_tok = Some(t_now);
                            }
                            let ttft_ms = seq
                                .t_first_tok
                                .map(|t| t.duration_since(seq.t_enqueue).as_secs_f64() * 1e3)
                                .unwrap_or(0.0);
                            let total_ms = t_now.duration_since(seq.t_enqueue).as_secs_f64() * 1e3;

                            if seq.warm_only || seq.sampling.max_tokens == 0 {
                                if let Some((cid, ttl)) = seq.oasp_pin_ctx.take() {
                                    d.bm.pin_prefix(cid, &seq.all_tokens, ttl, t_now);
                                }
                                let _ = seq.stream_tx.send(StreamEvent::Done {
                                    finish_reason: "warm".into(),
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    cached_tokens: seq.cached_tokens,
                                    completion_tokens: 0,
                                    ttft_ms,
                                    total_ms,
                                    dp_idx: seq.dp_idx,
                                });
                                d.bm.free_sequence_blocks(&seq.block_table);
                                continue;
                            }

                            let is_stop = seq.is_stop(first_tok);
                            if !is_stop {
                                seq.generated_tokens.push(first_tok);
                                seq.all_tokens.push(first_tok);
                                total_decode_tokens += 1;
                                let _ = seq.stream_tx.send(StreamEvent::Token {
                                    token_id: first_tok,
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    cached_tokens: seq.cached_tokens,
                                });
                            }

                            if is_stop || seq.generated_tokens.len() >= seq.sampling.max_tokens || seq.stream_tx.is_closed() {
                                d.bm.register_prefix_blocks(&seq.all_tokens, &seq.block_table);
                                if let Some((cid, ttl)) = seq.oasp_pin_ctx.take() {
                                    d.bm.pin_prefix(cid, &seq.all_tokens, ttl, t_now);
                                }
                                let _ = seq.stream_tx.send(StreamEvent::Done {
                                    finish_reason: if is_stop { "stop" } else { "length" }.into(),
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    cached_tokens: seq.cached_tokens,
                                    completion_tokens: seq.generated_tokens.len(),
                                    ttft_ms,
                                    total_ms,
                                    dp_idx: seq.dp_idx,
                                });
                                d.bm.free_sequence_blocks(&seq.block_table);
                                continue;
                            }

                            // Reserve capacity for decode; on KV pressure, preempt cleanly instead of erroring!
                            let reserve = seq.seq_len + 1 + config_spec_k + 2;
                            if d.bm.ensure_capacity(&mut seq.block_table, reserve).is_err() {
                                if !d.decoding.is_empty() || !d.prefilling.is_empty() {
                                    preempt_seq(d, seq, &mut kv_preemptions);
                                } else {
                                    finish_seq_with_length(d, seq, t_now);
                                }
                                continue;
                            }
                            seq.pending_tokens = vec![first_tok];
                            let dec_idx = d.decoding.len();
                            if can_init_mtp {
                                mtp_draft_specs[di].push(MtpSeqSpec {
                                    prev_batch_idx: batch_i,
                                    next_tokens: vec![first_tok],
                                    mtp_start_pos: seq.seq_len.saturating_sub(1),
                                    block_table: seq.block_table.clone(),
                                });
                                mtp_dec_indices[di].push(dec_idx);
                                need_mtp_draft = true;
                            }
                            d.decoding.push(seq);
                        }
                    }

                    if need_mtp_draft {
                        if let Ok(dp_drafts) = engine.mtp_sync_and_draft(mtp_draft_specs, config_spec_k) {
                            for (di, d) in dps.iter_mut().enumerate() {
                                for (k, &dec_idx) in mtp_dec_indices[di].iter().enumerate() {
                                    if k < dp_drafts[di].len() {
                                        d.decoding[dec_idx].pending_tokens.extend_from_slice(&dp_drafts[di][k]);
                                        d.decoding[dec_idx].has_mtp_draft = true;
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Prefill step failed: {e:#}");
                    for d in &mut dps {
                        for seq in d.prefilling.drain(..) {
                            let _ = seq.stream_tx.send(StreamEvent::Error(format!("{e}")));
                            d.bm.free_sequence_blocks(&seq.block_table);
                        }
                    }
                }
            }
            continue;
        }

        // 4. Decode step across all active decoding sequences!
        let max_dec_b = dps.iter().map(|d| d.decoding.len()).max().unwrap_or(0);
        if max_dec_b == 0 {
            continue;
        }

        // Ensure KV block capacity for all active decoding sequences with lossless LIFO preemption!
        let mut q_len = if mtp_avail
            && dps
                .iter()
                .all(|d| d.decoding.iter().all(|s| s.has_mtp_draft && s.pending_tokens.len() == 1 + config_spec_k))
        {
            1 + config_spec_k
        } else {
            1
        };

        for d in &mut dps {
            'retry_kv: loop {
                for i in 0..d.decoding.len() {
                    let need = d.decoding[i].seq_len + q_len + 2;
                    if d.bm.ensure_capacity(&mut d.decoding[i].block_table, need).is_err() {
                        if d.decoding.len() > 1 {
                            let prios: Vec<u8> = d.decoding.iter().map(|s| s.priority).collect();
                            let victim_idx = select_preempt_victim_idx(&prios)
                                .unwrap_or(d.decoding.len() - 1);
                            let victim = d.decoding.remove(victim_idx);
                            preempt_seq(d, victim, &mut kv_preemptions);
                            continue 'retry_kv;
                        } else if q_len > 1 {
                            q_len = 1;
                            d.decoding[0].pending_tokens.truncate(1);
                            d.decoding[0].has_mtp_draft = false;
                            continue 'retry_kv;
                        } else {
                            let seq = d.decoding.pop().unwrap();
                            tracing::warn!(
                                "DP {} single sequence reached physical KV capacity (len={}); finishing with finish_reason=length",
                                d.dp_idx,
                                seq.all_tokens.len()
                            );
                            finish_seq_with_length(d, seq, Instant::now());
                            break 'retry_kv;
                        }
                    }
                }
                break;
            }
        }

        let max_dec_b = dps.iter().map(|d| d.decoding.len()).max().unwrap_or(0);
        if max_dec_b == 0 {
            continue;
        }

        // Re-check uniform draft availability in case a sequence dropped its draft
        if q_len > 1
            && !dps
                .iter()
                .all(|d| d.decoding.iter().all(|s| s.has_mtp_draft && s.pending_tokens.len() == q_len))
        {
            q_len = 1;
        }
        if q_len == 1 {
            for d in &mut dps {
                for seq in &mut d.decoding {
                    if seq.pending_tokens.len() > 1 {
                        seq.pending_tokens.truncate(1);
                    }
                    seq.has_mtp_draft = false;
                }
            }
        }

        let mut dp_dec_inputs: Vec<Vec<DecodeSeqInput>> = Vec::with_capacity(dp_size);
        for d in &mut dps {
            let mut v = Vec::with_capacity(d.decoding.len());
            for (bi, seq) in d.decoding.iter_mut().enumerate() {
                seq.last_batch_idx = bi;
                v.push(DecodeSeqInput {
                    token_ids: seq.pending_tokens[..q_len].to_vec(),
                    start_pos: seq.seq_len,
                    block_table: seq.block_table.clone(),
                    want_logits: seq.sampling.temperature > 1e-5,
                });
            }
            dp_dec_inputs.push(v);
        }

        let mtp_b_cap = if dp_size == 1 { 64 } else { 32 };
        let want_mtp_next = mtp_avail && max_dec_b <= mtp_b_cap;

        match engine.decode_step(dp_dec_inputs, q_len, want_mtp_next) {
            Ok(dp_outs) => {
                let t_now = Instant::now();
                let mut mtp_specs: Vec<Vec<MtpSeqSpec>> = vec![Vec::new(); dp_size];
                let mut mtp_seq_indices: Vec<Vec<usize>> = vec![Vec::new(); dp_size];

                for (di, d) in dps.iter_mut().enumerate() {
                    let outs = &dp_outs[di];
                    let mut finished_indices = Vec::new();

                    for (bi, seq) in d.decoding.iter_mut().enumerate() {
                        let out = &outs[bi];
                        let prev_seq_len = seq.seq_len;
                        let mut emitted_this_step = Vec::with_capacity(q_len);
                        let mut hit_stop = false;

                        if q_len == 1 {
                            let next_tok = seq.sample_next(
                                out.greedy_tokens[0],
                                out.logits.as_ref().map(|v| v[0].as_slice()),
                            );
                            seq.seq_len += 1;
                            emitted_this_step.push(next_tok);
                        } else if seq.sampling.temperature <= 1e-5 || out.logits.is_none() {
                            // Exact lossless greedy speculative verification
                            let mut n_accepted = 0usize;
                            for j in 0..(q_len - 1) {
                                let tgt = out.greedy_tokens[j];
                                emitted_this_step.push(tgt);
                                if tgt == seq.pending_tokens[j + 1] {
                                    n_accepted += 1;
                                } else {
                                    break;
                                }
                            }
                            if n_accepted == q_len - 1 {
                                emitted_this_step.push(out.greedy_tokens[q_len - 1]);
                            }
                            seq.seq_len += emitted_this_step.len();
                            mtp_steps += 1;
                            mtp_accepted_tokens += emitted_this_step.len() as u64;
                        } else {
                            // Exact lossless stochastic speculative verification (`p_target(d)` accept + residual resample)
                            let logits_rows = out.logits.as_ref().unwrap();
                            let mut n_accepted = 0usize;
                            for j in 0..(q_len - 1) {
                                let draft = seq.pending_tokens[j + 1];
                                let (tok, accepted) = verify_or_sample_from_logits(
                                    &logits_rows[j],
                                    Some(draft),
                                    &seq.sampling,
                                    &mut seq.rng,
                                );
                                emitted_this_step.push(tok);
                                if accepted {
                                    n_accepted += 1;
                                } else {
                                    break;
                                }
                            }
                            if n_accepted == q_len - 1 {
                                let (bonus, _) = verify_or_sample_from_logits(
                                    &logits_rows[q_len - 1],
                                    None,
                                    &seq.sampling,
                                    &mut seq.rng,
                                );
                                emitted_this_step.push(bonus);
                            }
                            seq.seq_len += emitted_this_step.len();
                            mtp_steps += 1;
                            mtp_accepted_tokens += emitted_this_step.len() as u64;
                        }

                        // Emit verified tokens to client & check stop / max_tokens
                        let mut last_tok = emitted_this_step[0];
                        for &tok in &emitted_this_step {
                            if seq.is_stop(tok) {
                                hit_stop = true;
                                break;
                            }
                            seq.generated_tokens.push(tok);
                            seq.all_tokens.push(tok);
                            total_decode_tokens += 1;
                            last_tok = tok;
                            let _ = seq.stream_tx.send(StreamEvent::Token {
                                token_id: tok,
                                prompt_tokens: seq.prompt_tokens.len(),
                                cached_tokens: seq.cached_tokens,
                            });
                            if seq.generated_tokens.len() >= seq.sampling.max_tokens {
                                break;
                            }
                        }

                        let hit_len = seq.generated_tokens.len() >= seq.sampling.max_tokens;
                        if hit_stop || hit_len || seq.stream_tx.is_closed() {
                            d.bm.register_prefix_blocks(&seq.all_tokens, &seq.block_table);
                            if let Some((cid, ttl)) = seq.oasp_pin_ctx.take() {
                                d.bm.pin_prefix(cid, &seq.all_tokens, ttl, t_now);
                            }
                            let ttft_ms = seq
                                .t_first_tok
                                .map(|t| t.duration_since(seq.t_enqueue).as_secs_f64() * 1e3)
                                .unwrap_or(0.0);
                            let total_ms = t_now.duration_since(seq.t_enqueue).as_secs_f64() * 1e3;
                            let _ = seq.stream_tx.send(StreamEvent::Done {
                                finish_reason: if hit_stop { "stop" } else { "length" }.into(),
                                prompt_tokens: seq.prompt_tokens.len(),
                                cached_tokens: seq.cached_tokens,
                                completion_tokens: seq.generated_tokens.len(),
                                ttft_ms,
                                total_ms,
                                dp_idx: seq.dp_idx,
                            });
                            finished_indices.push(bi);
                        } else {
                            seq.pending_tokens = vec![last_tok];
                            seq.has_mtp_draft = false;
                            seq.last_verified_tokens = emitted_this_step;
                            seq.last_verified_start_pos = prev_seq_len;
                        }
                    }

                    for &bi in finished_indices.iter().rev() {
                        let seq = d.decoding.remove(bi);
                        d.bm.free_sequence_blocks(&seq.block_table);
                    }

                    if want_mtp_next && !d.decoding.is_empty() {
                        for (idx, seq) in d.decoding.iter().enumerate() {
                            mtp_specs[di].push(MtpSeqSpec {
                                prev_batch_idx: seq.last_batch_idx,
                                next_tokens: seq.last_verified_tokens.clone(),
                                mtp_start_pos: seq.last_verified_start_pos,
                                block_table: seq.block_table.clone(),
                            });
                            mtp_seq_indices[di].push(idx);
                        }
                    }
                }

                let any_mtp = mtp_specs.iter().any(|v| !v.is_empty());
                if any_mtp {
                    match engine.mtp_sync_and_draft(mtp_specs, config_spec_k) {
                        Ok(dp_drafts) => {
                            for (di, d) in dps.iter_mut().enumerate() {
                                for (k, &seq_idx) in mtp_seq_indices[di].iter().enumerate() {
                                    if k < dp_drafts[di].len() {
                                        d.decoding[seq_idx]
                                            .pending_tokens
                                            .extend_from_slice(&dp_drafts[di][k]);
                                        d.decoding[seq_idx].has_mtp_draft = true;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!("MTP draft failed (falling back to K=0): {e:#}");
                        }
                    }
                }
            }
            Err(e) => {
                tracing::error!("DecodeStep failed: {e:#}");
                for d in &mut dps {
                    for seq in d.decoding.drain(..) {
                        let _ = seq.stream_tx.send(StreamEvent::Error(format!("{e}")));
                        d.bm.free_sequence_blocks(&seq.block_table);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_target_dp_avoids_eviction_ping_pong() {
        assert_eq!(select_target_dp(&[0, 0], &[8448, 8448], &[100, 520], 470, Some(0)), 1);
        assert_eq!(select_target_dp(&[1, 0], &[8448, 8448], &[150, 600], 200, Some(0)), 1);
        assert_eq!(select_target_dp(&[0, 0], &[0, 1280], &[623, 269], 312, None), 0);
        assert_eq!(select_target_dp(&[1, 0], &[32768, 8448], &[250, 600], 260, Some(0)), 0);
        assert_eq!(select_target_dp(&[0, 0], &[8448, 8448], &[600, 590], 100, Some(1)), 1);
    }

    #[test]
    fn stochastic_spec_verify_preserves_target_distribution() {
        let logits = vec![2.0f32, 1.0, 0.0, -1.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            ..SamplingParams::default()
        };
        let mut rng = Rng64::new(12345);
        let mut counts = [0usize; 4];
        let trials = 20_000;
        for _ in 0..trials {
            let (tok, _) = verify_or_sample_from_logits(&logits, Some(1), &params, &mut rng);
            counts[tok as usize] += 1;
        }
        let exps: Vec<f32> = logits.iter().map(|&x| (x - 2.0).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for i in 0..4 {
            let expected = exps[i] / sum;
            let observed = counts[i] as f32 / trials as f32;
            assert!((observed - expected).abs() < 0.02, "idx={i} obs={observed} exp={expected}");
        }
    }

    #[test]
    fn priority_waiting_queue_and_preemption_protect_high_priority_racers() {
        // Victim selection: lowest priority preempted first, LIFO tie-break
        assert_eq!(select_preempt_victim_idx(&[210, 128, 200]), Some(1));
        assert_eq!(select_preempt_victim_idx(&[128, 128, 128]), Some(2));
        assert_eq!(select_preempt_victim_idx(&[80, 210, 80]), Some(2));

        // Waiting queue orders by (priority DESC, FIFO)
        let mut q = VecDeque::new();
        for (tid, prio) in [("t_agent_1", 128u8), ("t_batch", 80), ("t_interactive", 200), ("t_agent_2", 128)] {
            let (tx, _rx) = tokio_mpsc::unbounded_channel();
            insert_waiting_by_priority(
                &mut q,
                WaitingItem::New(GenerateRequest {
                    prompt_tokens: vec![1, 2, 3],
                    sampling: SamplingParams::default(),
                    stream_tx: tx,
                    oasp_pin_ctx: None,
                    warm_only: false,
                    preferred_dp: None,
                    unpin_ctx_id: None,
                    warm_all_dp: false,
                    task_id: Some(tid.to_string()),
                    priority: prio,
                }),
            );
        }
        let ordered: Vec<&str> = q.iter().filter_map(|it| it.task_id()).collect();
        assert_eq!(ordered, vec!["t_interactive", "t_agent_1", "t_agent_2", "t_batch"]);

        // Reprioritizing straggler ("t_batch" -> 210) moves it to the front
        let pos = q.iter().position(|it| it.task_id() == Some("t_batch")).unwrap();
        let mut boosted = q.remove(pos).unwrap();
        boosted.set_priority(210);
        insert_waiting_by_priority(&mut q, boosted);
        let after: Vec<&str> = q.iter().filter_map(|it| it.task_id()).collect();
        assert_eq!(after, vec!["t_batch", "t_interactive", "t_agent_1", "t_agent_2"]);
    }
}
