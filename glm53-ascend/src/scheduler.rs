//! Continuous-batching scheduler for GLM-5.3 on 8× Ascend 910B1:
//! - Chunked prefill (`PREFILL_CHUNK = 1024`) supporting up to 128K-token prompts
//! - 128-token Automatic Prefix Caching (APC) + Native OASP HBM KV Pinning
//! - Prefix-affinity DP routing across `DP1` (`perf`) or `DP2` (`throughput`)
//! - Layer 78 recursive MTP speculative decoding (`K=0..3`) with exact lossless verification
//! - Greedy + temperature/top-p/top-k sampling + live telemetry (`MetricsSnapshot`)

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
            max_tokens: 1024,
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
    },
    Error(String),
}

pub struct GenerateRequest {
    pub prompt_tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub stream_tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    /// Optional OASP context ID to auto-pin after completion or warm-only (`max_tokens == 0`)
    pub oasp_pin_ctx: Option<(String, Duration)>,
    pub warm_only: bool,
}

#[derive(Clone, Debug)]
pub struct OaspKvStats {
    pub mode: String,
    pub dp_size: usize,
    pub total_blocks_per_dp: usize,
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
        ttl: Duration,
        reply: oneshot::Sender<(usize, usize, usize)>, // (dp_rank, pinned_tokens, pinned_blocks)
    },
    Unpin {
        ctx_id: String,
        reply: oneshot::Sender<bool>,
    },
    Stats(oneshot::Sender<OaspKvStats>),
    Shutdown,
}

struct ActiveSeq {
    _id: u64,
    prompt_tokens: Vec<i32>,
    cached_tokens: usize,
    /// Total tokens generated so far
    generated_tokens: Vec<i32>,
    /// All tokens (prompt + generated) for APC registration on finish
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
    rng_state: u64,
    stream_tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    oasp_pin_ctx: Option<(String, Duration)>,
    warm_only: bool,
    t_enqueue: Instant,
    t_first_tok: Option<Instant>,
}

impl ActiveSeq {
    fn sample_next(&mut self, greedy_tok: i32, logits_opt: Option<&[f32]>) -> i32 {
        if self.sampling.temperature <= 1e-5 || logits_opt.is_none() {
            return greedy_tok;
        }
        let logits = logits_opt.unwrap();
        let inv_t = 1.0 / self.sampling.temperature;
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, ((l - max_l) * inv_t).exp()))
            .collect();
        if self.sampling.top_k > 0 && self.sampling.top_k < probs.len() {
            probs.select_nth_unstable_by(self.sampling.top_k, |a, b| b.1.total_cmp(&a.1));
            probs.truncate(self.sampling.top_k);
        }
        if self.sampling.top_p < 0.999 {
            probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let sum_all: f32 = probs.iter().map(|p| p.1).sum();
            let cutoff = sum_all * self.sampling.top_p;
            let mut acc = 0.0f32;
            let mut keep = 1usize;
            for (idx, (_, p)) in probs.iter().enumerate() {
                acc += *p;
                keep = idx + 1;
                if acc >= cutoff {
                    break;
                }
            }
            probs.truncate(keep);
        }
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (((self.rng_state >> 11) as f64) / ((1u64 << 53) as f64)) as f32 * sum;
        let mut acc = 0.0f32;
        for &(tok, p) in &probs {
            acc += p;
            if acc >= u {
                return tok as i32;
            }
        }
        probs.last().map(|p| p.0 as i32).unwrap_or(greedy_tok)
    }

    fn is_stop(&self, tok: i32) -> bool {
        self.sampling.stop_token_ids.contains(&tok)
    }
}

pub struct SchedulerHandle {
    cmd_tx: std::sync::mpsc::Sender<SchedCmd>,
    _thread: JoinHandle<()>,
    pub total_requests: Arc<AtomicU64>,
}

impl SchedulerHandle {
    pub fn spawn(engine: Arc<Glm53Engine>, spec_k: usize) -> Self {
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
        }
    }

    pub fn enqueue(&self, req: GenerateRequest) -> Result<()> {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.cmd_tx
            .send(SchedCmd::Enqueue(req))
            .map_err(|_| anyhow::anyhow!("scheduler closed"))
    }

    pub async fn pin_prefix(&self, ctx_id: String, prompt_tokens: Vec<i32>, ttl: Duration) -> Result<(usize, usize, usize)> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedCmd::Pin {
                ctx_id,
                prompt_tokens,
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
    bm: PrefixBlockManager,
    waiting: VecDeque<GenerateRequest>,
    prefilling: Vec<ActiveSeq>,
    decoding: Vec<ActiveSeq>,
}

fn run_scheduler_loop(engine: Arc<Glm53Engine>, config_spec_k: usize, cmd_rx: std::sync::mpsc::Receiver<SchedCmd>) {
    let dp_size = engine.mode.dp_size();
    let mtp_avail = engine.mtp_enabled && config_spec_k > 0;
    let mut dps: Vec<DpState> = (0..dp_size)
        .map(|_| DpState {
            bm: PrefixBlockManager::new(engine.num_kv_blocks),
            waiting: VecDeque::new(),
            prefilling: Vec::new(),
            decoding: Vec::new(),
        })
        .collect();

    let mut next_seq_id = 1u64;
    let mut total_prompt_tokens = 0u64;
    let mut total_cached_tokens = 0u64;
    let mut total_decode_tokens = 0u64;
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
                    if req.warm_only && dp_size > 1 {
                        // Parallel all-DP OASP warm: push to every DP replica so ONE lockstep prefill warms & pins ALL replicas!
                        for di in 1..dp_size {
                            let (dummy_tx, _dummy_rx) = tokio_mpsc::unbounded_channel();
                            dps[di].waiting.push_back(GenerateRequest {
                                prompt_tokens: req.prompt_tokens.clone(),
                                sampling: req.sampling.clone(),
                                stream_tx: dummy_tx,
                                oasp_pin_ctx: req.oasp_pin_ctx.clone(),
                                warm_only: true,
                            });
                        }
                        dps[0].waiting.push_back(req);
                    } else {
                        // Prefix-affinity + load-aware DP replica selection (caps prefix bias so DP replicas stay balanced!)
                        let best_dp = (0..dp_size)
                            .max_by_key(|&di| {
                                let hit = dps[di].bm.probe_prefix_hit_tokens(&req.prompt_tokens) as isize;
                                let load = (dps[di].decoding.len() + dps[di].waiting.len() + dps[di].prefilling.len()) as isize;
                                let prefix_bonus = ((hit / 128) * 100).min(800);
                                prefix_bonus - load * 100
                            })
                            .unwrap_or(0);
                        dps[best_dp].waiting.push_back(req);
                    }
                }
                SchedCmd::Pin { ctx_id, prompt_tokens, ttl, reply } => {
                    // Pin on ALL DP replicas holding matching prefix blocks; report best hit
                    let mut best = (0usize, 0usize, 0usize);
                    for (di, d) in dps.iter_mut().enumerate() {
                        let (pt, pb) = d.bm.pin_prefix(ctx_id.clone(), &prompt_tokens, ttl, now);
                        if pt > best.1 || (di == 0 && best.1 == 0) {
                            best = (di, pt, pb);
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
                SchedCmd::Stats(reply) => {
                    let st = OaspKvStats {
                        mode: engine.mode.name().to_string(),
                        dp_size,
                        total_blocks_per_dp: engine.num_kv_blocks.saturating_sub(1),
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

        // 2. Admit multiple waiting requests into batched prefill queue up to PREFILL_CHUNK_SIZE tokens per DP!
        for d in &mut dps {
            let mut queued_toks: usize = d
                .prefilling
                .iter()
                .map(|s| (s.prompt_tokens.len() - s.prefilled_len).min(PREFILL_CHUNK_SIZE))
                .sum();
            while d.decoding.len() + d.prefilling.len() < MAX_BATCH_PER_DP && queued_toks < PREFILL_CHUNK_SIZE {
                let Some(req) = d.waiting.pop_front() else {
                    break;
                };
                if req.prompt_tokens.is_empty() {
                    let _ = req.stream_tx.send(StreamEvent::Error("empty prompt".into()));
                    continue;
                }
                match d.bm.allocate_for_prompt(&req.prompt_tokens) {
                    Ok((matched, bt)) => {
                        total_prompt_tokens += req.prompt_tokens.len() as u64;
                        total_cached_tokens += matched as u64;
                        let rem_new = (req.prompt_tokens.len() - matched).max(1);
                        queued_toks += rem_new.min(PREFILL_CHUNK_SIZE);
                        let id = next_seq_id;
                        next_seq_id += 1;
                        let seed = req.sampling.seed ^ (id.wrapping_mul(0x9e3779b97f4a7c15));
                        d.prefilling.push(ActiveSeq {
                            _id: id,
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
                            rng_state: seed,
                            stream_tx: req.stream_tx,
                            oasp_pin_ctx: req.oasp_pin_ctx,
                            warm_only: req.warm_only,
                            t_enqueue: Instant::now(),
                            t_first_tok: None,
                        });
                    }
                    Err(e) => {
                        // KV temporarily full: push back to front and let decoding free blocks!
                        if !d.decoding.is_empty() || !d.prefilling.is_empty() {
                            d.waiting.push_front(req);
                        } else {
                            let _ = req.stream_tx.send(StreamEvent::Error(format!("KV OOM: {e}")));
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
            // Track `(seq_idx_in_prefilling, take_len, is_final)` for each sequence packed into this prefill batch
            let mut dp_meta: Vec<Vec<(usize, usize, bool)>> = Vec::with_capacity(dp_size);

            for d in &dps {
                let mut inputs = Vec::new();
                let mut metas = Vec::new();
                let mut budget = PREFILL_CHUNK_SIZE;
                for (si, seq) in d.prefilling.iter().enumerate() {
                    if budget == 0 {
                        break;
                    }
                    let rem = seq.prompt_tokens.len() - seq.prefilled_len;
                    let take = rem.min(budget);
                    let fin = seq.prefilled_len + take == seq.prompt_tokens.len();
                    let next_token_hint = if !fin {
                        Some(seq.prompt_tokens[seq.prefilled_len + take])
                    } else {
                        None
                    };
                    inputs.push(PrefillSeqInput {
                        token_ids: seq.prompt_tokens[seq.prefilled_len..seq.prefilled_len + take].to_vec(),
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

            // Only save MTP hiddens when total prefill batch <= 64 (last_target_hidden capacity)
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

                        // Drain finished prefills in reverse index order so indices stay valid
                        // (collect in forward order first, then remove)
                        let mut finished_seqs: Vec<(usize, ActiveSeq)> = Vec::with_capacity(finished_prefill_idxs.len());
                        for &(si, batch_i) in finished_prefill_idxs.iter().rev() {
                            let seq = d.prefilling.remove(si);
                            finished_seqs.push((batch_i, seq));
                        }
                        finished_seqs.reverse();

                        for (batch_i, mut seq) in finished_seqs {
                            // Final prefill chunk finished! Register full prompt prefix into APC immediately!
                            d.bm.register_prefix_blocks(&seq.all_tokens, &seq.block_table);

                            let out = &outs[batch_i];
                            let first_tok = seq.sample_next(out.greedy_token, out.logits.as_deref());
                            let t_now = Instant::now();
                            seq.t_first_tok = Some(t_now);
                            let ttft_ms = t_now.duration_since(seq.t_enqueue).as_secs_f64() * 1e3;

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
                                    total_ms: ttft_ms,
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
                                    total_ms: ttft_ms,
                                });
                                d.bm.free_sequence_blocks(&seq.block_table);
                                continue;
                            }

                            // Prepare for decode! Reserve capacity for `seq_len + 1 + config_spec_k`
                            let reserve = seq.seq_len + 1 + config_spec_k + 2;
                            if let Err(e) = d.bm.ensure_capacity(&mut seq.block_table, reserve) {
                                let _ = seq.stream_tx.send(StreamEvent::Error(format!("KV OOM: {e}")));
                                d.bm.free_sequence_blocks(&seq.block_table);
                                continue;
                            }
                            seq.pending_tokens = vec![first_tok];
                            let dec_idx = d.decoding.len();
                            if can_init_mtp && seq.sampling.temperature <= 1e-5 {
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

                    // Draft initial MTP tokens for all freshly prefilled greedy sequences together!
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

        // Adaptive MTP speculative depth: use `config_spec_k` when ALL active sequences have valid drafts of same length
        // and greedy sampling; otherwise `q_len = 1`!
        let all_have_draft = mtp_avail
            && dps.iter().all(|d| {
                d.decoding.iter().all(|s| {
                    s.has_mtp_draft
                        && s.sampling.temperature <= 1e-5
                        && s.pending_tokens.len() == 1 + config_spec_k
                })
            });
        let q_len = if all_have_draft { 1 + config_spec_k } else { 1 };

        // Ensure block capacity for all sequences before decode
        for d in &mut dps {
            let mut i = 0;
            while i < d.decoding.len() {
                let need = d.decoding[i].seq_len + q_len + config_spec_k + 2;
                if let Err(e) = d.bm.ensure_capacity(&mut d.decoding[i].block_table, need) {
                    let seq = d.decoding.remove(i);
                    let _ = seq.stream_tx.send(StreamEvent::Error(format!("KV OOM: {e}")));
                    d.bm.free_sequence_blocks(&seq.block_table);
                } else {
                    if q_len == 1 && d.decoding[i].pending_tokens.len() > 1 {
                        d.decoding[i].pending_tokens.truncate(1);
                        d.decoding[i].has_mtp_draft = false;
                    }
                    i += 1;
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

        // Save target hiddens for MTP whenever MTP is available and all sequences are greedy!
        // With right-aligned fixed-pad MTP AclGraph + HBM-bandwidth-bound MoE, MTP scales cleanly up to C=64!
        let mtp_b_cap = if dp_size == 1 { 64 } else { 32 };
        let want_mtp_next = mtp_avail
            && max_dec_b <= mtp_b_cap
            && dps.iter().all(|d| d.decoding.iter().all(|s| s.sampling.temperature <= 1e-5));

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
                        } else {
                            // Exact lossless greedy speculative verification:
                            // Input was `[x_0, d_1, ..., d_K]`, target outputs `[t_0, t_1, ..., t_K]`.
                            // Accept draft `d_{j+1}` iff `t_j == d_{j+1}`!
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
                                // All K drafts accepted -> bonus token `out.greedy_tokens[K]`!
                                emitted_this_step.push(out.greedy_tokens[q_len - 1]);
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
                            });
                            finished_indices.push(bi);
                        } else {
                            seq.pending_tokens = vec![last_tok];
                            seq.has_mtp_draft = false;
                            seq.last_verified_tokens = emitted_this_step;
                            seq.last_verified_start_pos = prev_seq_len;
                        }
                    }

                    // Remove finished sequences in reverse order
                    for &bi in finished_indices.iter().rev() {
                        let seq = d.decoding.remove(bi);
                        d.bm.free_sequence_blocks(&seq.block_table);
                    }

                    // Build MTP sync+draft specs for surviving greedy sequences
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
                                    d.decoding[seq_idx].pending_tokens.extend_from_slice(&dp_drafts[di][k]);
                                    d.decoding[seq_idx].has_mtp_draft = true;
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
