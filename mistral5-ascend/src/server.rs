//! Production OpenAI + Native OASP/1.0 HTTP/SSE Inference Server for Mistral 5 Flash
//! on Huawei Ascend 8x/16x 910B with Continuous Batching, Multimodal Pixtral Vision,
//! Depth-3 MTP Speculative Decoding, and `LMKDN` Hybrid State Telemetry.

use anyhow::Result;
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use base64::Engine as _;
use oasp_semantic::{
    build_checkpoint_report, parse_request_semantics, plan_request_semantics, AnchorRegistry,
    SemanticTokenVocab,
};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, RwLock};
use uuid::Uuid;

use crate::kdn_bridge::{mistral5_kv_profile, MISTRAL5_GDP_RECURRENT_BYTES, MISTRAL5_KDN_PROFILE_ID};
use crate::model::{sample_logits_f32, Mistral5Engine, SamplingParams, SpecCommitItem};
use crate::tekken::{
    tool_call_to_openai_json, ChatMessage, ChatToolCall, Mistral5Chat, Mistral5StreamParser,
    StreamDelta, TOK_EOS, TOK_INST, TOK_INST_END, TOK_THINK, TOK_THINK_END, TOK_TOOL_CALLS,
};

const MODEL_ID: &str = "mistral-5-flash";
const MODEL_FULL_NAME: &str = "NemoChonk-Flash-422B-A24B-Preview";

#[derive(Clone)]
struct OaspStoredContext {
    seq_id: u64,
    token_ids: Vec<i32>,
    pinned: bool,
    #[allow(dead_code)]
    created_at: u64,
    last_used: u64,
}

enum EngineEvent {
    Token(i32),
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prefill_s: f64,
        decode_s: f64,
        finish_reason: String,
    },
    Error(String),
}

struct ActiveReq {
    seq_id: u64,
    prompt_ids: Vec<i32>,
    vision_patches: Vec<(usize, Vec<u16>)>,
    max_tokens: usize,
    params: SamplingParams,
    use_mtp: bool,
    keep_context: bool,
    cached_tokens: usize,
    orig_prompt_len: usize,
    apc_cache_point: Option<usize>,
    tx: mpsc::UnboundedSender<EngineEvent>,
    // Runtime state
    prefilled: bool,
    main_offset: usize,
    mtp_offset: usize,
    generated: Vec<i32>,
    last_tok: i32,
    rng_state: u64,
    prefill_s: f64,
    decode_start: Option<Instant>,
}

struct ApcEntry {
    seq_id: u64,
    tokens: Vec<i32>,
    last_used: u64,
}

struct WarmCmd {
    seq_id: u64,
    token_ids: Vec<i32>,
    vision_patches: Vec<(usize, Vec<u16>)>,
    reply: oneshot::Sender<Result<f64>>,
}

struct FreeSeqCmd {
    seq_id: u64,
}

enum SchedCmd {
    Enqueue(ActiveReq),
    Warm(WarmCmd),
    FreeSeq(FreeSeqCmd),
}

pub struct ServerState {
    pub engine: Arc<Mistral5Engine>,
    pub chat: Arc<Mistral5Chat>,
    pub use_mtp: bool,
    pub max_batch: usize,
    sched_tx: Mutex<std::sync::mpsc::Sender<SchedCmd>>,
    next_seq_id: AtomicU64,
    oasp_ctxs: RwLock<HashMap<String, OaspStoredContext>>,
    semantic_vocab: Arc<SemanticTokenVocab>,
    anchor_registry: Arc<AnchorRegistry>,
    // Metrics
    total_requests: AtomicU64,
    total_prompt_tokens: AtomicU64,
    total_completion_tokens: AtomicU64,
    total_cached_tokens: AtomicU64,
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

impl ServerState {
    pub fn new(engine: Arc<Mistral5Engine>, chat: Arc<Mistral5Chat>, use_mtp: bool, max_batch: usize) -> Arc<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<SchedCmd>();
        let eng_bg = Arc::clone(&engine);
        let max_b = max_batch.max(1);

        // Dedicated continuous-batching scheduler thread driving the NPU engine lockstep!
        std::thread::Builder::new()
            .name("m5-scheduler".to_string())
            .spawn(move || run_scheduler_loop(eng_bg, rx, max_b))
            .expect("spawn m5-scheduler thread");

        let semantic_vocab = Arc::new(SemanticTokenVocab::from_lookup(|s| match s {
            "[THINK]" => Some(TOK_THINK),
            "[/THINK]" => Some(TOK_THINK_END),
            "[TOOL_CALLS]" => Some(TOK_TOOL_CALLS),
            "[INST]" => Some(TOK_INST),
            "[/INST]" => Some(TOK_INST_END),
            _ => None,
        }));

        Arc::new(Self {
            engine,
            chat,
            use_mtp,
            max_batch: max_b,
            sched_tx: Mutex::new(tx),
            next_seq_id: AtomicU64::new(1000),
            oasp_ctxs: RwLock::new(HashMap::new()),
            semantic_vocab,
            anchor_registry: Arc::new(AnchorRegistry::new(4096)),
            total_requests: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_cached_tokens: AtomicU64::new(0),
        })
    }

    fn alloc_seq_id(&self) -> u64 {
        self.next_seq_id.fetch_add(1, Ordering::Relaxed)
    }

    fn send_sched(&self, cmd: SchedCmd) -> Result<()> {
        self.sched_tx.lock().unwrap().send(cmd)
            .map_err(|_| anyhow::anyhow!("Scheduler thread terminated"))
    }
}

fn apc_find_best(apc: &mut [ApcEntry], prompt: &[i32], tick: u64) -> Option<(u64, usize)> {
    let mut best_idx: Option<usize> = None;
    let mut best_len = 0usize;
    for (i, e) in apc.iter().enumerate() {
        let el = e.tokens.len();
        if el > best_len && el < prompt.len() && prompt[..el] == e.tokens[..] {
            best_len = el;
            best_idx = Some(i);
        }
    }
    if let Some(idx) = best_idx {
        apc[idx].last_used = tick;
        Some((apc[idx].seq_id, best_len))
    } else {
        None
    }
}

fn apc_insert(
    engine: &Mistral5Engine,
    apc: &mut Vec<ApcEntry>,
    next_apc_seq: &mut u64,
    src_seq_id: u64,
    tokens: Vec<i32>,
    tick: u64,
) {
    const MAX_APC: usize = 32;
    if tokens.len() < 16 {
        return;
    }
    if apc.iter().any(|e| e.tokens == tokens) {
        return;
    }
    if apc.len() >= MAX_APC {
        if let Some((ev_idx, _)) = apc.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            let old = apc.remove(ev_idx);
            let _ = engine.free_seq(old.seq_id);
        }
    }
    let snap_id = *next_apc_seq;
    *next_apc_seq += 1;
    if engine.clone_seq(src_seq_id, snap_id).is_ok() {
        apc.push(ApcEntry { seq_id: snap_id, tokens, last_used: tick });
    }
}

fn run_scheduler_loop(
    engine: Arc<Mistral5Engine>,
    rx: std::sync::mpsc::Receiver<SchedCmd>,
    max_batch: usize,
) {
    let mut pending: VecDeque<ActiveReq> = VecDeque::new();
    let mut running: Vec<ActiveReq> = Vec::new();
    let mut apc: Vec<ApcEntry> = Vec::new();
    let mut next_apc_seq: u64 = 9_000_000;
    let mut apc_tick: u64 = 0;
    let eos_ids = [TOK_EOS];

    loop {
        if running.is_empty() && pending.is_empty() {
            match rx.recv() {
                Ok(cmd) => handle_sched_cmd(&engine, cmd, &mut pending),
                Err(_) => break,
            }
        }
        while let Ok(cmd) = rx.try_recv() {
            handle_sched_cmd(&engine, cmd, &mut pending);
        }

        // Admit waiting requests up to max_batch & collect newly admitted batch indices
        let prev_len = running.len();
        while running.len() < max_batch {
            if let Some(req) = pending.pop_front() {
                running.push(req);
            } else {
                break;
            }
        }

        if running.is_empty() {
            continue;
        }

        // === Hybrid GDP+DSA Automatic Prefix Caching (APC) on Newly Admitted Text Requests ===
        if running.len() > prev_len {
            apc_tick += 1;
            // 1. Check existing APC snapshots first (< 0.1 ms D2D clone!)
            for req in &mut running[prev_len..] {
                if !req.prefilled && req.cached_tokens == 0 && req.vision_patches.is_empty() && req.prompt_ids.len() >= 17 {
                    if let Some((snap_id, p_len)) = apc_find_best(&mut apc, &req.prompt_ids, apc_tick) {
                        if engine.clone_seq(snap_id, req.seq_id).is_ok() {
                            req.prompt_ids = req.prompt_ids[p_len..].to_vec();
                            req.cached_tokens = p_len;
                            req.main_offset = p_len;
                        }
                    }
                }
            }

            // 2. Shared-prefix burst detection: if >=2 newly admitted uncached text requests share
            //    a common prefix >= 24 tokens (e.g., C=4..32 shared-prefix workload), prefill the
            //    common prefix ONCE, snapshot into APC, and clone to all matching requests in <0.1ms!
            let uncached_idxs: Vec<usize> = (prev_len..running.len())
                .filter(|&i| !running[i].prefilled && running[i].cached_tokens == 0 && running[i].vision_patches.is_empty() && running[i].prompt_ids.len() >= 25)
                .collect();
            if uncached_idxs.len() >= 2 {
                let first = &running[uncached_idxs[0]].prompt_ids;
                let mut lcp = first.len().saturating_sub(1);
                for &idx in &uncached_idxs[1..] {
                    let other = &running[idx].prompt_ids;
                    let max_l = lcp.min(other.len().saturating_sub(1));
                    let mut m = 0usize;
                    while m < max_l && first[m] == other[m] {
                        m += 1;
                    }
                    lcp = m;
                }
                if lcp >= 24 {
                    let prefix_toks = first[..lcp].to_vec();
                    let snap_id = next_apc_seq;
                    next_apc_seq += 1;
                    let t_p0 = Instant::now();
                    if engine.forward_step_mm(snap_id, &prefix_toks, &[], &[], false, false, false).is_ok() {
                        let p_s = t_p0.elapsed().as_secs_f64();
                        if apc.len() >= 32 {
                            if let Some((ev_idx, _)) = apc.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                                let old = apc.remove(ev_idx);
                                let _ = engine.free_seq(old.seq_id);
                            }
                        }
                        apc.push(ApcEntry { seq_id: snap_id, tokens: prefix_toks, last_used: apc_tick });
                        for &idx in &uncached_idxs {
                            let req = &mut running[idx];
                            if engine.clone_seq(snap_id, req.seq_id).is_ok() {
                                req.prompt_ids = req.prompt_ids[lcp..].to_vec();
                                req.cached_tokens = lcp;
                                req.main_offset = lcp;
                                req.prefill_s += p_s;
                            }
                        }
                    } else {
                        let _ = engine.free_seq(snap_id);
                    }
                }
            }

            // 3. Single-request system/long-prompt APC populate: if a cold text request has a long
            //    system header (`apc_cache_point >= 24`) or long prompt (`>= 64` tokens), warm prefix once!
            for req in &mut running[prev_len..] {
                if !req.prefilled && req.cached_tokens == 0 && req.vision_patches.is_empty() {
                    let target_p = if let Some(cp) = req.apc_cache_point {
                        if cp >= 24 && cp < req.prompt_ids.len() { Some(cp) } else { None }
                    } else {
                        None
                    }.or_else(|| {
                        if req.prompt_ids.len() >= 64 { Some(req.prompt_ids.len() - 1) } else { None }
                    });
                    if let Some(p_len) = target_p {
                        let prefix_toks = req.prompt_ids[..p_len].to_vec();
                        let t_p0 = Instant::now();
                        if engine.forward_step_mm(req.seq_id, &prefix_toks, &[], &[], false, false, false).is_ok() {
                            req.prefill_s += t_p0.elapsed().as_secs_f64();
                            apc_insert(&engine, &mut apc, &mut next_apc_seq, req.seq_id, prefix_toks, apc_tick);
                            req.prompt_ids = req.prompt_ids[p_len..].to_vec();
                            req.cached_tokens = p_len;
                            req.main_offset = p_len;
                        }
                    }
                }
            }
        }

        // === Fast Path A: Non-Blocking Step-by-Step Batched Depth-3 MTP (1 <= B <= 8)! ===
        // Runs ONE lossless Depth-3 verify step across ALL B active greedy requests (T = 4*B <= 32),
        // then immediately returns to the top of the loop so newly arriving requests NEVER stall!
        let mtp_max_b: usize = std::env::var("MISTRAL5_MTP_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let can_batch_mtp = running.len() <= mtp_max_b
            && engine.has_mtp
            && running.iter().all(|r| r.prefilled && r.use_mtp && r.params.is_greedy());

        if can_batch_mtp {
            let b = running.len();
            const SPEC_K: usize = 3;
            let seq_ids: Vec<u64> = running.iter().map(|r| r.seq_id).collect();
            let base_mtp_offs: Vec<usize> = running.iter().map(|r| r.mtp_offset).collect();
            let mut cur_toks: Vec<i32> = running.iter().map(|r| r.last_tok).collect();
            let mut drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(SPEC_K); b];

            let mut draft_err: Option<anyhow::Error> = None;
            for d_idx in 0..SPEC_K {
                match engine.mtp_draft_batch_step(&seq_ids, &cur_toks, d_idx == 0) {
                    Ok(nexts) => {
                        for i in 0..b {
                            drafts[i].push(nexts[i]);
                            cur_toks[i] = nexts[i];
                        }
                    }
                    Err(e) => {
                        draft_err = Some(e);
                        break;
                    }
                }
            }

            if let Some(e) = draft_err {
                let msg = format!("{e:#}");
                for req in running.drain(..) {
                    let _ = req.tx.send(EngineEvent::Error(msg.clone()));
                    if !req.keep_context {
                        let _ = engine.free_seq(req.seq_id);
                    }
                }
                continue;
            }

            let mut verify_seqs: Vec<Vec<i32>> = Vec::with_capacity(b);
            let mut empty_vis: Vec<Vec<(usize, Vec<u16>)>> = Vec::with_capacity(b);
            let win = 1 + SPEC_K; // 4
            for i in 0..b {
                let mut vs = Vec::with_capacity(win);
                vs.push(running[i].last_tok);
                vs.extend_from_slice(&drafts[i]);
                verify_seqs.push(vs);
                empty_vis.push(Vec::new());
            }
            let logit_rows: Vec<usize> = (0..(b * win)).collect();

            match engine.forward_batch_step_spec(&seq_ids, &verify_seqs, &empty_vis, &logit_rows, true, false) {
                Ok(vres) => {
                    let mut commit_items: Vec<SpecCommitItem> = Vec::with_capacity(b);
                    let mut finished_flags: Vec<(bool, &'static str)> = vec![(false, "length"); b];

                    for i in 0..b {
                        let req = &mut running[i];
                        let mut n_commit = 1usize;
                        let mut hit_stop = false;
                        let mut finish_reason = "length";

                        for j in 0..win {
                            let t_tok = vres.argmax_tokens[i * win + j];
                            req.generated.push(t_tok);
                            req.last_tok = t_tok;
                            let is_eos = eos_ids.contains(&t_tok);
                            let client_gone = if !is_eos {
                                req.tx.send(EngineEvent::Token(t_tok)).is_err()
                            } else {
                                false
                            };
                            if is_eos || client_gone || req.generated.len() >= req.max_tokens {
                                n_commit = j + 1;
                                hit_stop = true;
                                finish_reason = if is_eos { "stop" } else { "length" };
                                break;
                            }
                            if j < SPEC_K && t_tok == drafts[i][j] {
                                n_commit = j + 2;
                            } else {
                                n_commit = j + 1;
                                break;
                            }
                        }
                        n_commit = n_commit.min(win);

                        let sync_mtp_tokens: Vec<i32> = if !hit_stop && n_commit > 1 {
                            verify_seqs[i][1..n_commit].to_vec()
                        } else {
                            Vec::new()
                        };
                        let sync_h_rows: Vec<usize> = if !hit_stop && n_commit > 1 {
                            (0..(n_commit - 1)).collect()
                        } else {
                            Vec::new()
                        };

                        commit_items.push(SpecCommitItem {
                            seq_id: req.seq_id,
                            base_offset: req.main_offset,
                            n_commit,
                            mtp_rollback_offset: base_mtp_offs[i] + 1,
                            sync_mtp_tokens,
                            sync_h_rows,
                        });
                        req.main_offset += n_commit;
                        req.mtp_offset = base_mtp_offs[i] + n_commit;
                        finished_flags[i] = (hit_stop, finish_reason);
                    }

                    if let Err(e) = engine.commit_spec_accept_batch(&commit_items) {
                        let msg = format!("{e:#}");
                        for req in running.drain(..) {
                            let _ = req.tx.send(EngineEvent::Error(msg.clone()));
                            if !req.keep_context {
                                let _ = engine.free_seq(req.seq_id);
                            }
                        }
                        continue;
                    }

                    // Remove finished requests (reverse order keeps indices exact)
                    for i in (0..b).rev() {
                        if finished_flags[i].0 {
                            let done_req = running.remove(i);
                            let decode_s = done_req.decode_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                            let _ = done_req.tx.send(EngineEvent::Done {
                                prompt_tokens: done_req.orig_prompt_len,
                                cached_tokens: done_req.cached_tokens,
                                completion_tokens: done_req.generated.len(),
                                prefill_s: done_req.prefill_s,
                                decode_s,
                                finish_reason: finished_flags[i].1.to_string(),
                            });
                            if !done_req.keep_context {
                                let _ = engine.free_seq(done_req.seq_id);
                            }
                        }
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    for req in running.drain(..) {
                        let _ = req.tx.send(EngineEvent::Error(msg.clone()));
                        if !req.keep_context {
                            let _ = engine.free_seq(req.seq_id);
                        }
                    }
                }
            }
            continue;
        }

        // Chunk any huge (>512 tok) prefill prompt before packed Fast Path B so arena never OOMs (up to 128K!)
        const PREFILL_CHUNK: usize = 512;
        for req in &mut running {
            if !req.prefilled && req.prompt_ids.len() > PREFILL_CHUNK {
                let keep_tail = req.prompt_ids.len() % PREFILL_CHUNK;
                let tail_len = if keep_tail == 0 { PREFILL_CHUNK } else { keep_tail };
                let chunk_end = req.prompt_ids.len() - tail_len;
                let head_toks = req.prompt_ids[..chunk_end].to_vec();
                let mut head_vp = Vec::new();
                let mut tail_vp = Vec::new();
                for (p, v) in req.vision_patches.drain(..) {
                    if p < chunk_end {
                        head_vp.push((p, v));
                    } else {
                        tail_vp.push((p - chunk_end, v));
                    }
                }
                let t_ch0 = Instant::now();
                if let Err(e) = engine.forward_step_mm(req.seq_id, &head_toks, &head_vp, &[], false, false, false) {
                    let _ = req.tx.send(EngineEvent::Error(format!("{e:#}")));
                } else {
                    req.prefill_s += t_ch0.elapsed().as_secs_f64();
                    req.main_offset += chunk_end;
                    req.cached_tokens += 0; // accounted in prompt_tokens below via original length? Keep chunk_end tracked!
                    req.prompt_ids = req.prompt_ids[chunk_end..].to_vec();
                    req.vision_patches = tail_vp;
                    // Track prefilled chunk tokens in main_offset so prompt_tokens stays exact!
                }
            }
        }

        // === Fast Path B: Continuous Batching (Prefill + Decode packed in ONE GMMv4 forward pass!) ===
        let t_step0 = Instant::now();
        let mut seq_ids = Vec::with_capacity(running.len());
        let mut token_seqs = Vec::with_capacity(running.len());
        let mut vision_seqs = Vec::with_capacity(running.len());
        let mut logit_rows = Vec::with_capacity(running.len());
        let mut need_full_logits = false;
        let mut off = 0usize;

        for req in &running {
            seq_ids.push(req.seq_id);
            if !req.prefilled {
                token_seqs.push(req.prompt_ids.clone());
                vision_seqs.push(req.vision_patches.clone());
                off += req.prompt_ids.len();
            } else {
                token_seqs.push(vec![req.last_tok]);
                vision_seqs.push(Vec::new());
                off += 1;
            }
            logit_rows.push(off - 1);
            if !req.params.is_greedy() {
                need_full_logits = true;
            }
        }

        let step_res = engine.forward_batch_step(
            &seq_ids,
            &token_seqs,
            &vision_seqs,
            &logit_rows,
            need_full_logits,
        );
        let step_s = t_step0.elapsed().as_secs_f64();

        match step_res {
            Ok(out) => {
                let mut i = 0usize;
                while i < running.len() {
                    let req = &mut running[i];
                    if !req.prefilled {
                        req.prefilled = true;
                        req.prefill_s += step_s;
                        req.main_offset += req.prompt_ids.len();
                        req.decode_start = Some(Instant::now());
                    } else {
                        req.main_offset += 1;
                    }
                    let tok = if !req.params.is_greedy() {
                        let logits = &out.full_logits.as_ref().unwrap()[i];
                        sample_logits_f32(logits, &req.generated, &req.params, &mut req.rng_state)
                    } else {
                        out.argmax_tokens[i]
                    };
                    req.last_tok = tok;
                    req.generated.push(tok);

                    let hit_eos = eos_ids.contains(&tok);
                    let hit_len = req.generated.len() >= req.max_tokens;
                    let client_gone = if !hit_eos {
                        req.tx.send(EngineEvent::Token(tok)).is_err()
                    } else {
                        false
                    };

                    if hit_eos || hit_len || client_gone {
                        let done_req = running.remove(i);
                        let decode_s = done_req.decode_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                        let finish_reason = if hit_eos { "stop" } else { "length" }.to_string();
                        let _ = done_req.tx.send(EngineEvent::Done {
                            prompt_tokens: done_req.orig_prompt_len,
                            cached_tokens: done_req.cached_tokens,
                            completion_tokens: done_req.generated.len(),
                            prefill_s: done_req.prefill_s,
                            decode_s,
                            finish_reason,
                        });
                        if !done_req.keep_context {
                            let _ = engine.free_seq(done_req.seq_id);
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for req in running.drain(..) {
                    let _ = req.tx.send(EngineEvent::Error(msg.clone()));
                    if !req.keep_context {
                        let _ = engine.free_seq(req.seq_id);
                    }
                }
            }
        }
    }
}

fn handle_sched_cmd(
    engine: &Arc<Mistral5Engine>,
    cmd: SchedCmd,
    pending: &mut VecDeque<ActiveReq>,
) {
    match cmd {
        SchedCmd::Enqueue(req) => pending.push_back(req),
        SchedCmd::Warm(w) => {
            let t0 = Instant::now();
            let res = engine
                .forward_step_mm(w.seq_id, &w.token_ids, &w.vision_patches, &[], false, false, false)
                .map(|_| t0.elapsed().as_secs_f64());
            let _ = w.reply.send(res);
        }
        SchedCmd::FreeSeq(f) => {
            let _ = engine.free_seq(f.seq_id);
        }
    }
}

// =============================================================================
// Request Parsing (OpenAI Messages + Multimodal Base64 Images + Tools)
// =============================================================================

fn parse_messages_and_images(
    st: &ServerState,
    raw_msgs: &[Value],
) -> Result<(Vec<ChatMessage>, Vec<Vec<u16>>, Vec<Vec<i32>>)> {
    let mut msgs = Vec::with_capacity(raw_msgs.len());
    let mut img_embeds: Vec<Vec<u16>> = Vec::new();
    let mut img_toks: Vec<Vec<i32>> = Vec::new();

    for m in raw_msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let tool_call_id = m.get("tool_call_id").and_then(|v| v.as_str()).map(String::from);
        let name = m.get("name").and_then(|v| v.as_str()).map(String::from);

        let mut content = String::new();
        let mut image_grids = Vec::new();
        if let Some(c_str) = m.get("content").and_then(|v| v.as_str()) {
            content.push_str(c_str);
        } else if let Some(parts) = m.get("content").and_then(|v| v.as_array()) {
            for part in parts {
                match part.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "text" => {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            content.push_str(t);
                        }
                    }
                    "image_url" => {
                        let url = part
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if let Some(b64) = url.split("base64,").nth(1) {
                            let raw_bytes = base64::engine::general_purpose::STANDARD
                                .decode(b64.trim())
                                .map_err(|e| anyhow::anyhow!("Invalid base64 image: {e}"))?;
                            let low_detail = part
                                .get("image_url")
                                .and_then(|u| u.get("detail"))
                                .and_then(|v| v.as_str())
                                == Some("low");
                            let (emb, toks, mh, mw) = st.engine.encode_image_bytes(&raw_bytes, low_detail)?;
                            content.push_str("[IMG]");
                            image_grids.push((mh, mw));
                            img_embeds.push(emb);
                            img_toks.push(toks);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let func = tc.get("function");
                let fname = func.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args = func.and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or("{}").to_string();
                tool_calls.push(ChatToolCall { id, name: fname, arguments: args });
            }
        }

        msgs.push(ChatMessage {
            role,
            content,
            reasoning_content: m.get("reasoning_content").and_then(|v| v.as_str()).map(String::from),
            tool_calls,
            tool_call_id,
            name,
            image_grids,
        });
    }

    Ok((msgs, img_embeds, img_toks))
}

/// Expand any `<<M5_IMG_i>>` placeholders in encoded tokens into exact Pixtral `[IMG]/[IMG_BREAK]/[IMG_END]`
/// tokens and return `(expanded_token_ids, vision_patches)`.
fn splice_vision_tokens(
    st: &ServerState,
    prompt_ids: Vec<i32>,
    img_embeds: &[Vec<u16>],
    _img_toks: &[Vec<i32>],
) -> (Vec<i32>, Vec<(usize, Vec<u16>)>) {
    if img_embeds.is_empty() {
        return (prompt_ids, Vec::new());
    }
    let dim = st.engine.cfg.params.dim as usize;
    let img_tok_id = st.engine.cfg.params.vision_encoder.as_ref().map(|v| v.image_token_id).unwrap_or(10);
    let mut flat_rows: Vec<&[u16]> = Vec::new();
    for emb in img_embeds {
        for chunk in emb.chunks_exact(dim) {
            flat_rows.push(chunk);
        }
    }
    let mut patches = Vec::with_capacity(flat_rows.len());
    let mut r_idx = 0usize;
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        if tok == img_tok_id && r_idx < flat_rows.len() {
            patches.push((pos, flat_rows[r_idx].to_vec()));
            r_idx += 1;
        }
    }
    (prompt_ids, patches)
}

fn parse_sampling(body: &Value) -> SamplingParams {
    SamplingParams {
        temperature: body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
        top_p: body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        top_k: body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        repetition_penalty: body.get("repetition_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        seed: body.get("seed").and_then(|v| v.as_u64()),
    }
}

// =============================================================================
// HTTP Routes (OpenAI + Native OASP/1.0 + Health/Metrics)
// =============================================================================

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/oasp/warm", post(oasp_warm))
        .route("/v1/oasp/chat", post(oasp_chat))
        .route("/v1/oasp/pin", post(oasp_pin))
        .route("/v1/oasp/unpin", post(oasp_unpin))
        .route("/v1/oasp/kv/stats", get(oasp_kv_stats))
        .route("/v1/oasp/anchors", get(oasp_anchors_list))
        .route("/v1/oasp/anchor/prefetch", post(oasp_anchor_prefetch))
        .route("/v1/oasp/anchor/drop", post(oasp_anchor_drop))
        .route("/v1/oasp/anchor/{boundary_id}", delete(oasp_anchor_delete))
        .with_state(state)
}

async fn health(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let ctxs = st.oasp_ctxs.read().await.len();
    Json(json!({
        "status": "ok",
        "engine": "OminiX-Mistral5-Ascend",
        "model": MODEL_FULL_NAME,
        "model_id": MODEL_ID,
        "topology": st.engine.cluster.plan.describe(),
        "tp": st.engine.cluster.plan.tp,
        "ep": st.engine.cluster.plan.ep,
        "nnodes": st.engine.cluster.plan.nnodes,
        "oasp_native": true,
        "mtp_enabled": st.use_mtp && st.engine.has_mtp,
        "vision_enabled": st.engine.has_vision,
        "kdn_profile_id": MISTRAL5_KDN_PROFILE_ID,
        "kdn_gdp_recurrent_bytes": MISTRAL5_GDP_RECURRENT_BYTES,
        "stored_oasp_contexts": ctxs,
    }))
}

async fn list_models() -> Json<Value> {
    let now = unix_now();
    Json(json!({
        "object": "list",
        "data": [
            { "id": MODEL_ID, "object": "model", "created": now, "owned_by": "ominix-ascend" },
            { "id": MODEL_FULL_NAME, "object": "model", "created": now, "owned_by": "mistralai" }
        ]
    }))
}

async fn metrics(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let ctxs = st.oasp_ctxs.read().await.len();
    Json(json!({
        "total_requests": st.total_requests.load(Ordering::Relaxed),
        "total_prompt_tokens": st.total_prompt_tokens.load(Ordering::Relaxed),
        "total_cached_tokens": st.total_cached_tokens.load(Ordering::Relaxed),
        "total_completion_tokens": st.total_completion_tokens.load(Ordering::Relaxed),
        "stored_oasp_contexts": ctxs,
        "kdn_profile_id": MISTRAL5_KDN_PROFILE_ID,
    }))
}

async fn chat_completions(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let raw_msgs = match body.get("messages").and_then(|v| v.as_array()) {
        Some(m) => m,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing messages array"}))).into_response(),
    };
    let tools = body.get("tools").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let effort = body.get("reasoning_effort").and_then(|v| v.as_str());
    let max_tokens = body.get("max_tokens").or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let model_name = body.get("model").and_then(|v| v.as_str()).unwrap_or(MODEL_ID).to_string();
    let params = parse_sampling(&body);

    let (msgs, img_embeds, img_toks) = match parse_messages_and_images(&st, raw_msgs) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e:#}")}))).into_response(),
    };
    let (raw_prompt_ids, default_apc_cp) = st.chat.encode_chat_prompt(&msgs, &tools, effort);
    let (prompt_ids, vision_patches) = splice_vision_tokens(&st, raw_prompt_ids, &img_embeds, &img_toks);
    let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
    let msg_ends = if !msgs.is_empty() && explicit_specs.iter().any(|s| s.message_index.is_some()) {
        Some(
            (0..msgs.len())
                .map(|i| st.chat.encode_chat_prompt(&msgs[..=i], &tools, effort).0.len())
                .collect::<Vec<usize>>(),
        )
    } else {
        None
    };
    let sem_plan = plan_request_semantics(
        None,
        &prompt_ids,
        1,
        16,
        msg_ends.as_deref(),
        &explicit_specs,
        &semantic_auto,
        &st.semantic_vocab,
        0,
    );
    // Prefer deepest agent-declared or auto-detected semantic boundary for live Mamba2/GDP state snapshot!
    let apc_cp = sem_plan
        .anchors
        .iter()
        .filter(|a| a.has_state && (a.token_pos as usize) >= 24 && (a.token_pos as usize) < prompt_ids.len())
        .max_by_key(|a| a.token_pos)
        .map(|a| a.token_pos as usize)
        .or(default_apc_cp);

    st.total_requests.fetch_add(1, Ordering::Relaxed);
    let seq_id = st.alloc_seq_id();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let orig_prompt_len = prompt_ids.len();
    let req = ActiveReq {
        seq_id,
        prompt_ids,
        vision_patches,
        max_tokens,
        params: params.clone(),
        use_mtp: st.use_mtp,
        keep_context: false,
        cached_tokens: 0,
        orig_prompt_len,
        apc_cache_point: apc_cp,
        tx: ev_tx,
        prefilled: false,
        main_offset: 0,
        mtp_offset: 0,
        generated: Vec::new(),
        last_tok: 0,
        rng_state: params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
        prefill_s: 0.0,
        decode_start: None,
    };
    if let Err(e) = st.send_sched(SchedCmd::Enqueue(req)) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e:#}")}))).into_response();
    }

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    if stream {
        build_sse_response(st, ev_rx, req_id, model_name, None)
    } else {
        build_json_response(st, ev_rx, req_id, model_name, None).await
    }
}

async fn oasp_kv_stats(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let ctxs = st.oasp_ctxs.read().await;
    let pinned = ctxs.values().filter(|c| c.pinned).count();
    let total_tokens: usize = ctxs.values().map(|c| c.token_ids.len()).sum();
    let profile = mistral5_kv_profile();
    Json(json!({
        "oasp_native": true,
        "kdn_profile_id": profile.profile_id,
        "tp_invariant": profile.tp_invariant,
        "block_tokens": profile.block_tokens,
        "stored_contexts": ctxs.len(),
        "pinned_contexts": pinned,
        "total_cached_tokens": total_tokens,
        "gdp_recurrent_state_bytes": MISTRAL5_GDP_RECURRENT_BYTES,
    }))
}

async fn oasp_warm(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let raw_msgs = match body.get("messages").and_then(|v| v.as_array()) {
        Some(m) => m,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing messages"}))).into_response(),
    };
    let tools = body.get("tools").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let effort = body.get("reasoning_effort").and_then(|v| v.as_str());
    let (msgs, img_embeds, img_toks) = match parse_messages_and_images(&st, raw_msgs) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e:#}")}))).into_response(),
    };
    let (raw_ids, _) = st.chat.encode_chat_prompt(&msgs, &tools, effort);
    let (token_ids, vision_patches) = splice_vision_tokens(&st, raw_ids, &img_embeds, &img_toks);

    let seq_id = st.alloc_seq_id();
    let (rtx, rrx) = oneshot::channel();
    if let Err(e) = st.send_sched(SchedCmd::Warm(WarmCmd {
        seq_id,
        token_ids: token_ids.clone(),
        vision_patches,
        reply: rtx,
    })) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e:#}")}))).into_response();
    }
    match rrx.await {
        Ok(Ok(prefill_s)) => {
            let ctx_id = body
                .get("ctx_id")
                .or_else(|| body.get("context_id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| format!("m5ctx-{}", Uuid::new_v4().simple()));
            let now = unix_now();
            let n_toks = token_ids.len();
            let (explicit_specs, semantic_auto) = parse_request_semantics(&body);
            let msg_ends =
                if !msgs.is_empty() && explicit_specs.iter().any(|s| s.message_index.is_some()) {
                    Some(
                        (0..msgs.len())
                            .map(|i| st.chat.encode_chat_prompt(&msgs[..=i], &tools, effort).0.len())
                            .collect::<Vec<usize>>(),
                    )
                } else {
                    None
                };
            let sem_plan = plan_request_semantics(
                Some(&ctx_id),
                &token_ids,
                1,
                16,
                msg_ends.as_deref(),
                &explicit_specs,
                &semantic_auto,
                &st.semantic_vocab,
                0,
            );
            st.anchor_registry
                .record_anchors(&ctx_id, Some(0), &token_ids, &sem_plan.anchors);
            let cp_report = build_checkpoint_report(n_toks, 0, &sem_plan.anchors);
            st.oasp_ctxs.write().await.insert(ctx_id.clone(), OaspStoredContext {
                seq_id,
                token_ids,
                pinned: body.get("pin").and_then(|v| v.as_bool()).unwrap_or(true),
                created_at: now,
                last_used: now,
            });
            Json(json!({
                "ok": true,
                "ctx_id": ctx_id,
                "context_id": ctx_id,
                "prompt_tokens": n_toks,
                "tokens": n_toks,
                "cached_tokens": 0,
                "prefill_ms": prefill_s * 1000.0,
                "kdn_profile_id": MISTRAL5_KDN_PROFILE_ID,
                "anchors": sem_plan.anchors,
                "semantic_checkpoint": cp_report,
            })).into_response()
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e:#}")}))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "warm channel closed"}))).into_response(),
    }
}

async fn oasp_chat(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let raw_msgs = match body.get("messages").and_then(|v| v.as_array()) {
        Some(m) => m,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing messages"}))).into_response(),
    };
    let tools = body.get("tools").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let effort = body.get("reasoning_effort").and_then(|v| v.as_str());
    let max_tokens = body.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let model_name = body.get("model").and_then(|v| v.as_str()).unwrap_or(MODEL_ID).to_string();
    let params = parse_sampling(&body);
    let parent_ctx = body
        .get("parent_ctx_id")
        .or_else(|| body.get("context_id"))
        .or_else(|| body.get("parent_context_id"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let (msgs, img_embeds, img_toks) = match parse_messages_and_images(&st, raw_msgs) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e:#}")}))).into_response(),
    };

    let (seq_id, delta_ids, vision_patches, cached_tokens, keep_ctx_id) = if let Some(cid_raw) = parent_ctx {
        let resolved_cid = {
            let g = st.oasp_ctxs.read().await;
            if g.contains_key(&cid_raw) {
                cid_raw.clone()
            } else {
                st.anchor_registry
                    .get(&cid_raw)
                    .and_then(|a| a.record.ctx_id)
                    .unwrap_or(cid_raw)
            }
        };
        let mut guard = st.oasp_ctxs.write().await;
        if let Some(entry) = guard.get_mut(&resolved_cid) {
            entry.last_used = unix_now();
            let raw_delta = st.chat.encode_delta_messages(&msgs);
            let (delta, vp) = splice_vision_tokens(&st, raw_delta, &img_embeds, &img_toks);
            let cached = entry.token_ids.len();
            entry.token_ids.extend_from_slice(&delta);
            (entry.seq_id, delta, vp, cached, Some(resolved_cid))
        } else {
            return (StatusCode::NOT_FOUND, Json(json!({"error": format!("context_id '{resolved_cid}' not found")}))).into_response();
        }
    } else {
        let (raw_ids, _) = st.chat.encode_chat_prompt(&msgs, &tools, effort);
        let (ids, vp) = splice_vision_tokens(&st, raw_ids, &img_embeds, &img_toks);
        let sid = st.alloc_seq_id();
        let cid = format!("m5ctx-{}", Uuid::new_v4().simple());
        let now = unix_now();
        st.oasp_ctxs.write().await.insert(cid.clone(), OaspStoredContext {
            seq_id: sid,
            token_ids: ids.clone(),
            pinned: false,
            created_at: now,
            last_used: now,
        });
        (sid, ids, vp, 0, Some(cid))
    };

    st.total_requests.fetch_add(1, Ordering::Relaxed);
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let orig_prompt_len = delta_ids.len() + cached_tokens;
    let req = ActiveReq {
        seq_id,
        prompt_ids: delta_ids,
        vision_patches,
        max_tokens,
        params: params.clone(),
        use_mtp: st.use_mtp,
        keep_context: true,
        cached_tokens,
        orig_prompt_len,
        apc_cache_point: None,
        tx: ev_tx,
        prefilled: false,
        main_offset: cached_tokens,
        mtp_offset: 0,
        generated: Vec::new(),
        last_tok: 0,
        rng_state: params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
        prefill_s: 0.0,
        decode_start: None,
    };
    if let Err(e) = st.send_sched(SchedCmd::Enqueue(req)) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e:#}")}))).into_response();
    }

    let req_id = format!("oaspcmpl-{}", Uuid::new_v4().simple());
    if stream {
        build_sse_response(st, ev_rx, req_id, model_name, keep_ctx_id)
    } else {
        build_json_response(st, ev_rx, req_id, model_name, keep_ctx_id).await
    }
}

async fn oasp_pin(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let cid = body.get("context_id").and_then(|v| v.as_str()).unwrap_or("");
    let mut guard = st.oasp_ctxs.write().await;
    if let Some(c) = guard.get_mut(cid) {
        c.pinned = true;
        Json(json!({"pinned": true, "context_id": cid})).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"error": "context_id not found"}))).into_response()
    }
}

async fn oasp_unpin(State(st): State<Arc<ServerState>>, Json(body): Json<Value>) -> Response {
    let cid = body
        .get("ctx_id")
        .or_else(|| body.get("context_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let removed = st.oasp_ctxs.write().await.remove(cid);
    if let Some(c) = removed {
        let _ = st.send_sched(SchedCmd::FreeSeq(FreeSeqCmd { seq_id: c.seq_id }));
        Json(json!({"unpinned": true, "context_id": cid})).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"error": "context_id not found"}))).into_response()
    }
}

#[derive(serde::Deserialize, Default)]
struct AnchorListQuery {
    ctx_id: Option<String>,
}

async fn oasp_anchors_list(
    State(st): State<Arc<ServerState>>,
    Query(q): Query<AnchorListQuery>,
) -> Response {
    Json(json!({ "anchors": st.anchor_registry.list(q.ctx_id.as_deref()) })).into_response()
}

async fn oasp_anchor_prefetch(
    State(st): State<Arc<ServerState>>,
    Json(body): Json<Value>,
) -> Response {
    let bid = body
        .get("boundary_id")
        .or_else(|| body.get("anchor_id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(entry) = st.anchor_registry.get(bid) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": {"message": format!("anchor '{bid}' not found")}})),
        )
            .into_response();
    };
    let cid = entry.record.ctx_id.clone().unwrap_or_else(|| bid.to_string());
    let in_l1 = st.oasp_ctxs.read().await.contains_key(&cid);
    Json(json!({
        "ok": true,
        "boundary_id": bid,
        "ctx_id": cid,
        "hydrated_chunks": 0,
        "hydrated_tokens": if in_l1 { entry.token_ids.len() } else { 0 },
        "tier": if in_l1 { "l1" } else { "cold" },
        "elapsed_ms": 0
    }))
    .into_response()
}

async fn m5_drop_anchor_inner(st: &Arc<ServerState>, boundary_id: &str) -> Response {
    let deleted = st.anchor_registry.remove(boundary_id).is_some();
    Json(json!({"ok": true, "deleted": deleted, "boundary_id": boundary_id})).into_response()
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
    m5_drop_anchor_inner(&st, bid).await
}

async fn oasp_anchor_delete(
    State(st): State<Arc<ServerState>>,
    Path(boundary_id): Path<String>,
) -> Response {
    m5_drop_anchor_inner(&st, &boundary_id).await
}

fn build_sse_response(
    st: Arc<ServerState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    req_id: String,
    model_name: String,
    ctx_id: Option<String>,
) -> Response {
    let created = unix_now();
    let stream = async_stream::stream! {
        let mut parser = Mistral5StreamParser::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::Token(tok) => {
                    let deltas = parser.push_token(tok, &st.chat.tokenizer);
                    for d in deltas {
                        let delta_json = match d {
                            StreamDelta::Reasoning(s) => Some(json!({ "reasoning_content": s })),
                            StreamDelta::Content(s) => Some(json!({ "content": s })),
                            StreamDelta::ToolCallStart { index, id, name } => Some(json!({
                                "tool_calls": [{
                                    "index": index,
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": "" }
                                }]
                            })),
                            StreamDelta::ToolCallArgs { index, delta } => Some(json!({
                                "tool_calls": [{
                                    "index": index,
                                    "function": { "arguments": delta }
                                }]
                            })),
                            StreamDelta::ToolCallComplete { .. } => None,
                        };
                        let Some(delta_json) = delta_json else { continue; };
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{ "index": 0, "delta": delta_json, "finish_reason": Value::Null }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                }
                EngineEvent::Done { prompt_tokens, cached_tokens, completion_tokens, prefill_s, decode_s, finish_reason } => {
                    for d in parser.finish() {
                        let delta_json = match d {
                            StreamDelta::Reasoning(s) => Some(json!({ "reasoning_content": s })),
                            StreamDelta::Content(s) => Some(json!({ "content": s })),
                            StreamDelta::ToolCallStart { index, id, name } => Some(json!({
                                "tool_calls": [{
                                    "index": index,
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": "" }
                                }]
                            })),
                            StreamDelta::ToolCallArgs { index, delta } => Some(json!({
                                "tool_calls": [{
                                    "index": index,
                                    "function": { "arguments": delta }
                                }]
                            })),
                            StreamDelta::ToolCallComplete { .. } => None,
                        };
                        let Some(delta_json) = delta_json else { continue; };
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{ "index": 0, "delta": delta_json, "finish_reason": Value::Null }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                    let fr = if parser.tool_call_count() > 0 { "tool_calls".to_string() } else { finish_reason };
                    st.total_prompt_tokens.fetch_add(prompt_tokens as u64, Ordering::Relaxed);
                    st.total_cached_tokens.fetch_add(cached_tokens as u64, Ordering::Relaxed);
                    st.total_completion_tokens.fetch_add(completion_tokens as u64, Ordering::Relaxed);
                    let mut final_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "index": 0, "delta": {}, "finish_reason": fr }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_tokens },
                        },
                        "timings": {
                            "prefill_ms": prefill_s * 1000.0,
                            "decode_ms": decode_s * 1000.0,
                        }
                    });
                    if let Some(cid) = &ctx_id {
                        final_chunk["context_id"] = json!(cid);
                    }
                    yield Ok::<Event, Infallible>(Event::default().data(final_chunk.to_string()));
                    yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                    break;
                }
                EngineEvent::Error(err) => {
                    yield Ok::<Event, Infallible>(Event::default().data(json!({"error": err}).to_string()));
                    break;
                }
            }
        }
    };
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

async fn build_json_response(
    st: Arc<ServerState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    req_id: String,
    model_name: String,
    ctx_id: Option<String>,
) -> Response {
    let created = unix_now();
    let mut parser = Mistral5StreamParser::new();
    let mut reasoning = String::new();
    let mut content = String::new();

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Token(tok) => {
                for d in parser.push_token(tok, &st.chat.tokenizer) {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. } | StreamDelta::ToolCallComplete { .. } => {}
                    }
                }
            }
            EngineEvent::Done { prompt_tokens, cached_tokens, completion_tokens, prefill_s, decode_s, finish_reason } => {
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. } | StreamDelta::ToolCallComplete { .. } => {}
                    }
                }
                let tcs = parser.finalize();
                let fr = if !tcs.is_empty() { "tool_calls".to_string() } else { finish_reason };
                let tc_json: Vec<Value> = tcs.iter().map(tool_call_to_openai_json).collect();

                st.total_prompt_tokens.fetch_add(prompt_tokens as u64, Ordering::Relaxed);
                st.total_cached_tokens.fetch_add(cached_tokens as u64, Ordering::Relaxed);
                st.total_completion_tokens.fetch_add(completion_tokens as u64, Ordering::Relaxed);

                let mut msg = json!({ "role": "assistant", "content": content });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = json!(reasoning);
                }
                if !tc_json.is_empty() {
                    msg["tool_calls"] = json!(tc_json);
                }
                let mut resp = json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{ "index": 0, "message": msg, "finish_reason": fr }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens },
                    },
                    "timings": {
                        "prefill_ms": prefill_s * 1000.0,
                        "decode_ms": decode_s * 1000.0,
                    }
                });
                if let Some(cid) = ctx_id {
                    resp["context_id"] = json!(cid);
                }
                return Json(resp).into_response();
            }
            EngineEvent::Error(err) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": err}))).into_response();
            }
        }
    }
    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "engine stream ended unexpectedly"}))).into_response()
}
