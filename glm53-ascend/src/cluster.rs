//! Pure-Rust TCP Rendezvous & Lockstep Cross-Node Control Plane for Multi-Node Ascend 910B1 RoCE HCCL.
//!
//! Coordinates two 8× Ascend 910B1 servers (`16` NPUs total) for:
//! - `ClusterPerf` (`DP1 / TP16 / EP16`): single 16-rank RoCE HCCL communicator (`ep_comm == tp_comm`),
//!   ~25 GiB weights/card, >350K KV token pool.
//! - `ClusterThroughput` (`DP2 / TP8 / EP16`): intra-node HCCS `TP8` on each server (`DP0` on Node 0,
//!   `DP1` on Node 1) + cross-node 16-rank RoCE `EP16` communicator used solely for MoE collectives.
//!
//! Wire framing (`TCP_NODELAY`):
//!   `[magic: 4B = b"G53C"][json_len: u32 LE][bin_len: u32 LE][json_bytes][bin_bytes]`
//! Large dense payloads (`HcclRootInfo` 4108 B, optional F32 logits, optional BF16 hidden states)
//! travel in `bin_bytes` as raw little-endian bytes to avoid JSON float formatting overhead.

use crate::cann::ffi::HCCL_ROOT_INFO_BYTES;
use crate::cann::HcclRootInfo;
use crate::config::{ClusterConfig, Glm53Config, ParallelMode};
use crate::model::{
    DecodeSeqInput, DecodeSeqOutput, MtpConfig, MtpSeqSpec, PrefillSeqInput, PrefillSeqOutput,
};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

const FRAME_MAGIC: [u8; 4] = *b"G53C";
const PROTOCOL_VERSION: u32 = 1;
const MAX_JSON_BYTES: usize = 64 * 1024 * 1024;
const MAX_BIN_BYTES: usize = 512 * 1024 * 1024;

// =============================================================================
// Framing helpers
// =============================================================================

fn configure_stream(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true).context("TCP_NODELAY")?;
    Ok(())
}

fn write_frame<T: Serialize>(stream: &mut TcpStream, msg: &T, bin: &[u8]) -> Result<()> {
    let json = serde_json::to_vec(msg).context("serialize cluster frame header")?;
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC);
    hdr[4..8].copy_from_slice(&(json.len() as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(bin.len() as u32).to_le_bytes());
    stream.write_all(&hdr).context("write cluster frame hdr")?;
    stream.write_all(&json).context("write cluster frame json")?;
    if !bin.is_empty() {
        stream.write_all(bin).context("write cluster frame bin")?;
    }
    stream.flush().context("flush cluster frame")?;
    Ok(())
}

fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> Result<(T, Vec<u8>)> {
    let mut hdr = [0u8; 12];
    stream
        .read_exact(&mut hdr)
        .context("read cluster frame hdr (peer closed?)")?;
    if hdr[0..4] != FRAME_MAGIC {
        bail!(
            "Cluster frame magic mismatch: expected {:?}, got {:?}",
            FRAME_MAGIC,
            &hdr[0..4]
        );
    }
    let json_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let bin_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    if json_len > MAX_JSON_BYTES || bin_len > MAX_BIN_BYTES {
        bail!("Cluster frame exceeds limits: json={json_len} bin={bin_len}");
    }
    let mut json = vec![0u8; json_len];
    stream
        .read_exact(&mut json)
        .context("read cluster frame json")?;
    let mut bin = vec![0u8; bin_len];
    if bin_len > 0 {
        stream
            .read_exact(&mut bin)
            .context("read cluster frame bin")?;
    }
    let msg: T = serde_json::from_slice(&json).context("deserialize cluster frame header")?;
    Ok((msg, bin))
}

fn append_f32_le(dst: &mut Vec<u8>, src: &[f32]) {
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn take_f32_le(bin: &[u8], off: &mut usize, count: usize) -> Result<Vec<f32>> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("f32 payload length overflow"))?;
    if *off + nbytes > bin.len() {
        bail!(
            "Truncated f32 binary payload: need {} bytes at {}, have {}",
            nbytes,
            *off,
            bin.len()
        );
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bin[*off..*off + nbytes].chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    *off += nbytes;
    Ok(out)
}

fn append_u16_le(dst: &mut Vec<u8>, src: &[u16]) {
    dst.reserve(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn take_u16_le(bin: &[u8], off: &mut usize, count: usize) -> Result<Vec<u16>> {
    let nbytes = count
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("u16 payload length overflow"))?;
    if *off + nbytes > bin.len() {
        bail!(
            "Truncated u16 binary payload: need {} bytes at {}, have {}",
            nbytes,
            *off,
            bin.len()
        );
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bin[*off..*off + nbytes].chunks_exact(2) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    *off += nbytes;
    Ok(out)
}

// =============================================================================
// Handshake & KV negotiation messages
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelFingerprint {
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub n_routed_experts: usize,
    pub load_mtp: bool,
}

impl ModelFingerprint {
    pub fn from_cfg(cfg: &Glm53Config, load_mtp: bool) -> Self {
        Self {
            num_hidden_layers: cfg.num_hidden_layers,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            n_routed_experts: cfg.n_routed_experts,
            load_mtp,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerHello {
    protocol_version: u32,
    mode: ParallelMode,
    nnodes: usize,
    node_rank: usize,
    local_world_size: usize,
    model: ModelFingerprint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum MasterBootstrap {
    Ok {
        protocol_version: u32,
    },
    Reject {
        reason: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerMemReport {
    node_rank: usize,
    min_free_hbm: usize,
    recommended_blocks: usize,
    has_mtp: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MasterKvPlan {
    num_kv_blocks: usize,
    mtp_enabled: bool,
}

// =============================================================================
// Runtime Lockstep Step Commands & Compact Binary Responses
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ClusterStepCmd {
    Prefill {
        dp_batches: Vec<Vec<PrefillSeqInput>>,
        save_hidden_for_mtp: bool,
    },
    DecodeStep {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
        save_hidden_for_mtp: bool,
    },
    MtpSyncAndDraft {
        dp_seqs: Vec<Vec<MtpSeqSpec>>,
        k_draft: usize,
    },
    ProfileDecode {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
    },
    SetMtpConfig {
        cfg: MtpConfig,
    },
    SetDisableGraph {
        disable: bool,
    },
    ProbeMoeAmax {
        dp_batches: Vec<Vec<DecodeSeqInput>>,
        q_len: usize,
    },
    Shutdown,
}

/// Wire header for `PrefillSeqOutput` (dense arrays stored in `bin` tail).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct WirePrefillSeqOut {
    greedy_token: i32,
    greedy_logit: f32,
    logits_len: usize,
    hidden_len: usize,
}

/// Wire header for `DecodeSeqOutput` (dense logits arrays stored in `bin` tail).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct WireDecodeSeqOut {
    greedy_tokens: Vec<i32>,
    greedy_logits: Vec<f32>,
    logits_rows: usize,
    logits_cols: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireStepResp {
    Prefill(Vec<(usize, Vec<WirePrefillSeqOut>)>),
    DecodeStep(Vec<(usize, Vec<WireDecodeSeqOut>)>),
    MtpSyncAndDraft(Vec<(usize, Vec<Vec<i32>>)>),
    Ack,
    Err(String),
}

#[derive(Clone, Debug)]
pub enum ClusterStepResp {
    Prefill(Vec<(usize, Vec<PrefillSeqOutput>)>),
    DecodeStep(Vec<(usize, Vec<DecodeSeqOutput>)>),
    MtpSyncAndDraft(Vec<(usize, Vec<Vec<i32>>)>),
    Ack,
    Err(String),
}

impl ClusterStepResp {
    fn encode(&self) -> (WireStepResp, Vec<u8>) {
        let mut bin = Vec::new();
        match self {
            Self::Prefill(dp_outs) => {
                let mut w_all = Vec::with_capacity(dp_outs.len());
                for (dp_rank, outs) in dp_outs {
                    let mut w_outs = Vec::with_capacity(outs.len());
                    for o in outs {
                        let logits_len = if let Some(ref l) = o.logits {
                            append_f32_le(&mut bin, l);
                            l.len()
                        } else {
                            0
                        };
                        let hidden_len = if let Some(ref h) = o.last_hidden_bf16 {
                            append_u16_le(&mut bin, h);
                            h.len()
                        } else {
                            0
                        };
                        w_outs.push(WirePrefillSeqOut {
                            greedy_token: o.greedy_token,
                            greedy_logit: o.greedy_logit,
                            logits_len,
                            hidden_len,
                        });
                    }
                    w_all.push((*dp_rank, w_outs));
                }
                (WireStepResp::Prefill(w_all), bin)
            }
            Self::DecodeStep(dp_outs) => {
                let mut w_all = Vec::with_capacity(dp_outs.len());
                for (dp_rank, outs) in dp_outs {
                    let mut w_outs = Vec::with_capacity(outs.len());
                    for o in outs {
                        let (logits_rows, logits_cols) = if let Some(ref rows) = o.logits {
                            let cols = rows.first().map(|r| r.len()).unwrap_or(0);
                            for row in rows {
                                debug_assert_eq!(row.len(), cols);
                                append_f32_le(&mut bin, row);
                            }
                            (rows.len(), cols)
                        } else {
                            (0, 0)
                        };
                        w_outs.push(WireDecodeSeqOut {
                            greedy_tokens: o.greedy_tokens.clone(),
                            greedy_logits: o.greedy_logits.clone(),
                            logits_rows,
                            logits_cols,
                        });
                    }
                    w_all.push((*dp_rank, w_outs));
                }
                (WireStepResp::DecodeStep(w_all), bin)
            }
            Self::MtpSyncAndDraft(dp_outs) => (WireStepResp::MtpSyncAndDraft(dp_outs.clone()), bin),
            Self::Ack => (WireStepResp::Ack, bin),
            Self::Err(e) => (WireStepResp::Err(e.clone()), bin),
        }
    }

    fn decode(wire: WireStepResp, bin: &[u8]) -> Result<Self> {
        let mut off = 0usize;
        match wire {
            WireStepResp::Prefill(dp_outs) => {
                let mut out = Vec::with_capacity(dp_outs.len());
                for (dp_rank, w_outs) in dp_outs {
                    let mut seqs = Vec::with_capacity(w_outs.len());
                    for w in w_outs {
                        let logits = if w.logits_len > 0 {
                            Some(take_f32_le(bin, &mut off, w.logits_len)?)
                        } else {
                            None
                        };
                        let last_hidden_bf16 = if w.hidden_len > 0 {
                            Some(take_u16_le(bin, &mut off, w.hidden_len)?)
                        } else {
                            None
                        };
                        seqs.push(PrefillSeqOutput {
                            greedy_token: w.greedy_token,
                            greedy_logit: w.greedy_logit,
                            logits,
                            last_hidden_bf16,
                        });
                    }
                    out.push((dp_rank, seqs));
                }
                Ok(Self::Prefill(out))
            }
            WireStepResp::DecodeStep(dp_outs) => {
                let mut out = Vec::with_capacity(dp_outs.len());
                for (dp_rank, w_outs) in dp_outs {
                    let mut seqs = Vec::with_capacity(w_outs.len());
                    for w in w_outs {
                        let logits = if w.logits_rows > 0 {
                            let mut rows = Vec::with_capacity(w.logits_rows);
                            for _ in 0..w.logits_rows {
                                rows.push(take_f32_le(bin, &mut off, w.logits_cols)?);
                            }
                            Some(rows)
                        } else {
                            None
                        };
                        seqs.push(DecodeSeqOutput {
                            greedy_tokens: w.greedy_tokens,
                            greedy_logits: w.greedy_logits,
                            logits,
                        });
                    }
                    out.push((dp_rank, seqs));
                }
                Ok(Self::DecodeStep(out))
            }
            WireStepResp::MtpSyncAndDraft(v) => Ok(Self::MtpSyncAndDraft(v)),
            WireStepResp::Ack => Ok(Self::Ack),
            WireStepResp::Err(e) => Ok(Self::Err(e)),
        }
    }
}

// =============================================================================
// Master (Node 0) & Worker (Node 1..nnodes-1) Control Plane Handles
// =============================================================================

pub struct ClusterMaster {
    peers: Vec<(usize, TcpStream)>,
    pub bound_addr: String,
}

impl ClusterMaster {
    /// Bind TCP rendezvous listener, accept all `nnodes - 1` worker nodes, validate model/mode,
    /// and distribute `ep_root_info` (4108 B) so all nodes can enter `HcclCommInitRootInfo` together.
    pub fn accept_and_bootstrap(
        cluster: &ClusterConfig,
        mode: ParallelMode,
        model: &ModelFingerprint,
        ep_root_info: &HcclRootInfo,
    ) -> Result<Self> {
        let bind_addr = cluster
            .master_addr
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("master_addr required for multi-node bootstrap"))?;
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("Failed binding cluster master on {bind_addr}"))?;
        let bound_addr = listener.local_addr()?.to_string();
        let expected_workers = cluster.nnodes - 1;
        tracing::info!(
            "Cluster master (node 0) listening on {bound_addr} | waiting for {expected_workers} worker node(s) ({})",
            mode.name()
        );

        let mut peers: Vec<(usize, TcpStream)> = Vec::with_capacity(expected_workers);
        while peers.len() < expected_workers {
            let (mut stream, peer_addr) = listener
                .accept()
                .context("accept cluster worker connection")?;
            configure_stream(&stream)?;
            let (hello, _bin): (WorkerHello, Vec<u8>) = read_frame(&mut stream)?;

            let mut reject_reason: Option<String> = None;
            if hello.protocol_version != PROTOCOL_VERSION {
                reject_reason = Some(format!(
                    "protocol version mismatch (master={PROTOCOL_VERSION}, worker={})",
                    hello.protocol_version
                ));
            } else if hello.mode != mode {
                reject_reason = Some(format!(
                    "mode mismatch (master={}, worker={})",
                    mode.name(),
                    hello.mode.name()
                ));
            } else if hello.nnodes != cluster.nnodes {
                reject_reason = Some(format!(
                    "nnodes mismatch (master={}, worker={})",
                    cluster.nnodes, hello.nnodes
                ));
            } else if hello.node_rank == 0 || hello.node_rank >= cluster.nnodes {
                reject_reason = Some(format!("invalid worker node_rank={}", hello.node_rank));
            } else if peers.iter().any(|(r, _)| *r == hello.node_rank) {
                reject_reason = Some(format!("duplicate worker node_rank={}", hello.node_rank));
            } else if hello.local_world_size != mode.local_world_size() {
                reject_reason = Some(format!(
                    "local_world_size mismatch (master={}, worker={})",
                    mode.local_world_size(),
                    hello.local_world_size
                ));
            } else if hello.model.num_hidden_layers != model.num_hidden_layers
                || hello.model.vocab_size != model.vocab_size
                || hello.model.hidden_size != model.hidden_size
                || hello.model.n_routed_experts != model.n_routed_experts
                || hello.model.load_mtp != model.load_mtp
            {
                reject_reason = Some(format!(
                    "model config mismatch: master={model:?}, worker={:?}",
                    hello.model
                ));
            }

            if let Some(reason) = reject_reason {
                let _ = write_frame(&mut stream, &MasterBootstrap::Reject { reason: reason.clone() }, &[]);
                bail!("Rejected worker node from {peer_addr}: {reason}");
            }

            tracing::info!(
                "Cluster worker node {} joined from {peer_addr} (mode={}, local_gpus={})",
                hello.node_rank,
                mode.name(),
                hello.local_world_size
            );
            peers.push((hello.node_rank, stream));
        }

        peers.sort_by_key(|(rank, _)| *rank);
        for (rank, stream) in &mut peers {
            write_frame(
                stream,
                &MasterBootstrap::Ok {
                    protocol_version: PROTOCOL_VERSION,
                },
                &ep_root_info.internal,
            )
            .with_context(|| format!("send HcclRootInfo bootstrap to worker node {rank}"))?;
        }
        Ok(Self { peers, bound_addr })
    }

    /// Collect each worker's local free-HBM-recommended KV block count, take the cluster-wide
    /// minimum (or `override_kv_blocks`), and broadcast the agreed `(num_kv_blocks, mtp_enabled)`.
    pub fn negotiate_kv_plan(
        &mut self,
        local_blocks: usize,
        local_has_mtp: bool,
        override_kv_blocks: Option<usize>,
    ) -> Result<(usize, bool)> {
        let mut min_blocks = local_blocks;
        let mut all_mtp = local_has_mtp;
        for (rank, stream) in &mut self.peers {
            let (rep, _): (WorkerMemReport, Vec<u8>) = read_frame(stream)
                .with_context(|| format!("read KV memory report from worker node {rank}"))?;
            tracing::info!(
                "Worker node {} HBM report: min_free={:.2} GiB, recommended_kv_blocks={}, mtp={}",
                rep.node_rank,
                rep.min_free_hbm as f64 / (1024.0 * 1024.0 * 1024.0),
                rep.recommended_blocks,
                rep.has_mtp
            );
            min_blocks = min_blocks.min(rep.recommended_blocks);
            all_mtp &= rep.has_mtp;
        }
        let agreed_blocks = override_kv_blocks.unwrap_or(min_blocks);
        let plan = MasterKvPlan {
            num_kv_blocks: agreed_blocks,
            mtp_enabled: all_mtp,
        };
        for (rank, stream) in &mut self.peers {
            write_frame(stream, &plan, &[])
                .with_context(|| format!("send KV plan to worker node {rank}"))?;
        }
        Ok((agreed_blocks, all_mtp))
    }

    /// Broadcast a lockstep `ClusterStepCmd` to every worker node BEFORE executing locally so all
    /// nodes enter HCCL collectives concurrently.
    pub fn broadcast_cmd(&mut self, cmd: &ClusterStepCmd) -> Result<()> {
        for (rank, stream) in &mut self.peers {
            write_frame(stream, cmd, &[])
                .with_context(|| format!("send cluster step command to worker node {rank}"))?;
        }
        Ok(())
    }

    /// Read the lockstep `ClusterStepResp` from every worker node after local NPU execution completes.
    pub fn collect_resps(&mut self) -> Result<Vec<(usize, ClusterStepResp)>> {
        let mut out = Vec::with_capacity(self.peers.len());
        for (rank, stream) in &mut self.peers {
            let (wire, bin): (WireStepResp, Vec<u8>) = read_frame(stream)
                .with_context(|| format!("read cluster step response from worker node {rank}"))?;
            let resp = ClusterStepResp::decode(wire, &bin)?;
            if let ClusterStepResp::Err(ref msg) = resp {
                bail!("Cluster worker node {rank} step error: {msg}");
            }
            out.push((*rank, resp));
        }
        Ok(out)
    }
}

pub struct ClusterWorker {
    stream: TcpStream,
    pub node_rank: usize,
}

impl ClusterWorker {
    /// Connect to master node with bounded retry, send model/mode handshake, and receive the
    /// shared 4108-byte `HcclRootInfo` for cross-node `HcclCommInitRootInfo`.
    pub fn connect_and_bootstrap(
        cluster: &ClusterConfig,
        mode: ParallelMode,
        model: &ModelFingerprint,
    ) -> Result<(Self, HcclRootInfo)> {
        let master_addr = cluster
            .master_addr
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("master_addr required for cluster worker"))?;
        let deadline = Instant::now() + Duration::from_secs(cluster.connect_timeout_secs.max(1));
        tracing::info!(
            "Cluster worker (node {}) connecting to master {master_addr} (timeout={}s)...",
            cluster.node_rank,
            cluster.connect_timeout_secs
        );

        let mut stream = loop {
            match TcpStream::connect(master_addr) {
                Ok(s) => break s,
                Err(e) => {
                    if Instant::now() >= deadline {
                        bail!(
                            "Timed out connecting worker node {} to master {master_addr}: {e}",
                            cluster.node_rank
                        );
                    }
                    std::thread::sleep(Duration::from_millis(500));
                }
            }
        };
        configure_stream(&stream)?;

        let hello = WorkerHello {
            protocol_version: PROTOCOL_VERSION,
            mode,
            nnodes: cluster.nnodes,
            node_rank: cluster.node_rank,
            local_world_size: mode.local_world_size(),
            model: model.clone(),
        };
        write_frame(&mut stream, &hello, &[])?;

        let (boot, bin): (MasterBootstrap, Vec<u8>) = read_frame(&mut stream)?;
        match boot {
            MasterBootstrap::Ok { protocol_version } => {
                if protocol_version != PROTOCOL_VERSION {
                    bail!("Master protocol mismatch: {protocol_version}");
                }
                if bin.len() != HCCL_ROOT_INFO_BYTES {
                    bail!(
                        "Expected {HCCL_ROOT_INFO_BYTES}-byte HcclRootInfo from master, got {} bytes",
                        bin.len()
                    );
                }
                let mut root_info = HcclRootInfo::default();
                root_info.internal.copy_from_slice(&bin);
                tracing::info!(
                    "Cluster worker (node {}) received {}-byte HcclRootInfo from master {master_addr}",
                    cluster.node_rank,
                    HCCL_ROOT_INFO_BYTES
                );
                Ok((
                    Self {
                        stream,
                        node_rank: cluster.node_rank,
                    },
                    root_info,
                ))
            }
            MasterBootstrap::Reject { reason } => {
                bail!("Master rejected worker node {}: {reason}", cluster.node_rank);
            }
        }
    }

    pub fn report_and_receive_kv_plan(
        &mut self,
        min_free_hbm: usize,
        recommended_blocks: usize,
        has_mtp: bool,
    ) -> Result<(usize, bool)> {
        let rep = WorkerMemReport {
            node_rank: self.node_rank,
            min_free_hbm,
            recommended_blocks,
            has_mtp,
        };
        write_frame(&mut self.stream, &rep, &[])?;
        let (plan, _): (MasterKvPlan, Vec<u8>) = read_frame(&mut self.stream)?;
        Ok((plan.num_kv_blocks, plan.mtp_enabled))
    }

    pub fn recv_cmd(&mut self) -> Result<ClusterStepCmd> {
        let (cmd, _): (ClusterStepCmd, Vec<u8>) = read_frame(&mut self.stream)?;
        Ok(cmd)
    }

    pub fn send_resp(&mut self, resp: &ClusterStepResp) -> Result<()> {
        let (wire, bin) = resp.encode();
        write_frame(&mut self.stream, &wire, &bin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_model(load_mtp: bool) -> ModelFingerprint {
        ModelFingerprint {
            num_hidden_layers: 78,
            vocab_size: 154_880,
            hidden_size: 6_144,
            n_routed_experts: 256,
            load_mtp,
        }
    }

    #[test]
    fn tcp_rendezvous_and_cluster_throughput_binary_roundtrip() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let mut expected_root = HcclRootInfo::default();
        for (i, b) in expected_root.internal.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        let root_clone = expected_root.clone();
        let addr_m = addr.clone();

        let master_thread = std::thread::spawn(move || -> Result<()> {
            let cfg = ClusterConfig {
                nnodes: 2,
                node_rank: 0,
                master_addr: Some(addr_m),
                connect_timeout_secs: 10,
            };
            let mut master = ClusterMaster::accept_and_bootstrap(
                &cfg,
                ParallelMode::ClusterThroughput,
                &dummy_model(true),
                &root_clone,
            )?;

            // Node 0 has 3000 blocks, Node 1 has 2840 blocks -> agreed must be min = 2840
            let (kv_blocks, mtp_ok) = master.negotiate_kv_plan(3000, true, None)?;
            assert_eq!(kv_blocks, 2840);
            assert!(mtp_ok);

            // Step 1: Prefill with logits + hidden binary tail
            master.broadcast_cmd(&ClusterStepCmd::Prefill {
                dp_batches: vec![
                    vec![],
                    vec![PrefillSeqInput {
                        token_ids: vec![1, 2, 3],
                        start_pos: 0,
                        block_table: vec![1],
                        want_hidden: true,
                        want_logits: true,
                        next_token_hint: None,
                    }],
                ],
                save_hidden_for_mtp: true,
            })?;
            let resps = master.collect_resps()?;
            assert_eq!(resps.len(), 1);
            match &resps[0].1 {
                ClusterStepResp::Prefill(v) => {
                    assert_eq!(v.len(), 1);
                    assert_eq!(v[0].0, 1); // DP rank 1 on Node 1
                    assert_eq!(v[0].1[0].greedy_token, 4242);
                    assert_eq!(v[0].1[0].logits.as_ref().unwrap(), &vec![0.25, -1.5, 9.75]);
                    assert_eq!(v[0].1[0].last_hidden_bf16.as_ref().unwrap(), &vec![0x3F80u16, 0x4000u16]);
                }
                other => panic!("unexpected prefill resp: {other:?}"),
            }

            // Step 2: DecodeStep with q_len=4 logits binary tail
            master.broadcast_cmd(&ClusterStepCmd::DecodeStep {
                dp_batches: vec![vec![], vec![]],
                q_len: 4,
                save_hidden_for_mtp: true,
            })?;
            let resps = master.collect_resps()?;
            match &resps[0].1 {
                ClusterStepResp::DecodeStep(v) => {
                    assert_eq!(v[0].0, 1);
                    assert_eq!(v[0].1[0].greedy_tokens, vec![10, 20, 30, 40]);
                    let logits = v[0].1[0].logits.as_ref().unwrap();
                    assert_eq!(logits.len(), 2);
                    assert_eq!(logits[0], vec![1.0, 2.0, 3.0]);
                    assert_eq!(logits[1], vec![-4.5, 5.5, 6.5]);
                }
                other => panic!("unexpected decode resp: {other:?}"),
            }

            // Step 3: Shutdown
            master.broadcast_cmd(&ClusterStepCmd::Shutdown)?;
            let resps = master.collect_resps()?;
            assert!(matches!(resps[0].1, ClusterStepResp::Ack));
            Ok(())
        });

        let worker_cfg = ClusterConfig {
            nnodes: 2,
            node_rank: 1,
            master_addr: Some(addr),
            connect_timeout_secs: 10,
        };
        let (mut worker, got_root) = ClusterWorker::connect_and_bootstrap(
            &worker_cfg,
            ParallelMode::ClusterThroughput,
            &dummy_model(true),
        )
        .unwrap();
        assert_eq!(got_root.internal, expected_root.internal);

        let (kv_blocks, mtp_ok) = worker
            .report_and_receive_kv_plan(34 * 1024 * 1024 * 1024, 2840, true)
            .unwrap();
        assert_eq!(kv_blocks, 2840);
        assert!(mtp_ok);

        // Handle 3 commands in lockstep
        match worker.recv_cmd().unwrap() {
            ClusterStepCmd::Prefill { .. } => {
                worker
                    .send_resp(&ClusterStepResp::Prefill(vec![(
                        1,
                        vec![PrefillSeqOutput {
                            greedy_token: 4242,
                            greedy_logit: 12.5,
                            logits: Some(vec![0.25, -1.5, 9.75]),
                            last_hidden_bf16: Some(vec![0x3F80u16, 0x4000u16]),
                        }],
                    )]))
                    .unwrap();
            }
            other => panic!("expected Prefill, got {other:?}"),
        }
        match worker.recv_cmd().unwrap() {
            ClusterStepCmd::DecodeStep { q_len, .. } => {
                assert_eq!(q_len, 4);
                worker
                    .send_resp(&ClusterStepResp::DecodeStep(vec![(
                        1,
                        vec![DecodeSeqOutput {
                            greedy_tokens: vec![10, 20, 30, 40],
                            greedy_logits: vec![1.0, 2.0, 3.0, 4.0],
                            logits: Some(vec![vec![1.0, 2.0, 3.0], vec![-4.5, 5.5, 6.5]]),
                        }],
                    )]))
                    .unwrap();
            }
            other => panic!("expected DecodeStep, got {other:?}"),
        }
        match worker.recv_cmd().unwrap() {
            ClusterStepCmd::Shutdown => {
                worker.send_resp(&ClusterStepResp::Ack).unwrap();
            }
            other => panic!("expected Shutdown, got {other:?}"),
        }

        master_thread.join().unwrap().unwrap();
    }

    #[test]
    fn tcp_rendezvous_rejects_mismatched_mode() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let addr_m = addr.clone();
        let master_thread = std::thread::spawn(move || {
            let cfg = ClusterConfig {
                nnodes: 2,
                node_rank: 0,
                master_addr: Some(addr_m),
                connect_timeout_secs: 10,
            };
            ClusterMaster::accept_and_bootstrap(
                &cfg,
                ParallelMode::ClusterPerf,
                &dummy_model(true),
                &HcclRootInfo::default(),
            )
        });

        let worker_cfg = ClusterConfig {
            nnodes: 2,
            node_rank: 1,
            master_addr: Some(addr),
            connect_timeout_secs: 10,
        };
        let worker_res = ClusterWorker::connect_and_bootstrap(
            &worker_cfg,
            ParallelMode::ClusterThroughput,
            &dummy_model(true),
        );
        assert!(worker_res.is_err());
        assert!(master_thread.join().unwrap().is_err());
    }
}
