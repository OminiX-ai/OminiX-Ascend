//! Pure-Rust TCP & Pure-RoCE HCCL Rendezvous & Lockstep Cross-Node Control Plane for Multi-Node Ascend 910B.
//!
//! Coordinates arbitrary `nnodes × local_npus` homogeneous Ascend 910B servers (`ParallelPlan`)
//! with intra-node HCCS `TP` groups per server + cross-node RoCE `EP` MoE collectives:
//! - Default TCP mode (`DSV41_MASTER_ADDR`): parallel `rayon` master-to-worker TCP fan-out/fan-in
//!   + 4108-byte `HcclRootInfo` bootstrap.
//! - Pure-RoCE rank-table mode (`DSV41_RANK_TABLE_FILE`): initializes the cross-node EP comm ONCE
//!   per NPU device via `HcclCommInitClusterInfo` and reuses `ep_comms[0].comm` (`global_rank 0` <->
//!   worker `local_rank 0` ranks) via `HcclSend`/`HcclRecv` strictly between lockstep forward steps
//!   (zero host TCP dependency, zero duplicate port-60000 bind).
//!
//! Wire framing (`TCP_NODELAY` / RoCE uint8 packets):
//!   `[magic: 4B = b"D41C"][json_len: u32 LE][bin_len: u32 LE][json_bytes][bin_bytes]`
//! Large dense payloads (`HcclRootInfo` 4108 B, binary `StepBatch`, optional F32 full_logits) travel
//! in `bin_bytes` as raw little-endian bytes to avoid JSON float/integer formatting overhead.

use crate::cann::ffi::{
    aclrtCreateStream, aclrtDestroyStream, aclrtFree, aclrtMalloc, aclrtMemcpy, aclrtSetDevice,
    aclrtSynchronizeStream, AclrtStream, HcclComm, HcclRecv, HcclSend, ACL_MEMCPY_DEVICE_TO_HOST,
    ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEM_MALLOC_HUGE_FIRST, ACL_SUCCESS, HCCL_DATA_TYPE_UINT8,
    HCCL_ROOT_INFO_BYTES, HCCL_SUCCESS,
};
use crate::cann::HcclRootInfo;
use crate::config::{ClusterConfig, ModelConfig, ParallelPlan};
use crate::dspark::DsparkProposeBatch;
use crate::kdn_bridge::AscendChunkBlocks;
use crate::model::{StepBatch, StepOutput};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::ptr;
use std::time::{Duration, Instant};

const FRAME_MAGIC: [u8; 4] = *b"D41C";
const PROTOCOL_VERSION: u32 = 2;
const MAX_JSON_BYTES: usize = 64 * 1024 * 1024;
const MAX_BIN_BYTES: usize = 512 * 1024 * 1024;
const ROCE_CTRL_INIT_BUF_BYTES: usize = 4 * 1024 * 1024;

// =============================================================================
// Framing helpers (TCP & Pure NPU RoCE HCCL Control Channel)
// =============================================================================

fn configure_stream(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true).context("TCP_NODELAY")?;
    Ok(())
}

fn encode_packet<T: Serialize>(msg: &T, bin: &[u8]) -> Result<Vec<u8>> {
    let json = serde_json::to_vec(msg).context("serialize cluster frame header")?;
    let mut pkt = Vec::with_capacity(12 + json.len() + bin.len());
    pkt.extend_from_slice(&FRAME_MAGIC);
    pkt.extend_from_slice(&(json.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&json);
    pkt.extend_from_slice(bin);
    Ok(pkt)
}

fn decode_packet<T: for<'de> Deserialize<'de>>(pkt: &[u8]) -> Result<(T, Vec<u8>)> {
    if pkt.len() < 12 {
        bail!("Truncated cluster packet: len={}", pkt.len());
    }
    if pkt[0..4] != FRAME_MAGIC {
        bail!(
            "Cluster frame magic mismatch: expected {:?}, got {:?}",
            FRAME_MAGIC,
            &pkt[0..4]
        );
    }
    let json_len = u32::from_le_bytes(pkt[4..8].try_into().unwrap()) as usize;
    let bin_len = u32::from_le_bytes(pkt[8..12].try_into().unwrap()) as usize;
    if json_len > MAX_JSON_BYTES || bin_len > MAX_BIN_BYTES {
        bail!("Cluster frame exceeds limits: json={json_len} bin={bin_len}");
    }
    if 12 + json_len + bin_len != pkt.len() {
        bail!(
            "Cluster packet length mismatch: header={} actual={}",
            12 + json_len + bin_len,
            pkt.len()
        );
    }
    let msg: T =
        serde_json::from_slice(&pkt[12..12 + json_len]).context("deserialize cluster frame header")?;
    let bin = pkt[12 + json_len..].to_vec();
    Ok((msg, bin))
}

fn write_frame<T: Serialize>(stream: &mut TcpStream, msg: &T, bin: &[u8]) -> Result<()> {
    let pkt = encode_packet(msg, bin)?;
    stream.write_all(&pkt).context("write cluster frame")?;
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

/// Derive a 1-NPU-per-node control rank-table JSON from a full multi-node Huawei rank-table JSON
/// (selecting each server's `device[0]` with `rank_id = server_idx`).
pub fn build_ctrl_rank_table_json(full_json: &str, nnodes: usize) -> Result<String> {
    let v: serde_json::Value =
        serde_json::from_str(full_json).context("parse rank_table_file JSON")?;
    let servers = v
        .get("server_list")
        .and_then(|s| s.as_array())
        .ok_or_else(|| anyhow::anyhow!("rank_table_file missing server_list array"))?;
    anyhow::ensure!(
        servers.len() >= nnodes,
        "rank_table_file has {} servers, need at least nnodes={nnodes}",
        servers.len()
    );
    let mut ctrl_servers = Vec::with_capacity(nnodes);
    for (idx, srv) in servers.iter().take(nnodes).enumerate() {
        let devs = srv
            .get("device")
            .and_then(|d| d.as_array())
            .ok_or_else(|| anyhow::anyhow!("rank_table server[{idx}] missing device array"))?;
        let d0 = devs
            .first()
            .ok_or_else(|| anyhow::anyhow!("rank_table server[{idx}] has empty device array"))?;
        let dev_id = d0
            .get("device_id")
            .and_then(|x| x.as_str())
            .unwrap_or("0");
        let dev_ip = d0
            .get("device_ip")
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow::anyhow!("rank_table server[{idx}].device[0] missing device_ip"))?;
        let server_id = srv
            .get("server_id")
            .and_then(|x| x.as_str())
            .unwrap_or("0.0.0.0");
        ctrl_servers.push(serde_json::json!({
            "server_id": server_id,
            "host_nic_ip": "reserve",
            "device": [{
                "device_id": dev_id,
                "device_ip": dev_ip,
                "rank_id": idx.to_string(),
            }]
        }));
    }
    let out = serde_json::json!({
        "version": "1.0",
        "server_count": nnodes.to_string(),
        "server_list": ctrl_servers,
        "status": "completed",
    });
    serde_json::to_string_pretty(&out).context("serialize control rank_table JSON")
}

/// Pure NPU-RoCE control-plane transport reusing the already-initialized cross-node EP `HcclComm`
/// on device 0 (`global_rank 0` on Node 0 <-> `global_rank = node_rank * local_world_size` on workers),
/// using `HcclSend`/`HcclRecv` strictly between lockstep forward steps (zero concurrent HCCL use,
/// zero second `HcclCommInitClusterInfo`, zero host TCP dependency).
struct HcclRoceChannel {
    device_id: i32,
    /// Non-owning handle to `ep_comms[0].comm` (owned & destroyed by `DeepSeekV41Engine`).
    comm: HcclComm,
    stream: AclrtStream,
    hdr_dev: *mut c_void,
    buf_dev: *mut c_void,
    buf_cap: usize,
}

unsafe impl Send for HcclRoceChannel {}

impl HcclRoceChannel {
    fn from_shared_comm(comm: HcclComm) -> Result<Self> {
        let device_id = 0i32;
        let rc = unsafe { aclrtSetDevice(device_id) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSetDevice(0) failed in HcclRoceChannel: {rc}");
        }
        let mut stream: AclrtStream = ptr::null_mut();
        let rc = unsafe { aclrtCreateStream(&mut stream) };
        if rc != ACL_SUCCESS {
            bail!("aclrtCreateStream failed in HcclRoceChannel: {rc}");
        }
        let mut hdr_dev: *mut c_void = ptr::null_mut();
        let rc = unsafe { aclrtMalloc(&mut hdr_dev, 64, ACL_MEM_MALLOC_HUGE_FIRST) };
        if rc != ACL_SUCCESS {
            unsafe { aclrtDestroyStream(stream) };
            bail!("aclrtMalloc(hdr_dev) failed: {rc}");
        }
        let mut buf_dev: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            aclrtMalloc(&mut buf_dev, ROCE_CTRL_INIT_BUF_BYTES, ACL_MEM_MALLOC_HUGE_FIRST)
        };
        if rc != ACL_SUCCESS {
            unsafe {
                aclrtFree(hdr_dev);
                aclrtDestroyStream(stream);
            }
            bail!("aclrtMalloc(buf_dev) failed: {rc}");
        }
        Ok(Self {
            device_id,
            comm,
            stream,
            hdr_dev,
            buf_dev,
            buf_cap: ROCE_CTRL_INIT_BUF_BYTES,
        })
    }

    fn ensure_buf(&mut self, needed: usize) -> Result<()> {
        if needed <= self.buf_cap {
            return Ok(());
        }
        let new_cap = needed.next_power_of_two().max(ROCE_CTRL_INIT_BUF_BYTES);
        let mut new_ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { aclrtMalloc(&mut new_ptr, new_cap, ACL_MEM_MALLOC_HUGE_FIRST) };
        if rc != ACL_SUCCESS {
            bail!("aclrtMalloc(roce ctrl grow {new_cap}B) failed: {rc}");
        }
        unsafe { aclrtFree(self.buf_dev) };
        self.buf_dev = new_ptr;
        self.buf_cap = new_cap;
        Ok(())
    }

    fn write_packet(&mut self, peer_global_rank: u32, pkt: &[u8]) -> Result<()> {
        let rc = unsafe { aclrtSetDevice(self.device_id) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSetDevice({}) failed: {rc}", self.device_id);
        }
        let len_bytes = (pkt.len() as u64).to_le_bytes();
        let rc = unsafe {
            aclrtMemcpy(
                self.hdr_dev,
                64,
                len_bytes.as_ptr() as *const c_void,
                8,
                ACL_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != ACL_SUCCESS {
            bail!("aclrtMemcpy(H2D hdr) failed: {rc}");
        }
        let hc = unsafe {
            HcclSend(self.hdr_dev, 8, HCCL_DATA_TYPE_UINT8, peer_global_rank, self.comm, self.stream)
        };
        if hc != HCCL_SUCCESS {
            bail!("HcclSend(hdr -> rank {peer_global_rank}) failed: {hc}");
        }
        if !pkt.is_empty() {
            self.ensure_buf(pkt.len())?;
            let rc = unsafe {
                aclrtMemcpy(
                    self.buf_dev,
                    self.buf_cap,
                    pkt.as_ptr() as *const c_void,
                    pkt.len(),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            };
            if rc != ACL_SUCCESS {
                bail!("aclrtMemcpy(H2D payload {}B) failed: {rc}", pkt.len());
            }
            let hc = unsafe {
                HcclSend(
                    self.buf_dev,
                    pkt.len() as u64,
                    HCCL_DATA_TYPE_UINT8,
                    peer_global_rank,
                    self.comm,
                    self.stream,
                )
            };
            if hc != HCCL_SUCCESS {
                bail!(
                    "HcclSend(payload {}B -> rank {peer_global_rank}) failed: {hc}",
                    pkt.len()
                );
            }
        }
        let rc = unsafe { aclrtSynchronizeStream(self.stream) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSynchronizeStream(roce send) failed: {rc}");
        }
        Ok(())
    }

    fn write_frame<T: Serialize>(&mut self, peer_global_rank: u32, msg: &T, bin: &[u8]) -> Result<()> {
        let pkt = encode_packet(msg, bin)?;
        self.write_packet(peer_global_rank, &pkt)
    }

    fn read_frame<T: for<'de> Deserialize<'de>>(
        &mut self,
        peer_global_rank: u32,
    ) -> Result<(T, Vec<u8>)> {
        let rc = unsafe { aclrtSetDevice(self.device_id) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSetDevice({}) failed: {rc}", self.device_id);
        }
        let hc = unsafe {
            HcclRecv(self.hdr_dev, 8, HCCL_DATA_TYPE_UINT8, peer_global_rank, self.comm, self.stream)
        };
        if hc != HCCL_SUCCESS {
            bail!("HcclRecv(hdr <- rank {peer_global_rank}) failed: {hc}");
        }
        let rc = unsafe { aclrtSynchronizeStream(self.stream) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSynchronizeStream(roce recv hdr) failed: {rc}");
        }
        let mut len_bytes = [0u8; 8];
        let rc = unsafe {
            aclrtMemcpy(
                len_bytes.as_mut_ptr() as *mut c_void,
                8,
                self.hdr_dev,
                8,
                ACL_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != ACL_SUCCESS {
            bail!("aclrtMemcpy(D2H hdr) failed: {rc}");
        }
        let pkt_len = u64::from_le_bytes(len_bytes) as usize;
        if pkt_len < 12 || pkt_len > MAX_JSON_BYTES + MAX_BIN_BYTES + 12 {
            bail!("Invalid RoCE cluster packet length: {pkt_len}");
        }
        self.ensure_buf(pkt_len)?;
        let hc = unsafe {
            HcclRecv(
                self.buf_dev,
                pkt_len as u64,
                HCCL_DATA_TYPE_UINT8,
                peer_global_rank,
                self.comm,
                self.stream,
            )
        };
        if hc != HCCL_SUCCESS {
            bail!(
                "HcclRecv(payload {}B <- rank {peer_global_rank}) failed: {hc}",
                pkt_len
            );
        }
        let rc = unsafe { aclrtSynchronizeStream(self.stream) };
        if rc != ACL_SUCCESS {
            bail!("aclrtSynchronizeStream(roce recv payload) failed: {rc}");
        }
        let mut pkt = vec![0u8; pkt_len];
        let rc = unsafe {
            aclrtMemcpy(
                pkt.as_mut_ptr() as *mut c_void,
                pkt_len,
                self.buf_dev,
                pkt_len,
                ACL_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != ACL_SUCCESS {
            bail!("aclrtMemcpy(D2H payload {}B) failed: {rc}", pkt_len);
        }
        decode_packet(&pkt)
    }
}

impl Drop for HcclRoceChannel {
    fn drop(&mut self) {
        unsafe {
            let _ = aclrtSetDevice(self.device_id);
            if !self.buf_dev.is_null() {
                let _ = aclrtFree(self.buf_dev);
            }
            if !self.hdr_dev.is_null() {
                let _ = aclrtFree(self.hdr_dev);
            }
            if !self.stream.is_null() {
                let _ = aclrtDestroyStream(self.stream);
            }
        }
    }
}

fn append_f32_le(dst: &mut Vec<u8>, src: &[f32]) {
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn append_u32_le(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

fn append_i32_slice_le(dst: &mut Vec<u8>, src: &[i32]) {
    append_u32_le(dst, src.len() as u32);
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn append_usize_slice_le(dst: &mut Vec<u8>, src: &[usize]) {
    append_u32_le(dst, src.len() as u32);
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.extend_from_slice(&(v as u32).to_le_bytes());
    }
}

fn take_u32_le(bin: &[u8], off: &mut usize) -> Result<u32> {
    if *off + 4 > bin.len() {
        bail!("Truncated u32 binary payload at {} (len={})", *off, bin.len());
    }
    let v = u32::from_le_bytes([bin[*off], bin[*off + 1], bin[*off + 2], bin[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn take_i32_slice_le(bin: &[u8], off: &mut usize) -> Result<Vec<i32>> {
    let count = take_u32_le(bin, off)? as usize;
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("i32 slice length overflow"))?;
    if *off + nbytes > bin.len() {
        bail!("Truncated i32 slice: need {nbytes}B at {} (len={})", *off, bin.len());
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bin[*off..*off + nbytes].chunks_exact(4) {
        out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    *off += nbytes;
    Ok(out)
}

fn take_usize_slice_le(bin: &[u8], off: &mut usize) -> Result<Vec<usize>> {
    let count = take_u32_le(bin, off)? as usize;
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("usize slice length overflow"))?;
    if *off + nbytes > bin.len() {
        bail!("Truncated usize slice: need {nbytes}B at {} (len={})", *off, bin.len());
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bin[*off..*off + nbytes].chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize);
    }
    *off += nbytes;
    Ok(out)
}

fn encode_step_batch_bin(dst: &mut Vec<u8>, dp_rank: usize, b: &StepBatch) {
    append_u32_le(dst, dp_rank as u32);
    append_u32_le(dst, b.return_top_logprobs as u32);
    let has_vision = !b.vision_row_indices.is_empty();
    let flags: u32 = (u32::from(b.return_full_logits))
        | (u32::from(b.is_dummy) << 1)
        | (u32::from(has_vision) << 2);
    append_u32_le(dst, flags);
    append_i32_slice_le(dst, &b.token_ids);
    append_i32_slice_le(dst, &b.positions);
    append_u32_le(dst, b.lookbacks.len() as u32);
    dst.reserve(b.lookbacks.len() * 12);
    for lb in &b.lookbacks {
        dst.extend_from_slice(&lb[0].to_le_bytes());
        dst.extend_from_slice(&lb[1].to_le_bytes());
        dst.extend_from_slice(&lb[2].to_le_bytes());
    }
    append_usize_slice_le(dst, &b.seq_slots);
    append_i32_slice_le(dst, &b.cu_seqlens_q);
    append_i32_slice_le(dst, &b.seq_lens);
    append_u32_le(dst, b.swa_block_tables.len() as u32);
    for bt in &b.swa_block_tables {
        append_i32_slice_le(dst, bt);
    }
    append_u32_le(dst, b.c1_block_tables.len() as u32);
    for bt in &b.c1_block_tables {
        append_i32_slice_le(dst, bt);
    }
    append_u32_le(dst, b.c2_block_tables.len() as u32);
    for bt in &b.c2_block_tables {
        append_i32_slice_le(dst, bt);
    }
    append_usize_slice_le(dst, &b.logit_token_indices);
    if has_vision {
        append_usize_slice_le(dst, &b.vision_row_indices);
        append_u32_le(dst, b.vision_embeds_bf16.len() as u32);
        dst.reserve(b.vision_embeds_bf16.len() * 2);
        for &w in &b.vision_embeds_bf16 {
            dst.extend_from_slice(&w.to_le_bytes());
        }
    }
}

fn decode_step_batch_bin(bin: &[u8], off: &mut usize) -> Result<(usize, StepBatch)> {
    let dp_rank = take_u32_le(bin, off)? as usize;
    let return_top_logprobs = take_u32_le(bin, off)? as usize;
    let flags = take_u32_le(bin, off)?;
    let return_full_logits = (flags & 1) != 0;
    let is_dummy = (flags & 2) != 0;
    let has_vision = (flags & 4) != 0;
    let token_ids = take_i32_slice_le(bin, off)?;
    let positions = take_i32_slice_le(bin, off)?;
    let lb_len = take_u32_le(bin, off)? as usize;
    let lb_bytes = lb_len
        .checked_mul(12)
        .ok_or_else(|| anyhow::anyhow!("lookbacks length overflow"))?;
    if *off + lb_bytes > bin.len() {
        bail!("Truncated lookbacks payload");
    }
    let mut lookbacks = Vec::with_capacity(lb_len);
    for chunk in bin[*off..*off + lb_bytes].chunks_exact(12) {
        lookbacks.push([
            i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            i32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ]);
    }
    *off += lb_bytes;
    let seq_slots = take_usize_slice_le(bin, off)?;
    let cu_seqlens_q = take_i32_slice_le(bin, off)?;
    let seq_lens = take_i32_slice_le(bin, off)?;
    let n_swa = take_u32_le(bin, off)? as usize;
    let mut swa_block_tables = Vec::with_capacity(n_swa);
    for _ in 0..n_swa {
        swa_block_tables.push(take_i32_slice_le(bin, off)?);
    }
    let n_c1 = take_u32_le(bin, off)? as usize;
    let mut c1_block_tables = Vec::with_capacity(n_c1);
    for _ in 0..n_c1 {
        c1_block_tables.push(take_i32_slice_le(bin, off)?);
    }
    let n_c2 = take_u32_le(bin, off)? as usize;
    let mut c2_block_tables = Vec::with_capacity(n_c2);
    for _ in 0..n_c2 {
        c2_block_tables.push(take_i32_slice_le(bin, off)?);
    }
    let logit_token_indices = take_usize_slice_le(bin, off)?;
    let (vision_row_indices, vision_embeds_bf16) = if has_vision {
        let rows = take_usize_slice_le(bin, off)?;
        let n_u16 = take_u32_le(bin, off)? as usize;
        let nbytes = n_u16
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("vision embeds length overflow"))?;
        if *off + nbytes > bin.len() {
            bail!("Truncated vision embeds payload: need {nbytes}B at {} (len={})", *off, bin.len());
        }
        let mut vis = Vec::with_capacity(n_u16);
        for c in bin[*off..*off + nbytes].chunks_exact(2) {
            vis.push(u16::from_le_bytes([c[0], c[1]]));
        }
        *off += nbytes;
        (rows, vis)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok((
        dp_rank,
        StepBatch {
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
            return_top_logprobs,
            return_full_logits,
            is_dummy,
            vision_row_indices,
            vision_embeds_bf16,
        },
    ))
}

fn encode_dspark_req_bin(dst: &mut Vec<u8>, dp_rank: usize, r: &DsparkProposeBatch) {
    append_u32_le(dst, dp_rank as u32);
    append_u32_le(dst, r.k_draft as u32);
    let flags: u32 = (u32::from(r.commit_ctx)) | (u32::from(r.is_dummy) << 1);
    append_u32_le(dst, flags);
    append_i32_slice_le(dst, &r.ctx_positions);
    append_i32_slice_le(dst, &r.ctx_swa_slots);
    append_u32_le(dst, r.c2_carry_commits.len() as u32);
    dst.reserve(r.c2_carry_commits.len() * 8);
    for &(a, b) in &r.c2_carry_commits {
        dst.extend_from_slice(&a.to_le_bytes());
        dst.extend_from_slice(&b.to_le_bytes());
    }
    append_i32_slice_le(dst, &r.anchor_tokens);
    append_i32_slice_le(dst, &r.anchor_positions);
    append_u32_le(dst, r.swa_block_tables.len() as u32);
    for bt in &r.swa_block_tables {
        append_i32_slice_le(dst, bt);
    }
}

fn decode_dspark_req_bin(bin: &[u8], off: &mut usize) -> Result<(usize, DsparkProposeBatch)> {
    let dp_rank = take_u32_le(bin, off)? as usize;
    let k_draft = take_u32_le(bin, off)? as usize;
    let flags = take_u32_le(bin, off)?;
    let commit_ctx = (flags & 1) != 0;
    let is_dummy = (flags & 2) != 0;
    let ctx_positions = take_i32_slice_le(bin, off)?;
    let ctx_swa_slots = take_i32_slice_le(bin, off)?;
    let n_c2 = take_u32_le(bin, off)? as usize;
    let c2_bytes = n_c2
        .checked_mul(8)
        .ok_or_else(|| anyhow::anyhow!("c2_carry_commits length overflow"))?;
    if *off + c2_bytes > bin.len() {
        bail!("Truncated c2_carry_commits payload");
    }
    let mut c2_carry_commits = Vec::with_capacity(n_c2);
    for chunk in bin[*off..*off + c2_bytes].chunks_exact(8) {
        c2_carry_commits.push((
            i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        ));
    }
    *off += c2_bytes;
    let anchor_tokens = take_i32_slice_le(bin, off)?;
    let anchor_positions = take_i32_slice_le(bin, off)?;
    let n_bt = take_u32_le(bin, off)? as usize;
    let mut swa_block_tables = Vec::with_capacity(n_bt);
    for _ in 0..n_bt {
        swa_block_tables.push(take_i32_slice_le(bin, off)?);
    }
    Ok((
        dp_rank,
        DsparkProposeBatch {
            commit_ctx,
            ctx_positions,
            ctx_swa_slots,
            c2_carry_commits,
            k_draft,
            anchor_tokens,
            anchor_positions,
            swa_block_tables,
            is_dummy,
        },
    ))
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

// =============================================================================
// Handshake & KV negotiation messages
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFingerprint {
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub n_routed_experts: usize,
    pub dspark_n_routed_experts: usize,
    pub load_mtp: bool,
    pub max_seqs: usize,
}

impl ModelFingerprint {
    pub fn from_cfg(cfg: &ModelConfig, load_mtp: bool, max_seqs: usize) -> Self {
        let tc = &cfg.text_config;
        Self {
            num_hidden_layers: tc.num_hidden_layers,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            n_routed_experts: tc.n_routed_experts,
            dspark_n_routed_experts: tc.dspark_n_routed_experts,
            load_mtp,
            max_seqs,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerHello {
    protocol_version: u32,
    plan: ParallelPlan,
    nnodes: usize,
    node_rank: usize,
    local_world_size: usize,
    model: ModelFingerprint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum MasterBootstrap {
    Ok { protocol_version: u32 },
    Reject { reason: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerMemReport {
    node_rank: usize,
    min_free_hbm: usize,
    recommended_swa_blocks: usize,
    recommended_c1_blocks: usize,
    recommended_c2_blocks: usize,
    // A v2 worker without this field has no known active RAM capacity.
    #[serde(default)]
    recommended_ram_c2_blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MasterKvPlan {
    pub num_swa_blocks: usize,
    pub num_c1_blocks: usize,
    pub num_c2_blocks: usize,
}

// Keep the public HBM-only API and the v2 wire layout. Older readers
// ignore extra JSON keys. C1 always has twice as many RAM blocks as C2.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct WireKvPlan {
    #[serde(flatten)]
    hbm: MasterKvPlan,
    num_ram_c2_blocks: Option<usize>,
}

impl WireKvPlan {
    fn blocks(self, local_ram_c2: usize) -> Result<((usize, usize, usize), usize)> {
        // A legacy master only negotiates HBM. Preserve the old worker's
        // local reservation when connecting to one.
        let ram = self.num_ram_c2_blocks.unwrap_or(local_ram_c2);
        if ram > local_ram_c2 {
            bail!("master requested {ram} active RAM C2 blocks, local limit is {local_ram_c2}");
        }
        let h = self.hbm;
        Ok(((h.num_swa_blocks, h.num_c1_blocks, h.num_c2_blocks), ram))
    }
}

// =============================================================================
// Runtime Lockstep Step Commands & Compact Binary Responses
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireStepCmd {
    ForwardStep {
        n_local_batches: usize,
        bucket: Option<(usize, usize)>,
        t_local_ep: usize,
        force_graph_capture: bool,
    },
    DsparkPropose {
        n_local_reqs: usize,
        b_cap: usize,
        k_draft: usize,
        force_graph_capture: bool,
    },
    KdnGatherChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
    },
    KdnScatterChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
    },
    KdnGatherBatch {
        dp_idx: usize,
        items: Vec<(AscendChunkBlocks, bool)>,
    },
    KdnScatterBatch {
        dp_idx: usize,
        blocks: Vec<AscendChunkBlocks>,
    },
    Heartbeat,
    Shutdown,
}

#[derive(Clone, Debug)]
pub enum ClusterStepCmd {
    ForwardStep {
        local_dp_batches: Vec<(usize, StepBatch)>,
        bucket: Option<(usize, usize)>,
        t_local_ep: usize,
        force_graph_capture: bool,
    },
    DsparkPropose {
        local_dp_reqs: Vec<(usize, DsparkProposeBatch)>,
        b_cap: usize,
        k_draft: usize,
        force_graph_capture: bool,
    },
    KdnGatherChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        include_swa: bool,
    },
    KdnScatterChunk {
        dp_idx: usize,
        blocks: AscendChunkBlocks,
        slab_bin: Vec<u8>,
    },
    KdnGatherBatch {
        dp_idx: usize,
        items: Vec<(AscendChunkBlocks, bool)>,
    },
    KdnScatterBatch {
        dp_idx: usize,
        items: Vec<(AscendChunkBlocks, Vec<u8>)>,
    },
    Heartbeat,
    Shutdown,
}

fn encode_blob_vec(blobs: &[Vec<u8>]) -> Vec<u8> {
    let total: usize = 4 + blobs.iter().map(|b| 4 + b.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for b in blobs {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out
}

fn decode_blob_vec(bin: &[u8]) -> Result<Vec<Vec<u8>>> {
    if bin.is_empty() {
        return Ok(Vec::new());
    }
    anyhow::ensure!(bin.len() >= 4, "truncated blob vec header");
    let count = u32::from_le_bytes(bin[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        anyhow::ensure!(off + 4 <= bin.len(), "truncated blob len");
        let len = u32::from_le_bytes(bin[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        anyhow::ensure!(off + len <= bin.len(), "truncated blob payload");
        out.push(bin[off..off + len].to_vec());
        off += len;
    }
    Ok(out)
}

impl ClusterStepCmd {
    fn encode(&self) -> (WireStepCmd, Vec<u8>) {
        let mut bin = Vec::new();
        match self {
            Self::ForwardStep {
                local_dp_batches,
                bucket,
                t_local_ep,
                force_graph_capture,
            } => {
                for (dp_rank, batch) in local_dp_batches {
                    encode_step_batch_bin(&mut bin, *dp_rank, batch);
                }
                (
                    WireStepCmd::ForwardStep {
                        n_local_batches: local_dp_batches.len(),
                        bucket: *bucket,
                        t_local_ep: *t_local_ep,
                        force_graph_capture: *force_graph_capture,
                    },
                    bin,
                )
            }
            Self::DsparkPropose {
                local_dp_reqs,
                b_cap,
                k_draft,
                force_graph_capture,
            } => {
                for (dp_rank, req) in local_dp_reqs {
                    encode_dspark_req_bin(&mut bin, *dp_rank, req);
                }
                (
                    WireStepCmd::DsparkPropose {
                        n_local_reqs: local_dp_reqs.len(),
                        b_cap: *b_cap,
                        k_draft: *k_draft,
                        force_graph_capture: *force_graph_capture,
                    },
                    bin,
                )
            }
            Self::KdnGatherChunk {
                dp_idx,
                blocks,
                include_swa,
            } => (
                WireStepCmd::KdnGatherChunk {
                    dp_idx: *dp_idx,
                    blocks: *blocks,
                    include_swa: *include_swa,
                },
                bin,
            ),
            Self::KdnScatterChunk {
                dp_idx,
                blocks,
                slab_bin,
            } => (
                WireStepCmd::KdnScatterChunk {
                    dp_idx: *dp_idx,
                    blocks: *blocks,
                },
                slab_bin.clone(),
            ),
            Self::KdnGatherBatch { dp_idx, items } => (
                WireStepCmd::KdnGatherBatch {
                    dp_idx: *dp_idx,
                    items: items.clone(),
                },
                bin,
            ),
            Self::KdnScatterBatch { dp_idx, items } => {
                let blocks: Vec<AscendChunkBlocks> = items.iter().map(|(b, _)| *b).collect();
                let blobs: Vec<Vec<u8>> = items.iter().map(|(_, s)| s.clone()).collect();
                (
                    WireStepCmd::KdnScatterBatch {
                        dp_idx: *dp_idx,
                        blocks,
                    },
                    encode_blob_vec(&blobs),
                )
            }
            Self::Heartbeat => (WireStepCmd::Heartbeat, bin),
            Self::Shutdown => (WireStepCmd::Shutdown, bin),
        }
    }

    fn decode(wire: WireStepCmd, bin: &[u8]) -> Result<Self> {
        let mut off = 0usize;
        match wire {
            WireStepCmd::ForwardStep {
                n_local_batches,
                bucket,
                t_local_ep,
                force_graph_capture,
            } => {
                let mut local_dp_batches = Vec::with_capacity(n_local_batches);
                for _ in 0..n_local_batches {
                    local_dp_batches.push(decode_step_batch_bin(bin, &mut off)?);
                }
                Ok(Self::ForwardStep {
                    local_dp_batches,
                    bucket,
                    t_local_ep,
                    force_graph_capture,
                })
            }
            WireStepCmd::DsparkPropose {
                n_local_reqs,
                b_cap,
                k_draft,
                force_graph_capture,
            } => {
                let mut local_dp_reqs = Vec::with_capacity(n_local_reqs);
                for _ in 0..n_local_reqs {
                    local_dp_reqs.push(decode_dspark_req_bin(bin, &mut off)?);
                }
                Ok(Self::DsparkPropose {
                    local_dp_reqs,
                    b_cap,
                    k_draft,
                    force_graph_capture,
                })
            }
            WireStepCmd::KdnGatherChunk {
                dp_idx,
                blocks,
                include_swa,
            } => Ok(Self::KdnGatherChunk {
                dp_idx,
                blocks,
                include_swa,
            }),
            WireStepCmd::KdnScatterChunk { dp_idx, blocks } => Ok(Self::KdnScatterChunk {
                dp_idx,
                blocks,
                slab_bin: bin.to_vec(),
            }),
            WireStepCmd::KdnGatherBatch { dp_idx, items } => {
                Ok(Self::KdnGatherBatch { dp_idx, items })
            }
            WireStepCmd::KdnScatterBatch { dp_idx, blocks } => {
                let blobs = decode_blob_vec(bin)?;
                anyhow::ensure!(
                    blobs.len() == blocks.len(),
                    "KdnScatterBatch blocks ({}) != blobs ({})",
                    blocks.len(),
                    blobs.len()
                );
                Ok(Self::KdnScatterBatch {
                    dp_idx,
                    items: blocks.into_iter().zip(blobs).collect(),
                })
            }
            WireStepCmd::Heartbeat => Ok(Self::Heartbeat),
            WireStepCmd::Shutdown => Ok(Self::Shutdown),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WireStepOut {
    greedy_tokens: Vec<i32>,
    top_logprobs: Vec<Vec<(i32, f32)>>,
    full_logits_rows: usize,
    full_logits_cols: usize,
    ran_graphed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireStepResp {
    ForwardStep(Vec<(usize, WireStepOut)>),
    DsparkPropose(Vec<(usize, Vec<Vec<i32>>)>),
    KdnGatherChunk,
    KdnGatherBatch,
    Ack,
    Err(String),
}

#[derive(Clone, Debug)]
pub enum ClusterStepResp {
    ForwardStep(Vec<(usize, StepOutput)>),
    DsparkPropose(Vec<(usize, Vec<Vec<i32>>)>),
    KdnGatherChunk(Vec<u8>),
    KdnGatherBatch(Vec<Vec<u8>>),
    Ack,
    Err(String),
}

impl ClusterStepResp {
    fn encode(&self) -> (WireStepResp, Vec<u8>) {
        let mut bin = Vec::new();
        match self {
            Self::ForwardStep(dp_outs) => {
                let mut w_all = Vec::with_capacity(dp_outs.len());
                for (dp_rank, o) in dp_outs {
                    let (full_logits_rows, full_logits_cols) = if let Some(ref rows) = o.full_logits
                    {
                        let cols = rows.first().map(|r| r.len()).unwrap_or(0);
                        for row in rows {
                            debug_assert_eq!(row.len(), cols);
                            append_f32_le(&mut bin, row);
                        }
                        (rows.len(), cols)
                    } else {
                        (0, 0)
                    };
                    w_all.push((
                        *dp_rank,
                        WireStepOut {
                            greedy_tokens: o.greedy_tokens.clone(),
                            top_logprobs: o.top_logprobs.clone(),
                            full_logits_rows,
                            full_logits_cols,
                            ran_graphed: o.ran_graphed,
                        },
                    ));
                }
                (WireStepResp::ForwardStep(w_all), bin)
            }
            Self::DsparkPropose(dp_outs) => (WireStepResp::DsparkPropose(dp_outs.clone()), bin),
            Self::KdnGatherChunk(slab_bin) => (WireStepResp::KdnGatherChunk, slab_bin.clone()),
            Self::KdnGatherBatch(blobs) => (WireStepResp::KdnGatherBatch, encode_blob_vec(blobs)),
            Self::Ack => (WireStepResp::Ack, bin),
            Self::Err(e) => (WireStepResp::Err(e.clone()), bin),
        }
    }

    fn decode(wire: WireStepResp, bin: &[u8]) -> Result<Self> {
        let mut off = 0usize;
        match wire {
            WireStepResp::ForwardStep(dp_outs) => {
                let mut out = Vec::with_capacity(dp_outs.len());
                for (dp_rank, w) in dp_outs {
                    let full_logits = if w.full_logits_rows > 0 {
                        let mut rows = Vec::with_capacity(w.full_logits_rows);
                        for _ in 0..w.full_logits_rows {
                            rows.push(take_f32_le(bin, &mut off, w.full_logits_cols)?);
                        }
                        Some(rows)
                    } else {
                        None
                    };
                    out.push((
                        dp_rank,
                        StepOutput {
                            greedy_tokens: w.greedy_tokens,
                            top_logprobs: w.top_logprobs,
                            full_logits,
                            ran_graphed: w.ran_graphed,
                        },
                    ));
                }
                Ok(Self::ForwardStep(out))
            }
            WireStepResp::DsparkPropose(v) => Ok(Self::DsparkPropose(v)),
            WireStepResp::KdnGatherChunk => Ok(Self::KdnGatherChunk(bin.to_vec())),
            WireStepResp::KdnGatherBatch => Ok(Self::KdnGatherBatch(decode_blob_vec(bin)?)),
            WireStepResp::Ack => Ok(Self::Ack),
            WireStepResp::Err(e) => Ok(Self::Err(e)),
        }
    }
}

// =============================================================================
// Master (Node 0) & Worker (Node 1..nnodes-1) Control Plane Handles
// =============================================================================

enum MasterTransport {
    Tcp(Vec<(usize, TcpStream)>),
    Roce {
        ch: HcclRoceChannel,
        /// `(node_rank, global_ep_rank_of_device0)`
        peers: Vec<(usize, u32)>,
    },
}

impl MasterTransport {
    fn write_raw_tcp(peers: &mut [(usize, TcpStream)], pkt: &[u8], label: &str) -> Result<()> {
        if peers.len() <= 1 {
            for (rank, stream) in peers.iter_mut() {
                stream
                    .write_all(pkt)
                    .with_context(|| format!("{label} to worker node {rank}"))?;
            }
            return Ok(());
        }
        peers
            .par_iter_mut()
            .try_for_each(|(rank, stream)| -> Result<()> {
                stream
                    .write_all(pkt)
                    .with_context(|| format!("{label} to worker node {rank}"))
            })
    }

    fn write_all<T: Serialize>(&mut self, msg: &T, bin: &[u8], label: &str) -> Result<()> {
        let pkt = encode_packet(msg, bin)?;
        match self {
            Self::Tcp(peers) => Self::write_raw_tcp(peers, &pkt, label),
            Self::Roce { ch, peers } => {
                for &(node_rank, global_rank) in peers.iter() {
                    ch.write_packet(global_rank, &pkt)
                        .with_context(|| format!("{label} (RoCE) to worker node {node_rank}"))?;
                }
                Ok(())
            }
        }
    }

    fn write_per_rank<T: Serialize, F>(&mut self, label: &str, build: F) -> Result<()>
    where
        F: Fn(usize) -> (T, Vec<u8>) + Sync,
    {
        match self {
            Self::Tcp(peers) => {
                let send_one = |(rank, stream): &mut (usize, TcpStream)| -> Result<()> {
                    let (msg, bin) = build(*rank);
                    write_frame(stream, &msg, &bin)
                        .with_context(|| format!("{label} to worker node {rank}"))
                };
                if peers.len() <= 1 {
                    for peer in peers.iter_mut() {
                        send_one(peer)?;
                    }
                    Ok(())
                } else {
                    peers.par_iter_mut().try_for_each(send_one)
                }
            }
            Self::Roce { ch, peers } => {
                for &(node_rank, global_rank) in peers.iter() {
                    let (msg, bin) = build(node_rank);
                    ch.write_frame(global_rank, &msg, &bin)
                        .with_context(|| format!("{label} (RoCE) to worker node {node_rank}"))?;
                }
                Ok(())
            }
        }
    }

    fn read_all<T: for<'de> Deserialize<'de> + Send>(
        &mut self,
        label: &str,
    ) -> Result<Vec<(usize, T, Vec<u8>)>> {
        match self {
            Self::Tcp(peers) => {
                let recv_one =
                    |(rank, stream): &mut (usize, TcpStream)| -> Result<(usize, T, Vec<u8>)> {
                        let (msg, bin) = read_frame(stream)
                            .with_context(|| format!("{label} from worker node {rank}"))?;
                        Ok((*rank, msg, bin))
                    };
                if peers.len() <= 1 {
                    let mut out = Vec::with_capacity(peers.len());
                    for peer in peers.iter_mut() {
                        out.push(recv_one(peer)?);
                    }
                    Ok(out)
                } else {
                    peers.par_iter_mut().map(recv_one).collect()
                }
            }
            Self::Roce { ch, peers } => {
                let mut out = Vec::with_capacity(peers.len());
                for &(node_rank, global_rank) in peers.iter() {
                    let (msg, bin) = ch
                        .read_frame(global_rank)
                        .with_context(|| format!("{label} (RoCE) from worker node {node_rank}"))?;
                    out.push((node_rank, msg, bin));
                }
                Ok(out)
            }
        }
    }
}

pub struct ClusterMaster {
    transport: MasterTransport,
    pub bound_addr: String,
}

impl ClusterMaster {
    fn validate_hello(
        hello: &WorkerHello,
        cluster: &ClusterConfig,
        plan: ParallelPlan,
        model: &ModelFingerprint,
    ) -> Option<String> {
        if hello.protocol_version != PROTOCOL_VERSION {
            Some(format!(
                "protocol version mismatch (master={PROTOCOL_VERSION}, worker={})",
                hello.protocol_version
            ))
        } else if hello.plan != plan {
            Some(format!(
                "plan mismatch (master={plan:?}, worker={:?})",
                hello.plan
            ))
        } else if hello.nnodes != cluster.nnodes {
            Some(format!(
                "nnodes mismatch (master={}, worker={})",
                cluster.nnodes, hello.nnodes
            ))
        } else if hello.node_rank == 0 || hello.node_rank >= cluster.nnodes {
            Some(format!("invalid worker node_rank={}", hello.node_rank))
        } else if hello.local_world_size != plan.local_world_size() {
            Some(format!(
                "local_world_size mismatch (master={}, worker={})",
                plan.local_world_size(),
                hello.local_world_size
            ))
        } else if hello.model != *model {
            Some(format!(
                "model/engine config mismatch: master={model:?}, worker={:?}",
                hello.model
            ))
        } else {
            None
        }
    }

    /// Initialize pure-RoCE HCCL control plane reusing the already-initialized cross-node EP comm
    /// on device 0 (`global_rank 0` <-> worker `global_rank = node_rank * local_world_size`).
    pub fn accept_and_bootstrap_roce(
        cluster: &ClusterConfig,
        plan: ParallelPlan,
        model: &ModelFingerprint,
        shared_ep_comm0: HcclComm,
    ) -> Result<Self> {
        let mut ch = HcclRoceChannel::from_shared_comm(shared_ep_comm0)?;
        let peers: Vec<(usize, u32)> = (1..cluster.nnodes)
            .map(|r| (r, plan.global_rank(r, 0) as u32))
            .collect();
        for &(node_rank, global_rank) in &peers {
            let (hello, _): (WorkerHello, Vec<u8>) = ch
                .read_frame(global_rank)
                .with_context(|| format!("read RoCE WorkerHello from worker node {node_rank}"))?;
            if let Some(reason) = Self::validate_hello(&hello, cluster, plan, model) {
                let _ = ch.write_frame(
                    global_rank,
                    &MasterBootstrap::Reject {
                        reason: reason.clone(),
                    },
                    &[],
                );
                bail!("Rejected RoCE worker node {node_rank}: {reason}");
            }
            tracing::info!(
                "Cluster worker node {} joined over NPU RoCE HCCL (global_rank={}, plan={}, local_npus={})",
                hello.node_rank,
                global_rank,
                plan.name(),
                hello.local_world_size
            );
        }
        for &(node_rank, global_rank) in &peers {
            ch.write_frame(
                global_rank,
                &MasterBootstrap::Ok {
                    protocol_version: PROTOCOL_VERSION,
                },
                &[],
            )
            .with_context(|| format!("send RoCE MasterBootstrap::Ok to worker node {node_rank}"))?;
        }
        Ok(Self {
            transport: MasterTransport::Roce { ch, peers },
            bound_addr: format!(
                "roce-rank-table:{}",
                cluster.rank_table_file.as_deref().unwrap_or("")
            ),
        })
    }

    /// Bind TCP rendezvous listener, accept all `nnodes - 1` worker nodes, validate model/plan,
    /// and distribute `ep_root_info` (4108 B) in parallel so all nodes enter `HcclCommInitRootInfo` together.
    pub fn accept_and_bootstrap(
        cluster: &ClusterConfig,
        plan: ParallelPlan,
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
            "Cluster master (node 0) listening on {bound_addr} | waiting for {expected_workers} worker node(s) (plan={})",
            plan.name()
        );

        let mut peers: Vec<(usize, TcpStream)> = Vec::with_capacity(expected_workers);
        while peers.len() < expected_workers {
            let (mut stream, peer_addr) = listener
                .accept()
                .context("accept cluster worker connection")?;
            configure_stream(&stream)?;
            let (hello, _bin): (WorkerHello, Vec<u8>) = read_frame(&mut stream)?;

            let mut reject_reason = Self::validate_hello(&hello, cluster, plan, model);
            if reject_reason.is_none() && peers.iter().any(|(r, _)| *r == hello.node_rank) {
                reject_reason = Some(format!("duplicate worker node_rank={}", hello.node_rank));
            }

            if let Some(reason) = reject_reason {
                let _ = write_frame(
                    &mut stream,
                    &MasterBootstrap::Reject {
                        reason: reason.clone(),
                    },
                    &[],
                );
                bail!("Rejected worker node from {peer_addr}: {reason}");
            }

            tracing::info!(
                "Cluster worker node {} joined from {peer_addr} (plan={}, local_npus={})",
                hello.node_rank,
                plan.name(),
                hello.local_world_size
            );
            peers.push((hello.node_rank, stream));
        }

        peers.sort_by_key(|(rank, _)| *rank);
        let boot_pkt = encode_packet(
            &MasterBootstrap::Ok {
                protocol_version: PROTOCOL_VERSION,
            },
            &ep_root_info.internal,
        )?;
        MasterTransport::write_raw_tcp(&mut peers, &boot_pkt, "send HcclRootInfo bootstrap")?;
        Ok(Self {
            transport: MasterTransport::Tcp(peers),
            bound_addr,
        })
    }

    /// Collect each worker's local free-HBM-recommended 3-pool KV block counts `(swa, c1, c2)`,
    /// take the cluster-wide minimum (or `override_c1_blocks`), and broadcast the agreed plan to all workers.
    pub fn negotiate_kv_plan(
        &mut self,
        local_blocks: (usize, usize, usize),
        override_c1_blocks: Option<usize>,
    ) -> Result<(usize, usize, usize)> {
        Ok(self.negotiate_kv_plan_with_ram(local_blocks, 0, override_c1_blocks)?.0)
    }

    /// RAM-backed block IDs still need HBM-resident index pages. A node with
    /// less free HBM may therefore support fewer RAM blocks than its peers.
    pub(crate) fn negotiate_kv_plan_with_ram(
        &mut self,
        local_blocks: (usize, usize, usize),
        local_ram_c2: usize,
        override_c1_blocks: Option<usize>,
    ) -> Result<((usize, usize, usize), usize)> {
        let reports: Vec<(usize, WorkerMemReport, Vec<u8>)> = self
            .transport
            .read_all("read KV memory report")?;

        let (mut min_swa, mut min_c1, mut min_c2) = local_blocks;
        let mut min_ram_c2 = local_ram_c2;
        for (_rank, rep, _) in &reports {
            tracing::info!(
                "Worker node {} HBM report: min_free={:.2} GiB, recommended_blocks=(swa={}, c1={}, c2={}, ram_c2={})",
                rep.node_rank,
                rep.min_free_hbm as f64 / (1024.0 * 1024.0 * 1024.0),
                rep.recommended_swa_blocks,
                rep.recommended_c1_blocks,
                rep.recommended_c2_blocks,
                rep.recommended_ram_c2_blocks,
            );
            min_swa = min_swa.min(rep.recommended_swa_blocks);
            min_c1 = min_c1.min(rep.recommended_c1_blocks);
            min_c2 = min_c2.min(rep.recommended_c2_blocks);
            min_ram_c2 = min_ram_c2.min(rep.recommended_ram_c2_blocks);
        }
        if let Some(ov_c1) = override_c1_blocks {
            let aligned_c2 = ((ov_c1 / 2) / 16).max(2) * 16;
            min_c2 = min_c2.min(aligned_c2);
            min_c1 = min_c2 * 2;
        }
        let plan = MasterKvPlan {
            num_swa_blocks: min_swa,
            num_c1_blocks: min_c1,
            num_c2_blocks: min_c2,
        };
        let wire = WireKvPlan { hbm: plan, num_ram_c2_blocks: Some(min_ram_c2) };
        self.transport.write_all(&wire, &[], "send KV plan")?;
        wire.blocks(local_ram_c2)
    }

    /// Broadcast a lockstep `ClusterStepCmd` to every worker node BEFORE executing locally so all
    /// nodes enter HCCL collectives concurrently.
    pub fn broadcast_cmd(&mut self, cmd: &ClusterStepCmd) -> Result<()> {
        let (wire, bin) = cmd.encode();
        self.transport
            .write_all(&wire, &bin, "send cluster step command")
    }

    /// Send each worker node ONLY its own `local_dp_ranks(node_rank)` `StepBatch`es packed in compact
    /// little-endian binary framing (encoded and written in parallel on TCP across 3+ node clusters!).
    pub fn broadcast_forward_step(
        &mut self,
        plan: ParallelPlan,
        dp_batches: &[StepBatch],
        bucket: Option<(usize, usize)>,
        t_local_ep: usize,
        force_graph_capture: bool,
    ) -> Result<()> {
        self.transport
            .write_per_rank("send binary ForwardStep", |rank| {
                let local_dps = plan.local_dp_ranks(rank);
                let mut bin = Vec::with_capacity(4096);
                for &dp in &local_dps {
                    encode_step_batch_bin(&mut bin, dp, &dp_batches[dp]);
                }
                let wire = WireStepCmd::ForwardStep {
                    n_local_batches: local_dps.len(),
                    bucket,
                    t_local_ep,
                    force_graph_capture,
                };
                (wire, bin)
            })
    }

    /// Send each worker node ONLY its own `local_dp_ranks(node_rank)` `DsparkProposeBatch`es packed
    /// in compact little-endian binary framing.
    pub fn broadcast_dspark_propose(
        &mut self,
        plan: ParallelPlan,
        dp_reqs: &[DsparkProposeBatch],
        b_cap: usize,
        k_draft: usize,
        force_graph_capture: bool,
    ) -> Result<()> {
        self.transport
            .write_per_rank("send binary DsparkPropose", |rank| {
                let local_dps = plan.local_dp_ranks(rank);
                let mut bin = Vec::with_capacity(2048);
                for &dp in &local_dps {
                    encode_dspark_req_bin(&mut bin, dp, &dp_reqs[dp]);
                }
                let wire = WireStepCmd::DsparkPropose {
                    n_local_reqs: local_dps.len(),
                    b_cap,
                    k_draft,
                    force_graph_capture,
                };
                (wire, bin)
            })
    }

    /// Read and decode the lockstep `ClusterStepResp` from every worker node after local NPU
    /// execution completes (preserving sorted `node_rank` order).
    pub fn collect_resps(&mut self) -> Result<Vec<(usize, ClusterStepResp)>> {
        let raw: Vec<(usize, WireStepResp, Vec<u8>)> = self
            .transport
            .read_all("read cluster step response")?;
        let mut out = Vec::with_capacity(raw.len());
        for (rank, wire, bin) in raw {
            let resp = ClusterStepResp::decode(wire, &bin)?;
            if let ClusterStepResp::Err(ref msg) = resp {
                bail!("Cluster worker node {rank} step error: {msg}");
            }
            out.push((rank, resp));
        }
        Ok(out)
    }
}

enum WorkerTransport {
    Tcp(TcpStream),
    Roce(HcclRoceChannel),
}

impl WorkerTransport {
    fn write_frame<T: Serialize>(&mut self, msg: &T, bin: &[u8]) -> Result<()> {
        match self {
            Self::Tcp(s) => write_frame(s, msg, bin),
            Self::Roce(ch) => ch.write_frame(0, msg, bin),
        }
    }

    fn read_frame<T: for<'de> Deserialize<'de>>(&mut self) -> Result<(T, Vec<u8>)> {
        match self {
            Self::Tcp(s) => read_frame(s),
            Self::Roce(ch) => ch.read_frame(0),
        }
    }
}

pub struct ClusterWorker {
    transport: WorkerTransport,
    pub node_rank: usize,
}

impl ClusterWorker {
    /// Connect to master (node 0, global_rank 0) reusing the already-initialized cross-node EP comm
    /// on device 0 (zero host TCP, zero duplicate `HcclCommInitClusterInfo`).
    pub fn connect_and_bootstrap_roce(
        cluster: &ClusterConfig,
        plan: ParallelPlan,
        model: &ModelFingerprint,
        shared_ep_comm0: HcclComm,
    ) -> Result<Self> {
        let mut ch = HcclRoceChannel::from_shared_comm(shared_ep_comm0)?;
        let hello = WorkerHello {
            protocol_version: PROTOCOL_VERSION,
            plan,
            nnodes: cluster.nnodes,
            node_rank: cluster.node_rank,
            local_world_size: plan.local_world_size(),
            model: model.clone(),
        };
        ch.write_frame(0, &hello, &[])?;
        let (boot, _): (MasterBootstrap, Vec<u8>) = ch.read_frame(0)?;
        match boot {
            MasterBootstrap::Ok { protocol_version } => {
                if protocol_version != PROTOCOL_VERSION {
                    bail!("Master protocol mismatch: {protocol_version}");
                }
                tracing::info!(
                    "Cluster worker (node {}) bootstrapped with master over NPU RoCE HCCL",
                    cluster.node_rank
                );
                Ok(Self {
                    transport: WorkerTransport::Roce(ch),
                    node_rank: cluster.node_rank,
                })
            }
            MasterBootstrap::Reject { reason } => {
                bail!("Master rejected RoCE worker node {}: {reason}", cluster.node_rank);
            }
        }
    }

    /// Connect to master node with bounded retry, send model/plan handshake, and receive the
    /// shared 4108-byte `HcclRootInfo` for cross-node `HcclCommInitRootInfo`.
    pub fn connect_and_bootstrap(
        cluster: &ClusterConfig,
        plan: ParallelPlan,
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
            plan,
            nnodes: cluster.nnodes,
            node_rank: cluster.node_rank,
            local_world_size: plan.local_world_size(),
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
                        transport: WorkerTransport::Tcp(stream),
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
        recommended_blocks: (usize, usize, usize),
    ) -> Result<(usize, usize, usize)> {
        Ok(self.report_and_receive_kv_plan_with_ram(min_free_hbm, recommended_blocks, 0)?.0)
    }

    pub(crate) fn report_and_receive_kv_plan_with_ram(
        &mut self,
        min_free_hbm: usize,
        recommended_blocks: (usize, usize, usize),
        recommended_ram_c2_blocks: usize,
    ) -> Result<((usize, usize, usize), usize)> {
        let rep = WorkerMemReport {
            node_rank: self.node_rank,
            min_free_hbm,
            recommended_swa_blocks: recommended_blocks.0,
            recommended_c1_blocks: recommended_blocks.1,
            recommended_c2_blocks: recommended_blocks.2,
            recommended_ram_c2_blocks,
        };
        self.transport.write_frame(&rep, &[])?;
        let (plan, _): (WireKvPlan, Vec<u8>) = self.transport.read_frame()?;
        plan.blocks(recommended_ram_c2_blocks)
    }

    pub fn recv_cmd(&mut self) -> Result<ClusterStepCmd> {
        let (wire, bin): (WireStepCmd, Vec<u8>) = self.transport.read_frame()?;
        ClusterStepCmd::decode(wire, &bin)
    }

    pub fn send_resp(&mut self, resp: &ClusterStepResp) -> Result<()> {
        let (wire, bin) = resp.encode();
        self.transport.write_frame(&wire, &bin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_model(load_mtp: bool) -> ModelFingerprint {
        ModelFingerprint {
            num_hidden_layers: 40,
            vocab_size: 129_280,
            hidden_size: 5_120,
            n_routed_experts: 384,
            dspark_n_routed_experts: 128,
            load_mtp,
            max_seqs: 36,
        }
    }

    #[test]
    fn tcp_rendezvous_and_step_roundtrip() {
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
                rank_table_file: None,
                connect_timeout_secs: 10,
            };
            let mut master = ClusterMaster::accept_and_bootstrap(
                &cfg,
                ParallelPlan::cluster_throughput(),
                &dummy_model(true),
                &root_clone,
            )?;

            let kv_blocks = master.negotiate_kv_plan((640, 8320, 4160), None)?;
            assert_eq!(kv_blocks, (512, 8192, 4096));
            let agreed = master.negotiate_kv_plan_with_ram((640, 8320, 4160), 19_280, Some(7264))?;
            assert_eq!(agreed, ((512, 7264, 3632), 15_824));

            let mut b1 = StepBatch::dummy();
            b1.is_dummy = false;
            b1.token_ids = vec![101, 202];
            b1.positions = vec![10, 11];
            b1.lookbacks = vec![[1, 2, 3], [2, 3, 101]];
            b1.swa_block_tables = vec![vec![5, 6, 7]];
            b1.c1_block_tables = vec![vec![15, 16, 17]];
            b1.c2_block_tables = vec![vec![8, 9]];
            master.broadcast_forward_step(
                ParallelPlan::cluster_throughput(),
                &[StepBatch::dummy(), b1],
                Some((1, 2)),
                1,
                true,
            )?;
            let resps = master.collect_resps()?;
            assert_eq!(resps.len(), 1);
            match &resps[0].1 {
                ClusterStepResp::ForwardStep(v) => {
                    assert_eq!(v.len(), 1);
                    assert_eq!(v[0].0, 1);
                    assert_eq!(v[0].1.greedy_tokens, vec![4242]);
                    assert!(v[0].1.ran_graphed);
                    let fl = v[0].1.full_logits.as_ref().unwrap();
                    assert_eq!(fl, &vec![vec![0.25, -1.5, 9.75]]);
                }
                other => panic!("unexpected resp: {other:?}"),
            }

            master.broadcast_dspark_propose(
                ParallelPlan::cluster_throughput(),
                &[DsparkProposeBatch::dummy(5), DsparkProposeBatch::dummy(5)],
                1,
                5,
                true,
            )?;
            let resps = master.collect_resps()?;
            match &resps[0].1 {
                ClusterStepResp::DsparkPropose(v) => {
                    assert_eq!(v[0].0, 1);
                    assert_eq!(v[0].1, vec![vec![11, 22, 33, 44, 55]]);
                }
                other => panic!("unexpected dspark resp: {other:?}"),
            }

            master.broadcast_cmd(&ClusterStepCmd::Shutdown)?;
            let resps = master.collect_resps()?;
            assert!(matches!(resps[0].1, ClusterStepResp::Ack));
            Ok(())
        });

        let worker_cfg = ClusterConfig {
            nnodes: 2,
            node_rank: 1,
            master_addr: Some(addr),
            rank_table_file: None,
            connect_timeout_secs: 10,
        };
        let (mut worker, got_root) = ClusterWorker::connect_and_bootstrap(
            &worker_cfg,
            ParallelPlan::cluster_throughput(),
            &dummy_model(true),
        )
        .unwrap();
        assert_eq!(got_root.internal, expected_root.internal);

        let kv_blocks = worker
            .report_and_receive_kv_plan(34 * 1024 * 1024 * 1024, (512, 8192, 4096))
            .unwrap();
        assert_eq!(kv_blocks, (512, 8192, 4096));

        let agreed = worker
            .report_and_receive_kv_plan_with_ram(34 << 30, (512, 8192, 4096), 15_824)
            .unwrap();
        assert_eq!(agreed, ((512, 7264, 3632), 15_824));

        match worker.recv_cmd().unwrap() {
            ClusterStepCmd::ForwardStep {
                local_dp_batches,
                bucket,
                t_local_ep,
                force_graph_capture,
            } => {
                assert_eq!(local_dp_batches.len(), 1);
                assert_eq!(local_dp_batches[0].0, 1);
                assert_eq!(local_dp_batches[0].1.token_ids, vec![101, 202]);
                assert_eq!(local_dp_batches[0].1.swa_block_tables, vec![vec![5, 6, 7]]);
                assert_eq!(local_dp_batches[0].1.c1_block_tables, vec![vec![15, 16, 17]]);
                assert_eq!(bucket, Some((1, 2)));
                assert_eq!(t_local_ep, 1);
                assert!(force_graph_capture);
                worker
                    .send_resp(&ClusterStepResp::ForwardStep(vec![(
                        1,
                        StepOutput {
                            greedy_tokens: vec![4242],
                            top_logprobs: vec![vec![(4242, -0.1)]],
                            full_logits: Some(vec![vec![0.25, -1.5, 9.75]]),
                            ran_graphed: true,
                        },
                    )]))
                    .unwrap();
            }
            other => panic!("expected ForwardStep, got {other:?}"),
        }
        match worker.recv_cmd().unwrap() {
            ClusterStepCmd::DsparkPropose {
                local_dp_reqs,
                b_cap,
                k_draft,
                force_graph_capture,
            } => {
                assert_eq!(local_dp_reqs.len(), 1);
                assert_eq!(local_dp_reqs[0].0, 1);
                assert_eq!(b_cap, 1);
                assert_eq!(k_draft, 5);
                assert!(force_graph_capture);
                worker
                    .send_resp(&ClusterStepResp::DsparkPropose(vec![(
                        1,
                        vec![vec![11, 22, 33, 44, 55]],
                    )]))
                    .unwrap();
            }
            other => panic!("expected DsparkPropose, got {other:?}"),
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
    fn binary_step_batch_round_trips_vision_embeds() {
        let mut b = StepBatch::dummy();
        b.is_dummy = false;
        b.token_ids = vec![10, 129264, 129264, 20];
        b.positions = vec![0, 1, 2, 3];
        b.lookbacks = vec![[-1, -1, -1]; 4];
        b.cu_seqlens_q = vec![0, 4];
        b.seq_lens = vec![4];
        b.vision_row_indices = vec![1, 2];
        b.vision_embeds_bf16 = vec![0x3f80, 0x4000, 0x4040, 0x4080];

        let mut buf = Vec::new();
        encode_step_batch_bin(&mut buf, 1, &b);
        let mut off = 0usize;
        let (dp, dec) = decode_step_batch_bin(&buf, &mut off).unwrap();
        assert_eq!(dp, 1);
        assert_eq!(off, buf.len());
        assert_eq!(dec.vision_row_indices, vec![1, 2]);
        assert_eq!(dec.vision_embeds_bf16, vec![0x3f80, 0x4000, 0x4040, 0x4080]);
        assert_eq!(dec.token_ids, b.token_ids);
    }

    #[test]
    fn tcp_rendezvous_4node_parallel_fanout() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let plan = ParallelPlan::auto(4, 8).unwrap();
        let mut expected_root = HcclRootInfo::default();
        for (i, b) in expected_root.internal.iter_mut().enumerate() {
            *b = ((i * 17 + 5) & 0xFF) as u8;
        }
        let root_clone = expected_root.clone();
        let addr_m = addr.clone();

        let master_thread = std::thread::spawn(move || -> Result<()> {
            let cfg = ClusterConfig {
                nnodes: 4,
                node_rank: 0,
                master_addr: Some(addr_m),
                rank_table_file: None,
                connect_timeout_secs: 10,
            };
            let mut master =
                ClusterMaster::accept_and_bootstrap(&cfg, plan, &dummy_model(true), &root_clone)?;
            let kv_blocks = master.negotiate_kv_plan((640, 9600, 4800), None)?;
            assert_eq!(kv_blocks, (512, 8320, 4160));
            for expected_ram in [2048, 0] {
                let agreed = master.negotiate_kv_plan_with_ram((640, 9600, 4800), 4096, None)?;
                assert_eq!(agreed, ((512, 8320, 4160), expected_ram));
            }

            let mut batches = Vec::with_capacity(4);
            for dp in 0..4usize {
                let mut b = StepBatch::dummy();
                b.is_dummy = false;
                b.token_ids = vec![1000 + dp as i32];
                batches.push(b);
            }
            master.broadcast_forward_step(plan, &batches, Some((1, 1)), 1, false)?;
            let resps = master.collect_resps()?;
            assert_eq!(resps.len(), 3);
            for (idx, (node_rank, resp)) in resps.iter().enumerate() {
                let expected_node = idx + 1;
                assert_eq!(*node_rank, expected_node);
                match resp {
                    ClusterStepResp::ForwardStep(v) => {
                        assert_eq!(v.len(), 1);
                        assert_eq!(v[0].0, expected_node);
                        assert_eq!(v[0].1.greedy_tokens, vec![7000 + expected_node as i32]);
                    }
                    other => panic!("unexpected resp: {other:?}"),
                }
            }

            master.broadcast_cmd(&ClusterStepCmd::Shutdown)?;
            let acks = master.collect_resps()?;
            assert_eq!(acks.len(), 3);
            assert!(acks.iter().all(|(_, r)| matches!(r, ClusterStepResp::Ack)));
            Ok(())
        });

        let mut worker_handles = Vec::new();
        for node_rank in [3usize, 1, 2] {
            let addr_w = addr.clone();
            let exp_root = expected_root.clone();
            worker_handles.push(std::thread::spawn(move || {
                let wcfg = ClusterConfig {
                    nnodes: 4,
                    node_rank,
                    master_addr: Some(addr_w),
                    rank_table_file: None,
                    connect_timeout_secs: 10,
                };
                let (mut worker, got_root) =
                    ClusterWorker::connect_and_bootstrap(&wcfg, plan, &dummy_model(true)).unwrap();
                assert_eq!(got_root.internal, exp_root.internal);
                let my_blocks = if node_rank == 2 { (512, 8320, 4160) } else { (640, 9000, 4500) };
                let agreed = worker
                    .report_and_receive_kv_plan(40 * 1024 * 1024 * 1024, my_blocks)
                    .unwrap();
                assert_eq!(agreed, (512, 8320, 4160));
                for expected_ram in [2048, 0] {
                    let ram = if node_rank == 3 { expected_ram } else { 3072 };
                    let agreed = worker.report_and_receive_kv_plan_with_ram(40 << 30, my_blocks, ram).unwrap();
                    assert_eq!(agreed, ((512, 8320, 4160), expected_ram));
                }
                match worker.recv_cmd().unwrap() {
                    ClusterStepCmd::ForwardStep {
                        local_dp_batches, ..
                    } => {
                        assert_eq!(local_dp_batches.len(), 1);
                        assert_eq!(local_dp_batches[0].0, node_rank);
                        assert_eq!(local_dp_batches[0].1.token_ids, vec![1000 + node_rank as i32]);
                        worker
                            .send_resp(&ClusterStepResp::ForwardStep(vec![(
                                node_rank,
                                StepOutput {
                                    greedy_tokens: vec![7000 + node_rank as i32],
                                    top_logprobs: Vec::new(),
                                    full_logits: None,
                                    ran_graphed: true,
                                },
                            )]))
                            .unwrap();
                    }
                    other => panic!("unexpected cmd: {other:?}"),
                }
                assert!(matches!(worker.recv_cmd().unwrap(), ClusterStepCmd::Shutdown));
                worker.send_resp(&ClusterStepResp::Ack).unwrap();
            }));
        }

        for h in worker_handles {
            h.join().unwrap();
        }
        master_thread.join().unwrap().unwrap();
    }

    #[test]
    fn ctrl_rank_table_extracts_device0_per_server() {
        let full = r#"{
          "version": "1.0",
          "server_count": "2",
          "server_list": [
            {"server_id": "192.168.0.11", "device": [
              {"device_id": "0", "device_ip": "192.168.155.1", "rank_id": "0"},
              {"device_id": "1", "device_ip": "192.168.155.2", "rank_id": "1"}
            ]},
            {"server_id": "192.168.0.12", "device": [
              {"device_id": "0", "device_ip": "192.168.155.5", "rank_id": "8"},
              {"device_id": "1", "device_ip": "192.168.155.6", "rank_id": "9"}
            ]}
          ],
          "status": "completed"
        }"#;
        let ctrl = build_ctrl_rank_table_json(full, 2).unwrap();
        let v: serde_json::Value = serde_json::from_str(&ctrl).unwrap();
        assert_eq!(v["server_count"], "2");
        assert_eq!(v["server_list"][0]["device"][0]["device_ip"], "192.168.155.1");
        assert_eq!(v["server_list"][0]["device"][0]["rank_id"], "0");
        assert_eq!(v["server_list"][1]["device"][0]["device_ip"], "192.168.155.5");
        assert_eq!(v["server_list"][1]["device"][0]["rank_id"], "1");
    }

    #[test]
    fn active_ram_plan_compatibility_and_limits() {
        let legacy = MasterKvPlan { num_swa_blocks: 640, num_c1_blocks: 7264, num_c2_blocks: 3632 };
        let old_json = serde_json::to_vec(&legacy).unwrap();
        let decoded: WireKvPlan = serde_json::from_slice(&old_json).unwrap();
        assert_eq!(decoded.blocks(15_824).unwrap(), ((640, 7264, 3632), 15_824));
        let wire = WireKvPlan { hbm: legacy, num_ram_c2_blocks: Some(15_824) };
        let new_json = serde_json::to_vec(&wire).unwrap();
        assert_eq!(serde_json::from_slice::<MasterKvPlan>(&new_json).unwrap(), legacy);
        assert!(wire.blocks(8192).is_err());
        let old_report = serde_json::json!({
            "node_rank": 1, "min_free_hbm": 1024, "recommended_swa_blocks": 640,
            "recommended_c1_blocks": 7264, "recommended_c2_blocks": 3632
        });
        let report = serde_json::from_value::<WorkerMemReport>(old_report).unwrap();
        assert_eq!(report.recommended_ram_c2_blocks, 0);
    }

    #[test]
    fn roce_packet_encode_decode_roundtrip() {
        let msg = MasterKvPlan {
            num_swa_blocks: 640,
            num_c1_blocks: 12128,
            num_c2_blocks: 6064,
        };
        let payload = vec![0xDEu8, 0xAD, 0xBE, 0xEF, 0x42];
        let pkt = encode_packet(&msg, &payload).unwrap();
        let (dec, bin): (MasterKvPlan, Vec<u8>) = decode_packet(&pkt).unwrap();
        assert_eq!(dec, msg);
        assert_eq!(bin, payload);
        assert!(decode_packet::<MasterKvPlan>(&pkt[..11]).is_err());
        assert!(decode_packet::<MasterKvPlan>(&pkt[..pkt.len() - 1]).is_err());
    }

    #[test]
    fn kdn_batch_cmds_and_resps_roundtrip() {
        let b0 = AscendChunkBlocks { c1_b0: 1, c1_b1: 2, c2_b: 3, swa_b1: 4 };
        let b1 = AscendChunkBlocks { c1_b0: 5, c1_b1: 6, c2_b: 7, swa_b1: 0 };
        let sc = ClusterStepCmd::KdnScatterBatch {
            dp_idx: 1,
            items: vec![(b0, vec![1, 2, 3, 4]), (b1, vec![9, 8, 7])],
        };
        let (w, bin) = sc.encode();
        match ClusterStepCmd::decode(w, &bin).unwrap() {
            ClusterStepCmd::KdnScatterBatch { dp_idx, items } => {
                assert_eq!(dp_idx, 1);
                assert_eq!(items.len(), 2);
                assert_eq!(items[0], (b0, vec![1, 2, 3, 4]));
                assert_eq!(items[1], (b1, vec![9, 8, 7]));
            }
            other => panic!("unexpected {other:?}"),
        }
        let resp = ClusterStepResp::KdnGatherBatch(vec![vec![10, 20], vec![30, 40, 50]]);
        let (wr, rbin) = resp.encode();
        match ClusterStepResp::decode(wr, &rbin).unwrap() {
            ClusterStepResp::KdnGatherBatch(v) => {
                assert_eq!(v, vec![vec![10, 20], vec![30, 40, 50]]);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
