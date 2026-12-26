//! Standalone `dsv41-kdn-smoke` CLI for Ascend 910B <-> `LMKDN001` verification,
//! cross-hardware Ascend <-> Apple Silicon MLX parity file exchange, and TCP data-plane smoke.
//!
//! Usage:
//!   dsv41-kdn-smoke --self-test [--chunks N] [--policy asymmetric_wan|elide_swa_tail_lossless|full_lossless]
//!   dsv41-kdn-smoke --export-file <path> [--chunks N] [--policy ...] [--bitplane] [--model-id ...]
//!   dsv41-kdn-smoke --import-file <path>
//!   dsv41-kdn-smoke --push-tcp <host:port> [--chunks N] [--policy ...] [--model-id ...]

use anyhow::{bail, ensure, Context, Result};
use deepseek_v41_ascend::kdn_bridge::{
    codec_options_for, make_synthetic_dsv41_chunk, parse_transfer_policy, read_kdn_frames_file,
    write_kdn_frames_file, AscendChunkBlocks, AscendHbmPagedBackend, HostAscendPagedHbmIo,
};
use lmkdn::adapters::{
    PagedPinnedBridge, SimulatedUnifiedArenaBackend, UnifiedSliceBridge,
};
use lmkdn::addressing::{sha256_bytes, vision_cache_sentinel, ChunkId, PrefixChainHasher};
use lmkdn::codec::bf16_to_f32;
use lmkdn::dsv41::{
    decode_dsv41_chunk, extract_swa_recompute_tokens, Dsv41HostChunk, DSV41_DEFAULT_BLOCK_TOKENS,
    DSV41_INDEXER_DIM, DSV41_LONG_SOURCE_LAYERS, DSV41_PROFILE_ID, DSV41_SWA_WINDOW_TOKENS,
};
use lmkdn::profile::TransferPolicy;
use lmkdn::store::MemoryKvStore;
use lmkdn::tcp_transport::{TcpKvServer, TcpKvTransport, TcpTransportConfig};
use lmkdn::transport::{KvDeviceBridge, SwaRecomputeHint};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

fn build_deterministic_multimodal_prompt(n_chunks: usize) -> Vec<i32> {
    let total = n_chunks * DSV41_DEFAULT_BLOCK_TOKENS;
    let img_sha = sha256_bytes(b"dsv41-kdn-smoke-canonical-image-v1");
    let mut prompt = Vec::with_capacity(total);
    for pos in 0..total {
        // Embed 128 canonical vision sentinels near the middle of the prompt when >= 2 chunks
        if n_chunks >= 2 && pos >= 256 && pos < 384 {
            prompt.push(vision_cache_sentinel(&img_sha, pos - 256));
        } else {
            prompt.push(1000 + (pos as i32));
        }
    }
    prompt
}

fn build_fixture_query() -> Vec<f32> {
    (0..DSV41_INDEXER_DIM)
        .map(|d| (d as f32 * 0.31).sin())
        .collect()
}

fn stage_ascend_origin(
    model_id: &str,
    n_chunks: usize,
    policy: TransferPolicy,
    bitplane_override: Option<bool>,
) -> Result<(
    Vec<i32>,
    Vec<ChunkId>,
    Vec<Dsv41HostChunk>,
    Arc<HostAscendPagedHbmIo>,
    Arc<AscendHbmPagedBackend<HostAscendPagedHbmIo>>,
    PagedPinnedBridge<AscendHbmPagedBackend<HostAscendPagedHbmIo>>,
)> {
    let prompt = build_deterministic_multimodal_prompt(n_chunks);
    let hasher = PrefixChainHasher::new(model_id, DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let cids = hasher.hash_all_full_blocks(&prompt);
    let query = build_fixture_query();
    let needle_row = 27usize;

    let origin_io = Arc::new(HostAscendPagedHbmIo::new(n_chunks * 4 + 8));
    let origin_backend = Arc::new(AscendHbmPagedBackend::new(
        model_id,
        0,
        Arc::clone(&origin_io),
    ));
    origin_backend.set_include_swa(policy == TransferPolicy::FullLossless);
    let origin_bridge = PagedPinnedBridge::new(
        "ascend-910b-kdn-smoke",
        n_chunks.max(4) + 4,
        Arc::clone(&origin_backend),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    origin_bridge.set_codec_override(Some(codec_options_for(policy, bitplane_override)));

    let mut ground_truth = Vec::with_capacity(n_chunks);
    for (idx, &cid) in cids.iter().enumerate() {
        let blocks = AscendChunkBlocks {
            c1_b0: (idx * 2 + 1) as i32,
            c1_b1: (idx * 2 + 2) as i32,
            c2_b: (idx + 1) as i32,
            swa_b1: if idx + 1 == n_chunks { (idx * 2 + 2) as i32 } else { 0 },
        };
        let include_swa_fixture = idx + 1 == n_chunks;
        let chunk = make_synthetic_dsv41_chunk(
            cid,
            model_id,
            idx * DSV41_DEFAULT_BLOCK_TOKENS,
            DSV41_DEFAULT_BLOCK_TOKENS,
            &query,
            needle_row,
            include_swa_fixture,
        )?;
        origin_io.write_host_chunk(blocks, &chunk)?;
        let slot = origin_bridge
            .register_prefilled_chunk(
                cid,
                idx * DSV41_DEFAULT_BLOCK_TOKENS,
                DSV41_DEFAULT_BLOCK_TOKENS,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        origin_backend.bind_slot(slot, blocks);
        ground_truth.push(chunk);
    }

    Ok((prompt, cids, ground_truth, origin_io, origin_backend, origin_bridge))
}

fn run_self_test(model_id: &str, n_chunks: usize, policy: TransferPolicy, bitplane: Option<bool>) -> Result<()> {
    println!("=== dsv41-kdn-smoke --self-test (Ascend Paged HBM <-> LMKDN001 <-> TcpKvServer <-> MLX Unified Edge) ===");
    println!(
        "model_id={model_id} | profile={DSV41_PROFILE_ID} | chunks={n_chunks} ({} tokens) | policy={policy:?}",
        n_chunks * DSV41_DEFAULT_BLOCK_TOKENS
    );

    let (prompt, cids, ground_truth, _origin_io, origin_backend, origin_bridge) =
        stage_ascend_origin(model_id, n_chunks, policy, bitplane)?;
    let query = build_fixture_query();
    let needle_row = 27usize;

    let total_raw_with_swa: usize = ground_truth.iter().map(|c| c.raw_bf16_bytes()).sum();
    let total_raw_long_only: usize = ground_truth
        .iter()
        .map(|c| {
            c.long_kv.iter().map(|t| t.bf16_byte_len()).sum::<usize>()
                + c.indexer_keys.iter().map(|t| t.bf16_byte_len()).sum::<usize>()
        })
        .sum();

    // 1) Measure PagedPinnedBridge -> LMKDN001 encoding speed & compression
    let t_enc = Instant::now();
    let mut frames = Vec::with_capacity(n_chunks);
    let mut wire_bytes_total = 0usize;
    for (idx, &cid) in cids.iter().enumerate() {
        origin_backend.set_include_swa(policy == TransferPolicy::FullLossless && idx + 1 == n_chunks);
        let frame = origin_bridge
            .export_chunk(cid, policy)
            .map_err(|e| anyhow::anyhow!("export_chunk[{idx}]: {e}"))?;
        wire_bytes_total += frame.to_bytes().map_err(|e| anyhow::anyhow!("{e}"))?.len();
        frames.push(frame);
    }
    let dt_enc = t_enc.elapsed().as_secs_f64().max(1e-9);
    let enc_mbs = (total_raw_long_only as f64 / (1024.0 * 1024.0)) / dt_enc;
    let origin_stats = origin_bridge.stats();

    // 2) Live loopback TcpKvServer backed by MLX UnifiedSliceBridge (TP=4)
    let mlx_backend = Arc::new(SimulatedUnifiedArenaBackend::new(
        model_id,
        DSV41_DEFAULT_BLOCK_TOKENS,
        0,
        4,
    ));
    let mlx_bridge = Arc::new(
        UnifiedSliceBridge::new("mlx-edge-tp4", n_chunks.max(4) + 4, Arc::clone(&mlx_backend))
            .map_err(|e| anyhow::anyhow!("{e}"))?,
    );
    let store = Arc::new(MemoryKvStore::new(128 * 1024 * 1024));
    let bind: SocketAddr = "127.0.0.1:0".parse()?;
    let server = TcpKvServer::bind_with_bridge(
        bind,
        "mlx-edge-tp4",
        store,
        Some(Arc::clone(&mlx_bridge) as Arc<dyn KvDeviceBridge>),
        TcpTransportConfig::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let xport = TcpKvTransport::with_defaults();
    xport.register_peer("mlx-edge-tp4", server.local_addr());

    let swa_hint = (policy != TransferPolicy::FullLossless)
        .then(|| SwaRecomputeHint::for_prefix(prompt.len(), DSV41_SWA_WINDOW_TOKENS));
    if let Some(ref hint) = swa_hint {
        let tail = extract_swa_recompute_tokens(&prompt, hint).map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(
            tail.len() == DSV41_SWA_WINDOW_TOKENS,
            "SWA recompute tail mismatch: {}",
            tail.len()
        );
    }

    let t_tcp = Instant::now();
    let push_rep = xport
        .push_chunked_prefill("mlx-edge-tp4", &cids, true, swa_hint.clone(), |idx, _| {
            Ok(frames[idx].clone())
        })
        .map_err(|e| anyhow::anyhow!("push_chunked_prefill: {e}"))?;
    let dt_tcp = t_tcp.elapsed().as_secs_f64().max(1e-9);
    let tcp_mbs = (push_rep.total_wire_bytes as f64 / (1024.0 * 1024.0)) / dt_tcp;
    ensure!(push_rep.transferred_chunks == n_chunks);
    ensure!(push_rep.deduplicated_chunks == 0);

    // 3) Second push verifies 100% probe_missing deduplication (0 bytes on wire)
    let dedup_rep = xport
        .push_chunked_prefill("mlx-edge-tp4", &cids, true, swa_hint.clone(), |idx, _| {
            Ok(frames[idx].clone())
        })
        .map_err(|e| anyhow::anyhow!("dedup push_chunked_prefill: {e}"))?;
    ensure!(dedup_rep.transferred_chunks == 0);
    ensure!(dedup_rep.deduplicated_chunks == n_chunks);
    ensure!(dedup_rep.total_wire_bytes == 0);

    // 4) Verify 0-bit exact LongKv parity + 100% Indexer Top-1 needle recall on MLX edge
    let mut top1_matches = 0usize;
    let mut top1_total = 0usize;
    for (idx, &cid) in cids.iter().enumerate() {
        let slot = mlx_bridge
            .slot_of(&cid)
            .ok_or_else(|| anyhow::anyhow!("MLX edge missing hydrated chunk {idx}"))?;
        let got = mlx_backend
            .get_slot_chunk(slot)
            .ok_or_else(|| anyhow::anyhow!("MLX edge missing chunk data at slot {slot}"))?;
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            let exp_l = &ground_truth[idx].long_kv_layer(layer).unwrap().bf16_data;
            let got_l = &got.long_kv_layer(layer).unwrap().bf16_data;
            ensure!(
                got_l == exp_l,
                "LongKv bit mismatch at chunk {idx} layer {layer}"
            );
            let idx_t = got.indexer_layer(layer).unwrap();
            let best_r = (0..idx_t.rows)
                .max_by(|&r1, &r2| {
                    let s = |r: usize| -> f32 {
                        (0..DSV41_INDEXER_DIM)
                            .map(|d| bf16_to_f32(idx_t.bf16_data[r * DSV41_INDEXER_DIM + d]) * query[d])
                            .sum()
                    };
                    s(r1).partial_cmp(&s(r2)).unwrap()
                })
                .unwrap();
            top1_total += 1;
            if best_r == needle_row.min(idx_t.rows - 1) {
                top1_matches += 1;
            }
        }
    }
    ensure!(
        top1_matches == top1_total,
        "Indexer Top-1 needle recall {top1_matches}/{top1_total} != 100%"
    );

    // 5) Verify Ascend-side H2D import path (LMKDN001 -> AscendHbmPagedBackend -> re-read exact LongKv)
    let dest_io = Arc::new(HostAscendPagedHbmIo::new(n_chunks * 4 + 8));
    let dest_backend = Arc::new(AscendHbmPagedBackend::new(
        model_id,
        0,
        Arc::clone(&dest_io),
    ));
    let dest_bridge = PagedPinnedBridge::new(
        "ascend-910b-import",
        n_chunks.max(4) + 4,
        Arc::clone(&dest_backend),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let t_dec = Instant::now();
    for (idx, frame) in frames.iter().enumerate() {
        let blocks = AscendChunkBlocks {
            c1_b0: (idx * 2 + 1) as i32,
            c1_b1: (idx * 2 + 2) as i32,
            c2_b: (idx + 1) as i32,
            swa_b1: 0,
        };
        let slot = dest_bridge
            .register_prefilled_chunk(
                frame.chunk_id,
                frame.token_start,
                frame.token_count,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        dest_backend.bind_slot(slot, blocks);
        dest_bridge
            .import_chunk(frame, swa_hint.as_ref())
            .map_err(|e| anyhow::anyhow!("import_chunk[{idx}]: {e}"))?;
        let re_read = dest_io.read_host_chunk(
            blocks,
            frame.chunk_id,
            model_id,
            frame.token_start,
            false,
        )?;
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            ensure!(
                re_read.long_kv_layer(layer).unwrap().bf16_data
                    == ground_truth[idx].long_kv_layer(layer).unwrap().bf16_data,
                "Ascend H2D import parity mismatch at chunk {idx} layer {layer}"
            );
        }
    }
    let dt_dec = t_dec.elapsed().as_secs_f64().max(1e-9);
    let dec_mbs = (total_raw_long_only as f64 / (1024.0 * 1024.0)) / dt_dec;

    let ratio_long = total_raw_long_only as f64 / (wire_bytes_total.max(1) as f64);
    let ratio_eff = total_raw_with_swa as f64 / (wire_bytes_total.max(1) as f64);
    println!(
        "[PASS] Encode: raw_long={:.2} MiB (raw_with_swa={:.2} MiB) -> wire={:.2} MiB | ratio_long={ratio_long:.2}x | ratio_eff={ratio_eff:.2}x | bitplane_saved={} B | {:.1} MB/s",
        total_raw_long_only as f64 / (1024.0 * 1024.0),
        total_raw_with_swa as f64 / (1024.0 * 1024.0),
        wire_bytes_total as f64 / (1024.0 * 1024.0),
        origin_stats.bitplane_saved_bytes,
        enc_mbs
    );
    println!(
        "[PASS] TcpKvServer Push: {}/{} chunks ({} B) in {:.2} ms ({tcp_mbs:.1} MB/s) | 2nd push dedup={}/{} (0 B)",
        push_rep.transferred_chunks,
        push_rep.total_chunks,
        push_rep.total_wire_bytes,
        dt_tcp * 1000.0,
        dedup_rep.deduplicated_chunks,
        dedup_rep.total_chunks
    );
    println!(
        "[PASS] MLX Unified Edge Parity: LongKv 0-bit EXACT (4/4 layers x {n_chunks} chunks) | Indexer Top-1 needle recall={top1_matches}/{top1_total} (100%)"
    );
    println!(
        "[PASS] Ascend H2D Import Parity: LongKv 0-bit EXACT | decode+H2D={dec_mbs:.1} MB/s | SWA hints={}",
        dest_backend.received_swa_hints().len()
    );
    server.shutdown();
    Ok(())
}

fn run_export_file(
    path: &str,
    model_id: &str,
    n_chunks: usize,
    policy: TransferPolicy,
    bitplane: Option<bool>,
) -> Result<()> {
    let (prompt, cids, ground_truth, _io, backend, bridge) =
        stage_ascend_origin(model_id, n_chunks, policy, bitplane)?;
    let t0 = Instant::now();
    let mut frames = Vec::with_capacity(n_chunks);
    for (idx, &cid) in cids.iter().enumerate() {
        backend.set_include_swa(policy == TransferPolicy::FullLossless && idx + 1 == n_chunks);
        let frame = bridge
            .export_chunk(cid, policy)
            .map_err(|e| anyhow::anyhow!("export_chunk[{idx}]: {e}"))?;
        frames.push(frame);
    }
    let written = write_kdn_frames_file(path, &frames)?;
    let raw_bytes: usize = ground_truth.iter().map(|c| c.raw_bf16_bytes()).sum();
    let ratio = raw_bytes as f64 / (written.max(1) as f64);
    let swa_hint = (policy != TransferPolicy::FullLossless)
        .then(|| SwaRecomputeHint::for_prefix(prompt.len(), DSV41_SWA_WINDOW_TOKENS));
    let file_sha = ChunkId(sha256_bytes(&std::fs::read(path)?)).to_hex();
    let summary = serde_json::json!({
        "ok": true,
        "action": "export_file",
        "path": path,
        "file_sha256": file_sha,
        "model_id": model_id,
        "kdn_profile_id": DSV41_PROFILE_ID,
        "policy": policy,
        "chunks": frames.len(),
        "tokens": prompt.len(),
        "raw_bf16_bytes": raw_bytes,
        "wire_bytes": written,
        "compression_ratio": ratio,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "swa_recompute_hint": swa_hint,
        "chunk_ids": frames.iter().map(|f| f.chunk_id.to_hex()).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn run_import_file(path: &str) -> Result<()> {
    let t0 = Instant::now();
    let frames = read_kdn_frames_file(path)?;
    let model_id = frames[0].model_id.clone();
    let dest_io = Arc::new(HostAscendPagedHbmIo::new(frames.len() * 4 + 8));
    let dest_backend = Arc::new(AscendHbmPagedBackend::new(
        &model_id,
        0,
        Arc::clone(&dest_io),
    ));
    let dest_bridge = PagedPinnedBridge::new(
        "ascend-910b-import-file",
        frames.len().max(4) + 4,
        Arc::clone(&dest_backend),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut total_tokens = 0usize;
    let mut any_swa_elided = false;
    let mut chunk_reports = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.iter().enumerate() {
        let decoded = decode_dsv41_chunk(frame).map_err(|e| anyhow::anyhow!("decode[{idx}]: {e}"))?;
        if decoded.swa_elided {
            any_swa_elided = true;
        }
        let blocks = AscendChunkBlocks {
            c1_b0: (idx * 2 + 1) as i32,
            c1_b1: (idx * 2 + 2) as i32,
            c2_b: (idx + 1) as i32,
            swa_b1: 0,
        };
        let slot = dest_bridge
            .register_prefilled_chunk(frame.chunk_id, frame.token_start, frame.token_count)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        dest_backend.bind_slot(slot, blocks);
        let hint = decoded
            .swa_elided
            .then(|| SwaRecomputeHint::for_prefix(frame.token_start + frame.token_count, DSV41_SWA_WINDOW_TOKENS));
        dest_bridge
            .import_chunk(frame, hint.as_ref())
            .map_err(|e| anyhow::anyhow!("import_chunk[{idx}]: {e}"))?;

        // Verify exact Ascend HBM LongKv scatter + gather round-trip
        let re_read = dest_io.read_host_chunk(
            blocks,
            frame.chunk_id,
            &model_id,
            frame.token_start,
            false,
        )?;
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            ensure!(
                re_read.long_kv_layer(layer).unwrap().bf16_data
                    == decoded.host.long_kv_layer(layer).unwrap().bf16_data,
                "Ascend HBM import verification failed at chunk {idx} layer {layer}"
            );
        }

        total_tokens += frame.token_count;
        chunk_reports.push(serde_json::json!({
            "chunk_id": frame.chunk_id.to_hex(),
            "token_start": frame.token_start,
            "token_count": frame.token_count,
            "swa_elided": frame.swa_elided,
            "tensors": frame.tensors.len(),
            "payload_bytes": frame.payload.len(),
        }));
    }

    let swa_hint = any_swa_elided
        .then(|| SwaRecomputeHint::for_prefix(total_tokens, DSV41_SWA_WINDOW_TOKENS));
    let summary = serde_json::json!({
        "ok": true,
        "action": "import_file",
        "path": path,
        "model_id": model_id,
        "kdn_profile_id": frames[0].profile_id,
        "hydrated_chunks": frames.len(),
        "hydrated_blocks": frames.len() * 2,
        "hydrated_tokens": total_tokens,
        "swa_elided": any_swa_elided,
        "swa_recompute_tokens": swa_hint.as_ref().map(|h| h.swa_tail_tokens).unwrap_or(0),
        "swa_recompute_hint": swa_hint,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "chunks": chunk_reports,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn run_push_tcp(
    target_addr: &str,
    model_id: &str,
    n_chunks: usize,
    policy: TransferPolicy,
    bitplane: Option<bool>,
) -> Result<()> {
    let addr: SocketAddr = target_addr
        .parse()
        .with_context(|| format!("invalid target TCP addr '{target_addr}'"))?;
    let (prompt, cids, _gt, _io, backend, bridge) =
        stage_ascend_origin(model_id, n_chunks, policy, bitplane)?;
    let xport = TcpKvTransport::with_defaults();
    xport.register_peer(target_addr, addr);
    let swa_hint = (policy != TransferPolicy::FullLossless)
        .then(|| SwaRecomputeHint::for_prefix(prompt.len(), DSV41_SWA_WINDOW_TOKENS));

    let rep = xport
        .push_chunked_prefill(target_addr, &cids, true, swa_hint, |idx, cid| {
            backend.set_include_swa(policy == TransferPolicy::FullLossless && idx + 1 == n_chunks);
            bridge.export_chunk(cid, policy)
        })
        .map_err(|e| anyhow::anyhow!("TCP push to {target_addr} failed: {e}"))?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut mode = "self-test".to_string();
    let mut file_path: Option<String> = None;
    let mut tcp_addr: Option<String> = None;
    let mut n_chunks: usize = 4;
    let mut policy_str: Option<String> = None;
    let mut bitplane: Option<bool> = None;
    let mut model_id = "DeepSeek-V4.1-Flash-1214".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--self-test" => {
                mode = "self-test".to_string();
            }
            "--export-file" => {
                i += 1;
                file_path = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("--export-file requires a path"))?
                        .clone(),
                );
                mode = "export-file".to_string();
            }
            "--import-file" => {
                i += 1;
                file_path = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("--import-file requires a path"))?
                        .clone(),
                );
                mode = "import-file".to_string();
            }
            "--push-tcp" => {
                i += 1;
                tcp_addr = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("--push-tcp requires <host:port>"))?
                        .clone(),
                );
                mode = "push-tcp".to_string();
            }
            "--chunks" => {
                i += 1;
                n_chunks = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--chunks requires N"))?
                    .parse()?;
                ensure!(n_chunks >= 1, "--chunks must be >= 1");
            }
            "--policy" => {
                i += 1;
                policy_str = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("--policy requires value"))?
                        .clone(),
                );
            }
            "--bitplane" => {
                bitplane = Some(true);
            }
            "--no-bitplane" => {
                bitplane = Some(false);
            }
            "--model-id" => {
                i += 1;
                model_id = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--model-id requires value"))?
                    .clone();
            }
            "-h" | "--help" => {
                println!(
                    "Usage:\n  \
                     dsv41-kdn-smoke --self-test [--chunks N] [--policy asymmetric_wan|elide_swa_tail_lossless|full_lossless] [--bitplane]\n  \
                     dsv41-kdn-smoke --export-file <path> [--chunks N] [--policy ...] [--bitplane] [--model-id ...]\n  \
                     dsv41-kdn-smoke --import-file <path>\n  \
                     dsv41-kdn-smoke --push-tcp <host:port> [--chunks N] [--policy ...] [--model-id ...]"
                );
                return Ok(());
            }
            other => bail!("unknown argument '{other}' (use --help)"),
        }
        i += 1;
    }

    let policy = parse_transfer_policy(policy_str.as_deref())?;
    match mode.as_str() {
        "self-test" => run_self_test(&model_id, n_chunks, policy, bitplane),
        "export-file" => run_export_file(
            file_path.as_deref().unwrap(),
            &model_id,
            n_chunks,
            policy,
            bitplane,
        ),
        "import-file" => run_import_file(file_path.as_deref().unwrap()),
        "push-tcp" => run_push_tcp(
            tcp_addr.as_deref().unwrap(),
            &model_id,
            n_chunks,
            policy,
            bitplane,
        ),
        other => bail!("unknown mode '{other}'"),
    }
}
