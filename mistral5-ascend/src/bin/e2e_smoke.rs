//! Real 8x Ascend 910B (TP8/EP8 HCCS) End-to-End Hardware Verification Suite for Mistral 5 Flash.
//!
//! Generates a deterministic, full-dimension (`dim=5632`, 40 GDP heads, 32 DSA Q heads, 512 OCP MXFP4 experts,
//! 3-stream WideResidual, Depth-3 MTP, 2-layer Pixtral Vision) safetensors model fixture and proves:
//!   1. 1-card TP1/EP1 vs 8-card TP8/EP8 HCCS parity (hidden-state tolerance 0.05 and identical tokens)
//!   2. Lossless Depth-3 MTP Speculative Decoding parity (MTP-3 == pure greedy, bit-identical tokens!)
//!   3. True Continuous Batching (`B=4` packed forward == `B=1` individual forward, exact match!)
//!   4. Dual-Path MXFP4 parity (Dequant+Cube `gemv_max_m=0` vs Fused AIV GEMV `gemv_max_m=8`) on this fixture.
//!   5. Native Ascend 910B Pixtral Vision Encoder + Multimodal `[IMG]` embedding injection on 8x 910B!

use anyhow::Result;
use half::bf16;
use image::{Rgb, RgbImage};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;
use std::time::Instant;

use mistral5_ascend::cluster::ClusterConfig;
use mistral5_ascend::model::mxfp4_gemv_launched;
use mistral5_ascend::model::Mistral5Engine;

struct StWriter {
    entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl StWriter {
    fn new() -> Self { Self { entries: Vec::new() } }

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64, scale: f32) {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut raw = vec![0u8; n * 2];
        for i in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale;
            let bits = bf16::from_f32(f).to_bits().to_le_bytes();
            raw[i * 2] = bits[0];
            raw[i * 2 + 1] = bits[1];
        }
        self.entries.push((name.into(), "BF16".to_string(), shape, raw));
    }

    fn add_bf16_const(&mut self, name: impl Into<String>, shape: Vec<usize>, val: f32) {
        let n: usize = shape.iter().product();
        let bits = bf16::from_f32(val).to_bits().to_le_bytes();
        let mut raw = vec![0u8; n * 2];
        for i in 0..n {
            raw[i * 2] = bits[0];
            raw[i * 2 + 1] = bits[1];
        }
        self.entries.push((name.into(), "BF16".to_string(), shape, raw));
    }

    fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64, scale: f32) {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        let mut raw = vec![0u8; n * 4];
        for i in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale;
            raw[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        self.entries.push((name.into(), "F32".to_string(), shape, raw));
    }

    fn write_shard(self, path: &Path, shard_name: &str, weight_map: &mut BTreeMap<String, String>) -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for (k, dt, sh, raw) in &self.entries {
            weight_map.insert(k.clone(), shard_name.to_string());
            hdr.insert(k.clone(), serde_json::json!({
                "dtype": dt,
                "shape": sh,
                "data_offsets": [off, off + raw.len()],
            }));
            off += raw.len();
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        while (8 + hdr_bytes.len()) % 64 != 0 { hdr_bytes.push(b' '); }
        let mut f = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?);
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for (_, _, _, raw) in &self.entries {
            f.write_all(raw)?;
        }
        f.flush()?;
        Ok(())
    }
}

/// Write 512 MXFP4 experts for one MoE prefix into a dedicated shard quickly by streaming reusable 1-expert patterns.
fn write_moe_experts_shard(
    path: &Path,
    shard_name: &str,
    prefix: &str,
    seed_base: u64,
    weight_map: &mut BTreeMap<String, String>,
) -> Result<()> {
    let w1_len = 7168usize * 768;
    let w1s_len = 7168usize * 48;
    let w2_len = 1536usize * 3584;
    let w2s_len = 1536usize * 224;

    // 16 distinct pseudo-random expert byte patterns (small RAM, fast NVMe streaming!)
    let mut pat_w1 = Vec::with_capacity(16);
    let mut pat_w1s = Vec::with_capacity(16);
    let mut pat_w2 = Vec::with_capacity(16);
    let mut pat_w2s = Vec::with_capacity(16);
    for p in 0..16u64 {
        let mut s = seed_base.wrapping_add(p * 1000003);
        let mut b1 = vec![0u8; w1_len];
        for x in &mut b1 { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); *x = (s >> 56) as u8; }
        let s1 = vec![120u8 + (p % 3) as u8; w1s_len]; // ~2^-7 scale -> well-behaved activations
        let mut b2 = vec![0u8; w2_len];
        for x in &mut b2 { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); *x = (s >> 56) as u8; }
        let s2 = vec![119u8 + (p % 3) as u8; w2s_len];
        pat_w1.push(b1); pat_w1s.push(s1); pat_w2.push(b2); pat_w2s.push(s2);
    }

    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for e in 0..512usize {
        for (suf, sh, len) in [
            ("w1.weight", vec![7168usize, 768], w1_len),
            ("w1.weight_scale", vec![7168, 48], w1s_len),
            ("w2.weight", vec![1536, 3584], w2_len),
            ("w2.weight_scale", vec![1536, 224], w2s_len),
        ] {
            let k = format!("{prefix}.experts.{e}.{suf}");
            weight_map.insert(k.clone(), shard_name.to_string());
            hdr.insert(k, serde_json::json!({
                "dtype": "U8",
                "shape": sh,
                "data_offsets": [off, off + len],
            }));
            off += len;
        }
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    while (8 + hdr_bytes.len()) % 64 != 0 { hdr_bytes.push(b' '); }
    let mut f = BufWriter::with_capacity(8 * 1024 * 1024, File::create(path)?);
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for e in 0..512usize {
        let p = e % 16;
        f.write_all(&pat_w1[p])?;
        f.write_all(&pat_w1s[p])?;
        f.write_all(&pat_w2[p])?;
        f.write_all(&pat_w2s[p])?;
    }
    f.flush()?;
    Ok(())
}

fn build_fixture(dir: &Path, topk: usize) -> Result<()> {
    let t0 = Instant::now();

    // Hybrid pattern "M-M*EM" (6 sublayers -> 4 blocks: GDP+Dense, GDP-only, DSA+MXFP4-MoE, GDP-only) + MTP + 2L Vision
    // The default topk=4 triggers sparse routing even for the seven-token prompt.
    let params = serde_json::json!({
        "dim": 5632,
        "n_layers": 6,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 1024,
        "tied_embeddings": false,
        "max_position_embeddings": 8192,
        "dsa": {
            "topk": topk,
            "n_heads": 8,
            "head_dim": 128,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": false
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "logit"
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 56,
            "max_image_size": 56,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": true,
            "dsa": { "topk": 4, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6 }
        },
        "hybrid_layer_pattern": "M-M*EM",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": -20.0 },
            "num_householder": 3
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        }
    });
    fs::write(dir.join("params.json"), serde_json::to_string_pretty(&params)?)?;

    let mut wm = BTreeMap::new();
    let mut w = StWriter::new();

    // Global
    w.add_bf16("tok_embeddings.weight", vec![1024, 5632], 1, 0.05);
    w.add_bf16("output.weight", vec![1024, 5632], 2, 0.05);
    w.add_bf16_const("norm.weight", vec![5632], 1.0);
    w.add_bf16("wide_residual_readout.read_logit", vec![3], 3, 0.2);

    let add_wide = |w: &mut StWriter, pfx: &str, sd: u64| {
        w.add_bf16(format!("{pfx}.reader.read_logit"), vec![3], sd, 0.2);
        w.add_bf16(format!("{pfx}.writer.write_logit"), vec![3], sd + 1, 0.1);
        w.add_bf16(format!("{pfx}.writer.discount.retention_logit"), vec![3], sd + 2, 0.5);
    };

    // GDP layers: 0, 2, 5
    for (idx, li) in [0usize, 2, 5].into_iter().enumerate() {
        let sd = 100 + (idx as u64) * 50;
        w.add_bf16_const(format!("layers.{li}.attention_norm.weight"), vec![5632], 1.0);
        add_wide(&mut w, &format!("layers.{li}.attention_connection"), sd);
        w.add_bf16(format!("layers.{li}.attention.wq.weight"), vec![5120, 5632], sd + 3, 0.02);
        w.add_bf16(format!("layers.{li}.attention.wk.weight"), vec![15360, 5632], sd + 4, 0.02);
        w.add_bf16(format!("layers.{li}.attention.wv.weight"), vec![7680, 5632], sd + 5, 0.02);
        w.add_bf16(format!("layers.{li}.attention.wo_gate.weight"), vec![2560, 5632], sd + 6, 0.02);
        w.add_bf16(format!("layers.{li}.attention.w_decay.weight"), vec![40, 5632], sd + 7, 0.02);
        w.add_bf16(format!("layers.{li}.attention.w_beta.weight"), vec![120, 5632], sd + 8, 0.02);
        w.add_bf16(format!("layers.{li}.attention.q_conv1d.weight"), vec![5120, 4], sd + 9, 0.05);
        w.add_bf16(format!("layers.{li}.attention.k_conv1d.weight"), vec![15360, 4], sd + 10, 0.05);
        w.add_bf16(format!("layers.{li}.attention.v_conv1d.weight"), vec![7680, 4], sd + 11, 0.05);
        w.add_bf16(format!("layers.{li}.attention.decay.A_log"), vec![40], sd + 12, 0.5);
        w.add_bf16(format!("layers.{li}.attention.decay.dt_bias"), vec![40], sd + 13, 0.5);
        w.add_bf16_const(format!("layers.{li}.attention.o_norm.weight"), vec![2560], 1.0);
        w.add_bf16(format!("layers.{li}.attention.wo.weight"), vec![5632, 2560], sd + 14, 0.02);
    }

    // Dense FFN layer 1
    w.add_bf16_const("layers.1.ffn_norm.weight", vec![5632], 1.0);
    add_wide(&mut w, "layers.1.ffn_connection", 400);
    w.add_bf16("layers.1.ffn.ffn.w1.weight", vec![22528, 5632], 405, 0.02);
    w.add_bf16("layers.1.ffn.ffn.w2.weight", vec![5632, 22528], 406, 0.02);

    // DSA + LatentMoE at layers.3 AND mtp_layers.0
    let add_dsa = |w: &mut StWriter, pfx: &str, sd: u64| {
        w.add_bf16(format!("{pfx}.wq.weight"), vec![8192, 5632], sd, 0.02);
        w.add_bf16(format!("{pfx}.wk.weight"), vec![256, 5632], sd + 1, 0.02);
        w.add_bf16(format!("{pfx}.wv.weight"), vec![256, 5632], sd + 2, 0.02);
        w.add_bf16(format!("{pfx}.wo.weight"), vec![5632, 8192], sd + 3, 0.02);
        w.add_bf16_const(format!("{pfx}.indexer.q_input_norm.weight"), vec![5632], 1.0);
        w.add_bf16_const(format!("{pfx}.indexer.q_input_norm.bias"), vec![5632], 0.0);
        w.add_bf16(format!("{pfx}.indexer.wq_b.weight"), vec![1024, 5632], sd + 4, 0.02);
        w.add_bf16(format!("{pfx}.indexer.wk.weight"), vec![128, 5632], sd + 5, 0.02);
        w.add_bf16_const(format!("{pfx}.indexer.k_norm.weight"), vec![128], 1.0);
        w.add_bf16_const(format!("{pfx}.indexer.k_norm.bias"), vec![128], 0.0);
        w.add_bf16(format!("{pfx}.indexer.weights_proj.weight"), vec![8, 5632], sd + 6, 0.05);
    };
    let add_moe_dense = |w: &mut StWriter, pfx: &str, has_sc: bool, sd: u64| {
        w.add_bf16(format!("{pfx}.gate.weight"), vec![512, 5632], sd, 0.03);
        w.add_f32(format!("{pfx}.router_biases"), vec![512], sd + 1, 0.1);
        w.add_bf16(format!("{pfx}.routed_expert_down_proj.weight"), vec![1536, 5632], sd + 2, 0.02);
        w.add_bf16_const(format!("{pfx}.routed_expert_norm.weight"), vec![1536], 1.0);
        w.add_bf16(format!("{pfx}.routed_expert_up_proj.weight"), vec![5632, 1536], sd + 3, 0.02);
        w.add_bf16(format!("{pfx}.shared_experts.w1.weight"), vec![7168, 5632], sd + 4, 0.02);
        w.add_bf16(format!("{pfx}.shared_experts.w2.weight"), vec![5632, 7168], sd + 5, 0.02);
        if has_sc {
            w.add_bf16_const(format!("{pfx}.shortcut_moe_pre_norm.weight"), vec![5632], 1.0);
            w.add_bf16(format!("{pfx}.shortcut_moe_reader.read_logit"), vec![3], sd + 6, 0.2);
        }
    };

    w.add_bf16_const("layers.3.attention_norm.weight", vec![5632], 1.0);
    add_wide(&mut w, "layers.3.attention_connection", 500);
    add_dsa(&mut w, "layers.3.attention", 510);
    w.add_bf16_const("layers.3.ffn_norm.weight", vec![5632], 1.0);
    add_wide(&mut w, "layers.3.ffn_connection", 530);
    add_moe_dense(&mut w, "layers.3", true, 540);

    // MTP
    w.add_bf16_const("mtp_norm_e.weight", vec![5632], 1.0);
    w.add_bf16_const("mtp_norm_h.weight", vec![5632], 1.0);
    w.add_bf16("mtp_linear.weight", vec![5632, 11264], 600, 0.02);
    w.add_bf16_const("mtp_norm.weight", vec![5632], 1.0);
    w.add_bf16_const("mtp_layers.0.attention_norm.weight", vec![5632], 1.0);
    add_dsa(&mut w, "mtp_layers.0.attention", 610);
    w.add_bf16_const("mtp_layers.0.ffn_norm.weight", vec![5632], 1.0);
    add_moe_dense(&mut w, "mtp_layers.0", false, 640);

    // 2-layer Pixtral Vision Encoder
    w.add_bf16("vision_encoder.patch_conv.weight", vec![2048, 3, 14, 14], 700, 0.02);
    w.add_bf16_const("vision_encoder.ln_pre.weight", vec![2048], 1.0);
    for i in 0..2 {
        let p = format!("vision_encoder.transformer.layers.{i}");
        let sd = 710 + (i as u64) * 20;
        w.add_bf16_const(format!("{p}.attention_norm.weight"), vec![2048], 1.0);
        w.add_bf16(format!("{p}.attention.wq.weight"), vec![2048, 2048], sd, 0.02);
        w.add_bf16(format!("{p}.attention.wk.weight"), vec![2048, 2048], sd + 1, 0.02);
        w.add_bf16(format!("{p}.attention.wv.weight"), vec![2048, 2048], sd + 2, 0.02);
        w.add_bf16(format!("{p}.attention.wo.weight"), vec![2048, 2048], sd + 3, 0.02);
        w.add_bf16_const(format!("{p}.ffn_norm.weight"), vec![2048], 1.0);
        w.add_bf16(format!("{p}.feed_forward.w1.weight"), vec![6144, 2048], sd + 4, 0.02);
        w.add_bf16(format!("{p}.feed_forward.w2.weight"), vec![2048, 6144], sd + 5, 0.02);
        w.add_bf16(format!("{p}.feed_forward.w3.weight"), vec![6144, 2048], sd + 6, 0.02);
    }
    w.add_bf16_const("pre_mm_projector_norm.weight", vec![2048], 1.0);
    w.add_bf16("patch_merger.merging_layer.weight", vec![2048, 8192], 780, 0.02);
    w.add_bf16("vision_language_adapter.w_in.weight", vec![5632, 2048], 781, 0.02);
    w.add_bf16("vision_language_adapter.w_out.weight", vec![5632, 5632], 782, 0.02);

    w.write_shard(&dir.join("dense.safetensors"), "dense.safetensors", &mut wm)?;
    write_moe_experts_shard(&dir.join("moe_l3.safetensors"), "moe_l3.safetensors", "layers.3", 8000, &mut wm)?;
    write_moe_experts_shard(&dir.join("moe_mtp.safetensors"), "moe_mtp.safetensors", "mtp_layers.0", 9000, &mut wm)?;

    let idx = serde_json::json!({ "metadata": {}, "weight_map": wm });
    fs::write(dir.join("consolidated.safetensors.index.json"), serde_json::to_string(&idx)?)?;
    println!("Generated synthetic full-dim Mistral 5 fixture ({} tensors) in {:.2}s", wm.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

// A small indexer limit exercises graph entry and sparse handoff in one run.
// The reference requests taps to force the regular eager implementation.
fn graph_parity(dir: &Path) -> Result<()> {
    use mistral5_ascend::model::{graph_replays, SpecCommitItem};
    anyhow::ensure!(std::env::var("MISTRAL5_ACL_GRAPH").as_deref() == Ok("1"),
        "--graph-parity needs MISTRAL5_ACL_GRAPH=1");
    let mut cfg = ClusterConfig::from_env_with_overrides(Some((0..8).collect()), None, true)?;
    cfg.moe_tp_sharded = true;
    cfg.load_vision = false;
    let eng = Mistral5Engine::load(dir, cfg)?;
    let mut rows = 0;
    for (width, spec) in [(1usize, false), (4, true)] {
        let initial_counts = graph_replays();
        for pass in 0..2 {
            let mut offset = 0;
            for i in 0..11 {
                let t = match i {
                    0 => 28,
                    6 => 128 - offset - width,
                    _ => width,
                };
                let verify = spec && t == width;
                let ids: Vec<_> = (0..t).map(|j| (17 + (13 * pass + 73 * (offset + j)) % 997) as i32).collect();
                let selected: Vec<_> = (0..t).collect();
                let before = graph_replays();
                let reference = eng.forward_step(700, &ids, &selected, verify, true, true)?;
                let actual = eng.forward_step(701, &ids, &selected, verify, true, false)?;
                if offset + t > 128 || offset + t < 32 {
                    anyhow::ensure!(before == graph_replays(), "invalid graph at {}+{t}", offset);
                }
                anyhow::ensure!(reference.argmax_tokens == actual.argmax_tokens, "token mismatch at {offset}+{t}");
                let expected = reference.full_logits.unwrap();
                let got = actual.full_logits.unwrap();
                anyhow::ensure!(got.len() == t && expected.len() == t);
                for (r,(a,b)) in got.iter().zip(&expected).enumerate() {
                    anyhow::ensure!(!a.is_empty() && a.len() == b.len());
                    let diff = a.iter().zip(b).filter(|(x,y)| !x.is_finite() || x.to_bits() != y.to_bits()).count();
                    anyhow::ensure!(diff == 0, "logits differed at {offset}+{t} row {r}, {diff} of {}", a.len());
                    rows += 1;
                }
                if verify && i == 4 {
                    let commits: Vec<_> = [700u64, 701].into_iter().map(|seq_id| SpecCommitItem {
                        seq_id, base_offset: offset, n_commit: 2, mtp_rollback_offset: 0,
                        sync_mtp_tokens: vec![], sync_h_rows: vec![],
                    }).collect();
                    eng.commit_spec_accept_batch(&commits)?;
                    offset += 2;
                } else {
                    offset += t;
                }
            }
            eng.reset_seq(700)?;
            eng.reset_seq(701)?;
        }
        let idx = usize::from(spec);
        let replays = graph_replays()[idx] - initial_counts[idx];
        anyhow::ensure!(replays > 0, "T={width} did not exercise graph replay");
        println!("GRAPH_PASS,{width},{replays},{rows}");
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    // Use a private directory so simultaneous baseline and candidate
    // runs cannot remove each other's weights. Set TMPDIR to a large disk.
    let dir = std::env::temp_dir().join(format!("m5-e2e-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&dir)?;
    let res = (|| -> Result<()> {
        let graph_test = std::env::args().any(|arg| arg == "--graph-parity");
        build_fixture(&dir, if graph_test { 128 } else { 4 })?;
        if graph_test {
            return graph_parity(&dir);
        }
        let prompt: Vec<i32> = vec![1, 17, 42, 105, 333, 512, 777]; // len=7 > topk=4 -> exercises sparse Lightning Indexer!

        // =========================================================================
        // TEST 1: Single-Card (TP1/EP1) Reference vs 8-Card (TP8/EP8 HCCS) Parity!
        // =========================================================================
        println!("\n=== [1/5] Single-Card TP1/EP1 Reference Run (NPU 0) ===");
        let mut c1 = ClusterConfig::from_env_with_overrides(Some(vec![0]), None, true)?;
        c1.mxfp4_gemv_max_m = 0;
        let (tp1_taps, tp1_gen) = {
            let eng1 = Mistral5Engine::load(&dir, c1)?;
            let tap_res = eng1.forward_step(1, &prompt, &[prompt.len() - 1], false, false, true)?;
            let gen_res = eng1.generate_greedy(2, &prompt, 12, &[2], false)?;
            (tap_res.taps, gen_res.generated)
        };
        println!("  TP1/EP1 generated 12 tokens: {:?}", tp1_gen);

        println!("\n=== [2/5] 8-Card TP8/EP8 HCCS Run (NPUs 0..7) + Parity Check ===");
        let mut c8 = ClusterConfig::from_env_with_overrides(Some((0..8).collect()), None, true)?;
        c8.moe_tp_sharded = true;
        c8.mxfp4_gemv_max_m = 0;
        let eng8 = Mistral5Engine::load(&dir, c8)?;

        let tap8 = eng8.forward_step(10, &prompt, &[prompt.len() - 1], false, false, true)?;
        anyhow::ensure!(!tp1_taps.is_empty() && tp1_taps.len() == tap8.taps.len(), "missing hidden-state taps");
        for ((b1, v1), (b8, v8)) in tp1_taps.iter().zip(tap8.taps.iter()) {
            assert_eq!(b1, b8);
            anyhow::ensure!(!v1.is_empty() && v1.len() == v8.len(), "missing hidden states");
            anyhow::ensure!(v1.iter().chain(v8.iter()).all(|x| x.is_finite()), "nonfinite hidden states");
            let max_diff = v1.iter().zip(v8.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  Block {b8} TP1 vs TP8/EP8 max_abs_diff = {max_diff:.6}");
            anyhow::ensure!(max_diff < 0.05, "Block {b8} TP1 vs TP8/EP8 mismatch: {max_diff}");
        }
        let gen8 = eng8.generate_greedy(11, &prompt, 12, &[2], false)?;
        println!("  TP8/EP8 generated 12 tokens: {:?}", gen8.generated);
        anyhow::ensure!(tp1_gen == gen8.generated, "TP1 vs TP8/EP8 token mismatch!");
        println!("  [PASS] 1. TP1/EP1 == TP8/EP8 HCCS 100% BIT-IDENTICAL TOKENS!");

        // =========================================================================
        // TEST 2: Lossless Depth-3 Sequential MTP Speculative Decoding on 8x 910B!
        // =========================================================================
        println!("\n=== [3/5] Lossless Depth-3 Sequential MTP Speculative Parity on 8x 910B ===");
        let gen8_mtp = eng8.generate_greedy(12, &prompt, 12, &[2], true)?;
        println!("  TP8/EP8 MTP-3 tokens:        {:?} (steps={} drafted={} accepted={})",
            gen8_mtp.generated, gen8_mtp.verify_steps, gen8_mtp.drafted, gen8_mtp.accepted);
        anyhow::ensure!(gen8.generated == gen8_mtp.generated, "Greedy vs MTP-3 token mismatch!");
        println!("  [PASS] 2. Depth-3 MTP == Greedy Autoregressive 100% BIT-IDENTICAL TOKENS!");

        // =========================================================================
        // TEST 3: True Continuous Batching (B=4 packed) == B=1 Individual Parity!
        // =========================================================================
        println!("\n=== [4/5] Continuous Batching (B=4) Equivalence on 8x 910B ===");
        let prompts: Vec<Vec<i32>> = vec![
            vec![1, 11, 22],
            vec![1, 33, 44, 55, 66, 77, 88],
            vec![1, 99, 111, 222, 333],
            vec![1, 444],
        ];
        // Individual reference (prefill + 1 decode step)
        let mut ref_p = Vec::new();
        let mut ref_d = Vec::new();
        for (i, pr) in prompts.iter().enumerate() {
            let sid = 100 + i as u64;
            let r1 = eng8.forward_step(sid, pr, &[pr.len() - 1], false, false, false)?;
            let tok1 = r1.argmax_tokens[0];
            ref_p.push(tok1);
            let r2 = eng8.forward_step(sid, &[tok1], &[0], false, false, false)?;
            ref_d.push(r2.argmax_tokens[0]);
        }
        // Packed B=4 batch prefill + B=4 batch decode!
        let batch_sids = vec![200u64, 201, 202, 203];
        let mut logit_rows = Vec::new();
        let mut acc = 0usize;
        for pr in &prompts { acc += pr.len(); logit_rows.push(acc - 1); }
        let empty_vis = vec![Vec::new(); 4];
        let bp = eng8.forward_batch_step(&batch_sids, &prompts, &empty_vis, &logit_rows, false)?;
        let next_toks: Vec<Vec<i32>> = bp.argmax_tokens.iter().map(|&t| vec![t]).collect();
        let bd = eng8.forward_batch_step(&batch_sids, &next_toks, &empty_vis, &[0, 1, 2, 3], false)?;
        println!("  Individual prefill={ref_p:?} decode={ref_d:?}");
        println!("  Batched B4 prefill={:?} decode={:?}", bp.argmax_tokens, bd.argmax_tokens);
        anyhow::ensure!(ref_p == bp.argmax_tokens && ref_d == bd.argmax_tokens, "Continuous batching mismatch!");
        println!("  [PASS] 3. Continuous Batching B=4 == B=1 100% EXACT MATCH!");

        // =========================================================================
        // TEST 4: Native Pixtral Vision Encoder + Multimodal Injection on 8x 910B!
        // =========================================================================
        println!("\n=== [5/5] Pixtral Vision Encoder + Multimodal 8x 910B Forward ===");
        let mut img = RgbImage::new(56, 56);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8]);
        }
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)?;
        let t_v0 = Instant::now();
        let (vis_embeds, img_toks, mh, mw) = eng8.encode_image_bytes(&png_bytes, false)?;
        let v_ms = t_v0.elapsed().as_secs_f64() * 1e3;
        println!("  Pixtral encoded 56x56 PNG -> grid ({mh}x{mw}) = {} embeddings ({} bf16 vals) in {:.2} ms",
            mh * mw, vis_embeds.len(), v_ms);
        anyhow::ensure!(mh == 2 && mw == 2 && vis_embeds.len() == 4 * 5632);

        // Build multimodal prompt: [1, img_toks..., 99] and inject 4 vision embeddings at [IMG] positions
        let mut mm_prompt = vec![1i32];
        let mut patches = Vec::new();
        let mut img_idx = 0usize;
        for &tok in &img_toks {
            let pos = mm_prompt.len();
            mm_prompt.push(tok);
            if tok == 10 {
                patches.push((pos, vis_embeds[img_idx * 5632..(img_idx + 1) * 5632].to_vec()));
                img_idx += 1;
            }
        }
        mm_prompt.push(99);
        let mm_res = eng8.forward_step_mm(300, &mm_prompt, &patches, &[mm_prompt.len() - 1], false, false, false)?;
        println!("  Multimodal 8x 910B forward argmax token = {}", mm_res.argmax_tokens[0]);
        println!("  [PASS] 4. Pixtral Vision + Multimodal 8x 910B Forward PASSED!");

        drop(eng8);

        // =========================================================================
        // TEST 5: Dual-Path MXFP4 Equivalence (Fused AIV GEMV vs Dequant+Cube)!
        // =========================================================================
        println!("\n=== [BONUS] Dual-Path MXFP4 Verification (Fused GEMV vs Dequant+Cube) ===");
        let mut c8g = ClusterConfig::from_env_with_overrides(Some((0..8).collect()), None, false)?;
        anyhow::ensure!(!mxfp4_gemv_launched(), "GEMV ran with the default Cube policy");
        c8g.moe_tp_sharded = true;
        c8g.mxfp4_gemv_max_m = 8;
        c8g.load_vision = false;
        let eng8_gemv = Mistral5Engine::load(&dir, c8g)?;
        let gen8_gemv = eng8_gemv.generate_greedy(400, &prompt, 12, &[2], false)?;
        anyhow::ensure!(mxfp4_gemv_launched(), "test did not execute the fused kernels");
        println!("  Dequant+Cube tokens: {:?}", gen8.generated);
        println!("  Fused GEMV   tokens: {:?}", gen8_gemv.generated);
        anyhow::ensure!(gen8.generated == gen8_gemv.generated, "Dequant+Cube vs Fused GEMV mismatch!");
        println!("  [PASS] 5. Dequant+Cube == Fused MXFP4 GEMV 100% BIT-IDENTICAL TOKENS!");
        println!("\n=== ALL 5 FULL 8x ASCEND 910B END-TO-END SUITES PASSED 100%! ===");
        Ok(())
    })();

    let cleanup = fs::remove_dir_all(&dir);
    res?;
    Ok(cleanup?)
}
