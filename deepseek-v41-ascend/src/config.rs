use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelMode {
    /// DP1 / TP8 / EP8 — lowest single-user latency & TTFT
    Perf,
    /// DP2 / TP4 / EP8 — 2x DP groups, 2.7x KV capacity, peak high-concurrency throughput
    Throughput,
}

impl ParallelMode {
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "perf" | "dp1" | "tp8" => Ok(Self::Perf),
            "throughput" | "dp2" | "tp4" => Ok(Self::Throughput),
            other => anyhow::bail!("Unknown mode '{other}' (expected 'perf' or 'throughput')"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Perf => "perf",
            Self::Throughput => "throughput",
        }
    }

    pub fn dp_size(self) -> usize {
        match self {
            Self::Perf => 1,
            Self::Throughput => 2,
        }
    }

    pub fn tp_size(self) -> usize {
        match self {
            Self::Perf => 8,
            Self::Throughput => 4,
        }
    }

    pub fn ep_size(self) -> usize {
        8
    }

    pub fn world_size(self) -> usize {
        8
    }

    pub fn dp_rank_of(self, global_rank: usize) -> usize {
        global_rank / self.tp_size()
    }

    pub fn tp_rank_of(self, global_rank: usize) -> usize {
        global_rank % self.tp_size()
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct RopeScalingConfig {
    pub rope_type: String,
    pub factor: f32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max_position_embeddings: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f64,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rope_scaling: RopeScalingConfig,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f64,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: i64,
    pub engram_compressed_vocab_size: usize,
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: i32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelConfig {
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i32,
    pub text_config: TextConfig,
}

fn default_image_token_id() -> i32 {
    129264
}

#[derive(Clone, Debug)]
pub struct LayerRole {
    pub layer_idx: usize,
    pub compress_ratio: usize,
    pub kv_source_layer: Option<usize>,
    pub index_source_layer: Option<usize>,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub is_candidate_source: bool,
    pub uses_candidate_filter: bool,
    pub engram_slot: Option<usize>,
}

impl ModelConfig {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let p = model_dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&p)
            .with_context(|| format!("Failed reading {}", p.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("Failed parsing {}", p.display()))?;
        Ok(cfg)
    }

    pub fn layer_roles(&self) -> Vec<LayerRole> {
        let tc = &self.text_config;
        let mut roles = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let ratio = tc.compress_ratios[i];
            let kv_src = if ratio > 0 {
                tc.kv_source_layer_ids.iter().copied().filter(|&s| s <= i).max()
            } else {
                None
            };
            let idx_src = if ratio > 0 {
                tc.index_source_layer_ids.iter().copied().filter(|&s| s <= i).max()
            } else {
                None
            };
            let engram_slot = tc.engram_layer_ids.iter().position(|&l| l == i);
            roles.push(LayerRole {
                layer_idx: i,
                compress_ratio: ratio,
                kv_source_layer: kv_src,
                index_source_layer: idx_src,
                is_kv_source: tc.kv_source_layer_ids.contains(&i),
                is_index_source: tc.index_source_layer_ids.contains(&i),
                is_candidate_source: i == tc.candidate_source_layer_id,
                uses_candidate_filter: idx_src.map_or(false, |s| s > tc.candidate_source_layer_id),
                engram_slot,
            });
        }
        roles
    }
}
