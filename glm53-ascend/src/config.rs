use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelMode {
    /// DP1 / TP8 / EP8 — lowest single-user latency & TTFT, ~17 GiB/card KV budget
    Perf,
    /// DP2 / TP4 / EP8 — 2x DP replicas, ~15 GiB/card KV budget, peak high-concurrency throughput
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

    #[inline]
    pub fn dp_rank(self, global_rank: usize) -> usize {
        self.dp_rank_of(global_rank)
    }

    #[inline]
    pub fn tp_rank(self, global_rank: usize) -> usize {
        self.tp_rank_of(global_rank)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

fn default_rope_type() -> String {
    "default".to_string()
}

fn default_rope_theta() -> f64 {
    8_000_000.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenIds {
    pub fn to_vec(&self) -> Vec<i32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(v) => v.clone(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Glm53Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_first_k_dense")]
    pub first_k_dense_replace: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scale")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default = "default_true")]
    pub indexer_rope_interleave: bool,
    #[serde(default = "default_true")]
    pub index_share_for_mtp_iteration: bool,
    #[serde(default = "default_one")]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub indexer_types: Vec<String>,
    #[serde(default)]
    pub mlp_layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default = "default_eos")]
    pub eos_token_id: EosTokenIds,
    #[serde(default = "default_pad")]
    pub pad_token_id: i32,
}

fn default_first_k_dense() -> usize { 3 }
fn default_true() -> bool { true }
fn default_routed_scale() -> f64 { 2.5 }
fn default_index_n_heads() -> usize { 32 }
fn default_index_head_dim() -> usize { 128 }
fn default_index_topk() -> usize { 2048 }
fn default_one() -> usize { 1 }
fn default_eos() -> EosTokenIds { EosTokenIds::Multiple(vec![154820, 154827, 154829]) }
fn default_pad() -> i32 { 154820 }

#[derive(Clone, Copy, Debug)]
pub struct LayerMeta {
    pub layer_idx: usize,
    pub is_moe: bool,
    pub has_full_indexer: bool,
    /// Slot index into `KvCache::index_k[..]` (for `has_full_indexer == true` layers),
    /// or `None` for `"shared"` layers which reuse `prev_topk_indices`.
    pub indexer_slot: Option<usize>,
}

impl Glm53Config {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let p = model_dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&p)
            .with_context(|| format!("Failed reading {}", p.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("Failed parsing {}", p.display()))?;
        Ok(cfg)
    }

    #[inline]
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load(model_dir)
    }

    pub fn rope_theta_val(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(8_000_000.0)
    }

    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    #[inline]
    pub fn q_head_dim(&self) -> usize {
        self.qk_head_dim()
    }

    pub fn softmax_scale(&self) -> f64 {
        1.0 / (self.qk_head_dim() as f64).sqrt()
    }

    pub fn eos_ids(&self) -> Vec<i32> {
        self.eos_token_id.to_vec()
    }

    pub fn layer_metas(&self) -> Vec<LayerMeta> {
        let mut out = Vec::with_capacity(self.num_hidden_layers);
        let mut idx_slot = 0usize;
        for i in 0..self.num_hidden_layers {
            let is_moe = if i < self.mlp_layer_types.len() {
                self.mlp_layer_types[i] == "sparse"
            } else {
                i >= self.first_k_dense_replace
            };
            let has_full_indexer = if i < self.indexer_types.len() {
                self.indexer_types[i] == "full"
            } else {
                i < 3 || ((i - 2) % 4 == 0)
            };
            let slot = if has_full_indexer {
                let s = idx_slot;
                idx_slot += 1;
                Some(s)
            } else {
                None
            };
            out.push(LayerMeta {
                layer_idx: i,
                is_moe,
                has_full_indexer,
                indexer_slot: slot,
            });
        }
        out
    }

    pub fn num_full_indexer_layers(&self) -> usize {
        self.layer_metas().iter().filter(|m| m.has_full_indexer).count()
    }
}
