use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParallelMode {
    /// Single-node 8x910B1: DP1 / TP8 / EP8 — lowest single-node latency & TTFT, ~17 GiB/card KV budget
    Perf,
    /// Single-node 8x910B1: DP2 / TP4 / EP8 — 2x DP replicas, peak single-node high-concurrency throughput
    Throughput,
    /// Multi-node 2x8x910B1 (RoCE HCCL): DP1 / TP16 / EP16 — ~25 GiB weights/card, >350K KV token pool
    ClusterPerf,
    /// Multi-node 2x8x910B1 (RoCE HCCL): DP2 / TP8 / EP16 — intra-node HCCS TP8 per DP replica + cross-node RoCE EP16 MoE
    ClusterThroughput,
}

impl ParallelMode {
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "perf" | "dp1" | "tp8" => Ok(Self::Perf),
            "throughput" | "dp2" | "tp4" => Ok(Self::Throughput),
            "cluster-perf" | "cluster_perf" | "tp16" | "ep16" | "dp1-tp16" => Ok(Self::ClusterPerf),
            "cluster-throughput" | "cluster_throughput" | "dp2-tp8" | "dp2-tp8-ep16" => {
                Ok(Self::ClusterThroughput)
            }
            other => anyhow::bail!(
                "Unknown mode '{other}' (expected 'perf', 'throughput', 'cluster-perf', or 'cluster-throughput')"
            ),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Perf => "perf",
            Self::Throughput => "throughput",
            Self::ClusterPerf => "cluster-perf",
            Self::ClusterThroughput => "cluster-throughput",
        }
    }

    pub fn dp_size(self) -> usize {
        match self {
            Self::Perf | Self::ClusterPerf => 1,
            Self::Throughput | Self::ClusterThroughput => 2,
        }
    }

    pub fn tp_size(self) -> usize {
        match self {
            Self::Perf | Self::ClusterThroughput => 8,
            Self::Throughput => 4,
            Self::ClusterPerf => 16,
        }
    }

    pub fn ep_size(self) -> usize {
        match self {
            Self::Perf | Self::Throughput => 8,
            Self::ClusterPerf | Self::ClusterThroughput => 16,
        }
    }

    pub fn world_size(self) -> usize {
        self.ep_size()
    }

    pub fn nnodes(self) -> usize {
        match self {
            Self::Perf | Self::Throughput => 1,
            Self::ClusterPerf | Self::ClusterThroughput => 2,
        }
    }

    pub fn local_world_size(self) -> usize {
        8
    }

    #[inline]
    pub fn is_multinode(self) -> bool {
        self.nnodes() > 1
    }

    /// True for DP>1 modes that use ZeroSync EP AllGather + ReduceScatter across DP replicas.
    #[inline]
    pub fn uses_ep_allgather(self) -> bool {
        matches!(self, Self::Throughput | Self::ClusterThroughput)
    }

    /// True when TP communication stays strictly within a single 8-card node over HCCS.
    #[inline]
    pub fn tp_is_intranode(self) -> bool {
        self.tp_size() <= self.local_world_size()
    }

    #[inline]
    pub fn global_rank(self, node_rank: usize, local_rank: usize) -> usize {
        node_rank * self.local_world_size() + local_rank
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

    /// Return `(local_rank, dp_rank)` for every DP leader (`tp_rank == 0`) hosted on `node_rank`.
    pub fn local_dp_leaders(self, node_rank: usize) -> Vec<(usize, usize)> {
        (0..self.local_world_size())
            .filter_map(|lr| {
                let gr = self.global_rank(node_rank, lr);
                if self.tp_rank_of(gr) == 0 {
                    Some((lr, self.dp_rank_of(gr)))
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Multi-node RoCE HCCL cluster rendezvous & coordination configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterConfig {
    /// Total number of 8-NPU nodes (`1` for single-node, `2` for 16-card cluster modes).
    pub nnodes: usize,
    /// This node's 0-based index (`0` = master/HTTP server, `1` = lockstep worker daemon).
    pub node_rank: usize,
    /// Master TCP rendezvous & lockstep control endpoint (`HOST:PORT`, e.g. `10.0.0.1:29500`).
    /// Required when `nnodes > 1`.
    pub master_addr: Option<String>,
    /// Connect/handshake timeout in seconds for worker -> master bootstrap (default: 300s).
    pub connect_timeout_secs: u64,
}

impl ClusterConfig {
    pub fn single_node() -> Self {
        Self {
            nnodes: 1,
            node_rank: 0,
            master_addr: None,
            connect_timeout_secs: 300,
        }
    }

    pub fn validate_for_mode(&self, mode: ParallelMode) -> Result<()> {
        if self.nnodes != mode.nnodes() {
            anyhow::bail!(
                "Mode '{}' requires nnodes={}, but --nnodes={} was configured (use 'cluster-perf' for 2-node TP16/EP16 or 'cluster-throughput' for 2-node DP2/TP8/EP16)",
                mode.name(),
                mode.nnodes(),
                self.nnodes
            );
        }
        if self.node_rank >= self.nnodes {
            anyhow::bail!(
                "Invalid --node-rank {} for --nnodes {} (must be in 0..{})",
                self.node_rank,
                self.nnodes,
                self.nnodes
            );
        }
        if self.nnodes > 1 {
            let addr = self
                .master_addr
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if addr.is_none() {
                anyhow::bail!(
                    "Multi-node mode '{}' requires --master-addr <HOST:PORT> (or GLM53_MASTER_ADDR)",
                    mode.name()
                );
            }
        }
        Ok(())
    }

    #[inline]
    pub fn is_master(&self) -> bool {
        self.node_rank == 0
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

    /// Validate that every sharded GLM-5.3 dimension divides cleanly under `mode`.
    pub fn validate_sharding(&self, mode: ParallelMode) -> Result<()> {
        let tp = mode.tp_size();
        let ep = mode.ep_size();
        if self.num_attention_heads % tp != 0 {
            anyhow::bail!(
                "num_attention_heads ({}) not divisible by tp_size ({tp})",
                self.num_attention_heads
            );
        }
        if self.intermediate_size % tp != 0 {
            anyhow::bail!(
                "intermediate_size ({}) not divisible by tp_size ({tp})",
                self.intermediate_size
            );
        }
        if self.moe_intermediate_size % tp != 0 || (self.moe_intermediate_size / tp) % 32 != 0 {
            anyhow::bail!(
                "moe_intermediate_size ({}) / tp_size ({tp}) must be an exact multiple of 32 for fused SwiGLU/W8A8",
                self.moe_intermediate_size
            );
        }
        if self.vocab_size % tp != 0 || (self.vocab_size / tp) % 16 != 0 {
            anyhow::bail!(
                "vocab_size ({}) / tp_size ({tp}) must be an exact multiple of 16 for FRACTAL_NZ LM head",
                self.vocab_size
            );
        }
        if self.n_routed_experts % ep != 0 {
            anyhow::bail!(
                "n_routed_experts ({}) not divisible by ep_size ({ep})",
                self.n_routed_experts
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glm53_753b_test_cfg() -> Glm53Config {
        Glm53Config {
            vocab_size: 154_880,
            hidden_size: 6_144,
            intermediate_size: 12_288,
            moe_intermediate_size: 2_048,
            num_hidden_layers: 78,
            num_attention_heads: 64,
            num_key_value_heads: 64,
            first_k_dense_replace: 3,
            q_lora_rank: 2_048,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 202_752,
            n_routed_experts: 256,
            n_shared_experts: 1,
            num_experts_per_tok: 8,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 2_048,
            rope_interleave: true,
            indexer_rope_interleave: true,
            index_share_for_mtp_iteration: true,
            num_nextn_predict_layers: 1,
            indexer_types: Vec::new(),
            mlp_layer_types: Vec::new(),
            rope_parameters: None,
            rope_theta: Some(8_000_000.0),
            eos_token_id: default_eos(),
            pad_token_id: default_pad(),
        }
    }

    #[test]
    fn glm53_sharding_valid_for_all_8x_and_16x_modes() {
        let cfg = glm53_753b_test_cfg();
        for mode in [
            ParallelMode::Perf,
            ParallelMode::Throughput,
            ParallelMode::ClusterPerf,
            ParallelMode::ClusterThroughput,
        ] {
            cfg.validate_sharding(mode).expect("sharding valid");
            assert_eq!(mode.dp_size() * mode.tp_size(), mode.world_size());
            assert_eq!(mode.ep_size(), mode.world_size());
            assert_eq!(mode.nnodes() * mode.local_world_size(), mode.world_size());
        }

        // ClusterPerf (DP1 / TP16 / EP16): 4 heads/rank, 16 experts/rank, 9680 vocab/rank, 128 shared inter/rank
        assert_eq!(ParallelMode::ClusterPerf.local_dp_leaders(0), vec![(0, 0)]);
        assert_eq!(ParallelMode::ClusterPerf.local_dp_leaders(1), vec![]);
        assert!(!ParallelMode::ClusterPerf.tp_is_intranode());

        // ClusterThroughput (DP2 / TP8 / EP16): Node 0 owns DP0 (intra-node HCCS TP8), Node 1 owns DP1 (intra-node HCCS TP8)
        assert_eq!(ParallelMode::ClusterThroughput.local_dp_leaders(0), vec![(0, 0)]);
        assert_eq!(ParallelMode::ClusterThroughput.local_dp_leaders(1), vec![(0, 1)]);
        assert!(ParallelMode::ClusterThroughput.tp_is_intranode());
        assert_eq!(ParallelMode::ClusterThroughput.dp_rank(8), 1);
        assert_eq!(ParallelMode::ClusterThroughput.tp_rank(8), 0);
        assert_eq!(ParallelMode::ClusterThroughput.tp_rank(15), 7);
    }

    #[test]
    fn cluster_config_validation_catches_mismatch() {
        assert!(ClusterConfig::single_node()
            .validate_for_mode(ParallelMode::Perf)
            .is_ok());
        assert!(ClusterConfig::single_node()
            .validate_for_mode(ParallelMode::ClusterPerf)
            .is_err());

        let c2_missing_addr = ClusterConfig {
            nnodes: 2,
            node_rank: 0,
            master_addr: None,
            connect_timeout_secs: 60,
        };
        assert!(c2_missing_addr
            .validate_for_mode(ParallelMode::ClusterPerf)
            .is_err());

        let c2_ok = ClusterConfig {
            nnodes: 2,
            node_rank: 1,
            master_addr: Some("127.0.0.1:29500".into()),
            connect_timeout_secs: 60,
        };
        assert!(c2_ok.validate_for_mode(ParallelMode::ClusterThroughput).is_ok());
        assert!(c2_ok.validate_for_mode(ParallelMode::Throughput).is_err());
    }
}
