//! Dynamic Multi-NPU / Multi-Node Parallelism Plan (`TP8/EP8` on 1×8 910B, `TP8/EP16` on 2×8 910B)
//! and Pure-RoCE / HCCS HCCL Communicator Bootstrap for Mistral 5 Flash.

use anyhow::{Context, Result};
use crate::cann::{AclRuntime, DeviceCtx, HcclHandle};

/// Parallelism topology for Mistral 5 Flash (`40` GDP heads, `32` DSA Q heads, `512` MXFP4 experts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelPlan {
    pub nnodes: usize,
    pub local_npus: usize,
    pub tp: usize,
    pub ep: usize,
    pub dp: usize,
}

impl ParallelPlan {
    /// Single-node 8× 910B (`TP8 / EP8 / DP1`): 5 GDP heads/NPU, 4 DSA Q heads/NPU, 64 experts/NPU.
    pub const fn single_node_8() -> Self {
        Self { nnodes: 1, local_npus: 8, tp: 8, ep: 8, dp: 1 }
    }

    /// Dual-node 16× 910B (`TP8 / EP16 / DP1`): 5 GDP heads/NPU, 4 DSA Q heads/NPU, 32 experts/NPU.
    pub const fn dual_node_16() -> Self {
        Self { nnodes: 2, local_npus: 8, tp: 8, ep: 16, dp: 1 }
    }

    /// Single-card testing (`TP1 / EP1 / DP1`, e.g., with `--max-blocks 4`).
    pub const fn single_card() -> Self {
        Self { nnodes: 1, local_npus: 1, tp: 1, ep: 1, dp: 1 }
    }

    pub fn world_npus(&self) -> usize {
        self.nnodes * self.local_npus
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.nnodes >= 1 && self.local_npus >= 1, "Invalid node/npu counts");
        anyhow::ensure!(self.local_npus % self.tp == 0, "local_npus {} must be divisible by tp {}", self.local_npus, self.tp);
        anyhow::ensure!(40 % self.tp == 0, "GDP n_qk_heads=40 must be divisible by tp={}", self.tp);
        anyhow::ensure!(32 % self.tp == 0, "DSA n_heads=32 must be divisible by tp={}", self.tp);
        anyhow::ensure!(22528 % self.tp == 0, "Dense hidden_dim=22528 must be divisible by tp={}", self.tp);
        anyhow::ensure!(7168 % self.tp == 0, "Shared hidden_dim=7168 must be divisible by tp={}", self.tp);
        anyhow::ensure!(262144 % self.tp == 0, "vocab_size=262144 must be divisible by tp={}", self.tp);
        anyhow::ensure!(512 % self.ep == 0, "num_experts=512 must be divisible by ep={}", self.ep);
        anyhow::ensure!(self.world_npus() >= self.ep, "world_npus {} < ep {}", self.world_npus(), self.ep);
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!(
            "{}x{}={} NPUs (TP={} EP={} DP={} | GDP {}/card, DSA {}/card, MXFP4 experts {}/card)",
            self.nnodes, self.local_npus, self.world_npus(),
            self.tp, self.ep, self.dp,
            40 / self.tp, 32 / self.tp, 512 / self.ep,
        )
    }
}

#[derive(Debug, Clone)]
pub struct ClusterConfig {
    pub plan: ParallelPlan,
    pub node_rank: usize,
    pub devices: Vec<i32>,
    pub rank_table_file: Option<String>,
    pub use_fractal_nz: bool,
    pub moe_tp_sharded: bool,
    pub mxfp4_gemv_max_m: usize,
    pub max_blocks: Option<usize>,
    pub load_mtp: bool,
    pub load_vision: bool,
}

impl ClusterConfig {
    pub fn from_env_with_overrides(
        devices_override: Option<Vec<i32>>,
        max_blocks: Option<usize>,
        load_mtp: bool,
    ) -> Result<Self> {
        let nnodes: usize = std::env::var("MISTRAL5_NNODES")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let node_rank: usize = std::env::var("MISTRAL5_NODE_RANK")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let devices: Vec<i32> = if let Some(d) = devices_override {
            d
        } else if let Ok(s) = std::env::var("MISTRAL5_DEVICES") {
            s.split(',').filter(|x| !x.trim().is_empty())
                .map(|x| x.trim().parse::<i32>().context("parse MISTRAL5_DEVICES"))
                .collect::<Result<Vec<_>>>()?
        } else {
            let cnt = AclRuntime::device_count().unwrap_or(8) as i32;
            let n = cnt.min(8);
            (0..n).collect()
        };
        let local_npus = devices.len();
        let default_tp = [8usize, 4, 2, 1].into_iter().find(|&c| local_npus % c == 0).unwrap_or(1);
        let tp: usize = std::env::var("MISTRAL5_TP")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(default_tp);
        let ep: usize = std::env::var("MISTRAL5_EP")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(nnodes * local_npus);
        let dp: usize = std::env::var("MISTRAL5_DP")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let plan = ParallelPlan { nnodes, local_npus, tp, ep, dp };
        plan.validate()?;

        let rank_table_file = std::env::var("MISTRAL5_RANK_TABLE_FILE")
            .ok().filter(|s| !s.trim().is_empty());
        let use_fractal_nz = std::env::var("MISTRAL5_FRACTAL_NZ")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let default_moe_tp = plan.nnodes == 1 && plan.ep == plan.tp && plan.tp > 1;
        let moe_tp_sharded = std::env::var("MISTRAL5_MOE_TP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(default_moe_tp);
        // Empirically tuned on real 910B silicon:
        // Dequant->BF16 (44us) + Cube aclnnMm (~15us) beats AIV GEMV (82us) even for small m when enabled,
        // while GEMV avoids 22MB write traffic and supports fused epilogue. Default = 0 (always Dequant+Cube)
        // or set MISTRAL5_MXFP4_GEMV_MAX_M=1..4 to compare!
        let mxfp4_gemv_max_m: usize = std::env::var("MISTRAL5_MXFP4_GEMV_MAX_M")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0);

        Ok(Self {
            plan,
            node_rank,
            devices,
            rank_table_file,
            use_fractal_nz,
            moe_tp_sharded,
            mxfp4_gemv_max_m,
            max_blocks,
            load_mtp,
            load_vision: std::env::var("MISTRAL5_DISABLE_VISION").map(|v| v != "1").unwrap_or(true),
        })
    }
}

/// Initialize per-rank HCCL communicators:
/// - `tp_comms`: intra-node TP group (`tp` ranks, HCCS mesh)
/// - `ep_comms`: global EP group (`ep` ranks; when `nnodes == 1 && ep == tp`, reuses `tp_comms` with zero extra comm!)
pub struct RankComms {
    pub tp_comm: Option<HcclHandle>,
    pub ep_comm: Option<HcclHandle>,
    pub tp_rank: usize,
    pub tp_world: usize,
    pub ep_rank: usize,
    pub ep_world: usize,
    pub ep_reuses_tp: bool,
}

pub fn init_rank_comms(cfg: &ClusterConfig) -> Result<Vec<RankComms>> {
    let local_npus = cfg.devices.len();
    let tp = cfg.plan.tp;
    let ep = cfg.plan.ep;

    // 1. Intra-node TP communicators
    let mut tp_comms: Vec<Option<HcclHandle>> = if tp == 1 {
        (0..local_npus).map(|_| None).collect()
    } else if tp == local_npus {
        HcclHandle::init_all(&cfg.devices)?
            .into_iter()
            .map(Some)
            .collect()
    } else {
        let mut all = Vec::with_capacity(local_npus);
        for chunk in cfg.devices.chunks(tp) {
            for c in HcclHandle::init_all(chunk)? {
                all.push(Some(c));
            }
        }
        all
    };

    // 2. Cross-node EP communicators (only needed when nnodes > 1 or ep != tp)
    let ep_reuses_tp = cfg.plan.nnodes == 1 && ep == tp;
    let mut ep_comms: Vec<Option<HcclHandle>> = if ep_reuses_tp || ep == 1 {
        (0..local_npus).map(|_| None).collect()
    } else if cfg.plan.nnodes == 1 && ep == local_npus {
        HcclHandle::init_all(&cfg.devices)?
            .into_iter()
            .map(Some)
            .collect()
    } else {
        let rt = cfg.rank_table_file.as_deref()
            .ok_or_else(|| anyhow::anyhow!("nnodes={} requires MISTRAL5_RANK_TABLE_FILE for Pure-RoCE EP{}", cfg.plan.nnodes, ep))?;
        HcclHandle::init_cluster_info_parallel(&cfg.devices, ep, cfg.node_rank * local_npus, rt)?
            .into_iter()
            .map(Some)
            .collect()
    };

    let mut out = Vec::with_capacity(local_npus);
    for lr in 0..local_npus {
        let tp_rank = lr % tp;
        let ep_rank = cfg.node_rank * local_npus + lr;
        out.push(RankComms {
            tp_comm: tp_comms[lr].take(),
            ep_comm: ep_comms[lr].take(),
            tp_rank,
            tp_world: tp,
            ep_rank,
            ep_world: ep,
            ep_reuses_tp,
        });
    }
    Ok(out)
}

/// Helper: run AllReduce SUM in-place on `tensor` using `comm` if present.
pub fn maybe_all_reduce_sum(ctx: &DeviceCtx, comm: Option<&HcclHandle>, tensor: &mut crate::cann::Tensor) -> Result<()> {
    if let Some(c) = comm {
        if c.world_size > 1 {
            c.all_reduce_sum(
                tensor.buf.ptr,
                tensor.buf.ptr,
                tensor.numel() as u64,
                tensor.dtype,
                ctx.stream,
            )?;
        }
    }
    Ok(())
}
