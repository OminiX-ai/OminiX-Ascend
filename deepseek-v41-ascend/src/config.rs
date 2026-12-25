use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;
use std::path::Path;

/// Flexible single-node or multi-node Ascend NPU parallelism topology plan.
///
/// Supports:
/// - All 4 legacy presets: `perf` (`1×8 DP1/TP8/EP8`), `throughput` (`1×8 DP2/TP4/EP8`),
///   `cluster-throughput` (`2×8 DP2/TP8/EP16`), `cluster-dp4` (`2×8 DP4/TP4/EP16`).
/// - `auto` mode deriving optimal intra-node HCCS TP + cross-node RoCE EP from
///   `DSV41_NNODES` / `DSV41_LOCAL_NPUS` (plus optional `DSV41_DP` / `DSV41_TP` / `DSV41_EP` / `DSV41_DSPARK_EP`).
/// - Explicit topology specs such as `dp4-tp8-ep32`, `dp8-tp4-ep32`, `dp3-tp8-ep24-dspark8`,
///   `dp=4,tp=8,ep=32,dspark_ep=8`, or `<N>node` (`3node`, `4node`, `8node`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelPlan {
    pub nnodes: usize,
    pub local_npus: usize,
    pub dp: usize,
    pub tp: usize,
    pub ep: usize,
    pub dspark_ep: usize,
}

/// Backward-compatible alias for code referencing the legacy `ParallelMode` name.
pub type ParallelMode = ParallelPlan;

/// Pick the largest power-of-2 intra-node TP (`<= 8`) that evenly divides `local_npus`.
fn default_tp_for_local_npus(local_npus: usize) -> usize {
    for cand in [8usize, 4, 2, 1] {
        if local_npus % cand == 0 {
            return cand;
        }
    }
    1
}

/// Choose a valid default DSpark EP degree (128 routed experts = `2^7`):
/// prefer `ep` (zero extra HCCL comm) when `128 % ep == 0`, else fall back to
/// intra-node `local_npus`, `tp`, or the largest power-of-2 divisor of `local_npus`.
fn default_dspark_ep(ep: usize, local_npus: usize, tp: usize) -> usize {
    const DEFAULT_DSPARK_EXPERTS: usize = 128;
    if ep > 0 && DEFAULT_DSPARK_EXPERTS % ep == 0 {
        return ep;
    }
    if local_npus > 0 && DEFAULT_DSPARK_EXPERTS % local_npus == 0 {
        return local_npus;
    }
    if tp > 0 && DEFAULT_DSPARK_EXPERTS % tp == 0 {
        return tp;
    }
    for cand in [8usize, 4, 2, 1] {
        if local_npus % cand == 0 && DEFAULT_DSPARK_EXPERTS % cand == 0 {
            return cand;
        }
    }
    1
}

/// Best-effort pre-ACL detection of visible Ascend NPU count (for `auto` planning before `aclInit`).
/// Respects `ASCEND_RT_VISIBLE_DEVICES` if set, else counts `/dev/davinci<N>` character devices on Linux.
pub fn detect_local_npus_hint() -> Option<usize> {
    if let Ok(vis) = std::env::var("ASCEND_RT_VISIBLE_DEVICES") {
        let count = vis
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .count();
        if count > 0 {
            return Some(count);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/dev") {
            let count = entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| {
                    name.strip_prefix("davinci")
                        .map(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
                        .unwrap_or(false)
                })
                .count();
            if count > 0 {
                return Some(count);
            }
        }
    }
    None
}

fn parse_env_usize(key: &str) -> Result<Option<usize>> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().with_context(|| format!("Failed parsing {key}='{s}'")))
        .transpose()
}

impl ParallelPlan {
    /// Legacy preset: single-node `1×8` DP1 / TP8 / EP8 (lowest single-user latency & TTFT).
    pub const fn perf() -> Self {
        Self {
            nnodes: 1,
            local_npus: 8,
            dp: 1,
            tp: 8,
            ep: 8,
            dspark_ep: 8,
        }
    }

    /// Legacy preset: single-node `1×8` DP2 / TP4 / EP8 (peak single-node throughput).
    pub const fn throughput() -> Self {
        Self {
            nnodes: 1,
            local_npus: 8,
            dp: 2,
            tp: 4,
            ep: 8,
            dspark_ep: 8,
        }
    }

    /// Legacy preset: dual-node `2×8` DP2 / TP8 / EP16 (intra-node HCCS TP8 + cross-node RoCE EP16).
    pub const fn cluster_throughput() -> Self {
        Self {
            nnodes: 2,
            local_npus: 8,
            dp: 2,
            tp: 8,
            ep: 16,
            dspark_ep: 16,
        }
    }

    /// Legacy preset: dual-node `2×8` DP4 / TP4 / EP16 (2× intra-node HCCS TP4 per node + RoCE EP16).
    pub const fn cluster_dp4() -> Self {
        Self {
            nnodes: 2,
            local_npus: 8,
            dp: 4,
            tp: 4,
            ep: 16,
            dspark_ep: 16,
        }
    }

    /// Automatic topology planner for `nnodes × local_npus` homogeneous Ascend servers.
    pub fn auto(nnodes: usize, local_npus: usize) -> Result<Self> {
        anyhow::ensure!(nnodes >= 1, "nnodes must be >= 1, got {nnodes}");
        anyhow::ensure!(local_npus >= 1, "local_npus must be >= 1, got {local_npus}");
        let world = nnodes
            .checked_mul(local_npus)
            .ok_or_else(|| anyhow::anyhow!("world_size overflow: {nnodes} * {local_npus}"))?;
        let tp = default_tp_for_local_npus(local_npus);
        let dp = world / tp;
        let ep = world;
        let dspark_ep = default_dspark_ep(ep, local_npus, tp);
        let plan = Self {
            nnodes,
            local_npus,
            dp,
            tp,
            ep,
            dspark_ep,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Parse a topology spec string (`perf`, `throughput`, `cluster-throughput`, `cluster-dp4`,
    /// `auto`, `<N>node`, or explicit `dp<D>-tp<T>-ep<E>[-dspark<K>]` / `dp=D,tp=T,ep=E`) using
    /// optional environment overrides (`DSV41_NNODES`, `DSV41_LOCAL_NPUS`, `DSV41_DP`, `DSV41_TP`,
    /// `DSV41_EP`, `DSV41_DSPARK_EP`).
    pub fn from_str_name(s: &str) -> Result<Self> {
        let env_nnodes = parse_env_usize("DSV41_NNODES")?;
        let env_local_npus = parse_env_usize("DSV41_LOCAL_NPUS")?.or_else(detect_local_npus_hint);
        let env_dp = parse_env_usize("DSV41_DP")?;
        let env_tp = parse_env_usize("DSV41_TP")?;
        let env_ep = parse_env_usize("DSV41_EP")?;
        let env_dspark_ep = parse_env_usize("DSV41_DSPARK_EP")?;
        Self::from_str_with_hints(
            s,
            env_nnodes,
            env_local_npus,
            env_dp,
            env_tp,
            env_ep,
            env_dspark_ep,
        )
    }

    /// Resolve a `ParallelPlan` from `DSV41_MODE` and explicit topology env vars.
    /// If `DSV41_MODE` is unset/empty and any of `DSV41_NNODES`, `DSV41_LOCAL_NPUS`, `DSV41_DP`,
    /// `DSV41_TP`, `DSV41_EP`, or `DSV41_DSPARK_EP` is set, defaults to `"auto"`; otherwise uses `default_mode`.
    pub fn from_env(default_mode: &str) -> Result<Self> {
        let mode_env = std::env::var("DSV41_MODE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let env_nnodes = parse_env_usize("DSV41_NNODES")?;
        let explicit_local_npus = parse_env_usize("DSV41_LOCAL_NPUS")?;
        let env_dp = parse_env_usize("DSV41_DP")?;
        let env_tp = parse_env_usize("DSV41_TP")?;
        let env_ep = parse_env_usize("DSV41_EP")?;
        let env_dspark_ep = parse_env_usize("DSV41_DSPARK_EP")?;
        let has_explicit_env = env_nnodes.is_some()
            || explicit_local_npus.is_some()
            || env_dp.is_some()
            || env_tp.is_some()
            || env_ep.is_some()
            || env_dspark_ep.is_some();
        let spec = mode_env.as_deref().unwrap_or(if has_explicit_env {
            "auto"
        } else {
            default_mode
        });
        Self::from_str_with_hints(
            spec,
            env_nnodes,
            explicit_local_npus.or_else(detect_local_npus_hint),
            env_dp,
            env_tp,
            env_ep,
            env_dspark_ep,
        )
    }

    /// Pure deterministic parser (no environment reads) for testing and programmatic planning.
    #[allow(clippy::too_many_arguments)]
    pub fn from_str_with_hints(
        s: &str,
        hint_nnodes: Option<usize>,
        hint_local_npus: Option<usize>,
        hint_dp: Option<usize>,
        hint_tp: Option<usize>,
        hint_ep: Option<usize>,
        hint_dspark_ep: Option<usize>,
    ) -> Result<Self> {
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            // Preserve all 4 legacy mode aliases identically
            "perf" | "dp1" | "tp8" => return Ok(Self::perf()),
            "throughput" | "dp2" | "tp4" => return Ok(Self::throughput()),
            "cluster-throughput" | "cluster_throughput" | "dp2-tp8-ep16" | "2node" | "cluster" => {
                return Ok(Self::cluster_throughput());
            }
            "cluster-dp4" | "cluster_dp4" | "dp4-tp4-ep16" | "dp4" => {
                return Ok(Self::cluster_dp4());
            }
            "auto" => {
                return Self::resolve_components(
                    hint_nnodes,
                    hint_local_npus,
                    hint_dp,
                    hint_tp,
                    hint_ep,
                    hint_dspark_ep,
                );
            }
            _ => {}
        }

        // `<N>node` / `<N>nodes` shorthand (e.g. `3node`, `4node`, `8node`)
        if let Some(num_str) = norm
            .strip_suffix("nodes")
            .or_else(|| norm.strip_suffix("node"))
        {
            if !num_str.is_empty() && num_str.chars().all(|c| c.is_ascii_digit()) {
                let n: usize = num_str.parse().with_context(|| format!("Invalid node count in '{s}'"))?;
                return Self::resolve_components(
                    Some(n),
                    hint_local_npus,
                    hint_dp,
                    hint_tp,
                    hint_ep,
                    hint_dspark_ep,
                );
            }
        }

        // Explicit spec: `dp4-tp8-ep32`, `dp3-tp8-ep24-dspark8`, `dp=4,tp=8,ep=32,dspark_ep=8,local_npus=8`
        let compact = norm
            .replace("dspark_ep", "dsparkep")
            .replace("dspark-ep", "dsparkep")
            .replace("local_npus", "localnpus")
            .replace("local-npus", "localnpus")
            .replace("=", "");
        let mut dp = None;
        let mut tp = None;
        let mut ep = None;
        let mut dspark_ep = None;
        let mut nnodes = None;
        let mut local_npus = None;
        let mut parsed_any = false;

        for tok in compact
            .split(['-', '_', '/', ',', ';', ':', ' ', '\t'])
            .filter(|t| !t.is_empty())
        {
            let parse_val = |prefix: &str| -> Result<Option<usize>> {
                if let Some(rest) = tok.strip_prefix(prefix) {
                    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                        return Ok(Some(
                            rest.parse::<usize>()
                                .with_context(|| format!("Invalid integer in '{tok}' of '{s}'"))?,
                        ));
                    }
                }
                Ok(None)
            };
            if let Some(v) = parse_val("dsparkep")? {
                dspark_ep = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("dspark")? {
                dspark_ep = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("localnpus")? {
                local_npus = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("local")? {
                local_npus = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("nnodes")? {
                nnodes = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("nodes")? {
                nnodes = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("node")? {
                nnodes = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("dp")? {
                dp = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("tp")? {
                tp = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("ep")? {
                ep = Some(v);
                parsed_any = true;
            } else if let Some(v) = parse_val("n")? {
                nnodes = Some(v);
                parsed_any = true;
            } else {
                bail!(
                    "Unknown mode/topology '{s}' (unexpected token '{tok}'; expected 'perf', \
                     'throughput', 'cluster-throughput', 'cluster-dp4', 'auto', '<N>node', \
                     or explicit 'dp<D>-tp<T>-ep<E>[-dspark<K>]')"
                );
            }
        }

        if !parsed_any {
            bail!(
                "Empty or invalid mode '{s}' (expected 'perf', 'throughput', 'cluster-throughput', \
                 'cluster-dp4', 'auto', '<N>node', or explicit 'dp<D>-tp<T>-ep<E>')"
            );
        }

        Self::resolve_components(
            nnodes.or(hint_nnodes),
            local_npus.or(hint_local_npus),
            dp.or(hint_dp),
            tp.or(hint_tp),
            ep.or(hint_ep),
            dspark_ep.or(hint_dspark_ep),
        )
    }

    fn resolve_components(
        opt_nnodes: Option<usize>,
        opt_local_npus: Option<usize>,
        opt_dp: Option<usize>,
        opt_tp: Option<usize>,
        opt_ep: Option<usize>,
        opt_dspark_ep: Option<usize>,
    ) -> Result<Self> {
        let inferred_world = match (opt_dp, opt_tp, opt_nnodes, opt_local_npus) {
            (Some(d), Some(t), _, _) => Some(
                d.checked_mul(t)
                    .ok_or_else(|| anyhow::anyhow!("dp*tp overflow: {d} * {t}"))?,
            ),
            (_, _, Some(n), Some(l)) => Some(
                n.checked_mul(l)
                    .ok_or_else(|| anyhow::anyhow!("nnodes*local_npus overflow: {n} * {l}"))?,
            ),
            _ => None,
        };

        let local_npus = match opt_local_npus {
            Some(l) => l,
            None => match (inferred_world, opt_nnodes) {
                (Some(w), Some(n)) if n > 0 && w % n == 0 => w / n,
                (Some(w), None) if w < 8 => w,
                _ => 8,
            },
        };
        anyhow::ensure!(local_npus >= 1, "local_npus must be >= 1, got {local_npus}");

        let nnodes = match opt_nnodes {
            Some(n) => n,
            None => match inferred_world {
                Some(w) if w % local_npus == 0 => w / local_npus,
                Some(w) => bail!(
                    "dp*tp={w} is not divisible by local_npus={local_npus} (set DSV41_LOCAL_NPUS or nnodes explicitly)"
                ),
                None => match opt_ep {
                    Some(e) if e >= local_npus && e % local_npus == 0 => e / local_npus,
                    _ => 1,
                },
            },
        };
        anyhow::ensure!(nnodes >= 1, "nnodes must be >= 1, got {nnodes}");

        let world = nnodes
            .checked_mul(local_npus)
            .ok_or_else(|| anyhow::anyhow!("world_size overflow: {nnodes} * {local_npus}"))?;

        let (dp, tp) = match (opt_dp, opt_tp) {
            (Some(d), Some(t)) => (d, t),
            (None, Some(t)) => {
                anyhow::ensure!(t >= 1 && world % t == 0, "world_size={world} is not divisible by tp={t}");
                (world / t, t)
            }
            (Some(d), None) => {
                anyhow::ensure!(d >= 1 && world % d == 0, "world_size={world} is not divisible by dp={d}");
                (d, world / d)
            }
            (None, None) => {
                let t = default_tp_for_local_npus(local_npus);
                (world / t, t)
            }
        };

        let ep = opt_ep.unwrap_or(world);
        let dspark_ep = opt_dspark_ep.unwrap_or_else(|| default_dspark_ep(ep, local_npus, tp));

        let plan = Self {
            nnodes,
            local_npus,
            dp,
            tp,
            ep,
            dspark_ep,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Validate structural topology invariants (independent of model checkpoint).
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.nnodes >= 1, "nnodes must be >= 1, got {}", self.nnodes);
        anyhow::ensure!(
            self.local_npus >= 1,
            "local_npus must be >= 1, got {}",
            self.local_npus
        );
        anyhow::ensure!(self.dp >= 1, "dp must be >= 1, got {}", self.dp);
        anyhow::ensure!(self.tp >= 1, "tp must be >= 1, got {}", self.tp);
        anyhow::ensure!(self.ep >= 1, "ep must be >= 1, got {}", self.ep);
        anyhow::ensure!(
            self.dspark_ep >= 1,
            "dspark_ep must be >= 1, got {}",
            self.dspark_ep
        );
        let world = self
            .nnodes
            .checked_mul(self.local_npus)
            .ok_or_else(|| anyhow::anyhow!("world_size overflow"))?;
        anyhow::ensure!(
            self.dp * self.tp == world,
            "Invalid ParallelPlan: dp ({}) * tp ({}) = {} != world_size ({} nodes × {} local_npus = {})",
            self.dp,
            self.tp,
            self.dp * self.tp,
            self.nnodes,
            self.local_npus,
            world
        );
        anyhow::ensure!(
            self.local_npus % self.tp == 0,
            "Intra-node TP requires local_npus ({}) divisible by tp ({})",
            self.local_npus,
            self.tp
        );
        anyhow::ensure!(
            world % self.ep == 0,
            "world_size ({world}) must be divisible by ep ({})",
            self.ep
        );
        anyhow::ensure!(
            self.ep == world || self.local_npus % self.ep == 0,
            "EP ({}) must either span the full cluster (world_size={world}) or divide local_npus ({})",
            self.ep,
            self.local_npus
        );
        anyhow::ensure!(
            world % self.dspark_ep == 0,
            "world_size ({world}) must be divisible by dspark_ep ({})",
            self.dspark_ep
        );
        anyhow::ensure!(
            self.dspark_ep == self.ep || self.local_npus % self.dspark_ep == 0,
            "dspark_ep ({}) must either equal ep ({}) or divide local_npus ({})",
            self.dspark_ep,
            self.ep,
            self.local_npus
        );
        Ok(())
    }

    /// Validate topology divisibility against a loaded `ModelConfig`.
    pub fn validate_for_model(&self, cfg: &ModelConfig, load_mtp: bool) -> Result<()> {
        self.validate()?;
        let tc = &cfg.text_config;
        anyhow::ensure!(
            tc.num_attention_heads % self.tp == 0,
            "num_attention_heads ({}) must be divisible by tp ({})",
            tc.num_attention_heads,
            self.tp
        );
        anyhow::ensure!(
            tc.o_groups % self.tp == 0,
            "o_groups ({}) must be divisible by tp ({})",
            tc.o_groups,
            self.tp
        );
        anyhow::ensure!(
            tc.vocab_size % self.tp == 0,
            "vocab_size ({}) must be divisible by tp ({})",
            tc.vocab_size,
            self.tp
        );
        anyhow::ensure!(
            tc.n_routed_experts % self.ep == 0,
            "n_routed_experts ({}) must be divisible by ep ({})",
            tc.n_routed_experts,
            self.ep
        );
        if load_mtp {
            anyhow::ensure!(
                tc.dspark_n_routed_experts % self.dspark_ep == 0,
                "dspark_n_routed_experts ({}) must be divisible by dspark_ep ({})",
                tc.dspark_n_routed_experts,
                self.dspark_ep
            );
        }
        Ok(())
    }

    pub fn name(self) -> Cow<'static, str> {
        match (
            self.nnodes,
            self.local_npus,
            self.dp,
            self.tp,
            self.ep,
            self.dspark_ep,
        ) {
            (1, 8, 1, 8, 8, 8) => Cow::Borrowed("perf"),
            (1, 8, 2, 4, 8, 8) => Cow::Borrowed("throughput"),
            (2, 8, 2, 8, 16, 16) => Cow::Borrowed("cluster-throughput"),
            (2, 8, 4, 4, 16, 16) => Cow::Borrowed("cluster-dp4"),
            _ if self.dspark_ep == self.ep => {
                Cow::Owned(format!("dp{}-tp{}-ep{}", self.dp, self.tp, self.ep))
            }
            _ => Cow::Owned(format!(
                "dp{}-tp{}-ep{}-dspark{}",
                self.dp, self.tp, self.ep, self.dspark_ep
            )),
        }
    }

    pub fn dp_size(self) -> usize {
        self.dp
    }

    pub fn tp_size(self) -> usize {
        self.tp
    }

    pub fn ep_size(self) -> usize {
        self.ep
    }

    pub fn dspark_ep_size(self) -> usize {
        self.dspark_ep
    }

    pub fn world_size(self) -> usize {
        self.nnodes * self.local_npus
    }

    pub fn nnodes(self) -> usize {
        self.nnodes
    }

    pub fn local_world_size(self) -> usize {
        self.local_npus
    }

    pub fn is_multinode(self) -> bool {
        self.nnodes > 1
    }

    pub fn needs_cross_node_ep(self) -> bool {
        self.ep > self.local_npus
    }

    pub fn global_rank(self, node_rank: usize, local_rank: usize) -> usize {
        node_rank * self.local_npus + local_rank
    }

    pub fn dp_rank_of(self, global_rank: usize) -> usize {
        global_rank / self.tp
    }

    pub fn tp_rank_of(self, global_rank: usize) -> usize {
        global_rank % self.tp
    }

    pub fn ep_rank_of(self, global_rank: usize) -> usize {
        global_rank % self.ep
    }

    pub fn dspark_ep_rank_of(self, global_rank: usize) -> usize {
        global_rank % self.dspark_ep
    }

    /// Global DP replica IDs hosted on `node_rank`.
    pub fn local_dp_ranks(self, node_rank: usize) -> Vec<usize> {
        let base = node_rank * self.local_npus;
        let dp_per_node = self.local_npus / self.tp;
        let first_dp = base / self.tp;
        (first_dp..first_dp + dp_per_node).collect()
    }
}

impl fmt::Display for ParallelPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Multi-node cluster rendezvous configuration (TCP or pure NPU RoCE rank-table bootstrap).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterConfig {
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: Option<String>,
    /// Optional Huawei rank-table JSON path (`DSV41_RANK_TABLE_FILE`). When set, both the
    /// cross-node EP communicator and the node-to-node control channel run directly over the
    /// NPU RoCE fabric (`HcclCommInitClusterInfo` + `HcclSend`/`HcclRecv`), requiring zero host TCP.
    #[serde(default)]
    pub rank_table_file: Option<String>,
    pub connect_timeout_secs: u64,
}

impl ClusterConfig {
    pub fn single_node() -> Self {
        Self {
            nnodes: 1,
            node_rank: 0,
            master_addr: None,
            rank_table_file: None,
            connect_timeout_secs: 180,
        }
    }

    pub fn is_multinode(&self) -> bool {
        self.nnodes > 1
    }

    pub fn is_master(&self) -> bool {
        self.node_rank == 0
    }

    pub fn uses_rank_table(&self) -> bool {
        self.rank_table_file
            .as_deref()
            .map(|s| !s.is_empty())
            .unwrap_or(false)
    }

    pub fn from_env(plan: ParallelPlan) -> Result<Self> {
        let default_nnodes = plan.nnodes();
        let nnodes: usize = std::env::var("DSV41_NNODES")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>())
            .transpose()
            .context("Failed parsing DSV41_NNODES")?
            .unwrap_or(default_nnodes);
        let node_rank: usize = std::env::var("DSV41_NODE_RANK")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>())
            .transpose()
            .context("Failed parsing DSV41_NODE_RANK")?
            .unwrap_or(0);
        let master_addr = std::env::var("DSV41_MASTER_ADDR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let rank_table_file = std::env::var("DSV41_RANK_TABLE_FILE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let connect_timeout_secs: u64 = std::env::var("DSV41_CLUSTER_TIMEOUT_SECS")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<u64>())
            .transpose()
            .context("Failed parsing DSV41_CLUSTER_TIMEOUT_SECS")?
            .unwrap_or(180);
        let cfg = Self {
            nnodes,
            node_rank,
            master_addr,
            rank_table_file,
            connect_timeout_secs,
        };
        cfg.validate_for_plan(plan)?;
        Ok(cfg)
    }

    pub fn validate_for_plan(&self, plan: ParallelPlan) -> Result<()> {
        plan.validate()?;
        anyhow::ensure!(
            self.nnodes == plan.nnodes(),
            "Plan '{}' requires nnodes={}, got nnodes={}",
            plan.name(),
            plan.nnodes(),
            self.nnodes
        );
        anyhow::ensure!(
            self.node_rank < self.nnodes,
            "Invalid node_rank={} for nnodes={}",
            self.node_rank,
            self.nnodes
        );
        if self.is_multinode() {
            let has_tcp = self
                .master_addr
                .as_deref()
                .map(|s| !s.is_empty())
                .unwrap_or(false);
            let has_rt = self.uses_rank_table();
            anyhow::ensure!(
                has_tcp || has_rt,
                "Multi-node plan '{}' requires DSV41_MASTER_ADDR=<host:port> or DSV41_RANK_TABLE_FILE=<path>",
                plan.name()
            );
            if has_rt {
                anyhow::ensure!(
                    plan.needs_cross_node_ep(),
                    "Pure-RoCE DSV41_RANK_TABLE_FILE control plane reuses the cross-node EP communicator \
                     and requires ep ({}) == world_size ({})",
                    plan.ep_size(),
                    plan.world_size()
                );
            }
        }
        Ok(())
    }

    /// Backward-compatible alias for `validate_for_plan`.
    pub fn validate_for_mode(&self, plan: ParallelPlan) -> Result<()> {
        self.validate_for_plan(plan)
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

    /// Derive the effective context window from `text_config` (honoring `max_position_embeddings`
    /// and `rope_scaling.original_max_position_embeddings * factor`).
    pub fn effective_max_position_embeddings(&self) -> usize {
        let tc = &self.text_config;
        let scaled = ((tc.rope_scaling.original_max_position_embeddings as f64)
            * (tc.rope_scaling.factor as f64))
            .round() as usize;
        tc.max_position_embeddings.max(scaled)
    }

    /// Derive the canonical LMKDN `kdn_profile_id` for this model's KV-cache layout.
    /// Operators may override via `DSV41_KDN_PROFILE_ID`; otherwise DeepSeek-V4.1 MLA C2/C1
    /// (`40L`, `kv_source_layer_ids=[2,8,14,20]`, `sliding_window=128`, `head_dim=512`)
    /// resolves to `"dsv41-mla-c2-v1"` matching `lmkdn::KvProfile::deepseek_v41_mla_c2()`.
    pub fn kdn_profile_id(&self) -> String {
        if let Ok(ov) = std::env::var("DSV41_KDN_PROFILE_ID") {
            let trimmed = ov.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        let tc = &self.text_config;
        if tc.num_hidden_layers == 40
            && tc.head_dim == 512
            && tc.sliding_window == 128
            && tc.kv_source_layer_ids == [2, 8, 14, 20]
        {
            "dsv41-mla-c2-v1".to_string()
        } else {
            format!(
                "dsv41-mla-l{}-w{}-d{}-v1",
                tc.num_hidden_layers, tc.sliding_window, tc.head_dim
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_aliases_preserve_exact_topologies() {
        for alias in ["perf", "dp1", "tp8"] {
            let p = ParallelPlan::from_str_with_hints(alias, None, None, None, None, None, None).unwrap();
            assert_eq!(p, ParallelPlan::perf());
            assert_eq!(p.name(), "perf");
            assert_eq!(p.local_dp_ranks(0), vec![0]);
        }
        for alias in ["throughput", "dp2", "tp4"] {
            let p = ParallelPlan::from_str_with_hints(alias, None, None, None, None, None, None).unwrap();
            assert_eq!(p, ParallelPlan::throughput());
            assert_eq!(p.name(), "throughput");
            assert_eq!(p.local_dp_ranks(0), vec![0, 1]);
        }
        for alias in ["cluster-throughput", "cluster_throughput", "dp2-tp8-ep16", "2node", "cluster"] {
            let p = ParallelPlan::from_str_with_hints(alias, None, None, None, None, None, None).unwrap();
            assert_eq!(p, ParallelPlan::cluster_throughput());
            assert_eq!(p.name(), "cluster-throughput");
            assert_eq!(p.local_dp_ranks(0), vec![0]);
            assert_eq!(p.local_dp_ranks(1), vec![1]);
        }
        for alias in ["cluster-dp4", "cluster_dp4", "dp4-tp4-ep16", "dp4"] {
            let p = ParallelPlan::from_str_with_hints(alias, None, None, None, None, None, None).unwrap();
            assert_eq!(p, ParallelPlan::cluster_dp4());
            assert_eq!(p.name(), "cluster-dp4");
            assert_eq!(p.local_dp_ranks(0), vec![0, 1]);
            assert_eq!(p.local_dp_ranks(1), vec![2, 3]);
        }
    }

    #[test]
    fn auto_and_explicit_plans_scale_dynamically() {
        // 4-node 32x910B auto
        let p4 = ParallelPlan::from_str_with_hints("auto", Some(4), Some(8), None, None, None, None).unwrap();
        assert_eq!(
            p4,
            ParallelPlan { nnodes: 4, local_npus: 8, dp: 4, tp: 8, ep: 32, dspark_ep: 32 }
        );
        assert_eq!(p4.name(), "dp4-tp8-ep32");
        assert_eq!(p4.local_dp_ranks(3), vec![3]);
        assert!(p4.needs_cross_node_ep());

        // 3-node 24x910B: 384 % 24 == 0, 128 % 24 != 0 -> dspark_ep falls back to intra-node 8!
        let p3 = ParallelPlan::from_str_with_hints("3node", None, Some(8), None, None, None, None).unwrap();
        assert_eq!(
            p3,
            ParallelPlan { nnodes: 3, local_npus: 8, dp: 3, tp: 8, ep: 24, dspark_ep: 8 }
        );
        assert_eq!(p3.name(), "dp3-tp8-ep24-dspark8");
        assert_eq!(p3.dspark_ep_rank_of(19), 3);
        assert_eq!(p3.ep_rank_of(19), 19);

        // Explicit round-trip & alternate separators
        let p3_rt = ParallelPlan::from_str_with_hints(&p3.name(), None, None, None, None, None, None).unwrap();
        assert_eq!(p3_rt, p3);
        let p8_dp = ParallelPlan::from_str_with_hints("dp=8,tp=4,ep=32,dspark_ep=8", None, None, None, None, None, None).unwrap();
        assert_eq!(
            p8_dp,
            ParallelPlan { nnodes: 4, local_npus: 8, dp: 8, tp: 4, ep: 32, dspark_ep: 8 }
        );
        assert_eq!(p8_dp.local_dp_ranks(2), vec![4, 5]);

        // 4-card single node auto
        let p_1x4 = ParallelPlan::from_str_with_hints("auto", Some(1), Some(4), None, None, None, None).unwrap();
        assert_eq!(
            p_1x4,
            ParallelPlan { nnodes: 1, local_npus: 4, dp: 1, tp: 4, ep: 4, dspark_ep: 4 }
        );
        assert!(!p_1x4.needs_cross_node_ep());
    }

    #[test]
    fn invalid_plans_are_rejected() {
        // Cross-node TP (tp=16 > local_npus=8) rejected
        assert!(ParallelPlan::from_str_with_hints("dp1-tp16-ep16", None, Some(8), None, None, None, None).is_err());
        // dp * tp != world_size rejected
        assert!(ParallelPlan::from_str_with_hints("dp3-tp8-ep24", Some(4), Some(8), None, None, None, None).is_err());
        // Cross-node sub-cluster EP (local_npus=8 < ep=16 < world=32) rejected
        assert!(ParallelPlan::from_str_with_hints("dp4-tp8-ep16", Some(4), Some(8), None, None, None, None).is_err());
        // Unknown token rejected
        assert!(ParallelPlan::from_str_with_hints("not-a-mode", None, None, None, None, None, None).is_err());
    }

    #[test]
    fn cluster_validation_and_model_divisibility() {
        let plan3 = ParallelPlan::auto(3, 8).unwrap();
        let ok_cluster = ClusterConfig {
            nnodes: 3,
            node_rank: 2,
            master_addr: Some("192.168.23.132:29500".into()),
            rank_table_file: None,
            connect_timeout_secs: 60,
        };
        assert!(ok_cluster.validate_for_plan(plan3).is_ok());

        let roce_cluster = ClusterConfig {
            nnodes: 3,
            node_rank: 2,
            master_addr: None,
            rank_table_file: Some("/etc/hccl/rank_table_24p.json".into()),
            connect_timeout_secs: 60,
        };
        assert!(roce_cluster.uses_rank_table());
        assert!(roce_cluster.validate_for_plan(plan3).is_ok());

        // Rank-table control plane requires cross-node EP (ep == world_size)
        let intra_ep_plan = ParallelPlan {
            nnodes: 2,
            local_npus: 8,
            dp: 2,
            tp: 8,
            ep: 8,
            dspark_ep: 8,
        };
        let roce_2node = ClusterConfig {
            nnodes: 2,
            node_rank: 0,
            master_addr: None,
            rank_table_file: Some("/etc/hccl/rank_table_16p.json".into()),
            connect_timeout_secs: 60,
        };
        assert!(roce_2node.validate_for_plan(intra_ep_plan).is_err());

        let bad_nodes = ClusterConfig {
            nnodes: 2,
            ..ok_cluster.clone()
        };
        assert!(bad_nodes.validate_for_plan(plan3).is_err());

        let missing_master = ClusterConfig {
            master_addr: None,
            rank_table_file: None,
            ..ok_cluster
        };
        assert!(missing_master.validate_for_plan(plan3).is_err());

        let cfg = ModelConfig {
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 129264,
            text_config: TextConfig {
                vocab_size: 129_280,
                hidden_size: 5120,
                moe_intermediate_size: 2304,
                num_hidden_layers: 40,
                num_attention_heads: 64,
                num_key_value_heads: 1,
                head_dim: 512,
                qk_rope_head_dim: 64,
                q_lora_rank: 1280,
                o_lora_rank: 128,
                o_groups: 16,
                swiglu_limit: 10.0,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 1_048_576,
                rope_theta: 10000.0,
                rope_scaling: RopeScalingConfig {
                    rope_type: "yarn".into(),
                    factor: 16.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position_embeddings: 65536,
                },
                n_routed_experts: 384,
                n_shared_experts: 1,
                num_experts_per_tok: 6,
                norm_topk_prob: true,
                routed_scaling_factor: 2.5,
                sliding_window: 128,
                compress_ratios: vec![0; 40],
                compress_rope_theta: 160000.0,
                kv_source_layer_ids: vec![2, 8, 14, 20],
                index_source_layer_ids: vec![2, 8, 14, 20],
                index_n_heads: 32,
                index_head_dim: 128,
                index_topk: 2048,
                candidate_source_layer_id: 14,
                candidate_topk_blocks: 64,
                candidate_block_size: 64,
                hc_mult: 4,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                engram_layer_ids: vec![1, 14],
                engram_num_embeddings: vec![1024, 1024],
                engram_max_ngram_size: 3,
                engram_vocab_size: 129_280,
                engram_n_heads: 8,
                engram_head_dim: 64,
                engram_pad_token_id: 2,
                engram_compressed_vocab_size: 100_000,
                num_nextn_predict_layers: 3,
                dspark_block_size: 5,
                dspark_noise_token_id: 128799,
                dspark_target_layer_ids: vec![10, 20, 30],
                dspark_markov_rank: 256,
                dspark_n_routed_experts: 128,
                dspark_num_experts_per_tok: 3,
            },
        };
        assert_eq!(cfg.kdn_profile_id(), "dsv41-mla-c2-v1");
        assert_eq!(cfg.effective_max_position_embeddings(), 1_048_576);
        assert!(plan3.validate_for_model(&cfg, true).is_ok());

        // 5-node EP=40 fails 384 % 40 != 0
        let plan5 = ParallelPlan::auto(5, 8).unwrap();
        assert!(plan5.validate_for_model(&cfg, true).is_err());
    }
}
