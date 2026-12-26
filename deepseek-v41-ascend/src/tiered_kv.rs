//! LMKDN-Compatible 3-Tier Local KV Cache (`L1 HBM` <-> `L2 Host RAM` <-> `L3 NVMe SSD`).
//!
//! Built directly on `lmkdn::store::TieredKvStore` (`L15HostRam` + `L2LocalNvme` `FsKvStore`)
//! using canonical self-delimiting `LMKDN001` frames with **0-bit lossless `WireDType::Bf16`**
//! encoding (IEEE-CRC32 verified, 100% compatible with `lmkdn::decode_dsv41_chunk` and
//! `/v1/oasp/kv/directory` / `/v1/oasp/kv/export` / `/v1/oasp/kv/import`):
//!
//! - **L2 Host RAM (`L15HostRam`)**: Strict `O(log n)` LRU bounded cache (default `1024 GiB` on
//!   2 TiB hosts) for sub-millisecond lossless KV restore after HBM eviction.
//! - **L3 NVMe SSD (`L2LocalNvme`)**: Atomic crash-safe `<dir>/<chunk_id>.kdn` store
//!   (`.tmp` + `rename`, IEEE-CRC32 verified) with fast **header-only startup hydration** so
//!   cached prefixes survive full server restarts and immediately advertise `tier: "ssd"` in
//!   `GET /v1/oasp/kv/directory`, promoting transparently `SSD -> RAM -> HBM` on cache hit!

use anyhow::{bail, ensure, Context, Result};
use lmkdn::addressing::{ChunkId, KvDirectoryEntry};
use lmkdn::codec::KdnChunkFrame;
use lmkdn::dsv41::{Dsv41HostChunk, DSV41_PROFILE_ID};
use lmkdn::profile::{KvTensorRole, WireDType};
use lmkdn::store::{
    FsKvStore, KvObjectStore, KvTier, TierWritePolicy, TieredKvStore, TieredStoreConfig,
};
use oasp_semantic::SpillTierDirective;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn u16_slice_to_le_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &w in src {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Encodes a validated [`Dsv41HostChunk`] into a canonical `LMKDN001` [`KdnChunkFrame`] using
/// **true 0-bit lossless `WireDType::Bf16`** (zero quantization, IEEE-CRC32 verified on wire,
/// ~20× faster than FP4 packing for local RAM & NVMe tiers while staying 100% decodable by
/// `lmkdn::decode_dsv41_chunk`).
pub fn encode_dsv41_chunk_bf16_lossless(chunk: &Dsv41HostChunk) -> Result<KdnChunkFrame> {
    chunk
        .validate()
        .map_err(|e| anyhow::anyhow!("validate Dsv41HostChunk before BF16 encode: {e}"))?;
    let swa_elided = chunk.swa_window.is_empty();
    let mut frame = KdnChunkFrame::new(
        chunk.chunk_id,
        &chunk.model_id,
        DSV41_PROFILE_ID,
        chunk.token_start,
        chunk.token_count,
        swa_elided,
    );

    for t in &chunk.long_kv {
        let bytes = u16_slice_to_le_bytes(&t.bf16_data);
        frame.push_tensor(
            KvTensorRole::LongKv,
            t.layer_idx,
            vec![t.rows, t.dim],
            WireDType::Bf16,
            &bytes,
        );
    }
    for t in &chunk.indexer_keys {
        let bytes = u16_slice_to_le_bytes(&t.bf16_data);
        frame.push_tensor(
            KvTensorRole::IndexerKey,
            t.layer_idx,
            vec![t.rows, t.dim],
            WireDType::Bf16,
            &bytes,
        );
    }
    for t in &chunk.swa_window {
        let bytes = u16_slice_to_le_bytes(&t.bf16_data);
        frame.push_tensor(
            KvTensorRole::SwaWindow,
            t.layer_idx,
            vec![t.rows, t.dim],
            WireDType::Bf16,
            &bytes,
        );
    }
    for t in &chunk.carry_states {
        let bytes = u16_slice_to_le_bytes(&t.bf16_data);
        frame.push_tensor(
            KvTensorRole::CarryState,
            t.layer_idx,
            vec![t.rows, t.dim],
            WireDType::Bf16,
            &bytes,
        );
    }
    Ok(frame)
}

/// Lightweight per-chunk directory metadata cached in host memory so `GET /v1/oasp/kv/directory`
/// and prefix-resumability probes (`has_swa`) never need to read multi-MB `.kdn` payloads off SSD.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TieredChunkMeta {
    pub chunk_id: ChunkId,
    pub model_id: String,
    pub profile_id: String,
    pub token_start: usize,
    pub token_count: usize,
    pub has_swa: bool,
    pub wire_bytes: u64,
    pub last_hit_unix_ms: u64,
}

impl TieredChunkMeta {
    pub fn prefix_tokens(&self) -> usize {
        self.token_start + self.token_count
    }

    pub fn from_frame(frame: &KdnChunkFrame, wire_bytes: u64) -> Self {
        let has_swa = !frame.swa_elided
            && frame
                .tensors
                .iter()
                .any(|t| t.role == KvTensorRole::SwaWindow);
        Self {
            chunk_id: frame.chunk_id,
            model_id: frame.model_id.clone(),
            profile_id: frame.profile_id.clone(),
            token_start: frame.token_start,
            token_count: frame.token_count,
            has_swa,
            wire_bytes,
            last_hit_unix_ms: now_unix_ms(),
        }
    }
}

/// Minimal header-only view of an `LMKDN001` file on NVMe SSD for millisecond startup hydration.
#[derive(Deserialize)]
struct HeaderOnlyJson {
    chunk_id: ChunkId,
    model_id: String,
    profile_id: String,
    token_start: usize,
    token_count: usize,
    swa_elided: bool,
    #[serde(default)]
    tensors: Vec<HeaderTensorOnly>,
}

#[derive(Deserialize)]
struct HeaderTensorOnly {
    role: KvTensorRole,
}

/// Reads ONLY the first `24 + hdr_len` bytes of a `.kdn` file on disk (zero payload I/O) to
/// hydrate directory metadata cleanly on server startup.
pub fn parse_kdn_file_header_only(path: &Path) -> Result<TieredChunkMeta> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("stat LMKDN001 file {}", path.display()))?;
    let file_len = meta.len();
    ensure!(file_len >= 28, "truncated LMKDN001 file {}", path.display());

    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut prefix = [0u8; 24];
    f.read_exact(&mut prefix)?;
    ensure!(&prefix[0..8] == b"LMKDN001", "invalid LMKDN001 magic");
    let ver = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
    ensure!(ver == 1, "unsupported LMKDN001 version {ver}");
    let hdr_len = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
    let payload_len = u64::from_le_bytes([
        prefix[16], prefix[17], prefix[18], prefix[19], prefix[20], prefix[21], prefix[22],
        prefix[23],
    ]);
    let expected_len = 24u64
        .checked_add(hdr_len as u64)
        .and_then(|v| v.checked_add(payload_len))
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| anyhow::anyhow!("LMKDN001 header length overflow"))?;
    ensure!(
        expected_len == file_len,
        "LMKDN001 file length mismatch: expected {expected_len}B, got {file_len}B"
    );
    ensure!(
        hdr_len <= 4 * 1024 * 1024,
        "LMKDN001 header unexpectedly large: {hdr_len}B"
    );
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf)?;
    let hdr: HeaderOnlyJson = serde_json::from_slice(&hdr_buf)
        .with_context(|| format!("parse LMKDN001 JSON header {}", path.display()))?;
    let has_swa = !hdr.swa_elided
        && hdr
            .tensors
            .iter()
            .any(|t| t.role == KvTensorRole::SwaWindow);
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or_else(now_unix_ms);

    Ok(TieredChunkMeta {
        chunk_id: hdr.chunk_id,
        model_id: hdr.model_id,
        profile_id: hdr.profile_id,
        token_start: hdr.token_start,
        token_count: hdr.token_count,
        has_swa,
        wire_bytes: file_len,
        last_hit_unix_ms: mtime_ms,
    })
}

/// Configuration for [`LocalTieredKvCache`].
#[derive(Clone, Debug)]
pub struct LocalTieredKvConfig {
    pub l2_ram_max_bytes: usize,
    pub l3_ssd_dir: Option<PathBuf>,
    pub l3_ssd_max_bytes: Option<usize>,
    pub write_policy: TierWritePolicy,
    pub auto_spill: bool,
    pub auto_spill_min_tokens: usize,
}

impl LocalTieredKvConfig {
    /// Load configuration from environment variables:
    /// - `DSV41_L2_RAM_GB` (or `DSV41_L2_RAM_KV_GB`): Host RAM budget in GiB (default `1024`)
    /// - `DSV41_L3_SSD_DIR`: Local NVMe SSD cache directory (e.g. `/data/kv_cache_l3`; unset = RAM-only)
    /// - `DSV41_L3_SSD_GB`: NVMe SSD cap in GiB (default `2048`, `0` = unbounded)
    /// - `DSV41_L3_WRITE_POLICY`: `write_through` (default when SSD enabled) or `write_back`
    /// - `DSV41_AUTO_TIER_SPILL`: `1` (default) to automatically spill finished contexts in background
    /// - `DSV41_AUTO_SPILL_MIN_TOKENS`: minimum prompt tokens to auto-spill (default `256`)
    pub fn from_env() -> Result<Self> {
        let ram_gb: usize = std::env::var("DSV41_L2_RAM_GB")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("DSV41_L2_RAM_KV_GB")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .map(|s| s.trim().parse())
            .transpose()
            .context("parse DSV41_L2_RAM_GB / DSV41_L2_RAM_KV_GB")?
            .unwrap_or(1024);

        let l3_ssd_dir = std::env::var("DSV41_L3_SSD_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let ssd_gb: usize = std::env::var("DSV41_L3_SSD_GB")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .transpose()
            .context("parse DSV41_L3_SSD_GB")?
            .unwrap_or(2048);

        let write_policy = match std::env::var("DSV41_L3_WRITE_POLICY")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("write_back") | Some("write-back") | Some("wb") => TierWritePolicy::WriteBack,
            Some("write_through") | Some("write-through") | Some("wt") | None | Some("") => {
                TierWritePolicy::WriteThroughL2
            }
            Some(other) => bail!(
                "invalid DSV41_L3_WRITE_POLICY '{other}' (expected 'write_through' or 'write_back')"
            ),
        };

        let auto_spill = std::env::var("DSV41_AUTO_TIER_SPILL")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);

        let auto_spill_min_tokens: usize = std::env::var("DSV41_AUTO_SPILL_MIN_TOKENS")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .transpose()
            .context("parse DSV41_AUTO_SPILL_MIN_TOKENS")?
            .unwrap_or(256)
            .max(256);

        Ok(Self {
            l2_ram_max_bytes: ram_gb.saturating_mul(1024 * 1024 * 1024),
            l3_ssd_dir,
            l3_ssd_max_bytes: if ssd_gb == 0 {
                None
            } else {
                Some(ssd_gb.saturating_mul(1024 * 1024 * 1024))
            },
            write_policy,
            auto_spill,
            auto_spill_min_tokens,
        })
    }
}

/// Strict `O(log n)` LRU bounded in-memory RAM store used when `l3_ssd_dir` is not configured.
struct LruRamOnlyInner {
    seq: u64,
    map: HashMap<ChunkId, (u64, Vec<u8>)>,
    age: BTreeMap<(u64, ChunkId), usize>,
    total_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

struct LruRamOnlyStore {
    max_bytes: usize,
    inner: Mutex<LruRamOnlyInner>,
}

impl LruRamOnlyStore {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            inner: Mutex::new(LruRamOnlyInner {
                seq: 0,
                map: HashMap::new(),
                age: BTreeMap::new(),
                total_bytes: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    fn put(&self, frame: &KdnChunkFrame) -> Result<(usize, Vec<ChunkId>)> {
        let bytes = frame
            .to_bytes()
            .map_err(|e| anyhow::anyhow!("serialize LMKDN001 frame: {e}"))?;
        let n = bytes.len();
        ensure!(
            n <= self.max_bytes,
            "chunk {} ({n} B) exceeds L2 RAM cap ({} B)",
            frame.chunk_id.short_hex(),
            self.max_bytes
        );
        let mut g = self.inner.lock().unwrap();
        let mut evicted = Vec::new();
        if let Some((old_seq, old_bytes)) = g.map.remove(&frame.chunk_id) {
            g.age.remove(&(old_seq, frame.chunk_id));
            g.total_bytes = g.total_bytes.saturating_sub(old_bytes.len());
        }
        while g.total_bytes + n > self.max_bytes {
            let Some((&(v_seq, v_id), _)) = g.age.iter().next() else {
                break;
            };
            g.age.remove(&(v_seq, v_id));
            if let Some((_, v_bytes)) = g.map.remove(&v_id) {
                g.total_bytes = g.total_bytes.saturating_sub(v_bytes.len());
                g.evictions += 1;
                evicted.push(v_id);
            }
        }
        g.seq = g.seq.wrapping_add(1);
        let s = g.seq;
        g.total_bytes += n;
        g.age.insert((s, frame.chunk_id), n);
        g.map.insert(frame.chunk_id, (s, bytes));
        Ok((n, evicted))
    }

    fn get(&self, cid: &ChunkId) -> Result<Option<KdnChunkFrame>> {
        let mut g = self.inner.lock().unwrap();
        let raw_opt = if let Some((old_seq, raw)) = g.map.remove(cid) {
            g.age.remove(&(old_seq, *cid));
            g.seq = g.seq.wrapping_add(1);
            let s = g.seq;
            let len = raw.len();
            let raw_clone = raw.clone();
            g.age.insert((s, *cid), len);
            g.map.insert(*cid, (s, raw));
            g.hits += 1;
            Some(raw_clone)
        } else {
            g.misses += 1;
            None
        };
        drop(g);
        match raw_opt {
            Some(raw) => Ok(Some(
                KdnChunkFrame::from_bytes(&raw)
                    .map_err(|e| anyhow::anyhow!("decode L2 RAM frame: {e}"))?,
            )),
            None => Ok(None),
        }
    }

    fn contains(&self, cid: &ChunkId) -> bool {
        self.inner.lock().unwrap().map.contains_key(cid)
    }

    fn remove(&self, cid: &ChunkId) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some((old_seq, old_bytes)) = g.map.remove(cid) {
            g.age.remove(&(old_seq, *cid));
            g.total_bytes = g.total_bytes.saturating_sub(old_bytes.len());
            true
        } else {
            false
        }
    }

    fn stats(&self) -> (usize, u64, u64, u64, u64) {
        let g = self.inner.lock().unwrap();
        (g.map.len(), g.total_bytes as u64, g.hits, g.misses, g.evictions)
    }
}

enum TieredBackend {
    RamAndSsd(TieredKvStore),
    RamOnly(LruRamOnlyStore),
}

/// Process-wide LMKDN-compatible L2 Host RAM + L3 NVMe SSD cache owned by [`ServerState`].
pub struct LocalTieredKvCache {
    config: LocalTieredKvConfig,
    backend: TieredBackend,
    /// Dedicated RAM-only LRU overlay for `SpillTierDirective::RamOnly` (`branch_point` / `l1.5`)
    /// chunks so transient agent branches avoid NVMe write amplification even under `write_through`.
    branch_ram: LruRamOnlyStore,
    meta: RwLock<HashMap<ChunkId, TieredChunkMeta>>,
    hydrated_on_startup: usize,
    pub spills: AtomicU64,
    pub auto_spills: AtomicU64,
    pub spilled_chunks: AtomicU64,
    pub restores: AtomicU64,
    pub restored_chunks: AtomicU64,
    pub restored_from_ram_chunks: AtomicU64,
    pub restored_from_ssd_chunks: AtomicU64,
    pub skipped_ephemeral_chunks: AtomicU64,
    pub ram_only_branch_chunks: AtomicU64,
}

impl LocalTieredKvCache {
    /// Open (and hydrate existing `.kdn` headers from `l3_ssd_dir` if configured).
    pub fn open(config: LocalTieredKvConfig) -> Result<Self> {
        let mut meta_map = HashMap::new();
        let mut hydrated = 0usize;

        let backend = if let Some(ref ssd_dir) = config.l3_ssd_dir {
            std::fs::create_dir_all(ssd_dir).with_context(|| {
                format!("create L3 NVMe SSD KV cache dir {}", ssd_dir.display())
            })?;
            // Clean up any stale `.kdn.tmp.*` files left by an earlier SIGKILL crash
            if let Ok(rd) = std::fs::read_dir(ssd_dir) {
                for entry in rd.flatten() {
                    let name = entry.file_name();
                    let Some(s) = name.to_str() else { continue };
                    if s.contains(".kdn.tmp.") {
                        let _ = std::fs::remove_file(entry.path());
                        continue;
                    }
                    if let Some(hex) = s.strip_suffix(".kdn") {
                        if let Ok(expected_cid) = ChunkId::from_hex(hex) {
                            match parse_kdn_file_header_only(&entry.path()) {
                                Ok(m) if m.chunk_id == expected_cid => {
                                    meta_map.insert(m.chunk_id, m);
                                    hydrated += 1;
                                }
                                Ok(_) | Err(_) => {
                                    tracing::warn!(
                                        "Skipping corrupt/mismatched L3 SSD chunk file {}",
                                        entry.path().display()
                                    );
                                }
                            }
                        }
                    }
                }
            }
            let fs_store = FsKvStore::open(ssd_dir)
                .map_err(|e| anyhow::anyhow!("open FsKvStore {}: {e}", ssd_dir.display()))?;
            let mut tcfg = TieredStoreConfig::new(config.l2_ram_max_bytes, config.l3_ssd_max_bytes);
            tcfg.write_policy = config.write_policy;
            tcfg.promote_l2_to_l15_on_hit = true;
            let store = TieredKvStore::new(tcfg, fs_store, None);
            TieredBackend::RamAndSsd(store)
        } else {
            TieredBackend::RamOnly(LruRamOnlyStore::new(config.l2_ram_max_bytes))
        };

        let branch_ram_cap = (config.l2_ram_max_bytes / 4).max(64 * 1024 * 1024);
        Ok(Self {
            config,
            backend,
            branch_ram: LruRamOnlyStore::new(branch_ram_cap),
            meta: RwLock::new(meta_map),
            hydrated_on_startup: hydrated,
            spills: AtomicU64::new(0),
            auto_spills: AtomicU64::new(0),
            spilled_chunks: AtomicU64::new(0),
            restores: AtomicU64::new(0),
            restored_chunks: AtomicU64::new(0),
            restored_from_ram_chunks: AtomicU64::new(0),
            restored_from_ssd_chunks: AtomicU64::new(0),
            skipped_ephemeral_chunks: AtomicU64::new(0),
            ram_only_branch_chunks: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &LocalTieredKvConfig {
        &self.config
    }

    pub fn ssd_enabled(&self) -> bool {
        matches!(self.backend, TieredBackend::RamAndSsd(_))
    }

    pub fn hydrated_on_startup(&self) -> usize {
        self.hydrated_on_startup
    }

    /// O(1) fast check whether any object exists in L2 RAM or L3 NVMe SSD.
    pub fn has_any_objects(&self) -> bool {
        !self.meta.read().unwrap().is_empty()
    }

    /// Insert a canonical `LMKDN001` frame into L2 RAM (and L3 SSD per `write_policy` / LRU demotion).
    pub fn put_frame(&self, frame: &KdnChunkFrame) -> Result<usize> {
        self.put_frame_with_directive(frame, SpillTierDirective::Default)
    }

    /// Insert a canonical `LMKDN001` frame honoring a semantic [`SpillTierDirective`]:
    /// - `SkipSpill` / `HbmOnly` -> skip L2/L3 writes completely (zero RAM/SSD pollution for ephemeral turns).
    /// - `RamOnly` (`l1.5` / `branch_point`) -> keep in host RAM overlay only (zero NVMe write wear).
    /// - `RamAndSsd` / `Default` (`l2` / `immutable_prefix`) -> write into `TieredKvStore` (L2 RAM + L3 SSD).
    pub fn put_frame_with_directive(
        &self,
        frame: &KdnChunkFrame,
        directive: SpillTierDirective,
    ) -> Result<usize> {
        match directive {
            SpillTierDirective::SkipSpill | SpillTierDirective::HbmOnly => {
                self.skipped_ephemeral_chunks.fetch_add(1, Ordering::Relaxed);
                return Ok(0);
            }
            SpillTierDirective::RamOnly => {
                let (written, evicted) = self.branch_ram.put(frame)?;
                if !evicted.is_empty() {
                    let mut mg = self.meta.write().unwrap();
                    for vid in evicted {
                        if self.locate_backend(&vid).is_none() {
                            mg.remove(&vid);
                        }
                    }
                }
                let meta = TieredChunkMeta::from_frame(frame, written as u64);
                self.meta.write().unwrap().insert(frame.chunk_id, meta);
                self.spilled_chunks.fetch_add(1, Ordering::Relaxed);
                self.ram_only_branch_chunks.fetch_add(1, Ordering::Relaxed);
                return Ok(written);
            }
            SpillTierDirective::RamAndSsd | SpillTierDirective::Default => {}
        }

        // Remove any earlier RAM-only branch copy now that this chunk is promoted to durable L2+L3.
        self.branch_ram.remove(&frame.chunk_id);
        let written = match &self.backend {
            TieredBackend::RamAndSsd(store) => store
                .put(frame)
                .map_err(|e| anyhow::anyhow!("TieredKvStore::put {}: {e}", frame.chunk_id.short_hex()))?,
            TieredBackend::RamOnly(store) => {
                let (n, evicted) = store.put(frame)?;
                if !evicted.is_empty() {
                    let mut mg = self.meta.write().unwrap();
                    for vid in evicted {
                        if !self.branch_ram.contains(&vid) {
                            mg.remove(&vid);
                        }
                    }
                }
                n
            }
        };
        let meta = TieredChunkMeta::from_frame(frame, written as u64);
        self.meta.write().unwrap().insert(frame.chunk_id, meta);
        self.spilled_chunks.fetch_add(1, Ordering::Relaxed);
        Ok(written)
    }

    /// Fetch a chunk by `ChunkId`, returning `(frame, source_tier)`.
    /// Checks the RAM-only branch overlay first, then `TieredKvStore` (promoting L3 SSD -> L2 RAM).
    pub fn get_frame(&self, chunk_id: &ChunkId) -> Result<Option<(KdnChunkFrame, KvTier)>> {
        if self.branch_ram.contains(chunk_id) {
            if let Some(frame) = self.branch_ram.get(chunk_id)? {
                if let Some(m) = self.meta.write().unwrap().get_mut(chunk_id) {
                    m.last_hit_unix_ms = now_unix_ms();
                }
                return Ok(Some((frame, KvTier::L15HostRam)));
            }
        }
        match &self.backend {
            TieredBackend::RamAndSsd(store) => {
                let tier_before = store
                    .locate(chunk_id)
                    .map_err(|e| anyhow::anyhow!("TieredKvStore::locate: {e}"))?;
                let Some(src_tier) = tier_before else {
                    return Ok(None);
                };
                let frame_opt = store
                    .get(chunk_id)
                    .map_err(|e| anyhow::anyhow!("TieredKvStore::get: {e}"))?;
                if let Some(frame) = frame_opt {
                    if let Some(m) = self.meta.write().unwrap().get_mut(chunk_id) {
                        m.last_hit_unix_ms = now_unix_ms();
                    }
                    Ok(Some((frame, src_tier)))
                } else {
                    self.meta.write().unwrap().remove(chunk_id);
                    Ok(None)
                }
            }
            TieredBackend::RamOnly(store) => {
                let frame_opt = store.get(chunk_id)?;
                if let Some(frame) = frame_opt {
                    if let Some(m) = self.meta.write().unwrap().get_mut(chunk_id) {
                        m.last_hit_unix_ms = now_unix_ms();
                    }
                    Ok(Some((frame, KvTier::L15HostRam)))
                } else {
                    self.meta.write().unwrap().remove(chunk_id);
                    Ok(None)
                }
            }
        }
    }

    /// Parallel multi-NVMe batch fetch of ordered `chunk_ids` using `rayon` worker threads.
    /// Saturates multi-drive NVMe arrays (e.g. 5× enterprise NVMe on Atlas 800T A2) while
    /// preserving exact input chunk order. Returns `(frames, from_ram_count, from_ssd_count)`.
    pub fn get_frames_parallel(
        &self,
        chunk_ids: &[ChunkId],
    ) -> Result<(Vec<KdnChunkFrame>, u64, u64)> {
        if chunk_ids.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        if chunk_ids.len() <= 2 {
            let mut frames = Vec::with_capacity(chunk_ids.len());
            let mut from_ram = 0u64;
            let mut from_ssd = 0u64;
            for cid in chunk_ids {
                match self.get_frame(cid)? {
                    Some((frame, src_tier)) => {
                        match src_tier {
                            KvTier::L2LocalNvme => from_ssd += 1,
                            _ => from_ram += 1,
                        }
                        frames.push(frame);
                    }
                    None => return Ok((Vec::new(), 0, 0)),
                }
            }
            return Ok((frames, from_ram, from_ssd));
        }

        let results: Vec<Result<Option<(KdnChunkFrame, KvTier)>>> = chunk_ids
            .par_iter()
            .map(|cid| self.get_frame(cid))
            .collect();
        let mut frames = Vec::with_capacity(results.len());
        let mut from_ram = 0u64;
        let mut from_ssd = 0u64;
        for r in results {
            match r? {
                Some((frame, src_tier)) => {
                    match src_tier {
                        KvTier::L2LocalNvme => from_ssd += 1,
                        _ => from_ram += 1,
                    }
                    frames.push(frame);
                }
                None => return Ok((Vec::new(), 0, 0)),
            }
        }
        Ok((frames, from_ram, from_ssd))
    }

    fn locate_backend(&self, chunk_id: &ChunkId) -> Option<KvTier> {
        match &self.backend {
            TieredBackend::RamAndSsd(store) => store.locate(chunk_id).ok().flatten(),
            TieredBackend::RamOnly(store) => {
                store.contains(chunk_id).then_some(KvTier::L15HostRam)
            }
        }
    }

    /// Fast metadata + tier lookup without reading tensor bytes.
    pub fn lookup_meta(&self, chunk_id: &ChunkId) -> Option<(KvTier, TieredChunkMeta)> {
        let tier = self.locate(chunk_id)?;
        let meta = self.meta.read().unwrap().get(chunk_id).cloned()?;
        Some((tier, meta))
    }

    pub fn locate(&self, chunk_id: &ChunkId) -> Option<KvTier> {
        if self.branch_ram.contains(chunk_id) {
            return Some(KvTier::L15HostRam);
        }
        self.locate_backend(chunk_id)
    }

    /// Explicitly demote a single chunk from L2 Host RAM -> L3 NVMe SSD.
    pub fn demote_ram_to_ssd(&self, chunk_id: &ChunkId) -> Result<bool> {
        match &self.backend {
            TieredBackend::RamAndSsd(store) => store
                .demote_from_l15(chunk_id)
                .map_err(|e| anyhow::anyhow!("demote_from_l15: {e}")),
            TieredBackend::RamOnly(_) => Ok(false),
        }
    }

    /// Flush all chunks currently in L2 Host RAM down to L3 NVMe SSD (freeing RAM while keeping
    /// 100% crash-durable `.kdn` files on SSD).
    pub fn flush_ram_to_ssd(&self) -> Result<usize> {
        match &self.backend {
            TieredBackend::RamAndSsd(store) => store
                .flush_l15_to_l2()
                .map_err(|e| anyhow::anyhow!("flush_l15_to_l2: {e}")),
            TieredBackend::RamOnly(_) => Ok(0),
        }
    }

    /// Directory entries for `GET /v1/oasp/kv/directory` (`tier: "ram"` or `"ssd"`).
    pub fn directory_entries(&self, model_id: &str, profile_id: &str) -> Vec<KvDirectoryEntry> {
        let snapshot: Vec<TieredChunkMeta> = self.meta.read().unwrap().values().cloned().collect();
        let mut out = Vec::with_capacity(snapshot.len());
        for m in snapshot {
            if !model_id.is_empty() && m.model_id != model_id {
                continue;
            }
            if !profile_id.is_empty() && m.profile_id != profile_id {
                continue;
            }
            let Some(tier) = self.locate(&m.chunk_id) else {
                continue;
            };
            let tier_str = match tier {
                KvTier::L1Device => "hbm",
                KvTier::L15HostRam => "ram",
                KvTier::L2LocalNvme => "ssd",
                KvTier::L3ObjectStore => "object",
            };
            out.push(KvDirectoryEntry {
                chunk_id: m.chunk_id,
                model_id: m.model_id,
                profile_id: m.profile_id,
                prefix_tokens: m.token_start + m.token_count,
                wire_bytes: m.wire_bytes,
                tier: tier_str.to_string(),
                pinned: false,
                last_hit_unix_ms: m.last_hit_unix_ms,
            });
        }
        out.sort_by(|a, b| {
            a.prefix_tokens
                .cmp(&b.prefix_tokens)
                .then(a.chunk_id.cmp(&b.chunk_id))
        });
        out
    }

    /// Build structured `l2_ram_kv` and `l3_ssd_kv` telemetry JSON for `GET /v1/oasp/kv/stats`.
    pub fn stats_json(&self) -> (Value, Value) {
        let spills = self.spills.load(Ordering::Relaxed);
        let auto_spills = self.auto_spills.load(Ordering::Relaxed);
        let spilled_chunks = self.spilled_chunks.load(Ordering::Relaxed);
        let restores = self.restores.load(Ordering::Relaxed);
        let restored_chunks = self.restored_chunks.load(Ordering::Relaxed);
        let restored_ram = self.restored_from_ram_chunks.load(Ordering::Relaxed);
        let restored_ssd = self.restored_from_ssd_chunks.load(Ordering::Relaxed);
        let skipped_ephemeral = self.skipped_ephemeral_chunks.load(Ordering::Relaxed);
        let ram_only_branch = self.ram_only_branch_chunks.load(Ordering::Relaxed);
        let (br_objs, br_bytes, br_hits, _, br_evictions) = self.branch_ram.stats();

        match &self.backend {
            TieredBackend::RamAndSsd(store) => {
                let m = store.metrics();
                let wp = match self.config.write_policy {
                    TierWritePolicy::WriteBack => "write_back",
                    TierWritePolicy::WriteThroughL2 => "write_through",
                    TierWritePolicy::WriteThroughAll => "write_through_all",
                };
                let l2 = json!({
                    "max_bytes": self.config.l2_ram_max_bytes,
                    "stored_chunks": m.l15_objects + br_objs,
                    "stored_bytes": m.l15_bytes + br_bytes,
                    "branch_ram_chunks": br_objs,
                    "branch_ram_bytes": br_bytes,
                    "hits": m.hits_l15 + br_hits,
                    "misses": m.misses,
                    "spills": spills,
                    "auto_spills": auto_spills,
                    "spilled_chunks": spilled_chunks,
                    "skipped_ephemeral_chunks": skipped_ephemeral,
                    "ram_only_branch_chunks": ram_only_branch,
                    "restores": restores,
                    "restored_chunks": restored_chunks,
                    "restored_from_ram_chunks": restored_ram,
                    "evictions": m.evictions_l15 + br_evictions,
                    "demotions_to_ssd": m.demotions_l15_to_l2,
                    "promotions_from_ssd": m.promotions_l2_to_l15,
                    "auto_spill_enabled": self.config.auto_spill,
                });
                let l3 = json!({
                    "enabled": true,
                    "dir": self.config.l3_ssd_dir.as_ref().map(|p| p.display().to_string()),
                    "write_policy": wp,
                    "max_bytes": self.config.l3_ssd_max_bytes,
                    "stored_chunks": m.l2_objects,
                    "stored_bytes": m.l2_bytes,
                    "hits": m.hits_l2,
                    "restored_from_ssd_chunks": restored_ssd,
                    "evictions": m.evictions_l2,
                    "demotions_from_ram": m.demotions_l15_to_l2,
                    "promotions_to_ram": m.promotions_l2_to_l15,
                    "hydrated_on_startup": self.hydrated_on_startup,
                });
                (l2, l3)
            }
            TieredBackend::RamOnly(store) => {
                let (objs, bytes, hits, misses, evictions) = store.stats();
                let l2 = json!({
                    "max_bytes": self.config.l2_ram_max_bytes,
                    "stored_chunks": objs,
                    "stored_bytes": bytes,
                    "hits": hits,
                    "misses": misses,
                    "spills": spills,
                    "auto_spills": auto_spills,
                    "spilled_chunks": spilled_chunks,
                    "restores": restores,
                    "restored_chunks": restored_chunks,
                    "restored_from_ram_chunks": restored_ram,
                    "evictions": evictions,
                    "demotions_to_ssd": 0,
                    "promotions_from_ssd": 0,
                    "auto_spill_enabled": self.config.auto_spill,
                });
                let l3 = json!({
                    "enabled": false,
                    "dir": Value::Null,
                    "write_policy": "disabled",
                    "max_bytes": Value::Null,
                    "stored_chunks": 0,
                    "stored_bytes": 0,
                    "hits": 0,
                    "restored_from_ssd_chunks": 0,
                    "evictions": 0,
                    "demotions_from_ram": 0,
                    "promotions_to_ram": 0,
                    "hydrated_on_startup": 0,
                });
                (l2, l3)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kdn_bridge::make_synthetic_dsv41_chunk;
    use lmkdn::addressing::PrefixChainHasher;
    use lmkdn::dsv41::{decode_dsv41_chunk, DSV41_INDEXER_DIM};
    use uuid::Uuid;

    fn temp_ssd_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsv41_tiered_test_{tag}_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bf16_lossless_frame_roundtrip_is_bit_exact_with_lmkdn_decode() {
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, 256).unwrap();
        let toks: Vec<i32> = (0..256).collect();
        let cid = hasher.hash_all_full_blocks(&toks)[0];
        let query = vec![0.35f32; DSV41_INDEXER_DIM];
        let host = make_synthetic_dsv41_chunk(cid, "dsv41", 0, 256, &query, 19, true).unwrap();

        let frame = encode_dsv41_chunk_bf16_lossless(&host).unwrap();
        assert!(!frame.swa_elided);
        let wire = frame.to_bytes().unwrap();
        let parsed = KdnChunkFrame::from_bytes(&wire).unwrap();
        let decoded = decode_dsv41_chunk(&parsed).unwrap();
        assert!(!decoded.swa_elided);
        assert_eq!(decoded.host.long_kv, host.long_kv);
        assert_eq!(decoded.host.indexer_keys, host.indexer_keys);
        assert_eq!(decoded.host.swa_window, host.swa_window);
        assert!(decoded
            .wire_dtypes
            .iter()
            .all(|&(_, _, dt)| dt == WireDType::Bf16));
    }

    #[test]
    fn tiered_cache_ram_lru_demotes_to_ssd_and_persists_across_restart() {
        let ssd_dir = temp_ssd_dir("demote_restart");
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, 256).unwrap();
        let toks: Vec<i32> = (0..768).collect();
        let cids = hasher.hash_all_full_blocks(&toks);
        let query = vec![0.4f32; DSV41_INDEXER_DIM];

        let mut frames = Vec::new();
        for (i, &cid) in cids.iter().enumerate() {
            let chunk = make_synthetic_dsv41_chunk(
                cid,
                "dsv41",
                i * 256,
                256,
                &query,
                7 + i,
                i == 2, // SWA window only on trailing chunk!
            )
            .unwrap();
            frames.push(encode_dsv41_chunk_bf16_lossless(&chunk).unwrap());
        }
        let sz0 = frames[0].to_bytes().unwrap().len();
        let sz1 = frames[1].to_bytes().unwrap().len();

        // Cap L2 RAM so ONLY 2 non-SWA chunks fit -> putting chunk 2 (with SWA) or 3rd chunk forces
        // LRU demotion of chunk 0 to L3 NVMe SSD!
        let cfg = LocalTieredKvConfig {
            l2_ram_max_bytes: sz0 + sz1 + 1024,
            l3_ssd_dir: Some(ssd_dir.clone()),
            l3_ssd_max_bytes: Some(128 * 1024 * 1024),
            write_policy: TierWritePolicy::WriteBack,
            auto_spill: true,
            auto_spill_min_tokens: 256,
        };
        {
            let cache = LocalTieredKvCache::open(cfg.clone()).unwrap();
            cache.put_frame(&frames[0]).unwrap();
            cache.put_frame(&frames[1]).unwrap();
            assert_eq!(cache.locate(&cids[0]), Some(KvTier::L15HostRam));
            assert_eq!(cache.locate(&cids[1]), Some(KvTier::L15HostRam));

            // Explicitly demote chunk 0 -> SSD, then flush all remaining chunks -> SSD
            assert!(cache.demote_ram_to_ssd(&cids[0]).unwrap());
            assert_eq!(cache.locate(&cids[0]), Some(KvTier::L2LocalNvme));
            assert_eq!(cache.locate(&cids[1]), Some(KvTier::L15HostRam));

            // Directory must show chunk 0 as "ssd" and chunk 1 as "ram"!
            let dir = cache.directory_entries("dsv41", DSV41_PROFILE_ID);
            assert_eq!(dir.len(), 2);
            assert_eq!(dir[0].tier, "ssd");
            assert_eq!(dir[1].tier, "ram");

            // Reading chunk 0 promotes it back from SSD -> RAM!
            let (got0, src_tier) = cache.get_frame(&cids[0]).unwrap().unwrap();
            assert_eq!(src_tier, KvTier::L2LocalNvme);
            assert_eq!(got0, frames[0]);
            assert_eq!(cache.locate(&cids[0]), Some(KvTier::L15HostRam));

            // Put chunk 2 (with SWA, larger than RAM cap -> goes straight to SSD!) and flush RAM -> SSD
            cache.put_frame(&frames[2]).unwrap();
            let flushed = cache.flush_ram_to_ssd().unwrap();
            assert!(flushed >= 1);
            assert_eq!(cache.locate(&cids[2]), Some(KvTier::L2LocalNvme));
        }

        // Write a stray .kdn.tmp file to verify startup cleans crashed temp files cleanly
        std::fs::write(ssd_dir.join("deadbeef.kdn.tmp.99999"), b"partial").unwrap();

        // Simulate FULL SERVER RESTART by opening a brand-new LocalTieredKvCache on the same SSD dir!
        let cfg_reopen = LocalTieredKvConfig {
            l2_ram_max_bytes: 64 * 1024 * 1024,
            l3_ssd_dir: Some(ssd_dir.clone()),
            l3_ssd_max_bytes: Some(128 * 1024 * 1024),
            write_policy: TierWritePolicy::WriteThroughL2,
            auto_spill: true,
            auto_spill_min_tokens: 256,
        };
        let reopened = LocalTieredKvCache::open(cfg_reopen).unwrap();
        assert_eq!(reopened.hydrated_on_startup(), 3);
        assert!(!ssd_dir.join("deadbeef.kdn.tmp.99999").exists());

        // Immediately after restart, ALL 3 chunks appear in directory with tier="ssd" and exact has_swa!
        let dir2 = reopened.directory_entries("dsv41", DSV41_PROFILE_ID);
        assert_eq!(dir2.len(), 3);
        assert!(dir2.iter().all(|e| e.tier == "ssd"));
        assert!(!reopened.lookup_meta(&cids[0]).unwrap().1.has_swa);
        assert!(!reopened.lookup_meta(&cids[1]).unwrap().1.has_swa);
        assert!(reopened.lookup_meta(&cids[2]).unwrap().1.has_swa);

        // Fetch chunk 2 -> bit-exact match AND promoted from SSD -> RAM!
        let (got2, tier2) = reopened.get_frame(&cids[2]).unwrap().unwrap();
        assert_eq!(tier2, KvTier::L2LocalNvme);
        assert_eq!(got2, frames[2]);
        assert_eq!(reopened.locate(&cids[2]), Some(KvTier::L15HostRam));

        let _ = std::fs::remove_dir_all(&ssd_dir);
    }

    #[test]
    fn semantic_directives_skip_ephemeral_keep_branch_ram_only_and_parallel_fetch_ssd() {
        let ssd_dir = std::env::temp_dir().join(format!(
            "dsv41_sem_tier_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&ssd_dir);
        let cfg = LocalTieredKvConfig {
            l2_ram_max_bytes: 64 * 1024 * 1024,
            l3_ssd_dir: Some(ssd_dir.clone()),
            l3_ssd_max_bytes: Some(128 * 1024 * 1024),
            write_policy: TierWritePolicy::WriteThroughL2,
            auto_spill: true,
            auto_spill_min_tokens: 256,
        };
        let cache = LocalTieredKvCache::open(cfg).unwrap();
        let mut frames = Vec::new();
        let mut cids = Vec::new();
        let query = vec![0.4f32; DSV41_INDEXER_DIM];
        for i in 0..5usize {
            let mut cid_bytes = [0u8; 32];
            cid_bytes[0] = (i + 10) as u8;
            cid_bytes[1] = 0x55;
            let cid = ChunkId(cid_bytes);
            let host = make_synthetic_dsv41_chunk(
                cid,
                "dsv41",
                i * 256,
                256,
                &query,
                7 + i,
                i == 3,
            )
            .unwrap();
            frames.push(encode_dsv41_chunk_bf16_lossless(&host).unwrap());
            cids.push(cid);
        }
        // Chunks 0..3 -> immutable_prefix (RamAndSsd), chunk 3 -> branch_point (RamOnly), chunk 4 -> ephemeral (SkipSpill)
        for i in 0..3 {
            assert!(cache.put_frame_with_directive(&frames[i], SpillTierDirective::RamAndSsd).unwrap() > 0);
        }
        assert!(cache.put_frame_with_directive(&frames[3], SpillTierDirective::RamOnly).unwrap() > 0);
        assert_eq!(cache.put_frame_with_directive(&frames[4], SpillTierDirective::SkipSpill).unwrap(), 0);

        // Verify chunk 3 is in RAM ONLY (no .kdn file on SSD!) and chunk 4 is NOT stored anywhere!
        assert_eq!(cache.locate(&cids[3]), Some(KvTier::L15HostRam));
        assert!(!ssd_dir.join(format!("{}.kdn", cids[3].to_hex())).exists());
        assert_eq!(cache.locate(&cids[4]), None);
        assert!(ssd_dir.join(format!("{}.kdn", cids[0].to_hex())).exists());

        // Flush L2 RAM -> SSD so chunks 0..3 are on SSD only, while chunk 3 remains in branch_ram!
        let _ = cache.flush_ram_to_ssd().unwrap();
        let (got, from_ram, from_ssd) = cache.get_frames_parallel(&cids[0..4]).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(from_ssd, 3);
        assert_eq!(from_ram, 1);
        for i in 0..4 {
            assert_eq!(got[i], frames[i]);
        }
        let _ = std::fs::remove_dir_all(&ssd_dir);
    }
}
