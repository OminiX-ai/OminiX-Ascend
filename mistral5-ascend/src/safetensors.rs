use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorMeta {
    pub fn nbytes(&self) -> usize {
        self.data_end - self.data_start
    }
}

pub struct MmapShard {
    mmap: Mmap,
    pub tensors: HashMap<String, TensorMeta>,
}

impl MmapShard {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p).with_context(|| format!("Failed opening {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed mmap {}", p.display()))?;
        if mmap.len() < 8 {
            bail!("Truncated safetensors file: {}", p.display());
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > mmap.len() {
            bail!("Invalid header_len={header_len} in {}", p.display());
        }
        let hdr_val: serde_json::Value = serde_json::from_slice(&mmap[8..8 + header_len])
            .with_context(|| format!("Invalid JSON header in {}", p.display()))?;
        let obj = hdr_val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("Safetensors header not an object"))?;
        let data_base = 8 + header_len;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
                .unwrap_or_default();
            let offs = v["data_offsets"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Missing data_offsets for {name}"))?;
            let start = data_base + offs[0].as_u64().unwrap() as usize;
            let end = data_base + offs[1].as_u64().unwrap() as usize;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }
        Ok(Self { mmap, tensors })
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor '{name}' not found in shard"))?;
        Ok((m, &self.mmap[m.data_start..m.data_end]))
    }

    pub fn raw_slice(&self, start: usize, end: usize) -> &[u8] {
        &self.mmap[start..end]
    }
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

/// Multi-shard memory-mapped safetensors store (`quant_model_weights.safetensors.index.json`).
/// Thread-safe: all 8 NPU worker threads read their own shards concurrently with zero copies.
pub struct SafeTensorsStore {
    root: PathBuf,
    weight_map: HashMap<String, String>,
    shards: RwLock<HashMap<String, std::sync::Arc<MmapShard>>>,
}

impl SafeTensorsStore {
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self> {
        let root = model_dir.as_ref().to_path_buf();
        let idx_path = if root.join("consolidated.safetensors.index.json").is_file() {
            root.join("consolidated.safetensors.index.json")
        } else if root.join("quant_model_weights.safetensors.index.json").is_file() {
            root.join("quant_model_weights.safetensors.index.json")
        } else {
            root.join("model.safetensors.index.json")
        };
        let text = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("Failed reading {}", idx_path.display()))?;
        let parsed: IndexJson = serde_json::from_str(&text)
            .with_context(|| format!("Failed parsing {}", idx_path.display()))?;
        // Pre-open all non-Engram safetensors shard headers in parallel once (eliminates 192-thread
        // RwLock/JSON stalls AND skips duplicate ~189 GiB Engram mmaps owned by `EngramTables`!).
        let engram_embed_shards: HashSet<&str> = [
            "layers.1.engram.embed.weight",
            "layers.14.engram.embed.weight",
        ]
        .iter()
        .filter_map(|k| parsed.weight_map.get(*k).map(String::as_str))
        .collect();
        let unique_files: Vec<String> = parsed
            .weight_map
            .values()
            .filter(|f| {
                !f.contains("engram-1.safetensors")
                    && !f.contains("engram-14.safetensors")
                    && !engram_embed_shards.contains(f.as_str())
            })
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let opened: Vec<(String, Arc<MmapShard>)> = unique_files
            .into_par_iter()
            .map(|fname| {
                let full = root.join(&fname);
                let shard = Arc::new(MmapShard::open(&full)?);
                Ok((fname, shard))
            })
            .collect::<Result<Vec<_>>>()?;
        let shards_map: HashMap<String, Arc<MmapShard>> = opened.into_iter().collect();
        Ok(Self {
            root,
            weight_map: parsed.weight_map,
            shards: RwLock::new(shards_map),
        })
    }

    /// Grab a lock-free read-only snapshot of all currently opened shards for parallel weight loading.
    pub fn snapshot_shards(&self) -> HashMap<String, Arc<MmapShard>> {
        self.shards.read().unwrap().clone()
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn contains(&self, tensor_name: &str) -> bool {
        self.weight_map.contains_key(tensor_name)
    }

    pub fn shard_file_of(&self, tensor_name: &str) -> Result<&str> {
        self.weight_map
            .get(tensor_name)
            .map(|s| s.as_str())
            .ok_or_else(|| anyhow::anyhow!("Tensor '{tensor_name}' not in safetensors index"))
    }

    pub fn open_shard(&self, filename: &str) -> Result<std::sync::Arc<MmapShard>> {
        if let Some(s) = self.shards.read().unwrap().get(filename) {
            return Ok(std::sync::Arc::clone(s));
        }
        let full = self.root.join(filename);
        let shard = std::sync::Arc::new(MmapShard::open(&full)?);
        let mut w = self.shards.write().unwrap();
        Ok(std::sync::Arc::clone(
            w.entry(filename.to_string()).or_insert(shard),
        ))
    }

    /// Fetch `(meta, owned_bytes_or_callback)` via zero-copy closure without copying the mmap.
    pub fn with_tensor<R>(
        &self,
        tensor_name: &str,
        f: impl FnOnce(&TensorMeta, &[u8]) -> Result<R>,
    ) -> Result<R> {
        let filename = self.shard_file_of(tensor_name)?;
        let shard = self.open_shard(filename)?;
        let (meta, bytes) = shard.get_bytes(tensor_name)?;
        f(meta, bytes)
    }

    /// Drain all opened shard mmaps out of the store so the caller can release them asynchronously
    /// without stalling cold boot on 350 GiB of synchronous Linux `munmap` TLB shootdowns!
    pub fn take_all_shards(&self) -> Vec<Arc<MmapShard>> {
        let mut w = self.shards.write().unwrap();
        w.drain().map(|(_, v)| v).collect()
    }
}
