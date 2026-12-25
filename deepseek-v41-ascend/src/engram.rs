use crate::config::TextConfig;
use crate::safetensors::MmapShard;
use anyhow::{bail, Context, Result};
use half::bf16;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use tokenizers::normalizers::{
    Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC,
};
use tokenizers::Normalizer;

pub const ENGRAM_DEPTH: usize = 3; // 2-gram, 3-gram, 4-gram
pub const ENGRAM_HEADS: usize = 8;
pub const ENGRAM_ROWS_PER_TOK: usize = ENGRAM_DEPTH * ENGRAM_HEADS; // 24
pub const ENGRAM_HEAD_DIM: usize = 256;
pub const ENGRAM_OUT_DIM: usize = ENGRAM_ROWS_PER_TOK * ENGRAM_HEAD_DIM; // 6144
pub const ENGRAM_SCALE_GROUP: usize = 32; // 256 / 32 = 8 scales per row

/// Exact DeepSeek-V4.1-Flash hash multipliers for engram_layer_ids = [1, 14]
/// (compressed_vocab_size = 99092, np.random.default_rng(10007 * layer_id)).
const DSV41_LAYER1_MULTS: [i64; 4] = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
];
const DSV41_LAYER14_MULTS: [i64; 4] = [
    67716810739261,
    51510806800915,
    30921347202721,
    82619226485591,
];

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut r = 0u32;
    while d % 2 == 0 {
        d /= 2;
        r += 1;
    }
    let mod_pow = |mut base: u128, mut exp: u64, m: u128| -> u128 {
        let mut res = 1u128;
        base %= m;
        while exp > 0 {
            if exp & 1 == 1 {
                res = (res * base) % m;
            }
            base = (base * base) % m;
            exp >>= 1;
        }
        res
    };
    'witness: for a in [2u128, 7, 61] {
        if a >= n as u128 {
            continue;
        }
        let mut x = mod_pow(a, d, n as u128);
        if x == 1 || x == (n - 1) as u128 {
            continue;
        }
        for _ in 0..r - 1 {
            x = (x * x) % (n as u128);
            if x == (n - 1) as u128 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

fn find_next_prime(start: u64, seen: &HashSet<u64>) -> u64 {
    let mut c = start + 1;
    while !is_prime(c) || seen.contains(&c) {
        c += 1;
    }
    c
}

/// Pure-Rust Engram N-gram Hasher matching `vllm/models/deepseek_v41/common/engram.py` bit-for-bit.
pub struct EngramHasher {
    pub token_map: Vec<i32>,
    pub compressed_vocab_size: usize,
    pub primes: [[i64; ENGRAM_ROWS_PER_TOK]; 2],
    pub offsets: [[i64; ENGRAM_ROWS_PER_TOK]; 2],
    pub multipliers: [[i64; ENGRAM_DEPTH + 1]; 2],
    pub pad_id: i64,
    pub image_token_id: i32,
    pub image_pad_token_id: i32,
}

impl EngramHasher {
    pub fn build(model_dir: impl AsRef<Path>, tc: &TextConfig, image_token_id: i32) -> Result<Self> {
        let tok_path = model_dir.as_ref().join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed loading {}: {e}", tok_path.display()))?;

        // Build exact NFKC -> NFD -> StripAccents -> Lowercase -> Replacews -> sentinel -> Strip -> restore normalizer
        let sentinel = "\u{e000}";
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::NFKC(NFKC),
            NormalizerWrapper::NFD(NFD),
            NormalizerWrapper::StripAccents(StripAccents),
            NormalizerWrapper::Lowercase(Lowercase),
            NormalizerWrapper::Replace(
                Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                    r"[ \t\r\n]+".to_string(),
                ), " ")
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            ),
            NormalizerWrapper::Replace(
                Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                    r"^ $".to_string(),
                ), sentinel)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            ),
            NormalizerWrapper::from(Strip::new(true, true)),
            NormalizerWrapper::Replace(
                Replace::new(sentinel, " ").map_err(|e| anyhow::anyhow!("{e}"))?,
            ),
        ]);

        let vocab_len = tokenizer.get_vocab_size(true);
        let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(tc.engram_compressed_vocab_size + 1024);
        let mut token_map = vec![0i32; vocab_len.max(tc.vocab_size)];

        for tid in 0..vocab_len {
            let text = tokenizer
                .decode(&[tid as u32], false)
                .unwrap_or_default();
            let key = if text.contains('\u{fffd}') {
                tokenizer
                    .id_to_token(tid as u32)
                    .unwrap_or_else(|| text.clone())
            } else {
                let mut ns = tokenizers::NormalizedString::from(text.as_str());
                let _ = normalizer.normalize(&mut ns);
                let norm = ns.get().to_string();
                if norm.is_empty() {
                    text
                } else {
                    norm
                }
            };
            let next_id = key_to_new.len() as i32;
            let mapped = *key_to_new.entry(key).or_insert(next_id);
            token_map[tid] = mapped;
        }
        let compressed_vocab_size = key_to_new.len();

        // Compute exact primes & cumulative offsets for layers [1, 14]
        let mut primes = [[0i64; ENGRAM_ROWS_PER_TOK]; 2];
        let mut offsets = [[0i64; ENGRAM_ROWS_PER_TOK]; 2];
        let mut seen: HashSet<u64> = HashSet::new();
        for slot in 0..2 {
            let mut off = 0i64;
            for order in 0..ENGRAM_DEPTH {
                let mut current = (tc.engram_vocab_size - 1) as u64;
                for head in 0..ENGRAM_HEADS {
                    current = find_next_prime(current, &seen);
                    seen.insert(current);
                    let col = order * ENGRAM_HEADS + head;
                    primes[slot][col] = current as i64;
                    offsets[slot][col] = off;
                    off += current as i64;
                }
            }
        }

        let pad_id = token_map
            .get(tc.engram_pad_token_id as usize)
            .copied()
            .unwrap_or(tc.engram_pad_token_id as i32) as i64;

        Ok(Self {
            token_map,
            compressed_vocab_size,
            primes,
            offsets,
            multipliers: [DSV41_LAYER1_MULTS, DSV41_LAYER14_MULTS],
            pad_id,
            image_token_id,
            image_pad_token_id: image_token_id + 1,
        })
    }

    #[inline]
    pub fn compress_token(&self, token_id: i32) -> i64 {
        if token_id < 0
            || token_id == self.image_token_id
            || token_id == self.image_pad_token_id
        {
            -1
        } else {
            self.token_map
                .get(token_id as usize)
                .copied()
                .unwrap_or(0) as i64
        }
    }

    /// Hash one token at `(current_compressed, lookback_3_oldest_first)` for `slot` (`0` = layer 1, `1` = layer 14).
    /// Writes 24 row indices into `out_rows`.
    #[inline]
    pub fn hash_one(&self, slot: usize, cur: i64, lookback: [i64; 3], out_rows: &mut [usize; ENGRAM_ROWS_PER_TOK]) {
        let m = &self.multipliers[slot];
        let src = [cur, lookback[2], lookback[1], lookback[0]];
        let mut blocked = false;
        let mut prod = [0i64; 4];
        for shift in 0..4 {
            let s = src[shift];
            if s == -1 {
                blocked = true;
            }
            let val = if blocked { self.pad_id } else { s };
            prod[shift] = val.wrapping_mul(m[shift]);
        }
        let mut rolling = prod[0];
        let ps = &self.primes[slot];
        let os = &self.offsets[slot];
        for shift in 1..=ENGRAM_DEPTH {
            rolling ^= prod[shift];
            let base = (shift - 1) * ENGRAM_HEADS;
            for h in 0..ENGRAM_HEADS {
                let col = base + h;
                let row = rolling.rem_euclid(ps[col]) + os[col];
                out_rows[col] = row as usize;
            }
        }
    }
}

/// Zero-copy shared host-RAM Engram tables (both layers 1 & 14 mmapped once and shared across all 8 NPU threads).
/// Supports BOTH `1017-w4a8` (`I8` + `E8M0`) AND native `1214` (`F8_E4M3` + `E8M0`) checkpoints!
pub struct EngramTables {
    _shards: [Arc<MmapShard>; 2],
    /// Raw byte slices into mmap for `layers.{1,14}.engram.embed.weight` (`[num_rows, 256]` i8 or f8_e4m3)
    weight_ptrs: [(*const u8, usize); 2],
    /// Raw byte slices into mmap for `layers.{1,14}.engram.embed.scale` (`[num_rows, 8]` E8M0 u8)
    scale_ptrs: [(*const u8, usize); 2],
    /// True for native `1214` (`F8_E4M3`), false for `1017-w4a8` (`I8`).
    is_fp8: [bool; 2],
    e8m0_lut: [f32; 256],
    fp8_e4m3_lut: [f32; 256],
    /// Block-32 QuaRot rotation matrix (`[32, 32]` f32, or `[160, 32, 32]` if distinct per block)
    pub quarot_block: Vec<f32>,
    pub quarot_uniform: bool,
    /// True when `optional/quarot.safetensors` is absent (e.g. native `1214`), so QuaRot is an exact identity no-op!
    pub quarot_is_identity: bool,
}

unsafe impl Send for EngramTables {}
unsafe impl Sync for EngramTables {}

/// Exact OCP FP8 E4M3FN -> f32 lookup table (`0x7F`/`0xFF` NaN mapped to `0.0`).
pub fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        let val = if exp == 15 && mant == 7 {
            0.0f32
        } else if exp == 0 {
            (mant as f32 / 8.0) * 2.0f32.powi(-6)
        } else {
            (1.0 + mant as f32 / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[b] = sign * val;
    }
    lut
}

fn resolve_engram_shard_paths(root: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let idx_path = if root.join("quant_model_weights.safetensors.index.json").is_file() {
        Some(root.join("quant_model_weights.safetensors.index.json"))
    } else if root.join("model.safetensors.index.json").is_file() {
        Some(root.join("model.safetensors.index.json"))
    } else {
        None
    };
    if let Some(ip) = idx_path {
        let text = std::fs::read_to_string(&ip)
            .with_context(|| format!("Failed reading {}", ip.display()))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("Failed parsing {}", ip.display()))?;
        if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
            if let (Some(f1), Some(f14)) = (
                wm.get("layers.1.engram.embed.weight").and_then(|v| v.as_str()),
                wm.get("layers.14.engram.embed.weight").and_then(|v| v.as_str()),
            ) {
                return Ok((root.join(f1), root.join(f14)));
            }
        }
    }
    Ok((
        root.join("quant_model_weights-engram-1.safetensors"),
        root.join("quant_model_weights-engram-14.safetensors"),
    ))
}

impl EngramTables {
    pub fn open(model_dir: impl AsRef<Path>, hidden_size: usize) -> Result<Self> {
        let root = model_dir.as_ref();
        let (p1, p14) = resolve_engram_shard_paths(root)?;
        let s1 = Arc::new(MmapShard::open(&p1)?);
        let s14 = Arc::new(MmapShard::open(&p14)?);

        let (w1_ptr, w1_rows, sc1_ptr, sc1_rows, fp8_1) = {
            let (w1_m, w1_b) = s1.get_bytes("layers.1.engram.embed.weight")?;
            let (sc1_m, sc1_b) = s1.get_bytes("layers.1.engram.embed.scale")?;
            if w1_m.shape[1] != ENGRAM_HEAD_DIM || sc1_m.shape[1] != ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP {
                bail!("Unexpected engram-1 shape: w={:?} s={:?}", w1_m.shape, sc1_m.shape);
            }
            let is_fp8 = match w1_m.dtype.as_str() {
                "I8" => false,
                "F8_E4M3" => true,
                other => bail!("Unsupported engram-1 embed dtype: {other}"),
            };
            advise_engram_mmap(w1_b);
            advise_engram_mmap(sc1_b);
            (w1_b.as_ptr(), w1_m.shape[0], sc1_b.as_ptr(), sc1_m.shape[0], is_fp8)
        };
        let (w14_ptr, w14_rows, sc14_ptr, sc14_rows, fp8_14) = {
            let (w14_m, w14_b) = s14.get_bytes("layers.14.engram.embed.weight")?;
            let (sc14_m, sc14_b) = s14.get_bytes("layers.14.engram.embed.scale")?;
            if w14_m.shape[1] != ENGRAM_HEAD_DIM || sc14_m.shape[1] != ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP {
                bail!("Unexpected engram-14 shape: w={:?} s={:?}", w14_m.shape, sc14_m.shape);
            }
            let is_fp8 = match w14_m.dtype.as_str() {
                "I8" => false,
                "F8_E4M3" => true,
                other => bail!("Unsupported engram-14 embed dtype: {other}"),
            };
            advise_engram_mmap(w14_b);
            advise_engram_mmap(sc14_b);
            (w14_b.as_ptr(), w14_m.shape[0], sc14_b.as_ptr(), sc14_m.shape[0], is_fp8)
        };

        // Precompute exact OCP E8M0 -> f32 LUT: 2^(e - 127)
        let mut e8m0_lut = [0.0f32; 256];
        for e in 0..255usize {
            e8m0_lut[e] = 2.0f32.powi(e as i32 - 127);
        }
        e8m0_lut[255] = 0.0;
        let fp8_e4m3_lut = build_fp8_e4m3_lut();

        // Load QuaRot global_rotation block32 diagonal from optional/quarot.safetensors (if present)
        let (quarot_block, quarot_uniform, quarot_is_identity) = load_quarot_blocks(root, hidden_size)?;

        Ok(Self {
            _shards: [s1, s14],
            weight_ptrs: [(w1_ptr, w1_rows), (w14_ptr, w14_rows)],
            scale_ptrs: [(sc1_ptr, sc1_rows), (sc14_ptr, sc14_rows)],
            is_fp8: [fp8_1, fp8_14],
            e8m0_lut,
            fp8_e4m3_lut,
            quarot_block,
            quarot_uniform,
            quarot_is_identity,
        })
    }

    /// Borrow the already-mmapped Engram shard (`slot = 0` for layer 1, `slot = 1` for layer 14)
    /// so `weights.rs` can read `engram.{wkv,q_weight,k_weight}` without opening a duplicate 94.5 GiB mmap.
    pub fn shard(&self, slot: usize) -> &MmapShard {
        &self._shards[slot]
    }

    /// Parallel CPU gather + (INT8 | FP8_E4M3) * E8M0 dequant directly into `[num_tokens, 6144]` BF16 buffer!
    /// All 8 NPU worker threads can share this read-only table concurrently with zero lock contention.
    pub fn lookup_batch_bf16(
        &self,
        slot: usize,
        row_indices: &[[usize; ENGRAM_ROWS_PER_TOK]],
        out_bf16: &mut [bf16],
    ) {
        let (w_base, max_rows) = self.weight_ptrs[slot];
        let (s_base, _) = self.scale_ptrs[slot];
        let is_fp8 = self.is_fp8[slot];
        let lut = &self.e8m0_lut;
        let fp8_lut = &self.fp8_e4m3_lut;
        let w_addr = w_base as usize;
        let s_addr = s_base as usize;

        out_bf16
            .par_chunks_exact_mut(ENGRAM_OUT_DIM)
            .zip(row_indices.par_iter())
            .for_each(|(tok_out, rows)| {
                let w_ptr = w_addr as *const u8;
                let s_ptr = s_addr as *const u8;
                let n_heads = rows.len();
                for (h, &row) in rows.iter().enumerate() {
                    // Software prefetch 2 heads ahead (4x 64B cache lines + 8B scale) to hide random DRAM latency
                    if h + 2 < n_heads {
                        let pf_r = rows[h + 2].min(max_rows - 1);
                        unsafe {
                            prefetch_engram_row(w_ptr.add(pf_r * ENGRAM_HEAD_DIM) as *const i8, s_ptr.add(pf_r * 8));
                        }
                    }
                    let r = row.min(max_rows - 1);
                    let dst = &mut tok_out[h * ENGRAM_HEAD_DIM..(h + 1) * ENGRAM_HEAD_DIM];
                    unsafe {
                        let wr = w_ptr.add(r * ENGRAM_HEAD_DIM);
                        let sr = s_ptr.add(r * 8);
                        if is_fp8 {
                            dequant_engram_row_256_fp8(wr, sr, fp8_lut, lut, dst);
                        } else {
                            dequant_engram_row_256(wr as *const i8, sr, lut, dst);
                        }
                    }
                }
            });
    }
}

/// Advise Linux VM for 188.8 GiB random-access Engram mmaps (THP hugepages + random access).
#[cfg(target_os = "linux")]
fn advise_engram_mmap(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }
    let page = 4096usize;
    let addr = slice.as_ptr() as usize;
    let aligned_addr = addr & !(page - 1);
    let len = slice.len() + (addr - aligned_addr);
    unsafe {
        let _ = libc::madvise(aligned_addr as *mut libc::c_void, len, libc::MADV_RANDOM);
        let _ = libc::madvise(aligned_addr as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_engram_mmap(_slice: &[u8]) {}

#[inline(always)]
unsafe fn prefetch_engram_row(wr: *const i8, sr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::asm!(
            "prfm pldl1keep, [{s}]",
            "prfm pldl1keep, [{w}, #0]",
            "prfm pldl1keep, [{w}, #64]",
            "prfm pldl1keep, [{w}, #128]",
            "prfm pldl1keep, [{w}, #192]",
            s = in(reg) sr,
            w = in(reg) wr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (wr, sr);
    }
}

/// Bit-exact ARM64 NEON INT8 + E8M0 -> BF16 dequantization for one 256-element Engram row.
/// Because an i8 has <=7 mantissa bits and E8M0 is an exact power of two (2^(e-127)),
/// the lower 16 mantissa bits of the f32 product are identically zero; shifting right by 16
/// produces bit-exact BF16 with zero rounding error.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dequant_engram_row_256(
    wr: *const i8,
    sr: *const u8,
    lut: &[f32; 256],
    dst: &mut [bf16],
) {
    use core::arch::aarch64::*;
    let dst_u16 = dst.as_mut_ptr() as *mut u16;
    for g in 0..8usize {
        let scale = lut[*sr.add(g) as usize];
        let vscale = vdupq_n_f32(scale);
        let base = g * 32;

        // Unroll 2x 16-lane NEON blocks (= 32 elements per E8M0 scale group)
        for chunk in 0..2usize {
            let off = base + chunk * 16;
            let raw = vld1q_s8(wr.add(off));
            let lo16 = vmovl_s8(vget_low_s8(raw));
            let hi16 = vmovl_s8(vget_high_s8(raw));

            let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vscale);
            let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vscale);
            let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vscale);
            let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vscale);

            let b0 = vmovn_u32(vshrq_n_u32::<16>(vreinterpretq_u32_f32(f0)));
            let b1 = vmovn_u32(vshrq_n_u32::<16>(vreinterpretq_u32_f32(f1)));
            let b2 = vmovn_u32(vshrq_n_u32::<16>(vreinterpretq_u32_f32(f2)));
            let b3 = vmovn_u32(vshrq_n_u32::<16>(vreinterpretq_u32_f32(f3)));

            vst1q_u16(dst_u16.add(off), vcombine_u16(b0, b1));
            vst1q_u16(dst_u16.add(off + 8), vcombine_u16(b2, b3));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dequant_engram_row_256(
    wr: *const i8,
    sr: *const u8,
    lut: &[f32; 256],
    dst: &mut [bf16],
) {
    for g in 0..8usize {
        let scale = lut[*sr.add(g) as usize];
        let base = g * 32;
        for j in 0..32usize {
            let v = (*wr.add(base + j) as f32) * scale;
            dst[base + j] = bf16::from_bits((v.to_bits() >> 16) as u16);
        }
    }
}

/// Bit-exact FP8_E4M3FN + E8M0 -> BF16 dequantization for one 256-element Engram row (`1214` format).
#[inline(always)]
unsafe fn dequant_engram_row_256_fp8(
    wr: *const u8,
    sr: *const u8,
    fp8_lut: &[f32; 256],
    e8m0_lut: &[f32; 256],
    dst: &mut [bf16],
) {
    for g in 0..8usize {
        let scale = *e8m0_lut.get_unchecked(*sr.add(g) as usize);
        let base = g * 32;
        for j in 0..32usize {
            let v = *fp8_lut.get_unchecked(*wr.add(base + j) as usize) * scale;
            *dst.get_unchecked_mut(base + j) = bf16::from_f32(v);
        }
    }
}

fn load_quarot_blocks(model_dir: &Path, hidden_size: usize) -> Result<(Vec<f32>, bool, bool)> {
    let qpath = model_dir.join("optional/quarot.safetensors");
    if !qpath.is_file() {
        // Identity 32x32 (native 1214 has no QuaRot rotation!)
        let mut id = vec![0.0f32; 32 * 32];
        for i in 0..32 {
            id[i * 32 + i] = 1.0;
        }
        return Ok((id, true, true));
    }
    let shard = MmapShard::open(&qpath)
        .with_context(|| format!("Failed opening {}", qpath.display()))?;
    let (meta, bytes) = shard.get_bytes("global_rotation")?;
    if meta.shape != [hidden_size, hidden_size] || meta.dtype != "F32" {
        bail!("Unexpected quarot global_rotation: {:?} {}", meta.shape, meta.dtype);
    }
    let n_blocks = hidden_size / 32;
    let f32s: &[f32] = unsafe {
        std::slice::from_raw_parts(bytes.as_ptr() as *const f32, hidden_size * hidden_size)
    };
    let mut blocks = vec![0.0f32; n_blocks * 32 * 32];
    for b in 0..n_blocks {
        let r0 = b * 32;
        for i in 0..32 {
            let src_row = (r0 + i) * hidden_size + r0;
            let dst_row = b * 1024 + i * 32;
            blocks[dst_row..dst_row + 32].copy_from_slice(&f32s[src_row..src_row + 32]);
        }
    }
    // Check if all 160 diagonal 32x32 blocks are identical (common QuaRot Hadamard block)
    let first = &blocks[0..1024];
    let uniform = (1..n_blocks).all(|b| &blocks[b * 1024..(b + 1) * 1024] == first);
    if uniform {
        Ok((first.to_vec(), true, false))
    } else {
        Ok((blocks, false, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neon_engram_dequant_bit_exact() {
        let mut lut = [0.0f32; 256];
        for e in 0..255usize {
            lut[e] = 2.0f32.powi(e as i32 - 127);
        }
        lut[255] = 0.0;

        let mut weights = [0i8; 256];
        for i in 0..256 {
            weights[i] = (i as u8) as i8;
        }
        for e_base in [0u8, 64, 110, 120, 127, 134, 240, 248] {
            let mut scales = [0u8; 8];
            for g in 0..8 {
                scales[g] = e_base.saturating_add(g as u8);
            }
            let mut dst = [bf16::ZERO; 256];
            unsafe {
                prefetch_engram_row(weights.as_ptr(), scales.as_ptr());
                dequant_engram_row_256(weights.as_ptr(), scales.as_ptr(), &lut, &mut dst);
            }
            for g in 0..8 {
                let sc = lut[scales[g] as usize];
                for j in 0..32 {
                    let idx = g * 32 + j;
                    let expected = bf16::from_f32((weights[idx] as f32) * sc);
                    assert_eq!(
                        dst[idx].to_bits(),
                        expected.to_bits(),
                        "mismatch at e_base={e_base} idx={idx} w={} sc={sc}",
                        weights[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn test_fp8_engram_dequant_exact() {
        let fp8_lut = build_fp8_e4m3_lut();
        assert_eq!(fp8_lut[0x00], 0.0);
        assert_eq!(fp8_lut[0x38], 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(fp8_lut[0xB8], -1.0);
        assert_eq!(fp8_lut[0x7E], 448.0); // max normal E4M3FN
        assert_eq!(fp8_lut[0x7F], 0.0); // NaN safe

        let mut e8m0 = [0.0f32; 256];
        for e in 0..255usize {
            e8m0[e] = 2.0f32.powi(e as i32 - 127);
        }
        let mut weights = [0u8; 256];
        for i in 0..256 {
            weights[i] = i as u8;
        }
        let scales = [110u8, 120, 125, 127, 130, 134, 140, 255];
        let mut dst = [bf16::ZERO; 256];
        unsafe {
            dequant_engram_row_256_fp8(weights.as_ptr(), scales.as_ptr(), &fp8_lut, &e8m0, &mut dst);
        }
        for g in 0..8 {
            let sc = e8m0[scales[g] as usize];
            for j in 0..32 {
                let idx = g * 32 + j;
                let expected = bf16::from_f32(fp8_lut[weights[idx] as usize] * sc);
                assert_eq!(dst[idx].to_bits(), expected.to_bits());
            }
        }
    }
}
