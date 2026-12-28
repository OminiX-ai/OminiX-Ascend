//! DeepSeek-V4.1 native multimodal vision encoder (`deepseek_v41_vision`) for Huawei Ascend 910B.
//!
//! Pure-Rust + CANN 9.3 ACLNN and 910B2 AIV implementation matching `OminiX-DS4F-MLX` and
//! `deepseek-ai/DeepSeek-V4.1-Flash` (`inference/image_processor.py` & `inference/vision.py`):
//!
//! 1. Pure-Rust image decoding & preprocessing (`image` crate, zero Python / zero system C deps):
//!    - Decodes PNG/JPEG/WebP/GIF/BMP/TIFF from `data:image/...;base64,...`, `file://...`, or raw base64.
//!    - Smart resize (`min_pixels=295936`, `patch_size=14`, `downsample_ratio=3`, `max_image_tokens=1024`),
//!      centered gray `(127, 127, 127)` letterbox pad (`PIL.ImageOps.pad`), normalization
//!      `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`, and CHW `[3, 14, 14]` patch flattening (`588` dims).
//! 2. 32-layer Vision Transformer (`ViT`) executed on Ascend 910B NPU (Device 0):
//!    - `vision.patch_embed.proj` (`[1024, 588]` + bias)
//!    - 2D axial RoPE (`theta=10000`, `rope_dim = head_dim / 2 = 32`: 16 height + 16 width frequencies)
//!    - `blocks.0..31`: `RMSNorm(1e-6)` -> fused `wqkv` (`[3072, 1024]` + bias) -> full bidirectional tiled SDPA
//!      (16 heads x 64, F32 softmax) -> `wo` (`[1024, 1024]` + bias) -> residual -> `RMSNorm(1e-6)` ->
//!      SwiGLU FFN (`w1 [5632, 1024]` split `[gate, up]`, `silu(gate) * up`, `w2 [1024, 2816]`) -> residual.
//!      Supports both `1214` (`vision.blocks.{i}.mlp.w{1,2}.weight`) and `1017` (`vision.blocks.{i}.ffn.w{1,2}.weight`).
//!    - Final `vision.norm` (`RMSNorm(1e-6)`).
//! 3. 3x3 spatial downsample + GELU Aligner + layout sentinels:
//!    - Right-pad `(n_vit_h, n_vit_w)` to multiples of `downsample_ratio=3`, then channel-major 3x3 unfold
//!      `[n_llm_h, n_llm_w, 1024, 3, 3] -> [n_llm_h * n_llm_w, 9216]` (exact match with PyTorch `F.unfold`).
//!    - `aligner.w1` (`[5120, 9216]` + bias) -> exact `aclnnGelu` -> `aligner.w2` (`[5120, 5120]` + bias).
//!    - Sentinel token layout: `[image_start] + ([patch x n_llm_w] + [image_newline]) x n_llm_h + [image_end]`
//!      producing `[n_llm_h * (n_llm_w + 1) + 2, 5120]` BF16 embeddings aligned 1:1 with `image_token_id = 129264`.

mod blocks;

use crate::cann::ffi::ACL_FORMAT_ND;
use crate::cann::{ops, DType, DeviceCtx, Tensor};
use anyhow::{anyhow, bail, Context, Result};
use half::bf16;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

/// Special image placeholder token ID in DeepSeek-V4.1's tokenizer (`<｜deepseek_image｜>`).
pub const IMAGE_TOKEN_ID: i32 = 129264;

/// Special image placeholder token literal in DeepSeek-V4.1's tokenizer.
pub const IMAGE_TOKEN_STR: &str = "<｜deepseek_image｜>";

// =============================================================================
// Pure-Rust SHA-256 (FIPS 180-4, zero extra crate deps)
// =============================================================================

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// =============================================================================
// VisionConfig
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<f64>,
    pub llm_hidden_size: usize,
    pub image_token_id: i32,
    pub norm_eps: f64,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10_000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
            llm_hidden_size: 5120,
            image_token_id: IMAGE_TOKEN_ID,
            norm_eps: 1e-6,
        }
    }
}

impl VisionConfig {
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("vision: cannot read {}", path.display()))?;
        let root: Value = serde_json::from_str(&raw).context("vision: bad config.json")?;
        Self::from_config_json(&root)
    }

    pub fn from_config_json(root: &Value) -> Result<Self> {
        let vc = root
            .get("vision_config")
            .ok_or_else(|| anyhow!("vision: config.json has no vision_config"))?;
        let d = Self::default();
        let u = |k: &str, def: usize| vc.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(def);
        let llm_hidden_size = root
            .pointer("/text_config/hidden_size")
            .or_else(|| root.get("hidden_size"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(d.llm_hidden_size);
        let image_token_id = root
            .get("image_token_id")
            .and_then(Value::as_i64)
            .map(|v| v as i32)
            .unwrap_or(d.image_token_id);
        Ok(Self {
            num_hidden_layers: u("num_hidden_layers", d.num_hidden_layers),
            hidden_size: u("hidden_size", d.hidden_size),
            num_attention_heads: u("num_attention_heads", d.num_attention_heads),
            intermediate_size: u("intermediate_size", d.intermediate_size),
            patch_size: u("patch_size", d.patch_size),
            rope_theta: vc
                .get("rope_theta")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(d.rope_theta),
            downsample_ratio: u("downsample_ratio", d.downsample_ratio),
            max_image_tokens: u("max_image_tokens", d.max_image_tokens),
            min_pixels: u("min_pixels", d.min_pixels),
            max_wh_ratio: vc.get("max_wh_ratio").and_then(Value::as_f64),
            llm_hidden_size,
            image_token_id,
            norm_eps: vc
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(d.norm_eps),
        })
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[inline]
    pub fn rope_dim(&self) -> usize {
        self.head_dim() / 2
    }

    #[inline]
    pub fn patch_in_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn aligner_in_dim(&self) -> usize {
        self.hidden_size * self.downsample_ratio * self.downsample_ratio
    }

    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        2 + 8 * self.num_hidden_layers + 1 + 4 + 3
    }
}

// =============================================================================
// Base64 helpers (RFC 4648 standard + URL-safe tolerant)
// =============================================================================

pub fn encode_base64(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push(LUT[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' => vals.push(b - b'A'),
            b'a'..=b'z' => vals.push(b - b'a' + 26),
            b'0'..=b'9' => vals.push(b - b'0' + 52),
            b'+' | b'-' => vals.push(62),
            b'/' | b'_' => vals.push(63),
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            other => return Err(format!("invalid base64 byte 0x{other:02x}")),
        }
    }
    if vals.len() % 4 == 1 {
        return Err("truncated base64 payload".into());
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6)
            | (vals[i + 3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
        out.push((n & 0xFF) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push(((n >> 16) & 0xFF) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12) | ((vals[i + 2] as u32) << 6);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
    }
    Ok(out)
}

/// Resolves an OpenAI `image_url` string (`data:image/...;base64,...`, `file:///...`, or raw base64) to bytes.
pub fn load_image_bytes(source: &str) -> std::result::Result<Vec<u8>, String> {
    let s = source.trim();
    if s.is_empty() {
        return Err("empty image_url".into());
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("malformed data: URL (missing comma separator)".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(format!("unsupported data: URL encoding {meta:?}; expected ;base64"));
        }
        return decode_base64(payload);
    }
    if let Some(path) = s.strip_prefix("file://") {
        return std::fs::read(path).map_err(|e| format!("cannot read image file {path:?}: {e}"));
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(
            "remote http(s) image_url fetching is disabled; pass a data:image/<fmt>;base64,... URL"
                .into(),
        );
    }
    decode_base64(s)
}

// =============================================================================
// Pure-Rust RGB image decoding + PIL-exact bicubic resize & letterbox pad
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Decodes PNG, JPEG, WebP, GIF, BMP, or TIFF bytes into top-down RGB8 pixels.
/// Transparent pixels are alpha-composited over a white `(255, 255, 255)` background
/// matching `OminiX-DS4F-MLX` CoreGraphics decoding.
pub fn decode_image_rgb(bytes: &[u8]) -> std::result::Result<RgbImage, String> {
    if bytes.is_empty() {
        return Err("empty image buffer".into());
    }
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image bytes: {e}"))?;
    let w = dyn_img.width() as usize;
    let h = dyn_img.height() as usize;
    if w == 0 || h == 0 || w > 32_768 || h > 32_768 {
        return Err(format!("invalid decoded image dimensions {w}x{h}"));
    }
    let rgba = dyn_img.to_rgba8();
    let mut pixels = Vec::with_capacity(w * h * 3);
    for px in rgba.as_raw().chunks_exact(4) {
        let a = px[3] as u32;
        if a == 255 {
            pixels.push(px[0]);
            pixels.push(px[1]);
            pixels.push(px[2]);
        } else if a == 0 {
            pixels.push(255);
            pixels.push(255);
            pixels.push(255);
        } else {
            let inv = 255 - a;
            pixels.push(((px[0] as u32 * a + 255 * inv + 127) / 255) as u8);
            pixels.push(((px[1] as u32 * a + 255 * inv + 127) / 255) as u8);
            pixels.push(((px[2] as u32 * a + 255 * inv + 127) / 255) as u8);
        }
    }
    Ok(RgbImage { width: w, height: h, pixels })
}

#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
pub fn llm_grid(best_height: usize, best_width: usize, patch_size: usize, downsample_ratio: usize) -> (usize, usize) {
    let n_vit_h = best_height / patch_size;
    let n_vit_w = best_width / patch_size;
    (
        (n_vit_h + downsample_ratio - 1) / downsample_ratio,
        (n_vit_w + downsample_ratio - 1) / downsample_ratio,
    )
}

pub fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token.saturating_sub(2)) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        let rows = ((max_n_token.saturating_sub(2)) / 2).max(1);
        return (rows * cell, cell);
    }
    if max_h_float < 1.0 {
        let cols = max_n_token.saturating_sub(3).max(1);
        return (cell, cols * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let best_width = (((width as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    let best_height = (((height as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    (best_height, best_width)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGridPlan {
    pub best_height: usize,
    pub best_width: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub num_tokens: usize,
}

pub fn plan_image_grid(width: usize, height: usize, cfg: &VisionConfig) -> std::result::Result<ImageGridPlan, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid image size {width}x{height}"));
    }
    let (mut w, mut h) = (width, height);
    if cfg.min_pixels > 0 && (w as u128) * (h as u128) < (cfg.min_pixels as u128) {
        let ratio = (cfg.min_pixels as f64 / ((w as f64) * (h as f64))).sqrt();
        w = ((w as f64) * ratio).floor().max(1.0) as usize;
        h = ((h as f64) * ratio).floor().max(1.0) as usize;
    }
    let p = cfg.patch_size;
    let ds = cfg.downsample_ratio;
    let mut best_width = ((w + p - 1) / p).max(1) * p;
    let mut best_height = ((h + p - 1) / p).max(1) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width, p, ds);
    if num_image_tokens(n_llm_h, n_llm_w) > cfg.max_image_tokens {
        let (sh, sw) = solve_resize_ratio(h, w, p, ds, cfg.max_image_tokens);
        best_height = sh.max(p);
        best_width = sw.max(p);
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, p, ds);
    }
    let num_tokens = num_image_tokens(n_llm_h, n_llm_w);
    if num_tokens > cfg.max_image_tokens {
        return Err(format!(
            "planned image tokens {num_tokens} exceed max_image_tokens {}",
            cfg.max_image_tokens
        ));
    }
    Ok(ImageGridPlan {
        best_height,
        best_width,
        n_vit_h: best_height / p,
        n_vit_w: best_width / p,
        n_llm_h,
        n_llm_w,
        num_tokens,
    })
}

#[inline]
fn bicubic_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn parallel_preprocess() -> bool {
    std::env::var_os("DSV41_VISION_CPU_SERIAL").is_none() && rayon::current_num_threads() > 1
}

fn image_rows<T: Send>(
    data: &mut [T],
    stride: usize,
    min_rows: usize,
    apply: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    if !parallel_preprocess() || data.len() / stride < 2 * min_rows {
        for (index, row) in data.chunks_mut(stride).enumerate() {
            apply(index, row);
        }
    } else {
        data.par_chunks_mut(stride)
            .with_min_len(min_rows)
            .enumerate()
            .for_each(|(index, row)| apply(index, row));
    }
}

pub fn resize_bicubic(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let mut tmp = vec![0.0f32; dst_w * src.height * 3];
    let x_scale = (src.width as f64) / (dst_w as f64);
    let x_support = 2.0 * x_scale.max(1.0);
    let x_inv_filter = 1.0 / x_scale.max(1.0);
    let mut x_taps: Vec<(usize, Vec<(usize, f64)>)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * x_scale;
        let left = ((center - x_support).floor() as isize).max(0) as usize;
        let right = ((center + x_support).ceil() as isize).min(src.width as isize) as usize;
        let mut ws = Vec::with_capacity(right.saturating_sub(left));
        let mut sum = 0.0;
        for sx in left..right {
            let w = bicubic_weight((sx as f64 + 0.5 - center) * x_inv_filter);
            if w != 0.0 {
                ws.push((sx, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        } else {
            let sx = ((center.floor() as isize).clamp(0, src.width as isize - 1)) as usize;
            ws.push((sx, 1.0));
        }
        x_taps.push((dx, ws));
    }
    // Keep tap accumulation serial within a pixel. Disjoint rows
    // can reuse the engine's Rayon pool without a reduction or a lock.
    image_rows(&mut tmp, (dst_w * 3).max(1), 16, |y, line| {
        let src_row = y * src.width * 3;
        for (dx, ws) in &x_taps {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for &(sx, w) in ws {
                let p = src_row + sx * 3;
                r += (src.pixels[p] as f64) * w;
                g += (src.pixels[p + 1] as f64) * w;
                b += (src.pixels[p + 2] as f64) * w;
            }
            let o = dx * 3;
            line[o] = r as f32;
            line[o + 1] = g as f32;
            line[o + 2] = b as f32;
        }
    });

    let mut pixels = vec![0u8; dst_w * dst_h * 3];
    let y_scale = (src.height as f64) / (dst_h as f64);
    let y_support = 2.0 * y_scale.max(1.0);
    let y_inv_filter = 1.0 / y_scale.max(1.0);
    image_rows(&mut pixels, (dst_w * 3).max(1), 16, |dy, line| {
        let center = (dy as f64 + 0.5) * y_scale;
        let top = ((center - y_support).floor() as isize).max(0) as usize;
        let bottom = ((center + y_support).ceil() as isize).min(src.height as isize) as usize;
        let mut ws = Vec::with_capacity(bottom.saturating_sub(top));
        let mut sum = 0.0;
        for sy in top..bottom {
            let w = bicubic_weight((sy as f64 + 0.5 - center) * y_inv_filter);
            if w != 0.0 {
                ws.push((sy, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        } else {
            let sy = ((center.floor() as isize).clamp(0, src.height as isize - 1)) as usize;
            ws.push((sy, 1.0));
        }
        for dx in 0..dst_w {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for &(sy, w) in &ws {
                let p = (sy * dst_w + dx) * 3;
                r += (tmp[p] as f64) * w;
                g += (tmp[p + 1] as f64) * w;
                b += (tmp[p + 2] as f64) * w;
            }
            let o = dx * 3;
            line[o] = r.round().clamp(0.0, 255.0) as u8;
            line[o + 1] = g.round().clamp(0.0, 255.0) as u8;
            line[o + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    });
    RgbImage { width: dst_w, height: dst_h, pixels }
}

pub fn pad_image_centered(src: &RgbImage, dst_w: usize, dst_h: usize, fill: [u8; 3]) -> RgbImage {
    let scale = (dst_w as f64 / src.width as f64).min(dst_h as f64 / src.height as f64);
    let new_w = ((src.width as f64 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src.height as f64 * scale).round() as usize).clamp(1, dst_h);
    let resized = resize_bicubic(src, new_w, new_h);
    if new_w == dst_w && new_h == dst_h {
        return resized;
    }
    let mut pixels = vec![0u8; dst_w * dst_h * 3];
    for px in pixels.chunks_exact_mut(3) {
        px.copy_from_slice(&fill);
    }
    let x0 = (dst_w - new_w) / 2;
    let y0 = (dst_h - new_h) / 2;
    for y in 0..new_h {
        let s_off = y * new_w * 3;
        let d_off = ((y0 + y) * dst_w + x0) * 3;
        pixels[d_off..d_off + new_w * 3].copy_from_slice(&resized.pixels[s_off..s_off + new_w * 3]);
    }
    RgbImage { width: dst_w, height: dst_h, pixels }
}

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Flattened patches `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]` in CHW patch order,
    /// normalized with `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]` (range `[-1.0, 1.0]`).
    pub patches: Vec<f32>,
    pub plan: ImageGridPlan,
    pub sha256: [u8; 32],
}

pub fn preprocess_rgb(
    img: &RgbImage,
    sha256: [u8; 32],
    cfg: &VisionConfig,
) -> std::result::Result<PreprocessedImage, String> {
    let plan = plan_image_grid(img.width, img.height, cfg)?;
    let canvas = if cfg
        .max_wh_ratio
        .is_some_and(|r| (img.width as f64) >= r * (img.height as f64))
    {
        resize_bicubic(img, plan.best_width, plan.best_height)
    } else {
        pad_image_centered(img, plan.best_width, plan.best_height, [127, 127, 127])
    };
    let p = cfg.patch_size;
    let pp = p * p;
    let patch_dim = 3 * pp;
    let n_patches = plan.n_vit_h * plan.n_vit_w;
    let mut patches = vec![0.0f32; n_patches * patch_dim];
    const SCALE: f32 = 2.0 / 255.0;
    image_rows(&mut patches, plan.n_vit_w * patch_dim, 2, |gy, row| {
        for gx in 0..plan.n_vit_w {
            let patch_base = gx * patch_dim;
            for py in 0..p {
                let sy = gy * p + py;
                let row_off = sy * canvas.width;
                for px in 0..p {
                    let sx = gx * p + px;
                    let rgb_off = (row_off + sx) * 3;
                    let spatial = py * p + px;
                    row[patch_base + spatial] = (canvas.pixels[rgb_off] as f32) * SCALE - 1.0;
                    row[patch_base + pp + spatial] = (canvas.pixels[rgb_off + 1] as f32) * SCALE - 1.0;
                    row[patch_base + 2 * pp + spatial] = (canvas.pixels[rgb_off + 2] as f32) * SCALE - 1.0;
                }
            }
        }
    });
    Ok(PreprocessedImage { patches, plan, sha256 })
}

pub fn preprocess_image_bytes(bytes: &[u8], cfg: &VisionConfig) -> std::result::Result<PreprocessedImage, String> {
    let sha = sha256_bytes(bytes);
    let rgb = decode_image_rgb(bytes)?;
    preprocess_rgb(&rgb, sha, cfg)
}

pub fn preprocess_image_source(source: &str, cfg: &VisionConfig) -> std::result::Result<PreprocessedImage, String> {
    let bytes = load_image_bytes(source)?;
    preprocess_image_bytes(&bytes, cfg)
}

// =============================================================================
// Precomputed BF16 Vision Embeddings + LRU Cache + Token Expansion
// =============================================================================

/// Packed BF16 vision embeddings `[rows, dim]` stored as `Vec<u16>` (exact `rows * dim` BF16 bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionEmbeds {
    pub rows: usize,
    pub dim: usize,
    pub bf16_u16: Vec<u16>,
}

impl VisionEmbeds {
    pub fn concat(parts: &[&Self]) -> std::result::Result<Self, String> {
        let Some(first) = parts.first() else {
            return Err("cannot concat empty vision embeds".into());
        };
        let dim = first.dim;
        let mut rows = 0usize;
        let mut total = 0usize;
        for p in parts {
            if p.dim != dim {
                return Err(format!("vision embedding dim mismatch: {} vs {dim}", p.dim));
            }
            rows += p.rows;
            total += p.bf16_u16.len();
        }
        let mut bf16_u16 = Vec::with_capacity(total);
        for p in parts {
            bf16_u16.extend_from_slice(&p.bf16_u16);
        }
        Ok(Self { rows, dim, bf16_u16 })
    }

    #[inline]
    pub fn row_slice(&self, row: usize) -> &[u16] {
        let lo = row * self.dim;
        &self.bf16_u16[lo..lo + self.dim]
    }
}

#[derive(Clone, Debug)]
pub struct CachedImage {
    pub sha256: [u8; 32],
    pub num_tokens: usize,
    pub embeds: VisionEmbeds,
}

/// Bounded LRU cache of encoded `CachedImage` entries keyed by image SHA-256 digest.
pub struct VisionCache {
    cap: usize,
    map: HashMap<[u8; 32], Arc<CachedImage>>,
    order: VecDeque<[u8; 32]>,
}

impl VisionCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn get(&mut self, sha: &[u8; 32]) -> Option<Arc<CachedImage>> {
        let v = self.map.get(sha).cloned()?;
        if let Some(pos) = self.order.iter().position(|k| k == sha) {
            self.order.remove(pos);
        }
        self.order.push_back(*sha);
        Some(v)
    }

    pub fn insert(&mut self, img: Arc<CachedImage>) {
        let sha = img.sha256;
        if self.map.contains_key(&sha) {
            if let Some(pos) = self.order.iter().position(|k| k == &sha) {
                self.order.remove(pos);
            }
            self.order.push_back(sha);
            self.map.insert(sha, img);
            return;
        }
        while self.map.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(sha);
        self.map.insert(sha, img);
    }
}

/// Deterministic negative cache-key sentinel token ID derived from an image's SHA-256 and row index.
/// Guaranteed `< 0` (disjoint from all valid vocab IDs `0..131072`) so `PrefixBlockManager`'s
/// 256-token APC hashing NEVER aliases two distinct images of the same resolution while preserving
/// 100% APC hits when the same image reappears across multi-turn agent requests!
#[inline]
pub fn vision_cache_sentinel(sha256: &[u8; 32], row_idx: usize) -> i32 {
    let w0 = u32::from_le_bytes([sha256[0], sha256[1], sha256[2], sha256[3]]);
    let w1 = u32::from_le_bytes([sha256[4], sha256[5], sha256[6], sha256[7]]);
    let mut x = (w0 as u64) ^ ((w1 as u64) << 32) ^ ((row_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    let mag = ((x as u32) & 0x7FFF_FFFF).max(1);
    -(mag as i32)
}

/// Expands every single `image_token_id` placeholder in `raw_ids` into `img.num_tokens` copies
/// of `image_token_id`, builds collision-free `cache_ids` with image SHA-256 sentinels, and
/// concatenates all image embeddings in exact placeholder order.
pub fn expand_image_tokens(
    raw_ids: &[i32],
    images: &[Arc<CachedImage>],
    image_token_id: i32,
) -> std::result::Result<(Vec<i32>, Vec<i32>, VisionEmbeds), String> {
    let placeholders = raw_ids.iter().filter(|&&id| id == image_token_id).count();
    if placeholders != images.len() {
        return Err(format!(
            "multimodal placeholder mismatch: found {placeholders} image tokens in prompt for {} images",
            images.len()
        ));
    }
    let extra_tokens: usize = images.iter().map(|i| i.num_tokens.saturating_sub(1)).sum();
    let mut prompt_ids = Vec::with_capacity(raw_ids.len() + extra_tokens);
    let mut cache_ids = Vec::with_capacity(raw_ids.len() + extra_tokens);
    let mut img_cursor = 0usize;
    for &id in raw_ids {
        if id == image_token_id {
            let img = &images[img_cursor];
            img_cursor += 1;
            for r in 0..img.num_tokens {
                prompt_ids.push(image_token_id);
                cache_ids.push(vision_cache_sentinel(&img.sha256, r));
            }
        } else {
            prompt_ids.push(id);
            cache_ids.push(id);
        }
    }
    let refs: Vec<&VisionEmbeds> = images.iter().map(|i| &i.embeds).collect();
    let embeds = VisionEmbeds::concat(&refs)?;
    Ok((prompt_ids, cache_ids, embeds))
}

// =============================================================================
// Selective safetensors reader + CPU helpers for VisionEncoder
// =============================================================================

struct ShardReader {
    file: File,
    data_start: u64,
    tensors: HashMap<String, (String, Vec<usize>, u64, u64)>,
}

impl ShardReader {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("vision: cannot open shard {}", path.display()))?;
        let mut hlen_buf = [0u8; 8];
        file.read_exact_at(&mut hlen_buf, 0)
            .with_context(|| format!("vision: short safetensors header in {}", path.display()))?;
        let hlen = u64::from_le_bytes(hlen_buf);
        let mut hbuf = vec![0u8; hlen as usize];
        file.read_exact_at(&mut hbuf, 8)
            .with_context(|| format!("vision: truncated safetensors header in {}", path.display()))?;
        let header: Value =
            serde_json::from_slice(&hbuf).context("vision: invalid safetensors header JSON")?;
        let obj = header
            .as_object()
            .ok_or_else(|| anyhow!("vision: safetensors header is not a JSON object"))?;
        let mut tensors = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let lo = v["data_offsets"][0].as_u64().unwrap_or(0);
            let hi = v["data_offsets"][1].as_u64().unwrap_or(0);
            tensors.insert(name.clone(), (dtype, shape, lo, hi));
        }
        Ok(Self {
            file,
            data_start: 8 + hlen,
            tensors,
        })
    }

    fn read_bf16_u16(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
        let (dtype_s, shape, lo, hi) = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("vision: tensor {name:?} missing in shard"))?;
        if shape.as_slice() != expected_shape {
            bail!("vision: tensor {name:?} shape {shape:?} != expected {expected_shape:?}");
        }
        let nbytes = (hi - lo) as usize;
        let mut raw = vec![0u8; nbytes];
        self.file
            .read_exact_at(&mut raw, self.data_start + *lo)
            .with_context(|| format!("vision: pread {name:?} failed"))?;
        let nelems: usize = expected_shape.iter().product();
        match dtype_s.as_str() {
            "BF16" => {
                anyhow::ensure!(nbytes == nelems * 2, "vision: BF16 byte mismatch for {name}");
                let mut out = Vec::with_capacity(nelems);
                for c in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([c[0], c[1]]));
                }
                Ok(out)
            }
            "F16" => {
                anyhow::ensure!(nbytes == nelems * 2, "vision: F16 byte mismatch for {name}");
                let mut out = Vec::with_capacity(nelems);
                for c in raw.chunks_exact(2) {
                    let v = half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    out.push(bf16::from_f32(v).to_bits());
                }
                Ok(out)
            }
            "F32" => {
                anyhow::ensure!(nbytes == nelems * 4, "vision: F32 byte mismatch for {name}");
                let mut out = Vec::with_capacity(nelems);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    out.push(bf16::from_f32(v).to_bits());
                }
                Ok(out)
            }
            other => bail!("vision: unsupported dtype {other:?} for {name:?}"),
        }
    }
}

fn transpose_2d_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[base + c];
        }
    }
    dst
}

/// Precomputes 2D axial RoPE `(cos, sin)` vectors `[n_h * n_w * rope_dim]` in float32.
/// First `rope_dim / 2` channels encode row index `hpos`, next `rope_dim / 2` encode col index `wpos`.
pub fn vision_rope_cos_sin_host(n_h: usize, n_w: usize, rope_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / (rope_dim as f32)))
        .collect();
    let n = n_h * n_w;
    let mut cos_v = Vec::with_capacity(n * rope_dim);
    let mut sin_v = Vec::with_capacity(n * rope_dim);
    for hy in 0..n_h {
        let hf = hy as f32;
        for wx in 0..n_w {
            let wf = wx as f32;
            for &inv in &inv_freq {
                let f = hf * inv;
                cos_v.push(f.cos());
                sin_v.push(f.sin());
            }
            for &inv in &inv_freq {
                let f = wf * inv;
                cos_v.push(f.cos());
                sin_v.push(f.sin());
            }
        }
    }
    (cos_v, sin_v)
}

/// Exact channel-major 3x3 spatial downsample (`F.unfold` order matching `OminiX-DS4F-MLX` and PyTorch):
/// `[n_h, n_w, C]` BF16 -> right-zero-pad to `[n_llm_h * r, n_llm_w * r, C]` -> `[n_llm_h * n_llm_w, C * r * r]`.
pub fn downsample_channel_major_u16(
    src: &[u16],
    n_h: usize,
    n_w: usize,
    ch: usize,
    r: usize,
) -> (usize, usize, Vec<u16>) {
    let n_llm_h = (n_h + r - 1) / r;
    let n_llm_w = (n_w + r - 1) / r;
    let rr = r * r;
    let out_dim = ch * rr;
    let mut out = vec![0u16; n_llm_h * n_llm_w * out_dim];
    for lh in 0..n_llm_h {
        for lw in 0..n_llm_w {
            let dst_base = (lh * n_llm_w + lw) * out_dim;
            for ry in 0..r {
                let sy = lh * r + ry;
                if sy >= n_h {
                    continue;
                }
                for rx in 0..r {
                    let sx = lw * r + rx;
                    if sx >= n_w {
                        continue;
                    }
                    let src_base = (sy * n_w + sx) * ch;
                    let spatial = ry * r + rx;
                    for c in 0..ch {
                        out[dst_base + c * rr + spatial] = src[src_base + c];
                    }
                }
            }
        }
    }
    (n_llm_h, n_llm_w, out)
}

// =============================================================================
// Ascend 910B1 NPU VisionEncoder (32-layer ViT + 3x3 Aligner + sentinels)
// =============================================================================

struct VisionBlock {
    norm1: Tensor,      // [H] BF16
    wqkv_t: Tensor,     // [H, 3*H] BF16
    wqkv_bias: Tensor,  // [1, 3*H] BF16
    wo_t: Tensor,       // [H, H] BF16
    wo_bias: Tensor,    // [1, H] BF16
    norm2: Tensor,      // [H] BF16
    w1_t: Tensor,       // [H, 2*I] BF16
    w2_t: Tensor,       // [I, H] BF16
}

/// Complete DeepSeek-V4.1 multimodal vision tower running on Ascend 910B1 NPU (Device 0).
pub struct VisionEncoder {
    pub config: VisionConfig,
    patch_proj_t: Tensor,     // [588, 1024] BF16
    patch_proj_bias: Tensor,  // [1, 1024] BF16
    blocks: Vec<VisionBlock>,
    norm: Tensor,             // [1024] BF16
    aligner_w1_t: Tensor,     // [9216, 5120] BF16
    aligner_w1_bias: Tensor,  // [1, 5120] BF16
    aligner_w2_t: Tensor,     // [5120, 5120] BF16
    aligner_w2_bias: Tensor,  // [1, 5120] BF16
    image_start_host: Vec<u16>,   // [5120] BF16
    image_newline_host: Vec<u16>, // [5120] BF16
    image_end_host: Vec<u16>,     // [5120] BF16
    loaded_tensors: usize,
}

impl VisionEncoder {
    pub fn has_vision_weights(model_dir: impl AsRef<Path>) -> bool {
        let dir = model_dir.as_ref();
        let Ok(cfg_str) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(cfg) = serde_json::from_str::<Value>(&cfg_str) else {
            return false;
        };
        if cfg.get("vision_config").is_none() {
            return false;
        }
        let Ok(idx_str) = std::fs::read_to_string(dir.join("model.safetensors.index.json")) else {
            return false;
        };
        idx_str.contains("vision.patch_embed.proj.weight")
    }

    /// Loads ONLY the 266 BF16 vision tensors (~970 MB) directly onto `ctx.device_id`.
    /// Supports both `1214` (`vision.blocks.{i}.mlp.w{1,2}.weight`) and `1017`
    /// (`vision.blocks.{i}.ffn.w{1,2}.weight`) tensor naming conventions.
    pub fn load(ctx: &DeviceCtx, model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = VisionConfig::from_model_dir(dir)?;
        let idx_path = dir.join("model.safetensors.index.json");
        let idx_raw = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("vision: cannot read {}", idx_path.display()))?;
        let idx_val: Value = serde_json::from_str(&idx_raw).context("vision: bad weight index")?;
        let weight_map = idx_val["weight_map"]
            .as_object()
            .ok_or_else(|| anyhow!("vision: weight index missing weight_map"))?;

        let mut shards: HashMap<String, ShardReader> = HashMap::new();
        let mut loaded_tensors = 0usize;

        let mut read_u16 = |names: &[&str], shape: &[usize]| -> Result<Vec<u16>> {
            for &name in names {
                if let Some(shard_name) = weight_map.get(name).and_then(Value::as_str) {
                    if !shards.contains_key(shard_name) {
                        shards.insert(shard_name.to_string(), ShardReader::open(&dir.join(shard_name))?);
                    }
                    let v = shards[shard_name].read_bf16_u16(name, shape)?;
                    loaded_tensors += 1;
                    return Ok(v);
                }
            }
            bail!("vision: none of tensors {names:?} found in weight_map");
        };

        let dev = ctx.device_id;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let patch_in = config.patch_in_dim();
        let align_in = config.aligner_in_dim();
        let llm_h = config.llm_hidden_size;

        let upload_t = |raw: Vec<u16>, out_d: usize, in_d: usize| -> Result<Tensor> {
            let t = transpose_2d_u16(&raw, out_d, in_d);
            Tensor::from_slice(dev, &[in_d as i64, out_d as i64], DType::BF16, &t)
        };
        let upload_bias = |raw: Vec<u16>, d: usize| -> Result<Tensor> {
            Tensor::from_slice(dev, &[1, d as i64], DType::BF16, &raw)
        };
        let upload_1d = |raw: Vec<u16>, d: usize| -> Result<Tensor> {
            Tensor::from_slice(dev, &[d as i64], DType::BF16, &raw)
        };

        let patch_proj_t = upload_t(
            read_u16(&["vision.patch_embed.proj.weight"], &[h, patch_in])?,
            h,
            patch_in,
        )?;
        let patch_proj_bias = upload_bias(
            read_u16(&["vision.patch_embed.proj.bias"], &[h])?,
            h,
        )?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("vision.blocks.{i}");
            let norm1 = upload_1d(read_u16(&[&format!("{p}.norm1.weight")], &[h])?, h)?;
            let wqkv_t = upload_t(read_u16(&[&format!("{p}.attn.wqkv.weight")], &[3 * h, h])?, 3 * h, h)?;
            let wqkv_bias = upload_bias(read_u16(&[&format!("{p}.attn.wqkv.bias")], &[3 * h])?, 3 * h)?;
            let wo_t = upload_t(read_u16(&[&format!("{p}.attn.wo.weight")], &[h, h])?, h, h)?;
            let wo_bias = upload_bias(read_u16(&[&format!("{p}.attn.wo.bias")], &[h])?, h)?;
            let norm2 = upload_1d(read_u16(&[&format!("{p}.norm2.weight")], &[h])?, h)?;
            let mlp_w1 = format!("{p}.mlp.w1.weight");
            let ffn_w1 = format!("{p}.ffn.w1.weight");
            let w1_t = upload_t(read_u16(&[&mlp_w1, &ffn_w1], &[2 * inter, h])?, 2 * inter, h)?;
            let mlp_w2 = format!("{p}.mlp.w2.weight");
            let ffn_w2 = format!("{p}.ffn.w2.weight");
            let w2_t = upload_t(read_u16(&[&mlp_w2, &ffn_w2], &[h, inter])?, h, inter)?;
            blocks.push(VisionBlock {
                norm1,
                wqkv_t,
                wqkv_bias,
                wo_t,
                wo_bias,
                norm2,
                w1_t,
                w2_t,
            });
        }

        let norm = upload_1d(read_u16(&["vision.norm.weight"], &[h])?, h)?;
        let aligner_w1_t = upload_t(read_u16(&["aligner.w1.weight"], &[llm_h, align_in])?, llm_h, align_in)?;
        let aligner_w1_bias = upload_bias(read_u16(&["aligner.w1.bias"], &[llm_h])?, llm_h)?;
        let aligner_w2_t = upload_t(read_u16(&["aligner.w2.weight"], &[llm_h, llm_h])?, llm_h, llm_h)?;
        let aligner_w2_bias = upload_bias(read_u16(&["aligner.w2.bias"], &[llm_h])?, llm_h)?;
        let image_start_host = read_u16(&["image_start"], &[llm_h])?;
        let image_newline_host = read_u16(&["image_newline"], &[llm_h])?;
        let image_end_host = read_u16(&["image_end"], &[llm_h])?;

        ctx.sync()?;
        drop(shards);

        Ok(Self {
            config,
            patch_proj_t,
            patch_proj_bias,
            blocks,
            norm,
            aligner_w1_t,
            aligner_w1_bias,
            aligner_w2_t,
            aligner_w2_bias,
            image_start_host,
            image_newline_host,
            image_end_host,
            loaded_tensors,
        })
    }

    pub fn loaded_tensors(&self) -> usize {
        self.loaded_tensors
    }

    /// Runs the full 32-layer ViT + 3x3 spatial downsample + GELU Aligner + sentinels on Ascend 910B.
    /// Uses `ctx`'s eager arena with mark/reset so zero persistent HBM is leaked.
    pub fn encode(&self, ctx: &mut DeviceCtx, img: &PreprocessedImage) -> Result<VisionEmbeds> {
        ctx.set_current()?;
        ctx.set_use_graph_arena(false);
        let mark = ctx.arena_mark();
        let res = self.encode_inner(ctx, img);
        ctx.arena_reset_to(mark);
        res
    }

    fn encode_inner(&self, ctx: &mut DeviceCtx, img: &PreprocessedImage) -> Result<VisionEmbeds> {
        let vit_mark = ctx.arena_mark();
        let cfg = &self.config;
        let n_h = img.plan.n_vit_h;
        let n_w = img.plan.n_vit_w;
        let n_usize = n_h * n_w;
        let n = n_usize as i64;
        let h = cfg.hidden_size as i64;
        let rope_dim = cfg.rope_dim() as i64; // 32
        let patch_in = cfg.patch_in_dim() as i64;

        anyhow::ensure!(
            img.patches.len() == n_usize * (patch_in as usize),
            "vision::encode: patch buffer len {} != {} * {}",
            img.patches.len(),
            n_usize,
            patch_in
        );

        // 1. Patch embedding on NPU: [N, 588] BF16 @ [588, 1024] + bias -> [N, 1024] BF16
        let convert = |&v: &f32| bf16::from_f32(v).to_bits();
        let patches_bf16: Vec<u16> = if parallel_preprocess() {
            img.patches.par_iter().with_min_len(32 * 1024).map(convert).collect()
        } else {
            img.patches.iter().map(convert).collect()
        };
        let patches_dev = ctx.arena_from_slice(&[n, patch_in], DType::BF16, &patches_bf16)?;
        let mut x = ctx.arena_alloc(&[n, h], DType::BF16)?;
        let mut x_tmp = ctx.arena_alloc(&[n, h], DType::BF16)?;
        ops::matmul(ctx, &patches_dev, &self.patch_proj_t, &mut x_tmp)?;
        ops::add(ctx, &x_tmp, &self.patch_proj_bias, 1.0, &mut x)?;

        // 2. 2D axial RoPE tables on NPU: [N, 1, 32] F32
        let (cos_h, sin_h) = vision_rope_cos_sin_host(n_h, n_w, rope_dim as usize, cfg.rope_theta);
        let cos_dev = ctx.arena_from_slice(&[n, 1, rope_dim], DType::F32, &cos_h)?;
        let sin_dev = ctx.arena_from_slice(&[n, 1, rope_dim], DType::F32, &sin_h)?;

        let ds = cfg.downsample_ratio;
        let (n_llm_h, n_llm_w) = (n_h.div_ceil(ds), n_w.div_ceil(ds));
        anyhow::ensure!(
            n_llm_h == img.plan.n_llm_h && n_llm_w == img.plan.n_llm_w,
            "vision downsample grid mismatch: ({n_llm_h},{n_llm_w}) vs ({},{})",
            img.plan.n_llm_h,
            img.plan.n_llm_w
        );
        let n_llm = (n_llm_h * n_llm_w) as i64;
        let align_in = cfg.aligner_in_dim() as i64;
        let llm_h = cfg.llm_hidden_size as i64;

        // 3–5. Transformer blocks, final norm and channel-major 3x3 unfold.
        let down_dev = if let Some(tile) = blocks::select(cfg, n) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("DeepSeek 910B2 vision AIV selected, patches={n}, tile={tile}"));
            let norm = self.encode_vit_aiv(ctx, x, x_tmp, &cos_dev, &sin_dev, tile)?;
            let mut down = ctx.arena_alloc(&[n_llm, align_in], DType::BF16)?;
            crate::cann::vision_aiv::down(ctx, &norm, &mut down, n_h as i64, n_w as i64)?;
            down
        } else {
            let norm = self.encode_vit_aclnn(ctx, x, x_tmp, cos_dev, sin_dev)?;
            let mut vit_host = vec![0u16; n_usize * cfg.hidden_size];
            norm.buf.copy_to_host(&mut vit_host)?;
            ctx.arena_reset_to(vit_mark);
            let (_, _, down_host) = downsample_channel_major_u16(
                &vit_host, n_h, n_w, cfg.hidden_size, ds,
            );
            ctx.arena_from_slice(&[n_llm, align_in], DType::BF16, &down_host)?
        };

        // 6. Aligner MLP on NPU.
        let mut a1_mm = ctx.arena_alloc(&[n_llm, llm_h], DType::BF16)?;
        let mut a1 = ctx.arena_alloc(&[n_llm, llm_h], DType::BF16)?;
        let mut a1_gelu = ctx.arena_alloc(&[n_llm, llm_h], DType::BF16)?;
        let mut a2_mm = ctx.arena_alloc(&[n_llm, llm_h], DType::BF16)?;
        let mut aligned = ctx.arena_alloc(&[n_llm, llm_h], DType::BF16)?;
        ops::matmul(ctx, &down_dev, &self.aligner_w1_t, &mut a1_mm)?;
        ops::add(ctx, &a1_mm, &self.aligner_w1_bias, 1.0, &mut a1)?;
        ops::gelu(ctx, &a1, &mut a1_gelu)?;
        ops::matmul(ctx, &a1_gelu, &self.aligner_w2_t, &mut a2_mm)?;
        ops::add(ctx, &a2_mm, &self.aligner_w2_bias, 1.0, &mut aligned)?;
        ctx.sync()?;

        let mut aligned_host = vec![0u16; (n_llm as usize) * cfg.llm_hidden_size];
        aligned.buf.copy_to_host(&mut aligned_host)?;

        // 7. Assemble sentinels: [image_start] + ([row x n_llm_w] + [image_newline]) x n_llm_h + [image_end]
        let total_rows = img.plan.num_tokens;
        let d = cfg.llm_hidden_size;
        let mut out = Vec::with_capacity(total_rows * d);
        out.extend_from_slice(&self.image_start_host);
        for row in 0..n_llm_h {
            let row_start = row * n_llm_w * d;
            out.extend_from_slice(&aligned_host[row_start..row_start + n_llm_w * d]);
            out.extend_from_slice(&self.image_newline_host);
        }
        out.extend_from_slice(&self.image_end_host);
        anyhow::ensure!(out.len() == total_rows * d, "vision sentinel assembly length mismatch");

        Ok(VisionEmbeds {
            rows: total_rows,
            dim: d,
            bf16_u16: out,
        })
    }

    fn encode_vit_aclnn(
        &self,
        ctx: &mut DeviceCtx,
        mut x: Tensor,
        mut x_tmp: Tensor,
        cos_dev: Tensor,
        sin_dev: Tensor,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let n = x.shape[0];
        let h = cfg.hidden_size as i64;
        let n_heads = cfg.num_attention_heads as i64;
        let head_dim = cfg.head_dim() as i64;
        let rope_dim = cfg.rope_dim() as i64;
        let inter = cfg.intermediate_size as i64;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Reusable per-block arena buffers (zero per-layer allocations!)
        let mut h_norm = ctx.arena_alloc(&[n, h], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[n, 1], DType::F32)?;
        let mut qkv_mm = ctx.arena_alloc(&[n, 3 * h], DType::BF16)?;
        let mut qkv = ctx.arena_alloc(&[n, 3 * h], DType::BF16)?;
        let mut q_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
        let mut k_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
        let v_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
        let mut x_f32 = ctx.arena_alloc(&[n, n_heads, head_dim], DType::F32)?;
        let mut x1_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut x2_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut t1_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut t2_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut o1_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut o2_f32 = ctx.arena_alloc(&[n, n_heads, rope_dim], DType::F32)?;
        let mut rot_f32 = ctx.arena_alloc(&[n, n_heads, head_dim], DType::F32)?;

        let q_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
        let kt_hdn = ctx.arena_alloc(&[n_heads, head_dim, n], DType::BF16)?;
        let v_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
        let mut attn_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
        let attn_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
        let mut attn_proj = ctx.arena_alloc(&[n, h], DType::BF16)?;
        let mut gu = ctx.arena_alloc(&[n, 2 * inter], DType::BF16)?;
        let gate = ctx.arena_alloc(&[n, inter], DType::BF16)?;
        let up = ctx.arena_alloc(&[n, inter], DType::BF16)?;
        let mut gate_act = ctx.arena_alloc(&[n, inter], DType::BF16)?;
        let mut ffn_mid = ctx.arena_alloc(&[n, inter], DType::BF16)?;
        let mut ffn_out = ctx.arena_alloc(&[n, h], DType::BF16)?;

        // Tiled Q-block buffers for exact memory-bounded bidirectional SDPA (<= 300 MiB even at 4K / 1024 tokens,
        // keeping total ViT arena <= ~1.1 GiB so both 1-node 1.5 GiB and 2-node 3.0 GiB arenas have ample headroom!)
        const Q_TILE: i64 = 128;
        let tile_cap = Q_TILE.min(n);
        let q_blk_buf = ctx.arena_alloc(&[n_heads, tile_cap, head_dim], DType::BF16)?;
        let scores_bf16_buf = ctx.arena_alloc(&[n_heads, tile_cap, n], DType::BF16)?;
        let scores_f32_buf = ctx.arena_alloc(&[n_heads, tile_cap, n], DType::F32)?;
        let scores_sc_buf = ctx.arena_alloc(&[n_heads, tile_cap, n], DType::F32)?;
        let probs_f32_buf = ctx.arena_alloc(&[n_heads, tile_cap, n], DType::F32)?;
        let probs_bf16_buf = ctx.arena_alloc(&[n_heads, tile_cap, n], DType::BF16)?;
        let out_blk_buf = ctx.arena_alloc(&[n_heads, tile_cap, head_dim], DType::BF16)?;

        // Helper: apply exact 2D axial RoPE in F32 to `[N, 16, 64]` BF16 tensor in-place.
        let apply_rotary_2d = |ctx: &mut DeviceCtx,
                               ten: &mut Tensor,
                               x_f32: &mut Tensor,
                               x1_f32: &mut Tensor,
                               x2_f32: &mut Tensor,
                               t1_f32: &mut Tensor,
                               t2_f32: &mut Tensor,
                               o1_f32: &mut Tensor,
                               o2_f32: &mut Tensor,
                               rot_f32: &mut Tensor|
         -> Result<()> {
            ops::cast(ctx, ten, x_f32)?;
            let v1 = x_f32.slice_last_dim_acl(0, rope_dim)?;
            let v2 = x_f32.slice_last_dim_acl(rope_dim, rope_dim)?;
            ops::inplace_copy_acl(ctx, &x1_f32.to_acl()?, &v1)?;
            ops::inplace_copy_acl(ctx, &x2_f32.to_acl()?, &v2)?;
            // o1 = x1 * cos - x2 * sin
            ops::mul(ctx, x1_f32, &cos_dev, t1_f32)?;
            ops::mul(ctx, x2_f32, &sin_dev, t2_f32)?;
            ops::sub(ctx, t1_f32, t2_f32, o1_f32)?;
            // o2 = x2 * cos + x1 * sin
            ops::mul(ctx, x2_f32, &cos_dev, t1_f32)?;
            ops::mul(ctx, x1_f32, &sin_dev, t2_f32)?;
            ops::add(ctx, t1_f32, t2_f32, 1.0, o2_f32)?;
            ops::cat(ctx, vec![o1_f32.to_acl()?, o2_f32.to_acl()?], 2, rot_f32)?;
            ops::cast(ctx, rot_f32, ten)?;
            Ok(())
        };

        // 3. 32 ViT blocks on NPU
        for blk in &self.blocks {
            // 3a. Self-attention
            ops::rms_norm(ctx, &x, &blk.norm1, cfg.norm_eps, &mut h_norm, &mut rstd)?;
            ops::matmul(ctx, &h_norm, &blk.wqkv_t, &mut qkv_mm)?;
            ops::add(ctx, &qkv_mm, &blk.wqkv_bias, 1.0, &mut qkv)?;

            // Slice [N, 3*H] -> contiguous Q, K, V [N, 16, 64]
            {
                let q_src = qkv.slice_last_dim_acl(0, h)?;
                let k_src = qkv.slice_last_dim_acl(h, h)?;
                let v_src = qkv.slice_last_dim_acl(2 * h, h)?;
                ops::inplace_copy_acl(ctx, &q_nhd.reshape_acl(&[n, h])?, &q_src)?;
                ops::inplace_copy_acl(ctx, &k_nhd.reshape_acl(&[n, h])?, &k_src)?;
                ops::inplace_copy_acl(ctx, &v_nhd.reshape_acl(&[n, h])?, &v_src)?;
            }

            apply_rotary_2d(
                ctx, &mut q_nhd, &mut x_f32, &mut x1_f32, &mut x2_f32,
                &mut t1_f32, &mut t2_f32, &mut o1_f32, &mut o2_f32, &mut rot_f32,
            )?;
            apply_rotary_2d(
                ctx, &mut k_nhd, &mut x_f32, &mut x1_f32, &mut x2_f32,
                &mut t1_f32, &mut t2_f32, &mut o1_f32, &mut o2_f32, &mut rot_f32,
            )?;

            // Transpose Q: [N, H, D] -> [H, N, D]; K -> [H, D, N]; V -> [H, N, D]
            let nhd_total = [n * n_heads * head_dim];
            {
                let q_t = q_nhd.view_acl(
                    &[n_heads, n, head_dim],
                    &[head_dim, n_heads * head_dim, 1],
                    &nhd_total,
                    DType::BF16,
                    ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &q_hnd.to_acl()?, &q_t)?;

                let kt = k_nhd.view_acl(
                    &[n_heads, head_dim, n],
                    &[head_dim, 1, n_heads * head_dim],
                    &nhd_total,
                    DType::BF16,
                    ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &kt_hdn.to_acl()?, &kt)?;

                let v_t = v_nhd.view_acl(
                    &[n_heads, n, head_dim],
                    &[head_dim, n_heads * head_dim, 1],
                    &nhd_total,
                    DType::BF16,
                    ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &v_hnd.to_acl()?, &v_t)?;
            }

            // Full bidirectional tiled SDPA over query blocks of size Q_TILE
            let mut q0 = 0i64;
            while q0 < n {
                let bq = (n - q0).min(Q_TILE);
                let q_blk = q_blk_buf.borrowed_view(&[n_heads, bq, head_dim]);
                let mut scores_bf16 = scores_bf16_buf.borrowed_view(&[n_heads, bq, n]);
                let mut scores_f32 = scores_f32_buf.borrowed_view(&[n_heads, bq, n]);
                let mut scores_sc = scores_sc_buf.borrowed_view(&[n_heads, bq, n]);
                let mut probs_f32 = probs_f32_buf.borrowed_view(&[n_heads, bq, n]);
                let mut probs_bf16 = probs_bf16_buf.borrowed_view(&[n_heads, bq, n]);
                let mut out_blk = out_blk_buf.borrowed_view(&[n_heads, bq, head_dim]);

                if q0 == 0 && bq == n {
                    ops::batch_matmul(ctx, &q_hnd, &kt_hdn, &mut scores_bf16)?;
                } else {
                    let q_slice = q_hnd.view_acl_offset(
                        &[n_heads, bq, head_dim],
                        &[n * head_dim, head_dim, 1],
                        q0 * head_dim,
                        &nhd_total,
                        DType::BF16,
                        ACL_FORMAT_ND,
                    )?;
                    ops::inplace_copy_acl(ctx, &q_blk.to_acl()?, &q_slice)?;
                    ops::batch_matmul(ctx, &q_blk, &kt_hdn, &mut scores_bf16)?;
                }
                ops::cast(ctx, &scores_bf16, &mut scores_f32)?;
                ops::muls(ctx, &scores_f32, scale, &mut scores_sc)?;
                ops::softmax(ctx, &scores_sc, -1, &mut probs_f32)?;
                ops::cast(ctx, &probs_f32, &mut probs_bf16)?;

                if q0 == 0 && bq == n {
                    ops::batch_matmul(ctx, &probs_bf16, &v_hnd, &mut attn_hnd)?;
                } else {
                    ops::batch_matmul(ctx, &probs_bf16, &v_hnd, &mut out_blk)?;
                    let dst_slice = attn_hnd.view_acl_offset(
                        &[n_heads, bq, head_dim],
                        &[n * head_dim, head_dim, 1],
                        q0 * head_dim,
                        &nhd_total,
                        DType::BF16,
                        ACL_FORMAT_ND,
                    )?;
                    ops::inplace_copy_acl(ctx, &dst_slice, &out_blk.to_acl()?)?;
                }
                q0 += bq;
            }

            // Transpose attn_hnd [H, N, D] -> attn_nhd [N, H, D] -> view [N, H_dim]
            {
                let a_t = attn_hnd.view_acl(
                    &[n, n_heads, head_dim],
                    &[head_dim, n * head_dim, 1],
                    &nhd_total,
                    DType::BF16,
                    ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &attn_nhd.to_acl()?, &a_t)?;
            }
            let attn_2d = attn_nhd.borrowed_view(&[n, h]);
            ops::matmul(ctx, &attn_2d, &blk.wo_t, &mut x_tmp)?;
            ops::add(ctx, &x_tmp, &blk.wo_bias, 1.0, &mut attn_proj)?;
            ops::add(ctx, &x, &attn_proj, 1.0, &mut x_tmp)?;
            std::mem::swap(&mut x, &mut x_tmp);

            // 3b. SwiGLU FFN: w1 outputs [gate (0..I), up (I..2*I)]
            ops::rms_norm(ctx, &x, &blk.norm2, cfg.norm_eps, &mut h_norm, &mut rstd)?;
            ops::matmul(ctx, &h_norm, &blk.w1_t, &mut gu)?;
            {
                let g_src = gu.slice_last_dim_acl(0, inter)?;
                let u_src = gu.slice_last_dim_acl(inter, inter)?;
                ops::inplace_copy_acl(ctx, &gate.to_acl()?, &g_src)?;
                ops::inplace_copy_acl(ctx, &up.to_acl()?, &u_src)?;
            }
            ops::silu(ctx, &gate, &mut gate_act)?;
            ops::mul(ctx, &gate_act, &up, &mut ffn_mid)?;
            ops::matmul(ctx, &ffn_mid, &blk.w2_t, &mut ffn_out)?;
            ops::add(ctx, &x, &ffn_out, 1.0, &mut x_tmp)?;
            std::mem::swap(&mut x, &mut x_tmp);
        }

        // 4. Final vision norm: [N, 1024] BF16
        ops::rms_norm(ctx, &x, &self.norm, cfg.norm_eps, &mut h_norm, &mut rstd)?;
        ctx.sync()?;
        Ok(h_norm)
    }
}

/// Pure-Rust minimal uncompressed PNG encoder for hermetic unit tests.
pub fn encode_test_png(img: &RgbImage) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }
    fn push_chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(ty);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut out, b"IHDR", &ihdr);

    let mut raw = Vec::with_capacity(img.height * (1 + img.width * 3));
    for y in 0..img.height {
        raw.push(0);
        let off = y * img.width * 3;
        raw.extend_from_slice(&img.pixels[off..off + img.width * 3]);
    }
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65_535);
        let is_last = pos + len >= raw.len();
        zlib.push(u8::from(is_last));
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    push_chunk(&mut out, b"IDAT", &zlib);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        // SHA-256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
        let empty = sha256_bytes(b"");
        assert_eq!(empty[0..4], [0xe3, 0xb0, 0xc4, 0x42]);
        assert_eq!(empty[28..32], [0x78, 0x52, 0xb8, 0x55]);
        // SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
        let abc = sha256_bytes(b"abc");
        assert_eq!(abc[0..4], [0xba, 0x78, 0x16, 0xbf]);
        assert_eq!(abc[28..32], [0xf2, 0x00, 0x15, 0xad]);
    }

    #[test]
    fn base64_and_data_url_round_trip() {
        for len in [0usize, 1, 2, 3, 4, 15, 64, 257] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let enc = encode_base64(&data);
            assert_eq!(decode_base64(&enc).unwrap(), data);
            let url = format!("data:image/png;base64,{enc}");
            assert_eq!(load_image_bytes(&url).unwrap(), data);
        }
        assert!(load_image_bytes("https://example.com/a.png").is_err());
    }

    #[test]
    fn smart_resize_matches_dsv41_spec() {
        let cfg = VisionConfig::default();
        let small = plan_image_grid(64, 64, &cfg).unwrap();
        assert_eq!((small.best_height, small.best_width), (546, 546));
        assert_eq!((small.n_vit_h, small.n_vit_w), (39, 39));
        assert_eq!((small.n_llm_h, small.n_llm_w), (13, 13));
        assert_eq!(small.num_tokens, 184);

        let fhd = plan_image_grid(1920, 1080, &cfg).unwrap();
        assert_eq!(fhd.best_height % cfg.patch_size, 0);
        assert_eq!(fhd.best_width % cfg.patch_size, 0);
        assert!(fhd.num_tokens <= cfg.max_image_tokens);
        assert!(fhd.num_tokens > 800);

        let uhd = plan_image_grid(3840, 2160, &cfg).unwrap();
        assert!(uhd.num_tokens <= cfg.max_image_tokens);
    }

    #[test]
    fn png_decode_preserves_orientation_and_rgb() {
        let mut pixels = vec![128u8; 4 * 4 * 3];
        pixels[0..3].copy_from_slice(&[255, 0, 0]);
        pixels[3 * 3..3 * 3 + 3].copy_from_slice(&[0, 255, 0]);
        pixels[(3 * 4) * 3..(3 * 4) * 3 + 3].copy_from_slice(&[0, 0, 255]);
        pixels[(3 * 4 + 3) * 3..(3 * 4 + 3) * 3 + 3].copy_from_slice(&[255, 255, 0]);
        let png = encode_test_png(&RgbImage { width: 4, height: 4, pixels });
        let dec = decode_image_rgb(&png).expect("decode synthetic PNG");
        assert_eq!((dec.width, dec.height), (4, 4));
        assert_eq!(&dec.pixels[0..3], &[255, 0, 0]);
        assert_eq!(&dec.pixels[3 * 3..3 * 3 + 3], &[0, 255, 0]);
        assert_eq!(&dec.pixels[(3 * 4) * 3..(3 * 4) * 3 + 3], &[0, 0, 255]);
        assert_eq!(&dec.pixels[(3 * 4 + 3) * 3..(3 * 4 + 3) * 3 + 3], &[255, 255, 0]);
    }

    #[test]
    fn downsample_channel_major_matches_pytorch_unfold() {
        let (n_h, n_w, ch, r) = (4usize, 4usize, 2usize, 3usize);
        let mut inp = vec![0u16; n_h * n_w * ch];
        for y in 0..n_h {
            for x in 0..n_w {
                for c in 0..ch {
                    inp[(y * n_w + x) * ch + c] = (c * 100 + y * 10 + x) as u16;
                }
            }
        }
        let (lh, lw, out) = downsample_channel_major_u16(&inp, n_h, n_w, ch, r);
        assert_eq!((lh, lw), (2, 2));
        assert_eq!(
            &out[0..18],
            &[0, 1, 2, 10, 11, 12, 20, 21, 22, 100, 101, 102, 110, 111, 112, 120, 121, 122]
        );
        assert_eq!(
            &out[18..36],
            &[3, 0, 0, 13, 0, 0, 23, 0, 0, 103, 0, 0, 113, 0, 0, 123, 0, 0]
        );
        assert_eq!(
            &out[54..72],
            &[33, 0, 0, 0, 0, 0, 0, 0, 0, 133, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn expand_image_tokens_and_cache_sentinels_avoid_collisions() {
        let img1 = Arc::new(CachedImage {
            sha256: sha256_bytes(b"image-A"),
            num_tokens: 4,
            embeds: VisionEmbeds { rows: 4, dim: 2, bf16_u16: vec![1; 8] },
        });
        let img2 = Arc::new(CachedImage {
            sha256: sha256_bytes(b"image-B"),
            num_tokens: 4,
            embeds: VisionEmbeds { rows: 4, dim: 2, bf16_u16: vec![2; 8] },
        });
        let raw = vec![10, IMAGE_TOKEN_ID, 20];
        let (p1, c1, e1) = expand_image_tokens(&raw, &[Arc::clone(&img1)], IMAGE_TOKEN_ID).unwrap();
        let (p2, c2, e2) = expand_image_tokens(&raw, &[Arc::clone(&img2)], IMAGE_TOKEN_ID).unwrap();
        assert_eq!(p1, vec![10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 20]);
        assert_eq!(p1, p2);
        assert_eq!(c1.len(), p1.len());
        assert_eq!(c1[0], 10);
        assert_eq!(c1[5], 20);
        assert!(c1[1..5].iter().all(|&x| x < 0));
        assert_ne!(c1[1..5], c2[1..5], "distinct images must produce distinct APC cache keys");
        assert_eq!(e1.rows, 4);
        assert_eq!(e2.rows, 4);
    }
}
