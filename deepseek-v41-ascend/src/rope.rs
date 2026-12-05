use crate::cann::{DType, Tensor};
use crate::config::TextConfig;
use anyhow::Result;
use std::f64::consts::PI;

/// Precomputed interleaved RoPE cos/sin tables (`[max_pos, 64]` BF16) for DeepSeek-V4.1-Flash.
/// - `swa_*`: plain RoPE (`theta = 10000`, layers 0..1 & DSpark MTP layers)
/// - `yarn_*`: YaRN RoPE (`theta = 160000, factor = 16, beta_fast = 32, beta_slow = 1, orig = 65536`, layers 2..39)
/// Precomputes both `+sin` (forward RoPE) and `-sin` (inverse RoPE on `attn_out`).
pub struct RopeTables {
    pub max_pos: usize,
    pub rotary_dim: usize,
    pub swa_cos: Tensor,
    pub swa_sin: Tensor,
    pub swa_neg_sin: Tensor,
    pub yarn_cos: Tensor,
    pub yarn_sin: Tensor,
    pub yarn_neg_sin: Tensor,
}

fn yarn_find_correction_dim(num_rotations: f64, dim: usize, base: f64, orig_max_pos: usize) -> f64 {
    ((dim as f64) * ((orig_max_pos as f64) / (num_rotations * 2.0 * PI)).ln()) / (2.0 * base.ln())
}

fn precompute_inv_freq(
    dim: usize,
    orig_max_pos: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    apply_yarn: bool,
) -> Vec<f64> {
    let half = dim / 2;
    let mut inv_ext = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (dim as f64);
        inv_ext.push(1.0 / base.powf(exp));
    }
    if !apply_yarn {
        return inv_ext;
    }
    let low = yarn_find_correction_dim(beta_fast, dim, base, orig_max_pos)
        .floor()
        .max(0.0);
    let mut high = yarn_find_correction_dim(beta_slow, dim, base, orig_max_pos)
        .ceil()
        .min((dim - 1) as f64);
    if (low - high).abs() < 1e-12 {
        high += 0.001;
    }
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
        let mask = 1.0 - ramp;
        let inv_interp = inv_ext[i] / factor;
        inv_freq.push(inv_interp * (1.0 - mask) + inv_ext[i] * mask);
    }
    inv_freq
}

fn build_interleaved_f32(max_pos: usize, inv_freq: &[f64]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let half = inv_freq.len();
    let dim = half * 2;
    let mut cos_v = vec![0.0f32; max_pos * dim];
    let mut sin_v = vec![0.0f32; max_pos * dim];
    let mut nsin_v = vec![0.0f32; max_pos * dim];
    for pos in 0..max_pos {
        let p = pos as f64;
        let row = pos * dim;
        for j in 0..half {
            let ang = p * inv_freq[j];
            let c = ang.cos() as f32;
            let s = ang.sin() as f32;
            let ns = -s;
            // repeat_interleave(2) for aclnnInplacePartialRotaryMul (full FP32 precision!)
            cos_v[row + 2 * j] = c;
            cos_v[row + 2 * j + 1] = c;
            sin_v[row + 2 * j] = s;
            sin_v[row + 2 * j + 1] = s;
            nsin_v[row + 2 * j] = ns;
            nsin_v[row + 2 * j + 1] = ns;
        }
    }
    (cos_v, sin_v, nsin_v)
}

impl RopeTables {
    pub fn build(device_id: i32, tc: &TextConfig, max_pos: usize) -> Result<Self> {
        let dim = tc.qk_rope_head_dim; // 64
        let swa_inv = precompute_inv_freq(
            dim,
            tc.rope_scaling.original_max_position_embeddings,
            tc.rope_theta,
            tc.rope_scaling.factor as f64,
            tc.rope_scaling.beta_fast,
            tc.rope_scaling.beta_slow,
            false,
        );
        let yarn_inv = precompute_inv_freq(
            dim,
            tc.rope_scaling.original_max_position_embeddings,
            tc.compress_rope_theta,
            tc.rope_scaling.factor as f64,
            tc.rope_scaling.beta_fast,
            tc.rope_scaling.beta_slow,
            true,
        );
        let (sc, ss, sns) = build_interleaved_f32(max_pos, &swa_inv);
        let (yc, ys, yns) = build_interleaved_f32(max_pos, &yarn_inv);
        let shape = [max_pos as i64, dim as i64];
        Ok(Self {
            max_pos,
            rotary_dim: dim,
            swa_cos: Tensor::from_slice(device_id, &shape, DType::F32, &sc)?,
            swa_sin: Tensor::from_slice(device_id, &shape, DType::F32, &ss)?,
            swa_neg_sin: Tensor::from_slice(device_id, &shape, DType::F32, &sns)?,
            yarn_cos: Tensor::from_slice(device_id, &shape, DType::F32, &yc)?,
            yarn_sin: Tensor::from_slice(device_id, &shape, DType::F32, &ys)?,
            yarn_neg_sin: Tensor::from_slice(device_id, &shape, DType::F32, &yns)?,
        })
    }
}
