use crate::cann::{DType, Tensor};
use crate::config::Glm53Config;
use anyhow::Result;

/// Precomputed GLM-5.3 default RoPE tables on NPU (`rope_theta = 8_000_000.0`, `qk_rope_head_dim = 64`).
/// Stored as `[max_pos, 32]` F32 (`half_dim = 32`), matching `apply_rotary_pos_emb_interleave`
/// where `cos = cos[..., :32]`, `sin = sin[..., :32]` directly rotate pairs `(x[2*j], x[2*j+1])`.
pub struct RopeTables {
    /// `[max_pos, 32]` F32
    pub cos32: Tensor,
    /// `[max_pos, 32]` F32
    pub sin32: Tensor,
    pub max_pos: usize,
}

impl RopeTables {
    pub fn build(device_id: i32, cfg: &Glm53Config, max_pos: usize) -> Result<Self> {
        let dim = cfg.qk_rope_head_dim; // 64
        let half = dim / 2; // 32
        let theta = cfg.rope_theta_val(); // 8_000_000.0

        let mut inv_freq = vec![0.0f64; half];
        for i in 0..half {
            inv_freq[i] = 1.0 / theta.powf((2 * i) as f64 / (dim as f64));
        }

        let mut cos_host = vec![0.0f32; max_pos * half];
        let mut sin_host = vec![0.0f32; max_pos * half];
        for pos in 0..max_pos {
            let p = pos as f64;
            let row = pos * half;
            for i in 0..half {
                let angle = p * inv_freq[i];
                cos_host[row + i] = angle.cos() as f32;
                sin_host[row + i] = angle.sin() as f32;
            }
        }

        let cos32 = Tensor::from_slice(device_id, &[max_pos as i64, half as i64], DType::F32, &cos_host)?;
        let sin32 = Tensor::from_slice(device_id, &[max_pos as i64, half as i64], DType::F32, &sin_host)?;

        Ok(Self { cos32, sin32, max_pos })
    }

    pub fn compute_host_cos_sin(positions: &[usize], theta: f64) -> (Vec<f32>, Vec<f32>) {
        let half = 32usize;
        let mut inv_freq = [0.0f64; 32];
        for i in 0..half {
            inv_freq[i] = 1.0 / theta.powf((2 * i) as f64 / 64.0);
        }
        let mut cos_h = vec![0.0f32; positions.len() * half];
        let mut sin_h = vec![0.0f32; positions.len() * half];
        for (r, &pos) in positions.iter().enumerate() {
            let p = pos as f64;
            for i in 0..half {
                let a = p * inv_freq[i];
                cos_h[r * half + i] = a.cos() as f32;
                sin_h[r * half + i] = a.sin() as f32;
            }
        }
        (cos_h, sin_h)
    }
}
