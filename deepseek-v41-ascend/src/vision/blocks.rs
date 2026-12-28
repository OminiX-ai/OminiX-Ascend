//! The 910B2 path keeps the reference model's projection, normalization
//! and BF16 rounding boundaries. All reused tensors live in the eager arena.
use super::{VisionConfig, VisionEncoder};
use crate::cann::{ops, vision_aiv, DType, DeviceCtx, Tensor};
use anyhow::Result;

fn tile(cfg: &VisionConfig, n: i64) -> Option<i64> {
    if !(1500..=9216).contains(&n)
        || cfg.hidden_size != 1024
        || cfg.num_attention_heads != 16
        || cfg.intermediate_size != 2816
        || cfg.downsample_ratio != 3
    {
        return None;
    }
    // Use the same query rows as the reference BMM. Fused softmax leaves
    // room for both 128-row score buffers even on the largest grid.
    Some(128)
}

pub(super) fn select(cfg: &VisionConfig, n: i64) -> Option<i64> {
    tile(cfg, n).filter(|_| vision_aiv::enabled())
}

impl VisionEncoder {
    /// Encode the 32 blocks. All QKV, score and FFN buffers are allocated
    /// once per image and reused on the same CANN stream.
    pub(super) fn encode_vit_aiv(
        &self,
        ctx: &mut DeviceCtx,
        mut x: Tensor,
        mut tmp: Tensor,
        cos: &Tensor,
        sin: &Tensor,
        tile: i64,
    ) -> Result<Tensor> {
        let n = x.shape[0];
        let mut norm = ctx.arena_alloc(&[n, 1024], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[n, 1], DType::F32)?;
        let ld = vision_aiv::key_stride(n);
        // Padded K columns stay zero for all layers, outside the scratch
        // shared by the three stages below.
        let mut k = ctx.arena_zeros(&[16, ld, 64], DType::BF16)?;
        let mut kt = k.borrowed_view(&[16, ld, 64]);
        kt.shape = vec![16, 64, ld];
        kt.strides = vec![ld * 64, 1, 64];

        // All the following allocations are uninitialized views. No kernel
        // has received them yet. Keep the largest allocation live until
        // the loop ends. All consumers run in order on the same stream.
        let scratch = ctx.arena_mark();
        let mut gu = ctx.arena_alloc(&[n, 5632], DType::BF16)?;
        let mut mid = ctx.arena_alloc(&[n, 2816], DType::BF16)?;
        let mut out = ctx.arena_alloc(&[n, 1024], DType::BF16)?;
        let ffn_end = ctx.arena_mark();
        ctx.arena_reset_to(scratch);

        // Q and V survive across score tiles. The input projection can be
        // overwritten once the QKV kernel has read it.
        let mut q = ctx.arena_alloc(&[n, 1024], DType::BF16)?;
        let mut v = ctx.arena_alloc(&[16, n, 64], DType::BF16)?;
        let projection = ctx.arena_mark();
        let mut qkv = ctx.arena_alloc(&[n, 3072], DType::BF16)?;
        let projection_end = ctx.arena_mark();
        ctx.arena_reset_to(projection);
        let scores = ctx.arena_alloc(&[16, tile, ld], DType::BF16)?;
        let probs = ctx.arena_alloc(&[16, tile, n], DType::BF16)?;
        let heads = ctx.arena_alloc(&[n, 1024], DType::BF16)?;
        let mut attended = ctx.arena_alloc(&[n, 16, 64], DType::BF16)?;
        let mut proj = ctx.arena_alloc(&[n, 1024], DType::BF16)?;
        let end = ctx.arena_mark().max(ffn_end).max(projection_end);
        ctx.arena_reset_to(end);
        let eps = self.config.norm_eps;
        for layer in &self.blocks {
            ops::rms_norm(ctx, &x, &layer.norm1, eps, &mut norm, &mut rstd)?;
            ops::matmul(ctx, &norm, &layer.wqkv_t, &mut qkv)?;
            vision_aiv::qkv(
                ctx,
                &qkv,
                &layer.wqkv_bias,
                cos,
                sin,
                &mut q,
                &mut k,
                &mut v,
                tile,
            )?;
            for offset in (0..n).step_by(tile as usize) {
                let rows = tile.min(n - offset);
                // The final partial tile has no padding between heads.
                let qrows = q.slice_dim0(offset, rows);
                let query = qrows.borrowed_view(&[16, rows, 64]);
                let mut score = scores.borrowed_view(&[16, rows, ld]);
                let mut prob = probs.borrowed_view(&[16, rows, n]);
                let mut result = heads
                    .slice_dim0(offset, rows)
                    .borrowed_view(&[16, rows, 64]);
                ops::batch_matmul(ctx, &query, &kt, &mut score)?;
                vision_aiv::softmax(ctx, &score, &mut prob)?;
                ops::batch_matmul(ctx, &prob, &v, &mut result)?;
            }
            // Write all tile outputs in sequence, then interleave heads once.
            vision_aiv::merge(ctx, &heads, &mut attended, tile)?;
            let attn = attended.borrowed_view(&[n, 1024]);
            ops::matmul(ctx, &attn, &layer.wo_t, &mut tmp)?;
            ops::add(ctx, &tmp, &layer.wo_bias, 1.0, &mut proj)?;
            ops::add(ctx, &x, &proj, 1.0, &mut tmp)?;
            std::mem::swap(&mut x, &mut tmp);
            ops::rms_norm(ctx, &x, &layer.norm2, eps, &mut norm, &mut rstd)?;
            ops::matmul(ctx, &norm, &layer.w1_t, &mut gu)?;
            vision_aiv::ffn(ctx, &gu, &mut mid)?;
            ops::matmul(ctx, &mid, &layer.w2_t, &mut out)?;
            ops::add(ctx, &x, &out, 1.0, &mut tmp)?;
            std::mem::swap(&mut x, &mut tmp);
        }
        ops::rms_norm(ctx, &x, &self.norm, eps, &mut norm, &mut rstd)?;
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_patch_order_match_across_worker_counts() {
        use crate::vision::{preprocess_rgb, RgbImage};
        let cfg = VisionConfig {
            min_pixels: 0,
            max_wh_ratio: Some(5.0),
            ..VisionConfig::default()
        };
        let pool = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        let (one, many) = (pool(1), pool(4));
        for (width, height) in [(1, 1), (41, 73), (127, 109), (523, 85), (133, 442)] {
            let rgb = RgbImage {
                width,
                height,
                pixels: (0..width * height * 3)
                    .map(|i| ((i * 73 + (i >> 4)) % 251) as u8)
                    .collect(),
            };
            let extract = || preprocess_rgb(&rgb, [3; 32], &cfg).unwrap();
            let a = one.install(extract);
            let b = many.install(extract);
            assert_eq!(a.plan, b.plan);
            assert_eq!(a.patches.len(), b.patches.len());
            assert!(a
                .patches
                .iter()
                .zip(&b.patches)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn key_padding_stays_inside_the_verified_attention_width() {
        for n in 1500..=9216 {
            let width = vision_aiv::key_stride(n);
            assert_eq!(width % 64, 0);
            assert!(width >= n && width - n < 64 && width <= 9216);
        }
    }

    #[test]
    fn vision_tiles_are_bounded_and_specific_to_the_checkpoint_layout() {
        let mut cfg = VisionConfig::default();
        assert_eq!(tile(&cfg, 1499), None);
        assert_eq!(tile(&cfg, 1521), Some(128));
        assert_eq!(tile(&cfg, 7999), Some(128));
        assert_eq!(tile(&cfg, 8000), Some(128));
        assert_eq!(tile(&cfg, 9216), Some(128));
        assert_eq!(tile(&cfg, 9217), None);
        cfg.num_attention_heads = 32;
        assert_eq!(tile(&cfg, 1521), None);
        cfg.num_attention_heads = 16;
        cfg.intermediate_size = 4096;
        assert_eq!(tile(&cfg, 8418), None);
    }
}
