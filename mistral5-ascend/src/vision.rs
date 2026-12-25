//! Pixtral 30-layer Vision Encoder + Spatial 2x2 PatchMerger + VisionLanguageAdapter
//! for Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) on Huawei Ascend 910B.
//!
//! Runs natively on NPU 0 (rank 0) via CANN 9.3 ACLNN ops (zero Python!) and outputs
//! `[mh * mw, 5632]` BF16 visual embeddings for direct multimodal injection into `Mistral5Engine`.

use anyhow::{Context, Result};
use half::bf16;
use std::time::Instant;

use crate::cann::{ops, DType, DeviceCtx, Tensor};
use crate::config::VisionEncoderConfig;
use crate::safetensors::SafeTensorsStore;

struct VisionLayerWeights {
    attn_norm: Tensor, // [2048] BF16
    wqkv: Tensor,      // [2048, 6144] BF16 (fused transposed [wq, wk, wv])
    wo: Tensor,        // [2048, 2048] BF16 (transposed)
    ffn_norm: Tensor,  // [2048] BF16
    w13: Tensor,       // [2048, 12288] BF16 (fused transposed [w1, w3])
    w2: Tensor,        // [6144, 2048] BF16 (transposed)
}

pub struct Mistral5Vision {
    pub cfg: VisionEncoderConfig,
    pub norm_eps: f32,
    patch_proj: Tensor,            // [3*14*14, 2048] BF16 (transposed from [2048, 3, 14, 14])
    ln_pre: Tensor,                // [2048] BF16
    layers: Vec<VisionLayerWeights>,
    pre_mm_projector_norm: Tensor, // [2048] BF16
    patch_merger: Tensor,          // [8192, 2048] BF16 (transposed from [2048, 8192])
    adapter_w_in: Tensor,          // [2048, 5632] BF16 (transposed from [5632, 2048])
    adapter_w_out: Tensor,         // [5632, 5632] BF16 (transposed from [5632, 5632])
}

fn bytes_to_u16(b: &[u8]) -> &[u16] {
    assert_eq!(b.len() % 2, 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

fn transpose_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    const B: usize = 32;
    for r0 in (0..rows).step_by(B) {
        let r1 = (r0 + B).min(rows);
        for c0 in (0..cols).step_by(B) {
            let c1 = (c0 + B).min(cols);
            for r in r0..r1 {
                for c in c0..c1 {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
    dst
}

impl Mistral5Vision {
    pub fn load(
        ctx: &DeviceCtx,
        store: &SafeTensorsStore,
        cfg: VisionEncoderConfig,
        norm_eps: f32,
    ) -> Result<Self> {
        let t0 = Instant::now();
        ctx.set_current()?;

        let load_1d = |k: &str| -> Result<Tensor> {
            store.with_tensor(k, |m, b| {
                Tensor::from_slice(ctx.device_id, &[m.shape[0] as i64], DType::BF16, bytes_to_u16(b))
            })
        };
        let load_2d_t = |k: &str| -> Result<Tensor> {
            store.with_tensor(k, |m, b| {
                let rows = m.shape[0];
                let cols: usize = m.shape[1..].iter().product();
                let tr = transpose_u16(bytes_to_u16(b), rows, cols);
                Tensor::from_slice(ctx.device_id, &[cols as i64, rows as i64], DType::BF16, &tr)
            })
        };

        let patch_proj = load_2d_t("vision_encoder.patch_conv.weight")?;
        let ln_pre = load_1d("vision_encoder.ln_pre.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{i}");
            let attn_norm = load_1d(&format!("{p}.attention_norm.weight"))?;

            // Fuse [wq, wk, wv] -> [3*H, H] -> transpose [H, 3*H]
            let mut qkv_cat = Vec::new();
            let mut h_in = 0usize;
            for s in ["wq", "wk", "wv"] {
                store.with_tensor(&format!("{p}.attention.{s}.weight"), |m, b| {
                    h_in = m.shape[1];
                    qkv_cat.extend_from_slice(bytes_to_u16(b));
                    Ok(())
                })?;
            }
            let qkv_rows = qkv_cat.len() / h_in;
            let wqkv = Tensor::from_slice(
                ctx.device_id,
                &[h_in as i64, qkv_rows as i64],
                DType::BF16,
                &transpose_u16(&qkv_cat, qkv_rows, h_in),
            )?;
            let wo = load_2d_t(&format!("{p}.attention.wo.weight"))?;
            let ffn_norm = load_1d(&format!("{p}.ffn_norm.weight"))?;

            // Fuse [w1, w3] -> [2*I, H] -> transpose [H, 2*I]
            let mut w13_cat = Vec::new();
            for s in ["w1", "w3"] {
                store.with_tensor(&format!("{p}.feed_forward.{s}.weight"), |m, b| {
                    h_in = m.shape[1];
                    w13_cat.extend_from_slice(bytes_to_u16(b));
                    Ok(())
                })?;
            }
            let w13_rows = w13_cat.len() / h_in;
            let w13 = Tensor::from_slice(
                ctx.device_id,
                &[h_in as i64, w13_rows as i64],
                DType::BF16,
                &transpose_u16(&w13_cat, w13_rows, h_in),
            )?;
            let w2 = load_2d_t(&format!("{p}.feed_forward.w2.weight"))?;

            layers.push(VisionLayerWeights { attn_norm, wqkv, wo, ffn_norm, w13, w2 });
        }

        let pre_mm_projector_norm = load_1d("pre_mm_projector_norm.weight")?;
        let patch_merger = load_2d_t("patch_merger.merging_layer.weight")?;
        let adapter_w_in = load_2d_t("vision_language_adapter.w_in.weight")?;
        let adapter_w_out = load_2d_t("vision_language_adapter.w_out.weight")?;
        ctx.sync()?;

        tracing::info!(
            "Loaded Pixtral Vision Encoder ({} layers, hidden={}) on NPU {} in {:.2}s",
            layers.len(), cfg.hidden_size, ctx.device_id, t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            cfg,
            norm_eps,
            patch_proj,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
        })
    }

    /// Compute resized `(h_px, w_px, mh, mw)` divisible by `patch_size * spatial_merge_size` (28).
    pub fn target_size(&self, orig_w: u32, orig_h: u32, low_detail: bool) -> (u32, u32, usize, usize) {
        let max_side = if low_detail {
            512u32.min(self.cfg.max_image_size as u32)
        } else {
            self.cfg.max_image_size as u32
        };
        let unit = (self.cfg.patch_size * self.cfg.spatial_merge_size) as u32;
        let mut h = orig_h.max(unit);
        let mut w = orig_w.max(unit);
        let longest = h.max(w);
        if longest > max_side {
            let ratio = max_side as f64 / longest as f64;
            h = ((h as f64 * ratio).round() as u32).max(unit);
            w = ((w as f64 * ratio).round() as u32).max(unit);
        }
        let rh = (((h + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
        let rw = (((w + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
        (rh, rw, (rh / unit) as usize, (rw / unit) as usize)
    }

    /// Expand an image of merged grid `(mh, mw)` into the exact Mistral 5 special token sequence:
    /// `([IMG] * mw + [IMG_BREAK]) * (mh - 1) + [IMG] * mw + [IMG_END]`.
    pub fn image_placeholder_tokens(&self, mh: usize, mw: usize) -> Vec<i32> {
        let mut toks = Vec::with_capacity(mh * (mw + 1));
        for r in 0..mh {
            for _ in 0..mw {
                toks.push(self.cfg.image_token_id);
            }
            if r + 1 < mh {
                toks.push(self.cfg.image_break_token_id);
            } else {
                toks.push(self.cfg.image_end_token_id);
            }
        }
        toks
    }

    /// Decode PNG/JPEG/WebP bytes into normalized BF16 patches `[hp * wp, 3 * ps * ps]` + `(hp, wp, mh, mw)`.
    pub fn preprocess_image_bytes(
        &self,
        bytes: &[u8],
        low_detail: bool,
    ) -> Result<(Vec<u16>, usize, usize, usize, usize)> {
        let img = image::load_from_memory(bytes)
            .context("Failed decoding image bytes")?
            .to_rgb8();
        let (rh, rw, mh, mw) = self.target_size(img.width(), img.height(), low_detail);
        let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::CatmullRom);
        let ps = self.cfg.patch_size as usize;
        let hp = (rh as usize) / ps;
        let wp = (rw as usize) / ps;
        const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
        const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

        let mut patches = vec![0u16; hp * wp * 3 * ps * ps];
        let mut idx = 0usize;
        for py in 0..hp {
            for px in 0..wp {
                for c in 0..3usize {
                    let m = MEAN[c];
                    let inv_s = 1.0 / STD[c];
                    for dy in 0..ps {
                        let y = (py * ps + dy) as u32;
                        for dx in 0..ps {
                            let x = (px * ps + dx) as u32;
                            let v = resized.get_pixel(x, y).0[c] as f32 / 255.0;
                            patches[idx] = bf16::from_f32((v - m) * inv_s).to_bits();
                            idx += 1;
                        }
                    }
                }
            }
        }
        Ok((patches, hp, wp, mh, mw))
    }

    /// Build Pixtral 2D RoPE `(cos, sin)` tables `[N, 1, head_dim/2]` F32 on NPU.
    fn build_2d_rope(&self, ctx: &mut DeviceCtx, hp: usize, wp: usize) -> Result<(Tensor, Tensor)> {
        let head_dim = (self.cfg.hidden_size / self.cfg.num_attention_heads) as usize;
        let half = head_dim / 2;
        let quarter = half / 2;
        let theta = self.cfg.rope_theta as f64;
        let mut inv_h = Vec::with_capacity(quarter);
        let mut inv_w = Vec::with_capacity(quarter);
        for i in 0..quarter {
            inv_h.push((1.0 / theta.powf((4 * i) as f64 / head_dim as f64)) as f32);
            inv_w.push((1.0 / theta.powf((4 * i + 2) as f64 / head_dim as f64)) as f32);
        }
        let n = hp * wp;
        let mut cos_v = vec![0.0f32; n * half];
        let mut sin_v = vec![0.0f32; n * half];
        for r in 0..hp {
            for c in 0..wp {
                let base = (r * wp + c) * half;
                for i in 0..quarter {
                    let ah = (r as f32) * inv_h[i];
                    let aw = (c as f32) * inv_w[i];
                    cos_v[base + i] = ah.cos();
                    sin_v[base + i] = ah.sin();
                    cos_v[base + quarter + i] = aw.cos();
                    sin_v[base + quarter + i] = aw.sin();
                }
            }
        }
        let cos = ctx.arena_from_slice(&[1, n as i64, half as i64], DType::F32, &cos_v)?;
        let sin = ctx.arena_from_slice(&[1, n as i64, half as i64], DType::F32, &sin_v)?;
        Ok((cos, sin))
    }

    /// Apply exact interleaved 2D RoPE on `x_hnd: [H, N, D]` BF16 in-place (in FP32 precision).
    fn apply_rope_interleaved_hnd(
        ctx: &mut DeviceCtx,
        x_hnd: &mut Tensor,
        cos_1nh: &Tensor, // [1, N, D/2] F32
        sin_1nh: &Tensor, // [1, N, D/2] F32
    ) -> Result<()> {
        let h = x_hnd.shape[0];
        let n = x_hnd.shape[1];
        let d = x_hnd.shape[2];
        let half = d / 2;
        let mark = ctx.arena_mark();

        let mut xf = ctx.arena_alloc(&[h, n, d], DType::F32)?;
        ops::cast(ctx, x_hnd, &mut xf)?;

        let even_v = xf.view_acl_offset(&[h, n, half], &[n * d, d, 2], 0, &[h, n, d], DType::F32, crate::cann::ffi::ACL_FORMAT_ND)?;
        let odd_v  = xf.view_acl_offset(&[h, n, half], &[n * d, d, 2], 1, &[h, n, d], DType::F32, crate::cann::ffi::ACL_FORMAT_ND)?;
        let x_even = ctx.arena_alloc(&[h, n, half], DType::F32)?;
        let x_odd  = ctx.arena_alloc(&[h, n, half], DType::F32)?;
        ops::inplace_copy_acl(ctx, &x_even.to_acl()?, &even_v)?;
        ops::inplace_copy_acl(ctx, &x_odd.to_acl()?, &odd_v)?;

        let mut t1 = ctx.arena_alloc(&[h, n, half], DType::F32)?;
        let mut t2 = ctx.arena_alloc(&[h, n, half], DType::F32)?;
        let mut o_even = ctx.arena_alloc(&[h, n, half], DType::F32)?;
        let mut o_odd  = ctx.arena_alloc(&[h, n, half], DType::F32)?;

        ops::mul(ctx, &x_even, cos_1nh, &mut t1)?;
        ops::mul(ctx, &x_odd, sin_1nh, &mut t2)?;
        ops::sub(ctx, &t1, &t2, &mut o_even)?;

        ops::mul(ctx, &x_odd, cos_1nh, &mut t1)?;
        ops::mul(ctx, &x_even, sin_1nh, &mut t2)?;
        ops::add(ctx, &t1, &t2, 1.0, &mut o_odd)?;

        ops::inplace_copy_acl(ctx, &even_v, &o_even.to_acl()?)?;
        ops::inplace_copy_acl(ctx, &odd_v, &o_odd.to_acl()?)?;
        ops::cast(ctx, &xf, x_hnd)?;

        ctx.arena_reset_to(mark);
        Ok(())
    }

    /// Encode preprocessed patches `[hp*wp, 3*14*14]` BF16 on NPU -> `[mh*mw, 5632]` BF16 host vec.
    pub fn encode_patches(
        &self,
        ctx: &mut DeviceCtx,
        patches_bf16: &[u16],
        hp: usize,
        wp: usize,
    ) -> Result<Vec<u16>> {
        ctx.set_current()?;
        let mark = ctx.arena_mark();
        let n = (hp * wp) as i64;
        let d = self.cfg.hidden_size as i64; // 2048
        let p_dim = (self.cfg.num_channels * self.cfg.patch_size * self.cfg.patch_size) as i64;
        let n_heads = self.cfg.num_attention_heads as i64;
        let head_dim = d / n_heads;
        let inter = self.cfg.intermediate_size as i64;
        let scale = (head_dim as f32).powf(-0.5);

        let x_in = ctx.arena_from_slice(&[n, p_dim], DType::BF16, patches_bf16)?;
        let mut h_raw = ctx.arena_alloc(&[n, d], DType::BF16)?;
        ops::matmul(ctx, &x_in, &self.patch_proj, &mut h_raw)?;
        let mut h = ctx.arena_alloc(&[n, d], DType::BF16)?;
        let mut rstd = ctx.arena_alloc(&[n, 1], DType::F32)?;
        ops::rms_norm(ctx, &h_raw, &self.ln_pre, 1e-5, &mut h, &mut rstd)?;

        let (cos_1nh, sin_1nh) = self.build_2d_rope(ctx, hp, wp)?;
        let layer_mark = ctx.arena_mark();

        for layer in &self.layers {
            ctx.arena_reset_to(layer_mark);

            let mut xn = ctx.arena_alloc(&[n, d], DType::BF16)?;
            ops::rms_norm(ctx, &h, &layer.attn_norm, 1e-5, &mut xn, &mut rstd)?;

            // Fused QKV projection [N, 3*D]
            let mut qkv = ctx.arena_alloc(&[n, 3 * d], DType::BF16)?;
            ops::matmul(ctx, &xn, &layer.wqkv, &mut qkv)?;

            // Extract Q/K/V -> [H, N, Dh] (and K^T [H, Dh, N])
            let mut q_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
            let mut k_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
            let v_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;

            let q_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
            let k_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
            let v_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
            ops::inplace_copy_acl(ctx, &q_nhd.reshape_acl(&[n, d])?, &qkv.slice_last_dim_acl(0, d)?)?;
            ops::inplace_copy_acl(ctx, &k_nhd.reshape_acl(&[n, d])?, &qkv.slice_last_dim_acl(d, d)?)?;
            ops::inplace_copy_acl(ctx, &v_nhd.reshape_acl(&[n, d])?, &qkv.slice_last_dim_acl(2 * d, d)?)?;

            let q_t = q_nhd.view_acl(&[n_heads, n, head_dim], &[head_dim, d, 1], &q_nhd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND)?;
            let k_t = k_nhd.view_acl(&[n_heads, n, head_dim], &[head_dim, d, 1], &k_nhd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND)?;
            let v_t = v_nhd.view_acl(&[n_heads, n, head_dim], &[head_dim, d, 1], &v_nhd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND)?;
            ops::inplace_copy_acl(ctx, &q_hnd.to_acl()?, &q_t)?;
            ops::inplace_copy_acl(ctx, &k_hnd.to_acl()?, &k_t)?;
            ops::inplace_copy_acl(ctx, &v_hnd.to_acl()?, &v_t)?;

            Self::apply_rope_interleaved_hnd(ctx, &mut q_hnd, &cos_1nh, &sin_1nh)?;
            Self::apply_rope_interleaved_hnd(ctx, &mut k_hnd, &cos_1nh, &sin_1nh)?;

            // Transpose K -> [H, Dh, N] for batch_matmul
            let kt_hdn = ctx.arena_alloc(&[n_heads, head_dim, n], DType::BF16)?;
            let kt_v = k_hnd.view_acl(&[n_heads, head_dim, n], &[n * head_dim, 1, head_dim], &k_hnd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND)?;
            ops::inplace_copy_acl(ctx, &kt_hdn.to_acl()?, &kt_v)?;

            // Bidirectional SDPA (tiled over Q blocks of 512 to keep peak arena tiny for 1540px images!)
            let attn_hnd = ctx.arena_alloc(&[n_heads, n, head_dim], DType::BF16)?;
            const Q_BLK: i64 = 512;
            let mut q0 = 0i64;
            while q0 < n {
                let qlen = (n - q0).min(Q_BLK);
                let q_mark = ctx.arena_mark();
                let q_sub = ctx.arena_alloc(&[n_heads, qlen, head_dim], DType::BF16)?;
                let q_sl = q_hnd.view_acl_offset(
                    &[n_heads, qlen, head_dim], &[n * head_dim, head_dim, 1],
                    q0 * head_dim, &q_hnd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &q_sub.to_acl()?, &q_sl)?;

                let mut scores_bf = ctx.arena_alloc(&[n_heads, qlen, n], DType::BF16)?;
                ops::batch_matmul(ctx, &q_sub, &kt_hdn, &mut scores_bf)?;
                let mut scores_f32 = ctx.arena_alloc(&[n_heads, qlen, n], DType::F32)?;
                ops::cast(ctx, &scores_bf, &mut scores_f32)?;
                let mut scores_sc = ctx.arena_alloc(&[n_heads, qlen, n], DType::F32)?;
                ops::muls(ctx, &scores_f32, scale, &mut scores_sc)?;
                let mut probs_f32 = ctx.arena_alloc(&[n_heads, qlen, n], DType::F32)?;
                ops::softmax(ctx, &scores_sc, -1, &mut probs_f32)?;
                let mut probs_bf = ctx.arena_alloc(&[n_heads, qlen, n], DType::BF16)?;
                ops::cast(ctx, &probs_f32, &mut probs_bf)?;

                let mut out_sub = ctx.arena_alloc(&[n_heads, qlen, head_dim], DType::BF16)?;
                ops::batch_matmul(ctx, &probs_bf, &v_hnd, &mut out_sub)?;
                let dst_sl = attn_hnd.view_acl_offset(
                    &[n_heads, qlen, head_dim], &[n * head_dim, head_dim, 1],
                    q0 * head_dim, &attn_hnd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND,
                )?;
                ops::inplace_copy_acl(ctx, &dst_sl, &out_sub.to_acl()?)?;
                ctx.arena_reset_to(q_mark);
                q0 += qlen;
            }

            // [H, N, Dh] -> [N, H, Dh] -> [N, D] -> wo -> residual add
            let attn_nhd = ctx.arena_alloc(&[n, n_heads, head_dim], DType::BF16)?;
            let a_t = attn_hnd.view_acl(&[n, n_heads, head_dim], &[head_dim, n * head_dim, 1], &attn_hnd.storage_shape, DType::BF16, crate::cann::ffi::ACL_FORMAT_ND)?;
            ops::inplace_copy_acl(ctx, &attn_nhd.to_acl()?, &a_t)?;
            let attn_2d = attn_nhd.borrowed_view(&[n, d]);
            let mut attn_out = ctx.arena_alloc(&[n, d], DType::BF16)?;
            ops::matmul(ctx, &attn_2d, &layer.wo, &mut attn_out)?;
            ops::inplace_add(ctx, &mut h, &attn_out, 1.0)?;

            // SwiGLU FFN: silu(w1(x)) * w3(x) -> w2 -> residual add
            let mut fn_in = ctx.arena_alloc(&[n, d], DType::BF16)?;
            ops::rms_norm(ctx, &h, &layer.ffn_norm, 1e-5, &mut fn_in, &mut rstd)?;
            let mut gu = ctx.arena_alloc(&[n, 2 * inter], DType::BF16)?;
            ops::matmul(ctx, &fn_in, &layer.w13, &mut gu)?;
            let g = ctx.arena_alloc(&[n, inter], DType::BF16)?;
            let u = ctx.arena_alloc(&[n, inter], DType::BF16)?;
            ops::inplace_copy_acl(ctx, &g.to_acl()?, &gu.slice_last_dim_acl(0, inter)?)?;
            ops::inplace_copy_acl(ctx, &u.to_acl()?, &gu.slice_last_dim_acl(inter, inter)?)?;
            let mut g_act = ctx.arena_alloc(&[n, inter], DType::BF16)?;
            ops::silu(ctx, &g, &mut g_act)?;
            let mut mid = ctx.arena_alloc(&[n, inter], DType::BF16)?;
            ops::mul(ctx, &g_act, &u, &mut mid)?;
            let mut ffn_out = ctx.arena_alloc(&[n, d], DType::BF16)?;
            ops::matmul(ctx, &mid, &layer.w2, &mut ffn_out)?;
            ops::inplace_add(ctx, &mut h, &ffn_out, 1.0)?;
        }

        ctx.arena_reset_to(layer_mark);

        // Pre-projector RMSNorm
        if self.cfg.add_pre_mm_projector_layer_norm {
            let mut hn = ctx.arena_alloc(&[n, d], DType::BF16)?;
            ops::rms_norm(ctx, &h, &self.pre_mm_projector_norm, self.norm_eps as f64, &mut hn, &mut rstd)?;
            ops::copy_d2d_bytes_async(ctx, &mut h, 0, &hn, 0, (n * d * 2) as usize)?;
        }

        // Spatial 2x2 PatchMerger (official Pixtral F.unfold channel-major: [mh, sm_y, mw, sm_x, D] -> [mh, mw, D, sm_y, sm_x])
        let sm = self.cfg.spatial_merge_size as usize;
        let mh = hp / sm;
        let mw = wp / sm;
        let du = d as usize;
        let mut h_host = vec![0u16; (n as usize) * du];
        h.buf.copy_to_host_async(&mut h_host, ctx.stream)?;
        ctx.sync()?;

        let merged_dim = du * sm * sm;
        let mut merged_host = vec![0u16; mh * mw * merged_dim];
        for r in 0..mh {
            for c in 0..mw {
                let out_row = (r * mw + c) * merged_dim;
                for ch in 0..du {
                    let base = out_row + ch * (sm * sm);
                    for sy in 0..sm {
                        for sx in 0..sm {
                            let py = r * sm + sy;
                            let px = c * sm + sx;
                            merged_host[base + sy * sm + sx] = h_host[(py * wp + px) * du + ch];
                        }
                    }
                }
            }
        }

        let m_toks = (mh * mw) as i64;
        let merged_dev = ctx.arena_from_slice(&[m_toks, merged_dim as i64], DType::BF16, &merged_host)?;
        let mut proj = ctx.arena_alloc(&[m_toks, d], DType::BF16)?;
        ops::matmul(ctx, &merged_dev, &self.patch_merger, &mut proj)?;

        let out_dim = self.adapter_w_out.shape[1]; // 5632
        let mut a_in = ctx.arena_alloc(&[m_toks, out_dim], DType::BF16)?;
        ops::matmul(ctx, &proj, &self.adapter_w_in, &mut a_in)?;
        let mut a_gelu = ctx.arena_alloc(&[m_toks, out_dim], DType::BF16)?;
        if self.cfg.projector_gelu_tanh_approximate {
            let mut xf = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::cast(ctx, &a_in, &mut xf)?;
            let mut x2 = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::mul(ctx, &xf, &xf, &mut x2)?;
            let mut x3 = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::mul(ctx, &x2, &xf, &mut x3)?;
            let mut inner = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::add(ctx, &xf, &x3, 0.044715, &mut inner)?;
            let mut u2 = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::muls(ctx, &inner, 1.5957691216f32, &mut u2)?;
            let mut sig = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::sigmoid(ctx, &u2, &mut sig)?;
            let mut gf = ctx.arena_alloc(&[m_toks, out_dim], DType::F32)?;
            ops::mul(ctx, &xf, &sig, &mut gf)?;
            ops::cast(ctx, &gf, &mut a_gelu)?;
        } else {
            ops::gelu(ctx, &a_in, &mut a_gelu)?;
        }
        let mut a_out = ctx.arena_alloc(&[m_toks, out_dim], DType::BF16)?;
        ops::matmul(ctx, &a_gelu, &self.adapter_w_out, &mut a_out)?;

        let mut out_host = vec![0u16; (m_toks as usize) * (out_dim as usize)];
        a_out.buf.copy_to_host_async(&mut out_host, ctx.stream)?;
        ctx.sync()?;
        ctx.arena_reset_to(mark);
        Ok(out_host)
    }

    pub fn encode_image_bytes(
        &self,
        ctx: &mut DeviceCtx,
        bytes: &[u8],
        low_detail: bool,
    ) -> Result<(Vec<u16>, Vec<i32>, usize, usize)> {
        let (patches, hp, wp, mh, mw) = self.preprocess_image_bytes(bytes, low_detail)?;
        let embeds = self.encode_patches(ctx, &patches, hp, wp)?;
        let toks = self.image_placeholder_tokens(mh, mw);
        Ok((embeds, toks, mh, mw))
    }
}
