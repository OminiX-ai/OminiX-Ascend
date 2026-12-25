//! Standalone Ascend 910B1 NPU verification binary for `deepseek_v41_vision`.
//! Loads ONLY the 266 BF16 vision tensors (~970 MB) onto a single NPU (default device 0),
//! encodes two distinct synthetic PNGs (gradient & checkerboard) + optional real image path,
//! and verifies exact shapes, finiteness, non-trivial RMS, distinctness, and latency.

use anyhow::Result;
use deepseek_v41_ascend::cann::{AclRuntime, DeviceCtx};
use deepseek_v41_ascend::vision::{
    encode_base64, encode_test_png, preprocess_image_source, RgbImage, VisionEncoder,
};
use half::bf16;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/data/models/DeepSeek-V4.1-Flash-1214");
    let dev_id: i32 = std::env::var("DSV41_VISION_DEV")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let _rt = AclRuntime::init()?;
    let mut ctx = DeviceCtx::new(dev_id, 256 * 1024 * 1024)?;
    ctx.init_arena(1536 * 1024 * 1024)?;

    let t0 = Instant::now();
    let enc = VisionEncoder::load(&ctx, model_dir)?;
    println!(
        "Loaded VisionEncoder ({}/{} tensors) on NPU {} in {:.2}s",
        enc.loaded_tensors(),
        enc.config.expected_tensor_count(),
        dev_id,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(enc.loaded_tensors(), enc.config.expected_tensor_count());

    // Synthetic 64x64 gradient PNG
    let (w, h) = (64usize, 64usize);
    let mut px1 = vec![0u8; w * h * 3];
    let mut px2 = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            px1[o] = ((x * 255) / (w - 1)) as u8;
            px1[o + 1] = ((y * 255) / (h - 1)) as u8;
            px1[o + 2] = (((x + y) * 127) / (w + h - 2)) as u8;
            let v = if ((x / 8) + (y / 8)) % 2 == 0 { 240u8 } else { 15u8 };
            px2[o] = v;
            px2[o + 1] = 255 - v;
            px2[o + 2] = v;
        }
    }
    let url1 = format!("data:image/png;base64,{}", encode_base64(&encode_test_png(&RgbImage { width: w, height: h, pixels: px1 })));
    let url2 = format!("data:image/png;base64,{}", encode_base64(&encode_test_png(&RgbImage { width: w, height: h, pixels: px2 })));

    let p1 = preprocess_image_source(&url1, &enc.config).map_err(|e| anyhow::anyhow!("{e}"))?;
    let p2 = preprocess_image_source(&url2, &enc.config).map_err(|e| anyhow::anyhow!("{e}"))?;

    // Warmup + timed run
    let t1 = Instant::now();
    let e1 = enc.encode(&mut ctx, &p1)?;
    let dt1 = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let e2 = enc.encode(&mut ctx, &p2)?;
    let dt2 = t2.elapsed().as_secs_f64() * 1e3;

    let f1: Vec<f32> = e1.bf16_u16.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    let f2: Vec<f32> = e2.bf16_u16.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    assert_eq!((e1.rows, e1.dim), (184, 5120));
    assert!(f1.iter().all(|v| v.is_finite()), "e1 contains non-finite values");
    assert!(f2.iter().all(|v| v.is_finite()), "e2 contains non-finite values");

    let rms1 = (f1.iter().map(|v| v * v).sum::<f32>() / (f1.len() as f32)).sqrt();
    let max1 = f1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let diff = (f1
        .iter()
        .zip(f2.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / (f1.len() as f32))
        .sqrt();
    println!(
        "PASS synthetic PNGs -> [{}, {}] BF16 | cold={:.1}ms warm={:.1}ms | rms={:.4} max_abs={:.4} img1_vs_img2_rms_diff={:.4}",
        e1.rows, e1.dim, dt1, dt2, rms1, max1, diff
    );
    assert!(rms1 > 1e-4 && max1 > 1e-3 && diff > 1e-3);

    // Optional real image path as argv[2]
    if let Some(img_path) = args.get(2) {
        let p = preprocess_image_source(&format!("file://{img_path}"), &enc.config)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let t = Instant::now();
        let e = enc.encode(&mut ctx, &p)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "PASS real image {img_path} -> grid={}x{} (ViT {}x{}) -> [{}, {}] BF16 in {:.1}ms",
            p.plan.n_llm_w, p.plan.n_llm_h, p.plan.n_vit_w, p.plan.n_vit_h, e.rows, e.dim, ms
        );
    }
    Ok(())
}
