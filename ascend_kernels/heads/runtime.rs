//! BF16 GLM absorbed projections. Produce [tokens, heads, width] without
//! a separate transpose. Leave large prefill batches on TransposeBatchMatMul.
use super::{
    aicore::{valid, Kernel},
    DType, DeviceCtx, Tensor,
};
use anyhow::Result;

pub(super) fn load(device: i32) -> Option<Kernel> {
    Kernel::load(
        device,
        "OMINIX_HEADS_DISABLE",
        c"ominix_head_bmm",
        include_bytes!(concat!(env!("OUT_DIR"), "/heads.elf")),
        0x41494343, // Cube-only binary
    )
}

fn select(
    m: i64,
    h: i64,
    k: i64,
    n: i64,
    px: &[i64],
    pw: &[i64],
    py: &[i64],
) -> Option<(u64, u32)> {
    if !(1..=64).contains(&m) || !matches!(h, 8 | 16) || pw != [0, 1, 2] || py != [1, 0, 2] {
        return None;
    }
    match (k, n) {
        (192, 512) if px == [0, 1, 2] => (),
        (512, 256) if px == [1, 0, 2] => (),
        _ => return None,
    }
    // k=512 on 8 heads benefits from two output slices. More than
    // 32 rows on 16 heads would otherwise require a second row pass.
    // The launch tag 129 identifies the 128-column, 64-row variant.
    let (tile, width, rows) = if (h == 8 && k == 512) || (h == 16 && m > 32) {
        (129, 128, 64)
    } else {
        (256, 256, 32)
    };
    Some((
        tile,
        (h * (n / width) * ((m + rows - 1) / rows)).min(24) as u32,
    ))
}

pub(super) fn run(
    ctx: &DeviceCtx,
    x: &Tensor,
    w: &Tensor,
    px: &[i64],
    pw: &[i64],
    py: &[i64],
    y: &mut Tensor,
) -> Result<bool> {
    let Some(op) = ctx.heads.as_ref() else {
        return Ok(false);
    };
    let (&[m, h, n], &[_, k, _]) = (y.shape.as_slice(), w.shape.as_slice()) else {
        return Ok(false);
    };
    let Some((tile, blocks)) = select(m, h, k, n, px, pw, py) else {
        return Ok(false);
    };
    let id = ctx.device_id;
    let input = if k == 192 { [h, m, k] } else { [m, h, k] };
    if !valid(id, x, DType::BF16, &input)
        || !valid(id, w, DType::BF16, &[h, k, n])
        || !valid(id, y, DType::BF16, &[m, h, n])
        || [x, w, &*y].iter().any(|t| t.buf.ptr as usize % 32 != 0)
    {
        return Ok(false);
    }
    let mut args = [
        x.buf.ptr as u64,
        w.buf.ptr as u64,
        y.buf.ptr as u64,
        m as u64,
        h as u64,
        k as u64,
        blocks as u64,
        tile,
    ];
    op.launch(ctx.stream, blocks, &mut args)?;
    if id == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!("Head BMM launched on 910B2 (m={m} h={h} k={k} n={n})"));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::select;
    #[test]
    fn exact_permutations() {
        let i = &[0, 1, 2];
        let t = &[1, 0, 2];
        assert_eq!(select(1, 8, 192, 512, i, i, t), Some((256, 16)));
        assert_eq!(select(64, 16, 512, 256, t, i, t), Some((129, 24)));
        for (m, h, k, n, px, pw, py) in [
            (0, 8, 192, 512, i, i, t),
            (65, 16, 512, 256, t, i, t),
            (1, 4, 192, 512, i, i, t),
            (1, 8, 192, 512, t, i, t),
            (1, 8, 512, 256, i, i, t),
            (1, 8, 512, 256, t, t, t),
            (1, 8, 192, 512, i, i, i),
            (1, 8, 512, 512, t, i, t),
        ] {
            assert!(select(m, h, k, n, px, pw, py).is_none());
        }
    }
}
