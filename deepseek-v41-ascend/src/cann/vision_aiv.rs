//! Checked 910B2 vision launches. The text model's W4 selection is independent.
use super::{aicore, ops::launch_words, DType, DeviceCtx, Tensor};
use anyhow::{ensure, Result};

/// Align score writes and K reads to 64 keys. Only the true columns
/// participate in softmax. No padded columns enter the value reduction.
pub(crate) fn key_stride(n: i64) -> i64 {
    (n + 63) / 64 * 64
}

pub(crate) fn enabled() -> bool {
    aicore::is_910b2() && std::env::var_os("DSV41_VISION_AIV_DISABLE").is_none()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qkv(
    ctx: &DeviceCtx,
    mm: &Tensor,
    bias: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
    tile: i64,
) -> Result<()> {
    let id = ctx.device_id;
    let &[n, 3072] = mm.shape.as_slice() else {
        anyhow::bail!("invalid vision projection")
    };
    let bf = |t: &Tensor, shape: &[i64]| aicore::valid(id, t, DType::BF16, shape);
    ensure!(
        (1..=9216).contains(&n)
            && tile == 128
            && bf(mm, &[n, 3072])
            && bf(bias, &[1, 3072])
            && aicore::valid(id, cos, DType::F32, &[n, 1, 32])
            && aicore::valid(id, sin, DType::F32, &[n, 1, 32])
            && bf(q, &[n, 1024])
            && bf(k, &[16, key_stride(n), 64])
            && bf(v, &[16, n, 64]),
        "invalid vision QKV buffers"
    );
    let mut args = [
        mm.buf.ptr as u64,
        bias.buf.ptr as u64,
        cos.buf.ptr as u64,
        sin.buf.ptr as u64,
        q.buf.ptr as u64,
        k.buf.ptr as u64,
        v.buf.ptr as u64,
        n as u64,
        tile as u64,
    ];
    unsafe {
        launch_words(
            ctx,
            ctx.custom_aiv.fn_vision_qkv,
            48,
            &mut args,
            "dsv41_vision_qkv",
        )
    }
}

pub(crate) fn softmax(ctx: &DeviceCtx, x: &Tensor, p: &mut Tensor) -> Result<()> {
    let &[16, rows, n] = p.shape.as_slice() else {
        anyhow::bail!("expected 16 vision heads")
    };
    ensure!(
        (128..=9216).contains(&n)
            && (1..=128).contains(&rows)
            && aicore::valid(ctx.device_id, x, DType::BF16, &[16, rows, key_stride(n)])
            && aicore::valid(ctx.device_id, p, DType::BF16, &[16, rows, n]),
        "invalid vision score buffers"
    );
    let mut args = [
        x.buf.ptr as u64,
        p.buf.ptr as u64,
        (16 * rows) as u64,
        n as u64,
    ];
    unsafe {
        launch_words(
            ctx,
            ctx.custom_aiv.fn_vision_softmax,
            48,
            &mut args,
            "dsv41_vision_softmax",
        )
    }
}

pub(crate) fn ffn(ctx: &DeviceCtx, gu: &Tensor, out: &mut Tensor) -> Result<()> {
    let &[n, 5632] = gu.shape.as_slice() else {
        anyhow::bail!("invalid vision FFN projection")
    };
    ensure!(
        (1..=9216).contains(&n)
            && aicore::valid(ctx.device_id, gu, DType::BF16, &[n, 5632])
            && aicore::valid(ctx.device_id, out, DType::BF16, &[n, 2816]),
        "invalid vision FFN buffers"
    );
    let mut args = [gu.buf.ptr as u64, out.buf.ptr as u64, n as u64];
    unsafe {
        launch_words(
            ctx,
            ctx.custom_aiv.fn_vision_ffn,
            48,
            &mut args,
            "dsv41_vision_ffn",
        )
    }
}

pub(crate) fn down(
    ctx: &mut DeviceCtx,
    input: &Tensor,
    out: &mut Tensor,
    height: i64,
    width: i64,
) -> Result<()> {
    ensure!(
        (1..=9216).contains(&height) && (1..=9216).contains(&width) && height * width <= 9216,
        "invalid vision grid"
    );
    let cells = ((height + 2) / 3) * ((width + 2) / 3);
    ensure!(
        aicore::valid(ctx.device_id, input, DType::BF16, &[height * width, 1024])
            && aicore::valid(ctx.device_id, out, DType::BF16, &[cells, 9216]),
        "invalid downsample buffers"
    );
    // Byte offsets from [row in cell, column in cell, channel] to
    // [channel, row in cell, column in cell] within one padded 3x3 cell.
    let indices: Vec<i32> = (0..9216).map(|i| 2 * ((i % 9) * 1024 + i / 9)).collect();
    let table = ctx.arena_from_slice(&[9216], DType::I32, &indices)?;
    let mut args = [
        input.buf.ptr as u64,
        table.buf.ptr as u64,
        out.buf.ptr as u64,
        height as u64,
        width as u64,
    ];
    unsafe {
        launch_words(
            ctx,
            ctx.custom_aiv.fn_vision_down,
            48,
            &mut args,
            "dsv41_vision_down",
        )
    }
}

pub(crate) fn merge(ctx: &DeviceCtx, input: &Tensor, out: &mut Tensor, tile: i64) -> Result<()> {
    let &[n, 1024] = input.shape.as_slice() else {
        anyhow::bail!("invalid head input")
    };
    ensure!(
        (1..=9216).contains(&n)
            && tile == 128
            && aicore::valid(ctx.device_id, input, DType::BF16, &[n, 1024])
            && aicore::valid(ctx.device_id, out, DType::BF16, &[n, 16, 64]),
        "invalid vision head output"
    );
    let mut args = [
        input.buf.ptr as u64,
        out.buf.ptr as u64,
        n as u64,
        tile as u64,
    ];
    unsafe {
        launch_words(
            ctx,
            ctx.custom_aiv.fn_vision_merge,
            48,
            &mut args,
            "dsv41_vision_merge",
        )
    }
}
