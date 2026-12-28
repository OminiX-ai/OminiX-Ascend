//! Mixed 910B2 W4A16 path for count-based routed experts.
//! Shares the current stream's ACLNN workspace. A second microbatch uses
//! its own stream and workspace through the existing context swap.
use super::{
    aicore::{self, valid},
    DType, DeviceCtx, Tensor,
};
use anyhow::{ensure, Result};
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/w4a16.elf"));
const BLOCKS: u32 = 24;
// Two 1024 × 128 BF16/FP16 panels for each of the 24 Cube cores.
// The 512- and 768-row stages use a prefix of this space. Every active panel is
// produced on the same stream before it is consumed.
const SCRATCH: usize = BLOCKS as usize * 2 * 1024 * 128 * 2;

pub(super) struct Kernel {
    code: aicore::Kernel,
    activation: DType,
}

impl Kernel {
    pub(super) fn load(activation: DType, device: i32) -> Option<Self> {
        let code =
            aicore::Kernel::mixed(device, "OMINIX_W4_DISABLE", c"ominix_routed_w4a16", IMAGE)?;
        Some(Self { code, activation })
    }
}

fn group(ty: DType, m: i64, k: i64, n: i64, e: i64) -> Option<i64> {
    if !(1..=i32::MAX as i64).contains(&m) {
        return None;
    }
    match (ty, e, k, n) {
        (DType::BF16, 16 | 48, 5120, 4608) | (DType::BF16, 16 | 48, 2304, 5120) => Some(32),
        (DType::F16, 32, 6144, 4096) | (DType::F16, 32, 2048, 6144) => Some(128),
        _ => None,
    }
}

impl DeviceCtx {
    /// Only the device-side packer can produce the panel layout. Other
    /// shapes, CPU conversions and earlier hardware use ordinary ND rows.
    pub(crate) fn w4a16_panel(&self, ty: DType, count: usize, k: usize, n: usize) -> usize {
        if self.mixed_w4.as_ref().is_some_and(|op| op.activation == ty)
            && !self.workspace_ptr.is_null()
            && self.workspace_cap >= SCRATCH
            && group(ty, 1, k as i64, n as i64, count as i64).is_some()
        {
            128
        } else {
            n
        }
    }
}

/// Only the prefix described by the counts is initialized by routing.
/// Return false for native rank-three weights. A panel tensor can never
/// be sent to ACLNN with a different interpretation of the same bytes.
pub(super) fn run(
    ctx: &DeviceCtx,
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    counts: &Tensor,
    y: &mut Tensor,
) -> Result<bool> {
    if w.shape.len() == 3 && scales.shape.len() == 3 {
        return Ok(false);
    }
    let Some(op) = ctx.mixed_w4.as_ref() else {
        anyhow::bail!("panel weights require the mixed W4A16 kernel");
    };
    let (&[m, k], &[length], &[_, n]) = (
        x.shape.as_slice(),
        counts.shape.as_slice(),
        y.shape.as_slice(),
    ) else {
        anyhow::bail!("invalid W4A16 activation or expert count rank");
    };
    let ty = op.activation;
    let Some(&e) = w.shape.first() else {
        anyhow::bail!("invalid panel weights")
    };
    let sparse = length == 36 && matches!((ty, e, m), (DType::F16, 32, 8));
    ensure!(length == e || sparse, "unexpected group length");
    let Some(g) = group(ty, m, k, n, e) else {
        anyhow::bail!("unsupported W4A16 panel operation ({e} experts, {m} rows, {k} × {n})");
    };
    ensure!(
        !ctx.workspace_ptr.is_null()
            && ctx.workspace_cap >= SCRATCH
            && valid(ctx.device_id, x, ty, &[m, k])
            && valid(ctx.device_id, w, DType::I32, &[e, n / 128, k, 16])
            && valid(ctx.device_id, counts, DType::I64, &[length])
            && valid(ctx.device_id, scales, ty, &[e, n / 128, k / g, 128])
            && valid(ctx.device_id, y, ty, &[m, n]),
        "invalid W4A16 workspace or panel tensor for {m} × {k} × {n}"
    );
    // 64-bit row offsets allow large, unpadded AllToAllV receives.
    // Counts stay on device. Each core stops on a negative or oversize group.
    let mut route = counts.buf.ptr as u64;
    let mut banks = e;
    if sparse {
        // The dispatch kernel keeps the subgroup counts intact, then
        // appends a 32-byte block containing the active expert bits.
        route += (e * 8) as u64;
        banks = -e;
        if ctx.device_id == 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("W4 bitmap selected, experts={e} rows={m}"));
        }
    }
    let mut args = [
        op.code.ctrl,
        x.buf.ptr as u64,
        w.buf.ptr as u64,
        scales.buf.ptr as u64,
        route,
        y.buf.ptr as u64,
        ctx.workspace_ptr as u64,
        banks as u64,
        m as u64,
        k as u64,
        n as u64,
        BLOCKS as u64,
    ];
    op.code.launch(ctx.stream, BLOCKS, &mut args)?;
    if ctx.device_id == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "Mixed W4A16 launched on 910B2 (panel=128, capacity={m}, K={k}, N={n}, experts={e})"
            )
        });
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::super::ffi::ACL_FORMAT_ND;
    use super::*;
    #[test]
    fn padded_and_cross_device_views_fall_back() {
        let mut view = Tensor {
            buf: super::super::DeviceBuf {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
                bytes: 64,
                device_id: 3,
                owned: false,
            },
            dtype: DType::F16,
            format: ACL_FORMAT_ND,
            shape: vec![2, 8],
            storage_shape: vec![2, 8],
            strides: vec![8, 1],
        };
        assert!(valid(3, &view, DType::F16, &[2, 8]));
        assert!(!valid(2, &view, DType::F16, &[2, 8]));
        assert!(!valid(3, &view, DType::BF16, &[2, 8]));
        assert!(!valid(3, &view, DType::F16, &[8, 2]));
        view.strides[0] = 16;
        assert!(!valid(3, &view, DType::F16, &[2, 8]));
        view.strides[0] = 8;
        view.buf.bytes = 31;
        assert!(!valid(3, &view, DType::F16, &[2, 8]));
        view.buf.bytes = 32;
        view.buf.ptr = std::ptr::null_mut();
        assert!(!valid(3, &view, DType::F16, &[2, 8]));
    }

    #[test]
    fn supported_groups() {
        assert_eq!(group(DType::BF16, 1, 5120, 4608, 48), Some(32));
        assert_eq!(group(DType::BF16, 768, 2304, 5120, 48), Some(32));
        assert_eq!(group(DType::F16, 8, 6144, 4096, 32), Some(128));
        assert_eq!(group(DType::F16, 64, 2048, 6144, 32), Some(128));
        assert_eq!(group(DType::BF16, 0, 5120, 4608, 48), None);
        assert_eq!(group(DType::BF16, 16384, 5120, 4608, 48), Some(32));
        assert_eq!(group(DType::F16, 16384, 2048, 6144, 32), Some(128));
        assert_eq!(group(DType::BF16, 16385, 5120, 4608, 48), Some(32));
        assert_eq!(group(DType::BF16, 6, 2304, 5120, 16), Some(32));
        assert_eq!(group(DType::BF16, 6, 5120, 4608, 16), Some(32));
        assert_eq!(
            group(DType::BF16, i32::MAX as i64, 5120, 4608, 48),
            Some(32)
        );
        assert_eq!(
            group(DType::BF16, i32::MAX as i64 + 1, 5120, 4608, 48),
            None
        );
        assert_eq!(group(DType::F16, 24, 5120, 4608, 48), None);
        assert_eq!(group(DType::BF16, 1, 2304, 5120, 24), None);
        assert_eq!(group(DType::F16, 8, 6144, 4096, 64), None);
    }
}
