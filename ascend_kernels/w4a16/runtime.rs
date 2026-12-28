//! Mixed 910B2 W4A16 path for count-based routed experts.
//! Shares the current stream's ACLNN workspace. A second microbatch uses
//! its own stream and workspace through the existing context swap.
use super::{check_acl, ffi::*, DType, DeviceCtx, Tensor};
use anyhow::{ensure, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
};

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/w4a16.elf"));
const MAGIC_AICORE: u32 = 0x43554245;
const BLOCKS: u32 = 24;
// Two 768 × 128 BF16/FP16 panels for each of the 24 Cube cores.
// The 512-row stages use a prefix of this space. Every active panel is
// produced on the same stream before it is consumed.
const SCRATCH: usize = BLOCKS as usize * 2 * 768 * 128 * 2;

unsafe extern "C" {
    fn aclrtGetSocName() -> *const c_char;
}

struct Image(AclrtBinHandle);

impl Drop for Image {
    fn drop(&mut self) {
        let _ = unsafe { aclrtBinaryUnLoad(self.0) };
    }
}

pub(super) struct Kernel {
    _image: Image,
    function: AclrtFuncHandle,
    ctrl: u64,
    activation: DType,
}

impl Kernel {
    pub(super) fn load(activation: DType, device: i32) -> Option<Self> {
        let soc = unsafe { aclrtGetSocName() };
        if soc.is_null() {
            return None;
        }
        let soc = unsafe { CStr::from_ptr(soc) };
        if soc.to_bytes() != b"Ascend910B2" || std::env::var_os("OMINIX_W4_DISABLE").is_some() {
            return None;
        }
        match Self::init(activation) {
            Ok(kernel) => Some(kernel),
            Err(err) => {
                if device == 0 {
                    tracing::warn!("Using ACLNN W4A16. Mixed kernel unavailable ({err})");
                }
                None
            }
        }
    }

    fn init(activation: DType) -> Result<Self> {
        // Older CANN runtimes may not export this AscendCL entry point.
        let symbol =
            unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"aclrtGetHardwareSyncAddr".as_ptr()) };
        ensure!(!symbol.is_null(), "hardware sync API unavailable");
        type SyncAddress = unsafe extern "C" fn(*mut *mut c_void) -> AclError;
        // SAFETY: this is the aarch64 AscendCL signature. The runtime
        // is already linked for the lifetime of the device context.
        let get_address: SyncAddress = unsafe { std::mem::transmute(symbol) };
        let mut ctrl = ptr::null_mut();
        check_acl(
            unsafe { get_address(&mut ctrl) },
            "aclrtGetHardwareSyncAddr",
        )?;
        ensure!(!ctrl.is_null(), "no hardware sync address");
        let option = AclrtBinaryLoadOption {
            opt_type: ACL_RT_BINARY_LOAD_OPT_MAGIC,
            value: [MAGIC_AICORE, 0, 0, 0],
        };
        let options = AclrtBinaryLoadOptions {
            options: &option,
            num_opt: 1,
        };
        let mut handle = ptr::null_mut();
        check_acl(
            unsafe {
                aclrtBinaryLoadFromData(IMAGE.as_ptr().cast(), IMAGE.len(), &options, &mut handle)
            },
            "aclrtBinaryLoadFromData(w4a16.elf)",
        )?;
        ensure!(!handle.is_null(), "empty mixed W4A16 image");
        let image = Image(handle);
        let mut function = ptr::null_mut();
        check_acl(
            unsafe {
                aclrtBinaryGetFunction(handle, c"ominix_routed_w4a16".as_ptr(), &mut function)
            },
            "aclrtBinaryGetFunction(ominix_routed_w4a16)",
        )?;
        ensure!(!function.is_null(), "empty mixed W4A16 entry point");
        Ok(Self {
            _image: image,
            function,
            ctrl: ctrl as u64,
            activation,
        })
    }
}

// Dense ND views can have a larger backing allocation (arena scratch).
fn valid(dev: i32, x: &Tensor, ty: DType, shape: &[i64]) -> bool {
    if x.buf.device_id != dev
        || x.buf.ptr.is_null()
        || x.format != ACL_FORMAT_ND
        || x.dtype != ty
        || x.shape != shape
        || x.strides.len() != shape.len()
    {
        return false;
    }
    let mut stride = 1i64;
    for (&n, &step) in shape.iter().zip(&x.strides).rev() {
        if n < 1 || step != stride {
            return false;
        }
        let Some(product) = stride.checked_mul(n) else {
            return false;
        };
        stride = product;
    }
    x.buf.bytes / ty.elem_bytes() >= stride as usize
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
    let (&[m, k], &[e], &[_, n]) = (
        x.shape.as_slice(),
        counts.shape.as_slice(),
        y.shape.as_slice(),
    ) else {
        anyhow::bail!("invalid W4A16 activation or expert count rank");
    };
    let ty = op.activation;
    let Some(g) = group(ty, m, k, n, e) else {
        anyhow::bail!("unsupported W4A16 panel operation ({e} experts, {m} rows, {k} × {n})");
    };
    ensure!(
        !ctx.workspace_ptr.is_null()
            && ctx.workspace_cap >= SCRATCH
            && valid(ctx.device_id, x, ty, &[m, k])
            && valid(ctx.device_id, w, DType::I32, &[e, n / 128, k, 16])
            && valid(ctx.device_id, counts, DType::I64, &[e])
            && valid(ctx.device_id, scales, ty, &[e, n / 128, k / g, 128])
            && valid(ctx.device_id, y, ty, &[m, n]),
        "invalid W4A16 workspace or panel tensor for {m} × {k} × {n}"
    );
    // 64-bit row offsets allow large, unpadded AllToAllV receives.
    // Counts stay on device. Each core stops on a negative or oversize group.
    let mut args = [
        op.ctrl,
        x.buf.ptr as u64,
        w.buf.ptr as u64,
        scales.buf.ptr as u64,
        counts.buf.ptr as u64,
        y.buf.ptr as u64,
        ctx.workspace_ptr as u64,
        e as u64,
        m as u64,
        k as u64,
        n as u64,
        BLOCKS as u64,
    ];
    check_acl(
        unsafe {
            aclrtLaunchKernelWithHostArgs(
                op.function,
                BLOCKS,
                ctx.stream,
                ptr::null_mut(),
                args.as_mut_ptr().cast(),
                std::mem::size_of_val(&args),
                ptr::null_mut(),
                0,
            )
        },
        "aclrtLaunchKernelWithHostArgs(ominix_routed_w4a16)",
    )?;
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
