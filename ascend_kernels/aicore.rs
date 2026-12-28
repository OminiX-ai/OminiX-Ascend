//! Checked loading and launch for 910B2 AI Core ELF images.
//! A failed load leaves the corresponding operation on its native path.
use super::{check_acl, ffi::*, DType, Tensor};
use anyhow::{ensure, Context, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
};

const MAGIC_AICORE: u32 = 0x43554245;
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
    pub(super) ctrl: u64,
    name: &'static CStr,
}

impl Kernel {
    pub(super) fn mixed(
        device: i32,
        disable: &str,
        name: &'static CStr,
        data: &'static [u8],
    ) -> Option<Self> {
        Self::load(device, disable, name, data, MAGIC_AICORE)
    }

    /// All launch arguments are 64-bit scalar values or device pointers.
    /// The caller checks tensor layouts and dimensions before dispatch.
    pub(super) fn launch(&self, stream: AclrtStream, blocks: u32, args: &mut [u64]) -> Result<()> {
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    self.function,
                    blocks,
                    stream,
                    ptr::null_mut(),
                    args.as_mut_ptr().cast(),
                    std::mem::size_of_val(args),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs",
        )
        .with_context(|| format!("launch {:?}", self.name))
    }

    pub(super) fn load(
        device: i32,
        disable: &str,
        name: &'static CStr,
        data: &'static [u8],
        magic: u32,
    ) -> Option<Self> {
        let soc = unsafe { aclrtGetSocName() };
        if soc.is_null() {
            return None;
        }
        let soc = unsafe { CStr::from_ptr(soc) };
        if soc.to_bytes() != b"Ascend910B2" || std::env::var_os(disable).is_some() {
            return None;
        }
        match Self::init(name, data, magic) {
            Ok(kernel) => Some(kernel),
            Err(err) => {
                if device == 0 {
                    tracing::warn!("Using ACLNN. Kernel {name:?} unavailable ({err})");
                }
                None
            }
        }
    }

    fn sync_address() -> Result<u64> {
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
        Ok(ctrl as u64)
    }

    fn init(name: &'static CStr, data: &[u8], magic: u32) -> Result<Self> {
        let ctrl = if magic == MAGIC_AICORE {
            Self::sync_address()?
        } else {
            0
        };
        let option = AclrtBinaryLoadOption {
            opt_type: ACL_RT_BINARY_LOAD_OPT_MAGIC,
            value: [magic, 0, 0, 0],
        };
        let options = AclrtBinaryLoadOptions {
            options: &option,
            num_opt: 1,
        };
        let mut handle = ptr::null_mut();
        check_acl(
            unsafe {
                aclrtBinaryLoadFromData(data.as_ptr().cast(), data.len(), &options, &mut handle)
            },
            "aclrtBinaryLoadFromData(kernel)",
        )?;
        ensure!(!handle.is_null(), "empty device image");
        let image = Image(handle);
        let mut function = ptr::null_mut();
        check_acl(
            unsafe { aclrtBinaryGetFunction(handle, name.as_ptr(), &mut function) },
            "aclrtBinaryGetFunction(kernel)",
        )?;
        ensure!(!function.is_null(), "empty device entry point");
        Ok(Self {
            _image: image,
            function,
            ctrl,
            name,
        })
    }
}

// Dense ND views can have a larger backing allocation (arena scratch).
pub(super) fn valid(dev: i32, x: &Tensor, ty: DType, shape: &[i64]) -> bool {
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
