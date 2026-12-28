//! Initialize only after the AIV images have loaded. Publish each handle to
//! DeviceCtx as soon as creation succeeds, so a later failure runs normal Drop.
use super::{check_acl, ffi::*, DType, DeviceCtx, Tensor};
use anyhow::Result;
use std::{ffi::c_void, ptr};

fn stream(name: &str) -> Result<AclrtStream> {
    let mut handle = ptr::null_mut();
    check_acl(unsafe { aclrtCreateStream(&mut handle) }, name)?;
    Ok(handle)
}

fn event(name: &str) -> Result<AclrtEvent> {
    let mut handle = ptr::null_mut();
    // ACL_EVENT_SYNC supports reuse across layers in a captured graph.
    check_acl(unsafe { aclrtCreateEventExWithFlag(&mut handle, 1) }, name)?;
    Ok(handle)
}

fn workspace(bytes: usize, name: &str) -> Result<*mut c_void> {
    let mut buf = ptr::null_mut();
    if bytes > 0 {
        check_acl(
            unsafe { aclrtMalloc(&mut buf, bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
            name,
        )?;
    }
    Ok(buf)
}

impl DeviceCtx {
    pub(super) fn init_streams_and_workspace(&mut self, disable_aux: bool) -> Result<()> {
        self.stream = stream("aclrtCreateStream")?;
        self.aux_stream = if disable_aux {
            self.stream
        } else {
            stream("aclrtCreateStream(aux)")?
        };
        self.ev_fork = event("aclrtCreateEventExWithFlag(fork)")?;
        self.ev_join = event("aclrtCreateEventExWithFlag(join)")?;
        for ev in &mut self.ev_tbo {
            *ev = event("aclrtCreateEventExWithFlag(tbo)")?;
        }
        self.workspace_ptr = workspace(self.workspace_cap, "aclrtMalloc(workspace)")?;
        self.aux_workspace_ptr = workspace(self.aux_workspace_cap, "aclrtMalloc(aux_workspace)")?;
        self.empty_bf16_0 = Some(Tensor::empty(self.device_id, &[0], DType::BF16)?);
        Ok(())
    }
}
