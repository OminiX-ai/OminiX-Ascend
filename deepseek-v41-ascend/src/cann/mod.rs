pub mod ffi;
#[path = "../../../ascend_kernels/aicore.rs"]
mod aicore;
#[path = "../../../ascend_kernels/w4a16/runtime.rs"]
mod w4a16;

pub use ffi::HcclRootInfo;
use anyhow::{bail, Context, Result};
use ffi::*;
use std::ffi::{c_void, CStr, CString};
use std::ptr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    I64,
    I4,
    Bool,
}

impl DType {
    pub fn to_acl(self) -> i32 {
        match self {
            DType::F32 => ACL_FLOAT,
            DType::F16 => ACL_FLOAT16,
            DType::BF16 => ACL_BF16,
            DType::I8 => ACL_INT8,
            DType::U8 => ACL_UINT8,
            DType::I32 => ACL_INT32,
            DType::I64 => ACL_INT64,
            DType::I4 => ACL_INT4,
            DType::Bool => ACL_BOOL,
        }
    }

    pub fn to_hccl(self) -> i32 {
        match self {
            DType::F32 => HCCL_DATA_TYPE_FP32,
            DType::F16 => HCCL_DATA_TYPE_FP16,
            DType::BF16 => HCCL_DATA_TYPE_BFP16,
            DType::I8 | DType::I4 => HCCL_DATA_TYPE_INT8,
            DType::U8 => HCCL_DATA_TYPE_UINT8,
            DType::I32 => HCCL_DATA_TYPE_INT32,
            DType::I64 => HCCL_DATA_TYPE_INT64,
            DType::Bool => HCCL_DATA_TYPE_INT8,
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 | DType::I4 | DType::Bool => 1,
            DType::I64 => 8,
        }
    }
}

pub fn last_acl_err() -> String {
    unsafe {
        let p = aclGetRecentErrMsg();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

#[inline]
pub fn check_acl(code: AclError, ctx: &str) -> Result<()> {
    if code == ACL_SUCCESS {
        Ok(())
    } else {
        let msg = last_acl_err();
        bail!("ACL error {code} in {ctx}: {msg}")
    }
}

#[inline]
pub fn check_aclnn(code: AclnnStatus, ctx: &str) -> Result<()> {
    if code == ACLNN_SUCCESS {
        Ok(())
    } else {
        let msg = last_acl_err();
        bail!("ACLNN error {code} in {ctx}: {msg}")
    }
}

#[inline]
pub fn check_hccl(code: HcclResult, ctx: &str) -> Result<()> {
    if code == HCCL_SUCCESS {
        Ok(())
    } else {
        let s = unsafe {
            let p = HcclGetErrorString(code);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        let msg = last_acl_err();
        bail!("HCCL error {code} ({s}) in {ctx}: {msg}")
    }
}

/// Set CANN runtime environment variables before `aclInit` (zero Python needed).
pub fn init_cann_env() {
    let cann_home = std::env::var("ASCEND_HOME_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            ["/usr/local/Ascend/ascend-toolkit/latest", "/data/cann/cann-9.3.0.P257"]
                .into_iter()
                .find(|p| std::path::Path::new(p).exists())
                .map(String::from)
        })
        .unwrap_or_else(|| "/usr/local/Ascend/ascend-toolkit/latest".to_string());
    let pairs = [
        ("ASCEND_HOME_PATH", cann_home.clone()),
        ("ASCEND_TOOLKIT_HOME", cann_home.clone()),
        ("ASCEND_OPP_PATH", format!("{cann_home}/opp")),
        ("ASCEND_AICPU_PATH", cann_home.clone()),
        ("HCCL_OP_EXPANSION_MODE", "AIV".to_string()),
        ("HCCL_INTRA_ROCE_ENABLE", "1".to_string()),
        ("HCCL_DETERMINISTIC", "true".to_string()),
        ("TASK_QUEUE_ENABLE", "1".to_string()),
        ("ACLNN_CACHE_LIMIT", "100000".to_string()),
    ];
    for (k, v) in pairs {
        if std::env::var_os(k).is_none() {
            unsafe { std::env::set_var(k, v) };
        }
    }
}

/// Process-global ACL runtime guard.
pub struct AclRuntime;

impl AclRuntime {
    pub fn init() -> Result<Self> {
        init_cann_env();
        let rc = unsafe { aclInit(ptr::null()) };
        // ACL_ERROR_REPEAT_INITIALIZE = 100002 is harmless
        if rc != ACL_SUCCESS && rc != 100002 {
            check_acl(rc, "aclInit")?;
        }
        if let Ok(v) = std::env::var("DSV41_ACL_DET") {
            if let Ok(val) = v.parse::<i64>() {
                check_acl(
                    unsafe { aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, val) },
                    "aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC)",
                )?;
                tracing::info!("CANN ACL_OPT_DETERMINISTIC set to {val}");
            }
        }
        if std::env::var("DSV41_EARLY_START").map(|v| v == "1").unwrap_or(false) {
            let er = unsafe { aclrtSetSysParamOpt(ACL_OPT_ENABLE_KERNEL_EARLY_START, 1) };
            tracing::info!("CANN ACL_OPT_ENABLE_KERNEL_EARLY_START=1 -> rc={er}");
        }
        Ok(Self)
    }

    pub fn device_count() -> Result<u32> {
        let mut count = 0u32;
        check_acl(unsafe { aclrtGetDeviceCount(&mut count) }, "aclrtGetDeviceCount")?;
        Ok(count)
    }
}

impl Drop for AclRuntime {
    fn drop(&mut self) {
        let _ = unsafe { aclFinalize() };
    }
}

/// Per-device execution context + main/aux streams + dedicated workspaces + bump HBM arenas (eager + graph).
static DSV41_AIV_KERNELS_ELF: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/dsv41_aiv_kernels.elf"));

/// Standalone Ascend C (`dav-c220-vec`) AIV kernels loaded once per NPU device.
pub struct CustomAivKernels {
    pub bin_handle: AclrtBinHandle,
    pub fn_router: AclrtFuncHandle,
    pub fn_router_pack_ep8_i8: AclrtFuncHandle,
    pub fn_unpack_mask_i8: AclrtFuncHandle,
    pub fn_router_pack_ep8_bf16: AclrtFuncHandle,
    pub fn_unpack_mask_bf16: AclrtFuncHandle,
    pub fn_rms_norm_bf16_i8: AclrtFuncHandle,
    pub fn_engram_gate: AclrtFuncHandle,
    pub fn_mhc_collapse: AclrtFuncHandle,
    pub fn_routed_swiglu: AclrtFuncHandle,
    pub fn_clipped_swiglu_quant_i8: AclrtFuncHandle,
    pub fn_qli_prep: AclrtFuncHandle,
    pub fn_c2_pool_norm: AclrtFuncHandle,
    pub fn_partial_rope: AclrtFuncHandle,
    pub fn_store_compressed: AclrtFuncHandle,
    pub fn_cast_f32_argmax: AclrtFuncHandle,
    pub fn_fp8_to_i8: AclrtFuncHandle,
    pub fn_fp8_pack_nz: AclrtFuncHandle,
    pub fn_bf16_pack_nz: AclrtFuncHandle,
    pub fn_fp8_bf16: AclrtFuncHandle,
    pub fn_expert_pack: AclrtFuncHandle,
    pub fn_top1_bf16: AclrtFuncHandle,
    pub fn_markov_local_argmax: AclrtFuncHandle,
    pub fn_recv_metadata: AclrtFuncHandle,
    pub fn_markov_select: AclrtFuncHandle,
    pub fn_engram_gate_quarot: AclrtFuncHandle,
    pub fn_kv_norm_rope_scatter: AclrtFuncHandle,
    pub fn_mhc_collapse_norm: AclrtFuncHandle,
    pub fn_mhc_post_collapse_norm: AclrtFuncHandle,
    pub fn_dispatch_one: AclrtFuncHandle,
    pub fn_post_columns: AclrtFuncHandle,
    pub fn_pack_live_bf16_384: AclrtFuncHandle,
    pub fn_router_pack_ep8_bf16_384: AclrtFuncHandle,
    pub fn_unpack_mask_bf16_384: AclrtFuncHandle,
    pub fn_unpack_route_small_bf16: AclrtFuncHandle,
    pub fn_dspark_unpack_route_bf16: AclrtFuncHandle,
}

impl CustomAivKernels {
    pub fn load() -> Result<Self> {
        let opt = AclrtBinaryLoadOption {
            opt_type: ACL_RT_BINARY_LOAD_OPT_MAGIC,
            value: [ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE, 0, 0, 0],
        };
        let opts = AclrtBinaryLoadOptions {
            options: &opt,
            num_opt: 1,
        };
        let mut bin_handle: AclrtBinHandle = ptr::null_mut();
        check_acl(
            unsafe {
                aclrtBinaryLoadFromData(
                    DSV41_AIV_KERNELS_ELF.as_ptr() as *const c_void,
                    DSV41_AIV_KERNELS_ELF.len(),
                    &opts,
                    &mut bin_handle,
                )
            },
            "aclrtBinaryLoadFromData(dsv41_aiv_kernels.elf, VECTOR_CORE)",
        )?;

        let get_fn = |name: &str| -> Result<AclrtFuncHandle> {
            let cname = CString::new(name)?;
            let mut fh: AclrtFuncHandle = ptr::null_mut();
            check_acl(
                unsafe { aclrtBinaryGetFunction(bin_handle, cname.as_ptr(), &mut fh) },
                &format!("aclrtBinaryGetFunction({name})"),
            )?;
            Ok(fh)
        };

        let kernels = Self::resolve(bin_handle, get_fn);
        if kernels.is_err() {
            // A partial table will never reach DeviceCtx::drop.
            let _ = unsafe { aclrtBinaryUnLoad(bin_handle) };
        }
        kernels
    }

    fn resolve(
        bin_handle: AclrtBinHandle,
        get_fn: impl Fn(&str) -> Result<AclrtFuncHandle>,
    ) -> Result<Self> {
        Ok(Self {
            bin_handle,
            fn_router: get_fn("dsv41_fused_router")?,
            fn_router_pack_ep8_i8: get_fn("dsv41_fused_router_pack_ep8_i8")?,
            fn_unpack_mask_i8: get_fn("dsv41_fused_unpack_mask_i8")?,
            fn_router_pack_ep8_bf16: get_fn("dsv41_fused_router_pack_ep8_bf16")?,
            fn_unpack_mask_bf16: get_fn("dsv41_fused_unpack_mask_bf16")?,
            fn_rms_norm_bf16_i8: get_fn("dsv41_fused_rms_norm_bf16_i8")?,
            fn_engram_gate: get_fn("dsv41_fused_engram_gate")?,
            fn_mhc_collapse: get_fn("dsv41_fused_mhc_collapse")?,
            fn_routed_swiglu: get_fn("dsv41_routed_swiglu_bf16")?,
            fn_clipped_swiglu_quant_i8: get_fn("dsv41_fused_clipped_swiglu_quant_i8")?,
            fn_qli_prep: get_fn("dsv41_fused_qli_prep")?,
            fn_c2_pool_norm: get_fn("dsv41_fused_c2_pool_norm")?,
            fn_partial_rope: get_fn("dsv41_partial_rope")?,
            fn_store_compressed: get_fn("dsv41_store_compressed")?,
            fn_fp8_to_i8: get_fn("fp8_to_i8")?,
            fn_fp8_pack_nz: get_fn("fp8_pack_nz")?,
            fn_bf16_pack_nz: get_fn("bf16_pack_nz")?,
            fn_fp8_bf16: get_fn("dsv41_fp8_bf16")?,
            fn_expert_pack: get_fn("dsv41_expert_pack")?,
            fn_top1_bf16: get_fn("dsv41_top1_bf16")?,
            fn_cast_f32_argmax: get_fn("dsv41_fused_cast_f32_argmax")?,
            fn_markov_local_argmax: get_fn("dsv41_fused_markov_local_argmax")?,
            fn_recv_metadata: get_fn("dsv41_recv_metadata")?,
            fn_markov_select: get_fn("dsv41_markov_select")?,
            fn_engram_gate_quarot: get_fn("dsv41_fused_engram_gate_quarot")?,
            fn_kv_norm_rope_scatter: get_fn("dsv41_fused_kv_norm_rope_scatter")?,
            fn_mhc_collapse_norm: get_fn("dsv41_fused_mhc_collapse_norm")?,
            fn_mhc_post_collapse_norm: get_fn("dsv41_fused_mhc_post_collapse_norm")?,
            fn_dispatch_one: get_fn("dsv41_dispatch_one")?,
            fn_post_columns: get_fn("dsv41_post_columns")?,
            fn_pack_live_bf16_384: get_fn("dsv41_pack_live_bf16_384")?,
            fn_router_pack_ep8_bf16_384: get_fn("dsv41_fused_router_pack_ep8_bf16_384")?,
            fn_unpack_route_small_bf16: get_fn("dsv41_unpack_route_small_bf16")?,
            fn_dspark_unpack_route_bf16: get_fn("dsv41_dspark_unpack_route_bf16")?,
            fn_unpack_mask_bf16_384: get_fn("dsv41_fused_unpack_mask_bf16_384")?,
        })
    }
}

// Exercise the complete lookup list without initializing CANN or a device.
// The installed CANN linker emits NUL-delimited kernel symbol names.
#[test]
fn aiv_lookup_names_are_in_the_linked_image() {
    let names: std::collections::HashSet<_> = DSV41_AIV_KERNELS_ELF
        .split(|&byte| byte == 0)
        .collect();
    CustomAivKernels::resolve(ptr::null_mut(), |name| {
        anyhow::ensure!(names.contains(name.as_bytes()), "missing AIV symbol {name}");
        Ok(ptr::null_mut())
    })
    .unwrap();
}

pub struct DeviceCtx {
    pub device_id: i32,
    pub stream: AclrtStream,
    pub aux_stream: AclrtStream,
    pub ev_fork: AclrtEvent,
    pub ev_join: AclrtEvent,
    /// Six capturable `ACL_EVENT_SYNC` events for TBO (Two-Batch Overlap) ping-pong between `stream` & `aux_stream`.
    pub ev_tbo: [AclrtEvent; 6],
    pub workspace_ptr: *mut c_void,
    pub workspace_cap: usize,
    pub aux_workspace_ptr: *mut c_void,
    pub aux_workspace_cap: usize,
    pub workspace_gen: u64,
    pub arena_ptr: *mut c_void,
    pub arena_cap: usize,
    pub arena_off: usize,
    /// Persistent scratch arena exclusively for AclGraph-captured decode intermediates
    /// (disjoint from eager `arena` and shared safely across all decode buckets).
    pub graph_arena_ptr: *mut c_void,
    pub graph_arena_cap: usize,
    pub graph_arena_off: usize,
    pub use_graph_arena: bool,
    /// Persistent 0-element BF16 tensor required by QLI V3 / QSLI (`sparseValuesOut`), never freed mid-stream.
    pub empty_bf16_0: Option<Tensor>,
    /// Persistent page-locked host staging buffer for zero-stall eager prefill async H2D uploads.
    pub eager_pinned: Option<PinnedBuf<u8>>,
    pub eager_pinned_off: usize,
    /// Standalone custom Ascend C (`dav-c220-vec`) fused AIV kernels loaded on this NPU.
    pub custom_aiv: CustomAivKernels,
    mixed_w4: Option<w4a16::Kernel>,
    enable_dispatch_one: bool,
    enable_columns: bool,
    /// Shared unified Ascend C AIV kernels from `ominix-aiv-kernels`.
    pub shared_aiv: ominix_aiv::AivKernels,
}

unsafe impl Send for DeviceCtx {}

impl DeviceCtx {
    pub fn new(device_id: i32, workspace_bytes: usize) -> Result<Self> {
        check_acl(unsafe { aclrtSetDevice(device_id) }, "aclrtSetDevice")?;
        let mut stream: AclrtStream = ptr::null_mut();
        check_acl(unsafe { aclrtCreateStream(&mut stream) }, "aclrtCreateStream")?;
        let mut aux_stream: AclrtStream = ptr::null_mut();
        check_acl(unsafe { aclrtCreateStream(&mut aux_stream) }, "aclrtCreateStream(aux)")?;
        let mut ev_fork: AclrtEvent = ptr::null_mut();
        let mut ev_join: AclrtEvent = ptr::null_mut();
        // ACL_EVENT_SYNC (0x1) with CreateEventExWithFlag enables natural multi-layer reuse inside AclGraph!
        check_acl(unsafe { aclrtCreateEventExWithFlag(&mut ev_fork, 0x0000_0001) }, "aclrtCreateEventExWithFlag(fork)")?;
        check_acl(unsafe { aclrtCreateEventExWithFlag(&mut ev_join, 0x0000_0001) }, "aclrtCreateEventExWithFlag(join)")?;
        let mut ev_tbo: [AclrtEvent; 6] = [ptr::null_mut(); 6];
        for ev in &mut ev_tbo {
            check_acl(
                unsafe { aclrtCreateEventExWithFlag(ev, 0x0000_0001) },
                "aclrtCreateEventExWithFlag(tbo)",
            )?;
        }
        let mut ws: *mut c_void = ptr::null_mut();
        if workspace_bytes > 0 {
            check_acl(
                unsafe { aclrtMalloc(&mut ws, workspace_bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
                "aclrtMalloc(workspace)",
            )?;
        }
        // Match main workspace up to 512 MiB (min 128 MiB) so aux_stream (TBO MB1 W4A16/W4A8 + shared experts)
        // never reallocates after KvCachePool sizing or invalidates captured AclGraphs!
        let aux_ws_bytes = workspace_bytes.clamp(128 * 1024 * 1024, 512 * 1024 * 1024);
        let mut aux_ws: *mut c_void = ptr::null_mut();
        check_acl(
            unsafe { aclrtMalloc(&mut aux_ws, aux_ws_bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
            "aclrtMalloc(aux_workspace)",
        )?;
        let empty_bf16_0 = Tensor::empty(device_id, &[0], DType::BF16)?;
        let custom_aiv = CustomAivKernels::load()?;
        let shared_aiv = ominix_aiv::AivKernels::load().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            device_id,
            stream,
            aux_stream,
            ev_fork,
            ev_join,
            ev_tbo,
            workspace_ptr: ws,
            workspace_cap: workspace_bytes,
            aux_workspace_ptr: aux_ws,
            aux_workspace_cap: aux_ws_bytes,
            workspace_gen: 0,
            arena_ptr: ptr::null_mut(),
            arena_cap: 0,
            arena_off: 0,
            graph_arena_ptr: ptr::null_mut(),
            graph_arena_cap: 0,
            graph_arena_off: 0,
            use_graph_arena: false,
            empty_bf16_0: Some(empty_bf16_0),
            eager_pinned: None,
            eager_pinned_off: 0,
            custom_aiv,
            mixed_w4: w4a16::Kernel::load(DType::BF16, device_id),
            enable_dispatch_one: std::env::var("DSV41_DISPATCH_ONE").as_deref() == Ok("1")
                && std::env::var_os("DSV41_DISPATCH_ONE_DISABLE").is_none(),
            enable_columns: std::env::var("DSV41_COLUMNS").as_deref() == Ok("1")
                && std::env::var_os("DSV41_COLUMNS_DISABLE").is_none(),
            shared_aiv,
        })
    }

    /// Fork `aux_stream` to wait on current point of `main_stream` (capturable in `AclGraph`).
    #[inline]
    pub fn fork_aux(&self) -> Result<()> {
        check_acl(unsafe { aclrtRecordEvent(self.ev_fork, self.stream) }, "aclrtRecordEvent(fork)")?;
        check_acl(
            unsafe { aclrtStreamWaitEvent(self.aux_stream, self.ev_fork) },
            "aclrtStreamWaitEvent(fork)",
        )
    }

    /// Join `aux_stream` back into `main_stream` (capturable in `AclGraph`).
    #[inline]
    pub fn join_aux(&self) -> Result<()> {
        check_acl(
            unsafe { aclrtRecordEvent(self.ev_join, self.aux_stream) },
            "aclrtRecordEvent(join)",
        )?;
        check_acl(
            unsafe { aclrtStreamWaitEvent(self.stream, self.ev_join) },
            "aclrtStreamWaitEvent(join)",
        )
    }

    #[inline]
    pub fn tbo_record_main(&self, idx: usize) -> Result<()> {
        check_acl(
            unsafe { aclrtRecordEvent(self.ev_tbo[idx], self.stream) },
            "aclrtRecordEvent(tbo_main)",
        )
    }

    #[inline]
    pub fn tbo_wait_aux(&self, idx: usize) -> Result<()> {
        check_acl(
            unsafe { aclrtStreamWaitEvent(self.aux_stream, self.ev_tbo[idx]) },
            "aclrtStreamWaitEvent(tbo_aux)",
        )
    }

    #[inline]
    pub fn tbo_record_aux(&self, idx: usize) -> Result<()> {
        check_acl(
            unsafe { aclrtRecordEvent(self.ev_tbo[idx], self.aux_stream) },
            "aclrtRecordEvent(tbo_aux)",
        )
    }

    #[inline]
    pub fn tbo_wait_main(&self, idx: usize) -> Result<()> {
        check_acl(
            unsafe { aclrtStreamWaitEvent(self.stream, self.ev_tbo[idx]) },
            "aclrtStreamWaitEvent(tbo_main)",
        )
    }

    /// Temporarily redirect `self.stream` & `self.workspace` to `aux_stream` & `aux_workspace`
    /// so independent kernels (e.g. W8A8 `shared_experts`) overlap concurrently with HCCL on `main_stream`.
    #[inline]
    pub fn with_aux_stream<F, R>(&mut self, f: F) -> Result<R>
    where
        F: FnOnce(&mut Self) -> Result<R>,
    {
        std::mem::swap(&mut self.stream, &mut self.aux_stream);
        std::mem::swap(&mut self.workspace_ptr, &mut self.aux_workspace_ptr);
        std::mem::swap(&mut self.workspace_cap, &mut self.aux_workspace_cap);
        let res = f(self);
        std::mem::swap(&mut self.stream, &mut self.aux_stream);
        std::mem::swap(&mut self.workspace_ptr, &mut self.aux_workspace_ptr);
        std::mem::swap(&mut self.workspace_cap, &mut self.aux_workspace_cap);
        res
    }

    /// Pre-allocate a persistent HBM bump arena exclusively for `AclGraph` decode intermediates.
    pub fn init_graph_arena(&mut self, bytes: usize) -> Result<()> {
        if !self.graph_arena_ptr.is_null() {
            self.sync()?;
            check_acl(unsafe { aclrtFree(self.graph_arena_ptr) }, "aclrtFree(graph_arena)")?;
            self.graph_arena_ptr = ptr::null_mut();
            self.graph_arena_cap = 0;
            self.graph_arena_off = 0;
        }
        if bytes > 0 {
            check_acl(
                unsafe { aclrtMalloc(&mut self.graph_arena_ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
                "aclrtMalloc(graph_arena)",
            )?;
            self.graph_arena_cap = bytes;
            self.graph_arena_off = 0;
        }
        Ok(())
    }

    #[inline]
    pub fn set_use_graph_arena(&mut self, enable: bool) {
        self.use_graph_arena = enable;
        if enable {
            self.graph_arena_off = 0;
        }
    }

    /// Pre-allocate a persistent HBM bump arena used for all step/layer activation buffers
    /// (zero `aclrtMalloc`/`aclrtFree` during forward steps, zero async memory-reuse races!).
    pub fn init_arena(&mut self, bytes: usize) -> Result<()> {
        if !self.arena_ptr.is_null() {
            self.sync()?;
            check_acl(unsafe { aclrtFree(self.arena_ptr) }, "aclrtFree(arena)")?;
            self.arena_ptr = ptr::null_mut();
            self.arena_cap = 0;
            self.arena_off = 0;
        }
        if bytes > 0 {
            check_acl(
                unsafe { aclrtMalloc(&mut self.arena_ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
                "aclrtMalloc(arena)",
            )?;
            self.arena_cap = bytes;
            self.arena_off = 0;
        }
        Ok(())
    }

    #[inline]
    pub fn arena_mark(&self) -> usize {
        if self.use_graph_arena {
            self.graph_arena_off
        } else {
            self.arena_off
        }
    }

    /// Reset active arena bump pointer back to `mark`.
    /// Safe when either (a) `self.sync()` completed after ops using `>= mark`, or
    /// (b) all ops between marks are strictly device-to-device on `self.stream` (zero host H2D writes to `>= mark`).
    #[inline]
    pub fn arena_reset_to(&mut self, mark: usize) {
        if self.use_graph_arena {
            debug_assert!(mark <= self.graph_arena_cap);
            self.graph_arena_off = mark;
        } else {
            debug_assert!(mark <= self.arena_cap);
            self.arena_off = mark;
        }
    }

    /// Allocate a 512-byte aligned, non-owning `Tensor` slice from the active bump arena (O(1), zero driver calls).
    pub fn arena_alloc(&mut self, shape: &[i64], dtype: DType) -> Result<Tensor> {
        let numel: i64 = shape.iter().product::<i64>().max(1);
        let raw_bytes = (numel as usize) * dtype.elem_bytes();
        let alloc_bytes = ((raw_bytes.max(64) + 511) / 512) * 512;
        let (base_ptr, cap, off_ref, name) = if self.use_graph_arena {
            (self.graph_arena_ptr, self.graph_arena_cap, &mut self.graph_arena_off, "graph_arena")
        } else {
            (self.arena_ptr, self.arena_cap, &mut self.arena_off, "arena")
        };
        if base_ptr.is_null() {
            return Tensor::empty(self.device_id, shape, dtype);
        }
        let off = (*off_ref + 511) & !511;
        if off + alloc_bytes > cap {
            bail!(
                "Device {} {name} OOM: need {} + {} > cap {} MiB (shape={:?}, dtype={:?})",
                self.device_id,
                off,
                alloc_bytes,
                cap / (1024 * 1024),
                shape,
                dtype
            );
        }
        *off_ref = off + alloc_bytes;
        let ptr = unsafe { (base_ptr as *mut u8).add(off) as *mut c_void };
        let strides = contiguous_strides(shape);
        Ok(Tensor {
            buf: DeviceBuf {
                ptr,
                bytes: alloc_bytes,
                device_id: self.device_id,
                owned: false,
            },
            shape: shape.to_vec(),
            strides,
            storage_shape: shape.to_vec(),
            dtype,
            format: ACL_FORMAT_ND,
        })
    }

    pub fn arena_zeros(&mut self, shape: &[i64], dtype: DType) -> Result<Tensor> {
        let t = self.arena_alloc(shape, dtype)?;
        check_acl(
            unsafe { aclrtMemsetAsync(t.buf.ptr, t.buf.bytes, 0, t.buf.bytes, self.stream) },
            "aclrtMemsetAsync(arena)",
        )?;
        Ok(t)
    }

    /// Allocate a fresh bump slice (guaranteed unused by any in-flight kernel since last sync!)
    /// and copy `data` from host into it.
    pub fn arena_from_slice<T>(&mut self, shape: &[i64], dtype: DType, data: &[T]) -> Result<Tensor> {
        let t = self.arena_alloc(shape, dtype)?;
        t.buf.copy_from_host(data)?;
        Ok(t)
    }

    /// Reset page-locked eager H2D staging offset back to 0 (safe after `self.sync()`).
    #[inline]
    pub fn reset_eager_pinned(&mut self) {
        self.eager_pinned_off = 0;
    }

    /// Allocate a fresh bump slice and upload `data` via asynchronous page-locked DMA (`aclrtMemcpyAsync`).
    /// Eliminates synchronous PCIe round-trip stalls across the ~20 metadata/input uploads per eager prefill!
    pub fn arena_from_slice_async<T>(&mut self, shape: &[i64], dtype: DType, data: &[T]) -> Result<Tensor> {
        let t = self.arena_alloc(shape, dtype)?;
        let nbytes = std::mem::size_of_val(data);
        if nbytes == 0 {
            return Ok(t);
        }
        let need_off = (self.eager_pinned_off + 63) & !63;
        let need_total = need_off + nbytes;
        let cur_cap = self.eager_pinned.as_ref().map(|b| b.len()).unwrap_or(0);
        if need_total > cur_cap {
            if cur_cap > 0 {
                // Wait for any earlier in-flight async H2Ds before replacing the pinned buffer
                self.sync()?;
            }
            let new_cap = need_total.max(32 * 1024 * 1024).next_power_of_two();
            self.eager_pinned = Some(PinnedBuf::alloc_uninit(new_cap)?);
            self.eager_pinned_off = 0;
        }
        let off = (self.eager_pinned_off + 63) & !63;
        let pbuf = self.eager_pinned.as_mut().unwrap();
        let src_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, nbytes) };
        pbuf.as_mut_slice()[off..off + nbytes].copy_from_slice(src_bytes);
        let dst_slice = &pbuf.as_slice()[off..off + nbytes];
        t.buf.copy_from_host_async(dst_slice, self.stream)?;
        self.eager_pinned_off = off + nbytes;
        Ok(t)
    }

    pub fn set_current(&self) -> Result<()> {
        check_acl(unsafe { aclrtSetDevice(self.device_id) }, "aclrtSetDevice")
    }

    pub fn ensure_workspace(&mut self, needed: u64) -> Result<(*mut c_void, u64)> {
        let n = needed as usize;
        if n == 0 {
            return Ok((ptr::null_mut(), 0));
        }
        if n > self.workspace_cap {
            let prev_cap = self.workspace_cap;
            if !self.workspace_ptr.is_null() {
                self.sync()?;
                check_acl(unsafe { aclrtFree(self.workspace_ptr) }, "aclrtFree(ws)")?;
                self.workspace_ptr = ptr::null_mut();
                self.workspace_cap = 0;
            }
            let alloc = n.next_power_of_two().max(16 * 1024 * 1024);
            check_acl(
                unsafe { aclrtMalloc(&mut self.workspace_ptr, alloc, ACL_MEM_MALLOC_HUGE_FIRST) },
                "aclrtMalloc(grow workspace)",
            )?;
            self.workspace_cap = alloc;
            self.workspace_gen += 1;
            if self.device_id == 0 {
                tracing::info!(
                    "NPU 0 grew workspace {} -> {} MiB (needed={} MiB, workspace_gen={})",
                    prev_cap / (1024 * 1024),
                    alloc / (1024 * 1024),
                    n / (1024 * 1024),
                    self.workspace_gen
                );
            }
        }
        Ok((self.workspace_ptr, needed))
    }

    pub fn sync(&self) -> Result<()> {
        check_acl(
            unsafe { aclrtSynchronizeStream(self.stream) },
            "aclrtSynchronizeStream",
        )
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // ACL_HBM_MEM = 1
        check_acl(
            unsafe { aclrtGetMemInfo(1, &mut free, &mut total) },
            "aclrtGetMemInfo",
        )?;
        Ok((free, total))
    }
}

impl Drop for DeviceCtx {
    fn drop(&mut self) {
        let _ = unsafe { aclrtSetDevice(self.device_id) };
        self.eager_pinned = None;
        self.empty_bf16_0 = None;
        if !self.graph_arena_ptr.is_null() {
            let _ = unsafe { aclrtFree(self.graph_arena_ptr) };
        }
        if !self.arena_ptr.is_null() {
            let _ = unsafe { aclrtFree(self.arena_ptr) };
        }
        if !self.aux_workspace_ptr.is_null() {
            let _ = unsafe { aclrtFree(self.aux_workspace_ptr) };
        }
        if !self.workspace_ptr.is_null() {
            let _ = unsafe { aclrtFree(self.workspace_ptr) };
        }
        if !self.ev_fork.is_null() {
            let _ = unsafe { aclrtDestroyEvent(self.ev_fork) };
        }
        if !self.ev_join.is_null() {
            let _ = unsafe { aclrtDestroyEvent(self.ev_join) };
        }
        for &ev in &self.ev_tbo {
            if !ev.is_null() {
                let _ = unsafe { aclrtDestroyEvent(ev) };
            }
        }
        if !self.custom_aiv.bin_handle.is_null() {
            let _ = unsafe { aclrtBinaryUnLoad(self.custom_aiv.bin_handle) };
        }
        if !self.aux_stream.is_null() {
            let _ = unsafe { aclrtDestroyStream(self.aux_stream) };
        }
        if !self.stream.is_null() {
            let _ = unsafe { aclrtDestroyStream(self.stream) };
        }
    }
}

/// NPU HBM allocation (owned or borrowed view / arena slice).
pub struct DeviceBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub device_id: i32,
    pub owned: bool,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(device_id: i32, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(64);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_acl(
            unsafe { aclrtMalloc(&mut ptr, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) },
            "aclrtMalloc",
        )?;
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
            device_id,
            owned: true,
        })
    }

    #[inline]
    pub fn borrow(&self) -> Self {
        Self {
            ptr: self.ptr,
            bytes: self.bytes,
            device_id: self.device_id,
            owned: false,
        }
    }

    pub fn alloc_zeroed(ctx: &DeviceCtx, bytes: usize) -> Result<Self> {
        let buf = Self::alloc(ctx.device_id, bytes)?;
        check_acl(
            unsafe { aclrtMemsetAsync(buf.ptr, buf.bytes, 0, buf.bytes, ctx.stream) },
            "aclrtMemsetAsync",
        )?;
        Ok(buf)
    }

    pub fn copy_from_host<T>(&self, data: &[T]) -> Result<()> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes > self.bytes {
            bail!("copy_from_host overflow: {nbytes} > {}", self.bytes);
        }
        check_acl(
            unsafe {
                aclrtMemcpy(
                    self.ptr,
                    self.bytes,
                    data.as_ptr() as *const c_void,
                    nbytes,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "aclrtMemcpy(H2D)",
        )
    }

    pub fn copy_from_host_async<T>(&self, data: &[T], stream: AclrtStream) -> Result<()> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes == 0 {
            return Ok(());
        }
        if nbytes > self.bytes {
            bail!("copy_from_host_async overflow: {nbytes} > {}", self.bytes);
        }
        check_acl(
            unsafe {
                aclrtMemcpyAsync(
                    self.ptr,
                    self.bytes,
                    data.as_ptr() as *const c_void,
                    nbytes,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "aclrtMemcpyAsync(H2D)",
        )
    }

    pub fn copy_to_host<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes > self.bytes {
            bail!("copy_to_host overflow: {nbytes} > {}", self.bytes);
        }
        check_acl(
            unsafe {
                aclrtMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    nbytes,
                    self.ptr,
                    nbytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "aclrtMemcpy(D2H)",
        )
    }

    pub fn copy_to_host_async<T: Copy>(&self, dst: &mut [T], stream: AclrtStream) -> Result<()> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes == 0 {
            return Ok(());
        }
        if nbytes > self.bytes {
            bail!("copy_to_host_async overflow: {nbytes} > {}", self.bytes);
        }
        check_acl(
            unsafe {
                aclrtMemcpyAsync(
                    dst.as_mut_ptr() as *mut c_void,
                    nbytes,
                    self.ptr,
                    nbytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            },
            "aclrtMemcpyAsync(D2H)",
        )
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.owned && !self.ptr.is_null() {
            let _ = unsafe { aclrtFree(self.ptr) };
        }
    }
}

/// Page-locked (pinned) host DMA buffer allocated via `aclrtMallocHost` for high-speed async PCIe H2D/D2H.
pub struct PinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for PinnedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedBuf<T> {}

impl<T: Copy> PinnedBuf<T> {
    pub fn alloc_zeroed(len: usize) -> Result<Self> {
        let bytes = (len * std::mem::size_of::<T>()).max(64);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_acl(unsafe { aclrtMallocHost(&mut ptr, bytes) }, "aclrtMallocHost")?;
        unsafe { ptr::write_bytes(ptr as *mut u8, 0, bytes) };
        Ok(Self {
            ptr: ptr as *mut T,
            len,
        })
    }

    /// Allocate pinned host memory WITHOUT touching/zeroing pages (caller overwrites all elements).
    pub fn alloc_uninit(len: usize) -> Result<Self> {
        let bytes = (len * std::mem::size_of::<T>()).max(64);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_acl(unsafe { aclrtMallocHost(&mut ptr, bytes) }, "aclrtMallocHost")?;
        Ok(Self {
            ptr: ptr as *mut T,
            len,
        })
    }

    pub fn alloc_filled(len: usize, val: T) -> Result<Self> {
        let mut b = Self::alloc_uninit(len)?;
        b.as_mut_slice().fill(val);
        Ok(b)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T: Copy> std::ops::Deref for PinnedBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> std::ops::DerefMut for PinnedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { aclrtFreeHost(self.ptr as *mut c_void) };
        }
    }
}

pub fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    let mut acc = 1i64;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i].max(1);
    }
    strides
}

/// Owned NPU tensor carrying both HBM storage and view/storage metadata (ND or FRACTAL_NZ).
pub struct Tensor {
    pub buf: DeviceBuf,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub storage_shape: Vec<i64>,
    pub dtype: DType,
    pub format: i32,
}

impl Tensor {
    pub fn empty(device_id: i32, shape: &[i64], dtype: DType) -> Result<Self> {
        let numel: i64 = shape.iter().product::<i64>().max(1);
        let bytes = (numel as usize) * dtype.elem_bytes();
        let buf = DeviceBuf::alloc(device_id, bytes)?;
        let strides = contiguous_strides(shape);
        Ok(Self {
            buf,
            shape: shape.to_vec(),
            strides,
            storage_shape: shape.to_vec(),
            dtype,
            format: ACL_FORMAT_ND,
        })
    }

    pub fn zeros(ctx: &DeviceCtx, shape: &[i64], dtype: DType) -> Result<Self> {
        let numel: i64 = shape.iter().product::<i64>().max(1);
        let bytes = (numel as usize) * dtype.elem_bytes();
        let buf = DeviceBuf::alloc_zeroed(ctx, bytes)?;
        let strides = contiguous_strides(shape);
        Ok(Self {
            buf,
            shape: shape.to_vec(),
            strides,
            storage_shape: shape.to_vec(),
            dtype,
            format: ACL_FORMAT_ND,
        })
    }

    pub fn from_slice<T>(device_id: i32, shape: &[i64], dtype: DType, data: &[T]) -> Result<Self> {
        let t = Self::empty(device_id, shape, dtype)?;
        t.buf.copy_from_host(data)?;
        Ok(t)
    }

    /// Zero-copy non-owning reshaped view over the same HBM buffer.
    pub fn borrowed_view(&self, new_shape: &[i64]) -> Self {
        Self {
            buf: self.buf.borrow(),
            shape: new_shape.to_vec(),
            strides: contiguous_strides(new_shape),
            storage_shape: new_shape.to_vec(),
            dtype: self.dtype,
            format: self.format,
        }
    }

    /// Zero-copy non-owning row-range slice `[row_start .. row_start + row_len, ...]` along dim 0.
    pub fn slice_dim0(&self, row_start: i64, row_len: i64) -> Self {
        let row_elems: i64 = self.shape[1..].iter().product::<i64>().max(1);
        let byte_off = (row_start as usize) * (row_elems as usize) * self.dtype.elem_bytes();
        let mut new_shape = self.shape.clone();
        new_shape[0] = row_len;
        let new_bytes = (row_len as usize) * (row_elems as usize) * self.dtype.elem_bytes();
        Self {
            buf: DeviceBuf {
                ptr: unsafe { (self.buf.ptr as *mut u8).add(byte_off) as *mut c_void },
                bytes: new_bytes,
                device_id: self.buf.device_id,
                owned: false,
            },
            strides: contiguous_strides(&new_shape),
            storage_shape: new_shape.clone(),
            shape: new_shape,
            dtype: self.dtype,
            format: self.format,
        }
    }

    /// Zero-copy non-owning reshaped + dtype-reinterpreted view over the same HBM buffer.
    pub fn borrowed_view_dtype(&self, new_shape: &[i64], new_dtype: DType) -> Self {
        Self {
            buf: self.buf.borrow(),
            shape: new_shape.to_vec(),
            strides: contiguous_strides(new_shape),
            storage_shape: new_shape.to_vec(),
            dtype: new_dtype,
            format: self.format,
        }
    }

    /// Create an `aclTensor*` descriptor pointing at this tensor's HBM buffer.
    pub fn to_acl(&self) -> Result<AclTensorGuard> {
        let raw = unsafe {
            aclCreateTensor(
                self.shape.as_ptr(),
                self.shape.len() as u64,
                self.dtype.to_acl(),
                self.strides.as_ptr(),
                0,
                self.format,
                self.storage_shape.as_ptr(),
                self.storage_shape.len() as u64,
                self.buf.ptr,
            )
        };
        if raw.is_null() {
            bail!("aclCreateTensor returned null: {}", last_acl_err());
        }
        Ok(AclTensorGuard(raw))
    }

    /// Create an `aclTensor*` view with custom logical shape/dtype/format over the same HBM buffer
    /// (e.g. viewing packed INT8 NZ weight as INT32 for W4A8 GroupedMatmul!).
    pub fn view_acl(
        &self,
        shape: &[i64],
        strides: &[i64],
        storage_shape: &[i64],
        dtype: DType,
        format: i32,
    ) -> Result<AclTensorGuard> {
        let raw = unsafe {
            aclCreateTensor(
                shape.as_ptr(),
                shape.len() as u64,
                dtype.to_acl(),
                strides.as_ptr(),
                0,
                format,
                storage_shape.as_ptr(),
                storage_shape.len() as u64,
                self.buf.ptr,
            )
        };
        if raw.is_null() {
            bail!("aclCreateTensor(view) returned null: {}", last_acl_err());
        }
        Ok(AclTensorGuard(raw))
    }

    /// Create an `aclTensor*` view at a custom element offset with custom logical shape/strides/storage_shape.
    pub fn view_acl_offset(
        &self,
        shape: &[i64],
        strides: &[i64],
        offset_elems: i64,
        storage_shape: &[i64],
        dtype: DType,
        format: i32,
    ) -> Result<AclTensorGuard> {
        let raw = unsafe {
            aclCreateTensor(
                shape.as_ptr(),
                shape.len() as u64,
                dtype.to_acl(),
                strides.as_ptr(),
                offset_elems,
                format,
                storage_shape.as_ptr(),
                storage_shape.len() as u64,
                self.buf.ptr,
            )
        };
        if raw.is_null() {
            bail!("aclCreateTensor(view_offset) returned null: {}", last_acl_err());
        }
        Ok(AclTensorGuard(raw))
    }

    /// Zero-copy contiguous reshape view over the same HBM buffer.
    pub fn reshape_acl(&self, new_shape: &[i64]) -> Result<AclTensorGuard> {
        let strides = contiguous_strides(new_shape);
        self.view_acl(new_shape, &strides, new_shape, self.dtype, self.format)
    }

    /// Zero-copy non-contiguous slice of the last dimension `[.., start..start+len]` (for in-place partial RoPE!).
    pub fn slice_last_dim_acl(&self, start: i64, len: i64) -> Result<AclTensorGuard> {
        let mut new_shape = self.shape.clone();
        *new_shape.last_mut().expect("empty shape") = len;
        let total_elems: i64 = self.storage_shape.iter().product::<i64>().max(1);
        self.view_acl_offset(
            &new_shape,
            &self.strides,
            start,
            &[total_elems],
            self.dtype,
            ACL_FORMAT_ND,
        )
    }

    /// Zero-copy prefix slice along dim 0 `[0..rows, ...]` (for static graph / arena buffers!).
    pub fn slice_rows_acl(&self, rows: i64) -> Result<AclTensorGuard> {
        let mut new_shape = self.shape.clone();
        new_shape[0] = rows;
        let strides = contiguous_strides(&new_shape);
        self.view_acl(&new_shape, &strides, &new_shape, self.dtype, self.format)
    }

    /// Convert ND weight tensor on NPU into `ACL_FORMAT_FRACTAL_NZ` via `aclnnNpuFormatCast`.
    pub fn to_fractal_nz(&self, ctx: &mut DeviceCtx, additional_dtype: DType) -> Result<Tensor> {
        let src_acl = self.to_acl()?;
        let mut dst_shape_ptr: *mut i64 = ptr::null_mut();
        let mut dst_shape_len: u64 = 0;
        let mut actual_format: i32 = ACL_FORMAT_FRACTAL_NZ;
        check_aclnn(
            unsafe {
                aclnnNpuFormatCastCalculateSizeAndFormat(
                    src_acl.0,
                    ACL_FORMAT_FRACTAL_NZ,
                    additional_dtype.to_acl(),
                    &mut dst_shape_ptr,
                    &mut dst_shape_len,
                    &mut actual_format,
                )
            },
            "aclnnNpuFormatCastCalculateSizeAndFormat",
        )?;
        let storage_shape = unsafe {
            let slice = std::slice::from_raw_parts(dst_shape_ptr, dst_shape_len as usize);
            let v = slice.to_vec();
            libc::free(dst_shape_ptr as *mut c_void);
            v
        };
        let storage_numel: i64 = storage_shape.iter().product::<i64>().max(1);
        let bytes = (storage_numel as usize) * self.dtype.elem_bytes();
        let buf = DeviceBuf::alloc(ctx.device_id, bytes)?;
        let dst = Tensor {
            buf,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            storage_shape,
            dtype: self.dtype,
            format: actual_format,
        };
        let dst_acl = dst.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec: *mut AclOpExecutor = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnNpuFormatCastGetWorkspaceSize(src_acl.0, dst_acl.0, &mut ws_size, &mut exec)
            },
            "aclnnNpuFormatCastGetWorkspaceSize",
        )?;
        let (ws_ptr, ws_len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnNpuFormatCast(ws_ptr, ws_len, exec, ctx.stream) },
            "aclnnNpuFormatCast",
        )?;
        Ok(dst)
    }
}

pub struct AclTensorGuard(pub *mut AclTensor);
impl Drop for AclTensorGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { aclDestroyTensor(self.0) };
        }
    }
}

/// Owning `aclTensorList*` guard.
/// IMPORTANT: In CANN, `aclDestroyTensorList` ALSO destroys every `aclTensor*` element
/// inside the list, so this guard takes ownership of `AclTensorGuard`s via `into_raw()`!
pub struct AclTensorListGuard(pub *mut AclTensorList);
impl AclTensorListGuard {
    pub fn from_owned(tensors: Vec<AclTensorGuard>) -> Result<Self> {
        let ptrs: Vec<*const AclTensor> = tensors
            .into_iter()
            .map(|mut t| {
                let p = t.0 as *const AclTensor;
                t.0 = ptr::null_mut(); // ownership transferred to aclTensorList!
                p
            })
            .collect();
        let raw = unsafe {
            if ptrs.is_empty() {
                aclCreateTensorList(ptr::null(), 0)
            } else {
                aclCreateTensorList(ptrs.as_ptr(), ptrs.len() as u64)
            }
        };
        if raw.is_null() {
            bail!("aclCreateTensorList returned null");
        }
        Ok(Self(raw))
    }

    pub fn empty() -> Result<Self> {
        Self::from_owned(Vec::new())
    }
}
impl Drop for AclTensorListGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { aclDestroyTensorList(self.0) };
        }
    }
}

pub struct AclScalarGuard(pub *mut AclScalar);
impl AclScalarGuard {
    pub fn f32(mut v: f32) -> Result<Self> {
        let raw = unsafe { aclCreateScalar(&mut v as *mut f32 as *mut c_void, ACL_FLOAT) };
        if raw.is_null() {
            bail!("aclCreateScalar(f32) returned null");
        }
        Ok(Self(raw))
    }

    pub fn i32(mut v: i32) -> Result<Self> {
        let raw = unsafe { aclCreateScalar(&mut v as *mut i32 as *mut c_void, ACL_INT32) };
        if raw.is_null() {
            bail!("aclCreateScalar(i32) returned null");
        }
        Ok(Self(raw))
    }

    pub fn i64(mut v: i64) -> Result<Self> {
        let raw = unsafe { aclCreateScalar(&mut v as *mut i64 as *mut c_void, ACL_INT64) };
        if raw.is_null() {
            bail!("aclCreateScalar(i64) returned null");
        }
        Ok(Self(raw))
    }
}
impl Drop for AclScalarGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { aclDestroyScalar(self.0) };
        }
    }
}

pub struct AclIntArrayGuard(pub *mut AclIntArray);
impl AclIntArrayGuard {
    pub fn from_slice(vals: &[i64]) -> Result<Self> {
        let raw = unsafe { aclCreateIntArray(vals.as_ptr(), vals.len() as u64) };
        if raw.is_null() {
            bail!("aclCreateIntArray returned null");
        }
        Ok(Self(raw))
    }
}
impl Drop for AclIntArrayGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { aclDestroyIntArray(self.0) };
        }
    }
}

/// Safe wrapper around an HCCL communicator handle.
pub struct HcclHandle {
    pub comm: HcclComm,
    pub rank: usize,
    pub world_size: usize,
    pub name: String,
}

unsafe impl Send for HcclHandle {}
unsafe impl Sync for HcclHandle {}

impl HcclHandle {
    pub fn get_root_info() -> Result<HcclRootInfo> {
        let mut info = HcclRootInfo::default();
        check_hccl(unsafe { HcclGetRootInfo(&mut info) }, "HcclGetRootInfo")?;
        Ok(info)
    }

    pub fn get_root_info_on_device(device_id: i32) -> Result<HcclRootInfo> {
        check_acl(unsafe { aclrtSetDevice(device_id) }, "aclrtSetDevice(get_root_info)")?;
        Self::get_root_info()
    }

    pub fn init_root_info(world_size: usize, root_info: &HcclRootInfo, rank: usize) -> Result<Self> {
        let mut comm: HcclComm = ptr::null_mut();
        check_hccl(
            unsafe { HcclCommInitRootInfo(world_size as u32, root_info, rank as u32, &mut comm) },
            "HcclCommInitRootInfo",
        )?;
        let mut buf = [0u8; 128];
        let rc = unsafe { HcclGetCommName(comm, buf.as_mut_ptr() as *mut std::ffi::c_char) };
        let name = if rc == HCCL_SUCCESS {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).into_owned()
        } else {
            String::new()
        };
        Ok(Self {
            comm,
            rank,
            world_size,
            name,
        })
    }

    /// Initialize cross-node HCCL communicators concurrently across all local devices on this node
    /// via `HcclCommInitRootInfo` (one OS thread per local NPU so all global ranks join together
    /// without deadlocking).
    pub fn init_root_info_parallel(
        local_devices: &[i32],
        world_size: usize,
        rank_offset: usize,
        root_info: &HcclRootInfo,
    ) -> Result<Vec<Self>> {
        let mut handles = Vec::with_capacity(local_devices.len());
        for (local_idx, &dev_id) in local_devices.iter().enumerate() {
            let global_rank = rank_offset + local_idx;
            let info = root_info.clone();
            let h = std::thread::Builder::new()
                .name(format!("hccl-init-r{global_rank}"))
                .spawn(move || -> Result<Self> {
                    check_acl(
                        unsafe { aclrtSetDevice(dev_id) },
                        "aclrtSetDevice(init_root_info_parallel)",
                    )?;
                    Self::init_root_info(world_size, &info, global_rank)
                })?;
            handles.push((global_rank, h));
        }
        let mut out = Vec::with_capacity(local_devices.len());
        for (global_rank, h) in handles {
            let comm = h
                .join()
                .map_err(|_| anyhow::anyhow!("HCCL init thread panicked for global_rank={global_rank}"))??;
            out.push(comm);
        }
        Ok(out)
    }

    /// Initialize an HCCL communicator from a Huawei rank-table JSON file via
    /// `HcclCommInitClusterInfo` (operates directly over NPU RoCE links with zero host TCP!).
    pub fn init_cluster_info(cluster_file: &str, world_size: usize, rank: usize) -> Result<Self> {
        let c_path = CString::new(cluster_file)
            .with_context(|| format!("Invalid NUL byte in rank_table path '{cluster_file}'"))?;
        let mut comm: HcclComm = ptr::null_mut();
        check_hccl(
            unsafe { HcclCommInitClusterInfo(c_path.as_ptr(), rank as u32, &mut comm) },
            "HcclCommInitClusterInfo",
        )?;
        let mut buf = [0u8; 128];
        let rc = unsafe { HcclGetCommName(comm, buf.as_mut_ptr() as *mut std::ffi::c_char) };
        let name = if rc == HCCL_SUCCESS {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).into_owned()
        } else {
            String::new()
        };
        Ok(Self {
            comm,
            rank,
            world_size,
            name,
        })
    }

    /// Initialize cross-node HCCL communicators concurrently across all local devices via
    /// `HcclCommInitClusterInfo` (rank-table JSON over pure NPU RoCE fabric).
    /// NOTE: On CANN 9.3.0, `HcclCommInitClusterInfo` binds port 60000 and may only be called
    /// ONCE per NPU device; reuse `comms[0].comm` for `HcclRoceChannel` control-plane traffic.
    pub fn init_cluster_info_parallel(
        local_devices: &[i32],
        world_size: usize,
        rank_offset: usize,
        cluster_file: &str,
    ) -> Result<Vec<Self>> {
        let mut handles = Vec::with_capacity(local_devices.len());
        for (local_idx, &dev_id) in local_devices.iter().enumerate() {
            let global_rank = rank_offset + local_idx;
            let file_owned = cluster_file.to_string();
            let h = std::thread::Builder::new()
                .name(format!("hccl-rt-r{global_rank}"))
                .spawn(move || -> Result<Self> {
                    check_acl(
                        unsafe { aclrtSetDevice(dev_id) },
                        "aclrtSetDevice(init_cluster_info_parallel)",
                    )?;
                    Self::init_cluster_info(&file_owned, world_size, global_rank)
                })?;
            handles.push((global_rank, h));
        }
        let mut out = Vec::with_capacity(local_devices.len());
        for (global_rank, h) in handles {
            let comm = h.join().map_err(|_| {
                anyhow::anyhow!("HCCL rank-table init thread panicked for global_rank={global_rank}")
            })??;
            out.push(comm);
        }
        Ok(out)
    }

    pub fn send_u8(
        &self,
        dev_ptr: *mut c_void,
        count: u64,
        dest_rank: u32,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe { HcclSend(dev_ptr, count, HCCL_DATA_TYPE_UINT8, dest_rank, self.comm, stream) },
            "HcclSend(u8)",
        )
    }

    pub fn recv_u8(
        &self,
        dev_ptr: *mut c_void,
        count: u64,
        src_rank: u32,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe { HcclRecv(dev_ptr, count, HCCL_DATA_TYPE_UINT8, src_rank, self.comm, stream) },
            "HcclRecv(u8)",
        )
    }

    pub fn init_all(devices: &[i32]) -> Result<Vec<Self>> {
        for &d in devices {
            check_acl(unsafe { aclrtSetDevice(d) }, "aclrtSetDevice(init_all)")?;
        }
        check_acl(unsafe { aclrtSetDevice(devices[0]) }, "aclrtSetDevice(0)")?;
        let n = devices.len();
        let mut dev_ids = devices.to_vec();
        let mut comms = vec![ptr::null_mut(); n];
        check_hccl(
            unsafe { HcclCommInitAll(n as u32, dev_ids.as_mut_ptr(), comms.as_mut_ptr()) },
            "HcclCommInitAll",
        )?;
        let mut out = Vec::with_capacity(n);
        for (rank, comm) in comms.into_iter().enumerate() {
            let mut buf = [0u8; 128];
            let rc = unsafe { HcclGetCommName(comm, buf.as_mut_ptr() as *mut std::ffi::c_char) };
            let name = if rc == HCCL_SUCCESS {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                String::from_utf8_lossy(&buf[..end]).into_owned()
            } else {
                String::new()
            };
            out.push(Self {
                comm,
                rank,
                world_size: n,
                name,
            });
        }
        Ok(out)
    }

    pub fn all_reduce_sum(
        &self,
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        count: u64,
        dtype: DType,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe {
                HcclAllReduce(
                    send_buf,
                    recv_buf,
                    count,
                    dtype.to_hccl(),
                    HCCL_REDUCE_SUM,
                    self.comm,
                    stream,
                )
            },
            "HcclAllReduce",
        )
    }

    pub fn all_gather(
        &self,
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        send_count: u64,
        dtype: DType,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe { HcclAllGather(send_buf, recv_buf, send_count, dtype.to_hccl(), self.comm, stream) },
            "HcclAllGather",
        )
    }

    pub fn reduce_scatter_sum(
        &self,
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        recv_count: u64,
        dtype: DType,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe {
                HcclReduceScatter(
                    send_buf,
                    recv_buf,
                    recv_count,
                    dtype.to_hccl(),
                    HCCL_REDUCE_SUM,
                    self.comm,
                    stream,
                )
            },
            "HcclReduceScatter",
        )
    }

    pub fn broadcast(
        &self,
        buf: *mut c_void,
        count: u64,
        dtype: DType,
        root: u32,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe { HcclBroadcast(buf, count, dtype.to_hccl(), root, self.comm, stream) },
            "HcclBroadcast",
        )
    }

    pub fn all_to_all_v(
        &self,
        send_buf: *const c_void,
        send_counts: &[u64],
        sdispls: &[u64],
        recv_buf: *const c_void,
        recv_counts: &[u64],
        rdispls: &[u64],
        dtype: DType,
        stream: AclrtStream,
    ) -> Result<()> {
        check_hccl(
            unsafe {
                HcclAlltoAllV(
                    send_buf,
                    send_counts.as_ptr() as *const c_void,
                    sdispls.as_ptr() as *const c_void,
                    dtype.to_hccl(),
                    recv_buf,
                    recv_counts.as_ptr() as *const c_void,
                    rdispls.as_ptr() as *const c_void,
                    dtype.to_hccl(),
                    self.comm,
                    stream,
                )
            },
            "HcclAlltoAllV",
        )
    }
}

impl Drop for HcclHandle {
    fn drop(&mut self) {
        if !self.comm.is_null() {
            let _ = unsafe { HcclCommDestroy(self.comm) };
        }
    }
}

/// Captured ACL Graph (ModelRI) for zero-overhead NPU decode replay.
pub struct AclGraph {
    pub handle: AclmdlRI,
}

unsafe impl Send for AclGraph {}

impl AclGraph {
    pub fn capture<F>(ctx: &mut DeviceCtx, f: F) -> Result<Self>
    where
        F: FnOnce(&mut DeviceCtx) -> Result<()>,
    {
        Self::capture_with(ctx, f).map(|(graph, ())| graph)
    }

    /// Retain descriptors of graph outputs together with the recorded work.
    /// End capture even when building the graph returned an error.
    pub(crate) fn capture_with<T, F>(ctx: &mut DeviceCtx, f: F) -> Result<(Self, T)>
    where
        F: FnOnce(&mut DeviceCtx) -> Result<T>,
    {
        check_acl(
            unsafe { aclmdlRICaptureBegin(ctx.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) },
            "aclmdlRICaptureBegin",
        )?;
        let res = f(ctx);
        let mut handle: AclmdlRI = ptr::null_mut();
        let end_rc = unsafe { aclmdlRICaptureEnd(ctx.stream, &mut handle) };
        check_acl(end_rc, "aclmdlRICaptureEnd")?;
        // A capture can finish even if a later launch failed. Own the
        // returned handle before propagating errors from the body.
        let graph = Self { handle };
        Ok((graph, res?))
    }

    pub fn replay(&self, ctx: &DeviceCtx) -> Result<()> {
        check_acl(
            unsafe { aclmdlRIExecuteAsync(self.handle, ctx.stream) },
            "aclmdlRIExecuteAsync",
        )
    }
}

impl Drop for AclGraph {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { aclmdlRIDestroy(self.handle) };
        }
    }
}

/// High-level CANN 9.3 ACLNN op dispatchers.
pub mod ops {
    use super::*;

    pub fn matmul(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        if b.format == ACL_FORMAT_FRACTAL_NZ || b.format == ACL_FORMAT_FRACTAL_NZ_C0_16 || b.format == ACL_FORMAT_FRACTAL_NZ_C0_32 {
            check_aclnn(
                unsafe { aclnnMatmulWeightNzGetWorkspaceSize(ta.0, tb.0, to.0, 0, &mut ws_size, &mut exec) },
                "aclnnMatmulWeightNzGetWorkspaceSize",
            )?;
            let (ws, len) = ctx.ensure_workspace(ws_size)?;
            check_aclnn(
                unsafe { aclnnMatmulWeightNz(ws, len, exec, ctx.stream) },
                "aclnnMatmulWeightNz",
            )
        } else {
            check_aclnn(
                unsafe { aclnnMatmulGetWorkspaceSize(ta.0, tb.0, to.0, 0, &mut ws_size, &mut exec) },
                "aclnnMatmulGetWorkspaceSize",
            )?;
            let (ws, len) = ctx.ensure_workspace(ws_size)?;
            check_aclnn(unsafe { aclnnMatmul(ws, len, exec, ctx.stream) }, "aclnnMatmul")
        }
    }

    pub fn dynamic_quant(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        y_int8: &mut Tensor,
        scale_f32: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let ty = y_int8.to_acl()?;
        let ts = scale_f32.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnDynamicQuantGetWorkspaceSize(tx.0, ptr::null(), ty.0, ts.0, &mut ws_size, &mut exec)
            },
            "aclnnDynamicQuantGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnDynamicQuant(ws, len, exec, ctx.stream) },
            "aclnnDynamicQuant",
        )
    }

    pub fn quant_matmul_w8a8(
        ctx: &mut DeviceCtx,
        x_int8: &Tensor,
        w_int8: &Tensor,
        x_scale: &Tensor,
        w_scale: &Tensor,
        out_bf16: &mut Tensor,
    ) -> Result<()> {
        let tx = x_int8.to_acl()?;
        let tw = w_int8.to_acl()?;
        let txs = x_scale.to_acl()?;
        let tws = w_scale.to_acl()?;
        let to = out_bf16.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        let is_nz = w_int8.format != ACL_FORMAT_ND;
        if is_nz {
            check_aclnn(
                unsafe {
                    aclnnQuantMatmulWeightNzGetWorkspaceSize(
                        tx.0,
                        tw.0,
                        txs.0,
                        tws.0,
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        false,
                        false,
                        0,
                        to.0,
                        &mut ws_size,
                        &mut exec,
                    )
                },
                "aclnnQuantMatmulWeightNzGetWorkspaceSize",
            )?;
            let (ws, len) = ctx.ensure_workspace(ws_size)?;
            check_aclnn(
                unsafe { aclnnQuantMatmulWeightNz(ws, len, exec, ctx.stream) },
                "aclnnQuantMatmulWeightNz",
            )
        } else {
            check_aclnn(
                unsafe {
                    aclnnQuantMatmulV5GetWorkspaceSize(
                        tx.0,
                        tw.0,
                        txs.0,
                        tws.0,
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        false,
                        false,
                        0,
                        to.0,
                        &mut ws_size,
                        &mut exec,
                    )
                },
                "aclnnQuantMatmulV5GetWorkspaceSize",
            )?;
            let (ws, len) = ctx.ensure_workspace(ws_size)?;
            check_aclnn(
                unsafe { aclnnQuantMatmulV5(ws, len, exec, ctx.stream) },
                "aclnnQuantMatmulV5",
            )
        }
    }

    /// Helper: create a fresh `ACL_INT4` view over an INT8 `FRACTAL_NZ` packed W4A8 weight `[E, K, N/2]`.
    pub fn make_w4_nz_acl(w_i8_nz: &Tensor) -> Result<AclTensorGuard> {
        let mut shape = w_i8_nz.shape.clone();
        if let Some(last) = shape.last_mut() {
            *last *= 2;
        }
        let strides = contiguous_strides(&shape);
        let mut storage_shape = w_i8_nz.storage_shape.clone();
        if let Some(last) = storage_shape.last_mut() {
            *last *= 2;
        }
        w_i8_nz.view_acl(&shape, &strides, &storage_shape, DType::I4, w_i8_nz.format)
    }

    /// W4A8 NZ GroupedMatmul (matches vllm-ascend `AscendW4A8DynamicFusedMoEMethod.apply_gmm1/gmm2`).
    /// `w_i8_nz`: FRACTAL_NZ weight `[E, K, N/2]` INT8 (each byte = 2 INT4), viewed internally as `ACL_INT4 [E, K, N]`.
    /// `scale_i64`: `[E, 1, N]` INT64 holding FP32 bits in low 32 bits.
    /// `scale_bias_f32`: `[E, N]` FP32.
    pub fn grouped_matmul_w4a8_nz(
        ctx: &mut DeviceCtx,
        x_int8: &Tensor,
        w_i8_nz: &Tensor,
        scale_i64: &Tensor,
        scale_bias_f32: &Tensor,
        x_scale_f32: &Tensor,
        group_list_i64: &Tensor,
        group_list_type: i64,
        out_bf16: &mut Tensor,
    ) -> Result<()> {
        let lx = AclTensorListGuard::from_owned(vec![x_int8.to_acl()?])?;
        let lw = AclTensorListGuard::from_owned(vec![make_w4_nz_acl(w_i8_nz)?])?;
        let lb = AclTensorListGuard::from_owned(vec![scale_bias_f32.to_acl()?])?;
        let ls = AclTensorListGuard::from_owned(vec![scale_i64.to_acl()?])?;
        let lxs = AclTensorListGuard::from_owned(vec![x_scale_f32.to_acl()?])?;
        let lo = AclTensorListGuard::from_owned(vec![out_bf16.to_acl()?])?;
        let gl = group_list_i64.to_acl()?;
        let empty1 = AclTensorListGuard::empty()?;
        let empty2 = AclTensorListGuard::empty()?;
        let empty3 = AclTensorListGuard::empty()?;
        let empty4 = AclTensorListGuard::empty()?;
        let empty5 = AclTensorListGuard::empty()?;
        let empty6 = AclTensorListGuard::empty()?;
        let empty7 = AclTensorListGuard::empty()?;
        let empty8 = AclTensorListGuard::empty()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                    lx.0,
                    lw.0,
                    lb.0,
                    ls.0,
                    empty1.0,
                    empty2.0,
                    empty3.0,
                    lxs.0,
                    gl.0,
                    empty4.0,
                    empty5.0,
                    empty6.0,
                    2, // split_item = 2 (single output tensor)
                    0, // group_type = 0 (M-axis grouped)
                    group_list_type,
                    0, // act_type = 0 (none)
                    ptr::null_mut(),
                    0, // quant_group_size = 0 (per-channel)
                    lo.0,
                    empty7.0,
                    empty8.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnGroupedMatmulWeightNzGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnGroupedMatmulWeightNz(ws, len, exec, ctx.stream) },
            "aclnnGroupedMatmulWeightNz",
        )
    }

    /// BF16 ND × BF16 FRACTAL_NZ GroupedMatmul (for DSpark 16-expert BF16 routed MoE).
    pub fn grouped_matmul_bf16_nz(
        ctx: &mut DeviceCtx,
        x_bf16: &Tensor,
        w_bf16_nz: &Tensor,
        group_list_i64: &Tensor,
        group_list_type: i64,
        out_bf16: &mut Tensor,
    ) -> Result<()> {
        let lx = AclTensorListGuard::from_owned(vec![x_bf16.to_acl()?])?;
        let lw = AclTensorListGuard::from_owned(vec![w_bf16_nz.to_acl()?])?;
        let lo = AclTensorListGuard::from_owned(vec![out_bf16.to_acl()?])?;
        let gl = group_list_i64.to_acl()?;
        let empty1 = AclTensorListGuard::empty()?;
        let empty2 = AclTensorListGuard::empty()?;
        let empty3 = AclTensorListGuard::empty()?;
        let empty4 = AclTensorListGuard::empty()?;
        let empty5 = AclTensorListGuard::empty()?;
        let empty6 = AclTensorListGuard::empty()?;
        let empty7 = AclTensorListGuard::empty()?;
        let empty8 = AclTensorListGuard::empty()?;
        let empty9 = AclTensorListGuard::empty()?;
        let empty10 = AclTensorListGuard::empty()?;
        let empty11 = AclTensorListGuard::empty()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                    lx.0,
                    lw.0,
                    empty1.0, // biasOptional
                    empty2.0, // scaleOptional
                    empty3.0, // offsetOptional
                    empty4.0, // antiquantScaleOptional
                    empty5.0, // antiquantOffsetOptional
                    empty6.0, // perTokenScaleOptional
                    gl.0,
                    empty7.0,
                    empty8.0,
                    empty9.0,
                    2, // split_item = 2 (single output tensor)
                    0, // group_type = 0 (M-axis grouped)
                    group_list_type,
                    0, // act_type = 0 (none)
                    ptr::null_mut(),
                    0, // quant_group_size = 0
                    lo.0,
                    empty10.0,
                    empty11.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnGroupedMatmulWeightNzGetWorkspaceSize(bf16)",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnGroupedMatmulWeightNz(ws, len, exec, ctx.stream) },
            "aclnnGroupedMatmulWeightNz(bf16)",
        )
    }

    /// Fused W4A8 NZ GMM1 + SwiGLU + INT8 Quant (`aclnnGroupedMatmulSwigluQuantWeightNzV2`).
    pub fn grouped_matmul_swiglu_quant_w4a8_nz(
        ctx: &mut DeviceCtx,
        x_int8: &Tensor,
        w_i8_nz: &Tensor,
        scale_i64: &Tensor,
        scale_bias_f32: &Tensor,
        x_scale_f32: &Tensor,
        group_list_i64: &Tensor,
        group_list_type: i64,
        out_int8: &mut Tensor,
        out_scale_f32: &mut Tensor,
    ) -> Result<()> {
        let tx = x_int8.to_acl()?;
        let txs = x_scale_f32.to_acl()?;
        let tgl = group_list_i64.to_acl()?;
        let to = out_int8.to_acl()?;
        let tos = out_scale_f32.to_acl()?;
        let lw = AclTensorListGuard::from_owned(vec![make_w4_nz_acl(w_i8_nz)?])?;
        let ls = AclTensorListGuard::from_owned(vec![scale_i64.to_acl()?])?;
        let lb = AclTensorListGuard::from_owned(vec![scale_bias_f32.to_acl()?])?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize(
                    tx.0,
                    lw.0,
                    ls.0,
                    lb.0,
                    ptr::null(),
                    txs.0,
                    ptr::null(),
                    tgl.0,
                    0, // dequantMode
                    0, // dequantDtype
                    0, // quantMode
                    group_list_type,
                    ptr::null(),
                    to.0,
                    tos.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnGroupedMatmulSwigluQuantWeightNzV2(ws, len, exec, ctx.stream) },
            "aclnnGroupedMatmulSwigluQuantWeightNzV2",
        )
    }

    /// Dense expert counts for zero-sync, AllToAllV and draft layers.
    pub(crate) fn routed_w4a16(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        counts: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        if super::w4a16::run(ctx, x, packed, scales, counts, out)? {
            return Ok(());
        }
        grouped_matmul_w4a16_v5(ctx, x, packed, scales, counts, 1, out)
    }

    /// Group-32/128 W4A16 ND GroupedMatmul via `aclnnGroupedMatmulV5`.
    /// `w_packed_i32`: `ACL_INT32` `[E, K, N/8]` (8× signed INT4 packed LSB-first).
    /// `antiquant_scale_bf16`: `[E, K/G, N]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_matmul_w4a16_v5(
        ctx: &mut DeviceCtx,
        x_bf16: &Tensor,
        w_packed_i32: &Tensor,
        antiquant_scale_bf16: &Tensor,
        group_list_i64: &Tensor,
        group_list_type: i64,
        out_bf16: &mut Tensor,
    ) -> Result<()> {
        let lx = AclTensorListGuard::from_owned(vec![x_bf16.to_acl()?])?;
        let lw = AclTensorListGuard::from_owned(vec![w_packed_i32.to_acl()?])?;
        let laqs = AclTensorListGuard::from_owned(vec![antiquant_scale_bf16.to_acl()?])?;
        let lo = AclTensorListGuard::from_owned(vec![out_bf16.to_acl()?])?;
        let gl = group_list_i64.to_acl()?;
        let empty1 = AclTensorListGuard::empty()?;
        let empty2 = AclTensorListGuard::empty()?;
        let empty3 = AclTensorListGuard::empty()?;
        let empty4 = AclTensorListGuard::empty()?;
        let empty5 = AclTensorListGuard::empty()?;
        let empty6 = AclTensorListGuard::empty()?;
        let empty7 = AclTensorListGuard::empty()?;
        let empty8 = AclTensorListGuard::empty()?;
        let empty9 = AclTensorListGuard::empty()?;
        let empty10 = AclTensorListGuard::empty()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnGroupedMatmulV5GetWorkspaceSize(
                    lx.0,
                    lw.0,
                    empty1.0,
                    empty2.0,
                    empty3.0,
                    laqs.0,
                    empty4.0,
                    empty5.0,
                    gl.0,
                    empty6.0,
                    empty7.0,
                    empty8.0,
                    2, // split_item = 2 (single output tensor)
                    0, // group_type = 0 (M-axis grouped)
                    group_list_type,
                    0, // act_type = 0
                    ptr::null_mut(),
                    lo.0,
                    empty9.0,
                    empty10.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnGroupedMatmulV5GetWorkspaceSize(w4a16)",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnGroupedMatmulV5(ws, len, exec, ctx.stream) },
            "aclnnGroupedMatmulV5(w4a16)",
        )
    }

    pub fn rms_norm(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        gamma: &Tensor,
        eps: f64,
        y_out: &mut Tensor,
        rstd_out: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let tg = gamma.to_acl()?;
        let ty = y_out.to_acl()?;
        let tr = rstd_out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnRmsNormGetWorkspaceSize(tx.0, tg.0, eps, ty.0, tr.0, &mut ws_size, &mut exec) },
            "aclnnRmsNormGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnRmsNorm(ws, len, exec, ctx.stream) },
            "aclnnRmsNorm",
        )
    }

    /// Fused `RMSNorm + DynamicQuant(INT8)` in one single NPU kernel (`aclnnRmsNormDynamicQuant`).
    pub fn rms_norm_dynamic_quant(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        gamma: &Tensor,
        eps: f64,
        y_int8: &mut Tensor,
        scale_f32: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let tg = gamma.to_acl()?;
        let ty = y_int8.to_acl()?;
        let ts = scale_f32.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnRmsNormDynamicQuantGetWorkspaceSize(
                    tx.0,
                    tg.0,
                    ptr::null(),
                    ptr::null(),
                    eps,
                    ACL_INT8 as i64,
                    ty.0,
                    ts.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnRmsNormDynamicQuantGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnRmsNormDynamicQuant(ws, len, exec, ctx.stream) },
            "aclnnRmsNormDynamicQuant",
        )
    }

    /// Only the compact prefix described by the grouped matmul's INT64 counts
    /// is valid. Both matmuls must use these same per-expert counts (type 1).
    pub(crate) fn dsv41_routed_swiglu_bf16(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        counts: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        let rows = x.shape[0];
        let experts = counts.shape[0];
        if !(1..=16_777_216).contains(&rows)
            || !(1..=64).contains(&experts)
            || experts % 4 != 0
            || x.shape[1] != 4608
        {
            return clipped_swiglu(ctx, x, 10.0, out);
        }
        debug_assert!(x.dtype == DType::BF16 && out.dtype == DType::BF16);
        debug_assert!(counts.dtype == DType::I64 && out.shape == [rows, 2304]);
        #[repr(C)]
        struct Args {
            src: *mut c_void,
            counts: *mut c_void,
            dst: *mut c_void,
            capacity: i64,
            experts: i64,
        }
        let mut args = Args {
            src: x.buf.ptr,
            counts: counts.buf.ptr,
            dst: out.buf.ptr,
            capacity: rows,
            experts,
        };
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_routed_swiglu,
                    (rows as u32).min(48),
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_routed_swiglu_bf16)",
        )
    }

    pub fn clipped_swiglu(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        limit: f64,
        out: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnClippedSwigluGetWorkspaceSize(
                    tx.0,
                    ptr::null(),
                    -1,
                    1.0,
                    limit,
                    0.0,
                    false,
                    to.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnClippedSwigluGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnClippedSwiglu(ws, len, exec, ctx.stream) },
            "aclnnClippedSwiglu",
        )
    }

    /// Test MC2 fused dispatch (`aclnnMoeDistributeDispatchV2`) using HCCL comm name.
    pub fn moe_distribute_dispatch_v2(
        ctx: &mut DeviceCtx,
        x_bf16: &Tensor,
        expert_ids_i32: &Tensor,
        ep_comm_name: &str,
        ep_world_size: i64,
        ep_rank_id: i64,
        moe_expert_num: i64,
        quant_mode: i64,
        global_bs: i64,
        expand_x_out: &mut Tensor,
        dynamic_scales_out: &mut Tensor,
        assist_info_out: &mut Tensor,
        expert_token_nums_out: &mut Tensor,
        ep_recv_counts_out: &mut Tensor,
        tp_recv_counts_out: &mut Tensor,
        expand_scales_out: &mut Tensor,
    ) -> Result<()> {
        let tx = x_bf16.to_acl()?;
        let te = expert_ids_i32.to_acl()?;
        let o_x = expand_x_out.to_acl()?;
        let o_ds = dynamic_scales_out.to_acl()?;
        let o_ai = assist_info_out.to_acl()?;
        let o_etn = expert_token_nums_out.to_acl()?;
        let o_ep = ep_recv_counts_out.to_acl()?;
        let o_tp = tp_recv_counts_out.to_acl()?;
        let o_es = expand_scales_out.to_acl()?;
        let c_ep = CString::new(ep_comm_name)?;
        let c_empty = CString::new("")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeDistributeDispatchV2GetWorkspaceSize(
                    tx.0,
                    te.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    c_ep.as_ptr(),
                    ep_world_size,
                    ep_rank_id,
                    moe_expert_num,
                    c_empty.as_ptr(),
                    1,
                    0,
                    0,
                    0,
                    0,
                    quant_mode,
                    global_bs,
                    1, // expert_token_nums_type = 1 (count per expert)
                    c_empty.as_ptr(),
                    o_x.0,
                    o_ds.0,
                    o_ai.0,
                    o_etn.0,
                    o_ep.0,
                    o_tp.0,
                    o_es.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeDistributeDispatchV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeDistributeDispatchV2(ws, len, exec, ctx.stream) },
            "aclnnMoeDistributeDispatchV2",
        )
    }

    pub fn moe_distribute_combine_v2(
        ctx: &mut DeviceCtx,
        expand_x: &Tensor,
        expert_ids: &Tensor,
        assist_info: &Tensor,
        ep_send_counts: &Tensor,
        expert_scales: &Tensor,
        expand_scales: Option<&Tensor>,
        shared_expert_x: Option<&Tensor>,
        ep_comm_name: &str,
        ep_world_size: i64,
        ep_rank_id: i64,
        moe_expert_num: i64,
        global_bs: i64,
        x_out: &mut Tensor,
    ) -> Result<()> {
        let tx = expand_x.to_acl()?;
        let te = expert_ids.to_acl()?;
        let ta = assist_info.to_acl()?;
        let tc = ep_send_counts.to_acl()?;
        let ts = expert_scales.to_acl()?;
        let tes = match expand_scales {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let tsh = match shared_expert_x {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let to = x_out.to_acl()?;
        let c_ep = CString::new(ep_comm_name)?;
        let c_empty = CString::new("")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeDistributeCombineV2GetWorkspaceSize(
                    tx.0,
                    te.0,
                    ta.0,
                    tc.0,
                    ts.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    tes.as_ref().map_or(ptr::null(), |g| g.0),
                    tsh.as_ref().map_or(ptr::null(), |g| g.0),
                    c_ep.as_ptr(),
                    ep_world_size,
                    ep_rank_id,
                    moe_expert_num,
                    c_empty.as_ptr(),
                    1,
                    0,
                    0,
                    0,
                    0,
                    global_bs,
                    0,
                    0,
                    0,
                    c_empty.as_ptr(),
                    to.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeDistributeCombineV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeDistributeCombineV2(ws, len, exec, ctx.stream) },
            "aclnnMoeDistributeCombineV2",
        )
    }

    /// MC2 Fused `Matmul + ReduceScatter(sum)` (`aclnnMatmulReduceScatter`).
    /// `x1`: `[M, K]`, `x2`: `[K, N]` (ND or FRACTAL_NZ), `out`: `[M / tp_size, N]`.
    pub fn matmul_reduce_scatter(
        ctx: &mut DeviceCtx,
        x1: &Tensor,
        x2: &Tensor,
        group: &str,
        comm_turn: i64,
        stream_mode: i64,
        out: &mut Tensor,
    ) -> Result<()> {
        let t1 = x1.to_acl()?;
        let t2 = x2.to_acl()?;
        let to = out.to_acl()?;
        let c_grp = CString::new(group)?;
        let c_op = CString::new("sum")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMatmulReduceScatterGetWorkspaceSize(
                    t1.0,
                    t2.0,
                    ptr::null(),
                    c_grp.as_ptr(),
                    c_op.as_ptr(),
                    comm_turn,
                    stream_mode,
                    to.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMatmulReduceScatterGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMatmulReduceScatter(ws, len, exec, ctx.stream) },
            "aclnnMatmulReduceScatter",
        )
    }

    /// MC2 Fused `Matmul + ReduceScatter(sum)` V2 (`aclnnMatmulReduceScatterV2`, supports `FRACTAL_NZ` + `comm_mode`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_reduce_scatter_v2(
        ctx: &mut DeviceCtx,
        x1: &Tensor,
        x2: &Tensor,
        group: &str,
        comm_turn: i64,
        stream_mode: i64,
        comm_mode: &str,
        out: &mut Tensor,
    ) -> Result<()> {
        let t1 = x1.to_acl()?;
        let t2 = x2.to_acl()?;
        let to = out.to_acl()?;
        let c_grp = CString::new(group)?;
        let c_op = CString::new("sum")?;
        let c_mode = CString::new(comm_mode)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMatmulReduceScatterV2GetWorkspaceSize(
                    t1.0,
                    t2.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    c_grp.as_ptr(),
                    c_op.as_ptr(),
                    comm_turn,
                    stream_mode,
                    0,
                    c_mode.as_ptr(),
                    to.0,
                    ptr::null_mut(),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMatmulReduceScatterV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMatmulReduceScatterV2(ws, len, exec, ctx.stream) },
            "aclnnMatmulReduceScatterV2",
        )
    }

    /// MC2 Fused `AllGather + Matmul` (`aclnnAllGatherMatmul`).
    /// `x1`: `[M_local, K]`, `x2`: `[K, N]`, `out`: `[M_local * tp_size, N]`, `gather_out`: `[M_local * tp_size, K]`.
    #[allow(clippy::too_many_arguments)]
    pub fn all_gather_matmul(
        ctx: &mut DeviceCtx,
        x1: &Tensor,
        x2: &Tensor,
        group: &str,
        comm_turn: i64,
        stream_mode: i64,
        out: &mut Tensor,
        gather_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let t1 = x1.to_acl()?;
        let t2 = x2.to_acl()?;
        let to = out.to_acl()?;
        let tg = match gather_out {
            Some(g) => Some(g.to_acl()?),
            None => None,
        };
        let c_grp = CString::new(group)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnAllGatherMatmulGetWorkspaceSize(
                    t1.0,
                    t2.0,
                    ptr::null(),
                    c_grp.as_ptr(),
                    0, // gather_index = 0 (gather left matrix x1)
                    comm_turn,
                    stream_mode,
                    to.0,
                    tg.as_ref().map_or(ptr::null(), |g| g.0),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnAllGatherMatmulGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnAllGatherMatmul(ws, len, exec, ctx.stream) },
            "aclnnAllGatherMatmul",
        )
    }

    /// MC2 Fused `AllGather + Matmul` V2 (`aclnnAllGatherMatmulV2`, supports `FRACTAL_NZ` + `comm_mode`).
    #[allow(clippy::too_many_arguments)]
    pub fn all_gather_matmul_v2(
        ctx: &mut DeviceCtx,
        x1: &Tensor,
        x2: &Tensor,
        group: &str,
        comm_turn: i64,
        stream_mode: i64,
        comm_mode: &str,
        out: &mut Tensor,
        gather_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let t1 = x1.to_acl()?;
        let t2 = x2.to_acl()?;
        let to = out.to_acl()?;
        let tg = match gather_out {
            Some(g) => Some(g.to_acl()?),
            None => None,
        };
        let c_grp = CString::new(group)?;
        let c_mode = CString::new(comm_mode)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnAllGatherMatmulV2GetWorkspaceSize(
                    t1.0,
                    t2.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    c_grp.as_ptr(),
                    0, // gather_index = 0
                    comm_turn,
                    stream_mode,
                    0,
                    c_mode.as_ptr(),
                    to.0,
                    tg.as_ref().map_or(ptr::null_mut(), |g| g.0),
                    ptr::null_mut(),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnAllGatherMatmulV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnAllGatherMatmulV2(ws, len, exec, ctx.stream) },
            "aclnnAllGatherMatmulV2",
        )
    }

    pub fn moe_init_routing_v2(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        expert_idx: &Tensor,
        active_num: i64,
        expert_num: i64,
        count_or_cumsum_flag: i64,
        expanded_x_out: &mut Tensor,
        expanded_row_idx_out: &mut Tensor,
        expert_tokens_out: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let te = expert_idx.to_acl()?;
        let ox = expanded_x_out.to_acl()?;
        let or = expanded_row_idx_out.to_acl()?;
        let ot = expert_tokens_out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeInitRoutingV2GetWorkspaceSize(
                    tx.0,
                    te.0,
                    active_num,
                    -1,
                    expert_num,
                    0,
                    count_or_cumsum_flag,
                    false,
                    ox.0,
                    or.0,
                    ot.0,
                    ptr::null(),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeInitRoutingV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeInitRoutingV2(ws, len, exec, ctx.stream) },
            "aclnnMoeInitRoutingV2",
        )
    }

    pub fn moe_token_permute(
        ctx: &mut DeviceCtx,
        tokens: &Tensor,
        indices: &Tensor,
        num_out_tokens: i64,
        permute_out: &mut Tensor,
        sorted_indices_out: &mut Tensor,
    ) -> Result<()> {
        let tt = tokens.to_acl()?;
        let ti = indices.to_acl()?;
        let op = permute_out.to_acl()?;
        let os = sorted_indices_out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeTokenPermuteGetWorkspaceSize(
                    tt.0,
                    ti.0,
                    num_out_tokens,
                    false,
                    op.0,
                    os.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeTokenPermuteGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeTokenPermute(ws, len, exec, ctx.stream) },
            "aclnnMoeTokenPermute",
        )
    }

    pub fn moe_token_unpermute(
        ctx: &mut DeviceCtx,
        permuted: &Tensor,
        sorted_indices: &Tensor,
        probs: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        let tp = permuted.to_acl()?;
        let ti = sorted_indices.to_acl()?;
        let tpr = match probs {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeTokenUnpermuteGetWorkspaceSize(
                    tp.0,
                    ti.0,
                    tpr.as_ref().map_or(ptr::null(), |g| g.0),
                    false,
                    ptr::null(),
                    to.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeTokenUnpermuteGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeTokenUnpermute(ws, len, exec, ctx.stream) },
            "aclnnMoeTokenUnpermute",
        )
    }

    /// Zero-sync on-device MoE routing (`aclnnMoeInitRoutingV3`):
    /// Filters `expert_idx` to `[first_expert, last_expert)`, computes `expert_tokens_out` (`[E_local]` I64 counts)
    /// ON DEVICE, and optionally fuses dynamic INT8 quantization (`quant_mode = 1`)!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_init_routing_v3(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        expert_idx_i32: &Tensor,
        scale_optional: Option<&Tensor>,
        active_num: i64,
        expert_num: i64,
        expert_tokens_num_type: i64, // 1 = count, 0 = cumsum
        quant_mode: i64,             // 1 = dynamic INT8 quant, -1 = no quant
        active_expert_range: [i64; 2],
        expanded_x_out: &mut Tensor,
        expanded_row_idx_out: &mut Tensor,
        expert_tokens_out: &mut Tensor,
        expanded_scale_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let te = expert_idx_i32.to_acl()?;
        let ts = match scale_optional {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let range_arr = AclIntArrayGuard::from_slice(&active_expert_range)?;
        let ox = expanded_x_out.to_acl()?;
        let ori = expanded_row_idx_out.to_acl()?;
        let oet = expert_tokens_out.to_acl()?;
        let os = match expanded_scale_out {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMoeInitRoutingV3GetWorkspaceSize(
                    tx.0,
                    te.0,
                    ts.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    active_num,
                    0, // expert_capacity
                    expert_num,
                    0, // drop_pad_mode = 0
                    expert_tokens_num_type,
                    true, // expert_tokens_num_flag
                    quant_mode,
                    range_arr.0,
                    0, // row_idx_type = 0 (gather-style, matches aclnnMoeTokenUnpermute!)
                    ox.0,
                    ori.0,
                    oet.0,
                    os.as_ref().map_or(ptr::null(), |g| g.0),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMoeInitRoutingV3GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMoeInitRoutingV3(ws, len, exec, ctx.stream) },
            "aclnnMoeInitRoutingV3",
        )
    }

    pub fn ge_scalar_i32(ctx: &mut DeviceCtx, x: &Tensor, val: i32, out_bool: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let sc = AclScalarGuard::i32(val)?;
        let to = out_bool.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnGeScalarGetWorkspaceSize(tx.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnGeScalarGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnGeScalar(ws, len, exec, ctx.stream) }, "aclnnGeScalar")
    }

    pub fn lt_scalar_i32(ctx: &mut DeviceCtx, x: &Tensor, val: i32, out_bool: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let sc = AclScalarGuard::i32(val)?;
        let to = out_bool.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnLtScalarGetWorkspaceSize(tx.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnLtScalarGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnLtScalar(ws, len, exec, ctx.stream) }, "aclnnLtScalar")
    }

    pub fn bitwise_and(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnBitwiseAndTensorGetWorkspaceSize(ta.0, tb.0, to.0, &mut ws_size, &mut exec) },
            "aclnnBitwiseAndTensorGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnBitwiseAndTensor(ws, len, exec, ctx.stream) },
            "aclnnBitwiseAndTensor",
        )
    }

    pub fn mhc_pre_sinkhorn_v2(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        phi: &Tensor,
        alpha: &Tensor,
        bias: &Tensor,
        premix: Option<&Tensor>,
        hc_mult: i64,
        num_iters: i64,
        hc_eps: f64,
        norm_eps: f64,
        hin: &mut Tensor,
        h_post: &mut Tensor,
        h_res_flat: &mut Tensor,
        h_pre: &mut Tensor,
        hc_before_norm: &mut Tensor,
        inv_rms: &mut Tensor,
        sum_out: &mut Tensor,
        norm_out: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let tp = phi.to_acl()?;
        let ta = alpha.to_acl()?;
        let tb = bias.to_acl()?;
        let tpm = match premix {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let ohin = hin.to_acl()?;
        let ohpost = h_post.to_acl()?;
        let ohres = h_res_flat.to_acl()?;
        let ohpre = h_pre.to_acl()?;
        let obn = hc_before_norm.to_acl()?;
        let oir = inv_rms.to_acl()?;
        let osum = sum_out.to_acl()?;
        let onrm = norm_out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMhcPreSinkhornV2GetWorkspaceSize(
                    tx.0,
                    tp.0,
                    ta.0,
                    tb.0,
                    tpm.as_ref().map_or(ptr::null(), |g| g.0),
                    hc_mult,
                    num_iters,
                    hc_eps,
                    norm_eps,
                    false,
                    false,
                    ohin.0,
                    ohpost.0,
                    ohres.0,
                    ohpre.0,
                    obn.0,
                    oir.0,
                    osum.0,
                    onrm.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnMhcPreSinkhornV2GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMhcPreSinkhornV2(ws, len, exec, ctx.stream) },
            "aclnnMhcPreSinkhornV2",
        )
    }

    pub fn mhc_post(
        ctx: &mut DeviceCtx,
        residual: &Tensor,
        h_res: &Tensor,
        h_out: &Tensor,
        h_post: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        let tx = residual.to_acl()?;
        let tr = h_res.to_acl()?;
        let tho = h_out.to_acl()?;
        let thp = h_post.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMhcPostGetWorkspaceSize(tx.0, tr.0, tho.0, thp.0, to.0, &mut ws_size, &mut exec)
            },
            "aclnnMhcPostGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnMhcPost(ws, len, exec, ctx.stream) },
            "aclnnMhcPost",
        )
    }

    /// Interleaved RoPE directly on `AclTensorGuard` views (supports non-contiguous partial last-64 slice in-place!).
    pub fn interleave_rope_acl(
        ctx: &mut DeviceCtx,
        x: &AclTensorGuard,
        cos: &AclTensorGuard,
        sin: &AclTensorGuard,
        out: &AclTensorGuard,
    ) -> Result<()> {
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnInterleaveRopeGetWorkspaceSize(x.0, cos.0, sin.0, out.0, &mut ws_size, &mut exec)
            },
            "aclnnInterleaveRopeGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnInterleaveRope(ws, len, exec, ctx.stream) },
            "aclnnInterleaveRope",
        )
    }

    /// Fused in-place partial interleaved RoPE (`aclnnInplacePartialRotaryMul`, mode=1 = interleave).
    /// `x_4d`: `[T, 1, H, D]` BF16, `cos`/`sin`: `[T, 1, 1, rope_dim]` BF16, `slice`: `[start, end]`.
    pub fn inplace_partial_rotary_mul(
        ctx: &mut DeviceCtx,
        x_4d: &AclTensorGuard,
        cos_4d: &AclTensorGuard,
        sin_4d: &AclTensorGuard,
        start: i64,
        end: i64,
    ) -> Result<()> {
        let slice_arr = AclIntArrayGuard::from_slice(&[start, end])?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnInplacePartialRotaryMulGetWorkspaceSize(
                    x_4d.0,
                    cos_4d.0,
                    sin_4d.0,
                    1, // interleave
                    slice_arr.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnInplacePartialRotaryMulGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnInplacePartialRotaryMul(ws, len, exec, ctx.stream) },
            "aclnnInplacePartialRotaryMul",
        )
    }

    /// Standard RotaryPositionEmbedding (`mode = 2` for interleave).
    pub fn rotary_position_embedding(
        ctx: &mut DeviceCtx,
        x: &AclTensorGuard,
        cos: &AclTensorGuard,
        sin: &AclTensorGuard,
        mode: i64,
        out: &AclTensorGuard,
    ) -> Result<()> {
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                    x.0,
                    cos.0,
                    sin.0,
                    mode,
                    out.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnRotaryPositionEmbeddingGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnRotaryPositionEmbedding(ws, len, exec, ctx.stream) },
            "aclnnRotaryPositionEmbedding",
        )
    }

    pub fn transpose_batch_matmul(
        ctx: &mut DeviceCtx,
        x1: &Tensor,
        x2: &Tensor,
        perm_x1: &[i64],
        perm_x2: &[i64],
        perm_y: &[i64],
        out: &mut Tensor,
    ) -> Result<()> {
        let tx1 = x1.to_acl()?;
        let tx2 = x2.to_acl()?;
        let to = out.to_acl()?;
        let px1 = AclIntArrayGuard::from_slice(perm_x1)?;
        let px2 = AclIntArrayGuard::from_slice(perm_x2)?;
        let py = AclIntArrayGuard::from_slice(perm_y)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnTransposeBatchMatMulGetWorkspaceSize(
                    tx1.0,
                    tx2.0,
                    ptr::null(),
                    ptr::null(),
                    px1.0,
                    px2.0,
                    py.0,
                    0,
                    1,
                    to.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnTransposeBatchMatMulGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnTransposeBatchMatMul(ws, len, exec, ctx.stream) },
            "aclnnTransposeBatchMatMul",
        )
    }

    pub fn batch_matmul(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnBatchMatMulGetWorkspaceSize(ta.0, tb.0, to.0, 0, &mut ws_size, &mut exec) },
            "aclnnBatchMatMulGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnBatchMatMul(ws, len, exec, ctx.stream) },
            "aclnnBatchMatMul",
        )
    }

    pub fn sparse_flash_mla_metadata(
        ctx: &mut DeviceCtx,
        cu_seqlens_q: &Tensor,
        seqused_ori_kv: &Tensor,
        seqused_cmp_kv: Option<&Tensor>,
        cmp_residual_kv: Option<&Tensor>,
        num_heads_q: i64,
        head_dim: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_ori_kv: i64,
        max_seqlen_cmp_kv: i64,
        cmp_topk: i64,
        cmp_ratio: i64,
        ori_mask_mode: i64,
        cmp_mask_mode: i64,
        ori_win_left: i64,
        ori_win_right: i64,
        has_cmp_kv: bool,
        meta_out: &mut Tensor,
    ) -> Result<()> {
        let tcq = cu_seqlens_q.to_acl()?;
        let tso = seqused_ori_kv.to_acl()?;
        let tsc = match seqused_cmp_kv {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let tcr = match cmp_residual_kv {
            Some(t) => Some(t.to_acl()?),
            None => None,
        };
        let tm = meta_out.to_acl()?;
        let lq = CString::new("TND")?;
        let lkv = CString::new("PA_BBND")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnSparseFlashMlaMetadataGetWorkspaceSize(
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    tso.0,
                    tsc.as_ref().map_or(ptr::null(), |g| g.0),
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    ptr::null(),
                    num_heads_q,
                    1,
                    head_dim,
                    batch_size,
                    max_seqlen_q,
                    max_seqlen_ori_kv,
                    max_seqlen_cmp_kv,
                    0,
                    cmp_topk,
                    cmp_ratio,
                    ori_mask_mode,
                    cmp_mask_mode,
                    ori_win_left,
                    ori_win_right,
                    lq.as_ptr(),
                    lkv.as_ptr(),
                    true,
                    has_cmp_kv,
                    tm.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnSparseFlashMlaMetadataGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnSparseFlashMlaMetadata(ws, len, exec, ctx.stream) },
            "aclnnSparseFlashMlaMetadata",
        )
    }

    pub fn sparse_flash_mla(
        ctx: &mut DeviceCtx,
        q: &Tensor,
        ori_kv: &Tensor,
        cmp_kv: Option<&Tensor>,
        cmp_sparse_indices: Option<&Tensor>,
        ori_block_table: &Tensor,
        cmp_block_table: Option<&Tensor>,
        cu_seqlens_q: &Tensor,
        seqused_ori_kv: &Tensor,
        seqused_cmp_kv: Option<&Tensor>,
        cmp_residual_kv: Option<&Tensor>,
        sinks: &Tensor,
        metadata: &Tensor,
        softmax_scale: f64,
        cmp_ratio: i64,
        ori_mask_mode: i64,
        cmp_mask_mode: i64,
        ori_win_left: i64,
        ori_win_right: i64,
        attn_out: &mut Tensor,
    ) -> Result<()> {
        let tq = q.to_acl()?;
        let tokv = ori_kv.to_acl()?;
        let tckv = match cmp_kv { Some(t) => Some(t.to_acl()?), None => None };
        let tci = match cmp_sparse_indices { Some(t) => Some(t.to_acl()?), None => None };
        let tobt = ori_block_table.to_acl()?;
        let tcbt = match cmp_block_table { Some(t) => Some(t.to_acl()?), None => None };
        let tcq = cu_seqlens_q.to_acl()?;
        let tso = seqused_ori_kv.to_acl()?;
        let tsc = match seqused_cmp_kv { Some(t) => Some(t.to_acl()?), None => None };
        let tcr = match cmp_residual_kv { Some(t) => Some(t.to_acl()?), None => None };
        let tsnk = sinks.to_acl()?;
        let tm = metadata.to_acl()?;
        let to = attn_out.to_acl()?;
        let mut lq = b"TND\0".to_vec();
        let mut lkv = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnSparseFlashMlaGetWorkspaceSize(
                    tq.0,
                    tokv.0,
                    tckv.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    tci.as_ref().map_or(ptr::null(), |g| g.0),
                    tobt.0,
                    tcbt.as_ref().map_or(ptr::null(), |g| g.0),
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    tso.0,
                    tsc.as_ref().map_or(ptr::null(), |g| g.0),
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    ptr::null(),
                    tsnk.0,
                    tm.0,
                    softmax_scale,
                    cmp_ratio,
                    ori_mask_mode,
                    cmp_mask_mode,
                    ori_win_left,
                    ori_win_right,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lkv.as_mut_ptr() as *mut std::ffi::c_char,
                    1,
                    false,
                    to.0,
                    ptr::null(),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnSparseFlashMlaGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnSparseFlashMla(ws, len, exec, ctx.stream) },
            "aclnnSparseFlashMla",
        )
    }

    /// DSpark non-causal bidirectional SWA metadata (`ori_topk = 256`, `ori_topk_length`, `ori_mask_mode = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_flash_mla_metadata_dspark(
        ctx: &mut DeviceCtx,
        cu_seqlens_q: &Tensor,
        seqused_ori_kv: &Tensor,
        ori_topk_length: &Tensor,
        num_heads_q: i64,
        head_dim: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_ori_kv: i64,
        ori_topk: i64,
        ori_win_left: i64,
        meta_out: &mut Tensor,
    ) -> Result<()> {
        let tcq = cu_seqlens_q.to_acl()?;
        let tso = seqused_ori_kv.to_acl()?;
        let totl = ori_topk_length.to_acl()?;
        let tm = meta_out.to_acl()?;
        let lq = CString::new("TND")?;
        let lkv = CString::new("PA_BBND")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnSparseFlashMlaMetadataGetWorkspaceSize(
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    tso.0,
                    ptr::null(),
                    ptr::null(),
                    totl.0, // oriTopkLengthOptional
                    ptr::null(),
                    num_heads_q,
                    1,
                    head_dim,
                    batch_size,
                    max_seqlen_q,
                    max_seqlen_ori_kv,
                    0,
                    ori_topk,
                    0,
                    0, // cmp_ratio = 0 (SWA only)
                    0, // ori_mask_mode = 0 (non-causal explicit ori_sparse_indices)
                    0, // cmp_mask_mode = 0
                    ori_win_left,
                    0,
                    lq.as_ptr(),
                    lkv.as_ptr(),
                    true,
                    false,
                    tm.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnSparseFlashMlaMetadataGetWorkspaceSize(dspark)",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnSparseFlashMlaMetadata(ws, len, exec, ctx.stream) },
            "aclnnSparseFlashMlaMetadata(dspark)",
        )
    }

    /// DSpark non-causal bidirectional SWA attention using logical `ori_sparse_indices` + `ori_topk_length`.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_flash_mla_dspark(
        ctx: &mut DeviceCtx,
        q: &Tensor,
        ori_kv: &Tensor,
        ori_sparse_indices: &Tensor,
        ori_block_table: &Tensor,
        cu_seqlens_q: &Tensor,
        seqused_ori_kv: &Tensor,
        ori_topk_length: &Tensor,
        sinks: &Tensor,
        metadata: &Tensor,
        softmax_scale: f64,
        ori_win_left: i64,
        attn_out: &mut Tensor,
    ) -> Result<()> {
        let tq = q.to_acl()?;
        let tokv = ori_kv.to_acl()?;
        let toi = ori_sparse_indices.to_acl()?;
        let tobt = ori_block_table.to_acl()?;
        let tcq = cu_seqlens_q.to_acl()?;
        let tso = seqused_ori_kv.to_acl()?;
        let totl = ori_topk_length.to_acl()?;
        let tsnk = sinks.to_acl()?;
        let tm = metadata.to_acl()?;
        let to = attn_out.to_acl()?;
        let mut lq = b"TND\0".to_vec();
        let mut lkv = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnSparseFlashMlaGetWorkspaceSize(
                    tq.0,
                    tokv.0,
                    ptr::null(),
                    toi.0, // ori_sparse_indices_opt (logical positions [T, 1, 256])
                    ptr::null(),
                    tobt.0,
                    ptr::null(),
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    tso.0,
                    ptr::null(),
                    ptr::null(),
                    totl.0, // ori_topk_length_opt ([T, 1] I32)
                    ptr::null(),
                    tsnk.0,
                    tm.0,
                    softmax_scale,
                    0, // cmp_ratio = 0
                    0, // ori_mask_mode = 0 (non-causal)
                    0, // cmp_mask_mode = 0
                    ori_win_left,
                    0,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lkv.as_mut_ptr() as *mut std::ffi::c_char,
                    1, // topk_value_mode = 1 (logical token positions via ori_block_table)
                    false,
                    to.0,
                    ptr::null(),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnSparseFlashMlaGetWorkspaceSize(dspark)",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnSparseFlashMla(ws, len, exec, ctx.stream) },
            "aclnnSparseFlashMla(dspark)",
        )
    }

    /// Serialize ONLY the very first custom AICPU `.so` load per device (with `ctx.sync()`),
    /// after which all 8 NPUs execute QLI/QSLI metadata kernels 100% concurrently and lock-free!
    static QLI_META_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static QLI_V3_INIT_MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static QSLI_INIT_MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    pub fn quant_lightning_indexer_v3_metadata(
        ctx: &mut DeviceCtx,
        cu_seqlens_q: &Tensor,
        seqused_k: &Tensor,
        cmp_residual_k: Option<&Tensor>,
        num_heads_q: i64,
        head_dim: i64,
        topk: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
        cmp_ratio: i64,
        candidate_topk_blocks: i64,
        candidate_block_size: i64,
        meta_out: &mut Tensor,
    ) -> Result<()> {
        let dev_bit = 1u32 << ((ctx.device_id as u32) & 31);
        let first_init = (QLI_V3_INIT_MASK.load(std::sync::atomic::Ordering::Acquire) & dev_bit) == 0;
        let _guard = if first_init { Some(QLI_META_LOCK.lock().unwrap()) } else { None };
        let tcq = cu_seqlens_q.to_acl()?;
        let tsk = seqused_k.to_acl()?;
        let tcr = match cmp_residual_k { Some(t) => Some(t.to_acl()?), None => None };
        let tm = meta_out.to_acl()?;
        let mut lq = b"TND\0".to_vec();
        let mut lk = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnQuantLightningIndexerV3MetadataGetWorkspaceSize(
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    tsk.0,
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    num_heads_q,
                    1,
                    head_dim,
                    topk,
                    2, // quant_mode = 2 (INT8)
                    batch_size,
                    max_seqlen_q,
                    max_seqlen_k,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lk.as_mut_ptr() as *mut std::ffi::c_char,
                    3, // rightDownCausal
                    cmp_ratio,
                    candidate_topk_blocks,
                    candidate_block_size,
                    ptr::null(),
                    tm.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnQuantLightningIndexerV3MetadataGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnQuantLightningIndexerV3Metadata(ws, len, exec, ctx.stream) },
            "aclnnQuantLightningIndexerV3Metadata",
        )?;
        if first_init {
            ctx.sync()?;
            QLI_V3_INIT_MASK.fetch_or(dev_bit, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    pub fn quant_lightning_indexer_v3(
        ctx: &mut DeviceCtx,
        q_i8: &Tensor,
        k_cache_i8: &Tensor,
        w_f16: &Tensor,
        q_descale_f16: &Tensor,
        k_descale_f16: &Tensor,
        cu_seqlens_q: &Tensor,
        seqused_k: &Tensor,
        cmp_residual_k: Option<&Tensor>,
        block_table: &Tensor,
        metadata: &Tensor,
        topk: i64,
        max_seqlen_q: i64,
        cmp_ratio: i64,
        candidate_topk_blocks: i64,
        candidate_block_size: i64,
        sparse_indices_out: &mut Tensor,
        candidate_blocks_out: Option<&mut Tensor>,
        candidate_len_out: Option<&mut Tensor>,
    ) -> Result<()> {
        let tq = q_i8.to_acl()?;
        let tk = k_cache_i8.to_acl()?;
        let tw = w_f16.to_acl()?;
        let tqs = q_descale_f16.to_acl()?;
        let tks = k_descale_f16.to_acl()?;
        let tcq = cu_seqlens_q.to_acl()?;
        let tsk = seqused_k.to_acl()?;
        let tcr = match cmp_residual_k { Some(t) => Some(t.to_acl()?), None => None };
        let tbt = block_table.to_acl()?;
        let tm = metadata.to_acl()?;
        let osi = sparse_indices_out.to_acl()?;
        let osv = ctx.empty_bf16_0.as_ref().unwrap().to_acl()?;
        let oc = match candidate_blocks_out { Some(t) => Some(t.to_acl()?), None => None };
        let ocl = match candidate_len_out { Some(t) => Some(t.to_acl()?), None => None };
        let mut lq = b"TND\0".to_vec();
        let mut lk = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnQuantLightningIndexerV3GetWorkspaceSize(
                    tq.0,
                    tk.0,
                    tw.0,
                    tqs.0,
                    tks.0,
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    tsk.0,
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    tbt.0,
                    ptr::null(),
                    tm.0,
                    ptr::null(),
                    topk,
                    2,
                    max_seqlen_q,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lk.as_mut_ptr() as *mut std::ffi::c_char,
                    3,
                    cmp_ratio,
                    0,
                    candidate_topk_blocks,
                    candidate_block_size,
                    ptr::null(),
                    osi.0,
                    osv.0,
                    oc.as_ref().map_or(ptr::null(), |g| g.0),
                    ocl.as_ref().map_or(ptr::null(), |g| g.0),
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnQuantLightningIndexerV3GetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnQuantLightningIndexerV3(ws, len, exec, ctx.stream) },
            "aclnnQuantLightningIndexerV3",
        )
    }

    pub fn quant_sparse_lightning_indexer_metadata(
        ctx: &mut DeviceCtx,
        cu_seqlens_q: &Tensor,
        seqused_k: &Tensor,
        cmp_residual_k: Option<&Tensor>,
        num_heads_q: i64,
        head_dim: i64,
        topk: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
        cmp_ratio: i64,
        candidate_block_size: i64,
        meta_out: &mut Tensor,
    ) -> Result<()> {
        let dev_bit = 1u32 << ((ctx.device_id as u32) & 31);
        let first_init = (QSLI_INIT_MASK.load(std::sync::atomic::Ordering::Acquire) & dev_bit) == 0;
        let _guard = if first_init { Some(QLI_META_LOCK.lock().unwrap()) } else { None };
        let tcq = cu_seqlens_q.to_acl()?;
        let tsk = seqused_k.to_acl()?;
        let tcr = match cmp_residual_k { Some(t) => Some(t.to_acl()?), None => None };
        let tm = meta_out.to_acl()?;
        let mut lq = b"TND\0".to_vec();
        let mut lk = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnQuantSparseLightningIndexerMetadataGetWorkspaceSize(
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    tsk.0,
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    ptr::null(),
                    num_heads_q,
                    1,
                    head_dim,
                    topk,
                    2,
                    batch_size,
                    max_seqlen_q,
                    max_seqlen_k,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lk.as_mut_ptr() as *mut std::ffi::c_char,
                    3,
                    cmp_ratio,
                    candidate_block_size,
                    tm.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnQuantSparseLightningIndexerMetadataGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnQuantSparseLightningIndexerMetadata(ws, len, exec, ctx.stream) },
            "aclnnQuantSparseLightningIndexerMetadata",
        )?;
        if first_init {
            ctx.sync()?;
            QSLI_INIT_MASK.fetch_or(dev_bit, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    pub fn quant_sparse_lightning_indexer(
        ctx: &mut DeviceCtx,
        q_i8: &Tensor,
        k_cache_i8: &Tensor,
        w_f16: &Tensor,
        q_descale_f16: &Tensor,
        k_descale_f16: &Tensor,
        cu_seqlens_q: &Tensor,
        seqused_k: &Tensor,
        cmp_residual_k: Option<&Tensor>,
        block_table: &Tensor,
        metadata: &Tensor,
        candidate_block_indices: &Tensor,
        candidate_block_len: Option<&Tensor>,
        topk: i64,
        max_seqlen_q: i64,
        cmp_ratio: i64,
        candidate_block_size: i64,
        sparse_indices_out: &mut Tensor,
    ) -> Result<()> {
        let tq = q_i8.to_acl()?;
        let tk = k_cache_i8.to_acl()?;
        let tw = w_f16.to_acl()?;
        let tqs = q_descale_f16.to_acl()?;
        let tks = k_descale_f16.to_acl()?;
        let tcq = cu_seqlens_q.to_acl()?;
        let tsk = seqused_k.to_acl()?;
        let tcr = match cmp_residual_k { Some(t) => Some(t.to_acl()?), None => None };
        let tbt = block_table.to_acl()?;
        let tm = metadata.to_acl()?;
        let tcbi = candidate_block_indices.to_acl()?;
        let tcbl = match candidate_block_len { Some(t) => Some(t.to_acl()?), None => None };
        let osi = sparse_indices_out.to_acl()?;
        let osv = ctx.empty_bf16_0.as_ref().unwrap().to_acl()?;
        let mut lq = b"TND\0".to_vec();
        let mut lk = b"PA_BBND\0".to_vec();
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnQuantSparseLightningIndexerGetWorkspaceSize(
                    tq.0,
                    tk.0,
                    tw.0,
                    tqs.0,
                    tks.0,
                    tcq.0,
                    ptr::null(),
                    ptr::null(),
                    tsk.0,
                    tcr.as_ref().map_or(ptr::null(), |g| g.0),
                    tbt.0,
                    ptr::null(),
                    tm.0,
                    tcbi.0,
                    tcbl.as_ref().map_or(ptr::null(), |g| g.0),
                    topk,
                    2,
                    max_seqlen_q,
                    lq.as_mut_ptr() as *mut std::ffi::c_char,
                    lk.as_mut_ptr() as *mut std::ffi::c_char,
                    3,
                    cmp_ratio,
                    0,
                    candidate_block_size,
                    osi.0,
                    osv.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnQuantSparseLightningIndexerGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        // CANN 9.3.0.P257 `QuantSparseLightningIndexer` reads uninitialized scratch /
        // Ascend C SysWorkspace state from `ws` during split-K (>65,536-token, i.e. >512 blocks)
        // Top-K merges, deterministically faulting `VMS4V2.f32` (`retCode=0x26`, `errcode:(0,0x1000,0)`)
        // when reusing a persistent workspace buffer written by preceding ops.
        // Use fast AIV `aclnnInplaceFillScalar(0)` (1,200 GB/s HBM -> ~0.1 ms for 115 MiB!) instead of
        // SDMA `aclrtMemsetAsync` (~15 GB/s -> 7.7 ms!), and cover both eager & graphed paths up to 1M.
        if block_table.shape.get(1).copied().unwrap_or(0) > 512 && !ws.is_null() && len > 0 {
            let n_u32 = ((len as usize) + 3) / 4;
            let ws_tensor = Tensor {
                buf: DeviceBuf {
                    ptr: ws,
                    bytes: ctx.workspace_cap,
                    device_id: ctx.device_id,
                    owned: false,
                },
                shape: vec![n_u32 as i64],
                strides: vec![1],
                storage_shape: vec![n_u32 as i64],
                dtype: DType::I32,
                format: ACL_FORMAT_ND,
            };
            let tws = ws_tensor.to_acl()?;
            let sc0 = AclScalarGuard::i32(0)?;
            let mut z_ws = 0u64;
            let mut z_exec = ptr::null_mut();
            check_aclnn(
                unsafe { aclnnInplaceFillScalarGetWorkspaceSize(tws.0, sc0.0, &mut z_ws, &mut z_exec) },
                "aclnnInplaceFillScalarGetWorkspaceSize(qsli_ws)",
            )?;
            if z_ws == 0 {
                check_aclnn(
                    unsafe { aclnnInplaceFillScalar(ptr::null_mut(), 0, z_exec, ctx.stream) },
                    "aclnnInplaceFillScalar(qsli_ws)",
                )?;
            } else {
                check_acl(
                    unsafe { aclrtMemsetAsync(ws, ctx.workspace_cap, 0, len as usize, ctx.stream) },
                    "aclrtMemsetAsync(qsli_workspace)",
                )?;
            }
        }
        check_aclnn(
            unsafe { aclnnQuantSparseLightningIndexer(ws, len, exec, ctx.stream) },
            "aclnnQuantSparseLightningIndexer",
        )
    }

    pub fn embedding(ctx: &mut DeviceCtx, weight: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()> {
        let tw = weight.to_acl()?;
        let ti = indices.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnEmbeddingGetWorkspaceSize(tw.0, ti.0, to.0, &mut ws_size, &mut exec) },
            "aclnnEmbeddingGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnEmbedding(ws, len, exec, ctx.stream) }, "aclnnEmbedding")
    }

    pub fn cast(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnCastGetWorkspaceSize(tx.0, out.dtype.to_acl(), to.0, &mut ws_size, &mut exec) },
            "aclnnCastGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnCast(ws, len, exec, ctx.stream) }, "aclnnCast")
    }

    pub fn add(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, alpha: f32, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let sc = AclScalarGuard::f32(alpha)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnAddGetWorkspaceSize(ta.0, tb.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnAddGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnAdd(ws, len, exec, ctx.stream) }, "aclnnAdd")
    }

    pub fn add_i32(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let sc = AclScalarGuard::i32(1)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnAddGetWorkspaceSize(ta.0, tb.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnAddGetWorkspaceSize(i32)",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnAdd(ws, len, exec, ctx.stream) }, "aclnnAdd(i32)")
    }

    pub fn inplace_add(ctx: &mut DeviceCtx, a: &mut Tensor, b: &Tensor, alpha: f32) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let sc = AclScalarGuard::f32(alpha)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnInplaceAddGetWorkspaceSize(ta.0, tb.0, sc.0, &mut ws_size, &mut exec) },
            "aclnnInplaceAddGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnInplaceAdd(ws, len, exec, ctx.stream) }, "aclnnInplaceAdd")
    }

    pub fn adds(ctx: &mut DeviceCtx, a: &Tensor, s: f32, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let sc = AclScalarGuard::f32(s)?;
        let one = AclScalarGuard::f32(1.0)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnAddsGetWorkspaceSize(ta.0, sc.0, one.0, to.0, &mut ws_size, &mut exec) },
            "aclnnAddsGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnAdds(ws, len, exec, ctx.stream) }, "aclnnAdds")
    }

    pub fn sub(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let one = AclScalarGuard::f32(1.0)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSubGetWorkspaceSize(ta.0, tb.0, one.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSubGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSub(ws, len, exec, ctx.stream) }, "aclnnSub")
    }

    pub fn mul(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnMulGetWorkspaceSize(ta.0, tb.0, to.0, &mut ws_size, &mut exec) },
            "aclnnMulGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnMul(ws, len, exec, ctx.stream) }, "aclnnMul")
    }

    pub fn muls(ctx: &mut DeviceCtx, a: &Tensor, s: f32, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let sc = AclScalarGuard::f32(s)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnMulsGetWorkspaceSize(ta.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnMulsGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnMuls(ws, len, exec, ctx.stream) }, "aclnnMuls")
    }

    pub fn inplace_muls(ctx: &mut DeviceCtx, a: &mut Tensor, s: f32) -> Result<()> {
        let ta = a.to_acl()?;
        let sc = AclScalarGuard::f32(s)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnInplaceMulsGetWorkspaceSize(ta.0, sc.0, &mut ws_size, &mut exec) },
            "aclnnInplaceMulsGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnInplaceMuls(ws, len, exec, ctx.stream) }, "aclnnInplaceMuls")
    }

    pub fn div(ctx: &mut DeviceCtx, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let ta = a.to_acl()?;
        let tb = b.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnDivGetWorkspaceSize(ta.0, tb.0, to.0, &mut ws_size, &mut exec) },
            "aclnnDivGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnDiv(ws, len, exec, ctx.stream) }, "aclnnDiv")
    }

    pub fn sigmoid(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSigmoidGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSigmoidGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSigmoid(ws, len, exec, ctx.stream) }, "aclnnSigmoid")
    }

    pub fn silu(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSiluGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSiluGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSilu(ws, len, exec, ctx.stream) }, "aclnnSilu")
    }

    pub fn gelu(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnGeluGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnGeluGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnGelu(ws, len, exec, ctx.stream) }, "aclnnGelu")
    }

    pub fn softmax(ctx: &mut DeviceCtx, x: &Tensor, dim: i64, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSoftmaxGetWorkspaceSize(tx.0, dim, to.0, &mut ws_size, &mut exec) },
            "aclnnSoftmaxGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSoftmax(ws, len, exec, ctx.stream) }, "aclnnSoftmax")
    }

    /// Async device-to-device byte-range copy on `ctx.stream` (used for zero-sync vision embedding splice).
    pub fn copy_d2d_bytes_async(
        ctx: &DeviceCtx,
        dst: &mut Tensor,
        dst_byte_offset: usize,
        src: &Tensor,
        src_byte_offset: usize,
        nbytes: usize,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            dst_byte_offset + nbytes <= dst.buf.bytes && src_byte_offset + nbytes <= src.buf.bytes,
            "copy_d2d_bytes_async out of bounds: dst={}..{}/{}, src={}..{}/{}",
            dst_byte_offset,
            dst_byte_offset + nbytes,
            dst.buf.bytes,
            src_byte_offset,
            src_byte_offset + nbytes,
            src.buf.bytes
        );
        let dst_ptr = unsafe { (dst.buf.ptr as *mut u8).add(dst_byte_offset) as *mut c_void };
        let src_ptr = unsafe { (src.buf.ptr as *const u8).add(src_byte_offset) as *const c_void };
        check_acl(
            unsafe {
                aclrtMemcpyAsync(
                    dst_ptr,
                    nbytes,
                    src_ptr,
                    nbytes,
                    ACL_MEMCPY_DEVICE_TO_DEVICE,
                    ctx.stream,
                )
            },
            "aclrtMemcpyAsync(D2D)",
        )
    }

    pub fn softplus(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let beta = AclScalarGuard::f32(1.0)?;
        let thresh = AclScalarGuard::f32(20.0)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSoftplusGetWorkspaceSize(tx.0, beta.0, thresh.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSoftplusGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSoftplus(ws, len, exec, ctx.stream) }, "aclnnSoftplus")
    }

    pub fn sqrt(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSqrtGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSqrtGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSqrt(ws, len, exec, ctx.stream) }, "aclnnSqrt")
    }

    pub fn rsqrt(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnRsqrtGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnRsqrtGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnRsqrt(ws, len, exec, ctx.stream) }, "aclnnRsqrt")
    }

    pub fn abs(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnAbsGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnAbsGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnAbs(ws, len, exec, ctx.stream) }, "aclnnAbs")
    }

    pub fn neg(ctx: &mut DeviceCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnNegGetWorkspaceSize(tx.0, to.0, &mut ws_size, &mut exec) },
            "aclnnNegGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnNeg(ws, len, exec, ctx.stream) }, "aclnnNeg")
    }

    pub fn clamp_min(ctx: &mut DeviceCtx, x: &Tensor, min_val: f32, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let sc = AclScalarGuard::f32(min_val)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnClampMinGetWorkspaceSize(tx.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnClampMinGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnClampMin(ws, len, exec, ctx.stream) }, "aclnnClampMin")
    }

    pub fn lt_scalar(ctx: &mut DeviceCtx, x: &Tensor, val: f32, out_bool: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let sc = AclScalarGuard::f32(val)?;
        let to = out_bool.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnLtScalarGetWorkspaceSize(tx.0, sc.0, to.0, &mut ws_size, &mut exec) },
            "aclnnLtScalarGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnLtScalar(ws, len, exec, ctx.stream) }, "aclnnLtScalar")
    }

    pub fn s_where(ctx: &mut DeviceCtx, cond: &Tensor, x: &Tensor, y: &Tensor, out: &mut Tensor) -> Result<()> {
        let tc = cond.to_acl()?;
        let tx = x.to_acl()?;
        let ty = y.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnSWhereGetWorkspaceSize(tc.0, tx.0, ty.0, to.0, &mut ws_size, &mut exec) },
            "aclnnSWhereGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnSWhere(ws, len, exec, ctx.stream) }, "aclnnSWhere")
    }

    pub fn reduce_sum(ctx: &mut DeviceCtx, x: &Tensor, dims: &[i64], keep_dims: bool, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let td = AclIntArrayGuard::from_slice(dims)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnReduceSumGetWorkspaceSize(tx.0, td.0, keep_dims, out.dtype.to_acl(), to.0, &mut ws_size, &mut exec)
            },
            "aclnnReduceSumGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnReduceSum(ws, len, exec, ctx.stream) }, "aclnnReduceSum")
    }

    pub fn mean(ctx: &mut DeviceCtx, x: &Tensor, dims: &[i64], keep_dims: bool, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let td = AclIntArrayGuard::from_slice(dims)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnMeanGetWorkspaceSize(tx.0, td.0, keep_dims, out.dtype.to_acl(), to.0, &mut ws_size, &mut exec)
            },
            "aclnnMeanGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnMean(ws, len, exec, ctx.stream) }, "aclnnMean")
    }

    pub fn topk(
        ctx: &mut DeviceCtx,
        x: &Tensor,
        k: i64,
        dim: i64,
        largest: bool,
        sorted: bool,
        vals_out: &mut Tensor,
        idx_out: &mut Tensor,
    ) -> Result<()> {
        let tx = x.to_acl()?;
        let tv = vals_out.to_acl()?;
        let ti = idx_out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnTopkGetWorkspaceSize(tx.0, k, dim, largest, sorted, tv.0, ti.0, &mut ws_size, &mut exec)
            },
            "aclnnTopkGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnTopk(ws, len, exec, ctx.stream) }, "aclnnTopk")
    }

    pub fn gather(ctx: &mut DeviceCtx, x: &Tensor, dim: i64, index: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let ti = index.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnGatherGetWorkspaceSize(tx.0, dim, ti.0, to.0, &mut ws_size, &mut exec) },
            "aclnnGatherGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnGather(ws, len, exec, ctx.stream) }, "aclnnGather")
    }

    pub fn index_select(ctx: &mut DeviceCtx, x: &Tensor, dim: i64, index: &Tensor, out: &mut Tensor) -> Result<()> {
        let tx = x.to_acl()?;
        let ti = index.to_acl()?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnIndexSelectGetWorkspaceSize(tx.0, dim, ti.0, to.0, &mut ws_size, &mut exec) },
            "aclnnIndexSelectGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnIndexSelect(ws, len, exec, ctx.stream) }, "aclnnIndexSelect")
    }

    pub fn scatter_nd_update(
        ctx: &mut DeviceCtx,
        var_ref: &mut Tensor,
        indices: &Tensor,
        updates: &Tensor,
    ) -> Result<()> {
        let tv = var_ref.to_acl()?;
        let ti = indices.to_acl()?;
        let tu = updates.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnScatterNdUpdateGetWorkspaceSize(tv.0, ti.0, tu.0, &mut ws_size, &mut exec) },
            "aclnnScatterNdUpdateGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnScatterNdUpdate(ws, len, exec, ctx.stream) },
            "aclnnScatterNdUpdate",
        )
    }

    pub fn inplace_copy_acl(ctx: &mut DeviceCtx, dst: &AclTensorGuard, src: &AclTensorGuard) -> Result<()> {
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnInplaceCopyGetWorkspaceSize(dst.0, src.0, &mut ws_size, &mut exec) },
            "aclnnInplaceCopyGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnInplaceCopy(ws, len, exec, ctx.stream) }, "aclnnInplaceCopy")
    }

    pub fn inplace_fill_i32(ctx: &mut DeviceCtx, dst: &mut Tensor, val: i32) -> Result<()> {
        let td = dst.to_acl()?;
        let sc = AclScalarGuard::i32(val)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnInplaceFillScalarGetWorkspaceSize(td.0, sc.0, &mut ws_size, &mut exec) },
            "aclnnInplaceFillScalarGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnInplaceFillScalar(ws, len, exec, ctx.stream) },
            "aclnnInplaceFillScalar",
        )
    }

    pub fn inplace_fill_f32(ctx: &mut DeviceCtx, dst: &mut Tensor, val: f32) -> Result<()> {
        let td = dst.to_acl()?;
        let sc = AclScalarGuard::f32(val)?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnInplaceFillScalarGetWorkspaceSize(td.0, sc.0, &mut ws_size, &mut exec) },
            "aclnnInplaceFillScalarGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnInplaceFillScalar(ws, len, exec, ctx.stream) },
            "aclnnInplaceFillScalar",
        )
    }

    /// Async zero-fill on `ctx.stream` (100% `AclGraph`-capturable).
    pub fn zero_tensor(ctx: &DeviceCtx, dst: &mut Tensor) -> Result<()> {
        check_acl(
            unsafe { aclrtMemsetAsync(dst.buf.ptr, dst.buf.bytes, 0, dst.buf.bytes, ctx.stream) },
            "aclrtMemsetAsync(zero_tensor)",
        )
    }

    pub fn cat(ctx: &mut DeviceCtx, inputs: Vec<AclTensorGuard>, dim: i64, out: &mut Tensor) -> Result<()> {
        let list = AclTensorListGuard::from_owned(inputs)?;
        let to = out.to_acl()?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe { aclnnCatGetWorkspaceSize(list.0, dim, to.0, &mut ws_size, &mut exec) },
            "aclnnCatGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(unsafe { aclnnCat(ws, len, exec, ctx.stream) }, "aclnnCat")
    }

    // =========================================================================
    // Standalone Ascend C (`dav-c220-vec`) Fused AIV Kernels (Zero Python!)
    // =========================================================================

    /// Custom Ascend C fused MoE router (replaces 10 ops: cast + softplus + sqrt + bias +
    /// topk + gather + reduce_sum + div + scale + cast I32). 100% AclGraph-capturable.
    pub fn dsv41_fused_router(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,   // [T, E] BF16 (E=384 or 128)
        gate_bias_f32: &Tensor, // [E] F32
        topk_ids_i32: &mut Tensor, // [T, K] I32
        norm_w_f32: &mut Tensor,   // [T, K] F32
        scale: f32,
    ) -> Result<()> {
        let t = logits_bf16.shape[0];
        let e = logits_bf16.shape[1];
        let k = topk_ids_i32.shape[1];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            logits: *mut c_void,
            bias: *mut c_void,
            ids: *mut c_void,
            w: *mut c_void,
            t: i64,
            e: i64,
            k: i64,
            scale_bits: u64,
        }
        let mut args = Args {
            logits: logits_bf16.buf.ptr,
            bias: gate_bias_f32.buf.ptr,
            ids: topk_ids_i32.buf.ptr,
            w: norm_w_f32.buf.ptr,
            t,
            e,
            k,
            scale_bits: scale.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_router,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_router)",
        )
    }

    /// Custom Ascend C fused router + 64B-aligned pack for Target MoE EP8 AllGather (`[T, 5184] I8`).
    /// Replaces ALL 11 ops before EP8 AllGather (10 router ops + cat) with 1 single AIV launch!
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_router_pack_ep8_i8(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,   // [T, 384] BF16
        gate_bias_f32: &Tensor, // [384] F32
        x_i8: &Tensor,          // [T, 5120] I8
        x_sc: &Tensor,          // [T] F32
        pack_out: &mut Tensor,  // [T, 5184] I8
        scale: f32,
    ) -> Result<()> {
        let t = logits_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            logits: *mut c_void,
            bias: *mut c_void,
            x_i8: *mut c_void,
            x_sc: *mut c_void,
            out: *mut c_void,
            t: i64,
            scale_bits: u64,
        }
        let mut args = Args {
            logits: logits_bf16.buf.ptr,
            bias: gate_bias_f32.buf.ptr,
            x_i8: x_i8.buf.ptr,
            x_sc: x_sc.buf.ptr,
            out: pack_out.buf.ptr,
            t,
            scale_bits: scale.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_router_pack_ep8_i8,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_router_pack_ep8_i8)",
        )
    }

    /// Custom Ascend C fused unpack + local-expert `[first_exp, last_exp)` mask -> BF16
    /// (replaces 10 ops: 5x inplace_copy_acl + ge + lt + and + where + cast).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_unpack_mask_i8(
        ctx: &DeviceCtx,
        pack_ep: &Tensor,          // [T_ep, 5184] I8
        x_i8_ep: &mut Tensor,      // [T_ep, 5120] I8
        x_sc_ep: &mut Tensor,      // [T_ep] F32
        topk_ids_ep: &mut Tensor,  // [T_ep, 6] I32
        masked_w_bf16: &mut Tensor, // [T_ep, 6] BF16
        first_exp: i32,
        last_exp: i32,
    ) -> Result<()> {
        let t_ep = pack_ep.shape[0];
        if t_ep <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            pack: *mut c_void,
            x_i8: *mut c_void,
            x_sc: *mut c_void,
            ids: *mut c_void,
            mw: *mut c_void,
            t_ep: i64,
            first_exp: i64,
            last_exp: i64,
        }
        let mut args = Args {
            pack: pack_ep.buf.ptr,
            x_i8: x_i8_ep.buf.ptr,
            x_sc: x_sc_ep.buf.ptr,
            ids: topk_ids_ep.buf.ptr,
            mw: masked_w_bf16.buf.ptr,
            t_ep,
            first_exp: first_exp as i64,
            last_exp: last_exp as i64,
        };
        let blocks = (t_ep as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_unpack_mask_i8,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_unpack_mask_i8)",
        )
    }

    /// Custom Ascend C fused router (E=128,K=3) + 32B-aligned pack for DSpark BF16 EP8 AllGather.
    /// Replaces ALL 11 ops before DSpark EP8 AllGather with 1 single AIV launch!
    pub fn dsv41_fused_router_pack_ep8_bf16(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,   // [T, 128] BF16
        gate_bias_f32: &Tensor, // [128] F32
        x_bf16: &Tensor,        // [T, 5120] BF16
        pack_out: &mut Tensor,  // [T, 5136] BF16 (10272 B)
        scale: f32,
    ) -> Result<()> {
        let t = logits_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            logits: *mut c_void,
            bias: *mut c_void,
            x: *mut c_void,
            out: *mut c_void,
            t: i64,
            scale_bits: u64,
        }
        let mut args = Args {
            logits: logits_bf16.buf.ptr,
            bias: gate_bias_f32.buf.ptr,
            x: x_bf16.buf.ptr,
            out: pack_out.buf.ptr,
            t,
            scale_bits: scale.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_router_pack_ep8_bf16,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_router_pack_ep8_bf16)",
        )
    }

    /// Custom Ascend C fused unpack + local-expert mask for DSpark BF16 EP8 MoE (replaces 8 ops).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_unpack_mask_bf16(
        ctx: &DeviceCtx,
        pack_ep: &Tensor,          // [T_ep, 5136] BF16
        x_bf16_ep: &mut Tensor,    // [T_ep, 5120] BF16
        topk_ids_ep: &mut Tensor,  // [T_ep, 3] I32
        masked_w_bf16: &mut Tensor, // [T_ep, 3] BF16
        first_exp: i32,
        last_exp: i32,
    ) -> Result<()> {
        let t_ep = pack_ep.shape[0];
        if t_ep <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            pack: *mut c_void,
            x: *mut c_void,
            ids: *mut c_void,
            mw: *mut c_void,
            t_ep: i64,
            first_exp: i64,
            last_exp: i64,
        }
        let mut args = Args {
            pack: pack_ep.buf.ptr,
            x: x_bf16_ep.buf.ptr,
            ids: topk_ids_ep.buf.ptr,
            mw: masked_w_bf16.buf.ptr,
            t_ep,
            first_exp: first_exp as i64,
            last_exp: last_exp as i64,
        };
        let blocks = (t_ep as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_unpack_mask_bf16,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_unpack_mask_bf16)",
        )
    }

    /// Custom Ascend C fused router (E=384, K=6) + 64B-aligned pack for W4A16 BF16 EP8 AllGather (`[T, 10304] I8`).
    pub fn dsv41_fused_router_pack_ep8_bf16_384(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,   // [T, 384] BF16
        gate_bias_f32: &Tensor, // [384] F32
        x_bf16: &Tensor,        // [T, 5120] BF16
        pack_out: &mut Tensor,  // [T, 10304] I8
        scale: f32,
    ) -> Result<()> {
        pack_router_bf16_counted(ctx, logits_bf16, gate_bias_f32, x_bf16, pack_out, scale, None)
    }

    pub(crate) fn pack_router_bf16_counted(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,   // [T, 384] BF16
        gate_bias_f32: &Tensor, // [384] F32
        x_bf16: &Tensor,        // [T, 5120] BF16
        pack_out: &mut Tensor,  // [T, 10304] I8
        scale: f32,
        active: Option<&Tensor>,
    ) -> Result<()> {
        let t = logits_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            logits: *mut c_void,
            bias: *mut c_void,
            x: *mut c_void,
            out: *mut c_void,
            t: i64,
            scale_bits: u64,
            valid: *mut c_void,
        }
        let mut args = Args {
            logits: logits_bf16.buf.ptr,
            bias: gate_bias_f32.buf.ptr,
            x: x_bf16.buf.ptr,
            out: pack_out.buf.ptr,
            t,
            scale_bits: scale.to_bits() as u64,
            valid: active.map_or(ptr::null_mut(), |t| t.buf.ptr),
        };
        let (func, bytes) = if active.is_some() {
            (ctx.custom_aiv.fn_pack_live_bf16_384, std::mem::size_of::<Args>())
        } else {
            (ctx.custom_aiv.fn_router_pack_ep8_bf16_384, std::mem::offset_of!(Args, valid))
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    func,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    bytes,
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_router_pack_ep8_bf16_384)",
        )
    }

    /// Custom Ascend C fused unpack + local-expert mask for W4A16 BF16 EP8 MoE (E=384, K=6).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_unpack_mask_bf16_384(
        ctx: &DeviceCtx,
        pack_ep: &Tensor,           // [T_ep, 10304] I8
        x_bf16_ep: &mut Tensor,     // [T_ep, 5120] BF16
        topk_ids_ep: &mut Tensor,   // [T_ep, 6] I32
        masked_w_bf16: &mut Tensor, // [T_ep, 6] BF16
        first_exp: i32,
        last_exp: i32,
    ) -> Result<()> {
        let t_ep = pack_ep.shape[0];
        if t_ep <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            pack: *mut c_void,
            x: *mut c_void,
            ids: *mut c_void,
            mw: *mut c_void,
            t_ep: i64,
            first_exp: i64,
            last_exp: i64,
        }
        let mut args = Args {
            pack: pack_ep.buf.ptr,
            x: x_bf16_ep.buf.ptr,
            ids: topk_ids_ep.buf.ptr,
            mw: masked_w_bf16.buf.ptr,
            t_ep,
            first_exp: first_exp as i64,
            last_exp: last_exp as i64,
        };
        let blocks = (t_ep as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_unpack_mask_bf16_384,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_unpack_mask_bf16_384)",
        )
    }

    // Keep in sync with the top-3 and top-6 specializations in moe_dispatch.h.
    pub(crate) const MAX_EXPERT_EXPANSION_ROWS: i64 = 384;

    /// Expand BF16 EP rows in stable expert order. The main
    /// model sends six routes per token and DSpark sends three.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_unpack_route_small_bf16(
        ctx: &DeviceCtx,
        packets: &Tensor,
        expanded: &mut Tensor,
        indices: &mut Tensor,
        counts: &mut Tensor,
        masked: &mut Tensor,
        first: i64,
        last: i64,
    ) -> Result<()> {
        let rows = packets.shape[0];
        debug_assert!((1..=MAX_EXPERT_EXPANSION_ROWS).contains(&rows) && (1..=64).contains(&(last - first)));
        let k = masked.shape[1];
        let kernel = match k {
            6 if packets.shape[1] == 10304 && packets.dtype == DType::I8 => {
                ctx.custom_aiv.fn_unpack_route_small_bf16
            }
            3 if packets.shape[1] == 5136 && packets.dtype == DType::BF16 => {
                ctx.custom_aiv.fn_dspark_unpack_route_bf16
            }
            _ => anyhow::bail!("invalid BF16 expert packet for top-{k}"),
        };
        debug_assert!(expanded.shape == [rows * k, 5120] && expanded.dtype == DType::BF16);
        debug_assert!(indices.shape == [rows * k] && indices.dtype == DType::I32);
        debug_assert!(masked.shape == [rows, k] && masked.dtype == DType::BF16);
        debug_assert!(counts.shape == [last - first] && counts.dtype == DType::I64);
        #[repr(C)]
        struct Args {
            packets: *mut c_void,
            expanded: *mut c_void,
            indices: *mut c_void,
            counts: *mut c_void,
            masked: *mut c_void,
            rows: i64,
            first: i64,
            last: i64,
        }
        let mut args = Args {
            packets: packets.buf.ptr,
            expanded: expanded.buf.ptr,
            indices: indices.buf.ptr,
            counts: counts.buf.ptr,
            masked: masked.buf.ptr,
            rows,
            first,
            last,
        };
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    kernel,
                    (rows + (last - first + 7) / 8).min(48) as u32,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_unpack_route_small_bf16)",
        )
    }

    /// Custom Ascend C single-pass FFN RMSNorm + DynamicQuant(INT8):
    /// Emits BOTH `y_bf16` (for router matmul) AND `(y_i8, y_sc)` (for shared + routed experts).
    pub fn dsv41_fused_rms_norm_bf16_i8(
        ctx: &DeviceCtx,
        x_in_bf16: &Tensor,    // [T, 5120] BF16
        gamma_bf16: &Tensor,   // [5120] BF16
        y_bf16_out: &mut Tensor, // [T, 5120] BF16
        y_i8_out: &mut Tensor,   // [T, 5120] I8
        y_sc_out: &mut Tensor,   // [T] F32
        eps: f32,
    ) -> Result<()> {
        let t = x_in_bf16.shape[0];
        let d = *x_in_bf16.shape.last().unwrap_or(&5120);
        if t <= 0 {
            return Ok(());
        }
        unsafe {
            ctx.shared_aiv.launch_rmsnorm_quant_i8_bf16(
                ctx.stream,
                x_in_bf16.buf.ptr,
                ptr::null_mut(),
                gamma_bf16.buf.ptr,
                y_bf16_out.buf.ptr,
                y_i8_out.buf.ptr,
                y_sc_out.buf.ptr,
                t,
                d,
                eps,
                ominix_aiv::NORM_BF16_EMIT_BF16
                    | ominix_aiv::NORM_BF16_EMIT_I8
                    | ominix_aiv::NORM_BF16_ROUND_BEFORE_QUANT,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Custom Ascend C fused Engram gate for Ascend 910B1 (`dav-c220-vec`, replaces 31 ops).
    pub fn dsv41_fused_engram_gate(
        ctx: &DeviceCtx,
        hidden_bf16: &mut Tensor, // [T, 4, 5120] BF16 (updated in place)
        orig_f32: &Tensor,        // [T, 4, 5120] F32
        kv_all_bf16: &Tensor,     // [T, 5*5120] BF16
        qk_weight_f32: &Tensor,   // [4, 5120] F32
        token_mask_f32: &Tensor,  // [T, 1, 1] F32
        eps: f32,
    ) -> Result<()> {
        let t = hidden_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            hidden: *mut c_void,
            orig: *mut c_void,
            kv_all: *mut c_void,
            qkw: *mut c_void,
            mask: *mut c_void,
            t: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            hidden: hidden_bf16.buf.ptr,
            orig: orig_f32.buf.ptr,
            kv_all: kv_all_bf16.buf.ptr,
            qkw: qk_weight_f32.buf.ptr,
            mask: token_mask_f32.buf.ptr,
            t,
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = ((t * 4) as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_engram_gate,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_engram_gate)",
        )
    }

    /// Custom Ascend C fused final delayed mHC collapse (replaces cast+mul+reduce_sum+cast).
    pub fn dsv41_fused_mhc_collapse(
        ctx: &DeviceCtx,
        hidden_bf16: &Tensor, // [T, 4, 5120] BF16
        pre_mix_f32: &Tensor, // [T, 4] F32
        y_bf16_out: &mut Tensor, // [T, 5120] BF16
    ) -> Result<()> {
        let t = hidden_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            hidden: *mut c_void,
            pre_mix: *mut c_void,
            y_out: *mut c_void,
            t: i64,
        }
        let mut args = Args {
            hidden: hidden_bf16.buf.ptr,
            pre_mix: pre_mix_f32.buf.ptr,
            y_out: y_bf16_out.buf.ptr,
            t,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_mhc_collapse,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_mhc_collapse)",
        )
    }

    /// Custom Ascend C bit-exact `aclnnClippedSwiglu(limit=10.0) + aclnnDynamicQuant(INT8)`
    /// for all 40 W8A8 shared experts (replaces unclipped `aclnnDequantSwigluQuant`).
    pub fn dsv41_fused_clipped_swiglu_quant_i8(
        ctx: &DeviceCtx,
        x_gu_bf16: &Tensor, // [T, 4608] BF16
        y_i8_out: &mut Tensor, // [T, 2304] I8
        y_sc_out: &mut Tensor, // [T] F32
        limit: f32,
    ) -> Result<()> {
        let t = x_gu_bf16.shape[0];
        let n = x_gu_bf16.shape[1] / 2;
        if t <= 0 {
            return Ok(());
        }
        unsafe {
            ctx.shared_aiv.launch_swiglu_quant_i8_bf16(
                ctx.stream,
                x_gu_bf16.buf.ptr,
                ptr::null_mut(),
                y_i8_out.buf.ptr,
                y_sc_out.buf.ptr,
                t,
                n,
                limit,
                ominix_aiv::SWIGLU_EMIT_I8 | ominix_aiv::SWIGLU_ROUND_BEFORE_QUANT,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Custom Ascend C fused QLI indexer prep (replaces 10-14 ops/layer across 8 QLI layers):
    /// interleaved partial RoPE + per-head dynamic INT8 quant + F16 scale + iw scaling + optional 64-head zero-pad!
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_qli_prep(
        ctx: &DeviceCtx,
        iq_bf16: &Tensor,       // [T, 32, 128] BF16
        cos_f32: &Tensor,       // [T, 64] or [T, 1, 1, 64] F32
        sin_f32: &Tensor,       // [T, 64] or [T, 1, 1, 64] F32
        iw_bf16: &Tensor,       // [T, 32] BF16
        iq_i8_out: &mut Tensor, // [T, 32|64, 128] I8
        iq_sc_f16_out: &mut Tensor, // [T, 32|64] F16
        iw_f16_out: &mut Tensor,    // [T, 32|64] F16
        pad_to_64: bool,
        iw_scale: f32,
    ) -> Result<()> {
        let t = iq_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            iq: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            iw: *mut c_void,
            o_iq: *mut c_void,
            o_sc: *mut c_void,
            o_iw: *mut c_void,
            t: i64,
            pad64: i64,
            iw_scale_bits: u64,
        }
        let mut args = Args {
            iq: iq_bf16.buf.ptr,
            cos: cos_f32.buf.ptr,
            sin: sin_f32.buf.ptr,
            iw: iw_bf16.buf.ptr,
            o_iq: iq_i8_out.buf.ptr,
            o_sc: iq_sc_f16_out.buf.ptr,
            o_iw: iw_f16_out.buf.ptr,
            t,
            pad64: if pad_to_64 { 1 } else { 0 },
            iw_scale_bits: iw_scale.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_qli_prep,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_qli_prep)",
        )
    }

    // The ACLNN implementation remains faster for long multi-head inputs.
    // One vector block processes groups of 32 complete heads across tokens.
    fn partial_rope_blocks(tokens: i64, heads: i64, width: i64) -> Option<u32> {
        let limit = match (heads, width) {
            (1, 128 | 512) => 2048,
            (8, 512) => 512,
            (16, 512) => 384,
            (32, 512) => 192,
            _ => return None,
        };
        if !(32..=limit).contains(&tokens) {
            return None;
        }
        Some(((tokens * heads + 31) / 32).min(48) as u32)
    }

    #[cfg(test)]
    #[test]
    fn partial_rope_dispatch() {
        assert_eq!(partial_rope_blocks(31, 1, 512), None);
        assert_eq!(partial_rope_blocks(32, 1, 128), Some(1));
        assert_eq!(partial_rope_blocks(33, 1, 512), Some(2));
        assert_eq!(partial_rope_blocks(2048, 1, 512), Some(48));
        assert_eq!(partial_rope_blocks(2049, 1, 512), None);
        assert_eq!(partial_rope_blocks(48, 8, 512), Some(12));
        assert_eq!(partial_rope_blocks(513, 8, 512), None);
        assert_eq!(partial_rope_blocks(49, 16, 512), Some(25));
        assert_eq!(partial_rope_blocks(385, 16, 512), None);
        assert_eq!(partial_rope_blocks(192, 32, 512), Some(48));
        assert_eq!(partial_rope_blocks(193, 32, 512), None);
        assert_eq!(partial_rope_blocks(48, 32, 128), None);
        assert_eq!(partial_rope_blocks(48, 4, 512), None);
    }

    pub(crate) fn try_partial_rope(
        ctx: &DeviceCtx,
        x: &mut Tensor,
        cos: &Tensor,
        sin: &Tensor,
        start: i64,
    ) -> Result<bool> {
        let &[t, h, d] = x.shape.as_slice() else {
            return Ok(false);
        };
        let Some(blocks) = partial_rope_blocks(t, h, d) else {
            return Ok(false);
        };
        let angle = |a: &Tensor| {
            a.dtype == DType::F32
                && a.format == ACL_FORMAT_ND
                && a.shape == [t, 1, 1, 64]
                && a.strides == [64, 64, 64, 1]
                && a.buf.bytes >= (t * 64 * 4) as usize
        };
        if start != d - 64
            || x.dtype != DType::BF16
            || x.format != ACL_FORMAT_ND
            || x.strides != [h * d, d, 1]
            || x.buf.bytes < (t * h * d * 2) as usize
            || !angle(cos)
            || !angle(sin)
        {
            return Ok(false);
        }
        let mut args = [
            x.buf.ptr as u64,
            cos.buf.ptr as u64,
            sin.buf.ptr as u64,
            t as u64,
            h as u64,
            d as u64,
        ];
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_partial_rope,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    args.as_mut_ptr().cast(),
                    std::mem::size_of_val(&args),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_partial_rope)",
        )?;
        Ok(true)
    }

    /// Only for static decode. Slot zero is padding, valid destinations
    /// are unique and the caller has checked the block tables.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_store_compressed(
        ctx: &DeviceCtx,
        latent: &Tensor,
        index: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        slots: &Tensor,
        cache: &mut Tensor,
        keys: &mut Tensor,
        scales: &mut Tensor,
    ) -> Result<bool> {
        let &[rows, 512] = latent.shape.as_slice() else {
            return Ok(false);
        };
        let &[blocks, 128, 1, 512] = cache.shape.as_slice() else {
            return Ok(false);
        };
        let &[index_blocks, 128, 1, 128] = keys.shape.as_slice() else {
            return Ok(false);
        };
        // With Active RAM the index bank can be longer than the HBM
        // latent bank. Only the HBM prefix receives these decode writes.
        if !(1..=2048).contains(&rows)
            || !(1..=i32::MAX as i64 / 128).contains(&blocks)
            || !(blocks..=i32::MAX as i64 / 128).contains(&index_blocks)
        {
            return Ok(false);
        }
        let dense = |x: &Tensor, ty: DType, shape: &[i64]| {
            let mut stride = 1;
            if x.dtype != ty || x.format != ACL_FORMAT_ND || x.shape != shape
                || x.strides.len() != shape.len()
            {
                return false;
            }
            for (&dimension, &step) in shape.iter().zip(&x.strides).rev() {
                if stride != step {
                    return false;
                }
                stride *= dimension;
            }
            x.buf.bytes >= stride as usize * ty.elem_bytes()
        };
        if !dense(latent, DType::BF16, &[rows, 512])
            || !dense(index, DType::BF16, &[rows, 128])
            || !dense(cos, DType::F32, &[rows, 1, 1, 64])
            || !dense(sin, DType::F32, &[rows, 1, 1, 64])
            || !dense(slots, DType::I32, &[rows, 1])
            || !dense(cache, DType::BF16, &[blocks, 128, 1, 512])
            || !dense(keys, DType::I8, &[index_blocks, 128, 1, 128])
            || !dense(scales, DType::F16, &[index_blocks, 128, 1])
        {
            return Ok(false);
        }
        let mut args = [
            latent.buf.ptr as u64,
            index.buf.ptr as u64,
            cos.buf.ptr as u64,
            sin.buf.ptr as u64,
            slots.buf.ptr as u64,
            cache.buf.ptr as u64,
            keys.buf.ptr as u64,
            scales.buf.ptr as u64,
            rows as u64,
            (blocks * 128) as u64,
        ];
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_store_compressed,
                    rows.min(48) as u32,
                    ctx.stream,
                    ptr::null_mut(),
                    args.as_mut_ptr().cast(),
                    std::mem::size_of_val(&args),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_store_compressed)",
        )?;
        Ok(true)
    }

    /// Custom Ascend C fused C2 compressor carry-gather + sigmoid gated pool + RMSNorm (replaces 14 ops/layer).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_c2_pool_norm(
        ctx: &DeviceCtx,
        c_kvg_f32: &Tensor,    // [T, 1024] F32
        carry_kv_f32: &Tensor, // [C, 512] F32
        carry_g_f32: &Tensor,  // [C, 512] F32
        read_idx_i32: &Tensor, // [T] I32
        norm_w_bf16: &Tensor,  // [512] BF16
        step_kv_opt: Option<&mut Tensor>,
        step_g_opt: Option<&mut Tensor>,
        latent_out: &mut Tensor, // [T, 512] BF16
        cat_mode: bool,
        eps: f32,
    ) -> Result<()> {
        let t = c_kvg_f32.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            c_kvg: *mut c_void,
            carry_kv: *mut c_void,
            carry_g: *mut c_void,
            read_idx: *mut c_void,
            norm_w: *mut c_void,
            step_kv: *mut c_void,
            step_g: *mut c_void,
            latent: *mut c_void,
            t: i64,
            cat_mode: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            c_kvg: c_kvg_f32.buf.ptr,
            carry_kv: carry_kv_f32.buf.ptr,
            carry_g: carry_g_f32.buf.ptr,
            read_idx: read_idx_i32.buf.ptr,
            norm_w: norm_w_bf16.buf.ptr,
            step_kv: step_kv_opt.map_or(ptr::null_mut(), |x| x.buf.ptr),
            step_g: step_g_opt.map_or(ptr::null_mut(), |x| x.buf.ptr),
            latent: latent_out.buf.ptr,
            t,
            cat_mode: if cat_mode { 1 } else { 0 },
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_c2_pool_norm,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_c2_pool_norm)",
        )
    }

    /// Custom Ascend C single-pass LM-head `BF16 -> F32` cast + local Top-1 Argmax
    /// (halves LM-head epilogue HBM bandwidth while keeping full `logits_f32_out`).
    pub fn dsv41_fused_cast_f32_argmax(
        ctx: &DeviceCtx,
        logits_bf16: &Tensor,    // [T, V] BF16
        logits_f32_out: &mut Tensor, // [T, V] F32
        top1_val_out: &mut Tensor,   // [T, 1] F32
        top1_idx_i64_out: &mut Tensor, // [T, 1] I64
    ) -> Result<()> {
        let t = logits_bf16.shape[0];
        let v = logits_bf16.shape[1];
        if t <= 0 {
            return Ok(());
        }
        unsafe {
            ctx.shared_aiv.launch_cast_f32_argmax_bf16(
                ctx.stream,
                logits_bf16.buf.ptr,
                logits_f32_out.buf.ptr,
                top1_val_out.buf.ptr,
                top1_idx_i64_out.buf.ptr,
                t,
                v,
            )
        }
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// BF16 logits to one pair of 32-bit words per row. The first word
    /// contains the FP32 score bits and the second the local token ID.
    pub(crate) fn top1_bf16(ctx: &DeviceCtx, logits: &Tensor, out: &mut Tensor) -> Result<()> {
        anyhow::ensure!(logits.shape.len() == 2, "expected a matrix of logits");
        let rows = logits.shape[0];
        let cols = logits.shape[1];
        anyhow::ensure!(
            logits.dtype == DType::BF16 && (0..=i32::MAX as i64).contains(&rows)
                && (1..=i32::MAX as i64).contains(&cols)
                && out.dtype == DType::I32 && out.shape == [rows, 2],
            "invalid packed top-1 tensors"
        );
        if rows == 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            logits: *mut c_void,
            out: *mut c_void,
            rows: i64,
            cols: i64,
        }
        let mut args = Args { logits: logits.buf.ptr, out: out.buf.ptr, rows, cols };
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_top1_bf16,
                    (rows as u32).min(48),
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_top1_bf16)",
        )
    }

    /// Receive order from AllToAllV is peer-major, then expert-major.
    pub(crate) fn recv_metadata(
        ctx: &DeviceCtx,
        counts: &Tensor,
        rank: usize,
        peers: usize,
        ids: &mut Tensor,
        groups: &mut Tensor,
    ) -> Result<()> {
        anyhow::ensure!(ids.shape.len() == 2 && groups.shape.len() == 1, "invalid receive layout");
        let rows = ids.shape[0];
        let local = groups.shape[0];
        anyhow::ensure!(
            rank < peers && rows > 0 && ids.shape == [rows, 1]
                && local > 0 && local * peers as i64 <= 512
                && counts.shape == [(peers * peers) as i64 * local]
                && counts.dtype == DType::I32 && ids.dtype == DType::I32
                && groups.dtype == DType::I64 && groups.shape == [local],
            "invalid expert exchange dimensions"
        );
        #[repr(C)]
        struct Args {
            counts: *mut c_void,
            ids: *mut c_void,
            groups: *mut c_void,
            peers: i64,
            rank: i64,
            local: i64,
            rows: i64,
        }
        let mut args = Args {
            counts: counts.buf.ptr,
            ids: ids.buf.ptr,
            groups: groups.buf.ptr,
            peers: peers as i64,
            rank: rank as i64,
            local,
            rows,
        };
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_recv_metadata,
                    local.min(48) as u32,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_recv_metadata)",
        )
    }

    /// Resolve the Markov TopK winners and save the step in one launch.
    pub(crate) fn dsv41_markov_select(
        ctx: &DeviceCtx,
        packed: &Tensor,
        prev: &mut Tensor,
        row: &mut Tensor,
    ) -> Result<()> {
        anyhow::ensure!(prev.shape.len() == 1 && packed.shape.len() == 3, "invalid winner layout");
        let batch = prev.shape[0];
        let ranks = packed.shape[0];
        anyhow::ensure!(
            (1..=16).contains(&ranks) && (1..=i32::MAX as i64).contains(&batch)
                && packed.shape == [ranks, 2, batch]
                && prev.shape == [batch] && row.shape == [1, batch]
                && packed.dtype == DType::I32 && prev.dtype == DType::I32 && row.dtype == DType::I32,
            "invalid DSpark winner packet"
        );
        #[repr(C)]
        struct Args {
            packed: *mut c_void,
            prev: *mut c_void,
            row: *mut c_void,
            batch: i64,
            ranks: i64,
        }
        let mut args = Args {
            packed: packed.buf.ptr,
            prev: prev.buf.ptr,
            row: row.buf.ptr,
            batch,
            ranks,
        };
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_markov_select,
                    ((batch + 7) / 8).min(48) as u32,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_markov_select)",
        )
    }

    /// Custom Ascend C fused DSpark Markov step `add(base_logits[r*K+j], m_bias[r]) + local argmax + vocab_offset`
    /// (replaces 6 ops/step = 30 ops/draft and eliminates all `[B, V] F32` HBM traffic!).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_markov_local_argmax(
        ctx: &DeviceCtx,
        base_logits_bf16: &Tensor, // [B * K, V] BF16
        m_bias_bf16: &Tensor,      // [B, V] BF16
        local_val_out: &mut Tensor,  // [B] F32
        global_idx_out: &mut Tensor, // [B] I32
        k_draft: usize,
        step_j: usize,
        vocab_offset: usize,
    ) -> Result<()> {
        let b = m_bias_bf16.shape[0];
        let v = m_bias_bf16.shape[1];
        if b <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            base: *mut c_void,
            bias: *mut c_void,
            val: *mut c_void,
            idx: *mut c_void,
            b: i64,
            v: i64,
            k_draft: i64,
            step_j: i64,
            vocab_offset: i64,
        }
        let mut args = Args {
            base: base_logits_bf16.buf.ptr,
            bias: m_bias_bf16.buf.ptr,
            val: local_val_out.buf.ptr,
            idx: global_idx_out.buf.ptr,
            b,
            v,
            k_draft: k_draft as i64,
            step_j: step_j as i64,
            vocab_offset: vocab_offset as i64,
        };
        let blocks = (b as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_markov_local_argmax,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_markov_local_argmax)",
        )
    }

    // =========================================================================
    // CANN 9.3.0 Ascend 910B1 Built-In Fused Ops
    // =========================================================================

    /// Fused `SwiGLU + DynamicQuant(INT8)` on BF16 `[M, 2N]` -> `([M, N] I8, [M] F32)`.
    /// Eliminates intermediate BF16 activation buffer on `aux_stream` shared experts.
    pub fn dequant_swiglu_quant_bf16(
        ctx: &mut DeviceCtx,
        x_bf16: &Tensor,
        y_i8: &mut Tensor,
        scale_f32: &mut Tensor,
    ) -> Result<()> {
        let tx = x_bf16.to_acl()?;
        let ty = y_i8.to_acl()?;
        let ts = scale_f32.to_acl()?;
        let qmode = CString::new("dynamic")?;
        let mut ws_size = 0u64;
        let mut exec = ptr::null_mut();
        check_aclnn(
            unsafe {
                aclnnDequantSwigluQuantGetWorkspaceSize(
                    tx.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    true,
                    qmode.as_ptr(),
                    ty.0,
                    ts.0,
                    &mut ws_size,
                    &mut exec,
                )
            },
            "aclnnDequantSwigluQuantGetWorkspaceSize",
        )?;
        let (ws, len) = ctx.ensure_workspace(ws_size)?;
        check_aclnn(
            unsafe { aclnnDequantSwigluQuant(ws, len, exec, ctx.stream) },
            "aclnnDequantSwigluQuant",
        )
    }

    /// Custom Ascend C single-pass `cast(BF16->F32) + QuaRot block-32 + engram_gate` (replaces 33 ops/layer with 1 AIV launch!).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_engram_gate_quarot(
        ctx: &DeviceCtx,
        hidden_bf16: &mut Tensor, // [T, 4, 5120] BF16 (updated in place)
        quarot_t_f32: &Tensor,    // [32, 32] F32
        kv_all_bf16: &Tensor,     // [T, 5*5120] BF16
        qk_weight_f32: &Tensor,   // [4, 5120] F32
        token_mask_f32: &Tensor,  // [T, 1, 1] F32
        eps: f32,
    ) -> Result<()> {
        let t = hidden_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            hidden: *mut c_void,
            quarot_t: *mut c_void,
            kv_all: *mut c_void,
            qk_weight: *mut c_void,
            mask: *mut c_void,
            t: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            hidden: hidden_bf16.buf.ptr,
            quarot_t: quarot_t_f32.buf.ptr,
            kv_all: kv_all_bf16.buf.ptr,
            qk_weight: qk_weight_f32.buf.ptr,
            mask: token_mask_f32.buf.ptr,
            t,
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = ((t * 4) as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_engram_gate_quarot,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_engram_gate_quarot)",
        )
    }

    /// Custom Ascend C single-pass `kv_norm(512) + interleaved partial RoPE[448..512] + paged KV scatter`.
    /// Replaces 3 launches/layer (120 -> 40 in Target, 9 -> 3 in DSpark)!
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_kv_norm_rope_scatter(
        ctx: &DeviceCtx,
        kv_raw_bf16: &Tensor,    // [T, 512] BF16
        gamma_bf16: &Tensor,     // [512] BF16
        cos_f32: &Tensor,        // [T, 1, 1, 64] or [T, 64] F32
        sin_f32: &Tensor,        // [T, 1, 1, 64] or [T, 64] F32
        flat_slots_i32: &Tensor, // [T, 1] or [T] I32
        kv_cache: &mut Tensor,   // [num_blocks, 128, 1, 512] BF16
        eps: f32,
    ) -> Result<()> {
        let t = kv_raw_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            kv_raw: *mut c_void,
            gamma: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            slots: *mut c_void,
            kv_cache: *mut c_void,
            t: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            kv_raw: kv_raw_bf16.buf.ptr,
            gamma: gamma_bf16.buf.ptr,
            cos: cos_f32.buf.ptr,
            sin: sin_f32.buf.ptr,
            slots: flat_slots_i32.buf.ptr,
            kv_cache: kv_cache.buf.ptr,
            t,
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_kv_norm_rope_scatter,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_kv_norm_rope_scatter)",
        )
    }

    /// Custom Ascend C single-pass `mhc_collapse(hidden, pre_mix) + rms_norm(gamma)`.
    pub fn dsv41_fused_mhc_collapse_norm(
        ctx: &DeviceCtx,
        hidden_bf16: &Tensor,  // [T, 4, 5120] BF16
        pre_mix_f32: &Tensor,  // [T, 4] F32
        gamma_bf16: &Tensor,   // [5120] BF16
        y_norm_out: &mut Tensor, // [T, 5120] BF16
        eps: f32,
    ) -> Result<()> {
        let t = hidden_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        #[repr(C)]
        struct Args {
            hidden: *mut c_void,
            pre_mix: *mut c_void,
            gamma: *mut c_void,
            y_norm: *mut c_void,
            t: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            hidden: hidden_bf16.buf.ptr,
            pre_mix: pre_mix_f32.buf.ptr,
            gamma: gamma_bf16.buf.ptr,
            y_norm: y_norm_out.buf.ptr,
            t,
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_mhc_collapse_norm,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_mhc_collapse_norm)",
        )
    }

    /// Kernel argument lists below consist solely of 64-bit words. All
    /// layout checks precede the first launch, whose writes may alias the
    /// next kernel's input. Propagate runtime errors without retrying.
    unsafe fn launch_words(
        ctx: &DeviceCtx,
        handle: AclrtFuncHandle,
        blocks: u32,
        args: &mut [u64],
        name: &str,
    ) -> Result<()> {
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    handle,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    args.as_mut_ptr().cast(),
                    std::mem::size_of_val(args),
                    ptr::null_mut(),
                    0,
                )
            },
            name,
        )
    }

    fn post_lanes(rows: i64, shared: bool) -> Option<i64> {
        match rows {
            1 => Some(8),
            2..=5 => Some(4),
            6..=8 => Some(2),
            9..=24 if shared => Some(2),
            _ => None,
        }
    }

    /// Decode at small T. Each AIV handles a contiguous range of channels
    /// across all four residual streams. The second launch reuses the norm
    /// output as its input, preserving the original order of both reductions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_post(
        ctx: &mut DeviceCtx,
        hidden: &Tensor,
        residual: &Tensor,
        output: &mut Tensor,
        shared: Option<&Tensor>,
        post: &Tensor,
        pre: &Tensor,
        gamma: &Tensor,
        next: &mut Tensor,
        norm: &mut Tensor,
        quant: Option<(&mut Tensor, &mut Tensor)>,
        eps: f32,
    ) -> Result<()> {
        let rows = hidden.shape[0];
        let dev = ctx.device_id;
        let bf = |x: &Tensor, shape: &[i64]| super::aicore::valid(dev, x, DType::BF16, shape);
        let fp = |x: &Tensor, shape: &[i64]| super::aicore::valid(dev, x, DType::F32, shape);
        let lanes = post_lanes(rows, shared.is_some()).filter(|_| {
            ctx.enable_columns
                && ctx.mixed_w4.is_some()
                && bf(hidden, &[rows, 4, 5120])
                && (fp(residual, &[rows, 16]) || fp(residual, &[rows, 4, 4]))
                && bf(output, &[rows, 5120])
                && shared.is_none_or(|x| bf(x, &[rows, 5120]))
                && fp(post, &[rows, 4])
                && fp(pre, &[rows, 4])
                && bf(gamma, &[5120])
                && bf(next, &[rows, 4, 5120])
                && bf(norm, &[rows, 5120])
                && quant.as_ref().is_none_or(|(x, sc)| {
                    super::aicore::valid(dev, x, DType::I8, &[rows, 5120]) && fp(sc, &[rows])
                })
        });
        let Some(lanes) = lanes else {
            if let Some(extra) = shared {
                inplace_add(ctx, output, extra, 1.0)?;
            }
            return dsv41_fused_mhc_post_collapse_norm(
                ctx, hidden, residual, output, post, pre, gamma, next, norm, quant, eps,
            );
        };
        let (i8_out, scale) = quant.map_or((0, 0), |(x, sc)| (x.buf.ptr as u64, sc.buf.ptr as u64));
        let mut args = [
            hidden.buf.ptr as u64,
            residual.buf.ptr as u64,
            output.buf.ptr as u64,
            post.buf.ptr as u64,
            pre.buf.ptr as u64,
            next.buf.ptr as u64,
            norm.buf.ptr as u64,
            shared.map_or(0, |x| x.buf.ptr as u64),
            rows as u64,
            lanes as u64,
        ];
        let mut finish = [
            norm.buf.ptr as u64,
            gamma.buf.ptr as u64,
            norm.buf.ptr as u64,
            i8_out,
            scale,
            rows as u64,
            eps.to_bits() as u64,
        ];
        unsafe {
            launch_words(
                ctx,
                ctx.custom_aiv.fn_post_columns,
                (rows * lanes) as u32,
                &mut args,
                "dsv41_post_columns",
            )?;
            launch_words(
                ctx,
                ctx.custom_aiv.fn_rms_norm_bf16_i8,
                rows as u32,
                &mut finish,
                "dsv41_fused_rms_norm_bf16_i8",
            )?;
        }
        if dev == 0 {
            static ATTN: std::sync::Once = std::sync::Once::new();
            static FFN: std::sync::Once = std::sync::Once::new();
            let once = if shared.is_some() { &FFN } else { &ATTN };
            once.call_once(|| {
                tracing::info!(
                    "DeepSeek column mHC launched on 910B2, rows={rows}, lanes={lanes}, shared={}",
                    shared.is_some()
                )
            });
        }
        Ok(())
    }

    #[test]
    fn short_post_lanes_fit_910b2() {
        assert_eq!(post_lanes(0, true), None);
        for (shared, limit) in [(false, 8), (true, 24)] {
            for rows in 1..=limit {
                let n = post_lanes(rows, shared).unwrap();
                assert!(matches!(n, 2 | 4 | 8));
                assert_eq!(5120 % (64 * n), 0);
                assert!(n * rows <= 48);
            }
            assert_eq!(post_lanes(limit + 1, shared), None);
        }
    }

    /// Fuse K=6 selection and local expansion. For one token all selected
    /// experts are unique, so no prefix scan or full top-k ID output is needed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_dispatch_one(
        ctx: &DeviceCtx,
        logits: &Tensor,
        bias: &Tensor,
        hidden: &Tensor,
        expanded: &mut Tensor,
        row_id: &mut Tensor,
        counts: &mut Tensor,
        masked: &mut Tensor,
        first: i64,
        scale: f32,
    ) -> Result<bool> {
        let &[local] = counts.shape.as_slice() else {
            return Ok(false);
        };
        let id = ctx.device_id;
        if !ctx.enable_dispatch_one
            || ctx.mixed_w4.is_none()
            || local != 48
            || !(0..=384 - local).contains(&first)
            || !super::aicore::valid(id, logits, DType::BF16, &[1, 384])
            || !super::aicore::valid(id, bias, DType::F32, &[384])
            || !super::aicore::valid(id, hidden, DType::BF16, &[1, 5120])
            || !super::aicore::valid(id, expanded, DType::BF16, &[6, 5120])
            || !super::aicore::valid(id, row_id, DType::I32, &[6])
            || !super::aicore::valid(id, counts, DType::I64, &[local])
            || !super::aicore::valid(id, masked, DType::BF16, &[1, 6])
        {
            return Ok(false);
        }
        let mut args = [
            logits.buf.ptr as u64,
            bias.buf.ptr as u64,
            hidden.buf.ptr as u64,
            expanded.buf.ptr as u64,
            row_id.buf.ptr as u64,
            counts.buf.ptr as u64,
            masked.buf.ptr as u64,
            first as u64,
            local as u64,
            scale.to_bits() as u64,
        ];
        unsafe {
            launch_words(
                ctx,
                ctx.custom_aiv.fn_dispatch_one,
                2,
                &mut args,
                "dsv41_dispatch_one",
            )?;
        }
        if id == 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("DeepSeek one-token expert dispatch launched on 910B2"));
        }
        Ok(true)
    }

    /// Custom Ascend C single-pass `mhc_post + mhc_collapse + rms_norm (+ optional dynamic_quant I8)`.
    /// Enables hiding 100% of `aclnnMhcPreSinkhornV2` on `aux_stream` behind Attention & MoE!
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_fused_mhc_post_collapse_norm(
        ctx: &DeviceCtx,
        hidden_in_bf16: &Tensor,     // [T, 4, 5120] BF16
        h_res_f32: &Tensor,          // [T, 4, 4] or [T, 16] F32
        h_out_bf16: &Tensor,         // [T, 5120] BF16
        h_post_f32: &Tensor,         // [T, 4] F32
        pre_mix_next_f32: &Tensor,   // [T, 4] F32
        gamma_bf16: &Tensor,         // [5120] BF16
        hidden_next_bf16: &mut Tensor, // [T, 4, 5120] BF16
        x_norm_bf16: &mut Tensor,    // [T, 5120] BF16
        x_i8_and_sc: Option<(&mut Tensor, &mut Tensor)>, // Optional ([T, 5120] I8, [T] F32)
        eps: f32,
    ) -> Result<()> {
        let t = hidden_in_bf16.shape[0];
        if t <= 0 {
            return Ok(());
        }
        let (x_i8_ptr, x_sc_ptr, emit_i8) = match x_i8_and_sc {
            Some((xi8, xsc)) => (xi8.buf.ptr, xsc.buf.ptr, 1i64),
            None => (ptr::null_mut(), ptr::null_mut(), 0i64),
        };
        #[repr(C)]
        struct Args {
            hidden_in: *mut c_void,
            h_res: *mut c_void,
            h_out: *mut c_void,
            h_post: *mut c_void,
            pre_mix_next: *mut c_void,
            gamma: *mut c_void,
            hidden_next: *mut c_void,
            x_norm: *mut c_void,
            x_i8: *mut c_void,
            x_sc: *mut c_void,
            t: i64,
            emit_i8: i64,
            eps_bits: u64,
        }
        let mut args = Args {
            hidden_in: hidden_in_bf16.buf.ptr,
            h_res: h_res_f32.buf.ptr,
            h_out: h_out_bf16.buf.ptr,
            h_post: h_post_f32.buf.ptr,
            pre_mix_next: pre_mix_next_f32.buf.ptr,
            gamma: gamma_bf16.buf.ptr,
            hidden_next: hidden_next_bf16.buf.ptr,
            x_norm: x_norm_bf16.buf.ptr,
            x_i8: x_i8_ptr,
            x_sc: x_sc_ptr,
            t,
            emit_i8,
            eps_bits: eps.to_bits() as u64,
        };
        let blocks = (t as u32).clamp(1, 48);
        check_acl(
            unsafe {
                aclrtLaunchKernelWithHostArgs(
                    ctx.custom_aiv.fn_mhc_post_collapse_norm,
                    blocks,
                    ctx.stream,
                    ptr::null_mut(),
                    &mut args as *mut Args as *mut c_void,
                    std::mem::size_of::<Args>(),
                    ptr::null_mut(),
                    0,
                )
            },
            "aclrtLaunchKernelWithHostArgs(dsv41_fused_mhc_post_collapse_norm)",
        )
    }
}
