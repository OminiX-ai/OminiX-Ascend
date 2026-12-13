#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_void};

pub type AclError = c_int;
pub type AclnnStatus = i32;
pub type HcclResult = i32;

pub type AclrtStream = *mut c_void;
pub type AclrtEvent = *mut c_void;
pub type AclrtContext = *mut c_void;
pub type AclmdlRI = *mut c_void;
pub type AclrtBinary = *mut c_void;
pub type AclrtBinHandle = *mut c_void;
pub type AclrtFuncHandle = *mut c_void;
pub type HcclComm = *mut c_void;

pub type AclTensor = c_void;
pub type AclScalar = c_void;
pub type AclIntArray = c_void;
pub type AclFloatArray = c_void;
pub type AclBoolArray = c_void;
pub type AclTensorList = c_void;
pub type AclOpExecutor = c_void;

pub const ACL_SUCCESS: AclError = 0;
pub const ACLNN_SUCCESS: AclnnStatus = 0;
pub const HCCL_SUCCESS: HcclResult = 0;

pub const ACL_RT_BINARY_MAGIC_ELF_AICORE: u32 = 0x4355_4245;
pub const ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE: u32 = 0x4141_5246;
pub const ACL_RT_BINARY_LOAD_OPT_MAGIC: i32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AclrtBinaryLoadOption {
    pub opt_type: i32,
    pub value: [u32; 4],
}

#[repr(C)]
pub struct AclrtBinaryLoadOptions {
    pub options: *const AclrtBinaryLoadOption,
    pub num_opt: usize,
}

// aclDataType (from acl_base_rt.h)
pub const ACL_DT_UNDEFINED: i32 = -1;
pub const ACL_FLOAT: i32 = 0;
pub const ACL_FLOAT16: i32 = 1;
pub const ACL_INT8: i32 = 2;
pub const ACL_INT32: i32 = 3;
pub const ACL_UINT8: i32 = 4;
pub const ACL_INT16: i32 = 6;
pub const ACL_UINT16: i32 = 7;
pub const ACL_UINT32: i32 = 8;
pub const ACL_INT64: i32 = 9;
pub const ACL_UINT64: i32 = 10;
pub const ACL_DOUBLE: i32 = 11;
pub const ACL_BOOL: i32 = 12;
pub const ACL_BF16: i32 = 27;
pub const ACL_INT4: i32 = 29;
pub const ACL_FLOAT8_E8M0: i32 = 37;

// aclFormat (from acl_base_rt.h)
pub const ACL_FORMAT_UNDEFINED: i32 = -1;
pub const ACL_FORMAT_ND: i32 = 2;
pub const ACL_FORMAT_FRACTAL_NZ: i32 = 29;
pub const ACL_FORMAT_FRACTAL_NZ_C0_16: i32 = 50;
pub const ACL_FORMAT_FRACTAL_NZ_C0_32: i32 = 51;

// aclrtMemMallocPolicy
pub const ACL_MEM_MALLOC_HUGE_FIRST: i32 = 0;
pub const ACL_MEM_MALLOC_HUGE_ONLY: i32 = 1;
pub const ACL_MEM_MALLOC_NORMAL_ONLY: i32 = 2;

// aclrtMemcpyKind
pub const ACL_MEMCPY_HOST_TO_HOST: i32 = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

// aclSysParamOpt (from acl_base_rt.h)
pub const ACL_OPT_DETERMINISTIC: i32 = 0; // 0:disable, 1:deterministic, 2:strong consistency, 3:batch consistency
pub const ACL_OPT_ENABLE_KERNEL_EARLY_START: i32 = 3;

// aclmdlRICaptureMode
pub const ACL_MODEL_RI_CAPTURE_MODE_GLOBAL: i32 = 0;
pub const ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
pub const ACL_MODEL_RI_CAPTURE_MODE_RELAXED: i32 = 2;

// HcclDataType (from hccl_types.h)
pub const HCCL_DATA_TYPE_INT8: i32 = 0;
pub const HCCL_DATA_TYPE_INT16: i32 = 1;
pub const HCCL_DATA_TYPE_INT32: i32 = 2;
pub const HCCL_DATA_TYPE_FP16: i32 = 3;
pub const HCCL_DATA_TYPE_FP32: i32 = 4;
pub const HCCL_DATA_TYPE_INT64: i32 = 5;
pub const HCCL_DATA_TYPE_UINT64: i32 = 6;
pub const HCCL_DATA_TYPE_UINT8: i32 = 7;
pub const HCCL_DATA_TYPE_BFP16: i32 = 11;

// HcclReduceOp
pub const HCCL_REDUCE_SUM: i32 = 0;
pub const HCCL_REDUCE_PROD: i32 = 1;
pub const HCCL_REDUCE_MAX: i32 = 2;
pub const HCCL_REDUCE_MIN: i32 = 3;

pub const HCCL_ROOT_INFO_BYTES: usize = 4108;

#[repr(C)]
#[derive(Clone)]
pub struct HcclRootInfo {
    pub internal: [u8; HCCL_ROOT_INFO_BYTES],
}

impl Default for HcclRootInfo {
    fn default() -> Self {
        Self {
            internal: [0u8; HCCL_ROOT_INFO_BYTES],
        }
    }
}

#[link(name = "ascendcl")]
extern "C" {
    pub fn aclInit(config_path: *const c_char) -> AclError;
    pub fn aclFinalize() -> AclError;
    pub fn aclGetRecentErrMsg() -> *const c_char;
    pub fn aclrtSetSysParamOpt(opt: i32, value: i64) -> AclError;

    pub fn aclrtGetDeviceCount(count: *mut u32) -> AclError;
    pub fn aclrtSetDevice(device_id: i32) -> AclError;
    pub fn aclrtResetDevice(device_id: i32) -> AclError;
    pub fn aclrtCreateContext(context: *mut AclrtContext, device_id: i32) -> AclError;
    pub fn aclrtSetCurrentContext(context: AclrtContext) -> AclError;
    pub fn aclrtDestroyContext(context: AclrtContext) -> AclError;

    pub fn aclrtCreateStream(stream: *mut AclrtStream) -> AclError;
    pub fn aclrtDestroyStream(stream: AclrtStream) -> AclError;
    pub fn aclrtSynchronizeStream(stream: AclrtStream) -> AclError;

    pub fn aclrtCreateEvent(event: *mut AclrtEvent) -> AclError;
    pub fn aclrtCreateEventExWithFlag(event: *mut AclrtEvent, flag: u32) -> AclError;
    pub fn aclrtDestroyEvent(event: AclrtEvent) -> AclError;
    pub fn aclrtRecordEvent(event: AclrtEvent, stream: AclrtStream) -> AclError;
    pub fn aclrtStreamWaitEvent(stream: AclrtStream, event: AclrtEvent) -> AclError;
    pub fn aclrtSynchronizeEvent(event: AclrtEvent) -> AclError;

    pub fn aclrtMalloc(dev_ptr: *mut *mut c_void, size: usize, policy: i32) -> AclError;
    pub fn aclrtFree(dev_ptr: *mut c_void) -> AclError;
    pub fn aclrtMallocHost(host_ptr: *mut *mut c_void, size: usize) -> AclError;
    pub fn aclrtFreeHost(host_ptr: *mut c_void) -> AclError;
    pub fn aclrtGetMemInfo(attr: i32, free: *mut usize, total: *mut usize) -> AclError;

    pub fn aclrtMemcpy(
        dst: *mut c_void,
        dest_max: usize,
        src: *const c_void,
        count: usize,
        kind: i32,
    ) -> AclError;
    pub fn aclrtMemcpyAsync(
        dst: *mut c_void,
        dest_max: usize,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: AclrtStream,
    ) -> AclError;
    pub fn aclrtMemset(
        dev_ptr: *mut c_void,
        max_count: usize,
        value: i32,
        count: usize,
    ) -> AclError;
    pub fn aclrtMemsetAsync(
        dev_ptr: *mut c_void,
        max_count: usize,
        value: i32,
        count: usize,
        stream: AclrtStream,
    ) -> AclError;

    // ACL Graph (ModelRI Capture & Replay)
    pub fn aclmdlRICaptureBegin(stream: AclrtStream, mode: i32) -> AclError;
    pub fn aclmdlRICaptureEnd(stream: AclrtStream, model_ri: *mut AclmdlRI) -> AclError;
    pub fn aclmdlRIExecuteAsync(model_ri: AclmdlRI, stream: AclrtStream) -> AclError;
    pub fn aclmdlRIDestroy(model_ri: AclmdlRI) -> AclError;
}

#[link(name = "hccl")]
extern "C" {
    pub fn HcclCommInitAll(ndev: u32, devices: *mut i32, comms: *mut HcclComm) -> HcclResult;
    pub fn HcclGetRootInfo(root_info: *mut HcclRootInfo) -> HcclResult;
    pub fn HcclCommInitRootInfo(
        n_ranks: u32,
        root_info: *const HcclRootInfo,
        rank: u32,
        comm: *mut HcclComm,
    ) -> HcclResult;
    pub fn HcclGetCommName(comm: HcclComm, comm_name: *mut c_char) -> HcclResult;
    pub fn HcclCommDestroy(comm: HcclComm) -> HcclResult;
    pub fn HcclGetErrorString(code: HcclResult) -> *const c_char;

    pub fn HcclAllReduce(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        count: u64,
        data_type: i32,
        op: i32,
        comm: HcclComm,
        stream: AclrtStream,
    ) -> HcclResult;
    pub fn HcclAllGather(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        send_count: u64,
        data_type: i32,
        comm: HcclComm,
        stream: AclrtStream,
    ) -> HcclResult;
    pub fn HcclReduceScatter(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        recv_count: u64,
        data_type: i32,
        op: i32,
        comm: HcclComm,
        stream: AclrtStream,
    ) -> HcclResult;
    pub fn HcclBroadcast(
        buf: *mut c_void,
        count: u64,
        data_type: i32,
        root: u32,
        comm: HcclComm,
        stream: AclrtStream,
    ) -> HcclResult;
    pub fn HcclAlltoAllV(
        send_buf: *const c_void,
        send_counts: *const c_void,
        sdispls: *const c_void,
        send_type: i32,
        recv_buf: *const c_void,
        recv_counts: *const c_void,
        rdispls: *const c_void,
        recv_type: i32,
        comm: HcclComm,
        stream: AclrtStream,
    ) -> HcclResult;
}

#[link(name = "nnopbase")]
extern "C" {
    pub fn aclCreateTensor(
        view_dims: *const i64,
        view_dims_num: u64,
        data_type: i32,
        stride: *const i64,
        offset: i64,
        format: i32,
        storage_dims: *const i64,
        storage_dims_num: u64,
        tensor_data: *mut c_void,
    ) -> *mut AclTensor;
    pub fn aclDestroyTensor(tensor: *const AclTensor) -> AclnnStatus;

    pub fn aclCreateScalar(value: *mut c_void, data_type: i32) -> *mut AclScalar;
    pub fn aclDestroyScalar(scalar: *const AclScalar) -> AclnnStatus;

    pub fn aclCreateIntArray(value: *const i64, size: u64) -> *mut AclIntArray;
    pub fn aclDestroyIntArray(array: *const AclIntArray) -> AclnnStatus;

    pub fn aclCreateTensorList(
        value: *const *const AclTensor,
        size: u64,
    ) -> *mut AclTensorList;
    pub fn aclDestroyTensorList(array: *const AclTensorList) -> AclnnStatus;

    pub fn aclSetAclOpExecutorRepeatable(executor: *mut AclOpExecutor) -> AclnnStatus;
    pub fn aclDestroyAclOpExecutor(executor: *mut AclOpExecutor) -> AclnnStatus;
}

#[link(name = "opapi")]
extern "C" {
    // Format cast / NZ weight conversion
    pub fn aclnnNpuFormatCastCalculateSizeAndFormat(
        src_tensor: *const AclTensor,
        dst_format: c_int,
        additional_dtype: c_int,
        dst_shape: *mut *mut i64,
        dst_shape_size: *mut u64,
        actual_format: *mut c_int,
    ) -> AclnnStatus;
    pub fn aclnnNpuFormatCastGetWorkspaceSize(
        src_tensor: *const AclTensor,
        dst_tensor: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnNpuFormatCast(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Matmul (BF16 ND & NZ)
    pub fn aclnnMatmulGetWorkspaceSize(
        self_t: *const AclTensor,
        mat2: *const AclTensor,
        out: *mut AclTensor,
        cube_math_type: i8,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMatmul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMatmulWeightNzGetWorkspaceSize(
        self_t: *const AclTensor,
        mat2: *const AclTensor,
        out: *mut AclTensor,
        cube_math_type: i8,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMatmulWeightNz(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnBatchMatMulGetWorkspaceSize(
        self_t: *const AclTensor,
        mat2: *const AclTensor,
        out: *mut AclTensor,
        cube_math_type: i8,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnBatchMatMul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Quantization & Quantized Matmul (W8A8)
    pub fn aclnnDynamicQuantGetWorkspaceSize(
        x: *const AclTensor,
        smooth_scales_opt: *const AclTensor,
        y_out: *const AclTensor,
        scale_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnDynamicQuant(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantMatmulV5GetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        x1_scale: *const AclTensor,
        x2_scale: *const AclTensor,
        y_scale: *const AclTensor,
        x1_offset: *const AclTensor,
        x2_offset: *const AclTensor,
        y_offset: *const AclTensor,
        bias: *const AclTensor,
        transpose_x1: bool,
        transpose_x2: bool,
        group_size: i64,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantMatmulV5(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantMatmulWeightNzGetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        x1_scale: *const AclTensor,
        x2_scale: *const AclTensor,
        y_scale: *const AclTensor,
        x1_offset: *const AclTensor,
        x2_offset: *const AclTensor,
        y_offset: *const AclTensor,
        bias: *const AclTensor,
        transpose_x1: bool,
        transpose_x2: bool,
        group_size: i64,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantMatmulWeightNz(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Grouped Matmul (W4A16 / W4A8 / W8A8 / BF16 MoE)
    pub fn aclnnConvertWeightToINT4PackGetWorkspaceSize(
        weight: *const AclTensor,
        weight_int4_pack: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnConvertWeightToINT4Pack(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnGroupedMatmulV5GetWorkspaceSize(
        x: *const AclTensorList,
        weight: *const AclTensorList,
        bias_opt: *const AclTensorList,
        scale_opt: *const AclTensorList,
        offset_opt: *const AclTensorList,
        antiquant_scale_opt: *const AclTensorList,
        antiquant_offset_opt: *const AclTensorList,
        per_token_scale_opt: *const AclTensorList,
        group_list_opt: *const AclTensor,
        act_input_opt: *const AclTensorList,
        act_quant_scale_opt: *const AclTensorList,
        act_quant_offset_opt: *const AclTensorList,
        split_item: i64,
        group_type: i64,
        group_list_type: i64,
        act_type: i64,
        tuning_config_opt: *mut AclIntArray,
        out: *mut AclTensorList,
        act_feature_out_opt: *mut AclTensorList,
        dyn_quant_scale_out_opt: *mut AclTensorList,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnGroupedMatmulV5(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnGroupedMatmulWeightNzGetWorkspaceSize(
        x: *const AclTensorList,
        weight: *const AclTensorList,
        bias_opt: *const AclTensorList,
        scale_opt: *const AclTensorList,
        offset_opt: *const AclTensorList,
        antiquant_scale_opt: *const AclTensorList,
        antiquant_offset_opt: *const AclTensorList,
        per_token_scale_opt: *const AclTensorList,
        group_list_opt: *const AclTensor,
        act_input_opt: *const AclTensorList,
        act_quant_scale_opt: *const AclTensorList,
        act_quant_offset_opt: *const AclTensorList,
        split_item: i64,
        group_type: i64,
        group_list_type: i64,
        act_type: i64,
        tuning_config_opt: *mut AclIntArray,
        quant_group_size: i64,
        out: *mut AclTensorList,
        act_feature_out_opt: *mut AclTensorList,
        dyn_quant_scale_out_opt: *mut AclTensorList,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnGroupedMatmulWeightNz(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Sparse Flash Attention (CANN 9.3 GLM-5 / DS-V3.2 DSA MLA attentionMode=2)
    pub fn aclnnSparseFlashAttentionGetWorkspaceSize(
        query: *const AclTensor,
        key: *const AclTensor,
        value: *const AclTensor,
        sparse_indices: *const AclTensor,
        block_table_opt: *const AclTensor,
        actual_seq_lengths_query_opt: *const AclTensor,
        actual_seq_lengths_kv_opt: *const AclTensor,
        query_rope_opt: *const AclTensor,
        key_rope_opt: *const AclTensor,
        scale_value: f64,
        sparse_block_size_opt: i64,
        layout_query_opt: *mut c_char,
        layout_kv_opt: *mut c_char,
        sparse_mode: i64,
        pre_tokens: i64,
        next_tokens: i64,
        attention_mode: i64,
        return_softmax_lse: bool,
        attention_out: *const AclTensor,
        softmax_max: *const AclTensor,
        softmax_sum: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSparseFlashAttention(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSparseFlashAttentionV2GetWorkspaceSize(
        query: *const AclTensor,
        key: *const AclTensor,
        value: *const AclTensor,
        sparse_indices: *const AclTensor,
        block_table_opt: *const AclTensor,
        actual_seq_lengths_query_opt: *const AclTensor,
        actual_seq_lengths_kv_opt: *const AclTensor,
        query_rope_opt: *const AclTensor,
        key_rope_opt: *const AclTensor,
        sinks_opt: *const AclTensor,
        scale_value: f64,
        sparse_block_size_opt: i64,
        layout_query_opt: *mut c_char,
        layout_kv_opt: *mut c_char,
        sparse_mode: i64,
        pre_tokens: i64,
        next_tokens: i64,
        attention_mode: i64,
        return_softmax_lse: bool,
        attention_out: *const AclTensor,
        softmax_max: *const AclTensor,
        softmax_sum: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSparseFlashAttentionV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize(
        x: *const AclTensor,
        weight: *const AclTensorList,
        weight_scale: *const AclTensorList,
        weight_assist_matrix: *const AclTensorList,
        bias: *const AclTensor,
        x_scale: *const AclTensor,
        smooth_scale: *const AclTensor,
        group_list: *const AclTensor,
        dequant_mode: i64,
        dequant_dtype: i64,
        quant_mode: i64,
        group_list_type: i64,
        tuning_config_opt: *const AclIntArray,
        output: *mut AclTensor,
        output_scale: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnGroupedMatmulSwigluQuantWeightNzV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Norms & Activations
    pub fn aclnnRmsNormGetWorkspaceSize(
        x: *const AclTensor,
        gamma: *const AclTensor,
        epsilon: f64,
        y_out: *const AclTensor,
        rstd_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnRmsNorm(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnRmsNormDynamicQuantGetWorkspaceSize(
        x: *const AclTensor,
        gamma: *const AclTensor,
        smooth_scales_optional: *const AclTensor,
        beta_optional: *const AclTensor,
        epsilon: f64,
        dst_type: i64,
        y_out: *const AclTensor,
        scale_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnRmsNormDynamicQuant(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAddRmsNormGetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        gamma: *const AclTensor,
        epsilon: f64,
        y_out: *mut AclTensor,
        rstd_out: *mut AclTensor,
        x_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAddRmsNorm(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnClippedSwigluGetWorkspaceSize(
        x: *const AclTensor,
        group_index_opt: *const AclTensor,
        dim: i64,
        alpha: f64,
        limit: f64,
        bias: f64,
        interleaved: bool,
        out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnClippedSwiglu(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // MoE Routing & Distributed Dispatch/Combine
    pub fn aclnnMoeInitRoutingV2GetWorkspaceSize(
        x: *const AclTensor,
        expert_idx: *const AclTensor,
        active_num_opt: i64,
        expert_capacity_opt: i64,
        expert_num_opt: i64,
        drop_pad_mode_opt: i64,
        expert_tokens_count_or_cumsum_flag_opt: i64,
        expert_tokens_before_capacity_flag_opt: bool,
        expanded_x_out: *const AclTensor,
        expanded_row_idx_out: *const AclTensor,
        expert_tokens_count_or_cumsum_out_opt: *const AclTensor,
        expert_tokens_before_capacity_out_opt: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeInitRoutingV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMoeTokenPermuteGetWorkspaceSize(
        tokens: *const AclTensor,
        indices: *const AclTensor,
        num_out_tokens: i64,
        padded_mode: bool,
        permute_tokens_out: *const AclTensor,
        sorted_indices_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeTokenPermute(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMoeTokenUnpermuteGetWorkspaceSize(
        permuted_tokens: *const AclTensor,
        sorted_indices: *const AclTensor,
        probs_opt: *const AclTensor,
        padded_mode: bool,
        restore_shape_opt: *const AclIntArray,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeTokenUnpermute(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Zero-sync on-device EP8 expert routing (filters [first_expert, last_expert), computes group_list + dynamic quant!)
    pub fn aclnnMoeInitRoutingV3GetWorkspaceSize(
        x: *const AclTensor,
        expert_idx: *const AclTensor,
        scale_optional: *const AclTensor,
        offset_optional: *const AclTensor,
        active_num: i64,
        expert_capacity: i64,
        expert_num: i64,
        drop_pad_mode: i64,
        expert_tokens_num_type: i64,
        expert_tokens_num_flag: bool,
        quant_mode: i64,
        active_expert_range_optional: *const AclIntArray,
        row_idx_type: i64,
        expanded_x_out: *const AclTensor,
        expanded_row_idx_out: *const AclTensor,
        expert_tokens_count_or_cumsum_out: *const AclTensor,
        expanded_scale_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeInitRoutingV3(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Elementwise comparison for masking local expert weights on-device (zero sync!)
    pub fn aclnnGeScalarGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnGeScalar(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;
    pub fn aclnnBitwiseAndTensorGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnBitwiseAndTensor(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMoeDistributeDispatchV2GetWorkspaceSize(
        x: *const AclTensor,
        expert_ids: *const AclTensor,
        scales_opt: *const AclTensor,
        x_active_mask_opt: *const AclTensor,
        expert_scales_opt: *const AclTensor,
        group_ep: *const c_char,
        ep_world_size: i64,
        ep_rank_id: i64,
        moe_expert_num: i64,
        group_tp: *const c_char,
        tp_world_size: i64,
        tp_rank_id: i64,
        expert_shard_type: i64,
        shared_expert_num: i64,
        shared_expert_rank_num: i64,
        quant_mode: i64,
        global_bs: i64,
        expert_token_nums_type: i64,
        comm_alg: *const c_char,
        expand_x_out: *mut AclTensor,
        dynamic_scales_out: *mut AclTensor,
        assist_info_for_combine_out: *mut AclTensor,
        expert_token_nums_out: *mut AclTensor,
        ep_recv_counts_out: *mut AclTensor,
        tp_recv_counts_out: *mut AclTensor,
        expand_scales_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeDistributeDispatchV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMoeDistributeCombineV2GetWorkspaceSize(
        expand_x: *const AclTensor,
        expert_ids: *const AclTensor,
        assist_info_for_combine: *const AclTensor,
        ep_send_counts: *const AclTensor,
        expert_scales: *const AclTensor,
        tp_send_counts_opt: *const AclTensor,
        x_active_mask_opt: *const AclTensor,
        activation_scale_opt: *const AclTensor,
        weight_scale_opt: *const AclTensor,
        group_list_opt: *const AclTensor,
        expand_scales_opt: *const AclTensor,
        shared_expert_x_opt: *const AclTensor,
        group_ep: *const c_char,
        ep_world_size: i64,
        ep_rank_id: i64,
        moe_expert_num: i64,
        group_tp: *const c_char,
        tp_world_size: i64,
        tp_rank_id: i64,
        expert_shard_type: i64,
        shared_expert_num: i64,
        shared_expert_rank_num: i64,
        global_bs: i64,
        out_dtype: i64,
        comm_quant_mode: i64,
        group_list_type: i64,
        comm_alg: *const c_char,
        x_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMoeDistributeCombineV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // MC2 Fused Comm-Compute: MatmulReduceScatter / V2 & AllGatherMatmul / V2
    pub fn aclnnMatmulReduceScatterGetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        bias: *const AclTensor,
        group: *const c_char,
        reduce_op: *const c_char,
        comm_turn: i64,
        stream_mode: i64,
        output: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMatmulReduceScatter(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMatmulReduceScatterV2GetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        bias: *const AclTensor,
        x1_scale: *const AclTensor,
        x2_scale: *const AclTensor,
        quant_scale: *const AclTensor,
        block_size: i64,
        group: *const c_char,
        reduce_op: *const c_char,
        comm_turn: i64,
        stream_mode: i64,
        group_size: i64,
        comm_mode: *const c_char,
        output: *mut AclTensor,
        amax_out_opt: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMatmulReduceScatterV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAllGatherMatmulGetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        bias: *const AclTensor,
        group: *const c_char,
        gather_index: i64,
        comm_turn: i64,
        stream_mode: i64,
        output: *const AclTensor,
        gather_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAllGatherMatmul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAllGatherMatmulV2GetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        bias: *const AclTensor,
        x1_scale: *const AclTensor,
        x2_scale: *const AclTensor,
        quant_scale: *const AclTensor,
        block_size: i64,
        group: *const c_char,
        gather_index: i64,
        comm_turn: i64,
        stream_mode: i64,
        group_size: i64,
        comm_mode: *const c_char,
        output: *mut AclTensor,
        gather_out: *mut AclTensor,
        amax_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAllGatherMatmulV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Sparse Flash MLA & Quant Lightning Indexer V2
    pub fn aclnnSparseFlashMlaMetadataGetWorkspaceSize(
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_ori_kv_opt: *const AclTensor,
        cu_seqlens_cmp_kv_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_ori_kv_opt: *const AclTensor,
        seqused_cmp_kv_opt: *const AclTensor,
        cmp_residual_kv_opt: *const AclTensor,
        ori_topk_length_opt: *const AclTensor,
        cmp_topk_length_opt: *const AclTensor,
        num_heads_q: i64,
        num_heads_kv: i64,
        head_dim: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_ori_kv: i64,
        max_seqlen_cmp_kv: i64,
        ori_topk: i64,
        cmp_topk: i64,
        cmp_ratio: i64,
        ori_mask_mode: i64,
        cmp_mask_mode: i64,
        ori_win_left: i64,
        ori_win_right: i64,
        layout_q_opt: *const c_char,
        layout_kv_opt: *const c_char,
        has_ori_kv: bool,
        has_cmp_kv: bool,
        meta_data: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSparseFlashMlaMetadata(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSparseFlashMlaGetWorkspaceSize(
        q: *const AclTensor,
        ori_kv_opt: *const AclTensor,
        cmp_kv_opt: *const AclTensor,
        ori_sparse_indices_opt: *const AclTensor,
        cmp_sparse_indices_opt: *const AclTensor,
        ori_block_table_opt: *const AclTensor,
        cmp_block_table_opt: *const AclTensor,
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_ori_kv_opt: *const AclTensor,
        cu_seqlens_cmp_kv_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_ori_kv_opt: *const AclTensor,
        seqused_cmp_kv_opt: *const AclTensor,
        cmp_residual_kv_opt: *const AclTensor,
        ori_topk_length_opt: *const AclTensor,
        cmp_topk_length_opt: *const AclTensor,
        sinks_opt: *const AclTensor,
        metadata_opt: *const AclTensor,
        softmax_scale: f64,
        cmp_ratio: i64,
        ori_mask_mode: i64,
        cmp_mask_mode: i64,
        ori_win_left: i64,
        ori_win_right: i64,
        layout_q_opt: *mut c_char,
        layout_kv_opt: *mut c_char,
        topk_value_mode: i64,
        return_softmax_lse: bool,
        attn_out: *const AclTensor,
        softmax_lse_out_opt: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSparseFlashMla(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize(
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        num_heads_q: i64,
        num_heads_k: i64,
        head_dim: i64,
        topk: i64,
        quant_mode: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        metadata: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantLightningIndexerV2Metadata(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantLightningIndexerV2GetWorkspaceSize(
        q: *const AclTensor,
        k: *const AclTensor,
        w: *const AclTensor,
        q_descale: *const AclTensor,
        k_descale: *const AclTensor,
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        block_table_opt: *const AclTensor,
        output_idx_offset_opt: *const AclTensor,
        metadata_opt: *const AclTensor,
        topk: i64,
        quant_mode: i64,
        max_seqlen_q: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        return_value: i64,
        sparse_indices_out: *const AclTensor,
        sparse_values_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantLightningIndexerV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Elementary Ops
    pub fn aclnnCastGetWorkspaceSize(
        self_t: *const AclTensor,
        dtype: i32,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnCast(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnEmbeddingGetWorkspaceSize(
        weight: *const AclTensor,
        indices: *const AclTensor,
        out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnEmbedding(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAddGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclTensor,
        alpha: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAdd(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAddsGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclScalar,
        alpha: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAdds(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMulGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMulsGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMuls(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnDivGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnDiv(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSoftmaxGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: i64,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSoftmax(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSigmoidGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSigmoid(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSoftplusGetWorkspaceSize(
        self_t: *const AclTensor,
        beta: *const AclScalar,
        threshold: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSoftplus(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSqrtGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSqrt(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnRsqrtGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnRsqrt(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSiluGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSilu(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnTopkGetWorkspaceSize(
        self_t: *const AclTensor,
        k: i64,
        dim: i64,
        largest: bool,
        sorted: bool,
        values_out: *mut AclTensor,
        indices_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnTopk(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnArgMaxGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: i64,
        keepdim: bool,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnArgMax(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnReduceSumGetWorkspaceSize(
        self_t: *const AclTensor,
        dims: *const AclIntArray,
        keep_dims: bool,
        dtype: i32,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnReduceSum(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMeanGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: *const AclIntArray,
        keep_dim: bool,
        dtype: i32,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMean(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnScatterNdUpdateGetWorkspaceSize(
        var_ref: *mut AclTensor,
        indices: *const AclTensor,
        updates: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnScatterNdUpdate(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplaceCopyGetWorkspaceSize(
        self_ref: *mut AclTensor,
        src: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplaceCopy(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnCatGetWorkspaceSize(
        tensors: *const AclTensorList,
        dim: i64,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnCat(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnIndexSelectGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: i64,
        index: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnIndexSelect(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // mHC Pre-Sinkhorn V2 & Post
    pub fn aclnnMhcPreSinkhornV2GetWorkspaceSize(
        x: *const AclTensor,
        phi: *const AclTensor,
        alpha: *const AclTensor,
        bias: *const AclTensor,
        premix: *const AclTensor,
        hc_mult: i64,
        num_iters: i64,
        hc_eps: f64,
        norm_eps: f64,
        need_backward: bool,
        enable_hf32: bool,
        hin: *mut AclTensor,
        h_post: *mut AclTensor,
        h_res: *mut AclTensor,
        h_pre: *mut AclTensor,
        hc_before_norm: *mut AclTensor,
        inv_rms: *mut AclTensor,
        sum_out: *mut AclTensor,
        norm_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMhcPreSinkhornV2(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnMhcPostGetWorkspaceSize(
        x: *const AclTensor,
        h_res: *const AclTensor,
        h_out: *const AclTensor,
        h_post: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnMhcPost(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Interleaved RoPE, TransposeBatchMatMul, Paged KV Scatter
    pub fn aclnnInterleaveRopeGetWorkspaceSize(
        x: *const AclTensor,
        cos: *const AclTensor,
        sin: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInterleaveRope(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplacePartialRotaryMulGetWorkspaceSize(
        x_ref: *const AclTensor,
        cos: *const AclTensor,
        sin: *const AclTensor,
        rotary_mode: i64,
        partial_slice: *const AclIntArray,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplacePartialRotaryMul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnRotaryPositionEmbeddingGetWorkspaceSize(
        x: *const AclTensor,
        cos: *const AclTensor,
        sin: *const AclTensor,
        mode: i64,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnRotaryPositionEmbedding(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnTransposeBatchMatMulGetWorkspaceSize(
        x1: *const AclTensor,
        x2: *const AclTensor,
        bias: *const AclTensor,
        scale: *const AclTensor,
        perm_x1: *const AclIntArray,
        perm_x2: *const AclIntArray,
        perm_y: *const AclIntArray,
        cube_math_type: i8,
        batch_split_factor: i32,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnTransposeBatchMatMul(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnScatterPaKvCacheGetWorkspaceSize(
        key: *const AclTensor,
        key_cache_ref: *mut AclTensor,
        slot_mapping: *const AclTensor,
        value: *const AclTensor,
        value_cache_ref: *mut AclTensor,
        compress_lens_opt: *const AclTensor,
        compress_seq_offset_opt: *const AclTensor,
        seq_lens_opt: *const AclTensor,
        cache_mode_opt: *mut c_char,
        scatter_mode_opt: *mut c_char,
        strides_opt: *const AclIntArray,
        offsets_opt: *const AclIntArray,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnScatterPaKvCache(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Quant Lightning Indexer V3 & Quant Sparse Lightning Indexer (2-stage candidate filter)
    pub fn aclnnQuantLightningIndexerV3MetadataGetWorkspaceSize(
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        causal_seqlens_kv_global_opt: *const AclTensor,
        num_heads_q: i64,
        num_heads_k: i64,
        head_dim: i64,
        topk: i64,
        quant_mode: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        candidate_topk_blocks: i64,
        candidate_block_size: i64,
        dcp_params: *const AclIntArray,
        metadata: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantLightningIndexerV3Metadata(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantLightningIndexerV3GetWorkspaceSize(
        q: *const AclTensor,
        k: *const AclTensor,
        w: *const AclTensor,
        q_descale: *const AclTensor,
        k_descale: *const AclTensor,
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        block_table_opt: *const AclTensor,
        output_idx_offset_opt: *const AclTensor,
        metadata_opt: *const AclTensor,
        causal_seqlens_kv_global_opt: *const AclTensor,
        topk: i64,
        quant_mode: i64,
        max_seqlen_q: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        return_value: i64,
        candidate_topk_blocks: i64,
        candidate_block_size: i64,
        dcp_params: *const AclIntArray,
        sparse_indices_out: *const AclTensor,
        sparse_values_out: *const AclTensor,
        candidate_block_indices_out: *const AclTensor,
        candidate_block_length_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantLightningIndexerV3(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantSparseLightningIndexerMetadataGetWorkspaceSize(
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        candidate_block_length_opt: *const AclTensor,
        num_heads_q: i64,
        num_heads_k: i64,
        head_dim: i64,
        topk: i64,
        quant_mode: i64,
        batch_size: i64,
        max_seqlen_q: i64,
        max_seqlen_k: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        candidate_block_size: i64,
        metadata: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantSparseLightningIndexerMetadata(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnQuantSparseLightningIndexerGetWorkspaceSize(
        q: *const AclTensor,
        k: *const AclTensor,
        w: *const AclTensor,
        q_descale: *const AclTensor,
        k_descale: *const AclTensor,
        cu_seqlens_q_opt: *const AclTensor,
        cu_seqlens_k_opt: *const AclTensor,
        seqused_q_opt: *const AclTensor,
        seqused_k_opt: *const AclTensor,
        cmp_residual_k_opt: *const AclTensor,
        block_table_opt: *const AclTensor,
        output_idx_offset_opt: *const AclTensor,
        metadata_opt: *const AclTensor,
        candidate_block_indices: *const AclTensor,
        candidate_block_length_opt: *const AclTensor,
        topk: i64,
        quant_mode: i64,
        max_seqlen_q: i64,
        layout_q_opt: *mut c_char,
        layout_k_opt: *mut c_char,
        mask_mode: i64,
        cmp_ratio: i64,
        return_value: i64,
        candidate_block_size: i64,
        sparse_indices_out: *const AclTensor,
        sparse_values_out: *const AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnQuantSparseLightningIndexer(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // Additional elementary ops
    pub fn aclnnSubGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclTensor,
        alpha: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSub(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnDivsGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnDivs(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnAbsGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnAbs(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnNegGetWorkspaceSize(
        self_t: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnNeg(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnClampMinGetWorkspaceSize(
        self_t: *const AclTensor,
        clip_value_min: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnClampMin(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnLtScalarGetWorkspaceSize(
        self_t: *const AclTensor,
        other: *const AclScalar,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnLtScalar(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnSWhereGetWorkspaceSize(
        condition: *const AclTensor,
        self_t: *const AclTensor,
        other: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnSWhere(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplaceMaskedFillScalarGetWorkspaceSize(
        self_ref: *mut AclTensor,
        mask: *const AclTensor,
        value: *const AclScalar,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplaceMaskedFillScalar(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnGatherGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: i64,
        index: *const AclTensor,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnGather(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplaceFillScalarGetWorkspaceSize(
        self_ref: *mut AclTensor,
        value: *const AclScalar,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplaceFillScalar(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplaceAddGetWorkspaceSize(
        self_ref: *const AclTensor,
        other: *const AclTensor,
        alpha: *const AclScalar,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplaceAdd(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnInplaceMulsGetWorkspaceSize(
        self_ref: *mut AclTensor,
        other: *const AclScalar,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnInplaceMuls(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    pub fn aclnnCumsumGetWorkspaceSize(
        self_t: *const AclTensor,
        dim: i64,
        dtype: i32,
        out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnCumsum(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;

    // --- Custom Ascend C Binary Loading & Kernel Launch (libascendcl.so) ---
    pub fn aclrtCreateBinary(data: *const c_void, data_len: usize) -> AclrtBinary;
    pub fn aclrtDestroyBinary(binary: AclrtBinary) -> AclError;
    pub fn aclrtBinaryLoad(binary: AclrtBinary, bin_handle: *mut AclrtBinHandle) -> AclError;
    pub fn aclrtBinaryLoadFromData(
        data: *const c_void,
        length: usize,
        options: *const AclrtBinaryLoadOptions,
        bin_handle: *mut AclrtBinHandle,
    ) -> AclError;
    pub fn aclrtBinaryUnLoad(bin_handle: AclrtBinHandle) -> AclError;
    pub fn aclrtBinaryGetFunction(
        bin_handle: AclrtBinHandle,
        kernel_name: *const c_char,
        func_handle: *mut AclrtFuncHandle,
    ) -> AclError;
    pub fn aclrtLaunchKernel(
        func_handle: AclrtFuncHandle,
        num_blocks: u32,
        args_data: *const c_void,
        args_size: usize,
        stream: AclrtStream,
    ) -> AclError;
    pub fn aclrtLaunchKernelWithHostArgs(
        func_handle: AclrtFuncHandle,
        num_blocks: u32,
        stream: AclrtStream,
        cfg: *mut c_void,
        host_args: *mut c_void,
        args_size: usize,
        placeholder_array: *mut c_void,
        placeholder_num: usize,
    ) -> AclError;

    // --- CANN 9.3.0 Ascend 910B1 Fused Ops (libopapi.so) ---
    pub fn aclnnDequantSwigluQuantGetWorkspaceSize(
        x: *const AclTensor,
        weight_scale_optional: *const AclTensor,
        activation_scale_optional: *const AclTensor,
        bias_optional: *const AclTensor,
        quant_scale_optional: *const AclTensor,
        quant_offset_optional: *const AclTensor,
        group_index_optional: *const AclTensor,
        activate_left: bool,
        quant_mode_optional: *const c_char,
        y_out: *mut AclTensor,
        scale_out: *mut AclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut AclOpExecutor,
    ) -> AclnnStatus;
    pub fn aclnnDequantSwigluQuant(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut AclOpExecutor,
        stream: AclrtStream,
    ) -> AclnnStatus;
}
