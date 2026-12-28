// ============================================================================
// Host runtime loader & launcher for Qwen3-ASR / Qwen3-TTS Ascend C AIV
// kernels (`dav-c220-vec`).
// ============================================================================

#include "qwen_aiv_runtime.h"
#include "qwen_aiv_kernels_elf.h"

#include "../../qwen_tts/cp_cann_symbols.h"
#ifdef OMINIX_HAS_SHARED_AIV
#include "ominix_aiv.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace qwen_aiv {

namespace {

// Binary-compatible mirror of CANN 9.3 aclrtBinaryLoadOption / Options so
// this TU also compiles cleanly against older CANN 8.x headers.
constexpr uint32_t kOptTypeMagic        = 2U;           // ACL_RT_BINARY_LOAD_OPT_MAGIC
constexpr uint32_t kMagicElfVectorCore  = 0x41415246U;  // ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE

struct BinaryLoadOptionCompat {
    uint32_t type;
    uint32_t value[4];
};

struct BinaryLoadOptionsCompat {
    BinaryLoadOptionCompat *options;
    size_t numOpt;
};

inline uint64_t float_to_u64_bits(float v) {
    uint32_t u32 = 0;
    std::memcpy(&u32, &v, sizeof(u32));
    return static_cast<uint64_t>(u32);
}

inline uint32_t choose_blocks(int32_t work_items, uint32_t max_blocks = 48U) {
    if (work_items <= 0) return 1U;
    uint32_t w = static_cast<uint32_t>(work_items);
    return w < max_blocks ? w : max_blocks;
}

} // namespace

QwenAivRuntime &QwenAivRuntime::instance() {
    static QwenAivRuntime inst;
    return inst;
}

QwenAivRuntime::~QwenAivRuntime() {
    release();
}

void QwenAivRuntime::release() {
    if (bin_handle_ && g_cann.aclrtBinaryUnLoad) {
        g_cann.aclrtBinaryUnLoad(bin_handle_);
    }
    bin_handle_ = nullptr;
    fn_weights_f16_ = fn_weights_f32_ = nullptr;
    fn_add_rmsnorm_quant_i8_ = nullptr;
    fn_qk_norm_rope_kv_write_ = nullptr;
    fn_swiglu_quant_i8_ = nullptr;
    fn_dynamic_quant_f16_i8_ = nullptr;
    fn_argmax_embed_ = nullptr;
    fn_cp_sample_embed_accum_ = nullptr;
    fn_bias_gelu_ = nullptr;
    fn_cp_attn_block_i8_ = nullptr;
    fn_flash_decode_gqa_f16_ = nullptr;
    fn_tts_next_emb_f16_ = nullptr;
    fn_norm_gemv_i8_f16_ = nullptr;
    fn_cp_gemv_1024_ = nullptr;
    fn_cp_gemv_proj_ = nullptr;
    fn_qk_rope_flashdecode_f16_ = nullptr;
    fn_qk_rope_flashdecode_f16_cp_ = nullptr;
    fn_argmax48_embed_f16_ = nullptr;
    fn_cp_sample_proj_accum_f16_ = nullptr;
    fn_snake_beta_f32_ = nullptr;
    ready_ = false;
}

bool QwenAivRuntime::init() {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (ready_) return true;

    if (!cp_cann_load_symbols() || !g_cann.has_custom_aiv()) {
        return false;
    }

    BinaryLoadOptionCompat opt{};
    opt.type = kOptTypeMagic;
    opt.value[0] = kMagicElfVectorCore;

    BinaryLoadOptionsCompat opts{};
    opts.options = &opt;
    opts.numOpt = 1;

    void *bin = nullptr;
    aclError err = g_cann.aclrtBinaryLoadFromData(
        QWEN_AIV_KERNELS_ELF_DATA,
        QWEN_AIV_KERNELS_ELF_LEN,
        &opts,
        &bin);
    if (err != ACL_SUCCESS || !bin) {
        fprintf(stderr,
                "[qwen_aiv] aclrtBinaryLoadFromData failed (err=%d): %s\n",
                static_cast<int>(err),
                g_cann.aclGetRecentErrMsg ? g_cann.aclGetRecentErrMsg() : "");
        return false;
    }

    auto load_fn = [&](const char *name, void *&out) -> bool {
        aclError e = g_cann.aclrtBinaryGetFunction(bin, name, &out);
        if (e != ACL_SUCCESS || !out) {
            fprintf(stderr,
                    "[qwen_aiv] aclrtBinaryGetFunction(%s) failed (err=%d)\n",
                    name, static_cast<int>(e));
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= load_fn("qwen_weight_quant_f16_i8", fn_weights_f16_);
    ok &= load_fn("qwen_weight_quant_f32_i8", fn_weights_f32_);
    ok &= load_fn("qwen_fused_add_rmsnorm_quant_i8_f16", fn_add_rmsnorm_quant_i8_);
    ok &= load_fn("qwen_fused_qk_norm_rope_kv_write_f16", fn_qk_norm_rope_kv_write_);
    ok &= load_fn("qwen_fused_swiglu_quant_i8_f16", fn_swiglu_quant_i8_);
    ok &= load_fn("qwen_fused_dynamic_quant_f16_i8", fn_dynamic_quant_f16_i8_);
    ok &= load_fn("qwen_fused_argmax_embed_f16", fn_argmax_embed_);
    ok &= load_fn("qwen_fused_cp_sample_embed_accum_f16", fn_cp_sample_embed_accum_);
    ok &= load_fn("qwen_fused_bias_gelu_f16", fn_bias_gelu_);
    ok &= load_fn("qwen_fused_cp_attn_block_i8", fn_cp_attn_block_i8_);
    ok &= load_fn("qwen_fused_flash_decode_gqa_f16", fn_flash_decode_gqa_f16_);
    ok &= load_fn("qwen_fused_tts_next_emb_f16", fn_tts_next_emb_f16_);
    ok &= load_fn("qwen_fused_norm_gemv_i8_f16", fn_norm_gemv_i8_f16_);
    ok &= load_fn("qwen_cp_gemv_1024", fn_cp_gemv_1024_);
    ok &= load_fn("qwen_cp_gemv_proj", fn_cp_gemv_proj_);
    ok &= load_fn("qwen_fused_qk_rope_flashdecode_f16", fn_qk_rope_flashdecode_f16_);
    ok &= load_fn("qwen_fused_qk_rope_flashdecode_f16_cp", fn_qk_rope_flashdecode_f16_cp_);
    ok &= load_fn("qwen_fused_argmax48_embed_f16", fn_argmax48_embed_f16_);
    ok &= load_fn("qwen_fused_cp_sample_proj_accum_f16", fn_cp_sample_proj_accum_f16_);
    ok &= load_fn("qwen_fused_snake_beta_f32", fn_snake_beta_f32_);
    load_fn("qwen_fused_norm_gemv_i4_f16", fn_norm_gemv_i4_f16_);
    ok &= load_fn("qwen_fused_norm_gemm_b_i8_f16", fn_norm_gemm_b_i8_f16_);
    load_fn("qwen_fused_enc_pack_pos_f16", fn_enc_pack_pos_f16_);

    if (!ok) {
        g_cann.aclrtBinaryUnLoad(bin);
        bin_handle_ = nullptr;
        release();
        return false;
    }

    bin_handle_ = bin;
    ready_ = true;
#ifdef OMINIX_HAS_SHARED_AIV
    shared_aiv_ = ominix_aiv_get_device_handle(-1, nullptr);
    fprintf(stderr,
            "[qwen_aiv] Loaded 18 model AIV kernels (%zu B) + shared ominix-aiv-kernels (%s)\n",
            QWEN_AIV_KERNELS_ELF_LEN, shared_aiv_ ? "ACTIVE: 4 ops routed" : "fallback");
#else
    fprintf(stderr,
            "[qwen_aiv] Loaded 18 dav-c220-vec AIV kernels (%zu bytes ELF)\n",
            QWEN_AIV_KERNELS_ELF_LEN);
#endif
    return true;
}

bool QwenAivRuntime::launch_add_rmsnorm_quant_i8(
    aclrtStream stream,
    void *x_f16, void *residual_f16, void *gamma_f32,
    void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t D, float eps, int64_t flags) const {
    if (!ready_ || T <= 0 || D <= 0) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_ && (D & 15) == 0) {
        int64_t sf = OMINIX_NORM_F16_DO_NORM | OMINIX_NORM_F16_ROUND_BEFORE_QUANT;
        if (flags & FLAG_ADD_RESIDUAL) sf |= OMINIX_NORM_F16_ADD_RESIDUAL;
        if (flags & FLAG_EMIT_I8)      sf |= OMINIX_NORM_F16_EMIT_I8;
        if (flags & FLAG_EMIT_F16)     sf |= OMINIX_NORM_F16_EMIT_F16;
        return ominix_aiv_rmsnorm_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, residual_f16, gamma_f32, y_f16_out, y_i8_out, y_sc_f32_out,
            T, D, eps, sf) == 0;
    }
#endif
    struct Args {
        void *x_f16;
        void *residual_f16;
        void *gamma_f32;
        void *y_f16_out;
        void *y_i8_out;
        void *y_sc_f32_out;
        int64_t T64;
        int64_t D64;
        uint64_t eps_bits;
        int64_t flags;
    } args = {
        x_f16, residual_f16, gamma_f32, y_f16_out, y_i8_out, y_sc_f32_out,
        static_cast<int64_t>(T), static_cast<int64_t>(D),
        float_to_u64_bits(eps), flags
    };
    const uint32_t blocks = choose_blocks(T, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_add_rmsnorm_quant_i8_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_qk_norm_rope_kv_write(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
    void *rope_cos_f16, void *rope_sin_f16,
    void *pos_i32_dev, void *slot_i32_dev,
    void *q_out_f16, void *k_cache_f16, void *v_cache_f16,
    int32_t T, int32_t n_heads, int32_t n_kv, int32_t head_dim,
    float eps) const {
    if (!ready_ || T <= 0) return false;
    struct Args {
        void *qkv_f16;
        void *q_norm_w_f32;
        void *k_norm_w_f32;
        void *rope_cos_f16;
        void *rope_sin_f16;
        void *pos_i32_dev;
        void *slot_i32_dev;
        void *q_out_f16;
        void *k_cache_f16;
        void *v_cache_f16;
        int64_t T64;
        int64_t n_heads64;
        int64_t n_kv64;
        int64_t head_dim64;
        uint64_t eps_bits;
    } args = {
        qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos_f16, rope_sin_f16,
        pos_i32_dev, slot_i32_dev, q_out_f16, k_cache_f16, v_cache_f16,
        static_cast<int64_t>(T), static_cast<int64_t>(n_heads),
        static_cast<int64_t>(n_kv), static_cast<int64_t>(head_dim),
        float_to_u64_bits(eps)
    };
    const uint32_t blocks = choose_blocks(T * (n_heads + n_kv), 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_qk_norm_rope_kv_write_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_swiglu_quant_i8(
    aclrtStream stream,
    void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t inter, int64_t flags) const {
    if (!ready_ || T <= 0 || inter <= 0) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_ && (inter & 31) == 0) {
        return ominix_aiv_swiglu_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, inter,
            flags | OMINIX_SWIGLU_ROUND_BEFORE_QUANT) == 0;
    }
#endif
    struct Args {
        void *gate_up_f16;
        void *y_f16_out;
        void *y_i8_out;
        void *y_sc_f32_out;
        int64_t T64;
        int64_t inter64;
        int64_t flags;
    } args = {
        gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out,
        static_cast<int64_t>(T), static_cast<int64_t>(inter), flags
    };
    const uint32_t blocks = choose_blocks(T, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_swiglu_quant_i8_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_weight_quant_i8(
    aclrtStream stream, void *src, void *dst, void *scales,
    int64_t rows, int64_t cols, int64_t stride, bool f32) const {
    void *fn = f32 ? fn_weights_f32_ : fn_weights_f16_;
    if (!ready_ || !fn || rows < 1 || rows > INT32_MAX || cols < 32 ||
        cols > 12288 || cols % 32 || stride < cols || stride % 16) return false;
    struct Args {
        void *src, *dst, *scales;
        int64_t rows, cols, stride;
    } args = {src, dst, scales, rows, cols, stride};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn, choose_blocks(rows), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_dynamic_quant_f16_i8(
    aclrtStream stream,
    void *x_f16, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t D) const {
    if (!ready_ || T <= 0 || D <= 0) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_ && (D & 15) == 0) {
        return ominix_aiv_dynamic_quant_f16_i8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, y_i8_out, y_sc_f32_out, T, D) == 0;
    }
#endif
    struct Args {
        void *x_f16;
        void *y_i8_out;
        void *y_sc_f32_out;
        int64_t T64;
        int64_t D64;
    } args = {
        x_f16, y_i8_out, y_sc_f32_out,
        static_cast<int64_t>(T), static_cast<int64_t>(D)
    };
    const uint32_t blocks = choose_blocks(T, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_dynamic_quant_f16_i8_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_argmax_embed(
    aclrtStream stream,
    void *logits_f16, void *tok_embd_f16, void *tok_id_i32_out,
    void *next_emb_f16, void *pos_i32_dev, void *slot_i32_dev,
    int32_t B, int32_t V, int32_t D, int64_t flags) const {
    if (!ready_ || B <= 0 || V <= 0 || D <= 0) return false;
    struct Args {
        void *logits_f16;
        void *tok_embd_f16;
        void *tok_id_i32_out;
        void *next_emb_f16;
        void *pos_i32_dev;
        void *slot_i32_dev;
        int64_t B64;
        int64_t V64;
        int64_t D64;
        int64_t flags;
    } args = {
        logits_f16, tok_embd_f16, tok_id_i32_out, next_emb_f16,
        pos_i32_dev, slot_i32_dev,
        static_cast<int64_t>(B), static_cast<int64_t>(V),
        static_cast<int64_t>(D), flags
    };
    const uint32_t blocks = choose_blocks(B, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_argmax_embed_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_cp_sample_embed_accum(
    aclrtStream stream,
    void *logits_f16, void *codec_emb_f16, void *group_tokens_i32,
    void *cp_next_in_f16, void *talker_accum_f16, void *step_seed_u64_dev,
    int32_t group_idx, int32_t vocab, int32_t talker_dim,
    int32_t top_k, float inv_temp, int64_t flags) const {
    if (!ready_ || vocab <= 0 || talker_dim <= 0) return false;
    struct Args {
        void *logits_f16;
        void *codec_emb_f16;
        void *group_tokens_i32;
        void *cp_next_in_f16;
        void *talker_accum_f16;
        void *step_seed_u64_dev;
        int64_t group_idx64;
        int64_t vocab64;
        int64_t talker_dim64;
        int64_t top_k64;
        uint64_t inv_temp_bits;
        int64_t flags;
    } args = {
        logits_f16, codec_emb_f16, group_tokens_i32, cp_next_in_f16,
        talker_accum_f16, step_seed_u64_dev,
        static_cast<int64_t>(group_idx), static_cast<int64_t>(vocab),
        static_cast<int64_t>(talker_dim), static_cast<int64_t>(top_k),
        float_to_u64_bits(inv_temp), flags
    };
    int32_t batch = static_cast<int32_t>((flags >> 16) & 0xFFFFLL);
    if (batch <= 0) batch = 1;
    const uint32_t blocks = choose_blocks(batch, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_cp_sample_embed_accum_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_bias_gelu(
    aclrtStream stream,
    void *x_f16, void *bias_f16,
    int32_t rows, int32_t cols, int64_t flags) const {
    if (!ready_ || rows <= 0 || cols <= 0) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_bias_gelu_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, bias_f16, rows, cols, flags) == 0;
    }
#endif
    struct Args {
        void *x_f16;
        void *bias_f16;
        int64_t rows64;
        int64_t cols64;
        int64_t flags;
    } args = {
        x_f16, bias_f16,
        static_cast<int64_t>(rows), static_cast<int64_t>(cols), flags
    };
    const uint32_t blocks = choose_blocks(rows, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_bias_gelu_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_cp_attn_block_i8(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
    void *rope_cos_f16, void *rope_sin_f16, void *pos_i32_dev,
    void *k_cache_f16, void *v_cache_f16,
    void *attn_i8_out, void *attn_sc_f32_out,
    int32_t n_heads, int32_t n_kv, int32_t head_dim,
    float eps, float fa_scale) const {
    if (!ready_ || n_heads <= 0 || n_kv <= 0 || head_dim <= 0) return false;
    struct Args {
        void *qkv_f16;
        void *q_norm_w_f32;
        void *k_norm_w_f32;
        void *rope_cos_f16;
        void *rope_sin_f16;
        void *pos_i32_dev;
        void *k_cache_f16;
        void *v_cache_f16;
        void *attn_i8_out;
        void *attn_sc_f32_out;
        int64_t n_heads64;
        int64_t n_kv64;
        int64_t head_dim64;
        uint64_t eps_bits;
        uint64_t scale_bits;
    } args = {
        qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos_f16, rope_sin_f16,
        pos_i32_dev, k_cache_f16, v_cache_f16, attn_i8_out, attn_sc_f32_out,
        static_cast<int64_t>(n_heads), static_cast<int64_t>(n_kv),
        static_cast<int64_t>(head_dim),
        float_to_u64_bits(eps), float_to_u64_bits(fa_scale)
    };
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_cp_attn_block_i8_, 1U, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_flash_decode_gqa_f16(
    aclrtStream stream,
    void *q_f16, void *k_cache_f16, void *v_cache_f16,
    void *pos_i32_dev, void *out_f16,
    int32_t B, int32_t n_heads, int32_t n_kv, int32_t head_dim,
    int64_t kv_stride_slots, float fa_scale) const {
    if (!ready_ || B <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0) return false;
    struct Args {
        void *q_f16;
        void *k_cache_f16;
        void *v_cache_f16;
        void *pos_i32_dev;
        void *out_f16;
        int64_t B64;
        int64_t n_heads64;
        int64_t n_kv64;
        int64_t head_dim64;
        int64_t kv_stride_slots64;
        uint64_t scale_bits;
    } args = {
        q_f16, k_cache_f16, v_cache_f16, pos_i32_dev, out_f16,
        static_cast<int64_t>(B), static_cast<int64_t>(n_heads),
        static_cast<int64_t>(n_kv), static_cast<int64_t>(head_dim),
        kv_stride_slots, float_to_u64_bits(fa_scale)
    };
    const uint32_t blocks = choose_blocks(B * n_heads, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_flash_decode_gqa_f16_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_tts_next_emb_f16(
    aclrtStream stream,
    void *g0_id_i32_dev, void *codec_emb_table_f16,
    void *cp_accum_f16, void *trailing_text_f16,
    void *g0_emb_out_f16, void *next_talker_out_f16,
    int32_t D, int32_t g0_id_scalar, int64_t flags) const {
    if (!ready_ || D <= 0) return false;
    struct Args {
        void *g0_id_i32_dev;
        void *codec_emb_table_f16;
        void *cp_accum_f16;
        void *trailing_text_f16;
        void *g0_emb_out_f16;
        void *next_talker_out_f16;
        int64_t D64;
        int64_t g0_id64;
        int64_t flags;
    } args = {
        g0_id_i32_dev, codec_emb_table_f16, cp_accum_f16, trailing_text_f16,
        g0_emb_out_f16, next_talker_out_f16,
        static_cast<int64_t>(D), static_cast<int64_t>(g0_id_scalar), flags
    };
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_tts_next_emb_f16_, 1U, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}


bool QwenAivRuntime::launch_norm_gemv_i8_f16(
    aclrtStream stream,
    void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
    void *w_i8, void *w_scale_f32, void *y_out,
    int32_t N, int32_t K, float eps, int64_t flags) const {
    if (!ready_ || !fn_norm_gemv_i8_f16_ || N <= 0 || K <= 0 ||
        K > 6144 || K % 1024 != 0 || N % 16 != 0) return false;
    if (K > 2048 && (flags & (GEMV_FLAG_ADD_RESIDUAL | GEMV_FLAG_RMSNORM))) return false;
    if ((flags & GEMV_FLAG_SWIGLU) && (flags & (GEMV_FLAG_ARGMAX | GEMV_FLAG_OUT_F32))) return false;
    struct Args {
        void *x_f16;
        void *residual_f16;
        void *res_out_f16;
        void *gamma_f32;
        void *norm_out_f16;
        void *w_i8;
        void *w_scale_f32;
        void *y_out;
        int64_t N64;
        int64_t K64;
        uint64_t eps_bits;
        int64_t flags;
    } args = {
        x_f16, residual_f16, res_out_f16, gamma_f32, norm_out_f16, w_i8, w_scale_f32, y_out,
        static_cast<int64_t>(N), static_cast<int64_t>(K),
        float_to_u64_bits(eps), flags
    };
    constexpr int64_t norm = GEMV_FLAG_RMSNORM;
    constexpr int64_t add_norm = GEMV_FLAG_ADD_RESIDUAL | norm;
    void *kernel = fn_norm_gemv_i8_f16_;
    if (K == 1024 && (((N == 4096 || N == 2048) && (flags == norm || flags == add_norm)) ||
                      (N == 3072 && flags == (add_norm | GEMV_FLAG_SWIGLU)))) {
        kernel = fn_cp_gemv_1024_;
    } else if (flags == 0 && ((K == 2048 && (N == 1024 || N == 2048)) ||
                              (K == 3072 && N == 1024))) {
        kernel = fn_cp_gemv_proj_;
    }
    return g_cann.aclrtLaunchKernelWithHostArgs(
               kernel, 48U, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_qk_rope_flashdecode_f16(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
    void *rope_cos_f16, void *rope_sin_f16, void *pos_i32_dev,
    void *k_cache_f16, void *v_cache_f16, void *attn_out_f16,
    int32_t B, int32_t n_heads, int32_t n_kv, int32_t head_dim,
    int64_t kv_stride_slots, float eps, float fa_scale) const {
    if (!ready_ || !fn_qk_rope_flashdecode_f16_ || B <= 0 || n_heads <= 0 ||
        n_kv <= 0 || n_heads % n_kv != 0 || head_dim != 128 || kv_stride_slots <= 0) return false;
    struct Args {
        void *qkv_f16;
        void *q_norm_w_f32;
        void *k_norm_w_f32;
        void *rope_cos_f16;
        void *rope_sin_f16;
        void *pos_i32_dev;
        void *k_cache_f16;
        void *v_cache_f16;
        void *attn_out_f16;
        int64_t B64;
        int64_t n_heads64;
        int64_t n_kv64;
        int64_t head_dim64;
        int64_t kv_stride_slots64;
        uint64_t eps_bits;
        uint64_t scale_bits;
    } args = {
        qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos_f16, rope_sin_f16,
        pos_i32_dev, k_cache_f16, v_cache_f16, attn_out_f16,
        static_cast<int64_t>(B), static_cast<int64_t>(n_heads),
        static_cast<int64_t>(n_kv), static_cast<int64_t>(head_dim),
        kv_stride_slots, float_to_u64_bits(eps), float_to_u64_bits(fa_scale)
    };
    const uint32_t blocks = choose_blocks(B * n_heads, 48U);
    const bool cp = B == 1 && n_heads == 16 && n_kv == 8 && head_dim == 128 && kv_stride_slots == 17;
    return g_cann.aclrtLaunchKernelWithHostArgs(
               cp ? fn_qk_rope_flashdecode_f16_cp_ : fn_qk_rope_flashdecode_f16_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_argmax48_embed_f16(
    aclrtStream stream,
    void *partial_argmax_u32, void *tok_embd_f16,
    void *tok_id_i32_out, void *next_emb_f16,
    void *pos_i32_dev, void *slot_i32_dev,
    int32_t num_parts, int32_t D, int64_t flags) const {
    if (!ready_ || !fn_argmax48_embed_f16_ || num_parts <= 0 || D <= 0) return false;
    struct Args {
        void *partial_argmax_u32;
        void *tok_embd_f16;
        void *tok_id_i32_out;
        void *next_emb_f16;
        void *pos_i32_dev;
        void *slot_i32_dev;
        int64_t num_parts64;
        int64_t D64;
        int64_t flags;
    } args = {
        partial_argmax_u32, tok_embd_f16, tok_id_i32_out, next_emb_f16,
        pos_i32_dev, slot_i32_dev,
        static_cast<int64_t>(num_parts), static_cast<int64_t>(D), flags
    };
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_argmax48_embed_f16_, 1U, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_cp_sample_proj_accum_f16(
    aclrtStream stream,
    void *logits_f16, void *codec_emb_f16, void *proj_codec_emb_f16,
    void *step_seed_u64_dev, void *group_tokens_i32,
    void *cp_next_res_f16, void *talker_accum_f16,
    int32_t V, int32_t D_talker, int32_t D_cp,
    int32_t group_idx, int32_t top_k, float inv_temp, int64_t flags) const {
    if (!ready_ || !fn_cp_sample_proj_accum_f16_ || V <= 0) return false;
    struct Args {
        void *logits_f16;
        void *codec_emb_f16;
        void *proj_codec_emb_f16;
        void *step_seed_u64_dev;
        void *group_tokens_i32;
        void *cp_next_res_f16;
        void *talker_accum_f16;
        int64_t V64;
        int64_t D_talker64;
        int64_t D_cp64;
        int64_t group_idx64;
        int64_t top_k64;
        uint64_t inv_temp_bits;
        int64_t flags;
    } args = {
        logits_f16, codec_emb_f16, proj_codec_emb_f16, step_seed_u64_dev,
        group_tokens_i32, cp_next_res_f16, talker_accum_f16,
        static_cast<int64_t>(V), static_cast<int64_t>(D_talker), static_cast<int64_t>(D_cp),
        static_cast<int64_t>(group_idx), static_cast<int64_t>(top_k),
        float_to_u64_bits(inv_temp), flags
    };
    int32_t B_raw = static_cast<int32_t>((flags >> 16) & 0xFFFFLL);
    uint32_t blocks = choose_blocks(B_raw > 0 ? B_raw : 1, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_cp_sample_proj_accum_f16_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_norm_gemm_b_i8_f16(
    aclrtStream stream,
    void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
    void *w_i8, void *w_scale_f32, void *y_out,
    int32_t B, int32_t N, int32_t K, float eps, int64_t flags) const {
    if (!ready_ || !fn_norm_gemm_b_i8_f16_ || B <= 0 || B > 16 || N <= 0 ||
        N % 16 != 0 || K <= 0 || K > 6144 || K % 1024 != 0) return false;
    if (K > 2048 && (flags & (GEMV_FLAG_ADD_RESIDUAL | GEMV_FLAG_RMSNORM))) return false;
    if ((flags & GEMV_FLAG_SWIGLU) && (flags & GEMV_FLAG_OUT_F32)) return false;
    struct Args {
        void *x_f16; void *residual_f16; void *res_out_f16; void *gamma_f32; void *norm_out_f16;
        void *w_i8; void *w_scale_f32; void *y_out;
        int64_t B64; int64_t N64; int64_t K64; uint64_t eps_bits; int64_t flags;
    } args = {
        x_f16, residual_f16, res_out_f16, gamma_f32, norm_out_f16, w_i8, w_scale_f32, y_out,
        static_cast<int64_t>(B), static_cast<int64_t>(N), static_cast<int64_t>(K),
        float_to_u64_bits(eps), flags
    };
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_norm_gemm_b_i8_f16_, 48U, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_norm_gemv_i4_f16(
    aclrtStream stream,
    void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
    void *w_i4_u8, void *w_scale_f32, void *y_out,
    int32_t N, int32_t K, float eps, int64_t flags) const {
    if (!ready_ || !fn_norm_gemv_i4_f16_ || N <= 0 || K <= 0) return false;
    struct Args {
        void *x, *res, *res_out, *gam, *norm_out, *w, *sc, *y;
        int64_t N, K;
        uint64_t eps_bits;
        int64_t flags;
    } args;
    uint32_t eb = 0; std::memcpy(&eb, &eps, 4);
    args = {x_f16, residual_f16, res_out_f16, gamma_f32, norm_out_f16,
            w_i4_u8, w_scale_f32, y_out, N, K, eb, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_norm_gemv_i4_f16_, 48, stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool QwenAivRuntime::launch_snake_beta_f32(
    aclrtStream stream,
    void *x_f32, void *a_f32, void *inv_b_f32, void *y_f32,
    int32_t C, int32_t T) const {
    if (!ready_ || !fn_snake_beta_f32_ || C <= 0 || T <= 0) return false;
    struct Args {
        void *x_f32;
        void *a_f32;
        void *inv_b_f32;
        void *y_f32;
        int64_t C64;
        int64_t T64;
    } args = {
        x_f32, a_f32, inv_b_f32, y_f32,
        static_cast<int64_t>(C), static_cast<int64_t>(T)
    };
    const uint32_t blocks = choose_blocks(C, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_snake_beta_f32_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}


bool QwenAivRuntime::launch_enc_pack_pos_f16(
    aclrtStream stream,
    void *conv_out_f16, void *pos_emb_f16, void *map_i32, void *out_f16,
    int32_t T, int32_t D) const {
    if (!ready_ || !fn_enc_pack_pos_f16_ || T <= 0 || D <= 0) return false;
    struct Args {
        void *conv_out_f16;
        void *pos_emb_f16;
        void *map_i32;
        void *out_f16;
        int64_t T64;
        int64_t D64;
    } args = {conv_out_f16, pos_emb_f16, map_i32, out_f16, T, D};
    const uint32_t blocks = choose_blocks(T, 48U);
    return g_cann.aclrtLaunchKernelWithHostArgs(
               fn_enc_pack_pos_f16_, blocks, stream, nullptr,
               &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

} // namespace qwen_aiv

