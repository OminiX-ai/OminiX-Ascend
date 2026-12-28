#include "qimg21_aiv_runtime.h"
#include "qimg21_aiv_kernels_elf.h"
#include "../qwen_tts/cp_cann_symbols.h"
#ifdef OMINIX_HAS_SHARED_AIV
#include "ominix_aiv.h"
#endif
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace qimg21 {

namespace {
struct BinaryLoadOptionCompat {
    int32_t  type;
    uint32_t value[4];
};
struct BinaryLoadOptionsCompat {
    BinaryLoadOptionCompat *options;
    size_t numOpt;
};
constexpr uint32_t kMagicElfVectorCore = 0x41415246U;

inline uint64_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint64_t>(u);
}
inline uint32_t choose_blocks(int32_t work, uint32_t max_b = 48U) {
    if (work <= 0) return 1U;
    return std::min(static_cast<uint32_t>(work), max_b);
}
} // namespace

Qimg21AivRuntime &Qimg21AivRuntime::for_device(int dev_id) {
    static Qimg21AivRuntime insts[kDevices];
    static Qimg21AivRuntime invalid;
    return (dev_id >= 0 && dev_id < kDevices) ? insts[dev_id] : invalid;
}

Qimg21AivRuntime &Qimg21AivRuntime::instance() {
    int32_t dev = -1;
    return for_device(aclrtGetDevice(&dev) == ACL_SUCCESS ? dev : -1);
}

bool Qimg21AivRuntime::ensure_loaded(int dev_id) {
    if (dev_id == -1 && aclrtGetDevice(&dev_id) != ACL_SUCCESS) return false;
    if (dev_id < 0 || dev_id >= kDevices || this != &for_device(dev_id)) return false;
    std::lock_guard<std::mutex> lock(load_mu_);
    if (ready_) return true;
    if (!cp_cann_load_symbols() || !g_cann.has_custom_aiv()) {
        fprintf(stderr, "[qimg21_aiv] CANN 9.3 AIV kernel launch APIs unavailable\n");
        return false;
    }

    // Fail before loading a device-bound image into the wrong slot.
    int32_t current = -1;
    if (aclrtGetDevice(&current) != ACL_SUCCESS || current != dev_id) {
        if (!g_cann.aclrtSetDevice || g_cann.aclrtSetDevice(dev_id) != ACL_SUCCESS) return false;
    }

    BinaryLoadOptionCompat opt{};
    opt.type = 2; // ACL_RT_BINARY_OPT_MAGIC
    opt.value[0] = kMagicElfVectorCore;
    BinaryLoadOptionsCompat opts{&opt, 1};

    aclError err = g_cann.aclrtBinaryLoadFromData(
        QIMG21_AIV_ELF_DATA, QIMG21_AIV_ELF_LEN, &opts, &bin_);
    if (err != ACL_SUCCESS || !bin_) {
        fprintf(stderr, "[qimg21_aiv] aclrtBinaryLoadFromData failed: %d\n", (int)err);
        return false;
    }

    auto load = [&](const char *name, aclrtFuncHandle &fn) -> bool {
        aclError e = g_cann.aclrtBinaryGetFunction(bin_, name, &fn);
        if (e != ACL_SUCCESS || !fn) {
            fprintf(stderr, "[qimg21_aiv] missing kernel %s (err=%d)\n", name, (int)e);
            return false;
        }
        return true;
    };

    if (!load("qimg21_weight_quant_bf16_i8", fn_weights_) ||
        !load("qimg21_fused_adaln_quant_i8_f16", fn_adaln_) ||
        !load("qimg21_fused_qk_norm_rope3d_f16", fn_qk_rope_) ||
        !load("qimg21_fused_swiglu_quant_i8_f16", fn_swiglu_) ||
        !load("qimg21_fused_vae_rmsnorm_silu_f16", fn_vae_norm_) ||
        !load("qimg21_fused_vae_nearest2x_f16", fn_vae_up2x_) ||
        !load("qimg21_fused_vae_dupup_add_f16", fn_vae_dupup_) ||
        !load("qimg21_fused_rmsnorm_quant_i8_f16", fn_rmsnorm_) ||
        !load("qimg21_euler_step_f16", fn_euler_step_) ||
        !load("qimg21_qkv_rope_pack_ulysses_i8", fn_ul_qkv_pack_) ||
        !load("qimg21_ulysses_unpack_qkv_i8", fn_ul_qkv_unpack_) ||
        !load("qimg21_ulysses_pack_out_i8", fn_ul_out_pack_) ||
        !load("qimg21_ulysses_unpack_out_i8_q8", fn_ul_out_unpack_)) {
        g_cann.aclrtBinaryUnLoad(bin_);
        bin_ = nullptr;
        return false;
    }

#ifdef OMINIX_HAS_SHARED_AIV
    shared_aiv_ = ominix_aiv_get_device_handle(dev_id, nullptr);
    fprintf(stderr, "[qimg21_aiv] Loaded 13 model AIV kernels (%zu B) + shared ominix-aiv-kernels (%s)\n",
            QIMG21_AIV_ELF_LEN, shared_aiv_ ? "ACTIVE: 6 ops routed" : "fallback");
#else
    fprintf(stderr, "[qimg21_aiv] Loaded 13 dav-c220-vec AIV kernels (%zu bytes ELF)\n", QIMG21_AIV_ELF_LEN);
#endif
    // Publish only after every private and optional shared handle is set.
    ready_ = true;
    return true;
}

bool Qimg21AivRuntime::launch_weight_quant_bf16_i8(
    aclrtStream stream, void *src, void *dst, void *scales,
    int64_t rows, int64_t cols, int64_t stride) const {
    if (!ready_ || !fn_weights_ || rows < 1 || rows > INT32_MAX ||
        cols < 32 || cols > 12288 || cols % 32 || stride < cols || stride % 16) return false;
    struct Args {
        void *src, *dst, *scales;
        int64_t rows, cols, stride;
    } args = {src, dst, scales, rows, cols, stride};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_weights_, choose_blocks(rows), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_adaln_quant_i8_f16(
    aclrtStream stream,
    void *h_f16, void *delta_f16, void *scale_p1_f32, void *gate_tanh_f32,
    void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t T, int32_t D, int32_t L_txt, float eps, int64_t flags) const {
    if (!ready_ || !fn_adaln_) return false;
    struct Args {
        void *h_f16, *delta_f16, *scale_p1_f32, *gate_tanh_f32, *out_f16, *out_i8, *out_sc_f32;
        int64_t T64, D64, L_txt64;
        uint64_t eps_bits;
        int64_t flags;
    } args = {h_f16, delta_f16, scale_p1_f32, gate_tanh_f32, out_f16, out_i8, out_sc_f32,
              T, D, L_txt, f32_bits(eps), flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_adaln_, choose_blocks(T, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_qk_norm_rope3d_f16(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
    void *rope_cos128, void *rope_sin128,
    void *q_out_f16, void *k_out_f16, void *v_out_f16,
    int32_t S, int32_t kv_offset, int32_t n_heads, int32_t n_kv,
    float eps, bool split_half) const {
    if (!ready_ || !fn_qk_rope_) return false;
    struct Args {
        void *qkv_f16, *q_norm_w_f32, *k_norm_w_f32, *rope_cos128, *rope_sin128;
        void *q_out_f16, *k_out_f16, *v_out_f16;
        int64_t S64, kv_offset64, n_heads64, n_kv64;
        uint64_t eps_bits;
        int64_t flags;
    } args = {qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos128, rope_sin128,
              q_out_f16, k_out_f16, v_out_f16,
              S, kv_offset, n_heads, n_kv, f32_bits(eps), split_half ? 1LL : 0LL};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_qk_rope_, choose_blocks(S, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_swiglu_quant_i8_f16(
    aclrtStream stream,
    void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t inter, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_swiglu_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, inter, flags) == 0;
    }
#endif
    if (!fn_swiglu_) return false;
    struct Args {
        void *gate_up_f16, *y_f16_out, *y_i8_out, *y_sc_f32_out;
        int64_t T64, inter64, flags;
    } args = {gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, inter, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_swiglu_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_vae_rmsnorm_silu_f16(
    aclrtStream stream,
    void *x_f16, void *gamma_scaled_f32, void *y_f16,
    int32_t C, int32_t HW, bool do_silu) const {
    if (!ready_ || !fn_vae_norm_) return false;
    struct Args {
        void *x_f16, *gamma_f32, *y_f16;
        int64_t C64, HW64, flags;
    } args = {x_f16, gamma_scaled_f32, y_f16, C, HW, do_silu ? 1LL : 0LL};
    const int32_t tile = HW <= 3072 ? 64 : (HW <= 6144 ? 128 : 256);
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_vae_norm_, choose_blocks((HW + tile - 1) / tile, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_vae_nearest2x_f16(
    aclrtStream stream, void *x_f16, void *y_f16,
    int32_t C, int32_t H, int32_t W) const {
    if (!ready_ || !fn_vae_up2x_) return false;
    struct Args {
        void *x_f16, *y_f16;
        int64_t C64, H64, W64;
    } args = {x_f16, y_f16, C, H, W};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_vae_up2x_, choose_blocks(C * H, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_vae_dupup_add_f16(
    aclrtStream stream, void *x_in_f16, void *y_io_f16,
    int32_t in_c, int32_t out_c, int32_t H, int32_t W) const {
    if (!ready_ || !fn_vae_dupup_) return false;
    struct Args {
        void *x_in_f16, *y_io_f16;
        int64_t in_c64, out_c64, H64, W64;
    } args = {x_in_f16, y_io_f16, in_c, out_c, H, W};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_vae_dupup_, choose_blocks(out_c * H, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_rmsnorm_quant_i8_f16(
    aclrtStream stream,
    void *x_f16, void *res_f16, void *gamma_f32,
    void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_rmsnorm_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, res_f16, gamma_f32, out_f16, out_i8, out_sc_f32, T, D, eps, flags) == 0;
    }
#endif
    if (!fn_rmsnorm_) return false;
    struct Args {
        void *x_f16, *res_f16, *gamma_f32, *out_f16, *out_i8, *out_sc_f32;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } args = {x_f16, res_f16, gamma_f32, out_f16, out_i8, out_sc_f32, T, D, f32_bits(eps), flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_rmsnorm_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}


bool Qimg21AivRuntime::launch_euler_step_f16(
    aclrtStream stream, void *lat_f32, void *pred_f16, void *lat_f16_out,
    int64_t N, float dt)
{
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_euler_step_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            lat_f32, pred_f16, lat_f16_out, N, dt) == 0;
    }
#endif
    if (!fn_euler_step_) return false;
    struct Args {
        void *lat_f32, *pred_f16, *lat_f16_out;
        int64_t N64;
        uint64_t dt_bits;
    } args = {lat_f32, pred_f16, lat_f16_out, N, f32_bits(dt)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_euler_step_, 48U, stream, nullptr, &args, sizeof(args), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_qkv_rope_pack_ulysses_i8(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
    void *rope_cos128, void *rope_sin128, void *tx_i8,
    int32_t SL, int32_t rope_off, int32_t S_rope_max, int32_t W, int32_t HL, float eps) const {
    if (!ready_ || !fn_ul_qkv_pack_) return false;
    struct Args {
        void *qkv, *qw, *kw, *rc, *rs, *tx;
        int64_t SL64, ro64, srm64, W64, HL64;
        uint64_t eps_bits;
    } a = {qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos128, rope_sin128, tx_i8,
           SL, rope_off, S_rope_max, W, HL, f32_bits(eps)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_ul_qkv_pack_, choose_blocks(SL / 2, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_ulysses_unpack_qkv_i8(
    aclrtStream stream,
    void *rx_i8, void *q_bnsd_f16, void *k_bnsd_f16, void *v_bnsd_f16,
    int32_t W, int32_t SL, int32_t S_cur, int32_t kv_off, int32_t S_kv_tot, int32_t HL) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_ulysses_unpack_qkv_i8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            rx_i8, q_bnsd_f16, k_bnsd_f16, v_bnsd_f16, W, SL, S_cur, kv_off, S_kv_tot, HL) == 0;
    }
#endif
    if (!fn_ul_qkv_unpack_) return false;
    struct Args {
        void *rx, *q, *k, *v;
        int64_t W64, SL64, S_cur64, kv_off64, S_kv_tot64, HL64;
    } a = {rx_i8, q_bnsd_f16, k_bnsd_f16, v_bnsd_f16, W, SL, S_cur, kv_off, S_kv_tot, HL};
    const int32_t tile = (HL <= 8) ? 8 : 4;
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_ul_qkv_unpack_, choose_blocks((S_cur + tile - 1) / tile, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_ulysses_pack_out_i8(
    aclrtStream stream,
    void *o_bnsd_f16, void *o_tx_i8,
    int32_t W, int32_t SL, int32_t S_cur, int32_t HL) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_ulysses_pack_out_i8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            o_bnsd_f16, o_tx_i8, W, SL, S_cur, HL) == 0;
    }
#endif
    if (!fn_ul_out_pack_) return false;
    struct Args {
        void *o, *tx;
        int64_t W64, SL64, S_cur64, HL64;
    } a = {o_bnsd_f16, o_tx_i8, W, SL, S_cur, HL};
    const int32_t tile = (HL <= 8) ? 8 : 4;
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_ul_out_pack_, choose_blocks(W * (SL / tile), 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool Qimg21AivRuntime::launch_ulysses_unpack_out_i8_q8(
    aclrtStream stream,
    void *o_rx_i8, void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t W, int32_t SL, int32_t HL, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_ulysses_unpack_out_i8_q8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            o_rx_i8, out_f16, out_i8, out_sc_f32, W, SL, HL, flags) == 0;
    }
#endif
    if (!fn_ul_out_unpack_) return false;
    struct Args {
        void *rx, *of16, *oi8, *osc;
        int64_t W64, SL64, HL64, fl;
    } a = {o_rx_i8, out_f16, out_i8, out_sc_f32, W, SL, HL, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_ul_out_unpack_, choose_blocks(SL / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

} // namespace qimg21
