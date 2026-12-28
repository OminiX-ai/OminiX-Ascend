#include "h3_aiv_runtime.h"
#include "h3_aiv_kernels_elf.h"
#include "../qwen_tts/cp_cann_symbols.h"
#ifdef OMINIX_HAS_SHARED_AIV
#include "ominix_aiv.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace h3 {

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

H3AivRuntime &H3AivRuntime::for_device(int dev_id) {
    static H3AivRuntime insts[kDevices];
    static H3AivRuntime invalid;
    return (dev_id >= 0 && dev_id < kDevices) ? insts[dev_id] : invalid;
}

bool H3AivRuntime::ensure_loaded(int dev_id) {
    if (dev_id < 0 || dev_id >= kDevices || this != &for_device(dev_id)) return false;
    std::lock_guard<std::mutex> lock(load_mu_);
    if (ready_) return true;
    if (!cp_cann_load_symbols() || !g_cann.has_custom_aiv()) {
        fprintf(stderr, "[h3_aiv dev=%d] CANN 9.3 AIV launch APIs unavailable\n", dev_id);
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

    aclError err = g_cann.aclrtBinaryLoadFromData(H3_AIV_ELF_DATA, H3_AIV_ELF_LEN, &opts, &bin_);
    if (err != ACL_SUCCESS || !bin_) {
        fprintf(stderr, "[h3_aiv dev=%d] aclrtBinaryLoadFromData failed: %d\n", dev_id, (int)err);
        return false;
    }

    auto load = [&](const char *name, aclrtFuncHandle &fn) -> bool {
        aclError e = g_cann.aclrtBinaryGetFunction(bin_, name, &fn);
        if (e != ACL_SUCCESS || !fn) {
            fprintf(stderr, "[h3_aiv dev=%d] missing kernel %s (err=%d)\n", dev_id, name, (int)e);
            return false;
        }
        return true;
    };

    if (!load("h3_fused_rmsnorm_adaln_q8_f16", fn_rmsnorm_adaln_) ||
        !load("h3_fused_gate_res_f16", fn_gate_res_) ||
        !load("h3_fused_qkv_rope_pack_ulysses_f16", fn_qkv_pack_f16_) ||
        !load("h3_fused_qkv_rope_pack_ulysses_i8", fn_qkv_pack_i8_) ||
        !load("h3_fused_ulysses_unpack_qkv_bnsd_f16", fn_qkv_unpack_bnsd_f16_) ||
        !load("h3_fused_ulysses_unpack_qkv_i8", fn_qkv_unpack_i8_) ||
        !load("h3_fused_ulysses_pack_out_bnsd_f16", fn_out_pack_bnsd_f16_) ||
        !load("h3_fused_ulysses_pack_out_i8", fn_out_pack_i8_) ||
        !load("h3_fused_ulysses_unpack_out_q8_f16", fn_out_unpack_f16_) ||
        !load("h3_fused_ulysses_unpack_out_i8_q8", fn_out_unpack_i8_) ||
        !load("h3_fused_swiglu_q8_f16", fn_swiglu_) ||
        !load("h3_fused_rmsnorm_adaln_q8_bf16", fn_rmsnorm_adaln_bf16_) ||
        !load("h3_fused_gate_res_bf16", fn_gate_res_bf16_) ||
        !load("h3_fused_swiglu_q8_bf16", fn_swiglu_bf16_) ||
        !load("h3_sol_centroids_bnsd_f16", fn_sol_centroids_) ||
        !load("h3_sol_gather_kv_bnsd_f16", fn_sol_gather_) ||
        !load("h3_sol_omit_softmax_lse_f16", fn_sol_lse_) ||
        !load("h3_sol_combine_out_f16", fn_sol_combine_) ||
        !load("h3_sol_route_topk_f16", fn_sol_topk_) ||
        !load("h3_sol_slice_bnsd_f16", fn_sol_slice_) ||
        !load("h3_sol_merge_two_lse_f16", fn_sol_merge_two_) ||
        !load("h3_euler_step_f32", fn_euler_)) {
        g_cann.aclrtBinaryUnLoad(bin_);
        bin_ = nullptr;
        return false;
    }

#ifdef OMINIX_HAS_SHARED_AIV
    shared_aiv_ = ominix_aiv_get_device_handle(dev_id, nullptr);
    if (dev_id == 0) {
        fprintf(stderr, "[h3_aiv] Loaded 22 model AIV kernels (%zu B) + shared ominix-aiv-kernels (%s)\n",
                H3_AIV_ELF_LEN, shared_aiv_ ? "ACTIVE: 10 ops routed" : "fallback");
    }
#else
    if (dev_id == 0) {
        fprintf(stderr, "[h3_aiv] Loaded 22 dav-c220-vec AIV kernels (%zu bytes ELF)\n", H3_AIV_ELF_LEN);
    }
#endif
    // Publish only after every private and optional shared handle is set.
    ready_ = true;
    return true;
}

bool H3AivRuntime::launch_rmsnorm_adaln_q8(
    aclrtStream stream,
    void *x_f16, void *delta_f16, void *norm_w_f16,
    void *shift_f16, void *scale_f16, void *gate_f16,
    void *adaln_idx_i32,
    void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_rmsnorm_adaln_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, delta_f16, norm_w_f16, shift_f16, scale_f16, gate_f16,
            adaln_idx_i32, out_f16, out_i8, out_sc_f32, T, D, eps, flags) == 0;
    }
#endif
    struct Args {
        void *x, *d, *nw, *sh, *sc, *g, *idx, *of16, *oi8, *osc;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } a = {x_f16, delta_f16, norm_w_f16, shift_f16, scale_f16, gate_f16,
           adaln_idx_i32, out_f16, out_i8, out_sc_f32, T, D, f32_bits(eps), flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_rmsnorm_adaln_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_gate_res(
    aclrtStream stream,
    void *x_f16, void *delta_f16, void *gate_f16, void *adaln_idx_i32,
    int32_t T, int32_t D) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_gate_res_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f16, delta_f16, gate_f16, adaln_idx_i32, T, D) == 0;
    }
#endif
    struct Args { void *x, *d, *g, *idx; int64_t T64, D64; } a = {x_f16, delta_f16, gate_f16, adaln_idx_i32, T, D};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_gate_res_, choose_blocks(T, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_qkv_rope_pack_ulysses_f16(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f16, void *k_norm_w_f16,
    void *rope_cos_f32, void *rope_sin_f32, void *tx_f16,
    int32_t SL, int32_t W, int32_t HL, int32_t rot_dim, float eps) const {
    if (!ready_) return false;
    struct Args {
        void *qkv, *qw, *kw, *c, *s, *tx;
        int64_t SL64, W64, HL64, rot64;
        uint64_t eps_bits;
    } a = {qkv_f16, q_norm_w_f16, k_norm_w_f16, rope_cos_f32, rope_sin_f32, tx_f16, SL, W, HL, rot_dim, f32_bits(eps)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_qkv_pack_f16_, choose_blocks(SL, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_qkv_rope_pack_ulysses_i8(
    aclrtStream stream,
    void *qkv_f16, void *q_norm_w_f16, void *k_norm_w_f16,
    void *rope_cos_f32, void *rope_sin_f32, void *tx_i8,
    int32_t SL, int32_t W, int32_t HL, int32_t rot_dim, float eps) const {
    if (!ready_) return false;
    struct Args {
        void *qkv, *qw, *kw, *c, *s, *tx;
        int64_t SL64, W64, HL64, rot64;
        uint64_t eps_bits;
    } a = {qkv_f16, q_norm_w_f16, k_norm_w_f16, rope_cos_f32, rope_sin_f32, tx_i8, SL, W, HL, rot_dim, f32_bits(eps)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_qkv_pack_i8_, choose_blocks(SL / 2, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_unpack_qkv_bnsd_f16(
    aclrtStream stream,
    void *rx_f16, void *q_bnsd, void *k_bnsd, void *v_bnsd,
    int32_t W, int32_t SL, int32_t S_real, int32_t HL) const {
    if (!ready_) return false;
    struct Args { void *rx, *q, *k, *v; int64_t W64, SL64, Sr64, HL64; } a = {rx_f16, q_bnsd, k_bnsd, v_bnsd, W, SL, S_real, HL};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_qkv_unpack_bnsd_f16_, choose_blocks(S_real, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_unpack_qkv_i8(
    aclrtStream stream,
    void *rx_i8, void *q_bnsd, void *k_bnsd, void *v_bnsd,
    int32_t W, int32_t SL, int32_t S_real, int32_t HL) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_ulysses_unpack_qkv_i8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            rx_i8, q_bnsd, k_bnsd, v_bnsd, W, SL, S_real, 0, S_real, HL) == 0;
    }
#endif
    struct Args { void *rx, *q, *k, *v; int64_t W64, SL64, Sr64, HL64; } a = {rx_i8, q_bnsd, k_bnsd, v_bnsd, W, SL, S_real, HL};
    int32_t jobs = (S_real + 7) / 8;
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_qkv_unpack_i8_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_pack_out_bnsd_f16(
    aclrtStream stream,
    void *o_bnsd_f16, void *o_tx_f16,
    int32_t W, int32_t SL, int32_t S_real, int32_t HL) const {
    if (!ready_) return false;
    struct Args { void *in, *out; int64_t W64, SL64, Sr64, HL64; } a = {o_bnsd_f16, o_tx_f16, W, SL, S_real, HL};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_out_pack_bnsd_f16_, choose_blocks(W * SL, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_pack_out_i8(
    aclrtStream stream,
    void *o_bnsd_f16, void *o_tx_i8,
    int32_t W, int32_t SL, int32_t S_real, int32_t HL) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_ulysses_pack_out_i8(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            o_bnsd_f16, o_tx_i8, W, SL, S_real, HL) == 0;
    }
#endif
    struct Args { void *in, *out; int64_t W64, SL64, Sr64, HL64; } a = {o_bnsd_f16, o_tx_i8, W, SL, S_real, HL};
    int32_t jobs = W * (SL / 8);
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_out_pack_i8_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_unpack_out_q8_f16(
    aclrtStream stream,
    void *o_rx_f16, void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t W, int32_t SL, int32_t HL, int64_t flags) const {
    if (!ready_) return false;
    struct Args { void *rx, *of16, *oi8, *osc; int64_t W64, SL64, HL64, flags; } a = {o_rx_f16, out_f16, out_i8, out_sc_f32, W, SL, HL, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_out_unpack_f16_, choose_blocks((SL + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_ulysses_unpack_out_i8_q8(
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
    struct Args { void *rx, *of16, *oi8, *osc; int64_t W64, SL64, HL64, flags; } a = {o_rx_i8, out_f16, out_i8, out_sc_f32, W, SL, HL, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_out_unpack_i8_, choose_blocks(SL / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_swiglu_q8(
    aclrtStream stream,
    void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t N, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_swiglu_quant_i8_f16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, N, flags) == 0;
    }
#endif
    struct Args { void *gu, *yf16, *yi8, *ysc; int64_t T64, N64, flags; } a = {gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, N, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_swiglu_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_centroids_bnsd(
    aclrtStream stream,
    void *x_bnsd_f16, void *c_bnsd_f16,
    int32_t S, int32_t start, int32_t blk_sz, int32_t nb, int32_t HL) const {
    if (!ready_) return false;
    struct Args { void *x, *c; int64_t S64, st64, bs64, nb64, HL64; } a = {x_bnsd_f16, c_bnsd_f16, S, start, blk_sz, nb, HL};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_centroids_, choose_blocks(HL * nb, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_gather_kv_bnsd(
    aclrtStream stream,
    void *k_bnsd, void *v_bnsd, void *kc_bnsd, void *vc_bnsd,
    void *top_idx_i32, void *omit_idx_i32, void *log_lens_f32,
    void *k_exact, void *v_exact, void *kc_omit, void *vc_omit, void *ll_omit,
    int32_t S, int32_t HL, int32_t C, int32_t k_top, int32_t n_omit, int32_t n_omit_pad, int32_t nb_k) const {
    if (!ready_) return false;
    struct Args {
        void *k, *v, *kc, *vc, *ti, *oi, *ll, *ke, *ve, *kco, *vco, *llo;
        int64_t S64, HL64, C64, kt64, no64, nop64, nbk64;
    } a = {k_bnsd, v_bnsd, kc_bnsd, vc_bnsd, top_idx_i32, omit_idx_i32, log_lens_f32,
           k_exact, v_exact, kc_omit, vc_omit, ll_omit, S, HL, C, k_top, n_omit, n_omit_pad, nb_k};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_gather_, choose_blocks(HL * C, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_omit_softmax_lse(
    aclrtStream stream,
    void *s_omit_f16, void *ll_omit_f32, void *lse_ex_f32,
    void *p_om_f16, void *w_ex_f32,
    int32_t total_hc, int32_t bq, int32_t bq_stride, int32_t n_omit_pad,
    float scale, float lse_scale) const {
    if (!ready_) return false;
    struct Args {
        void *s, *ll, *lse, *p, *wex;
        int64_t thc64, bq64, bqs64, nop64;
        uint64_t sc_bits, ls_bits;
    } a = {s_omit_f16, ll_omit_f32, lse_ex_f32, p_om_f16, w_ex_f32,
           total_hc, bq, bq_stride, n_omit_pad, f32_bits(scale), f32_bits(lse_scale)};
    int32_t jobs = total_hc * ((bq + 7) / 8);
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_lse_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_combine_out(
    aclrtStream stream,
    void *o_ex_f16, void *o_om_f16, void *w_ex_f32, void *o_bnsd_f16,
    int32_t HL, int32_t C, int32_t bq, int32_t bq_stride, int32_t start_tok, int32_t S_real) const {
    if (!ready_) return false;
    struct Args {
        void *oex, *oom, *wex, *dst;
        int64_t HL64, C64, bq64, bqs64, st64, Sr64;
    } a = {o_ex_f16, o_om_f16, w_ex_f32, o_bnsd_f16, HL, C, bq, bq_stride, start_tok, S_real};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_combine_, choose_blocks(HL * C, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_route_topk(
    aclrtStream stream,
    void *route_f16, void *boost_f32, void *top_idx_i32, void *omit_idx_i32,
    int32_t HL, int32_t nb_q, int32_t nb_k, int32_t nb_k_pad, int32_t k_top, int32_t n_omit,
    float scale) const {
    if (!ready_) return false;
    struct Args {
        void *r, *bo, *ti, *oi;
        int64_t HL64, nbq64, nbk64, nbkp64, kt64, no64;
        uint64_t sc_bits;
    } a = {route_f16, boost_f32, top_idx_i32, omit_idx_i32,
           HL, nb_q, nb_k, nb_k_pad, k_top, n_omit, f32_bits(scale)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_topk_, choose_blocks(HL * nb_q, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_slice_bnsd(
    aclrtStream stream,
    void *src_bnsd, void *dst_bnsd,
    int32_t HL, int32_t S_src, int32_t src_off, int32_t S_dst, int32_t dst_off,
    int32_t len, int32_t fill_len) const {
    if (!ready_) return false;
    struct Args {
        void *s, *d;
        int64_t HL64, Ss64, so64, Sd64, do64, len64, fill64;
    } a = {src_bnsd, dst_bnsd, HL, S_src, src_off, S_dst, dst_off, len, fill_len};
    int32_t jobs = HL * ((fill_len + 63) / 64);
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_slice_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_sol_merge_two_lse(
    aclrtStream stream,
    void *q_chunk, void *kc_bnsd, void *vc_bnsd,
    void *o_ex, void *lse_ex, void *o_om, void *lse_om, void *o_bnsd,
    int32_t HL, int32_t C, int32_t bq, int32_t start_tok, int32_t S_real,
    int32_t nb_k_pad, int32_t tail_blk, bool has_omit_full,
    float scale, float log_tail) const {
    if (!ready_) return false;
    struct Args {
        void *q, *kc, *vc, *oex, *lex, *oom, *lom, *dst;
        int64_t HL64, C64, bq64, st64, Sr64, nbkp64, tblk64, hom64;
        uint64_t sc_b, lt_b;
    } a = {q_chunk, kc_bnsd, vc_bnsd, o_ex, lse_ex, o_om, lse_om, o_bnsd,
           HL, C, bq, start_tok, S_real, nb_k_pad, tail_blk, has_omit_full ? 1LL : 0LL,
           f32_bits(scale), f32_bits(log_tail)};
    int32_t jobs = HL * C * ((bq + 15) / 16);
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_sol_merge_two_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_euler_step_f32(
    aclrtStream stream, void *x_f32, void *v_f32, int64_t N, float coeff_v) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_euler_step_f32(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_f32, v_f32, N, coeff_v) == 0;
    }
#endif
    struct Args { void *x, *v; int64_t N64; uint64_t cv_bits; } a = {x_f32, v_f32, N, f32_bits(coeff_v)};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_euler_, 48U, stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_rmsnorm_adaln_q8_bf16(
    aclrtStream stream,
    void *x_bf16, void *delta_bf16, void *norm_w_bf16,
    void *shift_bf16, void *scale_bf16, void *gate_bf16,
    void *adaln_idx_i32, void *out_bf16, void *out_i8, void *out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_rmsnorm_adaln_quant_i8_bf16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_bf16, delta_bf16, norm_w_bf16, shift_bf16, scale_bf16, gate_bf16,
            adaln_idx_i32, out_bf16, out_i8, out_sc_f32, T, D, eps, flags) == 0;
    }
#endif
    struct Args { void *x,*d,*nw,*sh,*sc,*gt,*idx,*obf,*oi8,*osc; int64_t T64,D64; uint64_t eb; int64_t fl; }
    a = {x_bf16, delta_bf16, norm_w_bf16, shift_bf16, scale_bf16, gate_bf16, adaln_idx_i32, out_bf16, out_i8, out_sc_f32, T, D, f32_bits(eps), flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_rmsnorm_adaln_bf16_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_gate_res_bf16(
    aclrtStream stream,
    void *x_bf16, void *delta_bf16, void *gate_bf16, void *adaln_idx_i32,
    int32_t T, int32_t D) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_gate_res_bf16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            x_bf16, delta_bf16, gate_bf16, adaln_idx_i32, T, D) == 0;
    }
#endif
    struct Args { void *x,*d,*g,*idx; int64_t T64,D64; } a = {x_bf16, delta_bf16, gate_bf16, adaln_idx_i32, T, D};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_gate_res_bf16_, choose_blocks(T, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3AivRuntime::launch_swiglu_q8_bf16(
    aclrtStream stream,
    void *gate_up_bf16, void *y_bf16_out, void *y_i8_out, void *y_sc_f32_out,
    int32_t T, int32_t N, int64_t flags) const {
    if (!ready_) return false;
#ifdef OMINIX_HAS_SHARED_AIV
    if (shared_aiv_) {
        return ominix_aiv_swiglu_quant_i8_bf16(
            static_cast<const ominix_aiv_handle_t*>(shared_aiv_), stream,
            gate_up_bf16, y_bf16_out, y_i8_out, y_sc_f32_out, T, N, 0.0f, flags) == 0;
    }
#endif
    struct Args { void *gu,*ybf,*yi8,*ysc; int64_t T64,N64,fl; } a = {gate_up_bf16, y_bf16_out, y_i8_out, y_sc_f32_out, T, N, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(
        fn_swiglu_bf16_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

} // namespace h3
