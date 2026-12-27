#include "h3_dec_runtime.h"
#include "h3_dec_kernels_elf.h"
#include "../qwen_tts/cp_cann_symbols.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace h3 {

namespace {
struct BinaryLoadOptionCompat { int32_t type; uint32_t value[4]; };
struct BinaryLoadOptionsCompat { BinaryLoadOptionCompat *options; size_t numOpt; };
constexpr uint32_t kMagicElfVectorCore = 0x41415246U;

inline uint64_t f32_bits(float v) {
    uint32_t u = 0; std::memcpy(&u, &v, 4); return static_cast<uint64_t>(u);
}
inline uint32_t choose_blocks(int32_t work, uint32_t max_b = 48U) {
    return (work <= 0) ? 1U : std::min(static_cast<uint32_t>(work), max_b);
}
std::mutex g_dec_mu;
} // namespace

H3DecRuntime &H3DecRuntime::for_device(int dev_id) {
    static H3DecRuntime insts[16];
    return insts[(dev_id >= 0 && dev_id < 16) ? dev_id : 0];
}

bool H3DecRuntime::ensure_loaded(int dev_id) {
    std::lock_guard<std::mutex> lk(g_dec_mu);
    if (ready_) return true;
    if (attempted_) return false;
    attempted_ = true;

    if (!cp_cann_load_symbols() || !g_cann.aclrtBinaryLoadFromData ||
        !g_cann.aclrtBinaryGetFunction || !g_cann.aclrtLaunchKernelWithHostArgs) {
        return false;
    }

    BinaryLoadOptionCompat opt{};
    opt.type = 2; opt.value[0] = kMagicElfVectorCore;
    BinaryLoadOptionsCompat opts{&opt, 1};

    if (g_cann.aclrtBinaryLoadFromData(H3_DEC_ELF_DATA, H3_DEC_ELF_LEN, &opts, &bin_) != ACL_SUCCESS || !bin_) {
        fprintf(stderr, "[h3_dec dev=%d] aclrtBinaryLoadFromData failed\n", dev_id);
        return false;
    }
    auto load = [&](const char *nm, aclrtFuncHandle &fn) {
        if (g_cann.aclrtBinaryGetFunction(bin_, nm, &fn) != ACL_SUCCESS || !fn) {
            fprintf(stderr, "[h3_dec dev=%d] missing %s\n", dev_id, nm);
            return false;
        }
        return true;
    };
    if (!load("h3_dwd_rmsnorm_q8_f16", fn_dwd_norm_) ||
        !load("h3_dwd_qkv_rope_f16", fn_dwd_qkv_) ||
        !load("h3_dwd_window_gather_f16", fn_dwd_gather_) ||
        !load("h3_dwd_window_scatter_q8_f16", fn_dwd_scatter_) ||
        !load("h3_dwd_scale_res_f16", fn_dwd_res_) ||
        !load("h3_audio_snakebeta_f16", fn_audio_snake_) ||
        !load("h3_audio_edge_pad_f16", fn_audio_pad_) ||
        !load("h3_audio_act1d_f16", fn_audio_act1d_)) {
        return false;
    }
    ready_ = true;
    if (dev_id == 0) fprintf(stderr, "[h3_dec] Loaded 8 decoder AIV kernels (%zu bytes ELF)\n", H3_DEC_ELF_LEN);
    return true;
}

bool H3DecRuntime::launch_dwd_rmsnorm_q8(
    aclrtStream stream,
    void *x_f16, void *delta_f16, void *scale_f16, void *norm_w_f32,
    void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags) const {
    if (!ready_) return false;
    struct Args { void *x, *d, *s, *nw, *of, *oi, *osc; int64_t T64, D64; uint64_t eb; int64_t fl; }
    a = {x_f16, delta_f16, scale_f16, norm_w_f32, out_f16, out_i8, out_sc_f32, T, D, f32_bits(eps), flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_dwd_norm_, choose_blocks((T + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_dwd_qkv_rope(
    aclrtStream stream,
    void *qkv_f16, void *cos_f32, void *sin_f32,
    void *q_out, void *k_out, void *v_out,
    int32_t T_tot, int32_t N_tok, int32_t HL, float eps) const {
    if (!ready_) return false;
    struct Args { void *qkv, *c, *s, *qo, *ko, *vo; int64_t T64, N64, HL64; uint64_t eb; }
    a = {qkv_f16, cos_f32, sin_f32, q_out, k_out, v_out, T_tot, N_tok, HL, f32_bits(eps)};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_dwd_qkv_, choose_blocks(T_tot, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_dwd_window_gather(
    aclrtStream stream,
    void *src_nhd, void *rows_i32, void *dst_bnsd,
    int32_t T_tot, int32_t n_win, int32_t seq_len, int32_t HL) const {
    if (!ready_) return false;
    struct Args { void *s, *r, *d; int64_t T64, nw64, sl64, HL64; }
    a = {src_nhd, rows_i32, dst_bnsd, T_tot, n_win, seq_len, HL};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_dwd_gather_, choose_blocks(n_win * ((seq_len + 31) / 32), 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_dwd_window_scatter_q8(
    aclrtStream stream,
    void *o_win_bnsd, void *o_glob_bnsd, void *w_out_rows_i32,
    void *out_f16, void *out_i8, void *out_sc_f32,
    int32_t N, int32_t N_glob, int32_t N_pad, int32_t w_len, int32_t HL, int64_t flags) const {
    if (!ready_) return false;
    struct Args { void *ow, *og, *wr, *of, *oi, *osc; int64_t N64, Ng64, Np64, wl64, HL64, fl; }
    a = {o_win_bnsd, o_glob_bnsd, w_out_rows_i32, out_f16, out_i8, out_sc_f32, N, N_glob, N_pad, w_len, HL, flags};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_dwd_scatter_, choose_blocks((N_pad + 7) / 8, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_dwd_scale_res(
    aclrtStream stream, void *x_f16, void *delta_f16, void *scale_f16, int32_t T, int32_t D) const {
    if (!ready_) return false;
    struct Args { void *x, *d, *s; int64_t T64, D64; } a = {x_f16, delta_f16, scale_f16, T, D};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_dwd_res_, choose_blocks(T, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_audio_snakebeta(
    aclrtStream stream,
    void *x_f16, void *alpha_f32, void *inv_beta_f32, void *y_f16,
    int32_t B, int32_t C, int32_t L) const {
    if (!ready_) return false;
    struct Args { void *x, *al, *ib, *y; int64_t B64, C64, L64; } a = {x_f16, alpha_f32, inv_beta_f32, y_f16, B, C, L};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_audio_snake_, choose_blocks(B * C * ((L + 8191) / 8192), 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_audio_edge_pad(
    aclrtStream stream,
    void *x_f16, void *y_f16,
    int32_t BC, int32_t L_in, int32_t pad_l, int32_t pad_r) const {
    if (!ready_) return false;
    struct Args { void *x, *y; int64_t BC64, L64, pl64, pr64; } a = {x_f16, y_f16, BC, L_in, pad_l, pad_r};
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_audio_pad_, choose_blocks(BC, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

bool H3DecRuntime::launch_audio_act1d(
    aclrtStream stream,
    void *x_f16, void *alpha_f32, void *inv_beta_f32, void *uf_f32, void *df_f32, void *y_f16,
    int32_t B, int32_t C, int32_t L) const {
    if (!ready_) return false;
    struct Args { void *x, *al, *ib, *uf, *df, *y; int64_t B64, C64, L64; }
    a = {x_f16, alpha_f32, inv_beta_f32, uf_f32, df_f32, y_f16, B, C, L};
    int32_t jobs = B * C * ((L + 2047) / 2048);
    return g_cann.aclrtLaunchKernelWithHostArgs(fn_audio_act1d_, choose_blocks(jobs, 48U), stream, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}

} // namespace h3
