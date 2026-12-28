#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <atomic>
#include <mutex>

namespace h3 {

enum H3DwdNormFlags : int64_t {
    DWD_NORM_DO_SCALE_RES = 1LL << 0,
    DWD_NORM_EMIT_F16     = 1LL << 1,
    DWD_NORM_EMIT_I8      = 1LL << 2,
};

enum H3DwdScatterFlags : int64_t {
    DWD_SCAT_EMIT_I8  = 1LL << 0,
    DWD_SCAT_EMIT_F16 = 1LL << 1,
};

class H3DecRuntime {
public:
    static H3DecRuntime &for_device(int dev_id);
    bool ensure_loaded(int dev_id);
    bool is_ready() const { return ready_; }

    bool launch_dwd_rmsnorm_q8(
        aclrtStream stream,
        void *x_f16, void *delta_f16, void *scale_f16, void *norm_w_f32,
        void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t T, int32_t D, float eps, int64_t flags) const;

    bool launch_dwd_qkv_rope(
        aclrtStream stream,
        void *qkv_f16, void *cos_f32, void *sin_f32,
        void *q_out, void *k_out, void *v_out,
        int32_t T_tot, int32_t N_tok, int32_t HL, float eps) const;

    bool launch_dwd_window_gather(
        aclrtStream stream,
        void *src_nhd, void *rows_i32, void *dst_bnsd,
        int32_t T_tot, int32_t n_win, int32_t seq_len, int32_t HL) const;

    bool launch_dwd_window_scatter_q8(
        aclrtStream stream,
        void *o_win_bnsd, void *o_glob_bnsd, void *w_out_rows_i32,
        void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t N, int32_t N_glob, int32_t N_pad, int32_t w_len, int32_t HL, int64_t flags) const;

    bool launch_dwd_scale_res(
        aclrtStream stream,
        void *x_f16, void *delta_f16, void *scale_f16, int32_t T, int32_t D) const;

    bool launch_text_split_k(aclrtStream stream, void *src, void *dst,
                             int32_t rows, int32_t width, int32_t ranks) const;
    bool launch_text_weight_kn(aclrtStream stream, void *src, void *mapping, void *order,
                               void *dst, int32_t rows, int32_t cols) const;

    bool launch_fold(aclrtStream stream, void *src, void *a, void *b, void *dst,
                     int32_t rows, int32_t cols) const;
    bool launch_quant(aclrtStream stream, void *src, void *dst, void *scales,
                      int32_t rows, int32_t cols, int32_t dtype) const;
    bool launch_pack(aclrtStream stream, void *src, void *order, void *dst,
                     int32_t rows, int32_t cols, int32_t pitch) const;

    bool launch_dwd_pixels(aclrtStream stream, void *proj, void *lookup, void *out,
                           int32_t rows, int32_t frames) const;

    bool launch_dwd_expand_mask(aclrtStream stream, void *keys, void *out,
                                int32_t batches, int32_t repeats, int32_t width) const;

    bool launch_audio_snakebeta(
        aclrtStream stream,
        void *x_f16, void *alpha_f32, void *inv_beta_f32, void *y_f16,
        int32_t B, int32_t C, int32_t L) const;

    bool launch_audio_edge_pad(
        aclrtStream stream,
        void *x_f16, void *y_f16,
        int32_t BC, int32_t L_in, int32_t pad_l, int32_t pad_r) const;

    bool launch_audio_act1d(
        aclrtStream stream,
        void *x_f16, void *alpha_f32, void *inv_beta_f32, void *uf_f32, void *df_f32, void *y_f16,
        int32_t B, int32_t C, int32_t L) const;

private:
    H3DecRuntime() = default;
    static constexpr int kDevices = 16;
    std::mutex load_mu_;
    std::atomic<bool> ready_{false};
    aclrtBinHandle  bin_ = nullptr;
    aclrtFuncHandle fn_dwd_norm_ = nullptr;
    aclrtFuncHandle fn_dwd_qkv_ = nullptr;
    aclrtFuncHandle fn_dwd_gather_ = nullptr;
    aclrtFuncHandle fn_dwd_scatter_ = nullptr;
    aclrtFuncHandle fn_dwd_res_ = nullptr;
    aclrtFuncHandle fn_fold_ = nullptr;
    aclrtFuncHandle fn_quant_ = nullptr;
    aclrtFuncHandle fn_pack_ = nullptr;
    aclrtFuncHandle fn_text_split_ = nullptr;
    aclrtFuncHandle fn_text_weight_ = nullptr;
    aclrtFuncHandle fn_dwd_pixels_ = nullptr;
    aclrtFuncHandle fn_dwd_expand_mask_ = nullptr;
    aclrtFuncHandle fn_audio_snake_ = nullptr;
    aclrtFuncHandle fn_audio_pad_ = nullptr;
    aclrtFuncHandle fn_audio_act1d_ = nullptr;
};

} // namespace h3
