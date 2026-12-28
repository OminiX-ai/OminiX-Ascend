#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <atomic>
#include <mutex>

namespace h3 {

enum H3NormFlags : int64_t {
    H3_NORM_DO_GATE_RES = 1LL << 0,
    H3_NORM_EMIT_F16    = 1LL << 1,
    H3_NORM_EMIT_I8     = 1LL << 2,
    H3_NORM_NO_ADALN    = 1LL << 3,
};

enum H3QuantFlags : int64_t {
    H3_Q_EMIT_I8  = 1LL << 0,
    H3_Q_EMIT_F16 = 1LL << 1,
};

class H3AivRuntime {
public:
    static H3AivRuntime &for_device(int dev_id);
    bool ensure_loaded(int dev_id);
    bool is_ready() const { return ready_; }

    bool launch_rmsnorm_adaln_q8(
        aclrtStream stream,
        void *x_f16, void *delta_f16, void *norm_w_f16,
        void *shift_f16, void *scale_f16, void *gate_f16,
        void *adaln_idx_i32,
        void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t T, int32_t D, float eps, int64_t flags) const;

    bool launch_gate_res(
        aclrtStream stream,
        void *x_f16, void *delta_f16, void *gate_f16, void *adaln_idx_i32,
        int32_t T, int32_t D) const;

    bool launch_qkv_rope_pack_ulysses_f16(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f16, void *k_norm_w_f16,
        void *rope_cos_f32, void *rope_sin_f32, void *tx_f16,
        int32_t SL, int32_t W, int32_t HL, int32_t rot_dim, float eps) const;

    bool launch_qkv_rope_pack_ulysses_i8(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f16, void *k_norm_w_f16,
        void *rope_cos_f32, void *rope_sin_f32, void *tx_i8,
        int32_t SL, int32_t W, int32_t HL, int32_t rot_dim, float eps) const;

    bool launch_ulysses_unpack_qkv_bnsd_f16(
        aclrtStream stream,
        void *rx_f16, void *q_bnsd, void *k_bnsd, void *v_bnsd,
        int32_t W, int32_t SL, int32_t S_real, int32_t HL) const;

    bool launch_ulysses_unpack_qkv_i8(
        aclrtStream stream,
        void *rx_i8, void *q_bnsd, void *k_bnsd, void *v_bnsd,
        int32_t W, int32_t SL, int32_t S_real, int32_t HL) const;

    bool launch_ulysses_pack_out_bnsd_f16(
        aclrtStream stream,
        void *o_bnsd_f16, void *o_tx_f16,
        int32_t W, int32_t SL, int32_t S_real, int32_t HL) const;

    bool launch_ulysses_pack_out_i8(
        aclrtStream stream,
        void *o_bnsd_f16, void *o_tx_i8,
        int32_t W, int32_t SL, int32_t S_real, int32_t HL) const;

    bool launch_ulysses_unpack_out_q8_f16(
        aclrtStream stream,
        void *o_rx_f16, void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t W, int32_t SL, int32_t HL, int64_t flags) const;

    bool launch_ulysses_unpack_out_i8_q8(
        aclrtStream stream,
        void *o_rx_i8, void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t W, int32_t SL, int32_t HL, int64_t flags) const;

    bool launch_swiglu_q8(
        aclrtStream stream,
        void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t N, int64_t flags) const;

    bool launch_sol_centroids_bnsd(
        aclrtStream stream,
        void *x_bnsd_f16, void *c_bnsd_f16,
        int32_t S, int32_t start, int32_t blk_sz, int32_t nb, int32_t HL) const;

    bool launch_sol_gather_kv_bnsd(
        aclrtStream stream,
        void *k_bnsd, void *v_bnsd, void *kc_bnsd, void *vc_bnsd,
        void *top_idx_i32, void *omit_idx_i32, void *log_lens_f32,
        void *k_exact, void *v_exact, void *kc_omit, void *vc_omit, void *ll_omit,
        int32_t S, int32_t HL, int32_t C, int32_t k_top, int32_t n_omit, int32_t n_omit_pad, int32_t nb_k) const;

    bool launch_sol_omit_softmax_lse(
        aclrtStream stream,
        void *s_omit_f16, void *ll_omit_f32, void *lse_ex_f32,
        void *p_om_f16, void *w_ex_f32,
        int32_t total_hc, int32_t bq, int32_t bq_stride, int32_t n_omit_pad,
        float scale, float lse_scale = 1.0f) const;

    bool launch_sol_combine_out(
        aclrtStream stream,
        void *o_ex_f16, void *o_om_f16, void *w_ex_f32, void *o_bnsd_f16,
        int32_t HL, int32_t C, int32_t bq, int32_t bq_stride, int32_t start_tok, int32_t S_real) const;

    bool launch_sol_route_topk(
        aclrtStream stream,
        void *route_f16, void *boost_f32, void *top_idx_i32, void *omit_idx_i32,
        int32_t HL, int32_t nb_q, int32_t nb_k, int32_t nb_k_pad, int32_t k_top, int32_t n_omit,
        float scale) const;

    bool launch_sol_slice_bnsd(
        aclrtStream stream,
        void *src_bnsd, void *dst_bnsd,
        int32_t HL, int32_t S_src, int32_t src_off, int32_t S_dst, int32_t dst_off,
        int32_t len, int32_t fill_len) const;

    bool launch_sol_merge_two_lse(
        aclrtStream stream,
        void *q_chunk, void *kc_bnsd, void *vc_bnsd,
        void *o_ex, void *lse_ex, void *o_om, void *lse_om, void *o_bnsd,
        int32_t HL, int32_t C, int32_t bq, int32_t start_tok, int32_t S_real,
        int32_t nb_k_pad, int32_t tail_blk, bool has_omit_full,
        float scale, float log_tail) const;

    bool launch_rmsnorm_adaln_q8_bf16(
        aclrtStream stream,
        void *x_bf16, void *delta_bf16, void *norm_w_bf16,
        void *shift_bf16, void *scale_bf16, void *gate_bf16,
        void *adaln_idx_i32, void *out_bf16, void *out_i8, void *out_sc_f32,
        int32_t T, int32_t D, float eps, int64_t flags) const;

    bool launch_gate_res_bf16(
        aclrtStream stream,
        void *x_bf16, void *delta_bf16, void *gate_bf16, void *adaln_idx_i32,
        int32_t T, int32_t D) const;

    bool launch_swiglu_q8_bf16(
        aclrtStream stream,
        void *gate_up_bf16, void *y_bf16_out, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t N, int64_t flags) const;

    bool launch_euler_step_f32(
        aclrtStream stream, void *x_f32, void *v_f32, int64_t N, float coeff_v) const;

private:
    H3AivRuntime() = default;
    static constexpr int kDevices = 16;
    std::mutex load_mu_;
    std::atomic<bool> ready_{false};
    void *shared_aiv_ = nullptr;
    aclrtBinHandle  bin_ = nullptr;
    aclrtFuncHandle fn_rmsnorm_adaln_ = nullptr;
    aclrtFuncHandle fn_gate_res_ = nullptr;
    aclrtFuncHandle fn_qkv_pack_f16_ = nullptr;
    aclrtFuncHandle fn_qkv_pack_i8_ = nullptr;
    aclrtFuncHandle fn_qkv_unpack_bnsd_f16_ = nullptr;
    aclrtFuncHandle fn_qkv_unpack_i8_ = nullptr;
    aclrtFuncHandle fn_out_pack_bnsd_f16_ = nullptr;
    aclrtFuncHandle fn_out_pack_i8_ = nullptr;
    aclrtFuncHandle fn_out_unpack_f16_ = nullptr;
    aclrtFuncHandle fn_out_unpack_i8_ = nullptr;
    aclrtFuncHandle fn_swiglu_ = nullptr;
    aclrtFuncHandle fn_sol_centroids_ = nullptr;
    aclrtFuncHandle fn_sol_gather_ = nullptr;
    aclrtFuncHandle fn_sol_lse_ = nullptr;
    aclrtFuncHandle fn_sol_combine_ = nullptr;
    aclrtFuncHandle fn_sol_topk_ = nullptr;
    aclrtFuncHandle fn_sol_slice_ = nullptr;
    aclrtFuncHandle fn_sol_merge_two_ = nullptr;
    aclrtFuncHandle fn_rmsnorm_adaln_bf16_ = nullptr;
    aclrtFuncHandle fn_gate_res_bf16_ = nullptr;
    aclrtFuncHandle fn_swiglu_bf16_ = nullptr;
    aclrtFuncHandle fn_euler_ = nullptr;
};

} // namespace h3
