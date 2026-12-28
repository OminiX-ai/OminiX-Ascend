#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <atomic>
#include <mutex>

namespace qimg21 {

enum AdaLnFlags : int64_t {
    ADALN_ADD_GATED_RES = 1LL << 0,
    ADALN_DUAL_MOD      = 1LL << 1,
    ADALN_EMIT_F16      = 1LL << 2,
    ADALN_EMIT_I8       = 1LL << 3,
    ADALN_RES_ONLY      = 1LL << 4,
};

enum RmsQuantFlags : int64_t {
    RQ_ADD_RESIDUAL = 1LL << 0,
    RQ_DO_RMSNORM   = 1LL << 1,
    RQ_EMIT_F16     = 1LL << 2,
    RQ_EMIT_I8      = 1LL << 3,
};

class Qimg21AivRuntime {
public:
    static Qimg21AivRuntime &instance();
    static Qimg21AivRuntime &for_device(int dev_id);
    bool ensure_loaded(int dev_id = -1);
    bool is_ready() const { return ready_; }

    bool launch_weight_quant_bf16_i8(
        aclrtStream stream, void *src, void *dst, void *scales,
        int64_t rows, int64_t cols, int64_t stride) const;

    bool launch_adaln_quant_i8_f16(
        aclrtStream stream,
        void *h_f16, void *delta_f16, void *scale_p1_f32, void *gate_tanh_f32,
        void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t T, int32_t D, int32_t L_txt, float eps, int64_t flags) const;

    bool launch_qk_norm_rope3d_f16(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
        void *rope_cos128, void *rope_sin128,
        void *q_out_f16, void *k_out_f16, void *v_out_f16,
        int32_t S, int32_t kv_offset, int32_t n_heads, int32_t n_kv,
        float eps, bool split_half = false) const;

    bool launch_swiglu_quant_i8_f16(
        aclrtStream stream,
        void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t inter, int64_t flags) const;

    bool launch_vae_rmsnorm_silu_f16(
        aclrtStream stream,
        void *x_f16, void *gamma_scaled_f32, void *y_f16,
        int32_t C, int32_t HW, bool do_silu) const;

    bool launch_vae_nearest2x_f16(
        aclrtStream stream, void *x_f16, void *y_f16,
        int32_t C, int32_t H, int32_t W) const;

    bool launch_vae_dupup_add_f16(
        aclrtStream stream, void *x_in_f16, void *y_io_f16,
        int32_t in_c, int32_t out_c, int32_t H, int32_t W) const;

    bool launch_rmsnorm_quant_i8_f16(
        aclrtStream stream,
        void *x_f16, void *res_f16, void *gamma_f32,
        void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t T, int32_t D, float eps, int64_t flags) const;

    bool launch_euler_step_f16(
        aclrtStream stream, void *lat_f32, void *pred_f16, void *lat_f16_out,
        int64_t N, float dt);

    bool launch_qkv_rope_pack_ulysses_i8(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
        void *rope_cos128, void *rope_sin128, void *tx_i8,
        int32_t SL, int32_t rope_off, int32_t S_rope_max, int32_t W, int32_t HL, float eps) const;

    bool launch_ulysses_unpack_qkv_i8(
        aclrtStream stream,
        void *rx_i8, void *q_bnsd_f16, void *k_bnsd_f16, void *v_bnsd_f16,
        int32_t W, int32_t SL, int32_t S_cur, int32_t kv_off, int32_t S_kv_tot, int32_t HL) const;

    bool launch_ulysses_pack_out_i8(
        aclrtStream stream,
        void *o_bnsd_f16, void *o_tx_i8,
        int32_t W, int32_t SL, int32_t S_cur, int32_t HL) const;

    bool launch_ulysses_unpack_out_i8_q8(
        aclrtStream stream,
        void *o_rx_i8, void *out_f16, void *out_i8, void *out_sc_f32,
        int32_t W, int32_t SL, int32_t HL, int64_t flags) const;

private:
    Qimg21AivRuntime() = default;
    static constexpr int kDevices = 8;
    std::mutex load_mu_;
    std::atomic<bool> ready_{false};
    void *shared_aiv_ = nullptr;
    aclrtBinHandle bin_ = nullptr;
    aclrtFuncHandle fn_weights_ = nullptr;
    aclrtFuncHandle fn_adaln_ = nullptr;
    aclrtFuncHandle fn_qk_rope_ = nullptr;
    aclrtFuncHandle fn_swiglu_ = nullptr;
    aclrtFuncHandle fn_vae_norm_ = nullptr;
    aclrtFuncHandle fn_vae_up2x_ = nullptr;
    aclrtFuncHandle fn_vae_dupup_ = nullptr;
    aclrtFuncHandle fn_rmsnorm_ = nullptr;
    aclrtFuncHandle fn_euler_step_ = nullptr;
    aclrtFuncHandle fn_ul_qkv_pack_ = nullptr;
    aclrtFuncHandle fn_ul_qkv_unpack_ = nullptr;
    aclrtFuncHandle fn_ul_out_pack_ = nullptr;
    aclrtFuncHandle fn_ul_out_unpack_ = nullptr;
};

} // namespace qimg21
