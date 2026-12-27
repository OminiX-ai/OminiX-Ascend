#pragma once
#include "safetensors_loader.h"
#include "weight_load_barrier.h"
#include "qimg21_aiv_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <string>
#include <vector>

namespace qimg21 {

class QwenImage21DiT {
public:
    ~QwenImage21DiT() { release(); }

    bool init(const std::string &model_dir, bool baseline_mode, aclrtStream stream, void *&ws, size_t &ws_cap,
              int dev_id = 0, int tp_rank = 0, int tp_world = 1, HcclComm hccl_comm = nullptr,
              int sp_rank = 0, int sp_world = 1, WeightLoadBarrier *load_barrier = nullptr);
    void release();

    // Precompute text projection + 3D RoPE + block-causal mask for (L_txt, lat_H, lat_W).
    // Must be called once per image before the denoising loop!
    bool prepare_generation(void *txt_hidden_f16_dev, int L_txt, int lat_H, int lat_W);

    // Run 1 denoising step:
    //   latents_f16_dev [H*W, 64] F16 -> noise_pred_f16_dev [H*W, 64] F16
    //   In SP mode (sp_world > 1):
    //     step_idx == 0: latents_f16_dev is full [S_img, 64], noise_pred_f16_dev is local [SL_img, 64]
    //     step_idx >= 1: both latents_f16_dev and noise_pred_f16_dev are local [SL_img, 64] (1 AclGraph!)
    bool prepare_sigmas(const std::vector<float> &sigmas);
    bool forward_step(void *latents_f16_dev, float sigma, int step_idx, void *noise_pred_f16_dev);
    bool forward_step_async(void *latents_f16_dev, int step_idx, void *noise_pred_f16_dev);

    bool is_baseline() const { return baseline_; }
    int  sp_world() const { return sp_world_; }
    int  sp_rank() const { return sp_rank_; }
    int  sp_sl_img() const { return SL_img_; }

private:
    static constexpr int N_LAYERS_ = 32;
    static constexpr int D_        = 4096;
    static constexpr int N_HEADS_  = 32;
    static constexpr int HD_       = 128;
    static constexpr int INTER_    = 12288;
    static constexpr int IN_CH_    = 64;
    static constexpr float EPS_    = 1.0e-6f;

    struct OptLayer {
        void *norm_q_w = nullptr; // [128] F32
        void *norm_k_w = nullptr; // [128] F32
        qwen_cann::W8A8Weight qkv; // [4096, 12288]
        qwen_cann::W8A8Weight o;   // [4096, 4096]
        qwen_cann::W8A8Weight gu;  // [4096, 24576]
        qwen_cann::W8A8Weight dn;  // [12288, 4096]
    };

    struct BaseLayer {
        void *norm_q_w = nullptr;  // [128] F32
        void *norm_k_w = nullptr;  // [128] F32
        void *to_q_t = nullptr;    // [4096, 4096] F16 (transposed [K, N])
        void *to_k_t = nullptr;
        void *to_v_t = nullptr;
        void *to_o_t = nullptr;
        void *gate_t = nullptr;    // [4096, 12288] F16
        void *proj_t = nullptr;    // [4096, 12288] F16
        void *out_t  = nullptr;    // [12288, 4096] F16
    };

    bool baseline_ = false;
    bool ready_ = false;
    int dev_id_ = 0;
    int tp_rank_ = 0;
    int tp_world_ = 1;
    int sp_rank_ = 0;
    int sp_world_ = 1;
    int hl_ = N_HEADS_;
    int SL0_ = 0;
    int SL_img_ = 0;
    int n_heads_l_ = N_HEADS_;
    int d_l_ = D_;
    int inter_l_ = INTER_;
    HcclComm hccl_comm_ = nullptr;
    aclrtStream stream_ = nullptr;
    void **ws_ptr_ = nullptr;
    size_t *ws_cap_ptr_ = nullptr;

    // Shared projections (F16 [K, N] on NPU for small/shared ops)
    void *img_in_t_ = nullptr;      // [64, 4096] F16
    void *proj_out_t_ = nullptr;    // [4096, 64] F16
    void *txt_norm_w_ = nullptr;    // [4096] F32 = (weight + 1.0f)!
    void *txt_in1_t_ = nullptr;     // [4096, 4096] F16
    void *txt_in2_t_ = nullptr;     // [4096, 4096] F16
    void *t_lin1_t_ = nullptr;      // [256, 4096] F16
    void *t_lin2_t_ = nullptr;      // [4096, 4096] F16
    void *mod_w_t_ = nullptr;       // [4096, 16384] F16
    void *norm_out_w_t_ = nullptr;  // [4096, 4096] F16

    std::vector<OptLayer>  opt_layers_;
    std::vector<BaseLayer> base_layers_;

    // Persistent Prefix KV Cache for optimized mode: [N_LAYERS_][S_tot, 4096] F16
    // Slots [0..L_txt-1] = cached text KV, slots [L_txt..S_tot-1] = overwritten each step with img KV!
    std::vector<void *> k_cache_dev_;
    std::vector<void *> v_cache_dev_;
    size_t kv_cache_cap_ = 0;

    // Active geometry
    int L_txt_ = 0;
    // The projected text changes for every prompt. Position tables and
    // the block mask depend only on (L_txt_, lat_H_, lat_W_).
    bool layout_ready_ = false;
    int lat_H_ = 0;
    int lat_W_ = 0;
    int S_img_ = 0;
    int S_tot_ = 0;

    // Modulation buffers on NPU (updated once per step, < 0.3ms!)
    void *t_emb256_dev_ = nullptr;  // [2, 256] F16
    void *temb_dev_ = nullptr;      // [2, 4096] F16
    void *temb_silu_dev_ = nullptr; // [2, 4096] F16
    void *mod_raw_dev_ = nullptr;   // [2, 16384] F16
    void *nout_raw_dev_ = nullptr;  // [2, 4096] F16
    void *mod_s1_p1_dev_ = nullptr; // [2, 4096] F32 (row0=t_cur, row1=t=0)
    void *mod_g1_th_dev_ = nullptr; // [2, 4096] F32
    void *mod_s2_p1_dev_ = nullptr; // [2, 4096] F32
    void *mod_g2_th_dev_ = nullptr; // [2, 4096] F32
    void *mod_no_p1_dev_ = nullptr; // [2, 4096] F32
    void *mod_tbl_s1_ = nullptr, *mod_tbl_g1_ = nullptr, *mod_tbl_s2_ = nullptr, *mod_tbl_g2_ = nullptr, *mod_tbl_no_ = nullptr;
    int   mod_tbl_steps_ = 0;
    // F16 copies of modulation vectors for baseline eager ops
    void *mod_s1_f16_dev_ = nullptr;
    void *mod_g1_f16_dev_ = nullptr;
    void *mod_s2_f16_dev_ = nullptr;
    void *mod_g2_f16_dev_ = nullptr;
    void *mod_no_f16_dev_ = nullptr;

    // Sequence scratch buffers (allocated for current S_tot_)
    void *txt_proj_dev_ = nullptr;  // [L_txt, 4096] F16
    void *h_dev_ = nullptr;         // [S_tot, 4096] F16
    void *delta_dev_ = nullptr;     // [S_tot, 4096] F16
    void *norm_f16_dev_ = nullptr;  // [S_tot, 4096] F16
    void *act_i8_dev_ = nullptr;    // [S_tot, 12288] INT8
    void *act_sc_dev_ = nullptr;    // [S_tot + 64] F32
    void *qkv_dev_ = nullptr;       // [S_tot, 12288] F16
    void *q_dev_ = nullptr;         // [S_tot, 4096] F16
    void *attn_dev_ = nullptr;      // [S_tot, 4096] F16
    void *gu_dev_ = nullptr;        // [S_tot, 24576] F16
    void *ln_mean_dev_ = nullptr;   // [S_tot] F32 (baseline LayerNorm)
    void *ln_rstd_dev_ = nullptr;   // [S_tot] F32 (baseline LayerNorm)
    void *rope_cos_dev_ = nullptr;  // [S_tot, 128] F32
    void *rope_sin_dev_ = nullptr;  // [S_tot, 128] F32
    void *block_mask_dev_ = nullptr;// [S_tot, S_tot] ACL_BOOL
    size_t seq_cap_ = 0;

    // Ulysses SP INT8 All-to-All buffers (allocated only when sp_world_ > 1)
    void *sp_tx1_dev_ = nullptr;
    void *sp_rx1_dev_ = nullptr;
    void *sp_tx2_dev_ = nullptr;
    void *sp_rx2_dev_ = nullptr;
    void *sp_pred0_loc_ = nullptr;
    void *sp_pred0_full_ = nullptr;
    size_t sp_sl_cap_ = 0;

    // AclGraph for cached steps 1..N-1 (optimized mode!)
    aclmdlRI step_graph_ = nullptr;
    void *graph_lat_ptr_ = nullptr;
    void *graph_out_ptr_ = nullptr;
    void *graph_ws_ptr_ = nullptr;
    int   graph_S_img_ = 0;
    int   graph_L_txt_ = 0;

    void destroy_step_graph_();
    bool ensure_seq_bufs_(int S_tot);
    bool compute_modulation_(float sigma);
    bool forward_step_baseline_(void *latents_f16_dev, void *noise_pred_f16_dev);
    bool forward_step_optimized_(void *latents_f16_dev, int step_idx, void *noise_pred_f16_dev);
    bool forward_step_sp_(void *latents_f16_dev, int step_idx, void *pred_loc_f16_dev);
};

} // namespace qimg21
