// ============================================================================
// CpCannEngine V2 — CANN 9.3+ W8A8 FRACTAL_NZ + Custom Ascend C AIV Kernels +
// Zero-Sync Single-Graph 15-Group RVQ Prediction.
//
// Collapses an entire TTS frame's 15-group Code Predictor loop (30 host syncs,
// 15 D2H, 15 H2D, 16 separate graph/eager launches) into ONE single captured
// `aclGraph` replay + ONE 60-byte D2H!
// ============================================================================

#include "cp_cann_engine.h"
#include "cp_cann_symbols.h"
#include "../qwen_common/ascend_kernels/qwen_aiv_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_common/qwen_cann_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline aclTensor *cp_make_tensor(void *buf, int64_t rank,
                                 const int64_t *shape, const int64_t *strides,
                                 aclDataType dtype) {
    int64_t storage_len = 0;
    if (rank > 0) {
        int64_t max_off = 0;
        for (int64_t i = 0; i < rank; ++i) {
            if (shape[i] > 0) max_off += (shape[i] - 1) * strides[i];
        }
        storage_len = max_off + 1;
    }
    return g_cann.aclCreateTensor(shape, rank, dtype, strides, 0,
                                   ACL_FORMAT_ND, &storage_len, 1, buf);
}

inline aclTensor *cp_t1d(void *buf, int64_t n, aclDataType dt) {
    int64_t s[1] = {n};
    int64_t st[1] = {1};
    return cp_make_tensor(buf, 1, s, st, dt);
}

inline aclTensor *cp_t2d(void *buf, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c};
    int64_t st[2] = {c, 1};
    return cp_make_tensor(buf, 2, s, st, dt);
}

} // namespace

// ============================================================================
// V2 Init: Fuse 5-layer CP weights + input projection + 15 lm_heads to W8A8 NZ
// ============================================================================

bool CpCannEngine::init_v2_w8a8_nz_(const CpWeightsF32 &cp_f32) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    if (!aiv.init()) {
        fprintf(stderr, "[cp_v2] custom AIV runtime init failed; staying on V1\n");
        return false;
    }
    if (!g_cann.has_quant_matmul_nz() && !g_cann.has_quant_matmul_v5()) {
        fprintf(stderr, "[cp_v2] W8A8 QuantMatmul unavailable; staying on V1\n");
        return false;
    }
    if (cp_f32.layers.size() != static_cast<size_t>(n_layers_) ||
        cp_f32.lm_head_w.empty()) {
        return false;
    }

    // 1. Input projection [cp_hidden, talker_hidden] -> W8A8 NZ [talker_hidden, cp_hidden]
    v2_proj_w_f32_host_ = cp_f32.proj_w;
    v2_proj_b_f32_host_ = cp_f32.proj_b;
    if (!v2_proj_w8a8_.upload_from_f32_nk(
            stream_, workspace_dev_, workspace_size_,
            cp_f32.proj_w.data(), cp_hidden_, talker_hidden_, true, /*also_rm=*/true)) {
        return false;
    }
    alloc_dev(&v2_proj_b_f16_dev_, static_cast<size_t>(cp_hidden_) * sizeof(uint16_t));
    {
        std::vector<uint16_t> b16(static_cast<size_t>(cp_hidden_));
        for (int i = 0; i < cp_hidden_; ++i) {
            b16[static_cast<size_t>(i)] = qwen_quant::f32_to_f16(cp_f32.proj_b[static_cast<size_t>(i)]);
        }
        g_cann.aclrtMemcpy(v2_proj_b_f16_dev_, b16.size() * sizeof(uint16_t),
                           b16.data(), b16.size() * sizeof(uint16_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // 2. 5 transformer layers: fuse [Q;K;V] and [Gate;Up] + O + Down -> W8A8 NZ
    v2_layers_.resize(n_layers_);
    int nz_mats = 0;
    for (int il = 0; il < n_layers_; ++il) {
        const auto &src = cp_f32.layers[static_cast<size_t>(il)];
        auto &dst = v2_layers_[static_cast<size_t>(il)];

        std::vector<int8_t> iq, ik, iv, iqkv;
        std::vector<float>  sq, sk, sv, sqkv;
        qwen_quant::quantize_f32_nk_to_i8_kn(src.q_proj_w.data(), q_dim_,  cp_hidden_, iq, sq);
        qwen_quant::quantize_f32_nk_to_i8_kn(src.k_proj_w.data(), kv_dim_, cp_hidden_, ik, sk);
        qwen_quant::quantize_f32_nk_to_i8_kn(src.v_proj_w.data(), kv_dim_, cp_hidden_, iv, sv);
        qwen_quant::concat_i8_kn_along_n(
            cp_hidden_,
            {{iq.data(), sq.data(), q_dim_},
             {ik.data(), sk.data(), kv_dim_},
             {iv.data(), sv.data(), kv_dim_}},
            iqkv, sqkv);
        if (!dst.qkv_w8a8.upload_from_i8_kn(stream_, workspace_dev_, workspace_size_,
                                            iqkv.data(), sqkv.data(),
                                            cp_hidden_, q_dim_ + 2 * kv_dim_, true, /*also_rm=*/true)) {
            return false;
        }
        if (!dst.o_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                           src.o_proj_w.data(), cp_hidden_, q_dim_, true, /*also_rm=*/true)) {
            return false;
        }

        std::vector<int8_t> ig, iu, igu;
        std::vector<float>  sg, su, sgu;
        qwen_quant::quantize_f32_nk_to_i8_kn(src.gate_proj_w.data(), inter_, cp_hidden_, ig, sg);
        qwen_quant::quantize_f32_nk_to_i8_kn(src.up_proj_w.data(),   inter_, cp_hidden_, iu, su);
        qwen_quant::concat_i8_kn_along_n(
            cp_hidden_,
            {{ig.data(), sg.data(), inter_},
             {iu.data(), su.data(), inter_}},
            igu, sgu);
        if (!dst.gate_up_w8a8.upload_from_i8_kn(stream_, workspace_dev_, workspace_size_,
                                                igu.data(), sgu.data(),
                                                cp_hidden_, 2 * inter_, true, /*also_rm=*/true)) {
            return false;
        }
        if (!dst.down_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                              src.down_proj_w.data(), cp_hidden_, inter_, true, /*also_rm=*/true)) {
            return false;
        }
        nz_mats += (dst.qkv_w8a8.is_nz ? 1 : 0) + (dst.o_w8a8.is_nz ? 1 : 0) +
                   (dst.gate_up_w8a8.is_nz ? 1 : 0) + (dst.down_w8a8.is_nz ? 1 : 0);
    }

    // 3. Per-group lm_heads (15 × [vocab, cp_hidden] -> W8A8 NZ [cp_hidden, vocab])
    const int n_groups = static_cast<int>(cp_f32.lm_head_w.size());
    const int vocab = static_cast<int>(cp_f32.lm_head_w[0].size() / static_cast<size_t>(cp_hidden_));
    lm_head_vocab_size_ = vocab;
    lm_head_n_groups_   = n_groups;

    if (!logits_f16_dev_) {
        alloc_dev(&logits_f16_dev_, static_cast<size_t>(vocab) * sizeof(uint16_t));
    }
    v2_lm_heads_.resize(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        if (!v2_lm_heads_[static_cast<size_t>(g)].upload_from_f32_nk(
                stream_, workspace_dev_, workspace_size_,
                cp_f32.lm_head_w[static_cast<size_t>(g)].data(),
                vocab, cp_hidden_, true, /*also_rm=*/true)) {
            return false;
        }
    }

    // 4. Allocate fixed V2 working buffers (sized for T=2 fused pos0+pos1 prefill)
    const size_t E = sizeof(uint16_t);
    const int64_t max_act = std::max({talker_hidden_, cp_hidden_, q_dim_, inter_});
    alloc_dev(&v2_in_pair_f16_dev_,      static_cast<size_t>(2) * talker_hidden_ * E);
    v2_in_talker_f16_dev_ = v2_in_pair_f16_dev_;
    v2_g0_emb_f16_dev_    = reinterpret_cast<uint16_t *>(v2_in_pair_f16_dev_) + talker_hidden_;
    alloc_dev(&v2_cp_next_in_f16_dev_,   static_cast<size_t>(talker_hidden_) * E);
    alloc_dev(&v2_talker_accum_f16_dev_, static_cast<size_t>(talker_hidden_) * E);
    alloc_dev(&v2_act_i8_dev_,           static_cast<size_t>(2) * max_act);
    alloc_dev(&v2_act_sc_f32_dev_,       static_cast<size_t>(2) * sizeof(float));
    alloc_dev(&v2_qkv_f16_dev_,          static_cast<size_t>(2) * (q_dim_ + 2 * kv_dim_) * E);
    alloc_dev(&v2_gu_f16_dev_,           static_cast<size_t>(2) * 2 * inter_ * E);
    alloc_dev(&v2_t2_res_dev_,           static_cast<size_t>(2) * cp_hidden_ * E);
    alloc_dev(&v2_t2_q_dev_,             static_cast<size_t>(2) * q_dim_ * E);
    alloc_dev(&v2_t2_attn_dev_,          static_cast<size_t>(2) * q_dim_ * E);
    alloc_dev(&v2_t2_o_dev_,             static_cast<size_t>(2) * cp_hidden_ * E);
    alloc_dev(&v2_t2_ffn_dev_,           static_cast<size_t>(2) * cp_hidden_ * E);
    alloc_dev(&v2_t2_causal_mask_dev_,   static_cast<size_t>(4) * E);
    alloc_dev(&v2_pos_table_i32_dev_,    static_cast<size_t>(MAX_SEQ) * sizeof(int32_t));
    alloc_dev(&v2_group_tokens_i32_dev_, 16 * sizeof(int32_t));
    alloc_dev(&v2_step_seed_u64_dev_,    sizeof(uint64_t));

    // 2x2 causal pseShift mask: row 0 = [0, -inf], row 1 = [0, 0]
    uint16_t mask2x2[4] = {0x0000U, 0xFC00U, 0x0000U, 0x0000U};
    g_cann.aclrtMemcpy(v2_t2_causal_mask_dev_, sizeof(mask2x2),
                       mask2x2, sizeof(mask2x2), ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int32_t> pos_tab(MAX_SEQ);
    for (int p = 0; p < MAX_SEQ; ++p) pos_tab[static_cast<size_t>(p)] = p;
    g_cann.aclrtMemcpy(v2_pos_table_i32_dev_, pos_tab.size() * sizeof(int32_t),
                       pos_tab.data(), pos_tab.size() * sizeof(int32_t),
                       ACL_MEMCPY_HOST_TO_DEVICE);

    v2_w8a8_ready_ = true;
    printf("[cp_v2] W8A8 FRACTAL_NZ + Custom AIV ENABLED (%d/%d layer mats NZ, "
           "%d lm_heads NZ, ready for single-graph zero-sync 15-group decode)\n",
           nz_mats, n_layers_ * 4, n_groups);
    return true;
}

bool CpCannEngine::upload_codec_embeddings_f16(
    const std::vector<const float *> &tables_f32,
    int vocab_size, int talker_dim) {
    if (!v2_w8a8_ready_ || talker_dim != talker_hidden_ ||
        static_cast<int>(tables_f32.size()) != lm_head_n_groups_) {
        return false;
    }
    for (auto &p : v2_codec_embs_f16_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : v2_proj_codec_embs_f16_dev_) qwen_cann::free_dev_ptr(p);
    v2_proj_codec_embs_f16_dev_.clear();
    for (auto &p : v2_proj_codec_embs_f16_dev_) qwen_cann::free_dev_ptr(p);
    v2_codec_embs_f16_dev_.assign(tables_f32.size(), nullptr);
    v2_proj_codec_embs_f16_dev_.assign(tables_f32.size(), nullptr);

    const size_t n_elems = static_cast<size_t>(vocab_size) * talker_dim;
    const size_t bytes   = n_elems * sizeof(uint16_t);
    const size_t p_elems = static_cast<size_t>(vocab_size) * cp_hidden_;
    const size_t p_bytes = p_elems * sizeof(uint16_t);
    std::vector<uint16_t> h16(n_elems);
    std::vector<uint16_t> p16(p_elems);
    const bool have_proj = (v2_proj_w_f32_host_.size() == static_cast<size_t>(cp_hidden_) * talker_dim &&
                            v2_proj_b_f32_host_.size() == static_cast<size_t>(cp_hidden_));
    for (size_t g = 0; g < tables_f32.size(); ++g) {
        const float *src = tables_f32[g];
        for (size_t i = 0; i < n_elems; ++i) {
            h16[i] = qwen_quant::f32_to_f16(src[i]);
        }
        alloc_dev(&v2_codec_embs_f16_dev_[g], bytes);
        g_cann.aclrtMemcpy(v2_codec_embs_f16_dev_[g], bytes,
                           h16.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);

        if (have_proj) {
            // Precompute proj(codec_emb[g]) + proj_bias DIRECTLY ON NPU (~0.3 ms/table)!
            alloc_dev(&v2_proj_codec_embs_f16_dev_[g], p_bytes);
            void *tmp_i8 = nullptr, *tmp_sc = nullptr;
            alloc_dev(&tmp_i8, static_cast<size_t>(vocab_size) * talker_dim);
            alloc_dev(&tmp_sc, static_cast<size_t>(vocab_size) * sizeof(float));
            auto &aiv = qwen_aiv::QwenAivRuntime::instance();
            aiv.launch_dynamic_quant_f16_i8(
                stream_, v2_codec_embs_f16_dev_[g], tmp_i8, tmp_sc, vocab_size, talker_dim);
            aclTensor *t_in_i8  = cp_t2d(tmp_i8, vocab_size, talker_dim, ACL_INT8);
            aclTensor *t_in_sc  = cp_t1d(tmp_sc, vocab_size, ACL_FLOAT);
            aclTensor *t_out_2d = cp_t2d(v2_proj_codec_embs_f16_dev_[g], vocab_size, cp_hidden_, ACL_FLOAT16);
            int64_t b_shape[2] = {1, cp_hidden_};
            int64_t b_strides[2] = {cp_hidden_, 1};
            aclTensor *t_bias = cp_make_tensor(v2_proj_b_f16_dev_, 2, b_shape, b_strides, ACL_FLOAT16);
            qwen_cann::dispatch_w8a8_matmul(
                stream_, workspace_dev_, workspace_size_,
                t_in_i8, t_in_sc, v2_proj_w8a8_, t_out_2d);
            uint64_t add_ws = 0;
            aclOpExecutor *add_ex = nullptr;
            uint16_t one_h = qwen_quant::f32_to_f16(1.0f);
            aclScalar *one_sc = g_cann.aclCreateScalar(&one_h, ACL_FLOAT16);
            g_cann.aclnnInplaceAddGetWorkspaceSize(t_out_2d, t_bias, one_sc, &add_ws, &add_ex);
            ensure_workspace(static_cast<size_t>(add_ws));
            g_cann.aclnnInplaceAdd(add_ws > 0 ? workspace_dev_ : nullptr, add_ws, add_ex, stream_);
            g_cann.aclrtSynchronizeStream(stream_);
            g_cann.aclDestroyScalar(one_sc);
            g_cann.aclDestroyTensor(t_bias);
            g_cann.aclDestroyTensor(t_out_2d);
            g_cann.aclDestroyTensor(t_in_sc);
            g_cann.aclDestroyTensor(t_in_i8);
            qwen_cann::free_dev_ptr(tmp_i8);
            qwen_cann::free_dev_ptr(tmp_sc);
        }
    }
    codec_embs_uploaded_ = true;
    printf("[cp_v2] Uploaded %zu CP codec embedding tables (F16, %.1f MB HBM) "
           "for zero-sync single-graph RVQ sampling\n",
           tables_f32.size(),
           static_cast<double>(tables_f32.size() * bytes) / (1024.0 * 1024.0));
    return true;
}

void CpCannEngine::release_v2_resources_() {
    if (v2_frame_graph_ && g_cann.aclmdlRIDestroy) {
        g_cann.aclmdlRIDestroy(v2_frame_graph_);
        v2_frame_graph_ = nullptr;
    }
    v2_proj_w8a8_.release();
    qwen_cann::free_dev_ptr(v2_proj_b_f16_dev_);
    for (auto &lw : v2_layers_) {
        lw.qkv_w8a8.release();
        lw.o_w8a8.release();
        lw.gate_up_w8a8.release();
        lw.down_w8a8.release();
    }
    v2_layers_.clear();
    for (auto &lm : v2_lm_heads_) lm.release();
    v2_lm_heads_.clear();
    for (auto &p : v2_codec_embs_f16_dev_) qwen_cann::free_dev_ptr(p);
    v2_codec_embs_f16_dev_.clear();

    qwen_cann::free_dev_ptr(v2_in_pair_f16_dev_);
    v2_in_talker_f16_dev_ = nullptr;
    v2_g0_emb_f16_dev_    = nullptr;
    qwen_cann::free_dev_ptr(v2_cp_next_in_f16_dev_);
    qwen_cann::free_dev_ptr(v2_talker_accum_f16_dev_);
    qwen_cann::free_dev_ptr(v2_act_i8_dev_);
    qwen_cann::free_dev_ptr(v2_act_sc_f32_dev_);
    qwen_cann::free_dev_ptr(v2_qkv_f16_dev_);
    qwen_cann::free_dev_ptr(v2_gu_f16_dev_);
    qwen_cann::free_dev_ptr(v2_t2_res_dev_);
    qwen_cann::free_dev_ptr(v2_t2_q_dev_);
    qwen_cann::free_dev_ptr(v2_t2_attn_dev_);
    qwen_cann::free_dev_ptr(v2_t2_o_dev_);
    qwen_cann::free_dev_ptr(v2_t2_ffn_dev_);
    qwen_cann::free_dev_ptr(v2_t2_causal_mask_dev_);
    qwen_cann::free_dev_ptr(v2_pos_table_i32_dev_);
    qwen_cann::free_dev_ptr(v2_group_tokens_i32_dev_);
    qwen_cann::free_dev_ptr(v2_step_seed_u64_dev_);

    if (g_cann.aclmdlRIDestroy) {
        for (int i = 0; i <= V2_MAX_BATCH; ++i) {
            if (v2b_frame_graphs_[i]) {
                g_cann.aclmdlRIDestroy(v2b_frame_graphs_[i]);
                v2b_frame_graphs_[i] = nullptr;
            }
        }
    }
    qwen_cann::free_dev_ptr(v2b_in_pair_dev_);
    qwen_cann::free_dev_ptr(v2b_cp_next_in_dev_);
    qwen_cann::free_dev_ptr(v2b_talker_accum_dev_);
    qwen_cann::free_dev_ptr(v2b_proj_b_tiled_dev_);
    qwen_cann::free_dev_ptr(v2b_act_i8_dev_);
    qwen_cann::free_dev_ptr(v2b_act_sc_dev_);
    qwen_cann::free_dev_ptr(v2b_qkv_dev_);
    qwen_cann::free_dev_ptr(v2b_gu_dev_);
    qwen_cann::free_dev_ptr(v2b_res_dev_);
    qwen_cann::free_dev_ptr(v2b_q_dev_);
    qwen_cann::free_dev_ptr(v2b_attn_dev_);
    qwen_cann::free_dev_ptr(v2b_o_dev_);
    qwen_cann::free_dev_ptr(v2b_ffn_dev_);
    qwen_cann::free_dev_ptr(v2b_t2_causal_mask_dev_);
    qwen_cann::free_dev_ptr(v2b_pos_t2_dev_);
    qwen_cann::free_dev_ptr(v2b_slot_t2_dev_);
    qwen_cann::free_dev_ptr(v2b_pos_steps_dev_);
    qwen_cann::free_dev_ptr(v2b_slot_steps_dev_);
    qwen_cann::free_dev_ptr(v2b_logits_f16_dev_);
    qwen_cann::free_dev_ptr(v2b_group_tokens_dev_);
    qwen_cann::free_dev_ptr(v2b_step_seeds_dev_);
    for (auto &p : v2b_k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : v2b_v_cache_dev_) qwen_cann::free_dev_ptr(p);
    v2b_k_cache_dev_.clear();
    v2b_v_cache_dev_.clear();
    v2b_max_b_ = 0;

    v2_w8a8_ready_ = false;
    codec_embs_uploaded_ = false;
}

// ============================================================================
// Fused T=2 Causal Prefill for pos 0 (talker_hidden) + pos 1 (g0_emb)
// Eliminates an entire 5-layer CP pass (45 launches/frame!) inside the graph.
// Leaves post-norm F16 + INT8 quant of pos 1 ready for group-0 lm_head!
// ============================================================================

void CpCannEngine::run_v2_cp_prefill2_dev_f16_() {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                          ? active_layers_
                          : n_layers_;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    // 0. Batched T=2 input projection: [2, talker_hidden] -> [2, cp_hidden] + bias
    aiv.launch_dynamic_quant_f16_i8(
        stream_, v2_in_pair_f16_dev_, v2_act_i8_dev_, v2_act_sc_f32_dev_,
        2, talker_hidden_);
    {
        aclTensor *t_in_i8  = cp_t2d(v2_act_i8_dev_, 2, talker_hidden_, ACL_INT8);
        aclTensor *t_in_sc  = cp_t1d(v2_act_sc_f32_dev_, 2, ACL_FLOAT);
        aclTensor *t_res_2d = cp_t2d(v2_t2_res_dev_, 2, cp_hidden_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_in_i8, t_in_sc, v2_proj_w8a8_, t_res_2d);
        g_cann.aclDestroyTensor(t_in_i8);
        g_cann.aclDestroyTensor(t_in_sc);
        g_cann.aclDestroyTensor(t_res_2d);
    }
    aiv.launch_bias_gelu(
        stream_, v2_t2_res_dev_, v2_proj_b_f16_dev_,
        2, cp_hidden_, qwen_aiv::BIAS_GELU_FLAG_ADD_BIAS);

    aclTensor *t_x_i8_h     = cp_t2d(v2_act_i8_dev_, 2, cp_hidden_, ACL_INT8);
    aclTensor *t_x_i8_q     = cp_t2d(v2_act_i8_dev_, 2, q_dim_,     ACL_INT8);
    aclTensor *t_x_i8_inter = cp_t2d(v2_act_i8_dev_, 2, inter_,     ACL_INT8);
    aclTensor *t_x_sc       = cp_t1d(v2_act_sc_f32_dev_, 2, ACL_FLOAT);
    aclTensor *t_qkv_out    = cp_t2d(v2_qkv_f16_dev_, 2, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = cp_t2d(v2_t2_o_dev_, 2, cp_hidden_, ACL_FLOAT16);
    aclTensor *t_gu_out     = cp_t2d(v2_gu_f16_dev_, 2, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = cp_t2d(v2_t2_ffn_dev_, 2, cp_hidden_, ACL_FLOAT16);

    int64_t q_shape[4]   = {1, 2, n_heads_, head_dim_};
    int64_t q_strides[4] = {static_cast<int64_t>(2) * q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = cp_make_tensor(v2_t2_q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = cp_make_tensor(v2_t2_attn_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    int64_t pse_shape[4]   = {1, n_heads_, 2, 2};
    int64_t pse_strides[4] = {4, 0, 2, 1};
    aclTensor *t_pse = cp_make_tensor(v2_t2_causal_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);

    for (int il = 0; il < n_run; ++il) {
        const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
        const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2_t2_res_dev_, v2_t2_res_dev_, lw_raw.input_ln_w,
                nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
                2, cp_hidden_, eps_, qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2_t2_ffn_dev_, v2_t2_res_dev_, lw_raw.input_ln_w,
                nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
                2, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.qkv_w8a8, t_qkv_out);

        // 48-core QK-Norm + RoPE + KV write for pos {0, 1} simultaneously!
        aiv.launch_qk_norm_rope_kv_write(
            stream_, v2_qkv_f16_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            v2_pos_table_i32_dev_, v2_pos_table_i32_dev_,
            v2_t2_q_dev_, k_cache_dev_[static_cast<size_t>(il)],
            v_cache_dev_[static_cast<size_t>(il)],
            2, n_heads_, n_kv_, head_dim_, eps_);

        {
            int64_t kv_shape[4]   = {1, 2, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(2) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = cp_make_tensor(k_cache_dev_[static_cast<size_t>(il)],
                                            4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = cp_make_tensor(v_cache_dev_[static_cast<size_t>(il)],
                                            4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
            aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
            uint64_t fa_ws = 0;
            aclOpExecutor *fa_exec = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q_bsnd, t_kl, t_vl,
                t_pse, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_heads_, fa_scale, 65535, 65535, layout,
                n_kv_, 0, /*innerPrecise=*/2, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace(static_cast<size_t>(fa_ws));
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        aiv.launch_dynamic_quant_f16_i8(
            stream_, v2_t2_attn_dev_, v2_act_i8_dev_, v2_act_sc_f32_dev_,
            2, q_dim_);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw_v2.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, v2_t2_o_dev_, v2_t2_res_dev_, lw_raw.post_ln_w,
            nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
            2, cp_hidden_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, v2_gu_f16_dev_, nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
            2, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw_v2.down_w8a8, t_ffn_out);
    }

    // Final Residual Add + Final RMSNorm ONLY on pos 1 (row 1) -> ready for g=0 lm_head!
    void *ffn_row1 = reinterpret_cast<uint16_t *>(v2_t2_ffn_dev_) + cp_hidden_;
    void *res_row1 = reinterpret_cast<uint16_t *>(v2_t2_res_dev_) + cp_hidden_;
    aiv.launch_add_rmsnorm_quant_i8(
        stream_, ffn_row1, res_row1, final_norm_w_dev_,
        normed_dev_, v2_act_i8_dev_, v2_act_sc_f32_dev_,
        1, cp_hidden_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);

    g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_h);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

// ============================================================================
// Single CP Transformer Step (5L W8A8 FRACTAL_NZ + Custom AIV, 100% capturable)
// Reads `in_talker_f16_dev` [talker_hidden] F16 -> leaves final post-norm F16
// [cp_hidden] in `normed_dev_` on NPU. Zero D2D memcpys!
// ============================================================================

void CpCannEngine::run_v2_cp_step_dev_f16_(void *in_talker_f16_dev, int pos) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                          ? active_layers_
                          : n_layers_;
    const int seq_len = pos + 1;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    static const bool want_aiv_attn = []() {
        const char *e = getenv("TALKER_CP_USE_AIV_ATTN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool use_fused_cp_attn = want_aiv_attn && (head_dim_ <= 128) && (q_dim_ <= 2048);

    void *pos_ptr = reinterpret_cast<int32_t *>(v2_pos_table_i32_dev_) + pos;

    // 0. Input projection: talker_hidden -> cp_hidden (bias fused into layer 0 Add+RMSNorm!)
    aiv.launch_dynamic_quant_f16_i8(
        stream_, in_talker_f16_dev, v2_act_i8_dev_, v2_act_sc_f32_dev_,
        1, talker_hidden_);
    {
        aclTensor *t_in_i8  = cp_t2d(v2_act_i8_dev_, 1, talker_hidden_, ACL_INT8);
        aclTensor *t_in_sc  = cp_t1d(v2_act_sc_f32_dev_, 1, ACL_FLOAT);
        aclTensor *t_res_2d = cp_t2d(residual_dev_, 1, cp_hidden_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_in_i8, t_in_sc, v2_proj_w8a8_, t_res_2d);
        g_cann.aclDestroyTensor(t_in_i8);
        g_cann.aclDestroyTensor(t_in_sc);
        g_cann.aclDestroyTensor(t_res_2d);
    }

    aclTensor *t_x_i8_h     = cp_t2d(v2_act_i8_dev_, 1, cp_hidden_, ACL_INT8);
    aclTensor *t_x_i8_q     = cp_t2d(v2_act_i8_dev_, 1, q_dim_,     ACL_INT8);
    aclTensor *t_x_i8_inter = cp_t2d(v2_act_i8_dev_, 1, inter_,     ACL_INT8);
    aclTensor *t_x_sc       = cp_t1d(v2_act_sc_f32_dev_, 1, ACL_FLOAT);
    aclTensor *t_qkv_out    = cp_t2d(v2_qkv_f16_dev_, 1, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = cp_t2d(o_out_dev_, 1, cp_hidden_, ACL_FLOAT16);
    aclTensor *t_gu_out     = cp_t2d(v2_gu_f16_dev_, 1, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = cp_t2d(ffn_out_dev_, 1, cp_hidden_, ACL_FLOAT16);

    aclTensor *t_q_bsnd    = nullptr;
    aclTensor *t_attn_bsnd = nullptr;
    if (!use_fused_cp_attn) {
        int64_t q_shape[4]   = {1, 1, n_heads_, head_dim_};
        int64_t q_strides[4] = {q_dim_, q_dim_, head_dim_, 1};
        t_q_bsnd    = cp_make_tensor(q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        t_attn_bsnd = cp_make_tensor(attn_out_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    }

    for (int il = 0; il < n_run; ++il) {
        const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
        const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];

        if (il == 0) {
            // Fused proj_bias + layer-0 RMSNorm + dynamic INT8 quant (saves 16 launches/frame!)
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2_proj_b_f16_dev_, residual_dev_, lw_raw.input_ln_w,
                nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
                1, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, residual_dev_, lw_raw.input_ln_w,
                nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
                1, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.qkv_w8a8, t_qkv_out);

        if (use_fused_cp_attn) {
            // All-in-one Kernel 8: QK-Norm + RoPE + KV write + exact F32 GQA (S<=32)
            // + in-UB dynamic INT8 quant -> directly ready for O-proj W8A8 NZ!
            aiv.launch_cp_attn_block_i8(
                stream_, v2_qkv_f16_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_, pos_ptr,
                k_cache_dev_[static_cast<size_t>(il)],
                v_cache_dev_[static_cast<size_t>(il)],
                v2_act_i8_dev_, v2_act_sc_f32_dev_,
                n_heads_, n_kv_, head_dim_, eps_, static_cast<float>(fa_scale));
        } else {
            aiv.launch_qk_norm_rope_kv_write(
                stream_, v2_qkv_f16_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_,
                pos_ptr, pos_ptr,
                q_dev_, k_cache_dev_[static_cast<size_t>(il)],
                v_cache_dev_[static_cast<size_t>(il)],
                1, n_heads_, n_kv_, head_dim_, eps_);

            {
                int64_t kv_shape[4]   = {1, seq_len, n_kv_, head_dim_};
                int64_t kv_strides[4] = {static_cast<int64_t>(seq_len) * kv_dim_,
                                         kv_dim_, head_dim_, 1};
                aclTensor *t_k = cp_make_tensor(k_cache_dev_[static_cast<size_t>(il)],
                                                4, kv_shape, kv_strides, ACL_FLOAT16);
                aclTensor *t_v = cp_make_tensor(v_cache_dev_[static_cast<size_t>(il)],
                                                4, kv_shape, kv_strides, ACL_FLOAT16);
                aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
                aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
                uint64_t fa_ws = 0;
                aclOpExecutor *fa_exec = nullptr;
                g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                    t_q_bsnd, t_kl, t_vl,
                    nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    n_heads_, fa_scale, 65535, 65535, layout,
                    n_kv_, 0, 0, 0, 0, false, 0, 0,
                    t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
                ensure_workspace(static_cast<size_t>(fa_ws));
                g_cann.aclnnFusedInferAttentionScoreV2(
                    fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
                g_cann.aclDestroyTensorList(t_kl);
                g_cann.aclDestroyTensorList(t_vl);
            }

            aiv.launch_dynamic_quant_f16_i8(
                stream_, attn_out_dev_, v2_act_i8_dev_, v2_act_sc_f32_dev_,
                1, q_dim_);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw_v2.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_dev_, residual_dev_, lw_raw.post_ln_w,
            nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
            1, cp_hidden_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, v2_gu_f16_dev_, nullptr, v2_act_i8_dev_, v2_act_sc_f32_dev_,
            1, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw_v2.down_w8a8, t_ffn_out);
    }

    // Final Residual Add + Final RMSNorm -> normed_dev_ (F16) + INT8 quant
    // ready immediately for the group's W8A8 lm_head!
    aiv.launch_add_rmsnorm_quant_i8(
        stream_, ffn_out_dev_, residual_dev_, final_norm_w_dev_,
        normed_dev_, v2_act_i8_dev_, v2_act_sc_f32_dev_,
        1, cp_hidden_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);

    if (t_q_bsnd)    g_cann.aclDestroyTensor(t_q_bsnd);
    if (t_attn_bsnd) g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_h);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

// ============================================================================
// Entire 15-Group Unrolled Sequence (captured into ONE single aclGraph!)
// ============================================================================

void CpCannEngine::run_v2_cp_aiv_step_(void *in_f16_dev, int pos,
                                       bool already_projected, int lm_head_g) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                          ? active_layers_
                          : n_layers_;
    const int32_t qkv_dim = q_dim_ + 2 * kv_dim_;
    const float fa_scale  = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    void *pos_ptr = reinterpret_cast<int32_t *>(v2_pos_table_i32_dev_) + pos;

    // Ping-pong residual buffers (res_cur <-> res_nxt) so NO core ever reads a buffer core 0 writes!
    void *res_cur = residual_dev_;
    void *res_nxt = v2_t2_res_dev_;

    // 0. Optional input projection [talker_hidden -> cp_hidden] (only for pos 0 & pos 1!)
    if (!already_projected) {
        aiv.launch_norm_gemv_i8_f16(
            stream_, in_f16_dev, nullptr, nullptr, nullptr, nullptr,
            v2_proj_w8a8_.w_rm_dev, v2_proj_w8a8_.scale_dev, res_cur,
            cp_hidden_, talker_hidden_, eps_, 0);
    }

    // 1. 5 Transformer Layers — ONLY 5 ultra-fast 48-core AIV kernels/layer, 100% race-free!
    for (int il = 0; il < n_run; ++il) {
        const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
        const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];

        if (il == 0) {
            if (already_projected) {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, res_cur, nullptr, nullptr, lw_raw.input_ln_w, nullptr,
                    lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2_qkv_f16_dev_,
                    qkv_dim, cp_hidden_, eps_, qwen_aiv::GEMV_FLAG_RMSNORM);
            } else {
                // Fuse proj_bias + layer 0 RMSNorm + QKV GEMV, writing updated residual to res_nxt!
                aiv.launch_norm_gemv_i8_f16(
                    stream_, v2_proj_b_f16_dev_, res_cur, res_nxt, lw_raw.input_ln_w, nullptr,
                    lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2_qkv_f16_dev_,
                    qkv_dim, cp_hidden_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                std::swap(res_cur, res_nxt);
            }
        } else {
            aiv.launch_norm_gemv_i8_f16(
                stream_, ffn_out_dev_, res_cur, res_nxt, lw_raw.input_ln_w, nullptr,
                lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2_qkv_f16_dev_,
                qkv_dim, cp_hidden_, eps_,
                qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
            std::swap(res_cur, res_nxt);
        }

        aiv.launch_qk_rope_flashdecode_f16(
            stream_, v2_qkv_f16_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_, pos_ptr,
            k_cache_dev_[static_cast<size_t>(il)], v_cache_dev_[static_cast<size_t>(il)],
            attn_out_dev_,
            1, n_heads_, n_kv_, head_dim_, MAX_SEQ, eps_, fa_scale);

        aiv.launch_norm_gemv_i8_f16(
            stream_, attn_out_dev_, nullptr, nullptr, nullptr, nullptr,
            lw_v2.o_w8a8.w_rm_dev, lw_v2.o_w8a8.scale_dev, o_out_dev_,
            cp_hidden_, q_dim_, eps_, 0);

        aiv.launch_norm_gemv_i8_f16(
            stream_, o_out_dev_, res_cur, res_nxt, lw_raw.post_ln_w, nullptr,
            lw_v2.gate_up_w8a8.w_rm_dev, lw_v2.gate_up_w8a8.scale_dev, v2_gu_f16_dev_,
            inter_, cp_hidden_, eps_,
            qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
        std::swap(res_cur, res_nxt);

        aiv.launch_norm_gemv_i8_f16(
            stream_, v2_gu_f16_dev_, nullptr, nullptr, nullptr, nullptr,
            lw_v2.down_w8a8.w_rm_dev, lw_v2.down_w8a8.scale_dev, ffn_out_dev_,
            cp_hidden_, inter_, eps_, 0);
    }

    // 2. Fused Residual Add + Final RMSNorm + lm_head[g] in ONE kernel!
    if (lm_head_g >= 0 && lm_head_g < lm_head_n_groups_) {
        const auto &head_w = v2_lm_heads_[static_cast<size_t>(lm_head_g)];
        aiv.launch_norm_gemv_i8_f16(
            stream_, ffn_out_dev_, res_cur, nullptr, final_norm_w_dev_, nullptr,
            head_w.w_rm_dev, head_w.scale_dev, logits_f16_dev_,
            lm_head_vocab_size_, cp_hidden_, eps_,
            qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
    }
}

void CpCannEngine::run_v2_all_groups_ops_(int top_k, float inv_temp, bool greedy) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();

    const bool use_aiv_gemv =
        (getenv("TALKER_CP_NO_AIV_GEMV") == nullptr) &&
        v2_proj_w8a8_.w_rm_dev != nullptr &&
        !v2_layers_.empty() && v2_layers_[0].qkv_w8a8.w_rm_dev != nullptr &&
        !v2_lm_heads_.empty() && v2_lm_heads_[0].w_rm_dev != nullptr &&
        head_dim_ == 128;

    if (use_aiv_gemv) {
        const bool have_proj_emb = !v2_proj_codec_embs_f16_dev_.empty() &&
                                   v2_proj_codec_embs_f16_dev_[0] != nullptr;
        // pos 0: talker_hidden (no lm_head)
        run_v2_cp_aiv_step_(v2_in_talker_f16_dev_, 0, false, -1);
        // pos 1: g0_emb + fused final_norm + lm_head[0]
        run_v2_cp_aiv_step_(v2_g0_emb_f16_dev_,    1, false,  0);

        for (int g = 0; g < lm_head_n_groups_; ++g) {
            int64_t sflags = qwen_aiv::CP_FLAG_ACCUM_TALKER;
            if (!greedy) sflags |= qwen_aiv::CP_FLAG_DO_SAMPLE;
            if (g < lm_head_n_groups_ - 1) sflags |= qwen_aiv::CP_FLAG_WRITE_CP_NXT;
            if (g == 0) sflags |= qwen_aiv::CP_FLAG_RESET_ACCUM;

            if (have_proj_emb) {
                // Writes precomputed proj(emb[sampled])+proj_bias DIRECTLY into residual_dev_!
                aiv.launch_cp_sample_proj_accum_f16(
                    stream_,
                    logits_f16_dev_,
                    v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2_proj_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2_step_seed_u64_dev_,
                    v2_group_tokens_i32_dev_,
                    residual_dev_,
                    v2_talker_accum_f16_dev_,
                    lm_head_vocab_size_, talker_hidden_, cp_hidden_,
                    g, top_k, inv_temp, sflags);
                if (g < lm_head_n_groups_ - 1) {
                    run_v2_cp_aiv_step_(residual_dev_, g + 2, /*already_projected=*/true, g + 1);
                }
            } else {
                aiv.launch_cp_sample_embed_accum(
                    stream_,
                    logits_f16_dev_,
                    v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2_group_tokens_i32_dev_,
                    v2_cp_next_in_f16_dev_,
                    v2_talker_accum_f16_dev_,
                    v2_step_seed_u64_dev_,
                    g, lm_head_vocab_size_, talker_hidden_,
                    top_k, inv_temp, sflags);
                if (g < lm_head_n_groups_ - 1) {
                    run_v2_cp_aiv_step_(v2_cp_next_in_f16_dev_, g + 2, false, g + 1);
                }
            }
        }
        return;
    }

    static const bool no_prefill2 = []() {
        const char *e = getenv("TALKER_CP_NO_PREFILL2");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (no_prefill2) {
        run_v2_cp_step_dev_f16_(v2_in_talker_f16_dev_, 0);
        run_v2_cp_step_dev_f16_(v2_g0_emb_f16_dev_,    1);
    } else {
        run_v2_cp_prefill2_dev_f16_();
    }

    aclTensor *t_h_i8   = cp_t2d(v2_act_i8_dev_, 1, cp_hidden_, ACL_INT8);
    aclTensor *t_h_sc   = cp_t1d(v2_act_sc_f32_dev_, 1, ACL_FLOAT);
    aclTensor *t_logits = cp_t2d(logits_f16_dev_, 1, lm_head_vocab_size_, ACL_FLOAT16);

    for (int g = 0; g < lm_head_n_groups_; ++g) {
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_h_i8, t_h_sc, v2_lm_heads_[static_cast<size_t>(g)], t_logits);

        int64_t sflags = qwen_aiv::CP_FLAG_ACCUM_TALKER;
        if (!greedy) sflags |= qwen_aiv::CP_FLAG_DO_SAMPLE;
        if (g < lm_head_n_groups_ - 1) sflags |= qwen_aiv::CP_FLAG_WRITE_CP_NXT;
        if (g == 0) sflags |= qwen_aiv::CP_FLAG_RESET_ACCUM;

        aiv.launch_cp_sample_embed_accum(
            stream_,
            logits_f16_dev_,
            v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
            v2_group_tokens_i32_dev_,
            v2_cp_next_in_f16_dev_,
            v2_talker_accum_f16_dev_,
            v2_step_seed_u64_dev_,
            g, lm_head_vocab_size_, talker_hidden_,
            top_k, inv_temp, sflags);

        if (g < lm_head_n_groups_ - 1) {
            run_v2_cp_step_dev_f16_(v2_cp_next_in_f16_dev_, g + 2);
        }
    }

    g_cann.aclDestroyTensor(t_h_i8);
    g_cann.aclDestroyTensor(t_h_sc);
    g_cann.aclDestroyTensor(t_logits);
}

bool CpCannEngine::ensure_v2_frame_graph_(int top_k, float inv_temp, bool greedy) {
    uint32_t inv_bits = 0;
    std::memcpy(&inv_bits, &inv_temp, sizeof(inv_bits));
    if (v2_frame_graph_ != nullptr &&
        v2_graph_top_k_ == top_k &&
        v2_graph_inv_t_bits_ == inv_bits &&
        v2_graph_greedy_ == greedy) {
        return true;
    }

    if (v2_frame_graph_ && g_cann.aclmdlRIDestroy) {
        g_cann.aclmdlRIDestroy(v2_frame_graph_);
        v2_frame_graph_ = nullptr;
    }

    if (!g_cann.has_aclgraph() || getenv("TALKER_CP_NO_GRAPH") != nullptr) {
        return false;
    }

    // Warm run once eagerly so workspace reaches final high-water mark.
    run_v2_all_groups_ops_(top_k, inv_temp, greedy);
    g_cann.aclrtSynchronizeStream(stream_);
    reset_workspace_retained_();

    if (g_cann.aclmdlRICaptureBegin(
            stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) != ACL_SUCCESS) {
        return false;
    }
    run_v2_all_groups_ops_(top_k, inv_temp, greedy);
    aclmdlRI g = nullptr;
    if (g_cann.aclmdlRICaptureEnd(stream_, &g) != ACL_SUCCESS || g == nullptr) {
        if (g) g_cann.aclmdlRIDestroy(g);
        return false;
    }

    v2_frame_graph_      = g;
    v2_graph_top_k_      = top_k;
    v2_graph_inv_t_bits_ = inv_bits;
    v2_graph_greedy_     = greedy;
    printf("[cp_v2] Captured SINGLE-GRAPH 15-group RVQ aclGraph "
           "(top_k=%d, greedy=%d — 1 replay + 1 sync/frame!)\n",
           top_k, greedy ? 1 : 0);
    return true;
}

bool CpCannEngine::predict_all_groups_from_dev_f16(
    void *talker_hidden_f16_dev, void *g0_emb_f16_dev,
    int *group_tokens_out,
    int top_k, float temperature, bool do_sample, uint64_t seed) {
    if (!has_zero_sync_graph() || !group_tokens_out) return false;

    const bool greedy   = (!do_sample || temperature <= 1e-5f || top_k <= 1);
    const float inv_t   = greedy ? 1.0f : (1.0f / temperature);
    const int eff_top_k = greedy ? 1 : std::max(1, std::min(top_k, 64));

    const size_t h_bytes = static_cast<size_t>(talker_hidden_) * sizeof(uint16_t);
    if (talker_hidden_f16_dev != v2_in_talker_f16_dev_) {
        g_cann.aclrtMemcpyAsync(v2_in_talker_f16_dev_, h_bytes,
                                talker_hidden_f16_dev, h_bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    if (g0_emb_f16_dev != v2_g0_emb_f16_dev_) {
        g_cann.aclrtMemcpyAsync(v2_g0_emb_f16_dev_, h_bytes,
                                g0_emb_f16_dev, h_bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    g_cann.aclrtMemcpyAsync(v2_step_seed_u64_dev_, sizeof(uint64_t),
                            &seed, sizeof(uint64_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (ensure_v2_frame_graph_(eff_top_k, inv_t, greedy)) {
        if (g_cann.aclmdlRIExecuteAsync(v2_frame_graph_, stream_) != ACL_SUCCESS) {
            run_v2_all_groups_ops_(eff_top_k, inv_t, greedy);
        }
    } else {
        run_v2_all_groups_ops_(eff_top_k, inv_t, greedy);
    }

    // ONE single host sync + ONE 60-byte D2H per frame!
    g_cann.aclrtSynchronizeStream(stream_);
    std::vector<int32_t> tmp(static_cast<size_t>(lm_head_n_groups_));
    g_cann.aclrtMemcpy(tmp.data(), tmp.size() * sizeof(int32_t),
                       v2_group_tokens_i32_dev_, tmp.size() * sizeof(int32_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    for (int g = 0; g < lm_head_n_groups_; ++g) {
        group_tokens_out[g] = static_cast<int>(tmp[static_cast<size_t>(g)]);
    }
    kv_cache_len_ = lm_head_n_groups_ + 1;
    return true;
}

bool CpCannEngine::predict_all_groups_on_device(
    const float *talker_hidden_f32, const float *g0_emb_f32,
    int *group_tokens_out,
    int top_k, float temperature, bool do_sample, uint64_t seed) {
    if (!has_zero_sync_graph() || !talker_hidden_f32 || !g0_emb_f32 || !group_tokens_out) {
        return false;
    }

    const size_t n = static_cast<size_t>(talker_hidden_);
    std::vector<uint16_t> h0(n), h1(n);
    for (size_t i = 0; i < n; ++i) {
        h0[i] = qwen_quant::f32_to_f16(talker_hidden_f32[i]);
        h1[i] = qwen_quant::f32_to_f16(g0_emb_f32[i]);
    }
    g_cann.aclrtMemcpyAsync(v2_in_talker_f16_dev_, n * sizeof(uint16_t),
                            h0.data(), n * sizeof(uint16_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(v2_g0_emb_f16_dev_, n * sizeof(uint16_t),
                            h1.data(), n * sizeof(uint16_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    return predict_all_groups_from_dev_f16(
        v2_in_talker_f16_dev_, v2_g0_emb_f16_dev_,
        group_tokens_out, top_k, temperature, do_sample, seed);
}

// ============================================================================
// Multi-Stream Batched Single-Graph 15-Group CP (B = 2..16 streams in lockstep!)
// ============================================================================

bool CpCannEngine::ensure_v2_batch_buffers_(int need_b) {
    if (need_b <= v2b_max_b_) return true;
    if (need_b > V2_MAX_BATCH) return false;
    const int MB = std::min(V2_MAX_BATCH, std::max(need_b, 8));

    if (g_cann.aclmdlRIDestroy) {
        for (int i = 0; i <= V2_MAX_BATCH; ++i) {
            if (v2b_frame_graphs_[i]) {
                g_cann.aclmdlRIDestroy(v2b_frame_graphs_[i]);
                v2b_frame_graphs_[i] = nullptr;
            }
        }
    }
    qwen_cann::free_dev_ptr(v2b_in_pair_dev_);
    qwen_cann::free_dev_ptr(v2b_cp_next_in_dev_);
    qwen_cann::free_dev_ptr(v2b_talker_accum_dev_);
    qwen_cann::free_dev_ptr(v2b_proj_b_tiled_dev_);
    qwen_cann::free_dev_ptr(v2b_act_i8_dev_);
    qwen_cann::free_dev_ptr(v2b_act_sc_dev_);
    qwen_cann::free_dev_ptr(v2b_qkv_dev_);
    qwen_cann::free_dev_ptr(v2b_gu_dev_);
    qwen_cann::free_dev_ptr(v2b_res_dev_);
    qwen_cann::free_dev_ptr(v2b_q_dev_);
    qwen_cann::free_dev_ptr(v2b_attn_dev_);
    qwen_cann::free_dev_ptr(v2b_o_dev_);
    qwen_cann::free_dev_ptr(v2b_ffn_dev_);
    qwen_cann::free_dev_ptr(v2b_t2_causal_mask_dev_);
    qwen_cann::free_dev_ptr(v2b_pos_t2_dev_);
    qwen_cann::free_dev_ptr(v2b_slot_t2_dev_);
    qwen_cann::free_dev_ptr(v2b_pos_steps_dev_);
    qwen_cann::free_dev_ptr(v2b_slot_steps_dev_);
    qwen_cann::free_dev_ptr(v2b_logits_f16_dev_);
    qwen_cann::free_dev_ptr(v2b_group_tokens_dev_);
    qwen_cann::free_dev_ptr(v2b_step_seeds_dev_);
    for (auto &p : v2b_k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : v2b_v_cache_dev_) qwen_cann::free_dev_ptr(p);

    const size_t E = sizeof(uint16_t);
    const int64_t max_act = std::max({talker_hidden_, cp_hidden_, q_dim_, inter_});
    const int T2 = 2 * MB;

    alloc_dev(&v2b_in_pair_dev_,        static_cast<size_t>(T2) * talker_hidden_ * E);
    alloc_dev(&v2b_cp_next_in_dev_,     static_cast<size_t>(MB) * talker_hidden_ * E);
    alloc_dev(&v2b_talker_accum_dev_,   static_cast<size_t>(MB) * talker_hidden_ * E);
    alloc_dev(&v2b_proj_b_tiled_dev_,   static_cast<size_t>(T2) * cp_hidden_ * E);
    alloc_dev(&v2b_act_i8_dev_,         static_cast<size_t>(T2) * max_act);
    alloc_dev(&v2b_act_sc_dev_,         static_cast<size_t>(T2) * sizeof(float));
    alloc_dev(&v2b_qkv_dev_,            static_cast<size_t>(T2) * (q_dim_ + 2 * kv_dim_) * E);
    alloc_dev(&v2b_gu_dev_,             static_cast<size_t>(T2) * 2 * inter_ * E);
    alloc_dev(&v2b_res_dev_,            static_cast<size_t>(T2) * cp_hidden_ * E);
    alloc_dev(&v2b_q_dev_,              static_cast<size_t>(T2) * q_dim_ * E);
    alloc_dev(&v2b_attn_dev_,           static_cast<size_t>(T2) * q_dim_ * E);
    alloc_dev(&v2b_o_dev_,              static_cast<size_t>(T2) * cp_hidden_ * E);
    alloc_dev(&v2b_ffn_dev_,            static_cast<size_t>(T2) * cp_hidden_ * E);
    alloc_dev(&v2b_t2_causal_mask_dev_, static_cast<size_t>(MB) * 4 * E);
    alloc_dev(&v2b_pos_t2_dev_,         static_cast<size_t>(T2) * sizeof(int32_t));
    alloc_dev(&v2b_slot_t2_dev_,        static_cast<size_t>(T2) * sizeof(int32_t));
    alloc_dev(&v2b_pos_steps_dev_,      static_cast<size_t>(MAX_SEQ) * MB * sizeof(int32_t));
    alloc_dev(&v2b_slot_steps_dev_,     static_cast<size_t>(MAX_SEQ) * MB * sizeof(int32_t));
    alloc_dev(&v2b_logits_f16_dev_,     static_cast<size_t>(MB) * lm_head_vocab_size_ * E);
    alloc_dev(&v2b_group_tokens_dev_,   static_cast<size_t>(MB) * 16 * sizeof(int32_t));
    alloc_dev(&v2b_step_seeds_dev_,     static_cast<size_t>(MB) * sizeof(uint64_t));

    // Tile proj_b [cp_hidden] across T2 rows for zero-extra-launch fused layer-0 bias!
    const size_t pb_bytes = static_cast<size_t>(cp_hidden_) * E;
    for (int r = 0; r < T2; ++r) {
        g_cann.aclrtMemcpy(
            reinterpret_cast<uint8_t *>(v2b_proj_b_tiled_dev_) + static_cast<size_t>(r) * pb_bytes,
            pb_bytes, v2_proj_b_f16_dev_, pb_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE);
    }

    // Tile 2x2 causal mask across MB streams
    std::vector<uint16_t> mask_b(static_cast<size_t>(MB) * 4);
    for (int b = 0; b < MB; ++b) {
        mask_b[b * 4 + 0] = 0x0000U; mask_b[b * 4 + 1] = 0xFC00U;
        mask_b[b * 4 + 2] = 0x0000U; mask_b[b * 4 + 3] = 0x0000U;
    }
    g_cann.aclrtMemcpy(v2b_t2_causal_mask_dev_, mask_b.size() * E,
                       mask_b.data(), mask_b.size() * E, ACL_MEMCPY_HOST_TO_DEVICE);

    // Precompute T=2 pos & slot arrays + per-pos decode pos & slot arrays
    std::vector<int32_t> pos_t2(T2), slot_t2(T2);
    for (int b = 0; b < MB; ++b) {
        pos_t2[2 * b + 0]  = 0;
        pos_t2[2 * b + 1]  = 1;
        slot_t2[2 * b + 0] = b * MAX_SEQ + 0;
        slot_t2[2 * b + 1] = b * MAX_SEQ + 1;
    }
    g_cann.aclrtMemcpy(v2b_pos_t2_dev_, pos_t2.size() * sizeof(int32_t),
                       pos_t2.data(), pos_t2.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    g_cann.aclrtMemcpy(v2b_slot_t2_dev_, slot_t2.size() * sizeof(int32_t),
                       slot_t2.data(), slot_t2.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int32_t> pos_steps(static_cast<size_t>(MAX_SEQ) * MB);
    std::vector<int32_t> slot_steps(static_cast<size_t>(MAX_SEQ) * MB);
    for (int p = 0; p < MAX_SEQ; ++p) {
        for (int b = 0; b < MB; ++b) {
            pos_steps[static_cast<size_t>(p) * MB + b]  = p;
            slot_steps[static_cast<size_t>(p) * MB + b] = b * MAX_SEQ + p;
        }
    }
    g_cann.aclrtMemcpy(v2b_pos_steps_dev_, pos_steps.size() * sizeof(int32_t),
                       pos_steps.data(), pos_steps.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    g_cann.aclrtMemcpy(v2b_slot_steps_dev_, slot_steps.size() * sizeof(int32_t),
                       slot_steps.data(), slot_steps.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    v2b_k_cache_dev_.assign(n_layers_, nullptr);
    v2b_v_cache_dev_.assign(n_layers_, nullptr);
    const size_t kv_bytes = static_cast<size_t>(MB) * MAX_SEQ * kv_dim_ * E;
    for (int il = 0; il < n_layers_; ++il) {
        alloc_dev(&v2b_k_cache_dev_[static_cast<size_t>(il)], kv_bytes);
        alloc_dev(&v2b_v_cache_dev_[static_cast<size_t>(il)], kv_bytes);
    }

    v2b_max_b_ = MB;
    return true;
}

void CpCannEngine::run_v2_cp_batch_prefill2_(int B) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                          ? active_layers_
                          : n_layers_;
    const int T2 = 2 * B;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    aiv.launch_dynamic_quant_f16_i8(
        stream_, v2b_in_pair_dev_, v2b_act_i8_dev_, v2b_act_sc_dev_, T2, talker_hidden_);
    {
        aclTensor *t_in_i8  = cp_t2d(v2b_act_i8_dev_, T2, talker_hidden_, ACL_INT8);
        aclTensor *t_in_sc  = cp_t1d(v2b_act_sc_dev_, T2, ACL_FLOAT);
        aclTensor *t_res_2d = cp_t2d(v2b_res_dev_, T2, cp_hidden_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_in_i8, t_in_sc, v2_proj_w8a8_, t_res_2d);
        g_cann.aclDestroyTensor(t_in_i8);
        g_cann.aclDestroyTensor(t_in_sc);
        g_cann.aclDestroyTensor(t_res_2d);
    }

    aclTensor *t_x_i8_h     = cp_t2d(v2b_act_i8_dev_, T2, cp_hidden_, ACL_INT8);
    aclTensor *t_x_i8_q     = cp_t2d(v2b_act_i8_dev_, T2, q_dim_,     ACL_INT8);
    aclTensor *t_x_i8_inter = cp_t2d(v2b_act_i8_dev_, T2, inter_,     ACL_INT8);
    aclTensor *t_x_sc       = cp_t1d(v2b_act_sc_dev_, T2, ACL_FLOAT);
    aclTensor *t_qkv_out    = cp_t2d(v2b_qkv_dev_, T2, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = cp_t2d(v2b_o_dev_, T2, cp_hidden_, ACL_FLOAT16);
    aclTensor *t_gu_out     = cp_t2d(v2b_gu_dev_, T2, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = cp_t2d(v2b_ffn_dev_, T2, cp_hidden_, ACL_FLOAT16);

    int64_t q_shape[4]   = {B, 2, n_heads_, head_dim_};
    int64_t q_strides[4] = {static_cast<int64_t>(2) * q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = cp_make_tensor(v2b_q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = cp_make_tensor(v2b_attn_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    int64_t pse_shape[4]   = {B, n_heads_, 2, 2};
    int64_t pse_strides[4] = {4, 0, 2, 1};
    aclTensor *t_pse = cp_make_tensor(v2b_t2_causal_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);

    for (int il = 0; il < n_run; ++il) {
        const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
        const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2b_proj_b_tiled_dev_, v2b_res_dev_, lw_raw.input_ln_w,
                nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
                T2, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2b_ffn_dev_, v2b_res_dev_, lw_raw.input_ln_w,
                nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
                T2, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.qkv_w8a8, t_qkv_out);

        aiv.launch_qk_norm_rope_kv_write(
            stream_, v2b_qkv_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            v2b_pos_t2_dev_, v2b_slot_t2_dev_,
            v2b_q_dev_, v2b_k_cache_dev_[static_cast<size_t>(il)],
            v2b_v_cache_dev_[static_cast<size_t>(il)],
            T2, n_heads_, n_kv_, head_dim_, eps_);

        {
            int64_t kv_shape[4]   = {B, 2, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(MAX_SEQ) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = cp_make_tensor(v2b_k_cache_dev_[static_cast<size_t>(il)],
                                            4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = cp_make_tensor(v2b_v_cache_dev_[static_cast<size_t>(il)],
                                            4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
            aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
            uint64_t fa_ws = 0;
            aclOpExecutor *fa_exec = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q_bsnd, t_kl, t_vl,
                t_pse, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_heads_, fa_scale, 65535, 65535, layout,
                n_kv_, 0, /*innerPrecise=*/2, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace(static_cast<size_t>(fa_ws));
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        aiv.launch_dynamic_quant_f16_i8(
            stream_, v2b_attn_dev_, v2b_act_i8_dev_, v2b_act_sc_dev_, T2, q_dim_);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw_v2.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, v2b_o_dev_, v2b_res_dev_, lw_raw.post_ln_w,
            nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
            T2, cp_hidden_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, v2b_gu_dev_, nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
            T2, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw_v2.down_w8a8, t_ffn_out);
    }

    // Final Residual Add + RMSNorm + INT8 Quant ONLY on pos 1 (odd row 2*b + 1)
    // packed directly into v2b_act_i8_dev_[b] & v2b_act_sc_dev_[b] for g=0 lm_head!
    for (int b = 0; b < B; ++b) {
        const size_t odd_off = static_cast<size_t>(2 * b + 1) * cp_hidden_;
        void *ffn_r = reinterpret_cast<uint16_t *>(v2b_ffn_dev_) + odd_off;
        void *res_r = reinterpret_cast<uint16_t *>(v2b_res_dev_) + odd_off;
        void *i8_o  = reinterpret_cast<int8_t *>(v2b_act_i8_dev_) + static_cast<size_t>(b) * cp_hidden_;
        void *sc_o  = reinterpret_cast<float *>(v2b_act_sc_dev_) + b;
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_r, res_r, final_norm_w_dev_,
            nullptr, i8_o, sc_o,
            1, cp_hidden_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
    }

    g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_h);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

void CpCannEngine::run_v2_cp_batch_step_(int B, int pos) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                          ? active_layers_
                          : n_layers_;
    const int seq_len = pos + 1;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    (void)seq_len; (void)layout;

    void *pos_ptr  = reinterpret_cast<int32_t *>(v2b_pos_steps_dev_)  + static_cast<size_t>(pos) * v2b_max_b_;
    void *slot_ptr = reinterpret_cast<int32_t *>(v2b_slot_steps_dev_) + static_cast<size_t>(pos) * v2b_max_b_;
    (void)slot_ptr;

    const bool have_proj_emb = !v2_proj_codec_embs_f16_dev_.empty() &&
                               v2_proj_codec_embs_f16_dev_[0] != nullptr;
    if (!have_proj_emb) {
        aiv.launch_dynamic_quant_f16_i8(
            stream_, v2b_cp_next_in_dev_, v2b_act_i8_dev_, v2b_act_sc_dev_, B, talker_hidden_);
        aclTensor *t_in_i8  = cp_t2d(v2b_act_i8_dev_, B, talker_hidden_, ACL_INT8);
        aclTensor *t_in_sc  = cp_t1d(v2b_act_sc_dev_, B, ACL_FLOAT);
        aclTensor *t_res_2d = cp_t2d(v2b_res_dev_, B, cp_hidden_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_in_i8, t_in_sc, v2_proj_w8a8_, t_res_2d);
        g_cann.aclDestroyTensor(t_in_i8);
        g_cann.aclDestroyTensor(t_in_sc);
        g_cann.aclDestroyTensor(t_res_2d);
    }

    aclTensor *t_x_i8_h     = cp_t2d(v2b_act_i8_dev_, B, cp_hidden_, ACL_INT8);
    aclTensor *t_x_i8_q     = cp_t2d(v2b_act_i8_dev_, B, q_dim_,     ACL_INT8);
    aclTensor *t_x_i8_inter = cp_t2d(v2b_act_i8_dev_, B, inter_,     ACL_INT8);
    aclTensor *t_x_sc       = cp_t1d(v2b_act_sc_dev_, B, ACL_FLOAT);
    aclTensor *t_qkv_out    = cp_t2d(v2b_qkv_dev_, B, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = cp_t2d(v2b_o_dev_, B, cp_hidden_, ACL_FLOAT16);
    aclTensor *t_gu_out     = cp_t2d(v2b_gu_dev_, B, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = cp_t2d(v2b_ffn_dev_, B, cp_hidden_, ACL_FLOAT16);

    int64_t q_shape[4]   = {B, 1, n_heads_, head_dim_};
    int64_t q_strides[4] = {q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = cp_make_tensor(v2b_q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = cp_make_tensor(v2b_attn_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    for (int il = 0; il < n_run; ++il) {
        const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
        const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];

        if (il == 0) {
            if (have_proj_emb) {
                aiv.launch_add_rmsnorm_quant_i8(
                    stream_, v2b_res_dev_, nullptr, lw_raw.input_ln_w,
                    nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
                    B, cp_hidden_, eps_, qwen_aiv::FLAG_EMIT_I8);
            } else {
                aiv.launch_add_rmsnorm_quant_i8(
                    stream_, v2b_proj_b_tiled_dev_, v2b_res_dev_, lw_raw.input_ln_w,
                    nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
                    B, cp_hidden_, eps_,
                    qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
            }
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, v2b_ffn_dev_, v2b_res_dev_, lw_raw.input_ln_w,
                nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
                B, cp_hidden_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.qkv_w8a8, t_qkv_out);

        // Replace QKNormRoPEKV + FIAv2 (75x FIAv2!) with 1 fused 48-core AIV kernel!
        aiv.launch_qk_rope_flashdecode_f16(
            stream_, v2b_qkv_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_, pos_ptr,
            v2b_k_cache_dev_[static_cast<size_t>(il)],
            v2b_v_cache_dev_[static_cast<size_t>(il)],
            v2b_attn_dev_,
            B, n_heads_, n_kv_, head_dim_, MAX_SEQ, eps_, static_cast<float>(fa_scale));

        aiv.launch_dynamic_quant_f16_i8(
            stream_, v2b_attn_dev_, v2b_act_i8_dev_, v2b_act_sc_dev_, B, q_dim_);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw_v2.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, v2b_o_dev_, v2b_res_dev_, lw_raw.post_ln_w,
            nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
            B, cp_hidden_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_h, t_x_sc, lw_v2.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, v2b_gu_dev_, nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
            B, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw_v2.down_w8a8, t_ffn_out);
    }

    aiv.launch_add_rmsnorm_quant_i8(
        stream_, v2b_ffn_dev_, v2b_res_dev_, final_norm_w_dev_,
        nullptr, v2b_act_i8_dev_, v2b_act_sc_dev_,
        B, cp_hidden_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_h);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

// Batched 48-core AIV K16 + K12 CP step (5 kernels/layer + fused final_norm+lm_head!)
// Uses v2b_res_dev_ (first B*cp_hidden F16) and second half (next B*cp_hidden F16) as ping-pong!
void CpCannEngine::run_v2_batch_all_groups_ops_(int B, int top_k, float inv_temp, bool greedy) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const bool use_aiv_batch =
        (getenv("CP_BATCH_NO_AIV") == nullptr) &&
        B == 2 && head_dim_ == 128 &&
        v2_proj_w8a8_.w_rm_dev != nullptr &&
        !v2_layers_.empty() && v2_layers_[0].qkv_w8a8.w_rm_dev != nullptr &&
        !v2_lm_heads_.empty() && v2_lm_heads_[0].w_rm_dev != nullptr;

    if (use_aiv_batch) {
        const int n_run = (active_layers_ > 0 && active_layers_ < n_layers_)
                              ? active_layers_ : n_layers_;
        const int32_t qkv_dim = q_dim_ + 2 * kv_dim_;
        const float fa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        void *res_a = v2b_res_dev_;
        void *res_b = reinterpret_cast<uint16_t *>(v2b_res_dev_) + static_cast<size_t>(B) * cp_hidden_;

        auto run_aiv_b_step = [&](void *in_f16_dev, int pos, bool already_projected, int lm_head_g) {
            void *pos_ptr = reinterpret_cast<int32_t *>(v2b_pos_steps_dev_) + static_cast<size_t>(pos) * v2b_max_b_;
            void *res_cur = res_a;
            void *res_nxt = res_b;
            if (!already_projected) {
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, in_f16_dev, nullptr, nullptr, nullptr, nullptr,
                    v2_proj_w8a8_.w_rm_dev, v2_proj_w8a8_.scale_dev, res_cur,
                    B, cp_hidden_, talker_hidden_, eps_, 0);
            }
            for (int il = 0; il < n_run; ++il) {
                const auto &lw_raw = layer_w_[static_cast<size_t>(il)];
                const auto &lw_v2  = v2_layers_[static_cast<size_t>(il)];
                if (il == 0) {
                    if (already_projected) {
                        aiv.launch_norm_gemm_b_i8_f16(
                            stream_, res_cur, nullptr, nullptr, lw_raw.input_ln_w, nullptr,
                            lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2b_qkv_dev_,
                            B, qkv_dim, cp_hidden_, eps_, qwen_aiv::GEMV_FLAG_RMSNORM);
                    } else {
                        aiv.launch_norm_gemm_b_i8_f16(
                            stream_, v2b_proj_b_tiled_dev_, res_cur, res_nxt, lw_raw.input_ln_w, nullptr,
                            lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2b_qkv_dev_,
                            B, qkv_dim, cp_hidden_, eps_,
                            qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                        std::swap(res_cur, res_nxt);
                    }
                } else {
                    aiv.launch_norm_gemm_b_i8_f16(
                        stream_, v2b_ffn_dev_, res_cur, res_nxt, lw_raw.input_ln_w, nullptr,
                        lw_v2.qkv_w8a8.w_rm_dev, lw_v2.qkv_w8a8.scale_dev, v2b_qkv_dev_,
                        B, qkv_dim, cp_hidden_, eps_,
                        qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                    std::swap(res_cur, res_nxt);
                }
                aiv.launch_qk_rope_flashdecode_f16(
                    stream_, v2b_qkv_dev_, lw_raw.q_norm_w, lw_raw.k_norm_w,
                    rope_cos_dev_, rope_sin_dev_, pos_ptr,
                    v2b_k_cache_dev_[static_cast<size_t>(il)],
                    v2b_v_cache_dev_[static_cast<size_t>(il)],
                    v2b_attn_dev_,
                    B, n_heads_, n_kv_, head_dim_, MAX_SEQ, eps_, fa_scale);
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, v2b_attn_dev_, nullptr, nullptr, nullptr, nullptr,
                    lw_v2.o_w8a8.w_rm_dev, lw_v2.o_w8a8.scale_dev, v2b_o_dev_,
                    B, cp_hidden_, q_dim_, eps_, 0);
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, v2b_o_dev_, res_cur, res_nxt, lw_raw.post_ln_w, nullptr,
                    lw_v2.gate_up_w8a8.w_rm_dev, lw_v2.gate_up_w8a8.scale_dev, v2b_gu_dev_,
                    B, inter_, cp_hidden_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                std::swap(res_cur, res_nxt);
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, v2b_gu_dev_, nullptr, nullptr, nullptr, nullptr,
                    lw_v2.down_w8a8.w_rm_dev, lw_v2.down_w8a8.scale_dev, v2b_ffn_dev_,
                    B, cp_hidden_, inter_, eps_, 0);
            }
            if (lm_head_g >= 0 && lm_head_g < lm_head_n_groups_) {
                const auto &hw = v2_lm_heads_[static_cast<size_t>(lm_head_g)];
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, v2b_ffn_dev_, res_cur, nullptr, final_norm_w_dev_, nullptr,
                    hw.w_rm_dev, hw.scale_dev, v2b_logits_f16_dev_,
                    B, lm_head_vocab_size_, cp_hidden_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
            }
        };

        const bool have_proj_emb = !v2_proj_codec_embs_f16_dev_.empty() &&
                                   v2_proj_codec_embs_f16_dev_[0] != nullptr;
        const int64_t batch_bits = static_cast<int64_t>(B) << 16;

        void *in_talker = v2b_in_pair_dev_;
        void *in_g0     = reinterpret_cast<uint16_t *>(v2b_in_pair_dev_) + static_cast<size_t>(B) * talker_hidden_;
        run_aiv_b_step(in_talker, 0, false, -1);
        run_aiv_b_step(in_g0,     1, false,  0);

        for (int g = 0; g < lm_head_n_groups_; ++g) {
            int64_t sflags = batch_bits | qwen_aiv::CP_FLAG_ACCUM_TALKER;
            if (!greedy) sflags |= qwen_aiv::CP_FLAG_DO_SAMPLE;
            if (g < lm_head_n_groups_ - 1) sflags |= qwen_aiv::CP_FLAG_WRITE_CP_NXT;
            if (g == 0) sflags |= qwen_aiv::CP_FLAG_RESET_ACCUM;

            if (have_proj_emb) {
                aiv.launch_cp_sample_proj_accum_f16(
                    stream_,
                    v2b_logits_f16_dev_,
                    v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2_proj_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2b_step_seeds_dev_,
                    v2b_group_tokens_dev_,
                    res_a,
                    v2b_talker_accum_dev_,
                    lm_head_vocab_size_, talker_hidden_, cp_hidden_,
                    g, top_k, inv_temp, sflags);
            } else {
                aiv.launch_cp_sample_embed_accum(
                    stream_,
                    v2b_logits_f16_dev_,
                    v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                    v2b_group_tokens_dev_,
                    v2b_cp_next_in_dev_,
                    v2b_talker_accum_dev_,
                    v2b_step_seeds_dev_,
                    g, lm_head_vocab_size_, talker_hidden_,
                    top_k, inv_temp, sflags);
            }
            if (g < lm_head_n_groups_ - 1) {
                run_aiv_b_step(have_proj_emb ? res_a : v2b_cp_next_in_dev_,
                               g + 2, have_proj_emb, g + 1);
            }
        }
        return;
    }

    run_v2_cp_batch_prefill2_(B);

    aclTensor *t_h_i8   = cp_t2d(v2b_act_i8_dev_, B, cp_hidden_, ACL_INT8);
    aclTensor *t_h_sc   = cp_t1d(v2b_act_sc_dev_, B, ACL_FLOAT);
    aclTensor *t_logits = cp_t2d(v2b_logits_f16_dev_, B, lm_head_vocab_size_, ACL_FLOAT16);

    const int64_t batch_bits = static_cast<int64_t>(B) << 16;
    for (int g = 0; g < lm_head_n_groups_; ++g) {
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_h_i8, t_h_sc, v2_lm_heads_[static_cast<size_t>(g)], t_logits);

        int64_t sflags = batch_bits | qwen_aiv::CP_FLAG_ACCUM_TALKER;
        if (!greedy) sflags |= qwen_aiv::CP_FLAG_DO_SAMPLE;
        if (g < lm_head_n_groups_ - 1) sflags |= qwen_aiv::CP_FLAG_WRITE_CP_NXT;
        if (g == 0) sflags |= qwen_aiv::CP_FLAG_RESET_ACCUM;

        if (!v2_proj_codec_embs_f16_dev_.empty() && v2_proj_codec_embs_f16_dev_[0] != nullptr) {
            aiv.launch_cp_sample_proj_accum_f16(
                stream_,
                v2b_logits_f16_dev_,
                v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                v2_proj_codec_embs_f16_dev_[static_cast<size_t>(g)],
                v2b_step_seeds_dev_,
                v2b_group_tokens_dev_,
                v2b_res_dev_,
                v2b_talker_accum_dev_,
                lm_head_vocab_size_, talker_hidden_, cp_hidden_,
                g, top_k, inv_temp, sflags);
        } else {
            aiv.launch_cp_sample_embed_accum(
                stream_,
                v2b_logits_f16_dev_,
                v2_codec_embs_f16_dev_[static_cast<size_t>(g)],
                v2b_group_tokens_dev_,
                v2b_cp_next_in_dev_,
                v2b_talker_accum_dev_,
                v2b_step_seeds_dev_,
                g, lm_head_vocab_size_, talker_hidden_,
                top_k, inv_temp, sflags);
        }

        if (g < lm_head_n_groups_ - 1) {
            run_v2_cp_batch_step_(B, g + 2);
        }
    }

    g_cann.aclDestroyTensor(t_h_i8);
    g_cann.aclDestroyTensor(t_h_sc);
    g_cann.aclDestroyTensor(t_logits);
}

bool CpCannEngine::ensure_v2_batch_frame_graph_(int B, int top_k, float inv_temp, bool greedy) {
    uint32_t inv_bits = 0;
    std::memcpy(&inv_bits, &inv_temp, sizeof(inv_bits));
    aclmdlRI &slot = v2b_frame_graphs_[B];
    if (slot != nullptr &&
        v2b_graph_top_k_[B] == top_k &&
        v2b_graph_inv_t_[B] == inv_bits &&
        v2b_graph_greedy_[B] == greedy) {
        return true;
    }
    if (slot && g_cann.aclmdlRIDestroy) {
        g_cann.aclmdlRIDestroy(slot);
        slot = nullptr;
    }
    if (!g_cann.has_aclgraph() || getenv("TALKER_CP_NO_GRAPH") != nullptr) {
        return false;
    }

    run_v2_batch_all_groups_ops_(B, top_k, inv_temp, greedy);
    g_cann.aclrtSynchronizeStream(stream_);
    reset_workspace_retained_();

    if (g_cann.aclmdlRICaptureBegin(
            stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) != ACL_SUCCESS) {
        return false;
    }
    run_v2_batch_all_groups_ops_(B, top_k, inv_temp, greedy);
    aclmdlRI g = nullptr;
    if (g_cann.aclmdlRICaptureEnd(stream_, &g) != ACL_SUCCESS || g == nullptr) {
        if (g) g_cann.aclmdlRIDestroy(g);
        return false;
    }
    slot = g;
    v2b_graph_top_k_[B]  = top_k;
    v2b_graph_inv_t_[B]  = inv_bits;
    v2b_graph_greedy_[B] = greedy;
    printf("[cp_v2] Captured BATCHED SINGLE-GRAPH 15-group RVQ aclGraph (B=%d, top_k=%d, greedy=%d)\n",
           B, top_k, greedy ? 1 : 0);
    return true;
}

bool CpCannEngine::predict_all_groups_batch_from_dev_f16(
    int batch_size,
    void *talker_hidden_b_f16_dev,
    void *g0_emb_b_f16_dev,
    int *group_tokens_out_b15,
    int top_k, float temperature, bool do_sample,
    const uint64_t *seeds) {
    if (!has_zero_sync_graph() || !group_tokens_out_b15 || batch_size <= 0) return false;
    if (batch_size == 1) {
        return predict_all_groups_from_dev_f16(
            talker_hidden_b_f16_dev, g0_emb_b_f16_dev, group_tokens_out_b15,
            top_k, temperature, do_sample, seeds ? seeds[0] : 42ULL);
    }
    if (!ensure_v2_batch_buffers_(batch_size)) return false;

    const bool greedy   = (!do_sample || temperature <= 1e-5f || top_k <= 1);
    const float inv_t   = greedy ? 1.0f : (1.0f / temperature);
    const int eff_top_k = greedy ? 1 : std::max(1, std::min(top_k, 64));

    const size_t h_bytes = static_cast<size_t>(talker_hidden_) * sizeof(uint16_t);
    const bool use_aiv_batch =
        (getenv("CP_BATCH_NO_AIV") == nullptr) &&
        batch_size == 2 && head_dim_ == 128 &&
        v2_proj_w8a8_.w_rm_dev != nullptr &&
        !v2_layers_.empty() && v2_layers_[0].qkv_w8a8.w_rm_dev != nullptr &&
        !v2_lm_heads_.empty() && v2_lm_heads_[0].w_rm_dev != nullptr;
    if (use_aiv_batch) {
        // 2 bulk D2D copies (instead of 2*B copies): [h_0..h_{B-1}][g0_0..g0_{B-1}]
        const size_t bh_bytes = static_cast<size_t>(batch_size) * h_bytes;
        g_cann.aclrtMemcpyAsync(v2b_in_pair_dev_, bh_bytes, talker_hidden_b_f16_dev, bh_bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t *>(v2b_in_pair_dev_) + bh_bytes, bh_bytes,
                                g0_emb_b_f16_dev, bh_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    } else {
        for (int b = 0; b < batch_size; ++b) {
            uint8_t *dst_h  = reinterpret_cast<uint8_t *>(v2b_in_pair_dev_) + static_cast<size_t>(2 * b) * h_bytes;
            uint8_t *dst_g0 = dst_h + h_bytes;
            const uint8_t *src_h  = reinterpret_cast<const uint8_t *>(talker_hidden_b_f16_dev) + static_cast<size_t>(b) * h_bytes;
            const uint8_t *src_g0 = reinterpret_cast<const uint8_t *>(g0_emb_b_f16_dev) + static_cast<size_t>(b) * h_bytes;
            g_cann.aclrtMemcpyAsync(dst_h,  h_bytes, src_h,  h_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
            g_cann.aclrtMemcpyAsync(dst_g0, h_bytes, src_g0, h_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        }
    }
    g_cann.aclrtMemcpyAsync(v2b_step_seeds_dev_, static_cast<size_t>(batch_size) * sizeof(uint64_t),
                            seeds, static_cast<size_t>(batch_size) * sizeof(uint64_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (ensure_v2_batch_frame_graph_(batch_size, eff_top_k, inv_t, greedy)) {
        if (g_cann.aclmdlRIExecuteAsync(v2b_frame_graphs_[batch_size], stream_) != ACL_SUCCESS) {
            run_v2_batch_all_groups_ops_(batch_size, eff_top_k, inv_t, greedy);
        }
    } else {
        run_v2_batch_all_groups_ops_(batch_size, eff_top_k, inv_t, greedy);
    }

    g_cann.aclrtSynchronizeStream(stream_);
    std::vector<int32_t> tmp(static_cast<size_t>(batch_size) * 16);
    g_cann.aclrtMemcpy(tmp.data(), tmp.size() * sizeof(int32_t),
                       v2b_group_tokens_dev_, tmp.size() * sizeof(int32_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    for (int b = 0; b < batch_size; ++b) {
        for (int g = 0; g < lm_head_n_groups_; ++g) {
            group_tokens_out_b15[b * lm_head_n_groups_ + g] =
                static_cast<int>(tmp[static_cast<size_t>(b) * 16 + g]);
        }
    }
    return true;
}
