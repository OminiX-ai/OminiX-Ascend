#include "qwen_image21_dit.h"
#include "../qwen_tts/cp_cann_symbols.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace qimg21 {

namespace {
inline aclTensor *mk_t2d(void *p, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c}, st[2] = {c, 1};
    return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
}
inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}
inline aclTensor *mk_t4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
    int64_t s[4] = {d0, d1, d2, d3};
    int64_t st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
}

inline void run_mm_f16(aclrtStream stream, void *&ws, size_t &ws_cap,
                       void *a, void *b, void *out, int64_t M, int64_t K, int64_t N) {
    aclTensor *ta = mk_t2d(a, M, K, ACL_FLOAT16);
    aclTensor *tb = mk_t2d(b, K, N, ACL_FLOAT16);
    aclTensor *tc = mk_t2d(out, M, N, ACL_FLOAT16);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, /*cubeMathType=*/0, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnMm(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyTensor(ta);
    g_cann.aclDestroyTensor(tb);
    g_cann.aclDestroyTensor(tc);
}

inline void run_mm_f16_strided_out(aclrtStream stream, void *&ws, size_t &ws_cap,
                                   void *a, void *b, void *out_base, int64_t out_col_off, int64_t out_stride,
                                   int64_t M, int64_t K, int64_t N) {
    aclTensor *ta = mk_t2d(a, M, K, ACL_FLOAT16);
    aclTensor *tb = mk_t2d(b, K, N, ACL_FLOAT16);
    int64_t cs[2] = {M, N}, cst[2] = {out_stride, 1}, cstor[1] = {M * out_stride};
    aclTensor *tc = g_cann.aclCreateTensor(cs, 2, ACL_FLOAT16, cst, out_col_off, ACL_FORMAT_ND, cstor, 1, out_base);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, /*cubeMathType=*/0, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnMm(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyTensor(ta);
    g_cann.aclDestroyTensor(tb);
    g_cann.aclDestroyTensor(tc);
}
} // namespace

void QwenImage21DiT::destroy_step_graph_() {
    if (step_graph_ && g_cann.aclmdlRIDestroy) {
        g_cann.aclmdlRIDestroy(step_graph_);
    }
    step_graph_ = nullptr;
    graph_lat_ptr_ = nullptr;
    graph_out_ptr_ = nullptr;
    graph_ws_ptr_ = nullptr;
}

void QwenImage21DiT::release() {
    destroy_step_graph_();
    for (auto &L : opt_layers_) {
        qwen_cann::free_dev_ptr(L.norm_q_w);
        qwen_cann::free_dev_ptr(L.norm_k_w);
        L.qkv.release(); L.o.release(); L.gu.release(); L.dn.release();
    }
    opt_layers_.clear();
    for (auto &L : base_layers_) {
        qwen_cann::free_dev_ptr(L.norm_q_w); qwen_cann::free_dev_ptr(L.norm_k_w);
        qwen_cann::free_dev_ptr(L.to_q_t);   qwen_cann::free_dev_ptr(L.to_k_t);
        qwen_cann::free_dev_ptr(L.to_v_t);   qwen_cann::free_dev_ptr(L.to_o_t);
        qwen_cann::free_dev_ptr(L.gate_t);   qwen_cann::free_dev_ptr(L.proj_t);
        qwen_cann::free_dev_ptr(L.out_t);
    }
    base_layers_.clear();
    for (auto &p : k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : v_cache_dev_) qwen_cann::free_dev_ptr(p);
    k_cache_dev_.clear(); v_cache_dev_.clear(); kv_cache_cap_ = 0;

    qwen_cann::free_dev_ptr(img_in_t_);      qwen_cann::free_dev_ptr(proj_out_t_);
    qwen_cann::free_dev_ptr(txt_norm_w_);    qwen_cann::free_dev_ptr(txt_in1_t_);
    qwen_cann::free_dev_ptr(txt_in2_t_);     qwen_cann::free_dev_ptr(t_lin1_t_);
    qwen_cann::free_dev_ptr(t_lin2_t_);      qwen_cann::free_dev_ptr(mod_w_t_);
    qwen_cann::free_dev_ptr(norm_out_w_t_);

    qwen_cann::free_dev_ptr(t_emb256_dev_);  qwen_cann::free_dev_ptr(temb_dev_);
    qwen_cann::free_dev_ptr(temb_silu_dev_); qwen_cann::free_dev_ptr(mod_raw_dev_);
    qwen_cann::free_dev_ptr(nout_raw_dev_);
    qwen_cann::free_dev_ptr(mod_s1_p1_dev_); qwen_cann::free_dev_ptr(mod_g1_th_dev_);
    qwen_cann::free_dev_ptr(mod_s2_p1_dev_); qwen_cann::free_dev_ptr(mod_g2_th_dev_);
    qwen_cann::free_dev_ptr(mod_no_p1_dev_);
    qwen_cann::free_dev_ptr(mod_tbl_s1_); qwen_cann::free_dev_ptr(mod_tbl_g1_);
    qwen_cann::free_dev_ptr(mod_tbl_s2_); qwen_cann::free_dev_ptr(mod_tbl_g2_);
    qwen_cann::free_dev_ptr(mod_tbl_no_); mod_tbl_steps_ = 0;
    qwen_cann::free_dev_ptr(mod_s1_f16_dev_); qwen_cann::free_dev_ptr(mod_g1_f16_dev_);
    qwen_cann::free_dev_ptr(mod_s2_f16_dev_); qwen_cann::free_dev_ptr(mod_g2_f16_dev_);
    qwen_cann::free_dev_ptr(mod_no_f16_dev_);

    qwen_cann::free_dev_ptr(txt_proj_dev_);  qwen_cann::free_dev_ptr(h_dev_);
    qwen_cann::free_dev_ptr(delta_dev_);     qwen_cann::free_dev_ptr(norm_f16_dev_);
    qwen_cann::free_dev_ptr(act_i8_dev_);    qwen_cann::free_dev_ptr(act_sc_dev_);
    qwen_cann::free_dev_ptr(qkv_dev_);       qwen_cann::free_dev_ptr(q_dev_);
    qwen_cann::free_dev_ptr(attn_dev_);      qwen_cann::free_dev_ptr(gu_dev_);
    qwen_cann::free_dev_ptr(ln_mean_dev_);   qwen_cann::free_dev_ptr(ln_rstd_dev_);
    qwen_cann::free_dev_ptr(rope_cos_dev_);  qwen_cann::free_dev_ptr(rope_sin_dev_);
    qwen_cann::free_dev_ptr(block_mask_dev_);
    qwen_cann::free_dev_ptr(sp_tx1_dev_);    qwen_cann::free_dev_ptr(sp_rx1_dev_);
    qwen_cann::free_dev_ptr(sp_tx2_dev_);    qwen_cann::free_dev_ptr(sp_rx2_dev_);
    qwen_cann::free_dev_ptr(sp_pred0_loc_);  qwen_cann::free_dev_ptr(sp_pred0_full_);
    layout_ready_ = false;
    seq_cap_ = 0;
    sp_sl_cap_ = 0;
    ready_ = false;
}

bool QwenImage21DiT::init(const std::string &model_dir, bool baseline_mode,
                          aclrtStream stream, void *&ws, size_t &ws_cap,
                          int dev_id, int tp_rank, int tp_world, HcclComm hccl_comm,
                          int sp_rank, int sp_world, WeightLoadBarrier *load_barrier) {
    release();
    baseline_ = baseline_mode;
    dev_id_ = dev_id;
    sp_world_ = (sp_world > 1 && !baseline_mode) ? sp_world : 1;
    sp_rank_ = (sp_world_ > 1) ? sp_rank : 0;
    if (sp_world_ > 1) {
        if (sp_world_ != 2 && sp_world_ != 4 && sp_world_ != 8) {
            fprintf(stderr, "[qimg21_dit] unsupported sp_world=%d (must be 2, 4, or 8)\n", sp_world_);
            return false;
        }
        hl_ = N_HEADS_ / sp_world_;
        tp_world_ = 1;
        tp_rank_ = 0;
    } else {
        hl_ = N_HEADS_;
        tp_rank_ = tp_rank;
        tp_world_ = (tp_world > 0 && !baseline_mode) ? tp_world : 1;
    }
    hccl_comm_ = hccl_comm;
    n_heads_l_ = N_HEADS_ / tp_world_;
    d_l_ = n_heads_l_ * HD_;
    inter_l_ = INTER_ / tp_world_;
    stream_ = stream;
    ws_ptr_ = &ws;
    ws_cap_ptr_ = &ws_cap;

    auto t0 = std::chrono::high_resolution_clock::now();
    const bool sp_bcast = (sp_world_ > 1 && hccl_comm_ != nullptr && !baseline_);
    const bool is_loader = (!sp_bcast || sp_rank_ == 0);
    SafetensorsDir st;
    if (!st.open_dir(model_dir + "/transformer")) return false;

    auto bcast_dev = [&](void *&ptr, uint64_t count, HcclDataType dt, size_t elem_sz, int root = 0) -> bool {
        if (!sp_bcast) return true;
        if (sp_rank_ != root) {
            if (g_cann.aclrtMalloc(&ptr, static_cast<size_t>(count) * elem_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                return false;
            }
        }
        if (load_barrier && !load_barrier->arrive()) return false;
        return HcclBroadcast(ptr, count, dt, root, hccl_comm_, stream_) == HCCL_SUCCESS;
    };

    auto bcast_w8a8_nz = [&](int64_t K, int64_t N, qwen_cann::W8A8Weight &w, int root) -> bool {
        if (!sp_bcast) return true;
        const int64_t n_pad = (N + 15) & ~15LL;
        size_t nz_bytes = static_cast<size_t>(K) * static_cast<size_t>(N);
        const bool use_nz = g_cann.has_quant_matmul_nz();
        int64_t *dst_shape = nullptr;
        uint64_t dst_shape_sz = 0;
        int actual_fmt = 0;

        if (use_nz) {
            aclTensor *dummy_nd = qwen_cann::create_nd_tensor(*ws_ptr_, ACL_INT8, {K, N});
            if (!dummy_nd) return false;
            aclnnStatus st_c = g_cann.aclnnNpuFormatCastCalculateSizeAndFormat(
                dummy_nd, qwen_cann::kFormatFractalNz, static_cast<int>(ACL_INT8),
                &dst_shape, &dst_shape_sz, &actual_fmt);
            qwen_cann::destroy_tensor(dummy_nd);
            if (st_c != 0 || !dst_shape || dst_shape_sz == 0) {
                if (dst_shape) std::free(dst_shape);
                return false;
            }
            int64_t total_elems = 1;
            for (uint64_t i = 0; i < dst_shape_sz; ++i) total_elems *= dst_shape[i];
            nz_bytes = static_cast<size_t>(total_elems);
        }

        if (sp_rank_ != root) {
            w.release();
            w.K = K;
            w.N = N;
            if (g_cann.aclrtMalloc(&w.w_dev, nz_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
                g_cann.aclrtMalloc(&w.scale_dev, static_cast<size_t>(n_pad) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                if (dst_shape) std::free(dst_shape);
                w.release();
                return false;
            }
            w.scale_t = qwen_cann::create_nd_tensor(w.scale_dev, ACL_FLOAT, {N});
            if (use_nz) {
                std::vector<int64_t> view_dims = {K, N};
                std::vector<int64_t> view_strides = {N, 1};
                w.w_t = g_cann.aclCreateTensor(
                    view_dims.data(), 2, ACL_INT8, view_strides.data(), 0,
                    static_cast<aclFormat>(actual_fmt), dst_shape, dst_shape_sz, w.w_dev);
                w.is_nz = true;
            } else {
                w.w_t = qwen_cann::create_nd_tensor(w.w_dev, ACL_INT8, {K, N});
                w.is_nz = false;
            }
            if (!w.w_t || !w.scale_t) {
                if (dst_shape) std::free(dst_shape);
                w.release();
                return false;
            }
        }
        if (dst_shape) std::free(dst_shape);

        // A failed NZ cast falls back to ND locally. Broadcasting such a
        // buffer to a rank with NZ descriptors would silently change values.
        if (w.is_nz != use_nz || !w.w_dev || !w.scale_dev) return false;
        if (load_barrier && !load_barrier->arrive()) return false;
        if (HcclBroadcast(w.w_dev, static_cast<uint64_t>(nz_bytes), HCCL_DATA_TYPE_INT8, root, hccl_comm_, stream_) != HCCL_SUCCESS ||
            HcclBroadcast(w.scale_dev, static_cast<uint64_t>(n_pad), HCCL_DATA_TYPE_FP32, root, hccl_comm_, stream_) != HCCL_SUCCESS) {
            return false;
        }
        return true;
    };

    // Shared weights (note: txt_in.text_norm is ZeroCenterRMSNorm -> weight + 1.0f!)
    if (is_loader) {
        if (!st.upload_f16_dev("img_in.weight", img_in_t_, /*transpose_2d=*/true) ||
            !st.upload_f16_dev("proj_out.weight", proj_out_t_, true) ||
            !st.upload_f32_dev("txt_in.text_norm.weight", txt_norm_w_, /*add_bias=*/1.0f) ||
            !st.upload_f16_dev("txt_in.in_layer.weight", txt_in1_t_, true) ||
            !st.upload_f16_dev("txt_in.out_layer.weight", txt_in2_t_, true) ||
            !st.upload_f16_dev("time_text_embed.timestep_embedder.linear_1.weight", t_lin1_t_, true) ||
            !st.upload_f16_dev("time_text_embed.timestep_embedder.linear_2.weight", t_lin2_t_, true) ||
            !st.upload_f16_dev("modulation.1.weight", mod_w_t_, true) ||
            !st.upload_f16_dev("norm_out.linear.weight", norm_out_w_t_, true)) {
            fprintf(stderr, "[qimg21_dit] failed loading shared weights\n");
            return false;
        }
    }
    if (sp_bcast) {
        if (!bcast_dev(img_in_t_,     static_cast<uint64_t>(IN_CH_) * D_,   HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(proj_out_t_,   static_cast<uint64_t>(D_) * IN_CH_,   HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(txt_norm_w_,   static_cast<uint64_t>(D_),            HCCL_DATA_TYPE_FP32, sizeof(float)) ||
            !bcast_dev(txt_in1_t_,    static_cast<uint64_t>(D_) * D_,       HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(txt_in2_t_,    static_cast<uint64_t>(D_) * D_,       HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(t_lin1_t_,     static_cast<uint64_t>(256) * D_,      HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(t_lin2_t_,     static_cast<uint64_t>(D_) * D_,       HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(mod_w_t_,      static_cast<uint64_t>(D_) * 4 * D_,   HCCL_DATA_TYPE_FP16, sizeof(uint16_t)) ||
            !bcast_dev(norm_out_w_t_, static_cast<uint64_t>(D_) * D_,       HCCL_DATA_TYPE_FP16, sizeof(uint16_t))) {
            fprintf(stderr, "[qimg21_dit] failed broadcasting shared weights (rank %d/%d)\n", sp_rank_, sp_world_);
            return false;
        }
    }

    if (baseline_) {
        base_layers_.resize(N_LAYERS_);
        for (int il = 0; il < N_LAYERS_; ++il) {
            auto &L = base_layers_[il];
            std::string p = "transformer_blocks." + std::to_string(il) + ".";
            if (!st.upload_f32_dev(p + "attn.norm_q.weight", L.norm_q_w) ||
                !st.upload_f32_dev(p + "attn.norm_k.weight", L.norm_k_w) ||
                !st.upload_f16_dev(p + "attn.to_q.weight", L.to_q_t, true) ||
                !st.upload_f16_dev(p + "attn.to_k.weight", L.to_k_t, true) ||
                !st.upload_f16_dev(p + "attn.to_v.weight", L.to_v_t, true) ||
                !st.upload_f16_dev(p + "attn.to_out.0.weight", L.to_o_t, true) ||
                !st.upload_f16_dev(p + "img_mlp.gate_layer.weight", L.gate_t, true) ||
                !st.upload_f16_dev(p + "img_mlp.proj.weight", L.proj_t, true) ||
                !st.upload_f16_dev(p + "img_mlp.out.weight", L.out_t, true)) {
                fprintf(stderr, "[qimg21_dit] failed loading baseline layer %d\n", il);
                return false;
            }
        }
    } else {
        opt_layers_.resize(N_LAYERS_);
        auto load_layer = [&](int il) {
            auto &L = opt_layers_[il];
            std::string p = "transformer_blocks." + std::to_string(il) + ".";
            if (!st.upload_f32_dev(p + "attn.norm_q.weight", L.norm_q_w) ||
                !st.upload_f32_dev(p + "attn.norm_k.weight", L.norm_k_w) ||
                !st.upload_concat_w8a8_nz_slice(stream_, *ws_ptr_, *ws_cap_ptr_,
                    {p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight"}, L.qkv, tp_rank_, tp_world_, 0, 1) ||
                !st.upload_concat_w8a8_nz_slice(stream_, *ws_ptr_, *ws_cap_ptr_, {p + "attn.to_out.0.weight"}, L.o, 0, 1, tp_rank_, tp_world_) ||
                !st.upload_concat_w8a8_nz_slice(stream_, *ws_ptr_, *ws_cap_ptr_,
                    {p + "img_mlp.gate_layer.weight", p + "img_mlp.proj.weight"}, L.gu, tp_rank_, tp_world_, 0, 1) ||
                !st.upload_concat_w8a8_nz_slice(stream_, *ws_ptr_, *ws_cap_ptr_, {p + "img_mlp.out.weight"}, L.dn, 0, 1, tp_rank_, tp_world_)) {
                fprintf(stderr, "[qimg21_dit] failed loading opt layer %d (rank %d/%d)\n", il, tp_rank_, tp_world_);
                return false;
            }
            return true;
        };

        // SP ranks use identical full weights. Stage one distinct layer
        // per rank in parallel, then broadcast the finished NZ matrices
        // and scales in layer order. TP ranks still load their own shards.
        const int group = sp_bcast ? sp_world_ : 1;
        for (int base = 0; base < N_LAYERS_; base += group) {
            const int owned = base + (sp_bcast ? sp_rank_ : 0);
            if (owned < N_LAYERS_ && !load_layer(owned)) return false;
            if (!sp_bcast) continue;
            for (int root = 0; root < group && base + root < N_LAYERS_; ++root) {
                const int il = base + root;
                auto &L = opt_layers_[il];
                if (!bcast_dev(L.norm_q_w, static_cast<uint64_t>(HD_), HCCL_DATA_TYPE_FP32, sizeof(float), root) ||
                    !bcast_dev(L.norm_k_w, static_cast<uint64_t>(HD_), HCCL_DATA_TYPE_FP32, sizeof(float), root) ||
                    !bcast_w8a8_nz(D_, 3 * D_, L.qkv, root) ||
                    !bcast_w8a8_nz(D_, D_,     L.o, root) ||
                    !bcast_w8a8_nz(D_, 2 * INTER_, L.gu, root) ||
                    !bcast_w8a8_nz(INTER_, D_, L.dn, root)) {
                    fprintf(stderr, "[qimg21_dit] failed broadcasting opt layer %d (sp_rank %d/%d)\n", il, sp_rank_, sp_world_);
                    return false;
                }
            }
        }
    }
    if (g_cann.aclrtSynchronizeStream(stream_) != ACL_SUCCESS) return false;

    // Allocate modulation buffers
    auto alloc = [&](void *&p, size_t sz) -> bool {
        return g_cann.aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    };
    const size_t E = sizeof(uint16_t);
    if (!alloc(t_emb256_dev_,  2 * 256 * E) ||
        !alloc(temb_dev_,      2 * D_ * E) ||
        !alloc(temb_silu_dev_, 2 * D_ * E) ||
        !alloc(mod_raw_dev_,   2 * 4 * D_ * E) ||
        !alloc(nout_raw_dev_,  2 * D_ * E) ||
        !alloc(mod_s1_p1_dev_, 2 * D_ * sizeof(float)) ||
        !alloc(mod_g1_th_dev_, 2 * D_ * sizeof(float)) ||
        !alloc(mod_s2_p1_dev_, 2 * D_ * sizeof(float)) ||
        !alloc(mod_g2_th_dev_, 2 * D_ * sizeof(float)) ||
        !alloc(mod_no_p1_dev_, 2 * D_ * sizeof(float)) ||
        !alloc(mod_s1_f16_dev_, 2 * D_ * E) ||
        !alloc(mod_g1_f16_dev_, 2 * D_ * E) ||
        !alloc(mod_s2_f16_dev_, 2 * D_ * E) ||
        !alloc(mod_g2_f16_dev_, 2 * D_ * E) ||
        !alloc(mod_no_f16_dev_, 2 * D_ * E)) {
        return false;
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[qimg21_dit] loaded 32L QwenImage21Transformer2DModel (%s, tp=%d sp=%d dev=%d) in %.1f ms\n",
            baseline_ ? "BASELINE FP16 EAGER" : "OPTIMIZED W8A8_NZ + PREFIX_KV + AIV + ACLGRAPH",
            tp_world_, sp_world_, dev_id_, ms);
    ready_ = true;
    return true;
}

bool QwenImage21DiT::ensure_seq_bufs_(int S_tot) {
    const int sl0 = (sp_world_ > 1) ? ((((S_tot + sp_world_ - 1) / sp_world_) + 7) & ~7) : S_tot;
    if (static_cast<size_t>(S_tot) <= seq_cap_ &&
        (sp_world_ <= 1 || static_cast<size_t>(sl0) <= sp_sl_cap_)) {
        return true;
    }
    destroy_step_graph_();
    layout_ready_ = false;
    seq_cap_ = 0;
    sp_sl_cap_ = 0;

    qwen_cann::free_dev_ptr(txt_proj_dev_);  qwen_cann::free_dev_ptr(h_dev_);
    qwen_cann::free_dev_ptr(delta_dev_);     qwen_cann::free_dev_ptr(norm_f16_dev_);
    qwen_cann::free_dev_ptr(act_i8_dev_);    qwen_cann::free_dev_ptr(act_sc_dev_);
    qwen_cann::free_dev_ptr(qkv_dev_);       qwen_cann::free_dev_ptr(q_dev_);
    qwen_cann::free_dev_ptr(attn_dev_);      qwen_cann::free_dev_ptr(gu_dev_);
    qwen_cann::free_dev_ptr(ln_mean_dev_);   qwen_cann::free_dev_ptr(ln_rstd_dev_);
    qwen_cann::free_dev_ptr(rope_cos_dev_);  qwen_cann::free_dev_ptr(rope_sin_dev_);
    qwen_cann::free_dev_ptr(block_mask_dev_);
    qwen_cann::free_dev_ptr(sp_tx1_dev_);    qwen_cann::free_dev_ptr(sp_rx1_dev_);
    qwen_cann::free_dev_ptr(sp_tx2_dev_);    qwen_cann::free_dev_ptr(sp_rx2_dev_);
    qwen_cann::free_dev_ptr(sp_pred0_loc_);  qwen_cann::free_dev_ptr(sp_pred0_full_);
    for (auto &p : k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : v_cache_dev_) qwen_cann::free_dev_ptr(p);
    k_cache_dev_.clear(); v_cache_dev_.clear();

    const size_t E = sizeof(uint16_t);
    const size_t S = static_cast<size_t>(S_tot);
    const size_t SL_cap = static_cast<size_t>(sl0);
    const size_t act_rows = (sp_world_ > 1) ? std::max(S, SL_cap) : S;
    const size_t kv_d = (sp_world_ > 1) ? static_cast<size_t>(hl_ * HD_) : static_cast<size_t>(d_l_);
    auto alloc = [&](void *&p, size_t sz) -> bool {
        return g_cann.aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    };
    if (!alloc(txt_proj_dev_,   S * D_ * E) ||
        !alloc(h_dev_,          act_rows * D_ * E) ||
        !alloc(delta_dev_,      act_rows * D_ * E) ||
        !alloc(norm_f16_dev_,   act_rows * D_ * E) ||
        !alloc(act_i8_dev_,     act_rows * std::max(D_, inter_l_)) ||
        !alloc(act_sc_dev_,     (act_rows + 128) * sizeof(float)) ||
        !alloc(qkv_dev_,        act_rows * 3 * d_l_ * E) ||
        !alloc(q_dev_,          S * kv_d * E) ||
        !alloc(attn_dev_,       S * kv_d * E) ||
        !alloc(gu_dev_,         act_rows * 2 * inter_l_ * E) ||
        !alloc(ln_mean_dev_,    S * sizeof(float)) ||
        !alloc(ln_rstd_dev_,    S * sizeof(float)) ||
        !alloc(rope_cos_dev_,   S * HD_ * sizeof(float)) ||
        !alloc(rope_sin_dev_,   S * HD_ * sizeof(float)) ||
        !alloc(block_mask_dev_, S * S)) {
        return false;
    }

    if (sp_world_ > 1) {
        const size_t sc_stride = static_cast<size_t>((hl_ + 7) & ~7);
        const size_t c1_bytes  = static_cast<size_t>(sp_world_) * 3 * SL_cap * (static_cast<size_t>(hl_ * HD_) + sc_stride * 2);
        const size_t c2_bytes  = static_cast<size_t>(sp_world_) * SL_cap * (static_cast<size_t>(hl_ * HD_) + sc_stride * 2);
        if (!alloc(sp_tx1_dev_,    c1_bytes) ||
            !alloc(sp_rx1_dev_,    c1_bytes) ||
            !alloc(sp_tx2_dev_,    c2_bytes) ||
            !alloc(sp_rx2_dev_,    c2_bytes) ||
            !alloc(sp_pred0_loc_,  SL_cap * IN_CH_ * E) ||
            !alloc(sp_pred0_full_, static_cast<size_t>(sp_world_) * SL_cap * IN_CH_ * E)) {
            return false;
        }
        sp_sl_cap_ = SL_cap;
    }

    const int n_kv_layers = baseline_ ? 1 : N_LAYERS_;
    k_cache_dev_.resize(n_kv_layers, nullptr);
    v_cache_dev_.resize(n_kv_layers, nullptr);
    for (int il = 0; il < n_kv_layers; ++il) {
        if (!alloc(k_cache_dev_[il], S * kv_d * E) ||
            !alloc(v_cache_dev_[il], S * kv_d * E)) {
            return false;
        }
    }
    seq_cap_ = S;
    kv_cache_cap_ = S;
    return true;
}

bool QwenImage21DiT::prepare_generation(void *txt_hidden_f16_dev, int L_txt, int lat_H, int lat_W) {
    if (!ready_ || L_txt <= 0 || lat_H <= 0 || lat_W <= 0) return false;
    if (L_txt_ != L_txt || lat_H_ != lat_H || lat_W_ != lat_W) {
        layout_ready_ = false;
        destroy_step_graph_();
    }
    L_txt_ = L_txt;
    lat_H_ = lat_H;
    lat_W_ = lat_W;
    S_img_ = lat_H * lat_W;
    S_tot_ = L_txt + S_img_;
    if (sp_world_ > 1) {
        SL0_    = (((S_tot_ + sp_world_ - 1) / sp_world_) + 7) & ~7;
        SL_img_ = (((S_img_ + sp_world_ - 1) / sp_world_) + 7) & ~7;
    } else {
        SL0_    = S_tot_;
        SL_img_ = S_img_;
    }
    if (!ensure_seq_bufs_(S_tot_)) return false;

    // 1. Project text embeddings ONCE: txt_in = out_layer(GELU_tanh(in_layer(ZeroCenterRMSNorm(txt))))
    auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
    aiv.launch_rmsnorm_quant_i8_f16(
        stream_, txt_hidden_f16_dev, nullptr, txt_norm_w_,
        norm_f16_dev_, nullptr, nullptr, L_txt_, D_, EPS_, RQ_DO_RMSNORM | RQ_EMIT_F16);
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, txt_in1_t_, delta_dev_, L_txt_, D_, D_);
    // GELU(tanh) on [L_txt, D] F16
    {
        aclTensor *tg = mk_t1d(delta_dev_, static_cast<int64_t>(L_txt_) * D_, ACL_FLOAT16);
        uint64_t gw = 0; aclOpExecutor *ge = nullptr;
        if (g_cann.aclnnGeluV2GetWorkspaceSize && g_cann.aclnnGeluV2) {
            g_cann.aclnnGeluV2GetWorkspaceSize(tg, 1LL, tg, &gw, &ge);
            qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, gw);
            g_cann.aclnnGeluV2(gw > 0 ? *ws_ptr_ : nullptr, gw, ge, stream_);
        } else {
            g_cann.aclnnGeluGetWorkspaceSize(tg, tg, &gw, &ge);
            qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, gw);
            g_cann.aclnnGelu(gw > 0 ? *ws_ptr_ : nullptr, gw, ge, stream_);
        }
        g_cann.aclDestroyTensor(tg);
    }
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, delta_dev_, txt_in2_t_, txt_proj_dev_, L_txt_, D_, D_);

    if (layout_ready_) return g_cann.aclrtSynchronizeStream(stream_) == ACL_SUCCESS;

    // 2. Precompute exact 3D Axial Complex-Pair RoPE [S_tot_, 128] for axes_dims=[16, 56, 56], theta=10000
    const int axes[3] = {16, 56, 56};
    std::vector<double> inv_f[3];
    for (int a = 0; a < 3; ++a) {
        inv_f[a].resize(axes[a] / 2);
        for (int k = 0; k < axes[a] / 2; ++k) {
            inv_f[a][k] = 1.0 / std::pow(10000.0, (2.0 * k) / static_cast<double>(axes[a]));
        }
    }
    std::vector<float> cos_h(static_cast<size_t>(S_tot_) * HD_);
    std::vector<float> sin_h(static_cast<size_t>(S_tot_) * HD_);
    const int h_start = -(lat_H_ - lat_H_ / 2);
    const int w_start = -(lat_W_ - lat_W_ / 2);

    for (int s = 0; s < S_tot_; ++s) {
        int idx3[3];
        int first[3] = {s, s, s};
        if (s < L_txt_) {
            idx3[0] = s; idx3[1] = s; idx3[2] = s;
        } else {
            int p = s - L_txt_;
            int y = p / lat_W_;
            int x = p % lat_W_;
            idx3[0] = L_txt_;
            idx3[1] = h_start + y;
            idx3[2] = w_start + x;
            // Image tokens share one time coordinate, one height per row
            // and one width per column. Evaluate sin/cos once per coordinate.
            first[0] = L_txt_;
            first[1] = s - x;
            first[2] = L_txt_ + x;
        }
        int col = 0;
        for (int a = 0; a < 3; ++a) {
            if (first[a] != s) {
                const size_t dst = static_cast<size_t>(s) * HD_ + col;
                const size_t src = static_cast<size_t>(first[a]) * HD_ + col;
                std::memcpy(&cos_h[dst], &cos_h[src], axes[a] * sizeof(float));
                std::memcpy(&sin_h[dst], &sin_h[src], axes[a] * sizeof(float));
                col += axes[a];
                continue;
            }
            for (int k = 0; k < axes[a] / 2; ++k) {
                double ang = static_cast<double>(idx3[a]) * inv_f[a][k];
                float c = static_cast<float>(std::cos(ang));
                float sv = static_cast<float>(std::sin(ang));
                cos_h[static_cast<size_t>(s) * HD_ + col]     = c;
                cos_h[static_cast<size_t>(s) * HD_ + col + 1] = c;
                sin_h[static_cast<size_t>(s) * HD_ + col]     = -sv;
                sin_h[static_cast<size_t>(s) * HD_ + col + 1] = +sv;
                col += 2;
            }
        }
    }
    // Only the text prefix has masked entries. Clear the image rows on
    // device instead of building and uploading a quadratic host buffer.
    const size_t side = static_cast<size_t>(S_tot_);
    std::vector<uint8_t> text_mask(static_cast<size_t>(L_txt_) * side, 0);
    for (int q = 0; q < L_txt_; ++q) {
        std::memset(text_mask.data() + q * side + q + 1, 1, side - q - 1);
    }
    const size_t rope_bytes = cos_h.size() * sizeof(float);
    const size_t mask_bytes = side * side;
    const bool queued =
        g_cann.aclrtMemcpyAsync(rope_cos_dev_, rope_bytes, cos_h.data(), rope_bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_) == ACL_SUCCESS &&
        g_cann.aclrtMemcpyAsync(rope_sin_dev_, rope_bytes, sin_h.data(), rope_bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_) == ACL_SUCCESS &&
        aclrtMemsetAsync(block_mask_dev_, mask_bytes, 0, mask_bytes, stream_) == ACL_SUCCESS &&
        g_cann.aclrtMemcpyAsync(block_mask_dev_, mask_bytes, text_mask.data(), text_mask.size(),
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_) == ACL_SUCCESS;
    // Drain queued transfers before releasing the host buffers on error too.
    layout_ready_ = g_cann.aclrtSynchronizeStream(stream_) == ACL_SUCCESS && queued;
    return layout_ready_;
}

bool QwenImage21DiT::compute_modulation_(float sigma) {
    // Row 0 = current timestep (sigma * 1000.0), Row 1 = t=0 (for causal_condition text tokens!)
    constexpr int TDIM = 256;
    constexpr int HALF = TDIM / 2;
    uint16_t t_h16[2 * TDIM];
    __fp16 *tp = reinterpret_cast<__fp16 *>(t_h16);
    const double ts[2] = {static_cast<double>(sigma) * 1000.0, 0.0};
    for (int r = 0; r < 2; ++r) {
        for (int k = 0; k < HALF; ++k) {
            double freq = std::exp(-std::log(10000.0) * static_cast<double>(k) / static_cast<double>(HALF));
            double arg  = ts[r] * freq;
            tp[r * TDIM + k]        = static_cast<__fp16>(std::cos(arg));
            tp[r * TDIM + HALF + k] = static_cast<__fp16>(std::sin(arg));
        }
    }
    g_cann.aclrtMemcpy(t_emb256_dev_, sizeof(t_h16), t_h16, sizeof(t_h16), ACL_MEMCPY_HOST_TO_DEVICE);

    // temb = linear_2(SiLU(linear_1(t_emb256)))
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, t_emb256_dev_, t_lin1_t_, temb_dev_, 2, TDIM, D_);
    {
        aclTensor *ti = mk_t1d(temb_dev_, 2 * D_, ACL_FLOAT16);
        aclTensor *to = mk_t1d(temb_silu_dev_, 2 * D_, ACL_FLOAT16);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnSiluGetWorkspaceSize(ti, to, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnSilu(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
    }
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, temb_silu_dev_, t_lin2_t_, temb_dev_, 2, D_, D_);
    {
        aclTensor *ti = mk_t1d(temb_dev_, 2 * D_, ACL_FLOAT16);
        aclTensor *to = mk_t1d(temb_silu_dev_, 2 * D_, ACL_FLOAT16);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnSiluGetWorkspaceSize(ti, to, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnSilu(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
    }
    // mod_raw [2, 16384], nout_raw [2, 4096]
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, temb_silu_dev_, mod_w_t_, mod_raw_dev_, 2, D_, 4 * D_);
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, temb_silu_dev_, norm_out_w_t_, nout_raw_dev_, 2, D_, D_);
    g_cann.aclrtSynchronizeStream(stream_);

    // Tiny 80 KB D2H -> compute exact FP32 (1+scale) and tanh(gate) -> H2D (takes < 0.08ms!)
    std::vector<uint16_t> mraw(2 * 4 * D_), nraw(2 * D_);
    g_cann.aclrtMemcpy(mraw.data(), mraw.size() * 2, mod_raw_dev_, mraw.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
    g_cann.aclrtMemcpy(nraw.data(), nraw.size() * 2, nout_raw_dev_, nraw.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> s1(2 * D_), g1(2 * D_), s2(2 * D_), g2(2 * D_), no(2 * D_);
    const __fp16 *mp = reinterpret_cast<const __fp16 *>(mraw.data());
    const __fp16 *np = reinterpret_cast<const __fp16 *>(nraw.data());
    for (int r = 0; r < 2; ++r) {
        const __fp16 *row = mp + r * 4 * D_;
        for (int d = 0; d < D_; ++d) {
            s1[r * D_ + d] = 1.0f + static_cast<float>(row[0 * D_ + d]);
            g1[r * D_ + d] = std::tanh(static_cast<float>(row[1 * D_ + d]));
            s2[r * D_ + d] = 1.0f + static_cast<float>(row[2 * D_ + d]);
            g2[r * D_ + d] = std::tanh(static_cast<float>(row[3 * D_ + d]));
            no[r * D_ + d] = 1.0f + static_cast<float>(np[r * D_ + d]);
        }
    }
    const size_t fb = static_cast<size_t>(2) * D_ * sizeof(float);
    g_cann.aclrtMemcpyAsync(mod_s1_p1_dev_, fb, s1.data(), fb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_g1_th_dev_, fb, g1.data(), fb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_s2_p1_dev_, fb, s2.data(), fb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_g2_th_dev_, fb, g2.data(), fb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_no_p1_dev_, fb, no.data(), fb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (baseline_) {
        std::vector<uint16_t> s1h(2 * D_), g1h(2 * D_), s2h(2 * D_), g2h(2 * D_), noh(2 * D_);
        for (int i = 0; i < 2 * D_; ++i) {
            reinterpret_cast<__fp16 *>(s1h.data())[i] = static_cast<__fp16>(s1[i]);
            reinterpret_cast<__fp16 *>(g1h.data())[i] = static_cast<__fp16>(g1[i]);
            reinterpret_cast<__fp16 *>(s2h.data())[i] = static_cast<__fp16>(s2[i]);
            reinterpret_cast<__fp16 *>(g2h.data())[i] = static_cast<__fp16>(g2[i]);
            reinterpret_cast<__fp16 *>(noh.data())[i] = static_cast<__fp16>(no[i]);
        }
        const size_t hb = static_cast<size_t>(2) * D_ * sizeof(uint16_t);
        g_cann.aclrtMemcpyAsync(mod_s1_f16_dev_, hb, s1h.data(), hb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(mod_g1_f16_dev_, hb, g1h.data(), hb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(mod_s2_f16_dev_, hb, s2h.data(), hb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(mod_g2_f16_dev_, hb, g2h.data(), hb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(mod_no_f16_dev_, hb, noh.data(), hb, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }
    return true;
}

bool QwenImage21DiT::forward_step_baseline_(void *latents_f16_dev, void *noise_pred_f16_dev) {
    // Baseline: FP16 eager, separate 7 projections/layer, uncached full [txt + img],
    // block-causal attention mask, unfused LayerNorm/Mul/Silu/Add, no AclGraph!
    auto &aiv = Qimg21AivRuntime::instance();
    const size_t E = sizeof(uint16_t);

    // Build joint h_dev_ = [txt_proj_dev_ (L_txt) | img_in(latents) (S_img)]
    g_cann.aclrtMemcpyAsync(h_dev_, static_cast<size_t>(L_txt_) * D_ * E,
                            txt_proj_dev_, static_cast<size_t>(L_txt_) * D_ * E,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, latents_f16_dev, img_in_t_,
               reinterpret_cast<uint8_t *>(h_dev_) + static_cast<size_t>(L_txt_) * D_ * E,
               S_img_, IN_CH_, D_);

    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(HD_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    int64_t norm_d = D_;
    aclIntArray *a_norm = g_cann.aclCreateIntArray(&norm_d, 1);

    aclTensor *t_q    = mk_t4d(q_dev_, 1, S_tot_, N_HEADS_, HD_, ACL_FLOAT16);
    aclTensor *t_attn = mk_t4d(attn_dev_, 1, S_tot_, N_HEADS_, HD_, ACL_FLOAT16);
    aclTensor *t_mask = mk_t4d(block_mask_dev_, 1, 1, S_tot_, S_tot_, ACL_BOOL);
    aclTensor *t_mean = mk_t2d(ln_mean_dev_, S_tot_, 1, ACL_FLOAT);
    aclTensor *t_rstd = mk_t2d(ln_rstd_dev_, S_tot_, 1, ACL_FLOAT);
    aclTensor *t_h2d  = mk_t2d(h_dev_, S_tot_, D_, ACL_FLOAT16);
    aclTensor *t_n2d  = mk_t2d(norm_f16_dev_, S_tot_, D_, ACL_FLOAT16);
    aclTensor *t_d2d  = mk_t2d(delta_dev_, S_tot_, D_, ACL_FLOAT16);
    aclScalar *sc_one = g_cann.aclCreateScalar(nullptr, ACL_FLOAT16); // not used; use float 1.0
    float fone = 1.0f;
    if (sc_one) g_cann.aclDestroyScalar(sc_one);
    sc_one = g_cann.aclCreateScalar(&fone, ACL_FLOAT);

    auto run_eager_adaln = [&](void *scale_f16_2d) {
        // LayerNorm(noaffine) on h_dev_ -> norm_f16_dev_
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnLayerNormGetWorkspaceSize(t_h2d, a_norm, nullptr, nullptr, EPS_, t_n2d, t_mean, t_rstd, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnLayerNorm(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        // Multiply txt slice [0..L_txt) by row 1 (t=0) and img slice [L_txt..S_tot) by row 0 (t_cur)
        aclTensor *nt = mk_t2d(norm_f16_dev_, L_txt_, D_, ACL_FLOAT16);
        aclTensor *st = mk_t2d(reinterpret_cast<uint8_t *>(scale_f16_2d) + D_ * E, 1, D_, ACL_FLOAT16);
        w = 0; ex = nullptr;
        g_cann.aclnnMulGetWorkspaceSize(nt, st, nt, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnMul(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        aclTensor *ni = mk_t2d(reinterpret_cast<uint8_t *>(norm_f16_dev_) + static_cast<size_t>(L_txt_) * D_ * E, S_img_, D_, ACL_FLOAT16);
        aclTensor *si = mk_t2d(scale_f16_2d, 1, D_, ACL_FLOAT16);
        w = 0; ex = nullptr;
        g_cann.aclnnMulGetWorkspaceSize(ni, si, ni, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnMul(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyTensor(nt); g_cann.aclDestroyTensor(st);
        g_cann.aclDestroyTensor(ni); g_cann.aclDestroyTensor(si);
    };

    auto run_eager_gated_add = [&](void *gate_f16_2d) {
        aclTensor *dt = mk_t2d(delta_dev_, L_txt_, D_, ACL_FLOAT16);
        aclTensor *gt = mk_t2d(reinterpret_cast<uint8_t *>(gate_f16_2d) + D_ * E, 1, D_, ACL_FLOAT16);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnMulGetWorkspaceSize(dt, gt, dt, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnMul(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        aclTensor *di = mk_t2d(reinterpret_cast<uint8_t *>(delta_dev_) + static_cast<size_t>(L_txt_) * D_ * E, S_img_, D_, ACL_FLOAT16);
        aclTensor *gi = mk_t2d(gate_f16_2d, 1, D_, ACL_FLOAT16);
        w = 0; ex = nullptr;
        g_cann.aclnnMulGetWorkspaceSize(di, gi, di, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnMul(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        w = 0; ex = nullptr;
        g_cann.aclnnInplaceAddGetWorkspaceSize(t_h2d, t_d2d, sc_one, &w, &ex);
        if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
        g_cann.aclnnInplaceAdd(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyTensor(dt); g_cann.aclDestroyTensor(gt);
        g_cann.aclDestroyTensor(di); g_cann.aclDestroyTensor(gi);
    };

    for (int il = 0; il < N_LAYERS_; ++il) {
        const auto &L = base_layers_[il];
        // 1. Eager AdaLN 1
        run_eager_adaln(mod_s1_f16_dev_);

        // 2. Separate Q, K, V FP16 matmuls (writing into strided qkv_dev_ [S, 3*D])
        run_mm_f16_strided_out(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, L.to_q_t, qkv_dev_, 0,     3 * D_, S_tot_, D_, D_);
        run_mm_f16_strided_out(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, L.to_k_t, qkv_dev_, D_,    3 * D_, S_tot_, D_, D_);
        run_mm_f16_strided_out(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, L.to_v_t, qkv_dev_, 2 * D_, 3 * D_, S_tot_, D_, D_);

        // 3. QK-Norm + 3D Complex-Pair RoPE (exact match!)
        aiv.launch_qk_norm_rope3d_f16(
            stream_, qkv_dev_, L.norm_q_w, L.norm_k_w, rope_cos_dev_, rope_sin_dev_,
            q_dev_, k_cache_dev_[0], v_cache_dev_[0], S_tot_, 0, N_HEADS_, N_HEADS_, EPS_, false);

        // 4. Block-causal Attention (FIAv2 with [1,1,S_tot,S_tot] BOOL mask)
        {
            aclTensor *tk = mk_t4d(k_cache_dev_[0], 1, S_tot_, N_HEADS_, HD_, ACL_FLOAT16);
            aclTensor *tv = mk_t4d(v_cache_dev_[0], 1, S_tot_, N_HEADS_, HD_, ACL_FLOAT16);
            aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
            aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
            uint64_t fw = 0; aclOpExecutor *fex = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q, kl, vl, nullptr, t_mask, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                N_HEADS_, fa_scale, 65535, 65535, layout,
                N_HEADS_, 0, /*innerPrecise=*/0, 0, 0, false, 0, 0,
                t_attn, nullptr, &fw, &fex);
            qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fw);
            g_cann.aclnnFusedInferAttentionScoreV2(fw > 0 ? *ws_ptr_ : nullptr, fw, fex, stream_);
            g_cann.aclDestroyTensorList(kl);
            g_cann.aclDestroyTensorList(vl);
        }

        // 5. O-proj + Eager Gated Residual Add 1
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, attn_dev_, L.to_o_t, delta_dev_, S_tot_, D_, D_);
        run_eager_gated_add(mod_g1_f16_dev_);

        // 6. Eager AdaLN 2 + Separate Gate & Up matmuls + Eager SiLU + Mul + Down + Eager Gated Add 2
        run_eager_adaln(mod_s2_f16_dev_);
        void *gate_buf = gu_dev_;
        void *up_buf   = reinterpret_cast<uint8_t *>(gu_dev_) + static_cast<size_t>(S_tot_) * INTER_ * E;
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, L.gate_t, gate_buf, S_tot_, D_, INTER_);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, L.proj_t, up_buf,   S_tot_, D_, INTER_);
        {
            aclTensor *tg = mk_t1d(gate_buf, static_cast<int64_t>(S_tot_) * INTER_, ACL_FLOAT16);
            aclTensor *tu = mk_t1d(up_buf,   static_cast<int64_t>(S_tot_) * INTER_, ACL_FLOAT16);
            uint64_t w = 0; aclOpExecutor *ex = nullptr;
            g_cann.aclnnSiluGetWorkspaceSize(tg, tg, &w, &ex);
            if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
            g_cann.aclnnSilu(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
            w = 0; ex = nullptr;
            g_cann.aclnnMulGetWorkspaceSize(tg, tu, tg, &w, &ex);
            if (w > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, w); }
            g_cann.aclnnMul(w > 0 ? *ws_ptr_ : nullptr, w, ex, stream_);
            g_cann.aclDestroyTensor(tg); g_cann.aclDestroyTensor(tu);
        }
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, gate_buf, L.out_t, delta_dev_, S_tot_, INTER_, D_);
        run_eager_gated_add(mod_g2_f16_dev_);
    }

    // Final AdaLN + proj_out on image slice [L_txt_ .. S_tot_-1]
    run_eager_adaln(mod_no_f16_dev_);
    run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_,
               reinterpret_cast<uint8_t *>(norm_f16_dev_) + static_cast<size_t>(L_txt_) * D_ * E,
               proj_out_t_, noise_pred_f16_dev, S_img_, D_, IN_CH_);

    g_cann.aclDestroyScalar(sc_one);
    g_cann.aclDestroyIntArray(a_norm);
    g_cann.aclDestroyTensor(t_q);
    g_cann.aclDestroyTensor(t_attn);
    g_cann.aclDestroyTensor(t_mask);
    g_cann.aclDestroyTensor(t_mean);
    g_cann.aclDestroyTensor(t_rstd);
    g_cann.aclDestroyTensor(t_h2d);
    g_cann.aclDestroyTensor(t_n2d);
    g_cann.aclDestroyTensor(t_d2d);
    return true;
}

bool QwenImage21DiT::forward_step_optimized_(void *latents_f16_dev, int step_idx, void *noise_pred_f16_dev) {
    auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
    const size_t E = sizeof(uint16_t);
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(HD_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    if (step_idx == 0) {
        // Step 0 (Extract Prefix KV Cache): full [txt (t=0) | img (t_0)] with block-causal mask,
        // caching post-RoPE txt K/V in k_cache_dev_[il][0..L_txt-1] / v_cache_dev_[il][0..L_txt-1]!
        g_cann.aclrtMemcpyAsync(h_dev_, static_cast<size_t>(L_txt_) * D_ * E,
                                txt_proj_dev_, static_cast<size_t>(L_txt_) * D_ * E,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, latents_f16_dev, img_in_t_,
                   reinterpret_cast<uint8_t *>(h_dev_) + static_cast<size_t>(L_txt_) * D_ * E,
                   S_img_, IN_CH_, D_);

        aclTensor *t_x_d  = mk_t2d(act_i8_dev_, S_tot_, D_, ACL_INT8);
        aclTensor *t_x_o  = mk_t2d(act_i8_dev_, S_tot_, d_l_, ACL_INT8);
        aclTensor *t_x_i  = mk_t2d(act_i8_dev_, S_tot_, inter_l_, ACL_INT8);
        aclTensor *t_sc   = mk_t1d(act_sc_dev_, S_tot_, ACL_FLOAT);
        aclTensor *t_qkv  = mk_t2d(qkv_dev_, S_tot_, 3 * d_l_, ACL_FLOAT16);
        aclTensor *t_del  = mk_t2d(delta_dev_, S_tot_, D_, ACL_FLOAT16);
        aclTensor *t_gu   = mk_t2d(gu_dev_, S_tot_, 2 * inter_l_, ACL_FLOAT16);
        aclTensor *t_q    = mk_t4d(q_dev_, 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
        aclTensor *t_attn = mk_t4d(attn_dev_, 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
        aclTensor *t_mask = mk_t4d(block_mask_dev_, 1, 1, S_tot_, S_tot_, ACL_BOOL);

        for (int il = 0; il < N_LAYERS_; ++il) {
            const auto &L = opt_layers_[il];
            if (il == 0) {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, nullptr, mod_s1_p1_dev_, nullptr,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    S_tot_, D_, L_txt_, EPS_, ADALN_DUAL_MOD | ADALN_EMIT_I8);
            } else {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, delta_dev_, mod_s1_p1_dev_, mod_g2_th_dev_,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    S_tot_, D_, L_txt_, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_I8);
            }
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.qkv, t_qkv);
            aiv.launch_qk_norm_rope3d_f16(
                stream_, qkv_dev_, L.norm_q_w, L.norm_k_w, rope_cos_dev_, rope_sin_dev_,
                q_dev_, k_cache_dev_[il], v_cache_dev_[il], S_tot_, /*kv_offset=*/0, n_heads_l_, n_heads_l_, EPS_, false);
            {
                aclTensor *tk = mk_t4d(k_cache_dev_[il], 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
                aclTensor *tv = mk_t4d(v_cache_dev_[il], 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
                aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
                aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
                uint64_t fw = 0; aclOpExecutor *fex = nullptr;
                g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                    t_q, kl, vl, nullptr, t_mask, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    n_heads_l_, fa_scale, 65535, 65535, layout,
                    n_heads_l_, 0, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                    t_attn, nullptr, &fw, &fex);
                qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fw);
                g_cann.aclnnFusedInferAttentionScoreV2(fw > 0 ? *ws_ptr_ : nullptr, fw, fex, stream_);
                g_cann.aclDestroyTensorList(kl);
                g_cann.aclDestroyTensorList(vl);
            }
            aiv.launch_rmsnorm_quant_i8_f16(
                stream_, attn_dev_, nullptr, nullptr, nullptr, act_i8_dev_, act_sc_dev_,
                S_tot_, d_l_, EPS_, RQ_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_o, t_sc, L.o, t_del);
            if (tp_world_ > 1) {
                HcclAllReduce(delta_dev_, delta_dev_, static_cast<uint64_t>(S_tot_) * D_,
                              HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, hccl_comm_, stream_);
            }
            aiv.launch_adaln_quant_i8_f16(
                stream_, h_dev_, delta_dev_, mod_s2_p1_dev_, mod_g1_th_dev_,
                nullptr, act_i8_dev_, act_sc_dev_,
                S_tot_, D_, L_txt_, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.gu, t_gu);
            aiv.launch_swiglu_quant_i8_f16(stream_, gu_dev_, nullptr, act_i8_dev_, act_sc_dev_, S_tot_, inter_l_, 1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_i, t_sc, L.dn, t_del);
            if (tp_world_ > 1) {
                HcclAllReduce(delta_dev_, delta_dev_, static_cast<uint64_t>(S_tot_) * D_,
                              HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, hccl_comm_, stream_);
            }
        }
        // Final gated add + norm_out + proj_out on image slice
        aiv.launch_adaln_quant_i8_f16(
            stream_, h_dev_, delta_dev_, mod_no_p1_dev_, mod_g2_th_dev_,
            norm_f16_dev_, nullptr, nullptr,
            S_tot_, D_, L_txt_, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_F16);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_,
                   reinterpret_cast<uint8_t *>(norm_f16_dev_) + static_cast<size_t>(L_txt_) * D_ * E,
                   proj_out_t_, noise_pred_f16_dev, S_img_, D_, IN_CH_);

        g_cann.aclDestroyTensor(t_x_d); g_cann.aclDestroyTensor(t_x_o); g_cann.aclDestroyTensor(t_x_i);
        g_cann.aclDestroyTensor(t_sc);  g_cann.aclDestroyTensor(t_qkv);
        g_cann.aclDestroyTensor(t_del); g_cann.aclDestroyTensor(t_gu);
        g_cann.aclDestroyTensor(t_q);   g_cann.aclDestroyTensor(t_attn);
        g_cann.aclDestroyTensor(t_mask);
        return true;
    }

    // Steps 1..N-1 (Cached Prefix KV + IMG-ONLY + UNMASKED FIAv2 + SINGLE ACLGRAPH REPLAY!!)
    auto run_cached_step_body = [&]() {
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, latents_f16_dev, img_in_t_, h_dev_, S_img_, IN_CH_, D_);

        aclTensor *t_x_d  = mk_t2d(act_i8_dev_, S_img_, D_, ACL_INT8);
        aclTensor *t_x_o  = mk_t2d(act_i8_dev_, S_img_, d_l_, ACL_INT8);
        aclTensor *t_x_i  = mk_t2d(act_i8_dev_, S_img_, inter_l_, ACL_INT8);
        aclTensor *t_sc   = mk_t1d(act_sc_dev_, S_img_, ACL_FLOAT);
        aclTensor *t_qkv  = mk_t2d(qkv_dev_, S_img_, 3 * d_l_, ACL_FLOAT16);
        aclTensor *t_del  = mk_t2d(delta_dev_, S_img_, D_, ACL_FLOAT16);
        aclTensor *t_gu   = mk_t2d(gu_dev_, S_img_, 2 * inter_l_, ACL_FLOAT16);
        aclTensor *t_q    = mk_t4d(q_dev_, 1, S_img_, n_heads_l_, HD_, ACL_FLOAT16);
        aclTensor *t_attn = mk_t4d(attn_dev_, 1, S_img_, n_heads_l_, HD_, ACL_FLOAT16);

        for (int il = 0; il < N_LAYERS_; ++il) {
            const auto &L = opt_layers_[il];
            if (il == 0) {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, nullptr, mod_s1_p1_dev_, nullptr,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    S_img_, D_, 0, EPS_, ADALN_EMIT_I8);
            } else {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, delta_dev_, mod_s1_p1_dev_, mod_g2_th_dev_,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    S_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_I8);
            }
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.qkv, t_qkv);
            // Writes img K/V right after cached txt K/V at kv_offset = L_txt_!
            aiv.launch_qk_norm_rope3d_f16(
                stream_, qkv_dev_, L.norm_q_w, L.norm_k_w, rope_cos_dev_, rope_sin_dev_,
                q_dev_, k_cache_dev_[il], v_cache_dev_[il], S_img_, /*kv_offset=*/L_txt_, n_heads_l_, n_heads_l_, EPS_, false);
            {
                // UNMASKED full attention: Q [1, S_img, n_heads_l_, 128] x K,V [1, S_tot, n_heads_l_, 128]!
                aclTensor *tk = mk_t4d(k_cache_dev_[il], 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
                aclTensor *tv = mk_t4d(v_cache_dev_[il], 1, S_tot_, n_heads_l_, HD_, ACL_FLOAT16);
                aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
                aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
                uint64_t fw = 0; aclOpExecutor *fex = nullptr;
                g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                    t_q, kl, vl, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    n_heads_l_, fa_scale, 65535, 65535, layout,
                    n_heads_l_, 0, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                    t_attn, nullptr, &fw, &fex);
                qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fw);
                g_cann.aclnnFusedInferAttentionScoreV2(fw > 0 ? *ws_ptr_ : nullptr, fw, fex, stream_);
                g_cann.aclDestroyTensorList(kl);
                g_cann.aclDestroyTensorList(vl);
            }
            aiv.launch_rmsnorm_quant_i8_f16(
                stream_, attn_dev_, nullptr, nullptr, nullptr, act_i8_dev_, act_sc_dev_,
                S_img_, d_l_, EPS_, RQ_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_o, t_sc, L.o, t_del);
            if (tp_world_ > 1) {
                HcclAllReduce(delta_dev_, delta_dev_, static_cast<uint64_t>(S_img_) * D_,
                              HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, hccl_comm_, stream_);
            }
            aiv.launch_adaln_quant_i8_f16(
                stream_, h_dev_, delta_dev_, mod_s2_p1_dev_, mod_g1_th_dev_,
                nullptr, act_i8_dev_, act_sc_dev_,
                S_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.gu, t_gu);
            aiv.launch_swiglu_quant_i8_f16(stream_, gu_dev_, nullptr, act_i8_dev_, act_sc_dev_, S_img_, inter_l_, 1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_i, t_sc, L.dn, t_del);
            if (tp_world_ > 1) {
                HcclAllReduce(delta_dev_, delta_dev_, static_cast<uint64_t>(S_img_) * D_,
                              HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, hccl_comm_, stream_);
            }
        }
        aiv.launch_adaln_quant_i8_f16(
            stream_, h_dev_, delta_dev_, mod_no_p1_dev_, mod_g2_th_dev_,
            norm_f16_dev_, nullptr, nullptr,
            S_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_F16);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, proj_out_t_, noise_pred_f16_dev, S_img_, D_, IN_CH_);

        g_cann.aclDestroyTensor(t_x_d); g_cann.aclDestroyTensor(t_x_o); g_cann.aclDestroyTensor(t_x_i);
        g_cann.aclDestroyTensor(t_sc);  g_cann.aclDestroyTensor(t_qkv);
        g_cann.aclDestroyTensor(t_del); g_cann.aclDestroyTensor(t_gu);
        g_cann.aclDestroyTensor(t_q);   g_cann.aclDestroyTensor(t_attn);
    };

    const bool use_graph = g_cann.has_aclgraph() && (std::getenv("QIMG21_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (step_graph_ != nullptr &&
            graph_lat_ptr_ == latents_f16_dev &&
            graph_out_ptr_ == noise_pred_f16_dev &&
            graph_ws_ptr_ == *ws_ptr_ && graph_S_img_ == S_img_ && graph_L_txt_ == L_txt_) {
            if (g_cann.aclmdlRIExecuteAsync(step_graph_, stream_) == ACL_SUCCESS) return true;
            destroy_step_graph_();
        }
        // Warm run to lock workspace, then capture fixed 32L denoising step AclGraph!
        run_cached_step_body();
        g_cann.aclrtSynchronizeStream(stream_);
        void *prev_ws = *ws_ptr_;
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_cached_step_body();
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                if (*ws_ptr_ == prev_ws) {
                    step_graph_    = g;
                    graph_lat_ptr_ = latents_f16_dev;
                    graph_out_ptr_ = noise_pred_f16_dev;
                    graph_S_img_   = S_img_;
                    graph_ws_ptr_  = *ws_ptr_;
                    graph_L_txt_   = L_txt_;
                } else {
                    g_cann.aclmdlRIDestroy(g);
                }
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        return true;
    }

    run_cached_step_body();
    return true;
}

bool QwenImage21DiT::forward_step_sp_(void *latents_f16_dev, int step_idx, void *pred_loc_f16_dev) {
    auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
    const size_t E = sizeof(uint16_t);
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(HD_));
    char layout[5] = {'B', 'N', 'S', 'D', 0};
    const int sc_stride = (hl_ + 7) & ~7;

    if (step_idx == 0) {
        // Step 0: Ulysses SP over full [txt (t=0) | img (t_0)] with block-causal BNSD FIAv2,
        // populating per-rank Prefix KV Cache k_cache_dev_[il][0..hl_-1, 0..L_txt_-1, 128]!
        const int g0 = sp_rank_ * SL0_;
        const int g1 = std::min(S_tot_, g0 + SL0_);
        const int valid_tot = std::max(0, g1 - g0);
        if (valid_tot < SL0_) {
            aclrtMemsetAsync(
                reinterpret_cast<uint8_t *>(h_dev_) + static_cast<size_t>(valid_tot) * D_ * E,
                static_cast<size_t>(SL0_ - valid_tot) * D_ * E, 0,
                static_cast<size_t>(SL0_ - valid_tot) * D_ * E, stream_);
        }
        const int t_beg = g0;
        const int t_end = std::min(g1, L_txt_);
        if (t_beg < t_end) {
            const int n_txt = t_end - t_beg;
            g_cann.aclrtMemcpyAsync(
                h_dev_, static_cast<size_t>(n_txt) * D_ * E,
                reinterpret_cast<uint8_t *>(txt_proj_dev_) + static_cast<size_t>(t_beg) * D_ * E,
                static_cast<size_t>(n_txt) * D_ * E, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        }
        const int i_beg = std::max(g0, L_txt_);
        const int i_end = g1;
        if (i_beg < i_end) {
            const int n_img   = i_end - i_beg;
            const int loc_off = i_beg - g0;
            const int img_off = i_beg - L_txt_;
            run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_,
                       reinterpret_cast<uint8_t *>(latents_f16_dev) + static_cast<size_t>(img_off) * IN_CH_ * E,
                       img_in_t_,
                       reinterpret_cast<uint8_t *>(h_dev_) + static_cast<size_t>(loc_off) * D_ * E,
                       n_img, IN_CH_, D_);
        }

        const int L_txt_loc = std::max(0, std::min(SL0_, L_txt_ - g0));
        const uint64_t chunk1 = static_cast<uint64_t>(3) * SL0_ * (static_cast<uint64_t>(hl_ * HD_) + static_cast<uint64_t>(sc_stride) * 2);
        const uint64_t chunk2 = static_cast<uint64_t>(SL0_) * (static_cast<uint64_t>(hl_ * HD_) + static_cast<uint64_t>(sc_stride) * 2);

        aclTensor *t_x_d  = mk_t2d(act_i8_dev_, SL0_, D_, ACL_INT8);
        aclTensor *t_x_i  = mk_t2d(act_i8_dev_, SL0_, INTER_, ACL_INT8);
        aclTensor *t_sc   = mk_t1d(act_sc_dev_, SL0_, ACL_FLOAT);
        aclTensor *t_qkv  = mk_t2d(qkv_dev_, SL0_, 3 * D_, ACL_FLOAT16);
        aclTensor *t_del  = mk_t2d(delta_dev_, SL0_, D_, ACL_FLOAT16);
        aclTensor *t_gu   = mk_t2d(gu_dev_, SL0_, 2 * INTER_, ACL_FLOAT16);
        aclTensor *t_q    = mk_t4d(q_dev_, 1, hl_, S_tot_, HD_, ACL_FLOAT16);
        aclTensor *t_attn = mk_t4d(attn_dev_, 1, hl_, S_tot_, HD_, ACL_FLOAT16);
        aclTensor *t_mask = mk_t4d(block_mask_dev_, 1, 1, S_tot_, S_tot_, ACL_BOOL);

        for (int il = 0; il < N_LAYERS_; ++il) {
            const auto &L = opt_layers_[il];
            if (il == 0) {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, nullptr, mod_s1_p1_dev_, nullptr,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    SL0_, D_, L_txt_loc, EPS_, ADALN_DUAL_MOD | ADALN_EMIT_I8);
            } else {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, delta_dev_, mod_s1_p1_dev_, mod_g2_th_dev_,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    SL0_, D_, L_txt_loc, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_I8);
            }
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.qkv, t_qkv);
            aiv.launch_qkv_rope_pack_ulysses_i8(
                stream_, qkv_dev_, L.norm_q_w, L.norm_k_w, rope_cos_dev_, rope_sin_dev_,
                sp_tx1_dev_, SL0_, g0, S_tot_, sp_world_, hl_, EPS_);
            HcclAlltoAll(sp_tx1_dev_, chunk1, HCCL_DATA_TYPE_INT8,
                         sp_rx1_dev_, chunk1, HCCL_DATA_TYPE_INT8, hccl_comm_, stream_);
            aiv.launch_ulysses_unpack_qkv_i8(
                stream_, sp_rx1_dev_, q_dev_, k_cache_dev_[il], v_cache_dev_[il],
                sp_world_, SL0_, S_tot_, /*kv_off=*/0, S_tot_, hl_);
            {
                aclTensor *tk = mk_t4d(k_cache_dev_[il], 1, hl_, S_tot_, HD_, ACL_FLOAT16);
                aclTensor *tv = mk_t4d(v_cache_dev_[il], 1, hl_, S_tot_, HD_, ACL_FLOAT16);
                aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
                aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
                uint64_t fw = 0; aclOpExecutor *fex = nullptr;
                g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                    t_q, kl, vl, nullptr, t_mask, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    hl_, fa_scale, 65535, 65535, layout,
                    hl_, 0, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                    t_attn, nullptr, &fw, &fex);
                qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fw);
                g_cann.aclnnFusedInferAttentionScoreV2(fw > 0 ? *ws_ptr_ : nullptr, fw, fex, stream_);
                g_cann.aclDestroyTensorList(kl);
                g_cann.aclDestroyTensorList(vl);
            }
            aiv.launch_ulysses_pack_out_i8(stream_, attn_dev_, sp_tx2_dev_, sp_world_, SL0_, S_tot_, hl_);
            HcclAlltoAll(sp_tx2_dev_, chunk2, HCCL_DATA_TYPE_INT8,
                         sp_rx2_dev_, chunk2, HCCL_DATA_TYPE_INT8, hccl_comm_, stream_);
            aiv.launch_ulysses_unpack_out_i8_q8(
                stream_, sp_rx2_dev_, nullptr, act_i8_dev_, act_sc_dev_,
                sp_world_, SL0_, hl_, /*flags=*/1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.o, t_del);
            aiv.launch_adaln_quant_i8_f16(
                stream_, h_dev_, delta_dev_, mod_s2_p1_dev_, mod_g1_th_dev_,
                nullptr, act_i8_dev_, act_sc_dev_,
                SL0_, D_, L_txt_loc, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.gu, t_gu);
            aiv.launch_swiglu_quant_i8_f16(stream_, gu_dev_, nullptr, act_i8_dev_, act_sc_dev_, SL0_, INTER_, 1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_i, t_sc, L.dn, t_del);
        }

        // Final AdaLN + proj_out + tiny AllGather (532 KB) to slice exact per-rank image pred [SL_img_, 64]!
        aiv.launch_adaln_quant_i8_f16(
            stream_, h_dev_, delta_dev_, mod_no_p1_dev_, mod_g2_th_dev_,
            norm_f16_dev_, nullptr, nullptr,
            SL0_, D_, L_txt_loc, EPS_, ADALN_ADD_GATED_RES | ADALN_DUAL_MOD | ADALN_EMIT_F16);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, proj_out_t_, sp_pred0_loc_, SL0_, D_, IN_CH_);
        HcclAllGather(sp_pred0_loc_, sp_pred0_full_, static_cast<uint64_t>(SL0_) * IN_CH_,
                      HCCL_DATA_TYPE_FP16, hccl_comm_, stream_);

        const int img0 = sp_rank_ * SL_img_;
        const int img1 = std::min(S_img_, img0 + SL_img_);
        const int valid_img = std::max(0, img1 - img0);
        if (valid_img > 0) {
            g_cann.aclrtMemcpyAsync(
                pred_loc_f16_dev, static_cast<size_t>(valid_img) * IN_CH_ * E,
                reinterpret_cast<uint8_t *>(sp_pred0_full_) + static_cast<size_t>(L_txt_ + img0) * IN_CH_ * E,
                static_cast<size_t>(valid_img) * IN_CH_ * E, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        }
        if (valid_img < SL_img_) {
            aclrtMemsetAsync(
                reinterpret_cast<uint8_t *>(pred_loc_f16_dev) + static_cast<size_t>(valid_img) * IN_CH_ * E,
                static_cast<size_t>(SL_img_ - valid_img) * IN_CH_ * E, 0,
                static_cast<size_t>(SL_img_ - valid_img) * IN_CH_ * E, stream_);
        }

        g_cann.aclDestroyTensor(t_x_d); g_cann.aclDestroyTensor(t_x_i);
        g_cann.aclDestroyTensor(t_sc);  g_cann.aclDestroyTensor(t_qkv);
        g_cann.aclDestroyTensor(t_del); g_cann.aclDestroyTensor(t_gu);
        g_cann.aclDestroyTensor(t_q);   g_cann.aclDestroyTensor(t_attn);
        g_cann.aclDestroyTensor(t_mask);
        return true;
    }

    // Steps 1..N-1: Ulysses SP over local IMG slice [SL_img_, 64] + Prefix KV Cache + UNMASKED BNSD FIAv2 + AclGraph!!
    auto run_sp_cached_step_body = [&]() {
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, latents_f16_dev, img_in_t_, h_dev_, SL_img_, IN_CH_, D_);

        const int rope_off_img = L_txt_ + sp_rank_ * SL_img_;
        const uint64_t chunk1 = static_cast<uint64_t>(3) * SL_img_ * (static_cast<uint64_t>(hl_ * HD_) + static_cast<uint64_t>(sc_stride) * 2);
        const uint64_t chunk2 = static_cast<uint64_t>(SL_img_) * (static_cast<uint64_t>(hl_ * HD_) + static_cast<uint64_t>(sc_stride) * 2);

        aclTensor *t_x_d  = mk_t2d(act_i8_dev_, SL_img_, D_, ACL_INT8);
        aclTensor *t_x_i  = mk_t2d(act_i8_dev_, SL_img_, INTER_, ACL_INT8);
        aclTensor *t_sc   = mk_t1d(act_sc_dev_, SL_img_, ACL_FLOAT);
        aclTensor *t_qkv  = mk_t2d(qkv_dev_, SL_img_, 3 * D_, ACL_FLOAT16);
        aclTensor *t_del  = mk_t2d(delta_dev_, SL_img_, D_, ACL_FLOAT16);
        aclTensor *t_gu   = mk_t2d(gu_dev_, SL_img_, 2 * INTER_, ACL_FLOAT16);
        aclTensor *t_q    = mk_t4d(q_dev_, 1, hl_, S_img_, HD_, ACL_FLOAT16);
        aclTensor *t_attn = mk_t4d(attn_dev_, 1, hl_, S_img_, HD_, ACL_FLOAT16);

        for (int il = 0; il < N_LAYERS_; ++il) {
            const auto &L = opt_layers_[il];
            if (il == 0) {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, nullptr, mod_s1_p1_dev_, nullptr,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    SL_img_, D_, 0, EPS_, ADALN_EMIT_I8);
            } else {
                aiv.launch_adaln_quant_i8_f16(
                    stream_, h_dev_, delta_dev_, mod_s1_p1_dev_, mod_g2_th_dev_,
                    nullptr, act_i8_dev_, act_sc_dev_,
                    SL_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_I8);
            }
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.qkv, t_qkv);
            aiv.launch_qkv_rope_pack_ulysses_i8(
                stream_, qkv_dev_, L.norm_q_w, L.norm_k_w, rope_cos_dev_, rope_sin_dev_,
                sp_tx1_dev_, SL_img_, rope_off_img, S_tot_, sp_world_, hl_, EPS_);
            HcclAlltoAll(sp_tx1_dev_, chunk1, HCCL_DATA_TYPE_INT8,
                         sp_rx1_dev_, chunk1, HCCL_DATA_TYPE_INT8, hccl_comm_, stream_);
            aiv.launch_ulysses_unpack_qkv_i8(
                stream_, sp_rx1_dev_, q_dev_, k_cache_dev_[il], v_cache_dev_[il],
                sp_world_, SL_img_, S_img_, /*kv_off=*/L_txt_, S_tot_, hl_);
            {
                aclTensor *tk = mk_t4d(k_cache_dev_[il], 1, hl_, S_tot_, HD_, ACL_FLOAT16);
                aclTensor *tv = mk_t4d(v_cache_dev_[il], 1, hl_, S_tot_, HD_, ACL_FLOAT16);
                aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
                aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
                uint64_t fw = 0; aclOpExecutor *fex = nullptr;
                g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                    t_q, kl, vl, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    hl_, fa_scale, 65535, 65535, layout,
                    hl_, 0, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                    t_attn, nullptr, &fw, &fex);
                qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fw);
                g_cann.aclnnFusedInferAttentionScoreV2(fw > 0 ? *ws_ptr_ : nullptr, fw, fex, stream_);
                g_cann.aclDestroyTensorList(kl);
                g_cann.aclDestroyTensorList(vl);
            }
            aiv.launch_ulysses_pack_out_i8(stream_, attn_dev_, sp_tx2_dev_, sp_world_, SL_img_, S_img_, hl_);
            HcclAlltoAll(sp_tx2_dev_, chunk2, HCCL_DATA_TYPE_INT8,
                         sp_rx2_dev_, chunk2, HCCL_DATA_TYPE_INT8, hccl_comm_, stream_);
            aiv.launch_ulysses_unpack_out_i8_q8(
                stream_, sp_rx2_dev_, nullptr, act_i8_dev_, act_sc_dev_,
                sp_world_, SL_img_, hl_, /*flags=*/1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.o, t_del);
            aiv.launch_adaln_quant_i8_f16(
                stream_, h_dev_, delta_dev_, mod_s2_p1_dev_, mod_g1_th_dev_,
                nullptr, act_i8_dev_, act_sc_dev_,
                SL_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_I8);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.gu, t_gu);
            aiv.launch_swiglu_quant_i8_f16(stream_, gu_dev_, nullptr, act_i8_dev_, act_sc_dev_, SL_img_, INTER_, 1LL);
            qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_i, t_sc, L.dn, t_del);
        }

        aiv.launch_adaln_quant_i8_f16(
            stream_, h_dev_, delta_dev_, mod_no_p1_dev_, mod_g2_th_dev_,
            norm_f16_dev_, nullptr, nullptr,
            SL_img_, D_, 0, EPS_, ADALN_ADD_GATED_RES | ADALN_EMIT_F16);
        run_mm_f16(stream_, *ws_ptr_, *ws_cap_ptr_, norm_f16_dev_, proj_out_t_, pred_loc_f16_dev, SL_img_, D_, IN_CH_);

        g_cann.aclDestroyTensor(t_x_d); g_cann.aclDestroyTensor(t_x_i);
        g_cann.aclDestroyTensor(t_sc);  g_cann.aclDestroyTensor(t_qkv);
        g_cann.aclDestroyTensor(t_del); g_cann.aclDestroyTensor(t_gu);
        g_cann.aclDestroyTensor(t_q);   g_cann.aclDestroyTensor(t_attn);
    };

    const bool use_graph = g_cann.has_aclgraph() && (std::getenv("QIMG21_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (step_graph_ != nullptr &&
            graph_lat_ptr_ == latents_f16_dev &&
            graph_out_ptr_ == pred_loc_f16_dev &&
            graph_ws_ptr_ == *ws_ptr_ && graph_S_img_ == S_img_ && graph_L_txt_ == L_txt_) {
            if (g_cann.aclmdlRIExecuteAsync(step_graph_, stream_) == ACL_SUCCESS) return true;
            destroy_step_graph_();
        }
        run_sp_cached_step_body();
        g_cann.aclrtSynchronizeStream(stream_);
        void *prev_ws = *ws_ptr_;
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_sp_cached_step_body();
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                if (*ws_ptr_ == prev_ws) {
                    step_graph_    = g;
                    graph_lat_ptr_ = latents_f16_dev;
                    graph_out_ptr_ = pred_loc_f16_dev;
                    graph_S_img_   = S_img_;
                    graph_ws_ptr_  = *ws_ptr_;
                    graph_L_txt_   = L_txt_;
                    if (sp_rank_ == 0) {
                        fprintf(stderr, "[qimg21_dit] captured 32L Ulysses SP=%d AclGraph (SL_img=%d, HL=%d)\n",
                                sp_world_, SL_img_, hl_);
                    }
                } else {
                    g_cann.aclmdlRIDestroy(g);
                }
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        return true;
    }

    run_sp_cached_step_body();
    return true;
}

bool QwenImage21DiT::forward_step(void *latents_f16_dev, float sigma, int step_idx, void *noise_pred_f16_dev) {
    if (!ready_) return false;
    if (!compute_modulation_(sigma)) return false;
    if (baseline_) {
        return forward_step_baseline_(latents_f16_dev, noise_pred_f16_dev);
    }
    if (sp_world_ > 1) {
        return forward_step_sp_(latents_f16_dev, step_idx, noise_pred_f16_dev);
    }
    return forward_step_optimized_(latents_f16_dev, step_idx, noise_pred_f16_dev);
}


bool QwenImage21DiT::prepare_sigmas(const std::vector<float> &sigmas) {
    if (!ready_ || baseline_) return true;
    int n_steps = static_cast<int>(sigmas.size()) - 1;
    if (n_steps <= 0) return false;
    const size_t step_bytes = static_cast<size_t>(2) * D_ * sizeof(float);
    if (mod_tbl_steps_ < n_steps) {
        qwen_cann::free_dev_ptr(mod_tbl_s1_); qwen_cann::free_dev_ptr(mod_tbl_g1_);
        qwen_cann::free_dev_ptr(mod_tbl_s2_); qwen_cann::free_dev_ptr(mod_tbl_g2_);
        qwen_cann::free_dev_ptr(mod_tbl_no_);
        size_t tot = static_cast<size_t>(n_steps) * step_bytes;
        if (g_cann.aclrtMalloc(&mod_tbl_s1_, tot, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&mod_tbl_g1_, tot, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&mod_tbl_s2_, tot, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&mod_tbl_g2_, tot, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&mod_tbl_no_, tot, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return false;
        }
        mod_tbl_steps_ = n_steps;
    }
    for (int i = 0; i < n_steps; ++i) {
        if (!compute_modulation_(sigmas[i])) return false;
        size_t off = static_cast<size_t>(i) * step_bytes;
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(mod_tbl_s1_) + off, step_bytes, mod_s1_p1_dev_, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(mod_tbl_g1_) + off, step_bytes, mod_g1_th_dev_, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(mod_tbl_s2_) + off, step_bytes, mod_s2_p1_dev_, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(mod_tbl_g2_) + off, step_bytes, mod_g2_th_dev_, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(mod_tbl_no_) + off, step_bytes, mod_no_p1_dev_, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    g_cann.aclrtSynchronizeStream(stream_);
    return true;
}

bool QwenImage21DiT::forward_step_async(void *latents_f16_dev, int step_idx, void *noise_pred_f16_dev) {
    const size_t step_bytes = static_cast<size_t>(2) * D_ * sizeof(float);
    const size_t off = static_cast<size_t>(step_idx) * step_bytes;
    g_cann.aclrtMemcpyAsync(mod_s1_p1_dev_, step_bytes, reinterpret_cast<uint8_t*>(mod_tbl_s1_) + off, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_g1_th_dev_, step_bytes, reinterpret_cast<uint8_t*>(mod_tbl_g1_) + off, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_s2_p1_dev_, step_bytes, reinterpret_cast<uint8_t*>(mod_tbl_s2_) + off, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_g2_th_dev_, step_bytes, reinterpret_cast<uint8_t*>(mod_tbl_g2_) + off, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(mod_no_p1_dev_, step_bytes, reinterpret_cast<uint8_t*>(mod_tbl_no_) + off, step_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    if (sp_world_ > 1) {
        return forward_step_sp_(latents_f16_dev, step_idx, noise_pred_f16_dev);
    }
    return forward_step_optimized_(latents_f16_dev, step_idx, noise_pred_f16_dev);
}

} // namespace qimg21
