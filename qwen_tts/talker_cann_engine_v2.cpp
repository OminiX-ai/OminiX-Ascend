// ============================================================================
// TalkerCannEngine V2 — CANN 9.3+ W8A8 FRACTAL_NZ + Fused QKV/GateUp +
// Custom Ascend C AIV Kernels + 6-Bucket Fixed-Shape Decode aclGraph +
// A16W4 Group-128 + KV Prefix Snapshot + Batched Decode (B=1..16).
// ============================================================================

#include "talker_cann_engine.h"
#include "cp_cann_symbols.h"
#include "../qwen_common/ascend_kernels/qwen_aiv_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_common/qwen_cann_quant.h"

#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int TalkerCannEngine::DECODE_BUCKETS[TalkerCannEngine::NUM_DECODE_BUCKETS];

namespace {

inline aclTensor *make_tensor_v2(void *buf, int64_t rank,
                                 const int64_t *shape, const int64_t *strides,
                                 aclDataType dtype,
                                 aclFormat fmt = ACL_FORMAT_ND) {
    int64_t storage_len = 0;
    if (rank > 0) {
        int64_t max_off = 0;
        for (int64_t i = 0; i < rank; ++i) {
            if (shape[i] > 0) max_off += (shape[i] - 1) * strides[i];
        }
        storage_len = max_off + 1;
    }
    return g_cann.aclCreateTensor(shape, rank, dtype, strides, 0,
                                   fmt, &storage_len, 1, buf);
}

inline aclTensor *t1d(void *buf, int64_t n, aclDataType dt) {
    int64_t s[1] = {n};
    int64_t st[1] = {1};
    return make_tensor_v2(buf, 1, s, st, dt);
}

inline aclTensor *t2d(void *buf, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c};
    int64_t st[2] = {c, 1};
    return make_tensor_v2(buf, 2, s, st, dt);
}

std::vector<float> read_gguf_f32_v2(ggml_context *ggml_ctx, const char *name,
                                    size_t expected_elems) {
    ggml_tensor *t = ggml_get_tensor(ggml_ctx, name);
    if (!t) {
        fprintf(stderr, "[talker_v2] missing tensor: %s\n", name);
        return {};
    }
    size_t n = ggml_nelements(t);
    if (expected_elems > 0 && n != expected_elems) {
        fprintf(stderr, "[talker_v2] %s: expected %zu elems, got %zu\n",
                name, expected_elems, n);
        return {};
    }
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t *src = reinterpret_cast<const ggml_fp16_t *>(t->data);
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        const struct ggml_type_traits *tr = ggml_get_type_traits(t->type);
        if (!tr || !tr->to_float) {
            fprintf(stderr, "[talker_v2] %s: unsupported dtype %d\n",
                    name, static_cast<int>(t->type));
            return {};
        }
        tr->to_float(t->data, out.data(), static_cast<int64_t>(n));
    }
    return out;
}

bool upload_f32_tensor_v2(ggml_context *ggml_ctx, const char *name,
                          size_t expected_elems, void *&dev) {
    auto host = read_gguf_f32_v2(ggml_ctx, name, expected_elems);
    if (host.empty()) return false;
    const size_t bytes = expected_elems * sizeof(float);
    if (g_cann.aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (g_cann.aclrtMemcpy(dev, bytes, host.data(), bytes,
                           ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        g_cann.aclrtFree(dev);
        dev = nullptr;
        return false;
    }
    return true;
}

// Transpose [N, K] row-major F32 -> [K, N] row-major F32 (for W4 packing).
void transpose_nk_to_kn_f32(const float *src_nk, int64_t N, int64_t K,
                            std::vector<float> &dst_kn) {
    dst_kn.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
        const float *row = src_nk + n * K;
        for (int64_t k = 0; k < K; ++k) {
            dst_kn[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)] = row[k];
        }
    }
}

void concat_f32_kn_along_n(int64_t K,
                           const std::vector<std::pair<const float *, int64_t>> &parts,
                           std::vector<float> &fused_kn) {
    int64_t total_n = 0;
    for (const auto &p : parts) total_n += p.second;
    fused_kn.resize(static_cast<size_t>(K) * static_cast<size_t>(total_n));
    int64_t off = 0;
    for (const auto &p : parts) {
        for (int64_t k = 0; k < K; ++k) {
            std::memcpy(fused_kn.data() + k * total_n + off,
                        p.first + k * p.second,
                        static_cast<size_t>(p.second) * sizeof(float));
        }
        off += p.second;
    }
}

} // namespace

// ============================================================================
// V2 Weight Init: Fused W8A8 FRACTAL_NZ or A16W4 Group-128 (zero F16 bloat)
// ============================================================================

bool TalkerCannEngine::init_v2_weights_from_gguf_(void *ggml_ctx_opaque) {
    auto *ggml_ctx = reinterpret_cast<ggml_context *>(ggml_ctx_opaque);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    if (!aiv.init()) {
        fprintf(stderr, "[talker_v2] custom AIV runtime init failed\n");
        return false;
    }

    const bool do_w8a8 = use_w8a8_nz_ &&
                         (g_cann.has_quant_matmul_nz() || g_cann.has_quant_matmul_v5());
    const bool do_w4   = !do_w8a8 && use_w4_quant_ &&
                         (g_cann.aclnnWeightQuantBatchMatmulV3GetWorkspaceSize != nullptr &&
                          g_cann.aclnnWeightQuantBatchMatmulV3 != nullptr);
    if (!do_w8a8 && !do_w4) {
        return false;
    }

    char name[128];
    int nz_count = 0;
    int total_mats = 0;

    for (int il = 0; il < n_layers_; ++il) {
        auto &lw = layer_w_[il];
#define TFMT(fmt) (snprintf(name, sizeof(name), fmt, il), name)

        auto w_q = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.attn_q.weight"),
                                    static_cast<size_t>(q_dim_) * n_embd_);
        auto w_k = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.attn_k.weight"),
                                    static_cast<size_t>(kv_dim_) * n_embd_);
        auto w_v = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.attn_v.weight"),
                                    static_cast<size_t>(kv_dim_) * n_embd_);
        auto w_o = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.attn_output.weight"),
                                    static_cast<size_t>(n_embd_) * q_dim_);
        auto w_g = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.ffn_gate.weight"),
                                    static_cast<size_t>(inter_) * n_embd_);
        auto w_u = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.ffn_up.weight"),
                                    static_cast<size_t>(inter_) * n_embd_);
        auto w_d = read_gguf_f32_v2(ggml_ctx, TFMT("blk.%d.ffn_down.weight"),
                                    static_cast<size_t>(n_embd_) * inter_);
        if (w_q.empty() || w_k.empty() || w_v.empty() || w_o.empty() ||
            w_g.empty() || w_u.empty() || w_d.empty()) {
            return false;
        }

        if (do_w8a8) {
            // Fuse Q, K, V -> single [n_embd, q_dim + 2*kv_dim] INT8 NZ
            std::vector<int8_t> iq, ik, iv, iqkv;
            std::vector<float>  sq, sk, sv, sqkv;
            qwen_quant::quantize_f32_nk_to_i8_kn(w_q.data(), q_dim_,  n_embd_, iq, sq);
            qwen_quant::quantize_f32_nk_to_i8_kn(w_k.data(), kv_dim_, n_embd_, ik, sk);
            qwen_quant::quantize_f32_nk_to_i8_kn(w_v.data(), kv_dim_, n_embd_, iv, sv);
            qwen_quant::concat_i8_kn_along_n(
                n_embd_,
                {{iq.data(), sq.data(), q_dim_},
                 {ik.data(), sk.data(), kv_dim_},
                 {iv.data(), sv.data(), kv_dim_}},
                iqkv, sqkv);
            if (!lw.qkv_w8a8.upload_from_i8_kn(stream_, workspace_dev_, workspace_size_,
                                               iqkv.data(), sqkv.data(),
                                               n_embd_, q_dim_ + 2 * kv_dim_, true, /*also_rm=*/true)) {
                return false;
            }
            if (!lw.o_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                              w_o.data(), n_embd_, q_dim_, true, /*also_rm=*/true)) {
                return false;
            }

            // Fuse Gate, Up -> single [n_embd, 2*inter] INT8 NZ
            std::vector<int8_t> ig, iu, igu;
            std::vector<float>  sg, su, sgu;
            qwen_quant::quantize_f32_nk_to_i8_kn(w_g.data(), inter_, n_embd_, ig, sg);
            qwen_quant::quantize_f32_nk_to_i8_kn(w_u.data(), inter_, n_embd_, iu, su);
            qwen_quant::concat_i8_kn_along_n(
                n_embd_,
                {{ig.data(), sg.data(), inter_},
                 {iu.data(), su.data(), inter_}},
                igu, sgu);
            if (!lw.gate_up_w8a8.upload_from_i8_kn(stream_, workspace_dev_, workspace_size_,
                                                   igu.data(), sgu.data(),
                                                   n_embd_, 2 * inter_, true, /*also_rm=*/true)) {
                return false;
            }
            if (!lw.down_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                                 w_d.data(), n_embd_, inter_, true, /*also_rm=*/true)) {
                return false;
            }
            total_mats += 4;
            nz_count += (lw.qkv_w8a8.is_nz ? 1 : 0) +
                        (lw.o_w8a8.is_nz ? 1 : 0) +
                        (lw.gate_up_w8a8.is_nz ? 1 : 0) +
                        (lw.down_w8a8.is_nz ? 1 : 0);
        } else {
            // A16W4 group-128 fused weights.
            std::vector<float> fq, fk, fv, fqkv, fo, fg, fu, fgu, fd;
            transpose_nk_to_kn_f32(w_q.data(), q_dim_,  n_embd_, fq);
            transpose_nk_to_kn_f32(w_k.data(), kv_dim_, n_embd_, fk);
            transpose_nk_to_kn_f32(w_v.data(), kv_dim_, n_embd_, fv);
            concat_f32_kn_along_n(n_embd_,
                {{fq.data(), q_dim_}, {fk.data(), kv_dim_}, {fv.data(), kv_dim_}}, fqkv);
            transpose_nk_to_kn_f32(w_o.data(), n_embd_, q_dim_, fo);
            transpose_nk_to_kn_f32(w_g.data(), inter_, n_embd_, fg);
            transpose_nk_to_kn_f32(w_u.data(), inter_, n_embd_, fu);
            concat_f32_kn_along_n(n_embd_,
                {{fg.data(), inter_}, {fu.data(), inter_}}, fgu);
            transpose_nk_to_kn_f32(w_d.data(), n_embd_, inter_, fd);

            if (!lw.qkv_w4.upload_from_f32_kn(fqkv.data(), n_embd_, q_dim_ + 2 * kv_dim_, 128) ||
                !lw.o_w4.upload_from_f32_kn(fo.data(), q_dim_, n_embd_, 128) ||
                !lw.gate_up_w4.upload_from_f32_kn(fgu.data(), n_embd_, 2 * inter_, 128) ||
                !lw.down_w4.upload_from_f32_kn(fd.data(), inter_, n_embd_, 128)) {
                return false;
            }
        }

        // Norms (F32 gammas).
        if (!upload_f32_tensor_v2(ggml_ctx, TFMT("blk.%d.attn_q_norm.weight"),
                                  head_dim_, lw.q_norm_w)) return false;
        if (!upload_f32_tensor_v2(ggml_ctx, TFMT("blk.%d.attn_k_norm.weight"),
                                  head_dim_, lw.k_norm_w)) return false;
        if (!upload_f32_tensor_v2(ggml_ctx, TFMT("blk.%d.attn_norm.weight"),
                                  n_embd_, lw.input_ln_w)) return false;
        if (!upload_f32_tensor_v2(ggml_ctx, TFMT("blk.%d.ffn_norm.weight"),
                                  n_embd_, lw.post_ln_w)) return false;
#undef TFMT
    }

    if (!upload_f32_tensor_v2(ggml_ctx, "output_norm.weight",
                              n_embd_, final_norm_w_dev_)) {
        return false;
    }

    w8a8_nz_applied_ = do_w8a8;
    w4_applied_      = do_w4;

    if (w8a8_nz_applied_) {
        printf("[talker_v2] W8A8 FRACTAL_NZ + Fused QKV/GateUp + Custom AIV ENABLED "
               "(%d/%d matrices in FRACTAL_NZ, F16 weight copies dropped)\n",
               nz_count, total_mats);
    } else if (w4_applied_) {
        printf("[talker_v2] A16W4 Group-128 + Fused QKV/GateUp + Custom AIV ENABLED "
               "(F16 weight copies dropped)\n");
    }
    return true;
}

void TalkerCannEngine::alloc_v2_buffers_() {
    if (!w8a8_nz_applied_ && !w4_applied_) return;

    const size_t E = sizeof(uint16_t);
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const int64_t max_act_dim = std::max({n_embd_, q_dim_, inter_});

    alloc_dev_(&qkv_fused_dev_,     static_cast<size_t>(MAX_PREFILL) * qkv_dim * E);
    alloc_dev_(&gate_up_fused_dev_, static_cast<size_t>(MAX_PREFILL) * 2 * inter_ * E);
    alloc_dev_(&act_i8_dev_,        static_cast<size_t>(MAX_PREFILL) * max_act_dim);
    alloc_dev_(&act_scale_f32_dev_, static_cast<size_t>(MAX_PREFILL) * sizeof(float));
    alloc_dev_(&prefill_last_f16_dev_, static_cast<size_t>(n_embd_) * E);

    alloc_dev_(&decode_pos_i32_dev_,  static_cast<size_t>(MAX_PREFILL) * sizeof(int32_t));
    alloc_dev_(&decode_slot_i32_dev_, static_cast<size_t>(MAX_PREFILL) * sizeof(int32_t));
    alloc_dev_(&decode_pse_mask_dev_, static_cast<size_t>(MAX_SEQ) * E);

    // Zero-initialize K/V caches once so bucketed decode graphs with masked
    // unwritten tail positions never multiply softmax zero weights by NaNs.
    std::vector<uint16_t> zeros(static_cast<size_t>(MAX_SEQ) * kv_dim_, 0U);
    for (int il = 0; il < n_layers_; ++il) {
        upload_(k_cache_dev_[il], zeros.data(), zeros.size() * E);
        upload_(v_cache_dev_[il], zeros.data(), zeros.size() * E);
    }

    const bool no_graph = getenv("TALKER_CANN_NO_GRAPH") != nullptr;
    const char *fd_env  = getenv("TALKER_FLASH_DECODE_AIV");
    use_flash_decode_aiv_ = (fd_env == nullptr || (fd_env[0] != '\0' && fd_env[0] != '0')) && (head_dim_ <= 128);
    single_graph_applied_ = use_single_graph_ && !no_graph && g_cann.has_aclgraph();
    if (single_graph_applied_) {
        if (use_flash_decode_aiv_) {
            printf("[talker_v2] Single-Graph FlashDecode AIV aclGraph ENABLED "
                   "(1 position-independent graph for all S<=%d, zero mask H2D!)\n",
                   MAX_SEQ);
        } else {
            printf("[talker_v2] Fixed-shape 6-bucket Cube FIAv2 decode aclGraph ENABLED "
                   "(buckets={64,256,512,1024,2048,4096})\n");
        }
    }
}

void TalkerCannEngine::invalidate_single_decode_graphs_() {
    if (asr_b1_fused_graph_ && g_cann.aclmdlRIDestroy) {
        g_cann.aclmdlRIDestroy(asr_b1_fused_graph_);
    }
    asr_b1_fused_graph_ = nullptr;
    asr_b1_lm_w_ptr_    = nullptr;
    asr_b1_emb_ptr_     = nullptr;
    if (!g_cann.aclmdlRIDestroy) return;
    for (int i = 0; i < NUM_DECODE_BUCKETS; ++i) {
        if (single_decode_graphs_[i]) {
            g_cann.aclmdlRIDestroy(single_decode_graphs_[i]);
            single_decode_graphs_[i] = nullptr;
        }
        if (single_decode_graphs_f32_[i]) {
            g_cann.aclmdlRIDestroy(single_decode_graphs_f32_[i]);
            single_decode_graphs_f32_[i] = nullptr;
        }
        if (single_decode_graphs_tts_[i]) {
            g_cann.aclmdlRIDestroy(single_decode_graphs_tts_[i]);
            single_decode_graphs_tts_[i] = nullptr;
        }
    }
    for (auto &kv : v2_prefill_p9_graphs_) { if (kv.second && g_cann.aclmdlRIDestroy) g_cann.aclmdlRIDestroy(kv.second); }
    v2_prefill_p9_graphs_.clear();
    for (int s = 0; s <= MAX_V2_PREFILL_GRAPH_SEQ; ++s) {
        for (int c = 0; c < 2; ++c) {
            if (v2_prefill_graphs_[s][c]) {
                g_cann.aclmdlRIDestroy(v2_prefill_graphs_[s][c]);
                v2_prefill_graphs_[s][c] = nullptr;
            }
        }
    }
}

void TalkerCannEngine::invalidate_batch_decode_graphs_() {
    for (int i = 0; i < MAX_BATCH_GRAPHS; ++i) {
        if (batch_decode_graphs_asr_[i] && g_cann.aclmdlRIDestroy) {
            g_cann.aclmdlRIDestroy(batch_decode_graphs_asr_[i]);
        }
        batch_decode_graphs_asr_[i] = nullptr;
        batch_asr_in_ptr_[i] = nullptr;
        batch_asr_lm_ptr_[i] = nullptr;
    }
    if (!g_cann.aclmdlRIDestroy) return;
    for (int i = 0; i < MAX_BATCH_GRAPHS; ++i) {
        for (int b = 0; b < NUM_BATCH_BUCKETS; ++b) {
            if (batch_decode_graphs_[i][b]) {
                g_cann.aclmdlRIDestroy(batch_decode_graphs_[i][b]);
                batch_decode_graphs_[i][b] = nullptr;
            }
            if (batch_decode_graphs_tts_[i][b]) {
                g_cann.aclmdlRIDestroy(batch_decode_graphs_tts_[i][b]);
                batch_decode_graphs_tts_[i][b] = nullptr;
            }
            batch_graph_in_ptr_[i][b]  = nullptr;
            batch_graph_out_ptr_[i][b] = nullptr;
        }
    }
}

void TalkerCannEngine::release_v2_resources_() {
    invalidate_single_decode_graphs_();
    invalidate_batch_decode_graphs_();
    invalidate_bp_graphs_();
    tts_codec_head_w8a8_.release();
    qwen_cann::free_dev_ptr(tts_codec_emb_f16_dev_);
    qwen_cann::free_dev_ptr(tts_g0_emb_f16_dev_);
    qwen_cann::free_dev_ptr(tts_logits_f16_dev_);
    qwen_cann::free_dev_ptr(tts_logits_f32_dev_);
    qwen_cann::free_dev_ptr(asr_partial_u32_dev_);
    qwen_cann::free_dev_ptr(asr_tok_id_dev_);
    qwen_cann::free_dev_ptr(tts_pad_f16_dev_);
    qwen_cann::free_dev_ptr(tts_trailing_f16_dev_);
    qwen_cann::free_dev_ptr(tts_batch_in_dev_);
    qwen_cann::free_dev_ptr(tts_batch_hid_dev_);
    qwen_cann::free_dev_ptr(tts_batch_g0_dev_);
    qwen_cann::free_dev_ptr(tts_batch_logits_f16_);
    qwen_cann::free_dev_ptr(tts_batch_logits_f32_);
    for (auto &p : tts_batch_trail_dev_) qwen_cann::free_dev_ptr(p);
    tts_batch_trail_dev_.clear();
    tts_batch_trail_cap_.clear();
    tts_batch_trail_len_.clear();
    tts_batch_max_b_    = 0;
    tts_npu_head_ready_ = false;
    tts_codec_vocab_    = 0;
    tts_trailing_cap_   = 0;
    tts_trailing_len_   = 0;
    for (auto &lw : layer_w_) {
        lw.qkv_w8a8.release();
        lw.o_w8a8.release();
        lw.gate_up_w8a8.release();
        lw.down_w8a8.release();
        lw.qkv_w4.release();
        lw.o_w4.release();
        lw.gate_up_w4.release();
        lw.down_w4.release();
    }
    qwen_cann::free_dev_ptr(qkv_fused_dev_);
    qwen_cann::free_dev_ptr(gate_up_fused_dev_);
    qwen_cann::free_dev_ptr(act_i8_dev_);
    qwen_cann::free_dev_ptr(act_scale_f32_dev_);
    qwen_cann::free_dev_ptr(prefill_last_f16_dev_);
    qwen_cann::free_dev_ptr(decode_pos_i32_dev_);
    qwen_cann::free_dev_ptr(decode_slot_i32_dev_);
    qwen_cann::free_dev_ptr(decode_pse_mask_dev_);

    for (auto &p : prefix_k_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : prefix_v_dev_) qwen_cann::free_dev_ptr(p);
    prefix_k_dev_.clear();
    prefix_v_dev_.clear();
    prefix_kv_len_ = 0;

    for (auto &p : batch_k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : batch_v_cache_dev_) qwen_cann::free_dev_ptr(p);
    batch_k_cache_dev_.clear();
    batch_v_cache_dev_.clear();
    qwen_cann::free_dev_ptr(batch_pse_mask_dev_);
    batch_max_b_ = 0;
    batch_max_seq_ = 0;

    qwen_cann::free_dev_ptr(bp_res_dev_);         bp_res_cap_    = 0;
    qwen_cann::free_dev_ptr(bp_qkv_dev_);         bp_qkv_cap_    = 0;
    qwen_cann::free_dev_ptr(bp_q_dev_);           bp_q_cap_      = 0;
    qwen_cann::free_dev_ptr(bp_attn_dev_);        bp_attn_cap_   = 0;
    qwen_cann::free_dev_ptr(bp_o_dev_);           bp_o_cap_      = 0;
    qwen_cann::free_dev_ptr(bp_gu_dev_);          bp_gu_cap_     = 0;
    qwen_cann::free_dev_ptr(bp_ffn_dev_);         bp_ffn_cap_    = 0;
    qwen_cann::free_dev_ptr(bp_act_i8_dev_);      bp_act_i8_cap_ = 0;
    qwen_cann::free_dev_ptr(bp_act_sc_dev_);      bp_act_sc_cap_ = 0;
    qwen_cann::free_dev_ptr(bp_pos_i32_dev_);     bp_pos_cap_    = 0;
    qwen_cann::free_dev_ptr(bp_slot_i32_dev_);    bp_slot_cap_   = 0;
    qwen_cann::free_dev_ptr(bp_causal_mask_dev_);
    qwen_cann::free_dev_ptr(bp_bool_mask_dev_); bp_mask_cap_   = 0;
}

int TalkerCannEngine::select_decode_bucket_(int pos) const {
    const int kv_len = pos + 1;
    for (int i = 0; i < NUM_DECODE_BUCKETS; ++i) {
        if (kv_len <= DECODE_BUCKETS[i]) return i;
    }
    return NUM_DECODE_BUCKETS - 1;
}

// ============================================================================
// Core 10-Op/Layer W8A8 FRACTAL_NZ Decode Body (capturable into 6 bucket graphs)
// Reads `cur_dev_` [1, n_embd] F16, uses device-resident `decode_pos_i32_dev_`
// and `decode_slot_i32_dev_`, writes post-final-RMSNorm F16 to `normed_dev_`.
// ============================================================================

void TalkerCannEngine::run_w8a8_nz_decode_body_(int kv_len_view,
                                                 bool use_pse_mask,
                                                 bool also_cast_f32,
                                                 bool also_tts_head) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    const bool use_aiv_attn = use_flash_decode_aiv_;

    // Fast path: 5-kernel/layer 48-Core Fold-Add AIV GEMV (1,556 GB/s!) + Kernel 12 FlashDecode!
    // Zero initial D2D copy: il=0 reads immutable cur_dev_ directly, then ping-pongs
    // residual_dev_ <-> normed_dev_ across layers 0..27 (100% race-free!).
    const bool use_aiv_gemv =
        (getenv("TALKER_NO_AIV_GEMV") == nullptr) &&
        use_aiv_attn && head_dim_ == 128 &&
        !layer_w_.empty() && layer_w_[0].qkv_w8a8.w_rm_dev != nullptr;

    if (use_aiv_gemv) {
        void *res_cur = residual_dev_;
        void *res_nxt = normed_dev_;
        for (int il = 0; il < n_layers_; ++il) {
            const auto &lw = layer_w_[il];
            if (il == 0) {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, cur_dev_, nullptr, nullptr, lw.input_ln_w, nullptr,
                    lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                    static_cast<int32_t>(qkv_dim), n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_RMSNORM);
            } else {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, ffn_out_dev_, res_cur, res_nxt, lw.input_ln_w, nullptr,
                    lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                    static_cast<int32_t>(qkv_dim), n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                std::swap(res_cur, res_nxt);
            }

            aiv.launch_qk_rope_flashdecode_f16(
                stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_, decode_pos_i32_dev_,
                k_cache_dev_[il], v_cache_dev_[il], attn_out_dev_,
                1, n_heads_, n_kv_, head_dim_, MAX_SEQ, eps_, static_cast<float>(fa_scale));

            aiv.launch_norm_gemv_i8_f16(
                stream_, attn_out_dev_, nullptr, nullptr, nullptr, nullptr,
                lw.o_w8a8.w_rm_dev, lw.o_w8a8.scale_dev, o_out_dev_,
                n_embd_, q_dim_, eps_, 0);

            if (il == 0) {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, o_out_dev_, cur_dev_, residual_dev_, lw.post_ln_w, nullptr,
                    lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                    inter_, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                res_cur = residual_dev_;
                res_nxt = normed_dev_;
            } else {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, o_out_dev_, res_cur, res_nxt, lw.post_ln_w, nullptr,
                    lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                    inter_, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                std::swap(res_cur, res_nxt);
            }

            aiv.launch_norm_gemv_i8_f16(
                stream_, gate_up_fused_dev_, nullptr, nullptr, nullptr, nullptr,
                lw.down_w8a8.w_rm_dev, lw.down_w8a8.scale_dev, ffn_out_dev_,
                n_embd_, inter_, eps_, 0);
        }

        // After il=27 GateUp, res_cur == residual_dev_ (!= normed_dev_)!
        if (also_tts_head && tts_npu_head_ready_ && tts_codec_head_w8a8_.w_rm_dev != nullptr) {
            aiv.launch_norm_gemv_i8_f16(
                stream_, ffn_out_dev_, res_cur, nullptr, final_norm_w_dev_, normed_dev_,
                tts_codec_head_w8a8_.w_rm_dev, tts_codec_head_w8a8_.scale_dev, tts_logits_f32_dev_,
                tts_codec_vocab_, n_embd_, eps_,
                qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM |
                qwen_aiv::GEMV_FLAG_EMIT_NORM    | qwen_aiv::GEMV_FLAG_OUT_F32);
        } else if (also_tts_head && tts_npu_head_ready_) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, res_cur, final_norm_w_dev_,
                normed_dev_, act_i8_dev_, act_scale_f32_dev_,
                1, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);
            aclTensor *t_x_i8_d = t2d(act_i8_dev_, 1, n_embd_, ACL_INT8);
            aclTensor *t_x_sc   = t1d(act_scale_f32_dev_, 1, ACL_FLOAT);
            aclTensor *t_log16  = t2d(tts_logits_f16_dev_, 1, tts_codec_vocab_, ACL_FLOAT16);
            qwen_cann::dispatch_w8a8_matmul(
                stream_, workspace_dev_, workspace_size_,
                t_x_i8_d, t_x_sc, tts_codec_head_w8a8_, t_log16);
            aclTensor *t_l16 = t1d(tts_logits_f16_dev_, tts_codec_vocab_, ACL_FLOAT16);
            aclTensor *t_l32 = t1d(tts_logits_f32_dev_, tts_codec_vocab_, ACL_FLOAT);
            uint64_t ws_n = 0; aclOpExecutor *ex = nullptr;
            g_cann.aclnnCastGetWorkspaceSize(t_l16, ACL_FLOAT, t_l32, &ws_n, &ex);
            ensure_workspace_(ws_n);
            g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
            g_cann.aclDestroyTensor(t_l16); g_cann.aclDestroyTensor(t_l32);
            g_cann.aclDestroyTensor(t_log16); g_cann.aclDestroyTensor(t_x_sc); g_cann.aclDestroyTensor(t_x_i8_d);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, res_cur, final_norm_w_dev_,
                normed_dev_, nullptr, nullptr,
                1, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
        }

        if (also_cast_f32) {
            aclTensor *t_out_f16 = t1d(normed_dev_, n_embd_, ACL_FLOAT16);
            aclTensor *t_out_f32 = t1d(output_stage_f32_dev_, n_embd_, ACL_FLOAT);
            uint64_t ws_n = 0;
            aclOpExecutor *ex = nullptr;
            g_cann.aclnnCastGetWorkspaceSize(t_out_f16, ACL_FLOAT, t_out_f32, &ws_n, &ex);
            ensure_workspace_(ws_n);
            g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
            g_cann.aclDestroyTensor(t_out_f16);
            g_cann.aclDestroyTensor(t_out_f32);
        }
        return;
    }

    // Copy cur_dev_ -> residual_dev_ once before layer 0 (Cube path)
    g_cann.aclrtMemcpyAsync(
        residual_dev_, static_cast<size_t>(n_embd_) * sizeof(uint16_t),
        cur_dev_,      static_cast<size_t>(n_embd_) * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_x_i8_d     = t2d(act_i8_dev_, 1, n_embd_, ACL_INT8);
    aclTensor *t_x_i8_q     = t2d(act_i8_dev_, 1, q_dim_,  ACL_INT8);
    aclTensor *t_x_i8_inter = t2d(act_i8_dev_, 1, inter_,  ACL_INT8);
    aclTensor *t_x_sc       = t1d(act_scale_f32_dev_, 1, ACL_FLOAT);
    aclTensor *t_qkv_out    = t2d(qkv_fused_dev_, 1, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = t2d(o_out_dev_, 1, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out     = t2d(gate_up_fused_dev_, 1, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = t2d(ffn_out_dev_, 1, n_embd_, ACL_FLOAT16);

    aclTensor *t_q_bsnd    = nullptr;
    aclTensor *t_attn_bsnd = nullptr;
    aclTensor *t_pse       = nullptr;
    if (!use_aiv_attn) {
        int64_t q_shape[4]   = {1, 1, n_heads_, head_dim_};
        int64_t q_strides[4] = {q_dim_, q_dim_, head_dim_, 1};
        t_q_bsnd    = make_tensor_v2(q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        t_attn_bsnd = make_tensor_v2(attn_out_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        if (use_pse_mask) {
            int64_t pse_shape[4]   = {1, n_heads_, 1, kv_len_view};
            int64_t pse_strides[4] = {kv_len_view, 0, kv_len_view, 1};
            t_pse = make_tensor_v2(decode_pse_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);
        }
    }

    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, cur_dev_, residual_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                1, n_embd_, eps_, qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, residual_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                1, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.qkv_w8a8, t_qkv_out);

        aiv.launch_qk_norm_rope_kv_write(
            stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            decode_pos_i32_dev_, decode_slot_i32_dev_,
            q_dev_, k_cache_dev_[il], v_cache_dev_[il],
            1, n_heads_, n_kv_, head_dim_, eps_);

        if (use_aiv_attn) {
            aiv.launch_flash_decode_gqa_f16(
                stream_, q_dev_, k_cache_dev_[il], v_cache_dev_[il],
                decode_pos_i32_dev_, attn_out_dev_,
                1, n_heads_, n_kv_, head_dim_, MAX_SEQ,
                static_cast<float>(fa_scale));
        } else {
            int64_t kv_shape[4]   = {1, kv_len_view, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(kv_len_view) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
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
                n_kv_, 0, /*innerPrecise=*/0, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        aiv.launch_dynamic_quant_f16_i8(
            stream_, attn_out_dev_, act_i8_dev_, act_scale_f32_dev_, 1, q_dim_);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_dev_, residual_dev_, lw.post_ln_w,
            nullptr, act_i8_dev_, act_scale_f32_dev_,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, gate_up_fused_dev_, nullptr, act_i8_dev_, act_scale_f32_dev_,
            1, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw.down_w8a8, t_ffn_out);
    }

    if (also_tts_head && tts_npu_head_ready_) {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_dev_, residual_dev_, final_norm_w_dev_,
            normed_dev_, act_i8_dev_, act_scale_f32_dev_,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);
        aclTensor *t_log16 = t2d(tts_logits_f16_dev_, 1, tts_codec_vocab_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, tts_codec_head_w8a8_, t_log16);
        aclTensor *t_l16_1d = t1d(tts_logits_f16_dev_, tts_codec_vocab_, ACL_FLOAT16);
        aclTensor *t_l32_1d = t1d(tts_logits_f32_dev_, tts_codec_vocab_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_l16_1d, ACL_FLOAT, t_l32_1d, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_log16);
        g_cann.aclDestroyTensor(t_l16_1d);
        g_cann.aclDestroyTensor(t_l32_1d);
    } else {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_dev_, residual_dev_, final_norm_w_dev_,
            normed_dev_, nullptr, nullptr,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
    }

    if (also_cast_f32) {
        aclTensor *t_out_f16 = t1d(normed_dev_, n_embd_, ACL_FLOAT16);
        aclTensor *t_out_f32 = t1d(output_stage_f32_dev_, n_embd_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_out_f16, ACL_FLOAT, t_out_f32, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_out_f16);
        g_cann.aclDestroyTensor(t_out_f32);
    }

    if (t_pse)       g_cann.aclDestroyTensor(t_pse);
    if (t_q_bsnd)    g_cann.aclDestroyTensor(t_q_bsnd);
    if (t_attn_bsnd) g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_d);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

// ============================================================================
// Core A16W4 Group-128 Decode Body (F16 activations + INT4 fused weights)
// ============================================================================

void TalkerCannEngine::run_w4_decode_body_(int kv_len_view,
                                            bool use_pse_mask,
                                            bool also_cast_f32,
                                            bool also_tts_head) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    const bool use_aiv_attn = use_flash_decode_aiv_;

    g_cann.aclrtMemcpyAsync(
        residual_dev_, static_cast<size_t>(n_embd_) * sizeof(uint16_t),
        cur_dev_,      static_cast<size_t>(n_embd_) * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_norm_f16 = t2d(normed_dev_, 1, n_embd_, ACL_FLOAT16);
    aclTensor *t_qkv_out  = t2d(qkv_fused_dev_, 1, qkv_dim, ACL_FLOAT16);
    aclTensor *t_attn_2d  = t2d(attn_out_dev_, 1, q_dim_, ACL_FLOAT16);
    aclTensor *t_o_out    = t2d(o_out_dev_, 1, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out   = t2d(gate_up_fused_dev_, 1, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_sw_f16   = t2d(gate_dev_, 1, inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out  = t2d(ffn_out_dev_, 1, n_embd_, ACL_FLOAT16);

    aclTensor *t_q_bsnd    = nullptr;
    aclTensor *t_attn_bsnd = nullptr;
    aclTensor *t_pse       = nullptr;
    if (!use_aiv_attn) {
        int64_t q_shape[4]   = {1, 1, n_heads_, head_dim_};
        int64_t q_strides[4] = {q_dim_, q_dim_, head_dim_, 1};
        t_q_bsnd    = make_tensor_v2(q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        t_attn_bsnd = make_tensor_v2(attn_out_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        if (use_pse_mask) {
            int64_t pse_shape[4]   = {1, n_heads_, 1, kv_len_view};
            int64_t pse_strides[4] = {kv_len_view, 0, kv_len_view, 1};
            t_pse = make_tensor_v2(decode_pse_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);
        }
    }

    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, cur_dev_, residual_dev_, lw.input_ln_w,
                normed_dev_, nullptr, nullptr,
                1, n_embd_, eps_, qwen_aiv::FLAG_EMIT_F16);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, residual_dev_, lw.input_ln_w,
                normed_dev_, nullptr, nullptr,
                1, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
        }

        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_norm_f16, lw.qkv_w4, t_qkv_out);

        aiv.launch_qk_norm_rope_kv_write(
            stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            decode_pos_i32_dev_, decode_slot_i32_dev_,
            q_dev_, k_cache_dev_[il], v_cache_dev_[il],
            1, n_heads_, n_kv_, head_dim_, eps_);

        if (use_aiv_attn) {
            aiv.launch_flash_decode_gqa_f16(
                stream_, q_dev_, k_cache_dev_[il], v_cache_dev_[il],
                decode_pos_i32_dev_, attn_out_dev_,
                1, n_heads_, n_kv_, head_dim_, MAX_SEQ,
                static_cast<float>(fa_scale));
        } else {
            int64_t kv_shape[4]   = {1, kv_len_view, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(kv_len_view) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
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
                n_kv_, 0, 0, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_attn_2d, lw.o_w4, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_dev_, residual_dev_, lw.post_ln_w,
            normed_dev_, nullptr, nullptr,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);

        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_norm_f16, lw.gate_up_w4, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, gate_up_fused_dev_, gate_dev_, nullptr, nullptr,
            1, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_F16);

        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_sw_f16, lw.down_w4, t_ffn_out);
    }

    if (also_tts_head && tts_npu_head_ready_) {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_dev_, residual_dev_, final_norm_w_dev_,
            normed_dev_, act_i8_dev_, act_scale_f32_dev_,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);
        aclTensor *t_x_i8_d = t2d(act_i8_dev_, 1, n_embd_, ACL_INT8);
        aclTensor *t_x_sc   = t1d(act_scale_f32_dev_, 1, ACL_FLOAT);
        aclTensor *t_log16  = t2d(tts_logits_f16_dev_, 1, tts_codec_vocab_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, tts_codec_head_w8a8_, t_log16);
        aclTensor *t_l16_1d = t1d(tts_logits_f16_dev_, tts_codec_vocab_, ACL_FLOAT16);
        aclTensor *t_l32_1d = t1d(tts_logits_f32_dev_, tts_codec_vocab_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_l16_1d, ACL_FLOAT, t_l32_1d, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_x_i8_d);
        g_cann.aclDestroyTensor(t_x_sc);
        g_cann.aclDestroyTensor(t_log16);
        g_cann.aclDestroyTensor(t_l16_1d);
        g_cann.aclDestroyTensor(t_l32_1d);
    } else {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_dev_, residual_dev_, final_norm_w_dev_,
            normed_dev_, nullptr, nullptr,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
    }

    if (also_cast_f32) {
        aclTensor *t_out_f16 = t1d(normed_dev_, n_embd_, ACL_FLOAT16);
        aclTensor *t_out_f32 = t1d(output_stage_f32_dev_, n_embd_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_out_f16, ACL_FLOAT, t_out_f32, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_out_f16);
        g_cann.aclDestroyTensor(t_out_f32);
    }

    if (t_pse)       g_cann.aclDestroyTensor(t_pse);
    if (t_q_bsnd)    g_cann.aclDestroyTensor(t_q_bsnd);
    if (t_attn_bsnd) g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_norm_f16);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_attn_2d);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_sw_f16);
    g_cann.aclDestroyTensor(t_ffn_out);
}

// ============================================================================
// Public Zero-Copy On-Device Decode (with 6-Bucket Fixed-Shape aclGraph)
// ============================================================================

void TalkerCannEngine::forward_decode_from_dev_f16(int pos, bool also_cast_f32) {
    assert(ready_);
    assert(pos >= 0 && pos < MAX_SEQ);

    if (!w8a8_nz_applied_ && !w4_applied_) {
        // Legacy fallback: cur_dev_ already holds F16; run legacy body.
        run_decode_body_(pos);
        if (pos + 1 > kv_cache_len_) kv_cache_len_ = pos + 1;
        return;
    }

    // Upload 4-byte pos & slot to device buffers (async on stream_).
    int32_t pos32 = static_cast<int32_t>(pos);
    g_cann.aclrtMemcpyAsync(decode_pos_i32_dev_, sizeof(int32_t),
                            &pos32, sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(decode_slot_i32_dev_, sizeof(int32_t),
                            &pos32, sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (single_graph_applied_) {
        const bool use_aiv_attn = use_flash_decode_aiv_;
        const int bidx  = use_aiv_attn ? 0 : select_decode_bucket_(pos);
        const int b_len = use_aiv_attn ? MAX_SEQ : DECODE_BUCKETS[bidx];

        if (!use_aiv_attn) {
            std::vector<uint16_t> mask(static_cast<size_t>(b_len), 0xFC00U); // F16 -INF
            std::fill(mask.begin(), mask.begin() + (pos + 1), static_cast<uint16_t>(0x0000U));
            g_cann.aclrtMemcpyAsync(decode_pse_mask_dev_, mask.size() * sizeof(uint16_t),
                                    mask.data(), mask.size() * sizeof(uint16_t),
                                    ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        }

        aclmdlRI &slot = also_cast_f32 ? single_decode_graphs_f32_[bidx]
                                       : single_decode_graphs_[bidx];
        if (slot != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(slot, stream_) == ACL_SUCCESS) {
                if (pos + 1 > kv_cache_len_) kv_cache_len_ = pos + 1;
                return;
            }
            g_cann.aclmdlRIDestroy(slot);
            slot = nullptr;
        }

        // Warm run once to lock workspace size, then capture fixed graph.
        if (w8a8_nz_applied_) {
            run_w8a8_nz_decode_body_(b_len, !use_aiv_attn, also_cast_f32, false);
        } else {
            run_w4_decode_body_(b_len, !use_aiv_attn, also_cast_f32, false);
        }
        g_cann.aclrtSynchronizeStream(stream_);

        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            if (w8a8_nz_applied_) {
                run_w8a8_nz_decode_body_(b_len, !use_aiv_attn, also_cast_f32, false);
            } else {
                run_w4_decode_body_(b_len, !use_aiv_attn, also_cast_f32, false);
            }
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                slot = g;
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        if (pos + 1 > kv_cache_len_) kv_cache_len_ = pos + 1;
        return;
    }

    // Eager V2 decode (exact kv_len = pos + 1, no mask needed).
    if (w8a8_nz_applied_) {
        run_w8a8_nz_decode_body_(pos + 1, false, also_cast_f32);
    } else {
        run_w4_decode_body_(pos + 1, false, also_cast_f32);
    }
    if (pos + 1 > kv_cache_len_) kv_cache_len_ = pos + 1;
}

// ============================================================================
// Core W8A8 FRACTAL_NZ / W4 Batched Prefill (reads F16 embeds directly on NPU)
// ============================================================================

void TalkerCannEngine::run_w8a8_nz_prefill_core_(int seq_len, int start_pos,
                                                  bool also_cast_f32) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int seq_len_total = start_pos + seq_len;
    const int64_t qkv_dim   = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale   = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    // Upload [seq_len] positions/slots & causal pseShift [seq_len, seq_len_total].
    std::vector<int32_t> pos_vec(static_cast<size_t>(seq_len));
    for (int s = 0; s < seq_len; ++s) pos_vec[static_cast<size_t>(s)] = start_pos + s;
    g_cann.aclrtMemcpy(decode_pos_i32_dev_, pos_vec.size() * sizeof(int32_t),
                       pos_vec.data(), pos_vec.size() * sizeof(int32_t),
                       ACL_MEMCPY_HOST_TO_DEVICE);
    g_cann.aclrtMemcpy(decode_slot_i32_dev_, pos_vec.size() * sizeof(int32_t),
                       pos_vec.data(), pos_vec.size() * sizeof(int32_t),
                       ACL_MEMCPY_HOST_TO_DEVICE);

    if (!bp_bool_mask_dev_) {
        std::vector<uint8_t> mu8(2048ULL * 2048ULL, 1);
        for (int i = 0; i < 2048; ++i) std::memset(mu8.data() + static_cast<size_t>(i) * 2048, 0, i + 1);
        alloc_dev_(&bp_bool_mask_dev_, mu8.size());
        g_cann.aclrtMemcpy(bp_bool_mask_dev_, mu8.size(), mu8.data(), mu8.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    }

    auto run_body = [&]() {
    g_cann.aclrtMemcpyAsync(
        residual_batch_dev_, static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
        cur_batch_dev_,      static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_x_i8_d     = t2d(act_i8_dev_, seq_len, n_embd_, ACL_INT8);
    aclTensor *t_x_i8_q     = t2d(act_i8_dev_, seq_len, q_dim_,  ACL_INT8);
    aclTensor *t_x_i8_inter = t2d(act_i8_dev_, seq_len, inter_,  ACL_INT8);
    aclTensor *t_x_sc       = t1d(act_scale_f32_dev_, seq_len, ACL_FLOAT);
    aclTensor *t_qkv_out    = t2d(qkv_fused_dev_, seq_len, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = t2d(o_out_batch_dev_, seq_len, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out     = t2d(gate_up_fused_dev_, seq_len, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = t2d(ffn_out_batch_dev_, seq_len, n_embd_, ACL_FLOAT16);

    int64_t q_shape[4]   = {1, seq_len, n_heads_, head_dim_};
    int64_t q_strides[4] = {static_cast<int64_t>(seq_len) * q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = make_tensor_v2(q_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = make_tensor_v2(attn_out_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    int64_t bm_shape[2]   = {2048, 2048};
    int64_t bm_strides[2] = {2048, 1};
    aclTensor *t_pse = make_tensor_v2(bp_bool_mask_dev_, 2, bm_shape, bm_strides, ACL_BOOL);

    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, cur_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                seq_len, n_embd_, eps_, qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                seq_len, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.qkv_w8a8, t_qkv_out);

        aiv.launch_qk_norm_rope_kv_write(
            stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            decode_pos_i32_dev_, decode_slot_i32_dev_,
            q_batch_dev_, k_cache_dev_[il], v_cache_dev_[il],
            seq_len, n_heads_, n_kv_, head_dim_, eps_);

        {
            int64_t kv_shape[4]   = {1, seq_len_total, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(seq_len_total) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
            aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
            uint64_t fa_ws = 0;
            aclOpExecutor *fa_exec = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q_bsnd, t_kl, t_vl,
                nullptr, t_pse, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_heads_, fa_scale, 65535, 65535, layout,
                n_kv_, /*sparseMode=*/3, /*innerPrecise=*/0, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        aiv.launch_dynamic_quant_f16_i8(
            stream_, attn_out_batch_dev_, act_i8_dev_, act_scale_f32_dev_,
            seq_len, q_dim_);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_batch_dev_, residual_batch_dev_, lw.post_ln_w,
            nullptr, act_i8_dev_, act_scale_f32_dev_,
            seq_len, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, gate_up_fused_dev_, nullptr, act_i8_dev_, act_scale_f32_dev_,
            seq_len, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw.down_w8a8, t_ffn_out);
    }

    // Final Residual Add + RMSNorm on ONLY the last token row -> prefill_last_f16_dev_!
    uint16_t *last_ffn = reinterpret_cast<uint16_t *>(ffn_out_batch_dev_) +
                         static_cast<size_t>(seq_len - 1) * n_embd_;
    uint16_t *last_res = reinterpret_cast<uint16_t *>(residual_batch_dev_) +
                         static_cast<size_t>(seq_len - 1) * n_embd_;
    aiv.launch_add_rmsnorm_quant_i8(
        stream_, last_ffn, last_res, final_norm_w_dev_,
        prefill_last_f16_dev_, nullptr, nullptr,
        1, n_embd_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);

    if (also_cast_f32) {
        aclTensor *t_f16 = t1d(prefill_last_f16_dev_, n_embd_, ACL_FLOAT16);
        aclTensor *t_f32 = t1d(output_stage_f32_dev_, n_embd_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_f16, ACL_FLOAT, t_f32, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_f16);
        g_cann.aclDestroyTensor(t_f32);
    }

    g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_d);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);

    };

    if (single_graph_applied_ && !also_cast_f32 && start_pos == 9 && seq_len > 0 && seq_len <= 256 && (seq_len % 16) == 0) {
        auto it = v2_prefill_p9_graphs_.find(seq_len);
        if (it != v2_prefill_p9_graphs_.end() && it->second != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(it->second, stream_) == ACL_SUCCESS) return;
            g_cann.aclmdlRIDestroy(it->second);
            v2_prefill_p9_graphs_.erase(it);
        }
        run_body();
        g_cann.aclrtSynchronizeStream(stream_);
        void *prev_ws = workspace_dev_;
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_body();
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                if (workspace_dev_ == prev_ws) v2_prefill_p9_graphs_[seq_len] = g;
                else g_cann.aclmdlRIDestroy(g);
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        return;
    }
    if (single_graph_applied_ && start_pos == 0 && seq_len > 0 && seq_len <= MAX_V2_PREFILL_GRAPH_SEQ) {
        aclmdlRI &gslot = v2_prefill_graphs_[seq_len][also_cast_f32 ? 1 : 0];
        if (gslot != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(gslot, stream_) == ACL_SUCCESS) return;
            g_cann.aclmdlRIDestroy(gslot);
            gslot = nullptr;
        }
        // Warm run to lock workspace, then capture fixed prefill graph (20x faster xvec prefill!)
        run_body();
        g_cann.aclrtSynchronizeStream(stream_);
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_body();
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                gslot = g;
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        return;
    }
    run_body();}

void TalkerCannEngine::run_w4_prefill_core_(int seq_len, int start_pos,
                                             bool also_cast_f32) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int seq_len_total = start_pos + seq_len;
    const int64_t qkv_dim   = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale   = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    std::vector<int32_t> pos_vec(static_cast<size_t>(seq_len));
    for (int s = 0; s < seq_len; ++s) pos_vec[static_cast<size_t>(s)] = start_pos + s;
    g_cann.aclrtMemcpyAsync(decode_pos_i32_dev_, pos_vec.size() * sizeof(int32_t),
                            pos_vec.data(), pos_vec.size() * sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(decode_slot_i32_dev_, pos_vec.size() * sizeof(int32_t),
                            pos_vec.data(), pos_vec.size() * sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    std::vector<uint16_t> mask(static_cast<size_t>(seq_len) * seq_len_total, 0xFC00U);
    for (int i = 0; i < seq_len; ++i) {
        uint16_t *row = mask.data() + static_cast<size_t>(i) * seq_len_total;
        std::fill(row, row + start_pos + i + 1, static_cast<uint16_t>(0x0000U));
    }
    g_cann.aclrtMemcpyAsync(causal_mask_dev_, mask.size() * sizeof(uint16_t),
                            mask.data(), mask.size() * sizeof(uint16_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    g_cann.aclrtMemcpyAsync(
        residual_batch_dev_, static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
        cur_batch_dev_,      static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_norm_f16 = t2d(normed_batch_dev_, seq_len, n_embd_, ACL_FLOAT16);
    aclTensor *t_qkv_out  = t2d(qkv_fused_dev_, seq_len, qkv_dim, ACL_FLOAT16);
    aclTensor *t_attn_2d  = t2d(attn_out_batch_dev_, seq_len, q_dim_, ACL_FLOAT16);
    aclTensor *t_o_out    = t2d(o_out_batch_dev_, seq_len, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out   = t2d(gate_up_fused_dev_, seq_len, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_sw_f16   = t2d(gate_batch_dev_, seq_len, inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out  = t2d(ffn_out_batch_dev_, seq_len, n_embd_, ACL_FLOAT16);

    int64_t q_shape[4]   = {1, seq_len, n_heads_, head_dim_};
    int64_t q_strides[4] = {static_cast<int64_t>(seq_len) * q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = make_tensor_v2(q_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = make_tensor_v2(attn_out_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    int64_t pse_shape[4]   = {1, n_heads_, seq_len, seq_len_total};
    int64_t pse_strides[4] = {static_cast<int64_t>(seq_len) * seq_len_total, 0, seq_len_total, 1};
    aclTensor *t_pse = make_tensor_v2(causal_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);

    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];
        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, cur_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                normed_batch_dev_, nullptr, nullptr,
                seq_len, n_embd_, eps_, qwen_aiv::FLAG_EMIT_F16);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                normed_batch_dev_, nullptr, nullptr,
                seq_len, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
        }
        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_norm_f16, lw.qkv_w4, t_qkv_out);
        aiv.launch_qk_norm_rope_kv_write(
            stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            decode_pos_i32_dev_, decode_slot_i32_dev_,
            q_batch_dev_, k_cache_dev_[il], v_cache_dev_[il],
            seq_len, n_heads_, n_kv_, head_dim_, eps_);
        {
            int64_t kv_shape[4]   = {1, seq_len_total, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(seq_len_total) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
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
                n_kv_, 0, 2, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }
        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_attn_2d, lw.o_w4, t_o_out);
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_batch_dev_, residual_batch_dev_, lw.post_ln_w,
            normed_batch_dev_, nullptr, nullptr,
            seq_len, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_norm_f16, lw.gate_up_w4, t_gu_out);
        aiv.launch_swiglu_quant_i8(
            stream_, gate_up_fused_dev_, gate_batch_dev_, nullptr, nullptr,
            seq_len, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_F16);
        qwen_cann::dispatch_a16w4_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_sw_f16, lw.down_w4, t_ffn_out);
    }

    uint16_t *last_ffn = reinterpret_cast<uint16_t *>(ffn_out_batch_dev_) +
                         static_cast<size_t>(seq_len - 1) * n_embd_;
    uint16_t *last_res = reinterpret_cast<uint16_t *>(residual_batch_dev_) +
                         static_cast<size_t>(seq_len - 1) * n_embd_;
    aiv.launch_add_rmsnorm_quant_i8(
        stream_, last_ffn, last_res, final_norm_w_dev_,
        prefill_last_f16_dev_, nullptr, nullptr,
        1, n_embd_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);

    if (also_cast_f32) {
        aclTensor *t_f16 = t1d(prefill_last_f16_dev_, n_embd_, ACL_FLOAT16);
        aclTensor *t_f32 = t1d(output_stage_f32_dev_, n_embd_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_f16, ACL_FLOAT, t_f32, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_f16);
        g_cann.aclDestroyTensor(t_f32);
    }

    g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_norm_f16);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_attn_2d);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_sw_f16);
    g_cann.aclDestroyTensor(t_ffn_out);
}

void TalkerCannEngine::forward_prefill_from_dev_f16(const void *embeds_f16_dev,
                                                    int seq_len, int start_pos,
                                                    float *last_hidden_out) {
    assert(ready_);
    assert(seq_len > 0 && start_pos >= 0 && start_pos + seq_len <= MAX_SEQ);

    if (seq_len > MAX_PREFILL) {
        int processed = 0;
        while (processed < seq_len) {
            int chunk = std::min(MAX_PREFILL, seq_len - processed);
            const auto *chunk_ptr =
                reinterpret_cast<const uint16_t *>(embeds_f16_dev) +
                static_cast<size_t>(processed) * n_embd_;
            const bool is_last = (processed + chunk == seq_len);
            forward_prefill_from_dev_f16(chunk_ptr, chunk, start_pos + processed,
                                         is_last ? last_hidden_out : nullptr);
            processed += chunk;
        }
        return;
    }

    if (embeds_f16_dev != cur_batch_dev_) {
        g_cann.aclrtMemcpyAsync(
            cur_batch_dev_,
            static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
            embeds_f16_dev,
            static_cast<size_t>(seq_len) * n_embd_ * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }

    const bool need_f32 = (last_hidden_out != nullptr);
    if (w8a8_nz_applied_) {
        run_w8a8_nz_prefill_core_(seq_len, start_pos, need_f32);
    } else if (w4_applied_) {
        run_w4_prefill_core_(seq_len, start_pos, need_f32);
    } else {
        // Legacy fallback: download or cast? Caller using legacy mode uses forward_prefill.
        std::vector<uint16_t> h16(static_cast<size_t>(seq_len) * n_embd_);
        g_cann.aclrtSynchronizeStream(stream_);
        g_cann.aclrtMemcpy(h16.data(), h16.size() * sizeof(uint16_t),
                           cur_batch_dev_, h16.size() * sizeof(uint16_t),
                           ACL_MEMCPY_DEVICE_TO_HOST);
        std::vector<float> hf32(h16.size());
        for (size_t i = 0; i < h16.size(); ++i) {
            hf32[i] = qwen_quant::f16_to_f32(h16[i]);
        }
        forward_prefill(hf32.data(), seq_len, start_pos, last_hidden_out);
        return;
    }

    if (last_hidden_out) {
        g_cann.aclrtSynchronizeStream(stream_);
        g_cann.aclrtMemcpy(last_hidden_out,
                           static_cast<size_t>(n_embd_) * sizeof(float),
                           output_stage_f32_dev_,
                           static_cast<size_t>(n_embd_) * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_HOST);
    }

    int end_pos = start_pos + seq_len;
    if (end_pos > kv_cache_len_) kv_cache_len_ = end_pos;
}

// ============================================================================
// KV Prefix Snapshot & Restore (ASR constant pre_tokens cache)
// ============================================================================

bool TalkerCannEngine::snapshot_prefix_kv(int prefix_len) {
    if (!ready_ || prefix_len <= 0 || prefix_len > MAX_SEQ) return false;
    for (auto &p : prefix_k_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : prefix_v_dev_) qwen_cann::free_dev_ptr(p);
    prefix_k_dev_.assign(n_layers_, nullptr);
    prefix_v_dev_.assign(n_layers_, nullptr);

    const size_t bytes = static_cast<size_t>(prefix_len) * kv_dim_ * sizeof(uint16_t);
    for (int il = 0; il < n_layers_; ++il) {
        alloc_dev_(&prefix_k_dev_[il], bytes);
        alloc_dev_(&prefix_v_dev_[il], bytes);
        g_cann.aclrtMemcpyAsync(prefix_k_dev_[il], bytes,
                                k_cache_dev_[il], bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(prefix_v_dev_[il], bytes,
                                v_cache_dev_[il], bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    g_cann.aclrtSynchronizeStream(stream_);
    prefix_kv_len_ = prefix_len;
    return true;
}

bool TalkerCannEngine::restore_prefix_kv() {
    if (!ready_ || prefix_kv_len_ <= 0 || prefix_k_dev_.empty()) return false;
    const size_t bytes = static_cast<size_t>(prefix_kv_len_) * kv_dim_ * sizeof(uint16_t);
    for (int il = 0; il < n_layers_; ++il) {
        g_cann.aclrtMemcpyAsync(k_cache_dev_[il], bytes,
                                prefix_k_dev_[il], bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(v_cache_dev_[il], bytes,
                                prefix_v_dev_[il], bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    kv_cache_len_ = prefix_kv_len_;
    return true;
}

// ============================================================================
// Batched Single-Step Decode (B = 1..16) — turns HBM-bound B=1 into compute-
// dense batched W8A8 FRACTAL_NZ + batched FIAv2 for OminiX-API serving!
// ============================================================================

bool TalkerCannEngine::init_batch_kv(int max_batch, int max_seq_per_slot) {
    if (!ready_ || max_batch <= 0 || max_batch > MAX_PREFILL ||
        max_seq_per_slot <= 0 || max_seq_per_slot > MAX_SEQ) {
        return false;
    }
    if (batch_max_b_ >= max_batch && batch_max_seq_ >= max_seq_per_slot && !batch_k_cache_dev_.empty()) {
        return true;
    }
    for (auto &p : batch_k_cache_dev_) qwen_cann::free_dev_ptr(p);
    for (auto &p : batch_v_cache_dev_) qwen_cann::free_dev_ptr(p);
    qwen_cann::free_dev_ptr(batch_pse_mask_dev_);

    batch_max_b_ = max_batch;
    batch_max_seq_ = max_seq_per_slot;
    batch_k_cache_dev_.assign(n_layers_, nullptr);
    batch_v_cache_dev_.assign(n_layers_, nullptr);

    const size_t layer_bytes =
        static_cast<size_t>(batch_max_b_) * batch_max_seq_ * kv_dim_ * sizeof(uint16_t);
    std::vector<uint16_t> zeros;
    if (!use_flash_decode_aiv_) {
        zeros.assign(static_cast<size_t>(batch_max_b_) * batch_max_seq_ * kv_dim_, 0U);
    }
    for (int il = 0; il < n_layers_; ++il) {
        alloc_dev_(&batch_k_cache_dev_[il], layer_bytes);
        alloc_dev_(&batch_v_cache_dev_[il], layer_bytes);
        if (!use_flash_decode_aiv_) {
            upload_(batch_k_cache_dev_[il], zeros.data(), layer_bytes);
            upload_(batch_v_cache_dev_[il], zeros.data(), layer_bytes);
        }
    }
    alloc_dev_(&batch_pse_mask_dev_,
               static_cast<size_t>(batch_max_b_) * batch_max_seq_ * sizeof(uint16_t));
    return true;
}

void TalkerCannEngine::invalidate_bp_graphs_() {
    if (g_cann.aclmdlRIDestroy) {
        for (auto &kv : bp_graphs_) {
            if (kv.second) g_cann.aclmdlRIDestroy(kv.second);
        }
    }
    bp_graphs_.clear();
}

bool TalkerCannEngine::ensure_bp_buf_(void *&ptr, size_t &cap, size_t need) {
    if (need <= cap) return true;
    size_t alloc_sz = (need + 65535ULL) & ~65535ULL;
    invalidate_bp_graphs_();
    qwen_cann::free_dev_ptr(ptr);
    cap = 0;
    if (g_cann.aclrtMalloc(&ptr, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    cap = alloc_sz;
    return true;
}

void TalkerCannEngine::forward_prefill_batch_from_dev_f16(
    int batch_size, int seq_pad,
    const int32_t *valid_lens,
    const void *embeds_f16_dev,
    void *out_last_hidden_f16_dev) {
    assert(ready_ && w8a8_nz_applied_);
    assert(batch_size > 0 && batch_size <= batch_max_b_);
    assert(seq_pad > 0 && seq_pad <= batch_max_seq_);

    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int64_t B = batch_size;
    const int64_t S = seq_pad;
    const int64_t T = B * S;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const int64_t max_act = std::max({n_embd_, q_dim_, inter_});
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    const size_t E = sizeof(uint16_t);
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    bool ok = ensure_bp_buf_(bp_res_dev_,         bp_res_cap_,    static_cast<size_t>(T) * n_embd_ * E) &&
              ensure_bp_buf_(bp_qkv_dev_,         bp_qkv_cap_,    static_cast<size_t>(T) * qkv_dim * E) &&
              ensure_bp_buf_(bp_q_dev_,           bp_q_cap_,      static_cast<size_t>(T) * q_dim_ * E) &&
              ensure_bp_buf_(bp_attn_dev_,        bp_attn_cap_,   static_cast<size_t>(T) * q_dim_ * E) &&
              ensure_bp_buf_(bp_o_dev_,           bp_o_cap_,      static_cast<size_t>(T) * n_embd_ * E) &&
              ensure_bp_buf_(bp_gu_dev_,          bp_gu_cap_,     static_cast<size_t>(T) * 2 * inter_ * E) &&
              ensure_bp_buf_(bp_ffn_dev_,         bp_ffn_cap_,    static_cast<size_t>(T) * n_embd_ * E) &&
              ensure_bp_buf_(bp_act_i8_dev_,      bp_act_i8_cap_, static_cast<size_t>(T) * max_act) &&
              ensure_bp_buf_(bp_act_sc_dev_,      bp_act_sc_cap_, static_cast<size_t>(T) * sizeof(float)) &&
              ensure_bp_buf_(bp_pos_i32_dev_,     bp_pos_cap_,    static_cast<size_t>(T) * sizeof(int32_t)) &&
              ensure_bp_buf_(bp_slot_i32_dev_,    bp_slot_cap_,   static_cast<size_t>(T) * sizeof(int32_t)) &&
              ensure_bp_buf_(bp_causal_mask_dev_, bp_mask_cap_,   static_cast<size_t>(B) * S * S * E);
    assert(ok); (void)ok;

    if (bp_cached_b_ != batch_size || bp_cached_s_ != seq_pad) {
        std::vector<int32_t> pos_h(static_cast<size_t>(T));
        std::vector<int32_t> slot_h(static_cast<size_t>(T));
        for (int b = 0; b < batch_size; ++b) {
            const int slot_base = b * batch_max_seq_;
            for (int t = 0; t < seq_pad; ++t) {
                pos_h[static_cast<size_t>(b) * S + t]  = t;
                slot_h[static_cast<size_t>(b) * S + t] = slot_base + t;
            }
        }
        g_cann.aclrtMemcpy(bp_pos_i32_dev_, pos_h.size() * sizeof(int32_t),
                           pos_h.data(), pos_h.size() * sizeof(int32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
        g_cann.aclrtMemcpy(bp_slot_i32_dev_, slot_h.size() * sizeof(int32_t),
                           slot_h.data(), slot_h.size() * sizeof(int32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
        bp_cached_b_ = batch_size;
        bp_cached_s_ = seq_pad;
    }
    if (!bp_bool_mask_dev_) {
        std::vector<uint8_t> mu8(2048ULL * 2048ULL, 1);
        for (int i = 0; i < 2048; ++i) std::memset(mu8.data() + static_cast<size_t>(i) * 2048, 0, i + 1);
        alloc_dev_(&bp_bool_mask_dev_, mu8.size());
        g_cann.aclrtMemcpy(bp_bool_mask_dev_, mu8.size(), mu8.data(), mu8.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    }

    g_cann.aclrtMemcpyAsync(bp_res_dev_, static_cast<size_t>(T) * n_embd_ * E,
                            embeds_f16_dev, static_cast<size_t>(T) * n_embd_ * E,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_x_i8_d     = t2d(bp_act_i8_dev_, T, n_embd_, ACL_INT8);
    aclTensor *t_x_i8_q     = t2d(bp_act_i8_dev_, T, q_dim_,  ACL_INT8);
    aclTensor *t_x_i8_inter = t2d(bp_act_i8_dev_, T, inter_,  ACL_INT8);
    aclTensor *t_x_sc       = t1d(bp_act_sc_dev_, T, ACL_FLOAT);
    aclTensor *t_qkv_out    = t2d(bp_qkv_dev_, T, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = t2d(bp_o_dev_, T, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out     = t2d(bp_gu_dev_, T, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = t2d(bp_ffn_dev_, T, n_embd_, ACL_FLOAT16);

    int64_t q_shape[4]   = {B, S, n_heads_, head_dim_};
    int64_t q_strides[4] = {S * q_dim_, q_dim_, head_dim_, 1};
    aclTensor *t_q_bsnd    = make_tensor_v2(bp_q_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = make_tensor_v2(bp_attn_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

    int64_t bm_shape[2]   = {2048, 2048};
    int64_t bm_strides[2] = {2048, 1};
    aclTensor *t_pse = make_tensor_v2(bp_bool_mask_dev_, 2, bm_shape, bm_strides, ACL_BOOL);

    void *prev_ws = workspace_dev_;
    auto run_bp_layers = [&]() {
    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, bp_res_dev_, bp_res_dev_, lw.input_ln_w,
                nullptr, bp_act_i8_dev_, bp_act_sc_dev_,
                static_cast<int>(T), n_embd_, eps_, qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, bp_ffn_dev_, bp_res_dev_, lw.input_ln_w,
                nullptr, bp_act_i8_dev_, bp_act_sc_dev_,
                static_cast<int>(T), n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.qkv_w8a8, t_qkv_out);

        // Writes rotated K & V DIRECTLY into batch_k_cache_dev_[il] / batch_v_cache_dev_[il]!
        aiv.launch_qk_norm_rope_kv_write(
            stream_, bp_qkv_dev_, lw.q_norm_w, lw.k_norm_w,
            rope_cos_dev_, rope_sin_dev_,
            bp_pos_i32_dev_, bp_slot_i32_dev_,
            bp_q_dev_, batch_k_cache_dev_[il], batch_v_cache_dev_[il],
            static_cast<int>(T), n_heads_, n_kv_, head_dim_, eps_);

        {
            int64_t kv_shape[4]   = {B, S, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(batch_max_seq_) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(batch_k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(batch_v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
            aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
            uint64_t fa_ws = 0;
            aclOpExecutor *fa_exec = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q_bsnd, t_kl, t_vl,
                nullptr, t_pse, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_heads_, fa_scale, 65535, 65535, layout,
                n_kv_, /*sparseMode=*/2, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        aiv.launch_dynamic_quant_f16_i8(
            stream_, bp_attn_dev_, bp_act_i8_dev_, bp_act_sc_dev_,
            static_cast<int>(T), q_dim_);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, bp_o_dev_, bp_res_dev_, lw.post_ln_w,
            nullptr, bp_act_i8_dev_, bp_act_sc_dev_,
            static_cast<int>(T), n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, bp_gu_dev_, nullptr, bp_act_i8_dev_, bp_act_sc_dev_,
            static_cast<int>(T), inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw.down_w8a8, t_ffn_out);
    }
    };
    const bool use_bp_graph = single_graph_applied_ && g_cann.has_aclgraph() &&
                              (std::getenv("TALKER_BP_NO_GRAPH") == nullptr);
    if (use_bp_graph) {
        const uint64_t gkey = (static_cast<uint64_t>(batch_size) << 32) | static_cast<uint64_t>(seq_pad);
        auto it = bp_graphs_.find(gkey);
        bool replayed = false;
        if (it != bp_graphs_.end() && it->second != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(it->second, stream_) == ACL_SUCCESS) {
                replayed = true;
            } else {
                g_cann.aclmdlRIDestroy(it->second);
                bp_graphs_.erase(it);
            }
        }
        if (!replayed) {
            run_bp_layers();
            g_cann.aclrtSynchronizeStream(stream_);
            if (workspace_dev_ != prev_ws) {
                invalidate_single_decode_graphs_();
                invalidate_batch_decode_graphs_();
                invalidate_bp_graphs_();
                prev_ws = workspace_dev_;
            }
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_bp_layers();
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    bp_graphs_[gkey] = g;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        run_bp_layers();
    }

    if (workspace_dev_ != prev_ws) {
        invalidate_single_decode_graphs_();
        invalidate_batch_decode_graphs_();
    invalidate_bp_graphs_();
    }

    // Final Residual Add + RMSNorm ONLY on each clip's last valid token row -> out_last_hidden_f16_dev[b]
    for (int b = 0; b < batch_size; ++b) {
        const int vl = std::max(1, std::min(valid_lens[b], seq_pad));
        const size_t row_off = (static_cast<size_t>(b) * S + (vl - 1)) * n_embd_;
        void *ffn_row = reinterpret_cast<uint16_t *>(bp_ffn_dev_) + row_off;
        void *res_row = reinterpret_cast<uint16_t *>(bp_res_dev_) + row_off;
        void *out_row = reinterpret_cast<uint16_t *>(out_last_hidden_f16_dev) +
                        static_cast<size_t>(b) * n_embd_;
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_row, res_row, final_norm_w_dev_,
            out_row, nullptr, nullptr,
            1, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
    }

    g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_d);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

void TalkerCannEngine::copy_kv_to_batch_slot(int batch_idx, int seq_len) {
    assert(batch_idx >= 0 && batch_idx < batch_max_b_);
    assert(seq_len >= 0 && seq_len <= batch_max_seq_);
    if (seq_len == 0) return;
    const size_t copy_bytes = static_cast<size_t>(seq_len) * kv_dim_ * sizeof(uint16_t);
    const size_t slot_elems = static_cast<size_t>(batch_idx) * batch_max_seq_ * kv_dim_;
    for (int il = 0; il < n_layers_; ++il) {
        auto *dst_k = reinterpret_cast<uint16_t *>(batch_k_cache_dev_[il]) + slot_elems;
        auto *dst_v = reinterpret_cast<uint16_t *>(batch_v_cache_dev_[il]) + slot_elems;
        g_cann.aclrtMemcpyAsync(dst_k, copy_bytes, k_cache_dev_[il], copy_bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(dst_v, copy_bytes, v_cache_dev_[il], copy_bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
}

void TalkerCannEngine::run_w8a8_nz_batch_decode_body_(int batch_size,
                                                       int kv_len_view,
                                                       void *in_embeds_f16_dev,
                                                       void *out_hidden_f16_dev,
                                                       bool also_tts_head) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int64_t B = batch_size;
    const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    const bool use_aiv_attn = use_flash_decode_aiv_;

    g_cann.aclrtMemcpyAsync(
        residual_batch_dev_, static_cast<size_t>(B) * n_embd_ * sizeof(uint16_t),
        in_embeds_f16_dev,   static_cast<size_t>(B) * n_embd_ * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    aclTensor *t_x_i8_d     = t2d(act_i8_dev_, B, n_embd_, ACL_INT8);
    aclTensor *t_x_i8_q     = t2d(act_i8_dev_, B, q_dim_,  ACL_INT8);
    aclTensor *t_x_i8_inter = t2d(act_i8_dev_, B, inter_,  ACL_INT8);
    aclTensor *t_x_sc       = t1d(act_scale_f32_dev_, B, ACL_FLOAT);
    aclTensor *t_qkv_out    = t2d(qkv_fused_dev_, B, qkv_dim, ACL_FLOAT16);
    aclTensor *t_o_out      = t2d(o_out_batch_dev_, B, n_embd_, ACL_FLOAT16);
    aclTensor *t_gu_out     = t2d(gate_up_fused_dev_, B, 2 * inter_, ACL_FLOAT16);
    aclTensor *t_ffn_out    = t2d(ffn_out_batch_dev_, B, n_embd_, ACL_FLOAT16);

    aclTensor *t_q_bsnd    = nullptr;
    aclTensor *t_attn_bsnd = nullptr;
    aclTensor *t_pse       = nullptr;
    if (!use_aiv_attn) {
        int64_t q_shape[4]   = {B, 1, n_heads_, head_dim_};
        int64_t q_strides[4] = {q_dim_, q_dim_, head_dim_, 1};
        t_q_bsnd    = make_tensor_v2(q_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);
        t_attn_bsnd = make_tensor_v2(attn_out_batch_dev_, 4, q_shape, q_strides, ACL_FLOAT16);

        int64_t pse_shape[4]   = {B, n_heads_, 1, kv_len_view};
        int64_t pse_strides[4] = {kv_len_view, 0, kv_len_view, 1};
        t_pse = make_tensor_v2(batch_pse_mask_dev_, 4, pse_shape, pse_strides, ACL_FLOAT16);
    }

    for (int il = 0; il < n_layers_; ++il) {
        const auto &lw = layer_w_[il];

        if (il == 0) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, in_embeds_f16_dev, residual_batch_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                batch_size, n_embd_, eps_, qwen_aiv::FLAG_EMIT_I8);
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                batch_size, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.qkv_w8a8, t_qkv_out);

        if (use_aiv_attn && head_dim_ == 128) {
            aiv.launch_qk_rope_flashdecode_f16(
                stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_, decode_pos_i32_dev_,
                batch_k_cache_dev_[il], batch_v_cache_dev_[il], attn_out_batch_dev_,
                batch_size, n_heads_, n_kv_, head_dim_, batch_max_seq_,
                eps_, static_cast<float>(fa_scale));
        } else {
            aiv.launch_qk_norm_rope_kv_write(
                stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_,
                decode_pos_i32_dev_, decode_slot_i32_dev_,
                q_batch_dev_, batch_k_cache_dev_[il], batch_v_cache_dev_[il],
                batch_size, n_heads_, n_kv_, head_dim_, eps_);
            if (use_aiv_attn) {
                aiv.launch_flash_decode_gqa_f16(
                    stream_, q_batch_dev_, batch_k_cache_dev_[il], batch_v_cache_dev_[il],
                    decode_pos_i32_dev_, attn_out_batch_dev_,
                    batch_size, n_heads_, n_kv_, head_dim_, batch_max_seq_,
                    static_cast<float>(fa_scale));
            } else {
            int64_t kv_shape[4]   = {B, kv_len_view, n_kv_, head_dim_};
            int64_t kv_strides[4] = {static_cast<int64_t>(batch_max_seq_) * kv_dim_,
                                     kv_dim_, head_dim_, 1};
            aclTensor *t_k = make_tensor_v2(batch_k_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
            aclTensor *t_v = make_tensor_v2(batch_v_cache_dev_[il], 4, kv_shape, kv_strides, ACL_FLOAT16);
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
                n_kv_, 0, /*innerPrecise=*/0, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_exec);
            ensure_workspace_(fa_ws);
            g_cann.aclnnFusedInferAttentionScoreV2(
                fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_exec, stream_);
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
        }

        }
        aiv.launch_dynamic_quant_f16_i8(
            stream_, attn_out_batch_dev_, act_i8_dev_, act_scale_f32_dev_,
            batch_size, q_dim_);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_q, t_x_sc, lw.o_w8a8, t_o_out);

        aiv.launch_add_rmsnorm_quant_i8(
            stream_, o_out_batch_dev_, residual_batch_dev_, lw.post_ln_w,
            nullptr, act_i8_dev_, act_scale_f32_dev_,
            batch_size, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, lw.gate_up_w8a8, t_gu_out);

        aiv.launch_swiglu_quant_i8(
            stream_, gate_up_fused_dev_, nullptr, act_i8_dev_, act_scale_f32_dev_,
            batch_size, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);

        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_inter, t_x_sc, lw.down_w8a8, t_ffn_out);
    }

    if (also_tts_head && tts_npu_head_ready_ && tts_batch_logits_f16_ && tts_batch_logits_f32_) {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_batch_dev_, residual_batch_dev_, final_norm_w_dev_,
            out_hidden_f16_dev, act_i8_dev_, act_scale_f32_dev_,
            batch_size, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16 | qwen_aiv::FLAG_EMIT_I8);
        aclTensor *t_log16 = t2d(tts_batch_logits_f16_, B, tts_codec_vocab_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            stream_, workspace_dev_, workspace_size_,
            t_x_i8_d, t_x_sc, tts_codec_head_w8a8_, t_log16);
        aclTensor *t_l16_1d = t1d(tts_batch_logits_f16_, B * tts_codec_vocab_, ACL_FLOAT16);
        aclTensor *t_l32_1d = t1d(tts_batch_logits_f32_, B * tts_codec_vocab_, ACL_FLOAT);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        g_cann.aclnnCastGetWorkspaceSize(t_l16_1d, ACL_FLOAT, t_l32_1d, &ws_n, &ex);
        ensure_workspace_(ws_n);
        g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
        g_cann.aclDestroyTensor(t_log16);
        g_cann.aclDestroyTensor(t_l16_1d);
        g_cann.aclDestroyTensor(t_l32_1d);
    } else {
        aiv.launch_add_rmsnorm_quant_i8(
            stream_, ffn_out_batch_dev_, residual_batch_dev_, final_norm_w_dev_,
            out_hidden_f16_dev, nullptr, nullptr,
            batch_size, n_embd_, eps_,
            qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
    }

    if (t_pse)       g_cann.aclDestroyTensor(t_pse);
    if (t_q_bsnd)    g_cann.aclDestroyTensor(t_q_bsnd);
    if (t_attn_bsnd) g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_x_i8_d);
    g_cann.aclDestroyTensor(t_x_i8_q);
    g_cann.aclDestroyTensor(t_x_i8_inter);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_qkv_out);
    g_cann.aclDestroyTensor(t_o_out);
    g_cann.aclDestroyTensor(t_gu_out);
    g_cann.aclDestroyTensor(t_ffn_out);
}

void TalkerCannEngine::forward_decode_batch_dev_f16(int batch_size,
                                                    const int32_t *positions,
                                                    void *in_embeds_f16_dev,
                                                    void *out_hidden_f16_dev) {
    assert(ready_ && w8a8_nz_applied_);
    assert(batch_size > 0 && batch_size <= batch_max_b_);

    const int64_t B = batch_size;
    std::vector<int32_t> slots(static_cast<size_t>(B));
    int max_kv_len = 1;
    for (int b = 0; b < batch_size; ++b) {
        const int p = positions[b];
        assert(p >= 0 && p < batch_max_seq_);
        slots[static_cast<size_t>(b)] = b * batch_max_seq_ + p;
        if (p + 1 > max_kv_len) max_kv_len = p + 1;
    }

    const int bucket0_len = std::min(256, batch_max_seq_);
    const int bidx        = (use_flash_decode_aiv_ || max_kv_len <= bucket0_len) ? 0 : 1;
    const int kv_len_view = use_flash_decode_aiv_
                                ? batch_max_seq_
                                : (bidx == 0 ? bucket0_len : batch_max_seq_);

    g_cann.aclrtMemcpy(decode_pos_i32_dev_, static_cast<size_t>(B) * sizeof(int32_t),
                       positions, static_cast<size_t>(B) * sizeof(int32_t),
                       ACL_MEMCPY_HOST_TO_DEVICE);
    if (!use_flash_decode_aiv_) {
        g_cann.aclrtMemcpy(decode_slot_i32_dev_, static_cast<size_t>(B) * sizeof(int32_t),
                           slots.data(), static_cast<size_t>(B) * sizeof(int32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
        std::vector<uint16_t> masks(static_cast<size_t>(B) * kv_len_view, 0xFC00U);
        for (int b = 0; b < batch_size; ++b) {
            uint16_t *mrow = masks.data() + static_cast<size_t>(b) * kv_len_view;
            std::fill(mrow, mrow + positions[b] + 1, static_cast<uint16_t>(0x0000U));
        }
        g_cann.aclrtMemcpy(batch_pse_mask_dev_, masks.size() * sizeof(uint16_t),
                           masks.data(), masks.size() * sizeof(uint16_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // Captured 2-Bucket Batched Cube FIAv2 Decode aclGraph (1 replay for all 28 layers!)
    if (single_graph_applied_ && batch_size < MAX_BATCH_GRAPHS) {
        aclmdlRI &slot = batch_decode_graphs_[batch_size][bidx];
        if (slot != nullptr &&
            batch_graph_in_ptr_[batch_size][bidx] == in_embeds_f16_dev &&
            batch_graph_out_ptr_[batch_size][bidx] == out_hidden_f16_dev) {
            if (g_cann.aclmdlRIExecuteAsync(slot, stream_) == ACL_SUCCESS) {
                return;
            }
            g_cann.aclmdlRIDestroy(slot);
            slot = nullptr;
        }
        if (slot != nullptr) {
            g_cann.aclmdlRIDestroy(slot);
            slot = nullptr;
        }
        // Warm run once eagerly to lock workspace, then capture fixed (B, bucket) graph!
        run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                       in_embeds_f16_dev, out_hidden_f16_dev);
        g_cann.aclrtSynchronizeStream(stream_);
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                           in_embeds_f16_dev, out_hidden_f16_dev);
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                slot = g;
                batch_graph_in_ptr_[batch_size][bidx]  = in_embeds_f16_dev;
                batch_graph_out_ptr_[batch_size][bidx] = out_hidden_f16_dev;
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
        return;
    }

    run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                   in_embeds_f16_dev, out_hidden_f16_dev);
}

// ============================================================================
// Tier-2 Zero-Host TTS Head + Codec Embedding + Next-Frame Builder on NPU
// ============================================================================

bool TalkerCannEngine::init_tts_codec_head_and_emb(const float *codec_head_nk_f32,
                                                   const float *codec_emb_f32,
                                                   int codec_vocab) {
    if (!ready_ || (!w8a8_nz_applied_ && !w4_applied_) ||
        !codec_head_nk_f32 || !codec_emb_f32 || codec_vocab <= 0) {
        return false;
    }
    if (!qwen_aiv::QwenAivRuntime::instance().is_ready()) return false;
    if (!g_cann.has_quant_matmul_nz() && !g_cann.has_quant_matmul_v5()) return false;

    if (!tts_codec_head_w8a8_.upload_from_f32_nk(
            stream_, workspace_dev_, workspace_size_,
            codec_head_nk_f32, codec_vocab, n_embd_, true, /*also_rm=*/true)) {
        return false;
    }

    const size_t emb_elems = static_cast<size_t>(codec_vocab) * n_embd_;
    std::vector<uint16_t> emb16(emb_elems);
    for (size_t i = 0; i < emb_elems; ++i) {
        emb16[i] = qwen_quant::f32_to_f16(codec_emb_f32[i]);
    }
    alloc_dev_(&tts_codec_emb_f16_dev_, emb_elems * sizeof(uint16_t));
    upload_(tts_codec_emb_f16_dev_, emb16.data(), emb_elems * sizeof(uint16_t));

    alloc_dev_(&tts_g0_emb_f16_dev_, static_cast<size_t>(n_embd_) * sizeof(uint16_t));
    alloc_dev_(&tts_logits_f16_dev_, static_cast<size_t>(codec_vocab) * sizeof(uint16_t));
    alloc_dev_(&tts_logits_f32_dev_, static_cast<size_t>(codec_vocab) * sizeof(float));
    alloc_dev_(&tts_pad_f16_dev_,    static_cast<size_t>(n_embd_) * sizeof(uint16_t));

    tts_codec_vocab_    = codec_vocab;
    tts_npu_head_ready_ = true;
    printf("[talker_v2] Zero-host TTS codec_head (W8A8 NZ [%d,%d]) + codec_emb (F16) ENABLED on NPU\n",
           n_embd_, codec_vocab);
    return true;
}

void TalkerCannEngine::upload_tts_trailing_text(const float *trailing_f32,
                                                int n_steps,
                                                const float *tts_pad_f32) {
    if (!tts_npu_head_ready_) return;
    const size_t E = sizeof(uint16_t);
    if (tts_pad_f32) {
        std::vector<uint16_t> p16(static_cast<size_t>(n_embd_));
        for (int i = 0; i < n_embd_; ++i) p16[i] = qwen_quant::f32_to_f16(tts_pad_f32[i]);
        g_cann.aclrtMemcpyAsync(tts_pad_f16_dev_, static_cast<size_t>(n_embd_) * E,
                                p16.data(), static_cast<size_t>(n_embd_) * E,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }
    tts_trailing_len_ = (trailing_f32 && n_steps > 0) ? n_steps : 0;
    if (tts_trailing_len_ > 0) {
        if (tts_trailing_len_ > tts_trailing_cap_) {
            qwen_cann::free_dev_ptr(tts_trailing_f16_dev_);
            tts_trailing_cap_ = std::max(tts_trailing_len_, 256);
            alloc_dev_(&tts_trailing_f16_dev_,
                       static_cast<size_t>(tts_trailing_cap_) * n_embd_ * E);
        }
        const size_t n = static_cast<size_t>(tts_trailing_len_) * n_embd_;
        std::vector<uint16_t> t16(n);
        for (size_t i = 0; i < n; ++i) t16[i] = qwen_quant::f32_to_f16(trailing_f32[i]);
        g_cann.aclrtMemcpyAsync(tts_trailing_f16_dev_, n * E,
                                t16.data(), n * E,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtSynchronizeStream(stream_);
    }
}

void TalkerCannEngine::forward_tts_codec_head(void *hidden_f16_dev,
                                              float *logits_f32_out) {
    assert(tts_npu_head_ready_ && hidden_f16_dev && logits_f32_out);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    aiv.launch_dynamic_quant_f16_i8(
        stream_, hidden_f16_dev, act_i8_dev_, act_scale_f32_dev_, 1, n_embd_);
    aclTensor *t_x_i8  = t2d(act_i8_dev_, 1, n_embd_, ACL_INT8);
    aclTensor *t_x_sc  = t1d(act_scale_f32_dev_, 1, ACL_FLOAT);
    aclTensor *t_log16 = t2d(tts_logits_f16_dev_, 1, tts_codec_vocab_, ACL_FLOAT16);
    qwen_cann::dispatch_w8a8_matmul(
        stream_, workspace_dev_, workspace_size_,
        t_x_i8, t_x_sc, tts_codec_head_w8a8_, t_log16);
    aclTensor *t_l16_1d = t1d(tts_logits_f16_dev_, tts_codec_vocab_, ACL_FLOAT16);
    aclTensor *t_l32_1d = t1d(tts_logits_f32_dev_, tts_codec_vocab_, ACL_FLOAT);
    uint64_t ws_n = 0;
    aclOpExecutor *ex = nullptr;
    g_cann.aclnnCastGetWorkspaceSize(t_l16_1d, ACL_FLOAT, t_l32_1d, &ws_n, &ex);
    ensure_workspace_(ws_n);
    g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
    g_cann.aclDestroyTensor(t_x_i8);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_log16);
    g_cann.aclDestroyTensor(t_l16_1d);
    g_cann.aclDestroyTensor(t_l32_1d);

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(logits_f32_out,
                       static_cast<size_t>(tts_codec_vocab_) * sizeof(float),
                       tts_logits_f32_dev_,
                       static_cast<size_t>(tts_codec_vocab_) * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST);
}

void TalkerCannEngine::forward_decode_tts_step(int pos, float *logits_f32_out) {
    assert(ready_ && tts_npu_head_ready_ && logits_f32_out);
    assert(pos >= 0 && pos < MAX_SEQ);

    int32_t pos32 = static_cast<int32_t>(pos);
    g_cann.aclrtMemcpyAsync(decode_pos_i32_dev_, sizeof(int32_t),
                            &pos32, sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(decode_slot_i32_dev_, sizeof(int32_t),
                            &pos32, sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (single_graph_applied_) {
        const bool use_aiv_attn = use_flash_decode_aiv_;
        const int bidx  = use_aiv_attn ? 0 : select_decode_bucket_(pos);
        const int b_len = use_aiv_attn ? MAX_SEQ : DECODE_BUCKETS[bidx];

        if (!use_aiv_attn) {
            std::vector<uint16_t> mask(static_cast<size_t>(b_len), 0xFC00U);
            std::fill(mask.begin(), mask.begin() + (pos + 1), static_cast<uint16_t>(0x0000U));
            g_cann.aclrtMemcpyAsync(decode_pse_mask_dev_, mask.size() * sizeof(uint16_t),
                                    mask.data(), mask.size() * sizeof(uint16_t),
                                    ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        }

        aclmdlRI &slot = single_decode_graphs_tts_[bidx];
        bool replayed = false;
        if (slot != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(slot, stream_) == ACL_SUCCESS) {
                replayed = true;
            } else {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
            }
        }
        if (!replayed) {
            if (w8a8_nz_applied_) {
                run_w8a8_nz_decode_body_(b_len, !use_aiv_attn, false, true);
            } else {
                run_w4_decode_body_(b_len, !use_aiv_attn, false, true);
            }
            g_cann.aclrtSynchronizeStream(stream_);
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                if (w8a8_nz_applied_) {
                    run_w8a8_nz_decode_body_(b_len, !use_aiv_attn, false, true);
                } else {
                    run_w4_decode_body_(b_len, !use_aiv_attn, false, true);
                }
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    slot = g;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        if (w8a8_nz_applied_) {
            run_w8a8_nz_decode_body_(pos + 1, false, false, true);
        } else {
            run_w4_decode_body_(pos + 1, false, false, true);
        }
    }

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(logits_f32_out,
                       static_cast<size_t>(tts_codec_vocab_) * sizeof(float),
                       tts_logits_f32_dev_,
                       static_cast<size_t>(tts_codec_vocab_) * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    if (pos + 1 > kv_cache_len_) kv_cache_len_ = pos + 1;
}

void *TalkerCannEngine::prep_tts_g0_emb_dev(int g0) {
    assert(tts_npu_head_ready_ && g0 >= 0 && g0 < tts_codec_vocab_);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    aiv.launch_tts_next_emb_f16(
        stream_, nullptr, tts_codec_emb_f16_dev_,
        nullptr, nullptr, tts_g0_emb_f16_dev_, nullptr,
        n_embd_, g0, qwen_aiv::TTS_EMB_FLAG_WRITE_G0);
    return tts_g0_emb_f16_dev_;
}

void TalkerCannEngine::build_tts_next_input_dev(int g0,
                                                void *cp_accum_f16_dev,
                                                int gen_step) {
    assert(tts_npu_head_ready_ && g0 >= 0 && g0 < tts_codec_vocab_);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    void *trail_ptr = tts_pad_f16_dev_;
    if (tts_trailing_len_ > 0 && gen_step >= 0 && gen_step < tts_trailing_len_) {
        trail_ptr = reinterpret_cast<uint16_t *>(tts_trailing_f16_dev_) +
                    static_cast<size_t>(gen_step) * n_embd_;
    }
    int64_t flags = qwen_aiv::TTS_EMB_FLAG_WRITE_NEXT | qwen_aiv::TTS_EMB_FLAG_ADD_TRAIL;
    if (cp_accum_f16_dev != nullptr) {
        flags |= qwen_aiv::TTS_EMB_FLAG_ADD_CP;
    }
    aiv.launch_tts_next_emb_f16(
        stream_, nullptr, tts_codec_emb_f16_dev_,
        cp_accum_f16_dev, trail_ptr, nullptr, cur_dev_,
        n_embd_, g0, flags);
}

// ============================================================================
// Multi-Stream Batched TTS Decode + Next-Input Helpers (B = 1..16)
// ============================================================================

bool TalkerCannEngine::init_tts_batch_buffers(int max_batch) {
    if (!ready_ || !tts_npu_head_ready_ || max_batch <= 0 || max_batch >= MAX_BATCH_GRAPHS) {
        return false;
    }
    if (max_batch <= tts_batch_max_b_) return true;
    qwen_cann::free_dev_ptr(tts_batch_in_dev_);
    qwen_cann::free_dev_ptr(tts_batch_hid_dev_);
    qwen_cann::free_dev_ptr(tts_batch_g0_dev_);
    qwen_cann::free_dev_ptr(tts_batch_logits_f16_);
    qwen_cann::free_dev_ptr(tts_batch_logits_f32_);
    invalidate_batch_decode_graphs_();
    invalidate_bp_graphs_();

    const size_t E = sizeof(uint16_t);
    alloc_dev_(&tts_batch_in_dev_,     static_cast<size_t>(max_batch) * n_embd_ * E);
    alloc_dev_(&tts_batch_hid_dev_,    static_cast<size_t>(max_batch) * n_embd_ * E);
    alloc_dev_(&tts_batch_g0_dev_,     static_cast<size_t>(max_batch) * n_embd_ * E);
    alloc_dev_(&tts_batch_logits_f16_, static_cast<size_t>(max_batch) * tts_codec_vocab_ * E);
    alloc_dev_(&tts_batch_logits_f32_, static_cast<size_t>(max_batch) * tts_codec_vocab_ * sizeof(float));
    tts_batch_trail_dev_.resize(static_cast<size_t>(max_batch), nullptr);
    tts_batch_trail_cap_.resize(static_cast<size_t>(max_batch), 0);
    tts_batch_trail_len_.resize(static_cast<size_t>(max_batch), 0);
    tts_batch_max_b_ = max_batch;
    return true;
}

void TalkerCannEngine::upload_tts_batch_trailing(int batch_size,
                                                 const std::vector<const float *> &trailings,
                                                 const std::vector<int> &lens,
                                                 const float *tts_pad_f32) {
    assert(batch_size > 0 && batch_size <= tts_batch_max_b_);
    const size_t E = sizeof(uint16_t);
    if (tts_pad_f32) {
        std::vector<uint16_t> p16(static_cast<size_t>(n_embd_));
        for (int i = 0; i < n_embd_; ++i) p16[i] = qwen_quant::f32_to_f16(tts_pad_f32[i]);
        g_cann.aclrtMemcpyAsync(tts_pad_f16_dev_, static_cast<size_t>(n_embd_) * E,
                                p16.data(), static_cast<size_t>(n_embd_) * E,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }
    for (int b = 0; b < batch_size; ++b) {
        const int len = (b < (int)lens.size() && trailings[b] && lens[b] > 0) ? lens[b] : 0;
        tts_batch_trail_len_[b] = len;
        if (len > 0) {
            if (len > tts_batch_trail_cap_[b]) {
                qwen_cann::free_dev_ptr(tts_batch_trail_dev_[b]);
                tts_batch_trail_cap_[b] = std::max(len, 256);
                alloc_dev_(&tts_batch_trail_dev_[b],
                           static_cast<size_t>(tts_batch_trail_cap_[b]) * n_embd_ * E);
            }
            const size_t n = static_cast<size_t>(len) * n_embd_;
            std::vector<uint16_t> t16(n);
            for (size_t i = 0; i < n; ++i) t16[i] = qwen_quant::f32_to_f16(trailings[b][i]);
            g_cann.aclrtMemcpyAsync(tts_batch_trail_dev_[b], n * E,
                                    t16.data(), n * E,
                                    ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        }
    }
    g_cann.aclrtSynchronizeStream(stream_);
}

void TalkerCannEngine::forward_tts_codec_head_batch(int batch_size,
                                                    void *hidden_b_f16_dev,
                                                    float *logits_b_f32_out) {
    assert(tts_npu_head_ready_ && batch_size > 0 && batch_size <= tts_batch_max_b_);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int64_t B = batch_size;
    aiv.launch_dynamic_quant_f16_i8(
        stream_, hidden_b_f16_dev, act_i8_dev_, act_scale_f32_dev_, batch_size, n_embd_);
    aclTensor *t_x_i8  = t2d(act_i8_dev_, B, n_embd_, ACL_INT8);
    aclTensor *t_x_sc  = t1d(act_scale_f32_dev_, B, ACL_FLOAT);
    aclTensor *t_log16 = t2d(tts_batch_logits_f16_, B, tts_codec_vocab_, ACL_FLOAT16);
    qwen_cann::dispatch_w8a8_matmul(
        stream_, workspace_dev_, workspace_size_,
        t_x_i8, t_x_sc, tts_codec_head_w8a8_, t_log16);
    aclTensor *t_l16_1d = t1d(tts_batch_logits_f16_, B * tts_codec_vocab_, ACL_FLOAT16);
    aclTensor *t_l32_1d = t1d(tts_batch_logits_f32_, B * tts_codec_vocab_, ACL_FLOAT);
    uint64_t ws_n = 0;
    aclOpExecutor *ex = nullptr;
    g_cann.aclnnCastGetWorkspaceSize(t_l16_1d, ACL_FLOAT, t_l32_1d, &ws_n, &ex);
    ensure_workspace_(ws_n);
    g_cann.aclnnCast(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
    g_cann.aclDestroyTensor(t_x_i8);
    g_cann.aclDestroyTensor(t_x_sc);
    g_cann.aclDestroyTensor(t_log16);
    g_cann.aclDestroyTensor(t_l16_1d);
    g_cann.aclDestroyTensor(t_l32_1d);

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(logits_b_f32_out,
                       static_cast<size_t>(B) * tts_codec_vocab_ * sizeof(float),
                       tts_batch_logits_f32_,
                       static_cast<size_t>(B) * tts_codec_vocab_ * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST);
}

void TalkerCannEngine::forward_decode_batch_tts_step(int batch_size,
                                                     const int32_t *positions,
                                                     float *logits_b_f32_out) {
    assert(ready_ && w8a8_nz_applied_ && tts_npu_head_ready_);
    assert(batch_size > 0 && batch_size <= batch_max_b_ && batch_size <= tts_batch_max_b_);

    const int64_t B = batch_size;
    std::vector<int32_t> slots(static_cast<size_t>(B));
    int max_kv_len = 1;
    for (int b = 0; b < batch_size; ++b) {
        const int p = positions[b];
        assert(p >= 0 && p < batch_max_seq_);
        slots[static_cast<size_t>(b)] = b * batch_max_seq_ + p;
        if (p + 1 > max_kv_len) max_kv_len = p + 1;
    }

    const int bucket0_len = std::min(256, batch_max_seq_);
    const int bidx        = (use_flash_decode_aiv_ || max_kv_len <= bucket0_len) ? 0 : 1;
    const int kv_len_view = use_flash_decode_aiv_
                                ? batch_max_seq_
                                : (bidx == 0 ? bucket0_len : batch_max_seq_);

    g_cann.aclrtMemcpyAsync(decode_pos_i32_dev_, static_cast<size_t>(B) * sizeof(int32_t),
                            positions, static_cast<size_t>(B) * sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    g_cann.aclrtMemcpyAsync(decode_slot_i32_dev_, static_cast<size_t>(B) * sizeof(int32_t),
                            slots.data(), static_cast<size_t>(B) * sizeof(int32_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    if (!use_flash_decode_aiv_) {
        std::vector<uint16_t> masks(static_cast<size_t>(B) * kv_len_view, 0xFC00U);
        for (int b = 0; b < batch_size; ++b) {
            uint16_t *mrow = masks.data() + static_cast<size_t>(b) * kv_len_view;
            std::fill(mrow, mrow + positions[b] + 1, static_cast<uint16_t>(0x0000U));
        }
        g_cann.aclrtMemcpyAsync(batch_pse_mask_dev_, masks.size() * sizeof(uint16_t),
                                masks.data(), masks.size() * sizeof(uint16_t),
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }

    if (single_graph_applied_ && batch_size < MAX_BATCH_GRAPHS) {
        aclmdlRI &slot = batch_decode_graphs_tts_[batch_size][bidx];
        bool replayed = false;
        if (slot != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(slot, stream_) == ACL_SUCCESS) {
                replayed = true;
            } else {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
            }
        }
        if (!replayed) {
            run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                           tts_batch_in_dev_, tts_batch_hid_dev_, true);
            g_cann.aclrtSynchronizeStream(stream_);
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                               tts_batch_in_dev_, tts_batch_hid_dev_, true);
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    slot = g;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        run_w8a8_nz_batch_decode_body_(batch_size, kv_len_view,
                                       tts_batch_in_dev_, tts_batch_hid_dev_, true);
    }

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(logits_b_f32_out,
                       static_cast<size_t>(B) * tts_codec_vocab_ * sizeof(float),
                       tts_batch_logits_f32_,
                       static_cast<size_t>(B) * tts_codec_vocab_ * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST);
}

void *TalkerCannEngine::prep_tts_batch_g0_emb_dev(int batch_size, const int *g0_tokens) {
    assert(tts_npu_head_ready_ && batch_size > 0 && batch_size <= tts_batch_max_b_);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    for (int b = 0; b < batch_size; ++b) {
        int g0 = std::max(0, std::min(g0_tokens[b], tts_codec_vocab_ - 1));
        void *dst = reinterpret_cast<uint16_t *>(tts_batch_g0_dev_) +
                    static_cast<size_t>(b) * n_embd_;
        aiv.launch_tts_next_emb_f16(
            stream_, nullptr, tts_codec_emb_f16_dev_,
            nullptr, nullptr, dst, nullptr,
            n_embd_, g0, qwen_aiv::TTS_EMB_FLAG_WRITE_G0);
    }
    return tts_batch_g0_dev_;
}

void TalkerCannEngine::build_tts_batch_next_input_dev(int batch_size,
                                                      const int *g0_tokens,
                                                      const uint8_t *use_cp_mask,
                                                      void *cp_batch_accum_dev,
                                                      const int *gen_steps) {
    assert(tts_npu_head_ready_ && batch_size > 0 && batch_size <= tts_batch_max_b_);
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    for (int b = 0; b < batch_size; ++b) {
        int g0 = std::max(0, std::min(g0_tokens[b], tts_codec_vocab_ - 1));
        void *trail_ptr = tts_pad_f16_dev_;
        if (tts_batch_trail_len_[b] > 0 && gen_steps[b] >= 0 && gen_steps[b] < tts_batch_trail_len_[b]) {
            trail_ptr = reinterpret_cast<uint16_t *>(tts_batch_trail_dev_[b]) +
                        static_cast<size_t>(gen_steps[b]) * n_embd_;
        }
        void *cp_ptr = nullptr;
        int64_t flags = qwen_aiv::TTS_EMB_FLAG_WRITE_NEXT | qwen_aiv::TTS_EMB_FLAG_ADD_TRAIL;
        if (cp_batch_accum_dev != nullptr && use_cp_mask && use_cp_mask[b]) {
            cp_ptr = reinterpret_cast<uint16_t *>(cp_batch_accum_dev) +
                     static_cast<size_t>(b) * n_embd_;
            flags |= qwen_aiv::TTS_EMB_FLAG_ADD_CP;
        }
        void *dst = reinterpret_cast<uint16_t *>(tts_batch_in_dev_) +
                    static_cast<size_t>(b) * n_embd_;
        aiv.launch_tts_next_emb_f16(
            stream_, nullptr, tts_codec_emb_f16_dev_,
            cp_ptr, trail_ptr, nullptr, dst,
            n_embd_, g0, flags);
    }
}

// ============================================================================
// Init Warmup: triggers CANN op tiling & captures bucket-0/1 decode graphs so
// the very first live utterance experiences ZERO cold JIT latency.
// ============================================================================

void TalkerCannEngine::warmup(int sample_prefill_len) {
    if (!ready_) return;
    const int plen = std::max(1, std::min(sample_prefill_len, MAX_PREFILL));
    std::vector<float> dummy_in(static_cast<size_t>(plen) * n_embd_, 0.0f);
    std::vector<float> dummy_out(static_cast<size_t>(n_embd_), 0.0f);

    reset_kv_cache();
    forward_prefill(dummy_in.data(), plen, 0, dummy_out.data());
    forward_decode(dummy_in.data(), plen, dummy_out.data());
    if (w8a8_nz_applied_ || w4_applied_) {
        forward_decode_from_dev_f16(plen, /*also_cast_f32=*/false);
    }
    g_cann.aclrtSynchronizeStream(stream_);
    reset_kv_cache();
}


// ============================================================================
// NPU Batched text_proj MLP (fc1 [D,D] -> SiLU -> fc2 [D,D], 0.2ms vs 33ms CPU!)
// ============================================================================
bool TalkerCannEngine::init_tts_text_proj(const float *fc1_w_nk, const float *fc1_b,
                                          const float *fc2_w_nk, const float *fc2_b) {
    if (!ready_ || !g_cann.has_addmm() || !fc1_w_nk || !fc2_w_nk) return false;
    const int D = n_embd_;
    auto upload_t = [&](const float *src_nk, void *&dev) -> bool {
        std::vector<float> wt((size_t)D * D);
        for (int n = 0; n < D; ++n) {
            const float *row = src_nk + (size_t)n * D;
            for (int k = 0; k < D; ++k) wt[(size_t)k * D + n] = row[k];
        }
        qwen_cann::free_dev_ptr(dev);
        if (g_cann.aclrtMalloc(&dev, wt.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        return g_cann.aclrtMemcpy(dev, wt.size() * 4, wt.data(), wt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    };
    auto upload_b = [&](const float *src, void *&dev) -> bool {
        std::vector<float> bz(D, 0.0f);
        if (src) std::memcpy(bz.data(), src, (size_t)D * 4);
        qwen_cann::free_dev_ptr(dev);
        if (g_cann.aclrtMalloc(&dev, (size_t)D * 4, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        return g_cann.aclrtMemcpy(dev, (size_t)D * 4, bz.data(), (size_t)D * 4, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    };
    if (!upload_t(fc1_w_nk, tp_fc1_wt_dev_) || !upload_b(fc1_b, tp_fc1_b_dev_) ||
        !upload_t(fc2_w_nk, tp_fc2_wt_dev_) || !upload_b(fc2_b, tp_fc2_b_dev_)) {
        return false;
    }
    tp_ready_ = true;
    return true;
}

bool TalkerCannEngine::project_text_embeddings_batch(const float *in_f32, float *out_f32, int n_tok) {
    if (!tp_ready_ || n_tok <= 0) return false;
    const int D = n_embd_;
    if (n_tok > tp_buf_cap_) {
        qwen_cann::free_dev_ptr(tp_in_dev_);
        qwen_cann::free_dev_ptr(tp_h1_dev_);
        qwen_cann::free_dev_ptr(tp_h2_dev_);
        tp_buf_cap_ = std::max(n_tok, 256);
        const size_t bytes = (size_t)tp_buf_cap_ * D * sizeof(float);
        if (g_cann.aclrtMalloc(&tp_in_dev_, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&tp_h1_dev_, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&tp_h2_dev_, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            tp_buf_cap_ = 0;
            return false;
        }
    }
    const size_t bytes = (size_t)n_tok * D * sizeof(float);
    if (g_cann.aclrtMemcpy(tp_in_dev_, bytes, in_f32, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return false;

    float one_f = 1.0f;
    aclScalar *sc1 = g_cann.aclCreateScalar(&one_f, ACL_FLOAT);
    aclTensor *tin = t2d(tp_in_dev_, n_tok, D, ACL_FLOAT);
    aclTensor *th1 = t2d(tp_h1_dev_, n_tok, D, ACL_FLOAT);
    aclTensor *th2 = t2d(tp_h2_dev_, n_tok, D, ACL_FLOAT);
    aclTensor *tw1 = t2d(tp_fc1_wt_dev_, D, D, ACL_FLOAT);
    aclTensor *tb1 = t1d(tp_fc1_b_dev_,  D, ACL_FLOAT);
    aclTensor *tw2 = t2d(tp_fc2_wt_dev_, D, D, ACL_FLOAT);
    aclTensor *tb2 = t1d(tp_fc2_b_dev_,  D, ACL_FLOAT);

    uint64_t ws = 0; aclOpExecutor *ex = nullptr;
    aclnnStatus st = g_cann.aclnnAddmmGetWorkspaceSize(tb1, tin, tw1, sc1, sc1, th1, 1, &ws, &ex);
    bool ok = (st == 0);
    if (ok) { ensure_workspace_(ws); ok = (g_cann.aclnnAddmm(ws ? workspace_dev_ : nullptr, ws, ex, stream_) == 0); }

    if (ok) {
        ws = 0; ex = nullptr;
        st = g_cann.aclnnSiluGetWorkspaceSize(th1, th2, &ws, &ex);
        ok = (st == 0);
        if (ok) { ensure_workspace_(ws); ok = (g_cann.aclnnSilu(ws ? workspace_dev_ : nullptr, ws, ex, stream_) == 0); }
    }
    if (ok) {
        ws = 0; ex = nullptr;
        st = g_cann.aclnnAddmmGetWorkspaceSize(tb2, th2, tw2, sc1, sc1, th1, 1, &ws, &ex);
        ok = (st == 0);
        if (ok) { ensure_workspace_(ws); ok = (g_cann.aclnnAddmm(ws ? workspace_dev_ : nullptr, ws, ex, stream_) == 0); }
    }
    if (ok) {
        g_cann.aclrtSynchronizeStream(stream_);
        ok = (g_cann.aclrtMemcpy(out_f32, bytes, tp_h1_dev_, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    } else {
        fprintf(stderr, "[talker_v2] project_text_embeddings_batch failed st=%d n_tok=%d\n", (int)st, n_tok);
    }

    g_cann.aclDestroyScalar(sc1);
    g_cann.aclDestroyTensor(tin); g_cann.aclDestroyTensor(th1); g_cann.aclDestroyTensor(th2);
    g_cann.aclDestroyTensor(tw1); g_cann.aclDestroyTensor(tb1);
    g_cann.aclDestroyTensor(tw2); g_cann.aclDestroyTensor(tb2);
    return ok;
}


// ============================================================================
// ASR Extreme Optimization Methods (Single-Graph AIV B=1, Single-Graph Batched
// B=2..16, Dynamic Active-Slot KV Compaction & B=1 Transition)
// ============================================================================

bool TalkerCannEngine::copy_batch_slot_to_single_kv(int slot, int seq_len) {
    if (!ready_ || batch_k_cache_dev_.empty() || slot < 0 || slot >= batch_max_b_ ||
        seq_len <= 0 || seq_len > batch_max_seq_ || seq_len > MAX_SEQ) {
        return false;
    }
    const size_t bytes   = static_cast<size_t>(seq_len) * kv_dim_ * sizeof(uint16_t);
    const size_t src_off = static_cast<size_t>(slot) * batch_max_seq_ * kv_dim_ * sizeof(uint16_t);
    for (int il = 0; il < n_layers_; ++il) {
        g_cann.aclrtMemcpyAsync(
            k_cache_dev_[il], bytes,
            reinterpret_cast<uint8_t *>(batch_k_cache_dev_[il]) + src_off, bytes,
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(
            v_cache_dev_[il], bytes,
            reinterpret_cast<uint8_t *>(batch_v_cache_dev_[il]) + src_off, bytes,
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    return true;
}

bool TalkerCannEngine::compact_batch_kv_slots(int old_b, const int *keep_src,
                                              int new_b, const int32_t *new_positions) {
    if (!ready_ || batch_k_cache_dev_.empty() || new_b <= 0 || new_b > old_b || !keep_src || !new_positions) {
        return false;
    }
    for (int dst = 0; dst < new_b; ++dst) {
        const int src = keep_src[dst];
        if (src == dst) continue;
        const int seq_len = std::min(new_positions[dst], batch_max_seq_);
        if (seq_len <= 0) continue;
        const size_t bytes   = static_cast<size_t>(seq_len) * kv_dim_ * sizeof(uint16_t);
        const size_t dst_off = static_cast<size_t>(dst) * batch_max_seq_ * kv_dim_ * sizeof(uint16_t);
        const size_t src_off = static_cast<size_t>(src) * batch_max_seq_ * kv_dim_ * sizeof(uint16_t);
        for (int il = 0; il < n_layers_; ++il) {
            g_cann.aclrtMemcpyAsync(
                reinterpret_cast<uint8_t *>(batch_k_cache_dev_[il]) + dst_off, bytes,
                reinterpret_cast<uint8_t *>(batch_k_cache_dev_[il]) + src_off, bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
            g_cann.aclrtMemcpyAsync(
                reinterpret_cast<uint8_t *>(batch_v_cache_dev_[il]) + dst_off, bytes,
                reinterpret_cast<uint8_t *>(batch_v_cache_dev_[il]) + src_off, bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        }
    }
    return true;
}

bool TalkerCannEngine::forward_decode_asr_fused_b1(
    int &pos, bool upload_pos,
    void *lm_w_rm_i8, void *lm_sc_f32,
    void *tok_embd_f16, int vocab_size,
    int32_t *tok_id_out,
    const qwen_cann::W8A8Weight *lm_head_w8a8,
    void *logits_f16_dev) {
    if (!ready_ || !w8a8_nz_applied_ || !use_flash_decode_aiv_ || head_dim_ != 128 ||
        layer_w_.empty() || layer_w_[0].qkv_w8a8.w_rm_dev == nullptr ||
        !lm_w_rm_i8 || !lm_sc_f32 || !tok_embd_f16 || !tok_id_out) {
        return false;
    }
    if (!asr_partial_u32_dev_) {
        alloc_dev_(&asr_partial_u32_dev_, 512 * sizeof(uint32_t));
    }
    if (!asr_tok_id_dev_) {
        alloc_dev_(&asr_tok_id_dev_, 16 * sizeof(int32_t));
    }
    if (upload_pos) {
        int32_t p32 = static_cast<int32_t>(pos);
        g_cann.aclrtMemcpy(decode_pos_i32_dev_, sizeof(int32_t), &p32, sizeof(int32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    }

    auto run_fused_b1_body = [&]() {
        auto &aiv = qwen_aiv::QwenAivRuntime::instance();
        const int32_t qkv_dim = q_dim_ + 2 * kv_dim_;
        const float fa_scale  = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        void *res_cur = residual_dev_;
        void *res_nxt = normed_dev_;
        for (int il = 0; il < n_layers_; ++il) {
            const auto &lw = layer_w_[il];
            if (il == 0) {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, cur_dev_, nullptr, nullptr, lw.input_ln_w, nullptr,
                    lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                    qkv_dim, n_embd_, eps_, qwen_aiv::GEMV_FLAG_RMSNORM);
            } else {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, ffn_out_dev_, res_cur, res_nxt, lw.input_ln_w, nullptr,
                    lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                    qkv_dim, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                std::swap(res_cur, res_nxt);
            }
            aiv.launch_qk_rope_flashdecode_f16(
                stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                rope_cos_dev_, rope_sin_dev_, decode_pos_i32_dev_,
                k_cache_dev_[il], v_cache_dev_[il], attn_out_dev_,
                1, n_heads_, n_kv_, head_dim_, MAX_SEQ, eps_, fa_scale);
            aiv.launch_norm_gemv_i8_f16(
                stream_, attn_out_dev_, nullptr, nullptr, nullptr, nullptr,
                lw.o_w8a8.w_rm_dev, lw.o_w8a8.scale_dev, o_out_dev_,
                n_embd_, q_dim_, eps_, 0);
            if (il == 0) {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, o_out_dev_, cur_dev_, residual_dev_, lw.post_ln_w, nullptr,
                    lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                    inter_, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                res_cur = residual_dev_;
                res_nxt = normed_dev_;
            } else {
                aiv.launch_norm_gemv_i8_f16(
                    stream_, o_out_dev_, res_cur, res_nxt, lw.post_ln_w, nullptr,
                    lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                    inter_, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                std::swap(res_cur, res_nxt);
            }
            aiv.launch_norm_gemv_i8_f16(
                stream_, gate_up_fused_dev_, nullptr, nullptr, nullptr, nullptr,
                lw.down_w8a8.w_rm_dev, lw.down_w8a8.scale_dev, ffn_out_dev_,
                n_embd_, inter_, eps_, 0);
        }
        if (lm_head_w8a8 && lm_head_w8a8->w_t && logits_f16_dev && std::getenv("ASR_AIV_LMHEAD") == nullptr) {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_dev_, res_cur, final_norm_w_dev_,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                1, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
            int64_t xs[2] = {1, n_embd_}, xst[2] = {n_embd_, 1};
            int64_t ss[1] = {1}, sst[1] = {1};
            int64_t ls[2] = {1, vocab_size}, lst[2] = {vocab_size, 1};
            aclTensor *t_x  = make_tensor_v2(act_i8_dev_, 2, xs, xst, ACL_INT8);
            aclTensor *t_sc = make_tensor_v2(act_scale_f32_dev_, 1, ss, sst, ACL_FLOAT);
            aclTensor *t_lg = make_tensor_v2(logits_f16_dev, 2, ls, lst, ACL_FLOAT16);
            qwen_cann::dispatch_w8a8_matmul(
                stream_, workspace_dev_, workspace_size_,
                t_x, t_sc, *lm_head_w8a8, t_lg);
            g_cann.aclDestroyTensor(t_x);
            g_cann.aclDestroyTensor(t_sc);
            g_cann.aclDestroyTensor(t_lg);
            aiv.launch_argmax_embed(
                stream_, logits_f16_dev, tok_embd_f16,
                asr_tok_id_dev_, cur_dev_, decode_pos_i32_dev_, decode_slot_i32_dev_,
                1, vocab_size, n_embd_,
                qwen_aiv::ARGMAX_FLAG_WRITE_EMB | qwen_aiv::ARGMAX_FLAG_INC_POS);
        } else {
            aiv.launch_norm_gemv_i8_f16(
                stream_, ffn_out_dev_, res_cur, nullptr, final_norm_w_dev_, nullptr,
                lm_w_rm_i8, lm_sc_f32, asr_partial_u32_dev_,
                vocab_size, n_embd_, eps_,
                qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_ARGMAX);
            aiv.launch_argmax48_embed_f16(
                stream_, asr_partial_u32_dev_, tok_embd_f16,
                asr_tok_id_dev_, cur_dev_, decode_pos_i32_dev_, decode_slot_i32_dev_,
                48, n_embd_,
                qwen_aiv::ARGMAX_FLAG_WRITE_EMB | qwen_aiv::ARGMAX_FLAG_INC_POS);
        }
    };

    if (single_graph_applied_ && g_cann.has_aclgraph()) {
        if (asr_b1_fused_graph_ != nullptr &&
            asr_b1_lm_w_ptr_ == lm_w_rm_i8 &&
            asr_b1_emb_ptr_  == tok_embd_f16) {
            if (g_cann.aclmdlRIExecuteAsync(asr_b1_fused_graph_, stream_) != ACL_SUCCESS) {
                g_cann.aclmdlRIDestroy(asr_b1_fused_graph_);
                asr_b1_fused_graph_ = nullptr;
                run_fused_b1_body();
            }
        } else {
            if (asr_b1_fused_graph_) {
                g_cann.aclmdlRIDestroy(asr_b1_fused_graph_);
                asr_b1_fused_graph_ = nullptr;
            }
            int32_t saved_pos = static_cast<int32_t>(pos);
            run_fused_b1_body();
            g_cann.aclrtSynchronizeStream(stream_);
            g_cann.aclrtMemcpy(decode_pos_i32_dev_, sizeof(int32_t), &saved_pos, sizeof(int32_t),
                               ACL_MEMCPY_HOST_TO_DEVICE);
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_fused_b1_body();
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    asr_b1_fused_graph_ = g;
                    asr_b1_lm_w_ptr_    = lm_w_rm_i8;
                    asr_b1_emb_ptr_     = tok_embd_f16;
                    g_cann.aclrtMemcpy(decode_pos_i32_dev_, sizeof(int32_t), &saved_pos, sizeof(int32_t),
                                       ACL_MEMCPY_HOST_TO_DEVICE);
                    g_cann.aclmdlRIExecuteAsync(asr_b1_fused_graph_, stream_);
                } else {
                    if (g) g_cann.aclmdlRIDestroy(g);
                    run_fused_b1_body();
                }
            } else {
                run_fused_b1_body();
            }
        }
    } else {
        run_fused_b1_body();
    }

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(tok_id_out, sizeof(int32_t), asr_tok_id_dev_, sizeof(int32_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    ++pos;
    return true;
}

void TalkerCannEngine::compute_prefill_final_norm_at(int row_idx) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    uint16_t *last_ffn = reinterpret_cast<uint16_t *>(ffn_out_batch_dev_) +
                         static_cast<size_t>(row_idx) * n_embd_;
    uint16_t *last_res = reinterpret_cast<uint16_t *>(residual_batch_dev_) +
                         static_cast<size_t>(row_idx) * n_embd_;
    aiv.launch_add_rmsnorm_quant_i8(
        stream_, last_ffn, last_res, final_norm_w_dev_,
        prefill_last_f16_dev_, nullptr, nullptr,
        1, n_embd_, eps_,
        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_F16);
}

bool TalkerCannEngine::forward_decode_asr_fused_b1_k(
    int &pos, bool upload_pos, int K,
    void *lm_w_rm_i8, void *lm_sc_f32,
    void *tok_embd_f16, int vocab_size,
    int32_t *tok_ids_out,
    const qwen_cann::W8A8Weight *lm_head_w8a8,
    void *logits_f16_dev) {
    if (K <= 1) {
        return forward_decode_asr_fused_b1(
            pos, upload_pos, lm_w_rm_i8, lm_sc_f32, tok_embd_f16, vocab_size,
            tok_ids_out, lm_head_w8a8, logits_f16_dev);
    }
    if (K > 12) K = 12;
    if (!asr_b1_fused_graph_ || asr_b1_lm_w_ptr_ != lm_w_rm_i8 || asr_b1_emb_ptr_ != tok_embd_f16) {
        // Ensure graph is captured first
        if (!forward_decode_asr_fused_b1(
                pos, upload_pos, lm_w_rm_i8, lm_sc_f32, tok_embd_f16, vocab_size,
                &tok_ids_out[0], lm_head_w8a8, logits_f16_dev)) {
            return false;
        }
        if (!asr_b1_fused_graph_) {
            for (int k = 1; k < K; ++k) {
                if (!forward_decode_asr_fused_b1(
                        pos, false, lm_w_rm_i8, lm_sc_f32, tok_embd_f16, vocab_size,
                        &tok_ids_out[k], lm_head_w8a8, logits_f16_dev)) return false;
            }
            return true;
        }
        // Launch remaining K-1 asynchronously
        int32_t *ring_dev = reinterpret_cast<int32_t *>(asr_tok_id_dev_) + 2;
        for (int k = 1; k < K; ++k) {
            g_cann.aclmdlRIExecuteAsync(asr_b1_fused_graph_, stream_);
            g_cann.aclrtMemcpyAsync(ring_dev + (k - 1), sizeof(int32_t),
                                    asr_tok_id_dev_, sizeof(int32_t),
                                    ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
        }
        g_cann.aclrtSynchronizeStream(stream_);
        g_cann.aclrtMemcpy(tok_ids_out + 1, static_cast<size_t>(K - 1) * sizeof(int32_t),
                           ring_dev, static_cast<size_t>(K - 1) * sizeof(int32_t),
                           ACL_MEMCPY_DEVICE_TO_HOST);
        pos += (K - 1);
        return true;
    }

    if (upload_pos) {
        int32_t p32 = static_cast<int32_t>(pos);
        g_cann.aclrtMemcpyAsync(decode_pos_i32_dev_, sizeof(int32_t), &p32, sizeof(int32_t),
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }
    int32_t *ring_dev = reinterpret_cast<int32_t *>(asr_tok_id_dev_) + 2;
    for (int k = 0; k < K; ++k) {
        g_cann.aclmdlRIExecuteAsync(asr_b1_fused_graph_, stream_);
        g_cann.aclrtMemcpyAsync(ring_dev + k, sizeof(int32_t),
                                asr_tok_id_dev_, sizeof(int32_t),
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    }
    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(tok_ids_out, static_cast<size_t>(K) * sizeof(int32_t),
                       ring_dev, static_cast<size_t>(K) * sizeof(int32_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    pos += K;
    return true;
}

bool TalkerCannEngine::forward_decode_batch_asr_fused(
    int batch_size, const int32_t *positions,
    void *in_embeds_f16_dev,
    const qwen_cann::W8A8Weight &lm_head_w8a8,
    void *tok_embd_f16_dev, int vocab_size,
    void *logits_f16_dev, void *tok_id_i32_dev,
    int32_t *tok_ids_host) {
    if (!ready_ || !w8a8_nz_applied_ || !use_flash_decode_aiv_ || head_dim_ != 128 ||
        batch_size <= 0 || batch_size >= MAX_BATCH_GRAPHS || batch_size > batch_max_b_ ||
        !lm_head_w8a8.w_t || !tok_embd_f16_dev || !tok_id_i32_dev || !tok_ids_host) {
        return false;
    }
    if (!asr_partial_u32_dev_) {
        alloc_dev_(&asr_partial_u32_dev_, 512 * sizeof(uint32_t));
    }

    int fia_min_b = 99;
    if (const char *ef = std::getenv("ASR_BATCH_FIA_MIN_B")) fia_min_b = std::atoi(ef);
    int max_p = 0;
    for (int b = 0; b < batch_size; ++b) if (positions[b] > max_p) max_p = positions[b];
    const bool use_cube_fia = (batch_size >= fia_min_b && max_p < 191);

    g_cann.aclrtMemcpy(decode_pos_i32_dev_, static_cast<size_t>(batch_size) * sizeof(int32_t),
                       positions, static_cast<size_t>(batch_size) * sizeof(int32_t),
                       ACL_MEMCPY_HOST_TO_DEVICE);
    if (use_cube_fia) {
        static thread_local int32_t slots_h[32];
        static thread_local uint8_t mask_h[32 * 192];
        std::memset(mask_h, 1, static_cast<size_t>(batch_size) * 192);
        for (int b = 0; b < batch_size; ++b) {
            slots_h[b] = b * batch_max_seq_ + positions[b];
            int allow = std::min(positions[b] + 1, 192);
            if (allow > 0) std::memset(mask_h + static_cast<size_t>(b) * 192, 0, static_cast<size_t>(allow));
        }
        g_cann.aclrtMemcpyAsync(decode_slot_i32_dev_, static_cast<size_t>(batch_size) * sizeof(int32_t),
                                slots_h, static_cast<size_t>(batch_size) * sizeof(int32_t),
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        g_cann.aclrtMemcpyAsync(causal_mask_dev_, static_cast<size_t>(batch_size) * 192,
                                mask_h, static_cast<size_t>(batch_size) * 192,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    }

    auto run_batch_asr_body = [&]() {
        auto &aiv = qwen_aiv::QwenAivRuntime::instance();
        const int64_t B       = batch_size;
        const int64_t qkv_dim = static_cast<int64_t>(q_dim_) + 2 * kv_dim_;
        const float fa_scale  = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        g_cann.aclrtMemcpyAsync(
            residual_batch_dev_, static_cast<size_t>(B) * n_embd_ * sizeof(uint16_t),
            in_embeds_f16_dev,   static_cast<size_t>(B) * n_embd_ * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

        aclTensor *t_x_i8_d     = t2d(act_i8_dev_, B, n_embd_, ACL_INT8);
        aclTensor *t_x_i8_q     = t2d(act_i8_dev_, B, q_dim_,  ACL_INT8);
        aclTensor *t_x_i8_inter = t2d(act_i8_dev_, B, inter_,  ACL_INT8);
        aclTensor *t_x_sc       = t1d(act_scale_f32_dev_, B, ACL_FLOAT);
        aclTensor *t_qkv_out    = t2d(qkv_fused_dev_, B, qkv_dim, ACL_FLOAT16);
        aclTensor *t_o_out      = t2d(o_out_batch_dev_, B, n_embd_, ACL_FLOAT16);
        aclTensor *t_gu_out     = t2d(gate_up_fused_dev_, B, 2 * inter_, ACL_FLOAT16);
        aclTensor *t_ffn_out    = t2d(ffn_out_batch_dev_, B, n_embd_, ACL_FLOAT16);

        int k16_max_b = 0;
        if (const char *ek = std::getenv("ASR_K16_MAX_B")) k16_max_b = std::atoi(ek);
        const bool use_k16_layers = (batch_size <= k16_max_b && layer_w_[0].qkv_w8a8.w_rm_dev != nullptr);
        void *res_cur = residual_batch_dev_;
        void *res_nxt = normed_batch_dev_;
        for (int il = 0; il < n_layers_; ++il) {
            const auto &lw = layer_w_[il];
            if (use_k16_layers) {
                if (il == 0) {
                    aiv.launch_norm_gemm_b_i8_f16(
                        stream_, in_embeds_f16_dev, nullptr, nullptr, lw.input_ln_w, nullptr,
                        lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                        batch_size, static_cast<int32_t>(qkv_dim), n_embd_, eps_,
                        qwen_aiv::GEMV_FLAG_RMSNORM);
                } else {
                    aiv.launch_norm_gemm_b_i8_f16(
                        stream_, ffn_out_batch_dev_, res_cur, res_nxt, lw.input_ln_w, nullptr,
                        lw.qkv_w8a8.w_rm_dev, lw.qkv_w8a8.scale_dev, qkv_fused_dev_,
                        batch_size, static_cast<int32_t>(qkv_dim), n_embd_, eps_,
                        qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM);
                    std::swap(res_cur, res_nxt);
                }
                if (use_cube_fia) {
                    aiv.launch_qk_norm_rope_kv_write(
                        stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                        rope_cos_dev_, rope_sin_dev_,
                        decode_pos_i32_dev_, decode_slot_i32_dev_,
                        q_batch_dev_, batch_k_cache_dev_[il], batch_v_cache_dev_[il],
                        batch_size, n_heads_, n_kv_, head_dim_, eps_);
                    char layout[5] = {'B', 'S', 'N', 'D', 0};
                    int64_t qs[4]  = {B, 1, n_heads_, head_dim_};
                    int64_t qst[4] = {q_dim_, q_dim_, head_dim_, 1};
                    int64_t kvs[4]  = {B, 192, n_kv_, head_dim_};
                    int64_t kvst[4] = {static_cast<int64_t>(batch_max_seq_) * kv_dim_, kv_dim_, head_dim_, 1};
                    int64_t ms[4]  = {B, 1, 1, 192};
                    int64_t mst[4] = {192, 192, 192, 1};
                    aclTensor *t_q  = make_tensor_v2(q_batch_dev_, 4, qs, qst, ACL_FLOAT16);
                    aclTensor *t_ao = make_tensor_v2(attn_out_batch_dev_, 4, qs, qst, ACL_FLOAT16);
                    aclTensor *t_k  = make_tensor_v2(batch_k_cache_dev_[il], 4, kvs, kvst, ACL_FLOAT16);
                    aclTensor *t_v  = make_tensor_v2(batch_v_cache_dev_[il], 4, kvs, kvst, ACL_FLOAT16);
                    aclTensor *t_m  = make_tensor_v2(causal_mask_dev_, 4, ms, mst, ACL_BOOL);
                    aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k, 1);
                    aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v, 1);
                    uint64_t fa_ws = 0; aclOpExecutor *fa_ex = nullptr;
                    g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                        t_q, t_kl, t_vl,
                        nullptr, t_m, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        n_heads_, static_cast<double>(fa_scale), 65535, 65535, layout,
                        n_kv_, 0, /*innerPrecise=*/1, 0, 0, false, 0, 0,
                        t_ao, nullptr, &fa_ws, &fa_ex);
                    ensure_workspace_(fa_ws);
                    g_cann.aclnnFusedInferAttentionScoreV2(
                        fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_ex, stream_);
                    g_cann.aclDestroyTensorList(t_kl);
                    g_cann.aclDestroyTensorList(t_vl);
                    g_cann.aclDestroyTensor(t_m);
                    g_cann.aclDestroyTensor(t_q);
                    g_cann.aclDestroyTensor(t_ao);
                } else {
                    aiv.launch_qk_rope_flashdecode_f16(
                        stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                        rope_cos_dev_, rope_sin_dev_, decode_pos_i32_dev_,
                        batch_k_cache_dev_[il], batch_v_cache_dev_[il], attn_out_batch_dev_,
                        batch_size, n_heads_, n_kv_, head_dim_, batch_max_seq_,
                        eps_, fa_scale);
                }
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, attn_out_batch_dev_, nullptr, nullptr, nullptr, nullptr,
                    lw.o_w8a8.w_rm_dev, lw.o_w8a8.scale_dev, o_out_batch_dev_,
                    batch_size, n_embd_, q_dim_, eps_, 0);
                if (il == 0) {
                    aiv.launch_norm_gemm_b_i8_f16(
                        stream_, o_out_batch_dev_, in_embeds_f16_dev, residual_batch_dev_, lw.post_ln_w, nullptr,
                        lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                        batch_size, inter_, n_embd_, eps_,
                        qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                    res_cur = residual_batch_dev_;
                    res_nxt = normed_batch_dev_;
                } else {
                    aiv.launch_norm_gemm_b_i8_f16(
                        stream_, o_out_batch_dev_, res_cur, res_nxt, lw.post_ln_w, nullptr,
                        lw.gate_up_w8a8.w_rm_dev, lw.gate_up_w8a8.scale_dev, gate_up_fused_dev_,
                        batch_size, inter_, n_embd_, eps_,
                        qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_SWIGLU);
                    std::swap(res_cur, res_nxt);
                }
                aiv.launch_norm_gemm_b_i8_f16(
                    stream_, gate_up_fused_dev_, nullptr, nullptr, nullptr, nullptr,
                    lw.down_w8a8.w_rm_dev, lw.down_w8a8.scale_dev, ffn_out_batch_dev_,
                    batch_size, n_embd_, inter_, eps_, 0);
            } else {
                if (il == 0) {
                    aiv.launch_add_rmsnorm_quant_i8(
                        stream_, in_embeds_f16_dev, residual_batch_dev_, lw.input_ln_w,
                        nullptr, act_i8_dev_, act_scale_f32_dev_,
                        batch_size, n_embd_, eps_, qwen_aiv::FLAG_EMIT_I8);
                } else {
                    aiv.launch_add_rmsnorm_quant_i8(
                        stream_, ffn_out_batch_dev_, residual_batch_dev_, lw.input_ln_w,
                        nullptr, act_i8_dev_, act_scale_f32_dev_,
                        batch_size, n_embd_, eps_,
                        qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
                }
                qwen_cann::dispatch_w8a8_matmul(
                    stream_, workspace_dev_, workspace_size_,
                    t_x_i8_d, t_x_sc, lw.qkv_w8a8, t_qkv_out);
                aiv.launch_qk_rope_flashdecode_f16(
                    stream_, qkv_fused_dev_, lw.q_norm_w, lw.k_norm_w,
                    rope_cos_dev_, rope_sin_dev_, decode_pos_i32_dev_,
                    batch_k_cache_dev_[il], batch_v_cache_dev_[il], attn_out_batch_dev_,
                    batch_size, n_heads_, n_kv_, head_dim_, batch_max_seq_,
                    eps_, fa_scale);
                aiv.launch_dynamic_quant_f16_i8(
                    stream_, attn_out_batch_dev_, act_i8_dev_, act_scale_f32_dev_,
                    batch_size, q_dim_);
                qwen_cann::dispatch_w8a8_matmul(
                    stream_, workspace_dev_, workspace_size_,
                    t_x_i8_q, t_x_sc, lw.o_w8a8, t_o_out);
                aiv.launch_add_rmsnorm_quant_i8(
                    stream_, o_out_batch_dev_, residual_batch_dev_, lw.post_ln_w,
                    nullptr, act_i8_dev_, act_scale_f32_dev_,
                    batch_size, n_embd_, eps_,
                    qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
                qwen_cann::dispatch_w8a8_matmul(
                    stream_, workspace_dev_, workspace_size_,
                    t_x_i8_d, t_x_sc, lw.gate_up_w8a8, t_gu_out);
                aiv.launch_swiglu_quant_i8(
                    stream_, gate_up_fused_dev_, nullptr, act_i8_dev_, act_scale_f32_dev_,
                    batch_size, inter_, qwen_aiv::SWIGLU_FLAG_EMIT_I8);
                qwen_cann::dispatch_w8a8_matmul(
                    stream_, workspace_dev_, workspace_size_,
                    t_x_i8_inter, t_x_sc, lw.down_w8a8, t_ffn_out);
            }
        }

        if (false && batch_size <= 2 && lm_head_w8a8.w_rm_dev != nullptr) {
            for (int b = 0; b < batch_size; ++b) {
                uint16_t *ffn_b = reinterpret_cast<uint16_t *>(ffn_out_batch_dev_) + static_cast<size_t>(b) * n_embd_;
                uint16_t *res_b = reinterpret_cast<uint16_t *>(residual_batch_dev_) + static_cast<size_t>(b) * n_embd_;
                uint16_t *emb_b = reinterpret_cast<uint16_t *>(in_embeds_f16_dev) + static_cast<size_t>(b) * n_embd_;
                int32_t  *tid_b = reinterpret_cast<int32_t *>(tok_id_i32_dev) + b;
                aiv.launch_norm_gemv_i8_f16(
                    stream_, ffn_b, res_b, nullptr, final_norm_w_dev_, nullptr,
                    lm_head_w8a8.w_rm_dev, lm_head_w8a8.scale_dev, asr_partial_u32_dev_,
                    vocab_size, n_embd_, eps_,
                    qwen_aiv::GEMV_FLAG_ADD_RESIDUAL | qwen_aiv::GEMV_FLAG_RMSNORM | qwen_aiv::GEMV_FLAG_ARGMAX);
                aiv.launch_argmax48_embed_f16(
                    stream_, asr_partial_u32_dev_, tok_embd_f16_dev,
                    tid_b, emb_b, nullptr, nullptr,
                    48, n_embd_, qwen_aiv::ARGMAX_FLAG_WRITE_EMB);
            }
        } else {
            aiv.launch_add_rmsnorm_quant_i8(
                stream_, ffn_out_batch_dev_, use_k16_layers ? res_cur : residual_batch_dev_, final_norm_w_dev_,
                nullptr, act_i8_dev_, act_scale_f32_dev_,
                batch_size, n_embd_, eps_,
                qwen_aiv::FLAG_ADD_RESIDUAL | qwen_aiv::FLAG_EMIT_I8);
            aclTensor *t_log = t2d(logits_f16_dev, B, vocab_size, ACL_FLOAT16);
            qwen_cann::dispatch_w8a8_matmul(
                stream_, workspace_dev_, workspace_size_,
                t_x_i8_d, t_x_sc, lm_head_w8a8, t_log);
            g_cann.aclDestroyTensor(t_log);
            aiv.launch_argmax_embed(
                stream_, logits_f16_dev, tok_embd_f16_dev,
                tok_id_i32_dev, in_embeds_f16_dev,
                nullptr, nullptr, batch_size, vocab_size, n_embd_,
                qwen_aiv::ARGMAX_FLAG_WRITE_EMB);
        }

        g_cann.aclDestroyTensor(t_x_i8_d);
        g_cann.aclDestroyTensor(t_x_i8_q);
        g_cann.aclDestroyTensor(t_x_i8_inter);
        g_cann.aclDestroyTensor(t_x_sc);
        g_cann.aclDestroyTensor(t_qkv_out);
        g_cann.aclDestroyTensor(t_o_out);
        g_cann.aclDestroyTensor(t_gu_out);
        g_cann.aclDestroyTensor(t_ffn_out);
    };

    if (single_graph_applied_ && g_cann.has_aclgraph()) {
        aclmdlRI &slot = batch_decode_graphs_asr_[batch_size];
        if (slot != nullptr &&
            batch_asr_in_ptr_[batch_size] == in_embeds_f16_dev &&
            batch_asr_lm_ptr_[batch_size] == lm_head_w8a8.w_dev) {
            if (g_cann.aclmdlRIExecuteAsync(slot, stream_) != ACL_SUCCESS) {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
                run_batch_asr_body();
            }
        } else {
            if (slot != nullptr) {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
            }
            run_batch_asr_body();
            g_cann.aclrtSynchronizeStream(stream_);
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_batch_asr_body();
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    slot = g;
                    batch_asr_in_ptr_[batch_size] = in_embeds_f16_dev;
                    batch_asr_lm_ptr_[batch_size] = lm_head_w8a8.w_dev;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        run_batch_asr_body();
    }

    g_cann.aclrtSynchronizeStream(stream_);
    g_cann.aclrtMemcpy(tok_ids_host, static_cast<size_t>(batch_size) * sizeof(int32_t),
                       tok_id_i32_dev, static_cast<size_t>(batch_size) * sizeof(int32_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    return true;
}
