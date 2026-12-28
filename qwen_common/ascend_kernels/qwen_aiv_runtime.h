#pragma once
// ============================================================================
// Host runtime loader & launcher for Qwen3-ASR / Qwen3-TTS custom Ascend C
// (`dav-c220-vec`) AIV kernels.
//
// Zero build-time link dependency on libascendcl.so: all calls dispatch
// through `g_cann` (resolved via dlopen in cp_cann_symbols.cpp).
//
// Graceful degradation:
//   If the runtime CANN toolkit predates 9.3 or lacks aclrtBinaryLoadFromData,
//   init() returns false and callers fall back to standard aclnn ops.
// ============================================================================

#include <acl/acl.h>
#include <cstdint>

namespace qwen_aiv {

// Bit flags matching tools/qwen_common/ascend_kernels/qwen_aiv_kernels.cpp
// Kernel 1: qwen_fused_add_rmsnorm_quant_i8_f16
constexpr int64_t FLAG_ADD_RESIDUAL = 1LL << 0;
constexpr int64_t FLAG_EMIT_I8      = 1LL << 1;
constexpr int64_t FLAG_EMIT_F16     = 1LL << 2;

// Kernel 3: qwen_fused_swiglu_quant_i8_f16
constexpr int64_t SWIGLU_FLAG_EMIT_I8  = 1LL << 0;
constexpr int64_t SWIGLU_FLAG_EMIT_F16 = 1LL << 1;

// Kernel 5: qwen_fused_argmax_embed_f16
constexpr int64_t ARGMAX_FLAG_WRITE_EMB = 1LL << 0;
constexpr int64_t ARGMAX_FLAG_INC_POS   = 1LL << 1;

// Kernel 6: qwen_fused_cp_sample_embed_accum_f16
constexpr int64_t CP_FLAG_DO_SAMPLE    = 1LL << 0;
constexpr int64_t CP_FLAG_WRITE_CP_NXT = 1LL << 1;
constexpr int64_t CP_FLAG_ACCUM_TALKER = 1LL << 2;
constexpr int64_t CP_FLAG_RESET_ACCUM  = 1LL << 3;

// Kernel 7: qwen_fused_bias_gelu_f16
constexpr int64_t BIAS_GELU_FLAG_ADD_BIAS = 1LL << 0;
constexpr int64_t BIAS_GELU_FLAG_TANH     = 1LL << 1;
constexpr int64_t BIAS_GELU_FLAG_ERF      = 1LL << 2;

// Kernel 10: qwen_fused_tts_next_emb_f16
constexpr int64_t TTS_EMB_FLAG_WRITE_G0   = 1LL << 0;
constexpr int64_t TTS_EMB_FLAG_WRITE_NEXT = 1LL << 1;
constexpr int64_t TTS_EMB_FLAG_ADD_CP     = 1LL << 2;
constexpr int64_t TTS_EMB_FLAG_ADD_TRAIL  = 1LL << 3;
constexpr int64_t TTS_EMB_FLAG_USE_DEV_G0 = 1LL << 4;

// Kernel 11: qwen_fused_norm_gemv_i8_f16
constexpr int64_t GEMV_FLAG_ADD_RESIDUAL = 1LL << 0;
constexpr int64_t GEMV_FLAG_RMSNORM      = 1LL << 1;
constexpr int64_t GEMV_FLAG_SWIGLU       = 1LL << 2;
constexpr int64_t GEMV_FLAG_ARGMAX       = 1LL << 3;
constexpr int64_t GEMV_FLAG_EMIT_NORM    = 1LL << 4;
constexpr int64_t GEMV_FLAG_OUT_F32      = 1LL << 5;


class QwenAivRuntime {
public:
    QwenAivRuntime() = default;
    ~QwenAivRuntime();

    QwenAivRuntime(const QwenAivRuntime &) = delete;
    QwenAivRuntime &operator=(const QwenAivRuntime &) = delete;

    // Singleton accessor (safe across Talker, CP, AudioEncoder, ASR Decoder).
    static QwenAivRuntime &instance();

    // Loads embedded dav-c220-vec ELF into the current Ascend device context
    // and resolves the kernel entry points. Idempotent once initialized.
    bool init();

    // Unloads the ELF handle (optional; normally freed on destruction).
    void release();

    bool is_ready() const { return ready_; }

    // Convert FP16 GGUF weights or already-expanded FP32 rows on device.
    bool launch_weight_quant_i8(
        aclrtStream stream, void *src, void *dst, void *scales,
        int64_t rows, int64_t cols, int64_t stride, bool f32) const;

    // ------------------------------------------------------------------------
    // Kernel 1: Fused Residual Add + RMSNorm (F32 gamma) + Dynamic INT8 Quant
    //   x_f16:        [T, D] F16 (input)
    //   residual_f16: [T, D] F16 (updated in-place when FLAG_ADD_RESIDUAL set)
    //   gamma_f32:    [D]    F32
    //   y_f16_out:    [T, D] F16 (written when FLAG_EMIT_F16 set, else nullptr)
    //   y_i8_out:     [T, D] I8  (written when FLAG_EMIT_I8 set, else nullptr)
    //   y_sc_f32_out: [T]    F32 (written when FLAG_EMIT_I8 set, else nullptr)
    // ------------------------------------------------------------------------
    bool launch_add_rmsnorm_quant_i8(
        aclrtStream stream,
        void *x_f16, void *residual_f16, void *gamma_f32,
        void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t D, float eps, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 2: Fused Q/K per-head RMSNorm + NEOX RoPE + K/V cache write
    //   qkv_f16:      [T, q_dim + 2*kv_dim] F16
    //   q_norm_w_f32: [head_dim] F32 (nullable -> skips Q norm)
    //   k_norm_w_f32: [head_dim] F32 (nullable -> skips K norm)
    //   rope_cos_f16: [max_seq, head_dim] F16 (half-duplicated NEOX cos)
    //   rope_sin_f16: [max_seq, head_dim] F16 (half-duplicated NEOX sin)
    //   pos_i32_dev:  [T] I32 device RoPE positions
    //   slot_i32_dev: [T] I32 device flat KV cache slot indices
    //   q_out_f16:    [T, q_dim] F16
    //   k_cache_f16:  [total_slots, kv_dim] F16
    //   v_cache_f16:  [total_slots, kv_dim] F16
    // ------------------------------------------------------------------------
    bool launch_qk_norm_rope_kv_write(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
        void *rope_cos_f16, void *rope_sin_f16,
        void *pos_i32_dev, void *slot_i32_dev,
        void *q_out_f16, void *k_cache_f16, void *v_cache_f16,
        int32_t T, int32_t n_heads, int32_t n_kv, int32_t head_dim,
        float eps) const;

    // ------------------------------------------------------------------------
    // Kernel 3: Fused SwiGLU + Dynamic INT8 Quant (from fused [gate|up])
    //   gate_up_f16:  [T, 2*inter] F16
    //   y_f16_out:    [T, inter] F16 (if FLAG_EMIT_F16)
    //   y_i8_out:     [T, inter] I8  (if FLAG_EMIT_I8)
    //   y_sc_f32_out: [T]        F32 (if FLAG_EMIT_I8)
    // ------------------------------------------------------------------------
    bool launch_swiglu_quant_i8(
        aclrtStream stream,
        void *gate_up_f16, void *y_f16_out, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t inter, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 4: Per-row Dynamic F16 -> INT8 + F32 scale (D <= 6144)
    // ------------------------------------------------------------------------
    bool launch_dynamic_quant_f16_i8(
        aclrtStream stream,
        void *x_f16, void *y_i8_out, void *y_sc_f32_out,
        int32_t T, int32_t D) const;

    // ------------------------------------------------------------------------
    // Kernel 5: Fused ArgMax + Next-Token Embed Copy (+ optional pos/slot++)
    // ------------------------------------------------------------------------
    bool launch_argmax_embed(
        aclrtStream stream,
        void *logits_f16, void *tok_embd_f16, void *tok_id_i32_out,
        void *next_emb_f16, void *pos_i32_dev, void *slot_i32_dev,
        int32_t B, int32_t V, int32_t D, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 6: Zero-Sync TTS CP Group Sample + Embed + Talker Accum
    // ------------------------------------------------------------------------
    bool launch_cp_sample_embed_accum(
        aclrtStream stream,
        void *logits_f16, void *codec_emb_f16, void *group_tokens_i32,
        void *cp_next_in_f16, void *talker_accum_f16, void *step_seed_u64_dev,
        int32_t group_idx, int32_t vocab, int32_t talker_dim,
        int32_t top_k, float inv_temp, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 7: In-place Bias Add + GELU (erf or tanh) for AudioEncoder
    // ------------------------------------------------------------------------
    bool launch_bias_gelu(
        aclrtStream stream,
        void *x_f16, void *bias_f16,
        int32_t rows, int32_t cols, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 8: All-in-one CP Attention Sublayer (QK-Norm + RoPE + KV write +
    //           exact F32 GQA S<=32 + in-UB Dynamic INT8 Quant)
    // ------------------------------------------------------------------------
    bool launch_cp_attn_block_i8(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
        void *rope_cos_f16, void *rope_sin_f16, void *pos_i32_dev,
        void *k_cache_f16, void *v_cache_f16,
        void *attn_i8_out, void *attn_sc_f32_out,
        int32_t n_heads, int32_t n_kv, int32_t head_dim,
        float eps, float fa_scale) const;

    // ------------------------------------------------------------------------
    // Kernel 9: Multi-Core Online-Softmax FlashDecode GQA (B=1..16, S=1..4096)
    // ------------------------------------------------------------------------
    bool launch_flash_decode_gqa_f16(
        aclrtStream stream,
        void *q_f16, void *k_cache_f16, void *v_cache_f16,
        void *pos_i32_dev, void *out_f16,
        int32_t B, int32_t n_heads, int32_t n_kv, int32_t head_dim,
        int64_t kv_stride_slots, float fa_scale) const;

    // ------------------------------------------------------------------------
    // Kernel 10: Zero-Host TTS g0 Lookup + CP Accum + Trailing Text Sum
    // ------------------------------------------------------------------------
    bool launch_tts_next_emb_f16(
        aclrtStream stream,
        void *g0_id_i32_dev, void *codec_emb_table_f16,
        void *cp_accum_f16, void *trailing_text_f16,
        void *g0_emb_out_f16, void *next_talker_out_f16,
        int32_t D, int32_t g0_id_scalar, int64_t flags) const;


    // ------------------------------------------------------------------------
    // Kernel 11: INT8 GEMV with optional normalization, SwiGLU or argmax
    // ------------------------------------------------------------------------
    bool launch_norm_gemv_i8_f16(
        aclrtStream stream,
        void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
        void *w_i8, void *w_scale_f32, void *y_out,
        int32_t N, int32_t K, float eps, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 12: Multi-Core Fused QK-Norm + NEOX RoPE + KV-Write + FlashDecode
    // ------------------------------------------------------------------------
    bool launch_qk_rope_flashdecode_f16(
        aclrtStream stream,
        void *qkv_f16, void *q_norm_w_f32, void *k_norm_w_f32,
        void *rope_cos_f16, void *rope_sin_f16, void *pos_i32_dev,
        void *k_cache_f16, void *v_cache_f16, void *attn_out_f16,
        int32_t B, int32_t n_heads, int32_t n_kv, int32_t head_dim,
        int64_t kv_stride_slots, float eps, float fa_scale) const;

    // ------------------------------------------------------------------------
    // Kernel 13: Finalize 48-core Partial ArgMax + Embed + pos/slot++
    // ------------------------------------------------------------------------
    bool launch_argmax48_embed_f16(
        aclrtStream stream,
        void *partial_argmax_u32, void *tok_embd_f16,
        void *tok_id_i32_out, void *next_emb_f16,
        void *pos_i32_dev, void *slot_i32_dev,
        int32_t num_parts, int32_t D, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 14: CP Sample + Precomputed Projected Emb + Talker Accum
    // ------------------------------------------------------------------------
    bool launch_cp_sample_proj_accum_f16(
        aclrtStream stream,
        void *logits_f16, void *codec_emb_f16, void *proj_codec_emb_f16,
        void *step_seed_u64_dev, void *group_tokens_i32,
        void *cp_next_res_f16, void *talker_accum_f16,
        int32_t V, int32_t D_talker, int32_t D_cp,
        int32_t group_idx, int32_t top_k, float inv_temp, int64_t flags) const;

    // ------------------------------------------------------------------------
    // Kernel 15: 48-Core Fused SnakeBeta (F32) for Native Vocoder
    // ------------------------------------------------------------------------
    bool launch_norm_gemm_b_i8_f16(
        aclrtStream stream,
        void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
        void *w_i8, void *w_scale_f32, void *y_out,
        int32_t B, int32_t N, int32_t K, float eps, int64_t flags) const;

    bool launch_norm_gemv_i4_f16(
        aclrtStream stream,
        void *x_f16, void *residual_f16, void *res_out_f16, void *gamma_f32, void *norm_out_f16,
        void *w_i4_u8, void *w_scale_f32, void *y_out,
        int32_t N, int32_t K, float eps, int64_t flags) const;

    bool launch_enc_pack_pos_f16(
        aclrtStream stream,
        void *conv_out_f16, void *pos_emb_f16, void *map_i32, void *out_f16,
        int32_t T, int32_t D) const;

    bool launch_snake_beta_f32(
        aclrtStream stream,
        void *x_f32, void *a_f32, void *inv_b_f32, void *y_f32,
        int32_t C, int32_t T) const;

private:
    bool ready_ = false;
    void *shared_aiv_ = nullptr;
    void *bin_handle_ = nullptr;
    void *fn_weights_f16_ = nullptr;
    void *fn_weights_f32_ = nullptr;
    void *fn_add_rmsnorm_quant_i8_ = nullptr;
    void *fn_qk_norm_rope_kv_write_ = nullptr;
    void *fn_swiglu_quant_i8_ = nullptr;
    void *fn_dynamic_quant_f16_i8_ = nullptr;
    void *fn_argmax_embed_ = nullptr;
    void *fn_cp_sample_embed_accum_ = nullptr;
    void *fn_bias_gelu_ = nullptr;
    void *fn_cp_attn_block_i8_ = nullptr;
    void *fn_flash_decode_gqa_f16_ = nullptr;
    void *fn_tts_next_emb_f16_ = nullptr;
    void *fn_norm_gemv_i8_f16_ = nullptr;
    void *fn_cp_gemv_1024_ = nullptr;
    void *fn_cp_gemv_proj_ = nullptr;
    void *fn_qk_rope_flashdecode_f16_ = nullptr;
    void *fn_qk_rope_flashdecode_f16_cp_ = nullptr;
    void *fn_argmax48_embed_f16_ = nullptr;
    void *fn_cp_sample_proj_accum_f16_ = nullptr;
    void *fn_snake_beta_f32_ = nullptr;
    void *fn_norm_gemv_i4_f16_ = nullptr;
    aclrtFuncHandle fn_norm_gemm_b_i8_f16_ = nullptr;
    aclrtFuncHandle fn_enc_pack_pos_f16_   = nullptr;
};

} // namespace qwen_aiv
