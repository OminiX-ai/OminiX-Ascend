#pragma once
// ============================================================================
// CP CANN Engine: Direct ACL-based Code Predictor inference on Ascend NPU
//
// Replaces both llama.cpp (3ms/step overhead) and CPU (fast but no NPU)
// paths with pre-allocated NPU buffers and direct aclnn* op calls.
//
// All intermediate buffers are allocated once at init time.
// Forward pass issues only aclnn kernel launches -- zero allocation.
// ============================================================================

#include <acl/acl.h>
#include <aclnn/acl_meta.h>   // aclScalar, aclTensor
#include <cstdint>
#include <string>
#include <vector>

#include "../qwen_common/qwen_cann_nz_ops.h"

struct CodePredictorConfig;

// Standalone mirror of TalkerLLM::CPWeightsF32 -- same layout, avoids
// reaching into TalkerLLM private scope.  Caller can reinterpret_cast
// or copy the fields from TalkerLLM::cp_f32_.
struct CpWeightsF32 {
    std::vector<float> proj_w, proj_b;
    struct Layer {
        std::vector<float> q_proj_w, k_proj_w, v_proj_w, o_proj_w;
        std::vector<float> q_norm_w, k_norm_w;
        std::vector<float> gate_proj_w, up_proj_w, down_proj_w;
        std::vector<float> input_ln_w, post_ln_w;
    };
    std::vector<Layer> layers;
    std::vector<float> norm_w;
    std::vector<std::vector<float>> lm_head_w;
};

class CpCannEngine {
public:
    CpCannEngine() = default;
    ~CpCannEngine();

    // Initialize: upload all weights to NPU, allocate work buffers.
    // `cp_f32` must already be populated (call init_cp_f32_weights first).
    // `device` is the ACL device ID (usually 0).
    bool init(const CpWeightsF32 &cp_f32, const CodePredictorConfig &cfg,
              int device = 0);

    // Alternative init path: load weights directly from an MLX-style
    // safetensors file containing BF16 tensors with names like
    // `talker.code_predictor.small_to_mtp_projection.weight`, etc.
    // Use this to match MLX's numerical trajectory bit-for-bit — the F16
    // GGUF derived from the same pretrained model has subtly different
    // rounding that shows up as audio fragments on the CP path.
    bool init_from_safetensors(const std::string &path,
                                const CodePredictorConfig &cfg,
                                int device = 0);

    // Process one token through the CP transformer.
    // input_talker_space: [talker_hidden] F32 on HOST
    // pos: KV cache position (0-based)
    // hidden_out: [cp_hidden] F32 on HOST
    void forward_one_token(const float *input_talker_space, int pos,
                           float *hidden_out);

    // ---- M6.2 async split of forward_one_token ----------------------------
    // `_launch` uploads input and queues every CP op on `stream_` without
    // syncing and without doing the final D2H. An optional `wait_event`
    // (e.g. Talker's decode_done_event) is waited on by `stream_` before the
    // first queued op. After queuing, records `forward_done_event_` on
    // `stream_`.
    //
    // `_fetch` syncs the recorded event and downloads the F32 cp_hidden
    // state to the host.
    //
    // The original `forward_one_token` is now `{ launch; fetch; }` for
    // callers that don't want async.
    void forward_one_token_launch(const float *input_talker_space, int pos,
                                   aclrtEvent wait_event = nullptr,
                                   bool use_async_memcpy = false,
                                   bool record_event = true);
    void forward_one_token_fetch(float *hidden_out);

    // ---- M3'new' batched prefill of CP positions 0+1 ----------------------
    // Queues two back-to-back CP forwards (pos 0 and pos 1) on `stream_`
    // without any host sync between them. Both input uploads and both
    // forward dispatches are submitted on `stream_` with stream-ordering
    // providing the H→D-write / device-read ordering for the shared
    // `input_stage_f32_dev_` buffer.
    //
    // Semantics match `forward_one_token_launch(input0, 0);
    //                  forward_one_token_launch(input1, 1)` with two
    // differences:
    //   1. No `forward_one_token_sync` needed between positions — pos 1
    //      begins queuing as soon as pos 0's ops are submitted.
    //   2. Only one `forward_done_event_` record (after pos 1). The
    //      caller can wait on that event to get pos 1's hidden state;
    //      pos 0's output is overwritten and not exposed (matches the
    //      talker.cpp contract — pos 0's hidden is never consumed).
    //
    // Typically gated by `TALKER_CP_POS_BATCH=1` at the caller.
    void forward_two_tokens_launch(const float *input0, const float *input1,
                                    aclrtEvent wait_event = nullptr);

    // W1: device-only sync after `_launch`. Blocks on `forward_done_event_`
    // (or `stream_` if no event) without doing the D2H of hidden_out. Use
    // this when the hidden state stays on NPU for a downstream op such as
    // `forward_lm_head`; skips the ~0.2 ms memcpy cost per group.
    void forward_one_token_sync();

    // Accessor for the event last recorded by `_launch` — lets an external
    // orchestrator wait on CP's completion from a different stream.
    aclrtEvent get_forward_done_event() const { return forward_done_event_; }

    // ---- W1 NPU lm_head port --------------------------------------------------
    // Dispatch the per-group lm_head matmul on NPU. Reads the F32 hidden
    // state currently sitting in `output_stage_f32_dev_` (the output buffer
    // written by `forward_one_token_launch`), casts to F16, multiplies by
    // `lm_head_w_dev_[group_idx]` (F16 [vocab, cp_hidden]), and writes F16
    // logits into an engine-owned device buffer. Shape-stable: vocab_size ×
    // cp_hidden for all 15 groups. `fetch_logits` downloads those logits to
    // a host F32 buffer (F16→F32 upconvert inline).
    //
    // Contract:
    //   - `forward_one_token_launch` must have produced a valid hidden in
    //     `output_stage_f32_dev_` before `forward_lm_head` is called.
    //   - W1 gates the whole port behind `TALKER_LM_HEAD_NPU=1`. When the
    //     env var is unset the caller MUST stay on the CPU `cp_matvec_f32`
    //     path and MUST NOT call these methods.
    //   - Not thread-safe across groups — dispatch + fetch are serial on
    //     `stream_`.
    void forward_lm_head(int group_idx);
    void fetch_logits(float *host_out);

    // True iff lm_head weights were uploaded to NPU during init. Caller
    // should check this before calling forward_lm_head / fetch_logits.
    bool has_lm_head() const { return lm_head_ready_; }
    int  lm_head_vocab_size() const { return lm_head_vocab_size_; }

    // Reset KV cache for a new frame
    void reset_kv_cache();

    // Cap the number of transformer layers used in forward_one_token.
    // `n` must be in [1, num_hidden_layers]; 0 means "use all layers".
    // Lets the caller trade quality for throughput at runtime (mirrors
    // the --cp_layers CLI flag, which otherwise only affected the
    // llama.cpp CP path).
    void set_active_layers(int n) {
        active_layers_ = (n > 0 && n < n_layers_) ? n : 0;
    }

    // Pre-convert each F16 matmul weight buffer to CANN's FRACTAL_NZ layout
    // (M5.2). MUST be called before init / init_from_safetensors — the
    // conversion runs inline during weight upload. Per-layer Q/K/V/O/gate/up/
    // down projections get the aclnnTransMatmulWeight pass when enabled AND
    // g_cann.has_nz() is true. The F32 input projection (proj_w) is left in
    // ND because TransMatmulWeight only supports F16/INT8/BF16 weights. If
    // the runtime lacks the symbol we silently fall back to ND; default
    // (flag off) preserves pre-M5 behaviour bit-for-bit. Matmul call sites
    // still dispatch via plain aclnnMm — format is transparent to the op
    // API (see M5.1 audit).
    void set_use_nz_weights(bool enable) { use_nz_weights_ = enable; }
    bool use_nz_weights() const { return use_nz_weights_; }
    // True once the NZ pre-conversion actually ran on the weight buffers.
    bool nz_applied() const { return nz_applied_; }

    // ---- A16W8 weight quantization (Stretch S1) ---------------------------
    // Opt-in toggle. When true AND g_cann.has_w8_quant() at init AND
    // use_nz_weights_ is NOT set, init / init_from_safetensors calibrates
    // each F16 matmul weight to per-output-channel symmetric INT8 and stores
    // the INT8 weight + F16 scale buffers alongside the existing F16 weight
    // (F16 retained because forward_prefill stays on F16 this round).
    // forward_one_token then dispatches aclnnWeightQuantBatchMatmulV3/V2 at
    // decode matmul call sites. The F32 input projection (proj_w) remains
    // F32 — it's outside the matmul-quant scope. Mutually exclusive with
    // NZ (W8 wins if both env flags set).
    void set_use_w8_weights(bool enable) { use_w8_weights_ = enable; }
    bool use_w8_weights() const { return use_w8_weights_; }
    bool w8_applied() const { return w8_applied_; }

    // ---- Multi-stream pipelining (M6.1) -----------------------------------
    // Engine owns two aclrtStream handles — `primary_stream_` (default) and
    // `stream_b_` (spare for multi-stream overlap). set_stream(s) swaps
    // which stream subsequent ops target; passing nullptr restores the
    // primary.
    //
    // Lifetime: both streams are created in init()/init_from_safetensors
    // and destroyed in the dtor. set_stream() does NOT take ownership of
    // the passed handle.
    aclrtStream get_stream()         const { return stream_; }
    aclrtStream get_stream_b()       const { return stream_b_; }
    aclrtStream get_primary_stream() const { return primary_stream_; }
    void set_stream(aclrtStream s) {
        stream_ = (s != nullptr) ? s : primary_stream_;
    }

    bool is_ready() const { return ready_; }

    // ---- CANN 9.3+ Zero-Sync Single-Graph 15-Group CP Engine (V2) ---------
    // Collapses all 17 CP steps (pos 0 + pos 1 + 15 autoregressive RVQ groups
    // including W8A8 FRACTAL_NZ lm_head, on-device Top-K/greedy sampling,
    // next-group codec embedding lookup, and F32-accumulated Talker next-frame
    // embedding sum) into ONE single captured aclGraph with ONE host sync and
    // ONE 60-byte D2H per frame (down from 30 host syncs + 30 D2H/H2D!).
    //
    // Gated by env TALKER_CP_ZERO_SYNC=1 or TALKER_CANN93_FAST=1.
    bool v2_w8a8_ready() const { return v2_w8a8_ready_; }
    bool has_zero_sync_graph() const { return v2_w8a8_ready_ && codec_embs_uploaded_; }

    // Upload the 15 per-group CP codec embedding tables [vocab, talker_hidden]
    // (F32 on host -> converted to F16 on NPU, ~120 MB total).
    bool upload_codec_embeddings_f16(const std::vector<const float *> &tables_f32,
                                     int vocab_size, int talker_dim);

    // Execute ALL 15 RVQ groups in ONE single captured aclGraph replay!
    //   talker_hidden_f32: [talker_hidden] F32 on HOST (Talker post-norm hidden)
    //   g0_emb_f32:        [talker_hidden] F32 on HOST (Group-0 codec embed)
    //   group_tokens_out:  [n_groups] int32 on HOST (filled with sampled groups 1..15)
    bool predict_all_groups_on_device(const float *talker_hidden_f32,
                                      const float *g0_emb_f32,
                                      int *group_tokens_out,
                                      int top_k, float temperature,
                                      bool do_sample, uint64_t seed);

    // Zero-copy on-device variant when Talker hidden & g0 embed are already F16 on NPU.
    bool predict_all_groups_from_dev_f16(void *talker_hidden_f16_dev,
                                         void *g0_emb_f16_dev,
                                         int *group_tokens_out,
                                         int top_k, float temperature,
                                         bool do_sample, uint64_t seed);

    // Returns device pointer to F16 [talker_hidden] sum of groups 1..15
    // embeddings computed during the last predict_all_groups_* call.
    void *get_talker_accum_f16_dev() const { return v2_talker_accum_f16_dev_; }

    // Multi-stream batched zero-sync 15-group RVQ prediction (B = 1..16).
    // Captures ONE single aclGraph per B for all B streams x 15 groups!
    bool predict_all_groups_batch_from_dev_f16(
        int batch_size,
        void *talker_hidden_b_f16_dev,
        void *g0_emb_b_f16_dev,
        int *group_tokens_out_b15,
        int top_k, float temperature, bool do_sample,
        const uint64_t *seeds);
    void *get_v2_batch_talker_accum_f16_dev() const { return v2b_talker_accum_dev_; }

private:
    bool ready_ = false;
    int device_ = 0;
    // `stream_` is the stream every op in this engine targets. By default
    // it points to `primary_stream_`; an orchestrator can swap it via
    // set_stream() to pipeline two engines on two physical NPU streams.
    aclrtStream stream_         = nullptr;
    aclrtStream primary_stream_ = nullptr;  // owned
    aclrtStream stream_b_       = nullptr;  // owned; used for M6 overlap

    // ---- M6.2 async completion event --------------------------------------
    // Recorded on `stream_` at the end of `forward_one_token_launch`.
    aclrtEvent  forward_done_event_ = nullptr;  // owned

    // Model dimensions (cached from config)
    int talker_hidden_ = 0;  // 2048
    int cp_hidden_ = 0;      // 1024
    int n_heads_ = 0;        // 16
    int n_kv_ = 0;           // 8
    int head_dim_ = 0;       // 128
    int q_dim_ = 0;          // 2048
    int kv_dim_ = 0;         // 1024
    int inter_ = 0;          // 3072
    int n_layers_ = 0;       // 5
    int active_layers_ = 0;  // 0=use all; <n_layers_ = truncate early
    float eps_ = 0.0f;
    float rope_theta_ = 0.0f;
    static constexpr int MAX_SEQ = 17;  // matches CP_MAX_SEQ

    // ---- NPU weight buffers (persistent, uploaded once) ----
    void *proj_w_dev_ = nullptr;   // [cp_hidden, talker_hidden]
    void *proj_b_dev_ = nullptr;   // [cp_hidden]

    struct LayerWeights {
        void *q_proj_w = nullptr;  // [q_dim, cp_hidden]
        void *k_proj_w = nullptr;  // [kv_dim, cp_hidden]
        void *v_proj_w = nullptr;  // [kv_dim, cp_hidden]
        void *o_proj_w = nullptr;  // [cp_hidden, q_dim]
        void *q_norm_w = nullptr;  // [head_dim]
        void *k_norm_w = nullptr;  // [head_dim]
        void *gate_proj_w = nullptr;  // [inter, cp_hidden]
        void *up_proj_w = nullptr;    // [inter, cp_hidden]
        void *down_proj_w = nullptr;  // [cp_hidden, inter]
        void *input_ln_w = nullptr;   // [cp_hidden] F32
        void *post_ln_w = nullptr;    // [cp_hidden] F32

        // W3b fusion: F16 copies of the two LN gammas (aclnnAddRmsNorm
        // requires gamma dtype to match x1/x2, which is F16 here). Allocated
        // only when cp_fusion_applied_; null otherwise.
        void *input_ln_w_f16 = nullptr;
        void *post_ln_w_f16  = nullptr;

        // W4.1 AscendC path: F16 copies of the per-head RmsNorm gammas the
        // fused attn-sublayer kernel reads directly. Sized [head_dim] F16.
        // Allocated only when cp_ascendc_applied_; null otherwise.
        void *q_norm_w_f16   = nullptr;
        void *k_norm_w_f16   = nullptr;

        // A16W8 (Stretch S1): INT8 [out, in] + F16 per-output-channel scale,
        // allocated alongside the F16 buffers when w8_applied_. Null otherwise.
        void *q_proj_w_i8    = nullptr;
        void *k_proj_w_i8    = nullptr;
        void *v_proj_w_i8    = nullptr;
        void *o_proj_w_i8    = nullptr;
        void *gate_proj_w_i8 = nullptr;
        void *up_proj_w_i8   = nullptr;
        void *down_proj_w_i8 = nullptr;
        void *q_proj_scale    = nullptr;
        void *k_proj_scale    = nullptr;
        void *v_proj_scale    = nullptr;
        void *o_proj_scale    = nullptr;
        void *gate_proj_scale = nullptr;
        void *up_proj_scale   = nullptr;
        void *down_proj_scale = nullptr;

        // Phase B: gate||up concatenated INT8 weight + F16 scale, in the
        // layout aclnnFFNV3 expects as its weight1 argument.
        //   gate_up_w_i8: INT8 byte-concat of [gate_proj_w_i8, up_proj_w_i8]
        //                 → row-major shape [2*inter, cp_hidden]. Viewed with
        //                 strides [1, cp_hidden] this becomes the logical
        //                 [K1, N1] = [cp_hidden, 2*inter] tensor FFNV3 reads.
        //   gate_up_scale: F16 concat of [gate_proj_scale, up_proj_scale] →
        //                  shape [2*inter]. Matches antiquantScale1 [N1].
        // Allocated only when cp_ffn_v3_applied_. Null otherwise.
        void *gate_up_w_i8  = nullptr;
        void *gate_up_scale = nullptr;
    };
    std::vector<LayerWeights> layer_w_;
    void *final_norm_w_dev_ = nullptr;  // [cp_hidden] F32
    // W3b fusion: F16 copy of the final norm gamma, used by the last
    // layer's post-FFN AddRmsNorm. Null unless cp_fusion_applied_.
    void *final_norm_w_f16_dev_ = nullptr;

    // ---- W1: lm_head weights on NPU ---------------------------------------
    // F16, [vocab_size, cp_hidden] per group. Uploaded during init() /
    // init_from_safetensors() when `TALKER_LM_HEAD_NPU=1` is set. Each
    // group's weight is dispatched via aclnnMm into `logits_f16_dev_`.
    // `logits_stage_f32_dev_` is the F32 staging buffer used by
    // `fetch_logits` for the D2H downcast.
    std::vector<void *> lm_head_w_dev_;
    void *logits_f16_dev_        = nullptr;  // F16 [vocab_size]
    void *logits_stage_f32_dev_  = nullptr;  // F32 [vocab_size]
    bool  lm_head_ready_         = false;
    int   lm_head_vocab_size_    = 0;        // 2048 typically
    int   lm_head_n_groups_      = 0;        // 15 typically

    // ---- NPU intermediate buffers (pre-allocated, reused every forward) ----
    void *cur_dev_ = nullptr;       // [cp_hidden]
    void *residual_dev_ = nullptr;  // [cp_hidden]
    void *normed_dev_ = nullptr;    // [cp_hidden]
    void *q_dev_ = nullptr;         // [q_dim]
    void *k_dev_ = nullptr;         // [kv_dim]
    void *v_dev_ = nullptr;         // [kv_dim]
    void *attn_out_dev_ = nullptr;  // [q_dim]
    void *o_out_dev_ = nullptr;     // [cp_hidden]
    void *gate_dev_ = nullptr;      // [inter]
    void *up_dev_ = nullptr;        // [inter]
    void *ffn_out_dev_ = nullptr;   // [cp_hidden]

    // Attention intermediates (all device-side — v2 keeps everything on NPU).
    // scores_dev_ is F32 (for F32 softmax stability matching llama.cpp).
    // scores_f16_dev_ holds the F16 version used by the BMMs.
    void *scores_dev_ = nullptr;       // F32 [n_heads * MAX_SEQ]
    void *scores_f16_dev_ = nullptr;   // F16 [n_heads * MAX_SEQ]

    // RoPE cos/sin tables: precomputed per position [MAX_SEQ, head_dim] where
    // each row duplicates the half so the HF-style "rotate_half" formula maps
    // to aclnnRotaryPositionEmbedding(mode=0, NEOX).
    void *rope_cos_dev_ = nullptr;
    void *rope_sin_dev_ = nullptr;

    // RmsNorm rstd scratch: sized for the largest case (QK-norm over n_heads).
    void *rstd_dev_ = nullptr;

    // ---- KV cache on NPU [n_layers][MAX_SEQ * kv_dim] ----
    std::vector<void *> k_cache_dev_;
    std::vector<void *> v_cache_dev_;
    int kv_cache_len_ = 0;

    // Attention-scale scalar: 1/sqrt(head_dim). Two copies — F32 for use with
    // the F32 softmax path (applied pre-softmax) and F16 for legacy paths.
    aclScalar *attn_scale_ = nullptr;       // F32
    aclScalar *attn_scale_f16_ = nullptr;   // F16
    // Alpha=1.0 scalar reused by aclnnAdd / aclnnInplaceAdd.
    aclScalar *one_scalar_ = nullptr;

    // Boundary F32 staging buffers (I/O is F32; internal compute is F16).
    void *input_stage_f32_dev_ = nullptr;
    void *output_stage_f32_dev_ = nullptr;
    // F32 scratch for the input projection output; cast F32->F16 afterwards.
    // Also serves as the F32 residual ACCUMULATOR across all layers — F32
    // adds preserve the small per-layer deltas that F16 rounds away.
    void *proj_out_f32_dev_ = nullptr;
    // Per-sublayer F16 delta is cast into this buffer before the F32 accum Add.
    void *accum_scratch_f32_dev_ = nullptr;
    // F32 RmsNorm output buffer — RmsNorm runs F32 end-to-end, then we Cast
    // F32 -> F16 into normed_dev_ for the subsequent Mm.
    void *normed_f32_dev_ = nullptr;

    // aclnn workspace (reusable, grown as needed)
    void *workspace_dev_ = nullptr;
    size_t workspace_size_ = 0;

    // WSPOOL: retain-list for async-safe workspace growth.
    //
    // Port of MoYoYoTech/llm_mutil_npu `WorkspacePool` retain pattern. When
    // `ensure_workspace()` needs a bigger buffer, the OLD buffer may still be
    // in-flight on `stream_` (aclnn ops dispatch async against the stream).
    // Freeing from the host side while the device is still reading is UB —
    // it happens not to have manifested because steady-state workspace sizes
    // converge post-warmup and growths are rare, but the race is real and
    // latent under new ops or future stream pipelining.
    //
    // Fix: retain the old buffer here; drain the list at a known-safe
    // barrier (`reset_workspace_retained_()`) — callable only AFTER an
    // explicit `aclrtSynchronizeStream(stream_)`.
    std::vector<void *> retained_workspaces_;

    // ---- Persistent aclTensor descriptors -------------------------------
    // Building an aclTensor isn't free (it allocates metadata and validates
    // shape/strides). The previous forward_one_token created ~300 of them per
    // decode, which shows up as a few ms/frame even though the underlying
    // buffers never change. Here we pre-create every handle whose shape + data
    // pointer is fixed for the lifetime of the engine and reuse it across
    // forwards. Only KV-cache views (seq_len-dependent + per-layer offset) and
    // per-pos RoPE row views remain dynamic.
    //
    // Buffer-view naming: <buffer>_<shape-tag>.  Shape tags: `col` = [N, 1],
    // `row` = [1, N], `flat` = [N], `gqa` = [n_kv, group, head_dim],
    // `heads` = [n_heads, head_dim], `kv` = [n_kv, head_dim], `4d` = [1,1,N,D]
    // for RoPE tensors.
    struct LayerTensors {
        aclTensor *q_proj, *k_proj, *v_proj, *o_proj;
        aclTensor *q_norm, *k_norm;
        aclTensor *gate_proj, *up_proj, *down_proj;
        aclTensor *input_ln, *post_ln;
        // W3b fusion: F16-dtype views over input_ln_w_f16 / post_ln_w_f16.
        // Only created when cp_fusion_applied_; null otherwise.
        aclTensor *input_ln_f16 = nullptr;
        aclTensor *post_ln_f16  = nullptr;
    };
    struct Tensors {
        aclTensor *proj_w;
        aclTensor *proj_b;
        std::vector<LayerTensors> layer;
        aclTensor *final_norm;
        // W3b fusion: F16-dtype view over final_norm_w_f16_dev_. Null
        // unless cp_fusion_applied_.
        aclTensor *final_norm_f16 = nullptr;

        aclTensor *cur_row, *cur_flat;
        aclTensor *residual_flat;
        aclTensor *normed_row, *normed_col;
        aclTensor *q_col, *q_heads, *q_rope_4d, *q_gqa;
        aclTensor *k_col, *k_kv;
        aclTensor *v_col;
        aclTensor *attn_out_col, *attn_out_4d, *attn_out_gqa;
        aclTensor *o_out_col, *o_out_flat;
        aclTensor *gate_col, *gate_flat;
        aclTensor *up_col, *up_flat;
        aclTensor *ffn_out_col, *ffn_out_flat;
        aclTensor *rstd_11, *rstd_heads, *rstd_kv;
        // Boundary staging (F32) + cast targets (F16 views of existing bufs)
        aclTensor *input_f32, *input_f16;
        aclTensor *output_f16, *output_f32;
        // F32 projection path: proj_w/proj_b stay F32, output in F32 scratch,
        // then cast F32->F16 into cur_dev_.
        aclTensor *proj_w_f32, *proj_b_f32;
        aclTensor *proj_out_f32_col, *proj_out_f32_flat;
        aclTensor *cur_f16_flat_as_target;  // [cp_hidden] F16 view of cur_dev_
        // F32 accumulator scratch for residual adds
        aclTensor *accum_scratch_f32_flat;  // F32 [cp_hidden]
        // F32 views used by the RmsNorm-in-F32 path
        aclTensor *accum_f32_row_2d;        // F32 [1, cp_hidden] — RmsNorm IN
        aclTensor *normed_f32_row_2d;       // F32 [1, cp_hidden] — RmsNorm OUT
        aclTensor *normed_f32_flat;         // F32 [cp_hidden]    — Cast input
    };
    Tensors t_{};

    // ---- FRACTAL_NZ weight pre-conversion (M5.2) ----------------------------
    bool use_nz_weights_ = false;
    bool nz_applied_     = false;

    // ---- A16W8 weight quantization state (Stretch S1) -----------------------
    bool use_w8_weights_ = false;
    bool w8_applied_     = false;

    // ---- CP kernel fusion state (W3b) ---------------------------------------
    // Gated by env var TALKER_CP_FUSION=1 (opt-in, same pattern as
    // TALKER_LM_HEAD_NPU). When `cp_fusion_enabled_` is true AND the runtime
    // exposes `aclnnAddRmsNorm`, the per-layer tail `Add(residual, output) +
    // RmsNorm(cur, gamma)` collapses into a single `aclnnAddRmsNorm` dispatch
    // — saving one aclnn launch per sublayer (2/layer × 5 layers × 17 forwards
    // = 170 dispatches/frame). `cp_fusion_applied_` records whether the
    // runtime actually enabled fusion after the capability check.
    bool cp_fusion_enabled_ = false;
    bool cp_fusion_applied_ = false;

    // ---- Path C W4.1 AscendC fused attention sublayer -----------------------
    // Gated by env var TALKER_CP_ASCENDC=1 (opt-in). When set AND the build
    // has QWEN_TTS_HAS_ASCENDC AND w8_applied_, forward_one_token_launch's
    // attention sublayer dispatches the single fused kernel
    // `aclrtlaunch_fused_attn_sublayer` instead of the stock aclnn chain
    // (RmsNorm → QKV-Mm → QK-norm → RoPE → V-copy → FIAS → O-Mm → +residual).
    // Unset (or on an ascendc-less build) = bit-identical to W1+W3b.
    bool cp_ascendc_enabled_ = false;
    bool cp_ascendc_applied_ = false;

    // ---- G2 aclGraph pos-keyed capture/replay cache -------------------------
    // Gated by env var TALKER_CP_ACLGRAPH=1 (opt-in, same pattern as W1/W3b).
    // When set AND g_cann.has_aclgraph() at init time, the engine captures
    // MAX_ACLGRAPH_POS+1 = 17 full forward-one-token graphs (one per
    // pos in [0, 16]) during init(). Each graph bakes the pos-specific
    // RoPE slice pointer, V-cache slot offset, and FIAv2 seq_len. Per-frame
    // replay = pointer-select + aclmdlRIExecuteAsync.
    //
    // Canonical benchmark path only: capture runs only if
    // cp_fusion_applied_ && w8_applied_ && !cp_ascendc_applied_. Otherwise
    // aclgraph stays disabled (eager path). This is a scope constraint —
    // other combinations stay on the stock eager path.
    //
    // D2D memcpys inside `forward_one_token_launch` (residual=cur, V→slot)
    // return err=507009 inside aclmdlRICapture on CANN 8.3.RC1 (G1 finding).
    // The capturable variant `forward_one_token_capturable_(pos)` replaces
    // these with aclnn-based Adds (aclnnAdd with alpha=1 over a zero buf),
    // and redirects V-proj output to write directly into the pos-specific
    // cache slot — both capturable.
    static constexpr int MAX_ACLGRAPH_POS = 16;
    bool aclgraph_enabled_ = false;
    bool aclgraph_applied_ = false;
    std::vector<aclmdlRI> aclgraph_graphs_;
    void *zero_f16_cp_dev_ = nullptr;  // F16 [cp_hidden] zeros — copy helper

    // ---- Phase A.1: aclnnInplaceAddRmsNorm drop-in (TALKER_CP_INPLACE_ADDRMSNORM)
    // When set AND g_cann.has_inplace_add_rms_norm(), the fused post-attn and
    // post-FFN tails dispatch aclnnInplaceAddRmsNorm and skip the trailing
    // residual-copy (saves ~75 aclnn copies/frame). Per the Phase A contract,
    // aclGraph capture is disabled while this flag is on until A.3 verifies
    // the inplace semantics compose with captured tensor descriptors.
    bool cp_inplace_ars_enabled_ = false;
    bool cp_inplace_ars_applied_ = false;

    // ---- Phase B: aclnnFFNV3 fused SwiGLU FFN (TALKER_CP_FFN_V3)
    // When set AND g_cann.has_ffn_v3() AND w8_applied_, the 5-op FFN chain
    // (gate-Mm + up-Mm + SiLU + mul + down-Mm) collapses into a single
    // aclnnFFNV3 call with activation="swiglu". Requires the gate||up
    // concatenated INT8 weight + F16 scale to be built at engine init (see
    // build_ffn_v3_weights_). aclGraph capture is conservatively disabled
    // when this flag is on — the FFN op-count changed (5→1) and the existing
    // pos-keyed graphs must re-capture with FFNV3 in place; we let A.3-style
    // composition verification handle that in a follow-up.
    bool cp_ffn_v3_enabled_ = false;
    bool cp_ffn_v3_applied_ = false;

    // ---- Phase A.2: aclnnApplyRotaryPosEmbV2 fused Q+K in-place RoPE
    // (TALKER_CP_ROPE_V2) ----
    // When set AND g_cann.has_rope_v2(), the two per-step NEOX
    // aclnnRotaryPositionEmbedding calls (Q then K) collapse into a single
    // fused in-place V2 call. This is a re-wire of the original Phase A.2
    // work (closed in 2026-04 with a 457 vs 434 frame divergence). The
    // A2-reopen probe (tools/qwen_tts/test_rope_v2_reopen.cpp) proved the
    // op is numerically correct on talker's 16Q/8KV GQA shape within 1 F16
    // ulp; the original divergence was a WIRING bug. Key re-wire choices:
    //   1. Workspace via CANN_OP macro (ensure_workspace path, WSPOOL
    //      retain-list safe).
    //   2. Q/K/cos/sin tensor descriptors mirror the v1 NEOX path's
    //      tensor_strided views exactly (same shape, strides, dtype).
    //   3. Q is in-place at q_dev_ post-V2 (not attn_out_dev_ as in v1) so
    //      FIAv2 reads Q from q_dev_ and writes output to attn_out_dev_;
    //      O-proj is redirected to read attn_out_dev_ under this gate.
    //   4. aclGraph capture is disabled while this flag is on (same as the
    //      A.1 inplace-ARS pattern) to avoid captured descriptor staleness.
    //   5. K is in-place into the KV-cache slot at
    //      k_cache_dev_[il] + pos * kv_dim_ with strides
    //      {kv_dim_, kv_dim_, head_dim_, 1} — identical to v1's K-dst.
    bool cp_rope_v2_enabled_ = false;
    bool cp_rope_v2_applied_ = false;

    // ---- Phase GMM-wire: aclnnGroupedMatmulV3 fused Q/K/V (TALKER_CP_GMM_QKV)
    // Probe verdict: docs/qkv_grouped_probe_verdict.md (GREEN 2026-04). When
    // TALKER_CP_GMM_QKV=1 AND g_cann.has_grouped_matmul_v3() AND w8_applied_,
    // the three per-layer QKV w8_matmul_ calls collapse into a single
    // aclnnGroupedMatmulV3 dispatch with three groups sharing the same
    // activation view. Numerical drift is 1-2 F16 ulp (~1.7e-3 rel) vs the
    // 3-call reference — NOT bit-identical, which is why aclGraph capture
    // and byte-identical parity gates are incompatible with this flag in
    // this first landing (token-drift gate relaxed to max_drift <= 1).
    //
    // Shared zero F16 antiquantOffset buffer: the header marks the
    // antiquantOffset arg Optional, but the runtime antiquant check
    // (CheckGroupedMatmulAntiQuant) rejects null with errno 161002. We
    // allocate a single zero-filled F16 buffer of length max(Nq, Nk, Nv)
    // = q_dim_ once at init and wrap it in three views (one per group) at
    // dispatch time. Trivial memory cost (~4 KiB) and reused forever.
    bool cp_gmm_qkv_enabled_ = false;
    bool cp_gmm_qkv_applied_ = false;
    void *antiquant_zero_offset_dev_ = nullptr;  // F16 [q_dim_] zero buffer

    // ---- Internal helpers ----
    void alloc_dev(void **ptr, size_t bytes);
    void upload(void *dev, const float *host, size_t n_floats);
    void download(float *host, const void *dev, size_t n_floats);
    void ensure_workspace(size_t needed);
    // WSPOOL: drain the retained workspace list. PRECONDITION: stream_ has
    // been synchronized since the last ensure_workspace() that produced a
    // retained buffer. Caller must enforce this invariant.
    void reset_workspace_retained_();
    // Apply aclnnTransMatmulWeight in place. No-op if runtime lacks has_nz()
    // or if use_nz_weights_ is false. See header comment on
    // set_use_nz_weights() for the full semantics.
    void nz_convert_weight_(void *weight_dev, int64_t rows, int64_t cols);

    // A16W8 calibration (Stretch S1). Allocates NEW device buffers for the
    // INT8 weight + F16 scale. Caller retains whatever F16 buffer exists —
    // prefill still uses it. Returns true on success; outputs untouched on
    // failure.
    bool w8_calibrate_weight_(const float *host_w, int64_t rows, int64_t cols,
                               void *&weight_i8_dev, void *&scale_dev);

    // A16W8 matmul dispatch. Prefers V3, falls back to V2. See the
    // TalkerCannEngine equivalent for the full shape contract.
    void w8_matmul_(const aclTensor *x, void *weight_dev, void *scale_dev,
                     int64_t out_n, int64_t in_k, const aclTensor *y);

    // Phase GMM-wire: fused Q/K/V grouped matmul. Replaces the three
    // sequential w8_matmul_ calls at the attention-sublayer entry with one
    // aclnnGroupedMatmulV3 dispatch.
    //
    // Takes device pointers (not aclTensor handles) so the helper can build
    // fresh tensor views internally — aclDestroyTensorList consumes its
    // contents, so views cannot be reused across calls.
    //
    // Preconditions:
    //   * cp_gmm_qkv_applied_ == true (caller's responsibility).
    //   * x_dev is the F16 [1, cp_hidden] activation device buffer.
    //   * q_out_dev / k_out_dev / v_out_dev are F16 destination buffers of
    //     sizes q_dim_ / kv_dim_ / kv_dim_ respectively. They may alias
    //     independent buffers (eager path: q_dev_/k_dev_/v_dev_) or a
    //     v_cache slot (capturable path for V).
    //   * il indexes into layer_w_.
    void gmm_qkv_(void *x_dev, int64_t il,
                   void *q_out_dev, void *k_out_dev, void *v_out_dev);

    // Phase B: at engine init under cp_ffn_v3_applied_, walk every layer_w_
    // slot and build its gate||up concatenated INT8 weight blob +
    // F16 scale blob (see LayerWeights.gate_up_w_i8 / .gate_up_scale). This
    // is a device-to-device memcpy sequence — no host-side conversion. Must
    // run AFTER w8_calibrate_weight_ has filled gate_proj_w_i8, up_proj_w_i8,
    // gate_proj_scale, up_proj_scale on every layer.
    bool build_ffn_v3_weights_();

    // Phase B: fused SwiGLU FFN dispatch.
    //   x_row:       F16 [1, cp_hidden] — post-RmsNorm input
    //   y_row:       F16 [1, cp_hidden] — overwritten with down_proj output
    //   gate_up_i8:  LayerWeights.gate_up_w_i8   (device buf)
    //   gate_up_s:   LayerWeights.gate_up_scale  (device buf)
    //   down_i8:     LayerWeights.down_proj_w_i8 (device buf)
    //   down_s:      LayerWeights.down_proj_scale (device buf)
    void ffn_v3_swiglu_(const aclTensor *x_row,
                         void *gate_up_i8, void *gate_up_s,
                         void *down_i8,    void *down_s,
                         const aclTensor *y_row);

    // W1: upload per-group lm_head weights (F16) + allocate logits buffers.
    // No-op when already initialised. Caller provides the F32 host-side
    // weights in [n_groups][vocab_size * cp_hidden] row-major layout.
    bool init_lm_head_(const std::vector<std::vector<float>> &lm_head_w,
                        int vocab_size);

    // W3b: allocate F16 copies of the LN gammas via aclnnCast. No-op unless
    // cp_fusion_applied_. Must be called AFTER the F32 gamma buffers are
    // uploaded and BEFORE build_persistent_tensors_().
    void init_fusion_f16_gammas_();

    // W4.1 AscendC: allocate F16 copies of the per-head Q/K RmsNorm gammas,
    // and (for the rare ascendc-on-without-fusion case) the input_ln / final
    // layer-norm gammas too. No-op unless cp_ascendc_applied_.
    void init_ascendc_f16_gammas_();

    // Create all persistent aclTensor descriptors after weights + buffers
    // have been allocated. Called once at the end of init().
    void build_persistent_tensors_();
    // Destroy all persistent descriptors (called from destructor).
    void destroy_persistent_tensors_();

    // G2: capturable variant of forward_one_token_launch. Identical aclnn
    // dispatch chain to the W8+fusion path, but with all D2D memcpys replaced
    // by aclnn Adds and V-proj writing directly to v_cache slot. Used both at
    // capture time (inside CaptureBegin/End) and as the scoped replay fallback
    // for pos > MAX_ACLGRAPH_POS. Records `forward_done_event_` at the tail.
    void forward_one_token_capturable_(int pos);

    // G2: capture-at-init. No-op unless env gate set and canonical path. On
    // success, fills aclgraph_graphs_[0..MAX] and flips aclgraph_applied_=true.
    void capture_aclgraph_forwards_();

    // ---- CANN 9.3+ V2 W8A8 FRACTAL_NZ + Zero-Sync Single-Frame Graph ------
    struct V2LayerWeights {
        qwen_cann::W8A8Weight qkv_w8a8;
        qwen_cann::W8A8Weight o_w8a8;
        qwen_cann::W8A8Weight gate_up_w8a8;
        qwen_cann::W8A8Weight down_w8a8;
    };
    bool v2_w8a8_ready_       = false;
    bool codec_embs_uploaded_ = false;
    qwen_cann::W8A8Weight v2_proj_w8a8_;      // [talker_hidden, cp_hidden]
    void *v2_proj_b_f16_dev_  = nullptr;      // F16 [cp_hidden]
    std::vector<V2LayerWeights> v2_layers_;
    std::vector<qwen_cann::W8A8Weight> v2_lm_heads_; // 15 × [cp_hidden, vocab]
    std::vector<void *> v2_codec_embs_f16_dev_;      // 15 × F16 [vocab, talker_hidden]
    std::vector<void *> v2_proj_codec_embs_f16_dev_; // 15 × F16 [vocab, cp_hidden] precomputed proj(emb)+bias!
    std::vector<float>  v2_proj_w_f32_host_;         // [cp_hidden, talker_hidden]
    std::vector<float>  v2_proj_b_f32_host_;         // [cp_hidden]

    // Fixed device buffers for single-graph 15-group execution.
    // v2_in_pair_f16_dev_ holds [pos0_talker_hidden, pos1_g0_emb] contiguously
    // so pos 0 + pos 1 execute in ONE single T=2 causal prefill pass!
    void *v2_in_pair_f16_dev_      = nullptr; // F16 [2, talker_hidden]
    void *v2_in_talker_f16_dev_    = nullptr; // alias -> v2_in_pair_f16_dev_[0]
    void *v2_g0_emb_f16_dev_       = nullptr; // alias -> v2_in_pair_f16_dev_[1]
    void *v2_cp_next_in_f16_dev_   = nullptr; // F16 [talker_hidden] (pos 2..15)
    void *v2_talker_accum_f16_dev_ = nullptr; // F16 [talker_hidden] (sum g1..g15)
    void *v2_act_i8_dev_           = nullptr; // INT8 [2, max(talker_hidden, q_dim, inter)]
    void *v2_act_sc_f32_dev_       = nullptr; // F32  [2]
    void *v2_qkv_f16_dev_          = nullptr; // F16  [2, q_dim + 2*kv_dim]
    void *v2_gu_f16_dev_           = nullptr; // F16  [2, 2*inter]
    void *v2_t2_res_dev_           = nullptr; // F16  [2, cp_hidden]
    void *v2_t2_q_dev_             = nullptr; // F16  [2, q_dim]
    void *v2_t2_attn_dev_          = nullptr; // F16  [2, q_dim]
    void *v2_t2_o_dev_             = nullptr; // F16  [2, cp_hidden]
    void *v2_t2_ffn_dev_           = nullptr; // F16  [2, cp_hidden]
    void *v2_t2_causal_mask_dev_   = nullptr; // F16  [2, 2] = {0, -inf, 0, 0}
    void *v2_pos_table_i32_dev_    = nullptr; // I32  [MAX_SEQ] = {0,1,...,16}
    void *v2_group_tokens_i32_dev_ = nullptr; // I32  [16]
    void *v2_step_seed_u64_dev_    = nullptr; // U64  [1]

    aclmdlRI v2_frame_graph_       = nullptr;
    int      v2_graph_top_k_       = -1;
    uint32_t v2_graph_inv_t_bits_  = 0;
    bool     v2_graph_greedy_      = false;

    // Multi-stream batched CP V2 state (lazy-allocated on first B > 1 call)
    static constexpr int V2_MAX_BATCH = 16;
    int   v2b_max_b_             = 0;
    void *v2b_in_pair_dev_       = nullptr; // F16 [2*max_b, talker_hidden]
    void *v2b_cp_next_in_dev_    = nullptr; // F16 [max_b, talker_hidden]
    void *v2b_talker_accum_dev_  = nullptr; // F16 [max_b, talker_hidden]
    void *v2b_proj_b_tiled_dev_  = nullptr; // F16 [2*max_b, cp_hidden]
    void *v2b_act_i8_dev_        = nullptr; // I8  [2*max_b, max_act]
    void *v2b_act_sc_dev_        = nullptr; // F32 [2*max_b]
    void *v2b_qkv_dev_           = nullptr; // F16 [2*max_b, q_dim + 2*kv_dim]
    void *v2b_gu_dev_            = nullptr; // F16 [2*max_b, 2*inter]
    void *v2b_res_dev_           = nullptr; // F16 [2*max_b, cp_hidden]
    void *v2b_q_dev_             = nullptr; // F16 [2*max_b, q_dim]
    void *v2b_attn_dev_          = nullptr; // F16 [2*max_b, q_dim]
    void *v2b_o_dev_             = nullptr; // F16 [2*max_b, cp_hidden]
    void *v2b_ffn_dev_           = nullptr; // F16 [2*max_b, cp_hidden]
    void *v2b_t2_causal_mask_dev_= nullptr; // F16 [max_b, 2, 2]
    void *v2b_pos_t2_dev_        = nullptr; // I32 [2*max_b]
    void *v2b_slot_t2_dev_       = nullptr; // I32 [2*max_b]
    void *v2b_pos_steps_dev_     = nullptr; // I32 [MAX_SEQ, max_b]
    void *v2b_slot_steps_dev_    = nullptr; // I32 [MAX_SEQ, max_b]
    void *v2b_logits_f16_dev_    = nullptr; // F16 [max_b, vocab]
    void *v2b_group_tokens_dev_  = nullptr; // I32 [max_b, 16]
    void *v2b_step_seeds_dev_    = nullptr; // U64 [max_b]
    std::vector<void *> v2b_k_cache_dev_;   // 5 x F16 [max_b, MAX_SEQ, kv_dim]
    std::vector<void *> v2b_v_cache_dev_;   // 5 x F16 [max_b, MAX_SEQ, kv_dim]
    aclmdlRI v2b_frame_graphs_[V2_MAX_BATCH + 1] = {};
    int      v2b_graph_top_k_[V2_MAX_BATCH + 1]  = {};
    uint32_t v2b_graph_inv_t_[V2_MAX_BATCH + 1]  = {};
    bool     v2b_graph_greedy_[V2_MAX_BATCH + 1] = {};

    bool init_v2_w8a8_nz_(const CpWeightsF32 &cp_f32);
    void release_v2_resources_();
    bool ensure_v2_batch_buffers_(int need_b);
    void run_v2_cp_prefill2_dev_f16_();
    void run_v2_cp_step_dev_f16_(void *in_talker_f16_dev, int pos);
    void run_v2_cp_aiv_step_(void *in_f16_dev, int pos, bool already_projected, int lm_head_g);
    void run_v2_all_groups_ops_(int top_k, float inv_temp, bool greedy);
    bool ensure_v2_frame_graph_(int top_k, float inv_temp, bool greedy);
    void run_v2_cp_batch_prefill2_(int B);
    void run_v2_cp_batch_step_(int B, int pos);
    void run_v2_batch_all_groups_ops_(int B, int top_k, float inv_temp, bool greedy);
    bool ensure_v2_batch_frame_graph_(int B, int top_k, float inv_temp, bool greedy);
};
