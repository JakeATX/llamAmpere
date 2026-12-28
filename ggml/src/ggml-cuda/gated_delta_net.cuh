#pragma once

#include "common.cuh"
#include "gdn-record.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    void *    data;        // rollback slot 0 (slot_rows == nullptr) or the cache base (slot_rows != nullptr)
    ggml_type type;        // cache element type: F32, or BF16/F16/Q8_0 with --cache-type-s
    int64_t   slot_stride; // between rollback slots (0 when K==1); unused when slot_rows != nullptr
    // [TAG_RECURRENT_ROLLBACK_RING] set_rows form: slot i of seq s goes to cache row
    // slot_rows[i * n_seqs + s] (row = D elements), i.e. data + row * D
    const int32_t * slot_rows = nullptr;
    // [Q4-GDN-FAST-COMMIT] optional direct ingredient ring row destination when emit_mode == 2
    float *         ingr_dst  = nullptr;
};

// [#87] where the kernels read each sequence's input state. rows == nullptr: the op's own src[5]
// (sequence s at s * D floats). Otherwise row rows[s] of an F32 matrix with D-float rows spaced
// row_stride floats apart (the recurrent cache the skipped GET_ROWS would have gathered from).
struct ggml_cuda_gated_delta_net_state_src {
    const int32_t * rows       = nullptr;
    int64_t         row_stride = 0;
    // ggml_gated_delta_net_set_prefix: prefix_n masked ring tokens run ahead of the batch (read by
    // gated_delta_net_cuda only; the op routes a prefixed call there). The ring is one row of
    // prefix_s1 floats per sequence, slots of prefix_ingr_w floats per head, beta at prefix_off_b.
    const float *   prefix        = nullptr;
    const float *   prefix_w      = nullptr;
    int64_t         prefix_w_s1   = 0; // floats per sequence in prefix_w: 0 = one mask for all sequences
    int64_t         prefix_s1     = 0;
    int             prefix_n      = 0;
    int             prefix_ingr_w = 0;
    int             prefix_off_b  = 0;
    // [GDNDIRECT] prefixed calls only: store the final-state / checkpoint block here (sequence s,
    // head h at (s * H + h) * S_v * S_v) instead of in the op output; nullptr keeps the op output
    float *         final_dst     = nullptr;
    float *         ckpt_dst      = nullptr;
    // [GDNDIRECT] and the K ingredient slots here (the ring row: slot j, head h at (j * H + h) * ingr_w),
    // only when the call emits all K slots for one sequence; nullptr keeps the op output
    float *         ingr_dst      = nullptr;
    // [MULTI08 B] n_seqs > 1 with rows (state read in place) and final_dst / ckpt_dst set: one sequence's input
    // row can be another sequence's output row (find_slot cell swaps). Each block checks the rows first; on any
    // such overlap every block stores in the op output instead and gdn_direct_fallback copies the blocks over.
    int             guard_in_place = 0;
    // [GDNONE] nothing reads the final-state block (one recurrent state per sequence): it is not stored
    int             no_final       = 0;
};

struct ggml_cuda_q4p_gdn_norm_epilogue;

bool ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// [Q4P-GDNR] same op with optional cache fusion and optional fused output gated-RMS-norm epilogue
void ggml_cuda_op_gated_delta_net_with_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                            const ggml_cuda_gated_delta_net_fused_cache * cache,
                                            const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi);
