#pragma once

// Standalone CUDA kernels and host helpers for llamAmpere polish tape
// miscellaneous ops: FP64 row-scale dot products (dense and MoE), counting-sort
// MoE routing grouping, SET_ROWS backward, exact 1-bit mask unpack, DIV
// backward (plus deterministic broadcast reduction), DEPTH_MIX backward,
// QWEN4_ATTN_GATE_MUL backward, and MUL_MAT_HILO / MUL_MAT_HILO_ID backward.
//
// Async semantics:
//   - LaunchStatus::OK means all kernels/memsets were queued on `stream`
//     (NOT synchronized). Callers must keep all input/output/workspace buffers
//     alive until `stream` completes.
//   - LaunchStatus::NOT_STARTED means nothing was enqueued on caller output
//     buffers (safe to fall back to CPU immediately; workspace scratch may have
//     been touched in HILO if a tier block failed before the first GEMM).
//     Note: each entry point checks and clears any pre-existing sticky CUDA
//     error at entry and returns NOT_STARTED if one was present.
//   - LaunchStatus::FAILED_AFTER_WRITE means a failure occurred AFTER at least
//     one memset/kernel was already enqueued on a caller buffer. Callers must
//     NOT blindly re-run the CPU fallback on top of partially mutated buffers.
//
// cuBLAS requirements (HILO functions):
//   - Caller handle must use CUBLAS_POINTER_MODE_HOST.
//   - For strict FP32 parity against CPU references, use CUBLAS_DEFAULT_MATH
//     (handles configured with TF32 math will show TF32 rounding error).

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace amp {
namespace tape_misc {

enum class LaunchStatus : int {
    OK                 = 0,
    NOT_STARTED        = 1,
    FAILED_AFTER_WRITE = 2,
};

inline bool launch_ok(LaunchStatus s) {
    return s == LaunchStatus::OK;
}

// Optional kill-switch bitmask read from AMP_TAPE_MISC_GPU (decimal or 0x hex).
// Unset or empty defaults to OP_ALL.
enum OpBit : uint32_t {
    OP_ROWDOT      = 1u << 0,
    OP_MOE_GROUP   = 1u << 1,
    OP_SET_ROWS    = 1u << 2,
    OP_MASK_UNPACK = 1u << 3,
    OP_DIV         = 1u << 4,
    OP_DEPTH_MIX   = 1u << 5,
    OP_HILO        = 1u << 6,
    OP_QWEN4_GATE  = 1u << 7,
    OP_ALL         = 0xFFu,
};

uint32_t env_op_mask();
inline bool op_enabled(OpBit bit) {
    return (env_op_mask() & static_cast<uint32_t>(bit)) != 0u;
}

// -----------------------------------------------------------------------------
// 1. Counting-sort MoE routing grouping (touched experts only)
// -----------------------------------------------------------------------------

struct MoeGrouping {
    std::vector<int32_t> active_exps; // sorted ascending expert IDs, length n_active
    std::vector<int32_t> exp_offsets; // CSR offsets, length n_active + 1
    std::vector<int32_t> slot_t;      // length total_ns, ascending (t, rk) per expert
    std::vector<int32_t> slot_rk;     // length total_ns
    std::vector<int32_t> slot_flat;   // length total_ns, t * n_used + rk
    int64_t total_ns = 0;
};

struct MoeGroupScratch {
    std::vector<int32_t> counts;
    std::vector<int32_t> cursors;
    std::vector<int32_t> exp_to_active;
};

// Replaces std::map<int32_t, vector<pair<int64_t, int64_t>>> with O(T*n_used + E)
// counting sort. Returns touched experts in ascending expert ID order with
// ascending (t, rk) order inside each expert.
// When skip_all_negative == false: only ex == -1 is skipped (other < 0 fail).
// When skip_all_negative == true:  all ex < 0 are skipped.
bool moe_group_counting_sort(
    const int32_t * ids,
    int64_t T,
    int64_t n_used,
    int64_t E,
    bool skip_all_negative,
    MoeGroupScratch & scratch,
    MoeGrouping & out);

bool moe_group_counting_sort(
    const int32_t * ids,
    int64_t T,
    int64_t n_used,
    int64_t E,
    bool skip_all_negative,
    MoeGrouping & out);

// -----------------------------------------------------------------------------
// 2. Row-scale FP64 dot kernels (256 thr, 1 row/thr, ascending t, no atomics/SMEM)
// -----------------------------------------------------------------------------

// Dense: d_out[r] = sum_{t=0..T-1} (double)d_a[t*M + r] * (double)d_b[t*M + r].
// Serves both output row-scale (g_out, y, T, M) and input scale (g_in, x, T, K).
// d_a, d_b: [T, M]; d_out: [M].
LaunchStatus rowdot_dense_f32_fp64(
    const float * d_a,
    const float * d_b,
    int64_t T,
    int64_t M,
    float * d_out,
    bool accumulate = false,
    cudaStream_t stream = nullptr);

// MoE packed: d_a, d_b are contiguous [total_ns, M] ordered by expert.
// d_exp_offsets: [n_active + 1] device CSR offsets (caller-validated from
// moe_group_counting_sort); d_out: [n_active, M].
LaunchStatus rowdot_moe_packed_f32_fp64(
    const float * d_a,
    const float * d_b,
    const int32_t * d_exp_offsets,
    int64_t n_active,
    int64_t total_ns,
    int64_t M,
    float * d_out,
    bool accumulate = false,
    cudaStream_t stream = nullptr);

// MoE indirect: d_a, d_b are [src_rows, M] indexed directly by d_slot_flat[s],
// eliminating [T, top_k, M] gather/bounce. d_slot_flat must be valid indices in
// [0, src_rows) in ascending (t, rk) order per expert (guaranteed by
// moe_group_counting_sort). d_out: [n_active, M] (touched experts only).
LaunchStatus rowdot_moe_indirect_f32_fp64(
    const float * d_a,
    const float * d_b,
    const int32_t * d_exp_offsets,
    const int32_t * d_slot_flat,
    int64_t n_active,
    int64_t total_ns,
    int64_t src_rows,
    int64_t M,
    float * d_out,
    bool accumulate = false,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 3. SET_ROWS backward (duplicate valid indices fall back to CPU)
// -----------------------------------------------------------------------------

struct SetRowsViewDesc {
    float * d_g_view_src = nullptr; // optional aliased view_src gradient buffer
    int64_t view_nel     = 0;       // total float elements in d_g_view_src
    int64_t base_off     = 0;       // view_offs / sizeof(elem)
    int64_t nb1          = 0;       // nb[1] / sizeof(elem)
    int64_t nb2          = 0;       // nb[2] / sizeof(elem)
    int64_t nb3          = 0;       // nb[3] / sizeof(elem)
};

// Returns true if any (i3, i2) plane writes duplicate valid rdst in [0, dst_ne1).
bool set_rows_has_duplicates(
    const int64_t * h_idx,
    int64_t idx_nel,
    int64_t n_rows,
    int64_t c1,
    int64_t c2,
    int64_t ne2,
    int64_t ne3,
    int64_t dst_ne1,
    std::vector<int64_t> & scratch);

// Computes d_g_src (+)= (gathered d_g_dst + gathered view_src) and zeroes those
// gathered rows in d_g_dst (and view_src). Returns NOT_STARTED if duplicate
// valid destination indices exist in any plane, if view strides overlap or go
// out of bounds, if buffers alias unsafely, or on pre-existing CUDA error.
LaunchStatus set_rows_bwd_f32(
    const int64_t * h_idx,
    const int64_t * d_idx,
    int64_t idx_nel,
    int64_t row_w,
    int64_t n_rows,
    int64_t ne2,
    int64_t ne3,
    int64_t c1,
    int64_t c2,
    int64_t dst_ne1,
    float * d_g_dst,
    const SetRowsViewDesc * view,
    float * d_g_src,
    bool accumulate_src = false,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 4. Exact 1-bit mask unpack (packed I32 -> F32: 1 -> 0.0f, 0 -> -inf)
// -----------------------------------------------------------------------------

// d_packed: [rows, row_stride_words] I32 where words_per_row <= row_stride_words
// and words_per_row * 32 >= kv. Bit (j & 31) of word (j >> 5) selects d_out[r*kv + j].
// If row_stride_words == 0, defaults to words_per_row.
LaunchStatus mask_unpack_1bit_i32_to_f32(
    const int32_t * d_packed,
    int64_t words_per_row,
    int64_t row_stride_words,
    int64_t rows,
    int64_t kv,
    float * d_out,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 5. DIV backward + deterministic 4D broadcast reduction
// -----------------------------------------------------------------------------

// Matches CPU reference:
//   inv_b = (b != 0.0 && isfinite(b)) ? (1.0 / b) : 0.0  (in FP64)
//   g0 = (float)(go * inv_b)
//   g1 = (float)(-go * a * inv_b * inv_b)
// Produces full out_ne-shaped d_g0_out and d_g1_out (either may be nullptr).
// Rejects any overlap between inputs and outputs or between d_g0_out/d_g1_out.
LaunchStatus div_bwd_f32(
    const float * d_v0,
    const int64_t n0[4],
    const float * d_v1,
    const int64_t n1[4],
    const float * d_g_out,
    const int64_t out_ne[4],
    float * d_g0_out,
    float * d_g1_out,
    bool accumulate = false,
    cudaStream_t stream = nullptr);

// Deterministic FP64-accumulating 4D broadcast reduction:
//   dst[j] (+)= sign * sum_{i -> j} src[i]  (ascending index order, no atomics).
LaunchStatus broadcast_reduce_add_f32(
    const float * d_src,
    const int64_t src_ne[4],
    float * d_dst,
    const int64_t dst_ne[4],
    float sign = 1.0f,
    bool accumulate = true,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 6. DEPTH_MIX backward
// -----------------------------------------------------------------------------

// d_cur: [T, n], d_query: [nq, n], d_stack: [T, k, n] (may be nullptr if k == 0),
// d_g_out: [T, nq, n]. d_g_query and d_g_stack may be nullptr to skip.
// When accumulate_cur == true, caller must provide non-aliasing d_dx_scratch of
// size T * n. All outputs are checked for overlap against all inputs and each
// other. Note: d_g_query uses atomicAdd across tokens.
LaunchStatus depth_mix_bwd_f32(
    const float * d_cur,
    const float * d_query,
    const float * d_stack,
    const float * d_g_out,
    int64_t n,
    int64_t T,
    int64_t nq,
    int64_t k,
    float eps,
    float scale,
    float * d_g_cur,
    float * d_g_query,
    float * d_g_stack,
    float * d_dx_scratch = nullptr,
    bool accumulate_cur = false,
    bool accumulate_query = false,
    bool accumulate_stack = false,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 7. QWEN4_ATTN_GATE_MUL backward
// -----------------------------------------------------------------------------

// d_cur: [nel], d_q_full: [2*nel], d_g_out: [nel], head_dim > 0, nel % head_dim == 0.
// Clamps gate logit to [-40, 40] matching CPU reference (preserving NaN). Zeroes
// the first half of each 2*head_dim chunk in d_g_q_full when accumulate == false.
LaunchStatus qwen4_attn_gate_mul_bwd_f32(
    const float * d_cur,
    const float * d_q_full,
    const float * d_g_out,
    int64_t nel,
    int64_t head_dim,
    float * d_g_cur,
    float * d_g_q_full,
    bool accumulate = false,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 8. MUL_MAT_HILO and MUL_MAT_HILO_ID backward
// -----------------------------------------------------------------------------

enum class HiloDtype : int {
    F32    = 0,
    F16    = 1,
    BF16   = 2,
    CUSTOM = 3,
};

using HiloDequantFn = bool (*)(
    void * user,
    int tier_idx,
    int64_t expert_idx,
    int64_t r0,
    int64_t mr,
    float * d_w_out,
    cudaStream_t stream);

struct HiloTierDesc {
    HiloDtype     dtype               = HiloDtype::F32;
    const void *  d_data              = nullptr; // device pointer for F32/F16/BF16
    int64_t       m                   = 0;       // rows in this tier
    int64_t       expert_stride_elems = 0;       // elements per expert (0 -> m * K)
    HiloDequantFn dequant_fn          = nullptr; // required when dtype == CUSTOM
    void *        user                = nullptr;
};

struct HiloWorkspace {
    float * d_w_blk   = nullptr; size_t cap_w_blk   = 0; // floats, >= row_blk * K (if non-F32 tier)
    float * d_g_blk   = nullptr; size_t cap_g_blk   = 0; // floats, >= max_T * row_blk
    float * d_gin_ex  = nullptr; size_t cap_gin_ex  = 0; // floats, >= max_ns * K (for _ID)
    int64_t row_blk   = 0;                               // rows processed per block (> 0)
};

// Dense row-split weight VJP: G_in [T, K] (+)= G_out [T, m_logical] @ W_perm [m_logical, K].
// d_perm: device array of length (w_hi.m + w_lo.m); entries < 0 or >= m_logical are padding.
// Validates both tiers' workspaces and buffer non-overlap BEFORE any memset/launch.
// If a CUSTOM dequant_fn fails on the second tier/block, returns FAILED_AFTER_WRITE.
LaunchStatus hilo_mul_mat_bwd_f32(
    cublasHandle_t cublas,
    const HiloTierDesc & w_hi,
    const HiloTierDesc & w_lo,
    const int32_t * d_perm,
    int64_t m_logical,
    int64_t K,
    int64_t expert_idx,
    const float * d_g_out,
    int64_t T,
    float * d_g_in,
    bool accumulate,
    HiloWorkspace & ws,
    cudaStream_t stream = nullptr);

// MoE row-split weight VJP using pre-grouped routing from moe_group_counting_sort.
// active_exps [n_active] and exp_offsets [n_active + 1] are HOST pointers;
// d_slot_t [total_ns] and d_slot_rk [total_ns] are DEVICE pointers.
// d_g_out: [T, n_used, m_logical]; d_gx: [T, x_ne1, K].
// d_perm: device array of length (w_hi.m + w_lo.m) * (per_expert_map ? E : 1).
LaunchStatus hilo_mul_mat_id_bwd_f32(
    cublasHandle_t cublas,
    const HiloTierDesc & w_hi,
    const HiloTierDesc & w_lo,
    const int32_t * d_perm,
    bool per_expert_map,
    int64_t m_logical,
    int64_t K,
    int64_t E,
    const int32_t * active_exps,
    const int32_t * exp_offsets,
    int64_t n_active,
    const int32_t * d_slot_t,
    const int32_t * d_slot_rk,
    int64_t total_ns,
    int64_t n_used,
    int64_t T,
    int64_t x_ne1,
    const float * d_g_out,
    float * d_gx,
    bool accumulate,
    HiloWorkspace & ws,
    cudaStream_t stream = nullptr);

} // namespace tape_misc
} // namespace amp
