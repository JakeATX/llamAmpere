// [Q4P-EW] Opt-in launch-count cuts for remaining small elementwise / copy / norm / scatter ops
// in Qwen4-35B-A3B decode/verify (GGML_CUDA_Q4P_EW=1|check, default off; 0-ULP bit-identical).

#include "ew-q4p.cuh"
#include "convert.cuh"
#include "ggml-tree1seq.h"
#include "prefill-glue.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

static constexpr int Q4P_EW_MAX_T = 8;

static std::atomic<int64_t> g_q4p_ew_conv_count{0};
static std::atomic<int64_t> g_q4p_ew_qsa_idx_count{0};
static std::atomic<int64_t> g_q4p_ew_qsa_mask_count{0};

static int q4p_ew_raw_mode() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4P_EW");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        if (std::strcmp(e, "check") == 0) {
            return 2;
        }
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static bool q4p_ew_pf_qsa_sel_enabled() {
    static const bool on = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_PF_QSA_SEL_FUSE");
        if (e == nullptr || e[0] == '\0') {
            return true; // Wave 3 prefill glue: default ON; GGML_CUDA_PF_QSA_SEL_FUSE=0 disables
        }
        return std::atoi(e) != 0;
    }();
    return on;
}

// Cap prefill score pinning at 256 MiB and skip small cards (< 16 GiB physical or capped) so dynamic ub never steps down.
static bool q4p_ew_pf_qsa_full_ok(const int64_t n_pool, const int64_t n_tokens, const int64_t n_sel) {
    if (!q4p_ew_pf_qsa_sel_enabled() || n_tokens <= Q4P_EW_MAX_T || n_tokens > 8192 || n_pool < 1 || n_sel < 1) {
        return false;
    }
    static const bool has_ge_16g_vram = []() -> bool {
        size_t free_b = 0, total_b = 0;
        if (ggml_cuda_mem_get_info_capped(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return total_b >= (16ULL << 30);
    }();
    if (!has_ge_16g_vram) {
        return false;
    }
    if ((uint64_t) n_pool * (uint64_t) n_tokens > (256ULL * 1024ULL * 1024ULL) / sizeof(float)) {
        return false;
    }
    const uint64_t total = (uint64_t) n_sel * (uint64_t) n_tokens;
    return total > 0 && ((total + 255ULL) / 256ULL) <= (uint64_t) INT_MAX;
}

int ggml_cuda_q4p_ew_mode() {
    const int raw = q4p_ew_raw_mode();
    if (raw != 0) {
        return raw;
    }
    return q4p_ew_pf_qsa_sel_enabled() ? 1 : 0;
}

int64_t ggml_cuda_q4p_ew_conv_count() {
    return g_q4p_ew_conv_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_q4p_ew_qsa_idx_count() {
    return g_q4p_ew_qsa_idx_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_q4p_ew_qsa_mask_count() {
    return g_q4p_ew_qsa_mask_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_q4p_ew_count() {
    return ggml_cuda_q4p_ew_conv_count() + ggml_cuda_q4p_ew_qsa_idx_count() + ggml_cuda_q4p_ew_qsa_mask_count();
}

// ============================================================================
// Common graph / memory helpers
// ============================================================================

static int32_t q4p_ew_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    if (cgraph == nullptr || cgraph->use_counts == nullptr || t == nullptr) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

static int32_t q4p_ew_nonempty_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    int32_t n = 0;
    for (int k = 0; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        for (int si = 0; si < GGML_MAX_SRC; ++si) {
            if (node->src[si] == t && !ggml_is_empty(node)) {
                ++n;
                break;
            }
        }
    }
    return n;
}

static bool q4p_ew_tensor_local(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * t, q4p_ew_tensor_local_t is_local) {
    return t != nullptr && t->data != nullptr && is_local != nullptr && is_local(ctx, t);
}

static bool q4p_ew_tensor_span(const ggml_tensor * t, uintptr_t & begin, uintptr_t & end) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    size_t span = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] < 1) {
            return false;
        }
        if (t->nb[d] != 0 && (uint64_t) (t->ne[d] - 1) > (SIZE_MAX - span) / t->nb[d]) {
            return false;
        }
        span += (size_t) (t->ne[d] - 1) * t->nb[d];
    }
    if (t->buffer != nullptr && t->view_src == nullptr) {
        span = std::max(span, ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t));
    }
    begin = (uintptr_t) t->data;
    if (span > UINTPTR_MAX - begin) {
        return false;
    }
    end = begin + span;
    return true;
}

static bool q4p_ew_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    uintptr_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if (!q4p_ew_tensor_span(a, a0, a1) || !q4p_ew_tensor_span(b, b0, b1)) {
        return true; // fail closed on unknown span
    }
    return a0 < b1 && b0 < a1;
}

static bool q4p_ew_any_overlap(const ggml_tensor * t, const std::vector<const ggml_tensor *> & set) {
    for (const ggml_tensor * u : set) {
        if (q4p_ew_overlap(t, u)) {
            return true;
        }
    }
    return false;
}

// Verify contiguous node slice [i, i + count) is closed except for `out_idx`:
//   - every node has COMPUTE flag
//   - non-output nodes have no OUTPUT flag and all their graph uses come from [i, i + count),
//     accounting for ggml_cast's self-reference (op == GGML_OP_CPY && src[1] == node).
static bool q4p_ew_check_subgraph_uses(const ggml_cgraph * cgraph, int i, int count, int out_idx) {
    if (i < 0 || i + count > cgraph->n_nodes || out_idx < i || out_idx >= i + count) {
        return false;
    }
    for (int k = 0; k < count; ++k) {
        const int idx = i + k;
        const ggml_tensor * node = cgraph->nodes[idx];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (idx == out_idx) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        const int32_t total_uses = q4p_ew_use_count(cgraph, node);
        if (total_uses < 0) {
            return false;
        }
        int32_t internal_uses = 0;
        // Include j == k to count ggml_cast's self-reference (node->src[1] == node).
        for (int j = k; j < count; ++j) {
            const ggml_tensor * other = cgraph->nodes[i + j];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (other->src[si] == node) {
                    ++internal_uses;
                }
            }
        }
        if (internal_uses != total_uses) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// GPU bit-check kernels (GGML_CUDA_Q4P_EW=check)
// ============================================================================

static __global__ void k_q4p_ew_bits_check_u32(const uint32_t * a, const uint32_t * b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        asm volatile("trap;");
#endif
    }
}

static __global__ void k_q4p_ew_bits_check_u16(const uint16_t * a, const uint16_t * b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        asm volatile("trap;");
#endif
    }
}

static __global__ void k_q4p_ew_bits_check_u32_indexed(
        const uint32_t * a, const uint32_t * b_base, const int32_t * rows, int64_t row_stride_u32, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t r = (int64_t) rows[0];
        if (a[i] != b_base[r * row_stride_u32 + i]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            asm volatile("trap;");
#endif
        }
    }
}

static void q4p_ew_launch_bits_check_u32(const void * a, const void * b, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    k_q4p_ew_bits_check_u32<<<blocks, 256, 0, stream>>>((const uint32_t *) a, (const uint32_t *) b, n);
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_ew_launch_bits_check_u16(const void * a, const void * b, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    k_q4p_ew_bits_check_u16<<<blocks, 256, 0, stream>>>((const uint16_t *) a, (const uint16_t *) b, n);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Sub-lever A (Q4P-EW-GDNC): Strided-qkvz Conv-Ring + Direct State + Conv-Norm
// ============================================================================

struct q4p_ew_conv_kargs {
    const float *       state_ptr;
    const int32_t *     state_rows;
    int64_t             state_nb1;
    int64_t             state_nb2;
    const float *       x_ptr;
    int64_t             x_nb0;
    int64_t             x_nb1;
    int64_t             x_nb2;
    const float *       w_ptr;
    int                 w_nb1;
    float *             mixed_ptr;
    float *             q_ptr;
    float *             k_ptr;
    int                 channels;
    int                 heads;
    float               eps;
    float               factor;
    float               bias_zero;
    int                 n_win;
    q4p_ew_conv_win_arg win[Q4P_EW_CONV_MAX_WIN];
};

// Exact 0-ULP fused GDN conv-ring + direct conv_states read + SiLU + Q/K L2 norm.
// One CTA of 128 threads owns one 128-channel segment (1 Q/K head, or 1 V segment) for one sequence.
// Every thread reads its own channel's history x[0..2] and new tokens x[3..3+NT-1] into registers
// BEFORE writing any rollback window, making in-place conv_states_all updates (n_s == 1) race-free.
template <int NT, bool DIRECT_STATE, bool APPLY_SILU, bool QK_NORM>
static __global__ void __launch_bounds__(128, 4) k_q4p_gdn_conv_norm(const q4p_ew_conv_kargs args) {
    ggml_cuda_pdl_sync();
    const int lane    = threadIdx.x;
    const int seq     = blockIdx.x;
    const int segment = blockIdx.y;
    const int channel = segment * 128 + lane;

    float x[3 + NT];
    float w[4];

    const float * state_p;
    if constexpr (DIRECT_STATE) {
        const int64_t srow = (int64_t) args.state_rows[seq];
        state_p = (const float *) ((const char *) args.state_ptr + srow * args.state_nb1) + (int64_t) channel * 3;
    } else {
        state_p = (const float *) ((const char *) args.state_ptr +
                (int64_t) seq * args.state_nb2 + (int64_t) channel * args.state_nb1);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        x[j] = state_p[j];
    }

    const char * input = (const char *) args.x_ptr + (int64_t) seq * args.x_nb2 + (int64_t) channel * args.x_nb1;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        x[3 + t] = *(const float *) (input + (int64_t) t * args.x_nb0);
    }

    const int stride_w = args.w_nb1 / (int) sizeof(float);
    if (stride_w == 4 && (((uintptr_t) args.w_ptr) & 15u) == 0u) {
        const float4 wv = *reinterpret_cast<const float4 *>(args.w_ptr + (int64_t) channel * 4);
        w[0] = wv.x;
        w[1] = wv.y;
        w[2] = wv.z;
        w[3] = wv.w;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = args.w_ptr[(int64_t) channel * stride_w + j];
        }
    }

    // Write rollback windows in graph order (after all reads of this channel have completed).
#pragma unroll
    for (int k = 0; k < Q4P_EW_CONV_MAX_WIN; ++k) {
        if (k < args.n_win) {
            const q4p_ew_conv_win_arg & win = args.win[k];
            const int64_t row = win.rows != nullptr ? (int64_t) win.rows[seq] : (int64_t) seq;
            float * out = win.dst + row * win.row_stride + (int64_t) channel * 3;
#pragma unroll
            for (int offset = 0; offset <= NT; ++offset) {
                if (offset == win.s_idx) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        out[a] = x[offset + a];
                    }
                }
            }
        }
    }

    __shared__ float partial[32];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float value = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            value += x[t + j] * w[j];
        }
        value += args.bias_zero; // runtime 0.0f matches ssm_conv_f32's `sumf += b` (-0.0f -> +0.0f)
        if constexpr (APPLY_SILU) {
            value = ggml_cuda_op_silu_single(value);
        }
        args.mixed_ptr[((int64_t) seq * NT + t) * args.channels + channel] = value;
        if constexpr (QK_NORM) {
            if (segment < 2 * args.heads) {
                asm volatile("" : "+f"(value));
                // Matches rms_norm_rows_f32<RMS_ROWS_SCALE> (128 cols = 4 warps) bit-for-bit.
                const float sum  = block_reduce<block_reduce_method::SUM, 128>(value * value, partial);
                const float mean = sum / 128.0f;
                const float norm = rsqrtf(mean + args.eps);
                float nv = norm * value;
                asm volatile("" : "+f"(nv));
                float * out = segment < args.heads ? args.q_ptr : args.k_ptr;
                const int head = segment < args.heads ? segment : (segment - args.heads);
                out[(((int64_t) seq * NT + t) * args.heads + head) * 128 + lane] = args.factor * nv;
                __syncthreads();
            }
        }
    }
    ggml_cuda_pdl_lc();
}

template <bool DIRECT_STATE, bool APPLY_SILU, bool QK_NORM>
static void q4p_ew_conv_launch_nt(const q4p_ew_conv_kargs & kargs, int n_t, int n_s, cudaStream_t stream) {
    const dim3 blocks((unsigned) n_s, (unsigned) (kargs.channels / 128), 1);
    const ggml_cuda_kernel_launch_params params(blocks, dim3(128), 0, stream);
    auto run = [&](auto width) {
        constexpr int NT = decltype(width)::value;
        ggml_cuda_kernel_launch(k_q4p_gdn_conv_norm<NT, DIRECT_STATE, APPLY_SILU, QK_NORM>, params, kargs);
    };
    switch (n_t) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        case 8: run(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("[Q4P-EW] unexpected n_t=%d in conv_norm launch", n_t);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_ew_conv_dispatch(const q4p_ew_conv_kargs & kargs, bool direct_state, bool apply_silu, bool has_qk_norm,
                                 int n_t, int n_s, cudaStream_t stream) {
    if (has_qk_norm) {
        GGML_ASSERT(apply_silu);
        if (direct_state) {
            q4p_ew_conv_launch_nt<true,  true, true>(kargs, n_t, n_s, stream);
        } else {
            q4p_ew_conv_launch_nt<false, true, true>(kargs, n_t, n_s, stream);
        }
    } else if (apply_silu) {
        if (direct_state) {
            q4p_ew_conv_launch_nt<true,  true, false>(kargs, n_t, n_s, stream);
        } else {
            q4p_ew_conv_launch_nt<false, true, false>(kargs, n_t, n_s, stream);
        }
    } else {
        if (direct_state) {
            q4p_ew_conv_launch_nt<true,  false, false>(kargs, n_t, n_s, stream);
        } else {
            q4p_ew_conv_launch_nt<false, false, false>(kargs, n_t, n_s, stream);
        }
    }
}

struct q4p_ew_conv_match {
    int                 conv_idx     = -1;
    int                 concat_idx   = -1;
    int                 last_idx     = -1;
    int                 get_rows_idx = -1; // >= 0 when direct_state matches
    const ggml_tensor * concat       = nullptr;
    const ggml_tensor * state_cache  = nullptr; // G->src[0] when direct_state
    const ggml_tensor * state_rows   = nullptr; // G->src[1] when direct_state
    bool                apply_silu   = false;
    bool                has_qk_norm  = false;
    bool                strided_x    = false;
    int                 heads        = 0;
    float               eps          = 0.0f;
    float               factor       = 0.0f;
    int                 n_win        = 0;
    struct {
        const ggml_tensor * dst   = nullptr;
        const ggml_tensor * rows  = nullptr;
        int                 s_idx = 0;
    } win[Q4P_EW_CONV_MAX_WIN];
    std::vector<int>    skip;    // concat, win cont/cpy/set_rows (and G when direct_state)
    std::vector<int>    between; // other computed nodes between concat and conv
};

// Trace keep = concat->src[0] back to G = GET_ROWS(conv_states_all, s_copy_conv) when n_s == 1.
static const ggml_tensor * q4p_ew_find_direct_conv_state(
        const ggml_cgraph * cgraph, const ggml_tensor * keep, int64_t ch, int64_t n_s) {
    if (n_s != 1 || keep == nullptr || keep->type != GGML_TYPE_F32 || !ggml_is_contiguous(keep)) {
        return nullptr;
    }
    const int64_t row_elems = 3 * ch;
    const ggml_tensor * t = keep;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0 || !ggml_is_contiguous(t) ||
                (t->flags & GGML_TENSOR_FLAG_OUTPUT) || q4p_ew_use_count(cgraph, t) != 1) {
            return nullptr;
        }
        t = t->src[0];
    }
    const ggml_tensor * G = t;
    if (G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->view_src != nullptr ||
            (G->flags & GGML_TENSOR_FLAG_OUTPUT) || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !ggml_is_contiguous(G) || G->ne[0] != row_elems || G->ne[1] != 1 || G->ne[2] != 1 || G->ne[3] != 1) {
        return nullptr;
    }
    if (keep != G && keep->view_src != G) {
        return nullptr;
    }
    const int32_t g_uses = q4p_ew_use_count(cgraph, G);
    if (g_uses < 1 || (g_uses > 1 && q4p_ew_nonempty_uses(cgraph, G) != 1)) {
        return nullptr;
    }
    const ggml_tensor * cache = G->src[0];
    const ggml_tensor * rows  = G->src[1];
    if (cache == nullptr || rows == nullptr || cache->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_I32 ||
            cache->ne[0] != row_elems || cache->ne[2] != 1 || cache->ne[3] != 1 ||
            cache->nb[0] != sizeof(float) || cache->nb[1] < (size_t) row_elems * sizeof(float) ||
            cache->nb[1] % sizeof(float) != 0 ||
            rows->ne[0] != 1 || rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            rows->nb[0] != sizeof(int32_t)) {
        return nullptr;
    }
    return G;
}

static bool q4p_ew_match_conv_structural(
        const ggml_cgraph * cgraph, int conv_idx, q4p_ew_conv_match & m,
        q4p_ew_tensor_pred_t is_view_or_noop) {
    m = {};
    m.conv_idx = conv_idx;
    const ggml_tensor * conv = cgraph->nodes[conv_idx];
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || conv->type != GGML_TYPE_F32 ||
            (conv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_ssm_conv_get_tree_parent(conv) != nullptr ||
            ggml_get_op_params_i32(conv, 0) != 0) {
        return false;
    }
    const ggml_tensor * concat = conv->src[0];
    const ggml_tensor * weight = conv->src[1];
    if (concat == nullptr || weight == nullptr || concat->op != GGML_OP_CONCAT ||
            ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * keep = concat->src[0];
    const ggml_tensor * xnew = concat->src[1];
    if (keep == nullptr || xnew == nullptr || keep->type != GGML_TYPE_F32 || xnew->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t d_conv = weight->ne[0];
    const int64_t ch     = conv->ne[0];
    const int64_t n_t    = conv->ne[1];
    const int64_t n_s    = conv->ne[2];
    if (d_conv != 4 || ch < 128 || (ch % 128) != 0 || n_t < 1 || n_t > Q4P_EW_MAX_T ||
            n_s < 1 || conv->ne[3] != 1) {
        return false;
    }
    if (ch > INT_MAX / (4 * std::max<int64_t>(n_t, 1)) ||
            n_s > INT_MAX / (4 * std::max<int64_t>(n_t, 1) * ch)) {
        return false;
    }
    if (weight->ne[1] != ch || weight->nb[0] != sizeof(float) || (weight->nb[1] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(weight) || !ggml_is_contiguous(conv) || !ggml_is_contiguous(concat)) {
        return false;
    }

    const int64_t n_keep = 3;
    if (concat->ne[0] != n_keep + n_t || concat->ne[1] != ch || concat->ne[2] != n_s || concat->ne[3] != 1 ||
            keep->ne[0] != n_keep || keep->ne[1] != ch || keep->ne[2] != n_s || keep->ne[3] != 1 ||
            xnew->ne[0] != n_t || xnew->ne[1] != ch || xnew->ne[2] != n_s || xnew->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(keep)) {
        return false;
    }

    // Accept contiguous xnew OR transposed xnew with dense/strided token stride (Qwen4 merged wqkv_z).
    const bool x_contig = ggml_is_contiguous(xnew);
    const bool x_transposed_strided = xnew->nb[1] == sizeof(float) &&
            xnew->nb[0] >= (size_t) ch * sizeof(float) && (xnew->nb[0] % sizeof(float)) == 0 &&
            (n_s == 1 || (xnew->nb[2] >= (size_t) n_t * xnew->nb[0] && (xnew->nb[2] % sizeof(float)) == 0));
    if (!x_contig && !x_transposed_strided) {
        return false;
    }
    m.strided_x = !x_contig && (xnew->nb[0] != (size_t) ch * sizeof(float));

    if ((concat->flags & GGML_TENSOR_FLAG_OUTPUT) || q4p_ew_use_count(cgraph, concat) < 1) {
        return false;
    }

    m.concat_idx = -1;
    for (int j = conv_idx - 1; j >= 0; --j) {
        if (cgraph->nodes[j] == concat) {
            m.concat_idx = j;
            break;
        }
    }
    if (m.concat_idx < 0) {
        return false;
    }

    const int64_t row_count = n_keep * ch;
    auto window_view = [&](const ggml_tensor * v) -> int {
        if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src != concat || v->type != GGML_TYPE_F32 ||
                v->ne[0] != n_keep || v->ne[1] != ch || v->ne[2] != n_s || v->ne[3] != 1 ||
                v->nb[0] != sizeof(float) || v->nb[1] != concat->nb[1] || v->nb[2] != concat->nb[2] ||
                (v->view_offs % sizeof(float)) != 0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                q4p_ew_use_count(cgraph, v) != 1) {
            return -1;
        }
        const int64_t col = (int64_t) (v->view_offs / sizeof(float));
        if (col < 0 || col + n_keep > n_keep + n_t) {
            return -1;
        }
        return (int) col;
    };
    auto is_sink = [&](const ggml_tensor * t) {
        return !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && q4p_ew_use_count(cgraph, t) == 0;
    };

    int n_views = 0;
    m.n_win = 0;
    m.skip.push_back(m.concat_idx);
    std::vector<std::pair<const ggml_tensor *, int>> conts_sr;
    std::vector<std::pair<const ggml_tensor *, int>> conts_cpy;

    for (int j = m.concat_idx + 1; j < conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->view_src == concat) {
            if (window_view(n) < 0) {
                return false;
            }
            ++n_views;
            continue;
        }
        if (is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int col = (n->op == GGML_OP_CPY || n->op == GGML_OP_CONT) ? window_view(n->src[0]) : -1;
        if (n->op == GGML_OP_CONT && col >= 0 && n->ne[0] == n_keep && n->ne[1] == ch && n->ne[2] == n_s && n->ne[3] == 1) {
            if (n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    q4p_ew_use_count(cgraph, n) != 1) {
                return false;
            }
            conts_cpy.push_back({ n, col });
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_CPY && !conts_cpy.empty()) {
            auto it = std::find_if(conts_cpy.begin(), conts_cpy.end(),
                    [n](const auto & p) { return p.first == n->src[0]; });
            if (it != conts_cpy.end()) {
                const ggml_tensor * d = n->src[1];
                if (d == nullptr || d->type != GGML_TYPE_F32 || d->ne[0] != row_count || d->ne[1] != n_s ||
                        d->ne[2] != 1 || d->ne[3] != 1 || d->nb[0] != sizeof(float) ||
                        d->nb[1] < (size_t) row_count * sizeof(float) || (d->nb[1] % sizeof(float)) != 0 || !is_sink(n)) {
                    return false;
                }
                if (m.n_win == Q4P_EW_CONV_MAX_WIN) {
                    return false;
                }
                m.win[m.n_win++] = { d, nullptr, it->second };
                conts_cpy.erase(it);
                m.skip.push_back(j);
                continue;
            }
        }
        if (n->op == GGML_OP_CPY && col >= 0) {
            const ggml_tensor * d = n->src[1];
            if (d == nullptr || d->type != GGML_TYPE_F32 || d->ne[0] != row_count || d->ne[1] != n_s ||
                    d->ne[2] != 1 || d->ne[3] != 1 || d->nb[0] != sizeof(float) ||
                    d->nb[1] < (size_t) row_count * sizeof(float) || (d->nb[1] % sizeof(float)) != 0 || !is_sink(n)) {
                return false;
            }
            if (m.n_win == Q4P_EW_CONV_MAX_WIN) {
                return false;
            }
            m.win[m.n_win++] = { d, nullptr, col };
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_CONT && col >= 0 && n->ne[0] == row_count && n->ne[1] == n_s && n->ne[2] == 1 && n->ne[3] == 1) {
            if (n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    q4p_ew_use_count(cgraph, n) != 1) {
                return false;
            }
            conts_sr.push_back({ n, col });
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_SET_ROWS && !conts_sr.empty()) {
            auto it = std::find_if(conts_sr.begin(), conts_sr.end(),
                    [n](const auto & p) { return p.first == n->src[0]; });
            if (it != conts_sr.end()) {
                const ggml_tensor * a    = n->src[2];
                const ggml_tensor * rows = n->src[1];
                if (a == nullptr || rows == nullptr || a->type != GGML_TYPE_F32 || a->ne[0] != row_count ||
                        a->ne[1] < 1 || a->ne[2] != 1 || a->ne[3] != 1 || a->nb[0] != sizeof(float) ||
                        a->nb[1] < (size_t) row_count * sizeof(float) || (a->nb[1] % sizeof(float)) != 0 ||
                        rows->type != GGML_TYPE_I32 || rows->ne[0] != n_s || rows->ne[1] != 1 ||
                        rows->ne[2] != 1 || rows->ne[3] != 1 || rows->nb[0] != sizeof(int32_t) || !is_sink(n)) {
                    return false;
                }
                if (m.n_win == Q4P_EW_CONV_MAX_WIN) {
                    return false;
                }
                m.win[m.n_win++] = { a, rows, it->second };
                conts_sr.erase(it);
                m.skip.push_back(j);
                continue;
            }
        }
        m.between.push_back(j);
    }

    if (!conts_sr.empty() || !conts_cpy.empty()) {
        return false;
    }
    if (q4p_ew_use_count(cgraph, concat) != n_views + 1 || n_views != m.n_win) {
        return false;
    }

    // Check SILU and optional Q/K L2 norm tail.
    m.last_idx   = conv_idx;
    m.apply_silu = false;
    m.has_qk_norm = false;

    if (conv_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * n1 = cgraph->nodes[conv_idx + 1];
        if (n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SILU &&
                n1->src[0] == conv && n1->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(n1, conv) && ggml_is_contiguous(n1) &&
                !(conv->flags & GGML_TENSOR_FLAG_OUTPUT) && q4p_ew_use_count(cgraph, conv) == 1) {
            m.apply_silu = true;
            m.last_idx   = conv_idx + 1;

            if (conv_idx + 7 < cgraph->n_nodes && ch >= 384) {
                static const ggml_op tail_ops[6] = {
                    GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                    GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                };
                bool qk_ok = true;
                for (int k = 0; k < 6 && qk_ok; ++k) {
                    const ggml_tensor * t = cgraph->nodes[conv_idx + 2 + k];
                    if (t->op != tail_ops[k] || t->type != GGML_TYPE_F32 || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        qk_ok = false;
                        break;
                    }
                    if (k != 2 && k != 5 &&
                            ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || q4p_ew_use_count(cgraph, t) != 1)) {
                        qk_ok = false;
                        break;
                    }
                }
                const int64_t heads = qk_ok ? cgraph->nodes[conv_idx + 2]->ne[1] : 0;
                if (qk_ok && (heads < 1 || heads > ch / 256 || 256 * heads >= ch)) {
                    qk_ok = false;
                }
                float eps0 = 0.0f;
                float fac0 = 0.0f;
                for (int j = 0; j < 2 && qk_ok; ++j) {
                    const ggml_tensor * vw = cgraph->nodes[conv_idx + 2 + 3 * j];
                    const ggml_tensor * nm = cgraph->nodes[conv_idx + 3 + 3 * j];
                    const ggml_tensor * sc = cgraph->nodes[conv_idx + 4 + 3 * j];
                    if (vw->src[0] != n1 || vw->view_src != n1 || vw->view_offs != (size_t) j * 128 * (size_t) heads * sizeof(float) ||
                            vw->ne[0] != 128 || vw->ne[1] != heads || vw->ne[2] != n_t || vw->ne[3] != n_s ||
                            vw->nb[0] != sizeof(float) || vw->nb[1] != 128 * sizeof(float) ||
                            vw->nb[2] != (size_t) ch * sizeof(float) || vw->nb[3] != (size_t) ch * (size_t) n_t * sizeof(float) ||
                            nm->src[0] != vw || nm->view_src != nullptr || sc->src[0] != nm ||
                            !ggml_are_same_shape(nm, vw) || !ggml_are_same_shape(sc, vw) || !ggml_is_contiguous(sc)) {
                        qk_ok = false;
                        break;
                    }
                    const float e   = ggml_get_op_params_f32(nm, 0);
                    const float fac = ggml_get_op_params_f32(sc, 0);
                    const float bi  = ggml_get_op_params_f32(sc, 1);
                    if (!std::isfinite(e) || e < 0.0f || !std::isfinite(fac) || bi != 0.0f ||
                            (j == 1 && (e != eps0 || fac != fac0))) {
                        qk_ok = false;
                        break;
                    }
                    eps0 = e;
                    fac0 = fac;
                }
                if (qk_ok) {
                    m.has_qk_norm = true;
                    m.heads       = (int) heads;
                    m.eps         = eps0;
                    m.factor      = fac0;
                    m.last_idx    = conv_idx + 7;
                }
            }
        }
    }

    // Optional direct read of conv_states_all (skip GET_ROWS) for n_s == 1.
    const ggml_tensor * G = q4p_ew_find_direct_conv_state(cgraph, keep, ch, n_s);
    if (G != nullptr) {
        int gi = -1;
        for (int j = m.concat_idx - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == G) {
                gi = j;
                break;
            }
        }
        if (gi >= 0) {
            m.get_rows_idx = gi;
            m.state_cache  = G->src[0];
            m.state_rows   = G->src[1];
        }
    }

    m.concat = concat;
    return true;
}

void ggml_cuda_q4p_ew_conv_plan_build(
        ggml_backend_cuda_context *  cuda_ctx,
        const ggml_cgraph *          cgraph,
        ggml_cuda_q4p_ew_conv_plan & plan,
        const std::vector<uint8_t> & gdn_state_skip,
        const std::vector<uint8_t> & gdn_direct_skip,
        const std::vector<uint8_t> * external_skip,
        q4p_ew_tensor_pred_t         is_view_or_noop,
        q4p_ew_tensor_local_t        is_local) {
    plan = {};
    const int mode = q4p_ew_raw_mode();
    if (mode == 0 || cuda_ctx == nullptr || cgraph == nullptr || cgraph->n_nodes <= 0) {
        return;
    }
    static const bool disable_fusion = std::getenv("GGML_CUDA_DISABLE_FUSION") != nullptr &&
            std::atoi(std::getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    if (disable_fusion) {
        return;
    }

    const auto is_ext_skipped = [&](int idx) -> bool {
        if (!gdn_state_skip.empty() && gdn_state_skip[idx]) { return true; }
        if (!gdn_direct_skip.empty() && gdn_direct_skip[idx]) { return true; }
        if (external_skip != nullptr && !external_skip->empty() && (*external_skip)[idx]) { return true; }
        if (!plan.conv_owned.empty() && plan.conv_owned[idx]) { return true; }
        return false;
    };

    q4p_ew_conv_match m;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV || cgraph->nodes[i]->ne[1] > Q4P_EW_MAX_T || is_ext_skipped(i)) {
            continue;
        }
        if (!q4p_ew_match_conv_structural(cgraph, i, m, is_view_or_noop)) {
            continue;
        }

        // Check skip-set conflicts on concat, windows, and conv..last_idx.
        bool conflict = false;
        for (int j : m.skip) {
            if (is_ext_skipped(j)) { conflict = true; break; }
        }
        for (int j = i; !conflict && j <= m.last_idx; ++j) {
            if (is_ext_skipped(j)) { conflict = true; break; }
        }
        if (conflict) {
            continue;
        }

        const ggml_tensor * conv   = cgraph->nodes[i];
        const ggml_tensor * keep   = m.concat->src[0];
        const ggml_tensor * xnew   = m.concat->src[1];
        const ggml_tensor * weight = conv->src[1];
        const ggml_tensor * mixed  = m.apply_silu ? cgraph->nodes[i + 1] : conv;
        const ggml_tensor * q_out  = m.has_qk_norm ? cgraph->nodes[i + 4] : nullptr;
        const ggml_tensor * k_out  = m.has_qk_norm ? cgraph->nodes[i + 7] : nullptr;

        // Device locality check.
        if (!q4p_ew_tensor_local(*cuda_ctx, keep, is_local) || !q4p_ew_tensor_local(*cuda_ctx, xnew, is_local) ||
                !q4p_ew_tensor_local(*cuda_ctx, weight, is_local) || !q4p_ew_tensor_local(*cuda_ctx, mixed, is_local) ||
                (q_out != nullptr && !q4p_ew_tensor_local(*cuda_ctx, q_out, is_local)) ||
                (k_out != nullptr && !q4p_ew_tensor_local(*cuda_ctx, k_out, is_local))) {
            continue;
        }
        bool win_local_ok = true;
        for (int k = 0; k < m.n_win; ++k) {
            if (!q4p_ew_tensor_local(*cuda_ctx, m.win[k].dst, is_local) ||
                    (m.win[k].rows != nullptr && !q4p_ew_tensor_local(*cuda_ctx, m.win[k].rows, is_local))) {
                win_local_ok = false;
                break;
            }
        }
        if (!win_local_ok) {
            continue;
        }

        // Validate direct_state safety (gracefully fall back to direct_state = false if any check fails).
        bool use_direct = m.get_rows_idx >= 0 && !is_ext_skipped(m.get_rows_idx) &&
                q4p_ew_tensor_local(*cuda_ctx, m.state_cache, is_local) &&
                q4p_ew_tensor_local(*cuda_ctx, m.state_rows, is_local);
        if (use_direct) {
            // No computed non-empty node between G and conv (outside m.skip) may write state_cache or state_rows.
            for (int j = m.get_rows_idx + 1; j < i && use_direct; ++j) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(n)) {
                    continue;
                }
                if (std::find(m.skip.begin(), m.skip.end(), j) != m.skip.end()) {
                    continue;
                }
                if (n->data == nullptr || q4p_ew_overlap(n, m.state_cache) || q4p_ew_overlap(n, m.state_rows)) {
                    use_direct = false;
                }
            }
            // Any window overlapping state_cache must be row-aligned with state_cache (so channel c only overwrites channel c).
            for (int k = 0; k < m.n_win && use_direct; ++k) {
                if (q4p_ew_overlap(m.win[k].dst, m.state_rows)) {
                    use_direct = false;
                    break;
                }
                if (q4p_ew_overlap(m.win[k].dst, m.state_cache)) {
                    const uintptr_t w0 = (uintptr_t) m.win[k].dst->data;
                    const uintptr_t s0 = (uintptr_t) m.state_cache->data;
                    if (w0 < s0 || ((w0 - s0) % m.state_cache->nb[1]) != 0 ||
                            m.win[k].dst->nb[1] != m.state_cache->nb[1]) {
                        use_direct = false;
                    }
                }
            }
            if (use_direct && (q4p_ew_overlap(mixed, m.state_cache) || q4p_ew_overlap(mixed, m.state_rows) ||
                    (q_out && (q4p_ew_overlap(q_out, m.state_cache) || q4p_ew_overlap(q_out, m.state_rows))) ||
                    (k_out && (q4p_ew_overlap(k_out, m.state_cache) || q4p_ew_overlap(k_out, m.state_rows))))) {
                use_direct = false;
            }
        }

        // Standard read/write/output/between pointer overlap checks (using exact strided spans).
        std::vector<const ggml_tensor *> reads  = { xnew, weight };
        // The state read from its own cells, two or more sequences: the one window lies exactly on it. Every thread reads its channel before it
        // writes it, and the write covers the same bytes, so the checks against the writes below cover the state too.
        const bool in_place = !use_direct && m.n_win == 1 && m.win[0].rows == nullptr && m.win[0].dst->data == keep->data &&
                keep->nb[1] == 3 * sizeof(float) && keep->nb[2] == m.win[0].dst->nb[1];
        if (use_direct) {
            reads.push_back(m.state_rows);
        } else if (!in_place) {
            reads.push_back(keep);
        }
        std::vector<const ggml_tensor *> writes;
        for (int k = 0; k < m.n_win; ++k) {
            writes.push_back(m.win[k].dst);
            if (m.win[k].rows != nullptr) {
                reads.push_back(m.win[k].rows);
            }
        }

        bool mem_ok = true;
        for (const ggml_tensor * r : reads) {
            if (q4p_ew_any_overlap(r, writes)) { mem_ok = false; break; }
        }
        // Windows may share an exact address for n_s == 1 (later window wins in graph order), but must not partially overlap.
        for (int a = 0; a < m.n_win && mem_ok; ++a) {
            for (int b = 0; b < a && mem_ok; ++b) {
                if (q4p_ew_overlap(m.win[a].dst, m.win[b].dst) &&
                        (conv->ne[2] != 1 || m.win[a].dst->data != m.win[b].dst->data ||
                         m.win[a].dst->nb[1] != m.win[b].dst->nb[1])) {
                    mem_ok = false;
                }
            }
        }
        // Outputs (mixed, q_out, k_out) must not overlap reads, writes, or each other.
        std::vector<const ggml_tensor *> outs = { mixed };
        if (q_out) { outs.push_back(q_out); }
        if (k_out) { outs.push_back(k_out); }
        for (size_t oi = 0; oi < outs.size() && mem_ok; ++oi) {
            if (q4p_ew_any_overlap(outs[oi], reads) || q4p_ew_any_overlap(outs[oi], writes)) {
                mem_ok = false;
                break;
            }
            for (size_t oj = 0; oj < oi && mem_ok; ++oj) {
                if (q4p_ew_overlap(outs[oi], outs[oj])) {
                    mem_ok = false;
                }
            }
        }
        // Intervening nodes between concat and conv must not write reads/writes or read writes.
        for (int j : m.between) {
            if (!mem_ok) { break; }
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_is_empty(n)) { continue; }
            if (n->data == nullptr || q4p_ew_any_overlap(n, reads) || q4p_ew_any_overlap(n, writes) ||
                    (use_direct && q4p_ew_overlap(n, m.state_cache))) {
                mem_ok = false;
                break;
            }
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (n->src[si] != nullptr && !ggml_is_empty(n->src[si]) &&
                        (n->src[si]->data == nullptr || q4p_ew_any_overlap(n->src[si], writes))) {
                    mem_ok = false;
                    break;
                }
            }
        }
        if (!mem_ok) {
            continue;
        }

        // Populate plan entry.
        if (plan.conv_owned.empty()) {
            plan.conv_owned.assign(cgraph->n_nodes, 0);
            plan.skip.assign(cgraph->n_nodes, 0);
            plan.launch_at.assign(cgraph->n_nodes, -1);
            plan.check_pre_at.assign(cgraph->n_nodes, -1);
        }

        q4p_ew_conv_entry e;
        e.direct_state = use_direct;
        e.apply_silu   = m.apply_silu;
        e.has_qk_norm  = m.has_qk_norm;
        if (use_direct) {
            e.state_ptr  = (const float *) m.state_cache->data;
            e.state_rows = (const int32_t *) m.state_rows->data;
            e.state_nb1  = (int64_t) m.state_cache->nb[1];
            e.state_nb2  = 0;
        } else {
            e.state_ptr  = (const float *) keep->data;
            e.state_rows = nullptr;
            e.state_nb1  = (int64_t) keep->nb[1];
            e.state_nb2  = (int64_t) keep->nb[2];
        }
        e.x_ptr      = (const float *) xnew->data;
        e.x_nb0      = (int64_t) xnew->nb[0];
        e.x_nb1      = (int64_t) xnew->nb[1];
        e.x_nb2      = (int64_t) xnew->nb[2];
        e.w_ptr      = (const float *) weight->data;
        e.w_nb1      = (int) weight->nb[1];
        e.mixed_ptr  = (float *) mixed->data;
        e.q_ptr      = q_out ? (float *) q_out->data : nullptr;
        e.k_ptr      = k_out ? (float *) k_out->data : nullptr;
        e.channels   = (int) conv->ne[0];
        e.n_t        = (int) conv->ne[1];
        e.n_s        = (int) conv->ne[2];
        e.heads      = m.heads;
        e.eps        = m.eps;
        e.factor     = m.factor;
        e.n_win      = m.n_win;
        for (int k = 0; k < m.n_win; ++k) {
            e.win[k].dst        = (float *) m.win[k].dst->data;
            e.win[k].rows       = m.win[k].rows ? (const int32_t *) m.win[k].rows->data : nullptr;
            e.win[k].row_stride = (int64_t) (m.win[k].dst->nb[1] / sizeof(float));
            e.win[k].s_idx      = m.win[k].s_idx;
        }
        e.concat_idx = m.concat_idx;
        e.last_idx   = m.last_idx;
        // In check mode, verify windows when n_s == 1 and windows target distinct destinations.
        bool distinct_wins = (e.n_s == 1);
        for (int a = 0; a < m.n_win && distinct_wins; ++a) {
            for (int b = 0; b < a; ++b) {
                if (m.win[a].dst->data == m.win[b].dst->data) {
                    distinct_wins = false;
                    break;
                }
            }
        }
        e.check_wins_ok = distinct_wins;

        const int entry_idx = (int) plan.entries.size();
        plan.entries.push_back(std::move(e));

        // Mark conv_owned so legacy conv_ring_plan does not claim this SSM_CONV or its nodes.
        plan.conv_owned[i] = 1;
        for (int j : m.skip) {
            plan.conv_owned[j] = 1;
        }
        if (use_direct) {
            plan.conv_owned[m.get_rows_idx] = 1;
        }

        if (mode == 1) {
            plan.active = true;
            plan.launch_at[i] = entry_idx;
            for (int j : m.skip) {
                plan.skip[j] = 1;
            }
            if (use_direct) {
                plan.skip[m.get_rows_idx] = 1;
            }
            for (int j = i + 1; j <= m.last_idx; ++j) {
                plan.skip[j] = 1;
            }
        } else {
            // mode == 2 (check): do not skip unfused nodes; run fused snapshot before concat_idx,
            // then compare outputs bit-for-bit after last_idx completes.
            plan.has_checks = true;
            plan.check_pre_at[m.concat_idx] = entry_idx;
        }

        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[Q4P-EW] GDN conv-ring+norm active (mode=%s, direct_state=%d, strided_x=%d, windows=%d, qk_norm=%d, ch=%d, T=%d)\n",
                    mode == 2 ? "check" : "on", use_direct ? 1 : 0, m.strided_x ? 1 : 0,
                    m.n_win, m.has_qk_norm ? 1 : 0, (int) conv->ne[0], (int) conv->ne[1]);
        }
    }
}

static q4p_ew_conv_kargs q4p_ew_make_conv_kargs(const q4p_ew_conv_entry & e) {
    q4p_ew_conv_kargs ka = {};
    ka.state_ptr  = e.state_ptr;
    ka.state_rows = e.state_rows;
    ka.state_nb1  = e.state_nb1;
    ka.state_nb2  = e.state_nb2;
    ka.x_ptr      = e.x_ptr;
    ka.x_nb0      = e.x_nb0;
    ka.x_nb1      = e.x_nb1;
    ka.x_nb2      = e.x_nb2;
    ka.w_ptr      = e.w_ptr;
    ka.w_nb1      = e.w_nb1;
    ka.mixed_ptr  = e.mixed_ptr;
    ka.q_ptr      = e.q_ptr;
    ka.k_ptr      = e.k_ptr;
    ka.channels   = e.channels;
    ka.heads      = e.heads;
    ka.eps        = e.eps;
    ka.factor     = e.factor;
    ka.bias_zero  = 0.0f;
    ka.n_win      = e.n_win;
    for (int k = 0; k < e.n_win; ++k) {
        ka.win[k] = e.win[k];
    }
    return ka;
}

void ggml_cuda_q4p_ew_conv_execute(
        ggml_backend_cuda_context &        ctx,
        const ggml_cuda_q4p_ew_conv_plan & plan,
        int                                entry_idx) {
    const q4p_ew_conv_entry & e = plan.entries[entry_idx];
    const q4p_ew_conv_kargs ka = q4p_ew_make_conv_kargs(e);
    q4p_ew_conv_dispatch(ka, e.direct_state, e.apply_silu, e.has_qk_norm, e.n_t, e.n_s, ctx.stream());
    if (ggml_cuda_prefill_any_on()) {
        if (e.mixed_ptr) {
            const size_t mixed_bytes = (size_t) e.channels * (size_t) e.n_t * (size_t) e.n_s * sizeof(float);
            ggml_cuda_prefill_invalidate_ptr(ctx, e.mixed_ptr, mixed_bytes);
        }
        if (e.has_qk_norm) {
            const size_t qk_bytes = (size_t) 128 * (size_t) e.heads * (size_t) e.n_t * (size_t) e.n_s * sizeof(float);
            if (e.q_ptr) { ggml_cuda_prefill_invalidate_ptr(ctx, e.q_ptr, qk_bytes); }
            if (e.k_ptr) { ggml_cuda_prefill_invalidate_ptr(ctx, e.k_ptr, qk_bytes); }
        }
        for (int k = 0; k < e.n_win; ++k) {
            if (ka.win[k].dst) {
                const size_t win_bytes = (size_t) 3 * (size_t) e.channels * (size_t) e.n_s * sizeof(float);
                ggml_cuda_prefill_invalidate_ptr(ctx, ka.win[k].dst, win_bytes);
            }
        }
    }
    g_q4p_ew_conv_count.fetch_add(1, std::memory_order_relaxed);
}

static ggml_cuda_q4p_ew_check_mem q4p_ew_check_alloc(const size_t n) {
    void * p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n*sizeof(float)));
    return ggml_cuda_q4p_ew_check_mem((float *) p);
}

void ggml_cuda_q4p_ew_conv_check_pre(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_q4p_ew_conv_plan & plan,
        int                          entry_idx) {
    q4p_ew_conv_entry & e = plan.entries[entry_idx];
    q4p_ew_conv_kargs ka = q4p_ew_make_conv_kargs(e);

    const size_t n_mixed = (size_t) e.channels * (size_t) e.n_t * (size_t) e.n_s;
    e.chk_mixed = q4p_ew_check_alloc(n_mixed);
    ka.mixed_ptr = e.chk_mixed.get();

    if (e.has_qk_norm) {
        const size_t n_qk = (size_t) 128 * (size_t) e.heads * (size_t) e.n_t * (size_t) e.n_s;
        e.chk_q = q4p_ew_check_alloc(n_qk);
        e.chk_k = q4p_ew_check_alloc(n_qk);
        ka.q_ptr = e.chk_q.get();
        ka.k_ptr = e.chk_k.get();
    }

    const size_t n_win_elems = (size_t) 3 * (size_t) e.channels * (size_t) e.n_s;
    for (int k = 0; k < e.n_win; ++k) {
        e.chk_win[k] = q4p_ew_check_alloc(n_win_elems);
        ka.win[k].dst        = e.chk_win[k].get();
        ka.win[k].rows       = nullptr;
        ka.win[k].row_stride = (int64_t) 3 * e.channels;
    }

    q4p_ew_conv_dispatch(ka, e.direct_state, e.apply_silu, e.has_qk_norm, e.n_t, e.n_s, ctx.stream());
    e.check_started = true;
}

void ggml_cuda_q4p_ew_conv_check_ready(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_q4p_ew_conv_plan & plan,
        int                          done_idx) {
    cudaStream_t stream = ctx.stream();
    for (q4p_ew_conv_entry & e : plan.entries) {
        if (!e.check_started || e.check_done || done_idx < e.last_idx) {
            continue;
        }
        const int64_t n_mixed = (int64_t) e.channels * e.n_t * e.n_s;
        q4p_ew_launch_bits_check_u32(e.chk_mixed.get(), e.mixed_ptr, n_mixed, stream);
        if (e.has_qk_norm) {
            const int64_t n_qk = (int64_t) 128 * e.heads * e.n_t * e.n_s;
            q4p_ew_launch_bits_check_u32(e.chk_q.get(), e.q_ptr, n_qk, stream);
            q4p_ew_launch_bits_check_u32(e.chk_k.get(), e.k_ptr, n_qk, stream);
        }
        if (e.check_wins_ok) {
            const int64_t n_w = (int64_t) 3 * e.channels;
            for (int k = 0; k < e.n_win; ++k) {
                if (e.win[k].rows == nullptr) {
                    q4p_ew_launch_bits_check_u32(e.chk_win[k].get(), e.win[k].dst, n_w, stream);
                } else {
                    const unsigned blocks = (unsigned) ((n_w + 255) / 256);
                    k_q4p_ew_bits_check_u32_indexed<<<blocks, 256, 0, stream>>>(
                            (const uint32_t *) e.chk_win[k].get(), (const uint32_t *) e.win[k].dst,
                            e.win[k].rows, e.win[k].row_stride, n_w);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        }
        // Free the outputs at once, so that check runs over many layers stay lean
        CUDA_CHECK(cudaStreamSynchronize(stream));
        e.chk_mixed.reset();
        e.chk_q.reset();
        e.chk_k.reset();
        for (int k = 0; k < e.n_win; ++k) {
            e.chk_win[k].reset();
        }
        e.check_done = true;
        g_q4p_ew_conv_count.fetch_add(1, std::memory_order_relaxed);
    }
}

// ============================================================================
// Sub-lever B1 (Q4P-EW-QSAS-IDX): Fused QSA Selection Index Construction
// ============================================================================

template <bool READ_CAT>
static __global__ void __launch_bounds__(256, 4) k_q4p_qsa_sel_idx(
        const int32_t * __restrict__ pool_idxs,   // [kpool, n_pool], row stride pool_s1 (unused if READ_CAT)
        const int32_t * __restrict__ top_k,       // [n_top_pool, T], contiguous
        const float *   __restrict__ score,       // [n_pool, T], row stride score_s1
        const int32_t * __restrict__ tail_idxs,   // [n_tail, T], row stride tail_s1
        const int32_t * __restrict__ sel_idx_cat, // [n_sel, T], contiguous (used only if READ_CAT)
        int32_t *       __restrict__ dst,         // [n_sel, T], contiguous
        const int64_t                kpool,
        const int64_t                n_top_pool,
        const int64_t                n_tail,
        const int64_t                n_sel,
        const int64_t                pool_s1,
        const int64_t                score_s1,
        const int64_t                tail_s1,
        const float                  n_kv_f,
        const float                  n_kv_m1_f,
        const uint3                  n_sel_fd,
        const uint3                  kpool_fd,
        const int64_t                total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }

    int64_t t, s;
    if (total <= (int64_t) INT32_MAX) {
        const uint2 dm = fast_div_modulo((uint32_t) i, n_sel_fd);
        t = (int64_t) dm.x;
        s = (int64_t) dm.y;
    } else {
        t = i / n_sel;
        s = i - t * n_sel;
    }

    const int64_t pool_total = kpool * n_top_pool;
    float raw_f;
    float live_v;

    if (s < pool_total) {
        const uint2 pm = fast_div_modulo((uint32_t) s, kpool_fd);
        const int64_t p = (int64_t) pm.x;
        const int64_t m = (int64_t) pm.y;
        const int32_t tk = top_k[t * n_top_pool + p];
        if constexpr (READ_CAT) {
            raw_f = (float) sel_idx_cat[i];
        } else {
            raw_f = (float) pool_idxs[(int64_t) tk * pool_s1 + m];
        }
        const float sc = score[t * score_s1 + (int64_t) tk];
        const float sb = 1.0f * sc + 1.0f;
        live_v = fminf(fmaxf(sb, 0.0f), 1.0f);
    } else {
        const int64_t j = s - pool_total;
        const int32_t tail_val = tail_idxs[t * tail_s1 + j];
        const float tail_f = (float) tail_val;
        if constexpr (READ_CAT) {
            raw_f = (float) sel_idx_cat[i];
        } else {
            raw_f = tail_f;
        }
        const float sb = -1.0f * tail_f + n_kv_f;
        live_v = fminf(fmaxf(sb, 0.0f), 1.0f);
    }

    // Exact cumsum(fill(1.0f)) -> (float)(s + 1) for n_sel <= 2^24, then scale_bias(1.0f, n_kv - 1).
    float dump_v = 1.0f * (float) (s + 1) + n_kv_m1_f;
    asm volatile("" : "+f"(raw_f), "+f"(live_v), "+f"(dump_v));
    float diff = raw_f - dump_v;
    asm volatile("" : "+f"(diff));
    float prod = diff * live_v;
    asm volatile("" : "+f"(prod));
    float res_f = prod + dump_v;
    asm volatile("" : "+f"(res_f));

    dst[i] = (int32_t) res_f;
    GGML_UNUSED(n_tail);
}

struct q4p_ew_qsa_idx_match {
    bool                read_cat    = false; // false = 21-node (full), true = 18-node (tail only)
    int                 n_nodes     = 0;
    const ggml_tensor * pool_idxs   = nullptr;
    const ggml_tensor * top_k       = nullptr;
    const ggml_tensor * score       = nullptr;
    const ggml_tensor * tail_idxs   = nullptr;
    const ggml_tensor * sel_idx_cat = nullptr;
    ggml_tensor *       dst         = nullptr;
    int64_t             kpool       = 0;
    int64_t             n_top_pool  = 0;
    int64_t             n_tail      = 0;
    int64_t             n_sel       = 0;
    int64_t             n_tokens    = 0;
    float               n_kv_f      = 0.0f;
    float               n_kv_m1_f   = 0.0f;
};

static bool q4p_ew_match_qsa_idx_structural(const ggml_cgraph * cgraph, int i, q4p_ew_qsa_idx_match & m, bool for_alloc_deps = false) {
    m = {};
    if (i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    bool read_cat = false;
    int base = i;
    if (first->op == GGML_OP_GET_ROWS) {
        if (i + 21 > cgraph->n_nodes) {
            return false;
        }
        read_cat = false;
        base = i;
    } else if (first->op == GGML_OP_CPY && first->type == GGML_TYPE_F32 && first->src[1] == first) {
        if (i + 18 > cgraph->n_nodes) {
            return false;
        }
        read_cat = true;
        base = i - 3;
    } else {
        return false;
    }

    // Decode T = 1..Q4P_EW_MAX_T requires GGML_CUDA_Q4P_EW!=0 (or for_alloc_deps with PF_QSA_SEL_FUSE to keep
    // graph dep topology identical between reserved prefill and decode); prefill T > 8 requires PF_QSA_SEL_FUSE!=0.
    const int64_t nt0 = cgraph->nodes[base + 3]->ne[1];
    const bool allow_dec = (q4p_ew_raw_mode() != 0 || (for_alloc_deps && q4p_ew_pf_qsa_sel_enabled())) && nt0 >= 1 && nt0 <= Q4P_EW_MAX_T;
    const bool allow_pf  = q4p_ew_pf_qsa_sel_enabled() && nt0 > Q4P_EW_MAX_T && nt0 <= 8192;
    if (!allow_dec && !allow_pf) {
        return false;
    }

    // Verify op sequence of the 18-node core [base+3 .. base+20] (plus [base+0 .. base+2] if !read_cat).
    static const ggml_op core_ops[18] = {
        GGML_OP_CPY,      // +3  idx_f_0 = cast(sel_idx_cat, F32)
        GGML_OP_RESHAPE,  // +4  score_3d
        GGML_OP_GET_ROWS, // +5  top_score
        GGML_OP_SCALE,    // +6  lp_sb
        GGML_OP_CLAMP,    // +7  lp_cl
        GGML_OP_REPEAT,   // +8  lp_rep
        GGML_OP_RESHAPE,  // +9  live_pool
        GGML_OP_CPY,      // +10 lt_f = cast(tail_idxs, F32)
        GGML_OP_SCALE,    // +11 lt_sb
        GGML_OP_CLAMP,    // +12 live_tail
        GGML_OP_CONCAT,   // +13 live
        GGML_OP_FILL,     // +14 dump_1
        GGML_OP_CUMSUM,   // +15 dump_cs
        GGML_OP_SCALE,    // +16 dump
        GGML_OP_SUB,      // +17 diff
        GGML_OP_MUL,      // +18 prod
        GGML_OP_ADD,      // +19 idx_f
        GGML_OP_CPY,      // +20 sel_idx_final = cast(idx_f, I32)
    };

    if (!read_cat) {
        if (cgraph->nodes[base + 0]->op != GGML_OP_GET_ROWS ||
                cgraph->nodes[base + 1]->op != GGML_OP_RESHAPE ||
                cgraph->nodes[base + 2]->op != GGML_OP_CONCAT) {
            return false;
        }
    }
    for (int k = 0; k < 18; ++k) {
        if (cgraph->nodes[base + 3 + k]->op != core_ops[k]) {
            return false;
        }
    }

    const ggml_tensor * idx_f_0       = cgraph->nodes[base + 3];
    const ggml_tensor * score_3d      = cgraph->nodes[base + 4];
    const ggml_tensor * top_score     = cgraph->nodes[base + 5];
    const ggml_tensor * lp_sb         = cgraph->nodes[base + 6];
    const ggml_tensor * lp_cl         = cgraph->nodes[base + 7];
    const ggml_tensor * lp_rep        = cgraph->nodes[base + 8];
    const ggml_tensor * live_pool     = cgraph->nodes[base + 9];
    const ggml_tensor * lt_f          = cgraph->nodes[base + 10];
    const ggml_tensor * lt_sb         = cgraph->nodes[base + 11];
    const ggml_tensor * live_tail     = cgraph->nodes[base + 12];
    const ggml_tensor * live          = cgraph->nodes[base + 13];
    const ggml_tensor * dump_1        = cgraph->nodes[base + 14];
    const ggml_tensor * dump_cs       = cgraph->nodes[base + 15];
    const ggml_tensor * dump          = cgraph->nodes[base + 16];
    const ggml_tensor * diff          = cgraph->nodes[base + 17];
    const ggml_tensor * prod          = cgraph->nodes[base + 18];
    const ggml_tensor * idx_f         = cgraph->nodes[base + 19];
    ggml_tensor *       sel_idx_final = cgraph->nodes[base + 20];

    // Check types and self-referencing ggml_cast nodes.
    if (idx_f_0->type != GGML_TYPE_F32 || idx_f_0->src[1] != idx_f_0 ||
            score_3d->type != GGML_TYPE_F32 || top_score->type != GGML_TYPE_F32 ||
            lp_sb->type != GGML_TYPE_F32 || lp_cl->type != GGML_TYPE_F32 ||
            lp_rep->type != GGML_TYPE_F32 || live_pool->type != GGML_TYPE_F32 ||
            lt_f->type != GGML_TYPE_F32 || lt_f->src[1] != lt_f ||
            lt_sb->type != GGML_TYPE_F32 || live_tail->type != GGML_TYPE_F32 ||
            live->type != GGML_TYPE_F32 || dump_1->type != GGML_TYPE_F32 ||
            dump_cs->type != GGML_TYPE_F32 || dump->type != GGML_TYPE_F32 ||
            diff->type != GGML_TYPE_F32 || prod->type != GGML_TYPE_F32 ||
            idx_f->type != GGML_TYPE_F32 || sel_idx_final->type != GGML_TYPE_I32 ||
            sel_idx_final->src[1] != sel_idx_final) {
        return false;
    }

    const ggml_tensor * sel_idx_cat = idx_f_0->src[0];
    const ggml_tensor * score       = score_3d->src[0];
    const ggml_tensor * top_k       = top_score->src[1];
    const ggml_tensor * tail_idxs   = lt_f->src[0];
    if (sel_idx_cat == nullptr || score == nullptr || top_k == nullptr || tail_idxs == nullptr) {
        return false;
    }

    // Verify internal dataflow edges of the core 18 nodes.
    if (top_score->src[0] != score_3d || lp_sb->src[0] != top_score || lp_cl->src[0] != lp_sb ||
            lp_rep->src[0] != lp_cl || live_pool->src[0] != lp_rep ||
            lt_sb->src[0] != lt_f || live_tail->src[0] != lt_sb ||
            live->src[0] != live_pool || live->src[1] != live_tail || ggml_get_op_params_i32(live, 0) != 0 ||
            dump_1->src[0] != live || dump_cs->src[0] != dump_1 || dump->src[0] != dump_cs ||
            diff->src[0] != idx_f_0 || diff->src[1] != dump ||
            !((prod->src[0] == diff && prod->src[1] == live) || (prod->src[0] == live && prod->src[1] == diff)) ||
            !((idx_f->src[0] == prod && idx_f->src[1] == dump) || (idx_f->src[0] == dump && idx_f->src[1] == prod)) ||
            sel_idx_final->src[0] != idx_f) {
        return false;
    }

    // Verify scalar op parameters.
    if (ggml_get_op_params_f32(lp_sb, 0) != 1.0f || ggml_get_op_params_f32(lp_sb, 1) != 1.0f ||
            ggml_get_op_params_f32(lp_cl, 0) != 0.0f || ggml_get_op_params_f32(lp_cl, 1) != 1.0f ||
            ggml_get_op_params_f32(lt_sb, 0) != -1.0f ||
            ggml_get_op_params_f32(live_tail, 0) != 0.0f || ggml_get_op_params_f32(live_tail, 1) != 1.0f ||
            ggml_get_op_params_f32(dump_1, 0) != 1.0f || dump_1->view_src != nullptr ||
            ggml_get_op_params_f32(dump, 0) != 1.0f) {
        return false;
    }

    const float n_kv_f    = ggml_get_op_params_f32(lt_sb, 1);
    const float n_kv_m1_f = ggml_get_op_params_f32(dump, 1);
    if (!std::isfinite(n_kv_f) || n_kv_f < 1.0f || n_kv_f > 16777216.0f || std::floor(n_kv_f) != n_kv_f) {
        return false;
    }
    const int64_t n_kv = (int64_t) n_kv_f;
    if (n_kv_m1_f != (float) (n_kv - 1)) {
        return false;
    }

    // Verify shapes and strides.
    const int64_t kpool      = lp_rep->ne[0];
    const int64_t n_top_pool = lp_rep->ne[1];
    const int64_t n_tokens   = lp_rep->ne[2];
    const int64_t n_pool     = score_3d->ne[1];
    const int64_t n_tail     = tail_idxs->ne[0];
    const int64_t n_sel      = kpool * n_top_pool + n_tail;

    if (kpool < 1 || kpool > (int64_t) INT32_MAX || n_top_pool < 1 || n_tokens < 1 ||
            n_pool < 1 || n_tail < 1 ||
            n_sel < 1 || n_sel > 16777216 || lp_rep->ne[3] != 1) {
        return false;
    }
    if (n_tokens <= Q4P_EW_MAX_T) {
        if (q4p_ew_raw_mode() == 0 && !(for_alloc_deps && q4p_ew_pf_qsa_sel_enabled())) {
            return false;
        }
    } else if (!q4p_ew_pf_qsa_full_ok(n_pool, n_tokens, n_sel)) {
        return false;
    }
    if (score->type != GGML_TYPE_F32 || score->ne[0] != n_pool || score->ne[1] != n_tokens ||
            score->ne[2] != 1 || score->ne[3] != 1 || score->nb[0] != sizeof(float) ||
            (score->nb[1] % sizeof(float)) != 0 || !ggml_is_contiguous(score)) {
        return false;
    }
    if (score_3d->ne[0] != 1 || score_3d->ne[1] != n_pool || score_3d->ne[2] != n_tokens || score_3d->ne[3] != 1) {
        return false;
    }
    if (top_k->type != GGML_TYPE_I32 || top_k->ne[0] != n_top_pool || top_k->ne[1] != n_tokens ||
            top_k->ne[2] != 1 || top_k->ne[3] != 1 || !ggml_is_contiguous(top_k)) {
        return false;
    }
    if (top_score->ne[0] != 1 || top_score->ne[1] != n_top_pool || top_score->ne[2] != n_tokens || top_score->ne[3] != 1 ||
            live_pool->ne[0] != kpool * n_top_pool || live_pool->ne[1] != n_tokens || live_pool->ne[2] != 1 || live_pool->ne[3] != 1) {
        return false;
    }
    if (tail_idxs->type != GGML_TYPE_I32 || tail_idxs->ne[1] != n_tokens || tail_idxs->ne[2] != 1 || tail_idxs->ne[3] != 1 ||
            tail_idxs->nb[0] != sizeof(int32_t) || (tail_idxs->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (sel_idx_cat->type != GGML_TYPE_I32 || sel_idx_cat->ne[0] != n_sel || sel_idx_cat->ne[1] != n_tokens ||
            sel_idx_cat->ne[2] != 1 || sel_idx_cat->ne[3] != 1 || !ggml_is_contiguous(sel_idx_cat)) {
        return false;
    }
    if (live->ne[0] != n_sel || live->ne[1] != n_tokens || live->ne[2] != 1 || live->ne[3] != 1 ||
            sel_idx_final->ne[0] != n_sel || sel_idx_final->ne[1] != n_tokens ||
            sel_idx_final->ne[2] != 1 || sel_idx_final->ne[3] != 1 || !ggml_is_contiguous(sel_idx_final)) {
        return false;
    }

    const ggml_tensor * pool_idxs = nullptr;
    if (!read_cat) {
        const ggml_tensor * gr  = cgraph->nodes[base + 0];
        const ggml_tensor * r2d = cgraph->nodes[base + 1];
        const ggml_tensor * cat = cgraph->nodes[base + 2];
        if (cat != sel_idx_cat || r2d->src[0] != gr || cat->src[0] != r2d || cat->src[1] != tail_idxs ||
                ggml_get_op_params_i32(cat, 0) != 0) {
            return false;
        }
        pool_idxs = gr->src[0];
        const ggml_tensor * tk1d = gr->src[1];
        if (pool_idxs == nullptr || tk1d == nullptr || pool_idxs->type != GGML_TYPE_I32 ||
                pool_idxs->ne[0] != kpool || pool_idxs->ne[1] != n_pool || pool_idxs->ne[2] != 1 || pool_idxs->ne[3] != 1 ||
                pool_idxs->nb[0] != sizeof(int32_t) || (pool_idxs->nb[1] % sizeof(int32_t)) != 0) {
            return false;
        }
        if (tk1d->type != GGML_TYPE_I32 || tk1d->ne[0] != n_top_pool * n_tokens || tk1d->ne[1] != 1 ||
                tk1d->ne[2] != 1 || tk1d->ne[3] != 1 || !ggml_is_contiguous(tk1d)) {
            return false;
        }
        const bool tk_same = (tk1d == top_k) ||
                (tk1d->op == GGML_OP_RESHAPE && tk1d->src[0] == top_k && tk1d->view_offs == 0);
        if (!tk_same) {
            return false;
        }
        if (gr->type != GGML_TYPE_I32 || gr->ne[0] != kpool || gr->ne[1] != n_top_pool * n_tokens ||
                gr->ne[2] != 1 || gr->ne[3] != 1 || !ggml_is_contiguous(gr) ||
                r2d->ne[0] != kpool * n_top_pool || r2d->ne[1] != n_tokens || r2d->ne[2] != 1 || r2d->ne[3] != 1) {
            return false;
        }
    }

    const int n_nodes = read_cat ? 18 : 21;
    if (!q4p_ew_check_subgraph_uses(cgraph, i, n_nodes, i + n_nodes - 1)) {
        return false;
    }

    m.read_cat    = read_cat;
    m.n_nodes     = n_nodes;
    m.pool_idxs   = pool_idxs;
    m.top_k       = top_k;
    m.score       = score;
    m.tail_idxs   = tail_idxs;
    m.sel_idx_cat = sel_idx_cat;
    m.dst         = sel_idx_final;
    m.kpool       = kpool;
    m.n_top_pool  = n_top_pool;
    m.n_tail      = n_tail;
    m.n_sel       = n_sel;
    m.n_tokens    = n_tokens;
    m.n_kv_f      = n_kv_f;
    m.n_kv_m1_f   = n_kv_m1_f;
    return true;
}

static void q4p_ew_launch_qsa_idx(const q4p_ew_qsa_idx_match & m, int32_t * dst_ptr, cudaStream_t stream) {
    const int64_t total    = m.n_sel * m.n_tokens;
    const int64_t pool_s1  = m.pool_idxs ? (int64_t) (m.pool_idxs->nb[1] / sizeof(int32_t)) : 0;
    const int64_t score_s1 = (int64_t) (m.score->nb[1] / sizeof(float));
    const int64_t tail_s1  = (int64_t) (m.tail_idxs->nb[1] / sizeof(int32_t));
    const uint3   n_sel_fd = init_fastdiv_values((uint32_t) m.n_sel);
    const uint3   kpool_fd = init_fastdiv_values((uint32_t) m.kpool);
    const unsigned blocks  = (unsigned) ((total + 255) / 256);

    if (m.read_cat) {
        k_q4p_qsa_sel_idx<true><<<blocks, 256, 0, stream>>>(
                nullptr,
                (const int32_t *) m.top_k->data,
                (const float *)   m.score->data,
                (const int32_t *) m.tail_idxs->data,
                (const int32_t *) m.sel_idx_cat->data,
                dst_ptr,
                m.kpool, m.n_top_pool, m.n_tail, m.n_sel,
                pool_s1, score_s1, tail_s1,
                m.n_kv_f, m.n_kv_m1_f, n_sel_fd, kpool_fd, total);
    } else {
        k_q4p_qsa_sel_idx<false><<<blocks, 256, 0, stream>>>(
                (const int32_t *) m.pool_idxs->data,
                (const int32_t *) m.top_k->data,
                (const float *)   m.score->data,
                (const int32_t *) m.tail_idxs->data,
                nullptr,
                dst_ptr,
                m.kpool, m.n_top_pool, m.n_tail, m.n_sel,
                pool_s1, score_s1, tail_s1,
                m.n_kv_f, m.n_kv_m1_f, n_sel_fd, kpool_fd, total);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Sub-lever B2 (Q4P-EW-QSAS-MASK): Vectorized Fill(-INF) + Scatter(0.0)
// ============================================================================

template <typename T>
static __global__ void __launch_bounds__(256, 4) k_q4p_fill_val_vec(
        T * __restrict__ dst, const T val, const uint4 vec_val, const int64_t n_vec, const int64_t n_total) {
    constexpr int elems_per_vec = (int) (sizeof(uint4) / sizeof(T));
    uint4 * dst_v = reinterpret_cast<uint4 *>(dst);
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        dst_v[i] = vec_val;
    }
    const int64_t tail0 = n_vec * elems_per_vec;
    if (blockIdx.x == 0) {
        const int64_t idx = tail0 + threadIdx.x;
        if (idx < n_total) {
            dst[idx] = val;
        }
    }
}

template <typename T>
static __global__ void __launch_bounds__(256, 4) k_q4p_fill_val_scalar(
        T * __restrict__ dst, const T val, const int64_t n_total) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_total; i += stride) {
        dst[i] = val;
    }
}

template <typename T, typename idx_t>
static __global__ void __launch_bounds__(256, 4) k_q4p_qsa_scatter_zero(
        T * __restrict__ dst,
        const idx_t * __restrict__ sel_idx,
        const int64_t n_row,
        const int64_t n_sel,
        const uint3   n_sel_fd,
        const int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    int64_t t;
    if (total <= (int64_t) UINT32_MAX) {
        const uint2 dm = fast_div_modulo((uint32_t) i, n_sel_fd);
        t = (int64_t) dm.x;
    } else {
        t = i / n_sel;
    }
    const int64_t row = (int64_t) sel_idx[i];
    dst[t * n_row + row] = ggml_cuda_cast<T>(0.0f);
}

static bool q4p_ew_is_const_zero_zeros(const ggml_tensor * z3d, int64_t n_sel, int64_t n_tokens, ggml_type type) {
    if (z3d == nullptr || z3d->op != GGML_OP_RESHAPE || z3d->type != type ||
            z3d->ne[0] != 1 || z3d->ne[1] != n_sel || z3d->ne[2] != n_tokens || z3d->ne[3] != 1 ||
            !ggml_is_contiguous(z3d)) {
        return false;
    }
    const ggml_tensor * zrep = z3d->src[0];
    if (zrep == nullptr || zrep->op != GGML_OP_REPEAT || zrep->type != type ||
            zrep->ne[0] != n_sel || zrep->ne[1] != n_tokens || zrep->ne[2] != 1 || zrep->ne[3] != 1 ||
            !ggml_is_contiguous(zrep)) {
        return false;
    }
    const ggml_tensor * z0 = zrep->src[0];
    if (z0 == nullptr || z0->op != GGML_OP_FILL || z0->type != type || z0->view_src != nullptr ||
            z0->ne[0] != n_sel || z0->ne[1] != 1 || z0->ne[2] != 1 || z0->ne[3] != 1 ||
            ggml_get_op_params_f32(z0, 0) != 0.0f) {
        return false;
    }
    return true;
}

struct q4p_ew_qsa_mask_match {
    int                 n_nodes  = 0; // 8 (full) or 4 (suffix)
    const ggml_tensor * sel_idx  = nullptr;
    ggml_tensor *       dst      = nullptr;
    ggml_type           dst_type = GGML_TYPE_F16;
    ggml_type           idx_type = GGML_TYPE_I32;
    int64_t             n_row    = 0;
    int64_t             n_sel    = 0;
    int64_t             n_tokens = 0;
};

static bool q4p_ew_match_qsa_mask_structural(const ggml_cgraph * cgraph, int i, q4p_ew_qsa_mask_match & m) {
    m = {};
    if (i < 0 || i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_FILL) {
        return false;
    }
    const float f0 = ggml_get_op_params_f32(cgraph->nodes[i], 0);
    const ggml_type dtype = cgraph->nodes[i]->type;
    if (dtype != GGML_TYPE_F16 && dtype != GGML_TYPE_F32) {
        return false;
    }

    int m0_idx = -1;
    int n_nodes = 0;
    if (f0 == 0.0f) {
        // 8-node form: FILL(0), REPEAT, RESHAPE, RESHAPE(sel_idx), FILL(-INF), REPEAT, RESHAPE, SET_ROWS
        if (i + 8 > cgraph->n_nodes || cgraph->nodes[i + 5]->ne[1] < 1 || cgraph->nodes[i + 5]->ne[1] > Q4P_EW_MAX_T) {
            return false;
        }
        static const ggml_op ops8[8] = {
            GGML_OP_FILL, GGML_OP_REPEAT, GGML_OP_RESHAPE, GGML_OP_RESHAPE,
            GGML_OP_FILL, GGML_OP_REPEAT, GGML_OP_RESHAPE, GGML_OP_SET_ROWS,
        };
        for (int k = 0; k < 8; ++k) {
            if (cgraph->nodes[i + k]->op != ops8[k]) {
                return false;
            }
        }
        m0_idx  = i + 4;
        n_nodes = 8;
    } else if (std::isinf(f0) && f0 < 0.0f) {
        // 4-node suffix form: FILL(-INF), REPEAT, RESHAPE, SET_ROWS
        if (i + 4 > cgraph->n_nodes || cgraph->nodes[i + 1]->ne[1] < 1 || cgraph->nodes[i + 1]->ne[1] > Q4P_EW_MAX_T) {
            return false;
        }
        static const ggml_op ops4[4] = {
            GGML_OP_FILL, GGML_OP_REPEAT, GGML_OP_RESHAPE, GGML_OP_SET_ROWS,
        };
        for (int k = 0; k < 4; ++k) {
            if (cgraph->nodes[i + k]->op != ops4[k]) {
                return false;
            }
        }
        m0_idx  = i;
        n_nodes = 4;
    } else {
        return false;
    }

    const ggml_tensor * mask_all_0   = cgraph->nodes[m0_idx + 0];
    const ggml_tensor * mask_all_rep = cgraph->nodes[m0_idx + 1];
    const ggml_tensor * mask_all_3d  = cgraph->nodes[m0_idx + 2];
    ggml_tensor *       sel          = cgraph->nodes[m0_idx + 3];

    const float fm = ggml_get_op_params_f32(mask_all_0, 0);
    if (mask_all_0->type != dtype || mask_all_0->view_src != nullptr || !std::isinf(fm) || fm >= 0.0f) {
        return false;
    }
    if (mask_all_rep->type != dtype || mask_all_rep->src[0] != mask_all_0 || !ggml_is_contiguous(mask_all_rep) ||
            mask_all_3d->type != dtype || mask_all_3d->src[0] != mask_all_rep || !ggml_is_contiguous(mask_all_3d)) {
        return false;
    }
    if (sel->type != dtype || sel->src[2] != mask_all_3d || ggml_get_op_params_i32(sel, 1) != 0) {
        return false;
    }

    const int64_t n_row    = mask_all_0->ne[0];
    const int64_t n_tokens = mask_all_rep->ne[1];
    if (n_row < 1 || n_tokens < 1 || n_tokens > Q4P_EW_MAX_T || mask_all_0->ne[1] != 1 || mask_all_0->ne[2] != 1 || mask_all_0->ne[3] != 1 ||
            mask_all_rep->ne[0] != n_row || mask_all_rep->ne[2] != 1 || mask_all_rep->ne[3] != 1 ||
            mask_all_3d->ne[0] != 1 || mask_all_3d->ne[1] != n_row || mask_all_3d->ne[2] != n_tokens || mask_all_3d->ne[3] != 1 ||
            sel->ne[0] != 1 || sel->ne[1] != n_row || sel->ne[2] != n_tokens || sel->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * z3d     = sel->src[0];
    const ggml_tensor * idx_3d  = sel->src[1];
    if (z3d == nullptr || idx_3d == nullptr || !ggml_is_contiguous(idx_3d)) {
        return false;
    }
    if (idx_3d->type != GGML_TYPE_I32 && idx_3d->type != GGML_TYPE_I64) {
        return false;
    }
    const int64_t n_sel = idx_3d->ne[0];
    if (n_sel < 1 || n_sel > (int64_t) UINT32_MAX || idx_3d->ne[1] != n_tokens || idx_3d->ne[2] != 1 || idx_3d->ne[3] != 1) {
        return false;
    }
    if (!q4p_ew_is_const_zero_zeros(z3d, n_sel, n_tokens, dtype)) {
        return false;
    }

    const ggml_tensor * sel_idx = idx_3d;
    if (n_nodes == 8) {
        if (z3d != cgraph->nodes[i + 2] || z3d->src[0] != cgraph->nodes[i + 1] ||
                cgraph->nodes[i + 1]->src[0] != cgraph->nodes[i + 0] ||
                idx_3d != cgraph->nodes[i + 3] || idx_3d->src[0] == nullptr ||
                idx_3d->src[0]->type != idx_3d->type || !ggml_is_contiguous(idx_3d->src[0]) ||
                ggml_nelements(idx_3d->src[0]) != n_sel * n_tokens) {
            return false;
        }
        sel_idx = idx_3d->src[0];
    }

    if (!q4p_ew_check_subgraph_uses(cgraph, i, n_nodes, i + n_nodes - 1)) {
        return false;
    }

    m.n_nodes  = n_nodes;
    m.sel_idx  = sel_idx;
    m.dst      = sel;
    m.dst_type = dtype;
    m.idx_type = idx_3d->type;
    m.n_row    = n_row;
    m.n_sel    = n_sel;
    m.n_tokens = n_tokens;
    return true;
}

template <typename T>
static void q4p_ew_launch_fill_ninf(T * dst, int64_t n_total, cudaStream_t stream) {
    const T val = ggml_cuda_cast<T>(-INFINITY);
    constexpr int elems_per_vec = (int) (sizeof(uint4) / sizeof(T));
    if ((((uintptr_t) dst) & 15u) == 0u && n_total >= elems_per_vec) {
        uint4 vec_val;
        if constexpr (sizeof(T) == 2) {
            uint16_t raw16 = 0;
            std::memcpy(&raw16, &val, sizeof(raw16));
            const uint32_t raw32 = (uint32_t) raw16 | ((uint32_t) raw16 << 16);
            vec_val = make_uint4(raw32, raw32, raw32, raw32);
        } else {
            uint32_t raw32 = 0;
            std::memcpy(&raw32, &val, sizeof(raw32));
            vec_val = make_uint4(raw32, raw32, raw32, raw32);
        }
        const int64_t n_vec = n_total / elems_per_vec;
        const unsigned blocks = (unsigned) std::min<int64_t>(65535, (n_vec + 255) / 256);
        k_q4p_fill_val_vec<T><<<blocks, 256, 0, stream>>>(dst, val, vec_val, n_vec, n_total);
    } else {
        const unsigned blocks = (unsigned) std::min<int64_t>(65535, (n_total + 255) / 256);
        k_q4p_fill_val_scalar<T><<<blocks, 256, 0, stream>>>(dst, val, n_total);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_ew_launch_qsa_mask(const q4p_ew_qsa_mask_match & m, void * dst_ptr, cudaStream_t stream) {
    const int64_t n_total  = m.n_row * m.n_tokens;
    const int64_t sc_total = m.n_sel * m.n_tokens;
    const uint3   n_sel_fd = init_fastdiv_values((uint32_t) m.n_sel);
    const unsigned sc_blk  = (unsigned) ((sc_total + 255) / 256);

    if (m.dst_type == GGML_TYPE_F16) {
        half * d = (half *) dst_ptr;
        q4p_ew_launch_fill_ninf<half>(d, n_total, stream);
        if (m.idx_type == GGML_TYPE_I32) {
            k_q4p_qsa_scatter_zero<half, int32_t><<<sc_blk, 256, 0, stream>>>(
                    d, (const int32_t *) m.sel_idx->data, m.n_row, m.n_sel, n_sel_fd, sc_total);
        } else {
            k_q4p_qsa_scatter_zero<half, int64_t><<<sc_blk, 256, 0, stream>>>(
                    d, (const int64_t *) m.sel_idx->data, m.n_row, m.n_sel, n_sel_fd, sc_total);
        }
    } else {
        float * d = (float *) dst_ptr;
        q4p_ew_launch_fill_ninf<float>(d, n_total, stream);
        if (m.idx_type == GGML_TYPE_I32) {
            k_q4p_qsa_scatter_zero<float, int32_t><<<sc_blk, 256, 0, stream>>>(
                    d, (const int32_t *) m.sel_idx->data, m.n_row, m.n_sel, n_sel_fd, sc_total);
        } else {
            k_q4p_qsa_scatter_zero<float, int64_t><<<sc_blk, 256, 0, stream>>>(
                    d, (const int64_t *) m.sel_idx->data, m.n_row, m.n_sel, n_sel_fd, sc_total);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Public fusion dispatch hook (Sub-lever B) & graph_optimize hook (Sub-levers A+B)
// ============================================================================

int ggml_cuda_try_fuse_q4p_ew(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        q4p_ew_compute_fn_t         compute_forward,
        q4p_ew_tensor_local_t       is_local) {
    const int mode = ggml_cuda_q4p_ew_mode();
    if (mode == 0 || !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }

    const ggml_tensor * node = cgraph->nodes[i];

    // B1: QSA selection index construction (15 launches -> 1 launch).
    if (node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CPY) {
        q4p_ew_qsa_idx_match m;
        if (q4p_ew_match_qsa_idx_structural(cgraph, i, m)) {
            const bool local_ok =
                    q4p_ew_tensor_local(ctx, m.top_k, is_local) &&
                    q4p_ew_tensor_local(ctx, m.score, is_local) &&
                    q4p_ew_tensor_local(ctx, m.tail_idxs, is_local) &&
                    q4p_ew_tensor_local(ctx, m.dst, is_local) &&
                    (m.read_cat ? q4p_ew_tensor_local(ctx, m.sel_idx_cat, is_local) : q4p_ew_tensor_local(ctx, m.pool_idxs, is_local));
            const bool alias_ok = local_ok &&
                    !q4p_ew_overlap(m.dst, m.top_k) &&
                    !q4p_ew_overlap(m.dst, m.score) &&
                    !q4p_ew_overlap(m.dst, m.tail_idxs) &&
                    (m.read_cat ? !q4p_ew_overlap(m.dst, m.sel_idx_cat) : !q4p_ew_overlap(m.dst, m.pool_idxs));
            if (alias_ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("[Q4P-EW] QSA sel-idx active (mode=%s, form=%s, kpool=%lld, n_top=%lld, n_sel=%lld, T=%lld)\n",
                            mode == 2 ? "check" : "on", m.read_cat ? "18-node" : "21-node",
                            (long long) m.kpool, (long long) m.n_top_pool, (long long) m.n_sel, (long long) m.n_tokens);
                }
                if (mode == 2) {
                    const int64_t n = m.n_sel * m.n_tokens;
                    ggml_cuda_pool_alloc<int32_t> ref(ctx.pool(), (size_t) n);
                    q4p_ew_launch_qsa_idx(m, ref.get(), ctx.stream());
                    for (int k = 0; k < m.n_nodes; ++k) {
                        ggml_tensor * nd = cgraph->nodes[i + k];
                        if (nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_VIEW) {
                            continue;
                        }
                        GGML_ASSERT(compute_forward(ctx, nd));
                    }
                    q4p_ew_launch_bits_check_u32(ref.get(), m.dst->data, n, ctx.stream());
                } else {
                    q4p_ew_launch_qsa_idx(m, (int32_t *) m.dst->data, ctx.stream());
                }
                g_q4p_ew_qsa_idx_count.fetch_add(1, std::memory_order_relaxed);
                return m.n_nodes - 1;
            }
        }
    }

    // B2: QSA selection mask fill + scatter (5 launches -> 2 launches, decode opt-in only).
    if (node->op == GGML_OP_FILL && q4p_ew_raw_mode() != 0) {
        q4p_ew_qsa_mask_match m;
        if (q4p_ew_match_qsa_mask_structural(cgraph, i, m)) {
            const size_t es = ggml_type_size(m.dst_type);
            const ggml_tensor * mask_rep = cgraph->nodes[i + m.n_nodes - 3];
            const bool layout_ok = m.dst->data == mask_rep->data &&
                    m.dst->nb[0] == es && m.dst->nb[1] == es && m.dst->nb[2] == (size_t) m.n_row * es;
            const bool local_ok = layout_ok &&
                    q4p_ew_tensor_local(ctx, m.sel_idx, is_local) &&
                    q4p_ew_tensor_local(ctx, m.dst, is_local) &&
                    !q4p_ew_overlap(m.dst, m.sel_idx);
            if (local_ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("[Q4P-EW] QSA sel-mask active (mode=%s, form=%d-node, type=%s, n_row=%lld, n_sel=%lld, T=%lld)\n",
                            mode == 2 ? "check" : "on", m.n_nodes, ggml_type_name(m.dst_type),
                            (long long) m.n_row, (long long) m.n_sel, (long long) m.n_tokens);
                }
                if (mode == 2) {
                    const int64_t n = m.n_row * m.n_tokens;
                    ggml_cuda_pool_alloc<uint8_t> ref(ctx.pool(), (size_t) n * es);
                    q4p_ew_launch_qsa_mask(m, ref.get(), ctx.stream());
                    for (int k = 0; k < m.n_nodes; ++k) {
                        ggml_tensor * nd = cgraph->nodes[i + k];
                        if (nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_VIEW) {
                            continue;
                        }
                        GGML_ASSERT(compute_forward(ctx, nd));
                    }
                    if (m.dst_type == GGML_TYPE_F16) {
                        q4p_ew_launch_bits_check_u16(ref.get(), m.dst->data, n, ctx.stream());
                    } else {
                        q4p_ew_launch_bits_check_u32(ref.get(), m.dst->data, n, ctx.stream());
                    }
                } else {
                    q4p_ew_launch_qsa_mask(m, m.dst->data, ctx.stream());
                }
                g_q4p_ew_qsa_mask_count.fetch_add(1, std::memory_order_relaxed);
                return m.n_nodes - 1;
            }
        }
    }

    return -1;
}

void ggml_cuda_q4p_ew_add_alloc_deps(
        const ggml_cgraph *    cgraph,
        void *                 user_data,
        q4p_ew_add_alloc_dep_t add_alloc_dep,
        std::vector<uint8_t> & ew_conv_owned,
        q4p_ew_tensor_pred_t   is_view_or_noop) {
    if (ggml_cuda_q4p_ew_mode() == 0 || cgraph == nullptr || add_alloc_dep == nullptr) {
        return;
    }

    const int raw_mode = q4p_ew_raw_mode();
    // Sub-lever A: keep conv operands alive until last_idx (T = 1..Q4P_EW_MAX_T only;
    // prefill graphs T > 8 never run Q4P-EW-GDNC and stay 100% identical to base).
    if (raw_mode != 0) {
    q4p_ew_conv_match cm;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV || cgraph->nodes[i]->ne[1] > Q4P_EW_MAX_T) {
            continue;
        }
        if (!q4p_ew_match_conv_structural(cgraph, i, cm, is_view_or_noop)) {
            continue;
        }
        if (ew_conv_owned.empty()) {
            ew_conv_owned.assign(cgraph->n_nodes, 0);
        }
        ew_conv_owned[i] = 1;
        ggml_tensor * until = cgraph->nodes[cm.last_idx];
        if (cm.has_qk_norm) {
            add_alloc_dep(user_data, cgraph->nodes[i]->src[1], until);
            add_alloc_dep(user_data, cgraph->nodes[i + 1], until);
        }
        add_alloc_dep(user_data, cm.concat->src[0], until);
        add_alloc_dep(user_data, cm.concat->src[1], until);
        if (cm.get_rows_idx >= 0) {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(cm.state_rows), until);
            if (cm.state_cache->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(cm.state_cache), until);
            }
        }
        for (int k = 0; k < cm.n_win; ++k) {
            if (cm.win[k].rows != nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(cm.win[k].rows), until);
            }
        }
    }
    }

    // Sub-lever B1: keep QSA sel-idx inputs alive until sel_idx_final (decode T <= 8 if GGML_CUDA_Q4P_EW!=0,
    // or prefill T > 8 when GGML_CUDA_PF_QSA_SEL_FUSE!=0 and score <= 256 MiB on >= 16 GiB cards).
    const bool pf_qsa_on = q4p_ew_pf_qsa_sel_enabled();
    q4p_ew_qsa_idx_match qm;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        const ggml_op op = node->op;
        int64_t nt_hint = 0;
        if (op == GGML_OP_CPY) {
            nt_hint = node->ne[1];
        } else if (op == GGML_OP_GET_ROWS) {
            if (i + 3 >= cgraph->n_nodes) {
                continue;
            }
            nt_hint = cgraph->nodes[i + 3]->ne[1];
        } else {
            continue;
        }
        const bool ok_dec = (raw_mode != 0 || pf_qsa_on) && nt_hint >= 1 && nt_hint <= Q4P_EW_MAX_T;
        const bool ok_pf  = pf_qsa_on && nt_hint > Q4P_EW_MAX_T && nt_hint <= 8192;
        if (!ok_dec && !ok_pf) {
            continue;
        }
        if (!q4p_ew_match_qsa_idx_structural(cgraph, i, qm, /*for_alloc_deps =*/ true)) {
            continue;
        }
        ggml_tensor * until = qm.dst;
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(qm.top_k), until);
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(qm.score), until);
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(qm.tail_idxs), until);
        if (qm.read_cat) {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(qm.sel_idx_cat), until);
        } else {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(qm.pool_idxs), until);
        }
        i += qm.n_nodes - 1;
    }
}
