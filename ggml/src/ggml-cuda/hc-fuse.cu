// [NANO-HC-FUSE] Opt-in multi-token (T = 1..8) hyper-connection residual + RMSNorm fusion
// for 3-stream hyper-connection models (e.g., Mistral 5 NemoChonk Nano: E = 3072, 3 streams).
// Controlled by GGML_CUDA_NANO_HC_FUSE=1 (default OFF).
//
// Fuses all 5 hyper-connection graph patterns across both plain decode (T=1) and MTP verify (T=2..8):
//   1. WMRN (7-8 nodes -> 1 kernel): p_wu + ADD(p_mix) + p_mix_next + [opt_view] + sum + RESHAPE + RMS_NORM + MUL
//   2. WRN  (6-7 nodes -> 1 kernel): p_wu + ADD(p_mix) + [opt_view] + sum + RESHAPE + RMS_NORM + MUL
//   3. RN   (4 nodes   -> 1 kernel): sum + RESHAPE + RMS_NORM + MUL
//   4. WA   (2 nodes   -> 1 kernel): p_wu + ADD(p_mix)
//   5. MIX  (1 node    -> 1 kernel): standalone MUL_MAT(mix[3,3], streams[3,N])
//
// CUDA-graph safe: zero scratch allocation, zero memset, zero host sync, zero global mutable device state.

#include "hc-fuse.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace {

static std::atomic<int> g_hc_fuse_logged[GGML_CUDA_MAX_DEVICES];

static inline void hc_fuse_init_logged() {
    static std::atomic<bool> init{false};
    if (!init.exchange(true, std::memory_order_relaxed)) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            g_hc_fuse_logged[d].store(-1, std::memory_order_relaxed);
        }
    }
}

static bool hc_fuse_is_local_cuda(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (((uintptr_t) t->data % sizeof(float)) != 0) {
        return false;
    }
    const ggml_tensor * root = ggml_cuda_hc_fuse_view_root(t);
    if (root == nullptr || root->buffer == nullptr) {
        return false;
    }
    return ggml_backend_buffer_get_type(root->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static size_t hc_fuse_tensor_span(const ggml_tensor * t) {
    const size_t nb = ggml_nbytes(t);
    if (t->buffer != nullptr && t->buffer->buft != nullptr) {
        const size_t alloc_sz = ggml_backend_buft_get_alloc_size(t->buffer->buft, const_cast<ggml_tensor *>(t));
        return alloc_sz > nb ? alloc_sz : nb;
    }
    return nb;
}

static bool hc_fuse_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return true;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t    al = hc_fuse_tensor_span(a);
    const size_t    bl = hc_fuse_tensor_span(b);
    if (al == 0 || bl == 0 || a0 > UINTPTR_MAX - al || b0 > UINTPTR_MAX - bl) {
        return true;
    }
    const uintptr_t a1 = a0 + al;
    const uintptr_t b1 = b0 + bl;
    return a0 < b1 && b0 < a1;
}

static bool hc_fuse_validate_ptrs(const ggml_backend_cuda_context & ctx, const ggml_cuda_hc_fuse_match & m) {
    const ggml_tensor * inputs[7] = {
        m.p_mix, m.w, m.u, m.streams, m.mix, m.read_w, m.norm_w
    };
    const ggml_tensor * outputs[3] = {
        m.dst, m.p_mix_next, m.out
    };

    for (const ggml_tensor * t : inputs) {
        if (t != nullptr && !hc_fuse_is_local_cuda(ctx, t)) {
            return false;
        }
    }
    for (const ggml_tensor * o : outputs) {
        if (o != nullptr && !hc_fuse_is_local_cuda(ctx, o)) {
            return false;
        }
    }

    // Strict pairwise non-overlap: no output may overlap any input or any other output.
    for (int oi = 0; oi < 3; ++oi) {
        if (outputs[oi] == nullptr) {
            continue;
        }
        for (int oj = oi + 1; oj < 3; ++oj) {
            if (outputs[oj] != nullptr && hc_fuse_ranges_overlap(outputs[oi], outputs[oj])) {
                return false;
            }
        }
        for (const ggml_tensor * inp : inputs) {
            if (inp != nullptr && hc_fuse_ranges_overlap(outputs[oi], inp)) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

template <int BLOCK_DIM, int MAX_ITERS, bool DO_MIX_NEXT>
static __global__ void __launch_bounds__(BLOCK_DIM, BLOCK_DIM <= 512 ? 3 : 1)
k_hc_write_add_read_norm(const float * __restrict__ p_mix,
                         const float * __restrict__ w,
                         const float * __restrict__ u,
                         const float * __restrict__ next_mix,
                         const float * __restrict__ read_w,
                         const float * __restrict__ norm_w,
                         float * __restrict__ dst,
                         float * __restrict__ p_mix_next,
                         float * __restrict__ out,
                         const int E,
                         const float eps) {
    const int     tid      = (int) threadIdx.x;
    const int64_t tok      = (int64_t) blockIdx.x;
    const int64_t base_col = tok * (int64_t) E;

    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];

    float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f;
    float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f;
    float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f;
    if constexpr (DO_MIX_NEXT) {
        m00 = next_mix[0]; m01 = next_mix[1]; m02 = next_mix[2];
        m10 = next_mix[3]; m11 = next_mix[4]; m12 = next_mix[5];
        m20 = next_mix[6]; m21 = next_mix[7]; m22 = next_mix[8];
    }

    float y_reg[MAX_ITERS];
    float sum_sq = 0.0f;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * BLOCK_DIM;
        if (e < E) {
            const int64_t col = base_col + e;
            const int64_t off = col * GGML_CUDA_HC_FUSE_STREAMS;

            // explicit round-to-nearest mul then add (no FMA contraction): bit-identical to unfused
            // MUL_MAT(w[1,3], u[1,N]) (K=1, one rounded product) followed by ADD(p_mix, p_wu)
            const float ue = u[col];
            const float d0 = __fadd_rn(p_mix[off + 0], __fmul_rn(w0, ue));
            const float d1 = __fadd_rn(p_mix[off + 1], __fmul_rn(w1, ue));
            const float d2 = __fadd_rn(p_mix[off + 2], __fmul_rn(w2, ue));

            dst[off + 0] = d0;
            dst[off + 1] = d1;
            dst[off + 2] = d2;

            if constexpr (DO_MIX_NEXT) {
                p_mix_next[off + 0] = m00 * d0 + m01 * d1 + m02 * d2;
                p_mix_next[off + 1] = m10 * d0 + m11 * d1 + m12 * d2;
                p_mix_next[off + 2] = m20 * d0 + m21 * d1 + m22 * d2;
            }

            const float y = r0 * d0 + r1 * d1 + r2 * d2;
            y_reg[it] = y;
            sum_sq += y * y;
        }
    }

    __shared__ float s_sum[BLOCK_DIM / WARP_SIZE];
    sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_DIM>(sum_sq, s_sum);

    const float mean  = sum_sq / (float) E;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * BLOCK_DIM;
        if (e < E) {
            out[base_col + e] = (scale * y_reg[it]) * norm_w[e];
        }
    }
}

template <int BLOCK_DIM, int MAX_ITERS>
static __global__ void __launch_bounds__(BLOCK_DIM, BLOCK_DIM <= 512 ? 3 : 1)
k_hc_read_norm(const float * __restrict__ streams,
               const float * __restrict__ read_w,
               const float * __restrict__ norm_w,
               float * __restrict__ out,
               const int E,
               const float eps) {
    const int     tid      = (int) threadIdx.x;
    const int64_t tok      = (int64_t) blockIdx.x;
    const int64_t base_col = tok * (int64_t) E;

    const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];

    float y_reg[MAX_ITERS];
    float sum_sq = 0.0f;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * BLOCK_DIM;
        if (e < E) {
            const int64_t off = (base_col + e) * GGML_CUDA_HC_FUSE_STREAMS;
            const float y = r0 * streams[off + 0] + r1 * streams[off + 1] + r2 * streams[off + 2];
            y_reg[it] = y;
            sum_sq += y * y;
        }
    }

    __shared__ float s_sum[BLOCK_DIM / WARP_SIZE];
    sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_DIM>(sum_sq, s_sum);

    const float mean  = sum_sq / (float) E;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * BLOCK_DIM;
        if (e < E) {
            out[base_col + e] = (scale * y_reg[it]) * norm_w[e];
        }
    }
}

static __global__ void __launch_bounds__(256, 4)
k_hc_write_add(const float * __restrict__ p_mix,
               const float * __restrict__ w,
               const float * __restrict__ u,
               float * __restrict__ dst,
               const int64_t N) {
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const int64_t stride = (int64_t) gridDim.x * 256;
    for (int64_t col = (int64_t) blockIdx.x * 256 + threadIdx.x; col < N; col += stride) {
        const float ue = u[col];
        const int64_t off = col * GGML_CUDA_HC_FUSE_STREAMS;
        dst[off + 0] = __fadd_rn(p_mix[off + 0], __fmul_rn(w0, ue)); // no FMA: matches unfused MUL_MAT + ADD
        dst[off + 1] = __fadd_rn(p_mix[off + 1], __fmul_rn(w1, ue));
        dst[off + 2] = __fadd_rn(p_mix[off + 2], __fmul_rn(w2, ue));
    }
}

static __global__ void __launch_bounds__(256, 4)
k_hc_mix(const float * __restrict__ mix,
         const float * __restrict__ streams,
         float * __restrict__ dst,
         const int64_t N) {
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const int64_t stride = (int64_t) gridDim.x * 256;
    for (int64_t col = (int64_t) blockIdx.x * 256 + threadIdx.x; col < N; col += stride) {
        const int64_t off = col * GGML_CUDA_HC_FUSE_STREAMS;
        const float s0  = streams[off + 0];
        const float s1  = streams[off + 1];
        const float s2  = streams[off + 2];
        dst[off + 0] = m00 * s0 + m01 * s1 + m02 * s2;
        dst[off + 1] = m10 * s0 + m11 * s1 + m12 * s2;
        dst[off + 2] = m20 * s0 + m21 * s1 + m22 * s2;
    }
}

static void hc_fuse_log_once(const ggml_backend_cuda_context & ctx, const ggml_cuda_hc_fuse_match & m) {
    hc_fuse_init_logged();
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
            ggml_log_once(g_hc_fuse_logged[ctx.device])) {
        GGML_LOG_INFO("%s: [NANO-HC-FUSE] GGML_CUDA_NANO_HC_FUSE=1 ENGAGED on CUDA%d (first kind=%d, E=%lld, T=%lld, N=%lld)\n",
                __func__, ctx.device, (int) m.kind,
                (long long) m.n_embd, (long long) m.n_tokens, (long long) m.n_cols);
    }
}

static bool hc_fuse_prefill_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NANO_HC_FUSE_PREFILL");
        if (e != nullptr && e[0] != '\0') {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

static int64_t hc_fuse_max_tok() {
    return hc_fuse_prefill_enabled() ? GGML_CUDA_HC_FUSE_PREFILL_MAX_TOK : GGML_CUDA_HC_FUSE_MAX_TOK;
}

static void hc_fuse_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_fuse_match & m) {
    cudaStream_t stream = ctx.stream();
    hc_fuse_log_once(ctx, m);

    switch (m.kind) {
        case GGML_CUDA_HC_FUSE_WMRN: {
            const dim3 grid((unsigned int) m.n_tokens, 1, 1);
            if (m.n_tokens > GGML_CUDA_HC_FUSE_MAX_TOK && m.n_embd <= 6 * GGML_CUDA_HC_FUSE_PF_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 6, true><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, (const float *) m.mix->data,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, (float *) m.p_mix_next->data,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            } else if (m.n_embd <= 3 * GGML_CUDA_HC_FUSE_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 3, true><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, (const float *) m.mix->data,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, (float *) m.p_mix_next->data,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            } else {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 8, true><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, (const float *) m.mix->data,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, (float *) m.p_mix_next->data,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            }
            ++ctx.fusion_stats.hc_fuse_wmrn;
            break;
        }
        case GGML_CUDA_HC_FUSE_WRN: {
            const dim3 grid((unsigned int) m.n_tokens, 1, 1);
            if (m.n_tokens > GGML_CUDA_HC_FUSE_MAX_TOK && m.n_embd <= 6 * GGML_CUDA_HC_FUSE_PF_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 6, false><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, nullptr,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, nullptr,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            } else if (m.n_embd <= 3 * GGML_CUDA_HC_FUSE_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 3, false><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, nullptr,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, nullptr,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            } else {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_write_add_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 8, false><<<grid, block, 0, stream>>>(
                        (const float *) m.p_mix->data, (const float *) m.w->data,
                        (const float *) m.u->data, nullptr,
                        (const float *) m.read_w->data, (const float *) m.norm_w->data,
                        (float *) m.dst->data, nullptr,
                        (float *) m.out->data, (int) m.n_embd, m.eps);
            }
            ++ctx.fusion_stats.hc_fuse_wrn;
            break;
        }
        case GGML_CUDA_HC_FUSE_RN: {
            const dim3 grid((unsigned int) m.n_tokens, 1, 1);
            if (m.n_tokens > GGML_CUDA_HC_FUSE_MAX_TOK && m.n_embd <= 6 * GGML_CUDA_HC_FUSE_PF_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 1, 1);
                k_hc_read_norm<GGML_CUDA_HC_FUSE_PF_BLOCK_DIM, 6><<<grid, block, 0, stream>>>(
                        (const float *) m.streams->data, (const float *) m.read_w->data,
                        (const float *) m.norm_w->data, (float *) m.out->data,
                        (int) m.n_embd, m.eps);
            } else if (m.n_embd <= 3 * GGML_CUDA_HC_FUSE_BLOCK_DIM) {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 3><<<grid, block, 0, stream>>>(
                        (const float *) m.streams->data, (const float *) m.read_w->data,
                        (const float *) m.norm_w->data, (float *) m.out->data,
                        (int) m.n_embd, m.eps);
            } else {
                const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
                k_hc_read_norm<GGML_CUDA_HC_FUSE_BLOCK_DIM, 8><<<grid, block, 0, stream>>>(
                        (const float *) m.streams->data, (const float *) m.read_w->data,
                        (const float *) m.norm_w->data, (float *) m.out->data,
                        (int) m.n_embd, m.eps);
            }
            ++ctx.fusion_stats.hc_fuse_rn;
            break;
        }
        case GGML_CUDA_HC_FUSE_WA: {
            const int64_t N = m.n_cols;
            const dim3 grid((unsigned int) std::min<int64_t>((N + 255) / 256, 65535LL), 1, 1);
            const dim3 block(256, 1, 1);
            k_hc_write_add<<<grid, block, 0, stream>>>(
                    (const float *) m.p_mix->data, (const float *) m.w->data,
                    (const float *) m.u->data, (float *) m.dst->data, N);
            ++ctx.fusion_stats.hc_fuse_wa;
            break;
        }
        case GGML_CUDA_HC_FUSE_MIX: {
            const int64_t N = m.n_cols;
            const dim3 grid((unsigned int) std::min<int64_t>((N + 255) / 256, 65535LL), 1, 1);
            const dim3 block(256, 1, 1);
            k_hc_mix<<<grid, block, 0, stream>>>(
                    (const float *) m.mix->data, (const float *) m.streams->data,
                    (float *) m.dst->data, N);
            ++ctx.fusion_stats.hc_fuse_mix;
            break;
        }
        case GGML_CUDA_HC_FUSE_NONE:
        default:
            break;
    }
}

} // namespace

bool ggml_cuda_hc_fuse_enabled() {
    static const bool on = ggml_cuda_hc_fuse_parse_env(getenv("GGML_CUDA_NANO_HC_FUSE"));
    return on;
}

int ggml_cuda_try_fuse_hc(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_fuse_enabled()) {
        return 0;
    }
    if ((ctx.curr_stream_no != 0 && ctx.curr_stream_no != 1) || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_cuda_hc_fuse_match m;
    const int n_nodes = ggml_cuda_match_hc_fuse_graph(cgraph, i, m, hc_fuse_max_tok());
    if (n_nodes < 2) {
        return 0;
    }
    if (!hc_fuse_validate_ptrs(ctx, m)) {
        return 0;
    }
    hc_fuse_launch(ctx, m);
    return n_nodes - 1;
}

bool ggml_cuda_try_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    if (!ggml_cuda_hc_fuse_enabled()) {
        return false;
    }
    if ((ctx.curr_stream_no != 0 && ctx.curr_stream_no != 1) || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_cuda_hc_fuse_match m;
    if (!ggml_cuda_match_hc_mix_node(node, m, hc_fuse_max_tok())) {
        return false;
    }
    if (!hc_fuse_validate_ptrs(ctx, m)) {
        return false;
    }
    hc_fuse_launch(ctx, m);
    return true;
}

void ggml_cuda_hc_fuse_add_alloc_deps(const ggml_cgraph * cgraph,
                                      ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_hc_fuse_enabled() || cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    const int64_t max_tok = hc_fuse_max_tok();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_hc_fuse_match m;
        const int n_nodes = ggml_cuda_match_hc_fuse_graph(cgraph, i, m, max_tok);
        if (n_nodes < 2) {
            continue;
        }
        const ggml_tensor * inputs[7] = {
            m.p_mix, m.w, m.u, m.streams, m.mix, m.read_w, m.norm_w
        };
        ggml_tensor * last_out = m.out != nullptr ? m.out : m.dst;
        if (last_out == nullptr) {
            continue;
        }
        // Keep every live input and earlier output alive until last_out finishes so ggml_gallocr
        // never aliases outputs onto inputs (including in-place ADD) or onto each other.
        for (const ggml_tensor * inp : inputs) {
            if (inp != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(inp), last_out);
            }
        }
        if (m.dst != nullptr && m.dst != last_out) {
            params->add_alloc_dep(params->user_data, m.dst, last_out);
        }
        if (m.p_mix_next != nullptr && m.p_mix_next != last_out) {
            params->add_alloc_dep(params->user_data, m.p_mix_next, last_out);
        }
        i += n_nodes - 1;
    }
}
