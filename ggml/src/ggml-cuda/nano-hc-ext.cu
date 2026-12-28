// [NANO-HC-EXT] Opt-in extended 3-stream hyper-connection residual + dual-RMSNorm +
// pre-add + post-mix + inline AI65 S128 activation prep fusion for decode/verify (T = 1..8).
// Controlled by GGML_CUDA_NANO_HC_FUSE_EXT=1 (default OFF).
//
// Bit-exact vs GGML_CUDA_NANO_HC_FUSE=1 + unfused ADD + k_act_s128_rot256:
//   - Pre-add uses __fadd_rn(a, b) (matching ADD)
//   - Write-add uses __fadd_rn(p_mix, __fmul_rn(w, ue)) (matching hc-fuse.cu, no FMA contraction)
//   - RMSNorm uses identical 1024-thread block_reduce<SUM, 1024> order (matching hc-fuse.cu)
//   - Inline S128_256 quantizes out0 from shared memory using the exact 1-warp FWHT + pack4
//     order of k_act_s128_rot256 (matching both QPTX=0 and QPTX=1)
//
// CUDA-graph safe: zero scratch allocation during capture, zero memset, zero host sync.

#include "nano-hc-ext.cuh"
#include "nano-s128-prep.cuh"
#include "hc-fuse.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<int>      g_nano_hc_ext_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<int>      g_nano_hc_ext_s128_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_nhce_cnt_total{0};
static std::atomic<uint64_t> g_nhce_cnt_write{0};
static std::atomic<uint64_t> g_nhce_cnt_readonly{0};
static std::atomic<uint64_t> g_nhce_cnt_preadd{0};
static std::atomic<uint64_t> g_nhce_cnt_read1{0};
static std::atomic<uint64_t> g_nhce_cnt_postmix{0};
static std::atomic<uint64_t> g_nhce_cnt_premix{0};
static std::atomic<uint64_t> g_nhce_cnt_s128{0};
static std::atomic<uint64_t> g_nhce_cnt_nos128{0};
static std::atomic<uint64_t> g_nhce_cnt_wide8{0};
static std::atomic<bool>     g_nhce_atexit_reg{false};

static void nhce_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    std::fprintf(stderr,
        "[NANO-HC-EXT] STATS total=%llu write=%llu readonly=%llu preadd=%llu read1=%llu postmix=%llu premix=%llu s128=%llu nos128=%llu wide8=%llu\n",
        (unsigned long long) g_nhce_cnt_total.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_write.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_readonly.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_preadd.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_read1.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_postmix.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_premix.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_s128.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_nos128.load(std::memory_order_relaxed),
        (unsigned long long) g_nhce_cnt_wide8.load(std::memory_order_relaxed));
    std::fflush(stderr);
}

static inline void nhce_register_atexit() {
    if (!g_nhce_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nhce_log_stats);
    }
}

static inline void nhce_init_logged() {
    static std::atomic<bool> init{false};
    if (!init.exchange(true, std::memory_order_relaxed)) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            g_nano_hc_ext_logged[d].store(-1, std::memory_order_relaxed);
            g_nano_hc_ext_s128_logged[d].store(-1, std::memory_order_relaxed);
        }
    }
}

static bool nhce_is_local_cuda(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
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

static size_t nhce_tensor_span(const ggml_tensor * t) {
    const size_t nb = ggml_nbytes(t);
    if (t->buffer != nullptr && t->buffer->buft != nullptr) {
        const size_t alloc_sz = ggml_backend_buft_get_alloc_size(t->buffer->buft, const_cast<ggml_tensor *>(t));
        return alloc_sz > nb ? alloc_sz : nb;
    }
    return nb;
}

static bool nhce_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return true;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t    al = nhce_tensor_span(a);
    const size_t    bl = nhce_tensor_span(b);
    if (al == 0 || bl == 0 || a0 > UINTPTR_MAX - al || b0 > UINTPTR_MAX - bl) {
        return true;
    }
    return a0 < b0 + bl && b0 < a0 + al;
}

static bool nhce_validate_ptrs(const ggml_backend_cuda_context & ctx, const ggml_cuda_nano_hc_ext_match & m) {
    const ggml_tensor * inputs[11] = {
        m.u_a, m.u_b, m.u, m.p_mix, m.w, m.streams, m.mix,
        m.read_w0, m.norm_w0, m.read_w1, m.norm_w1
    };
    const ggml_tensor * outputs[4] = {
        m.dst, m.p_mix_next, m.out0, m.out1
    };

    for (const ggml_tensor * t : inputs) {
        if (t != nullptr && !nhce_is_local_cuda(ctx, t)) {
            return false;
        }
    }
    for (const ggml_tensor * o : outputs) {
        if (o != nullptr && !nhce_is_local_cuda(ctx, o)) {
            return false;
        }
    }

    for (int oi = 0; oi < 4; ++oi) {
        if (outputs[oi] == nullptr) {
            continue;
        }
        for (int oj = oi + 1; oj < 4; ++oj) {
            if (outputs[oj] != nullptr && nhce_ranges_overlap(outputs[oi], outputs[oj])) {
                return false;
            }
        }
        for (const ggml_tensor * inp : inputs) {
            if (inp != nullptr && nhce_ranges_overlap(outputs[oi], inp)) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// Unified Extended HC Kernel (1024 threads/CTA, 1 CTA per token)
// ============================================================================

template <int MAX_ITERS, bool HAS_WRITE, bool HAS_PREADD, bool HAS_READ1, bool HAS_MIX, bool EMIT_S128, bool QPTX>
static __global__ void __launch_bounds__(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1)
k_nano_hc_ext(const float * __restrict__ u_a,
              const float * __restrict__ u_b,
              const float * __restrict__ u,
              const float * __restrict__ p_mix,
              const float * __restrict__ w,
              const float * __restrict__ streams_in,
              const float * __restrict__ next_mix,
              const float * __restrict__ read_w0,
              const float * __restrict__ norm_w0,
              const float * __restrict__ read_w1,
              const float * __restrict__ norm_w1,
              float       * __restrict__ dst,
              float       * __restrict__ p_mix_next,
              float       * __restrict__ out0,
              float       * __restrict__ out1,
              int8_t      * __restrict__ Xq,
              float       * __restrict__ Xs,
              const int                  E,
              const float                eps0,
              const float                eps1) {
    const int tid      = (int) threadIdx.x;
    const int tok      = (int) blockIdx.x;
    const int base_col = tok * E;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if constexpr (HAS_WRITE) {
        w0 = w[0]; w1 = w[1]; w2 = w[2];
    }

    const float r00 = read_w0[0], r01 = read_w0[1], r02 = read_w0[2];
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f;
    if constexpr (HAS_READ1) {
        r10 = read_w1[0]; r11 = read_w1[1]; r12 = read_w1[2];
    }

    float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f;
    float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f;
    float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f;
    if constexpr (HAS_MIX) {
        m00 = next_mix[0]; m01 = next_mix[1]; m02 = next_mix[2];
        m10 = next_mix[3]; m11 = next_mix[4]; m12 = next_mix[5];
        m20 = next_mix[6]; m21 = next_mix[7]; m22 = next_mix[8];
    }

    float y0_reg[MAX_ITERS];
    float y1_reg[HAS_READ1 ? MAX_ITERS : 1];
    float sum_sq0 = 0.0f;
    float sum_sq1 = 0.0f;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * GGML_CUDA_HC_FUSE_BLOCK_DIM;
        if (e < E) {
            const int col = base_col + e;
            const int off = col * GGML_CUDA_HC_FUSE_STREAMS;
            float d0, d1, d2;
            if constexpr (HAS_WRITE) {
                const float ue = HAS_PREADD ? __fadd_rn(u_a[col], u_b[col]) : u[col];
                d0 = __fadd_rn(p_mix[off + 0], __fmul_rn(w0, ue));
                d1 = __fadd_rn(p_mix[off + 1], __fmul_rn(w1, ue));
                d2 = __fadd_rn(p_mix[off + 2], __fmul_rn(w2, ue));
                dst[off + 0] = d0;
                dst[off + 1] = d1;
                dst[off + 2] = d2;
            } else {
                d0 = streams_in[off + 0];
                d1 = streams_in[off + 1];
                d2 = streams_in[off + 2];
            }

            if constexpr (HAS_MIX) {
                p_mix_next[off + 0] = m00 * d0 + m01 * d1 + m02 * d2;
                p_mix_next[off + 1] = m10 * d0 + m11 * d1 + m12 * d2;
                p_mix_next[off + 2] = m20 * d0 + m21 * d1 + m22 * d2;
            }

            const float y0 = r00 * d0 + r01 * d1 + r02 * d2;
            y0_reg[it] = y0;
            sum_sq0 += y0 * y0;

            if constexpr (HAS_READ1) {
                const float y1 = r10 * d0 + r11 * d1 + r12 * d2;
                y1_reg[it] = y1;
                sum_sq1 += y1 * y1;
            }
        }
    }

    __shared__ float s_sum0[GGML_CUDA_HC_FUSE_BLOCK_DIM / WARP_SIZE];
    sum_sq0 = block_reduce<block_reduce_method::SUM, GGML_CUDA_HC_FUSE_BLOCK_DIM>(sum_sq0, s_sum0);
    const float scale0 = rsqrtf(sum_sq0 / (float) E + eps0);

    float scale1 = 0.0f;
    if constexpr (HAS_READ1) {
        __shared__ float s_sum1[GGML_CUDA_HC_FUSE_BLOCK_DIM / WARP_SIZE];
        sum_sq1 = block_reduce<block_reduce_method::SUM, GGML_CUDA_HC_FUSE_BLOCK_DIM>(sum_sq1, s_sum1);
        scale1 = rsqrtf(sum_sq1 / (float) E + eps1);
    }

    __shared__ float s_out[EMIT_S128 ? GGML_CUDA_NANO_HC_EXT_S128_MAX_EMBD : 1];

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int e = tid + it * GGML_CUDA_HC_FUSE_BLOCK_DIM;
        if (e < E) {
            const float v0 = (scale0 * y0_reg[it]) * norm_w0[e];
            out0[base_col + e] = v0;
            if constexpr (EMIT_S128) {
                s_out[e] = v0;
            }
            if constexpr (HAS_READ1) {
                out1[base_col + e] = (scale1 * y1_reg[it]) * norm_w1[e];
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (EMIT_S128) {
        __syncthreads();
        const int nblocks = E >> 8;
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        if (warp < nblocks) {
            const float * p = s_out + warp * 256 + lane * 8;
            const float x[8] = { p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7] };
            nano_s128_rot256_quant_warp<QPTX>(x, Xq, Xs, E, tok, warp, lane);
        }
    }
#else
    GGML_UNUSED_VARS(Xq, Xs);
#endif
}

template <int MAX_ITERS, bool HAS_WRITE, bool HAS_PREADD, bool HAS_READ1, bool HAS_MIX, bool EMIT_S128>
static void nhce_launch_qptx(
        const ggml_cuda_nano_hc_ext_match & m,
        int8_t * Xq, float * Xs, bool qptx, cudaStream_t stream) {
    const dim3 grid((unsigned int) m.n_tokens, 1, 1);
    const dim3 block(GGML_CUDA_HC_FUSE_BLOCK_DIM, 1, 1);
    const float * u_a     = m.u_a     ? (const float *) m.u_a->data     : nullptr;
    const float * u_b     = m.u_b     ? (const float *) m.u_b->data     : nullptr;
    const float * u       = m.u       ? (const float *) m.u->data       : nullptr;
    const float * p_mix   = m.p_mix   ? (const float *) m.p_mix->data   : nullptr;
    const float * w       = m.w       ? (const float *) m.w->data       : nullptr;
    const float * streams = m.streams ? (const float *) m.streams->data : nullptr;
    const float * mix     = m.mix     ? (const float *) m.mix->data     : nullptr;
    const float * read_w0 = (const float *) m.read_w0->data;
    const float * norm_w0 = (const float *) m.norm_w0->data;
    const float * read_w1 = m.read_w1 ? (const float *) m.read_w1->data : nullptr;
    const float * norm_w1 = m.norm_w1 ? (const float *) m.norm_w1->data : nullptr;
    float       * dst     = m.dst        ? (float *) m.dst->data        : nullptr;
    float       * pm_next = m.p_mix_next ? (float *) m.p_mix_next->data : nullptr;
    float       * out0    = (float *) m.out0->data;
    float       * out1    = m.out1       ? (float *) m.out1->data       : nullptr;

    if constexpr (EMIT_S128) {
        if (qptx) {
            k_nano_hc_ext<MAX_ITERS, HAS_WRITE, HAS_PREADD, HAS_READ1, HAS_MIX, true, true><<<grid, block, 0, stream>>>(
                    u_a, u_b, u, p_mix, w, streams, mix, read_w0, norm_w0, read_w1, norm_w1,
                    dst, pm_next, out0, out1, Xq, Xs, (int) m.n_embd, m.eps0, m.eps1);
            return;
        }
    }
    k_nano_hc_ext<MAX_ITERS, HAS_WRITE, HAS_PREADD, HAS_READ1, HAS_MIX, EMIT_S128, false><<<grid, block, 0, stream>>>(
            u_a, u_b, u, p_mix, w, streams, mix, read_w0, norm_w0, read_w1, norm_w1,
            dst, pm_next, out0, out1, Xq, Xs, (int) m.n_embd, m.eps0, m.eps1);
}

// Keep template instantiation count compact: specialize the 3-iter (E<=3072) hot paths for S128 + features,
// and use a single generic 8-iter (E<=8192, no S128) path for wider hidden dims.
template <bool HAS_WRITE, bool HAS_PREADD, bool HAS_READ1, bool HAS_MIX>
static void nhce_dispatch_iters(
        const ggml_cuda_nano_hc_ext_match & m,
        bool emit_s128, int8_t * Xq, float * Xs, bool qptx, cudaStream_t stream) {
    if (m.n_embd <= 3 * GGML_CUDA_HC_FUSE_BLOCK_DIM) {
        if (emit_s128) {
            nhce_launch_qptx<3, HAS_WRITE, HAS_PREADD, HAS_READ1, HAS_MIX, true>(m, Xq, Xs, qptx, stream);
        } else {
            nhce_launch_qptx<3, HAS_WRITE, HAS_PREADD, HAS_READ1, HAS_MIX, false>(m, nullptr, nullptr, false, stream);
        }
    } else {
        nhce_launch_qptx<8, HAS_WRITE, HAS_PREADD, HAS_READ1, HAS_MIX, false>(m, nullptr, nullptr, false, stream);
    }
}

static void nhce_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_hc_ext_match & m,
        bool emit_s128, int8_t * Xq, float * Xs) {
    cudaStream_t stream = ctx.stream();
    const bool qptx = emit_s128 && ggml_cuda_amp_qptx_on();

    nhce_register_atexit();
    nhce_init_logged();
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        if (ggml_log_once(g_nano_hc_ext_logged[ctx.device])) {
            GGML_LOG_INFO("%s: [NANO-HC-EXT] GGML_CUDA_NANO_HC_FUSE_EXT=1 ENGAGED on CUDA%d (E=%lld, T=%lld, write=%d, preadd=%d, read1=%d, mix=%d(post=%d), s128=%d, nodes=%d)\n",
                    __func__, ctx.device, (long long) m.n_embd, (long long) m.n_tokens,
                    (int) m.has_write, (int) m.has_preadd, (int) m.has_read1,
                    (int) m.has_mix, (int) m.mix_is_post, (int) emit_s128, m.n_nodes);
        }
        if (emit_s128 && ggml_log_once(g_nano_hc_ext_s128_logged[ctx.device])) {
            GGML_LOG_INFO("%s: [NANO-HC-EXT] S128 ENGAGED on CUDA%d (E=%lld, T=%lld, write=%d, preadd=%d, read1=%d, postmix=%d)\n",
                    __func__, ctx.device, (long long) m.n_embd, (long long) m.n_tokens,
                    (int) m.has_write, (int) m.has_preadd, (int) m.has_read1, (int) m.mix_is_post);
        }
    }

    g_nhce_cnt_total.fetch_add(1, std::memory_order_relaxed);
    if (m.has_write) {
        g_nhce_cnt_write.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nhce_cnt_readonly.fetch_add(1, std::memory_order_relaxed);
    }
    if (m.has_preadd) {
        g_nhce_cnt_preadd.fetch_add(1, std::memory_order_relaxed);
    }
    if (m.has_read1) {
        g_nhce_cnt_read1.fetch_add(1, std::memory_order_relaxed);
    }
    if (m.has_mix) {
        if (m.mix_is_post) {
            g_nhce_cnt_postmix.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_nhce_cnt_premix.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (emit_s128) {
        g_nhce_cnt_s128.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nhce_cnt_nos128.fetch_add(1, std::memory_order_relaxed);
    }
    if (m.n_embd > 3 * GGML_CUDA_HC_FUSE_BLOCK_DIM) {
        g_nhce_cnt_wide8.fetch_add(1, std::memory_order_relaxed);
    }

    const int mask = (m.has_write  ? 8 : 0) |
                     (m.has_preadd ? 4 : 0) |
                     (m.has_read1  ? 2 : 0) |
                     (m.has_mix    ? 1 : 0);
    switch (mask) {
        // Standalone read paths (has_write=0, has_preadd=0)
        case 0:  nhce_dispatch_iters<false, false, false, false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 1:  nhce_dispatch_iters<false, false, false, true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 2:  nhce_dispatch_iters<false, false, true,  false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 3:  nhce_dispatch_iters<false, false, true,  true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        // Write paths without pre-add (has_write=1, has_preadd=0)
        case 8:  nhce_dispatch_iters<true,  false, false, false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 9:  nhce_dispatch_iters<true,  false, false, true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 10: nhce_dispatch_iters<true,  false, true,  false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 11: nhce_dispatch_iters<true,  false, true,  true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        // Write paths with pre-add (has_write=1, has_preadd=1)
        case 12: nhce_dispatch_iters<true,  true,  false, false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 13: nhce_dispatch_iters<true,  true,  false, true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 14: nhce_dispatch_iters<true,  true,  true,  false>(m, emit_s128, Xq, Xs, qptx, stream); break;
        case 15: nhce_dispatch_iters<true,  true,  true,  true >(m, emit_s128, Xq, Xs, qptx, stream); break;
        default: break;
    }
    CUDA_CHECK(cudaGetLastError());
    if (emit_s128) {
        ctx.fusion_stats.ai_prep_runs++;
    }
}

} // namespace

bool ggml_cuda_nano_hc_ext_enabled() {
    static const bool on = ggml_cuda_nano_hc_ext_parse_env(getenv("GGML_CUDA_NANO_HC_FUSE_EXT"));
    return on;
}

int ggml_cuda_try_fuse_nano_hc_ext(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_nano_hc_ext_enabled() || !ggml_cuda_hc_fuse_enabled()) {
        return 0;
    }
    if ((ctx.curr_stream_no != 0 && ctx.curr_stream_no != 1) || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }

    ggml_cuda_nano_hc_ext_match m;
    const int n_nodes = ggml_cuda_match_nano_hc_ext(cgraph, i, m);
    if (n_nodes < 4) {
        return 0;
    }

    const bool want_s128 =
        ctx.curr_stream_no == 0 &&
        m.n_embd <= GGML_CUDA_NANO_HC_EXT_S128_MAX_EMBD && (m.n_embd & 255) == 0 &&
        m.n_tokens >= 1 && m.n_tokens <= GGML_CUDA_HC_FUSE_MAX_TOK &&
        nano_s128_has_ai65nl_consumer(cgraph, i + n_nodes, m.out0, (int) m.n_tokens, 96);

    // Only intercept when at least one extended capability applies; leave plain WRN/WMRN/RN to hc-fuse.cu.
    const bool has_struct_ext = m.has_preadd || m.has_read1 || m.mix_is_post;
    if (!has_struct_ext && !want_s128) {
        return 0;
    }
    if (!nhce_validate_ptrs(ctx, m)) {
        return 0;
    }

    int8_t * Xq = nullptr;
    float  * Xs = nullptr;
    const bool emit_s128 = want_s128 &&
        nano_s128_reserve_prep_cache(ctx, m.out0, (int) m.n_tokens, (int) m.n_embd, Xq, Xs);
    if (!has_struct_ext && !emit_s128) {
        return 0;
    }

    nhce_launch(ctx, m, emit_s128, Xq, Xs);
    return n_nodes - 1;
}

void ggml_cuda_nano_hc_ext_add_alloc_deps(
        const ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_nano_hc_ext_enabled() || !ggml_cuda_hc_fuse_enabled() ||
            cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_nano_hc_ext_match m;
        const int n_nodes = ggml_cuda_match_nano_hc_ext(cgraph, i, m);
        if (n_nodes < 4) {
            continue;
        }
        ggml_tensor * last_out = (m.last_out_i >= 0 && m.last_out_i < cgraph->n_nodes)
            ? cgraph->nodes[m.last_out_i]
            : (m.out1 ? m.out1 : m.out0);
        if (last_out == nullptr) {
            continue;
        }
        const ggml_tensor * inputs[11] = {
            m.u_a, m.u_b, m.u, m.p_mix, m.w, m.streams, m.mix,
            m.read_w0, m.norm_w0, m.read_w1, m.norm_w1
        };
        for (const ggml_tensor * inp : inputs) {
            if (inp != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(inp), last_out);
            }
        }
        ggml_tensor * outputs[4] = { m.dst, m.p_mix_next, m.out0, m.out1 };
        for (ggml_tensor * out : outputs) {
            if (out != nullptr && out != last_out) {
                params->add_alloc_dep(params->user_data, out, last_out);
            }
        }
        i += n_nodes - 1;
    }
}
