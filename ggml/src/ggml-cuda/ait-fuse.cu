// Fused activation-prep kernels for AIT2/AIT3/AIT4 (k_ait_actq) and AIT5_U (rq4::quantize_act):
//   1. {UNARY(SILU), MUL} + k_ait_actq(W_down) + Y_down zeroing (0-ULP bit-exact)
//   2. {ADD, RMS_NORM, MUL} / {RMS_NORM, MUL} + 1..2 k_ait_actq(W0[, W1]) + optional AIT5_U ai_prep_cache
// Standalone CUDA TU (zero edits to common.cuh or ai4.cu).

#include "ait-fuse.cuh"
#include "ai4.cuh"
#include "ait.cuh"
#include "rq4.cuh"
#include "unary.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

static constexpr int    AIT_FUSE_MAX_NT       = 24;
static constexpr int    AIT_FUSE_MAX_K        = 17408;
static constexpr int    AIT_FUSE_RING_SLOTS   = 8;
static constexpr int    AIT_FUSE_SCAN         = 64;
static constexpr size_t AI5_PREP_CACHE_BYTES  = 256u << 10;

struct ait_fuse_slot {
    int8_t        * xq        = nullptr;
    float         * sa        = nullptr;
    size_t          xq_cap    = 0;
    size_t          sa_cap    = 0;
    uint64_t        epoch     = 0;
    cudaStream_t    stream    = nullptr;
    const float   * X         = nullptr;
    const uint8_t * W         = nullptr;
    const float   * Y_zero    = nullptr;
    int             M_zero    = 0;
    int             NT        = 0;
    int             K         = 0;
    int             k         = 0;
    bool            valid     = false;
};

struct ait_fuse_device_cache {
    std::mutex    mtx;
    ait_fuse_slot slots[AIT_FUSE_RING_SLOTS];
    int8_t      * pool_xq    = nullptr;
    float       * pool_sa    = nullptr;
    int           next_slot  = 0;
    int64_t       stat_swiglu    = 0;
    int64_t       stat_add_rms   = 0;
    int64_t       stat_rms       = 0;
    int64_t       stat_gdn_norm  = 0;
    int64_t       stat_ai5_prep  = 0;
    int64_t       stat_hits      = 0;
    int64_t       stat_misses    = 0;
    bool          logged_stats   = false;
};

static ait_fuse_device_cache g_ait_fuse_cache[GGML_CUDA_MAX_DEVICES];

static bool ait_fuse_stats_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT_FUSE_STATS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static bool ait_cg_env_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT_CG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static bool ait_need_zero_y(int64_t NT) {
    // ait_fast_nt (T <= 8) uses CTA atomicAdd into Y; ait_cg_run (T = 9..24 when GGML_CUDA_AIT_CG=1)
    // also zeroes Y in k_ait_actq_t. The default mid-T path (T = 9..24, GGML_CUDA_AIT_CG=0) overwrites Y directly.
    return NT <= 8 || ait_cg_env_enabled();
}

static bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool disjoint_or_same(const ggml_tensor * x, const ggml_tensor * y, const bool same_ok) {
    if (x == nullptr || y == nullptr || x->data == nullptr || y->data == nullptr) {
        return false;
    }
    const uintptr_t x0 = (uintptr_t) x->data;
    const uintptr_t y0 = (uintptr_t) y->data;
    const uintptr_t x1 = x0 + ggml_nbytes(x);
    const uintptr_t y1 = y0 + ggml_nbytes(y);
    return x1 <= y0 || y1 <= x0 || (same_ok && x0 == y0 && x1 == y1);
}

static bool ait_fuse_ctx_ok(ggml_backend_cuda_context & ctx) {
    return ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
           ctx.curr_stream_no == 0 && !ctx.scratch_borrowed &&
           ctx.stream_context().concurrent_events.empty();
}

static bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

static bool ait_fuse_reserve_slot(
        ggml_backend_cuda_context & ctx,
        const float               * X,
        const uint8_t             * W,
        const float               * Y_zero,
        int                         M_zero,
        int                         NT,
        int                         K,
        int                         k,
        ait_fuse_slot             & out_copy) {
    const size_t xq_slot_bytes = GGML_PAD((size_t) AIT_FUSE_MAX_NT * (size_t) AIT_FUSE_MAX_K, 256);
    const size_t sa_slot_bytes = GGML_PAD((size_t) AIT_FUSE_MAX_NT * (size_t) (AIT_FUSE_MAX_K / 512) * sizeof(float), 256);
    const size_t xq_bytes = (size_t) NT * (size_t) K;
    const size_t sa_bytes = (size_t) NT * (size_t) (K / 512) * sizeof(float);
    if (xq_bytes > xq_slot_bytes || sa_bytes > sa_slot_bytes) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    auto & dc = g_ait_fuse_cache[ctx.device];
    std::lock_guard<std::mutex> lock(dc.mtx);
    for (auto & s : dc.slots) {
        if (s.valid && s.stream == stream && s.epoch != ctx.graph_epoch) {
            s.valid = false;
        }
    }
    if (dc.pool_xq == nullptr) {
        // Never cudaMalloc inside CUDA graph capture; allocate all 8 persistent slots once on first eager eval.
        if (stream_is_capturing(stream)) {
            return false;
        }
        void * p_xq = nullptr;
        void * p_sa = nullptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&p_xq, xq_slot_bytes * AIT_FUSE_RING_SLOTS, ctx.device));
        CUDA_CHECK(ggml_cuda_device_malloc(&p_sa, sa_slot_bytes * AIT_FUSE_RING_SLOTS, ctx.device));
        dc.pool_xq = (int8_t *) p_xq;
        dc.pool_sa = (float  *) p_sa;
        for (int s = 0; s < AIT_FUSE_RING_SLOTS; ++s) {
            dc.slots[s].xq     = dc.pool_xq + (size_t) s * xq_slot_bytes;
            dc.slots[s].sa     = (float *) ((char *) dc.pool_sa + (size_t) s * sa_slot_bytes);
            dc.slots[s].xq_cap = xq_slot_bytes;
            dc.slots[s].sa_cap = sa_slot_bytes;
        }
    }
    int idx = -1;
    for (int off = 0; off < AIT_FUSE_RING_SLOTS; ++off) {
        const int cand = (dc.next_slot + off) % AIT_FUSE_RING_SLOTS;
        if (!dc.slots[cand].valid) {
            idx = cand;
            break;
        }
    }
    if (idx < 0) {
        idx = dc.next_slot % AIT_FUSE_RING_SLOTS;
    }
    dc.next_slot = (idx + 1) % AIT_FUSE_RING_SLOTS;
    auto & sl = dc.slots[idx];
    sl.epoch  = ctx.graph_epoch;
    sl.stream = stream;
    sl.X      = X;
    sl.W      = W;
    sl.Y_zero = Y_zero;
    sl.M_zero = M_zero;
    sl.NT     = NT;
    sl.K      = K;
    sl.k      = k;
    sl.valid  = true;
    out_copy  = sl;
    return true;
}

static bool ai5_prep_reserve(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * key,
        int64_t                     N,
        int                         K,
        int8_t                   *& q,
        float                    *& s) {
    static const bool cache_on = [] {
        const char * k = std::getenv("LLAMA_KAIFUSE");
        const char * p = std::getenv("GGML_CUDA_AI_PREP_CACHE");
        return (!k || std::atoi(k) != 0) && (!p || std::atoi(p) != 0);
    }();
    if (!cache_on || key == nullptr || key->data == nullptr || N <= 0 || N > 32 || (K & 255) != 0) {
        return false;
    }
    constexpr int xsh    = 1;
    constexpr int layout = xsh; // AI4_PREP_PLAIN (variant 0) | xsh=1
    const size_t ns      = (size_t) N * (size_t) (K >> 8);
    const size_t q_off   = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes   = q_off + (size_t) N * (size_t) K;
    if (bytes > AI5_PREP_CACHE_BYTES) {
        return false;
    }
    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
    for (auto & c : pc.entries) {
        if (c.epoch == ctx.graph_epoch && c.src1 == key && c.data == key->data &&
                c.n_rows == N && c.k == K && c.layout == layout && c.dev == ctx.device) {
            e = &c;
            break;
        }
    }
    if (e == nullptr) {
        e = &pc.entries[0];
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (c.last_use < e->last_use) {
                e = &c;
            }
        }
    }
    if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
        if (stream_is_capturing(ctx.stream())) {
            return false;
        }
        if (e->ptr != nullptr) {
            pc.retired.push_back({ e->ptr, e->cap, e->dev });
        }
        const size_t alloc_sz = std::max(AI5_PREP_CACHE_BYTES, bytes);
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
        e->cap = alloc_sz;
        e->dev = ctx.device;
    }
    e->src1     = key;
    e->data     = key->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = N;
    e->k        = K;
    e->layout   = layout;
    e->last_use = ++pc.tick;
    s = (float *) e->ptr;
    q = (int8_t *) (e->ptr + q_off);
    return true;
}

static bool is_local_ait_mm(const ggml_backend_cuda_context & ctx, const ggml_tensor * n,
                            const ggml_tensor * act, int & rate_out) {
    if (n == nullptr || n->op != GGML_OP_MUL_MAT || n->src[1] != act || n->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    const int k = ggml_ait_rate(w->type);
    if (k < 2 || k > 4) {
        return false;
    }
    if (w->buffer == nullptr || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(n) || n->type != GGML_TYPE_F32 ||
            (((uintptr_t) n->data & 15) != 0)) {
        return false;
    }
    const int64_t K = w->ne[0], M = w->ne[1];
    if (K != act->ne[0] || K % 1024 != 0 || M % 32 != 0 || M < 1024 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    rate_out = k;
    return true;
}

static bool is_local_ai5_mm(const ggml_backend_cuda_context & ctx, const ggml_tensor * n, const ggml_tensor * act) {
    if (n == nullptr || n->op != GGML_OP_MUL_MAT || n->src[1] != act || n->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    if (w->type != GGML_TYPE_AIT5_U) {
        return false;
    }
    if (w->buffer == nullptr || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
        return false;
    }
    return ggml_is_contiguous(w) && w->ne[0] == act->ne[0] && (w->ne[0] % 256) == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1: Fused {UNARY(SILU), MUL} + k_ait_actq(W_down) + optional Y_zero
// 0-ULP bit-identical to unary_gated_op_kernel<op_silu> + k_ait_actq.
// ---------------------------------------------------------------------------------------------------------------------
template <bool WRITE_F32>
static __global__ void __launch_bounds__(64) k_swiglu_ait_actq(
        const float   * __restrict__ gate,
        const float   * __restrict__ up,
        const uint8_t * __restrict__ W,
        float         * __restrict__ dst_f32,
        int8_t        * __restrict__ XQ,
        float         * __restrict__ SA,
        float         * __restrict__ Y_zero,
        const int M, const int K, const int k, const int NT) {
    const int S = K / 512, n = blockIdx.x / S, ks = blockIdx.x - n * S;
    const int h = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int k0 = ks * 512 + h * 256 + l * 8;
    const int64_t off = (int64_t) n * K + k0;

    const float4 g0 = *reinterpret_cast<const float4 *>(gate + off);
    const float4 g1 = *reinterpret_cast<const float4 *>(gate + off + 4);
    const float4 u0 = *reinterpret_cast<const float4 *>(up + off);
    const float4 u1 = *reinterpret_cast<const float4 *>(up + off + 4);
    const float ga[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    const float ua[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };

    float v[8];
    float x_out[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float x = ggml_cuda_op_silu_single(ga[q]) * ua[q];
        x_out[q] = x;
        v[q] = ai4_dev_sign_neg(l * 8 + q) ? -x : x;
    }
    if constexpr (WRITE_F32) {
        *reinterpret_cast<float4 *>(dst_f32 + off)     = make_float4(x_out[0], x_out[1], x_out[2], x_out[3]);
        *reinterpret_cast<float4 *>(dst_f32 + off + 4) = make_float4(x_out[4], x_out[5], x_out[6], x_out[7]);
    }
    ai4_dev_fwht256(v);
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (1.0f / 16.0f) * ait_dev_col_scale(W, K, k, k0 + q);
        a = fmaxf(a, fabsf(v[q]));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    }
    __shared__ float wm[2];
    if (l == 0) {
        wm[h] = a;
    }
    __syncthreads();
    a = fmaxf(wm[0], wm[1]);
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    if (threadIdx.x == 0) {
        SA[n * S + ks] = a / 127.0f * (1.0f / 64.0f);
    }
    const int tb = l & 3;
    int8_t * dst = XQ + ((int64_t) (k0 / 32) * NT + n) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t lo = (uint8_t) (int8_t) __float2int_rn(v[2 * q] * id);
        const uint32_t hi = (uint8_t) (int8_t) __float2int_rn(v[2 * q + 1] * id);
        *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo | (hi << 8));
    }
    if (Y_zero != nullptr) {
        float4 * y4 = reinterpret_cast<float4 *>(Y_zero);
        const int n4 = (NT * M) >> 2;
        for (int i = blockIdx.x * 64 + threadIdx.x; i < n4; i += gridDim.x * 64) {
            y4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2: Single-pass register-cached {ADD?, RMS_NORM, MUL} + 0..2 AIT k_ait_actq + optional AIT5_U ai_prep_cache
// Grid: NT blocks (1 CTA/token), blockDim.x = (K / 256) * 32 (640 threads = 20 warps for K = 5120).
// Each warp owns exactly one 256-col FWHT block; pairs of warps (2*ks, 2*ks+1) form one 512-col AIT slice.
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void ait_quant_from_rot(
        const float (&rot)[8],
        const uint8_t * __restrict__ W,
        int8_t * __restrict__ XQ,
        float  * __restrict__ SA,
        float  * __restrict__ wm,
        const int n, const int h, const int l, const int ks, const int k0,
        const int NT, const int K, const int k, const int S) {
    float v[8];
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = rot[q] * ((1.0f / 16.0f) * ait_dev_col_scale(W, K, k, k0 + q));
        a = fmaxf(a, fabsf(v[q]));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    }
    if (l == 0) {
        wm[h] = a;
    }
    __syncthreads();
    a = fmaxf(wm[2 * ks], wm[2 * ks + 1]);
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    if ((h & 1) == 0 && l == 0) {
        SA[n * S + ks] = a / 127.0f * (1.0f / 64.0f);
    }
    const int tb = l & 3;
    int8_t * dst = XQ + ((int64_t) (k0 / 32) * NT + n) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t lo = (uint8_t) (int8_t) __float2int_rn(v[2 * q] * id);
        const uint32_t hi = (uint8_t) (int8_t) __float2int_rn(v[2 * q + 1] * id);
        *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo | (hi << 8));
    }
}

template <bool HAS_ADD, int N_AIT, bool WRITE_NORM, bool WRITE_AI5>
static __global__ void __launch_bounds__(1024) k_add_rms_norm_mul_ait_actq(
        const float   * __restrict__ a,
        const float   * __restrict__ b,
        float         * __restrict__ sum_out,
        const float   * __restrict__ gamma,
        float         * __restrict__ norm_out,
        const float                  eps,
        const uint8_t * __restrict__ W0, const int k0_rate, int8_t * __restrict__ XQ0, float * __restrict__ SA0, float * __restrict__ Y0, const int M0,
        const uint8_t * __restrict__ W1, const int k1_rate, int8_t * __restrict__ XQ1, float * __restrict__ SA1, float * __restrict__ Y1, const int M1,
        int8_t        * __restrict__ ai5_q,
        float         * __restrict__ ai5_s,
        const int K, const int NT) {
    // Helper CTAs (blockIdx.x >= NT) zero Y0/Y1 with float4 in parallel with norm+FWHT+quant on CTAs 0..NT-1.
    if ((int) blockIdx.x >= NT) {
        if constexpr (N_AIT > 0) {
            const int z_stride = ((int) gridDim.x - NT) * (int) blockDim.x;
            const int z_tid    = ((int) blockIdx.x - NT) * (int) blockDim.x + (int) threadIdx.x;
            if (Y0 != nullptr) {
                float4 * y0_4 = reinterpret_cast<float4 *>(Y0);
                const int n4  = (NT * M0) >> 2;
                for (int i = z_tid; i < n4; i += z_stride) {
                    y0_4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if constexpr (N_AIT == 2) {
                if (Y1 != nullptr) {
                    float4 * y1_4 = reinterpret_cast<float4 *>(Y1);
                    const int n4  = (NT * M1) >> 2;
                    for (int i = z_tid; i < n4; i += z_stride) {
                        y1_4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
        }
        return;
    }

    const int n  = blockIdx.x;
    const int nw = blockDim.x >> 5;   // K / 256 (<= 32)
    const int h  = threadIdx.x >> 5;  // 0 .. nw - 1
    const int l  = threadIdx.x & 31;
    const int ks = h >> 1;
    const int S  = K / 512;
    const int col0 = h * 256 + l * 8;
    const int64_t row_off = (int64_t) n * K + col0;

    // 1. Load a (+ b), write residual sum_out, accumulate sum of squares in registers
    const float4 a0 = *reinterpret_cast<const float4 *>(a + row_off);
    const float4 a1 = *reinterpret_cast<const float4 *>(a + row_off + 4);
    float xi[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    if constexpr (HAS_ADD) {
        const float4 b0 = *reinterpret_cast<const float4 *>(b + row_off);
        const float4 b1 = *reinterpret_cast<const float4 *>(b + row_off + 4);
        xi[0] += b0.x; xi[1] += b0.y; xi[2] += b0.z; xi[3] += b0.w;
        xi[4] += b1.x; xi[5] += b1.y; xi[6] += b1.z; xi[7] += b1.w;
        *reinterpret_cast<float4 *>(sum_out + row_off)     = make_float4(xi[0], xi[1], xi[2], xi[3]);
        *reinterpret_cast<float4 *>(sum_out + row_off + 4) = make_float4(xi[4], xi[5], xi[6], xi[7]);
    }

    float sq = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        sq += xi[q] * xi[q];
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, m);
    }
    __shared__ float sm[32];
    if (l == 0) {
        sm[h] = sq;
    }
    __syncthreads();
    if (h == 0) {
        float w = (l < nw) ? sm[l] : 0.0f;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            w += __shfl_xor_sync(0xffffffffu, w, m);
        }
        if (l == 0) {
            sm[0] = rsqrtf(w / (float) K + eps);
        }
    }
    __syncthreads();
    const float scale = sm[0];

    // 2. Multiply by scale * gamma, optionally write norm_out
    const float4 g0 = *reinterpret_cast<const float4 *>(gamma + col0);
    const float4 g1 = *reinterpret_cast<const float4 *>(gamma + col0 + 4);
    const float ga[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float vn[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        vn[q] = scale * xi[q] * ga[q];
    }
    if constexpr (WRITE_NORM) {
        *reinterpret_cast<float4 *>(norm_out + row_off)     = make_float4(vn[0], vn[1], vn[2], vn[3]);
        *reinterpret_cast<float4 *>(norm_out + row_off + 4) = make_float4(vn[4], vn[5], vn[6], vn[7]);
    }

    // 3. Optional AIT5_U H256 prep into ctx.ai_prep_cache
    if constexpr (WRITE_AI5) {
        float v5[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            v5[q] = vn[q];
        }
        rq4::quantize_act_regs<false, false, false>(v5, h, ai5_q, ai5_s, K, n);
    }

    // 4. Optional AIT2/3/4 prep (1 or 2 weights sharing ONE FWHT256!)
    if constexpr (N_AIT > 0) {
        float rot[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            rot[q] = ai4_dev_sign_neg(l * 8 + q) ? -vn[q] : vn[q];
        }
        ai4_dev_fwht256(rot);
        ait_quant_from_rot(rot, W0, XQ0, SA0, sm, n, h, l, ks, col0, NT, K, k0_rate, S);
        if constexpr (N_AIT == 2) {
            __syncthreads();
            ait_quant_from_rot(rot, W1, XQ1, SA1, sm, n, h, l, ks, col0, NT, K, k1_rate, S);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 3: Single-pass 1-warp-per-2-heads GDN output gated RMSNorm + optional AIT5_U ai_prep_cache
// Matches: RMS_NORM(x [128, H, NT]) -> MUL(w [128]) -> MUL(silu(z [128, H, NT])) -> RESHAPE_2D([128*H, NT]) -> AIT5_U
// Lanes 0..15 own head 2*blk (8 floats/lane = 128); lanes 16..31 own head 2*blk+1 (8 floats/lane = 128).
// Half-warp RMS reduction (m = 8,4,2,1) requires zero shared memory and zero __syncthreads(), and leaves v[0..7]
// in exact lane*8+0..7 order for rq4::quantize_act_regs!
// ---------------------------------------------------------------------------------------------------------------------
template <bool WRITE_AI5>
static __global__ void __launch_bounds__(32) k_gdn_norm_gate_ai5(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ z,
        float       * __restrict__ dst_f32,
        int8_t      * __restrict__ ai5_q,
        float       * __restrict__ ai5_s,
        const float                eps,
        const int                  H,
        const int                  NT) {
    const int nblocks = H >> 1; // H / 2 pairs of 128-element heads (= K / 256)
    const int n       = (int) blockIdx.x / nblocks;
    const int blk     = (int) blockIdx.x - n * nblocks;
    if (n >= NT) {
        return;
    }
    const int l       = threadIdx.x & 31;
    const int w_col   = (l & 15) * 8;
    const int K       = H * 128;
    const int64_t off = (int64_t) n * K + blk * 256 + l * 8;

    const float4 x0 = *reinterpret_cast<const float4 *>(x + off);
    const float4 x1 = *reinterpret_cast<const float4 *>(x + off + 4);
    const float xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };

    float sq = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        sq += xa[q] * xa[q];
    }
    // Half-warp reduction: lanes 0..15 reduce head 2*blk; lanes 16..31 reduce head 2*blk+1 independently.
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, m);
    }
    const float scale = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float4 w0 = *reinterpret_cast<const float4 *>(w + w_col);
    const float4 w1 = *reinterpret_cast<const float4 *>(w + w_col + 4);
    const float wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };

    const float4 z0 = *reinterpret_cast<const float4 *>(z + off);
    const float4 z1 = *reinterpret_cast<const float4 *>(z + off + 4);
    const float za[8] = { z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w };

    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = (scale * xa[q]) * wa[q] * ggml_cuda_op_silu_single(za[q]);
    }
    *reinterpret_cast<float4 *>(dst_f32 + off)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4 *>(dst_f32 + off + 4) = make_float4(v[4], v[5], v[6], v[7]);

    if constexpr (WRITE_AI5) {
        rq4::quantize_act_regs<false, false, false>(v, blk, ai5_q, ai5_s, K, n);
    }
}

static bool tensor_has_other_uses(const ggml_cgraph * g, int after, const ggml_tensor * t,
                                  const ggml_tensor * skip0, const ggml_tensor * skip1 = nullptr) {
    if (t == nullptr || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }
    if (g->n_nodes > 0 && g->nodes[g->n_nodes - 1] == t) {
        return true;
    }
    for (int j = after + 1; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n == skip0 || n == skip1) {
            continue;
        }
        if (n->view_src == t) {
            return true;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == t) {
                return true;
            }
        }
    }
    return false;
}

static bool try_norm_ait_common(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        const ggml_tensor         * add,   // nullptr if plain RMS_NORM + MUL
        const ggml_tensor         * rms,
        const ggml_tensor         * mul,
        int                         mul_idx,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    const ggml_tensor * gamma = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    const ggml_tensor * a     = add ? add->src[0] : rms->src[0];
    const ggml_tensor * b     = add ? add->src[1] : nullptr;
    if (gamma == nullptr || a == nullptr || (add && b == nullptr) || gamma == rms) {
        return false;
    }
    if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
            (add && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) ||
                     add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add))) ||
            rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
            mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(gamma)) {
        return false;
    }
    const int64_t K  = mul->ne[0];
    const int64_t NT = ggml_nrows(mul);
    if (K < 512 || K > 8192 || (K % 512) != 0 || NT < 1 || NT > AIT_FUSE_MAX_NT ||
            gamma->ne[0] != K || ggml_nrows(gamma) != 1) {
        return false;
    }
    if (add) {
        if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(mul, add)) {
            return false;
        }
        if (!disjoint_or_same(add, mul, false) || !disjoint_or_same(add, gamma, false) ||
                !disjoint_or_same(mul, gamma, false) ||
                !disjoint_or_same(add, a, true) || !disjoint_or_same(add, b, true) ||
                !disjoint_or_same(mul, a, true) || !disjoint_or_same(mul, b, true)) {
            return false;
        }
    } else {
        if (!ggml_are_same_shape(a, mul) ||
                !disjoint_or_same(mul, gamma, false) || !disjoint_or_same(mul, a, true)) {
            return false;
        }
    }
    if (((uintptr_t) a->data & 15) != 0 || (add && ((uintptr_t) b->data & 15) != 0) ||
            (add && ((uintptr_t) add->data & 15) != 0) ||
            ((uintptr_t) gamma->data & 15) != 0 || ((uintptr_t) mul->data & 15) != 0) {
        return false;
    }

    // Scan forward in look_graph for AIT2/3/4 and AIT5_U MUL_MAT consumers of mul.
    const ggml_cgraph * lg = look_graph ? look_graph : cgraph;
    const int extra = (look_skip_begin >= 0 && look_skip_end >= look_skip_begin &&
                       look_skip_begin <= mul_idx + 1 + AIT_FUSE_SCAN)
            ? (look_skip_end - look_skip_begin + 1) : 0;
    const int end = std::min(lg->n_nodes, mul_idx + 1 + AIT_FUSE_SCAN + extra);

    const ggml_tensor * mm[2] = { nullptr, nullptr };
    int mm_k[2] = { 0, 0 };
    int n_ait = 0;
    bool has_ai5 = false;

    auto intervening_overlaps = [&](int first_j, int target_j, const ggml_tensor * target) -> bool {
        for (int u = first_j; u < target_j; ++u) {
            if (u >= look_skip_begin && u <= look_skip_end) {
                continue;
            }
            const ggml_tensor * un = lg->nodes[u];
            if (un->op != GGML_OP_NONE && un->op != GGML_OP_RESHAPE && un->op != GGML_OP_VIEW &&
                    un->op != GGML_OP_PERMUTE && un->op != GGML_OP_TRANSPOSE) {
                if (ranges_overlap(un, target)) {
                    return true;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (un->src[s] != nullptr && ranges_overlap(un->src[s], target)) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    for (int j = mul_idx + 1; j < end; ++j) {
        if (j >= look_skip_begin && j <= look_skip_end) {
            continue;
        }
        const ggml_tensor * n = lg->nodes[j];
        int rk = 0;
        if (n_ait < 2 && is_local_ait_mm(ctx, n, mul, rk)) {
            // Ensure mm output Y does not alias any input or intervening compute node before mm executes
            if (!ranges_overlap(n, a) && (!add || (!ranges_overlap(n, b) && !ranges_overlap(n, add))) &&
                    !ranges_overlap(n, gamma) && !ranges_overlap(n, mul) &&
                    (n_ait == 0 || !ranges_overlap(n, mm[0])) &&
                    !intervening_overlaps(mul_idx + 1, j, n)) {
                mm[n_ait]   = n;
                mm_k[n_ait] = rk;
                n_ait++;
            }
            continue;
        }
        if (!has_ai5 && is_local_ai5_mm(ctx, n, mul)) {
            has_ai5 = true;
            continue;
        }
        // Stop scanning if a compute node overwrites mul
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE &&
                ranges_overlap(n, mul)) {
            break;
        }
    }

    if (n_ait == 0 && !has_ai5) {
        // If no AIT or AIT5 consumer, still fuse {ADD, RMS_NORM, MUL} (register-cached single pass!)
        if (!add) {
            return false;
        }
    }

    int8_t * ai5_q = nullptr;
    float  * ai5_s = nullptr;
    if (has_ai5 && !ai5_prep_reserve(ctx, mul, NT, (int) K, ai5_q, ai5_s)) {
        has_ai5 = false;
    }

    const bool zero_y = ait_need_zero_y(NT);
    ait_fuse_slot sl0{}, sl1{};
    bool has_sl0 = false;
    bool has_sl1 = false;
    if (n_ait >= 1) {
        has_sl0 = ait_fuse_reserve_slot(ctx, (const float *) mul->data, (const uint8_t *) mm[0]->src[0]->data,
                                        zero_y ? (const float *) mm[0]->data : nullptr,
                                        zero_y ? (int) mm[0]->src[0]->ne[1] : 0, (int) NT, (int) K, mm_k[0], sl0);
        if (!has_sl0) {
            n_ait = 0;
        }
    }
    if (n_ait == 2) {
        has_sl1 = ait_fuse_reserve_slot(ctx, (const float *) mul->data, (const uint8_t *) mm[1]->src[0]->data,
                                        zero_y ? (const float *) mm[1]->data : nullptr,
                                        zero_y ? (int) mm[1]->src[0]->ne[1] : 0, (int) NT, (int) K, mm_k[1], sl1);
        if (!has_sl1) {
            n_ait = 1;
        }
    }
    if (n_ait == 0 && !has_ai5 && !add) {
        return false;
    }

    float eps = 0.0f;
    std::memcpy(&eps, rms->op_params, sizeof(float));

    // Always write norm_out so any consumer that misses the cache (e.g. side/aux stream) still reads exact f32.
    const bool write_norm = true;
    const int threads = (int) (K / 256) * 32;
    cudaStream_t stream = ctx.stream();

    const float   * a_p   = (const float *) a->data;
    const float   * b_p   = add ? (const float *) b->data : nullptr;
    float         * sum_p = add ? (float *) add->data : nullptr;
    const float   * g_p   = (const float *) gamma->data;
    float         * n_p   = (float *) mul->data;
    const uint8_t * W0    = has_sl0 ? sl0.W : nullptr;
    int8_t        * XQ0   = has_sl0 ? sl0.xq : nullptr;
    float         * SA0   = has_sl0 ? sl0.sa : nullptr;
    float         * Y0    = (has_sl0 && zero_y) ? (float *) mm[0]->data : nullptr;
    const int       M0    = (has_sl0 && zero_y) ? sl0.M_zero : 0;
    const uint8_t * W1    = has_sl1 ? sl1.W : nullptr;
    int8_t        * XQ1   = has_sl1 ? sl1.xq : nullptr;
    float         * SA1   = has_sl1 ? sl1.sa : nullptr;
    float         * Y1    = (has_sl1 && zero_y) ? (float *) mm[1]->data : nullptr;
    const int       M1    = (has_sl1 && zero_y) ? sl1.M_zero : 0;
    const unsigned  grid_x = (Y0 != nullptr || Y1 != nullptr) ? (unsigned) (NT + 64) : (unsigned) NT;

    auto launch = [&](auto tag_add, auto tag_nait, auto tag_wn, auto tag_ai5) {
        k_add_rms_norm_mul_ait_actq<decltype(tag_add)::value, decltype(tag_nait)::value, decltype(tag_wn)::value, decltype(tag_ai5)::value>
            <<<grid_x, threads, 0, stream>>>(
                a_p, b_p, sum_p, g_p, n_p, eps,
                W0, mm_k[0], XQ0, SA0, Y0, M0,
                W1, mm_k[1], XQ1, SA1, Y1, M1,
                ai5_q, ai5_s, (int) K, (int) NT);
    };

    const int key = (add ? 16 : 0) | (n_ait << 2) | (write_norm ? 2 : 0) | (has_ai5 ? 1 : 0);
    switch (key) {
        // HAS_ADD = false
        case (0  | (1 << 2) | 2 | 0): launch(std::false_type{}, std::integral_constant<int,1>{}, std::true_type{},  std::false_type{}); break;
        case (0  | (1 << 2) | 0 | 0): launch(std::false_type{}, std::integral_constant<int,1>{}, std::false_type{}, std::false_type{}); break;
        case (0  | (1 << 2) | 2 | 1): launch(std::false_type{}, std::integral_constant<int,1>{}, std::true_type{},  std::true_type{});  break;
        case (0  | (2 << 2) | 2 | 0): launch(std::false_type{}, std::integral_constant<int,2>{}, std::true_type{},  std::false_type{}); break;
        case (0  | (2 << 2) | 0 | 0): launch(std::false_type{}, std::integral_constant<int,2>{}, std::false_type{}, std::false_type{}); break;
        case (0  | (0 << 2) | 2 | 1): launch(std::false_type{}, std::integral_constant<int,0>{}, std::true_type{},  std::true_type{});  break;
        // HAS_ADD = true
        case (16 | (0 << 2) | 2 | 0): launch(std::true_type{},  std::integral_constant<int,0>{}, std::true_type{},  std::false_type{}); break;
        case (16 | (0 << 2) | 2 | 1): launch(std::true_type{},  std::integral_constant<int,0>{}, std::true_type{},  std::true_type{});  break;
        case (16 | (1 << 2) | 2 | 0): launch(std::true_type{},  std::integral_constant<int,1>{}, std::true_type{},  std::false_type{}); break;
        case (16 | (1 << 2) | 0 | 0): launch(std::true_type{},  std::integral_constant<int,1>{}, std::false_type{}, std::false_type{}); break;
        case (16 | (1 << 2) | 2 | 1): launch(std::true_type{},  std::integral_constant<int,1>{}, std::true_type{},  std::true_type{});  break;
        case (16 | (2 << 2) | 2 | 0): launch(std::true_type{},  std::integral_constant<int,2>{}, std::true_type{},  std::false_type{}); break;
        case (16 | (2 << 2) | 0 | 0): launch(std::true_type{},  std::integral_constant<int,2>{}, std::false_type{}, std::false_type{}); break;
        default:
            // Fallback (rare combination: e.g. 2 AIT + AI5): always write norm
            if (add) {
                launch(std::true_type{},  std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
            }
            break;
    }
    CUDA_CHECK(cudaGetLastError());

    auto & dc = g_ait_fuse_cache[ctx.device];
    {
        std::lock_guard<std::mutex> lock(dc.mtx);
        if (add) {
            dc.stat_add_rms++;
        } else {
            dc.stat_rms++;
        }
        if (has_ai5) {
            dc.stat_ai5_prep++;
        }
    }
    return true;
}

} // anonymous namespace

bool ggml_cuda_ait_fuse_act_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT_FUSE_ACT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// GGML_CUDA_AIT_FUSE_ACT=2: only the 0-ULP SwiGLU + activation-prep fusion. The RMS_NORM and GDN gated-norm
// fusions round differently from the separate ops, so they stay off in this mode.
static bool ait_fuse_norm_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT_FUSE_ACT");
        return e != nullptr && std::atoi(e) != 0 && std::atoi(e) != 2;
    }();
    return on;
}

bool ggml_cuda_ait_fuse_lookup(
        ggml_backend_cuda_context & ctx,
        const float               * X,
        const uint8_t             * W,
        const float               * Y_zero,
        int                         NT,
        int                         M,
        int                         K,
        int                         k,
        const int8_t             ** xq_out,
        const float              ** sa_out) {
    if (!ggml_cuda_ait_fuse_act_enabled() || !ait_fuse_ctx_ok(ctx)) {
        return false;
    }
    auto & dc = g_ait_fuse_cache[ctx.device];
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(dc.mtx);
    for (int s = 0; s < AIT_FUSE_RING_SLOTS; ++s) {
        const auto & sl = dc.slots[s];
        if (!sl.valid || sl.epoch != ctx.graph_epoch || sl.stream != stream ||
                sl.X != X || sl.W != W || sl.NT != NT || sl.K != K || sl.k != k) {
            continue;
        }
        if (Y_zero != nullptr && (sl.Y_zero != Y_zero || sl.M_zero != M)) {
            continue;
        }
        *xq_out = sl.xq;
        *sa_out = sl.sa;
        dc.stat_hits++;
        if (ait_fuse_stats_enabled() && !dc.logged_stats && dc.stat_hits >= 128) {
            dc.logged_stats = true;
            GGML_LOG_INFO("[AIT-FUSE] dev %d: swiglu=%lld add_rms=%lld rms=%lld gdn_norm=%lld ai5=%lld hits=%lld misses=%lld\n",
                    ctx.device, (long long) dc.stat_swiglu, (long long) dc.stat_add_rms,
                    (long long) dc.stat_rms, (long long) dc.stat_gdn_norm, (long long) dc.stat_ai5_prep,
                    (long long) dc.stat_hits, (long long) dc.stat_misses);
        }
        return true;
    }
    dc.stat_misses++;
    return false;
}

static bool try_swiglu_ait_common(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        const ggml_tensor         * out_t,
        const ggml_tensor         * gate,
        const ggml_tensor         * up,
        int                         out_idx,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (gate == nullptr || up == nullptr || gate == out_t || up == out_t) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || out_t->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(out_t) ||
            !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, out_t)) {
        return false;
    }
    const int64_t K  = out_t->ne[0];
    const int64_t NT = ggml_nrows(out_t);
    if (K < 1024 || K > AIT_FUSE_MAX_K || (K % 1024) != 0 || NT < 1 || NT > AIT_FUSE_MAX_NT) {
        return false;
    }
    if (((uintptr_t) gate->data & 15) != 0 || ((uintptr_t) up->data & 15) != 0 || ((uintptr_t) out_t->data & 15) != 0) {
        return false;
    }
    if (ranges_overlap(out_t, gate) || ranges_overlap(out_t, up)) {
        return false;
    }

    const ggml_cgraph * lg = look_graph ? look_graph : cgraph;
    const int extra = (look_skip_begin >= 0 && look_skip_end >= look_skip_begin &&
                       look_skip_begin <= out_idx + 1 + AIT_FUSE_SCAN)
            ? (look_skip_end - look_skip_begin + 1) : 0;
    const int end = std::min(lg->n_nodes, out_idx + 1 + AIT_FUSE_SCAN + extra);

    const ggml_tensor * mm = nullptr;
    int rk = 0;
    for (int j = out_idx + 1; j < end; ++j) {
        if (j >= look_skip_begin && j <= look_skip_end) {
            continue;
        }
        const ggml_tensor * n = lg->nodes[j];
        if (is_local_ait_mm(ctx, n, out_t, rk)) {
            bool safe = !ranges_overlap(n, gate) && !ranges_overlap(n, up) && !ranges_overlap(n, out_t);
            for (int u = out_idx + 1; safe && u < j; ++u) {
                if (u >= look_skip_begin && u <= look_skip_end) {
                    continue;
                }
                const ggml_tensor * un = lg->nodes[u];
                if (un->op != GGML_OP_NONE && un->op != GGML_OP_RESHAPE && un->op != GGML_OP_VIEW &&
                        un->op != GGML_OP_PERMUTE && un->op != GGML_OP_TRANSPOSE) {
                    if (ranges_overlap(un, n)) {
                        safe = false;
                    }
                    for (int s = 0; safe && s < GGML_MAX_SRC; ++s) {
                        if (un->src[s] != nullptr && ranges_overlap(un->src[s], n)) {
                            safe = false;
                        }
                    }
                }
            }
            if (safe) {
                mm = n;
                break;
            }
        }
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE &&
                ranges_overlap(n, out_t)) {
            break;
        }
    }
    if (mm == nullptr) {
        return false;
    }

    const bool zero_y = ait_need_zero_y(NT);
    const int M = (int) mm->src[0]->ne[1];
    ait_fuse_slot sl{};
    if (!ait_fuse_reserve_slot(
            ctx, (const float *) out_t->data, (const uint8_t *) mm->src[0]->data,
            zero_y ? (const float *) mm->data : nullptr,
            zero_y ? M : 0, (int) NT, (int) K, rk, sl)) {
        return false;
    }
    // Always write f32 output so any consumer that misses the cache (e.g. side/aux stream) still reads exact f32.
    const bool write_f32 = true;
    const int S = (int) (K / 512);
    float * y_zero_p = zero_y ? (float *) mm->data : nullptr;
    cudaStream_t stream = ctx.stream();
    if (write_f32) {
        k_swiglu_ait_actq<true><<<(unsigned) (NT * S), 64, 0, stream>>>(
                (const float *) gate->data, (const float *) up->data, sl.W,
                (float *) out_t->data, sl.xq, sl.sa, y_zero_p, M, (int) K, rk, (int) NT);
    } else {
        k_swiglu_ait_actq<false><<<(unsigned) (NT * S), 64, 0, stream>>>(
                (const float *) gate->data, (const float *) up->data, sl.W,
                nullptr, sl.xq, sl.sa, y_zero_p, M, (int) K, rk, (int) NT);
    }
    CUDA_CHECK(cudaGetLastError());
    {
        auto & dc = g_ait_fuse_cache[ctx.device];
        std::lock_guard<std::mutex> lock(dc.mtx);
        dc.stat_swiglu++;
    }
    return true;
}

bool ggml_cuda_try_swiglu_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (!ggml_cuda_ait_fuse_act_enabled() || !ait_fuse_ctx_ok(ctx) || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * unary = cgraph->nodes[i];
    const ggml_tensor * mul   = cgraph->nodes[i + 1];
    if (unary->op != GGML_OP_UNARY || ggml_get_unary_op(unary) != GGML_UNARY_OP_SILU ||
            mul->op != GGML_OP_MUL || (mul->src[0] != unary && mul->src[1] != unary)) {
        return false;
    }
    const ggml_tensor * gate = unary->src[0];
    const ggml_tensor * up   = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
    if (gate == unary || up == unary) {
        return false;
    }
    return try_swiglu_ait_common(ctx, cgraph, mul, gate, up, i + 1, look_graph, look_skip_begin, look_skip_end);
}

bool ggml_cuda_try_glu_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (!ggml_cuda_ait_fuse_act_enabled() || !ait_fuse_ctx_ok(ctx) || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * glu = cgraph->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr) {
        return false;
    }
    return try_swiglu_ait_common(ctx, cgraph, glu, glu->src[0], glu->src[1], i, look_graph, look_skip_begin, look_skip_end);
}

int ggml_cuda_try_add_rms_norm_mul_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (!ait_fuse_norm_enabled() || !ait_fuse_ctx_ok(ctx) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[i];
    ggml_tensor * rms = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != add) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 })) {
        return 0;
    }
    return try_norm_ait_common(ctx, cgraph, add, rms, mul, i + 2, look_graph, look_skip_begin, look_skip_end) ? 2 : 0;
}

bool ggml_cuda_try_rms_norm_mul_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (!ait_fuse_norm_enabled() || !ait_fuse_ctx_ok(ctx) || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms = cgraph->nodes[i];
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms)) {
        return false;
    }
    return try_norm_ait_common(ctx, cgraph, nullptr, rms, mul, i + 1, look_graph, look_skip_begin, look_skip_end);
}

int ggml_cuda_try_gdn_norm_gate_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph,
        int                         look_skip_begin,
        int                         look_skip_end) {
    if (!ait_fuse_norm_enabled() || !ait_fuse_ctx_ok(ctx) || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rms  = cgraph->nodes[i];
    const ggml_tensor * mul1 = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL ||
            (mul1->src[0] != rms && mul1->src[1] != rms)) {
        return 0;
    }
    int silu_idx = i + 2;
    int mul2_idx = i + 3;
    int n_skip   = 3;
    if (cgraph->nodes[silu_idx]->op == GGML_OP_RESHAPE || cgraph->nodes[silu_idx]->op == GGML_OP_VIEW) {
        const ggml_tensor * v = cgraph->nodes[silu_idx];
        if (i + 4 >= cgraph->n_nodes || v->src[0] == nullptr || v->data != v->src[0]->data) {
            return 0;
        }
        silu_idx = i + 3;
        mul2_idx = i + 4;
        n_skip   = 4;
    }
    const ggml_tensor * silu = cgraph->nodes[silu_idx];
    const ggml_tensor * mul2 = cgraph->nodes[mul2_idx];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            mul2->op != GGML_OP_MUL) {
        return 0;
    }
    if (!((mul2->src[0] == mul1 && mul2->src[1] == silu) ||
          (mul2->src[0] == silu && mul2->src[1] == mul1))) {
        return 0;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = (mul1->src[0] == rms) ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * z = silu->src[0];
    if (x == nullptr || w == nullptr || z == nullptr || w == rms) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 ||
            rms->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32 ||
            silu->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(z) ||
            !ggml_is_contiguous(mul2) || !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, mul2)) {
        return 0;
    }
    if (x->ne[0] != 128 || w->ne[0] != 128 || ggml_nrows(w) != 1) {
        return 0;
    }
    const int64_t H  = x->ne[1];
    const int64_t NT = x->ne[2] * x->ne[3];
    if (H < 2 || (H & 1) != 0 || NT < 1 || NT > AIT_FUSE_MAX_NT) {
        return 0;
    }
    if (((uintptr_t) x->data & 15) != 0 || ((uintptr_t) w->data & 15) != 0 ||
            ((uintptr_t) z->data & 15) != 0 || ((uintptr_t) mul2->data & 15) != 0) {
        return 0;
    }
    if (!disjoint_or_same(mul2, x, true) || !disjoint_or_same(mul2, z, true) ||
            !disjoint_or_same(mul2, w, false)) {
        return 0;
    }
    // Check intermediate nodes rms, mul1, silu have no external uses outside this subgraph.
    const ggml_cgraph * lg = look_graph ? look_graph : cgraph;
    if (tensor_has_other_uses(lg, mul2_idx, rms, mul1) ||
            tensor_has_other_uses(lg, mul2_idx, mul1, mul2) ||
            tensor_has_other_uses(lg, mul2_idx, silu, mul2)) {
        return 0;
    }

    // Look ahead for a downstream AIT5_U MUL_MAT consuming mul2 (typically via a RESHAPE_2D view [128*H, NT]).
    const int64_t K = H * 128;
    const int extra = (look_skip_begin >= 0 && look_skip_end >= look_skip_begin &&
                       look_skip_begin <= mul2_idx + 1 + AIT_FUSE_SCAN)
            ? (look_skip_end - look_skip_begin + 1) : 0;
    const int end = std::min(lg->n_nodes, mul2_idx + 1 + AIT_FUSE_SCAN + extra);
    const ggml_tensor * ai5_key = nullptr;
    for (int j = mul2_idx + 1; j < end; ++j) {
        if (j >= look_skip_begin && j <= look_skip_end) {
            continue;
        }
        const ggml_tensor * n = lg->nodes[j];
        if (n->op == GGML_OP_MUL_MAT && n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->type == GGML_TYPE_AIT5_U &&
                n->src[0]->buffer != nullptr &&
                n->src[0]->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device) &&
                ggml_is_contiguous(n->src[0]) &&
                n->src[1]->data == mul2->data && n->src[1]->ne[0] == K &&
                ggml_nrows(n->src[1]) == NT && ggml_is_contiguous(n->src[1])) {
            ai5_key = n->src[1];
            break;
        }
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE &&
                ranges_overlap(n, mul2)) {
            break;
        }
    }

    int8_t * ai5_q = nullptr;
    float  * ai5_s = nullptr;
    const bool has_ai5 = (ai5_key != nullptr) && ai5_prep_reserve(ctx, ai5_key, NT, (int) K, ai5_q, ai5_s);

    float eps = 0.0f;
    std::memcpy(&eps, rms->op_params, sizeof(float));

    const unsigned grid_x = (unsigned) (NT * (H >> 1));
    cudaStream_t stream = ctx.stream();
    if (has_ai5) {
        k_gdn_norm_gate_ai5<true><<<grid_x, 32, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data,
                (float *) mul2->data, ai5_q, ai5_s, eps, (int) H, (int) NT);
    } else {
        k_gdn_norm_gate_ai5<false><<<grid_x, 32, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data,
                (float *) mul2->data, nullptr, nullptr, eps, (int) H, (int) NT);
    }
    CUDA_CHECK(cudaGetLastError());

    auto & dc = g_ait_fuse_cache[ctx.device];
    {
        std::lock_guard<std::mutex> lock(dc.mtx);
        dc.stat_gdn_norm++;
        if (has_ai5) {
            dc.stat_ai5_prep++;
        }
    }
    return n_skip;
}

void ggml_cuda_ait_fuse_launch_swiglu_for_test(
        const float   * gate,
        const float   * up,
        const uint8_t * W,
        float         * dst_f32,
        int8_t        * XQ,
        float         * SA,
        float         * Y_zero,
        int             M,
        int             K,
        int             k,
        int             NT,
        cudaStream_t    stream) {
    const int S = K / 512;
    if (dst_f32 != nullptr) {
        k_swiglu_ait_actq<true><<<(unsigned) (NT * S), 64, 0, stream>>>(
                gate, up, W, dst_f32, XQ, SA, Y_zero, M, K, k, NT);
    } else {
        k_swiglu_ait_actq<false><<<(unsigned) (NT * S), 64, 0, stream>>>(
                gate, up, W, nullptr, XQ, SA, Y_zero, M, K, k, NT);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ait_fuse_launch_add_rms_for_test(
        const float   * a,
        const float   * b,
        float         * sum_out,
        const float   * gamma,
        float         * norm_out,
        float           eps,
        const uint8_t * W0, int k0, int8_t * XQ0, float * SA0, float * Y0, int M0,
        const uint8_t * W1, int k1, int8_t * XQ1, float * SA1, float * Y1, int M1,
        int             K,
        int             NT,
        cudaStream_t    stream) {
    const int threads = (K / 256) * 32;
    const unsigned grid_x = (Y0 != nullptr || Y1 != nullptr) ? (unsigned) (NT + 64) : (unsigned) NT;
    if (W1 != nullptr) {
        k_add_rms_norm_mul_ait_actq<true, 2, true, false><<<grid_x, threads, 0, stream>>>(
                a, b, sum_out, gamma, norm_out, eps,
                W0, k0, XQ0, SA0, Y0, M0,
                W1, k1, XQ1, SA1, Y1, M1,
                nullptr, nullptr, K, NT);
    } else {
        k_add_rms_norm_mul_ait_actq<true, 1, true, false><<<grid_x, threads, 0, stream>>>(
                a, b, sum_out, gamma, norm_out, eps,
                W0, k0, XQ0, SA0, Y0, M0,
                nullptr, 0, nullptr, nullptr, nullptr, 0,
                nullptr, nullptr, K, NT);
    }
    CUDA_CHECK(cudaGetLastError());
}
