// [OUTCOLD] usage-ranked hot/cold AI8H output head with exact rescoring (GGML_CUDA_OUTCOLD=1, default off).
// Algorithm, layout and CPU reference: outcold-ref.h. Stages per head product (T columns):
//   rotate x -> f16 copy + |x| -> hot rows with the normal AI8H kernel -> scatter hot + tau[t] -> cold approx (f16 mma
//   m16n8k16) + candidate append -> exact rescoring of the candidates (all cold rows when a column overflows) -> counters.

#include "outcold-ai8h.cuh"
#include "outcold-ref.h"
#include "ai8a16.cuh"
#include "ai8h-common.cuh"
#include "ggml-impl.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

bool g_ggml_cuda_outcold_on = false;

#define OC_TCHUNK 64 // columns per forward chunk: bounds scratch to ~17 MiB + 64 x N_hot x 4 B

namespace {

struct oc_counters {
    unsigned long long calls;
    unsigned long long cols;
    unsigned long long cand;
    unsigned long long overflow_cols;
    unsigned long long coldtopk_cols;
    unsigned long long coldtopk_tokens;
    unsigned long long verify_cols;
    unsigned long long verify_miss;
    unsigned int       max_z_bits;
    unsigned int       margin_viol; // approx rows whose |approx - exact| exceeded the margin (verify only)
};

struct oc_entry {
    const ggml_tensor * t = nullptr;
    int     device = 0;
    ggml_cuda_outcold_params p{};
    int64_t K = 0, M = 0, N_hot = 0, N_cold = 0;
    ggml_tensor hot_view{};          // the head with ne[1] = N_hot (rows 0..N_hot-1 after the permutation)
    uint8_t     * d_cold = nullptr;  // packed cold tiles
    float2      * d_err  = nullptr;  // per cold row { eden, |w_hat| }
    int32_t     * d_perm = nullptr;  // physical row -> token id [M]
    oc_counters * d_cnt  = nullptr;
    size_t cold_bytes = 0;
    std::vector<int32_t> perm_to_tok;
    std::vector<int32_t> tok_to_perm;
};

static std::mutex              g_oc_mu;
static std::vector<oc_entry *> g_oc;

static oc_entry * oc_find(const ggml_tensor * w) {
    if (w == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_oc_mu);
    for (oc_entry * e : g_oc) {
        if (e->t == w) {
            return e;
        }
    }
    return nullptr;
}

static void oc_free_dev(oc_entry * e) {
    ggml_cuda_set_device(e->device);
    if (e->d_cold) { (void) cudaFree(e->d_cold); e->d_cold = nullptr; }
    if (e->d_err)  { (void) cudaFree(e->d_err);  e->d_err  = nullptr; }
    if (e->d_perm) { (void) cudaFree(e->d_perm); e->d_perm = nullptr; }
    if (e->d_cnt)  { (void) cudaFree(e->d_cnt);  e->d_cnt  = nullptr; }
}

} // namespace

bool ggml_cuda_outcold_touches(const ggml_tensor * node) {
    if (!g_ggml_cuda_outcold_on || node == nullptr) {
        return false;
    }
    if (oc_find(node) != nullptr) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * s = node->src[i];
        if (s && (oc_find(s) || (s->view_src && oc_find(s->view_src)))) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_outcold_map_ids(const ggml_tensor * t, const int32_t * orig_ids, int64_t n_ids, int32_t * out_rows,
                               int64_t * n_hot_out) {
    const oc_entry * e = oc_find(t);
    if (e == nullptr) {
        return false;
    }
    if (n_hot_out) {
        *n_hot_out = e->N_hot;
    }
    if (orig_ids && out_rows) {
        for (int64_t i = 0; i < n_ids; ++i) {
            const int32_t id = orig_ids[i];
            if (id < 0 || id >= e->M) {
                return false;
            }
            out_rows[i] = e->tok_to_perm[id];
        }
    }
    return true;
}

void ggml_cuda_outcold_release(const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_oc_mu);
    for (size_t i = 0; i < g_oc.size(); ++i) {
        oc_entry * e = g_oc[i];
        if (e->t != t) {
            continue;
        }
        oc_counters c{};
        ggml_cuda_set_device(e->device);
        if (e->d_cnt && cudaMemcpy(&c, e->d_cnt, sizeof(c), cudaMemcpyDeviceToHost) == cudaSuccess && c.calls > 0) {
            float max_z = 0.0f;
            memcpy(&max_z, &c.max_z_bits, sizeof(max_z));
            const double cols = (double) std::max<unsigned long long>(c.cols, 1ull);
            GGML_LOG_INFO("[OUTCOLD] stats %s: %llu calls, %llu cols, %.1f candidates/col, overflow cols %llu (%.3f%%), "
                          "cols with a cold token at or above the top-%d bound %llu (%.3f%%), such tokens %llu; "
                          "verify cols %llu, misses %llu, margin violations %u, max |approx-exact|/sigma %.2f\n",
                          t->name, c.calls, c.cols, (double) c.cand / cols, c.overflow_cols, 100.0 * (double) c.overflow_cols / cols,
                          e->p.topk_stats, c.coldtopk_cols, 100.0 * (double) c.coldtopk_cols / cols, c.coldtopk_tokens,
                          c.verify_cols, c.verify_miss, c.margin_viol, (double) max_z);
        }
        oc_free_dev(e);
        delete e;
        g_oc.erase(g_oc.begin() + (ptrdiff_t) i);
        break;
    }
    g_ggml_cuda_outcold_on = !g_oc.empty();
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static __device__ __forceinline__ float oc_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

// Exact logit of physical AI8H row `row` (whole warp; every lane returns the sum).
static __device__ __forceinline__ float oc_row_dot_warp(const uint8_t * __restrict__ base, int64_t row, int K,
                                                        const float * __restrict__ x) {
    const int     lane = threadIdx.x & 31;
    const int     nu   = K / AI8H_SPAN;
    const int     r    = (int) (row & 15);
    const uint8_t * s  = base + (size_t) (row >> 4) * (size_t) nu * AI8H_UNIT_BYTES;
    float acc = 0.0f;
    for (int idx = lane; idx < nu * 8; idx += 32) {
        const int u = idx >> 3, k16 = idx & 7;
        const uint8_t * unit = s + (size_t) u * AI8H_UNIT_BYTES;
        const uint32_t ds = *(const uint32_t *) (unit + 4 * r);
        const float d_top = __half2float(__ushort_as_half((unsigned short) (ds & 0xFFFFu)));
        const float d_sub = d_top * (float) (((ds >> (16 + 4 * (k16 >> 1))) & 0xFu) + 1u) * 0.0625f;
        const int4 qv = *(const int4 *) (unit + AI8H_SCALE_BYTES + (k16 * 16 + r) * 16);
        const float4 * xp = (const float4 *) (x + (size_t) u * AI8H_SPAN + (size_t) k16 * 16);
        const int qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float sacc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = xp[j];
            const int w = qw[j];
            sacc += (float) (int8_t) (w      ) * xv.x;
            sacc += (float) (int8_t) (w >>  8) * xv.y;
            sacc += (float) (int8_t) (w >> 16) * xv.z;
            sacc += (float) (int8_t) (w >> 24) * xv.w;
        }
        acc += d_sub * sacc;
    }
    return oc_warp_sum(acc);
}

static __global__ void k_oc_prep_x(const float * __restrict__ x_rot, half * __restrict__ x16, float * __restrict__ xn, int K) {
    const int t = blockIdx.x;
    const float * x = x_rot + (size_t) t * K;
    half * y = x16 + (size_t) t * K;
    float s = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float v = x[k];
        y[k] = __float2half_rn(v);
        s += v * v;
    }
    __shared__ float red[32];
    s = oc_warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = oc_warp_sum(v);
        if (threadIdx.x == 0) xn[t] = sqrtf(v);
    }
}

// One block (1024 threads) per column: scatter hot logits, tau[t] (sampler rule) and tau_stat[t] (top-k bound for counters).
static __global__ void __launch_bounds__(1024) k_oc_finalize(
        const float * __restrict__ y_hot, const int32_t * __restrict__ perm, float * __restrict__ dst, int64_t sd,
        int64_t n_hot, int bsz, int budget, float L, int topk_stats, float * __restrict__ tau, float * __restrict__ tau_stat) {
    const int t = blockIdx.x;
    const float * y = y_hot + (size_t) t * (size_t) n_hot;
    float * d = dst + (size_t) t * (size_t) sd;
    for (int64_t i = threadIdx.x; i < n_hot; i += blockDim.x) {
        d[perm[i]] = y[i];
    }
    __shared__ float mx[1024];
    __shared__ float red[32];
    __shared__ float kth[2];
    const int nb = (int) ((n_hot + bsz - 1) / bsz);
    const int j  = threadIdx.x;
    float m = -INFINITY;
    if (j < nb) {
        const int64_t a = (int64_t) j * bsz, b = a + bsz < n_hot ? a + bsz : n_hot;
        for (int64_t i = a; i < b; ++i) m = fmaxf(m, y[i]);
    }
    mx[j] = m;
    if (j < 2) kth[j] = -INFINITY;
    // block max
    float w = m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, o));
    if ((j & 31) == 0) red[j >> 5] = w;
    __syncthreads();
    if (j < 32) {
        float v = red[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
        if (j == 0) red[0] = v;
    }
    __syncthreads();
    const float ymax = red[0];
    __syncthreads();
    float se = 0.0f;
    if (isfinite(ymax)) {
        for (int64_t i = threadIdx.x; i < n_hot; i += blockDim.x) se += __expf(y[i] - ymax);
    }
    se = oc_warp_sum(se);
    if ((j & 31) == 0) red[j >> 5] = se;
    // k-th largest of the block maxima (count rule, ties safe)
    const int ks[2] = { (budget > 0 && budget <= OC_KMAX) ? budget : 0, (topk_stats > 0 && topk_stats <= OC_KMAX) ? topk_stats : 0 };
    if (j < nb) {
        int gt = 0, ge = 0;
        for (int i = 0; i < nb; ++i) {
            gt += mx[i] >  m;
            ge += mx[i] >= m;
        }
        for (int q = 0; q < 2; ++q) {
            if (ks[q] > 0 && gt < ks[q] && ks[q] <= ge) kth[q] = m;
        }
    }
    __syncthreads();
    if (j == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += red[i];
        const float lse = isfinite(ymax) ? ymax + logf(s) : ymax;
        tau[t]      = ks[0] > 0 ? kth[0] : lse - L;
        tau_stat[t] = ks[1] > 0 ? kth[1] : -INFINITY;
    }
}

static __device__ __forceinline__ uint32_t oc_h2_u32(half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
static __device__ __forceinline__ half2    oc_u32_h2(uint32_t u) { return *reinterpret_cast<half2 *>(&u); }

// Cold approx: one warp per 16-row tile, f16 m16n8k16 tensor cores, 8 columns per blockIdx.y.
template <int BITS>
static __global__ void __launch_bounds__(256, 2) k_oc_cold(
        const uint8_t * __restrict__ cold, const float2 * __restrict__ err, const int32_t * __restrict__ perm,
        const half * __restrict__ x16, const float * __restrict__ xn, const float * __restrict__ tau,
        float * __restrict__ dst, int64_t sd, int T, int K, int64_t n_tiles, int64_t n_hot, float z,
        int32_t * __restrict__ cand, int32_t * __restrict__ cnt, int cmax) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char oc_smem[];
    half * xs = reinterpret_cast<half *>(oc_smem);
    const int KP = K + 8;
    const int c0 = blockIdx.y * 8;
    const int kh = K >> 1;
    for (int i = threadIdx.x; i < 8 * kh; i += blockDim.x) {
        const int n = i / kh, kk = (i - n * kh) * 2;
        half2 v = __float2half2_rn(0.0f);
        if (c0 + n < T) v = *reinterpret_cast<const half2 *>(x16 + (size_t) (c0 + n) * K + kk);
        *reinterpret_cast<half2 *>(xs + n * KP + kk) = v;
    }
    __syncthreads();

    constexpr int WB = BITS == 4 ? 256 : 128;
    constexpr int GB = WB + 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, tig = lane & 3;
    const int ng = K / OC_GROUP;
    const size_t TB = (size_t) ng * GB;

    float xnc[2] = { 0.0f, 0.0f }, tauc[2] = { INFINITY, INFINITY };
    for (int q = 0; q < 2; ++q) {
        const int col = c0 + 2 * tig + q;
        if (col < T) { xnc[q] = xn[col]; tauc[q] = tau[col]; }
    }
    const half2 k1032 = __float2half2_rn(1032.0f);
    const half2 k2    = __float2half2_rn(2.0f);
    const half2 km2051 = __float2half2_rn(-2051.0f);

    for (int64_t tile = (int64_t) blockIdx.x * 8 + warp; tile < n_tiles; tile += (int64_t) gridDim.x * 8) {
        const uint8_t * tp = cold + (size_t) tile * TB;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 4
        for (int g = 0; g < ng; ++g) {
            const uint8_t * gp = tp + (size_t) g * GB;
            uint32_t wv[2];
            if constexpr (BITS == 4) {
                const uint2 v = *reinterpret_cast<const uint2 *>(gp + lane * 8);
                wv[0] = v.x; wv[1] = v.y;
            } else {
                wv[0] = *reinterpret_cast<const uint32_t *>(gp + lane * 4);
                wv[1] = 0;
            }
            const half2 s2  = *reinterpret_cast<const half2 *>(gp + WB + g8 * 4);
            const half2 slo = __low2half2(s2), shi = __high2half2(s2);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t a[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    half2 h;
                    if constexpr (BITS == 4) {
                        h = __hsub2(oc_u32_h2(((wv[w] >> (4 * q)) & 0x000F000Fu) | 0x64006400u), k1032);
                    } else {
                        const int r = 4 * w + q;
                        h = __hfma2(oc_u32_h2(((wv[0] >> (2 * r)) & 0x00030003u) | 0x64006400u), k2, km2051);
                    }
                    a[q] = oc_h2_u32(__hmul2(h, (q & 1) ? shi : slo));
                }
                const int kb = g * OC_GROUP + w * 16 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(xs + g8 * KP + kb);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(xs + g8 * KP + kb + 8);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g8 + 8 * (i >> 1);
            const int q   = i & 1;
            const int col = c0 + 2 * tig + q;
            if (col >= T) continue;
            const int64_t cr = tile * OC_TILE_ROWS + row;
            const int64_t p  = n_hot + cr;
            dst[(size_t) col * (size_t) sd + perm[p]] = acc[i];
            const float2 e = err[cr];
            if (!(acc[i] + z * e.x * xnc[q] + 0.00048828125f * e.y * xnc[q] < tauc[q])) { // NaN approx -> rescored
                const int slot = atomicAdd(&cnt[col], 1);
                if (slot < cmax) cand[(size_t) col * (size_t) cmax + slot] = (int32_t) p;
            }
        }
    }
#else
    GGML_UNUSED_VARS(cold, err, perm, x16, xn, tau, dst, sd, T, K, n_tiles, n_hot, z, cand, cnt, cmax);
    NO_DEVICE_CODE;
#endif
}

// Exact rescoring: blockIdx.y = column; the candidates, or every cold row when the column overflowed.
static __global__ void __launch_bounds__(256) k_oc_rescore(
        const uint8_t * __restrict__ base, const float * __restrict__ x_rot, const int32_t * __restrict__ perm,
        const int32_t * __restrict__ cand, const int32_t * __restrict__ cnt, int cmax, int64_t n_hot, int64_t n_cold, int K,
        float * __restrict__ dst, int64_t sd, const float * __restrict__ tau_stat, int32_t * __restrict__ colflag,
        oc_counters * __restrict__ c) {
    const int t = blockIdx.y;
    const int n = cnt[t];
    const bool all = n > cmax;
    const int64_t items = all ? n_cold : (int64_t) n;
    const int lane = threadIdx.x & 31;
    const float * x = x_rot + (size_t) t * (size_t) K;
    for (int64_t i = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); i < items;
         i += (int64_t) gridDim.x * (blockDim.x >> 5)) {
        const int64_t p = all ? n_hot + i : (int64_t) cand[(size_t) t * (size_t) cmax + i];
        const float v = oc_row_dot_warp(base, p, K, x);
        if (lane == 0) {
            dst[(size_t) t * (size_t) sd + perm[p]] = v;
            if (v >= tau_stat[t]) {
                atomicAdd(&colflag[t], 1);
                atomicAdd(&c->coldtopk_tokens, 1ull);
            }
        }
    }
}

// Test only: score every cold row exactly, count rows left approximate that should have been rescored, track max error / sigma.
static __global__ void __launch_bounds__(256) k_oc_verify(
        const uint8_t * __restrict__ base, const float * __restrict__ x_rot, const int32_t * __restrict__ perm,
        const float2 * __restrict__ err, const float * __restrict__ xn, const float * __restrict__ tau, int64_t n_hot,
        int64_t n_cold, int K, const float * __restrict__ dst, int64_t sd, float z, oc_counters * __restrict__ c) {
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float * x = x_rot + (size_t) t * (size_t) K;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&c->verify_cols, 1ull);
    for (int64_t i = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); i < n_cold;
         i += (int64_t) gridDim.x * (blockDim.x >> 5)) {
        const int64_t p = n_hot + i;
        const float v = oc_row_dot_warp(base, p, K, x);
        if (lane == 0) {
            const float cur = dst[(size_t) t * (size_t) sd + perm[p]];
            if (cur != v) {
                const float2 e = err[i];
                const float sig = fmaxf(e.x * xn[t], 1e-30f);
                const float zo  = fabsf(cur - v) / sig;
                atomicMax(&c->max_z_bits, __float_as_uint(zo));
                if (v >= tau[t]) {
                    atomicAdd(&c->verify_miss, 1ull);
                }
                if (fabsf(cur - v) > z * e.x * xn[t] + 0.00048828125f * e.y * xn[t]) {
                    atomicAdd(&c->margin_viol, 1u);
                }
            }
        }
    }
}

static __global__ void k_oc_stats(const int32_t * __restrict__ cnt, const int32_t * __restrict__ colflag, int T, int cmax,
                                  oc_counters * __restrict__ c) {
    unsigned long long cand = 0, ov = 0, ck = 0;
    for (int t = threadIdx.x; t < T; t += 32) {
        cand += (unsigned long long) cnt[t];
        ov   += cnt[t] > cmax;
        ck   += colflag[t] > 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        cand += __shfl_xor_sync(0xFFFFFFFFu, cand, o);
        ov   += __shfl_xor_sync(0xFFFFFFFFu, ov, o);
        ck   += __shfl_xor_sync(0xFFFFFFFFu, ck, o);
    }
    if (threadIdx.x == 0) {
        atomicAdd(&c->calls, 1ull);
        atomicAdd(&c->cols, (unsigned long long) T);
        atomicAdd(&c->cand, cand);
        atomicAdd(&c->overflow_cols, ov);
        atomicAdd(&c->coldtopk_cols, ck);
    }
}

static size_t oc_cold_smem(int K) { return (size_t) 8 * (size_t) (K + 8) * sizeof(half); }

// The dynamic smem limit is a per-function attribute: only ever raise it (heads with different K share the kernels).
static bool oc_raise_smem_limit(int device, int bits, size_t smem) {
    static std::mutex mu;
    static size_t     hw[GGML_CUDA_MAX_DEVICES][2] = {};
    std::lock_guard<std::mutex> lock(mu);
    size_t & cur = hw[device][bits == 4 ? 1 : 0];
    if (smem <= cur) {
        return true;
    }
    const cudaError_t err = bits == 4 ? cudaFuncSetAttribute(k_oc_cold<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)
                                      : cudaFuncSetAttribute(k_oc_cold<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (err != cudaSuccess) {
        return false;
    }
    cur = smem;
    return true;
}

} // namespace

bool ggml_cuda_outcold_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT) {
        if (ggml_cuda_outcold_touches(dst)) {
            GGML_ABORT("[OUTCOLD] %s (%s) reads the row-permuted head; only MUL_MAT is supported", dst->name, ggml_op_name(dst->op));
        }
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    oc_entry * e = oc_find(src0);
    if (e == nullptr) {
        if (src0 && src0->view_src && oc_find(src0->view_src)) {
            GGML_ABORT("[OUTCOLD] %s multiplies a view of the row-permuted head %s; map token ids through the head's row map",
                       dst->name, src0->view_src->name);
        }
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (ctx.device != e->device || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[0] != e->K ||
            src1->nb[0] != sizeof(float) || dst->ne[0] != e->M || dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[1] != T64 || T64 <= 0 ||
            T64 > 65535) {
        GGML_ABORT("[OUTCOLD] unsupported head product %s (device %d/%d, src1 %s [%" PRId64 ", %" PRId64 ", %" PRId64 "])",
                   dst->name, ctx.device, e->device, ggml_type_name(src1->type), src1->ne[0], src1->ne[1], src1->ne[2]);
    }
    const int T_all = (int) T64;
    const int K = (int) e->K;
    const int64_t sd = (int64_t) (dst->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int cmax = e->p.cmax;
    const int32_t budget = ggml_get_op_params_i32(dst, 4);
    const uint8_t * base = (const uint8_t *) e->t->data;
    const int64_t n_tiles = e->N_cold / OC_TILE_ROWS;
    const size_t smem = oc_cold_smem(K);

    // columns in chunks so the scratch stays bounded for long batches (perplexity, logits for every token)
    const int TC = std::min(T_all, OC_TCHUNK);
    ggml_cuda_pool_alloc<float>   x_rot(ctx.pool(), (size_t) TC * K);
    ggml_cuda_pool_alloc<half>    x16(ctx.pool(), (size_t) TC * K);
    ggml_cuda_pool_alloc<float>   fbuf(ctx.pool(), (size_t) 3 * TC);                 // xn | tau | tau_stat
    ggml_cuda_pool_alloc<float>   y_hot(ctx.pool(), (size_t) TC * (size_t) e->N_hot);
    ggml_cuda_pool_alloc<int32_t> ibuf(ctx.pool(), (size_t) 2 * TC);                 // cnt | colflag
    ggml_cuda_pool_alloc<int32_t> cand(ctx.pool(), (size_t) TC * (size_t) cmax);
    float   * xn = fbuf.get(), * tau = xn + TC, * tau_stat = tau + TC;
    int32_t * cnt = ibuf.get(), * colflag = cnt + TC;
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);

    for (int c0 = 0; c0 < T_all; c0 += TC) {
        const int T = std::min(TC, T_all - c0);
        float * d = (float *) dst->data + (size_t) c0 * (size_t) sd;

        ggml_tensor x1 = *src1;
        x1.data  = (char *) src1->data + (size_t) c0 * src1->nb[1];
        x1.ne[1] = T;
        x1.nb[2] = x1.nb[1] * (size_t) T;
        x1.nb[3] = x1.nb[2];
        x1.view_src = nullptr;
        x1.view_offs = 0;

        ai8h_launch_rotate_fp32((const float *) x1.data, x_rot.get(), K, T, 1, T, s11, s11 * T, s11 * T, stream);
        k_oc_prep_x<<<T, 256, 0, stream>>>(x_rot.get(), x16.get(), xn, K);

        ggml_tensor hd = {};
        hd.type  = GGML_TYPE_F32;
        hd.op    = GGML_OP_MUL_MAT;
        hd.ne[0] = e->N_hot; hd.ne[1] = T; hd.ne[2] = 1; hd.ne[3] = 1;
        hd.nb[0] = sizeof(float); hd.nb[1] = hd.nb[0] * hd.ne[0]; hd.nb[2] = hd.nb[1] * hd.ne[1]; hd.nb[3] = hd.nb[2];
        hd.data  = y_hot.get();
        hd.src[0] = &e->hot_view;
        hd.src[1] = &x1;
        ggml_cuda_op_mul_mat_ai8h(ctx, &e->hot_view, &x1, &hd);

        CUDA_CHECK(cudaMemsetAsync(cnt, 0, (size_t) 2 * T * sizeof(int32_t), stream));
        k_oc_finalize<<<T, 1024, 0, stream>>>(y_hot.get(), e->d_perm, d, sd, e->N_hot, oc_block_size(e->N_hot), budget, e->p.L,
                                              e->p.topk_stats, tau, tau_stat);

        const dim3 gc((unsigned) std::max<int64_t>(1, std::min<int64_t>((n_tiles + 7) / 8, (int64_t) 2 * nsm)), (unsigned) ((T + 7) / 8));
        if (e->p.bits == 4) {
            k_oc_cold<4><<<gc, 256, smem, stream>>>(e->d_cold, e->d_err, e->d_perm, x16.get(), xn, tau, d, sd, T, K, n_tiles,
                                                    e->N_hot, e->p.z, cand.get(), cnt, cmax);
        } else {
            k_oc_cold<2><<<gc, 256, smem, stream>>>(e->d_cold, e->d_err, e->d_perm, x16.get(), xn, tau, d, sd, T, K, n_tiles,
                                                    e->N_hot, e->p.z, cand.get(), cnt, cmax);
        }
        const dim3 gr((unsigned) std::max(1, (2 * nsm) / std::min(T, 2 * nsm)), (unsigned) T);
        k_oc_rescore<<<gr, 256, 0, stream>>>(base, x_rot.get(), e->d_perm, cand.get(), cnt, cmax, e->N_hot, e->N_cold, K, d, sd,
                                             tau_stat, colflag, e->d_cnt);
        if (e->p.verify) {
            const dim3 gv((unsigned) std::max(1, (4 * nsm) / std::min(T, 4 * nsm)), (unsigned) T);
            k_oc_verify<<<gv, 256, 0, stream>>>(base, x_rot.get(), e->d_perm, e->d_err, xn, tau, e->N_hot, e->N_cold, K, d, sd,
                                                e->p.z, e->d_cnt);
        }
        k_oc_stats<<<1, 32, 0, stream>>>(cnt, colflag, T, cmax, e->d_cnt);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_outcold_prepare(ggml_tensor * t, int device, const int32_t * hot_ids, int64_t n_ids, int64_t n_hot_req,
                               const ggml_cuda_outcold_params & p) {
    const char * why = nullptr;
    const int64_t K = t ? t->ne[0] : 0, M = t ? t->ne[1] : 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    if (t == nullptr || t->type != GGML_TYPE_AI8H || t->data == nullptr) {
        why = "not an AI8H head";
    } else if (t->ne[2] != 1 || t->ne[3] != 1 || t->view_src != nullptr || K <= 0 || K % AI8H_SPAN != 0 || K > 6016 || M % 16 != 0 || M < 32) {
        why = "unsupported head shape";
    } else if (ggml_nbytes(t) != (size_t) (M / 16) * ai8h_slab_nbytes(K)) {
        why = "unexpected AI8H byte size";
    } else if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        why = "needs an NVIDIA Ampere or newer card";
    } else if ((p.bits != 4 && p.bits != 2) || p.cmax <= 0 || !(p.z >= 0.0f) || !(p.L > 0.0f)) {
        why = "bad GGML_CUDA_OUTCOLD_* parameters";
    } else if (oc_find(t) != nullptr) {
        why = "already prepared";
    }
    const int64_t n_hot = std::max<int64_t>(0, std::min<int64_t>(n_hot_req, M)) / 16 * 16;
    if (why == nullptr && (n_hot < 16 || n_hot >= M)) {
        why = "hot row count must leave at least one 16-row cold tile";
    }
    if (why != nullptr) {
        GGML_LOG_WARN("[OUTCOLD] %s not prepared: %s\n", t ? t->name : "(null)", why);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    auto * e = new oc_entry();
    e->t = t; e->device = device; e->p = p;
    e->K = K; e->M = M; e->N_hot = n_hot; e->N_cold = M - n_hot;

    std::vector<uint8_t> seen((size_t) M, 0);
    e->perm_to_tok.reserve((size_t) M);
    for (int64_t i = 0; i < n_ids && (int64_t) e->perm_to_tok.size() < n_hot; ++i) {
        const int32_t id = hot_ids ? hot_ids[i] : -1;
        if (id >= 0 && id < M && !seen[id]) { seen[id] = 1; e->perm_to_tok.push_back(id); }
    }
    for (int64_t id = 0; id < M && (int64_t) e->perm_to_tok.size() < n_hot; ++id) {
        if (!seen[id]) { seen[id] = 1; e->perm_to_tok.push_back((int32_t) id); }
    }
    for (int64_t id = 0; id < M; ++id) {
        if (!seen[id]) e->perm_to_tok.push_back((int32_t) id);
    }
    e->tok_to_perm.assign((size_t) M, 0);
    for (int64_t i = 0; i < M; ++i) e->tok_to_perm[(size_t) e->perm_to_tok[(size_t) i]] = (int32_t) i;

    const size_t sb = ai8h_slab_nbytes(K);
    const size_t tb = oc_tile_bytes(p.bits, K);
    const int64_t hot_slabs = n_hot / 16, n_slabs = M / 16, cold_tiles = n_slabs - hot_slabs;
    e->cold_bytes = (size_t) cold_tiles * tb;

    // device buffers first: a failure here leaves the head untouched
    ggml_cuda_set_device(device);
    bool ok = cudaMalloc((void **) &e->d_cold, e->cold_bytes) == cudaSuccess &&
              cudaMalloc((void **) &e->d_err, (size_t) e->N_cold * sizeof(float2)) == cudaSuccess &&
              cudaMalloc((void **) &e->d_perm, (size_t) M * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void **) &e->d_cnt, sizeof(oc_counters)) == cudaSuccess &&
              cudaMemset(e->d_cnt, 0, sizeof(oc_counters)) == cudaSuccess;
    ok = ok && oc_raise_smem_limit(device, p.bits, oc_cold_smem((int) K));
    if (!ok) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("[OUTCOLD] %s not prepared: device allocation of %.1f MiB failed\n", t->name, (double) e->cold_bytes / 1048576.0);
        oc_free_dev(e);
        delete e;
        return false;
    }

    std::vector<uint8_t> orig(ggml_nbytes(t));
    ggml_backend_tensor_get(t, orig.data(), 0, orig.size());
    std::vector<uint8_t> h_cold(e->cold_bytes);
    std::vector<float>   h_err((size_t) e->N_cold * 2);

    const int n_thr = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const int64_t chunk = 1024;
    std::vector<uint8_t> pbuf((size_t) chunk * sb);
    for (int64_t s0 = 0; s0 < n_slabs; s0 += chunk) {
        const int64_t s1 = std::min(n_slabs, s0 + chunk);
        auto work = [&](int tid) {
            std::vector<float> wrot((size_t) 16 * (size_t) K);
            for (int64_t s = s0 + tid; s < s1; s += n_thr) {
                for (int r = 0; r < 16; ++r) {
                    oc_ai8h_copy_row(orig.data(), e->perm_to_tok[(size_t) (16 * s + r)], pbuf.data(), 16 * (s - s0) + r, K);
                }
                if (s >= hot_slabs) {
                    const int64_t ct = s - hot_slabs;
                    ai8h_dequantize_slab_rotated(pbuf.data() + (size_t) (s - s0) * sb, K, wrot.data());
                    oc_encode_tile(p.bits, wrot.data(), K, h_cold.data() + (size_t) ct * tb,
                                   reinterpret_cast<float (*)[2]>(h_err.data() + (size_t) ct * 32));
                }
            }
        };
        std::vector<std::thread> th;
        for (int i = 1; i < n_thr; ++i) th.emplace_back(work, i);
        work(0);
        for (auto & x : th) x.join();
        ggml_backend_tensor_set(t, pbuf.data(), (size_t) s0 * sb, (size_t) (s1 - s0) * sb);
    }
    CUDA_CHECK(cudaMemcpy(e->d_cold, h_cold.data(), e->cold_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(e->d_err, h_err.data(), h_err.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(e->d_perm, e->perm_to_tok.data(), (size_t) M * sizeof(int32_t), cudaMemcpyHostToDevice));

    e->hot_view = *t;
    e->hot_view.ne[1] = n_hot;
    e->hot_view.nb[2] = e->hot_view.nb[1] * (size_t) n_hot;
    e->hot_view.nb[3] = e->hot_view.nb[2];
    e->hot_view.view_src = nullptr;
    e->hot_view.view_offs = 0;
    snprintf(e->hot_view.name, sizeof(e->hot_view.name), "%.48s.oc_hot", t->name);

    {
        std::lock_guard<std::mutex> lock(g_oc_mu);
        g_oc.push_back(e);
        g_ggml_cuda_outcold_on = true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    GGML_LOG_INFO("[OUTCOLD] %s prepared on CUDA%d: K %" PRId64 ", %" PRId64 " hot + %" PRId64 " cold rows, cold copy OC%d "
                  "(%.2f bpw) +%.1f MiB VRAM, z %.2f, L %.2f, cmax %d%s, %.0f ms\n",
                  t->name, device, K, n_hot, e->N_cold, p.bits, (double) tb * 8.0 / (16.0 * (double) K),
                  (double) (e->cold_bytes + (size_t) e->N_cold * sizeof(float2) + (size_t) M * sizeof(int32_t)) / 1048576.0,
                  p.z, p.L, p.cmax, p.verify ? ", VERIFY on (slow)" : "", ms);
    return true;
}

#else // HIP / MUSA

bool ggml_cuda_outcold_forward(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_outcold_prepare(ggml_tensor *, int, const int32_t *, int64_t, int64_t, const ggml_cuda_outcold_params &) {
    return false;
}

#endif
