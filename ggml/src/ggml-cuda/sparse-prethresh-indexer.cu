#include "sparse-prethresh-indexer.cuh"
#include "kv-tier-buf.cuh"
#include "topk-hist-direct-common.h"
#include "cp-async.cuh"
#include "ggml-defaults.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

static std::atomic<int> g_spt_mode_override{-1};
static std::atomic<int> g_spt_bias_override{-1};
static std::atomic<int> g_spt_dump{0};

static int spt_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return (e != nullptr && e[0] != '\0') ? atoi(e) : def;
}

int ggml_cuda_sparse_prethresh_mode() {
    const int ov = g_spt_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov;
    }
    const char * e = getenv("GGML_CUDA_SPARSE_PRETHRESH");
    if (e == nullptr || e[0] == '\0') {
        return ggml_defaults_legacy() ? 0 : 1;
    }
    const int v = atoi(e);
    return v <= 0 ? 0 : (v >= 2 ? 2 : 1);
}

void ggml_backend_cuda_sparse_prethresh_set_test(int mode, int bias, int dump) {
    g_spt_mode_override.store(mode < 0 ? -1 : (std::min)(mode, 2), std::memory_order_relaxed);
    g_spt_bias_override.store(bias < 0 ? -1 : (std::min)(bias, 2), std::memory_order_relaxed);
    g_spt_dump.store(dump != 0 ? 1 : 0, std::memory_order_relaxed);
}

static int spt_bias() {
    const int ov = g_spt_bias_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov;
    }
    const int v = spt_env_int("GGML_CUDA_SPARSE_PRETHRESH_TEST_BIAS", 0);
    return v == 1 || v == 2 ? v : 0;
}

// Below this many tokens the streaming decode scorers are faster than a part-filled 64-row MMA tile (64/NH tokens)
static int spt_min_tok(const int n_head) {
    const int v = spt_env_int("GGML_CUDA_SPARSE_PRETHRESH_MIN_TOK", 0);
    if (v > 0) {
        return v;
    }
    switch (n_head) {
        case 4:  return 16;
        case 16: return 8;
        default: return 4;
    }
}

int ggml_backend_cuda_sparse_prethresh_min_tok(int n_head) {
    return spt_min_tok(n_head);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ordered keys (topk_hist_ord_key): NaN = 0, -inf = SPT_KEY_NINF, every finite score and +inf is above SPT_KEY_NINF
static constexpr uint32_t SPT_KEY_NINF   = 0x007fffffu;
// threshold that keeps every key above -inf: rows whose non-kept keys are all -inf can be completed without a rescore
static constexpr uint32_t SPT_THRESH_ALL = 0x00800000u;

static constexpr int SPT_NT     = 128; // scorer threads
static constexpr int SPT_MT     = 64;  // scorer rows per tile (tokens x heads)
static constexpr int SPT_KT     = 64;  // keys per tile
static constexpr int SPT_LD     = 24;  // staging row stride in halves (16 used, padded against bank conflicts)
static constexpr int SPT_PLD    = 68;  // partial-score row stride in floats
static constexpr int SPT_SEL_NT = 512; // select / sort threads
static constexpr int SPT_MAX_K  = 2048;

static constexpr int SPT_ARR_BYTES   = SPT_MT * SPT_LD * 2;
static constexpr int SPT_STAGE_BYTES = 4 * SPT_ARR_BYTES; // Q hi, Q lo, K hi, K lo
static constexpr int SPT_SMEM_BYTES  = 2 * SPT_STAGE_BYTES;
static_assert(SPT_SMEM_BYTES >= SPT_MT * SPT_PLD * (int) sizeof(float), "partials must fit in the staging buffers");

enum spt_mode {
    SPT_COMPACT  = 0,
    SPT_HIST     = 1,
    SPT_COUNT_EQ = 2,
    SPT_COLLECT  = 3,
    SPT_DENSE    = 4,
};

struct spt_fb_state {
    uint32_t prefix;
    uint32_t pmask;
    int      need;
    int      gt;
    uint32_t kth;
    int      need_eq;
    int      rank_mode;
    int      pad;
};

struct spt_params {
    // sources, offset to the stream
    const char *    q; size_t nbq1; size_t nbq2; int rot;
    const char *    w; size_t nbw1;
    const char *    k; size_t nbk2; const int32_t * krows; int ktype;
    const char *    m; size_t nbm1; int mrange;
    char *          out; size_t nbo1;
    char *          dense; size_t dnb1;

    int64_t n_kv;
    int     n_tiles;
    int     tok0;
    int     nr;
    int     K;
    int     S;
    int     row_cap;
    int     bias;
    int     mode;
    int     level;
    int     first;

    // per chunk row
    half *         qh;
    half *         ql;
    float *        qf;
    float *        wv;
    int *          qovf;
    uint32_t *     thresh;
    unsigned int * row_cnt;
    unsigned int * row_nan;
    uint2 *        cand;
    uint32_t *     samples;

    // exact fallback, per slot
    int *          fb_cnt;
    int *          fb_rows;
    unsigned int * hist;
    spt_fb_state * fbs;
    int *          out_cnt;
    int *          out_buf;
    int *          eq_tiles;
};

// [0] rows, [1] candidates kept, [2] fallback rows, [3] fused calls
static __device__ unsigned long long g_spt_stats[4];

static __device__ __forceinline__ uint32_t spt_key(const float v) {
    return topk_hist_ord_key(v);
}

static __device__ __forceinline__ bool spt_f16_ovf(const float v) {
    return !(fabsf(v) <= 65504.0f);
}

static __device__ __forceinline__ float spt_mask(const char * m_row, const int64_t col, const int mrange) {
    if (mrange != 0) {
        const int * r = (const int *) m_row;
        const bool in0 = col >= r[0] && col < r[1];
        if (mrange == 4) {
            return (in0 || (col >= r[2] && col < r[3])) ? 0.0f : -INFINITY;
        }
        return in0 ? 0.0f : -INFINITY;
    }
    return __half2float(((const half *) m_row)[col]);
}

static __device__ __forceinline__ int64_t spt_clamp(const int64_t v, const int64_t lo, const int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// the unmasked keys of a range-mask row clamped to [0, n_kv): [lo0, lo0 + len0) and [lo1, lo1 + len1)
static __device__ __forceinline__ void spt_ranges(const char * m_row, const int mrange, const int64_t n_kv,
        int64_t & lo0, int64_t & len0, int64_t & lo1, int64_t & len1) {
    lo1 = 0;
    len1 = 0;
    if (mrange == 0) {
        lo0 = 0;
        len0 = n_kv;
        return;
    }
    const int * r = (const int *) m_row;
    lo0  = spt_clamp(r[0], 0, n_kv);
    len0 = spt_clamp(r[1], lo0, n_kv) - lo0;
    if (mrange == 4) {
        lo1  = spt_clamp(r[2], 0, n_kv);
        len1 = spt_clamp(r[3], lo1, n_kv) - lo1;
    }
}

static __device__ __forceinline__ const char * spt_krow(const spt_params & p, const int64_t col) {
    const int64_t row = p.krows != nullptr ? (int64_t) p.krows[col] : col;
    return p.k + row*(int64_t) p.nbk2;
}

// 8 consecutive key values e0..e0+7 as f32 (e0 % 8 == 0). Every stage reads keys through this.
static __device__ __forceinline__ void spt_load8(const char * row, const int type, const int e0, float * v) {
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        const uint32_t * p = (const uint32_t *) (row + 2*e0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = p[i];
            if (type == GGML_TYPE_F16) {
                const half2 h = *(const half2 *) &x;
                v[2*i + 0] = __low2float(h);
                v[2*i + 1] = __high2float(h);
            } else {
                v[2*i + 0] = __uint_as_float(x << 16);
                v[2*i + 1] = __uint_as_float(x & 0xffff0000u);
            }
        }
    } else if (type == GGML_TYPE_F32) {
        const float * p = (const float *) (row + 4*e0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = p[i];
        }
    } else if (type == GGML_TYPE_Q8_0) {
        const char *     b  = row + (e0/QK8_0)*sizeof(block_q8_0);
        const float      d  = __half2float(*(const half *) b);
        const uint16_t * qs = (const uint16_t *) (b + sizeof(half) + e0 % QK8_0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t u = qs[i];
            v[2*i + 0] = __fmul_rn(d, (float) (int8_t) (u & 0xff));
            v[2*i + 1] = __fmul_rn(d, (float) (int8_t) (u >> 8));
        }
    } else {
        const char *     b  = row + (e0/QK4_0)*sizeof(block_q4_0);
        const float      d  = __half2float(*(const half *) b);
        const int        j  = e0 % QK4_0;
        const uint16_t * qs = (const uint16_t *) (b + sizeof(half) + (j & 15));
        const int        sh = j >= 16 ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = qs[i];
            v[2*i + 0] = __fmul_rn(d, (float) ((int) ((u >> sh) & 0xf) - 8));
            v[2*i + 1] = __fmul_rn(d, (float) ((int) ((u >> (8 + sh)) & 0xf) - 8));
        }
    }
}

static __device__ __forceinline__ uint32_t spt_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// inclusive block scan; total = sum over the block. Ends with a barrier.
template <int NT>
static __device__ __forceinline__ int spt_block_scan(int x, int * s_ws, int & total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == 31) {
        s_ws[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int t = lane < NT/32 ? s_ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) {
                t += y;
            }
        }
        if (lane < NT/32) {
            s_ws[lane] = t;
        }
    }
    __syncthreads();
    const int res = x + (warp > 0 ? s_ws[warp - 1] : 0);
    total = s_ws[NT/32 - 1];
    __syncthreads();
    return res;
}

// The bin b (counted from the top) where the running count of hist[nb-1 .. b] first reaches need (1 <= need <= total):
// above = count in bins > b, cnt = hist[b]. Ends with a barrier.
template <int NT>
static __device__ void spt_find_bin(const unsigned int * hist, const int nb, const int need, int * s_ws, int * s_res,
        int & bin, int & above, int & cnt) {
    const int per = nb / NT;
    const int top = nb - 1 - (int) threadIdx.x*per;
    int local = 0;
    for (int j = 0; j < per; ++j) {
        local += (int) hist[top - j];
    }
    int total;
    const int incl = spt_block_scan<NT>(local, s_ws, total);
    const int excl = incl - local;
    if (excl < need && need <= incl) {
        int acc = excl;
        for (int j = 0; j < per; ++j) {
            const int h = (int) hist[top - j];
            if (acc + h >= need) {
                s_res[0] = top - j;
                s_res[1] = acc;
                s_res[2] = h;
                break;
            }
            acc += h;
        }
    }
    __syncthreads();
    bin   = s_res[0];
    above = s_res[1];
    cnt   = s_res[2];
    __syncthreads();
}

// The k-th largest (1 <= k <= number of accepted values) of the values get(i, v) accepts, i < n:
// n_gt = accepted values above it, n_eq = accepted values equal to it. Three histogram levels of 11, 11 and 10 bits.
template <int NT, typename F>
static __device__ uint32_t spt_select(const F & get, const int n, const int k, unsigned int * s_hist, int * s_ws, int * s_res,
        int & n_gt, int & n_eq) {
    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      need   = k;
    int      gt     = 0;
    int      eq     = 0;
    for (int lvl = 0; lvl < 3; ++lvl) {
        const int shift = lvl == 0 ? 21 : (lvl == 1 ? 10 : 0);
        const int nb    = lvl == 2 ? 1024 : 2048;
        for (int b = threadIdx.x; b < 2048; b += NT) {
            s_hist[b] = 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += NT) {
            uint32_t v;
            if (get(i, v) && (v & pmask) == prefix) {
                atomicAdd(&s_hist[(v >> shift) & (nb - 1)], 1u);
            }
        }
        __syncthreads();
        int bin, above, cnt;
        spt_find_bin<NT>(s_hist, nb, need, s_ws, s_res, bin, above, cnt);
        prefix |= (uint32_t) bin << shift;
        pmask  |= (uint32_t) (nb - 1) << shift;
        gt     += above;
        need   -= above;
        eq      = cnt;
    }
    n_gt = gt;
    n_eq = eq;
    return prefix;
}

// ascending bitonic sort of a[0, P), P a power of two; the caller syncs before, it ends with a barrier
template <int NT>
static __device__ void spt_bitonic(uint32_t * a, const int P) {
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += NT) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t x = a[i];
                    const uint32_t y = a[ixj];
                    if ((x > y) == ((i & k) == 0)) {
                        a[i]   = y;
                        a[ixj] = x;
                    }
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ int spt_pow2(const int n) {
    int P = 1;
    while (P < n) {
        P <<= 1;
    }
    return P;
}

// one row per block: q rotated (WHT-128 when requested), split into f16 hi + lo, the f16 overflow flag per head
template <int D, int NH>
static __global__ void __launch_bounds__(128) spt_prep(const spt_params p) {
    constexpr int PER = D / 32;
    const int r    = blockIdx.x;
    const int tok  = p.tok0 + r;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int h = warp; h < NH; h += 4) {
        const float * src = (const float *) (p.q + (size_t) tok*p.nbq2 + (size_t) h*p.nbq1);
        float x[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            x[j] = src[(j/4)*128 + 4*lane + (j % 4)];
        }
        if (D == 128 && p.rot) {
            // same butterfly and scaling as lightning_indexer_rot_q_wht128
            const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
            x[0] = a0 + a2; x[1] = a1 + a3; x[2] = a0 - a2; x[3] = a1 - a3;
#pragma unroll
            for (int mm = 1; mm <= 16; mm <<= 1) {
                const bool  hi = (lane & mm) != 0;
                const float o0 = __shfl_xor_sync(0xffffffffu, x[0], mm);
                const float o1 = __shfl_xor_sync(0xffffffffu, x[1], mm);
                const float o2 = __shfl_xor_sync(0xffffffffu, x[2], mm);
                const float o3 = __shfl_xor_sync(0xffffffffu, x[3], mm);
                x[0] = hi ? (o0 - x[0]) : (x[0] + o0);
                x[1] = hi ? (o1 - x[1]) : (x[1] + o1);
                x[2] = hi ? (o2 - x[2]) : (x[2] + o2);
                x[3] = hi ? (o3 - x[3]) : (x[3] + o3);
            }
            constexpr float inv_sqrt128 = 0.08838834764831844f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = x[j]*inv_sqrt128;
            }
        }
        const size_t base = ((size_t) r*NH + h)*D;
        bool ovf = false;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int  e  = (j/4)*128 + 4*lane + (j % 4);
            const half hi = __float2half_rn(x[j]);
            p.qf[base + e] = x[j];
            p.qh[base + e] = hi;
            p.ql[base + e] = __float2half_rn(x[j] - __half2float(hi));
            ovf = ovf || spt_f16_ovf(x[j]);
        }
        ovf = __any_sync(0xffffffffu, ovf);
        if (lane == 0) {
            p.qovf[r*NH + h] = ovf ? 1 : 0;
        }
    }
    if (threadIdx.x < NH) {
        p.wv[r*NH + threadIdx.x] = ((const float *) (p.w + (size_t) tok*p.nbw1))[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        p.row_cnt[r] = 0;
        p.row_nan[r] = 0;
        if (r == 0) {
            *p.fb_cnt = 0;
            if (p.first) {
                atomicAdd(&g_spt_stats[3], 1ull);
            }
        }
    }
}

// Stage 1: score S stratified samples per row (unmasked keys only for a range mask). Only the threshold depends on
// these scores; exactness comes from the candidate count check in stage 3.
template <int D, int NH>
static __global__ void __launch_bounds__(256) spt_sample(const spt_params p) {
    constexpr int HC = (4096 / D) < NH ? (4096 / D) : NH;
    __shared__ float4 s_q[HC*D/4];
    __shared__ float  s_w[NH];

    const int    r     = blockIdx.y;
    const int    tok   = p.tok0 + r;
    const int    i     = blockIdx.x*256 + threadIdx.x;
    const char * m_row = p.m + (size_t) tok*p.nbm1;

    int64_t lo0, len0, lo1, len1;
    spt_ranges(m_row, p.mrange, p.n_kv, lo0, len0, lo1, len1);
    const int64_t nv    = len0 + len1;
    const int64_t s_eff = nv < p.S ? nv : p.S;
    const bool    act   = i < s_eff;
    int64_t col = 0;
    if (act) {
        const int64_t lo = (int64_t) i*nv/s_eff;
        const int64_t hi = (int64_t) (i + 1)*nv/s_eff;
        const int64_t u  = lo + (int64_t) (spt_hash((uint32_t) i*0x9e3779b9u ^ (uint32_t) tok*0x85ebca6bu) % (uint32_t) (hi - lo));
        col = u < len0 ? lo0 + u : lo1 + (u - len0);
    }
    if (threadIdx.x < NH) {
        s_w[threadIdx.x] = p.wv[r*NH + threadIdx.x];
    }
    const char * krow  = act ? spt_krow(p, col) : nullptr;
    float        score = 0.0f;
    for (int h0 = 0; h0 < NH; h0 += HC) {
        __syncthreads();
        const float4 * qsrc = (const float4 *) (p.qf + ((size_t) r*NH + h0)*D);
        for (int j = threadIdx.x; j < HC*D/4; j += 256) {
            s_q[j] = qsrc[j];
        }
        __syncthreads();
        if (act) {
            float dot[HC];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                dot[h] = 0.0f;
            }
            for (int e = 0; e < D; e += 8) {
                float v[8];
                spt_load8(krow, p.ktype, e, v);
#pragma unroll
                for (int h = 0; h < HC; ++h) {
                    const float4 a = s_q[(h*D + e)/4 + 0];
                    const float4 b = s_q[(h*D + e)/4 + 1];
                    float d = dot[h];
                    d = fmaf(a.x, v[0], d); d = fmaf(a.y, v[1], d); d = fmaf(a.z, v[2], d); d = fmaf(a.w, v[3], d);
                    d = fmaf(b.x, v[4], d); d = fmaf(b.y, v[5], d); d = fmaf(b.z, v[6], d); d = fmaf(b.w, v[7], d);
                    dot[h] = d;
                }
            }
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                score += fmaxf(dot[h], 0.0f)*s_w[h0 + h];
            }
        }
    }
    if (i < p.S) {
        uint32_t key = 0;
        if (act) {
            const float mv = p.mrange != 0 ? 0.0f : spt_mask(m_row, col, 0);
            key = spt_key(mv == -INFINITY ? -INFINITY : score + mv);
        }
        p.samples[(size_t) r*p.S + i] = key;
    }
}

// Stage 1 (cont.): per row, the sample rank that sits 5 sigma below the expected rank of the k-th score
static __global__ void __launch_bounds__(SPT_SEL_NT) spt_thresh(const spt_params p) {
    __shared__ unsigned int s_hist[2048];
    __shared__ int          s_ws[32];
    __shared__ int          s_res[4];

    const int        r   = blockIdx.x;
    const uint32_t * smp = p.samples + (size_t) r*p.S;

    int nvs = 0;
    for (int i = threadIdx.x; i < p.S; i += SPT_SEL_NT) {
        nvs += smp[i] > SPT_KEY_NINF ? 1 : 0;
    }
    int total;
    spt_block_scan<SPT_SEL_NT>(nvs, s_ws, total);
    nvs = total;

    uint32_t thr = SPT_THRESH_ALL;
    if (p.bias == 1) {
        thr = 0xffffffffu;
    } else if (p.bias == 2) {
        thr = 0u;
    } else {
        int64_t lo0, len0, lo1, len1;
        spt_ranges(p.m + (size_t) (p.tok0 + r)*p.nbm1, p.mrange, p.n_kv, lo0, len0, lo1, len1);
        const int64_t nv    = len0 + len1;
        const int64_t s_eff = nv < p.S ? nv : p.S;
        const float   nv_est = p.mrange != 0 ? (float) nv : (s_eff > 0 ? (float) p.n_kv*(float) nvs/(float) s_eff : 0.0f);
        if (nvs > 0 && nv_est > 0.75f*(float) p.row_cap) {
            const float mu = (float) p.K*(float) nvs/nv_est;
            const int   j  = (int) ceilf(mu + 5.0f*sqrtf(mu)) + 1;
            if (j <= nvs) {
                int n_gt, n_eq;
                const auto get = [&](const int i, uint32_t & v) { v = smp[i]; return true; };
                thr = spt_select<SPT_SEL_NT>(get, p.S, j, s_hist, s_ws, s_res, n_gt, n_eq);
            }
        }
    }
    if (threadIdx.x == 0) {
        p.thresh[r] = thr;
    }
}

#if defined(AMPERE_MMA_AVAILABLE)
static __device__ __forceinline__ bool spt_range_live(const char * m_row, const int mrange, const int64_t lo, const int64_t hi) {
    const int * r = (const int *) m_row;
    if (r[0] < r[1] && r[0] < hi && r[1] > lo) {
        return true;
    }
    return mrange == 4 && r[2] < r[3] && r[2] < hi && r[3] > lo;
}

static __device__ __forceinline__ void spt_ldsm4(uint32_t (&r)[4], const uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void spt_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void spt_store_k(char * dst_hi, char * dst_lo, const float * v, bool & ovf) {
    uint32_t hi[4];
    uint32_t lo[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half h0 = __float2half_rn(v[2*i + 0]);
        const half h1 = __float2half_rn(v[2*i + 1]);
        const half l0 = __float2half_rn(v[2*i + 0] - __half2float(h0));
        const half l1 = __float2half_rn(v[2*i + 1] - __half2float(h1));
        const half2 hh = __halves2half2(h0, h1);
        const half2 ll = __halves2half2(l0, l1);
        hi[i] = *(const uint32_t *) &hh;
        lo[i] = *(const uint32_t *) &ll;
        ovf = ovf || spt_f16_ovf(v[2*i + 0]) || spt_f16_ovf(v[2*i + 1]);
    }
    *(uint4 *) dst_hi = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    *(uint4 *) dst_lo = make_uint4(lo[0], lo[1], lo[2], lo[3]);
}
#endif // defined(AMPERE_MMA_AVAILABLE)

// Stage 2 and the exact fallback: one scorer, so every stage sees bit-identical scores.
//   score(t, c) = tree_sum_h(fmaxf(dot_h, 0) * w_h), dot_h = q_lo.k_hi + q_hi.k_lo + q_hi.k_hi (f16 MMA, f32 accumulate)
//   with an f32 fmaf chain instead for every (row, key) where q or k does not fit f16; then the mask.
// Tile: 64 rows (64/NH tokens x NH heads) x 64 keys, 4 warps of 32 x 32, D in steps of 16, double-buffered staging.
// blockIdx.y picks the token tile (chunk rows, or fallback slots), blockIdx.x strides over key tiles.
template <int D, int NH>
static __global__ void __launch_bounds__(SPT_NT, 3) spt_score(const spt_params p) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int TT    = SPT_MT / NH;
    constexpr int NSTEP = D / 16;

    __shared__ __align__(16) char s_raw[SPT_SMEM_BYTES];
    __shared__ float    s_w[SPT_MT];
    __shared__ int      s_qovf[SPT_MT];
    __shared__ int      s_kovf[SPT_NT];
    __shared__ int      s_row[TT];
    __shared__ int      s_slot[TT];
    __shared__ uint32_t s_p0[TT];
    __shared__ uint32_t s_p1[TT];
    __shared__ int      s_p2[TT];

    const int  tid  = threadIdx.x;
    const int  warp = tid >> 5;
    const int  lane = tid & 31;
    const bool fbm  = p.mode == SPT_HIST || p.mode == SPT_COUNT_EQ || p.mode == SPT_COLLECT;

    const int n_avail = fbm ? *p.fb_cnt : p.nr;
    if ((int) blockIdx.y*TT >= n_avail) {
        return;
    }
    const int tv = min(TT, n_avail - (int) blockIdx.y*TT);

    if (tid < TT) {
        const int t    = tid < tv ? tid : tv - 1;
        const int slot = blockIdx.y*TT + t;
        const int row  = fbm ? p.fb_rows[slot] : slot;
        uint32_t p0 = 0, p1 = 0;
        int      p2 = 0;
        if (p.mode == SPT_COMPACT) {
            p0 = p.thresh[row];
        } else if (p.mode == SPT_HIST) {
            if (p.level > 0) {
                p0 = p.fbs[slot].prefix;
                p1 = p.fbs[slot].pmask;
            }
        } else if (fbm) {
            p0 = p.fbs[slot].kth;
            p1 = (uint32_t) p.fbs[slot].rank_mode;
            p2 = p.fbs[slot].need_eq;
        }
        s_row[tid]  = row;
        s_slot[tid] = slot;
        s_p0[tid]   = p0;
        s_p1[tid]   = p1;
        s_p2[tid]   = p2;
    }
    __syncthreads();
    int qo = 0;
    if (tid < SPT_MT) {
        const int  t  = tid / NH;
        const bool ok = t < tv;
        qo = ok ? p.qovf[s_row[t]*NH + tid % NH] : 0;
        s_w[tid]    = ok ? p.wv[s_row[t]*NH + tid % NH] : 0.0f;
        s_qovf[tid] = qo;
    }
    const bool any_qovf = __syncthreads_or(qo) != 0;

    bool all_above = true;
    bool any_rank  = false;
    for (int t = 0; t < tv; ++t) {
        all_above = all_above && s_p0[t] > SPT_KEY_NINF;
        any_rank  = any_rank || s_p1[t] != 0;
    }
    if (p.mode == SPT_COUNT_EQ && !any_rank) {
        return;
    }

    const bool has_lo = p.ktype != GGML_TYPE_F16;
    const int  wm     = warp >> 1;
    const int  wn     = warp & 1;
    const int  nrv    = tv*NH;
    const bool mlive0 = wm*32 < nrv;
    const bool mlive1 = wm*32 + 16 < nrv;

    // staging loaders: thread -> (q row, half) and (key, half)
    const int    lr    = tid >> 1;
    const int    lh    = tid & 1;
    const int    qt    = min(lr / NH, tv - 1);
    const size_t qoff  = ((size_t) s_row[qt]*NH + lr % NH)*D + lh*8;
    const half * gqh   = p.qh + qoff;
    const half * gql   = p.ql + qoff;
    const int    s_off = (lr*SPT_LD + lh*8)*2;

    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(s_raw);
    const uint32_t a_off = ((wm*32 + (lane & 15))*SPT_LD + (lane >> 4)*8)*2;
    const uint32_t b_off = ((wn*32 + (lane & 7) + ((lane >> 4) << 3))*SPT_LD + ((lane >> 3) & 1)*8)*2;
    float * s_part = (float *) s_raw;

    for (int tile = blockIdx.x; tile < p.n_tiles; tile += gridDim.x) {
        const int64_t c0 = (int64_t) tile*SPT_KT;
        const int     nk = (int) min((int64_t) SPT_KT, p.n_kv - c0);

        int live_t = 0;
        if (p.mrange != 0) {
            if (tid < tv) {
                live_t = spt_range_live(p.m + (size_t) (p.tok0 + s_row[tid])*p.nbm1, p.mrange, c0, c0 + nk) ? 1 : 0;
            }
        } else {
            for (int idx = tid; idx < tv*SPT_KT; idx += SPT_NT) {
                const int t = idx >> 6;
                const int c = idx & 63;
                if (c < nk && __half2float(((const half *) (p.m + (size_t) (p.tok0 + s_row[t])*p.nbm1))[c0 + c]) != -INFINITY) {
                    live_t = 1;
                }
            }
        }
        const bool live = __syncthreads_or(live_t) != 0;
        if (!live && p.mode == SPT_COMPACT && all_above) {
            continue; // every score of the tile is -inf and no row keeps -inf
        }

        if (live) {
            float acc[2][4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[mi][ni][j] = 0.0f;
                    }
                }
            }
            bool kovf = false;
            const bool   lk_ok = lr < nk;
            const char * krow  = lk_ok ? spt_krow(p, c0 + lr) : nullptr;
            float kv[8];

            cp_async_cg_16<0>(sbase + 0*SPT_ARR_BYTES + s_off, gqh);
            cp_async_cg_16<0>(sbase + 1*SPT_ARR_BYTES + s_off, gql);
            if (lk_ok) {
                spt_load8(krow, p.ktype, lh*8, kv);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kv[j] = 0.0f;
                }
            }
            spt_store_k(s_raw + 2*SPT_ARR_BYTES + s_off, s_raw + 3*SPT_ARR_BYTES + s_off, kv, kovf);
            cp_async_wait_all();
            __syncthreads();

#pragma unroll 1
            for (int s = 0; s < NSTEP; ++s) {
                const int  b    = s & 1;
                const bool more = s + 1 < NSTEP;
                if (more) {
                    const uint32_t nb = sbase + (b ^ 1)*SPT_STAGE_BYTES;
                    cp_async_cg_16<0>(nb + 0*SPT_ARR_BYTES + s_off, gqh + (s + 1)*16);
                    cp_async_cg_16<0>(nb + 1*SPT_ARR_BYTES + s_off, gql + (s + 1)*16);
                    if (lk_ok) {
                        spt_load8(krow, p.ktype, (s + 1)*16 + lh*8, kv);
                    }
                }
                if (mlive0) {
                    const uint32_t cb = sbase + b*SPT_STAGE_BYTES;
                    uint32_t bh[2][4];
                    uint32_t bl[2][4];
#pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        spt_ldsm4(bh[np], cb + 2*SPT_ARR_BYTES + b_off + np*16*SPT_LD*2);
                        if (has_lo) {
                            spt_ldsm4(bl[np], cb + 3*SPT_ARR_BYTES + b_off + np*16*SPT_LD*2);
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (mi == 1 && !mlive1) {
                            continue;
                        }
                        uint32_t ah[4];
                        uint32_t al[4];
                        spt_ldsm4(ah, cb + 0*SPT_ARR_BYTES + a_off + mi*16*SPT_LD*2);
                        spt_ldsm4(al, cb + 1*SPT_ARR_BYTES + a_off + mi*16*SPT_LD*2);
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int np = ni >> 1;
                            const int o  = (ni & 1)*2;
                            spt_mma(acc[mi][ni], al, bh[np][o], bh[np][o + 1]);
                            if (has_lo) {
                                spt_mma(acc[mi][ni], ah, bl[np][o], bl[np][o + 1]);
                            }
                            spt_mma(acc[mi][ni], ah, bh[np][o], bh[np][o + 1]);
                        }
                    }
                }
                if (more) {
                    char * nb = s_raw + (b ^ 1)*SPT_STAGE_BYTES;
                    spt_store_k(nb + 2*SPT_ARR_BYTES + s_off, nb + 3*SPT_ARR_BYTES + s_off, kv, kovf);
                    cp_async_wait_all();
                }
                __syncthreads();
            }

            // the staging buffers are free: per-head partials fmaxf(dot, 0) * w
            const int g = lane >> 2;
            const int c = lane & 3;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if ((mi == 0 && !mlive0) || (mi == 1 && !mlive1)) {
                    continue;
                }
                const int r0 = wm*32 + mi*16 + g;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = wn*32 + ni*8 + 2*c;
                    s_part[(r0 + 0)*SPT_PLD + col + 0] = __fmul_rn(fmaxf(acc[mi][ni][0], 0.0f), s_w[r0 + 0]);
                    s_part[(r0 + 0)*SPT_PLD + col + 1] = __fmul_rn(fmaxf(acc[mi][ni][1], 0.0f), s_w[r0 + 0]);
                    s_part[(r0 + 8)*SPT_PLD + col + 0] = __fmul_rn(fmaxf(acc[mi][ni][2], 0.0f), s_w[r0 + 8]);
                    s_part[(r0 + 8)*SPT_PLD + col + 1] = __fmul_rn(fmaxf(acc[mi][ni][3], 0.0f), s_w[r0 + 8]);
                }
            }
            s_kovf[tid] = kovf ? 1 : 0;
            const bool any_kovf = __syncthreads_or(kovf ? 1 : 0) != 0;
            if (any_qovf || any_kovf) {
                for (int idx = tid; idx < nrv*SPT_KT; idx += SPT_NT) {
                    const int i  = idx >> 6;
                    const int cc = idx & 63;
                    if (cc >= nk || !(s_qovf[i] || s_kovf[2*cc] || s_kovf[2*cc + 1])) {
                        continue;
                    }
                    const float * qv = p.qf + ((size_t) s_row[i / NH]*NH + i % NH)*D;
                    const char *  kr = spt_krow(p, c0 + cc);
                    float dot = 0.0f;
                    for (int e = 0; e < D; e += 8) {
                        float v[8];
                        spt_load8(kr, p.ktype, e, v);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot = fmaf(qv[e + j], v[j], dot);
                        }
                    }
                    s_part[i*SPT_PLD + cc] = __fmul_rn(fmaxf(dot, 0.0f), s_w[i]);
                }
                __syncthreads();
            }

#pragma unroll
            for (int st = NH/2; st >= 1; st >>= 1) {
                const int n = tv*st*SPT_KT;
                for (int idx = tid; idx < n; idx += SPT_NT) {
                    const int t   = idx / (st*SPT_KT);
                    const int rem = idx - t*st*SPT_KT;
                    float * a = s_part + (t*NH + (rem >> 6))*SPT_PLD + (rem & 63);
                    *a = __fadd_rn(*a, a[st*SPT_PLD]);
                }
                __syncthreads();
            }
        }

        for (int t = warp; t < tv; t += 4) {
            const int      row   = s_row[t];
            const int      slot  = s_slot[t];
            const uint32_t p0    = s_p0[t];
            const uint32_t p1    = s_p1[t];
            const int      p2    = s_p2[t];
            const char *   m_row = p.m + (size_t) (p.tok0 + row)*p.nbm1;
            const uint32_t lt    = (1u << lane) - 1u;
            int eq_seen = 0;
            int eq_base = 0;
            if (p.mode == SPT_COLLECT && p1 != 0) {
                eq_base = p.eq_tiles[(size_t) slot*p.n_tiles + tile];
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int     c     = rr*32 + lane;
                const bool    valid = c < nk;
                const int64_t col   = c0 + c;
                float sc = -INFINITY;
                if (valid && live) {
                    const float mv = spt_mask(m_row, col, p.mrange);
                    sc = mv == -INFINITY ? -INFINITY : __fadd_rn(s_part[t*NH*SPT_PLD + c], mv);
                }
                const uint32_t key = spt_key(sc);
                if (p.mode == SPT_COMPACT) {
                    const bool     pred = valid && key >= p0;
                    const uint32_t bal  = __ballot_sync(0xffffffffu, pred);
                    const uint32_t nanb = __ballot_sync(0xffffffffu, valid && key == 0u);
                    unsigned int base = 0;
                    if (lane == 0 && bal != 0) {
                        base = atomicAdd(&p.row_cnt[row], (unsigned int) __popc(bal));
                    }
                    if (lane == 0 && nanb != 0) {
                        atomicAdd(&p.row_nan[row], (unsigned int) __popc(nanb));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (pred) {
                        const unsigned int pos = base + (unsigned int) __popc(bal & lt);
                        if (pos < (unsigned int) p.row_cap) {
                            p.cand[(size_t) row*p.row_cap + pos] = make_uint2(key, (uint32_t) col);
                        }
                    }
                } else if (p.mode == SPT_HIST) {
                    const int      shift = p.level == 0 ? 21 : (p.level == 1 ? 10 : 0);
                    const uint32_t nbm   = p.level == 2 ? 1023u : 2047u;
                    const bool     pred  = valid && (key & p1) == p0;
                    const uint32_t bin   = pred ? ((key >> shift) & nbm) : 0xffffffffu;
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (pred && lane == __ffs(peers) - 1) {
                        atomicAdd(&p.hist[(size_t) slot*2048 + bin], (unsigned int) __popc(peers));
                    }
                } else if (p.mode == SPT_COUNT_EQ) {
                    if (p1 != 0) {
                        eq_seen += __popc(__ballot_sync(0xffffffffu, valid && key == p0));
                    }
                } else if (p.mode == SPT_COLLECT) {
                    const bool gt = valid && key > p0;
                    const bool eq = valid && key == p0;
                    bool inc = gt || eq;
                    if (p1 != 0) {
                        const uint32_t eb = __ballot_sync(0xffffffffu, eq);
                        inc = gt || (eq && eq_base + eq_seen + __popc(eb & lt) < p2);
                        eq_seen += __popc(eb);
                    }
                    const uint32_t bal = __ballot_sync(0xffffffffu, inc);
                    int base = 0;
                    if (lane == 0 && bal != 0) {
                        base = atomicAdd(&p.out_cnt[slot], __popc(bal));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (inc) {
                        const int pos = base + __popc(bal & lt);
                        if (pos < p.K) {
                            p.out_buf[(size_t) slot*p.K + pos] = (int) col;
                        }
                    }
                } else if (valid) {
                    ((float *) (p.dense + (size_t) (p.tok0 + row)*p.dnb1))[col] = sc;
                }
            }
            if (p.mode == SPT_COUNT_EQ && p1 != 0 && lane == 0) {
                p.eq_tiles[(size_t) slot*p.n_tiles + tile] = eq_seen;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// Stage 3A: exact top-k of the candidate list; rows that overflowed or came up short are queued for the fallback.
// Order: highest score first, the lower column on equal scores; output columns ascending.
static __global__ void __launch_bounds__(SPT_SEL_NT) spt_stage3a(const spt_params p) {
    __shared__ unsigned int s_hist[2048];
    __shared__ uint32_t     s_a[SPT_MAX_K];
    __shared__ uint32_t     s_b[SPT_MAX_K];
    __shared__ int          s_ws[32];
    __shared__ int          s_res[4];
    __shared__ int          s_n;

    const int          r    = blockIdx.x;
    const int          K    = p.K;
    const unsigned int cnt  = p.row_cnt[r];
    const bool         fill = cnt < (unsigned int) K && p.thresh[r] == SPT_THRESH_ALL && p.row_nan[r] == 0;
    if (cnt > (unsigned int) p.row_cap || (cnt < (unsigned int) K && !fill)) {
        if (threadIdx.x == 0) {
            p.fb_rows[atomicAdd(p.fb_cnt, 1)] = r;
            atomicAdd(&g_spt_stats[2], 1ull);
        }
        return;
    }
    if (threadIdx.x == 0) {
        atomicAdd(&g_spt_stats[0], 1ull);
        atomicAdd(&g_spt_stats[1], (unsigned long long) cnt);
    }
    const uint2 * cand = p.cand + (size_t) r*p.row_cap;
    const int     n    = (int) cnt;
    const int     P    = spt_pow2(K);

    if (fill) {
        // every key that was not kept is -inf: the rest of the top-k is the lowest columns that were not kept
        for (int i = threadIdx.x; i < P; i += SPT_SEL_NT) {
            s_a[i] = i < n ? cand[i].y : 0xffffffffu;
        }
        __syncthreads();
        spt_bitonic<SPT_SEL_NT>(s_a, P);
        for (int j = threadIdx.x; j < K - n; j += SPT_SEL_NT) {
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((int64_t) s_a[mid] - mid > j) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            s_b[n + j] = (uint32_t) (j + lo);
        }
        for (int i = threadIdx.x; i < P; i += SPT_SEL_NT) {
            if (i < n) {
                s_b[i] = s_a[i];
            } else if (i >= K) {
                s_b[i] = 0xffffffffu;
            }
        }
        __syncthreads();
    } else {
        int n_gt, n_eq;
        const auto get_key = [&](const int i, uint32_t & v) { v = cand[i].x; return true; };
        const uint32_t kth     = spt_select<SPT_SEL_NT>(get_key, n, K, s_hist, s_ws, s_res, n_gt, n_eq);
        const int      need_eq = K - n_gt;
        uint32_t col_lim = 0xffffffffu;
        if (n_eq > need_eq) {
            int g2, e2;
            const auto get_col = [&](const int i, uint32_t & v) {
                const uint2 c = cand[i];
                v = ~c.y;
                return c.x == kth;
            };
            col_lim = ~spt_select<SPT_SEL_NT>(get_col, n, need_eq, s_hist, s_ws, s_res, g2, e2);
        }
        if (threadIdx.x == 0) {
            s_n = 0;
        }
        for (int i = K + threadIdx.x; i < P; i += SPT_SEL_NT) {
            s_b[i] = 0xffffffffu;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += SPT_SEL_NT) {
            const uint2 c = cand[i];
            if (c.x > kth || (c.x == kth && c.y <= col_lim)) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < K) {
                    s_b[pos] = c.y;
                }
            }
        }
        __syncthreads();
    }
    spt_bitonic<SPT_SEL_NT>(s_b, P);
    int32_t * out = (int32_t *) (p.out + (size_t) (p.tok0 + r)*p.nbo1);
    for (int i = threadIdx.x; i < K; i += SPT_SEL_NT) {
        out[i] = (int32_t) s_b[i];
    }
}

// Fallback: after each histogram pass over all keys, fix the next digit of the k-th key of every queued row
static __global__ void __launch_bounds__(SPT_SEL_NT) spt_fb_digit(const spt_params p) {
    __shared__ unsigned int s_hist[2048];
    __shared__ int          s_ws[32];
    __shared__ int          s_res[4];

    const int slot = blockIdx.x;
    if (slot >= *p.fb_cnt) {
        return;
    }
    unsigned int * gh = p.hist + (size_t) slot*2048;
    for (int b = threadIdx.x; b < 2048; b += SPT_SEL_NT) {
        s_hist[b] = gh[b];
        gh[b] = 0;
    }
    __syncthreads();
    spt_fb_state st;
    if (p.level == 0) {
        st = { 0u, 0u, p.K, 0, 0u, 0, 0, 0 };
    } else {
        st = p.fbs[slot];
    }
    const int shift = p.level == 0 ? 21 : (p.level == 1 ? 10 : 0);
    const int nb    = p.level == 2 ? 1024 : 2048;
    int bin, above, cnt;
    spt_find_bin<SPT_SEL_NT>(s_hist, nb, st.need, s_ws, s_res, bin, above, cnt);
    if (threadIdx.x == 0) {
        st.prefix |= (uint32_t) bin << shift;
        st.pmask  |= (uint32_t) (nb - 1) << shift;
        st.gt     += above;
        st.need   -= above;
        if (p.level == 2) {
            st.kth       = st.prefix;
            st.need_eq   = st.need;
            st.rank_mode = cnt > st.need ? 1 : 0;
            p.out_cnt[slot] = 0;
        }
        p.fbs[slot] = st;
    }
}

// Fallback: per-tile counts of keys equal to the k-th key -> exclusive prefix, for rows with more ties than slots
static __global__ void __launch_bounds__(SPT_SEL_NT) spt_fb_scan(const spt_params p) {
    __shared__ int s_ws[32];

    const int slot = blockIdx.x;
    if (slot >= *p.fb_cnt || p.fbs[slot].rank_mode == 0) {
        return;
    }
    int * e = p.eq_tiles + (size_t) slot*p.n_tiles;
    int carry = 0;
    for (int b = 0; b < p.n_tiles; b += SPT_SEL_NT) {
        const int i = b + threadIdx.x;
        const int x = i < p.n_tiles ? e[i] : 0;
        int total;
        const int incl = spt_block_scan<SPT_SEL_NT>(x, s_ws, total);
        if (i < p.n_tiles) {
            e[i] = carry + incl - x;
        }
        carry += total;
    }
}

static __global__ void __launch_bounds__(SPT_SEL_NT) spt_fb_finish(const spt_params p) {
    __shared__ uint32_t s_b[SPT_MAX_K];

    const int slot = blockIdx.x;
    if (slot >= *p.fb_cnt) {
        return;
    }
    const int K = p.K;
    const int P = spt_pow2(K);
    for (int i = threadIdx.x; i < P; i += SPT_SEL_NT) {
        s_b[i] = i < K ? (uint32_t) p.out_buf[(size_t) slot*K + i] : 0xffffffffu;
    }
    __syncthreads();
    spt_bitonic<SPT_SEL_NT>(s_b, P);
    int32_t * out = (int32_t *) (p.out + (size_t) (p.tok0 + p.fb_rows[slot])*p.nbo1);
    for (int i = threadIdx.x; i < K; i += SPT_SEL_NT) {
        out[i] = (int32_t) s_b[i];
    }
}

static __global__ void spt_compare(const int32_t * a, const int32_t * b, const int64_t n, unsigned long long * n_diff) {
    unsigned long long d = 0;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        d += a[i] != b[i] ? 1 : 0;
    }
    if (d != 0) {
        atomicAdd(n_diff, d);
    }
}

static int spt_row_cap(const int K) {
    const int c = ((std::max)(3*K, K + 1024) + 511) / 512 * 512;
    return (std::min)((std::max)(c, 1024), 8192);
}

static int64_t spt_min_kv() {
    return (std::max)(1, spt_env_int("GGML_CUDA_SPARSE_PRETHRESH_MIN_KV", 4096));
}

static bool spt_device_ok(const int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc <= GGML_CUDA_CC_ADA_LOVELACE &&
           ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool spt_shape_ok(const ggml_tensor * L, const ggml_tensor * T) {
    const ggml_tensor * q = L->src[0];
    const ggml_tensor * k = L->src[1];
    const ggml_tensor * w = L->src[2];
    const ggml_tensor * m = L->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr) {
        return false;
    }
    const int64_t D = q->ne[0], NH = q->ne[1], n_tok = q->ne[2], ns = q->ne[3];
    const int64_t n_kv = k->ne[2];
    const int64_t K    = T->ne[0];
    if (L->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || T->type != GGML_TYPE_I32) {
        return false;
    }
    if ((D != 128 && D != 256) || (NH != 4 && NH != 16 && NH != 32 && NH != 64) || n_tok < spt_min_tok((int) NH) || ns < 1) {
        return false;
    }
    // the WHT-128 rotated pool exists only for D 128 with 4 or 16 heads (ggml_cuda_lightning_indexer_supported)
    if ((L->op_params[0] & 1) != 0 && !(D == 128 && (NH == 4 || NH == 16))) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16 && k->type != GGML_TYPE_F32 &&
        k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (k->ne[0] != D || k->ne[1] != 1 || k->ne[3] != ns || k->nb[0] != ggml_type_size(k->type) ||
        k->nb[2] % 4 != 0 || k->nb[3] % 4 != 0 || k->view_offs % 4 != 0) {
        return false;
    }
    if (q->nb[0] != sizeof(float)) {
        return false;
    }
    if (w->ne[0] != NH || w->ne[1] != n_tok || w->ne[3] != ns || w->nb[0] != sizeof(float)) {
        return false;
    }
    if (m->type == GGML_TYPE_F16) {
        if (m->ne[0] < n_kv || m->nb[0] != sizeof(ggml_fp16_t)) {
            return false;
        }
    } else if (m->type == GGML_TYPE_I32) {
        if ((m->ne[0] != 2 && m->ne[0] != 4) || m->nb[0] != sizeof(int32_t)) {
            return false;
        }
    } else {
        return false;
    }
    if (m->ne[1] < n_tok || m->ne[3] < 1) {
        return false;
    }
    if (n_kv < spt_min_kv() || n_kv > (1 << 26) || K < 1 || K > SPT_MAX_K || K >= n_kv) {
        return false;
    }
    if (T->ne[1] != n_tok || T->ne[2] != 1 || T->ne[3] != ns || T->nb[0] != sizeof(int32_t)) {
        return false;
    }
    return true;
}

int ggml_cuda_sparse_prethresh_match(const ggml_cgraph * cgraph, const int i_lid, const int device) {
    const ggml_tensor * L = cgraph->nodes[i_lid];
    if (L->op != GGML_OP_LIGHTNING_INDEXER || (L->flags & GGML_TENSOR_FLAG_OUTPUT) || L->view_src != nullptr ||
        (L->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !spt_device_ok(device)) {
        return -1;
    }
    if (ggml_node_get_use_count(cgraph, i_lid) != 1 || ggml_cuda_kv_tier_has_score(L)) {
        return -1;
    }
    for (int j = i_lid + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_TOP_K && n->src[0] == L) {
            return (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && spt_shape_ok(L, n) ? j : -1;
        }
        const bool noop = ggml_is_empty(n) || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
                          n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
        if (!noop) {
            return -1;
        }
    }
    return -1;
}

static ggml_backend_cuda_context::lid_gather_entry * spt_gather(ggml_backend_cuda_context & ctx, const ggml_tensor * L) {
    for (auto & e : ctx.lid_gathers) {
        if (e.lid == L) {
            return &e;
        }
    }
    return nullptr;
}

static bool spt_data_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * L, const ggml_tensor * T) {
    const ggml_backend_cuda_context::lid_gather_entry * ge = spt_gather(ctx, L);
    if (ge != nullptr && L->src[0]->ne[3] != 1) {
        return false;
    }
    return T->data != nullptr && L->src[0]->data != nullptr && L->src[2]->data != nullptr && L->src[3]->data != nullptr &&
           (ge != nullptr || L->src[1]->data != nullptr);
}

template <int D, int NH>
static void spt_launch_chunk(spt_params p, const int rt, cudaStream_t stream) {
    const int nr  = p.nr;
    const int fbx = (std::min)(p.n_tiles, (std::max)(128, 8192 / rt));

    spt_prep<D, NH><<<nr, 128, 0, stream>>>(p);
    spt_sample<D, NH><<<dim3((p.S + 255) / 256, nr), 256, 0, stream>>>(p);
    spt_thresh<<<nr, SPT_SEL_NT, 0, stream>>>(p);
    p.mode = SPT_COMPACT;
    spt_score<D, NH><<<dim3(p.n_tiles, rt), SPT_NT, 0, stream>>>(p);
    spt_stage3a<<<nr, SPT_SEL_NT, 0, stream>>>(p);

    // Stage 3B, predicated on the device: blocks past the queued row count exit at once
    p.mode = SPT_HIST;
    for (int lvl = 0; lvl < 3; ++lvl) {
        p.level = lvl;
        spt_score<D, NH><<<dim3(fbx, rt), SPT_NT, 0, stream>>>(p);
        spt_fb_digit<<<nr, SPT_SEL_NT, 0, stream>>>(p);
    }
    p.mode = SPT_COUNT_EQ;
    spt_score<D, NH><<<dim3(fbx, rt), SPT_NT, 0, stream>>>(p);
    spt_fb_scan<<<nr, SPT_SEL_NT, 0, stream>>>(p);
    p.mode = SPT_COLLECT;
    spt_score<D, NH><<<dim3(fbx, rt), SPT_NT, 0, stream>>>(p);
    spt_fb_finish<<<nr, SPT_SEL_NT, 0, stream>>>(p);

    if (p.dense != nullptr) {
        p.mode = SPT_DENSE;
        spt_score<D, NH><<<dim3(p.n_tiles, rt), SPT_NT, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
static void spt_launch_chunk_d(const spt_params & p, const int NH, const int rt, cudaStream_t stream) {
    switch (NH) {
        case 4:  spt_launch_chunk<D,  4>(p, rt, stream); break;
        case 16: spt_launch_chunk<D, 16>(p, rt, stream); break;
        case 32: spt_launch_chunk<D, 32>(p, rt, stream); break;
        case 64: spt_launch_chunk<D, 64>(p, rt, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// out: I32 rows laid out as T; dense: optional F32 rows laid out as L
static void spt_run(ggml_backend_cuda_context & ctx, const ggml_tensor * L, const ggml_tensor * T, char * out, const int bias,
        char * dense) {
    const ggml_tensor * q = L->src[0];
    const ggml_tensor * k = L->src[1];
    const ggml_tensor * w = L->src[2];
    const ggml_tensor * m = L->src[3];

    const int     D     = (int) q->ne[0];
    const int     NH    = (int) q->ne[1];
    const int     n_tok = (int) q->ne[2];
    const int     ns    = (int) q->ne[3];
    const int64_t n_kv  = k->ne[2];
    const int     K     = (int) T->ne[0];
    const int     TT    = SPT_MT / NH;

    ggml_backend_cuda_context::lid_gather_entry * ge = spt_gather(ctx, L);
    if (ge != nullptr) {
        GGML_ASSERT(ns == 1);
        ge->used = true;
    }

    const int row_cap = spt_row_cap(K);
    const int S       = (int) (std::min)(n_kv, (std::min)((int64_t) 8192, (std::max)((int64_t) 2048, n_kv / 32)));
    const int n_tiles = (int) ((n_kv + SPT_KT - 1) / SPT_KT);

    // the candidate lists stay L2-resident (~4 MiB); all per-row scratch stays under ~16 MiB
    const size_t row_bytes = (size_t) row_cap*sizeof(uint2) + (size_t) S*sizeof(uint32_t) + (size_t) NH*D*(sizeof(float) + 2*sizeof(half)) +
                             (size_t) n_tiles*sizeof(int) + (size_t) K*sizeof(int) + 2048*sizeof(unsigned int) + 64;
    int qchunk = (int) (std::min)(((size_t) 4 << 20) / ((size_t) row_cap*sizeof(uint2)), ((size_t) 16 << 20) / row_bytes);
    qchunk = (std::max)(TT, qchunk / TT * TT);
    qchunk = (std::min)(qchunk, (n_tok + TT - 1) / TT * TT);

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<half>         qh(pool, (size_t) qchunk*NH*D);
    ggml_cuda_pool_alloc<half>         ql(pool, (size_t) qchunk*NH*D);
    ggml_cuda_pool_alloc<float>        qf(pool, (size_t) qchunk*NH*D);
    ggml_cuda_pool_alloc<float>        wv(pool, (size_t) qchunk*NH);
    ggml_cuda_pool_alloc<int>          qovf(pool, (size_t) qchunk*NH);
    ggml_cuda_pool_alloc<uint32_t>     thresh(pool, qchunk);
    ggml_cuda_pool_alloc<unsigned int> row_cnt(pool, qchunk);
    ggml_cuda_pool_alloc<unsigned int> row_nan(pool, qchunk);
    ggml_cuda_pool_alloc<uint2>        cand(pool, (size_t) qchunk*row_cap);
    ggml_cuda_pool_alloc<uint32_t>     samples(pool, (size_t) qchunk*S);
    ggml_cuda_pool_alloc<int>          fb_cnt(pool, 1);
    ggml_cuda_pool_alloc<int>          fb_rows(pool, qchunk);
    ggml_cuda_pool_alloc<unsigned int> hist(pool, (size_t) qchunk*2048);
    ggml_cuda_pool_alloc<spt_fb_state> fbs(pool, qchunk);
    ggml_cuda_pool_alloc<int>          out_cnt(pool, qchunk);
    ggml_cuda_pool_alloc<int>          out_buf(pool, (size_t) qchunk*K);
    ggml_cuda_pool_alloc<int>          eq_tiles(pool, (size_t) qchunk*n_tiles);

    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(hist.get(), 0, (size_t) qchunk*2048*sizeof(unsigned int), stream));

    spt_params p = {};
    p.rot     = (L->op_params[0] & 1) != 0 && D == 128;
    p.nbq1    = q->nb[1];
    p.nbq2    = q->nb[2];
    p.nbw1    = w->nb[1];
    p.krows   = ge != nullptr ? ge->rows : nullptr;
    p.nbk2    = ge != nullptr ? ge->row_stride : k->nb[2];
    p.ktype   = ge != nullptr ? (int) ge->cache_type : (int) k->type;
    p.nbm1    = m->nb[1];
    p.mrange  = m->type == GGML_TYPE_I32 ? (int) m->ne[0] : 0;
    p.nbo1    = T->nb[1];
    p.dnb1    = L->nb[1];
    p.n_kv    = n_kv;
    p.n_tiles = n_tiles;
    p.K       = K;
    p.S       = S;
    p.row_cap = row_cap;
    p.bias    = bias;
    p.qh = qh.get(); p.ql = ql.get(); p.qf = qf.get(); p.wv = wv.get(); p.qovf = qovf.get();
    p.thresh = thresh.get(); p.row_cnt = row_cnt.get(); p.row_nan = row_nan.get(); p.cand = cand.get(); p.samples = samples.get();
    p.fb_cnt = fb_cnt.get(); p.fb_rows = fb_rows.get(); p.hist = hist.get(); p.fbs = fbs.get();
    p.out_cnt = out_cnt.get(); p.out_buf = out_buf.get(); p.eq_tiles = eq_tiles.get();

    bool first = true;
    for (int s = 0; s < ns; ++s) {
        p.q     = (const char *) q->data + (size_t) s*q->nb[3];
        p.w     = (const char *) w->data + (size_t) s*w->nb[3];
        p.k     = ge != nullptr ? ge->base : (const char *) k->data + (size_t) s*k->nb[3];
        p.m     = (const char *) m->data + (size_t) (s % m->ne[3])*m->nb[3];
        p.out   = out + (size_t) s*T->nb[3];
        p.dense = dense != nullptr ? dense + (size_t) s*L->nb[3] : nullptr;
        for (int t0 = 0; t0 < n_tok; t0 += qchunk) {
            p.tok0  = t0;
            p.nr    = (std::min)(qchunk, n_tok - t0);
            p.first = first ? 1 : 0;
            first   = false;
            const int rt = (p.nr + TT - 1) / TT;
            if (D == 128) {
                spt_launch_chunk_d<128>(p, NH, rt, stream);
            } else {
                spt_launch_chunk_d<256>(p, NH, rt, stream);
            }
        }
    }
}

static void spt_log_once(const ggml_tensor * L, const ggml_tensor * T, const bool elided, const int mode) {
    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        const ggml_tensor * q = L->src[0];
        GGML_LOG_INFO("[SPARSE-PRETHRESH] fused lightning indexer -> top-k: D %lld, heads %lld, n_kv %lld, k %lld, key type %s, "
                "score matrix %s, mode %d (GGML_CUDA_SPARSE_PRETHRESH=0 turns it off)\n",
                (long long) q->ne[0], (long long) q->ne[1], (long long) L->src[1]->ne[2], (long long) T->ne[0],
                ggml_type_name(L->src[1]->type), elided ? "not allocated" : "allocated, unused", mode);
    }
}

static void spt_run_checked(ggml_backend_cuda_context & ctx, const ggml_tensor * L, ggml_tensor * T, const bool elided) {
    const int mode = ggml_cuda_sparse_prethresh_mode();
    spt_log_once(L, T, elided, mode);
    if (ggml_cuda_kv_tier_has_score(L)) {
        static std::atomic<int> warned{-1};
        if (ggml_log_once(warned)) {
            GGML_LOG_WARN("[SPARSE-PRETHRESH] %s was bound for KV tier score ingestion after graph planning; its scores are not ingested\n", L->name);
        }
    }
    char * dense = (!elided && L->data != nullptr && g_spt_dump.load(std::memory_order_relaxed) != 0) ? (char *) L->data : nullptr;
    spt_run(ctx, L, T, (char *) T->data, spt_bias(), dense);

    if (mode != 2) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return; // the check reads back to the host, which a capture cannot do
    }
    const int64_t n = ggml_nelements(T);
    ggml_cuda_pool_alloc<char> ref(ctx.pool(), ggml_nbytes(T));
    spt_run(ctx, L, T, ref.get(), 1, nullptr);
    ggml_cuda_pool_alloc<unsigned long long> n_diff(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(n_diff.get(), 0, sizeof(unsigned long long), ctx.stream()));
    spt_compare<<<256, 256, 0, ctx.stream()>>>((const int32_t *) T->data, (const int32_t *) ref.get(), n, n_diff.get());
    CUDA_CHECK(cudaGetLastError());
    unsigned long long h_diff = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_diff, n_diff.get(), sizeof(h_diff), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    static std::atomic<unsigned long long> n_calls{0};
    const unsigned long long c = ++n_calls;
    if (h_diff != 0 || (c & (c - 1)) == 0) {
        ggml_log_internal(h_diff != 0 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,
                "[SPARSE-PRETHRESH] check call %llu (%s, n_kv %lld, k %lld, rows %lld): %llu of %lld indices differ from the exact path\n",
                c, L->name, (long long) L->src[1]->ne[2], (long long) T->ne[0], (long long) (T->ne[1]*T->ne[3]), h_diff, (long long) n);
    }
}

bool ggml_cuda_sparse_prethresh_eval(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const bool allow_unplanned) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_LIGHTNING_INDEXER) {
        if (node->flags & GGML_TENSOR_FLAG_FUSED_ELIDED) {
            return true;
        }
        if (!allow_unplanned || ggml_cuda_sparse_prethresh_mode() == 0) {
            return false;
        }
        const int j = ggml_cuda_sparse_prethresh_match(cgraph, i, ctx.device);
        return j >= 0 && spt_data_ok(ctx, node, cgraph->nodes[j]);
    }
    if (node->op != GGML_OP_TOP_K || node->src[0] == nullptr || node->src[0]->op != GGML_OP_LIGHTNING_INDEXER) {
        return false;
    }
    const ggml_tensor * L = node->src[0];
    if (L->flags & GGML_TENSOR_FLAG_FUSED_ELIDED) {
        ggml_cuda_sparse_prethresh_run_elided(ctx, node);
        return true;
    }
    if (!allow_unplanned || ggml_cuda_sparse_prethresh_mode() == 0) {
        return false;
    }
    for (int j = i - 1; j >= 0; --j) {
        if (cgraph->nodes[j] == L) {
            if (ggml_cuda_sparse_prethresh_match(cgraph, j, ctx.device) != i || !spt_data_ok(ctx, L, node)) {
                return false;
            }
            spt_run_checked(ctx, L, node, false);
            return true;
        }
    }
    return false;
}

void ggml_cuda_sparse_prethresh_run_elided(ggml_backend_cuda_context & ctx, ggml_tensor * topk) {
    const ggml_tensor * L = topk->src[0];
    GGML_ASSERT(L != nullptr && L->op == GGML_OP_LIGHTNING_INDEXER && (L->flags & GGML_TENSOR_FLAG_FUSED_ELIDED));
    GGML_ASSERT(spt_device_ok(ctx.device) && spt_shape_ok(L, topk) && spt_data_ok(ctx, L, topk) &&
            "[SPARSE-PRETHRESH] an elided lightning indexer must be computed by its top-k");
    spt_run_checked(ctx, L, topk, true);
}

int ggml_backend_cuda_sparse_prethresh_device_ok(int device) {
    return spt_device_ok(device) ? 1 : 0;
}

void ggml_backend_cuda_sparse_prethresh_get_stats(int device, uint64_t * stats, int reset) {
    ggml_cuda_set_device(device);
    unsigned long long h[4] = {0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyFromSymbol(h, g_spt_stats, sizeof(h)));
    for (int i = 0; i < 4; ++i) {
        stats[i] = (uint64_t) h[i];
    }
    if (reset) {
        const unsigned long long z[4] = {0, 0, 0, 0};
        CUDA_CHECK(cudaMemcpyToSymbol(g_spt_stats, z, sizeof(z)));
    }
}

int ggml_backend_cuda_sparse_prethresh_capture_test(ggml_backend_t backend, ggml_tensor * topk, int replays) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const ggml_tensor * L = topk->src[0];
    if (L == nullptr || L->op != GGML_OP_LIGHTNING_INDEXER || !spt_device_ok(ctx->device) || !spt_shape_ok(L, topk) ||
        !spt_data_ok(*ctx, L, topk)) {
        return -1;
    }
    cudaStream_t stream = ctx->stream();
    // one run outside the capture so the pool already holds the scratch
    spt_run(*ctx, L, topk, (char *) topk->data, spt_bias(), nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        return (int) err;
    }
    spt_run(*ctx, L, topk, (char *) topk->data, spt_bias(), nullptr);
    err = cudaStreamEndCapture(stream, &graph);
    if (err == cudaSuccess) {
        err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    }
    for (int r = 0; err == cudaSuccess && r < replays; ++r) {
        err = cudaGraphLaunch(exec, stream);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
    }
    if (exec != nullptr) {
        cudaGraphExecDestroy(exec);
    }
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
    }
    return (int) err;
}

#else // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

int ggml_cuda_sparse_prethresh_match(const ggml_cgraph * cgraph, int i_lid, int device) {
    GGML_UNUSED_VARS(cgraph, i_lid, device);
    return -1;
}

bool ggml_cuda_sparse_prethresh_eval(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool allow_unplanned) {
    GGML_UNUSED_VARS(ctx, cgraph, i, allow_unplanned);
    return false;
}

void ggml_cuda_sparse_prethresh_run_elided(ggml_backend_cuda_context & ctx, ggml_tensor * topk) {
    GGML_UNUSED_VARS(ctx, topk);
    GGML_ABORT("[SPARSE-PRETHRESH] not available on this backend");
}

int ggml_backend_cuda_sparse_prethresh_device_ok(int device) {
    GGML_UNUSED(device);
    return 0;
}

void ggml_backend_cuda_sparse_prethresh_get_stats(int device, uint64_t * stats, int reset) {
    GGML_UNUSED_VARS(device, reset);
    for (int i = 0; i < 4; ++i) {
        stats[i] = 0;
    }
}

int ggml_backend_cuda_sparse_prethresh_capture_test(ggml_backend_t backend, ggml_tensor * topk, int replays) {
    GGML_UNUSED_VARS(backend, topk, replays);
    return -1;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
