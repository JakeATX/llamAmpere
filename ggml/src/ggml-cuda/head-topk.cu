// [HEADTOPK] Fused LM-head Q8_0 matmul + softcap + per-row top-K + sequence scatter (GGML_CUDA_HEADTOPK=2).
//
// Phase 1: 256-column tiles, reusing the exact inner loop and accumulation order of the active sm_86 Q8_0 head
//          matmul (q8a16 at T=1..8, nk_head_grid_dp4a at T=4..8, or MMQ MMA at T=9..32), applying c * tanhf(inv_c * x),
//          and running a warp-local 256-key descending bitonic sort per row to emit top-K (key, val) candidates.
// Phase 2: per-row descending bitonic merge (two-stage when ntiles*K > 2048) to final ids [K, T] and vals [K, T].
// Phase 3: per-sequence scatter writing T_s[k, j] = ids[k, rows_s[j]] and V_raw[k, j] = vals[k, rows_s[j]] for k < K_s.

#include "head-topk.cuh"
#include "head-topk.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "head2.cuh"
#include "hotcold-head.cuh"
#include "q8p.cuh"
#include "q8a16.cuh"
#include "q8tc.cuh"
#include "nk-dense-tc.cuh"
#include "mmvq.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmq-prefill.cuh"
#include "mmq-q8pf.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <set>
#include <string>

static constexpr int HEAD_TOPK_TILE_COLS     = 256;
static constexpr int HEAD_TOPK_MAX_ROWS      = 32;
static constexpr int HEAD_TOPK_MAX_K         = 64;
static constexpr int HEAD_TOPK_MERGE_N       = 2048;
static constexpr int HEAD_TOPK_MERGE_BLOCK   = 512;
static constexpr int HEAD_TOPK_SCATTER_BATCH = 32;

static std::atomic<int64_t> g_head_topk_fires{0};

int ggml_cuda_head_topk_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_HEADTOPK");
        return e != nullptr ? atoi(e) : 0;
    }();
    return mode;
}

int64_t ggml_cuda_head_topk_count() {
    return g_head_topk_fires.load(std::memory_order_relaxed);
}

void ggml_cuda_head_topk_note(const char * what) {
    static std::mutex mtx;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen.size() < 512 && seen.insert(what).second) {
        GGML_LOG_INFO("[HEADTOPK] %s\n", what);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool head_topk_fusion_disabled() {
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_FUSION");
        return e != nullptr && atoi(e) != 0;
    }();
    return disabled;
}

static int head_topk_parse_nonneg_env(const char * name, const int def_val) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def_val;
    }
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end == e || *end != '\0') {
        return def_val;
    }
    if (v < 0) {
        return 0;
    }
    return v > INT_MAX ? INT_MAX : (int) v;
}

static int head_topk_nk_min_t() {
    static const int v = [] {
        const int x = head_topk_parse_nonneg_env("GGML_CUDA_NK_DENSE_TC_MINT", 4);
        return x < 1 ? 1 : (x > 8 ? 8 : x);
    }();
    return v;
}

static int head_topk_nk_max_rows() {
    static const int v = head_topk_parse_nonneg_env("GGML_CUDA_NK_DENSE_TC_MAX_ROWS", 0);
    return v;
}

static nk_dense_tc_head_path head_topk_nk_head_path() {
    static const nk_dense_tc_head_path p = [] {
        const char * e = getenv("GGML_CUDA_NK_DENSE_TC_HEAD_PATH");
        if (e == nullptr) {
            return NK_HEAD_PATH_AUTO;
        }
        if (strcmp(e, "tc") == 0) {
            return NK_HEAD_PATH_TC;
        }
        if (strcmp(e, "grid") == 0) {
            return NK_HEAD_PATH_GRID;
        }
        return NK_HEAD_PATH_AUTO;
    }();
    return p;
}

static bool head_topk_nk_l2_evict_first() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NK_DENSE_TC_L2");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool head_topk_q8tc_mu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q8TC_MU");
        return e != nullptr && atoi(e) == 1; // same parse as the stock Q8TC path (q8tc.cu)
    }();
    return on;
}

static bool head_topk_mmq_few_env_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_FEW");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

static bool head_topk_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static int32_t head_topk_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

// Same ordered key as topk_split_key (top-k.cu): bigger value first, ties go to lower column, -0 ranks as +0.
static __device__ __forceinline__ uint64_t head_topk_key(const float v, const int col, const int ncols) {
    uint32_t b = __float_as_uint(v);
    b = b == 0x80000000u ? 0u : b;
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col);
}

// Exact softcap op order from softcap.cu: c * tanhf(inv_c * x).
static __device__ __forceinline__ float head_topk_softcap(const float x, const float inv_c, const float c) {
    return c > 0.0f ? c * tanhf(inv_c * x) : x;
}

// Warp-local descending bitonic sort of 256 u64 keys in shared memory.
static __device__ __forceinline__ void head_topk_warp_sort_256(uint64_t * __restrict__ s, const int lane) {
    __syncwarp();
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncwarp();
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int t = lane + p * 32;
                const int i = 2 * t - (t & (stride - 1));
                const int j = i + stride;
                const uint64_t a = s[i];
                const uint64_t b = s[j];
                if ((a < b) == ((i & size) == 0)) {
                    s[i] = b;
                    s[j] = a;
                }
            }
        }
    }
    __syncwarp();
}

// Whole-block descending bitonic sort of N paired (key, val) entries in shared memory.
template <int N, int BLOCK>
static __device__ __forceinline__ void head_topk_block_sort_desc(
        uint64_t * __restrict__ s_key,
        float    * __restrict__ s_val) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
#pragma unroll
            for (int t = (int) threadIdx.x; t < N / 2; t += BLOCK) {
                const int i = 2 * t - (t & (stride - 1));
                const int j = i + stride;
                const uint64_t ka = s_key[i];
                const uint64_t kb = s_key[j];
                if ((ka < kb) == ((i & size) == 0)) {
                    const float va = s_val[i];
                    const float vb = s_val[j];
                    s_key[i] = kb;
                    s_key[j] = ka;
                    s_val[i] = vb;
                    s_val[j] = va;
                }
            }
        }
    }
    __syncthreads();
}

// -----------------------------------------------------------------------------
// Regime A: q8a16 exact inner loop (T = 1..8), 256-column tiles + tile top-K
// -----------------------------------------------------------------------------

static __device__ __forceinline__ void head_topk_q8a16_cvt4(const int q, float * f) {
    const uint32_t u = (uint32_t) q ^ 0x80808080u;
    f[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
    f[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
    f[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
    f[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
}

template <int T, int RW>
static __global__ void __launch_bounds__(256, 2) k_head_topk_q8a16(
        const char  * __restrict__ vx,
        const float * __restrict__ x,
        uint64_t    * __restrict__ cand_keys,
        float       * __restrict__ cand_vals,
        const int64_t              srow,
        const int64_t              sx,
        const int                  nb,
        const int                  n_cols,
        const int                  ntiles,
        const int                  k_max,
        const float                inv_c,
        const float                c) {
    static_assert(T >= 1 && T <= 8 && (32 % RW == 0), "head_topk_q8a16 shape");
    __shared__ float    s_logits[T * 256];
    __shared__ uint64_t s_keys[8 * 256];

    const int tile       = (int) blockIdx.x;
    const int col0       = tile * 256;
    const int tile_valid = min(256, n_cols - col0);
    const int warp       = (int) threadIdx.x >> 5;
    const int lane       = (int) threadIdx.x & 31;
    const int iq         = lane & 3;
    const int warp_col0  = col0 + warp * 32;

    if (warp_col0 < n_cols) {
        for (int p = 0; p < 32; p += RW) {
            const int row0 = warp_col0 + p;
            if (row0 >= n_cols) {
                break;
            }
            const block_q8_0 * w[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = (row0 + r < n_cols) ? (row0 + r) : (n_cols - 1);
                w[r] = (const block_q8_0 *) (vx + (int64_t) row * srow);
            }

            float acc[RW][T];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[r][t] = 0.0f;
                }
            }

#pragma unroll 2
            for (int ib = lane >> 2; ib < nb; ib += 8) {
                if constexpr (RW > 1) {
                    float4 x0[T], x1[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float4 * xp = (const float4 *) (x + (int64_t) t * sx + (int64_t) ib * QK8_0 + iq * 8);
                        x0[t] = xp[0];
                        x1[t] = xp[1];
                    }
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const block_q8_0 * bw = w[r] + ib;
                        const int   q0 = get_int_b2(bw->qs, 2 * iq + 0);
                        const int   q1 = get_int_b2(bw->qs, 2 * iq + 1);
                        const float d  = __half2float(bw->d);
                        float f[8];
                        head_topk_q8a16_cvt4(q0, f + 0);
                        head_topk_q8a16_cvt4(q1, f + 4);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            float prod = f[0] * x0[t].x;
                            prod = fmaf(f[1], x0[t].y, prod);
                            prod = fmaf(f[2], x0[t].z, prod);
                            prod = fmaf(f[3], x0[t].w, prod);
                            prod = fmaf(f[4], x1[t].x, prod);
                            prod = fmaf(f[5], x1[t].y, prod);
                            prod = fmaf(f[6], x1[t].z, prod);
                            prod = fmaf(f[7], x1[t].w, prod);
                            acc[r][t] = fmaf(d, prod, acc[r][t]);
                        }
                    }
                } else {
                    const block_q8_0 * bw = w[0] + ib;
                    const int   q0 = get_int_b2(bw->qs, 2 * iq + 0);
                    const int   q1 = get_int_b2(bw->qs, 2 * iq + 1);
                    const float d  = __half2float(bw->d);
                    float f[8];
                    head_topk_q8a16_cvt4(q0, f + 0);
                    head_topk_q8a16_cvt4(q1, f + 4);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float4 * xp = (const float4 *) (x + (int64_t) t * sx + (int64_t) ib * QK8_0 + iq * 8);
                        const float4 x0 = xp[0];
                        const float4 x1 = xp[1];
                        float prod = f[0] * x0.x;
                        prod = fmaf(f[1], x0.y, prod);
                        prod = fmaf(f[2], x0.z, prod);
                        prod = fmaf(f[3], x0.w, prod);
                        prod = fmaf(f[4], x1.x, prod);
                        prod = fmaf(f[5], x1.y, prod);
                        prod = fmaf(f[6], x1.z, prod);
                        prod = fmaf(f[7], x1.w, prod);
                        acc[0][t] = fmaf(d, prod, acc[0][t]);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int lc = warp * 32 + p + r;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float s = warp_reduce_sum<32>(acc[r][t]);
                    if (lane == 0 && lc < tile_valid) {
                        s_logits[t * 256 + lc] = head_topk_softcap(s, inv_c, c);
                    }
                }
            }
        }
    }

    __syncthreads();

    uint64_t * sk = s_keys + warp * 256;
    for (int row = warp; row < T; row += 8) {
        const float * r_logits = s_logits + row * 256;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            sk[i] = (i < tile_valid) ? head_topk_key(r_logits[i], col0 + i, n_cols) : 0ull;
        }
        head_topk_warp_sort_256(sk, lane);
        uint64_t * out_k = cand_keys + ((size_t) row * ntiles + tile) * k_max;
        float    * out_v = cand_vals + ((size_t) row * ntiles + tile) * k_max;
        for (int k = lane; k < k_max; k += 32) {
            const uint64_t key = sk[k];
            const int col = n_cols - 1 - (int) (uint32_t) key;
            const int lc  = col - col0;
            const bool ok = k < tile_valid && lc >= 0 && lc < tile_valid;
            out_k[k] = ok ? key : 0ull;
            out_v[k] = ok ? r_logits[lc] : 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// Regime B: nk_head_grid_dp4a exact inner loop (T = 1..8), 256-column tiles
// -----------------------------------------------------------------------------

static __device__ __forceinline__ uint64_t head_topk_l2_evict_first() {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint64_t p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ uint2 head_topk_ldg_na_u64(const uint2 * p, uint64_t l2_pol) {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint2 v;
    if constexpr (L2_EF) {
        asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
            : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_pol));
    } else {
        asm("ld.global.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
            : "=r"(v.x), "=r"(v.y) : "l"(p));
    }
    return v;
#else
    GGML_UNUSED_VARS(l2_pol);
    return *p;
#endif
}

static __device__ __forceinline__ uint32_t head_topk_nk_pack4_i8(const float4 v, const float inv_dx) {
    const uint32_t i0  = __float_as_uint(fmaf(v.x, inv_dx, 12582912.0f));
    const uint32_t i1  = __float_as_uint(fmaf(v.y, inv_dx, 12582912.0f));
    const uint32_t i2  = __float_as_uint(fmaf(v.z, inv_dx, 12582912.0f));
    const uint32_t i3  = __float_as_uint(fmaf(v.w, inv_dx, 12582912.0f));
    const uint32_t p01 = __byte_perm(i0, i1, 0x0040);
    const uint32_t p23 = __byte_perm(i2, i3, 0x0040);
    return __byte_perm(p01, p23, 0x5410);
}

// Identical quantization kernel to k_nk_quant_x_dp4a (nk-dense-tc.cu).
static __global__ void __launch_bounds__(128) k_head_topk_quant_x_dp4a(
        const float * __restrict__ x,
        int2        * __restrict__ qx_q,
        float       * __restrict__ qx_d,
        const int64_t              sx,
        const int                  nb,
        const int                  T) {
    const int idx   = (int) blockIdx.x * 32 + ((int) threadIdx.x >> 2);
    const int iq    = (int) threadIdx.x & 3;
    const int total = nb * T;
    const bool valid = idx < total;

    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0 = z;
    float4 v1 = z;
    if (valid) {
        const int ib = idx / T;
        const int t  = idx - ib * T;
        const float * xp = x + (int64_t) t * sx + (int64_t) ib * QK8_0 + iq * 8;
        v0 = __ldg((const float4 *) (xp + 0));
        v1 = __ldg((const float4 *) (xp + 4));
    }

    float m = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));

    const float dx     = __fmul_rn(m, 1.0f / 127.0f);
    const float inv_dx = (m > 1e-30f) ? __fdiv_rn(127.0f, m) : 0.0f;
    const uint32_t q0  = head_topk_nk_pack4_i8(v0, inv_dx);
    const uint32_t q1  = head_topk_nk_pack4_i8(v1, inv_dx);

    if (valid) {
        qx_q[idx * 4 + iq] = make_int2((int) q0, (int) q1);
        if (iq == 0) {
            qx_d[idx] = dx;
        }
    }
}

template <int T, int RW, bool TAIL4, bool L2_EF>
static __global__ void __launch_bounds__(256, 2) k_head_topk_nk_grid(
        const char  * __restrict__ vx,
        const int2  * __restrict__ qx_q,
        const float * __restrict__ qx_d,
        uint64_t    * __restrict__ cand_keys,
        float       * __restrict__ cand_vals,
        const int64_t              srow,
        const int                  nb,
        const int                  n_cols,
        const int                  ntiles,
        const int                  k_max,
        const float                inv_c,
        const float                c) {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(T >= 1 && T <= 8 && (32 % RW == 0), "head_topk_nk_grid shape");
    __shared__ float    s_logits[T * 256];
    __shared__ uint64_t s_keys[8 * 256];

    const int tile       = (int) blockIdx.x;
    const int col0       = tile * 256;
    const int tile_valid = min(256, n_cols - col0);
    const int warp       = (int) threadIdx.x >> 5;
    const int lane       = (int) threadIdx.x & 31;
    const int warp_col0  = col0 + warp * 32;

    const int pair_in_iter = lane >> 3;
    const int g            = lane & 7;
    const int is_odd       = g >> 2;
    const int ib_lane      = lane >> 2;
    const int iq           = lane & 3;
    const int pair_base_w  = pair_in_iter * 17 + (is_odd ? (9 + 2 * iq) : (2 * iq));
    const int s_lo         = (lane < 30) ? (pair_base_w >> 1) : 0;
    const int s_hi         = (s_lo + 1) & 31;
    const int parity       = pair_base_w & 1;
    const int d_src_lane   = (lane & ~7) + (is_odd ? 3 : 0);

    const uint64_t l2_pol = L2_EF ? head_topk_l2_evict_first() : 0ull;
    const int nb_main = TAIL4 ? (nb - 4) : nb;
    const int2  * pq_base = qx_q + ((!TAIL4 || nb_main > 0 || lane < 16) ? ((int64_t) (ib_lane * T) * 4 + iq) : 0);
    const float * pd_base = qx_d + ((!TAIL4 || nb_main > 0 || lane < 16) ? ((int64_t) (ib_lane * T)) : 0);

    if (warp_col0 < n_cols) {
        for (int p = 0; p < 32; p += RW) {
            const int row0 = warp_col0 + p;
            if (row0 >= n_cols) {
                break;
            }
            const char * wp0 = vx + (int64_t) row0 * srow;
            int64_t row_off[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                row_off[r] = (row0 + r < n_cols) ? (int64_t) r * srow : 0;
            }

            const int2  * pq = pq_base;
            const float * pd = pd_base;

            float acc[RW][T];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[r][t] = 0.0f;
                }
            }

            for (int ib0 = 0; ib0 < nb_main; ib0 += 8) {
                int2  xq[T];
                float xd[T];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    xq[t] = __ldg(pq + t * 4);
                    xd[t] = __ldg(pd + t);
                }
                pq += 8 * T * 4;
                pd += 8 * T;

                uint2 v0[RW], v1[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint2 * rp = (const uint2 *) (wp0 + row_off[r]);
                    v0[r] = head_topk_ldg_na_u64<L2_EF>(rp + lane, l2_pol);
                    v1[r] = (lane >= 30) ? head_topk_ldg_na_u64<L2_EF>(rp + 2 + lane, l2_pol) : make_uint2(0u, 0u);
                }
                wp0 += 272;

#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint32_t a       = __shfl_sync(0xffffffffu, v0[r].x, s_lo);
                    const uint32_t b       = __shfl_sync(0xffffffffu, v0[r].y, s_lo);
                    const uint32_t c0      = __shfl_sync(0xffffffffu, v0[r].x, s_hi);
                    const uint32_t d0      = __shfl_sync(0xffffffffu, v0[r].y, s_hi);
                    const uint32_t u0      = (lane >= 30) ? v1[r].x : (parity ? b : a);
                    const uint32_t u1      = (lane >= 30) ? v1[r].y : (parity ? c0 : b);
                    const uint32_t next_w  = parity ? d0 : c0;
                    const uint32_t q0      = is_odd ? u0 : __byte_perm(u0, u1, 0x5432);
                    const uint32_t q1      = is_odd ? u1 : __byte_perm(u1, next_w, 0x5432);
                    const uint32_t d_carry = (g == 3) ? next_w : u0;
                    const uint32_t d_word  = __shfl_sync(0xffffffffu, d_carry, d_src_lane);
                    const float dw = __half2float(__ushort_as_half(
                        (uint16_t) (is_odd ? (d_word >> 16) : (d_word & 0xFFFFu))));
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        int dot = __dp4a((int) q0, xq[t].x, 0);
                        dot     = __dp4a((int) q1, xq[t].y, dot);
                        acc[r][t] = fmaf(__int2float_rn(dot), dw * xd[t], acc[r][t]);
                    }
                }
            }

            if constexpr (TAIL4) {
                int2  xq[T];
                float xd[T];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    xq[t] = (lane < 16) ? __ldg(pq + t * 4) : make_int2(0, 0);
                    xd[t] = (lane < 16) ? __ldg(pd + t) : 0.0f;
                }

                uint2 v0[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint2 * rp = (const uint2 *) (wp0 + row_off[r]);
                    v0[r] = (lane < 17) ? head_topk_ldg_na_u64<L2_EF>(rp + lane, l2_pol) : make_uint2(0u, 0u);
                }

#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint32_t a       = __shfl_sync(0xffffffffu, v0[r].x, s_lo);
                    const uint32_t b       = __shfl_sync(0xffffffffu, v0[r].y, s_lo);
                    const uint32_t c0      = __shfl_sync(0xffffffffu, v0[r].x, s_hi);
                    const uint32_t d0      = __shfl_sync(0xffffffffu, v0[r].y, s_hi);
                    const uint32_t u0      = parity ? b : a;
                    const uint32_t u1      = parity ? c0 : b;
                    const uint32_t next_w  = parity ? d0 : c0;
                    const uint32_t q0      = is_odd ? u0 : __byte_perm(u0, u1, 0x5432);
                    const uint32_t q1      = is_odd ? u1 : __byte_perm(u1, next_w, 0x5432);
                    const uint32_t d_carry = (g == 3) ? next_w : u0;
                    const uint32_t d_word  = __shfl_sync(0xffffffffu, d_carry, d_src_lane);
                    if (lane < 16) {
                        const float dw = __half2float(__ushort_as_half(
                            (uint16_t) (is_odd ? (d_word >> 16) : (d_word & 0xFFFFu))));
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            int dot = __dp4a((int) q0, xq[t].x, 0);
                            dot     = __dp4a((int) q1, xq[t].y, dot);
                            acc[r][t] = fmaf(__int2float_rn(dot), dw * xd[t], acc[r][t]);
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int lc = warp * 32 + p + r;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float s = acc[r][t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        s += __shfl_xor_sync(0xffffffffu, s, off);
                    }
                    if (lane == 0 && lc < tile_valid) {
                        s_logits[t * 256 + lc] = head_topk_softcap(s, inv_c, c);
                    }
                }
            }
        }
    }

    __syncthreads();

    uint64_t * sk = s_keys + warp * 256;
    for (int row = warp; row < T; row += 8) {
        const float * r_logits = s_logits + row * 256;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            sk[i] = (i < tile_valid) ? head_topk_key(r_logits[i], col0 + i, n_cols) : 0ull;
        }
        head_topk_warp_sort_256(sk, lane);
        uint64_t * out_k = cand_keys + ((size_t) row * ntiles + tile) * k_max;
        float    * out_v = cand_vals + ((size_t) row * ntiles + tile) * k_max;
        for (int k = lane; k < k_max; k += 32) {
            const uint64_t key = sk[k];
            const int col = n_cols - 1 - (int) (uint32_t) key;
            const int lc  = col - col0;
            const bool ok = k < tile_valid && lc >= 0 && lc < tile_valid;
            out_k[k] = ok ? key : 0ull;
            out_v[k] = ok ? r_logits[lc] : 0.0f;
        }
    }
#else
    GGML_UNUSED_VARS(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_c, c);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Regime C: MMQ MMA exact inner loop (T = 9..32), 256-column tiles (2 x 128-row halves)
// -----------------------------------------------------------------------------

template <int J>
static constexpr size_t head_topk_mmq_tile_smem_bytes() {
    constexpr int tile_y_ints = GGML_PAD(J * MMQ_TILE_Y_K, 256);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0);
    return (size_t) (tile_y_ints + 128 * sram_stride) * sizeof(int);
}

template <int J>
static constexpr size_t head_topk_mmq_smem_bytes(const int n_rows) {
    return head_topk_mmq_tile_smem_bytes<J>() + (size_t) n_rows * 128 * sizeof(float);
}

template <int J, bool fallback>
static __global__ void __launch_bounds__(256, 1) k_head_topk_mmq(
        const char * __restrict__ x,
        const int  * __restrict__ y,
        uint64_t   * __restrict__ cand_keys,
        float      * __restrict__ cand_vals,
        const int                 nb,
        const int                 nrows_x,
        const int                 stride_row_x,
        const int                 n_rows,
        const int                 n_cols,
        const int                 ntiles,
        const int                 k_max,
        const float               inv_c,
        const float               c) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(J == 16 || J == 24 || J == 32, "head_topk_mmq J");
    static_assert(!(J == 24 && fallback), "Ampere Q8_0 MMQ has no J=24 fallback config");

    constexpr int warp_size     = 32;
    constexpr int nwarps        = 8;
    constexpr int I             = 128;
    constexpr int sz            = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int tile_y_ints   = GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size);
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0);
    constexpr int mmq_smem_ints = tile_y_ints + I * sram_stride;

    // During top-K sort, s_half1 [0, n_rows*128*4) and s_keys [pad(n_rows*128*4,16), +16384) reuse the dead MMQ tile.
    static_assert(GGML_PAD(HEAD_TOPK_MAX_ROWS * 128 * sizeof(float), 16) + 8 * 256 * sizeof(uint64_t) <=
                  (size_t) mmq_smem_ints * sizeof(int), "MMQ scratch overlap");

    extern __shared__ int s_mmq_raw[];
    int   * tile_y  = s_mmq_raw;
    int   * tile_x  = tile_y + tile_y_ints;
    float * s_half0 = (float *) (s_mmq_raw + mmq_smem_ints);
    float * s_half1 = (float *) s_mmq_raw;

    const int tile       = (int) blockIdx.x;
    const int col0       = tile * 256;
    const int tile_valid = min(256, n_cols - col0);
    const int lane       = (int) threadIdx.x;
    const int warp       = (int) threadIdx.y;

    typedef ggml_cuda_mma::tile<16, 8, int> tile_C;
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(GGML_TYPE_Q8_0, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    const int i0 = (warp / ntx) * (ntx * tile_C::I);

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int row_base = col0 + half * 128;
        if (row_base >= n_cols) {
            break;
        }
        const char * x_half   = x + (size_t) row_base * (size_t) stride_row_x * sizeof(block_q8_0);
        const int load_i_max  = nrows_x - row_base - 1;
        const int write_i_max = min(127, n_cols - row_base - 1);

        float sum[J * I / (nwarps * warp_size)] = { 0.0f };

        for (int kb0 = 0; kb0 < nb; kb0 += 8) {
            ggml_cuda_mmq_load_tiles_q8_0<GGML_TYPE_Q8_0, J, fallback, false>(
                x_half, nullptr, tile_x, kb0, load_i_max, stride_row_x);
            {
                const int * by0 = y + (size_t) n_rows * (size_t) (kb0 / 4) * sz;
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    const int l = l0 + warp * warp_size + lane;
                    tile_y[l] = by0[l];
                }
            }
            __syncthreads();

            ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<GGML_TYPE_Q8_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(
                tile_x, tile_y, sum, 0);
            __syncthreads();

            {
                const int * by0 = y + (size_t) n_rows * ((size_t) (kb0 / 4) * sz + sz);
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    const int l = l0 + warp * warp_size + lane;
                    tile_y[l] = by0[l];
                }
            }
            __syncthreads();

            ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<GGML_TYPE_Q8_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(
                tile_x, tile_y, sum, MMQ_TILE_NE_K);
            __syncthreads();
        }

        float * dst_half = (half == 0) ? s_half0 : s_half1;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int j = j0 + (warp % ntx) * tile_C::J + tile_C::get_j(l);
                    if (j >= n_rows) {
                        continue;
                    }
                    const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                    if (i > write_i_max) {
                        continue;
                    }
                    const float value = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
                    dst_half[j * 128 + i] = head_topk_softcap(value, inv_c, c);
                }
            }
        }
    }

    __syncthreads();

    const size_t keys_off = GGML_PAD((size_t) n_rows * 128 * sizeof(float), 16);
    uint64_t * s_keys = (uint64_t *) ((char *) s_mmq_raw + keys_off);
    uint64_t * sk     = s_keys + warp * 256;

    for (int row = warp; row < n_rows; row += 8) {
        const float * h0 = s_half0 + row * 128;
        const float * h1 = s_half1 + row * 128;
#pragma unroll
        for (int i = lane; i < 256; i += 32) {
            if (i < tile_valid) {
                const float v = (i < 128) ? h0[i] : h1[i - 128];
                sk[i] = head_topk_key(v, col0 + i, n_cols);
            } else {
                sk[i] = 0ull;
            }
        }
        head_topk_warp_sort_256(sk, lane);
        uint64_t * out_k = cand_keys + ((size_t) row * ntiles + tile) * k_max;
        float    * out_v = cand_vals + ((size_t) row * ntiles + tile) * k_max;
        for (int k = lane; k < k_max; k += 32) {
            const uint64_t key = sk[k];
            const int col = n_cols - 1 - (int) (uint32_t) key;
            const int lc  = col - col0;
            const bool ok = k < tile_valid && lc >= 0 && lc < tile_valid;
            out_k[k] = ok ? key : 0ull;
            out_v[k] = ok ? ((lc < 128) ? h0[lc] : h1[lc - 128]) : 0.0f;
        }
    }
#else
    GGML_UNUSED_VARS(x, y, cand_keys, cand_vals, nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_c, c);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fallback>
static bool head_topk_mmq_ensure_smem(const int dev, const size_t need_bytes, cudaStream_t stream) {
    static std::atomic<uint32_t> done_mask{0};
    if (dev < 0 || dev >= 32) {
        return false;
    }
    const size_t smpbo = ggml_cuda_info().devices[dev].smpbo;
    if (need_bytes > smpbo) {
        return false;
    }
    const uint32_t bit = 1u << (unsigned) dev;
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return true;
    }
    // cudaFuncSetAttribute is not a stream operation and is legal while the stream captures (the stock MMQ launch raises
    // the same limit from inside captured graphs via CUDA_SET_SHARED_MEMORY_LIMIT), so a shape first seen during a capture
    // still fuses.
    GGML_UNUSED(stream);
    // Request enough dynamic SMEM once per (device, J, fallback) to cover any n_rows <= J.
    const size_t max_for_j = head_topk_mmq_smem_bytes<J>(J);
    const int req = (int) std::min<size_t>(smpbo, max_for_j);
    if ((size_t) req < need_bytes) {
        return false;
    }
    if (cudaFuncSetAttribute(k_head_topk_mmq<J, fallback>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, req) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_cuda_head_topk_note("fused declined: MMQ dynamic shared memory attribute refused");
        return false;
    }
    done_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

static bool head_topk_mmq_prepare_smem(const int dev, const int j, const bool fallback, const int n_rows, cudaStream_t stream) {
    if (j == 16) {
        return fallback
            ? head_topk_mmq_ensure_smem<16, true>(dev, head_topk_mmq_smem_bytes<16>(n_rows), stream)
            : head_topk_mmq_ensure_smem<16, false>(dev, head_topk_mmq_smem_bytes<16>(n_rows), stream);
    }
    if (j == 24 && !fallback) {
        return head_topk_mmq_ensure_smem<24, false>(dev, head_topk_mmq_smem_bytes<24>(n_rows), stream);
    }
    if (j == 32) {
        return fallback
            ? head_topk_mmq_ensure_smem<32, true>(dev, head_topk_mmq_smem_bytes<32>(n_rows), stream)
            : head_topk_mmq_ensure_smem<32, false>(dev, head_topk_mmq_smem_bytes<32>(n_rows), stream);
    }
    return false;
}

// -----------------------------------------------------------------------------
// Phase 2: Two-stage / streaming descending merge of tile top-K candidates
// -----------------------------------------------------------------------------

template <int N, int BLOCK>
static __global__ void __launch_bounds__(BLOCK, 2) k_head_topk_merge_group(
        const uint64_t * __restrict__ cand_keys,
        const float    * __restrict__ cand_vals,
        uint64_t       * __restrict__ out_keys,
        float          * __restrict__ out_vals,
        const int                     ncand,
        const int                     ngroups,
        const int                     k_max) {
    __shared__ uint64_t s_key[N];
    __shared__ float    s_val[N];

    const int group = (int) blockIdx.x;
    const int row   = (int) blockIdx.y;
    const int base  = group * N;
    const int take  = min(N, ncand - base);

    const uint64_t * ck = cand_keys + (size_t) row * ncand + base;
    const float    * cv = cand_vals + (size_t) row * ncand + base;

#pragma unroll
    for (int i = (int) threadIdx.x; i < N; i += BLOCK) {
        s_key[i] = (i < take) ? ck[i] : 0ull;
        s_val[i] = (i < take) ? cv[i] : 0.0f;
    }

    head_topk_block_sort_desc<N, BLOCK>(s_key, s_val);

    uint64_t * ok = out_keys + ((size_t) row * ngroups + group) * k_max;
    float    * ov = out_vals + ((size_t) row * ngroups + group) * k_max;
    for (int i = (int) threadIdx.x; i < k_max; i += BLOCK) {
        ok[i] = s_key[i];
        ov[i] = s_val[i];
    }
}

template <int N, int BLOCK>
static __global__ void __launch_bounds__(BLOCK, 2) k_head_topk_merge_final(
        const uint64_t * __restrict__ cand_keys,
        const float    * __restrict__ cand_vals,
        int32_t        * __restrict__ dst_ids,
        float          * __restrict__ dst_vals,
        const int                     ncand,
        const int                     n_cols,
        const int                     k_max) {
    __shared__ uint64_t s_key[N];
    __shared__ float    s_val[N];

    const int row = (int) blockIdx.x;
    const uint64_t * ck = cand_keys + (size_t) row * ncand;
    const float    * cv = cand_vals + (size_t) row * ncand;

    const int first_n = min(N, ncand);
#pragma unroll
    for (int i = (int) threadIdx.x; i < N; i += BLOCK) {
        s_key[i] = (i < first_n) ? ck[i] : 0ull;
        s_val[i] = (i < first_n) ? cv[i] : 0.0f;
    }
    head_topk_block_sort_desc<N, BLOCK>(s_key, s_val);

    int pos = first_n;
    const int step = N - k_max;
    while (pos < ncand) {
        const int take = min(step, ncand - pos);
        for (int i = k_max + (int) threadIdx.x; i < N; i += BLOCK) {
            const int off = i - k_max;
            s_key[i] = (off < take) ? ck[pos + off] : 0ull;
            s_val[i] = (off < take) ? cv[pos + off] : 0.0f;
        }
        head_topk_block_sort_desc<N, BLOCK>(s_key, s_val);
        pos += take;
    }

    int32_t * out_i = dst_ids  + (size_t) row * k_max;
    float   * out_v = dst_vals + (size_t) row * k_max;
    for (int i = (int) threadIdx.x; i < k_max; i += BLOCK) {
        out_i[i] = n_cols - 1 - (int) (uint32_t) s_key[i];
        out_v[i] = s_val[i];
    }
}

// -----------------------------------------------------------------------------
// Phase 3: Per-sequence scatter (GET_ROWS and single/multi-row VIEW paths)
// -----------------------------------------------------------------------------

struct head_topk_scatter_item {
    int32_t       * dst_ids;
    float         * dst_vals;
    const int32_t * rows;
    int             fixed_row;
    int             k_s;
    int             off;
};

struct head_topk_scatter_args {
    head_topk_scatter_item items[HEAD_TOPK_SCATTER_BATCH];
    int                    n_items;
    int                    total_elems;
};

static __global__ void __launch_bounds__(256) k_head_topk_scatter(
        const int32_t * __restrict__ ids,
        const float   * __restrict__ vals,
        const int                    k_max,
        const int                    n_rows,
        const head_topk_scatter_args args) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= args.total_elems) {
        return;
    }
    int s = 0;
    while (s + 1 < args.n_items && idx >= args.items[s + 1].off) {
        ++s;
    }
    const head_topk_scatter_item & it = args.items[s];
    const int local = idx - it.off;
    const int j     = local / it.k_s;
    const int k     = local - j * it.k_s;
    const int r_raw = it.rows != nullptr ? it.rows[j] : (it.fixed_row + j);
    const int r     = (r_raw >= 0 && r_raw < n_rows) ? r_raw : 0;
    const size_t src_off = (size_t) r * (size_t) k_max + (size_t) k;
    it.dst_ids[local]  = ids[src_off];
    it.dst_vals[local] = vals[src_off];
}

// -----------------------------------------------------------------------------
// Host dispatch helpers (mirror exact active Q8_0 head matmul selection)
// -----------------------------------------------------------------------------

static int head_topk_mmq_get_j_best(const int64_t ncols, const bool fallback, const int cc, const size_t smpbo) {
    int j_best        = 0;
    int ntiles_j_best = INT_MAX;
    for (int j = 8; j <= 128 && ntiles_j_best > 1; j += 8) {
        const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, j, fallback, cc, GGML_PREC_Q8);
        if (cfg.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(cfg, cc) > smpbo) {
            continue;
        }
        const int ntiles_x = (int) ((ncols + cfg.J - 1) / cfg.J);
        if (ntiles_x < ntiles_j_best) {
            j_best        = j;
            ntiles_j_best = ntiles_x;
        }
    }
    return j_best;
}

static bool head_topk_pick_regime(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor               * w,
        const ggml_tensor               * h,
        const ggml_tensor               * head_opt,
        ggml_cuda_head_topk_regime      & regime_out,
        int                             & mmq_j_out,
        bool                            & mmq_fallback_out,
        bool                            & nk_l2_ef_out) {
    regime_out       = GGML_CUDA_HEAD_TOPK_NONE;
    mmq_j_out        = 0;
    mmq_fallback_out = false;
    nk_l2_ef_out     = head_topk_nk_l2_evict_first();

    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    const int    cc       = dev_info.cc;
    const int    nsm      = dev_info.nsm;
    const int    warp_sz  = dev_info.warp_size;
    const size_t smpbo    = dev_info.smpbo;

    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || warp_sz != 32) {
        return false;
    }
    const ggml_backend_buffer_t w_buf = ggml_cuda_head_topk_buffer(w);
    const ggml_backend_buffer_t h_buf = ggml_cuda_head_topk_buffer(h);
    if (!w || !h || !w_buf || !h_buf || !w->data || !h->data) {
        return false;
    }
    if (ggml_cuda_q8p_any(w)) {
        return false;
    }
    if (head_opt && (ggml_cuda_head2_touches(head_opt) || ggml_cuda_hotcold_head_touches(head_opt) ||
                     ggml_get_op_params_i32(head_opt, 1) == GGML_HINT_SRC0_IS_HADAMARD)) {
        return false;
    }

    const bool bad_padding_clear =
        ggml_backend_buffer_get_usage(w_buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w_buf, w) &&
        w->view_src != nullptr;
    if (bad_padding_clear) {
        return false;
    }

    if (w->type != GGML_TYPE_Q8_0 || h->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = w->ne[0];
    const int64_t ne01 = w->ne[1];
    const int64_t T    = h->ne[1];
    if (ne00 <= 0 || ne00 % QK8_0 != 0 || ne00 / QK8_0 > INT_MAX / 32 ||
            ne01 <= 0 || ne01 > INT_MAX || T < 1 || T > HEAD_TOPK_MAX_ROWS ||
            w->ne[2] != 1 || w->ne[3] != 1 || h->ne[0] != ne00 || h->ne[2] != 1 || h->ne[3] != 1 ||
            w->nb[0] != sizeof(block_q8_0) || w->nb[1] != (size_t) (ne00 / QK8_0) * sizeof(block_q8_0) ||
            h->nb[0] != sizeof(float) || h->nb[1] % sizeof(float) != 0) {
        return false;
    }

    if (head_topk_mmq_few_env_on() && ggml_cuda_should_use_mmq_few(w, h, cc)) {
        return false;
    }

    const bool use_mmvq = ggml_cuda_should_use_mmvq(GGML_TYPE_Q8_0, cc, T);
    if (use_mmvq) {
        // Mirror ggml_cuda_mul_mat_vec_q dispatch order: NK_DENSE_TC -> Q8A16 (checking Q8TC).
        const bool is_compute_w = ggml_backend_buffer_get_usage(w_buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
        if (is_compute_w) {
            return false;
        }
        const int nb = (int) (ne00 / QK8_0);

        // Check whether NK_DENSE_TC would take this matmul.
        const bool nk_on       = ggml_cuda_nk_dense_tc_enabled();
        const int  nk_min_rows = ggml_cuda_nk_dense_tc_min_rows();
        const int  nk_max_rows = head_topk_nk_max_rows();
        const int  nk_min_t    = head_topk_nk_min_t();
        const bool nk_shape_ok = nk_on && T >= nk_min_t && T <= 8 &&
            nb >= 4 && (nb % 4) == 0 &&
            ne01 >= nk_min_rows && (nk_max_rows == 0 || ne01 <= nk_max_rows) &&
            ((uintptr_t) w->data % 16) == 0 &&
            ((uintptr_t) h->data % 16) == 0 && (h->nb[1] % 16) == 0;

        if (nk_shape_ok) {
            const nk_dense_tc_head_path hp = head_topk_nk_head_path();
            if (ne01 >= 16385) {
                if (hp == NK_HEAD_PATH_TC) {
                    return false; // user forced persistent TC head path
                }
                regime_out = GGML_CUDA_HEAD_TOPK_NK_GRID;
                return true;
            }
            // Below 16385 rows with nb % 8 == 0, NK_DENSE_TC hits k_nk_dense_tc; decline fusion cleanly.
            if ((nb % 8) == 0) {
                return false;
            }
        }

        // Otherwise check Q8A16 (default for T=1..3, or when NK_DENSE_TC is off / below min_rows).
        if (!ggml_cuda_q8a16_enabled() || T > ggml_cuda_q8a16_max_t()) {
            return false;
        }
        if (((uintptr_t) w->data % 2) != 0 || ((uintptr_t) h->data % 16) != 0 || (h->nb[1] % 16) != 0) {
            return false;
        }
        // Check Q8TC: if Q8TC would intercept this shape inside q8a16 (only <= 16384 rows), decline fusion.
        if (ggml_cuda_q8tc_mode() != 0 && ne01 <= 16384) {
            q8a16_args qa{};
            qa.n        = 1;
            qa.vx[0]    = (const char *) w->data;
            qa.x[0]     = (const float *) h->data;
            qa.dst[0]   = nullptr;
            qa.srow[0]  = (int64_t) w->nb[1];
            qa.nrows[0] = (int) ne01;
            qa.sx[0]    = (int64_t) (h->nb[1] / sizeof(float));
            qa.sd[0]    = ne01;
            if (ggml_cuda_q8tc_prep(const_cast<ggml_backend_cuda_context &>(ctx), qa, (int) T, nb, w, false) != 0) {
                return false;
            }
        }
        regime_out = GGML_CUDA_HEAD_TOPK_Q8A16;
        return true;
    }

    // Regime C: MMQ (T = 9..32, or whenever MMQ is active for Q8_0).
    if (!ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, cc, T, /*n_experts =*/ 0)) {
        return false;
    }
    if (head_topk_q8tc_mu_enabled() && ggml_cuda_q8tc_mode() != 0 && ne01 <= 16384) {
        return false;
    }

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);
    const int  j_best   = head_topk_mmq_get_j_best(T, fallback, cc, smpbo);
    if (j_best != 16 && j_best != 24 && j_best != 32) {
        return false;
    }
    if (j_best == 24 && fallback) {
        return false;
    }

    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, j_best, fallback, cc, GGML_PREC_Q8);
    if (cfg.type != GGML_TYPE_Q8_0 || cfg.nthreads != 256 || cfg.I != 128 || cfg.K_vram != MMQ_ITER_K ||
            cfg.sram_layout != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 || !cfg.use_mma_data_layout(cc)) {
        return false;
    }

    // Check mmq_prefill and mmq_q8pf opt-ins.
    mmq_args probe{};
    probe.x           = (const char *) w->data;
    probe.type_x      = GGML_TYPE_Q8_0;
    probe.ncols_x     = ne00;
    probe.nrows_x     = ne01;
    probe.ncols_dst   = T;
    probe.stride_row_x = ne00 / QK8_0;
    probe.ncols_y     = T;
    probe.nrows_dst   = ne01;
    probe.nchannels_x = 1;
    probe.nchannels_y = 1;
    probe.nsamples_x  = 1;
    probe.nsamples_y  = 1;
    probe.ntj         = 1;
    probe.J_best      = j_best;
    probe.ncols_max   = T;
    if (ggml_cuda_should_use_mmq_prefill(probe) || ggml_cuda_should_use_mmq_q8pf(probe)) {
        return false;
    }

    // Exact bit-identity with stock MMQ requires no stream-K split across blocks (!fixup_needed).
    if (cfg.stream_k) {
        const int nti = (int) ((ne01 + cfg.I - 1) / cfg.I);
        const int ntiles_dst = nti;
        const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
        const int tiles_eff = 100 * ntiles_dst / (nsm * tiles_nwaves);
        if (tiles_eff < 90) {
            const int nwork = ntiles_dst * (int) ((ne00 + cfg.K_vram - 1) / cfg.K_vram);
            const bool grid_v063 = !ggml_cuda_mmq_sk_upstream();
            int nblocks = grid_v063 ? nsm : std::min(nsm, nwork);
            const int sk_max_cols = ggml_cuda_mmq_sk_48_enabled() ? 48 : 32;
            const int min_iters = ggml_cuda_mmq_sk_min_iters();
            if (min_iters > 0 && ntiles_dst < nsm && T > 8 && T <= sk_max_cols) {
                const int64_t iters_total = (int64_t) ntiles_dst * (ne00 / cfg.K_vram);
                nblocks = (int) std::max<int64_t>(ntiles_dst, std::min<int64_t>(nblocks, iters_total / min_iters));
            }
            if (ntiles_dst % nblocks != 0) {
                return false;
            }
        }
    }

    // Ensure K-tail safety if K % 256 != 0 (mul_mat_q relies on MATRIX_ROW_PADDING allocation slack).
    if ((ne00 % MMQ_ITER_K) != 0) {
        if (w->view_src != nullptr) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(w);
        const size_t alloc  = ggml_backend_buffer_get_alloc_size(w_buf, w);
        if (alloc < nbytes + (size_t) (MMQ_ITER_K / QK8_0) * sizeof(block_q8_0)) {
            return false;
        }
    }

    // Prepare dynamic shared memory attribute before committing to the plan (guards capture-time calls).
    cudaStream_t stream = const_cast<ggml_backend_cuda_context &>(ctx).stream();
    if (!head_topk_mmq_prepare_smem(ctx.device, j_best, fallback, (int) T, stream)) {
        return false;
    }

    regime_out       = GGML_CUDA_HEAD_TOPK_MMQ;
    mmq_j_out        = j_best;
    mmq_fallback_out = fallback;
    return true;
}

template <bool TAIL4, bool L2_EF>
static void head_topk_launch_nk_grid(
        const char     * vx,
        const int2     * qx_q,
        const float    * qx_d,
        uint64_t       * cand_keys,
        float          * cand_vals,
        const int64_t    srow,
        const int        nb,
        const int        n_rows,
        const int        n_cols,
        const int        ntiles,
        const int        k_max,
        const float      inv_softcap,
        const float      softcap,
        cudaStream_t     stream) {
    switch (n_rows) {
        case 1: k_head_topk_nk_grid<1, 4, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 2: k_head_topk_nk_grid<2, 4, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 3: k_head_topk_nk_grid<3, 4, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 4: k_head_topk_nk_grid<4, 4, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 5: k_head_topk_nk_grid<5, 4, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 6: k_head_topk_nk_grid<6, 2, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 7: k_head_topk_nk_grid<7, 2, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        case 8: k_head_topk_nk_grid<8, 2, TAIL4, L2_EF><<<ntiles, 256, 0, stream>>>(vx, qx_q, qx_d, cand_keys, cand_vals, srow, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
        default: GGML_ABORT("head_topk_nk_grid: invalid n_rows");
    }
}

static void head_topk_run_core(
        ggml_backend_cuda_context      & ctx,
        const ggml_cuda_head_topk_regime regime,
        const ggml_tensor              * w,
        const ggml_tensor              * h,
        const float                      softcap,
        const float                      inv_softcap,
        const int                        n_cols,
        const int                        n_rows,
        const int                        k_max,
        const int                        mmq_j,
        const bool                       mmq_fallback,
        const bool                       nk_l2_ef,
        int32_t                        * ids_d,
        float                          * vals_d) {
    cudaStream_t stream = ctx.stream();
    const int    nb     = (int) (w->ne[0] / QK8_0);
    const int    ntiles = (n_cols + HEAD_TOPK_TILE_COLS - 1) / HEAD_TOPK_TILE_COLS;
    const int    ncand  = ntiles * k_max;

    ggml_cuda_pool_alloc<uint64_t> cand_keys(ctx.pool(), (size_t) n_rows * (size_t) ncand);
    ggml_cuda_pool_alloc<float>    cand_vals(ctx.pool(), (size_t) n_rows * (size_t) ncand);

    const char  * vx   = (const char *)  w->data;
    const float * x    = (const float *) h->data;
    const int64_t srow = (int64_t) w->nb[1];
    const int64_t sx   = (int64_t) (h->nb[1] / sizeof(float));

    if (regime == GGML_CUDA_HEAD_TOPK_Q8A16) {
        switch (n_rows) {
            case 1: k_head_topk_q8a16<1, 2><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 2: k_head_topk_q8a16<2, 2><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 3: k_head_topk_q8a16<3, 2><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 4: k_head_topk_q8a16<4, 2><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 5: k_head_topk_q8a16<5, 1><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 6: k_head_topk_q8a16<6, 1><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 7: k_head_topk_q8a16<7, 1><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            case 8: k_head_topk_q8a16<8, 1><<<ntiles, 256, 0, stream>>>(vx, x, cand_keys.get(), cand_vals.get(), srow, sx, nb, n_cols, ntiles, k_max, inv_softcap, softcap); break;
            default: GGML_ABORT("head_topk_q8a16: invalid n_rows");
        }
    } else if (regime == GGML_CUDA_HEAD_TOPK_NK_GRID) {
        const size_t q_bytes   = (size_t) nb * (size_t) n_rows * 4u * sizeof(int2);
        const size_t d_bytes   = (size_t) nb * (size_t) n_rows * sizeof(float);
        const size_t tot_bytes = (q_bytes + d_bytes + 15u) & ~size_t(15u);
        ggml_cuda_pool_alloc<char> qx_buf(ctx.pool(), tot_bytes);
        int2  * qx_q = (int2 *)  qx_buf.get();
        float * qx_d = (float *) (qx_buf.get() + q_bytes);

        const uint32_t q_grid = (uint32_t) (((int64_t) nb * n_rows + 31) / 32);
        k_head_topk_quant_x_dp4a<<<q_grid, 128, 0, stream>>>(x, qx_q, qx_d, sx, nb, n_rows);

        const bool tail4 = (nb & 7) != 0;
        if (tail4) {
            if (nk_l2_ef) {
                head_topk_launch_nk_grid<true, true>(vx, qx_q, qx_d, cand_keys.get(), cand_vals.get(), srow, nb, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap, stream);
            } else {
                head_topk_launch_nk_grid<true, false>(vx, qx_q, qx_d, cand_keys.get(), cand_vals.get(), srow, nb, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap, stream);
            }
        } else {
            if (nk_l2_ef) {
                head_topk_launch_nk_grid<false, true>(vx, qx_q, qx_d, cand_keys.get(), cand_vals.get(), srow, nb, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap, stream);
            } else {
                head_topk_launch_nk_grid<false, false>(vx, qx_q, qx_d, cand_keys.get(), cand_vals.get(), srow, nb, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap, stream);
            }
        }
    } else if (regime == GGML_CUDA_HEAD_TOPK_MMQ) {
        const ggml_backend_buffer_t w_buf = ggml_cuda_head_topk_buffer(w);
        if (w_buf != nullptr && ggml_backend_buffer_get_usage(w_buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(w);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(w_buf, w);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(w));
                GGML_ASSERT(!w->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) w->data + size_data, 0, size_alloc - size_data, stream));
            }
        }

        const int64_t ne10        = h->ne[0];
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const size_t  chunk_bytes = 256u * sizeof(int);
        const size_t  y_pad_bytes = (((size_t) mmq_j * sizeof(block_q8_1_mmq) + chunk_bytes - 1u) / chunk_bytes) * chunk_bytes;
        const size_t  nbytes_y    = (size_t) n_rows * (size_t) ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + y_pad_bytes;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_y);

        quantize_mmq_q8_1_cuda(
            x, nullptr, src1_q8_1.get(), GGML_TYPE_Q8_0,
            ne10, sx, 0, 0, ne10_padded, n_rows, 1, 1, stream, false);

        const int nrows_x      = (int) w->ne[1];
        const int stride_row_x = (int) (w->nb[1] / sizeof(block_q8_0));
        const dim3 block_dims(32, 8, 1);

        if (mmq_j == 16) {
            const size_t smem = head_topk_mmq_smem_bytes<16>(n_rows);
            if (mmq_fallback) {
                k_head_topk_mmq<16, true><<<ntiles, block_dims, smem, stream>>>(
                    vx, (const int *) src1_q8_1.get(), cand_keys.get(), cand_vals.get(),
                    nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap);
            } else {
                k_head_topk_mmq<16, false><<<ntiles, block_dims, smem, stream>>>(
                    vx, (const int *) src1_q8_1.get(), cand_keys.get(), cand_vals.get(),
                    nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap);
            }
        } else if (mmq_j == 24) {
            const size_t smem = head_topk_mmq_smem_bytes<24>(n_rows);
            k_head_topk_mmq<24, false><<<ntiles, block_dims, smem, stream>>>(
                vx, (const int *) src1_q8_1.get(), cand_keys.get(), cand_vals.get(),
                nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap);
        } else if (mmq_j == 32) {
            const size_t smem = head_topk_mmq_smem_bytes<32>(n_rows);
            if (mmq_fallback) {
                k_head_topk_mmq<32, true><<<ntiles, block_dims, smem, stream>>>(
                    vx, (const int *) src1_q8_1.get(), cand_keys.get(), cand_vals.get(),
                    nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap);
            } else {
                k_head_topk_mmq<32, false><<<ntiles, block_dims, smem, stream>>>(
                    vx, (const int *) src1_q8_1.get(), cand_keys.get(), cand_vals.get(),
                    nb, nrows_x, stride_row_x, n_rows, n_cols, ntiles, k_max, inv_softcap, softcap);
            }
        } else {
            GGML_ABORT("head_topk_mmq: invalid J");
        }
    } else {
        GGML_ABORT("head_topk_run_core: invalid regime");
    }
    CUDA_CHECK(cudaGetLastError());

    // Phase 2: per-row merge into ids_d [k_max, n_rows] and vals_d [k_max, n_rows].
    if (ncand <= HEAD_TOPK_MERGE_N) {
        k_head_topk_merge_final<HEAD_TOPK_MERGE_N, HEAD_TOPK_MERGE_BLOCK><<<n_rows, HEAD_TOPK_MERGE_BLOCK, 0, stream>>>(
            cand_keys.get(), cand_vals.get(), ids_d, vals_d, ncand, n_cols, k_max);
    } else {
        const int ngroups = (ncand + HEAD_TOPK_MERGE_N - 1) / HEAD_TOPK_MERGE_N;
        const int ncand2  = ngroups * k_max;
        ggml_cuda_pool_alloc<uint64_t> mid_keys(ctx.pool(), (size_t) n_rows * (size_t) ncand2);
        ggml_cuda_pool_alloc<float>    mid_vals(ctx.pool(), (size_t) n_rows * (size_t) ncand2);

        k_head_topk_merge_group<HEAD_TOPK_MERGE_N, HEAD_TOPK_MERGE_BLOCK><<<dim3(ngroups, n_rows), HEAD_TOPK_MERGE_BLOCK, 0, stream>>>(
            cand_keys.get(), cand_vals.get(), mid_keys.get(), mid_vals.get(), ncand, ngroups, k_max);
        k_head_topk_merge_final<HEAD_TOPK_MERGE_N, HEAD_TOPK_MERGE_BLOCK><<<n_rows, HEAD_TOPK_MERGE_BLOCK, 0, stream>>>(
            mid_keys.get(), mid_vals.get(), ids_d, vals_d, ncand2, n_cols, k_max);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Trace contiguous VIEW/RESHAPE chain back to base tensor, accumulating byte view offsets.
static const ggml_tensor * head_topk_trace_views(const ggml_tensor * t, size_t & total_offs, bool & ok) {
    total_offs = 0;
    ok = true;
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
        if (!ggml_is_contiguous(t)) {
            ok = false;
            return nullptr;
        }
        total_offs += t->view_offs;
        t = t->src[0];
    }
    return t;
}

static bool head_topk_is_noop(const ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
           node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
}

bool ggml_cuda_head_topk_plan_build(
        const ggml_backend_cuda_context & ctx,
        const ggml_cgraph               * cgraph,
        ggml_cuda_head_topk_plan        & plan) {
    plan = ggml_cuda_head_topk_plan{};

    if (ggml_cuda_head_topk_mode() != 2 || head_topk_fusion_disabled() || !cgraph || !cgraph->use_counts) {
        return false;
    }

    const ggml_head_topk_scan scan = ggml_head_topk_scan_graph(cgraph, HEAD_TOPK_MAX_K);
    if (!scan.fusable || !scan.head || !scan.logits) {
        return false;
    }
    if (scan.n_rows < 1 || scan.n_rows > HEAD_TOPK_MAX_ROWS ||
            scan.k_max < 1 || scan.k_max > HEAD_TOPK_MAX_K ||
            scan.n_cols < scan.k_max || scan.n_cols > INT_MAX ||
            scan.n_topk < 1 || scan.n_vals != scan.n_topk) {
        // engagement proof (rev3): a head graph outside the kernel's range (info: by design, e.g. > 32 rows)
        char msg[160];
        snprintf(msg, sizeof(msg), "fused plan out of range: rows=%lld K=%lld cols=%lld",
            (long long) scan.n_rows, (long long) scan.k_max, (long long) scan.n_cols);
        ggml_cuda_head_topk_note(msg);
        return false;
    }
    // engagement proof (rev3): any later refusal of an in-range head graph (cross-split guard, tail / chain shape,
    // scatter overlap, regime / smem) logs "fused plan rejected" once per shape; the gate fails an h2 cell on it
    struct reject_note {
        bool ok = false; long long rows, k, cols;
        ~reject_note() {
            if (!ok) {
                char msg[160];
                snprintf(msg, sizeof(msg), "fused plan rejected: in-range head graph rows=%lld K=%lld cols=%lld", rows, k, cols);
                ggml_cuda_head_topk_note(msg);
            }
        }
    } reject_guard{false, (long long) scan.n_rows, (long long) scan.k_max, (long long) scan.n_cols};

    const int n_nodes = cgraph->n_nodes;
    std::unordered_map<const ggml_tensor *, int> node_idx;
    node_idx.reserve((size_t) n_nodes * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[cgraph->nodes[i]] = i;
    }

    const auto it_head = node_idx.find(scan.head);
    if (it_head == node_idx.end()) {
        return false;
    }
    const int head_idx = it_head->second;
    const ggml_tensor * head = scan.head;
    const ggml_tensor * L    = scan.logits;
    const ggml_tensor * w    = head->src[0];
    const ggml_tensor * h    = head->src[1];
    if (!w || !h || (head->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_is_contiguous(L)) {
        return false;
    }
    if (head->type != GGML_TYPE_F32 || head->ne[0] != w->ne[1] || head->ne[1] != scan.n_rows ||
            head->ne[2] != 1 || head->ne[3] != 1 || head->nb[0] != sizeof(float) || head->nb[1] % sizeof(float) != 0) {
        return false;
    }

    // Reconstruct tail (L down to head) and extract exact softcap parameters from SCALE nodes.
    std::unordered_set<const ggml_tensor *> elided;
    float softcap     = 0.0f;
    float inv_softcap = 0.0f;
    {
        const ggml_tensor * p = L;
        if (p->op == GGML_OP_CONT && p->src[0] && p->src[0]->op == GGML_OP_VIEW &&
                p->src[0]->view_offs == 0 && p->src[0]->ne[1] == p->ne[1]) {
            const ggml_tensor * v = p->src[0];
            if (v->ne[0] != scan.n_cols || v->nb[0] != sizeof(float) || !v->src[0] || v->nb[1] != v->src[0]->nb[1]) {
                return false;
            }
            elided.insert(p);
            elided.insert(v);
            p = v->src[0];
        }
        if (p->op == GGML_OP_SCALE && p->src[0] && p->src[0]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(p->src[0]) == GGML_UNARY_OP_TANH &&
                p->src[0]->src[0] && p->src[0]->src[0]->op == GGML_OP_SCALE) {
            const ggml_tensor * th = p->src[0];
            const ggml_tensor * s1 = th->src[0];
            if (!ggml_is_contiguous(p) || !ggml_is_contiguous(th) || !ggml_is_contiguous(s1) ||
                    p->type != GGML_TYPE_F32 || th->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
                    !ggml_are_same_shape(p, head) || !ggml_are_same_shape(th, head) || !ggml_are_same_shape(s1, head)) {
                return false;
            }
            softcap     = ggml_head_topk_param_f32(p, 0);
            inv_softcap = ggml_head_topk_param_f32(s1, 0);
            elided.insert(p);
            elided.insert(th);
            elided.insert(s1);
            p = s1->src[0];
        }
        if (p != head) {
            return false;
        }
        elided.insert(head);
    }

    // Reconstruct chain intermediates, TOP_K nodes, and value-gather GET_ROWS nodes.
    std::unordered_set<const ggml_tensor *> chain{ L };
    std::vector<ggml_tensor *> topk_nodes;
    std::vector<ggml_tensor *> val_nodes;
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * t = cgraph->nodes[i];
        bool reads = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            reads = reads || (t->src[k] && chain.count(t->src[k]));
        }
        if (!reads || t == L) {
            continue;
        }
        if (t->op == GGML_OP_TOP_K) {
            topk_nodes.push_back(t);
            continue;
        }
        if (t->op == GGML_OP_GET_ROWS && t->src[1] && t->src[1]->op == GGML_OP_TOP_K && chain.count(t->src[0])) {
            val_nodes.push_back(t);
            continue;
        }
        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && chain.count(t->src[0])) {
            chain.insert(t);
            elided.insert(t);
            continue;
        }
        if (t->op == GGML_OP_GET_ROWS && chain.count(t->src[0]) && !chain.count(t->src[1]) &&
                t->src[1]->type == GGML_TYPE_I32) {
            chain.insert(t);
            elided.insert(t);
            continue;
        }
        return false;
    }

    if ((int) topk_nodes.size() != scan.n_topk || (int) val_nodes.size() != scan.n_vals) {
        return false;
    }

    // Cross-split safety: every elided tensor (head, tail, L, chain intermediates) must have
    // ZERO readers outside this split (cgraph->use_counts reflects the full graph).
    std::unordered_map<const ggml_tensor *, int> local_uses;
    local_uses.reserve(elided.size() * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && elided.count(t->src[s])) {
                local_uses[t->src[s]]++;
            }
        }
    }
    for (const ggml_tensor * t : elided) {
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        const auto it = node_idx.find(t);
        if (it == node_idx.end() || it->second < head_idx) {
            return false;
        }
        const int32_t global_uses = head_topk_graph_use_count(cgraph, t);
        const int     in_split    = local_uses.count(t) ? local_uses[t] : 0;
        if (global_uses < 0 || in_split != global_uses) {
            return false;
        }
    }

    // Pair every TOP_K node with its unique value-gather GET_ROWS node and decode its scatter source.
    std::unordered_map<const ggml_tensor *, ggml_tensor *> topk_to_val;
    for (ggml_tensor * v : val_nodes) {
        if (topk_to_val.count(v->src[1])) {
            return false;
        }
        topk_to_val[v->src[1]] = v;
    }

    const ggml_backend_dev_t expected_dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), ctx.device);
    const auto tensor_on_dev = [&](const ggml_tensor * t) -> bool {
        const ggml_backend_buffer_t buf = ggml_cuda_head_topk_buffer(t);
        return t != nullptr && t->data != nullptr && buf != nullptr &&
               buf->buft != nullptr && buf->buft->device == expected_dev &&
               !ggml_backend_buffer_is_host(buf);
    };

    if (!tensor_on_dev(w) || !tensor_on_dev(h)) {
        return false;
    }

    std::vector<uint8_t> skip((size_t) n_nodes, 0u);
    int last_idx = head_idx;
    for (const ggml_tensor * t : elided) {
        const int idx = node_idx[t];
        if (idx != head_idx) {
            skip[idx] = 1u;
        }
        if (idx > last_idx) {
            last_idx = idx;
        }
    }

    struct seq_meta {
        ggml_cuda_head_topk_seq seq;
        int                     topk_idx;
        int                     val_idx;
        int                     rows_use_idx;
    };
    std::vector<seq_meta> metas;
    metas.reserve(topk_nodes.size());

    for (ggml_tensor * tk : topk_nodes) {
        const auto it_v = topk_to_val.find(tk);
        if (it_v == topk_to_val.end()) {
            return false;
        }
        ggml_tensor * val = it_v->second;

        const int tk_idx  = node_idx[tk];
        const int val_idx = node_idx[val];
        if (tk_idx <= head_idx || val_idx <= head_idx) {
            return false;
        }
        if ((tk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (val->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (!tensor_on_dev(tk) || !tensor_on_dev(val)) {
            return false;
        }
        if (tk->type != GGML_TYPE_I32 || val->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(tk) || !ggml_is_contiguous(val)) {
            return false;
        }
        const int64_t k_s      = tk->ne[0];
        const int64_t n_rows_s = tk->ne[1];
        if (k_s < 1 || k_s > scan.k_max || n_rows_s < 1 || n_rows_s > INT_MAX ||
                tk->ne[2] != 1 || tk->ne[3] != 1 ||
                val->ne[0] != 1 || val->ne[1] != k_s || val->ne[2] != n_rows_s || val->ne[3] != 1) {
            return false;
        }

        // Verify TOP_K and value-gather GET_ROWS read the exact same sequence slice of L.
        const ggml_tensor * tk_in  = tk->src[0];
        const ggml_tensor * val_in = val->src[0];
        if (!tk_in || !val_in || !ggml_is_contiguous(tk_in) || !ggml_is_contiguous(val_in) ||
                tk_in->ne[0] != scan.n_cols || tk_in->ne[1] != n_rows_s || tk_in->ne[2] != 1 || tk_in->ne[3] != 1 ||
                val_in->ne[0] != 1 || val_in->ne[1] != scan.n_cols || val_in->ne[2] != n_rows_s || val_in->ne[3] != 1) {
            return false;
        }

        size_t offs_t = 0, offs_v = 0;
        bool ok_t = false, ok_v = false;
        const ggml_tensor * base_t = head_topk_trace_views(tk_in,  offs_t, ok_t);
        const ggml_tensor * base_v = head_topk_trace_views(val_in, offs_v, ok_v);
        if (!ok_t || !ok_v || !base_t || base_t != base_v || offs_t != offs_v) {
            return false;
        }

        ggml_cuda_head_topk_seq seq{};
        seq.dst_ids  = tk;
        seq.dst_vals = val;
        seq.n_rows_s = (int) n_rows_s;
        seq.k_s      = (int) k_s;

        int rows_use_idx = tk_idx;
        if (base_t == L) {
            if (L->nb[1] == 0 || (offs_t % L->nb[1]) != 0) {
                return false;
            }
            const int64_t row0 = (int64_t) (offs_t / L->nb[1]);
            if (row0 < 0 || row0 + n_rows_s > scan.n_rows) {
                return false;
            }
            seq.rows      = nullptr;
            seq.fixed_row = (int) row0;
        } else if (base_t->op == GGML_OP_GET_ROWS) {
            if (offs_t != 0 || !base_t->src[0] || !base_t->src[1]) {
                return false;
            }
            size_t offs_l = 0;
            bool ok_l = false;
            const ggml_tensor * src_l = head_topk_trace_views(base_t->src[0], offs_l, ok_l);
            if (!ok_l || src_l != L || offs_l != 0 || !ggml_is_contiguous(base_t->src[0]) ||
                    base_t->src[0]->ne[0] != scan.n_cols || base_t->src[0]->ne[1] != scan.n_rows ||
                    base_t->src[0]->ne[2] != 1 || base_t->src[0]->ne[3] != 1) {
                return false;
            }
            const ggml_tensor * rows_s = base_t->src[1];
            if (!tensor_on_dev(rows_s) || rows_s->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows_s) ||
                    rows_s->ne[0] != n_rows_s || ggml_nrows(rows_s) != 1) {
                return false;
            }
            // rows_s must already be ready before head_idx.
            const auto it_r = node_idx.find(rows_s);
            if (it_r != node_idx.end() && it_r->second >= head_idx) {
                return false;
            }
            seq.rows      = rows_s;
            seq.fixed_row = 0;
            rows_use_idx  = node_idx[base_t];
        } else {
            return false;
        }

        skip[tk_idx]  = 1u;
        skip[val_idx] = 1u;
        if (tk_idx  > last_idx) { last_idx = tk_idx; }
        if (val_idx > last_idx) { last_idx = val_idx; }
        metas.push_back({ seq, tk_idx, val_idx, rows_use_idx });
    }

    // Memory aliasing checks across scatter outputs, rows_s, W, and any non-matched intervening nodes.
    for (size_t a = 0; a < metas.size(); ++a) {
        const auto & sa = metas[a].seq;
        if (head_topk_overlaps(sa.dst_ids, w) || head_topk_overlaps(sa.dst_vals, w) ||
                head_topk_overlaps(sa.dst_ids, sa.dst_vals)) {
            return false;
        }
        for (size_t b = 0; b < metas.size(); ++b) {
            const auto & sb = metas[b].seq;
            if (sb.rows != nullptr &&
                    (head_topk_overlaps(sa.dst_ids, sb.rows) || head_topk_overlaps(sa.dst_vals, sb.rows))) {
                return false;
            }
            if (b > a) {
                if (head_topk_overlaps(sa.dst_ids, sb.dst_ids) ||
                        head_topk_overlaps(sa.dst_ids, sb.dst_vals) ||
                        head_topk_overlaps(sa.dst_vals, sb.dst_ids) ||
                        head_topk_overlaps(sa.dst_vals, sb.dst_vals)) {
                    return false;
                }
            }
        }
    }

    // Because scatter writes dst_ids and dst_vals early at head_idx, ensure no non-matched compute node
    // between head_idx and an output's original position reads or writes memory overlapping that output,
    // and no non-matched node writes over any rows_s before its GET_ROWS position.
    for (int j = head_idx + 1; j < last_idx; ++j) {
        if (skip[j]) {
            continue;
        }
        const ggml_tensor * u = cgraph->nodes[j];
        if (head_topk_is_noop(u) || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !u->data) {
            continue;
        }
        for (const auto & m : metas) {
            if (m.seq.rows != nullptr && j < m.rows_use_idx && head_topk_overlaps(u, m.seq.rows)) {
                return false;
            }
            if (j < m.topk_idx) {
                if (head_topk_overlaps(u, m.seq.dst_ids)) {
                    return false;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (u->src[s] && u->src[s]->data && head_topk_overlaps(u->src[s], m.seq.dst_ids)) {
                        return false;
                    }
                }
            }
            if (j < m.val_idx) {
                if (head_topk_overlaps(u, m.seq.dst_vals)) {
                    return false;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (u->src[s] && u->src[s]->data && head_topk_overlaps(u->src[s], m.seq.dst_vals)) {
                        return false;
                    }
                }
            }
        }
    }

    ggml_cuda_head_topk_regime regime = GGML_CUDA_HEAD_TOPK_NONE;
    int  mmq_j        = 0;
    bool mmq_fallback = false;
    bool nk_l2_ef     = true;
    if (!head_topk_pick_regime(ctx, w, h, head, regime, mmq_j, mmq_fallback, nk_l2_ef)) {
        return false;
    }

    plan.active       = true;
    plan.regime       = regime;
    plan.head_idx     = head_idx;
    plan.last_idx     = last_idx;
    plan.w            = w;
    plan.h            = h;
    plan.softcap      = softcap;
    plan.inv_softcap  = inv_softcap;
    plan.n_cols       = (int) scan.n_cols;
    plan.n_rows       = (int) scan.n_rows;
    plan.k_max        = (int) scan.k_max;
    plan.mmq_j        = mmq_j;
    plan.mmq_fallback = mmq_fallback;
    plan.nk_l2_ef     = nk_l2_ef;
    plan.skip         = std::move(skip);
    plan.seqs.reserve(metas.size());
    for (const auto & m : metas) {
        plan.seqs.push_back(m.seq);
    }
    reject_guard.ok = true;
    return true;
}

void ggml_cuda_head_topk_execute(
        ggml_backend_cuda_context      & ctx,
        const ggml_cuda_head_topk_plan & plan) {
    GGML_ASSERT(plan.active);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> ids(ctx.pool(),  (size_t) plan.n_rows * (size_t) plan.k_max);
    ggml_cuda_pool_alloc<float>   vals(ctx.pool(), (size_t) plan.n_rows * (size_t) plan.k_max);

    head_topk_run_core(
        ctx, plan.regime, plan.w, plan.h, plan.softcap, plan.inv_softcap,
        plan.n_cols, plan.n_rows, plan.k_max,
        plan.mmq_j, plan.mmq_fallback, plan.nk_l2_ef,
        ids.get(), vals.get());

    // Phase 3: scatter into each sequence's (T_s, V_raw) tensors in batches of HEAD_TOPK_SCATTER_BATCH.
    size_t idx = 0;
    while (idx < plan.seqs.size()) {
        head_topk_scatter_args args{};
        int total = 0;
        while (idx < plan.seqs.size() && args.n_items < HEAD_TOPK_SCATTER_BATCH) {
            const ggml_cuda_head_topk_seq & s = plan.seqs[idx];
            const int elems = s.n_rows_s * s.k_s;
            if (elems > 0 && total > INT_MAX - elems) {
                break;
            }
            head_topk_scatter_item & it = args.items[args.n_items++];
            it.dst_ids   = (int32_t *) s.dst_ids->data;
            it.dst_vals  = (float *)   s.dst_vals->data;
            it.rows      = s.rows ? (const int32_t *) s.rows->data : nullptr;
            it.fixed_row = s.fixed_row;
            it.k_s       = s.k_s;
            it.off       = total;
            total       += elems;
            ++idx;
        }
        args.total_elems = total;
        if (total > 0) {
            const uint32_t grid = (uint32_t) ((total + 255) / 256);
            k_head_topk_scatter<<<grid, 256, 0, stream>>>(ids.get(), vals.get(), plan.k_max, plan.n_rows, args);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // engagement proof (rev3): the first launch of every (regime, rows) shape, and the running count at 1, 10, 100, ...
    // launches (host side: under CUDA graphs a capture counts once, replays are not counted). Lock-free on the hot path.
    static std::atomic<uint64_t> shape_seen[4];
    const int64_t  fires = g_head_topk_fires.fetch_add(1, std::memory_order_relaxed) + 1;
    const int      rg    = (int) plan.regime & 3;
    const uint64_t bit   = 1ull << (plan.n_rows & 63);
    if ((shape_seen[rg].load(std::memory_order_relaxed) & bit) == 0 && (shape_seen[rg].fetch_or(bit) & bit) == 0) {
        static const char * names[] = {"none", "q8a16", "nk_grid", "mmq"};
        char msg[160];
        snprintf(msg, sizeof(msg), "fused ran: regime=%s rows=%d cols=%d K=%d seqs=%d",
            names[rg], plan.n_rows, plan.n_cols, plan.k_max, (int) plan.seqs.size());
        ggml_cuda_head_topk_note(msg);
    }
    if (fires == 1 || fires == 10 || fires == 100 || fires == 1000 || fires == 10000 || fires == 100000 || fires == 1000000) {
        char msg[64];
        snprintf(msg, sizeof(msg), "fused fires: %lld", (long long) fires);
        ggml_cuda_head_topk_note(msg);
    }
}

bool ggml_cuda_head_topk_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * h,
        const float                 softcap,
        const float                 inv_softcap,
        const int                   n_cols,
        const int                   k_max,
        ggml_tensor               * ids_out,
        ggml_tensor               * vals_out) {
    if (!w || !h || !ids_out || !vals_out || !ids_out->data || !vals_out->data) {
        return false;
    }
    const int n_rows = (int) h->ne[1];
    if (n_rows < 1 || n_rows > HEAD_TOPK_MAX_ROWS ||
            k_max < 1 || k_max > HEAD_TOPK_MAX_K ||
            n_cols < k_max || n_cols > w->ne[1]) {
        return false;
    }
    if (ids_out->type != GGML_TYPE_I32 || vals_out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(ids_out) || !ggml_is_contiguous(vals_out) ||
            ids_out->ne[0] != k_max || ids_out->ne[1] != n_rows || ids_out->ne[2] != 1 || ids_out->ne[3] != 1 ||
            vals_out->ne[0] != k_max || vals_out->ne[1] != n_rows || vals_out->ne[2] != 1 || vals_out->ne[3] != 1) {
        return false;
    }

    ggml_cuda_head_topk_regime regime = GGML_CUDA_HEAD_TOPK_NONE;
    int  mmq_j        = 0;
    bool mmq_fallback = false;
    bool nk_l2_ef     = true;
    if (!head_topk_pick_regime(ctx, w, h, nullptr, regime, mmq_j, mmq_fallback, nk_l2_ef)) {
        return false;
    }

    head_topk_run_core(
        ctx, regime, w, h, softcap, inv_softcap,
        n_cols, n_rows, k_max,
        mmq_j, mmq_fallback, nk_l2_ef,
        (int32_t *) ids_out->data, (float *) vals_out->data);
    return true;
}

#else

bool ggml_cuda_head_topk_plan_build(
        const ggml_backend_cuda_context & ctx,
        const ggml_cgraph               * cgraph,
        ggml_cuda_head_topk_plan        & plan) {
    GGML_UNUSED_VARS(ctx, cgraph);
    plan = ggml_cuda_head_topk_plan{};
    return false;
}

void ggml_cuda_head_topk_execute(
        ggml_backend_cuda_context      & ctx,
        const ggml_cuda_head_topk_plan & plan) {
    GGML_UNUSED_VARS(ctx, plan);
    GGML_ABORT("head_topk_fused is CUDA-only");
}

bool ggml_cuda_head_topk_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * h,
        float                       softcap,
        float                       inv_softcap,
        int                         n_cols,
        int                         k_max,
        ggml_tensor               * ids_out,
        ggml_tensor               * vals_out) {
    GGML_UNUSED_VARS(ctx, w, h, softcap, inv_softcap, n_cols, k_max, ids_out, vals_out);
    return false;
}

#endif
