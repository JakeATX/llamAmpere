// Clean-room Ampere (sm_86) INT8 Tensor-Core (m16n8k32.s8) prefill & DP4A decode
// QSA sparse attention indexer for Q8_0 and Q4_0 block-32 keys (d=128, 4 blocks/key),
// with optional orthogonal 128-point Walsh-Hadamard transform (WHT-128).
//
// Kill switches: GGML_CUDA_QSA_Q8_TC=0 (disables both Q8_0 and Q4_0), GGML_CUDA_QSA_Q4_TC=0 (Q4_0 only).
// Ablation knob: GGML_CUDA_QSA_Q8_TC_SINGLE=1 uses 1-pass int8 Q instead of split-INT8 Q (default 0).

#include "qsa-prefill-q8-tc.cuh"
#include "nano-qsa-imma.cuh"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static bool q8tc_env_is_off(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && *end == '\0' && v == 0;
}

static bool q8tc_single_pass_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q8_TC_SINGLE");
        return e != nullptr && e[0] != '\0' && !q8tc_env_is_off(e);
    }();
    return on;
}

} // namespace

bool ggml_cuda_qsa_q8_tc_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q8_TC");
        return !q8tc_env_is_off(e);
    }();
    return on;
}

bool ggml_cuda_qsa_q4_tc_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_Q4_TC");
        return ggml_cuda_qsa_q8_tc_enabled() && !q8tc_env_is_off(e);
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_qsa_q8_tc_supports_rot(int, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_prefill_q8_tc_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context &, ggml_tensor *, ggml_type, const char *, size_t, size_t, const int32_t *, bool) {
    return false;
}

bool ggml_cuda_qsa_wht128_rotate_supported(int, const ggml_tensor *) {
    return false;
}

#else // NVIDIA CUDA

namespace {

constexpr float Q8TC_INV_SQRT128 = 0.08838834764831844f; // 1 / sqrt(128)
constexpr float Q8TC_INV_254     = 1.0f / 254.0f;

[[maybe_unused]] static __device__ __forceinline__ float q8tc_mask_val(const half * m_row, const int64_t i_kv, const bool mrange) {
    if (mrange) {
        const int32_t * r = (const int32_t *) m_row;
        return (i_kv >= (int64_t) r[0] && i_kv < (int64_t) r[1]) ? 0.0f : -INFINITY;
    }
    return __half2float(m_row[i_kv]);
}

static __device__ __forceinline__ float q8tc_add_mask(const float score, const float mask) {
    return mask == -INFINITY ? mask : score + mask;
}

static __device__ __forceinline__ uint32_t q8tc_pack_s8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t) (uint8_t) b0) |
           (((uint32_t) (uint8_t) b1) << 8) |
           (((uint32_t) (uint8_t) b2) << 16) |
           (((uint32_t) (uint8_t) b3) << 24);
}

static __device__ __forceinline__ int q8tc_dp4a(const int a, const int b, const int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t a0 = (int8_t) (a & 0xff);
    const int8_t a1 = (int8_t) ((a >> 8) & 0xff);
    const int8_t a2 = (int8_t) ((a >> 16) & 0xff);
    const int8_t a3 = (int8_t) ((a >> 24) & 0xff);
    const int8_t b0 = (int8_t) (b & 0xff);
    const int8_t b1 = (int8_t) ((b >> 8) & 0xff);
    const int8_t b2 = (int8_t) ((b >> 16) & 0xff);
    const int8_t b3 = (int8_t) ((b >> 24) & 0xff);
    return c + (int) a0 * (int) b0 + (int) a1 * (int) b1 + (int) a2 * (int) b2 + (int) a3 * (int) b3;
#endif
}

[[maybe_unused]] static __device__ __forceinline__ void q8tc_mma_s8_zero(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// In-register 128-point orthonormal Sylvester Walsh-Hadamard transform across 32 lanes (4 floats/lane).
static __device__ __forceinline__ void q8tc_wht128_warp(float4 & v, const int lane) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v.x = a0 + a2;
    v.y = a1 + a3;
    v.z = a0 - a2;
    v.w = a1 - a3;

#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const bool  hi = (lane & off) != 0;
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, off);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, off);
        const float oz = __shfl_xor_sync(0xffffffffu, v.z, off);
        const float ow = __shfl_xor_sync(0xffffffffu, v.w, off);
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
        v.z = hi ? (oz - v.z) : (v.z + oz);
        v.w = hi ? (ow - v.w) : (v.w + ow);
    }

    v.x *= Q8TC_INV_SQRT128;
    v.y *= Q8TC_INV_SQRT128;
    v.z *= Q8TC_INV_SQRT128;
    v.w *= Q8TC_INV_SQRT128;
}

// Quantize a 128-element query row held across 32 warp lanes (4 floats/lane) into 4 block-32 split-INT8 blocks.
// Returns true if any element is non-finite or idq overflows (e.g. subnormal amax).
template <bool SINGLE_PASS>
static __device__ __forceinline__ bool q8tc_quant_q_row_warp(
        const float4 v,
        const int    lane,
        uint32_t &   qhi_word,
        uint32_t &   qlo_word,
        float    &   dq_block) {
    // Explicit finiteness check BEFORE fmaxf because fmaxf(NaN, finite) returns finite.
    bool nf = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 4) != 0);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 2) != 0);
    nf |= (__shfl_xor_sync(0xffffffffu, (int) nf, 1) != 0);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float dq  = amax * (1.0f / 127.0f);
    const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    if (nf || !isfinite(amax) || !isfinite(idq)) {
        dq_block = 0.0f;
        qhi_word = 0u;
        qlo_word = 0u;
        return true;
    }

    dq_block = dq;

    auto qelem = [&](const float val, int8_t & hi, int8_t & lo) {
        const float qf = val * idq;
        int ih = __float2int_rn(qf);
        ih = ih > 127 ? 127 : (ih < -127 ? -127 : ih);
        hi = (int8_t) ih;
        if constexpr (!SINGLE_PASS) {
            const float rem = qf - (float) ih;
            int il = __float2int_rn(rem * 254.0f);
            il = il > 127 ? 127 : (il < -127 ? -127 : il);
            lo = (int8_t) il;
        } else {
            lo = 0;
        }
    };

    int8_t h0, h1, h2, h3, l0, l1, l2, l3;
    qelem(v.x, h0, l0);
    qelem(v.y, h1, l1);
    qelem(v.z, h2, l2);
    qelem(v.w, h3, l3);
    qhi_word = q8tc_pack_s8x4(h0, h1, h2, h3);
    qlo_word = q8tc_pack_s8x4(l0, l1, l2, l3);
    return false;
}

// Split raw u32 load and warp-shuffle unpack so callers can batch multiple Q8_0 row loads in flight (MLP).
template <bool STREAMING_LDCS>
static __device__ __forceinline__ void q8tc_fetch_q8_row_raw(
        const uint32_t * __restrict__ row_u32,
        const int                     lane,
        uint32_t &                    u,
        uint32_t &                    u_tail) {
    u_tail = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (STREAMING_LDCS) {
        u = __ldcs(row_u32 + lane);
        if (lane >= 30) {
            u_tail = __ldcs(row_u32 + lane + 2);
        }
    } else {
        u = row_u32[lane];
        if (lane >= 30) {
            u_tail = row_u32[lane + 2];
        }
    }
#else
    u = row_u32[lane];
    if (lane >= 30) {
        u_tail = row_u32[lane + 2];
    }
#endif
}

static __device__ __forceinline__ bool q8tc_unpack_q8_row_warp(
        const uint32_t u,
        const uint32_t u_tail,
        const int      lane,
        uint32_t &     k_word,
        float    &     dk) {
    const uint32_t u_p1 = __shfl_down_sync(0xffffffffu, u, 1);
    const uint32_t u_s2 = __shfl_down_sync(0xffffffffu, u, 2);
    const uint32_t u_p2 = (lane < 30) ? u_s2 : u_tail;

    if (lane < 8) {
        k_word = __funnelshift_r(u, u_p1, 16);
    } else if (lane < 16) {
        k_word = u_p1;
    } else if (lane < 24) {
        k_word = __funnelshift_r(u_p1, u_p2, 16);
    } else {
        k_word = u_p2;
    }

    const int      src_lane = (lane < 8) ? 0 : (lane < 16 ? 8 : (lane < 24 ? 17 : 25));
    const uint32_t sw       = __shfl_sync(0xffffffffu, u, src_lane);
    const uint16_t dh       = (lane & 8) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xffffu);
    half h;
    memcpy(&h, &dh, sizeof(h));
    dk = __half2float(h);
    return !isfinite(dk);
}

// Q4_0 (4 blocks x 18 B = 72 B = 18 u32 words per 128-element key): lanes 0..17 load 18 u32 words;
// warp shuffle + branchless nibble sign-offset unpacks 4 signed int8s in [-8..+7] per lane and 4 fp16 scales.
template <bool STREAMING_LDCS>
static __device__ __forceinline__ void q8tc_fetch_q4_row_raw(
        const uint32_t * __restrict__ row_u32,
        const int                     lane,
        uint32_t &                    u) {
    u = 0u;
    if (lane < 18) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (STREAMING_LDCS) {
            u = __ldcs(row_u32 + lane);
        } else {
            u = row_u32[lane];
        }
#else
        u = row_u32[lane];
#endif
    }
}

static __device__ __forceinline__ bool q8tc_unpack_q4_row_warp(
        const uint32_t u,
        const int      lane,
        uint32_t &     k_word,
        float    &     dk) {
    const int b      = lane >> 3; // 0..3 (block_q4_0 index)
    const int sub    = lane & 7;  // 0..3 low nibbles (elems 0..15), 4..7 high nibbles (elems 16..31)
    const int j      = sub & 3;
    const int base_u = (b >> 1) * 9 + (b & 1) * 5;
    const int src0   = base_u + j;
    const uint32_t w0 = __shfl_sync(0xffffffffu, u, src0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, u, (b & 1) == 0 ? (src0 + 1) : src0);
    const uint32_t q4 = ((b & 1) == 0) ? __funnelshift_r(w0, w1, 16) : w0;
    const uint32_t y  = ((sub & 4) ? (q4 >> 4) : q4) & 0x0f0f0f0fu;
    k_word = (((~y) & 0x08080808u) * 0x1fu) | (y & 0x07070707u);

    const int      d_lane = (b >> 1) * 9 + (b & 1) * 4;
    const uint32_t sw     = __shfl_sync(0xffffffffu, u, d_lane);
    const uint16_t dh     = (b & 1) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xffffu);
    half h;
    memcpy(&h, &dh, sizeof(h));
    dk = __half2float(h);
    return !isfinite(dk);
}

// =================================================================================================
// Part 1: Ampere sm_86 INT8 Tensor-Core Prefill QSA Indexer (n_embd=128, n_head=4, k=Q8_0|Q4_0)
// =================================================================================================
// Tile geometry:
//   T_TILE = 16 tokens -> M_TILE = 64 query rows (token-major, head-minor: r = 4*lt + h)
//   K_SUB  = 64 keys per sub-tile, 2 sub-tiles per CTA (K_CTA = 128 keys) to halve Q quant cost
//   4 warps (128 threads), 2x2 warp tiling -> each warp owns 32x32 (2x4 m16n8k32.s8 tiles per block)
//   4 blocks of k=32 cover d=128 natively (1 m16n8k32.s8 per block for q_hi, 1 for q_lo)
//   SMEM: s_qhi[64][36] + s_qlo[64][36] + s_k[64][36] + scales = ~30.1 KB -> 3 CTAs/SM on sm_86, 0-way bank conflicts
template <ggml_type TYPE_K, bool ROTATE, bool SINGLE_PASS>
static __global__ void __launch_bounds__(128, 3) qsa_prefill_q8_tc_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        const int64_t              n_batch,
        const int64_t              n_kv,
        const size_t               nb1,
        const size_t               nb3,
        const size_t               nbq1,
        const size_t               nbq2,
        const size_t               nbq3,
        const size_t               nbk2,
        const size_t               nbk3,
        const size_t               nbw1,
        const size_t               nbw3,
        const size_t               nbm1,
        const size_t               nbm3,
        const int64_t              nem3,
        const bool                 mrange) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_HEAD   = 4;
    constexpr int N_EMBD   = 128;
    constexpr int T_TILE   = 16;
    constexpr int M_TILE   = T_TILE * N_HEAD; // 64
    constexpr int K_SUB    = 64;
    constexpr int K_PASSES = 2;               // 128 keys/CTA reusing quantized Q in SMEM
    constexpr int K_CTA    = K_SUB * K_PASSES;
    constexpr int S_LD     = 36;              // 32 u32 words + 4 padding -> 0-way bank conflicts on read & write
    constexpr int GROUP_KV = 16;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wr   = (warp & 1) * 32;
    const int wk   = (warp >> 1) * 32;

    const int     n_kv_tiles = (int) gridDim.x;
    const int     group_size = min(GROUP_KV, n_kv_tiles);
    const int64_t n_group    = (int64_t) group_size * (int64_t) gridDim.y;
    const int64_t lin        = (int64_t) blockIdx.x + (int64_t) blockIdx.y * (int64_t) gridDim.x;
    const int     group      = (int) (lin / n_group);
    const int64_t within     = lin % n_group;
    const int     g_kv       = min(group_size, n_kv_tiles - group * group_size);
    const int     kv_tile    = group * group_size + (int) (within % g_kv);
    const int     batch_tile = (int) (within / g_kv);

    const int64_t start_kv_cta = (int64_t) kv_tile * K_CTA;
    const int64_t start_batch  = (int64_t) batch_tile * T_TILE;
    const int     stream       = (int) blockIdx.z;

    __shared__ __align__(16) uint32_t s_qhi[M_TILE][S_LD];
    __shared__ __align__(16) uint32_t s_qlo[SINGLE_PASS ? 1 : M_TILE][SINGLE_PASS ? 1 : S_LD];
    __shared__ __align__(16) uint32_t s_k[K_SUB][S_LD];
    __shared__ float    s_dq[M_TILE][4];
    __shared__ float    s_dk[K_SUB][4];
    __shared__ float    s_w[T_TILE][N_HEAD];
    __shared__ int32_t  s_lo[T_TILE];
    __shared__ int32_t  s_hi[T_TILE];
    __shared__ int      s_flags;

    const int t_count = (int) min((int64_t) T_TILE, n_batch - start_batch);

    // Stage W and (if mrange) [lo, hi) for the 16 tokens in this CTA.
    if (mrange && tid < T_TILE) {
        if (tid < t_count) {
            const int32_t * mr = (const int32_t *) ((const char *) M + (start_batch + tid) * nbm1 + (stream % nem3) * nbm3);
            s_lo[tid] = mr[0];
            s_hi[tid] = mr[1];
        } else {
            s_lo[tid] = 0;
            s_hi[tid] = 0;
        }
    }
    if (tid < T_TILE * N_HEAD) {
        const int lt = tid >> 2;
        const int h  = tid & 3;
        s_w[lt][h] = lt < t_count
            ? ((const float *) ((const char *) W + (start_batch + lt) * nbw1 + stream * nbw3))[h]
            : 0.0f;
    }
    __syncthreads();

    // Fast CTA-wide dead-tile check for mrange across the full 128-key CTA span.
    if (mrange) {
        if (warp == 0) {
            const bool    active = lane < t_count;
            const int64_t lo     = active ? (int64_t) s_lo[lane] : 0;
            const int64_t hi     = active ? (int64_t) s_hi[lane] : 0;
            const bool    live_t = active && lo < hi && lo < start_kv_cta + K_CTA && hi > start_kv_cta;
            const unsigned lm    = __ballot_sync(0xffffffffu, live_t);
            if (lane == 0) {
                s_flags = (lm != 0u) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_flags == 0) {
            const float4 ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int kp = 0; kp < K_PASSES; ++kp) {
                const int64_t start_kv = start_kv_cta + kp * K_SUB;
                if (start_kv >= n_kv) {
                    break;
                }
                const int     k_sub = tid & 15;
                const int     t_sub = tid >> 4;
                const int64_t i_kv0 = start_kv + k_sub * 4;
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = t_sub + pass * 8;
                    if (lt >= t_count) {
                        continue;
                    }
                    float * dst_row = (float *) ((char *) dst + (start_batch + lt) * nb1 + stream * nb3);
                    if (i_kv0 + 4 <= n_kv && ((((uintptr_t) (dst_row + i_kv0)) & 15u) == 0u)) {
                        *(float4 *) (dst_row + i_kv0) = ninf4;
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            if (i_kv0 + j < n_kv) {
                                dst_row[i_kv0 + j] = -INFINITY;
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Load and quantize all 64 query rows (16 tokens x 4 heads) ONCE for both 64-key sub-tiles.
    // 4 warps -> 16 rows/warp; each lane loads 1 float4 (100% coalesced 128 B load).
    bool q_nonfinite = false;
#pragma unroll
    for (int it = 0; it < M_TILE / 4; ++it) {
        const int r  = warp + it * 4;
        const int lt = r >> 2;
        const int h  = r & 3;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lt < t_count) {
            const float4 * q_ptr = (const float4 *) ((const char *) Q + stream * nbq3 + (start_batch + lt) * nbq2 + h * nbq1);
            qv = q_ptr[lane];
        }
        if constexpr (ROTATE) {
            q8tc_wht128_warp(qv, lane);
        }
        uint32_t qhi_w, qlo_w;
        float    dq_b;
        q_nonfinite |= q8tc_quant_q_row_warp<SINGLE_PASS>(qv, lane, qhi_w, qlo_w, dq_b);
        s_qhi[r][lane] = qhi_w;
        if constexpr (!SINGLE_PASS) {
            s_qlo[r][lane] = qlo_w;
        }
        if ((lane & 7) == 0) {
            s_dq[r][lane >> 3] = dq_b;
        }
    }

    const bool any_q_nonfinite = __syncthreads_or(q_nonfinite);

    // Loop over the 2 sub-tiles of 64 keys.
    for (int kp = 0; kp < K_PASSES; ++kp) {
        const int64_t start_kv = start_kv_cta + kp * K_SUB;
        if (start_kv >= n_kv) {
            break;
        }

        if (kp > 0) {
            __syncthreads();
        }

        bool all_full = false;
        if (mrange) {
            if (warp == 0) {
                const bool    active = lane < t_count;
                const int64_t lo     = active ? (int64_t) s_lo[lane] : 0;
                const int64_t hi     = active ? (int64_t) s_hi[lane] : 0;
                const bool    live_t = active && lo < hi && lo < start_kv + K_SUB && hi > start_kv;
                const bool    full_t = !active || (lo <= start_kv && hi >= start_kv + K_SUB);
                const unsigned lm    = __ballot_sync(0xffffffffu, live_t);
                const unsigned fm    = __ballot_sync(0xffffffffu, full_t);
                if (lane == 0) {
                    s_flags = (lm != 0u ? 1 : 0) | (fm == 0xffffffffu ? 2 : 0);
                }
            }
            __syncthreads();
            const int flags = s_flags;
            if ((flags & 1) == 0) {
                const int     k_sub = tid & 15;
                const int     t_sub = tid >> 4;
                const int64_t i_kv0 = start_kv + k_sub * 4;
                const float4  ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = t_sub + pass * 8;
                    if (lt >= t_count) {
                        continue;
                    }
                    float * dst_row = (float *) ((char *) dst + (start_batch + lt) * nb1 + stream * nb3);
                    if (i_kv0 + 4 <= n_kv && ((((uintptr_t) (dst_row + i_kv0)) & 15u) == 0u)) {
                        *(float4 *) (dst_row + i_kv0) = ninf4;
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            if (i_kv0 + j < n_kv) {
                                dst_row[i_kv0 + j] = -INFINITY;
                            }
                        }
                    }
                }
                continue;
            }
            all_full = (flags & 2) != 0;
        }

        // Load 64 Q8_0 or Q4_0 keys into s_k[64][36] and s_dk[64][4] (4 warps -> 16 keys/warp).
        // Batch 4 key loads in flight per warp before warp-shuffle unpack to hide GDDR6X latency (4x MLP).
        bool k_nonfinite = false;
        const char * k_stream_base = K + stream * nbk3;
#pragma unroll
        for (int it0 = 0; it0 < K_SUB / 4; it0 += 4) {
            uint32_t ku[4], ku_tail[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int     kr   = warp + (it0 + u) * 4;
                const int64_t i_kv = start_kv + kr;
                if (i_kv < n_kv) {
                    const uint32_t * row_u32 = (const uint32_t *) (k_stream_base + i_kv * nbk2);
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        q8tc_fetch_q8_row_raw<false>(row_u32, lane, ku[u], ku_tail[u]);
                    } else {
                        q8tc_fetch_q4_row_raw<false>(row_u32, lane, ku[u]);
                        ku_tail[u] = 0u;
                    }
                } else {
                    ku[u] = 0u;
                    ku_tail[u] = 0u;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int     kr   = warp + (it0 + u) * 4;
                const int64_t i_kv = start_kv + kr;
                uint32_t kw = 0u;
                float    dk = 0.0f;
                if (i_kv < n_kv) {
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        k_nonfinite |= q8tc_unpack_q8_row_warp(ku[u], ku_tail[u], lane, kw, dk);
                    } else {
                        k_nonfinite |= q8tc_unpack_q4_row_warp(ku[u], lane, kw, dk);
                    }
                }
                s_k[kr][lane] = kw;
                if ((lane & 7) == 0) {
                    s_dk[kr][lane >> 3] = dk;
                }
            }
        }

        if (__syncthreads_or(any_q_nonfinite || k_nonfinite)) {
            // Exact FP32 reference fallback for non-finite Q or K scales (zero local stack array).
            float * s_qtmp = reinterpret_cast<float *>(&s_k[0][0]); // >= 16*4*128 floats? Use per-row in 1-warp loop
            for (int lt = 0; lt < t_count; ++lt) {
                const int64_t i_batch = start_batch + lt;
                const half *  m_base  = (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3);
                float *       dst_row = (float *) ((char *) dst + i_batch * nb1 + stream * nb3);
                // Stage and optionally WHT-128 rotate the 4 query heads of token lt in s_qtmp[4][128].
                if (warp < N_HEAD) {
                    const float4 * qp = (const float4 *) ((const char *) Q + stream * nbq3 + i_batch * nbq2 + warp * nbq1);
                    float4 qv = qp[lane];
                    if constexpr (ROTATE) {
                        q8tc_wht128_warp(qv, lane);
                    }
                    ((float4 *) (s_qtmp + warp * N_EMBD))[lane] = qv;
                }
                __syncthreads();
                if (tid < K_SUB) {
                    const int64_t i_kv = start_kv + tid;
                    if (i_kv < n_kv) {
                        const char * k_row = k_stream_base + i_kv * nbk2;
                        float score = 0.0f;
                        for (int h = 0; h < N_HEAD; ++h) {
                            const float * qh = s_qtmp + h * N_EMBD;
                            float dot = 0.0f;
                            if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                                const block_q8_0 * k_blks = (const block_q8_0 *) k_row;
                                for (int b = 0; b < 4; ++b) {
                                    const float dk_b = __half2float(k_blks[b].d);
                                    for (int e = 0; e < 32; ++e) {
                                        dot = fmaf(dk_b * (float) k_blks[b].qs[e], qh[b * 32 + e], dot);
                                    }
                                }
                            } else {
                                const block_q4_0 * k_blks = (const block_q4_0 *) k_row;
                                for (int b = 0; b < 4; ++b) {
                                    const float dk_b = __half2float(k_blks[b].d);
                                    for (int j = 0; j < 16; ++j) {
                                        const uint8_t qv_b = k_blks[b].qs[j];
                                        dot = fmaf(dk_b * (float) ((int) (qv_b & 0x0fu) - 8), qh[b * 32 + j], dot);
                                    }
                                    for (int j = 0; j < 16; ++j) {
                                        const uint8_t qv_b = k_blks[b].qs[j];
                                        dot = fmaf(dk_b * (float) ((int) (qv_b >> 4) - 8), qh[b * 32 + 16 + j], dot);
                                    }
                                }
                            }
                            score += fmaxf(dot, 0.0f) * s_w[lt][h];
                        }
                        dst_row[i_kv] = q8tc_add_mask(score, q8tc_mask_val(m_base, i_kv, mrange));
                    }
                }
                __syncthreads();
            }
            continue;
        }

        // Compute 64x64 dot products across 4 blocks of k=32 via m16n8k32.s8 Tensor Cores.
        float acc[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[m][n][j] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int boff = b * 8;
            uint32_t ah[2][4];
            uint32_t al[SINGLE_PASS ? 1 : 2][SINGLE_PASS ? 1 : 4];
            float    dq0[2], dq1[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = wr + 16 * m + g;
                ah[m][0] = s_qhi[r0    ][boff + c];
                ah[m][1] = s_qhi[r0 + 8][boff + c];
                ah[m][2] = s_qhi[r0    ][boff + c + 4];
                ah[m][3] = s_qhi[r0 + 8][boff + c + 4];
                if constexpr (!SINGLE_PASS) {
                    al[m][0] = s_qlo[r0    ][boff + c];
                    al[m][1] = s_qlo[r0 + 8][boff + c];
                    al[m][2] = s_qlo[r0    ][boff + c + 4];
                    al[m][3] = s_qlo[r0 + 8][boff + c + 4];
                }
                dq0[m] = s_dq[r0    ][b];
                dq1[m] = s_dq[r0 + 8][b];
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int      kr = wk + 8 * n + g;
                const uint32_t b0 = s_k[kr][boff + c];
                const uint32_t b1 = s_k[kr][boff + c + 4];
                const float    dk0 = s_dk[wk + 8 * n + 2 * c + 0][b];
                const float    dk1 = s_dk[wk + 8 * n + 2 * c + 1][b];

#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int dh[4];
                    q8tc_mma_s8_zero(dh, ah[m], b0, b1);
                    if constexpr (!SINGLE_PASS) {
                        int dl[4];
                        q8tc_mma_s8_zero(dl, al[m], b0, b1);
                        const float d0 = (float) dh[0] + Q8TC_INV_254 * (float) dl[0];
                        const float d1 = (float) dh[1] + Q8TC_INV_254 * (float) dl[1];
                        const float d2 = (float) dh[2] + Q8TC_INV_254 * (float) dl[2];
                        const float d3 = (float) dh[3] + Q8TC_INV_254 * (float) dl[3];
                        acc[m][n][0] = fmaf(d0 * dq0[m], dk0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(d1 * dq0[m], dk1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(d2 * dq1[m], dk0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(d3 * dq1[m], dk1, acc[m][n][3]);
                    } else {
                        acc[m][n][0] = fmaf((float) dh[0] * dq0[m], dk0, acc[m][n][0]);
                        acc[m][n][1] = fmaf((float) dh[1] * dq0[m], dk1, acc[m][n][1]);
                        acc[m][n][2] = fmaf((float) dh[2] * dq1[m], dk0, acc[m][n][2]);
                        acc[m][n][3] = fmaf((float) dh[3] * dq1[m], dk1, acc[m][n][3]);
                    }
                }
            }
        }

        // Epilogue: ReLU + weight + 4-head warp reduction (g & 3 == 0 owns the summed token score).
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int half_row = 0; half_row < 2; ++half_row) {
                const int     row     = wr + 16 * m + g + 8 * half_row;
                const int     lt      = row >> 2;
                const int64_t i_batch = start_batch + lt;
                const float   w       = s_w[lt][row & 3];
                const int64_t lo_t    = mrange ? (int64_t) s_lo[lt] : 0;
                const int64_t hi_t    = mrange ? (int64_t) s_hi[lt] : 0;
                const half *  m_base  = (!mrange && (g & 3) == 0 && i_batch < n_batch)
                    ? (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3)
                    : nullptr;
                float * dst_base = ((g & 3) == 0 && i_batch < n_batch)
                    ? (float *) ((char *) dst + i_batch * nb1 + stream * nb3)
                    : nullptr;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float s[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float v = fmaxf(acc[m][n][2 * half_row + j], 0.0f) * w;
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        s[j] = v;
                    }
                    if (dst_base != nullptr) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int64_t i_kv = start_kv + wk + 8 * n + 2 * c + j;
                            if (i_kv < n_kv) {
                                if (mrange) {
                                    const bool ok = all_full || (i_kv >= lo_t && i_kv < hi_t);
                                    dst_base[i_kv] = ok ? (s[j] + 0.0f) : -INFINITY;
                                } else {
                                    dst_base[i_kv] = q8tc_add_mask(s[j], __half2float(m_base[i_kv]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Part 2: Streaming DP4A Q8_0 / Q4_0 Decode QSA Indexer (n_embd=128, n_head=4, 1<=n_batch<=8)
// =================================================================================================
// Streams 136 B/key (Q8_0) or 72 B/key (Q4_0) keys via __ldcs (1.88x / 3.56x less VRAM bandwidth than F16's 256 B/key),
// holds split-INT8 Q in tiny SMEM (4.5 KB at MAXT=4, 8.8 KB at MAXT=8 -> high sm_86 occupancy),
// and computes exact-grade (~2e-11 NMSE) dot products via DP4A + 8-key warp reduce-scatter.
template <ggml_type TYPE_K, int MAXT, bool ROTATE>
static __device__ __noinline__ void qsa_decode_q8_nonfinite_fallback(
        const float * __restrict__   Q,
        const char  * __restrict__   k_stream_base,
        const half  * __restrict__   M,
        float       * __restrict__   dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nb3,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbq3,
        const size_t                 nbk2,
        const size_t                 nbm1,
        const size_t                 nbm3,
        const int64_t                nem3,
        const bool                   mrange,
        const int32_t * __restrict__ K_rows,
        const int                    i_stream,
        const int                    i_warp,
        const int                    lane,
        const int                    tid,
        const int64_t                start_kv_block,
        const uint32_t               live_mask,
        const float                  (*s_w)[4],
        const int                    (*s_range)[2],
        float *                      s_qtmp) {
    constexpr int N_EMBD = 128;
    constexpr int N_HEAD = 4;
    constexpr int KPB    = 64;
    for (int t = 0; t < n_batch; ++t) {
        if (!((live_mask >> t) & 1u)) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = -INFINITY;
                }
            }
            continue;
        }
        if (i_warp < N_HEAD) {
            const float4 * qp = (const float4 *) ((const char *) Q + t * nbq2 + i_warp * nbq1 + i_stream * nbq3);
            float4 qv = qp[lane];
            if constexpr (ROTATE) {
                q8tc_wht128_warp(qv, lane);
            }
            ((float4 *) (s_qtmp + i_warp * N_EMBD))[lane] = qv;
        }
        __syncthreads();
        if (tid < KPB) {
            const int64_t i_kv = start_kv_block + tid;
            if (i_kv < n_kv) {
                const int64_t i_row = K_rows != nullptr ? (int64_t) K_rows[i_kv] : i_kv;
                const char *  k_row = k_stream_base + i_row * nbk2;
                float score = 0.0f;
                for (int h = 0; h < N_HEAD; ++h) {
                    const float * qh = s_qtmp + h * N_EMBD;
                    float dot = 0.0f;
                    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                        const block_q8_0 * k_blks = (const block_q8_0 *) k_row;
                        for (int b = 0; b < 4; ++b) {
                            const float dk_b = __half2float(k_blks[b].d);
                            for (int e = 0; e < 32; ++e) {
                                dot = fmaf(dk_b * (float) k_blks[b].qs[e], qh[b * 32 + e], dot);
                            }
                        }
                    } else {
                        const block_q4_0 * k_blks = (const block_q4_0 *) k_row;
                        for (int b = 0; b < 4; ++b) {
                            const float dk_b = __half2float(k_blks[b].d);
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t qv_b = k_blks[b].qs[j];
                                dot = fmaf(dk_b * (float) ((int) (qv_b & 0x0fu) - 8), qh[b * 32 + j], dot);
                            }
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t qv_b = k_blks[b].qs[j];
                                dot = fmaf(dk_b * (float) ((int) (qv_b >> 4) - 8), qh[b * 32 + 16 + j], dot);
                            }
                        }
                    }
                    score += fmaxf(dot, 0.0f) * s_w[t][h];
                }
                float m_val;
                if (mrange) {
                    m_val = (i_kv >= s_range[t][0] && i_kv < s_range[t][1]) ? 0.0f : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                    m_val = __half2float(m_base[i_kv]);
                }
                ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = q8tc_add_mask(score, m_val);
            }
        }
        __syncthreads();
    }
}

template <ggml_type TYPE_K, int MAXT, bool ROTATE, bool SINGLE_PASS>
static __global__ void __launch_bounds__(256, 3) qsa_decode_q8_dp4a_kernel(
        const float * __restrict__   Q,
        const char  * __restrict__   K,
        const float * __restrict__   W,
        const half  * __restrict__   M,
        float       * __restrict__   dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nb3,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbq3,
        const size_t                 nbk2,
        const size_t                 nbk3,
        const size_t                 nbw1,
        const size_t                 nbw3,
        const size_t                 nbm1,
        const size_t                 nbm3,
        const int64_t                nem3,
        const bool                   mrange,
        const bool                   skip_dead,
        const int32_t * __restrict__ K_rows) {
    constexpr int N_HEAD      = 4;
    constexpr int KPW         = 8;
    constexpr int KPB         = KPW * 8; // 64 keys/block
    constexpr int OWNER_MASK  = 3;
    constexpr int OWNER_SHIFT = 2;

    const int     i_stream       = blockIdx.z;
    const int     i_warp         = threadIdx.y;
    const int     lane           = threadIdx.x;
    const int     tid            = i_warp * 32 + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * KPB;
    const int64_t start_kv       = start_kv_block + i_warp * KPW;

    __shared__ int s_live_mask;
    __shared__ int s_range[MAXT][2];
    if (mrange && i_warp == 0) {
        bool live_t = false;
        if (lane < n_batch) {
            const int * r = (const int *) ((const char *) M + lane * nbm1 + (i_stream % nem3) * nbm3);
            const int r0 = r[0];
            const int r1 = r[1];
            s_range[lane][0] = r0;
            s_range[lane][1] = r1;
            live_t = r0 < r1 && r0 < start_kv_block + KPB && r1 > start_kv_block;
        }
        const uint32_t lm = __ballot_sync(0xffffffffu, live_t);
        if (lane == 0) {
            s_live_mask = (int) lm;
        }
    }
    if (mrange) {
        __syncthreads();
        if (skip_dead && s_live_mask == 0) {
            if (tid < KPB) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    for (int t = 0; t < n_batch; ++t) {
                        ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }
    const uint32_t live_mask = (mrange && skip_dead) ? (uint32_t) s_live_mask : ((1u << n_batch) - 1u);

    __shared__ __align__(16) uint32_t s_qhi[MAXT][N_HEAD][32];
    __shared__ __align__(16) uint32_t s_qlo[SINGLE_PASS ? 1 : MAXT][SINGLE_PASS ? 1 : N_HEAD][SINGLE_PASS ? 1 : 32];
    __shared__ float    s_dq[MAXT][N_HEAD][4];
    __shared__ float    s_w[MAXT][N_HEAD];

    if (tid < n_batch * N_HEAD) {
        const int t = tid / N_HEAD;
        const int h = tid % N_HEAD;
        s_w[t][h] = ((const float *) ((const char *) W + t * nbw1 + i_stream * nbw3))[h];
    }

    // Quantize all live (t, h) query rows across the 8 warps (at most 32 rows -> <= 4 iters/warp).
    bool nonfinite = false;
    const int n_q_rows = (int) n_batch * N_HEAD;
    for (int qr = i_warp; qr < n_q_rows; qr += 8) {
        const int t = qr / N_HEAD;
        const int h = qr % N_HEAD;
        if (!((live_mask >> t) & 1u)) {
            continue;
        }
        const float4 * q_ptr = (const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + i_stream * nbq3);
        float4 qv = q_ptr[lane];
        if constexpr (ROTATE) {
            q8tc_wht128_warp(qv, lane);
        }
        uint32_t qhi_w, qlo_w;
        float    dq_b;
        nonfinite |= q8tc_quant_q_row_warp<SINGLE_PASS>(qv, lane, qhi_w, qlo_w, dq_b);
        s_qhi[t][h][lane] = qhi_w;
        if constexpr (!SINGLE_PASS) {
            s_qlo[t][h][lane] = qlo_w;
        }
        if ((lane & 7) == 0) {
            s_dq[t][h][lane >> 3] = dq_b;
        }
    }

    // Stream KPW = 8 Q8_0 or Q4_0 keys per warp via __ldcs in two 4-key MLP batches (4 DRAM cache lines in flight per warp).
    uint32_t k_w[KPW];
    float    k_d[KPW];
    const char * k_stream_base = K + i_stream * nbk3;
#pragma unroll
    for (int k0 = 0; k0 < KPW; k0 += 4) {
        uint32_t ku[4], ku_tail[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i_kv = start_kv + k0 + u;
            if (i_kv < n_kv) {
                const int64_t    i_row   = K_rows != nullptr ? (int64_t) __ldg(K_rows + i_kv) : i_kv;
                const uint32_t * row_u32 = (const uint32_t *) (k_stream_base + i_row * nbk2);
                if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                    q8tc_fetch_q8_row_raw<true>(row_u32, lane, ku[u], ku_tail[u]);
                } else {
                    q8tc_fetch_q4_row_raw<true>(row_u32, lane, ku[u]);
                    ku_tail[u] = 0u;
                }
            } else {
                ku[u] = 0u;
                ku_tail[u] = 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i_kv = start_kv + k0 + u;
            if (i_kv < n_kv) {
                if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                    nonfinite |= q8tc_unpack_q8_row_warp(ku[u], ku_tail[u], lane, k_w[k0 + u], k_d[k0 + u]);
                } else {
                    nonfinite |= q8tc_unpack_q4_row_warp(ku[u], lane, k_w[k0 + u], k_d[k0 + u]);
                }
            } else {
                k_w[k0 + u] = 0u;
                k_d[k0 + u] = 0.0f;
            }
        }
    }

    if (__syncthreads_or(nonfinite)) {
        qsa_decode_q8_nonfinite_fallback<TYPE_K, MAXT, ROTATE>(
            Q, k_stream_base, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbm1, nbm3, nem3, mrange,
            K_rows, i_stream, i_warp, lane, tid, start_kv_block, live_mask, s_w, s_range,
            reinterpret_cast<float *>(&s_qhi[0][0][0]));
        return;
    }

    const int     blk      = lane >> 3;
    const bool    b4       = (lane & 16) != 0;
    const bool    b3       = (lane & 8) != 0;
    const bool    b2       = (lane & 4) != 0;
    const int64_t i_kv_out = start_kv + (lane >> OWNER_SHIFT);
    const bool    is_owner = ((lane & OWNER_MASK) == 0) && (i_kv_out < n_kv);

    for (int t = 0; t < n_batch; ++t) {
        if (!((live_mask >> t) & 1u)) {
            if (is_owner) {
                ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = -INFINITY;
            }
            continue;
        }
        float score = 0.0f;
        for (int h = 0; h < N_HEAD; ++h) {
            const int   qh = (int) s_qhi[t][h][lane];
            const int   ql = SINGLE_PASS ? 0 : (int) s_qlo[t][h][lane];
            const float dq = s_dq[t][h][blk];
            float v[KPW];
#pragma unroll
            for (int k = 0; k < KPW; ++k) {
                const int kw = (int) k_w[k];
                const int dh = q8tc_dp4a(qh, kw, 0);
                if constexpr (!SINGLE_PASS) {
                    const int   dl = q8tc_dp4a(ql, kw, 0);
                    const float dp = (float) dh + Q8TC_INV_254 * (float) dl;
                    v[k] = (dp * dq) * k_d[k];
                } else {
                    v[k] = ((float) dh * dq) * k_d[k];
                }
            }
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b4 ? v[j] : v[j + 4], 16);
                a[j] = (b4 ? v[j + 4] : v[j]) + recv;
            }
            float c[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float recv = __shfl_xor_sync(0xffffffffu, b3 ? a[j] : a[j + 2], 8);
                c[j] = (b3 ? a[j + 2] : a[j]) + recv;
            }
            float d = (b2 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, b2 ? c[0] : c[1], 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d = (d > 0.0f) ? d : 0.0f;
            score += d * s_w[t][h];
        }
        if (is_owner) {
            float m_val;
            if (mrange) {
                m_val = (i_kv_out >= s_range[t][0] && i_kv_out < s_range[t][1]) ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                m_val = __half2float(m_base[i_kv_out]);
            }
            ((float *) ((char *) dst + t * nb1 + i_stream * nb3))[i_kv_out] = q8tc_add_mask(score, m_val);
        }
    }
}

} // namespace

bool ggml_cuda_qsa_prefill_q8_tc_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr ||
        q->data == nullptr || k->data == nullptr || w->data == nullptr || m->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 && !(k->type == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled())) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];

    if (n_embd != 128 || n_head != 4 || n_batch < 8 || n_stream <= 0 || n_kv < 0 ||
            k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != n_stream) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }

    if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
            w->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) ||
            dst->nb[0] != sizeof(float)) {
        return false;
    }
    // Q requires 16-byte alignment (float4 loads); K requires 4-byte alignment (u32 loads of 136 B Q8_0 / 72 B Q4_0 rows).
    if ((((uintptr_t) q->data | q->nb[1] | q->nb[2] | q->nb[3]) & 15u) != 0u ||
        (((uintptr_t) k->data | k->nb[2] | k->nb[3]) & 3u) != 0u) {
        return false;
    }
    if (mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) != 0u)) {
        return false;
    }
    if (!mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 1u) != 0u)) {
        return false;
    }

    const int64_t n_kv_tiles    = (n_kv + 127) / 128;
    const int64_t n_batch_tiles = (n_batch + 15) / 16;
    if (n_kv_tiles <= 0 || n_kv_tiles > INT_MAX || n_batch_tiles <= 0 || n_batch_tiles > 65535 || n_stream > 65535) {
        return false;
    }

    const bool rotate      = (dst->op_params[0] & 1) != 0;
    const bool single_pass = q8tc_single_pass_enabled();

    static std::atomic<bool> logged_q8{false};
    static std::atomic<bool> logged_q4{false};
    std::atomic<bool> & logged = (k->type == GGML_TYPE_Q4_0) ? logged_q4 : logged_q8;
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QSA-Q8-TC] Ampere INT8 TC (m16n8k32.s8) prefill indexer engaged (type=%s, n_batch=%lld, n_kv=%lld, rot=%d, single=%d, mrange=%d)\n",
            ggml_type_name(k->type), (long long) n_batch, (long long) n_kv, rotate ? 1 : 0, single_pass ? 1 : 0, mrange ? 1 : 0);
    }

    const dim3 grid((unsigned) n_kv_tiles, (unsigned) n_batch_tiles, (unsigned) n_stream);
    auto launch_type = [&](auto type_tag) {
        constexpr ggml_type TK = decltype(type_tag)::value;
        if (!rotate && !single_pass) {
            qsa_prefill_q8_tc_kernel<TK, false, false><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else if (rotate && !single_pass) {
            qsa_prefill_q8_tc_kernel<TK, true, false><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else if (!rotate && single_pass) {
            qsa_prefill_q8_tc_kernel<TK, false, true><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        } else {
            qsa_prefill_q8_tc_kernel<TK, true, true><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
        }
    };
    if (k->type == GGML_TYPE_Q8_0) {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        const ggml_type             eff_k_type,
        const char                * kp,
        const size_t                kstride,
        const size_t                kstream,
        const int32_t             * krows,
        const bool                  rows_skip_dead) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr || kp == nullptr) {
        return false;
    }
    if (eff_k_type != GGML_TYPE_Q8_0 && !(eff_k_type == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled())) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr ||
        q->data == nullptr || w->data == nullptr || m->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];

    if (n_embd != 128 || n_head != 4 || n_batch < 1 || n_batch > 8 || n_stream <= 0 || n_kv < 0) {
        return false;
    }
    if (krows == nullptr && (k->type != eff_k_type || k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != n_stream)) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }

    if (q->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
            (krows == nullptr && k->nb[0] != ggml_type_size(eff_k_type)) ||
            m->nb[0] != ggml_type_size(m->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((((uintptr_t) q->data | q->nb[1] | q->nb[2] | q->nb[3]) & 15u) != 0u ||
        (((uintptr_t) kp | kstride | kstream) & 3u) != 0u) {
        return false;
    }
    if (mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) != 0u)) {
        return false;
    }
    if (!mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 1u) != 0u)) {
        return false;
    }

    const int64_t n_kv_blocks = (n_kv + 63) / 64;
    if (n_kv_blocks <= 0 || n_kv_blocks > INT_MAX || n_stream > 65535) {
        return false;
    }

    const bool rotate      = (dst->op_params[0] & 1) != 0;
    const bool single_pass = q8tc_single_pass_enabled();

    if (eff_k_type == GGML_TYPE_Q8_0 && ggml_cuda_nano_qsa_decode_imma_try(
            ctx, dst, kp, kstride, kstream, krows, rows_skip_dead, rotate, single_pass)) {
        return true;
    }

    static std::atomic<bool> logged_q8{false};
    static std::atomic<bool> logged_q4{false};
    std::atomic<bool> & logged = (eff_k_type == GGML_TYPE_Q4_0) ? logged_q4 : logged_q8;
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QSA-Q8-TC] Streaming DP4A decode indexer engaged (type=%s, n_batch=%lld, n_kv=%lld, direct_gather=%d, rot=%d, single=%d, mrange=%d)\n",
            ggml_type_name(eff_k_type), (long long) n_batch, (long long) n_kv, krows != nullptr ? 1 : 0, rotate ? 1 : 0, single_pass ? 1 : 0, mrange ? 1 : 0);
    }

    const dim3 grid((unsigned) n_kv_blocks, 1, (unsigned) n_stream);
    const dim3 block(32, 8);

    auto launch = [&](auto type_tag, auto maxt_tag) {
        constexpr ggml_type TK = decltype(type_tag)::value;
        constexpr int MAXT     = decltype(maxt_tag)::value;
        if (!rotate && !single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, false, false><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else if (rotate && !single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, true, false><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else if (!rotate && single_pass) {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, false, true><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        } else {
            qsa_decode_q8_dp4a_kernel<TK, MAXT, true, true><<<grid, block, 0, ctx.stream()>>>(
                (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
                (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
                q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
                w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
        }
    };

    if (eff_k_type == GGML_TYPE_Q8_0) {
        if (n_batch <= 4) {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<int, 8>{});
        }
    } else {
        if (n_batch <= 4) {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}, std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}, std::integral_constant<int, 8>{});
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_qsa_q8_tc_supports_rot(const int device, const ggml_tensor * dst) {
    if (!ggml_cuda_qsa_q8_tc_enabled() || dst == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (!q || !k || !w || !m || dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] < 1 || q->ne[3] <= 0) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }
    const auto k_type_ok = [](const ggml_type t) {
        return t == GGML_TYPE_Q8_0 || (t == GGML_TYPE_Q4_0 && ggml_cuda_qsa_q4_tc_enabled());
    };
    const int64_t n_batch = q->ne[2];
    if (n_batch >= 8) {
        static const int exact_mode = [] {
            const char * v = std::getenv("GGML_CUDA_LID_EXACT");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        return ampere_mma_available(cc) && exact_mode != 2 && k_type_ok(k->type) &&
               ((k->nb[2] | k->nb[3]) & 3u) == 0u;
    }
    static const int lid_rows = [] {
        const char * v = std::getenv("GGML_CUDA_LID_ROWS");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    static const int lid_multi = [] {
        const char * v = std::getenv("GGML_CUDA_LID_MULTI");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (lid_rows != 1 || (lid_multi == 2 && n_batch > 1)) {
        return false;
    }
    if (k_type_ok(k->type)) {
        return ((k->nb[2] | k->nb[3]) & 3u) == 0u;
    }
    // Decode direct-gather: k is F32 RESHAPE(GET_ROWS(Q8_0 pool, cells)) and lid_gather skips GET_ROWS.
    static const bool lid_gather_on = [] {
        const char * e  = std::getenv("GGML_CUDA_LID_GATHER");
        const char * df = std::getenv("GGML_CUDA_DISABLE_FUSION");
        return (e == nullptr || std::atoi(e) != 0) && (df == nullptr || std::atoi(df) == 0);
    }();
    if (!lid_gather_on || k->type != GGML_TYPE_F32 || q->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * t = k;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0) {
            return false;
        }
        t = t->src[0];
    }
    return t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_Q8_0 &&
           (t->src[0]->nb[1] & 3u) == 0u;
}

bool ggml_cuda_qsa_wht128_rotate_supported(const int device, const ggml_tensor * dst) {
    if (dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    const int64_t n_head = dst->src[0]->ne[1];
    return GGML_CUDA_CC_IS_NVIDIA(cc) && dst->src[0]->type == GGML_TYPE_F32 && dst->src[0]->ne[0] == 128 &&
           (n_head == 4 || n_head == 16);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
