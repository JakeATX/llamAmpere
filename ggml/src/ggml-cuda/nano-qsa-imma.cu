// Ampere (sm_80+) INT8 Tensor-Core (m16n8k32.s8) decode QSA indexer for Q8_0 keys (n_embd=128, n_head=4, n_batch=1..4).
// Lever 5: GGML_CUDA_NANO_QSA_IMMA=1 (default OFF)
//   Replaces the scalar DP4A + 144-shuffle decode inner loop in qsa_decode_q8_dp4a_kernel with
//   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (M=16 = 4 tokens x 4 heads, N=8 keys, K=32 = 1 Q8_0 block).
//   Uses KPW=16 (2 sub-tiles of 8 keys per warp -> KPB=128 keys/CTA) to halve query quantization overhead
//   and eliminate compute/shuffle bottleneck on N=2..4 verify and N=1 draft.
//   Exact integer block-32 dot products matching qsa_prefill_q8_tc_kernel; vs stock DP4A decode, measured
//   healthy-case error on RTX 3090 is max_abs <= 0.00000381 (3.81e-6), NMSE ~7e-15 (ULP distance has no
//   small bound near ReLU zero cancellation). Non-finite K scales rescore the full 64-key sub-tile in exact
//   FP32, matching stock qsa_decode_q8_dp4a_kernel.

#include "nano-qsa-imma.cuh"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool nano_qsa_parse_env_on(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; val[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = val[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 ||
        std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return false;
    }
    if (std::strcmp(lo, "on") == 0 || std::strcmp(lo, "true") == 0 || std::strcmp(lo, "yes") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(val, &end, 10);
    return end != val && *end == '\0' && v != 0;
}

static bool nano_qsa_imma_enabled() {
    static const bool on = nano_qsa_parse_env_on(std::getenv("GGML_CUDA_NANO_QSA_IMMA"));
    return on;
}

static std::atomic<bool>     g_nano_qsa_imma_logged{false};
static std::atomic<bool>     g_nano_qsa_imma_atexit_reg{false};
static std::atomic<uint64_t> g_nano_qsa_imma_runs{0};
static std::atomic<uint64_t> g_nano_qsa_imma_gather_runs{0};
static std::atomic<uint64_t> g_nano_qsa_imma_mrange_runs{0};
static std::atomic<uint64_t> g_nano_qsa_imma_rot_runs{0};
static std::atomic<uint64_t> g_nano_qsa_imma_single_runs{0};

static void nano_qsa_imma_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t n = g_nano_qsa_imma_runs.load(std::memory_order_relaxed);
    if (n > 0) {
        std::fprintf(stderr,
            "[NANO-QSA-IMMA] runs=%llu (gather=%llu mrange=%llu rot=%llu single=%llu)\n",
            (unsigned long long) n,
            (unsigned long long) g_nano_qsa_imma_gather_runs.load(std::memory_order_relaxed),
            (unsigned long long) g_nano_qsa_imma_mrange_runs.load(std::memory_order_relaxed),
            (unsigned long long) g_nano_qsa_imma_rot_runs.load(std::memory_order_relaxed),
            (unsigned long long) g_nano_qsa_imma_single_runs.load(std::memory_order_relaxed));
        std::fflush(stderr);
    }
}

static void nano_qsa_imma_register_atexit() {
    if (!g_nano_qsa_imma_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nano_qsa_imma_log_stats);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

constexpr float NANO_QSA_INV_SQRT128 = 0.08838834764831844f;
constexpr float NANO_QSA_INV_254     = 1.0f / 254.0f;

static __device__ __forceinline__ float nano_qsa_add_mask(const float score, const float mask) {
    return mask == -INFINITY ? mask : score + mask;
}

static __device__ __forceinline__ uint32_t nano_qsa_pack_s8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t) (uint8_t) b0) |
           (((uint32_t) (uint8_t) b1) << 8) |
           (((uint32_t) (uint8_t) b2) << 16) |
           (((uint32_t) (uint8_t) b3) << 24);
}

// Bounded accumulator range: 1 Q8_0 block (K=32, |a|<=127, |b|<=127) => |d| <= 516,128 << 2^22.
// Pre-biasing the MMA C accumulator with IEEE-754 0x4B400000 (12,582,912.0f) makes
// __fsub_rn(__int_as_float(d), 12582912.0f) bit-exact to (float)d while replacing quarter-rate XU I2F with 1 FSUB.
static __device__ __forceinline__ void nano_qsa_mma_s8(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void nano_qsa_mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .s32 m;\n"
        "  mov.s32 m, 0x4B400000;\n"
        "  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {m, m, m, m};\n"
        "}\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void nano_qsa_wht128_warp(float4 & v, const int lane) {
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

    v.x *= NANO_QSA_INV_SQRT128;
    v.y *= NANO_QSA_INV_SQRT128;
    v.z *= NANO_QSA_INV_SQRT128;
    v.w *= NANO_QSA_INV_SQRT128;
}

template <bool SINGLE_PASS>
static __device__ __forceinline__ bool nano_qsa_quant_q_row_warp(
        const float4 v,
        const int    lane,
        uint32_t &   qhi_word,
        uint32_t &   qlo_word,
        float    &   dq_block) {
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
    qhi_word = nano_qsa_pack_s8x4(h0, h1, h2, h3);
    qlo_word = nano_qsa_pack_s8x4(l0, l1, l2, l3);
    return false;
}

static __device__ __forceinline__ void nano_qsa_fetch_q8_row_ldcs(
        const uint32_t * __restrict__ row_u32,
        const int                     lane,
        uint32_t &                    u,
        uint32_t &                    u_tail) {
    u_tail = 0u;
    u = __ldcs(row_u32 + lane);
    if (lane >= 30) {
        u_tail = __ldcs(row_u32 + lane + 2);
    }
}

static __device__ __forceinline__ bool nano_qsa_unpack_q8_row_warp(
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

// Warp-local exact FP32 fallback for 8 keys [start_kv, start_kv + 8) without CTA barriers or SMEM reuse.
template <bool ROTATE>
static __device__ __forceinline__ void nano_qsa_warp_nonfinite_fallback(
        const float   * __restrict__ Q,
        const char    * __restrict__ k_stream_base,
        const half    * __restrict__ M,
        float         * __restrict__ dst,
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
        const int                    lane,
        const int64_t                start_kv,
        const uint32_t               live_mask,
        const float                  s_w[16],
        const int                    s_range[4][2]) {
    constexpr int N_HEAD = 4;
    const int blk = lane >> 3;
    const int e0  = (lane & 7) * 4;

    for (int t = 0; t < (int) n_batch; ++t) {
        float * dst_row = (float *) ((char *) dst + (size_t) t * nb1 + (size_t) i_stream * nb3);
        if (!((live_mask >> t) & 1u)) {
            if (lane < 8) {
                const int64_t i_kv = start_kv + lane;
                if (i_kv < n_kv) {
                    dst_row[i_kv] = -INFINITY;
                }
            }
            continue;
        }
        float my_score = 0.0f;
        for (int h = 0; h < N_HEAD; ++h) {
            const float4 * q_ptr = (const float4 *) ((const char *) Q + (size_t) t * nbq2 + (size_t) h * nbq1 + (size_t) i_stream * nbq3);
            float4 qv = q_ptr[lane];
            if constexpr (ROTATE) {
                nano_qsa_wht128_warp(qv, lane);
            }
            const float wt = s_w[t * N_HEAD + h];
            for (int k = 0; k < 8; ++k) {
                const int64_t i_kv = start_kv + k;
                if (i_kv >= n_kv) {
                    continue;
                }
                const int64_t i_row = K_rows != nullptr ? (int64_t) __ldg(K_rows + i_kv) : i_kv;
                const block_q8_0 * kb = (const block_q8_0 *) (k_stream_base + (size_t) i_row * nbk2) + blk;
                const float dk = __half2float(kb->d);
                float dot = dk * ((float) kb->qs[e0 + 0] * qv.x +
                                  (float) kb->qs[e0 + 1] * qv.y +
                                  (float) kb->qs[e0 + 2] * qv.z +
                                  (float) kb->qs[e0 + 3] * qv.w);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                if (lane == k) {
                    my_score += fmaxf(dot, 0.0f) * wt;
                }
            }
        }
        if (lane < 8) {
            const int64_t i_kv = start_kv + lane;
            if (i_kv < n_kv) {
                float m_val;
                if (mrange) {
                    m_val = (i_kv >= s_range[t][0] && i_kv < s_range[t][1]) ? 0.0f : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + (size_t) t * nbm1 + (size_t) (i_stream % nem3) * nbm3);
                    m_val = __half2float(m_base[i_kv]);
                }
                dst_row[i_kv] = nano_qsa_add_mask(my_score, m_val);
            }
        }
    }
}

template <bool ROTATE, bool SINGLE_PASS>
static __global__ void __launch_bounds__(256, 3) k_nano_qsa_decode_imma(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SUB_TILES = 2;
    constexpr int KPB       = 8 * 8 * SUB_TILES; // 128 keys/CTA

    const int     i_stream       = (int) blockIdx.z;
    const int     i_warp         = (int) threadIdx.y;
    const int     lane           = (int) threadIdx.x;
    const int     tid            = i_warp * 32 + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * KPB;

    __shared__ int s_live_mask;
    __shared__ int s_range[4][2];
    if (mrange && i_warp == 0) {
        bool live_t = false;
        if (lane < (int) n_batch) {
            const int * r = (const int *) ((const char *) M + (size_t) lane * nbm1 + (size_t) (i_stream % nem3) * nbm3);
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
                    for (int t = 0; t < (int) n_batch; ++t) {
                        ((float *) ((char *) dst + (size_t) t * nb1 + (size_t) i_stream * nb3))[i_kv] = -INFINITY;
                    }
                }
            }
            return;
        }
    }
    const uint32_t live_mask = (mrange && skip_dead) ? (uint32_t) s_live_mask : ((1u << (int) n_batch) - 1u);

    __shared__ __align__(16) uint32_t s_qhi[16][36];
    __shared__ __align__(16) uint32_t s_qlo[SINGLE_PASS ? 1 : 16][SINGLE_PASS ? 1 : 36];
    __shared__ float    s_dq[16][4];
    __shared__ float    s_w[16];
    __shared__ __align__(16) uint32_t s_k[8][8][36];
    __shared__ float    s_kd[8][8][4];

    // Quantize all 16 (t, h) query rows across 8 warps (2 iters/warp).
    bool q_nonfinite = false;
    for (int qr = i_warp; qr < 16; qr += 8) {
        const int t = qr >> 2;
        const int h = qr & 3;
        if (t < (int) n_batch && ((live_mask >> t) & 1u)) {
            const float4 * q_ptr = (const float4 *) ((const char *) Q + (size_t) t * nbq2 + (size_t) h * nbq1 + (size_t) i_stream * nbq3);
            float4 qv = q_ptr[lane];
            if constexpr (ROTATE) {
                nano_qsa_wht128_warp(qv, lane);
            }
            uint32_t qhi_w, qlo_w;
            float    dq_b;
            q_nonfinite |= nano_qsa_quant_q_row_warp<SINGLE_PASS>(qv, lane, qhi_w, qlo_w, dq_b);
            s_qhi[qr][lane] = qhi_w;
            if constexpr (!SINGLE_PASS) {
                s_qlo[qr][lane] = qlo_w;
            }
            if ((lane & 7) == 0) {
                s_dq[qr][lane >> 3] = dq_b;
            }
            if (lane == 0) {
                s_w[qr] = ((const float *) ((const char *) W + (size_t) t * nbw1 + (size_t) i_stream * nbw3))[h];
            }
        } else {
            s_qhi[qr][lane] = 0u;
            if constexpr (!SINGLE_PASS) {
                s_qlo[qr][lane] = 0u;
            }
            if ((lane & 7) == 0) {
                s_dq[qr][lane >> 3] = 0.0f;
            }
            if (lane == 0) {
                s_w[qr] = 0.0f;
            }
        }
    }

    const bool any_q_nonfinite = (__syncthreads_or(q_nonfinite) != 0);
    const char * k_stream_base = K + (size_t) i_stream * nbk3;

    if (any_q_nonfinite) {
        for (int sub = 0; sub < SUB_TILES; ++sub) {
            const int64_t start_kv = start_kv_block + (int64_t) sub * 64 + (int64_t) i_warp * 8;
            if (start_kv < n_kv) {
                nano_qsa_warp_nonfinite_fallback<ROTATE>(
                    Q, k_stream_base, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2,
                    nbm1, nbm3, nem3, mrange, K_rows, i_stream, lane, start_kv, live_mask, s_w, s_range);
            }
        }
        return;
    }

    const int g     = lane >> 2; // 0..7
    const int c     = lane & 3;  // 0..3
    const int row0  = g;         // tokens 0,1 (t = g >> 2, h = g & 3)
    const int row1  = g + 8;     // tokens 2,3 (t = 2 + (g >> 2), h = g & 3)
    const float w0  = s_w[row0];
    const float w1  = s_w[row1];
    const int t0    = row0 >> 2; // 0 or 1
    const int t1    = row1 >> 2; // 2 or 3
    const bool is_h0 = ((g & 3) == 0);

    // Preload A-fragment weights for the 4 Q8_0 blocks if register budget allows; reading from SMEM
    // is broadcast/conflict-free and keeps register count low for 4-6 CTAs/SM occupancy.
#pragma unroll
    for (int sub = 0; sub < SUB_TILES; ++sub) {
        const int64_t start_kv_sub = start_kv_block + (int64_t) sub * 64;
        if (start_kv_sub >= n_kv) {
            break;
        }
        const int64_t start_kv = start_kv_sub + (int64_t) i_warp * 8;

        // Stream 8 Q8_0 keys via __ldcs in two 4-key MLP batches into warp-private SMEM.
        bool k_nonfinite = false;
        if (start_kv < n_kv) {
#pragma unroll
            for (int k0 = 0; k0 < 8; k0 += 4) {
                uint32_t ku[4], ku_tail[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int64_t i_kv = start_kv + k0 + u;
                    if (i_kv < n_kv) {
                        const int64_t    i_row   = K_rows != nullptr ? (int64_t) __ldg(K_rows + i_kv) : i_kv;
                        const uint32_t * row_u32 = (const uint32_t *) (k_stream_base + (size_t) i_row * nbk2);
                        nano_qsa_fetch_q8_row_ldcs(row_u32, lane, ku[u], ku_tail[u]);
                    } else {
                        ku[u] = 0u;
                        ku_tail[u] = 0u;
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int64_t i_kv = start_kv + k0 + u;
                    uint32_t kw = 0u;
                    float    kd = 0.0f;
                    if (i_kv < n_kv) {
                        k_nonfinite |= nano_qsa_unpack_q8_row_warp(ku[u], ku_tail[u], lane, kw, kd);
                    }
                    s_k[i_warp][k0 + u][lane] = kw;
                    if ((lane & 7) == 0) {
                        s_kd[i_warp][k0 + u][lane >> 3] = kd;
                    }
                }
            }
        }

        // Match stock qsa_decode_q8_dp4a_kernel: any non-finite key scale rescales the entire 64-key sub-tile in exact FP32.
        if (__syncthreads_or(k_nonfinite) != 0) {
            if (start_kv < n_kv) {
                nano_qsa_warp_nonfinite_fallback<ROTATE>(
                    Q, k_stream_base, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2,
                    nbm1, nbm3, nem3, mrange, K_rows, i_stream, lane, start_kv, live_mask, s_w, s_range);
            }
            continue;
        }
        if (start_kv >= n_kv) {
            continue;
        }

        // Exact block-32 m16n8k32.s8 Tensor-Core accumulation across all 4 Q8_0 blocks.
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int boff = b * 8;
            uint32_t ah[4] = {
                s_qhi[row0][boff + c],
                s_qhi[row1][boff + c],
                s_qhi[row0][boff + c + 4],
                s_qhi[row1][boff + c + 4]
            };
            const uint32_t kb0 = s_k[i_warp][g][boff + c];
            const uint32_t kb1 = s_k[i_warp][g][boff + c + 4];
            const float dq0 = s_dq[row0][b];
            const float dq1 = s_dq[row1][b];
            const float dk0 = s_kd[i_warp][2 * c + 0][b];
            const float dk1 = s_kd[i_warp][2 * c + 1][b];

            int dh[4];
            if constexpr (ROTATE || SINGLE_PASS) {
                nano_qsa_mma_s8_magic(dh, ah, kb0, kb1);
            } else {
                nano_qsa_mma_s8(dh, ah, kb0, kb1);
            }
            if constexpr (!SINGLE_PASS) {
                uint32_t al[4] = {
                    s_qlo[row0][boff + c],
                    s_qlo[row1][boff + c],
                    s_qlo[row0][boff + c + 4],
                    s_qlo[row1][boff + c + 4]
                };
                int dl[4];
                if constexpr (ROTATE) {
                    nano_qsa_mma_s8_magic(dl, al, kb0, kb1);
                    const float d0 = __fmaf_rn(NANO_QSA_INV_254, __fsub_rn(__int_as_float(dl[0]), 12582912.0f), __fsub_rn(__int_as_float(dh[0]), 12582912.0f));
                    const float d1 = __fmaf_rn(NANO_QSA_INV_254, __fsub_rn(__int_as_float(dl[1]), 12582912.0f), __fsub_rn(__int_as_float(dh[1]), 12582912.0f));
                    const float d2 = __fmaf_rn(NANO_QSA_INV_254, __fsub_rn(__int_as_float(dl[2]), 12582912.0f), __fsub_rn(__int_as_float(dh[2]), 12582912.0f));
                    const float d3 = __fmaf_rn(NANO_QSA_INV_254, __fsub_rn(__int_as_float(dl[3]), 12582912.0f), __fsub_rn(__int_as_float(dh[3]), 12582912.0f));
                    acc0 = fmaf(d0 * dq0, dk0, acc0);
                    acc1 = fmaf(d1 * dq0, dk1, acc1);
                    acc2 = fmaf(d2 * dq1, dk0, acc2);
                    acc3 = fmaf(d3 * dq1, dk1, acc3);
                } else {
                    nano_qsa_mma_s8(dl, al, kb0, kb1);
                    const float d0 = (float) dh[0] + NANO_QSA_INV_254 * (float) dl[0];
                    const float d1 = (float) dh[1] + NANO_QSA_INV_254 * (float) dl[1];
                    const float d2 = (float) dh[2] + NANO_QSA_INV_254 * (float) dl[2];
                    const float d3 = (float) dh[3] + NANO_QSA_INV_254 * (float) dl[3];
                    acc0 = fmaf(d0 * dq0, dk0, acc0);
                    acc1 = fmaf(d1 * dq0, dk1, acc1);
                    acc2 = fmaf(d2 * dq1, dk0, acc2);
                    acc3 = fmaf(d3 * dq1, dk1, acc3);
                }
            } else {
                acc0 = fmaf(__fsub_rn(__int_as_float(dh[0]), 12582912.0f) * dq0, dk0, acc0);
                acc1 = fmaf(__fsub_rn(__int_as_float(dh[1]), 12582912.0f) * dq0, dk1, acc1);
                acc2 = fmaf(__fsub_rn(__int_as_float(dh[2]), 12582912.0f) * dq1, dk0, acc2);
                acc3 = fmaf(__fsub_rn(__int_as_float(dh[3]), 12582912.0f) * dq1, dk1, acc3);
            }
        }

        // ReLU + per-head weight + exact h = 0,1,2,3 sequential reduction onto (g & 3) == 0 lanes.
        float r0 = (acc0 > 0.0f ? acc0 : 0.0f) * w0;
        float r1 = (acc1 > 0.0f ? acc1 : 0.0f) * w0;
        float r2 = (acc2 > 0.0f ? acc2 : 0.0f) * w1;
        float r3 = (acc3 > 0.0f ? acc3 : 0.0f) * w1;

        auto reduce_4h = [](float v) -> float {
            const float v1 = __shfl_down_sync(0xffffffffu, v, 4);
            const float v2 = __shfl_down_sync(0xffffffffu, v, 8);
            const float v3 = __shfl_down_sync(0xffffffffu, v, 12);
            return ((v + v1) + v2) + v3;
        };

        const float s0 = reduce_4h(r0);
        const float s1 = reduce_4h(r1);
        const float s2 = reduce_4h(r2);
        const float s3 = reduce_4h(r3);

        if (is_h0) {
            const int64_t kv0 = start_kv + 2 * c;
            const int64_t kv1 = kv0 + 1;

            auto emit_token = [&](const int tok, const float sc0, const float sc1) {
                if (tok >= (int) n_batch) {
                    return;
                }
                float * dst_row = (float *) ((char *) dst + (size_t) tok * nb1 + (size_t) i_stream * nb3);
                if (!((live_mask >> tok) & 1u)) {
                    if (kv0 < n_kv) { dst_row[kv0] = -INFINITY; }
                    if (kv1 < n_kv) { dst_row[kv1] = -INFINITY; }
                    return;
                }
                if (mrange) {
                    const int lo = s_range[tok][0];
                    const int hi = s_range[tok][1];
                    if (kv0 < n_kv) {
                        dst_row[kv0] = (kv0 >= lo && kv0 < hi) ? sc0 : -INFINITY;
                    }
                    if (kv1 < n_kv) {
                        dst_row[kv1] = (kv1 >= lo && kv1 < hi) ? sc1 : -INFINITY;
                    }
                } else {
                    const half * m_base = (const half *) ((const char *) M + (size_t) tok * nbm1 + (size_t) (i_stream % nem3) * nbm3);
                    if (kv0 < n_kv) {
                        dst_row[kv0] = nano_qsa_add_mask(sc0, __half2float(m_base[kv0]));
                    }
                    if (kv1 < n_kv) {
                        dst_row[kv1] = nano_qsa_add_mask(sc1, __half2float(m_base[kv1]));
                    }
                }
            };

            emit_token(t0, s0, s1);
            emit_token(t1, s2, s3);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3,
                     nbw1, nbw3, nbm1, nbm3, nem3, mrange, skip_dead, K_rows);
    NO_DEVICE_CODE;
#endif
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_qsa_decode_imma_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               dst,
        const char *                kp,
        size_t                      kstride,
        size_t                      kstream,
        const int32_t *             krows,
        bool                        rows_skip_dead,
        bool                        rotate,
        bool                        single_pass) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst, kp, kstride, kstream, krows, rows_skip_dead, rotate, single_pass);
    return false;
#else
    if (!nano_qsa_imma_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];
    if (n_batch < 1 || n_batch > 4 || n_kv <= 0 || n_stream <= 0 || n_stream > 65535) {
        return false;
    }

    const bool mrange = (m->type == GGML_TYPE_I32);
    const int64_t n_kv_blocks = (n_kv + 127) / 128;
    if (n_kv_blocks <= 0 || n_kv_blocks > INT_MAX) {
        return false;
    }

    if (!g_nano_qsa_imma_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-QSA-IMMA] engaged device=%d n_batch=%lld n_kv=%lld rot=%d single=%d mrange=%d direct_gather=%d\n",
                ctx.device, (long long) n_batch, (long long) n_kv,
                rotate ? 1 : 0, single_pass ? 1 : 0, mrange ? 1 : 0, krows != nullptr ? 1 : 0);
    }
    nano_qsa_imma_register_atexit();
    g_nano_qsa_imma_runs.fetch_add(1, std::memory_order_relaxed);
    if (krows != nullptr) {
        g_nano_qsa_imma_gather_runs.fetch_add(1, std::memory_order_relaxed);
    }
    if (mrange) {
        g_nano_qsa_imma_mrange_runs.fetch_add(1, std::memory_order_relaxed);
    }
    if (rotate) {
        g_nano_qsa_imma_rot_runs.fetch_add(1, std::memory_order_relaxed);
    }
    if (single_pass) {
        g_nano_qsa_imma_single_runs.fetch_add(1, std::memory_order_relaxed);
    }

    const dim3 grid((unsigned) n_kv_blocks, 1, (unsigned) n_stream);
    const dim3 block(32, 8);

    if (!rotate && !single_pass) {
        k_nano_qsa_decode_imma<false, false><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
    } else if (rotate && !single_pass) {
        k_nano_qsa_decode_imma<true, false><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
    } else if (!rotate && single_pass) {
        k_nano_qsa_decode_imma<false, true><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
    } else {
        k_nano_qsa_decode_imma<true, true><<<grid, block, 0, ctx.stream()>>>(
            (const float *) q->data, kp, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], kstride, kstream,
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange, rows_skip_dead, krows);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
