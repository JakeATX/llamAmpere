// =================================================================================================
// Ampere+ CUDA Encoder for GGML_TYPE_AIT5V_U2_512 (type 132, 5.03125 bpw) and
// GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw), 16x512 slabs
//   - Midpoint-rolled 2-pass tail-biting beam Viterbi (L=32, V=4, k_c=8, f_bits in {2,3}, r512=128 steps)
//   - Fits strictly inside <= 48 KiB static SMEM (zero opt-in SMEM, 0 B stack/spills)
//   - Per-device persistent scratch cache (cudaGetDevice()-keyed, safe for multi-GPU --gpus auto)
//   - Dynamic SM & VRAM wave sizing across sm_80/sm_86/sm_89/sm_120 (zero hardcoded SM counts)
//   - GPU H256 rotation + finite check, GPU initial scale, cublasSgemm LDLQ + cached U_panels,
//     multi-block parallel launch when !do_ldlq, GPU fine-code refit & slab packer
//   - Kill switch: AMP_AIT5V_LEGACY_ENC=1 (default 0) restores legacy path exactly
// =================================================================================================

#include "ait5v_encode.h"
#include "ggml-ai4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef GGML_USE_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ait5v_enc_gpu {

static constexpr int ENC_NT       = 256;
static constexpr int ENC_MAX_K    = 1024;
static constexpr int ENC_MAX_CAND = 2048; // power-of-2 bitonic sort strictly inside <= 48 KiB SMEM!
static constexpr int ENC_NSTEPS   = AIT5V_STEPS_PER_BLOCK; // 128

static bool use_legacy_enc() {
    const char * e = std::getenv("AMP_AIT5V_LEGACY_ENC");
    return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0);
}

static bool use_legacy_beam() {
    const char * e = std::getenv("AMP_AIT5V_LEGACY_BEAM");
    return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0);
}

static bool use_prebeam_sink() {
    const char * e = std::getenv("AMP_AIT5V_PREBEAM_SINK");
    return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0));
}

static int prebeam_sink_iters() {
    const char * e = std::getenv("AMP_AIT5V_PREBEAM_ITERS");
    if (!e || e[0] == '\0') return 2;
    const int v = std::atoi(e);
    return (v < 1) ? 1 : ((v > 4) ? 4 : v);
}

static void ait5v_unpack_q_cur(const uint32_t * cw, const uint32_t * fw, uint16_t dh, int f_bits, float * q_out) {
    const float sc = ai4_fp16_to_fp32(dh);
    const int centre_i = (f_bits == 2) ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
    const int step_delta = (f_bits == 2) ? AIT4V_DELTA : AIT5V_DELTA;
    const int grp_words = (f_bits == 2) ? 2 : 3;
    for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
        const uint32_t cword = ait5v_coarse_u32(ait5v_get_state(cw, s), s & 3);
        const int g = s >> 3;
        const int m = s & 7;
        const int f_hi = (m >> 2) & 1;
        const int sh = 2 * (m & 3);
        const uint32_t f_p01 = fw[g * grp_words + f_hi] >> sh;
        const uint32_t f_p2  = (f_bits == 3) ? (fw[g * grp_words + 2] >> m) : 0u;
        for (int e = 0; e < 4; ++e) {
            const int idx = 4 * s + e;
            const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255) - centre_i;
            const int fj = (int) ((f_p01 >> (8 * e)) & 3u) | ((f_bits == 3) ? (((int) ((f_p2 >> (8 * e)) & 1u)) << 2) : 0);
            q_out[idx] = (float) (base + fj * step_delta) * sc;
        }
    }
}

static double ait5v_weighted_err_f64(const float * q, const float * y_orig, const double * metric) {
    double r[AIT5V_BLOCK_K];
    for (int i = 0; i < AIT5V_BLOCK_K; ++i) r[i] = (double) q[i] - (double) y_orig[i];
    if (!metric) {
        double s = 0.0;
        for (int i = 0; i < AIT5V_BLOCK_K; ++i) s += r[i] * r[i];
        return s;
    }
    double tot = 0.0;
    for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
        const double * row = metric + (size_t) i * AIT5V_BLOCK_K;
        double acc = 0.0;
        for (int j = 0; j < AIT5V_BLOCK_K; ++j) acc += row[j] * r[j];
        tot += r[i] * acc;
    }
    return tot;
}

// F_BITS = 3 -> AIT5V_U2_512, F_BITS = 2 -> AIT4V_U2_512 (same coarse ring, sc = 3)
template <int F_BITS>
static constexpr __host__ __device__ int enc_n_fine() {
    static_assert(F_BITS == 2 || F_BITS == 3, "F_BITS in {2,3}");
    return 1 << F_BITS;
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_delta() {
    return F_BITS == 2 ? AIT4V_DELTA : AIT5V_DELTA;
}

template <int F_BITS>
static constexpr __host__ __device__ float enc_centre() {
    return F_BITS == 2 ? AIT4V_CENTRE : AIT5V_CENTRE;
}

template <int F_BITS>
static constexpr __host__ __device__ float enc_def_unit() {
    return F_BITS == 2 ? AIT4V_DEFAULT_UNIT : AIT5V_DEFAULT_UNIT;
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_fw_words() {
    return F_BITS == 2 ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS; // 32 or 48
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_blk_bytes() {
    return F_BITS == 2 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES; // 4128 or 5152
}

__constant__ static const uint32_t d_k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
__constant__ static const uint32_t d_k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };
__constant__ static const uint32_t d_ai4_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static __device__ __forceinline__ int dev_sign_neg(int i) {
    return (int) ((d_ai4_sign_bits[i >> 5] >> (i & 31)) & 1u);
}

static __device__ __forceinline__ uint32_t dev_coarse_ih4(uint32_t s, int ph) {
    const uint32_t a  = s * d_k0[ph & 3];
    const uint32_t b  = s * d_k1[ph & 3];
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

static __device__ __forceinline__ uint16_t dev_f32_to_f16_rne(float f) {
    const uint32_t x    = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const uint32_t shift    = (uint32_t) (14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t m        = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | m);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const bool round_up = (mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && ((mant >> 13) & 1u));
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if (round_up) ++h;
    return (uint16_t) h;
}

static __device__ __forceinline__ float dev_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            int e = -1;
            do { ++e; mant <<= 1; } while ((mant & 0x400u) == 0u);
            mant &= 0x3FFu;
            x = sign | ((uint32_t) (127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    return __uint_as_float(x);
}

static __device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t dev_get_state_u8(const uint8_t * sb, int step) {
    const uint32_t b3 = (uint32_t) sb[(step - 3) & 127];
    const uint32_t b2 = (uint32_t) sb[(step - 2) & 127];
    const uint32_t b1 = (uint32_t) sb[(step - 1) & 127];
    const uint32_t b0 = (uint32_t) sb[step & 127];
    return (b3 << 24) | (b2 << 16) | (b1 << 8) | b0;
}

static __device__ __forceinline__ void bitonic_sort_u64(uint64_t * keys, int n, uint32_t * tags = nullptr) {
    int p = 1;
    while (p < n) p <<= 1;
    const int tid = threadIdx.x;
    for (int i = n + tid; i < p; i += ENC_NT) {
        keys[i] = ~0ull;
        if (tags) tags[i] = 0;
    }
    __syncthreads();
    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += ENC_NT) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a = keys[i];
                    const uint64_t b = keys[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        keys[i]   = b;
                        keys[ixj] = a;
                        if (tags) {
                            const uint32_t tmp = tags[i];
                            tags[i] = tags[ixj];
                            tags[ixj] = tmp;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ uint32_t transition_state(const uint32_t * suffix, uint32_t tag) {
    return (suffix[tag >> 8] << 8) | (tag & 255u);
}

// Warp-cooperative bitonic sort for (uint64_t key, uint32_t tag):
// Fuses j <= 16 butterfly stages into zero-SMEM, zero-barrier register __shfl_xor_sync swaps.
// Cuts CTA barriers on p=2048 from 66 -> 28, p=1024 from 55 -> 21, p=512 from 45 -> 15, p=256 from 36 -> 10.
static __device__ __forceinline__ void bitonic_sort_u64_fast(uint64_t * keys, int n, uint32_t * tags) {
    int p = 1;
    while (p < n) p <<= 1;
    const int tid = threadIdx.x;
    for (int i = n + tid; i < p; i += ENC_NT) {
        keys[i] = ~0ull;
        tags[i] = 0u;
    }
    __syncthreads();

    if (p < 32) {
        for (int k = 2; k <= p; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < p) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint64_t a = keys[tid];
                        const uint64_t b = keys[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((asc && a > b) || (!asc && a < b)) {
                            keys[tid] = b;
                            keys[ixj] = a;
                            const uint32_t tmp = tags[tid];
                            tags[tid] = tags[ixj];
                            tags[ixj] = tmp;
                        }
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    // Fuse k = 2, 4, 8, 16, 32 entirely in registers via warp shuffles (0 CTA barriers!).
    // For p >= 32 (multiple of 32) and ENC_NT = 256 (8 warps), every warp is uniform on (i < p).
    for (int i = tid; i < p; i += ENC_NT) {
        uint64_t a = keys[i];
        uint32_t t = tags[i];
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = ((i & k) == 0);
            for (int j = k >> 1; j > 0; j >>= 1) {
                const uint32_t o_lo = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) a, j);
                const uint32_t o_hi = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) (a >> 32), j);
                const uint64_t b = ((uint64_t) o_hi << 32) | (uint64_t) o_lo;
                const uint32_t ot = __shfl_xor_sync(0xFFFFFFFFu, t, j);
                const bool hi = (i & j) != 0;
                const bool sw = hi ? (asc ? (a < b) : (a > b)) : (asc ? (a > b) : (a < b));
                if (sw) { a = b; t = ot; }
            }
        }
        keys[i] = a;
        tags[i] = t;
    }
    __syncthreads();

    for (int k = 64; k <= p; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int i = tid; i < p; i += ENC_NT) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a = keys[i];
                    const uint64_t b = keys[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        keys[i]   = b;
                        keys[ixj] = a;
                        const uint32_t tmp = tags[i];
                        tags[i]   = tags[ixj];
                        tags[ixj] = tmp;
                    }
                }
            }
            __syncthreads();
        }
        for (int i = tid; i < p; i += ENC_NT) {
            uint64_t a = keys[i];
            uint32_t t = tags[i];
            const bool asc = ((i & k) == 0);
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const uint32_t o_lo = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) a, j);
                const uint32_t o_hi = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) (a >> 32), j);
                const uint64_t b = ((uint64_t) o_hi << 32) | (uint64_t) o_lo;
                const uint32_t ot = __shfl_xor_sync(0xFFFFFFFFu, t, j);
                const bool hi = (i & j) != 0;
                const bool sw = hi ? (asc ? (a < b) : (a > b)) : (asc ? (a > b) : (a < b));
                if (sw) { a = b; t = ot; }
            }
            keys[i] = a;
            tags[i] = t;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ int lower_bound_u64(const uint64_t * arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// In-place exact H256 rotation + optional pis_inv scaling + finiteness check.
// 1 warp (32 lanes) handles one 256-element block (8 elements/lane: idx = lane + 32*e).
// Bit-identical to ai4_v3_rotate_matrix_cpu(..., rb=256, pis_inv).
static __global__ void k_ait5v_rotate_h256(
        float       * __restrict__ W,
        const float * __restrict__ pis_inv, // [K] or nullptr
        int64_t n_blocks256,
        int64_t blocks_per_row,
        int     * __restrict__ err_flag) {
    const int64_t g_warp = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g_warp >= n_blocks256) return;
    const int lane = threadIdx.x & 31;
    const int64_t col_blk = g_warp % blocks_per_row;
    const int64_t col0 = col_blk * 256;
    float * base = W + g_warp * 256;

    float v[8];
    bool bad = false;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int j = lane + 32 * e;
        float x = base[j];
        if (pis_inv) x *= pis_inv[col0 + j];
        if (!isfinite(x)) bad = true;
        v[e] = dev_sign_neg(j) ? -x : x;
    }

    // FWHT stages h = 1, 2, 4, 8, 16 via warp shuffle (exact IEEE a+b / a-b order)
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const bool hi = (lane & h) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[e], h);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
    }
    // FWHT stage h = 32
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
        const float a = v[e], b = v[e + 1];
        v[e]     = a + b;
        v[e + 1] = a - b;
    }
    // FWHT stage h = 64
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    // FWHT stage h = 128
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i]     = a + b;
        v[i + 4] = a - b;
    }

    constexpr float norm = 1.0f / 16.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float y = v[e] * norm;
        if (!isfinite(y)) bad = true;
        base[lane + 32 * e] = y;
    }
    if (__any_sync(0xFFFFFFFFu, bad) && lane == 0) {
        atomicOr(err_flag, 1);
    }
}

// GPU initial weighted RMS scale (1 warp per row, FP64 reduction, exact FP16 RNE + subnormal parity).
static __global__ void k_ait5v_initial_scale(
        const float * __restrict__ Y_rows,   // [B, 512]
        const float * __restrict__ col_w,    // [512] (n_blk==0) or [n_blk*512] (n_blk>0) or nullptr
        int B, int n_blk, int64_t work_off,
        float default_unit,
        float * __restrict__ d_scales,       // [B]
        int   * __restrict__ err_flag) {
    const int b = (int) (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (b >= B) return;
    const int lane = threadIdx.x & 31;
    const float * y = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const float * cw = nullptr;
    if (col_w) {
        const int bi = (n_blk > 0) ? (int) ((work_off + b) % n_blk) : 0;
        cw = col_w + (size_t) bi * AIT5V_BLOCK_K;
    }
    double ssq = 0.0;
    double w_sum = 0.0;
#pragma unroll
    for (int k = 0; k < AIT5V_BLOCK_K / 32; ++k) {
        const int i = lane + k * 32;
        const double yi = (double) y[i];
        const double wi = cw ? (double) cw[i] : 1.0;
        ssq   += wi * yi * yi;
        w_sum += wi;
    }
    ssq   = warp_sum_f64(ssq);
    w_sum = warp_sum_f64(w_sum);
    if (lane == 0) {
        const double rms = sqrt(ssq / w_sum);
        if (!isfinite(rms) || rms * (double) default_unit > 65504.0) {
            d_scales[b] = -1.0f;
            atomicOr(err_flag, 1);
        } else if (rms <= 1e-12) {
            d_scales[b] = 0.0f;
        } else {
            uint16_t bits = dev_f32_to_f16_rne((float) (rms * (double) default_unit));
            if (bits == 0u) bits = 1u;
            d_scales[b] = dev_f16_to_f32(bits);
        }
    }
}

// Single midpoint-rolled beam Viterbi pass per CTA (1 CTA = 1 row of 512 rotated weights).
// Uses strictly <= 44 KiB static SMEM (0 B stack frame, 0 B spills!).
// When n_blk > 0, each CTA selects its own block's column weights col_w + ((blockIdx.x + work_off) % n_blk) * 512.
template <int F_BITS>
static __global__ void __launch_bounds__(ENC_NT, 2) k_aitv_enc_beam_pass(
        const float    * __restrict__ Y_rows,   // [B, 512]
        const float    * __restrict__ col_w,    // [512] (n_blk==0) or [n_blk*512] (n_blk>0) or nullptr
        const float    * __restrict__ d_scales, // [B]
        const uint32_t * __restrict__ start_g,  // [B] or nullptr (0)
        const uint32_t * __restrict__ end_g,    // [B] or nullptr (unconstrained)
        int B, int K_beam, int roll_steps,
        int n_blk, int64_t work_off,
        const uint8_t * __restrict__ dead_row_flags, // [M] or nullptr
        int64_t r0, bool skip_dead_multistart,
        uint32_t * __restrict__ g_cost_all,     // [B * K_beam * 256]
        uint32_t * __restrict__ g_tag_all,      // [B * K_beam * 256]
        uint32_t * __restrict__ hist_s_all,     // [B * 128 * K_beam]
        uint16_t * __restrict__ hist_p_all,     // [B * 128 * K_beam]
        uint32_t * __restrict__ mid_g_out,      // [B] (nullable, Pass 1)
        uint8_t  * __restrict__ syms_out,       // [B * 128] (nullable, Pass 2)
        float    * __restrict__ cost_out) {     // [B] (nullable)
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    // Static shared memory stays strictly below 48 KiB.
    __shared__ uint64_t s_keys[ENC_MAX_CAND];     // 16,384 B
    __shared__ uint32_t s_cand_u[ENC_MAX_CAND];   //  8,192 B
    __shared__ uint32_t s_cand_tag[ENC_MAX_CAND]; //  8,192 B
    __shared__ uint32_t s_bG[ENC_MAX_K];          //  4,096 B
    __shared__ float    s_bM[ENC_MAX_K];          //  4,096 B
    __shared__ float    s_tab[4][64];             //  1,024 B
    __shared__ uint32_t s_hist[256];              //  1,024 B
    __shared__ uint32_t s_red[ENC_NT];            //  1,024 B
    __shared__ uint32_t s_meta[16];               //     64 B

    const float * xb = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const float * cw_b = nullptr;
    if (col_w) {
        const int bi = (n_blk > 0) ? (int) ((work_off + b) % n_blk) : 0;
        cw_b = col_w + (size_t) bi * AIT5V_BLOCK_K;
    }
    const float d_sc = d_scales[b];
    if (!(d_sc > 0.0f)) {
        if (tid == 0) {
            if (mid_g_out) mid_g_out[b] = 0u;
            if (cost_out)  cost_out[b]  = 0.0f;
        }
        if (syms_out && tid < ENC_NSTEPS) syms_out[(size_t) b * ENC_NSTEPS + tid] = 0u;
        return;
    }

    // Match ait5v_encode_cpu.cpp dead-row fast path: uniform weight, beam<=16, starts=1.
    const int K_stride = K_beam;
    if (dead_row_flags) {
        const int64_t r_idx = (n_blk > 0) ? ((work_off + b) / n_blk) : (r0 + b);
        if (dead_row_flags[r_idx] != 0u) {
            if (skip_dead_multistart) {
                if (tid == 0) {
                    if (mid_g_out) mid_g_out[b] = 0u;
                    if (cost_out)  cost_out[b]  = 1e30f;
                }
                return;
            }
            cw_b = nullptr;
            if (K_beam > 16) K_beam = 16;
        }
    }

    const size_t max_tr = (size_t) K_stride * 256u;
    uint32_t * g_cost = g_cost_all + (size_t) b * max_tr;
    uint32_t * g_tag  = g_tag_all  + (size_t) b * max_tr;
    uint32_t * hist_s = hist_s_all + (size_t) b * ENC_NSTEPS * (size_t) K_stride;
    uint16_t * hist_p = hist_p_all + (size_t) b * ENC_NSTEPS * (size_t) K_stride;

    const uint32_t g0 = start_g ? (start_g[b] & 0x00FFFFFFu) : 0u;
    const bool has_end = (end_g != nullptr);
    const uint32_t ge = has_end ? (end_g[b] & 0x00FFFFFFu) : 0u;

    if (tid == 0) {
        s_bG[0]   = g0;
        s_bM[0]   = 0.0f;
        s_meta[0] = 1u; // Kcur
    }
    __syncthreads();

    for (int t = 0; t < ENC_NSTEPS; ++t) {
        const int tx = (t + roll_steps) & 127;
        const int ph = tx & 3;

        // 1. Precompute exact min-over-fine error LUT for all 4 lanes x 61 coarse levels
        if (tid < 244) {
            const int v = tid / 61;
            const int c = tid - v * 61;
            const float xv = xb[4 * tx + v];
            const float wv = cw_b ? cw_b[4 * tx + v] : 1.0f;
            const int bq   = AIT5V_SC * c;
            float best_e   = 1e30f;
#pragma unroll
            for (int f = 0; f < enc_n_fine<F_BITS>(); ++f) {
                const float qf = (float) (bq + enc_delta<F_BITS>() * f) - enc_centre<F_BITS>();
                const float df = __fmaf_rn(-qf, d_sc, xv);
                const float er = wv * df * df;
                if (er < best_e) best_e = er;
            }
            s_tab[v][c] = best_e;
        }
        __syncthreads();

        // Exact lower bound min_e = sum_v min_c s_tab[v][c] for early slot pruning
        if (tid < 4) {
            float mv = s_tab[tid][0];
            for (int c = 1; c < 61; ++c) {
                if (s_tab[tid][c] < mv) mv = s_tab[tid][c];
            }
            s_red[tid] = __float_as_uint(mv);
        }
        __syncthreads();
        const float min_e = __uint_as_float(s_red[0]) + __uint_as_float(s_red[1])
                          + __uint_as_float(s_red[2]) + __uint_as_float(s_red[3]);

        const int Kcur = (int) s_meta[0];
        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem_bits = ((ENC_NSTEPS - 1) - t) * 8;
            if (rem_bits < 24) {
                c_bits = 24 - rem_bits;
                if (c_bits > 8) c_bits = 8;
                forced_low = (ge >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = 8 - c_bits;
        const int ns      = 1 << ns_bits;

        // 2. Partition Kcur parent slots into G equivalence classes by 16-bit suffix (s_bG[slot] & 0xFFFFu).
        for (int i = tid; i < Kcur; i += ENC_NT) {
            const uint32_t h16 = s_bG[i] & 0xFFFFu;
            s_keys[i] = ((uint64_t) h16 << 16) | (uint64_t) i;
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, Kcur);

        // Fully unrolled so head_key stays in registers (0 B local stack frame / spills).
        uint64_t head_key[ENC_MAX_K / ENC_NT];
#pragma unroll
        for (int it = 0; it < ENC_MAX_K / ENC_NT; ++it) {
            const int i = tid + it * ENC_NT;
            if (i < Kcur) {
                const uint64_t ki   = s_keys[i];
                const uint32_t h16  = (uint32_t) (ki >> 16);
                const uint32_t slot = (uint32_t) (ki & 0xFFFFu);
                s_cand_u[i] = slot;
                const bool is_head = (i == 0) || ((uint32_t) (s_keys[i - 1] >> 16) != h16);
                if (is_head) {
                    int j = i + 1;
                    while (j < Kcur && (uint32_t) (s_keys[j] >> 16) == h16) ++j;
                    s_cand_tag[i] = ((uint32_t) i << 16) | (uint32_t) (j - i);
                    head_key[it]  = (uint64_t) slot;
                } else {
                    s_cand_tag[i] = 0u;
                    head_key[it]  = ~0ull;
                }
            } else {
                head_key[it] = ~0ull;
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < ENC_MAX_K / ENC_NT; ++it) {
            const int i = tid + it * ENC_NT;
            if (i < Kcur) {
                s_keys[i] = head_key[it];
            }
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, Kcur, s_cand_tag);

        if (tid == 0) s_meta[10] = 0u;
        __syncthreads();
        for (int i = tid; i < Kcur; i += ENC_NT) {
            if (s_keys[i] != ~0ull) {
                s_cand_u[1024 + i] = s_cand_tag[i];
                atomicMax(&s_meta[10], (uint32_t) (i + 1));
            }
        }
        __syncthreads();
        const int G = (int) s_meta[10];
        const int N_uniq = G * ns;
        const int Klive  = (N_uniq < K_beam) ? N_uniq : K_beam;

        // 3. Select exact top Klive unique-g transitions into s_keys/s_cand_tag.
        if (N_uniq <= K_beam) {
            for (int i = tid; i < N_uniq; i += ENC_NT) {
                const int c = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t rng = s_cand_u[1024 + c];
                const int p0 = (int) (rng >> 16);
                const int pn = p0 + (int) (rng & 0xFFFFu);
                uint64_t best_key = ~0ull;
                uint32_t best_tag = 0u;
                for (int p = p0; p < pn; ++p) {
                    const int slot = (int) s_cand_u[p];
                    const uint32_t s  = (s_bG[slot] << 8) | sym;
                    const uint32_t cw = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                    if (key < best_key) {
                        best_key = key;
                        best_tag = ((uint32_t) slot << 8) | sym;
                    }
                }
                s_keys[i]     = best_key;
                s_cand_tag[i] = best_tag;
            }
            __syncthreads();
            bitonic_sort_u64(s_keys, N_uniq, s_cand_tag);
        } else {
            const int S0_cap = ENC_MAX_CAND >> ns_bits;
            const int S0 = (G < S0_cap) ? G : S0_cap;
            const int N0 = S0 * ns;
            for (int i = tid; i < N0; i += ENC_NT) {
                const int c = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t rng = s_cand_u[1024 + c];
                const int p0 = (int) (rng >> 16);
                const int pn = p0 + (int) (rng & 0xFFFFu);
                uint64_t best_key = ~0ull;
                uint32_t best_tag = 0u;
                for (int p = p0; p < pn; ++p) {
                    const int slot = (int) s_cand_u[p];
                    const uint32_t s  = (s_bG[slot] << 8) | sym;
                    const uint32_t cw = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                    if (key < best_key) {
                        best_key = key;
                        best_tag = ((uint32_t) slot << 8) | sym;
                    }
                }
                s_keys[i]     = best_key;
                s_cand_tag[i] = best_tag;
            }
            __syncthreads();
            bitonic_sort_u64(s_keys, N0, s_cand_tag);

            if (S0 < G) {
                const uint64_t bound   = s_keys[K_beam - 1];
                const uint32_t u_bound = (uint32_t) (bound >> 32);
                const float    f_bound = __uint_as_float(u_bound);
                uint32_t l_min = (uint32_t) (s_keys[0] >> 32);
                for (int k = tid; k < K_beam; k += ENC_NT) {
                    g_cost[k] = (uint32_t) (s_keys[k] >> 32);
                    g_tag[k]  = s_cand_tag[k];
                }
                if (tid == 0) s_meta[7] = (uint32_t) K_beam;
                __syncthreads();

                const int lane = tid & 31;
                const unsigned lane_lt_mask = (1u << lane) - 1u;
                const float min_e_safe = min_e * 0.999999f;
                if (ns == ENC_NT) {
                    const uint32_t sym = (uint32_t) tid;
                    for (int c = S0; c < G; ++c) {
                        const uint32_t rng = s_cand_u[1024 + c];
                        const int p0 = (int) (rng >> 16);
                        const int pn = p0 + (int) (rng & 0xFFFFu);
                        if (s_bM[s_cand_u[p0]] + min_e_safe > f_bound) break;
                        uint64_t best_key = ~0ull;
                        uint32_t best_tag = 0u;
                        for (int p = p0; p < pn; ++p) {
                            const int slot = (int) s_cand_u[p];
                            const float bm = s_bM[slot];
                            if (bm + min_e_safe > f_bound) break;
                            const uint32_t s  = (s_bG[slot] << 8) | sym;
                            const uint32_t cw = dev_coarse_ih4(s, ph);
                            const float step_e = s_tab[0][ cw        & 0xFFu]
                                               + s_tab[1][(cw >>  8) & 0xFFu]
                                               + s_tab[2][(cw >> 16) & 0xFFu]
                                               + s_tab[3][(cw >> 24) & 0xFFu];
                            const uint32_t u = __float_as_uint(bm + step_e);
                            const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = ((uint32_t) slot << 8) | sym;
                            }
                        }
                        const bool keep = (best_key < bound);
                        const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
                        if (mask) {
                            const uint32_t u = (uint32_t) (best_key >> 32);
                            if (keep && u < l_min) l_min = u;
                            uint32_t base = 0u;
                            if (lane == 0) base = atomicAdd(&s_meta[7], (uint32_t) __popc(mask));
                            base = __shfl_sync(0xFFFFFFFFu, base, 0);
                            if (keep) {
                                const uint32_t pos = base + (uint32_t) __popc(mask & lane_lt_mask);
                                g_cost[pos] = u;
                                g_tag[pos]  = best_tag;
                            }
                        }
                    }
                } else {
                    for (int i = N0 + tid; i < N_uniq; i += ENC_NT) {
                        const int c = i >> ns_bits;
                        const uint32_t si  = (uint32_t) (i & (ns - 1));
                        const uint32_t sym = (si << c_bits) | forced_low;
                        const uint32_t rng = s_cand_u[1024 + c];
                        const int p0 = (int) (rng >> 16);
                        const int pn = p0 + (int) (rng & 0xFFFFu);
                        if (s_bM[s_cand_u[p0]] + min_e_safe > f_bound) continue;
                        uint64_t best_key = ~0ull;
                        uint32_t best_tag = 0u;
                        for (int p = p0; p < pn; ++p) {
                            const int slot = (int) s_cand_u[p];
                            const float bm = s_bM[slot];
                            if (bm + min_e_safe > f_bound) break;
                            const uint32_t s  = (s_bG[slot] << 8) | sym;
                            const uint32_t cw = dev_coarse_ih4(s, ph);
                            const float step_e = s_tab[0][ cw        & 0xFFu]
                                               + s_tab[1][(cw >>  8) & 0xFFu]
                                               + s_tab[2][(cw >> 16) & 0xFFu]
                                               + s_tab[3][(cw >> 24) & 0xFFu];
                            const uint32_t u = __float_as_uint(bm + step_e);
                            const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = ((uint32_t) slot << 8) | sym;
                            }
                        }
                        if (best_key < bound) {
                            const uint32_t u = (uint32_t) (best_key >> 32);
                            if (u < l_min) l_min = u;
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            g_cost[pos] = u;
                            g_tag[pos]  = best_tag;
                        }
                    }
                }
                __syncthreads();

                const int n_filt = (int) s_meta[7];
                if (n_filt <= K_beam) {
                    // Stage A winners already exact & sorted.
                } else if (n_filt <= ENC_MAX_CAND) {
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        s_keys[i]     = ((uint64_t) g_cost[i] << 32) | transition_state(s_bG, g_tag[i]);
                        s_cand_tag[i] = g_tag[i];
                    }
                    __syncthreads();
                    bitonic_sort_u64(s_keys, n_filt, s_cand_tag);
                } else {
                    s_red[tid] = l_min;
                    __syncthreads();
                    for (int off = ENC_NT >> 1; off > 0; off >>= 1) {
                        if (tid < off && s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        __syncthreads();
                    }
                    if (tid == 0) {
                        s_meta[3] = s_red[0];
                        s_meta[4] = u_bound;
                        s_meta[6] = (uint32_t) K_beam;
                    }
                    __syncthreads();
                    for (int pass = 0; pass < 4; ++pass) {
                        const uint32_t lo = s_meta[3];
                        const uint32_t hi = s_meta[4];
                        const int sh = (3 - pass) * 8;
                        const uint32_t span = hi - lo;
                        if (span == 0u || (sh > 0 && span < (1u << sh))) continue;
                        s_hist[tid] = 0u;
                        __syncthreads();
                        for (int i = tid; i < n_filt; i += ENC_NT) {
                            const uint32_t u = g_cost[i];
                            if (u >= lo && u <= hi) {
                                const uint32_t bin = (u - lo) >> sh;
                                atomicAdd(&s_hist[bin < 256u ? bin : 255u], 1u);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            uint32_t cum = 0u;
                            const uint32_t need = s_meta[6];
                            int bstar = 255;
                            for (int bb = 0; bb < 256; ++bb) {
                                if (cum + s_hist[bb] >= need) { bstar = bb; break; }
                                cum += s_hist[bb];
                            }
                            const uint32_t new_lo = lo + ((uint32_t) bstar << sh);
                            const uint64_t new_hi64 = (uint64_t) new_lo + ((sh == 0) ? 0ull : ((1ull << sh) - 1ull));
                            s_meta[3] = new_lo;
                            s_meta[4] = (new_hi64 > (uint64_t) hi) ? hi : (uint32_t) new_hi64;
                            s_meta[6] = need - cum;
                        }
                        __syncthreads();
                    }
                    const uint32_t u_th = s_meta[3];
                    __syncthreads();
                    if (tid == 0) {
                        s_meta[3] = 0u;
                        s_meta[7] = 0u;
                        s_meta[9] = 0u;
                    }
                    __syncthreads();
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        if (g_cost[i] == u_th) atomicAdd(&s_meta[9], 1u);
                    }
                    __syncthreads();
                    const bool split_tie = s_meta[9] > s_meta[6];
                    __syncthreads();
                    if (split_tie) {
                        for (int sh = 24; sh >= 0; sh -= 8) {
                            s_hist[tid] = 0u;
                            const uint32_t prefix = s_meta[3];
                            __syncthreads();
                            for (int i = tid; i < n_filt; i += ENC_NT) {
                                if (g_cost[i] != u_th) continue;
                                const uint32_t bin = (transition_state(s_bG, g_tag[i]) - prefix) >> sh;
                                if (bin < 256u) atomicAdd(&s_hist[bin], 1u);
                            }
                            __syncthreads();
                            if (tid == 0) {
                                uint32_t need = s_meta[6];
                                for (int j = 0; j < 256; ++j) {
                                    if (s_hist[j] >= need) {
                                        s_meta[3] = prefix | ((uint32_t) j << sh);
                                        s_meta[6] = need;
                                        break;
                                    }
                                    need -= s_hist[j];
                                }
                            }
                            __syncthreads();
                        }
                    }
                    const uint32_t last = split_tie ? s_meta[3] : 0xFFFFFFFFu;
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        const uint32_t u = g_cost[i];
                        if (u < u_th || (u == u_th && transition_state(s_bG, g_tag[i]) <= last)) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < (uint32_t) K_beam) {
                                s_cand_u[pos]   = u;
                                s_cand_tag[pos] = g_tag[i];
                            }
                        }
                    }
                    __syncthreads();
                    for (int k = tid; k < K_beam; k += ENC_NT) {
                        s_keys[k] = ((uint64_t) s_cand_u[k] << 32) | transition_state(s_bG, s_cand_tag[k]);
                    }
                    __syncthreads();
                    bitonic_sort_u64(s_keys, K_beam, s_cand_tag);
                }
            }
        }

        // 4. Stage next (g, u) into dead s_cand_u before overwriting s_bG/s_bM
        for (int k = tid; k < Klive; k += ENC_NT) {
            const uint64_t kv   = s_keys[k];
            const uint32_t u    = (uint32_t) (kv >> 32);
            const uint32_t tag  = s_cand_tag[k];
            const uint32_t slot = tag >> 8;
            const uint32_t sym  = tag & 0xFFu;
            const uint32_t s    = (s_bG[slot] << 8) | sym;
            s_cand_u[k]         = s & 0x00FFFFFFu;
            s_cand_u[1024 + k]  = u;
            hist_s[(size_t) t * (size_t) K_stride + (size_t) k] = s;
            hist_p[(size_t) t * (size_t) K_stride + (size_t) k] = (uint16_t) slot;
        }
        __syncthreads();
        for (int k = tid; k < Klive; k += ENC_NT) {
            s_bG[k] = s_cand_u[k];
            s_bM[k] = __uint_as_float(s_cand_u[1024 + k]);
        }
        if (tid == 0) s_meta[0] = (uint32_t) Klive;
        __syncthreads();
    }

    if (tid == 0) {
        const float final_c = (s_meta[0] > 0u) ? s_bM[0] : 1e30f;
        if (cost_out) cost_out[b] = final_c;
        int cur = 0;
        const int mid_step = (ENC_NSTEPS / 2) - 1;
        for (int t = ENC_NSTEPS - 1; t >= 0; --t) {
            const uint32_t s = hist_s[(size_t) t * (size_t) K_stride + (size_t) cur];
            if (t == mid_step && mid_g_out) {
                mid_g_out[b] = s & 0x00FFFFFFu;
            }
            if (syms_out) {
                const int tx = (t + roll_steps) & 127;
                syms_out[(size_t) b * ENC_NSTEPS + (size_t) tx] = (uint8_t) (s & 0xFFu);
            }
            cur = (int) hist_p[(size_t) t * (size_t) K_stride + (size_t) cur];
        }
    }
}

// Fast 100% bit-exact inner beam-search kernel (v2):
//   1. O(K) SMEM linear-probing hash grouping by 16-bit suffix (exact ascending min_slot order
//      of classes and exact ascending slot order within collision classes, ~4-6 barriers vs ~110).
//   2. SMEM-resident Stage B filtering + epoch-batched ballot append + monotonic bound tightening
//      (zero global g_cost/g_tag traffic, ~5-10x smaller per-CTA wave VRAM).
//   3. Hoisted sym * d_k0[ph] / sym * d_k1[ph], warp-uniform (g << 8) * k, multiply-free mod-15
//      digit fold ((a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu)), and cnt==1 fast path (>98.5%).
//   4. Warp-shuffle bitonic_sort_u64_fast + register-staged binary-search top-K merge (MAX_K_T==256).
//   5. Packed backtrack history: uint16_t (2 B, K<=256) or uint32_t (4 B, K<=1024), reconstructing
//      24-bit mid_g from 3 consecutive winning symbols.
//   Kill switch: AMP_AIT5V_LEGACY_BEAM=1 selects k_aitv_enc_beam_pass above.
template <int F_BITS, int MAX_K_T, typename HIST_T, int MIN_BLOCKS_PER_SM>
static __global__ void __launch_bounds__(ENC_NT, MIN_BLOCKS_PER_SM) k_aitv_enc_beam_pass_v2(
        const float    * __restrict__ Y_rows,   // [B, 512]
        const float    * __restrict__ col_w,    // [512] (n_blk==0) or [n_blk*512] (n_blk>0) or nullptr
        const float    * __restrict__ d_scales, // [B]
        const uint32_t * __restrict__ start_g,  // [B] or nullptr (0)
        const uint32_t * __restrict__ end_g,    // [B] or nullptr (unconstrained)
        int B, int K_beam, int roll_steps,
        int n_blk, int64_t work_off,
        const uint8_t * __restrict__ dead_row_flags, // [M] or nullptr
        int64_t r0, bool skip_dead_multistart,
        HIST_T   * __restrict__ hist_pk_all,    // [B * 128 * K_beam]
        uint32_t * __restrict__ mid_g_out,      // [B] (nullable, Pass 1)
        uint8_t  * __restrict__ syms_out,       // [B * 128] (nullable, Pass 2)
        float    * __restrict__ cost_out) {     // [B] (nullable)
    constexpr int HT_SZ = MAX_K_T * 2;          // load factor <= 0.5 guaranteed
    constexpr int K_IT  = MAX_K_T / ENC_NT;     // 1 (K<=256) or 4 (K<=1024)
    static_assert(MAX_K_T == 256 || MAX_K_T == 1024, "MAX_K_T in {256, 1024}");
    static_assert(ENC_MAX_CAND == 2048, "ENC_MAX_CAND == 2048");

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const unsigned lane_lt_mask = (1u << lane) - 1u;

    // Static SMEM:
    //   MAX_K_T=256 : 29,280 B (~28.6 KiB -> fits 3 blocks/SM on sm_86/sm_89!)
    //   MAX_K_T=1024: 40,128 B (~39.2 KiB -> fits 2 blocks/SM on sm_86/sm_89!)
    __shared__ union {
        struct {
            uint64_t keys[ENC_MAX_CAND];        // 16,384 B
            uint32_t tags[ENC_MAX_CAND];        //  8,192 B
        } s;                                    // 24,576 B
        struct {
            uint32_t ht_h16[HT_SZ];             // 2,048 B or 8,192 B
            uint32_t ht_min[HT_SZ];             // 2,048 B or 8,192 B
            uint32_t ht_cnt[HT_SZ];             // 2,048 B or 8,192 B
        } ht;                                   // 6,144 B or 24,576 B
    } u_sk;
    __shared__ uint32_t s_bG[MAX_K_T];            // 1,024 B or 4,096 B
    __shared__ float    s_bM[MAX_K_T];            // 1,024 B or 4,096 B
    __shared__ uint32_t s_heads[MAX_K_T];         // 1,024 B or 4,096 B  ((p0 << 16) | cnt)
    __shared__ uint16_t s_slots[MAX_K_T];         //   512 B or 2,048 B
    __shared__ float    s_tab[4][64];             // 1,024 B
    __shared__ uint32_t s_wsum[K_IT * 8];         //    32 B or   128 B
    __shared__ uint32_t s_meta[16];               //    64 B

    uint64_t * s_keys     = u_sk.s.keys;
    uint32_t * s_cand_tag = u_sk.s.tags;

    const float * xb = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const float * cw_b = nullptr;
    if (col_w) {
        const int bi = (n_blk > 0) ? (int) ((work_off + b) % n_blk) : 0;
        cw_b = col_w + (size_t) bi * AIT5V_BLOCK_K;
    }
    const float d_sc = d_scales[b];
    if (!(d_sc > 0.0f)) {
        if (tid == 0) {
            if (mid_g_out) mid_g_out[b] = 0u;
            if (cost_out)  cost_out[b]  = 0.0f;
        }
        if (syms_out && tid < ENC_NSTEPS) syms_out[(size_t) b * ENC_NSTEPS + tid] = 0u;
        return;
    }

    const int K_stride = K_beam;
    if (dead_row_flags) {
        const int64_t r_idx = (n_blk > 0) ? ((work_off + b) / n_blk) : (r0 + b);
        if (dead_row_flags[r_idx] != 0u) {
            if (skip_dead_multistart) {
                if (tid == 0) {
                    if (mid_g_out) mid_g_out[b] = 0u;
                    if (cost_out)  cost_out[b]  = 1e30f;
                }
                return;
            }
            cw_b = nullptr;
            if (K_beam > 16) K_beam = 16;
        }
    }

    HIST_T * hist_pk = hist_pk_all + (size_t) b * ENC_NSTEPS * (size_t) K_stride;
    const uint32_t g0 = start_g ? (start_g[b] & 0x00FFFFFFu) : 0u;
    const bool has_end = (end_g != nullptr);
    const uint32_t ge = has_end ? (end_g[b] & 0x00FFFFFFu) : 0u;

    int Kcur = 1;
    if (tid == 0) {
        s_bG[0] = g0;
        s_bM[0] = 0.0f;
    }
    __syncthreads();

    auto eval_step_e_hoisted = [&](uint32_t bk0, uint32_t bk1, uint32_t sym_k0, uint32_t sym_k1) -> float {
        const uint32_t a  = bk0 + sym_k0;
        const uint32_t bv = bk1 + sym_k1;
        const uint32_t qa = (a  & 0x0F0F0F0Fu) + ((a  >> 4) & 0x0F0F0F0Fu);
        const uint32_t qb = (bv & 0x0F0F0F0Fu) + ((bv >> 4) & 0x0F0F0F0Fu);
        const uint32_t cw = qa + qb;
        return s_tab[0][ cw        & 0xFFu]
             + s_tab[1][(cw >>  8) & 0xFFu]
             + s_tab[2][(cw >> 16) & 0xFFu]
             + s_tab[3][(cw >> 24) & 0xFFu];
    };

    for (int t = 0; t < ENC_NSTEPS; ++t) {
        const int tx = (t + roll_steps) & 127;
        const int ph = tx & 3;
        const uint32_t k0p    = d_k0[ph];
        const uint32_t k1p    = d_k1[ph];
        const uint32_t sym_t  = (uint32_t) tid;
        const uint32_t sym_k0 = sym_t * k0p;
        const uint32_t sym_k1 = sym_t * k1p;

        // 1. Precompute exact min-over-fine error LUT for all 4 lanes x 61 coarse levels
        if (tid < 244) {
            const int v = tid / 61;
            const int c = tid - v * 61;
            const float xv = xb[4 * tx + v];
            const float wv = cw_b ? cw_b[4 * tx + v] : 1.0f;
            const int bq   = AIT5V_SC * c;
            float best_e   = 1e30f;
#pragma unroll
            for (int f = 0; f < enc_n_fine<F_BITS>(); ++f) {
                const float qf = (float) (bq + enc_delta<F_BITS>() * f) - enc_centre<F_BITS>();
                const float df = __fmaf_rn(-qf, d_sc, xv);
                const float er = wv * df * df;
                if (er < best_e) best_e = er;
            }
            s_tab[v][c] = best_e;
        }
        __syncthreads();

        // Exact lower bound min_e = sum_v min_c s_tab[v][c] for early class pruning
        if (tid < 4) {
            float mv = s_tab[tid][0];
            for (int c = 1; c < 61; ++c) {
                if (s_tab[tid][c] < mv) mv = s_tab[tid][c];
            }
            s_meta[12 + tid] = __float_as_uint(mv);
        }
        __syncthreads();
        const float min_e = __uint_as_float(s_meta[12]) + __uint_as_float(s_meta[13])
                          + __uint_as_float(s_meta[14]) + __uint_as_float(s_meta[15]);
        const float min_e_safe = min_e * 0.999999f;

        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem_bits = ((ENC_NSTEPS - 1) - t) * 8;
            if (rem_bits < 24) {
                c_bits = 24 - rem_bits;
                if (c_bits > 8) c_bits = 8;
                forced_low = (ge >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = 8 - c_bits;
        const int ns      = 1 << ns_bits;

        // 2. O(K) SMEM linear-probing hash grouping by 16-bit suffix (4-6 barriers total, 0 sorts).
        // Exact ascending min_slot class order & exact ascending slot order within collision classes.
        int G;
        if (Kcur == 1) {
            if (tid == 0) {
                s_heads[0] = 1u; // (p0=0 << 16) | cnt=1
                s_slots[0] = 0u;
            }
            G = 1;
            __syncthreads();
        } else {
            uint32_t * ht_h16 = u_sk.ht.ht_h16;
            uint32_t * ht_min = u_sk.ht.ht_min;
            uint32_t * ht_cnt = u_sk.ht.ht_cnt;
            for (int i = tid; i < HT_SZ; i += ENC_NT) {
                ht_h16[i] = 0xFFFFFFFFu;
                ht_min[i] = 0xFFFFFFFFu;
                ht_cnt[i] = 0u;
            }
            if (tid == 0) s_meta[10] = 0u; // bit 0: any cnt>=2, bit 1: any cnt>=3
            __syncthreads();

            uint16_t bkt_r[K_IT];
#pragma unroll
            for (int it = 0; it < K_IT; ++it) {
                const int i = tid + it * ENC_NT;
                if (i < Kcur) {
                    const uint32_t h16 = s_bG[i] & 0xFFFFu;
                    uint32_t idx = (h16 ^ (h16 >> 5) ^ (h16 >> 11)) & (HT_SZ - 1u);
                    while (true) {
                        const uint32_t prev = atomicCAS(&ht_h16[idx], 0xFFFFFFFFu, h16);
                        if (prev == 0xFFFFFFFFu || prev == h16) {
                            atomicMin(&ht_min[idx], (uint32_t) i);
                            atomicAdd(&ht_cnt[idx], 1u);
                            bkt_r[it] = (uint16_t) idx;
                            break;
                        }
                        idx = (idx + 1u) & (HT_SZ - 1u);
                    }
                } else {
                    bkt_r[it] = 0u;
                }
            }
            __syncthreads();

            uint8_t  ih_r[K_IT];
            uint32_t cnt_r[K_IT];
            uint32_t wexcl_r[K_IT];
            uint32_t dup_flags = 0u;
#pragma unroll
            for (int it = 0; it < K_IT; ++it) {
                const int i = tid + it * ENC_NT;
                const bool ih = (i < Kcur) && (ht_min[bkt_r[it]] == (uint32_t) i);
                const uint32_t cnt = ih ? ht_cnt[bkt_r[it]] : 0u;
                ih_r[it]  = ih ? 1u : 0u;
                cnt_r[it] = cnt;
                if (cnt >= 2u) dup_flags |= 1u;
                if (cnt >= 3u) dup_flags |= 2u;

                // Single warp inclusive scan packing (cnt << 16) | is_head (no carry possible: max <= 1024)
                uint32_t v = (cnt << 16) | (ih ? 1u : 0u);
                const uint32_t self_v = v;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t o = __shfl_up_sync(0xFFFFFFFFu, v, off);
                    if (lane >= off) v += o;
                }
                wexcl_r[it] = v - self_v;
                if (lane == 31) {
                    s_wsum[it * 8 + wid] = v;
                }
            }
            if (dup_flags) atomicOr(&s_meta[10], dup_flags);
            __syncthreads();

            uint32_t base_pk = 0u;
            uint32_t my_p0_r[K_IT];
#pragma unroll
            for (int it = 0; it < K_IT; ++it) {
                uint32_t w_off = base_pk;
                uint32_t sl_pk = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_wsum[it * 8 + w];
                    if (w < wid) w_off += v;
                    sl_pk += v;
                }
                if (ih_r[it]) {
                    const uint32_t c_idx = (w_off + wexcl_r[it]) & 0xFFFFu;
                    const uint32_t p0    = (w_off + wexcl_r[it]) >> 16;
                    const uint32_t cnt   = cnt_r[it];
                    const uint32_t i     = (uint32_t) (tid + it * ENC_NT);
                    s_heads[c_idx] = (p0 << 16) | cnt;
                    s_slots[p0]    = (uint16_t) i;
                    my_p0_r[it]    = p0;
                    if (cnt > 1u) ht_h16[bkt_r[it]] = p0 + 1u;
                } else {
                    my_p0_r[it] = 0u;
                }
                base_pk += sl_pk;
            }
            G = (int) (base_pk & 0xFFFFu);
            __syncthreads();

            const uint32_t df = s_meta[10];
            if (df != 0u) {
#pragma unroll
                for (int it = 0; it < K_IT; ++it) {
                    const int i = tid + it * ENC_NT;
                    if (i < Kcur && !ih_r[it]) {
                        const uint32_t pos = atomicAdd(&ht_h16[bkt_r[it]], 1u);
                        s_slots[pos] = (uint16_t) i;
                    }
                }
                __syncthreads();
                if ((df & 2u) != 0u) {
#pragma unroll
                    for (int it = 0; it < K_IT; ++it) {
                        if (ih_r[it] && cnt_r[it] >= 3u) {
                            const int p0 = (int) my_p0_r[it];
                            const int pn = p0 + (int) cnt_r[it];
                            for (int a = p0 + 2; a < pn; ++a) {
                                const uint16_t key = s_slots[a];
                                int j = a - 1;
                                while (j >= p0 + 1 && s_slots[j] > key) {
                                    s_slots[j + 1] = s_slots[j];
                                    --j;
                                }
                                s_slots[j + 1] = key;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const int N_uniq = G * ns;
        const int Klive  = (N_uniq < K_beam) ? N_uniq : K_beam;

        // 3. Select exact top Klive unique-g transitions into s_keys/s_cand_tag strictly inside SMEM.
        if (N_uniq <= K_beam) {
            if (ns == ENC_NT) {
                for (int c = 0; c < G; ++c) {
                    const uint32_t rng = s_heads[c];
                    const int p0  = (int) (rng >> 16);
                    const int cnt = (int) (rng & 0xFFFFu);
                    uint64_t best_key;
                    uint32_t best_tag;
                    if (cnt == 1) {
                        const uint32_t slot = (uint32_t) s_slots[p0];
                        const uint32_t g_sh = s_bG[slot] << 8;
                        const uint32_t s    = g_sh | sym_t;
                        const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                        const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                        best_key = ((uint64_t) u << 32) | (uint64_t) s;
                        best_tag = (slot << 8) | sym_t;
                    } else {
                        best_key = ~0ull;
                        best_tag = 0u;
                        const int pn = p0 + cnt;
                        for (int p = p0; p < pn; ++p) {
                            const uint32_t slot = (uint32_t) s_slots[p];
                            const uint32_t g_sh = s_bG[slot] << 8;
                            const uint32_t s    = g_sh | sym_t;
                            const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                            const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                            const uint64_t key  = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = (slot << 8) | sym_t;
                            }
                        }
                    }
                    const int oi = c * ENC_NT + tid;
                    s_keys[oi]     = best_key;
                    s_cand_tag[oi] = best_tag;
                }
            } else {
                for (int i = tid; i < N_uniq; i += ENC_NT) {
                    const int c = i >> ns_bits;
                    const uint32_t si  = (uint32_t) (i & (ns - 1));
                    const uint32_t sym = (si << c_bits) | forced_low;
                    const uint32_t rng = s_heads[c];
                    const int p0 = (int) (rng >> 16);
                    const int pn = p0 + (int) (rng & 0xFFFFu);
                    uint64_t best_key = ~0ull;
                    uint32_t best_tag = 0u;
                    for (int p = p0; p < pn; ++p) {
                        const uint32_t slot = (uint32_t) s_slots[p];
                        const uint32_t s    = (s_bG[slot] << 8) | sym;
                        const uint32_t cw   = dev_coarse_ih4(s, ph);
                        const float step_e  = s_tab[0][ cw        & 0xFFu]
                                            + s_tab[1][(cw >>  8) & 0xFFu]
                                            + s_tab[2][(cw >> 16) & 0xFFu]
                                            + s_tab[3][(cw >> 24) & 0xFFu];
                        const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                        const uint64_t key  = ((uint64_t) u << 32) | (uint64_t) s;
                        if (key < best_key) {
                            best_key = key;
                            best_tag = (slot << 8) | sym;
                        }
                    }
                    s_keys[i]     = best_key;
                    s_cand_tag[i] = best_tag;
                }
            }
            __syncthreads();
            bitonic_sort_u64_fast(s_keys, N_uniq, s_cand_tag);
        } else {
            // Stage A: pick initial S0 classes (guaranteeing K_beam <= N0 <= ENC_MAX_CAND)
            const int S0_min = (K_beam + ns - 1) / ns;
            const int S0_tgt = (ns == ENC_NT) ? ((MAX_K_T == 256) ? 2 : 4) : (ENC_MAX_CAND >> ns_bits);
            const int S0_cap = (S0_tgt >= S0_min) ? S0_tgt : S0_min;
            const int S0 = (G < S0_cap) ? G : S0_cap;
            const int N0 = S0 * ns;

            if (ns == ENC_NT) {
                for (int c = 0; c < S0; ++c) {
                    const uint32_t rng = s_heads[c];
                    const int p0  = (int) (rng >> 16);
                    const int cnt = (int) (rng & 0xFFFFu);
                    uint64_t best_key;
                    uint32_t best_tag;
                    if (cnt == 1) {
                        const uint32_t slot = (uint32_t) s_slots[p0];
                        const uint32_t g_sh = s_bG[slot] << 8;
                        const uint32_t s    = g_sh | sym_t;
                        const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                        const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                        best_key = ((uint64_t) u << 32) | (uint64_t) s;
                        best_tag = (slot << 8) | sym_t;
                    } else {
                        best_key = ~0ull;
                        best_tag = 0u;
                        const int pn = p0 + cnt;
                        for (int p = p0; p < pn; ++p) {
                            const uint32_t slot = (uint32_t) s_slots[p];
                            const uint32_t g_sh = s_bG[slot] << 8;
                            const uint32_t s    = g_sh | sym_t;
                            const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                            const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                            const uint64_t key  = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = (slot << 8) | sym_t;
                            }
                        }
                    }
                    const int oi = c * ENC_NT + tid;
                    s_keys[oi]     = best_key;
                    s_cand_tag[oi] = best_tag;
                }
            } else {
                for (int i = tid; i < N0; i += ENC_NT) {
                    const int c = i >> ns_bits;
                    const uint32_t si  = (uint32_t) (i & (ns - 1));
                    const uint32_t sym = (si << c_bits) | forced_low;
                    const uint32_t rng = s_heads[c];
                    const int p0 = (int) (rng >> 16);
                    const int pn = p0 + (int) (rng & 0xFFFFu);
                    uint64_t best_key = ~0ull;
                    uint32_t best_tag = 0u;
                    for (int p = p0; p < pn; ++p) {
                        const uint32_t slot = (uint32_t) s_slots[p];
                        const uint32_t s    = (s_bG[slot] << 8) | sym;
                        const uint32_t cw   = dev_coarse_ih4(s, ph);
                        const float step_e  = s_tab[0][ cw        & 0xFFu]
                                            + s_tab[1][(cw >>  8) & 0xFFu]
                                            + s_tab[2][(cw >> 16) & 0xFFu]
                                            + s_tab[3][(cw >> 24) & 0xFFu];
                        const uint32_t u    = __float_as_uint(s_bM[slot] + step_e);
                        const uint64_t key  = ((uint64_t) u << 32) | (uint64_t) s;
                        if (key < best_key) {
                            best_key = key;
                            best_tag = (slot << 8) | sym;
                        }
                    }
                    s_keys[i]     = best_key;
                    s_cand_tag[i] = best_tag;
                }
            }
            __syncthreads();
            bitonic_sort_u64_fast(s_keys, N0, s_cand_tag);

            // Stage B: SMEM-resident epoch-batched filtering + monotonic bound tightening
            if (S0 < G) {
                uint64_t bound   = s_keys[K_beam - 1];
                float    f_bound = __uint_as_float((uint32_t) (bound >> 32));
                int      n_buf   = K_beam;
                if (tid == 0) s_meta[7] = (uint32_t) K_beam;
                __syncthreads();

                int c = S0;
                while (c < G) {
                    const int free_slots = ENC_MAX_CAND - n_buf;
                    const int safe_cls   = free_slots / ns;
                    int c_end = c + safe_cls;
                    if (c_end > G) c_end = G;

                    if (ns == ENC_NT) {
                        for (; c < c_end; ++c) {
                            const uint32_t rng = s_heads[c];
                            const int p0  = (int) (rng >> 16);
                            const int cnt = (int) (rng & 0xFFFFu);
                            const uint32_t slot0 = (uint32_t) s_slots[p0];
                            const float bm0 = s_bM[slot0];
                            if (bm0 + min_e_safe > f_bound) {
                                c = G;
                                break;
                            }
                            uint64_t best_key = bound;
                            uint32_t best_tag = 0u;
                            bool keep = false;
                            if (cnt == 1) {
                                const uint32_t g_sh = s_bG[slot0] << 8;
                                const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                                const float tot     = bm0 + step_e;
                                if (tot <= f_bound) {
                                    const uint32_t s   = g_sh | sym_t;
                                    const uint32_t u   = __float_as_uint(tot);
                                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                                    if (key < bound) {
                                        best_key = key;
                                        best_tag = (slot0 << 8) | sym_t;
                                        keep = true;
                                    }
                                }
                            } else {
                                const int pn = p0 + cnt;
                                for (int p = p0; p < pn; ++p) {
                                    const uint32_t slot = (uint32_t) s_slots[p];
                                    const float bm = s_bM[slot];
                                    if (bm + min_e_safe > f_bound) break;
                                    const uint32_t g_sh = s_bG[slot] << 8;
                                    const float step_e  = eval_step_e_hoisted(g_sh * k0p, g_sh * k1p, sym_k0, sym_k1);
                                    const float tot     = bm + step_e;
                                    if (tot <= f_bound) {
                                        const uint32_t s   = g_sh | sym_t;
                                        const uint32_t u   = __float_as_uint(tot);
                                        const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                                        if (key < best_key) {
                                            best_key = key;
                                            best_tag = (slot << 8) | sym_t;
                                            keep = true;
                                        }
                                    }
                                }
                            }
                            const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
                            if (mask) {
                                uint32_t base = 0u;
                                if (lane == 0) base = atomicAdd(&s_meta[7], (uint32_t) __popc(mask));
                                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                                if (keep) {
                                    const uint32_t pos = base + (uint32_t) __popc(mask & lane_lt_mask);
                                    s_keys[pos]     = best_key;
                                    s_cand_tag[pos] = best_tag;
                                }
                            }
                        }
                    } else {
                        const int i_end = c_end * ns;
                        for (int i = c * ns + tid; i < i_end; i += ENC_NT) {
                            const int cc = i >> ns_bits;
                            const uint32_t si  = (uint32_t) (i & (ns - 1));
                            const uint32_t sym = (si << c_bits) | forced_low;
                            const uint32_t rng = s_heads[cc];
                            const int p0 = (int) (rng >> 16);
                            const int pn = p0 + (int) (rng & 0xFFFFu);
                            if (s_bM[s_slots[p0]] + min_e_safe > f_bound) continue;
                            uint64_t best_key = bound;
                            uint32_t best_tag = 0u;
                            bool keep = false;
                            for (int p = p0; p < pn; ++p) {
                                const uint32_t slot = (uint32_t) s_slots[p];
                                const float bm = s_bM[slot];
                                if (bm + min_e_safe > f_bound) break;
                                const uint32_t s   = (s_bG[slot] << 8) | sym;
                                const uint32_t cw  = dev_coarse_ih4(s, ph);
                                const float step_e = s_tab[0][ cw        & 0xFFu]
                                                   + s_tab[1][(cw >>  8) & 0xFFu]
                                                   + s_tab[2][(cw >> 16) & 0xFFu]
                                                   + s_tab[3][(cw >> 24) & 0xFFu];
                                const float tot    = bm + step_e;
                                if (tot <= f_bound) {
                                    const uint32_t u   = __float_as_uint(tot);
                                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                                    if (key < best_key) {
                                        best_key = key;
                                        best_tag = (slot << 8) | sym;
                                        keep = true;
                                    }
                                }
                            }
                            if (keep) {
                                const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                                s_keys[pos]     = best_key;
                                s_cand_tag[pos] = best_tag;
                            }
                        }
                        c = c_end;
                    }
                    __syncthreads();

                    const int new_n = (int) s_meta[7];
                    const int m = new_n - K_beam;
                    if (m == 0) {
                        n_buf = K_beam;
                        continue;
                    }
                    if (c >= G || (ENC_MAX_CAND - new_n) < ns || m >= K_beam) {
                        if constexpr (MAX_K_T == 256) {
                            int p_m = 1;
                            while (p_m < m) p_m <<= 1;
                            if (m <= 256 && K_beam + p_m <= ENC_MAX_CAND) {
                                bitonic_sort_u64_fast(s_keys + K_beam, m, s_cand_tag + K_beam);
                                uint64_t ak = 0ull, bk = 0ull;
                                uint32_t at = 0u,   bt = 0u;
                                int a_out = K_beam, b_out = K_beam;
                                if (tid < K_beam) {
                                    ak = s_keys[tid];
                                    at = s_cand_tag[tid];
                                    a_out = tid + lower_bound_u64(s_keys + K_beam, m, ak);
                                }
                                if (tid < m) {
                                    bk = s_keys[K_beam + tid];
                                    bt = s_cand_tag[K_beam + tid];
                                    b_out = tid + lower_bound_u64(s_keys, K_beam, bk);
                                }
                                __syncthreads();
                                if (a_out < K_beam) { s_keys[a_out] = ak; s_cand_tag[a_out] = at; }
                                if (b_out < K_beam) { s_keys[b_out] = bk; s_cand_tag[b_out] = bt; }
                                __syncthreads();
                            } else {
                                bitonic_sort_u64_fast(s_keys, new_n, s_cand_tag);
                            }
                        } else {
                            bitonic_sort_u64_fast(s_keys, new_n, s_cand_tag);
                        }
                        bound   = s_keys[K_beam - 1];
                        f_bound = __uint_as_float((uint32_t) (bound >> 32));
                        n_buf   = K_beam;
                        if (tid == 0) s_meta[7] = (uint32_t) K_beam;
                        __syncthreads();
                    } else {
                        n_buf = new_n;
                    }
                }
            }
        }

        // 4. Stage next (g, u) in registers (zero s_cand_u SMEM!) and write packed 2 B / 4 B history
        uint32_t ng[K_IT];
        uint32_t nu[K_IT];
#pragma unroll
        for (int it = 0; it < K_IT; ++it) {
            const int k = tid + it * ENC_NT;
            if (k < Klive) {
                const uint64_t kv   = s_keys[k];
                const uint32_t u    = (uint32_t) (kv >> 32);
                const uint32_t tag  = s_cand_tag[k];
                const uint32_t slot = tag >> 8;
                const uint32_t sym  = tag & 0xFFu;
                ng[it] = ((s_bG[slot] << 8) | sym) & 0x00FFFFFFu;
                nu[it] = u;
                hist_pk[(size_t) t * (size_t) K_stride + (size_t) k] = (HIST_T) tag;
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < K_IT; ++it) {
            const int k = tid + it * ENC_NT;
            if (k < Klive) {
                s_bG[k] = ng[it];
                s_bM[k] = __uint_as_float(nu[it]);
            }
        }
        Kcur = Klive;
        __syncthreads();
    }

    if (tid == 0) {
        const float final_c = (Kcur > 0) ? s_bM[0] : 1e30f;
        if (cost_out) cost_out[b] = final_c;
        int cur = 0;
        const int mid_step = (ENC_NSTEPS / 2) - 1;
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
        for (int t = ENC_NSTEPS - 1; t >= 0; --t) {
            const uint32_t pk  = (uint32_t) hist_pk[(size_t) t * (size_t) K_stride + (size_t) cur];
            const uint32_t sym = pk & 0xFFu;
            if (t == mid_step)     m0 = sym;
            if (t == mid_step - 1) m1 = sym;
            if (t == mid_step - 2) m2 = sym;
            if (syms_out) {
                const int tx = (t + roll_steps) & 127;
                syms_out[(size_t) b * ENC_NSTEPS + (size_t) tx] = (uint8_t) sym;
            }
            cur = (int) (pk >> 8);
        }
        if (mid_g_out) {
            mid_g_out[b] = (m2 << 16) | (m1 << 8) | m0;
        }
    }
}

// Legacy tiled 16x16 GPU GEMM (retained for AMP_AIT5V_LEGACY_ENC=1 kill switch only)
static __global__ void k_ait5v_ldlq_accum_legacy(
        const float * __restrict__ E_base,
        const float * __restrict__ U_panel,
        float       * __restrict__ Y_rows,
        int B, int prev_K, int64_t ld_e) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    const int c = blockIdx.x * 16 + threadIdx.x;
    const int r = blockIdx.y * 16 + threadIdx.y;
    float acc = 0.0f;
    for (int k0 = 0; k0 < prev_K; k0 += 16) {
        const int ka = k0 + threadIdx.x;
        const int kb = k0 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (r < B && ka < prev_K) ? E_base[(size_t) r * (size_t) ld_e + (size_t) ka] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (kb < prev_K && c < AIT5V_BLOCK_K) ? U_panel[(size_t) kb * AIT5V_BLOCK_K + (size_t) c] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (r < B && c < AIT5V_BLOCK_K) {
        Y_rows[(size_t) r * AIT5V_BLOCK_K + (size_t) c] += acc;
    }
}

static __global__ void k_ait5v_merge_starts(
        const uint8_t * __restrict__ cand_syms,
        const float   * __restrict__ cand_cost,
        int B, bool first,
        uint8_t * __restrict__ best_syms,
        float   * __restrict__ best_cost) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float c = cand_cost[b];
    if (first || c < best_cost[b]) {
        best_cost[b] = c;
        const uint32_t * src32 = reinterpret_cast<const uint32_t *>(cand_syms + (size_t) b * ENC_NSTEPS);
        uint32_t       * dst32 = reinterpret_cast<uint32_t *>(best_syms + (size_t) b * ENC_NSTEPS);
        for (int i = 0; i < ENC_NSTEPS / 4; ++i) {
            dst32[i] = src32[i];
        }
    }
}

// Helper: exact FP16 scale update matching ait5v_finish_row in ait5v_encode_cpu.cpp
static __device__ __forceinline__ void dev_update_scale_f16(
        double num, double den, float & scale, uint16_t & scale_bits) {
    if (den > 0.0 && num > 0.0) {
        const double optimum = fmin(num / den, 65504.0);
        const int nearest = (int) dev_f32_to_f16_rne((float) optimum);
        const int neighbor = nearest + (dev_f16_to_f32((uint16_t) nearest) < optimum ? 1 : -1);
        const int cands[2] = { nearest, neighbor };
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int bits = cands[ci];
            if (bits <= 0 || bits > 0x7BFF) continue;
            const double d = (double) dev_f16_to_f32((uint16_t) bits);
            if ((d - (double) scale) * ((d + (double) scale) * den - 2.0 * num) < 0.0) {
                scale_bits = (uint16_t) bits;
                scale = (float) d;
            }
        }
    }
}

// GPU pure-L2 fine-code refit + FP16 scale refit + direct slab packing (metric == nullptr).
// 1 warp (32 lanes) per row! Each lane handles 4 consecutive steps (16 weights = 1 half-group).
// Lane 2*g handles group g steps 0..3 -> p0; lane 2*g+1 handles group g steps 4..7 -> p1;
// for F_BITS==3, lane 2*g combines hi1 from lane 2*g+1 via warp shuffle -> p2.
template <int F_BITS>
static __global__ void k_ait5v_finish_row_l2(
        const float   * __restrict__ Y_rows,     // [B, 512]
        const float   * __restrict__ raw_base,   // [M, K] (W_rot) when write_error && do_ldlq, else nullptr
        const float   * __restrict__ d_scales,   // [B]
        const uint8_t * __restrict__ syms_in,    // [B, 128]
        uint8_t       * __restrict__ dst_out,    // packed slabs
        int B, int64_t r0, int64_t fixed_bi, int n_blk, int64_t work_off,
        size_t slab_b, int64_t K,
        float         * __restrict__ d_E,        // [M, K] or nullptr (when write_error)
        bool write_error,
        int           * __restrict__ err_flag) {
    constexpr int FW_WORDS   = enc_fw_words<F_BITS>();
    constexpr int BLK_B      = enc_blk_bytes<F_BITS>();
    constexpr int N_FINE     = enc_n_fine<F_BITS>();
    constexpr int STEP_DELTA = enc_delta<F_BITS>();
    constexpr int CENTRE_I   = (int) enc_centre<F_BITS>();
    constexpr int GRP_WORDS  = (F_BITS == 2) ? 2 : 3;

    const int b = (int) (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (b >= B) return;
    const int lane = threadIdx.x & 31;

    int64_t r, bi;
    if (n_blk > 0) {
        const int64_t gw = work_off + b;
        r  = r0 + gw / n_blk;
        bi = gw % n_blk;
    } else {
        r  = r0 + b;
        bi = fixed_bi;
    }
    const int sr = (int) (r % AIT5V_SLAB_ROWS);
    uint8_t  * blk = dst_out + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) bi * BLK_B;
    uint16_t * dh  = reinterpret_cast<uint16_t *>(blk);
    uint32_t * cw  = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
    uint32_t * fw  = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;

    const float * y = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const uint8_t * sb = syms_in + (size_t) b * ENC_NSTEPS;

    // Copy 128-byte coarse stream (32 x u32)
    cw[lane] = reinterpret_cast<const uint32_t *>(sb)[lane];

    float scale = d_scales[b];
    if (!isfinite(scale) || scale < 0.0f) {
        if (lane == 0) atomicOr(err_flag, 1);
        return;
    }
    if (scale == 0.0f) {
        if (lane == 0) dh[sr] = 0u;
        for (int i = lane; i < FW_WORDS; i += 32) fw[i] = 0u;
        if (write_error && d_E) {
            const float * raw = raw_base ? (raw_base + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K) : y;
            float * err = d_E + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                err[lane * 16 + k] = raw[lane * 16 + k];
            }
        }
        return;
    }

    // Each lane owns 4 consecutive steps (s = 4*lane + 0..3 -> 16 weights)
    const int s0 = lane * 4;
    const double scale_d = (double) scale;
    uint32_t p_lo = 0u;
    uint32_t p_hi4 = 0u;
    int16_t q_vals[16];
    double num = 0.0, den = 0.0;

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int s = s0 + m;
        const uint32_t cword = dev_coarse_ih4(dev_get_state_u8(sb, s), s & 3);
        uint32_t step_f = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int idx = 4 * s + e;
            const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255u) - CENTRE_I;
            const double yi = (double) y[idx];
            double best_d = 1e300;
            int best_j = 0;
            int best_val = base;
#pragma unroll
            for (int j = 0; j < N_FINE; ++j) {
                const int val = base + j * STEP_DELTA;
                const double diff = yi - (double) val * scale_d;
                const double dd = diff * diff;
                if (dd < best_d) {
                    best_d = dd;
                    best_j = j;
                    best_val = val;
                }
            }
            step_f |= (uint32_t) best_j << (8 * e);
            q_vals[4 * m + e] = (int16_t) best_val;
            num += (double) best_val * yi;
            den += (double) best_val * (double) best_val;
        }
        p_lo |= (step_f & 0x03030303u) << (2 * m);
        if constexpr (F_BITS == 3) {
            p_hi4 |= ((step_f >> 2) & 0x01010101u) << m;
        }
    }

    num = warp_sum_f64(num);
    den = warp_sum_f64(den);

    if (!isfinite(num) || !isfinite(den)) {
        if (lane == 0) atomicOr(err_flag, 1);
        return;
    }

    uint16_t scale_bits = dev_f32_to_f16_rne(scale);
    dev_update_scale_f16(num, den, scale, scale_bits);

    if (lane == 0) dh[sr] = scale_bits;

    const int g = lane >> 1;
    const int half = lane & 1;
    fw[g * GRP_WORDS + half] = p_lo;
    if constexpr (F_BITS == 3) {
        const uint32_t hi_other = __shfl_down_sync(0xFFFFFFFFu, p_hi4, 1);
        if (half == 0) {
            fw[g * GRP_WORDS + 2] = p_hi4 | (hi_other << 4);
        }
    }

    if (write_error && d_E) {
        const float * raw = raw_base ? (raw_base + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K) : y;
        float * err = d_E + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int idx = lane * 16 + k;
            err[idx] = raw[idx] - scale * (float) q_vals[k];
        }
    }
}

// GPU full 512x512 Hessian metric fine-code refit + FP16 scale refit + direct slab packing.
// Supports batched 2D launch (n_blk > 0: grid.y = bi, grid.x = rows for bi) for 100% L2 locality
// on each 2 MiB S_512[bi] with a single kernel launch.
// Uses FP32 deltas + 2-barrier warp-shuffle argmax in the greedy inner loop (avoiding 1/64-rate
// FP64 on sm_86/sm_89/sm_120) with exact FP64 objective verification & rollback guard.
template <int F_BITS>
static __global__ void k_ait5v_finish_row_metric(
        const float   * __restrict__ Y_rows,     // [B, 512]
        const float   * __restrict__ raw_base,   // [M, K] (W_rot) when write_error, else nullptr
        const double  * __restrict__ metric_base,// [512, 512] (n_blk==0) or [n_blk, 512, 512] (n_blk>0)
        const float   * __restrict__ d_scales,   // [B]
        const uint8_t * __restrict__ syms_in,    // [B, 128]
        uint8_t       * __restrict__ dst_out,    // packed slabs
        int B, int64_t r0, int64_t fixed_bi, int n_blk, int64_t work_off,
        size_t slab_b, int64_t K,
        float         * __restrict__ d_E,        // [M, K] or nullptr
        bool write_error,
        int           * __restrict__ err_flag) {
    constexpr int W          = AIT5V_BLOCK_K;
    constexpr int FW_WORDS   = enc_fw_words<F_BITS>();
    constexpr int BLK_B      = enc_blk_bytes<F_BITS>();
    constexpr int N_FINE     = enc_n_fine<F_BITS>();
    constexpr int STEP_DELTA = enc_delta<F_BITS>();
    constexpr int CENTRE_I   = (int) enc_centre<F_BITS>();
    constexpr int GRP_WORDS  = (F_BITS == 2) ? 2 : 3;

    int b;
    int64_t r, bi;
    const double * metric;
    if (n_blk > 0) {
        const int64_t bi_g = (int64_t) blockIdx.y;
        const int64_t diff0 = work_off - bi_g;
        const int64_t r_first = (diff0 <= 0) ? 0 : ((diff0 + n_blk - 1) / n_blk);
        const int64_t r_idx = r_first + (int64_t) blockIdx.x;
        const int64_t gw = r_idx * n_blk + bi_g;
        if (gw < work_off || gw >= work_off + B) return;
        b  = (int) (gw - work_off);
        r  = r0 + r_idx;
        bi = bi_g;
        metric = metric_base + (size_t) bi * (size_t) W * (size_t) W;
    } else {
        b = blockIdx.x;
        if (b >= B) return;
        r  = r0 + b;
        bi = fixed_bi;
        metric = metric_base;
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int j0   = tid;
    const int j1   = tid + 256;

    const int sr = (int) (r % AIT5V_SLAB_ROWS);
    uint8_t  * blk = dst_out + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) bi * BLK_B;
    uint16_t * dh  = reinterpret_cast<uint16_t *>(blk);
    uint32_t * cw  = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
    uint32_t * fw  = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;

    const float   * y  = Y_rows  + (size_t) b * W;
    const uint8_t * sb = syms_in + (size_t) b * ENC_NSTEPS;

    if (tid < 32) {
        cw[tid] = reinterpret_cast<const uint32_t *>(sb)[tid];
    }

    float scale = d_scales[b];
    if (!isfinite(scale) || scale < 0.0f) {
        if (tid == 0) atomicOr(err_flag, 1);
        return;
    }
    if (scale == 0.0f) {
        if (tid == 0) dh[sr] = 0u;
        for (int i = tid; i < FW_WORDS; i += 256) fw[i] = 0u;
        if (write_error && d_E && raw_base) {
            const float * raw = raw_base + (size_t) r * (size_t) K + (size_t) bi * W;
            float * err = d_E + (size_t) r * (size_t) K + (size_t) bi * W;
            err[j0] = raw[j0];
            err[j1] = raw[j1];
        }
        return;
    }

    __shared__ double  s_my[W];      // 4,096 B
    __shared__ double  s_mq[W];      // 4,096 B
    __shared__ double  s_q[W];       // 4,096 B
    __shared__ double  s_diag[W];    // 4,096 B
    __shared__ float   s_y[W];       // 2,048 B
    __shared__ float   s_my_f[W];    // 2,048 B
    __shared__ float   s_mq_f[W];    // 2,048 B
    __shared__ float   s_diag_f[W];  // 2,048 B
    __shared__ uint8_t s_f[W];       //   512 B
    __shared__ uint8_t s_f_bak[W];   //   512 B
    __shared__ double  s_wred_d[8];  //    64 B
    __shared__ double  s_wred_d2[8]; //    64 B
    __shared__ float   s_wred_f[8];  //    32 B
    __shared__ int     s_wred_i[8];  //    32 B
    __shared__ int     s_meta[4];    //    16 B
    // Total SMEM: 25,808 B (~25.2 KiB < 32 KiB)

    auto block_sum_pair_f64 = [&](double v0, double v1, double & out0, double & out1) {
        v0 = warp_sum_f64(v0);
        v1 = warp_sum_f64(v1);
        if (lane == 0) {
            s_wred_d[wid]  = v0;
            s_wred_d2[wid] = v1;
        }
        __syncthreads();
        if (wid == 0) {
            double a = (lane < 8) ? s_wred_d[lane]  : 0.0;
            double b2 = (lane < 8) ? s_wred_d2[lane] : 0.0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                a  += __shfl_down_sync(0xFFFFFFFFu, a,  off);
                b2 += __shfl_down_sync(0xFFFFFFFFu, b2, off);
            }
            if (lane == 0) {
                s_wred_d[0]  = a;
                s_wred_d2[0] = b2;
            }
        }
        __syncthreads();
        out0 = s_wred_d[0];
        out1 = s_wred_d2[0];
    };

    const double scale_d0 = (double) scale;
    const int idxs[2] = { j0, j1 };
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int i = idxs[e];
        const int s = i >> 2;
        const int lane_e = i & 3;
        const uint32_t cword = dev_coarse_ih4(dev_get_state_u8(sb, s), s & 3);
        const int base = AIT5V_SC * (int) ((cword >> (8 * lane_e)) & 255u) - CENTRE_I;
        const float yf = y[i];
        s_y[i] = yf;
        double best_d = 1e300;
        int best_j = 0;
        int best_val = base;
#pragma unroll
        for (int j = 0; j < N_FINE; ++j) {
            const int val = base + j * STEP_DELTA;
            const double diff = (double) yf - (double) val * scale_d0;
            const double dd = diff * diff;
            if (dd < best_d) {
                best_d = dd;
                best_j = j;
                best_val = val;
            }
        }
        s_f[i] = (uint8_t) best_j;
        s_q[i] = (double) best_val;
        const double dg = metric[i * (W + 1)];
        s_diag[i]   = dg;
        s_diag_f[i] = (float) dg;
    }
    __syncthreads();

    // Maintain exact CPU summation order: my[j] = sum_i M[i, j] * y[i], mq[j] = sum_i M[i, j] * q[i].
    double my0 = 0.0, mq0 = 0.0;
    double my1 = 0.0, mq1 = 0.0;
    for (int i = 0; i < W; ++i) {
        const double * row = metric + (size_t) i * W;
        const double yi = (double) s_y[i];
        const double qi = s_q[i];
        const double m0 = row[j0];
        const double m1 = row[j1];
        my0 += m0 * yi; mq0 += m0 * qi;
        my1 += m1 * yi; mq1 += m1 * qi;
    }
    s_my[j0] = my0; s_mq[j0] = mq0;
    s_my[j1] = my1; s_mq[j1] = mq1;
    s_my_f[j0] = (float) my0; s_mq_f[j0] = (float) mq0;
    s_my_f[j1] = (float) my1; s_mq_f[j1] = (float) mq1;
    __syncthreads();

    uint16_t scale_bits = dev_f32_to_f16_rne(scale);
    bool fail = false;

    for (int pass = 0; pass < 3; ++pass) {
        double num = 0.0, den = 0.0;
        if (pass == 0) {
            double n_loc = 0.0, d_loc = 0.0;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = idxs[e];
                const double w  = s_diag[i];
                const double qi = s_q[i];
                n_loc += w * qi * (double) s_y[i];
                d_loc += w * qi * qi;
            }
            block_sum_pair_f64(n_loc, d_loc, num, den);
        } else {
            // Snapshot state and exact FP64 objective before fast FP32 greedy loop
            s_f_bak[j0] = s_f[j0];
            s_f_bak[j1] = s_f[j1];
            double on_loc = s_q[j0] * s_my[j0] + s_q[j1] * s_my[j1];
            double od_loc = s_q[j0] * s_mq[j0] + s_q[j1] * s_mq[j1];
            double old_num = 0.0, old_den = 0.0;
            block_sum_pair_f64(on_loc, od_loc, old_num, old_den);
            const double old_obj = (double) scale * old_den - 2.0 * old_num;

            // Phase A: fast FP32 deltas + 2-barrier warp-shuffle argmax
            const float scale_f = scale;
            const float step_f  = scale_f * (float) STEP_DELTA;
            int n_moves = 0;
            for (int move = 0; move < W; ++move) {
                int   b_idx  = -1;
                float b_gain = 0.0f;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = idxs[e];
                    const float g   = s_my_f[i] - scale_f * s_mq_f[i];
                    const float imp = 2.0f * fabsf(g) - step_f * s_diag_f[i];
                    const int fi = (int) s_f[i];
                    if (imp > b_gain && (g > 0.0f ? fi < (N_FINE - 1) : fi > 0)) {
                        b_gain = imp;
                        b_idx  = i;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float og = __shfl_down_sync(0xFFFFFFFFu, b_gain, off);
                    const int   oi = __shfl_down_sync(0xFFFFFFFFu, b_idx,  off);
                    if (oi >= 0 && (b_idx < 0 || og > b_gain || (og == b_gain && oi < b_idx))) {
                        b_gain = og;
                        b_idx  = oi;
                    }
                }
                if (lane == 0) {
                    s_wred_f[wid] = b_gain;
                    s_wred_i[wid] = b_idx;
                }
                __syncthreads();
                if (wid == 0) {
                    float g0 = (lane < 8) ? s_wred_f[lane] : 0.0f;
                    int   i0 = (lane < 8) ? s_wred_i[lane] : -1;
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        const float og = __shfl_down_sync(0xFFFFFFFFu, g0, off);
                        const int   oi = __shfl_down_sync(0xFFFFFFFFu, i0, off);
                        if (oi >= 0 && (i0 < 0 || og > g0 || (og == g0 && oi < i0))) {
                            g0 = og;
                            i0 = oi;
                        }
                    }
                    if (lane == 0) s_meta[0] = i0;
                }
                __syncthreads();
                const int best = s_meta[0];
                if (best < 0) break;
                if (tid == 0) {
                    const int shift = (s_my_f[best] > scale_f * s_mq_f[best]) ? 1 : -1;
                    s_f[best] = (uint8_t) ((int) s_f[best] + shift);
                    const int delta = STEP_DELTA * shift;
                    s_q[best] += (double) delta;
                    s_meta[1] = delta;
                }
                __syncthreads();
                const float delta_f = (float) s_meta[1];
                const double * row = metric + (size_t) best * W;
                s_mq_f[j0] += delta_f * (float) row[j0];
                s_mq_f[j1] += delta_f * (float) row[j1];
                ++n_moves;
                __syncthreads();
            }

            if (n_moves == 0) {
                num = old_num;
                den = old_den;
            } else {
                // Phase B: exact FP64 recompute & objective verification
                double mqv0 = 0.0, mqv1 = 0.0;
                for (int i = 0; i < W; ++i) {
                    const double * row = metric + (size_t) i * W;
                    const double qi = s_q[i];
                    mqv0 += row[j0] * qi;
                    mqv1 += row[j1] * qi;
                }
                s_mq[j0] = mqv0;
                s_mq[j1] = mqv1;
                __syncthreads();
                double nn_loc = s_q[j0] * s_my[j0] + s_q[j1] * s_my[j1];
                double nd_loc = s_q[j0] * s_mq[j0] + s_q[j1] * s_mq[j1];
                block_sum_pair_f64(nn_loc, nd_loc, num, den);
                const double new_obj = (double) scale * den - 2.0 * num;

                if (new_obj > old_obj) {
                    // Rare FP32 drift rollback: restore snapshot and run exact FP64 greedy
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int i = idxs[e];
                        const int df = (int) s_f_bak[i] - (int) s_f[i];
                        if (df != 0) {
                            s_f[i] = s_f_bak[i];
                            s_q[i] += (double) (df * STEP_DELTA);
                        }
                    }
                    __syncthreads();
                    double mqr0 = 0.0, mqr1 = 0.0;
                    for (int i = 0; i < W; ++i) {
                        const double * row = metric + (size_t) i * W;
                        const double qi = s_q[i];
                        mqr0 += row[j0] * qi;
                        mqr1 += row[j1] * qi;
                    }
                    s_mq[j0] = mqr0;
                    s_mq[j1] = mqr1;
                    __syncthreads();

                    const double step_d = (double) scale * (double) STEP_DELTA;
                    for (int move = 0; move < W; ++move) {
                        int    b_idx  = -1;
                        double b_gain = 0.0;
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int i = idxs[e];
                            const double g = s_my[i] - (double) scale * s_mq[i];
                            const double imp = 2.0 * fabs(g) - step_d * s_diag[i];
                            const int fi = (int) s_f[i];
                            if (imp > b_gain && (g > 0.0 ? fi < (N_FINE - 1) : fi > 0)) {
                                b_gain = imp;
                                b_idx  = i;
                            }
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const double og = __shfl_down_sync(0xFFFFFFFFu, b_gain, off);
                            const int    oi = __shfl_down_sync(0xFFFFFFFFu, b_idx,  off);
                            if (oi >= 0 && (b_idx < 0 || og > b_gain || (og == b_gain && oi < b_idx))) {
                                b_gain = og;
                                b_idx  = oi;
                            }
                        }
                        if (lane == 0) {
                            s_wred_d[wid] = b_gain;
                            s_wred_i[wid] = b_idx;
                        }
                        __syncthreads();
                        if (wid == 0) {
                            double g0 = (lane < 8) ? s_wred_d[lane] : 0.0;
                            int    i0 = (lane < 8) ? s_wred_i[lane] : -1;
#pragma unroll
                            for (int off = 4; off > 0; off >>= 1) {
                                const double og = __shfl_down_sync(0xFFFFFFFFu, g0, off);
                                const int    oi = __shfl_down_sync(0xFFFFFFFFu, i0, off);
                                if (oi >= 0 && (i0 < 0 || og > g0 || (og == g0 && oi < i0))) {
                                    g0 = og;
                                    i0 = oi;
                                }
                            }
                            if (lane == 0) s_meta[0] = i0;
                        }
                        __syncthreads();
                        const int best = s_meta[0];
                        if (best < 0) break;
                        if (tid == 0) {
                            const int shift = (s_my[best] > (double) scale * s_mq[best]) ? 1 : -1;
                            s_f[best] = (uint8_t) ((int) s_f[best] + shift);
                            const int delta = STEP_DELTA * shift;
                            s_q[best] += (double) delta;
                            s_meta[1] = delta;
                        }
                        __syncthreads();
                        const double delta = (double) s_meta[1];
                        const double * row = metric + (size_t) best * W;
                        s_mq[j0] += delta * row[j0];
                        s_mq[j1] += delta * row[j1];
                        __syncthreads();
                    }
                    double rn_loc = s_q[j0] * s_my[j0] + s_q[j1] * s_my[j1];
                    double rd_loc = s_q[j0] * s_mq[j0] + s_q[j1] * s_mq[j1];
                    block_sum_pair_f64(rn_loc, rd_loc, num, den);
                }

                // Sync FP32 shadow to exact verified FP64 mq before next pass
                s_mq_f[j0] = (float) s_mq[j0];
                s_mq_f[j1] = (float) s_mq[j1];
            }
        }
        if (!isfinite(num) || !isfinite(den)) {
            fail = true;
            break;
        }
        dev_update_scale_f16(num, den, scale, scale_bits);
        __syncthreads();
    }

    if (fail) {
        if (tid == 0) atomicOr(err_flag, 1);
        return;
    }

    if (tid == 0) dh[sr] = scale_bits;
    if (tid < AIT5V_GROUPS_PER_BLOCK) {
        const int g = tid;
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t st0 = 0u, st1 = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                st0 |= (uint32_t) s_f[32 * g + 4 * m + e] << (8 * e);
                st1 |= (uint32_t) s_f[32 * g + 16 + 4 * m + e] << (8 * e);
            }
            p0 |= (st0 & 0x03030303u) << (2 * m);
            p1 |= (st1 & 0x03030303u) << (2 * m);
            if constexpr (F_BITS == 3) {
                p2 |= ((st0 >> 2) & 0x01010101u) << m;
                p2 |= ((st1 >> 2) & 0x01010101u) << (m + 4);
            }
        }
        fw[g * GRP_WORDS + 0] = p0;
        fw[g * GRP_WORDS + 1] = p1;
        if constexpr (F_BITS == 3) {
            fw[g * GRP_WORDS + 2] = p2;
        }
    }
    if (write_error && d_E && raw_base) {
        const float * raw = raw_base + (size_t) r * (size_t) K + (size_t) bi * W;
        float * err = d_E + (size_t) r * (size_t) K + (size_t) bi * W;
        err[j0] = raw[j0] - scale * (float) s_q[j0];
        err[j1] = raw[j1] - scale * (float) s_q[j1];
    }
}

// =================================================================================================
// Per-device persistent scratch cache & safe dynamic VRAM sizing
// =================================================================================================

static uint64_t fnv_mix_u64(uint64_t h, uint64_t x) {
    h ^= x;
    h *= 1099511628211ULL;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h;
}

static uint64_t sample_fingerprint(const void * ptr, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv_mix_u64(h, (uint64_t) nbytes);
    if (!ptr || nbytes < 8) return h;
    const uint8_t * p = reinterpret_cast<const uint8_t *>(ptr);
    const size_t n64 = nbytes / 8;
    // Sample first 64, middle 64, last 64, and 512 evenly-spaced 64-bit words
    auto add_w = [&](size_t idx) {
        uint64_t w;
        std::memcpy(&w, p + idx * 8, 8);
        h = fnv_mix_u64(h, w);
    };
    const size_t head = std::min<size_t>(64, n64);
    for (size_t i = 0; i < head; ++i) add_w(i);
    if (n64 > 64) {
        const size_t tail0 = (n64 > 64) ? (n64 - 64) : 0;
        for (size_t i = tail0; i < n64; ++i) add_w(i);
    }
    if (n64 > 128) {
        const size_t mid0 = (n64 / 2 > 32) ? (n64 / 2 - 32) : 0;
        const size_t mid1 = std::min<size_t>(n64, mid0 + 64);
        for (size_t i = mid0; i < mid1; ++i) add_w(i);
        const size_t stride = std::max<size_t>(1, n64 / 512);
        for (size_t i = 0; i < n64; i += stride) add_w(i);
    }
    return h;
}

static uint64_t hash_matrix_diag_and_samples(const ai4_v3_hess_plan * plan) {
    uint64_t h = 14695981039346656037ULL;
    if (!plan) return h;
    h = fnv_mix_u64(h, (uint64_t) plan->K);
    h = fnv_mix_u64(h, (uint64_t) plan->rb);
    h = fnv_mix_u64(h, (uint64_t) plan->blk_w);
    h = fnv_mix_u64(h, (uint64_t) (plan->is_diag_only ? 1 : 0));
    if (!plan->U_rot.empty()) {
        h = fnv_mix_u64(h, sample_fingerprint(plan->U_rot.data(), plan->U_rot.size() * sizeof(float)));
        // Also hash diagonal/edge cross-sections
        const int64_t K = plan->K;
        if (K > 0 && plan->U_rot.size() == (size_t) K * (size_t) K) {
            const int64_t step = std::max<int64_t>(1, K / 64);
            for (int64_t i = 0; i < K; i += step) {
                uint32_t u = 0;
                std::memcpy(&u, &plan->U_rot[(size_t) i * K + (size_t) i], 4);
                h = fnv_mix_u64(h, u);
                const int64_t j = (i + 128 < K) ? (i + 128) : (K - 1);
                std::memcpy(&u, &plan->U_rot[(size_t) i * K + (size_t) j], 4);
                h = fnv_mix_u64(h, u);
            }
        }
    }
    if (!plan->S_512.empty()) {
        h = fnv_mix_u64(h, sample_fingerprint(plan->S_512.data(), plan->S_512.size() * sizeof(double)));
    }
    return h;
}

struct CachedPanel {
    float  * d_ptr = nullptr;
    size_t   d_cap_bytes = 0;
    const float * src_ptr = nullptr;
    size_t   src_bytes = 0;
    uint64_t fp = 0;
    bool     valid = false;
};

struct DeviceScratchCache {
    std::mutex mu;
    int dev = -1;
    int sm_count = 1;
    int occ_blocks_f2 = 2;
    int occ_blocks_f3 = 2;
    int occ_blocks_v2_f2_k256 = 2;
    int occ_blocks_v2_f3_k256 = 2;
    int occ_blocks_v2_f2_k1024 = 2;
    int occ_blocks_v2_f3_k1024 = 2;
    cublasHandle_t cublas = nullptr;
    bool init_done = false;

    // Grow-only persistent device buffers
    float    * d_Wrot    = nullptr; size_t cap_Wrot_bytes   = 0;
    float    * d_pis_inv = nullptr; size_t cap_pis_bytes    = 0;
    float    * d_Y       = nullptr; size_t cap_Y_bytes      = 0;
    float    * d_col_w   = nullptr; size_t cap_col_w_bytes  = 0;
    double   * d_metric  = nullptr; size_t cap_metric_bytes = 0;
    float    * d_sc      = nullptr; size_t cap_sc_bytes     = 0;
    float    * d_E       = nullptr; size_t cap_E_bytes      = 0;
    uint32_t * d_gcost   = nullptr; size_t cap_gcost_bytes  = 0;
    uint32_t * d_gtag    = nullptr; size_t cap_gtag_bytes   = 0;
    uint32_t * d_hs      = nullptr; size_t cap_hs_bytes     = 0;
    uint16_t * d_hp      = nullptr; size_t cap_hp_bytes     = 0;
    uint32_t * d_midg    = nullptr; size_t cap_midg_bytes   = 0;
    uint8_t  * d_syms    = nullptr; size_t cap_syms_bytes   = 0;
    uint8_t  * d_bsyms   = nullptr; size_t cap_bsyms_bytes  = 0;
    float    * d_cost    = nullptr; size_t cap_cost_bytes   = 0;
    float    * d_bcost   = nullptr; size_t cap_bcost_bytes  = 0;
    uint8_t  * d_out     = nullptr; size_t cap_out_bytes    = 0;
    uint8_t  * d_dead_row = nullptr; size_t cap_dead_row_bytes = 0;
    int      * d_err     = nullptr;

    // Cached single-panel fallback when full panel set doesn't fit VRAM
    float    * d_Upanel_one    = nullptr;
    size_t     cap_Upanel_one  = 0;
    int64_t    one_panel_bi    = -1;
    uint64_t   one_panel_fp    = 0;
    size_t     one_panel_bytes = 0;
    const float * one_panel_src = nullptr;

    // Multi-block panel cache bound to (plan, u512_panels, K, urot_fp)
    const ai4_v3_hess_plan                * panel_plan_ptr = nullptr;
    const std::vector<std::vector<float>> * panel_vec_ptr  = nullptr;
    const float                           * panel_urot_ptr = nullptr;
    size_t                                  panel_urot_sz  = 0;
    const double                          * panel_s512_ptr = nullptr;
    size_t                                  panel_s512_sz  = 0;
    int64_t                                 panel_K        = 0;
    uint64_t                                panel_plan_fp  = 0;
    std::vector<CachedPanel>                panels;

    // Metric cache key
    const ai4_v3_hess_plan * metric_plan_ptr = nullptr;
    int64_t        metric_K       = 0;
    const double * metric_src_ptr = nullptr;
    size_t         metric_bytes   = 0;
    uint64_t       metric_fp      = 0;
    bool           metric_valid   = false;

    // Reusable host staging vectors
    std::vector<float>    h_pis_inv;
    std::vector<float>    h_col_w;
    std::vector<float>    h_W_rot;
    std::vector<float>    h_W_blk;
    std::vector<float>    h_E_all;
    std::vector<float>    h_Y_fb;
    std::vector<float>    h_scales;
    std::vector<float>    h_targets;
    std::vector<uint32_t> h_coarse;
    std::vector<float>    h_Upanel_tmp;
    std::vector<uint8_t>  h_dead_row;

    size_t wave_pool_bytes() const {
        return cap_sc_bytes + cap_gcost_bytes + cap_gtag_bytes + cap_hs_bytes +
               cap_hp_bytes + cap_midg_bytes + cap_syms_bytes + cap_bsyms_bytes +
               cap_cost_bytes + cap_bcost_bytes;
    }

    int64_t existing_wave_cap_B(int keep, bool legacy_beam) const {
        if (keep <= 0) return 0;
        int64_t cap = (int64_t) (cap_sc_bytes / sizeof(float));
        if (legacy_beam) {
            const size_t max_tr = (size_t) keep * 256u;
            cap = std::min<int64_t>(cap, (int64_t) (cap_gcost_bytes / (max_tr * sizeof(uint32_t))));
            cap = std::min<int64_t>(cap, (int64_t) (cap_gtag_bytes  / (max_tr * sizeof(uint32_t))));
            cap = std::min<int64_t>(cap, (int64_t) (cap_hs_bytes    / ((size_t) ENC_NSTEPS * keep * sizeof(uint32_t))));
            cap = std::min<int64_t>(cap, (int64_t) (cap_hp_bytes    / ((size_t) ENC_NSTEPS * keep * sizeof(uint16_t))));
        } else if (keep <= 256) {
            cap = std::min<int64_t>(cap, (int64_t) (cap_hp_bytes    / ((size_t) ENC_NSTEPS * keep * sizeof(uint16_t))));
        } else {
            cap = std::min<int64_t>(cap, (int64_t) (cap_hs_bytes    / ((size_t) ENC_NSTEPS * keep * sizeof(uint32_t))));
        }
        cap = std::min<int64_t>(cap, (int64_t) (cap_midg_bytes  / sizeof(uint32_t)));
        cap = std::min<int64_t>(cap, (int64_t) (cap_syms_bytes  / (size_t) ENC_NSTEPS));
        cap = std::min<int64_t>(cap, (int64_t) (cap_bsyms_bytes / (size_t) ENC_NSTEPS));
        cap = std::min<int64_t>(cap, (int64_t) (cap_cost_bytes  / sizeof(float)));
        cap = std::min<int64_t>(cap, (int64_t) (cap_bcost_bytes / sizeof(float)));
        return cap;
    }

    void free_panel_cache() {
        for (auto & p : panels) {
            if (p.d_ptr) cudaFree(p.d_ptr);
        }
        panels.clear();
        panel_plan_ptr = nullptr;
        panel_vec_ptr  = nullptr;
        panel_urot_ptr = nullptr;
        panel_urot_sz  = 0;
        panel_s512_ptr = nullptr;
        panel_s512_sz  = 0;
        panel_K        = 0;
        panel_plan_fp  = 0;
    }

    void invalidate_one_panel() {
        one_panel_bi = -1;
        one_panel_fp = 0;
        one_panel_bytes = 0;
        one_panel_src = nullptr;
    }

    void free_all() {
        free_panel_cache();
        invalidate_one_panel();
        auto freep = [](auto * & p, size_t & cap) {
            if (p) { cudaFree(p); p = nullptr; }
            cap = 0;
        };
        freep(d_Wrot, cap_Wrot_bytes);
        freep(d_pis_inv, cap_pis_bytes);
        freep(d_Y, cap_Y_bytes);
        freep(d_col_w, cap_col_w_bytes);
        freep(d_metric, cap_metric_bytes);
        metric_valid = false;
        freep(d_sc, cap_sc_bytes);
        freep(d_E, cap_E_bytes);
        freep(d_gcost, cap_gcost_bytes);
        freep(d_gtag, cap_gtag_bytes);
        freep(d_hs, cap_hs_bytes);
        freep(d_hp, cap_hp_bytes);
        freep(d_midg, cap_midg_bytes);
        freep(d_syms, cap_syms_bytes);
        freep(d_bsyms, cap_bsyms_bytes);
        freep(d_cost, cap_cost_bytes);
        freep(d_bcost, cap_bcost_bytes);
        freep(d_out, cap_out_bytes);
        freep(d_dead_row, cap_dead_row_bytes);
        freep(d_Upanel_one, cap_Upanel_one);
        if (d_err) { cudaFree(d_err); d_err = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        init_done = false;
    }

    ~DeviceScratchCache() {
        free_all();
    }

    void trim_optional() {
        free_panel_cache();
        invalidate_one_panel();
        if (d_Upanel_one) { cudaFree(d_Upanel_one); d_Upanel_one = nullptr; cap_Upanel_one = 0; }
        if (d_E)          { cudaFree(d_E);          d_E = nullptr;          cap_E_bytes = 0; }
        if (d_Wrot)       { cudaFree(d_Wrot);       d_Wrot = nullptr;       cap_Wrot_bytes = 0; }
        if (d_metric)     { cudaFree(d_metric);     d_metric = nullptr;     cap_metric_bytes = 0; metric_valid = false; }
        if (d_out)        { cudaFree(d_out);        d_out = nullptr;        cap_out_bytes = 0; }
    }

    void init_if_needed(int device_id) {
        if (init_done) return;
        dev = device_id;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            sm_count = std::max(1, prop.multiProcessorCount);
        }
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass_v2<2, 256,  uint16_t, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass_v2<3, 256,  uint16_t, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass_v2<2, 1024, uint32_t, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(k_aitv_enc_beam_pass_v2<3, 1024, uint32_t, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        int mb2 = 0, mb3 = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb2, k_aitv_enc_beam_pass<2>, ENC_NT, 0) == cudaSuccess && mb2 > 0) {
            occ_blocks_f2 = mb2;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb3, k_aitv_enc_beam_pass<3>, ENC_NT, 0) == cudaSuccess && mb3 > 0) {
            occ_blocks_f3 = mb3;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb2, k_aitv_enc_beam_pass_v2<2, 256, uint16_t, 3>, ENC_NT, 0) == cudaSuccess && mb2 > 0) {
            occ_blocks_v2_f2_k256 = mb2;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb3, k_aitv_enc_beam_pass_v2<3, 256, uint16_t, 3>, ENC_NT, 0) == cudaSuccess && mb3 > 0) {
            occ_blocks_v2_f3_k256 = mb3;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb2, k_aitv_enc_beam_pass_v2<2, 1024, uint32_t, 2>, ENC_NT, 0) == cudaSuccess && mb2 > 0) {
            occ_blocks_v2_f2_k1024 = mb2;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb3, k_aitv_enc_beam_pass_v2<3, 1024, uint32_t, 2>, ENC_NT, 0) == cudaSuccess && mb3 > 0) {
            occ_blocks_v2_f3_k1024 = mb3;
        }
        if (!cublas) {
            if (cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS) {
                (void) cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH); // strict FP32 parity!
            } else {
                cublas = nullptr;
            }
        }
        if (!d_err) {
            (void) cudaMalloc(&d_err, sizeof(int));
        }
        init_done = true;
    }

    template <typename T>
    bool ensure_buf(T ** ptr, size_t * cap_bytes, size_t need_bytes, bool allow_trim = true) {
        if (need_bytes == 0) return true;
        if (*ptr && *cap_bytes >= need_bytes) return true;
        if (*ptr) {
            cudaFree(*ptr);
            *ptr = nullptr;
            *cap_bytes = 0;
        }
        if (cudaMalloc(reinterpret_cast<void **>(ptr), need_bytes) == cudaSuccess) {
            *cap_bytes = need_bytes;
            return true;
        }
        if (allow_trim) {
            // Best-effort trim only of non-active buffers — caller controls safety via allow_trim
            cudaGetLastError();
            if (cudaMalloc(reinterpret_cast<void **>(ptr), need_bytes) == cudaSuccess) {
                *cap_bytes = need_bytes;
                return true;
            }
        }
        cudaGetLastError();
        return false;
    }
};

static std::mutex g_caches_mu;
static std::unordered_map<int, std::unique_ptr<DeviceScratchCache>> g_caches;

static DeviceScratchCache & get_device_cache(int dev) {
    std::lock_guard<std::mutex> lk(g_caches_mu);
    auto it = g_caches.find(dev);
    if (it == g_caches.end()) {
        auto c = std::make_unique<DeviceScratchCache>();
        DeviceScratchCache & ref = *c;
        g_caches.emplace(dev, std::move(c));
        return ref;
    }
    return *it->second;
}

static void release_caches() {
    std::unordered_map<int, std::unique_ptr<DeviceScratchCache>> local;
    {
        std::lock_guard<std::mutex> lk(g_caches_mu);
        local.swap(g_caches);
    }
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (auto & kv : local) {
        if (kv.second) {
            if (kv.second->dev >= 0) (void) cudaSetDevice(kv.second->dev);
            kv.second->free_all();
        }
    }
    if (have_prev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
}

static size_t safe_usable_extra_bytes(size_t total_reserve_floor = (1024ULL << 20)) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
        return 256ULL << 20;
    }
    const size_t reserve = std::max<size_t>(total_reserve_floor, total_b / 8u);
    if (free_b <= reserve) return 0u;
    return (size_t) ((double) (free_b - reserve) * 0.65);
}

static size_t calc_wave_bytes(int64_t B, int keep, bool legacy_beam) {
    if (B <= 0 || keep <= 0) return 0u;
    size_t per_b = sizeof(float)
                 + sizeof(uint32_t)
                 + 2u * (size_t) ENC_NSTEPS
                 + 2u * sizeof(float);
    if (legacy_beam) {
        const size_t max_tr = (size_t) keep * 256u;
        per_b += 2u * max_tr * sizeof(uint32_t)
               + (size_t) ENC_NSTEPS * (size_t) keep * (sizeof(uint32_t) + sizeof(uint16_t));
    } else if (keep <= 256) {
        per_b += (size_t) ENC_NSTEPS * (size_t) keep * sizeof(uint16_t);
    } else {
        per_b += (size_t) ENC_NSTEPS * (size_t) keep * sizeof(uint32_t);
    }
    return (size_t) B * per_b;
}

// Legacy implementation retained verbatim behind AMP_AIT5V_LEGACY_ENC=1 kill switch.
template <int F_BITS>
static int aitv_cuda_encode_tensor_legacy_impl(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    if (!W_host || !dst_host || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) {
        return -1;
    }
    constexpr int FW_WORDS = enc_fw_words<F_BITS>();
    constexpr int BLK_B    = enc_blk_bytes<F_BITS>();
    const size_t slab_b   = (size_t) (K / AIT5V_BLOCK_K) * (size_t) BLK_B;
    const int64_t n_slabs = M / AIT5V_SLAB_ROWS;
    if (dst_nbytes < (size_t) n_slabs * slab_b) return -2;
    if (keep <= 0) keep = 1024;
    if (keep > ENC_MAX_K) keep = ENC_MAX_K;
    if (starts <= 0) starts = 1;
    if (starts > 4) starts = 4;
    if (plan && (plan->K != K || plan->rb != 256 || plan->blk_w != 128 || (!plan->is_diag_only && plan->U_rot.size() != (size_t) K * K))) return -1;

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> W_rot((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis_host) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W_host, W_rot.data(), M, K, 256, pis_host ? pis_inv.data() : nullptr);

    for (float v : W_rot) if (!std::isfinite(v)) return -1;
    const bool do_ldlq = (plan != nullptr && !plan->is_diag_only && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    const bool gpu_ldlq_resident = do_ldlq && ((uint64_t) M * (uint64_t) K <= 250000000ULL);
    std::vector<float> E_all((do_ldlq && !gpu_ldlq_resident) ? (size_t) M * (size_t) K : 0u, 0.0f);
    std::vector<float> W_blk((size_t) M * (size_t) AIT5V_BLOCK_K);

    const int64_t wave_cap = (keep <= 512) ? 328 : 164;
    const int chunk_max = (int) std::min<int64_t>(M, wave_cap);
    const size_t max_tr = (size_t) keep * 256u;

    float    * d_Y      = nullptr;
    float    * d_col_w  = nullptr;
    float    * d_sc     = nullptr;
    float    * d_E      = nullptr;
    float    * d_Upanel = nullptr;
    size_t     d_Upanel_cap = 0;
    uint32_t * d_gcost  = nullptr;
    uint32_t * d_gtag   = nullptr;
    uint32_t * d_hs     = nullptr;
    uint16_t * d_hp     = nullptr;
    uint32_t * d_midg   = nullptr;
    uint8_t  * d_syms   = nullptr;
    uint8_t  * d_bsyms  = nullptr;
    float    * d_cost   = nullptr;
    float    * d_bcost  = nullptr;

    auto cleanup = [&]() {
        if (d_Y)      cudaFree(d_Y);
        if (d_col_w)  cudaFree(d_col_w);
        if (d_sc)     cudaFree(d_sc);
        if (d_E)      cudaFree(d_E);
        if (d_Upanel) cudaFree(d_Upanel);
        if (d_gcost)  cudaFree(d_gcost);
        if (d_gtag)   cudaFree(d_gtag);
        if (d_hs)     cudaFree(d_hs);
        if (d_hp)     cudaFree(d_hp);
        if (d_midg)   cudaFree(d_midg);
        if (d_syms)   cudaFree(d_syms);
        if (d_bsyms)  cudaFree(d_bsyms);
        if (d_cost)   cudaFree(d_cost);
        if (d_bcost)  cudaFree(d_bcost);
    };

    const size_t e_bytes = gpu_ldlq_resident ? (size_t) M * K * sizeof(float) : 0u;
    if (cudaMalloc(&d_Y,      (size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_col_w,  AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sc,     (size_t) chunk_max * sizeof(float)) != cudaSuccess ||
        (e_bytes > 0 && cudaMalloc(&d_E, e_bytes) != cudaSuccess) ||
        cudaMalloc(&d_gcost,  (size_t) chunk_max * max_tr * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_gtag,   (size_t) chunk_max * max_tr * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_hs,     (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_hp,     (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_midg,   (size_t) chunk_max * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_syms,   (size_t) chunk_max * ENC_NSTEPS) != cudaSuccess ||
        cudaMalloc(&d_bsyms,  (size_t) chunk_max * ENC_NSTEPS) != cudaSuccess ||
        cudaMalloc(&d_cost,   (size_t) chunk_max * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_bcost,  (size_t) chunk_max * sizeof(float)) != cudaSuccess) {
        cleanup();
        return -3;
    }

    std::vector<uint32_t> coarse((size_t) chunk_max * AIT5V_COARSE_ROW_WORDS);
    std::vector<float> scales(chunk_max);
    std::vector<float> targets((size_t) chunk_max * AIT5V_BLOCK_K);
    std::vector<float> errors(gpu_ldlq_resident ? targets.size() : 0u);
    std::vector<float> Y_host_fb((do_ldlq && !gpu_ldlq_resident) ? (size_t) M * AIT5V_BLOCK_K : 0u);
    std::vector<float> U_panel;

    std::memset(dst_host, 0, (size_t) n_slabs * slab_b);
    const int64_t n_blk = K / AIT5V_BLOCK_K;

    for (int64_t bi = 0; bi < n_blk; ++bi) {
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(W_blk.data() + (size_t) r * AIT5V_BLOCK_K,
                        W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                        AIT5V_BLOCK_K * sizeof(float));
        }

        float h_col_w[AIT5V_BLOCK_K];
        const bool use_col_w = plan && opts.hess_scale;
        if (use_col_w && !ait5v_compute_block_col_weights(plan, bi, h_col_w)) {
            cleanup();
            return -1;
        }
        const double * metric = use_col_w ? plan->S_512.data() + bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K : nullptr;
        if (use_col_w) {
            if (cudaMemcpy(d_col_w, h_col_w, AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }
        }
        const float * col_w_dev = use_col_w ? d_col_w : nullptr;

        if (do_ldlq && bi > 0) {
            if (gpu_ldlq_resident) {
                const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi &&
                                                 (int64_t) (*u512_panels)[(size_t) bi].size() == bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K)
                    ? &(*u512_panels)[(size_t) bi] : nullptr;
                if (!up && !ait5v_build_u512_panel(plan, bi, K, U_panel)) {
                    cleanup();
                    return -1;
                } else {
                    const std::vector<float> & U_src = up ? *up : U_panel;
                    const size_t need_u = U_src.size() * sizeof(float);
                    if (need_u > d_Upanel_cap) {
                        if (d_Upanel) cudaFree(d_Upanel);
                        d_Upanel = nullptr;
                        if (cudaMalloc(&d_Upanel, need_u) != cudaSuccess) {
                            cleanup();
                            return -3;
                        }
                        d_Upanel_cap = need_u;
                    }
                    if (cudaMemcpy(d_Upanel, U_src.data(), need_u, cudaMemcpyHostToDevice) != cudaSuccess) {
                        cleanup();
                        return -4;
                    }
                }
            } else {
                std::memcpy(Y_host_fb.data(), W_blk.data(), W_blk.size() * sizeof(float));
                const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi) ? &(*u512_panels)[(size_t) bi] : nullptr;
                ait5v_apply_ldlq_feedback_cpu(plan, bi, M, K, E_all.data(), Y_host_fb.data(), up);
            }
        }

        for (int64_t r0 = 0; r0 < M; r0 += chunk_max) {
            const int bc = (int) std::min<int64_t>(chunk_max, M - r0);
            const float * src_y_host = (do_ldlq && bi > 0 && !gpu_ldlq_resident)
                ? (Y_host_fb.data() + (size_t) r0 * AIT5V_BLOCK_K)
                : (W_blk.data() + (size_t) r0 * AIT5V_BLOCK_K);
            if (cudaMemcpy(d_Y, src_y_host, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }
            if (bi > 0 && gpu_ldlq_resident) {
                const dim3 ggrid(AIT5V_BLOCK_K / 16, (bc + 15) / 16);
                const dim3 gblk(16, 16);
                k_ait5v_ldlq_accum_legacy<<<ggrid, gblk>>>(
                    d_E + (size_t) r0 * (size_t) K, d_Upanel, d_Y, bc, (int) (bi * AIT5V_BLOCK_K), K);
                if (cudaMemcpy(targets.data(), d_Y, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cleanup();
                    return -4;
                }
                src_y_host = targets.data();
            }
            for (int i = 0; i < bc; ++i) {
                scales[i] = ait5v_initial_scale(src_y_host + i * AIT5V_BLOCK_K, use_col_w ? h_col_w : nullptr, enc_def_unit<F_BITS>());
                if (scales[i] < 0.0f) {
                    cleanup();
                    return -1;
                }
            }
            if (cudaMemcpy(d_sc, scales.data(), bc * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }

            for (int st = 0; st < starts; ++st) {
                const int roll0 = ((st * ENC_NSTEPS) / starts) & ~3;
                const int roll1 = (roll0 + ENC_NSTEPS / 2) & 127;

                k_aitv_enc_beam_pass<F_BITS><<<bc, ENC_NT>>>(
                    d_Y, col_w_dev, d_sc, nullptr, nullptr, bc, keep, roll1, 0, 0, nullptr, 0, false,
                    d_gcost, d_gtag, d_hs, d_hp, d_midg, nullptr, nullptr);

                k_aitv_enc_beam_pass<F_BITS><<<bc, ENC_NT>>>(
                    d_Y, col_w_dev, d_sc, d_midg, d_midg, bc, keep, roll0, 0, 0, nullptr, 0, false,
                    d_gcost, d_gtag, d_hs, d_hp, nullptr, d_syms, d_cost);

                if (starts == 1) {
                    std::swap(d_syms, d_bsyms);
                } else {
                    const int mg = (bc + 255) / 256;
                    k_ait5v_merge_starts<<<mg, 256>>>(d_syms, d_cost, bc, st == 0, d_bsyms, d_bcost);
                }
            }

            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpy(coarse.data(), d_bsyms, (size_t) bc * AIT5V_STEPS_PER_BLOCK, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cleanup();
                return -5;
            }

            const bool do_sink = (opts.dead_col_mask != nullptr && opts.sink_cap > 0.0f && opts.sink_n_obs >= opts.sink_min_obs);
            const float * row_w_gpu = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;
            uint64_t local_sink_cols = 0u;
            int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed) reduction(+:local_sink_cols)
#endif
            for (int i = 0; i < bc; ++i) {
                const int64_t r = r0 + i;
                const int sr = r % AIT5V_SLAB_ROWS;
                uint8_t * blk = dst_host + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) bi * BLK_B;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
                uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;
                const float * y = src_y_host + (size_t) i * AIT5V_BLOCK_K;
                std::memcpy(cw, coarse.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
                float * error = nullptr;
                if (do_ldlq && bi + 1 < n_blk) {
                    error = gpu_ldlq_resident ? errors.data() + (size_t) i * AIT5V_BLOCK_K : E_all.data() + (size_t) r * K + (size_t) bi * AIT5V_BLOCK_K;
                }
                const bool dead_row = (row_w_gpu != nullptr && row_w_gpu[(size_t) r] >= 0.0f && row_w_gpu[(size_t) r] <= opts.dead_row_eps);
                const float * y_fit = y;
                float y_sink_buf[AIT5V_BLOCK_K];
                if (do_sink && scales[i] > 0.0f && !dead_row) {
                    const uint8_t * dc_blk = opts.dead_col_mask + (size_t) bi * AIT5V_BLOCK_K;
                    bool any_dead = false;
                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                        if (dc_blk[c]) { any_dead = true; break; }
                    }
                    if (any_dead) {
                        double e2 = 0.0;
                        for (int c = 0; c < AIT5V_BLOCK_K; ++c) e2 += (double) y[c] * (double) y[c];
                        const float abs_cap = opts.sink_cap * (float) std::sqrt(e2 / (double) AIT5V_BLOCK_K);
                        if (abs_cap > 0.0f && std::isfinite(abs_cap)) {
                            std::memcpy(y_sink_buf, y, sizeof(y_sink_buf));
                            uint16_t tmp_dh = 0u;
                            const int n_fine = (F_BITS == 2) ? 4 : 8;
                            const int step_delta = (F_BITS == 2) ? AIT4V_DELTA : AIT5V_DELTA;
                            const int centre_i = (F_BITS == 2) ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
                            for (int sit = 0; sit < 2; ++sit) {
                                if (!ait5v_finish_row(y_sink_buf, metric, scales[i], cw, fw, tmp_dh, W_blk.data() + (size_t) r * AIT5V_BLOCK_K, nullptr, F_BITS)) {
                                    failed = 1;
                                    break;
                                }
                                const float sc_cur = ai4_fp16_to_fp32(tmp_dh);
                                float q_cur[AIT5V_BLOCK_K];
                                for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
                                    const uint32_t cword = ait5v_coarse_u32(ait5v_get_state(cw, s), s & 3);
                                    for (int e = 0; e < 4; ++e) {
                                        const int idx = 4 * s + e;
                                        const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255) - centre_i;
                                        int best_j = 0;
                                        double best_d = INFINITY;
                                        for (int j = 0; j < n_fine; ++j) {
                                            const double d = (double) y_sink_buf[idx] - (double) (base + j * step_delta) * (double) sc_cur;
                                            if (d * d < best_d) { best_d = d * d; best_j = j; }
                                        }
                                        q_cur[idx] = (float) (base + best_j * step_delta) * sc_cur;
                                    }
                                }
                                for (int sub = 0; sub < 2; ++sub) {
                                    ai4_v3_nullspace_sink_step_cpu(
                                        y + sub * 256, q_cur + sub * 256, 256,
                                        dc_blk + sub * 256, abs_cap, y_sink_buf + sub * 256, nullptr);
                                }
                            }
                            if (!failed) {
                                y_fit = y_sink_buf;
                                for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                                    if (dc_blk[c]) ++local_sink_cols;
                                }
                            }
                        }
                    }
                }
                if (!failed && !ait5v_finish_row(y_fit, metric, scales[i], cw, fw, dh[sr], W_blk.data() + (size_t) r * AIT5V_BLOCK_K, error, F_BITS)) failed = 1;
            }
            if (opts.sink_count_out) *opts.sink_count_out += local_sink_cols;
            if (failed) {
                cleanup();
                return -1;
            }
            if (gpu_ldlq_resident && bi + 1 < n_blk &&
                cudaMemcpy2D(d_E + (size_t) r0 * K + (size_t) bi * AIT5V_BLOCK_K, (size_t) K * sizeof(float), errors.data(),
                             AIT5V_BLOCK_K * sizeof(float), AIT5V_BLOCK_K * sizeof(float), bc, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -6;
            }
        }
    }

    cleanup();
    if (elapsed_ms) {
        *elapsed_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

// =================================================================================================
// Fast upgraded CUDA encoder implementation
// =================================================================================================

template <int F_BITS>
static int aitv_cuda_encode_tensor_impl(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    if (use_legacy_enc()) {
        return aitv_cuda_encode_tensor_legacy_impl<F_BITS>(
            W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, u512_panels);
    }
    if (!W_host || !dst_host || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) {
        return -1;
    }
    constexpr int FW_WORDS = enc_fw_words<F_BITS>();
    constexpr int BLK_B    = enc_blk_bytes<F_BITS>();
    const int64_t n_blk    = K / AIT5V_BLOCK_K;
    const size_t  slab_b   = (size_t) n_blk * (size_t) BLK_B;
    const int64_t n_slabs  = M / AIT5V_SLAB_ROWS;
    const size_t  out_bytes = (size_t) n_slabs * slab_b;
    if (dst_nbytes < out_bytes) return -2;
    if (keep <= 0) keep = 1024;
    if (keep > ENC_MAX_K) keep = ENC_MAX_K;
    if (starts <= 0) starts = 1;
    if (starts > 4) starts = 4;
    if (plan && (plan->K != K || plan->rb != 256 || plan->blk_w != 128 || (!plan->is_diag_only && plan->U_rot.size() != (size_t) K * K))) return -1;

    const auto t0 = std::chrono::steady_clock::now();

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -3;
    DeviceScratchCache & cache = get_device_cache(dev);
    std::lock_guard<std::mutex> dev_lk(cache.mu);
    cache.init_if_needed(dev);
    if (!cache.d_err) return -3;

    const bool do_ldlq   = (plan != nullptr && !plan->is_diag_only && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    const bool use_col_w = (plan != nullptr && opts.hess_scale);
    const bool do_sink   = (opts.dead_col_mask != nullptr && opts.sink_cap > 0.0f && opts.sink_n_obs >= opts.sink_min_obs);
    const bool use_gpu_finish = !do_sink;

    // 0. Optional dead-row fast-skip mask (matches ait5v_encode_cpu.cpp Mechanism A)
    const uint8_t * d_dead_row_ptr = nullptr;
    if (opts.row_w && opts.row_w_len >= M) {
        bool any_dead_row = false;
        cache.h_dead_row.assign((size_t) M, 0u);
        for (int64_t r = 0; r < M; ++r) {
            if (opts.row_w[(size_t) r] >= 0.0f && opts.row_w[(size_t) r] <= opts.dead_row_eps) {
                cache.h_dead_row[(size_t) r] = 1u;
                any_dead_row = true;
            }
        }
        if (any_dead_row) {
            if (!cache.ensure_buf(&cache.d_dead_row, &cache.cap_dead_row_bytes, (size_t) M)) return -3;
            if (cudaMemcpyAsync(cache.d_dead_row, cache.h_dead_row.data(), (size_t) M, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
            d_dead_row_ptr = cache.d_dead_row;
        }
    }

    // 1. Precompute column weights for all blocks (tiny: n_blk * 512 floats)
    if (use_col_w) {
        cache.h_col_w.resize((size_t) n_blk * AIT5V_BLOCK_K);
        for (int64_t bi = 0; bi < n_blk; ++bi) {
            if (!ait5v_compute_block_col_weights(plan, bi, cache.h_col_w.data() + (size_t) bi * AIT5V_BLOCK_K)) {
                return -1;
            }
        }
        const size_t cw_bytes = cache.h_col_w.size() * sizeof(float);
        if (!cache.ensure_buf(&cache.d_col_w, &cache.cap_col_w_bytes, cw_bytes)) {
            return -3;
        }
        if (cudaMemcpy(cache.d_col_w, cache.h_col_w.data(), cw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return -4;
        }
    }

    // 2. Upload optional pis_inv to GPU
    const float * d_pis_ptr = nullptr;
    if (pis_host) {
        cache.h_pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) {
            cache.h_pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
        }
        const size_t pis_bytes = (size_t) K * sizeof(float);
        if (!cache.ensure_buf(&cache.d_pis_inv, &cache.cap_pis_bytes, pis_bytes)) return -3;
        if (cudaMemcpy(cache.d_pis_inv, cache.h_pis_inv.data(), pis_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
        d_pis_ptr = cache.d_pis_inv;
    }

    // 3. Determine whether full rotated matrix fits on GPU (for in-place H256 rotation + zero-copy LDLQ/no-LDLQ)
    const size_t w_bytes = (size_t) M * (size_t) K * sizeof(float);
    size_t free_b = 0, total_b = 0;
    const bool have_meminfo = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0);
    const size_t reserve = have_meminfo ? std::max<size_t>(1024ULL << 20, total_b / 8u) : (1024ULL << 20);
    const size_t usable_extra = (have_meminfo && free_b > reserve) ? (size_t) ((double) (free_b - reserve) * 0.65) : (256ULL << 20);

    bool gpu_wrot_resident = (cache.d_Wrot && cache.cap_Wrot_bytes >= w_bytes) ||
                             (have_meminfo && free_b > reserve && (w_bytes <= usable_extra / 2u || w_bytes <= (512ULL << 20)));
    if (gpu_wrot_resident && !cache.ensure_buf(&cache.d_Wrot, &cache.cap_Wrot_bytes, w_bytes)) {
        gpu_wrot_resident = false;
    }

    // Determine GPU LDLQ error buffer residency dynamically from live free VRAM
    bool gpu_ldlq_resident = false;
    if (do_ldlq && gpu_wrot_resident && cache.cublas != nullptr) {
        const size_t usable_after_w = safe_usable_extra_bytes();
        const bool already_fits = (cache.d_E && cache.cap_E_bytes >= w_bytes);
        if (already_fits || w_bytes <= usable_after_w) {
            gpu_ldlq_resident = cache.ensure_buf(&cache.d_E, &cache.cap_E_bytes, w_bytes);
        }
    }
    // Keep W and E residency consistent: if LDLQ falls back to host E, rotate W on host too
    // so host feedback (h_W_blk -> h_Y_fb) is always populated and uploaded without skipping LDLQ.
    if (do_ldlq && !gpu_ldlq_resident) {
        if (gpu_wrot_resident && cache.d_Wrot) {
            cudaFree(cache.d_Wrot);
            cache.d_Wrot = nullptr;
            cache.cap_Wrot_bytes = 0;
        }
        gpu_wrot_resident = false;
    }

    // Clear device error flag
    if (cudaMemsetAsync(cache.d_err, 0, sizeof(int), 0) != cudaSuccess) return -4;

    if (gpu_wrot_resident) {
        if (cudaMemcpyAsync(cache.d_Wrot, W_host, w_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
        const int64_t n_b256 = ((int64_t) M * K) / 256;
        const int64_t bpr    = K / 256;
        constexpr int W_PER_CTA = 8; // 256 threads = 8 warps
        const int grid = (int) ((n_b256 + W_PER_CTA - 1) / W_PER_CTA);
        k_ait5v_rotate_h256<<<grid, 256>>>(cache.d_Wrot, d_pis_ptr, n_b256, bpr, cache.d_err);
        if (cudaGetLastError() != cudaSuccess) return -5;
    } else {
        // Rare ultra-huge tensor fallback: rotate on CPU
        cache.h_W_rot.resize((size_t) M * (size_t) K);
        ai4_v3_rotate_matrix_cpu(W_host, cache.h_W_rot.data(), M, K, 256, pis_host ? cache.h_pis_inv.data() : nullptr);
        for (float v : cache.h_W_rot) if (!std::isfinite(v)) return -1;
    }

    // 4. Upload full S_512 metric once per unique plan/K/size if GPU metric refit is active
    const double * d_metric_all = nullptr;
    if (use_col_w && use_gpu_finish) {
        const size_t met_bytes = plan->S_512.size() * sizeof(double);
        const uint64_t met_fp = sample_fingerprint(plan->S_512.data(), met_bytes);
        const bool same_met = cache.metric_valid &&
                              cache.metric_plan_ptr == plan &&
                              cache.metric_K == K &&
                              cache.metric_src_ptr == plan->S_512.data() &&
                              cache.metric_bytes == met_bytes &&
                              cache.metric_fp == met_fp &&
                              cache.d_metric != nullptr &&
                              cache.cap_metric_bytes >= met_bytes;
        if (!same_met) {
            if (cache.ensure_buf(&cache.d_metric, &cache.cap_metric_bytes, met_bytes)) {
                if (cudaMemcpyAsync(cache.d_metric, plan->S_512.data(), met_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                    cache.metric_valid = false;
                    return -4;
                }
                cache.metric_plan_ptr = plan;
                cache.metric_K        = K;
                cache.metric_src_ptr  = plan->S_512.data();
                cache.metric_bytes    = met_bytes;
                cache.metric_fp       = met_fp;
                cache.metric_valid    = true;
            } else {
                cache.metric_valid = false;
            }
        }
        if (cache.metric_valid) d_metric_all = cache.d_metric;
    }

    // 5. Ensure packed output slab buffer on GPU when GPU finish kernel is active.
    // Never leave final_on_gpu enabled when W or a required LDLQ E buffer is host-resident,
    // because h_W_blk is only allocated/filled when !final_on_gpu.
    bool final_on_gpu = use_gpu_finish && gpu_wrot_resident && (!do_ldlq || gpu_ldlq_resident) &&
                        (!use_col_w || d_metric_all != nullptr);
    if (final_on_gpu) {
        if (!cache.ensure_buf(&cache.d_out, &cache.cap_out_bytes, out_bytes)) {
            final_on_gpu = false;
        }
    }

    // 6. Dynamic wave & chunk sizing from hardware multiProcessorCount + live free VRAM
    const bool legacy_beam = use_legacy_beam();
    int occ_blocks;
    if (legacy_beam) {
        occ_blocks = (F_BITS == 2) ? cache.occ_blocks_f2 : cache.occ_blocks_f3;
    } else if (keep <= 256) {
        occ_blocks = (F_BITS == 2) ? cache.occ_blocks_v2_f2_k256 : cache.occ_blocks_v2_f3_k256;
    } else {
        occ_blocks = (F_BITS == 2) ? cache.occ_blocks_v2_f2_k1024 : cache.occ_blocks_v2_f3_k1024;
    }
    const int64_t full_wave = (int64_t) cache.sm_count * (int64_t) std::max(1, occ_blocks);
    const int64_t total_work = do_ldlq ? M : (M * n_blk);
    const int64_t target_waves = do_ldlq ? 4 : 6;
    int64_t desired_B = std::min<int64_t>(total_work, full_wave * target_waves);

    const size_t usable_wave = safe_usable_extra_bytes();
    const size_t cur_pool    = cache.wave_pool_bytes();
    const size_t max_pool    = have_meminfo ? std::max<size_t>(2ULL << 30, total_b / 4u) : (2ULL << 30);
    const size_t allowed_pool = std::min<size_t>(max_pool, cur_pool + usable_wave);
    const int64_t existing_B = cache.existing_wave_cap_B(keep, legacy_beam);

    int64_t chunk_max = desired_B;
    if (chunk_max > existing_B) {
        const size_t need_pool = calc_wave_bytes(chunk_max, keep, legacy_beam);
        if (need_pool > allowed_pool) {
            const size_t per_b = calc_wave_bytes(1, keep, legacy_beam);
            const int64_t fit_B = (per_b > 0) ? (int64_t) (allowed_pool / per_b) : 0;
            chunk_max = std::max<int64_t>(std::min<int64_t>(total_work, existing_B), std::min<int64_t>(chunk_max, fit_B));
            if (chunk_max < 1) {
                // Emergency low-VRAM fallback: trim optional caches and switch cleanly to CPU-rotate/finish path
                const bool had_gpu_wrot = gpu_wrot_resident;
                cache.trim_optional();
                gpu_wrot_resident = false;
                gpu_ldlq_resident = false;
                final_on_gpu      = false;
                d_metric_all      = nullptr;
                const size_t emerg_bytes = safe_usable_extra_bytes(256ULL << 20);
                chunk_max = std::min<int64_t>(total_work, (per_b > 0) ? (int64_t) (emerg_bytes / per_b) : 0);
                if (chunk_max < 1) return -3;
                if (had_gpu_wrot) {
                    // Populate CPU rotated weights since d_Wrot was just freed
                    cache.h_W_rot.resize((size_t) M * (size_t) K);
                    ai4_v3_rotate_matrix_cpu(W_host, cache.h_W_rot.data(), M, K, 256, pis_host ? cache.h_pis_inv.data() : nullptr);
                    for (float v : cache.h_W_rot) if (!std::isfinite(v)) return -1;
                }
            }
        }
    }
    chunk_max = std::max<int64_t>(1, std::min<int64_t>(total_work, chunk_max));

    const size_t max_tr = (size_t) keep * 256u;
    if (!cache.ensure_buf(&cache.d_sc,    &cache.cap_sc_bytes,    (size_t) chunk_max * sizeof(float)) ||
        (legacy_beam && !cache.ensure_buf(&cache.d_gcost, &cache.cap_gcost_bytes, (size_t) chunk_max * max_tr * sizeof(uint32_t))) ||
        (legacy_beam && !cache.ensure_buf(&cache.d_gtag,  &cache.cap_gtag_bytes,  (size_t) chunk_max * max_tr * sizeof(uint32_t))) ||
        ((legacy_beam || keep > 256)  && !cache.ensure_buf(&cache.d_hs, &cache.cap_hs_bytes, (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint32_t))) ||
        ((legacy_beam || keep <= 256) && !cache.ensure_buf(&cache.d_hp, &cache.cap_hp_bytes, (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint16_t))) ||
        !cache.ensure_buf(&cache.d_midg,  &cache.cap_midg_bytes,  (size_t) chunk_max * sizeof(uint32_t)) ||
        !cache.ensure_buf(&cache.d_syms,  &cache.cap_syms_bytes,  (size_t) chunk_max * ENC_NSTEPS) ||
        !cache.ensure_buf(&cache.d_bsyms, &cache.cap_bsyms_bytes, (size_t) chunk_max * ENC_NSTEPS) ||
        !cache.ensure_buf(&cache.d_cost,  &cache.cap_cost_bytes,  (size_t) chunk_max * sizeof(float)) ||
        !cache.ensure_buf(&cache.d_bcost, &cache.cap_bcost_bytes, (size_t) chunk_max * sizeof(float))) {
        return -3;
    }

    auto launch_beam_pair = [&](const float * d_Y_ptr, const float * d_cw_ptr, int bc_val, int n_blk_val,
                                int64_t work_off_val, int64_t r0_val, int roll0_val, int roll1_val, bool skip_dead_ms) {
        if (legacy_beam) {
            k_aitv_enc_beam_pass<F_BITS><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, nullptr, nullptr, bc_val, keep, roll1_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_gcost, cache.d_gtag, cache.d_hs, cache.d_hp, cache.d_midg, nullptr, nullptr);
            k_aitv_enc_beam_pass<F_BITS><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, cache.d_midg, cache.d_midg, bc_val, keep, roll0_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_gcost, cache.d_gtag, cache.d_hs, cache.d_hp, nullptr, cache.d_syms, cache.d_cost);
        } else if (keep <= 256) {
            k_aitv_enc_beam_pass_v2<F_BITS, 256, uint16_t, 3><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, nullptr, nullptr, bc_val, keep, roll1_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_hp, cache.d_midg, nullptr, nullptr);
            k_aitv_enc_beam_pass_v2<F_BITS, 256, uint16_t, 3><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, cache.d_midg, cache.d_midg, bc_val, keep, roll0_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_hp, nullptr, cache.d_syms, cache.d_cost);
        } else {
            k_aitv_enc_beam_pass_v2<F_BITS, 1024, uint32_t, 2><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, nullptr, nullptr, bc_val, keep, roll1_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_hs, cache.d_midg, nullptr, nullptr);
            k_aitv_enc_beam_pass_v2<F_BITS, 1024, uint32_t, 2><<<bc_val, ENC_NT>>>(
                d_Y_ptr, d_cw_ptr, cache.d_sc, cache.d_midg, cache.d_midg, bc_val, keep, roll0_val, n_blk_val, work_off_val,
                d_dead_row_ptr, r0_val, skip_dead_ms,
                cache.d_hs, nullptr, cache.d_syms, cache.d_cost);
        }
    };

    // Separate d_Y buffer is needed whenever Path B runs: do_ldlq, !gpu_wrot_resident, or !final_on_gpu (e.g. do_sink).
    const bool need_dY = (do_ldlq || !gpu_wrot_resident || !final_on_gpu);
    if (need_dY && !cache.ensure_buf(&cache.d_Y, &cache.cap_Y_bytes, (size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float))) {
        return -3;
    }

    const float * d_col_w_all = use_col_w ? cache.d_col_w : nullptr;
    constexpr int FIN_L2_W = 8; // 8 warps = 256 threads per CTA

    // Helper: host finish fallback (only used when do_sink or ultra-huge fallback)
    auto host_finish_rows = [&](int bc, int64_t r0, int64_t bi, const float * src_y_host, const float * raw_blk_host,
                                float * E_all_ptr, bool write_err_dE, int64_t n_blk_val, int64_t work_off) -> int {
        cache.h_coarse.resize((size_t) bc * AIT5V_COARSE_ROW_WORDS);
        cache.h_scales.resize((size_t) bc);
        if (cudaMemcpy(cache.h_coarse.data(), cache.d_bsyms, (size_t) bc * AIT5V_STEPS_PER_BLOCK, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(cache.h_scales.data(), cache.d_sc, (size_t) bc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return -5;
        }
        const bool need_err_host = (do_ldlq && bi + 1 < n_blk);
        std::vector<float> err_tmp;
        if (write_err_dE && need_err_host) err_tmp.resize((size_t) bc * AIT5V_BLOCK_K);
        const float * row_w_gpu = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;
        uint64_t local_sink_cols = 0u;
        int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed) reduction(+:local_sink_cols)
#endif
        for (int i = 0; i < bc; ++i) {
            const int64_t r  = (n_blk_val > 0) ? (r0 + (work_off + i) / n_blk_val) : (r0 + i);
            const int64_t cbi = (n_blk_val > 0) ? ((work_off + i) % n_blk_val) : bi;
            const int sr = (int) (r % AIT5V_SLAB_ROWS);
            uint8_t * blk = dst_host + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) cbi * BLK_B;
            uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
            uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
            uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;
            const float * y = src_y_host + (size_t) i * AIT5V_BLOCK_K;
            const float * raw_r = raw_blk_host + (size_t) r * AIT5V_BLOCK_K;
            const double * metric = use_col_w ? plan->S_512.data() + cbi * AIT5V_BLOCK_K * AIT5V_BLOCK_K : nullptr;
            std::memcpy(cw, cache.h_coarse.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
            float * error = nullptr;
            if (need_err_host) {
                error = write_err_dE ? (err_tmp.data() + (size_t) i * AIT5V_BLOCK_K)
                                     : (E_all_ptr + (size_t) r * K + (size_t) cbi * AIT5V_BLOCK_K);
            }
            const bool dead_row = (row_w_gpu != nullptr && row_w_gpu[(size_t) r] >= 0.0f && row_w_gpu[(size_t) r] <= opts.dead_row_eps);
            const float * y_fit = y;
            float y_sink_buf[AIT5V_BLOCK_K];
            if (do_sink && cache.h_scales[i] > 0.0f && !dead_row) {
                const uint8_t * dc_blk = opts.dead_col_mask + (size_t) cbi * AIT5V_BLOCK_K;
                bool any_dead = false;
                for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                    if (dc_blk[c]) { any_dead = true; break; }
                }
                if (any_dead) {
                    double e2 = 0.0;
                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) e2 += (double) y[c] * (double) y[c];
                    const float abs_cap = opts.sink_cap * (float) std::sqrt(e2 / (double) AIT5V_BLOCK_K);
                    if (abs_cap > 0.0f && std::isfinite(abs_cap)) {
                        std::memcpy(y_sink_buf, y, sizeof(y_sink_buf));
                        uint16_t tmp_dh = 0u;
                        const int n_fine = (F_BITS == 2) ? 4 : 8;
                        const int step_delta = (F_BITS == 2) ? AIT4V_DELTA : AIT5V_DELTA;
                        const int centre_i = (F_BITS == 2) ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
                        for (int sit = 0; sit < 2; ++sit) {
                            if (!ait5v_finish_row(y_sink_buf, metric, cache.h_scales[i], cw, fw, tmp_dh, raw_r, nullptr, F_BITS)) {
                                failed = 1;
                                break;
                            }
                            const float sc_cur = ai4_fp16_to_fp32(tmp_dh);
                            float q_cur[AIT5V_BLOCK_K];
                            for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
                                const uint32_t cword = ait5v_coarse_u32(ait5v_get_state(cw, s), s & 3);
                                for (int e = 0; e < 4; ++e) {
                                    const int idx = 4 * s + e;
                                    const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255) - centre_i;
                                    int best_j = 0;
                                    double best_d = INFINITY;
                                    for (int j = 0; j < n_fine; ++j) {
                                        const double d = (double) y_sink_buf[idx] - (double) (base + j * step_delta) * (double) sc_cur;
                                        if (d * d < best_d) { best_d = d * d; best_j = j; }
                                    }
                                    q_cur[idx] = (float) (base + best_j * step_delta) * sc_cur;
                                }
                            }
                            for (int sub = 0; sub < 2; ++sub) {
                                ai4_v3_nullspace_sink_step_cpu(
                                    y + sub * 256, q_cur + sub * 256, 256,
                                    dc_blk + sub * 256, abs_cap, y_sink_buf + sub * 256, nullptr);
                            }
                        }
                        if (!failed) {
                            y_fit = y_sink_buf;
                            for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                                if (dc_blk[c]) ++local_sink_cols;
                            }
                        }
                    }
                }
            }
            if (!failed && !ait5v_finish_row(y_fit, metric, cache.h_scales[i], cw, fw, dh[sr], raw_r, error, F_BITS)) failed = 1;
        }
        if (opts.sink_count_out) *opts.sink_count_out += local_sink_cols;
        if (failed) return -1;
        if (write_err_dE && need_err_host) {
            if (cudaMemcpy2D(cache.d_E + (size_t) r0 * K + (size_t) bi * AIT5V_BLOCK_K, (size_t) K * sizeof(float),
                             err_tmp.data(), AIT5V_BLOCK_K * sizeof(float), AIT5V_BLOCK_K * sizeof(float), bc,
                             cudaMemcpyHostToDevice) != cudaSuccess) {
                return -6;
            }
        }
        return 0;
    };

    // =============================================================================================
    // FAST PATH A: !do_ldlq -> encode ALL n_blk 512-col blocks in parallel across bc * n_blk CTAs!
    // =============================================================================================
    if (!do_ldlq && gpu_wrot_resident && final_on_gpu) {
        for (int64_t work0 = 0; work0 < total_work; work0 += chunk_max) {
            const int bc = (int) std::min<int64_t>(chunk_max, total_work - work0);
            const float * d_Y_cur = cache.d_Wrot + (size_t) work0 * AIT5V_BLOCK_K;

            const int sg = (bc + FIN_L2_W - 1) / FIN_L2_W;
            k_ait5v_initial_scale<<<sg, 256>>>(d_Y_cur, d_col_w_all, bc, (int) n_blk, work0, enc_def_unit<F_BITS>(), cache.d_sc, cache.d_err);

            for (int st = 0; st < starts; ++st) {
                const int roll0 = ((st * ENC_NSTEPS) / starts) & ~3;
                const int roll1 = (roll0 + ENC_NSTEPS / 2) & 127;

                launch_beam_pair(d_Y_cur, d_col_w_all, bc, (int) n_blk, work0, 0, roll0, roll1, st > 0);

                if (starts == 1) {
                    std::swap(cache.d_syms, cache.d_bsyms);
                } else {
                    const int mg = (bc + 255) / 256;
                    k_ait5v_merge_starts<<<mg, 256>>>(cache.d_syms, cache.d_cost, bc, st == 0, cache.d_bsyms, cache.d_bcost);
                }
            }

            if (!use_col_w) {
                k_ait5v_finish_row_l2<F_BITS><<<sg, 256>>>(
                    d_Y_cur, nullptr, cache.d_sc, cache.d_bsyms, cache.d_out,
                    bc, 0, 0, (int) n_blk, work0, slab_b, K, nullptr, false, cache.d_err);
            } else {
                // Single batched 2D launch: blockIdx.y = bi keeps all CTAs sharing each 2 MiB S_512[bi]
                // grouped together in L2 cache (replaces up to 16,384 serial 1-CTA launches!).
                const int rows_per_bi = (int) ((bc + n_blk - 1) / n_blk) + 1;
                const dim3 mgrid((unsigned) rows_per_bi, (unsigned) n_blk);
                k_ait5v_finish_row_metric<F_BITS><<<mgrid, 256>>>(
                    d_Y_cur, nullptr, d_metric_all, cache.d_sc, cache.d_bsyms, cache.d_out,
                    bc, 0, 0, (int) n_blk, work0, slab_b, K, nullptr, false, cache.d_err);
            }
            if (cudaGetLastError() != cudaSuccess) return -5;
        }
    } else {
        // =========================================================================================
        // PATH B: do_ldlq (exact left-to-right column block order) OR sink/huge fallback
        // =========================================================================================
        if (do_ldlq) {
            // Validate & bind persistent multi-block d_Upanel cache (invalidated on ANY plan/panel/size/content change!)
            const uint64_t cur_plan_fp = hash_matrix_diag_and_samples(plan);
            const bool same_binding =
                (cache.panel_plan_ptr == plan) &&
                (cache.panel_vec_ptr  == u512_panels) &&
                (cache.panel_urot_ptr == (plan ? plan->U_rot.data() : nullptr)) &&
                (cache.panel_urot_sz  == (plan ? plan->U_rot.size() : 0u)) &&
                (cache.panel_s512_ptr == (plan ? plan->S_512.data() : nullptr)) &&
                (cache.panel_s512_sz  == (plan ? plan->S_512.size() : 0u)) &&
                (cache.panel_K        == K) &&
                (cache.panel_plan_fp  == cur_plan_fp) &&
                ((int64_t) cache.panels.size() == n_blk);
            if (!same_binding) {
                cache.free_panel_cache();
                cache.invalidate_one_panel();
                cache.panel_plan_ptr = plan;
                cache.panel_vec_ptr  = u512_panels;
                cache.panel_urot_ptr = plan ? plan->U_rot.data() : nullptr;
                cache.panel_urot_sz  = plan ? plan->U_rot.size() : 0u;
                cache.panel_s512_ptr = plan ? plan->S_512.data() : nullptr;
                cache.panel_s512_sz  = plan ? plan->S_512.size() : 0u;
                cache.panel_K        = K;
                cache.panel_plan_fp  = cur_plan_fp;
                cache.panels.resize((size_t) n_blk);
            }
            if (!gpu_ldlq_resident) {
                cache.h_E_all.assign((size_t) M * (size_t) K, 0.0f);
                cache.h_Y_fb.resize((size_t) M * AIT5V_BLOCK_K);
            }
        }
        if (!final_on_gpu) {
            std::memset(dst_host, 0, out_bytes);
            cache.h_W_blk.resize((size_t) M * AIT5V_BLOCK_K);
        }

        const float one_f = 1.0f;

        for (int64_t bi = 0; bi < n_blk; ++bi) {
            const float * d_col_w_bi = d_col_w_all ? (d_col_w_all + (size_t) bi * AIT5V_BLOCK_K) : nullptr;
            const double * d_metric_bi = d_metric_all ? (d_metric_all + (size_t) bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K) : nullptr;

            if (!final_on_gpu) {
                if (gpu_wrot_resident) {
                    // Copy block bi from d_Wrot only if host finish needs raw_blk
                    if (cudaMemcpy2D(cache.h_W_blk.data(), AIT5V_BLOCK_K * sizeof(float),
                                     cache.d_Wrot + (size_t) bi * AIT5V_BLOCK_K, (size_t) K * sizeof(float),
                                     AIT5V_BLOCK_K * sizeof(float), (size_t) M, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return -4;
                    }
                } else {
                    for (int64_t r = 0; r < M; ++r) {
                        std::memcpy(cache.h_W_blk.data() + (size_t) r * AIT5V_BLOCK_K,
                                    cache.h_W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                                    AIT5V_BLOCK_K * sizeof(float));
                    }
                }
            }

            // Resolve cached d_Upanel[bi] for cublasSgemm LDLQ accumulation
            float * d_Upanel_cur = nullptr;
            if (do_ldlq && bi > 0) {
                if (gpu_ldlq_resident) {
                    const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi &&
                                                     (int64_t) (*u512_panels)[(size_t) bi].size() == bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K)
                        ? &(*u512_panels)[(size_t) bi] : nullptr;
                    const size_t need_u = (size_t) bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K * sizeof(float);
                    CachedPanel & cp = cache.panels[(size_t) bi];

                    if (up) {
                        const uint64_t up_fp = sample_fingerprint(up->data(), need_u);
                        if (cp.valid && cp.d_ptr && cp.d_cap_bytes >= need_u &&
                            cp.src_ptr == up->data() && cp.src_bytes == need_u && cp.fp == up_fp) {
                            d_Upanel_cur = cp.d_ptr;
                        } else if (cache.one_panel_bi == bi && cache.d_Upanel_one && cache.cap_Upanel_one >= need_u &&
                                   cache.one_panel_src == up->data() && cache.one_panel_bytes == need_u && cache.one_panel_fp == up_fp) {
                            d_Upanel_cur = cache.d_Upanel_one;
                        } else {
                            // Prefer per-bi slot if VRAM permits; otherwise reuse single panel buffer
                            const size_t avail = safe_usable_extra_bytes();
                            bool cached_per_bi = (cp.d_ptr && cp.d_cap_bytes >= need_u) || (need_u <= avail);
                            if (cached_per_bi && cache.ensure_buf(&cp.d_ptr, &cp.d_cap_bytes, need_u)) {
                                if (cudaMemcpyAsync(cp.d_ptr, up->data(), need_u, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
                                cp.src_ptr = up->data();
                                cp.src_bytes = need_u;
                                cp.fp = up_fp;
                                cp.valid = true;
                                d_Upanel_cur = cp.d_ptr;
                            } else {
                                if (!cache.ensure_buf(&cache.d_Upanel_one, &cache.cap_Upanel_one, need_u)) return -3;
                                if (cudaMemcpyAsync(cache.d_Upanel_one, up->data(), need_u, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
                                cache.one_panel_bi = bi;
                                cache.one_panel_src = up->data();
                                cache.one_panel_bytes = need_u;
                                cache.one_panel_fp = up_fp;
                                d_Upanel_cur = cache.d_Upanel_one;
                            }
                        }
                    } else {
                        // u512_panels == nullptr: cache built panel per-bi keyed to plan fingerprint
                        if (cp.valid && cp.d_ptr && cp.d_cap_bytes >= need_u && cp.src_ptr == nullptr && cp.src_bytes == need_u && cp.fp == cache.panel_plan_fp) {
                            d_Upanel_cur = cp.d_ptr;
                        } else {
                            if (!ait5v_build_u512_panel(plan, bi, K, cache.h_Upanel_tmp)) return -1;
                            const size_t avail = safe_usable_extra_bytes();
                            bool cached_per_bi = (cp.d_ptr && cp.d_cap_bytes >= need_u) || (need_u <= avail);
                            if (cached_per_bi && cache.ensure_buf(&cp.d_ptr, &cp.d_cap_bytes, need_u)) {
                                if (cudaMemcpyAsync(cp.d_ptr, cache.h_Upanel_tmp.data(), need_u, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
                                cp.src_ptr = nullptr;
                                cp.src_bytes = need_u;
                                cp.fp = cache.panel_plan_fp;
                                cp.valid = true;
                                d_Upanel_cur = cp.d_ptr;
                            } else {
                                if (!cache.ensure_buf(&cache.d_Upanel_one, &cache.cap_Upanel_one, need_u)) return -3;
                                if (cudaMemcpyAsync(cache.d_Upanel_one, cache.h_Upanel_tmp.data(), need_u, cudaMemcpyHostToDevice, 0) != cudaSuccess) return -4;
                                cache.one_panel_bi = bi;
                                cache.one_panel_src = nullptr;
                                cache.one_panel_bytes = need_u;
                                cache.one_panel_fp = cache.panel_plan_fp;
                                d_Upanel_cur = cache.d_Upanel_one;
                            }
                        }
                    }
                } else {
                    std::memcpy(cache.h_Y_fb.data(), cache.h_W_blk.data(), (size_t) M * AIT5V_BLOCK_K * sizeof(float));
                    const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi) ? &(*u512_panels)[(size_t) bi] : nullptr;
                    ait5v_apply_ldlq_feedback_cpu(plan, bi, M, K, cache.h_E_all.data(), cache.h_Y_fb.data(), up);
                }
            }

            const int64_t r_step = do_ldlq ? chunk_max : std::max<int64_t>(1, chunk_max);
            for (int64_t r0 = 0; r0 < M; r0 += r_step) {
                const int bc = (int) std::min<int64_t>(r_step, M - r0);
                if (gpu_wrot_resident) {
                    if (cudaMemcpy2DAsync(cache.d_Y, AIT5V_BLOCK_K * sizeof(float),
                                          cache.d_Wrot + (size_t) r0 * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                                          (size_t) K * sizeof(float),
                                          AIT5V_BLOCK_K * sizeof(float), (size_t) bc,
                                          cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                        return -4;
                    }
                } else {
                    const float * src_h = (do_ldlq && bi > 0 && !gpu_ldlq_resident)
                        ? (cache.h_Y_fb.data() + (size_t) r0 * AIT5V_BLOCK_K)
                        : (cache.h_W_blk.data() + (size_t) r0 * AIT5V_BLOCK_K);
                    if (cudaMemcpyAsync(cache.d_Y, src_h, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                        return -4;
                    }
                }

                if (do_ldlq && bi > 0 && gpu_ldlq_resident) {
                    // Row-major: Y[bc, 512] += E[bc, prev_K] * U_panel[prev_K, 512]
                    // Col-major cuBLAS: Y_T[512, bc] += U_panel_T[512, prev_K] * E_T[prev_K, bc]
                    const int prev_K = (int) (bi * AIT5V_BLOCK_K);
                    const cublasStatus_t st = cublasSgemm(
                        cache.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        AIT5V_BLOCK_K, bc, prev_K,
                        &one_f,
                        d_Upanel_cur, AIT5V_BLOCK_K,
                        cache.d_E + (size_t) r0 * (size_t) K, (int) K,
                        &one_f,
                        cache.d_Y, AIT5V_BLOCK_K);
                    if (st != CUBLAS_STATUS_SUCCESS) return -5;
                }

                const int sg = (bc + FIN_L2_W - 1) / FIN_L2_W;
                k_ait5v_initial_scale<<<sg, 256>>>(cache.d_Y, d_col_w_bi, bc, 0, 0, enc_def_unit<F_BITS>(), cache.d_sc, cache.d_err);

                for (int st = 0; st < starts; ++st) {
                    const int roll0 = ((st * ENC_NSTEPS) / starts) & ~3;
                    const int roll1 = (roll0 + ENC_NSTEPS / 2) & 127;

                    launch_beam_pair(cache.d_Y, d_col_w_bi, bc, 0, 0, r0, roll0, roll1, st > 0);

                    if (starts == 1) {
                        std::swap(cache.d_syms, cache.d_bsyms);
                    } else {
                        const int mg = (bc + 255) / 256;
                        k_ait5v_merge_starts<<<mg, 256>>>(cache.d_syms, cache.d_cost, bc, st == 0, cache.d_bsyms, cache.d_bcost);
                    }
                }

                if (final_on_gpu) {
                    const bool wr_err = (do_ldlq && gpu_ldlq_resident && bi + 1 < n_blk);
                    if (!use_col_w) {
                        k_ait5v_finish_row_l2<F_BITS><<<sg, 256>>>(
                            cache.d_Y, wr_err ? cache.d_Wrot : nullptr, cache.d_sc, cache.d_bsyms, cache.d_out,
                            bc, r0, bi, 0, 0, slab_b, K, wr_err ? cache.d_E : nullptr, wr_err, cache.d_err);
                    } else {
                        k_ait5v_finish_row_metric<F_BITS><<<bc, 256>>>(
                            cache.d_Y, wr_err ? cache.d_Wrot : nullptr, d_metric_bi,
                            cache.d_sc, cache.d_bsyms, cache.d_out,
                            bc, r0, bi, 0, 0, slab_b, K, wr_err ? cache.d_E : nullptr, wr_err, cache.d_err);
                    }
                    if (cudaGetLastError() != cudaSuccess) return -5;
                } else {
                    const float * src_y_h = nullptr;
                    if (do_ldlq && bi > 0 && gpu_ldlq_resident) {
                        cache.h_targets.resize((size_t) bc * AIT5V_BLOCK_K);
                        if (cudaMemcpy(cache.h_targets.data(), cache.d_Y, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                            return -4;
                        }
                        src_y_h = cache.h_targets.data();
                    } else if (do_ldlq && bi > 0 && !gpu_ldlq_resident) {
                        src_y_h = cache.h_Y_fb.data() + (size_t) r0 * AIT5V_BLOCK_K;
                    } else {
                        src_y_h = cache.h_W_blk.data() + (size_t) r0 * AIT5V_BLOCK_K;
                    }
                    const int frc = (do_sink && use_prebeam_sink())
                        ? [&]() -> int {
                            const uint8_t * dc_blk = opts.dead_col_mask + (size_t) bi * AIT5V_BLOCK_K;
                            bool any_dead = false;
                            for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                                if (dc_blk[c]) { any_dead = true; break; }
                            }
                            if (!any_dead) {
                                return host_finish_rows(bc, r0, bi, src_y_h, cache.h_W_blk.data(), cache.h_E_all.data(), gpu_ldlq_resident, 0, 0);
                            }
                            const bool need_err_host = (do_ldlq && bi + 1 < n_blk);
                            const float * row_w_gpu = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;
                            const double * metric = use_col_w ? plan->S_512.data() + bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K : nullptr;
                            const int n_iters = prebeam_sink_iters();

                            // Pass 1 baseline already on GPU (d_bsyms, d_sc) for y_orig.
                            cache.h_coarse.resize((size_t) bc * AIT5V_COARSE_ROW_WORDS);
                            cache.h_scales.resize((size_t) bc);
                            if (cudaMemcpy(cache.h_coarse.data(), cache.d_bsyms, (size_t) bc * AIT5V_STEPS_PER_BLOCK, cudaMemcpyDeviceToHost) != cudaSuccess ||
                                cudaMemcpy(cache.h_scales.data(), cache.d_sc, (size_t) bc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                                return -5;
                            }

                            std::vector<uint32_t> best_cw((size_t) bc * AIT5V_COARSE_ROW_WORDS, 0u);
                            std::vector<uint32_t> best_fw((size_t) bc * FW_WORDS, 0u);
                            std::vector<uint16_t> best_dh((size_t) bc, 0u);
                            std::vector<double>   best_err((size_t) bc, INFINITY);
                            std::vector<float>    q_cur_all((size_t) bc * AIT5V_BLOCK_K, 0.0f);
                            std::vector<float>    y_sink_all((size_t) bc * AIT5V_BLOCK_K, 0.0f);
                            std::vector<float>    abs_caps((size_t) bc, 0.0f);
                            std::vector<uint8_t>  active_row((size_t) bc, 0u);
                            std::vector<float>    err_tmp;
                            if (gpu_ldlq_resident && need_err_host) err_tmp.resize((size_t) bc * AIT5V_BLOCK_K);

                            int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed)
#endif
                            for (int i = 0; i < bc; ++i) {
                                const int64_t r = r0 + i;
                                const float * y0 = src_y_h + (size_t) i * AIT5V_BLOCK_K;
                                const float * raw_r = cache.h_W_blk.data() + (size_t) r * AIT5V_BLOCK_K;
                                uint32_t * cw = best_cw.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS;
                                uint32_t * fw = best_fw.data() + (size_t) i * FW_WORDS;
                                std::memcpy(cw, cache.h_coarse.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
                                if (!ait5v_finish_row(y0, metric, cache.h_scales[i], cw, fw, best_dh[i], raw_r, nullptr, F_BITS)) {
                                    failed = 1;
                                    continue;
                                }
                                float * qc = q_cur_all.data() + (size_t) i * AIT5V_BLOCK_K;
                                ait5v_unpack_q_cur(cw, fw, best_dh[i], F_BITS, qc);
                                best_err[i] = ait5v_weighted_err_f64(qc, y0, metric);
                                std::memcpy(y_sink_all.data() + (size_t) i * AIT5V_BLOCK_K, y0, AIT5V_BLOCK_K * sizeof(float));
                                const bool dead_row = (row_w_gpu != nullptr && row_w_gpu[(size_t) r] >= 0.0f && row_w_gpu[(size_t) r] <= opts.dead_row_eps);
                                if (!dead_row && cache.h_scales[i] > 0.0f) {
                                    double e2 = 0.0;
                                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) e2 += (double) y0[c] * (double) y0[c];
                                    const float ac = opts.sink_cap * (float) std::sqrt(e2 / (double) AIT5V_BLOCK_K);
                                    if (ac > 0.0f && std::isfinite(ac)) {
                                        abs_caps[i] = ac;
                                        active_row[i] = 1u;
                                    }
                                }
                            }
                            if (failed) return -1;

                            // Pre-beam nullspace sink iterations: route error into dead cols BEFORE running coarse beam!
                            for (int sit = 0; sit < n_iters; ++sit) {
                                bool any_active = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_active)
#endif
                                for (int i = 0; i < bc; ++i) {
                                    if (!active_row[i]) continue;
                                    any_active = true;
                                    const float * y0 = src_y_h + (size_t) i * AIT5V_BLOCK_K;
                                    const float * qc = q_cur_all.data() + (size_t) i * AIT5V_BLOCK_K;
                                    float * ys = y_sink_all.data() + (size_t) i * AIT5V_BLOCK_K;
                                    for (int sub = 0; sub < 2; ++sub) {
                                        ai4_v3_nullspace_sink_step_cpu(
                                            y0 + sub * 256, qc + sub * 256, 256,
                                            dc_blk + sub * 256, abs_caps[i], ys + sub * 256, nullptr);
                                    }
                                }
                                if (!any_active) break;

                                if (cudaMemcpyAsync(cache.d_Y, y_sink_all.data(), (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                                    return -4;
                                }
                                k_ait5v_initial_scale<<<sg, 256>>>(cache.d_Y, d_col_w_bi, bc, 0, 0, enc_def_unit<F_BITS>(), cache.d_sc, cache.d_err);
                                for (int st = 0; st < starts; ++st) {
                                    const int roll0 = ((st * ENC_NSTEPS) / starts) & ~3;
                                    const int roll1 = (roll0 + ENC_NSTEPS / 2) & 127;
                                    launch_beam_pair(cache.d_Y, d_col_w_bi, bc, 0, 0, r0, roll0, roll1, st > 0);
                                    if (starts == 1) {
                                        std::swap(cache.d_syms, cache.d_bsyms);
                                    } else {
                                        const int mg = (bc + 255) / 256;
                                        k_ait5v_merge_starts<<<mg, 256>>>(cache.d_syms, cache.d_cost, bc, st == 0, cache.d_bsyms, cache.d_bcost);
                                    }
                                }
                                if (cudaGetLastError() != cudaSuccess ||
                                    cudaMemcpy(cache.h_coarse.data(), cache.d_bsyms, (size_t) bc * AIT5V_STEPS_PER_BLOCK, cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(cache.h_scales.data(), cache.d_sc, (size_t) bc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                                    return -5;
                                }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed)
#endif
                                for (int i = 0; i < bc; ++i) {
                                    if (!active_row[i]) continue;
                                    const int64_t r = r0 + i;
                                    const float * y0 = src_y_h + (size_t) i * AIT5V_BLOCK_K;
                                    const float * ys = y_sink_all.data() + (size_t) i * AIT5V_BLOCK_K;
                                    const float * raw_r = cache.h_W_blk.data() + (size_t) r * AIT5V_BLOCK_K;
                                    uint32_t cand_cw[AIT5V_COARSE_ROW_WORDS];
                                    uint32_t cand_fw[FW_WORDS];
                                    uint16_t cand_dh = 0u;
                                    std::memcpy(cand_cw, cache.h_coarse.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
                                    if (!ait5v_finish_row(ys, metric, cache.h_scales[i], cand_cw, cand_fw, cand_dh, raw_r, nullptr, F_BITS)) {
                                        failed = 1;
                                        continue;
                                    }
                                    float q_cand[AIT5V_BLOCK_K];
                                    ait5v_unpack_q_cur(cand_cw, cand_fw, cand_dh, F_BITS, q_cand);
                                    const double e_cand = ait5v_weighted_err_f64(q_cand, y0, metric);
                                    // Always feed candidate q into next nullspace projection; commit strictly monotonically vs y_orig!
                                    std::memcpy(q_cur_all.data() + (size_t) i * AIT5V_BLOCK_K, q_cand, sizeof(q_cand));
                                    if (e_cand < best_err[i]) {
                                        best_err[i] = e_cand;
                                        best_dh[i]  = cand_dh;
                                        std::memcpy(best_cw.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, cand_cw, AIT5V_STEPS_PER_BLOCK);
                                        std::memcpy(best_fw.data() + (size_t) i * FW_WORDS, cand_fw, (size_t) FW_WORDS * sizeof(uint32_t));
                                    }
                                }
                                if (failed) return -1;
                            }

                            // Commit winning (best_cw, best_fw, best_dh) and emit LDLQ residual from committed quant.
                            uint64_t local_sink_cols = 0u;
                            int n_dead_blk = 0;
                            for (int c = 0; c < AIT5V_BLOCK_K; ++c) if (dc_blk[c]) ++n_dead_blk;
                            for (int i = 0; i < bc; ++i) {
                                const int64_t r = r0 + i;
                                const int sr = (int) (r % AIT5V_SLAB_ROWS);
                                uint8_t * blk = dst_host + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) bi * BLK_B;
                                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                                uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
                                uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;
                                std::memcpy(cw, best_cw.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
                                std::memcpy(fw, best_fw.data() + (size_t) i * FW_WORDS, (size_t) FW_WORDS * sizeof(uint32_t));
                                dh[sr] = best_dh[i];
                                if (active_row[i]) local_sink_cols += (uint64_t) n_dead_blk;
                                if (need_err_host) {
                                    float * err = gpu_ldlq_resident ? (err_tmp.data() + (size_t) i * AIT5V_BLOCK_K)
                                                                    : (cache.h_E_all.data() + (size_t) r * K + (size_t) bi * AIT5V_BLOCK_K);
                                    const float * raw_r = cache.h_W_blk.data() + (size_t) r * AIT5V_BLOCK_K;
                                    float q_fin[AIT5V_BLOCK_K];
                                    ait5v_unpack_q_cur(cw, fw, best_dh[i], F_BITS, q_fin);
                                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) err[c] = raw_r[c] - q_fin[c];
                                }
                            }
                            if (opts.sink_count_out) *opts.sink_count_out += local_sink_cols;
                            if (gpu_ldlq_resident && need_err_host) {
                                if (cudaMemcpy2D(cache.d_E + (size_t) r0 * K + (size_t) bi * AIT5V_BLOCK_K, (size_t) K * sizeof(float),
                                                 err_tmp.data(), AIT5V_BLOCK_K * sizeof(float), AIT5V_BLOCK_K * sizeof(float), bc,
                                                 cudaMemcpyHostToDevice) != cudaSuccess) {
                                    return -6;
                                }
                            }
                            return 0;
                        }()
                        : host_finish_rows(bc, r0, bi, src_y_h, cache.h_W_blk.data(), cache.h_E_all.data(), gpu_ldlq_resident, 0, 0);
                    if (frc != 0) return frc;
                }
            }
        }
    }

    int err_flag = 0;
    if (cudaMemcpy(&err_flag, cache.d_err, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    if (err_flag != 0) {
        return -1;
    }
    if (final_on_gpu) {
        if (cudaMemcpy(dst_host, cache.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return -5;
        }
    }

    if (elapsed_ms) {
        *elapsed_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

} // namespace ait5v_enc_gpu

void ait5v_cuda_release_caches() {
    ait5v_enc_gpu::release_caches();
}

int ait5v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return ait5v_enc_gpu::aitv_cuda_encode_tensor_impl<3>(
        W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, u512_panels);
}

int ait4v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return ait5v_enc_gpu::aitv_cuda_encode_tensor_impl<2>(
        W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, u512_panels);
}

#endif // GGML_USE_CUDA
