#include "ai4_v3_encode.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "../../ggml/src/ggml-ai65nl-lut.inc"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Declared in ai4_v3_encode_cpu.cpp
extern void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan);

#define V3_CU_CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "[ai4-v3-encode] CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

#define V3_CUBLAS_CHECK(x) do { \
    cublasStatus_t s_ = (x); \
    if (s_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[ai4-v3-encode] cuBLAS error %d at %s:%d\n", (int) s_, __FILE__, __LINE__); \
        return -2; \
    } \
} while (0)

// Constant memory tables (0 SMEM cost, broadcast L1 constant cache)
__constant__ static uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static uint8_t c_ai65_mag45[45] = {
     1,  3,  5,  7,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121
};

__constant__ static uint8_t c_ai65_bonus11[11] = {
    4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105
};

__constant__ static uint8_t c_ai65_nearest256[256] = AI65NL_NEAREST_LUT256_INIT;


static constexpr float V3_IH3_RMS_Q = 7.984359711335656f;

static __device__ __forceinline__ bool dev_sign_neg(int i) {
    return ((c_sign_bits[i >> 5] >> (i & 31)) & 1u) != 0u;
}

// =================================================================================================
// 0. GPU-Accelerated FP64 Block Reverse Cholesky (100x faster on K=5120 / 17408 via cublasDgemm!)
// =================================================================================================
static inline bool host_sign_neg(int i) {
    static const uint32_t sb[8] = {
        0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
    };
    return ((sb[i >> 5] >> (i & 31)) & 1u) != 0u;
}

static void fwht_f64_host(double * a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const double u = a[i + j], v = a[i + j + h];
                a[i + j] = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

static bool cholesky_solve_128_f64_host(const double * S, double * B, int64_t m) {
    double L[128 * 128];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = S[i * 128 + j];
            for (int k = 0; k < j; ++k) sum -= L[i * 128 + k] * L[j * 128 + k];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                L[i * 128 + j] = std::sqrt(sum);
            } else {
                L[i * 128 + j] = sum / L[j * 128 + j];
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        const double inv = 1.0 / L[i * 128 + i];
        for (int64_t c = 0; c < m; ++c) {
            double s = B[(size_t) i * (size_t) m + (size_t) c];
            for (int k = 0; k < i; ++k) s -= L[i * 128 + k] * B[(size_t) k * (size_t) m + (size_t) c];
            B[(size_t) i * (size_t) m + (size_t) c] = s * inv;
        }
    }
    for (int i = 127; i >= 0; --i) {
        const double inv = 1.0 / L[i * 128 + i];
        for (int64_t c = 0; c < m; ++c) {
            double s = B[(size_t) i * (size_t) m + (size_t) c];
            for (int k = i + 1; k < 128; ++k) s -= L[k * 128 + i] * B[(size_t) k * (size_t) m + (size_t) c];
            B[(size_t) i * (size_t) m + (size_t) c] = s * inv;
        }
    }
    return true;
}

bool ai4_v3_build_hess_plan_gpu_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!H_orig || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) return false;
    if (K <= 1024) {
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }

    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    std::vector<double> A((size_t) K * (size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
    }
    // Compute pre-rotation H_diag max/med ratio (matching CPU plan builder)
    double h_diag_ratio = 1.0;
    {
        std::vector<double> pos;
        pos.reserve((size_t) K);
        double mx = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            const double v = A[(size_t) i * (size_t) K + (size_t) i];
            if (std::isfinite(v) && v > 0.0) {
                pos.push_back(v);
                if (v > mx) mx = v;
            }
        }
        if (!pos.empty()) {
            std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
            const double med = pos[pos.size() / 2];
            if (med > 1e-30) h_diag_ratio = mx / med;
        }
    }
    // Rotate columns & rows in FP64
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (host_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_host(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
    std::vector<double> col_buf((size_t) rb);
    for (int64_t j = 0; j < K; ++j) {
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[(size_t) i] = host_sign_neg(i) ? -v : v;
            }
            fwht_f64_host(col_buf.data(), rb);
            for (int i = 0; i < rb; ++i) A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[(size_t) i] * norm;
        }
    }

    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = false;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    plan_out.h_diag_max_over_med = h_diag_ratio;

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.H_rot_full.resize((size_t) K * (size_t) K);
    for (size_t i = 0; i < (size_t) K * (size_t) K; ++i) plan_out.H_rot_full[i] = (float) A[i];
    plan_out.H_rot_blk.resize((size_t) nblk * (size_t) rb * (size_t) rb);
    for (int64_t b = 0; b < nblk; ++b) {
        float * hdst = plan_out.H_rot_blk.data() + (size_t) b * (size_t) rb * (size_t) rb;
        for (int r = 0; r < rb; ++r)
            for (int c = 0; c < rb; ++c)
                hdst[(size_t) r * (size_t) rb + (size_t) c] = (float) A[(size_t) (b * rb + r) * (size_t) K + (size_t) (b * rb + c)];
    }

    // Damping
    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
    mean_diag /= (double) K;
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }

    double * d_A = nullptr;
    double * d_G_panel = nullptr;
    cublasHandle_t cublas = nullptr;
    if (cudaMalloc(&d_A, (size_t) K * (size_t) K * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_G_panel, (size_t) K * 128u * sizeof(double)) != cudaSuccess ||
        cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        if (d_A) cudaFree(d_A);
        if (d_G_panel) cudaFree(d_G_panel);
        if (cublas) cublasDestroy(cublas);
        return ai4_v3_build_hess_plan_fp64(H_orig, K, rb, type, damp, pis, plan_out);
    }
    if (cudaMemcpy(d_A, A.data(), (size_t) K * (size_t) K * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        cublasDestroy(cublas); cudaFree(d_A); cudaFree(d_G_panel);
        return false;
    }
    // Free host A early to save RAM!
    std::vector<double>().swap(A);

    std::vector<double> strip(128u * (size_t) K);
    std::vector<double> Sk(128u * 128u);
    std::vector<double> RHS(128u * (size_t) K);
    std::vector<double> G_panel((size_t) K * 128u);
    bool ok = true;

    for (int64_t bk = nch - 1; bk >= 0 && ok; --bk) {
        const int64_t k0 = bk * 128;
        // Copy 128 rows [k0..k0+127, 0..k0+127] from d_A
        if (cudaMemcpy2D(strip.data(), (size_t) (k0 + 128) * sizeof(double),
                         d_A + (size_t) k0 * (size_t) K, (size_t) K * sizeof(double),
                         (size_t) (k0 + 128) * sizeof(double), 128u, cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false; break;
        }
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                Sk[(size_t) r * 128u + (size_t) c] =
                    0.5 * (strip[(size_t) r * (size_t) (k0 + 128) + (size_t) (k0 + c)] +
                           strip[(size_t) c * (size_t) (k0 + 128) + (size_t) (k0 + r)]);
            }
        }
        ai4_v3_finalize_chunk_schur_cpu(bk, Sk.data(), lambda, plan_out);
        if (k0 == 0) break;

        for (int r = 0; r < 128; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   strip.data() + (size_t) r * (size_t) (k0 + 128),
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_128_f64_host(Sk.data(), RHS.data(), k0)) {
            for (int r = 0; r < 128; ++r) Sk[(size_t) r * 128u + (size_t) r] += lambda;
            if (!cholesky_solve_128_f64_host(Sk.data(), RHS.data(), k0)) { ok = false; break; }
        }
        for (int64_t i = 0; i < k0; ++i) {
            for (int r = 0; r < 128; ++r) {
                const double v = RHS[(size_t) r * (size_t) k0 + (size_t) i];
                G_panel[(size_t) i * 128u + (size_t) r] = v;
                plan_out.U_rot[(size_t) i * (size_t) K + (size_t) (k0 + r)] = (float) v;
            }
        }
        if (cudaMemcpy(d_G_panel, G_panel.data(), (size_t) k0 * 128u * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false; break;
        }
        // Exact FP64 Schur complement update on GPU: d_A[0:k0, 0:k0] -= G_panel[k0,128] @ d_A[k0:k0+128, 0:k0]
        const double alpha = -1.0, beta = 1.0;
        if (cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) k0, (int) k0, 128,
                &alpha,
                d_A + (size_t) k0 * (size_t) K, (int) K,
                d_G_panel, 128,
                &beta,
                d_A, (int) K) != CUBLAS_STATUS_SUCCESS) {
            ok = false; break;
        }
    }

    cublasDestroy(cublas);
    cudaFree(d_A);
    cudaFree(d_G_panel);
    return ok;
}

// =================================================================================================
// 1. Coalesced Warp-Level Hadamard Rotation (H256 / H128) + Optional Pre-Hadamard pis_inv
// =================================================================================================
template <int RB>
static __global__ void __launch_bounds__(32) k_v3_rot_fwht(
        const float * __restrict__ W,
        const float * __restrict__ pis_inv,
        float * __restrict__ Y,
        float * __restrict__ W_rot_copy,
        int64_t K) {
    constexpr int VPT = RB / 32;
    const int l = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    const int64_t b0  = (int64_t) blockIdx.y * RB;
    const int64_t off = row * K + b0 + l * VPT;

    float v[VPT];
#pragma unroll
    for (int q = 0; q < VPT; ++q) {
        const int idx = l * VPT + q;
        float w = W[off + q];
        if (pis_inv) w *= pis_inv[b0 + idx];
        v[q] = dev_sign_neg(idx) ? -w : w;
    }
#pragma unroll
    for (int h = 1; h < VPT; h <<= 1) {
#pragma unroll
        for (int q = 0; q < VPT; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q] = a + b; v[q + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int q = 0; q < VPT; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (l & m) ? (o - v[q]) : (v[q] + o);
        }
    }
    const float norm = (RB == 256) ? 0.0625f : 0.08838834764831845f;
#pragma unroll
    for (int q = 0; q < VPT; ++q) {
        const float out = v[q] * norm;
        Y[off + q] = out;
        if (W_rot_copy) W_rot_copy[off + q] = out;
    }
}

// =================================================================================================
// 3. AIF25_V3 / AIF25_V3_128 Zero-Spill GPU Encoder (Unbroken Ring + Sub-Block LDLQ + MM-Viterbi!)
// =================================================================================================
struct v3_aif25_smem {
    float    mscr[2][2112];
    float    em0[48];
    float    em1[48];
    float    tgt[128];
    float    w_orig_p[128];
    float    q_p[128];
    float    red_v[16];
    int      red_s[16];
    uint16_t st[64];
    uint16_t win_st[64];
    float    d_cur;
    float    span_xw;
    float    span_ww;
    int      start_state;
};

static __device__ __forceinline__ int aif25_pad(int idx) { return idx + (idx >> 5); }

static __device__ __forceinline__ int aif25_pair_to_colpair(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

static __device__ __forceinline__ void aif25_decode_u8(uint32_t s, uint32_t & u0, uint32_t & u1) {
    const uint32_t p  = s * 0x87D8D12Du;
    const uint32_t b3 = (p >> 24) & 0xFFu;
    const uint32_t b2 = (p >> 16) & 0xFFu;
    const uint32_t b1 = (p >>  8) & 0xFFu;
    u0 = (b3 & 15u) + (b3 >> 4) + (b1 & 15u);
    u1 = (b2 & 15u) + (b2 >> 4) + (b1 >> 4);
}

static __device__ __forceinline__ void aif25_load_em46_scaled(v3_aif25_smem & S, int tid, int p, float d_scale) {
    if (tid < 46) {
        const float lv = ((float) tid - 22.5f) * d_scale;
        const float d0 = lv - S.tgt[2 * p + 0];
        const float d1 = lv - S.tgt[2 * p + 1];
        S.em0[tid] = d0 * d0;
        S.em1[tid] = d1 * d1;
    }
    __syncthreads();
}

static __device__ void aif25_viterbi_window_device(
        v3_aif25_smem & S, uint8_t * arg_cta, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, bool write_to_win) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int L    = p_end - p_lo;
    const float INF = 1e30f;

    int cur = 0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int t = tid + 256 * it;
        S.mscr[0][aif25_pad(t)] = (st_in >= 0 && t != st_in) ? INF : 0.0f;
    }
    __syncthreads();

    for (int step = 1; step < L; ++step) {
        const int p_prev = (p_lo + step - 1) & 63;
        aif25_load_em46_scaled(S, tid, p_prev, d_scale);

        const int nxt = cur ^ 1;
        uint8_t * arg_step = arg_cta + (size_t) step * 2048u;

#pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int t = tid + 256 * it;
            float best_c = INF;
            uint32_t best_lo = 0u;
            const uint32_t base_s = (uint32_t) t << 5;
            const int m_base = aif25_pad((t & 63) << 5);
#pragma unroll 1
            for (uint32_t lo = 0u; lo < 32u; ++lo) {
                const uint32_t s = base_s | lo;
                uint32_t u0, u1;
                aif25_decode_u8(s, u0, u1);
                const float c = S.mscr[cur][m_base + (int) lo] + S.em0[u0] + S.em1[u1];
                if (c < best_c) { best_c = c; best_lo = lo; }
            }
            S.mscr[nxt][aif25_pad(t)] = best_c;
            arg_step[t]               = (uint8_t) best_lo;
        }
        cur = nxt;
        __syncthreads();
    }

    const int p_last = (p_lo + L - 1) & 63;
    aif25_load_em46_scaled(S, tid, p_last, d_scale);

    float bv = INF;
    int   bs = 0;
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
        const int t = tid + 256 * it;
        if (st_out >= 0 && t != st_out) continue;
        const uint32_t base_s = (uint32_t) t << 5;
        const int m_base = aif25_pad((t & 63) << 5);
#pragma unroll 1
        for (uint32_t lo = 0u; lo < 32u; ++lo) {
            const uint32_t s = base_s | lo;
            uint32_t u0, u1;
            aif25_decode_u8(s, u0, u1);
            const float c = S.mscr[cur][m_base + (int) lo] + S.em0[u0] + S.em1[u1];
            if (c < bv) { bv = c; bs = (int) s; }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
    }
    if (lane == 0) { S.red_v[warp] = bv; S.red_s[warp] = bs; }
    __syncthreads();

    if (tid == 0) {
        float gb = S.red_v[0];
        int   gs = S.red_s[0];
        for (int w = 1; w < 8; ++w) {
            if (S.red_v[w] < gb || (S.red_v[w] == gb && S.red_s[w] < gs)) { gb = S.red_v[w]; gs = S.red_s[w]; }
        }
        int best = gs;
        uint16_t * dst_st = write_to_win ? S.win_st : S.st;
        for (int step = L - 1; step >= 0; --step) {
            dst_st[step] = (uint16_t) best;
            if (step > 0) {
                const int t = best & 2047;
                best = (t << 5) | (int) arg_cta[(size_t) step * 2048u + (size_t) t];
            }
        }
        if (!write_to_win && st_in < 0) {
            S.start_state = (int) (S.st[63 - AIF25_V3_ROLL] >> 5);
        }
    }
    __syncthreads();
}

// Fast unweighted persistent kernel (identical speed to original v08 when !use_ldlq!)
template <int SPAN>
static __global__ void __launch_bounds__(256, 3) k_v3_aif25_encode_span_fast(
        const float * __restrict__ Y,
        uint8_t * __restrict__ dst_slabs,
        uint8_t * __restrict__ arg_ws,
        int64_t M, int64_t K) {
    __shared__ v3_aif25_smem S;
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? 1312u : 672u;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 2048u;

    const int n_span = (int) (K / SPAN);
    const size_t slab_b = (size_t) n_span * BLK_B;
    const int n_items = (int) M * n_span;

    for (int item = (int) blockIdx.x; item < n_items; item += (int) gridDim.x) {
        const int row = item / n_span;
        const int sp  = item % n_span;
        const float * yspan = Y + (int64_t) row * K + (int64_t) sp * SPAN;

        float e2 = 0.0f;
        if (tid < SPAN) { const float yv = yspan[tid]; e2 = yv * yv; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        if ((tid & 31) == 0 && tid < SPAN) S.red_v[tid >> 5] = e2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < SPAN / 32; ++w) tot += S.red_v[w];
            const float rrms = sqrtf(tot * (1.0f / (float) SPAN));
            S.d_cur = (rrms > 0.0f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH3_RMS_Q) : 0.0f;
            S.span_xw = 0.0f; S.span_ww = 0.0f;
        }
        __syncthreads();

        if (S.d_cur == 0.0f) {
            if (tid == 0) {
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            }
            __syncthreads();
            continue;
        }

        const float d_cur = S.d_cur;
#pragma unroll 1
        for (int ch = 0; ch < SC_N; ++ch) {
            if (tid < 64) {
                const float * ych = yspan + ch * 128;
                const int cp = aif25_pair_to_colpair(tid);
                S.tgt[2 * tid + 0] = ych[2 * cp + 0];
                S.tgt[2 * tid + 1] = ych[2 * cp + 1];
            }
            __syncthreads();

            aif25_viterbi_window_device(S, arg_cta, d_cur, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, false);
            aif25_viterbi_window_device(S, arg_cta, d_cur, 0, 64, S.start_state, S.start_state, false);

            if (tid < 10) {
                uint32_t w = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int k = 0; k < 64; ++k) {
                    const uint32_t b5 = ((uint32_t) S.st[k] >> 11) & 31u;
                    const int bit0 = (5 * k + 11) % 320;
                    for (int b = 0; b < 5; ++b) {
                        const int pos = (bit0 + b) % 320;
                        if (pos >= bit_lo && pos < bit_hi && ((b5 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                    }
                }
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint32_t *>(blk + 32u + (size_t) ch * 640u + (size_t) (row & 15) * 40u)[tid] = w;
            }

            float xw_c = 0.0f, ww_c = 0.0f;
            if (tid < 128) {
                const float * ych = yspan + ch * 128;
                const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
                uint32_t u0, u1;
                aif25_decode_u8(S.st[p], u0, u1);
                const float qv = (float) ((tid & 1) ? u1 : u0) - 22.5f;
                xw_c = ych[col_in] * qv;
                ww_c = qv * qv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                xw_c += __shfl_xor_sync(0xffffffffu, xw_c, off);
                ww_c += __shfl_xor_sync(0xffffffffu, ww_c, off);
            }
            if ((tid & 31) == 0 && tid < 128) {
                S.red_v[tid >> 5] = xw_c;
                S.red_v[4 + (tid >> 5)] = ww_c;
            }
            __syncthreads();
            if (tid == 0) {
                S.span_xw += S.red_v[0] + S.red_v[1] + S.red_v[2] + S.red_v[3];
                S.span_ww += S.red_v[4] + S.red_v[5] + S.red_v[6] + S.red_v[7];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float df = (S.span_ww > 1e-18f) ? (S.span_xw / S.span_ww) : 0.0f;
            if (!isfinite(df)) df = 0.0f;
            uint16_t d_u16 = __half_as_ushort(__float2half_rn(df));
            if ((d_u16 & 0x7FFFu) >= 0x7C00u) d_u16 = (uint16_t) ((d_u16 & 0x8000u) | 0x7BFFu);
            uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = d_u16;
        }
        __syncthreads();
    }
}

// Per-128-chunk persistent Hessian-LDLQ kernel (supports unbroken circular ring AND sub-block 16/32 LDLQ!)
static __global__ void __launch_bounds__(256, 3) k_v3_aif25_encode_chunk128(
        const float * __restrict__ Y_src,  // [M, stride_y]
        int64_t stride_y, int64_t col_off_y,
        const float * __restrict__ d_row,  // [M] fixed FP32 scale for this span
        const float * __restrict__ G_sub,  // optional [128x128] sub-block LDLQ matrix in pair order
        float * __restrict__ q_out,        // [M, 128] decoded q (u - 22.5) in rotated col order
        uint32_t * __restrict__ w10_out,   // [M, 10] packed circular stream words
        uint8_t * __restrict__ arg_ws,
        int64_t M, int sub_blk_w) {
    __shared__ v3_aif25_smem S;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 2048u;

    for (int row = (int) blockIdx.x; row < (int) M; row += (int) gridDim.x) {
        const float d_cur = d_row[row];
        if (d_cur <= 0.0f) {
            if (tid < 128) q_out[(size_t) row * 128u + tid] = 0.0f;
            if (tid < 10)  w10_out[(size_t) row * 10u + tid] = 0u;
            __syncthreads();
            continue;
        }

        const float * ych = Y_src + (size_t) row * (size_t) stride_y + (size_t) col_off_y;
        if (tid < 64) {
            const int cp = aif25_pair_to_colpair(tid);
            const float v0 = ych[2 * cp + 0];
            const float v1 = ych[2 * cp + 1];
            S.tgt[2 * tid + 0]      = v0;
            S.tgt[2 * tid + 1]      = v1;
            S.w_orig_p[2 * tid + 0] = v0;
            S.w_orig_p[2 * tid + 1] = v1;
        }
        __syncthreads();

        // Pass 1: find ring seam
        aif25_viterbi_window_device(S, arg_cta, d_cur, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, false);
        const int ring = S.start_state;

        if (G_sub && (sub_blk_w == 16 || sub_blk_w == 32)) {
            const int spb = sub_blk_w / 2;
            const int nsb = 128 / sub_blk_w;
            int cur_in = ring;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const int p_lo  = sb * spb;
                const int p_hi  = p_lo + spb;
                const int p_end = min(64, p_hi + 16);
                const int s_out = (p_end == 64) ? ring : -1;
                aif25_viterbi_window_device(S, arg_cta, d_cur, p_lo, p_end, cur_in, s_out, true);
                if (tid < spb) {
                    const uint16_t stv = S.win_st[tid];
                    S.st[p_lo + tid] = stv;
                    uint32_t u0, u1;
                    aif25_decode_u8(stv, u0, u1);
                    S.q_p[2 * (p_lo + tid) + 0] = (float) u0 - 22.5f;
                    S.q_p[2 * (p_lo + tid) + 1] = (float) u1 - 22.5f;
                }
                __syncthreads();
                cur_in = (int) (S.win_st[spb - 1] >> 5);
                const int c_lo = sb * sub_blk_w;
                const int c_hi = c_lo + sub_blk_w;
                if (c_hi < 128 && tid >= c_hi && tid < 128) {
                    float acc = S.tgt[tid];
                    for (int b = c_lo; b < c_hi; ++b) {
                        acc = fmaf(S.w_orig_p[b] - d_cur * S.q_p[b], G_sub[b * 128 + tid], acc);
                    }
                    S.tgt[tid] = acc;
                }
                __syncthreads();
            }
        } else {
            aif25_viterbi_window_device(S, arg_cta, d_cur, 0, 64, ring, ring, false);
        }

        if (tid < 10) {
            uint32_t w = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int k = 0; k < 64; ++k) {
                const uint32_t b5 = ((uint32_t) S.st[k] >> 11) & 31u;
                const int bit0 = (5 * k + 11) % 320;
                for (int b = 0; b < 5; ++b) {
                    const int pos = (bit0 + b) % 320;
                    if (pos >= bit_lo && pos < bit_hi && ((b5 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                }
            }
            w10_out[(size_t) row * 10u + tid] = w;
        }
        if (tid < 128) {
            const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
            uint32_t u0, u1;
            aif25_decode_u8(S.st[p], u0, u1);
            q_out[(size_t) row * 128u + col_in] = (float) ((tid & 1) ? u1 : u0) - 22.5f;
        }
        __syncthreads();
    }
}

// Helper kernels for GPU Hessian-LDLQ + MM-Viterbi + Scale Refit (all 0-spill, tiny!)
static __global__ void __launch_bounds__(128) k_v3_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row,
        int64_t M, int64_t K, int64_t sp, int span) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const float * ys = Y + row * K + sp * span;
    float e2 = 0.0f;
    for (int i = tid; i < span; i += 128) { const float v = ys[i]; e2 += v * v; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = e2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rrms = sqrtf(tot * (1.0f / (float) span));
        d_row[row] = (rrms > 1e-18f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH3_RMS_Q) : 0.0f;
    }
}

static __global__ void __launch_bounds__(128) k_v3_compute_chunk_err(
        const float * __restrict__ A_src, int64_t stride_a, int64_t col_off_a,
        const float * __restrict__ q_ch,
        const float * __restrict__ d_row,
        float * __restrict__ E_out,
        int64_t M, float sign_q) {
    // E_out = sign_q * d_row * q_ch - A_src  (if sign_q == 1: d*q - Y; if sign_q == -1: Y - d*q -> wait: store -E!)
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const float a = A_src[row * stride_a + col_off_a + tid];
    const float dq = d_row[row] * q_ch[row * 128 + tid];
    E_out[row * 128 + tid] = (sign_q > 0.0f) ? (dq - a) : (a - dq);
}

static __global__ void __launch_bounds__(128) k_v3_compute_chunk_err_strided(
        const float * __restrict__ A_src, int64_t stride_a, int64_t col_off_a,
        const float * __restrict__ Q_src, int64_t stride_q, int64_t col_off_q,
        const float * __restrict__ d_row,
        float * __restrict__ E_out,
        int64_t M) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const float a  = A_src[row * stride_a + col_off_a + tid];
    const float dq = d_row[row] * Q_src[row * stride_q + col_off_q + tid];
    E_out[row * 128 + tid] = a - dq;
}

static __global__ void __launch_bounds__(128) k_v3_mm_make_target(
        const float * __restrict__ q_best,
        const float * __restrict__ d_row,
        const float * __restrict__ G_mat,   // E @ S_ch [M, 128]
        const float * __restrict__ SG_mat,  // G @ S_ch [M, 128]
        float * __restrict__ Z_out,         // [M, 128]
        float inv_lam, float inv_lam_cap, int64_t M) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const float gv  = G_mat[row * 128 + tid];
    const float sgv = SG_mat[row * 128 + tid];
    float gg = gv * gv, gsg = gv * sgv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gg  += __shfl_xor_sync(0xffffffffu, gg, off);
        gsg += __shfl_xor_sync(0xffffffffu, gsg, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = gg; s_red[4 + (tid >> 5)] = gsg; }
    __syncthreads();
    const float tgg  = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tgsg = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    float alpha = (tgsg > 1e-24f && tgg > 0.0f) ? __fdiv_rn(tgg, tgsg) : inv_lam;
    if (inv_lam_cap > 0.0f && alpha > inv_lam_cap) alpha = inv_lam_cap;
    Z_out[row * 128 + tid] = d_row[row] * q_best[row * 128 + tid] - alpha * gv;
}

static __global__ void __launch_bounds__(128) k_v3_mm_accept_if_better(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ w10_cand,
        float * __restrict__ q_best, uint32_t * __restrict__ w10_best,
        int64_t M) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    float lb = E_best[row * 128 + tid] * G_best[row * 128 + tid];
    float lc = E_cand[row * 128 + tid] * G_cand[row * 128 + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[4 + (tid >> 5)] = lc; }
    __syncthreads();
    const float tlb = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tlc = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    if (tlc < tlb) {
        q_best[row * 128 + tid] = q_cand[row * 128 + tid];
        if (tid < 10) w10_best[row * 10 + tid] = w10_cand[row * 10 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif25_store_chunk_w10_q(
        const float * __restrict__ q_ch,
        const uint32_t * __restrict__ w10_ch,
        float * __restrict__ q_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t M, int64_t K, int64_t sp, int c_in, int span) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const int64_t ch = sp * (span / 128) + c_in;
    q_all[row * K + ch * 128 + tid] = q_ch[row * 128 + tid];
    if (tid < 10) {
        const size_t blk_b = (span == 256) ? 1312u : 672u;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * blk_b;
        reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 640u + (size_t) (row & 15) * 40u)[tid] =
            w10_ch[row * 10 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_make_joint_ch1(
        const float * __restrict__ q_all,    // [M, K]
        const float * __restrict__ Y_all,    // [M, K]
        const float * __restrict__ qg,       // [M, 128] = q0 @ G01 (or nullptr)
        const float * __restrict__ d_row,    // [M]
        float * __restrict__ q1_eff_out,     // [M, 128]
        float * __restrict__ y1_eff_out,     // [M, 128]
        int64_t M, int64_t K, int64_t col1) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const float q1 = q_all[row * K + col1 + tid];
    const float y1 = Y_all[row * K + col1 + tid];
    const float g  = qg ? qg[row * 128 + tid] : 0.0f;
    const float d  = d_row[row];
    q1_eff_out[row * 128 + tid] = q1 + g;
    y1_eff_out[row * 128 + tid] = y1 + d * g;
}

static __global__ void __launch_bounds__(128) k_v3_aif25_refit_span_scale_hess(
        const float * __restrict__ q_sp,   // [M, K] at sp*span
        const float * __restrict__ q1_eff, // optional [M, 128] = q1 + q0 @ G01 for SPAN=256
        const float * __restrict__ SQ0,    // [M, 128] = q0 @ S_ch0 (or q0 if unweighted)
        const float * __restrict__ SY0,    // [M, 128] = y0 @ S_ch0 (or y0)
        const float * __restrict__ SQ1,    // optional [M, 128] = q1_eff @ S_ch1 (or q1_eff) for SPAN=256
        const float * __restrict__ SY1,    // optional [M, 128] = y1_eff @ S_ch1 (or y1_eff) for SPAN=256
        float * __restrict__ d_row,        // [M] updated FP16-rounded scale
        uint8_t * __restrict__ dst_slabs,
        int64_t M, int64_t K, int64_t sp, int span) {
    __shared__ double s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const double q0 = (double) q_sp[row * K + sp * span + tid];
    double num = q0 * (double) SY0[row * 128 + tid];
    double den = q0 * (double) SQ0[row * 128 + tid];
    if (span == 256 && q1_eff && SQ1 && SY1) {
        const double q1 = (double) q1_eff[row * 128 + tid];
        num += q1 * (double) SY1[row * 128 + tid];
        den += q1 * (double) SQ1[row * 128 + tid];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor_sync(0xffffffffu, num, off);
        den += __shfl_xor_sync(0xffffffffu, den, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = num; s_red[4 + (tid >> 5)] = den; }
    __syncthreads();
    if (tid == 0) {
        const size_t blk_b = (span == 256) ? 1312u : 672u;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * blk_b;
        const float d_old = d_row[row];
        if (!(d_old > 0.0f) || !isfinite(d_old)) {
            d_row[row] = 0.0f;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            return;
        }
        uint16_t old_u16 = __half_as_ushort(__float2half_rn(d_old));
        if ((old_u16 & 0x7FFFu) >= 0x7C00u) old_u16 = (uint16_t) ((old_u16 & 0x8000u) | 0x7BFFu);
        const double d_old_q = (double) __half2float(__ushort_as_half(old_u16));

        const double tnum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const double tden = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        double df = (tden > 1e-18 && tnum > 0.0) ? (tnum / tden) : d_old_q;
        if (!isfinite(df) || df < 0.0) df = 0.0;
        uint16_t cand_u16 = __half_as_ushort(__float2half_rn((float) df));
        if ((cand_u16 & 0x7FFFu) >= 0x7C00u) cand_u16 = (uint16_t) ((cand_u16 & 0x8000u) | 0x7BFFu);
        const double d_cand_q = (double) __half2float(__ushort_as_half(cand_u16));

        const double obj_old  = d_old_q  * (d_old_q  * tden - 2.0 * tnum);
        const double obj_cand = d_cand_q * (d_cand_q * tden - 2.0 * tnum);
        const uint16_t chosen_u16 = (d_cand_q > 0.0 && obj_cand <= obj_old) ? cand_u16 : old_u16;
        d_row[row] = __half2float(__ushort_as_half(chosen_u16));
        reinterpret_cast<uint16_t *>(blk)[row & 15] = chosen_u16;
    }
}

// =================================================================================================
// 3B. AIF35_V3 / AIF35_V3_128 Zero-Spill GPU Encoder (7-bit/pair, 512 tails x 128 branches, IH4-4b)
// =================================================================================================
static constexpr float V3_IH4_RMS_Q = 9.218779793384060f;

struct v3_aif35_smem {
    float    mscr[2][528]; // 512 tails padded by +16
    float    em0[64];
    float    em1[64];
    float    tgt[128];
    float    w_orig_p[128];
    float    q_p[128];
    float    red_v[16];
    int      red_s[16];
    uint16_t st[64];
    uint16_t win_st[64];
    float    d_cur;
    float    span_xw;
    float    span_ww;
    int      start_state;
};

static __device__ __forceinline__ int aif35_pad(int idx) { return idx + (idx >> 5); }

static __device__ __forceinline__ void aif35_decode_u8(uint32_t s, uint32_t & u0, uint32_t & u1) {
    const uint32_t p0 = s * AIF35_V3_IH4_MUL_A;
    const uint32_t p1 = s * AIF35_V3_IH4_MUL_B;
    u0 = ((p0 >> 28) & 15u) + ((p0 >> 24) & 15u) + ((p0 >> 20) & 15u) + ((p0 >> 16) & 15u);
    u1 = ((p1 >> 28) & 15u) + ((p1 >> 24) & 15u) + ((p1 >> 20) & 15u) + ((p1 >> 16) & 15u);
}

static __device__ __forceinline__ void aif35_load_em61_scaled(v3_aif35_smem & S, int tid, int p, float d_scale) {
    if (tid < AIF35_V3_IH4_LEVELS) {
        const float lv = ((float) tid - AIF35_V3_IH4_BIAS) * d_scale;
        const float d0 = lv - S.tgt[2 * p + 0];
        const float d1 = lv - S.tgt[2 * p + 1];
        S.em0[tid] = d0 * d0;
        S.em1[tid] = d1 * d1;
    }
    __syncthreads();
}

static __device__ void aif35_viterbi_window_device(
        v3_aif35_smem & S, uint8_t * arg_cta, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, bool write_to_win) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int L    = p_end - p_lo;
    const float INF = 1e30f;

    int cur = 0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int t = tid + 256 * it;
        S.mscr[0][aif35_pad(t)] = (st_in >= 0 && t != st_in) ? INF : 0.0f;
    }
    __syncthreads();

    for (int step = 1; step < L; ++step) {
        const int p_prev = (p_lo + step - 1) & 63;
        aif35_load_em61_scaled(S, tid, p_prev, d_scale);

        const int nxt = cur ^ 1;
        uint8_t * arg_step = arg_cta + (size_t) step * 512u;

#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int t = tid + 256 * it;
            float best_c = INF;
            uint32_t best_lo = 0u;
            const uint32_t base_s = (uint32_t) t << 7;
            const int m_base = (t & 3) << 7;
#pragma unroll 1
            for (uint32_t lo = 0u; lo < 128u; ++lo) {
                const uint32_t s = base_s | lo;
                uint32_t u0, u1;
                aif35_decode_u8(s, u0, u1);
                const float c = S.mscr[cur][aif35_pad(m_base + (int) lo)] + S.em0[u0] + S.em1[u1];
                if (c < best_c) { best_c = c; best_lo = lo; }
            }
            S.mscr[nxt][aif35_pad(t)] = best_c;
            arg_step[t]               = (uint8_t) best_lo;
        }
        cur = nxt;
        __syncthreads();
    }

    const int p_last = (p_lo + L - 1) & 63;
    aif35_load_em61_scaled(S, tid, p_last, d_scale);

    float bv = INF;
    int   bs = 0;
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        const int t = tid + 256 * it;
        if (st_out >= 0 && t != st_out) continue;
        const uint32_t base_s = (uint32_t) t << 7;
        const int m_base = (t & 3) << 7;
#pragma unroll 1
        for (uint32_t lo = 0u; lo < 128u; ++lo) {
            const uint32_t s = base_s | lo;
            uint32_t u0, u1;
            aif35_decode_u8(s, u0, u1);
            const float c = S.mscr[cur][aif35_pad(m_base + (int) lo)] + S.em0[u0] + S.em1[u1];
            if (c < bv) { bv = c; bs = (int) s; }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
    }
    if (lane == 0) { S.red_v[warp] = bv; S.red_s[warp] = bs; }
    __syncthreads();

    if (tid == 0) {
        float gb = S.red_v[0];
        int   gs = S.red_s[0];
        for (int w = 1; w < 8; ++w) {
            if (S.red_v[w] < gb || (S.red_v[w] == gb && S.red_s[w] < gs)) { gb = S.red_v[w]; gs = S.red_s[w]; }
        }
        int best = gs;
        uint16_t * dst_st = write_to_win ? S.win_st : S.st;
        for (int step = L - 1; step >= 0; --step) {
            dst_st[step] = (uint16_t) best;
            if (step > 0) {
                const int t = best & 511;
                best = (t << 7) | (int) arg_cta[(size_t) step * 512u + (size_t) t];
            }
        }
        if (!write_to_win && st_in < 0) {
            S.start_state = (int) (S.st[63 - AIF35_V3_ROLL] >> 7);
        }
    }
    __syncthreads();
}

template <int SPAN>
static __global__ void __launch_bounds__(256, 3) k_v3_aif35_encode_span_fast(
        const float * __restrict__ Y,
        uint8_t * __restrict__ dst_slabs,
        uint8_t * __restrict__ arg_ws,
        int64_t M, int64_t K) {
    __shared__ v3_aif35_smem S;
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_B = (SPAN == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 512u;

    const int n_span = (int) (K / SPAN);
    const size_t slab_b = (size_t) n_span * BLK_B;
    const int n_items = (int) M * n_span;

    for (int item = (int) blockIdx.x; item < n_items; item += (int) gridDim.x) {
        const int row = item / n_span;
        const int sp  = item % n_span;
        const float * yspan = Y + (int64_t) row * K + (int64_t) sp * SPAN;

        float e2 = 0.0f;
        if (tid < SPAN) { const float yv = yspan[tid]; e2 = yv * yv; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        if ((tid & 31) == 0 && tid < SPAN) S.red_v[tid >> 5] = e2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < SPAN / 32; ++w) tot += S.red_v[w];
            const float rrms = sqrtf(tot * (1.0f / (float) SPAN));
            S.d_cur = (rrms > 0.0f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH4_RMS_Q) : 0.0f;
            S.span_xw = 0.0f; S.span_ww = 0.0f;
        }
        __syncthreads();

        if (S.d_cur == 0.0f) {
            if (tid == 0) {
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            }
            __syncthreads();
            continue;
        }

        const float d_cur = S.d_cur;
#pragma unroll 1
        for (int ch = 0; ch < SC_N; ++ch) {
            if (tid < 64) {
                const float * ych = yspan + ch * 128;
                const int cp = aif25_pair_to_colpair(tid);
                S.tgt[2 * tid + 0] = ych[2 * cp + 0];
                S.tgt[2 * tid + 1] = ych[2 * cp + 1];
            }
            __syncthreads();

            aif35_viterbi_window_device(S, arg_cta, d_cur, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, false);
            aif35_viterbi_window_device(S, arg_cta, d_cur, 0, 64, S.start_state, S.start_state, false);

            if (tid < 14) {
                uint32_t w = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int k = 0; k < 64; ++k) {
                    const uint32_t b7 = ((uint32_t) S.st[k] >> 9) & 127u;
                    const int bit0 = (7 * k + 9) % 448;
                    for (int b = 0; b < 7; ++b) {
                        const int pos = (bit0 + b) % 448;
                        if (pos >= bit_lo && pos < bit_hi && ((b7 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                    }
                }
                uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
                reinterpret_cast<uint32_t *>(blk + 32u + (size_t) ch * 896u + (size_t) (row & 15) * 56u)[tid] = w;
            }

            float xw_c = 0.0f, ww_c = 0.0f;
            if (tid < 128) {
                const float * ych = yspan + ch * 128;
                const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
                uint32_t u0, u1;
                aif35_decode_u8(S.st[p], u0, u1);
                const float qv = (float) ((tid & 1) ? u1 : u0) - AIF35_V3_IH4_BIAS;
                xw_c = ych[col_in] * qv;
                ww_c = qv * qv;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                xw_c += __shfl_xor_sync(0xffffffffu, xw_c, off);
                ww_c += __shfl_xor_sync(0xffffffffu, ww_c, off);
            }
            if ((tid & 31) == 0 && tid < 128) {
                S.red_v[tid >> 5] = xw_c;
                S.red_v[4 + (tid >> 5)] = ww_c;
            }
            __syncthreads();
            if (tid == 0) {
                S.span_xw += S.red_v[0] + S.red_v[1] + S.red_v[2] + S.red_v[3];
                S.span_ww += S.red_v[4] + S.red_v[5] + S.red_v[6] + S.red_v[7];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float df = (S.span_ww > 1e-18f) ? (S.span_xw / S.span_ww) : 0.0f;
            if (!isfinite(df)) df = 0.0f;
            uint16_t d_u16 = __half_as_ushort(__float2half_rn(df));
            if ((d_u16 & 0x7FFFu) >= 0x7C00u) d_u16 = (uint16_t) ((d_u16 & 0x8000u) | 0x7BFFu);
            uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * BLK_B;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = d_u16;
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(256, 3) k_v3_aif35_encode_chunk128(
        const float * __restrict__ Y_src,
        int64_t stride_y, int64_t col_off_y,
        const float * __restrict__ d_row,
        const float * __restrict__ G_sub,
        float * __restrict__ q_out,
        uint32_t * __restrict__ w14_out,
        uint8_t * __restrict__ arg_ws,
        int64_t M, int sub_blk_w) {
    __shared__ v3_aif35_smem S;
    const int tid = threadIdx.x;
    uint8_t * arg_cta = arg_ws + (size_t) blockIdx.x * 64u * 512u;

    for (int row = (int) blockIdx.x; row < (int) M; row += (int) gridDim.x) {
        const float d_cur = d_row[row];
        if (d_cur <= 0.0f) {
            if (tid < 128) q_out[(size_t) row * 128u + tid] = 0.0f;
            if (tid < 14)  w14_out[(size_t) row * 14u + tid] = 0u;
            __syncthreads();
            continue;
        }

        const float * ych = Y_src + (size_t) row * (size_t) stride_y + (size_t) col_off_y;
        if (tid < 64) {
            const int cp = aif25_pair_to_colpair(tid);
            const float v0 = ych[2 * cp + 0];
            const float v1 = ych[2 * cp + 1];
            S.tgt[2 * tid + 0]      = v0;
            S.tgt[2 * tid + 1]      = v1;
            S.w_orig_p[2 * tid + 0] = v0;
            S.w_orig_p[2 * tid + 1] = v1;
        }
        __syncthreads();

        aif35_viterbi_window_device(S, arg_cta, d_cur, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, false);
        const int ring = S.start_state;

        if (G_sub && (sub_blk_w == 16 || sub_blk_w == 32)) {
            const int spb = sub_blk_w / 2;
            const int nsb = 128 / sub_blk_w;
            int cur_in = ring;
#pragma unroll 1
            for (int sb = 0; sb < nsb; ++sb) {
                const int p_lo  = sb * spb;
                const int p_hi  = p_lo + spb;
                const int p_end = min(64, p_hi + 16);
                const int s_out = (p_end == 64) ? ring : -1;
                aif35_viterbi_window_device(S, arg_cta, d_cur, p_lo, p_end, cur_in, s_out, true);
                if (tid < spb) {
                    const uint16_t stv = S.win_st[tid];
                    S.st[p_lo + tid] = stv;
                    uint32_t u0, u1;
                    aif35_decode_u8(stv, u0, u1);
                    S.q_p[2 * (p_lo + tid) + 0] = (float) u0 - AIF35_V3_IH4_BIAS;
                    S.q_p[2 * (p_lo + tid) + 1] = (float) u1 - AIF35_V3_IH4_BIAS;
                }
                __syncthreads();
                cur_in = (int) (S.win_st[spb - 1] >> 7);
                const int c_lo = sb * sub_blk_w;
                const int c_hi = c_lo + sub_blk_w;
                if (c_hi < 128 && tid >= c_hi && tid < 128) {
                    float acc = S.tgt[tid];
                    for (int b = c_lo; b < c_hi; ++b) {
                        acc = fmaf(S.w_orig_p[b] - d_cur * S.q_p[b], G_sub[b * 128 + tid], acc);
                    }
                    S.tgt[tid] = acc;
                }
                __syncthreads();
            }
        } else {
            aif35_viterbi_window_device(S, arg_cta, d_cur, 0, 64, ring, ring, false);
        }

        if (tid < 14) {
            uint32_t w = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int k = 0; k < 64; ++k) {
                const uint32_t b7 = ((uint32_t) S.st[k] >> 9) & 127u;
                const int bit0 = (7 * k + 9) % 448;
                for (int b = 0; b < 7; ++b) {
                    const int pos = (bit0 + b) % 448;
                    if (pos >= bit_lo && pos < bit_hi && ((b7 >> b) & 1u)) w |= (1u << (pos - bit_lo));
                }
            }
            w14_out[(size_t) row * 14u + tid] = w;
        }
        if (tid < 128) {
            const int p = tid >> 1, cp = aif25_pair_to_colpair(p), col_in = 2 * cp + (tid & 1);
            uint32_t u0, u1;
            aif35_decode_u8(S.st[p], u0, u1);
            q_out[(size_t) row * 128u + col_in] = (float) ((tid & 1) ? u1 : u0) - AIF35_V3_IH4_BIAS;
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row,
        int64_t M, int64_t K, int64_t sp, int span) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    if (row >= M) return;
    const float * ys = Y + row * K + sp * span;
    float e2 = 0.0f;
    for (int i = tid; i < span; i += 128) { const float v = ys[i]; e2 += v * v; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = e2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rrms = sqrtf(tot * (1.0f / (float) span));
        d_row[row] = (rrms > 1e-18f && isfinite(rrms)) ? ((rrms * 1.05f) / V3_IH4_RMS_Q) : 0.0f;
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_mm_accept_if_better(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ w14_cand,
        float * __restrict__ q_best, uint32_t * __restrict__ w14_best,
        int64_t M) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    float lb = E_best[row * 128 + tid] * G_best[row * 128 + tid];
    float lc = E_cand[row * 128 + tid] * G_cand[row * 128 + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[4 + (tid >> 5)] = lc; }
    __syncthreads();
    const float tlb = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float tlc = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    if (tlc < tlb) {
        q_best[row * 128 + tid] = q_cand[row * 128 + tid];
        if (tid < 14) w14_best[row * 14 + tid] = w14_cand[row * 14 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_store_chunk_w14_q(
        const float * __restrict__ q_ch,
        const uint32_t * __restrict__ w14_ch,
        float * __restrict__ q_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t M, int64_t K, int64_t sp, int c_in, int span) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const int64_t ch = sp * (span / 128) + c_in;
    q_all[row * K + ch * 128 + tid] = q_ch[row * 128 + tid];
    if (tid < 14) {
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * blk_b;
        reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 896u + (size_t) (row & 15) * 56u)[tid] =
            w14_ch[row * 14 + tid];
    }
}

static __global__ void __launch_bounds__(128) k_v3_aif35_refit_span_scale_hess(
        const float * __restrict__ q_sp,
        const float * __restrict__ q1_eff,
        const float * __restrict__ SQ0,
        const float * __restrict__ SY0,
        const float * __restrict__ SQ1,
        const float * __restrict__ SY1,
        float * __restrict__ d_row,
        uint8_t * __restrict__ dst_slabs,
        int64_t M, int64_t K, int64_t sp, int span) {
    __shared__ double s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M) return;
    const double q0 = (double) q_sp[row * K + sp * span + tid];
    double num = q0 * (double) SY0[row * 128 + tid];
    double den = q0 * (double) SQ0[row * 128 + tid];
    if (span == 256 && q1_eff && SQ1 && SY1) {
        const double q1 = (double) q1_eff[row * 128 + tid];
        num += q1 * (double) SY1[row * 128 + tid];
        den += q1 * (double) SQ1[row * 128 + tid];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor_sync(0xffffffffu, num, off);
        den += __shfl_xor_sync(0xffffffffu, den, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = num; s_red[4 + (tid >> 5)] = den; }
    __syncthreads();
    if (tid == 0) {
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        const size_t slab_b = (size_t) (K / span) * blk_b;
        uint8_t * blk = dst_slabs + (size_t) (row >> 4) * slab_b + (size_t) sp * blk_b;
        const float d_old = d_row[row];
        if (!(d_old > 0.0f) || !isfinite(d_old)) {
            d_row[row] = 0.0f;
            reinterpret_cast<uint16_t *>(blk)[row & 15] = 0u;
            return;
        }
        uint16_t old_u16 = __half_as_ushort(__float2half_rn(d_old));
        if ((old_u16 & 0x7FFFu) >= 0x7C00u) old_u16 = (uint16_t) ((old_u16 & 0x8000u) | 0x7BFFu);
        const double d_old_q = (double) __half2float(__ushort_as_half(old_u16));

        const double tnum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const double tden = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        double df = (tden > 1e-18 && tnum > 0.0) ? (tnum / tden) : d_old_q;
        if (!isfinite(df) || df < 0.0) df = 0.0;
        uint16_t cand_u16 = __half_as_ushort(__float2half_rn((float) df));
        if ((cand_u16 & 0x7FFFu) >= 0x7C00u) cand_u16 = (uint16_t) ((cand_u16 & 0x8000u) | 0x7BFFu);
        const double d_cand_q = (double) __half2float(__ushort_as_half(cand_u16));

        const double obj_old  = d_old_q  * (d_old_q  * tden - 2.0 * tnum);
        const double obj_cand = d_cand_q * (d_cand_q * tden - 2.0 * tnum);
        const uint16_t chosen_u16 = (d_cand_q > 0.0 && obj_cand <= obj_old) ? cand_u16 : old_u16;
        d_row[row] = __half2float(__ushort_as_half(chosen_u16));
        reinterpret_cast<uint16_t *>(blk)[row & 15] = chosen_u16;
    }
}

// =================================================================================================
// 4. AI6.5NL v8 Zero-Spill GPU Encoder
// =================================================================================================
static __device__ __forceinline__ int dev_ai65_nearest_mag45(float ax) {
    const int idx = __float2int_rz(ax * 2.0f);
    if (idx >= 255) return 44;
    if (idx <= 0)   return 0;
    return (int) c_ai65_nearest256[idx];
}

static __device__ __forceinline__ int dev_ai65_nearest_bonus11(float ax) {
    int best = 0;
    float best_d = fabsf(ax - (float) c_ai65_bonus11[0]);
#pragma unroll
    for (int j = 1; j < 11; ++j) {
        const float d = fabsf(ax - (float) c_ai65_bonus11[j]);
        if (d < best_d) { best_d = d; best = j; }
    }
    return best;
}

static __device__ __forceinline__ uint32_t dev_ai65_quant_pair(
        float a0, float a1, float inv_d, int & q0_out, int & q1_out) {
    const float x0 = a0 * inv_d, x1 = a1 * inv_d;
    const int m0 = dev_ai65_nearest_mag45(x0), m1 = dev_ai65_nearest_mag45(x1);
    int q0 = (int) c_ai65_mag45[m0], q1 = (int) c_ai65_mag45[m1];
    uint32_t u11 = (uint32_t) (m1 * 45 + m0);
    if (x0 >= 124.0f || x1 >= 124.0f) {
        float best_e = (x0 - (float) q0) * (x0 - (float) q0) + (x1 - (float) q1) * (x1 - (float) q1);
        if (x0 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x1), c1 = (int) c_ai65_bonus11[j];
            const float e = (x0 - 127.0f) * (x0 - 127.0f) + (x1 - (float) c1) * (x1 - (float) c1);
            if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) j; }
        }
        if (x1 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x0), c0 = (int) c_ai65_bonus11[j];
            const float e = (x0 - (float) c0) * (x0 - (float) c0) + (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) j; }
        }
        if (x0 >= 124.0f && x1 >= 124.0f) {
            const float e = (x0 - 127.0f) * (x0 - 127.0f) + (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
        }
    }
    q0_out = q0; q1_out = q1;
    return u11;
}

static __device__ __forceinline__ void dev_reduce64_sum3(float & a, float & b, float & c, float s_red[6], int tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
        c += __shfl_xor_sync(0xffffffffu, c, off);
    }
    const int warp = tid >> 5;
    if ((tid & 31) == 0) { s_red[warp * 3 + 0] = a; s_red[warp * 3 + 1] = b; s_red[warp * 3 + 2] = c; }
    __syncthreads();
    a = s_red[0] + s_red[3]; b = s_red[1] + s_red[4]; c = s_red[2] + s_red[5];
    __syncthreads();
}

static __global__ void __launch_bounds__(64, 8) k_v3_ai65nl_encode_chunk(
        const float * __restrict__ Y, const float * __restrict__ W_rot_orig,
        uint8_t * __restrict__ dst_slabs, float * __restrict__ err_blk,
        int64_t M, int64_t K, int64_t ch0, int64_t nch_batch) {
    __shared__ float s_red[6];
    __shared__ uint32_t s_code[64];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x, ch = ch0 + (int64_t) blockIdx.y;
    if (row >= M || ch >= ch0 + nch_batch) return;

    const float * y128 = Y + row * K + ch * 128;
    const float v0 = y128[2 * tid + 0], v1 = y128[2 * tid + 1];
    const float a0 = fabsf(v0), a1 = fabsf(v1);
    float sum2 = a0 * a0 + a1 * a1, amax = fmaxf(a0, a1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) { s_red[(tid >> 5) * 2 + 0] = sum2; s_red[(tid >> 5) * 2 + 1] = amax; }
    __syncthreads();
    sum2 = s_red[0] + s_red[2]; amax = fmaxf(s_red[1], s_red[3]);
    __syncthreads();

    uint16_t best_dh = 0u; float best_df = 0.0f;
    if (sum2 > 0.0f) {
        const float rms = sqrtf(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = fminf(s_init * 0.72f, s_max * 0.85f), hi = fmaxf(s_init * 1.32f, s_max * 1.05f);
        float best_err = 1e38f;
        for (int step = 0; step < 21; ++step) {
            uint16_t dh = __half_as_ushort(__float2half_rn(lo + (hi - lo) * ((float) step * (1.0f / 20.0f))));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                const float d = __half2float(__ushort_as_half(dh));
                if (!(d > 0.0f)) break;
                int q0, q1;
                (void) dev_ai65_quant_pair(a0, a1, 1.0f / d, q0, q1);
                const float e0 = a0 - (float) q0 * d, e1 = a1 - (float) q1 * d;
                float err = e0 * e0 + e1 * e1, num = a0 * (float) q0 + a1 * (float) q1, den = (float) (q0 * q0 + q1 * q1);
                dev_reduce64_sum3(err, num, den, s_red, tid);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = d; }
                if (!(den > 0.0f)) break;
                uint16_t dh2 = __half_as_ushort(__float2half_rn(num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            const uint16_t dh = (uint16_t) ci;
            const float d = __half2float(__ushort_as_half(dh));
            if (!(d > 0.0f)) continue;
            int q0, q1;
            (void) dev_ai65_quant_pair(a0, a1, 1.0f / d, q0, q1);
            const float e0 = a0 - (float) q0 * d, e1 = a1 - (float) q1 * d;
            float err = e0 * e0 + e1 * e1, z0 = 0.0f, z1 = 0.0f;
            dev_reduce64_sum3(err, z0, z1, s_red, tid);
            if (err < best_err) { best_err = err; best_dh = dh; best_df = d; }
        }
    }
    int q0 = 0, q1 = 0; uint32_t u11 = 0u;
    if (best_df > 0.0f) u11 = dev_ai65_quant_pair(a0, a1, 1.0f / best_df, q0, q1);
    const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u, s1 = (v1 < 0.0f) ? 1u : 0u;
    s_code[tid] = (s1 << 12) | (s0 << 11) | (u11 & 0x7FFu);
    __syncthreads();

    const int64_t g = row >> 4, nch = K / 128;
    const int r = (int) (row & 15);
    uint8_t * unit = dst_slabs + (size_t) g * (size_t) nch * 1696u + (size_t) ch * 1696u;
    const size_t d_off = (ch & 1) ? 0u : 1664u, w_off = (ch & 1) ? 32u : 0u;
    if (tid == 0) reinterpret_cast<uint16_t *>(unit + d_off)[r] = best_dh;
    if (tid < 26) {
        const int h = (tid >= 13) ? 1 : 0, wi = tid - h * 13;
        const int bit_lo = wi * 32, bit_hi = bit_lo + 32;
        uint32_t word = 0u;
        for (int p = 0; p < 32; ++p) {
            const int bpos = p * 13;
            if (bpos + 13 <= bit_lo || bpos >= bit_hi) continue;
            const uint32_t code = s_code[h * 32 + p];
            const int sh = bpos - bit_lo;
            word |= (sh >= 0) ? (code << sh) : (code >> (-sh));
        }
        reinterpret_cast<uint32_t *>(unit + w_off)[(h * 13 + wi) * 16 + r] = word;
    }
    if (err_blk) {
        err_blk[row * 128 + 2 * tid + 0] = W_rot_orig[row * K + ch * 128 + 2 * tid + 0] - (s0 ? -(float) q0 : (float) q0) * best_df;
        err_blk[row * 128 + 2 * tid + 1] = W_rot_orig[row * K + ch * 128 + 2 * tid + 1] - (s1 ? -(float) q1 : (float) q1) * best_df;
    }
}

// =================================================================================================
// 4B. AI6.5NL Intra-128 Exact 2x2 Pairwise LDLQ Zero-Spill GPU Kernel (matches CPU bit-for-bit!)
// =================================================================================================
static __device__ __forceinline__ uint32_t dev_ai65_quant_pair_w(
        float v0, float v1, float inv_d, float wt0, float wt1, int & q0_s, int & q1_s) {
    const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
    const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
    const float x0 = fabsf(v0) * inv_d, x1 = fabsf(v1) * inv_d;
    const int m0 = dev_ai65_nearest_mag45(x0), m1 = dev_ai65_nearest_mag45(x1);
    int q0 = (int) c_ai65_mag45[m0], q1 = (int) c_ai65_mag45[m1];
    uint32_t u11 = (uint32_t) (m1 * 45 + m0);
    if (x0 >= 124.0f || x1 >= 124.0f) {
        float best_e = wt0 * (x0 - (float) q0) * (x0 - (float) q0) + wt1 * (x1 - (float) q1) * (x1 - (float) q1);
        if (x0 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x1), c1 = (int) c_ai65_bonus11[j];
            const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - (float) c1) * (x1 - (float) c1);
            if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) j; }
        }
        if (x1 >= 124.0f) {
            const int j = dev_ai65_nearest_bonus11(x0), c0 = (int) c_ai65_bonus11[j];
            const float e = wt0 * (x0 - (float) c0) * (x0 - (float) c0) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) j; }
        }
        if (x0 >= 124.0f && x1 >= 124.0f) {
            const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
            if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
        }
    }
    q0_s = s0 ? -q0 : q0;
    q1_s = s1 ? -q1 : q1;
    return (s1 << 12) | (s0 << 11) | u11;
}

static __global__ void __launch_bounds__(128, 4) k_v3_ai65nl_encode_chunk_ldlq(
        const float * __restrict__ Y,
        const float * __restrict__ W_rot_orig,
        const float * __restrict__ G_pair,   // [128 x 128]
        const float * __restrict__ D_pair,   // [128]
        uint8_t * __restrict__ dst_slabs,
        float * __restrict__ err_blk,
        int64_t M, int64_t K, int64_t ch) {
    __shared__ float s_y[128];
    __shared__ float s_y0[128];
    __shared__ float s_dp[128];
    __shared__ float s_red[12];
    __shared__ uint32_t s_code[64];
    __shared__ float s_e01[2];
    __shared__ uint16_t s_dh;
    __shared__ float s_df;

    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;

    const float * y128 = Y + row * K + ch * 128;
    const float val = y128[tid];
    s_y[tid]  = val;
    s_y0[tid] = val;
    s_dp[tid] = D_pair ? D_pair[tid] : 1.0f;

    float sum2 = val * val, amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) {
        s_red[(tid >> 5) * 2 + 0] = sum2;
        s_red[(tid >> 5) * 2 + 1] = amax;
    }
    __syncthreads();
    sum2 = s_red[0] + s_red[2] + s_red[4] + s_red[6];
    amax = fmaxf(fmaxf(s_red[1], s_red[3]), fmaxf(s_red[5], s_red[7]));
    __syncthreads();

    // Scale search (64 active threads = 64 pairs, weighted by D_pair!)
    if (tid == 0) { s_dh = 0u; s_df = 0.0f; }
    __syncthreads();

    if (sum2 > 0.0f) {
        const float rms = sqrtf(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = fminf(s_init * 0.72f, s_max * 0.85f);
        const float hi = fmaxf(s_init * 1.32f, s_max * 1.05f);
        const float v0 = (tid < 64) ? s_y0[2 * tid + 0] : 0.0f;
        const float v1 = (tid < 64) ? s_y0[2 * tid + 1] : 0.0f;
        const float w0 = (tid < 64) ? s_dp[2 * tid + 0] : 0.0f;
        const float w1 = (tid < 64) ? s_dp[2 * tid + 1] : 0.0f;

        uint16_t best_dh = 0u;
        float best_df = 0.0f, best_err = 1e38f;

        auto eval_dh_all = [&](uint16_t dh, float & out_err, float & out_num, float & out_den) {
            const float d = __half2float(__ushort_as_half(dh));
            float e = 0.0f, nm = 0.0f, dn = 0.0f;
            if (d > 0.0f && tid < 64) {
                int q0, q1;
                (void) dev_ai65_quant_pair_w(v0, v1, 1.0f / d, w0, w1, q0, q1);
                const float e0 = v0 - (float) q0 * d;
                const float e1 = v1 - (float) q1 * d;
                e  = w0 * e0 * e0 + w1 * e1 * e1;
                nm = w0 * v0 * (float) q0 + w1 * v1 * (float) q1;
                dn = w0 * (float) (q0 * q0) + w1 * (float) (q1 * q1);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                e  += __shfl_xor_sync(0xffffffffu, e, off);
                nm += __shfl_xor_sync(0xffffffffu, nm, off);
                dn += __shfl_xor_sync(0xffffffffu, dn, off);
            }
            const int wp = tid >> 5;
            if ((tid & 31) == 0 && wp < 2) {
                s_red[wp * 3 + 0] = e;
                s_red[wp * 3 + 1] = nm;
                s_red[wp * 3 + 2] = dn;
            }
            __syncthreads();
            out_err = (d > 0.0f) ? (s_red[0] + s_red[3]) : 1e38f;
            out_num = s_red[1] + s_red[4];
            out_den = s_red[2] + s_red[5];
            __syncthreads();
        };

        for (int step = 0; step < 21; ++step) {
            uint16_t dh = __half_as_ushort(__float2half_rn(lo + (hi - lo) * ((float) step * (1.0f / 20.0f))));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                float err, num, den;
                eval_dh_all(dh, err, num, den);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = __half2float(__ushort_as_half(dh)); }
                if (!(den > 0.0f) || !(num > 0.0f)) break;
                uint16_t dh2 = __half_as_ushort(__float2half_rn(num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            float err, num, den;
            eval_dh_all((uint16_t) ci, err, num, den);
            if (err < best_err) { best_err = err; best_dh = (uint16_t) ci; best_df = __half2float(__ushort_as_half(best_dh)); }
        }
        if (!(best_df > 0.0f)) {
            best_dh = __half_as_ushort(__float2half_rn(amax / 127.0f));
            if ((best_dh & 0x7FFFu) >= 0x7C00u) best_dh = 0x7BFFu;
            best_df = __half2float(__ushort_as_half(best_dh));
        }
        if (tid == 0) { s_dh = best_dh; s_df = best_df; }
    }
    __syncthreads();

    const float best_df = s_df;
    const float inv_d = (best_df > 0.0f) ? (1.0f / best_df) : 0.0f;

    // 64-step exact forward pairwise LDLQ inside the 128-col chunk!
    for (int p = 0; p < 64; ++p) {
        const int c0 = 2 * p, c1 = 2 * p + 1;
        if (tid == 0) {
            int q0 = 0, q1 = 0;
            uint32_t code = 0u;
            if (best_df > 0.0f) {
                code = dev_ai65_quant_pair_w(s_y[c0], s_y[c1], inv_d, s_dp[c0], s_dp[c1], q0, q1);
            }
            s_code[p] = code;
            const float wh0 = (float) q0 * best_df;
            const float wh1 = (float) q1 * best_df;
            s_e01[0] = s_y0[c0] - wh0;
            s_e01[1] = s_y0[c1] - wh1;
            if (err_blk && W_rot_orig) {
                err_blk[row * 128 + c0] = W_rot_orig[row * K + ch * 128 + c0] - wh0;
                err_blk[row * 128 + c1] = W_rot_orig[row * K + ch * 128 + c1] - wh1;
            }
        }
        __syncthreads();
        if (G_pair && tid > c1) {
            s_y[tid] = fmaf(s_e01[0], G_pair[c0 * 128 + tid], fmaf(s_e01[1], G_pair[c1 * 128 + tid], s_y[tid]));
        }
        __syncthreads();
    }

    // Write packed AI65NL unit (mirrored layout)
    const int64_t g = row >> 4, nch = K / 128;
    const int r = (int) (row & 15);
    uint8_t * unit = dst_slabs + (size_t) g * (size_t) nch * 1696u + (size_t) ch * 1696u;
    const size_t d_off = (ch & 1) ? 0u : 1664u;
    const size_t w_off = (ch & 1) ? 32u : 0u;
    if (tid == 0) reinterpret_cast<uint16_t *>(unit + d_off)[r] = s_dh;
    if (tid < 26) {
        const int h  = (tid < 13) ? 0 : 1;
        const int wi = (tid < 13) ? tid : (tid - 13);
        const int bit_lo = wi * 32, bit_hi = bit_lo + 32;
        uint32_t acc = 0u;
        for (int p = 0; p < 32; ++p) {
            const int bpos = p * 13;
            if (bpos + 13 <= bit_lo || bpos >= bit_hi) continue;
            const uint32_t code = s_code[h * 32 + p];
            const int sh = bpos - bit_lo;
            acc |= (sh >= 0) ? (code << sh) : (code >> (-sh));
        }
        uint32_t * words = reinterpret_cast<uint32_t *>(unit + w_off);
        words[(h * 13 + wi) * 16 + r] = acc;
    }
}

// =================================================================================================
// 4C. Unified AIT2/3/4_U2 (_512 / _U) & AIT5_U Zero-Spill GPU Encoder (ROLL=64 2-Pass Pinned Circular Viterbi!)
// =================================================================================================
static __device__ __forceinline__ int dev_aik_level_u8(uint32_t state, uint32_t C_mul) {
    const uint32_t x = state * C_mul;
    // Sum of the four unsigned bytes of x plus the rounding bias 2 (max 4*255+2 = 1022, no overflow).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return (int) (__dp4a(x, 0x01010101u, 2u) >> 2); // in [0..255], value = lv - 128
#else
    return (int) (((x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu) + 2u) >> 2);
#endif
}

template <int KBITS, uint32_t CMUL>
static __global__ void __launch_bounds__(256, 1) k_v3_aitk_encode_chunk128(
        const float * __restrict__ src_mat,  // [M, src_stride]
        int64_t src_stride,
        int64_t src_col0,
        const float * __restrict__ d_row,    // [M]
        float * __restrict__ q_out,          // [M, 128]
        uint32_t * __restrict__ wd_out,      // [n_slabs * 16 * (4*KBITS)]
        uint8_t * __restrict__ arg_pool,     // [gridDim.x * 128 * G]
        float * __restrict__ mscr_pool,      // used ONLY when KBITS == 2: [gridDim.x * 2 * 16384]
        int64_t M) {
    constexpr int G       = 1 << (16 - KBITS);
    constexpr int N_TRANS = 1 << KBITS;
    constexpr int TW      = 4 * KBITS;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_TRANS - 1);

    extern __shared__ float smem_dp[]; // 32 KB (k=4), 64 KB (k=3), 0 B (k=2)
    __shared__ float   s_tgt[128];
    __shared__ float   s_d16[16];
    __shared__ float   s_em[256];
    __shared__ float   s_redv[8];
    __shared__ int     s_reds[8];
    __shared__ uint8_t s_sym[128];
    __shared__ int     s_bnd;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t n_tiles = M; // (M/16) slabs * 16 tiles/slab == M tiles!

    uint8_t * arg_cta = arg_pool + (size_t) blockIdx.x * 128u * (size_t) G;
    float * dp0 = (KBITS == 2) ? (mscr_pool + (size_t) blockIdx.x * 2u * (size_t) G) : smem_dp;
    float * dp1 = dp0 + G;

    for (int64_t tile_idx = (int64_t) blockIdx.x; tile_idx < n_tiles; tile_idx += (int64_t) gridDim.x) {
        const int64_t g  = tile_idx >> 4;
        const int     ct = (int) (tile_idx & 15);

        if (tid < 16) s_d16[tid] = d_row[g * 16 + tid];
        if (tid < 128) {
            const int rr = tid >> 3;
            const int cc = ct * 8 + (tid & 7);
            s_tgt[tid] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc];
        }
        __syncthreads();

        float * cur = dp0;
        float * nxt = dp1;
        const float INF = 1e30f;

        auto run_step = [&](int n, uint8_t * arow) {
            const float dr = s_d16[n >> 3];
            const float tv = s_tgt[n];
            const float diff = dr * (float) (tid - 128) - tv;
            s_em[tid] = diff * diff;
            __syncthreads();

            for (int gn = tid; gn < G; gn += 256) {
                float best = INF;
                uint8_t b_hi = 0u;
#pragma unroll
                for (int hi = 0; hi < N_TRANS; ++hi) {
                    const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) gn;
                    const float c = cur[s >> KBITS] + s_em[dev_aik_level_u8(s, CMUL)];
                    if (c < best) { best = c; b_hi = (uint8_t) hi; }
                }
                nxt[gn] = best;
                if (arow) arow[gn] = b_hi;
            }
            __syncthreads();
            float * tmp = cur; cur = nxt; nxt = tmp;

            if ((n & 15) == 15) {
                const float ref = cur[0];
                __syncthreads();
                if (ref < 1e20f && ref > -1e20f) {
                    for (int gn = tid; gn < G; gn += 256) cur[gn] -= ref;
                    __syncthreads();
                }
            }
        };

        // Pass 1: 192 steps (128 + ROLL=64 lookahead), record arg for t in [128..191] -> exact bnd_g at n=0
        for (int gn = tid; gn < G; gn += 256) cur[gn] = 0.0f;
        __syncthreads();
        for (int t = 0; t < 192; ++t) {
            uint8_t * arow = (t >= 128) ? (arg_cta + (size_t) (t - 128) * (size_t) G) : nullptr;
            run_step(t & 127, arow);
        }

        // Global argmin over cur[0..G-1]
        float bv = INF;
        int   bs = 0;
        for (int gn = tid; gn < G; gn += 256) {
            const float v = cur[gn];
            if (v < bv || (v == bv && gn < bs)) { bv = v; bs = gn; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
        }
        if (lane == 0) { s_redv[warp] = bv; s_reds[warp] = bs; }
        __syncthreads();
        if (tid == 0) {
            float gb = s_redv[0]; int gs = s_reds[0];
            for (int w = 1; w < 8; ++w) {
                if (s_redv[w] < gb || (s_redv[w] == gb && s_reds[w] < gs)) { gb = s_redv[w]; gs = s_reds[w]; }
            }
            int g_cur = gs;
            for (int t = 63; t >= 0; --t) {
                const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
                g_cur = (int) (s >> KBITS);
            }
            s_bnd = g_cur;
        }
        __syncthreads();

        // Pass 2: 128 steps pinned st_in = s_bnd, st_out = s_bnd (100% exact circular wrap!)
        const int bnd_g = s_bnd;
        for (int gn = tid; gn < G; gn += 256) cur[gn] = (gn == bnd_g) ? 0.0f : INF;
        __syncthreads();
        for (int t = 0; t < 128; ++t) {
            run_step(t, arg_cta + (size_t) t * (size_t) G);
        }
        if (tid == 0) {
            int g_cur = bnd_g;
            for (int t = 127; t >= 0; --t) {
                const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
                s_sym[t] = (uint8_t) (s & SYM_MASK);
                const int rr = t >> 3, cc = ct * 8 + (t & 7);
                q_out[(g * 16 + rr) * 128 + cc] = (float) (dev_aik_level_u8(s, CMUL) - 128);
                g_cur = (int) (s >> KBITS);
            }
        }
        __syncthreads();

        // Pack MSB-first into wd_out[tile_idx * TW + w]
        if (tid < TW) {
            uint32_t word = 0u;
            const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
            for (int n = 0; n < 128; ++n) {
                const int b0 = n * KBITS;
                if (b0 + KBITS <= bit_lo || b0 >= bit_hi) continue;
                const uint32_t sy = (uint32_t) s_sym[n];
#pragma unroll
                for (int b = 0; b < KBITS; ++b) {
                    const int pos = b0 + b;
                    if (pos >= bit_lo && pos < bit_hi && ((sy >> (KBITS - 1 - b)) & 1u)) {
                        word |= (1u << (31 - (pos - bit_lo)));
                    }
                }
            }
            wd_out[tile_idx * (int64_t) TW + tid] = word;
        }
        __syncthreads();
    }
}

// Intra-128 8-column tile-to-tile LDLQ kernel for AITk (exact FMTFREEZE 16x8 tile granularity, 0 broken tiles!).
// One CTA owns one 16-row slab x 128 cols (8 KB SMEM for s_y[16][128]) and loops ct = 0..15 sequentially,
// propagating exact (w_orig - d*q) @ G_sub8 error into remaining tiles [(ct+1)*8 .. 127] after every tile.
template <int KBITS, uint32_t CMUL>
static __global__ void __launch_bounds__(256, 1) k_v3_aitk_encode_chunk128_blk8(
        const float * __restrict__ src_mat,  // [M, src_stride] (original Y for this chunk)
        int64_t src_stride,
        int64_t src_col0,
        const float * __restrict__ d_row,    // [M]
        const float * __restrict__ G_sub8,   // [128, 128] row-major intra-128 blk8 feedback matrix
        float * __restrict__ q_out,          // [M, 128]
        uint32_t * __restrict__ wd_out,      // [n_slabs * 16 * (4*KBITS)]
        uint8_t * __restrict__ arg_pool,     // [gridDim.x * 128 * G]
        float * __restrict__ mscr_pool,      // used ONLY when KBITS == 2: [gridDim.x * 2 * 16384]
        int64_t n_slabs) {
    constexpr int G       = 1 << (16 - KBITS);
    constexpr int N_TRANS = 1 << KBITS;
    constexpr int TW      = 4 * KBITS;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_TRANS - 1);

    extern __shared__ float smem_dp[]; // 16 KB (k=5), 32 KB (k=4), 64 KB (k=3), 0 B (k=2)
    __shared__ float   s_y[16 * 128];  // 8 KB working rotated targets updated tile-by-tile
    __shared__ float   s_tgt[128];
    __shared__ float   s_err[128];     // 16 x 8 true quantization error (w_orig - d*q) of current tile
    __shared__ float   s_d16[16];
    __shared__ float   s_em[256];
    __shared__ float   s_redv[8];
    __shared__ int     s_reds[8];
    __shared__ uint8_t s_sym[128];
    __shared__ int     s_bnd;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    uint8_t * arg_cta = arg_pool + (size_t) blockIdx.x * 128u * (size_t) G;
    float * dp0 = (KBITS == 2) ? (mscr_pool + (size_t) blockIdx.x * 2u * (size_t) G) : smem_dp;
    float * dp1 = dp0 + G;

    for (int64_t g = (int64_t) blockIdx.x; g < n_slabs; g += (int64_t) gridDim.x) {
        if (tid < 16) s_d16[tid] = d_row[g * 16 + tid];
        for (int idx = tid; idx < 16 * 128; idx += 256) {
            const int rr = idx >> 7;
            const int cc = idx & 127;
            s_y[idx] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc];
        }
        __syncthreads();

        for (int ct = 0; ct < 16; ++ct) {
            if (tid < 128) {
                const int rr = tid >> 3;
                const int cc = ct * 8 + (tid & 7);
                s_tgt[tid] = s_y[rr * 128 + cc];
            }
            __syncthreads();

            float * cur = dp0;
            float * nxt = dp1;
            const float INF = 1e30f;

            auto run_step = [&](int n, uint8_t * arow) {
                const float dr = s_d16[n >> 3];
                const float tv = s_tgt[n];
                const float diff = dr * (float) (tid - 128) - tv;
                s_em[tid] = diff * diff;
                __syncthreads();

                for (int gn = tid; gn < G; gn += 256) {
                    float best = INF;
                    uint8_t b_hi = 0u;
#pragma unroll
                    for (int hi = 0; hi < N_TRANS; ++hi) {
                        const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) gn;
                        const float c = cur[s >> KBITS] + s_em[dev_aik_level_u8(s, CMUL)];
                        if (c < best) { best = c; b_hi = (uint8_t) hi; }
                    }
                    nxt[gn] = best;
                    if (arow) arow[gn] = b_hi;
                }
                __syncthreads();
                float * tmp = cur; cur = nxt; nxt = tmp;

                if ((n & 15) == 15) {
                    const float ref = cur[0];
                    __syncthreads();
                    if (ref < 1e20f && ref > -1e20f) {
                        for (int gn = tid; gn < G; gn += 256) cur[gn] -= ref;
                        __syncthreads();
                    }
                }
            };

            // Pass 1: 192 steps (128 + ROLL=64 lookahead)
            for (int gn = tid; gn < G; gn += 256) cur[gn] = 0.0f;
            __syncthreads();
            for (int t = 0; t < 192; ++t) {
                uint8_t * arow = (t >= 128) ? (arg_cta + (size_t) (t - 128) * (size_t) G) : nullptr;
                run_step(t & 127, arow);
            }

            float bv = INF;
            int   bs = 0;
            for (int gn = tid; gn < G; gn += 256) {
                const float v = cur[gn];
                if (v < bv || (v == bv && gn < bs)) { bv = v; bs = gn; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int   os = __shfl_xor_sync(0xffffffffu, bs, off);
                if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
            }
            if (lane == 0) { s_redv[warp] = bv; s_reds[warp] = bs; }
            __syncthreads();
            if (tid == 0) {
                float gb = s_redv[0]; int gs = s_reds[0];
                for (int w = 1; w < 8; ++w) {
                    if (s_redv[w] < gb || (s_redv[w] == gb && s_reds[w] < gs)) { gb = s_redv[w]; gs = s_reds[w]; }
                }
                int g_cur = gs;
                for (int t = 63; t >= 0; --t) {
                    const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
                    const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
                    g_cur = (int) (s >> KBITS);
                }
                s_bnd = g_cur;
            }
            __syncthreads();

            // Pass 2: 128 steps pinned st_in = s_bnd, st_out = s_bnd
            const int bnd_g = s_bnd;
            for (int gn = tid; gn < G; gn += 256) cur[gn] = (gn == bnd_g) ? 0.0f : INF;
            __syncthreads();
            for (int t = 0; t < 128; ++t) {
                run_step(t, arg_cta + (size_t) t * (size_t) G);
            }
            if (tid == 0) {
                int g_cur = bnd_g;
                for (int t = 127; t >= 0; --t) {
                    const uint8_t hi = arg_cta[(size_t) t * (size_t) G + (size_t) g_cur];
                    const uint32_t s = ((uint32_t) hi << (16 - KBITS)) | (uint32_t) g_cur;
                    s_sym[t] = (uint8_t) (s & SYM_MASK);
                    const int rr = t >> 3, cc = ct * 8 + (t & 7);
                    const float qv = (float) (dev_aik_level_u8(s, CMUL) - 128);
                    q_out[(g * 16 + rr) * 128 + cc] = qv;
                    s_err[t] = src_mat[(g * 16 + rr) * src_stride + src_col0 + cc] - s_d16[rr] * qv;
                    g_cur = (int) (s >> KBITS);
                }
            }
            __syncthreads();

            // Pack MSB-first into wd_out[(g * 16 + ct) * TW + w]
            const int64_t tile_idx = g * 16 + (int64_t) ct;
            if (tid < TW) {
                uint32_t word = 0u;
                const int bit_lo = tid * 32, bit_hi = bit_lo + 32;
                for (int n = 0; n < 128; ++n) {
                    const int b0 = n * KBITS;
                    if (b0 + KBITS <= bit_lo || b0 >= bit_hi) continue;
                    const uint32_t sy = (uint32_t) s_sym[n];
#pragma unroll
                    for (int b = 0; b < KBITS; ++b) {
                        const int pos = b0 + b;
                        if (pos >= bit_lo && pos < bit_hi && ((sy >> (KBITS - 1 - b)) & 1u)) {
                            word |= (1u << (31 - (pos - bit_lo)));
                        }
                    }
                }
                wd_out[tile_idx * (int64_t) TW + tid] = word;
            }

            // Intra-128 tile-to-tile LDLQ update onto remaining tiles [(ct+1)*8 .. 127]
            if (ct < 15) {
                const int c_start = (ct + 1) * 8;
                const int rem_c = 128 - c_start;
                for (int idx = tid; idx < 16 * rem_c; idx += 256) {
                    const int rr = idx / rem_c;
                    const int cc = c_start + (idx - rr * rem_c);
                    float acc = s_y[rr * 128 + cc];
                    const float * erow = s_err + rr * 8;
#pragma unroll
                    for (int a = 0; a < 8; ++a) {
                        acc = fmaf(erow[a], G_sub8[(ct * 8 + a) * 128 + cc], acc);
                    }
                    s_y[rr * 128 + cc] = acc;
                }
            }
            __syncthreads();
        }
    }
}

static __global__ void __launch_bounds__(128, 4) k_v3_aitk_init_span_scale(
        const float * __restrict__ Y, float * __restrict__ d_row,
        int64_t M, int64_t K, int64_t sp, int span, float smul) {
    __shared__ float s_red[4];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;
    const float * ysp = Y + row * K + sp * (int64_t) span;
    float s2 = 0.0f;
    for (int i = tid; i < span; i += 128) {
        const float v = ysp[i];
        s2 = fmaf(v, v, s2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = s2;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rms = sqrtf(tot / (float) span);
        const uint16_t du = (rms > 1e-12f) ? __half_as_ushort(__float2half_rn((rms * smul) / 37.018f)) : 0u;
        d_row[row] = __half2float(__ushort_as_half(du));
    }
}

static __global__ void __launch_bounds__(256, 2) k_v3_aitk_mm_accept_slab(
        const float * __restrict__ E_best, const float * __restrict__ G_best,
        const float * __restrict__ E_cand, const float * __restrict__ G_cand,
        const float * __restrict__ q_cand, const uint32_t * __restrict__ wd_cand,
        float * __restrict__ q_best, uint32_t * __restrict__ wd_best,
        int64_t n_slabs, int tw) {
    __shared__ float s_red[16];
    const int tid = threadIdx.x;
    const int64_t g = (int64_t) blockIdx.x;
    if (g >= n_slabs) return;

    const int64_t base = g * 16 * 128;
    float lb = 0.0f, lc = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        lb = fmaf(E_best[base + i], G_best[base + i], lb);
        lc = fmaf(E_cand[base + i], G_cand[base + i], lc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lb += __shfl_xor_sync(0xffffffffu, lb, off);
        lc += __shfl_xor_sync(0xffffffffu, lc, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = lb; s_red[8 + (tid >> 5)] = lc; }
    __syncthreads();
    if (tid == 0) {
        float tb = 0.0f, tc = 0.0f;
        for (int w = 0; w < 8; ++w) { tb += s_red[w]; tc += s_red[8 + w]; }
        s_red[0] = (tc < tb) ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (s_red[0] > 0.5f) {
        for (int i = tid; i < 2048; i += 256) q_best[base + i] = q_cand[base + i];
        const int n_words = 16 * tw;
        const int64_t wbase = g * (int64_t) n_words;
        for (int i = tid; i < n_words; i += 256) wd_best[wbase + i] = wd_cand[wbase + i];
    }
}

static __global__ void __launch_bounds__(256, 2) k_v3_aitk_store_chunk(
        const float * __restrict__ q_best,
        const uint32_t * __restrict__ wd_best,
        float * __restrict__ qf_all,
        uint8_t * __restrict__ dst_slabs,
        int64_t n_slabs, int64_t K, int64_t sp, int c_in, int kbits, int units) {
    const int tid = threadIdx.x;
    const int64_t g = (int64_t) blockIdx.x;
    if (g >= n_slabs) return;

    const int64_t ch = sp * (int64_t) units + (int64_t) c_in;
    for (int i = tid; i < 2048; i += 256) {
        const int r = i >> 7, c = i & 127;
        qf_all[(g * 16 + r) * K + ch * 128 + c] = q_best[(g * 16 + r) * 128 + c];
    }
    const int tw = 4 * kbits;
    const int n_words = 16 * tw;
    const size_t blk_b = (size_t) (32 + units * 16 * 16 * kbits);
    const size_t sb = (size_t) (K / ((int64_t) units * 128)) * blk_b;
    uint8_t * blk = dst_slabs + (size_t) g * sb + (size_t) sp * blk_b;
    uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + 32u + (size_t) c_in * 16u * (size_t) (16 * kbits));
    const uint32_t * wsrc = wd_best + g * (int64_t) n_words;
    for (int i = tid; i < n_words; i += 256) wdst[i] = wsrc[i];
}

static __global__ void __launch_bounds__(128, 4) k_v3_aitk_refit_span_scale_hess(
        const float * __restrict__ qf_all,
        const float * __restrict__ SQ_span, // [units][M * 128]
        const float * __restrict__ SY_span, // [units][M * 128]
        float * __restrict__ d_row,
        uint8_t * __restrict__ dst_slabs,
        int64_t M, int64_t K, int64_t sp, int kbits, int units) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= M) return;

    const float * qsp = qf_all + row * K + sp * (int64_t) units * 128;
    float num = 0.0f, den = 0.0f;
    for (int u = 0; u < units; ++u) {
        const float qv = qsp[u * 128 + tid];
        const size_t off = (size_t) u * (size_t) M * 128u + (size_t) row * 128u + (size_t) tid;
        num = fmaf(qv, SY_span[off], num);
        den = fmaf(qv, SQ_span[off], den);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor_sync(0xffffffffu, num, off);
        den += __shfl_xor_sync(0xffffffffu, den, off);
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = num; s_red[4 + (tid >> 5)] = den; }
    __syncthreads();
    if (tid == 0) {
        const float tnum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float tden = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float df = (tden > 1e-18f && tnum > 0.0f) ? __fdiv_rn(tnum, tden) : d_row[row];
        if (!isfinite(df)) df = 0.0f;
        uint16_t du = __half_as_ushort(__float2half_rn(df));
        if ((du & 0x7FFFu) >= 0x7C00u) du = (uint16_t) ((du & 0x8000u) | 0x7BFFu);
        d_row[row] = __half2float(__ushort_as_half(du));

        const int64_t g = row >> 4;
        const int r = (int) (row & 15);
        const size_t blk_b = (size_t) (32 + units * 16 * 16 * kbits);
        const size_t sb = (size_t) (K / ((int64_t) units * 128)) * blk_b;
        reinterpret_cast<uint16_t *>(dst_slabs + (size_t) g * sb + (size_t) sp * blk_b)[r] = du;
    }
}

// =================================================================================================
// 5. Upgraded Host Driver (GPU Full/Diag Hessian-LDLQ + Intra-128 Sub-Block/MM-Viterbi + Scale Polish)
// =================================================================================================
static int gpu_encode_impl(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (!ai4_v3_is_v3_type(type) || !W_host || !dst_host || M <= 0 || K <= 0) return 1;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return 2;

    const int rb = ai4_v3_rot_size(type, K);
    const bool use_ldlq = (plan != nullptr) || (U_rot_legacy != nullptr);
    // One decision for the AITk intra-128 blk8 route, taken before any upload so the feedback uploads, scratch sizes and
    // launches all follow it (ai4_v3_plan_prefers_aitk_blk8 already requires plan->for_aitk and a non-empty G_sub8).
    const bool use_blk8 = ai4_v3_is_aitk_type(type) && ai4_v3_plan_prefers_aitk_blk8(plan, opts);
    const size_t slab_b = ai4_v3_tensor_nbytes(type, 16, K);
    if (slab_b == 0 || (M % 16) != 0) return 2;

    const int64_t mem_budget_bytes = ai4_v3_is_aitk_type(type) ? (128u * 1024u * 1024u) : (256u * 1024u * 1024u);
    const int64_t max_rows_by_mem = std::max<int64_t>(
        16, (mem_budget_bytes / (K * (int64_t) sizeof(float))) & ~15LL);
    const int64_t M_chunk = std::min<int64_t>(M, std::min<int64_t>(32768, max_rows_by_mem));
    const size_t chunk_elems  = (size_t) M_chunk * (size_t) K;
    const size_t chunk_nbytes = (size_t) (M_chunk / 16) * slab_b;
    const int64_t nch = K / 128;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    V3_CU_CHECK(cudaEventCreate(&ev0));
    V3_CU_CHECK(cudaEventCreate(&ev1));

    float * d_W = nullptr, * d_Y = nullptr, * d_W_orig = nullptr, * d_pis_inv = nullptr;
    float * d_U = nullptr, * d_G01 = nullptr, * d_S_all = nullptr, * d_Gsub8 = nullptr, * d_Gsub16 = nullptr, * d_Gsub32 = nullptr;
    float * d_Gpair2 = nullptr, * d_Dpair2 = nullptr;
    float * d_err = nullptr, * d_dopt = nullptr, * d_qf = nullptr;
    float * d_drow = nullptr, * d_Yspan_save = nullptr;
    float * d_qbest = nullptr, * d_qcand = nullptr, * d_Ebest = nullptr, * d_Gbest = nullptr;
    float * d_Ecand = nullptr, * d_Gcand = nullptr, * d_SG = nullptr, * d_Z = nullptr;
    float * d_SQ0 = nullptr, * d_SY0 = nullptr, * d_SQ1 = nullptr, * d_SY1 = nullptr;
    float * d_SQ_span = nullptr, * d_SY_span = nullptr, * d_aitk_mscr = nullptr;
    uint32_t * d_w10best = nullptr, * d_w10cand = nullptr;
    uint32_t * d_wdbest = nullptr, * d_wdcand = nullptr;
    uint8_t * d_dst = nullptr, * d_arg = nullptr;
    cublasHandle_t cublas = nullptr;

    V3_CU_CHECK(cudaMalloc(&d_W, chunk_elems * sizeof(float)));
    V3_CU_CHECK(cudaMalloc(&d_Y, chunk_elems * sizeof(float)));
    V3_CU_CHECK(cudaMalloc(&d_dst, chunk_nbytes));

    if (pis_host) {
        std::vector<float> pis_inv((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
        V3_CU_CHECK(cudaMalloc(&d_pis_inv, (size_t) K * sizeof(float)));
        V3_CU_CHECK(cudaMemcpy(d_pis_inv, pis_inv.data(), (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
    }

    if (use_ldlq) {
        V3_CU_CHECK(cudaMalloc(&d_W_orig, chunk_elems * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_err, (size_t) M_chunk * 128u * sizeof(float)));
        V3_CUBLAS_CHECK(cublasCreate(&cublas));
        if (plan) {
            if (!plan->is_diag_only && !plan->U_rot.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_U, (size_t) K * (size_t) K * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_U, plan->U_rot.data(), (size_t) K * (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
            } else if (plan->is_diag_only && plan->rb == 256 && !plan->G01_diag.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_G01, plan->G01_diag.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_G01, plan->G01_diag.data(), plan->G01_diag.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (!plan->S_ch.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_S_all, plan->S_ch.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_S_all, plan->S_ch.data(), plan->S_ch.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (use_blk8) {
                V3_CU_CHECK(cudaMalloc(&d_Gsub8, plan->G_sub8.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_Gsub8, plan->G_sub8.data(), plan->G_sub8.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            // The AITk routes never read G_sub16 / G_sub32 (blk8 uses G_sub8, the MM route uses S_ch).
            if (!ai4_v3_is_aitk_type(type) && !plan->G_sub16.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_Gsub16, plan->G_sub16.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_Gsub16, plan->G_sub16.data(), plan->G_sub16.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (!ai4_v3_is_aitk_type(type) && !plan->G_sub32.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_Gsub32, plan->G_sub32.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_Gsub32, plan->G_sub32.data(), plan->G_sub32.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (plan->for_ai65nl && !plan->G_pair2.empty() && !plan->D_pair2.empty()) {
                V3_CU_CHECK(cudaMalloc(&d_Gpair2, plan->G_pair2.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_Gpair2, plan->G_pair2.data(), plan->G_pair2.size() * sizeof(float), cudaMemcpyHostToDevice));
                V3_CU_CHECK(cudaMalloc(&d_Dpair2, plan->D_pair2.size() * sizeof(float)));
                V3_CU_CHECK(cudaMemcpy(d_Dpair2, plan->D_pair2.data(), plan->D_pair2.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
        } else if (U_rot_legacy) {
            V3_CU_CHECK(cudaMalloc(&d_U, (size_t) K * (size_t) K * sizeof(float)));
            V3_CU_CHECK(cudaMemcpy(d_U, U_rot_legacy, (size_t) K * (size_t) K * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    int aitk_max_ctas = 0;
    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        const int64_t n_sp = K / span;
        const int max_ctas_alloc = (int) std::min<int64_t>(384, M_chunk * (use_ldlq ? 1 : n_sp));
        V3_CU_CHECK(cudaMalloc(&d_arg, (size_t) max_ctas_alloc * 64u * 2048u));
        if (use_ldlq) {
            V3_CU_CHECK(cudaMalloc(&d_qf, chunk_elems * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_drow, (size_t) M_chunk * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Yspan_save, (size_t) M_chunk * (size_t) span * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_qbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_qcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Ebest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Ecand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SG,    (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Z,     (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SQ0,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SY0,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SQ1,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SY1,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_w10best, (size_t) M_chunk * 10u * sizeof(uint32_t)));
            V3_CU_CHECK(cudaMalloc(&d_w10cand, (size_t) M_chunk * 10u * sizeof(uint32_t)));
        }
    } else if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        const int64_t n_sp = K / span;
        const int max_ctas_alloc = (int) std::min<int64_t>(384, M_chunk * (use_ldlq ? 1 : n_sp));
        V3_CU_CHECK(cudaMalloc(&d_arg, (size_t) max_ctas_alloc * 64u * 512u));
        if (use_ldlq) {
            V3_CU_CHECK(cudaMalloc(&d_qf, chunk_elems * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_drow, (size_t) M_chunk * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Yspan_save, (size_t) M_chunk * (size_t) span * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_qbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_qcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Ebest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Ecand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SG,    (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Z,     (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SQ0,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SY0,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SQ1,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SY1,   (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_wdbest, (size_t) M_chunk * 14u * sizeof(uint32_t)));
            V3_CU_CHECK(cudaMalloc(&d_wdcand, (size_t) M_chunk * 14u * sizeof(uint32_t)));
        }
    } else if (ai4_v3_is_aitk_type(type)) {
        const int kbits = ai4_v3_aitk_k(type);
        const int units = ai4_v3_aitk_units(type);
        const int span  = units * 128;
        const int G     = 1 << (16 - kbits);
        const int tw    = 4 * kbits;
        const int cta_cap = (kbits == 5) ? 328 : ((kbits == 4) ? 256 : (kbits == 3 ? 164 : 96));
        // The blk8 kernel owns one 16-row slab per CTA, so it never launches more than M_chunk / 16 CTAs.
        aitk_max_ctas = (int) std::min<int64_t>(cta_cap, use_blk8 ? M_chunk / 16 : M_chunk);
        V3_CU_CHECK(cudaMalloc(&d_arg, (size_t) aitk_max_ctas * 128u * (size_t) G));
        if (kbits == 2) {
            V3_CU_CHECK(cudaMalloc(&d_aitk_mscr, (size_t) aitk_max_ctas * 2u * (size_t) G * sizeof(float)));
        }
        V3_CU_CHECK(cudaMalloc(&d_qf, chunk_elems * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_drow, (size_t) M_chunk * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_Yspan_save, (size_t) M_chunk * (size_t) span * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_qbest, (size_t) M_chunk * 128u * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_wdbest, (size_t) M_chunk * (size_t) tw * sizeof(uint32_t)));
        V3_CU_CHECK(cudaMalloc(&d_SQ_span, (size_t) units * (size_t) M_chunk * 128u * sizeof(float)));
        V3_CU_CHECK(cudaMalloc(&d_SY_span, (size_t) units * (size_t) M_chunk * 128u * sizeof(float)));
        if (use_ldlq && !use_blk8) { // MM-Viterbi candidate buffers; the blk8 route never touches them
            V3_CU_CHECK(cudaMalloc(&d_qcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_wdcand, (size_t) M_chunk * (size_t) tw * sizeof(uint32_t)));
            V3_CU_CHECK(cudaMalloc(&d_Ebest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gbest, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Ecand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Gcand, (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_SG,    (size_t) M_chunk * 128u * sizeof(float)));
            V3_CU_CHECK(cudaMalloc(&d_Z,     (size_t) M_chunk * 128u * sizeof(float)));
        }
    }

    int rc = 0;
    float total_ms = 0.0f;

    for (int64_t row0 = 0; row0 < M && rc == 0; row0 += M_chunk) {
        const int64_t M_cur = std::min<int64_t>(M_chunk, M - row0);
        const size_t cur_elems  = (size_t) M_cur * (size_t) K;
        const size_t cur_nbytes = (size_t) (M_cur / 16) * slab_b;

        V3_CU_CHECK(cudaMemset(d_dst, 0, cur_nbytes));
        V3_CU_CHECK(cudaMemcpy(d_W, W_host + (size_t) row0 * (size_t) K, cur_elems * sizeof(float), cudaMemcpyHostToDevice));
        V3_CU_CHECK(cudaEventRecord(ev0));

        // Step 1: Coalesced Hadamard rotation on GPU
        const dim3 rot_grid((unsigned) M_cur, (unsigned) (K / rb));
        if (rb == 256) k_v3_rot_fwht<256><<<rot_grid, 32>>>(d_W, d_pis_inv, d_Y, d_W_orig, K);
        else           k_v3_rot_fwht<128><<<rot_grid, 32>>>(d_W, d_pis_inv, d_Y, d_W_orig, K);
        V3_CU_CHECK(cudaGetLastError());

        // Inter-128 Block-LDLQ update helper via cublasSgemm onto [dst_col0 .. dst_col_limit):
        auto run_ldlq_128_range = [&](int64_t ch, int64_t dst_col0, int64_t dst_col_limit) -> int {
            const int64_t col0 = ch * 128;
            const int64_t col_next = col0 + 128;
            const int64_t dst_start = std::max(col_next, dst_col0);
            const int64_t lim = std::min(K, dst_col_limit);
            if (!use_ldlq || dst_start >= lim) return 0;
            const float alpha = 1.0f, beta = 1.0f;
            if (plan && plan->is_diag_only) {
                if (plan->rb == 256 && (ch & 1) == 0 && col_next >= dst_start && col_next + 128 <= lim && d_G01) {
                    V3_CUBLAS_CHECK(cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        128, (int) M_cur, 128,
                        &alpha,
                        d_G01 + (size_t) (ch / 2) * 128u * 128u, 128,
                        d_err, 128,
                        &beta,
                        d_Y + (size_t) col_next, (int) K));
                }
                return 0;
            }
            if (!d_U) return 0;
            const int rem = (int) (lim - dst_start);
            V3_CUBLAS_CHECK(cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                rem, (int) M_cur, 128,
                &alpha,
                d_U + (size_t) col0 * (size_t) K + (size_t) dst_start, (int) K,
                d_err, 128,
                &beta,
                d_Y + (size_t) dst_start, (int) K));
            return 0;
        };
        auto run_ldlq_128_lim = [&](int64_t ch, int64_t col_limit) -> int {
            return run_ldlq_128_range(ch, ch * 128 + 128, col_limit);
        };
        auto run_ldlq_128 = [&](int64_t ch, bool only_next128) -> int {
            return run_ldlq_128_lim(ch, only_next128 ? (ch * 128 + 256) : K);
        };

        auto select_sub_blk = [&](int64_t ch) -> int {
            if (!plan) return 0;
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) return 16;
            if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) return 32;
            if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) && plan->intra_gain_db[(size_t) ch] > 0.45f) return 16;
            return 0;
        };

        // Shared exact within-span joint Schur scale refit helper for AIF25_V3 and AIF35_V3 (accounts for ch0 -> ch1 G01 coupling)!
        auto launch_joint_span_refit = [&](int64_t sp, int span, int sc_n, bool is_aif35) -> int {
            const float one_f = 1.0f, zero_f = 0.0f;
            const int64_t ch0  = sp * sc_n;
            const int64_t col0 = ch0 * 128;
            const int64_t col1 = col0 + 128;
            const float * d_q1_eff = nullptr;
            const float * d_y1_eff = nullptr;
            if (sc_n == 2) {
                const float * d_qg = nullptr;
                if (plan && plan->is_diag_only && plan->rb == 256 && d_G01) {
                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                &one_f, d_G01 + (size_t) sp * 128u * 128u, 128,
                                                d_qf + (size_t) col0, (int) K, &zero_f, d_Ebest, 128));
                    d_qg = d_Ebest;
                } else if (d_U) {
                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                &one_f, d_U + (size_t) col0 * (size_t) K + (size_t) col1, (int) K,
                                                d_qf + (size_t) col0, (int) K, &zero_f, d_Ebest, 128));
                    d_qg = d_Ebest;
                }
                k_v3_make_joint_ch1<<<(unsigned) M_cur, 128>>>(
                    d_qf, d_Y, d_qg, d_drow, d_Gbest, d_Ecand, M_cur, K, col1);
                V3_CU_CHECK(cudaGetLastError());
                d_q1_eff = d_Gbest;
                d_y1_eff = d_Ecand;
            }
            if (plan && d_S_all && opts.hess_scale) {
                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one_f, d_S_all + (size_t) ch0 * 128u * 128u, 128,
                                            d_qf + (size_t) col0, (int) K, &zero_f, d_SQ0, 128));
                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                            &one_f, d_S_all + (size_t) ch0 * 128u * 128u, 128,
                                            d_Y + (size_t) col0, (int) K, &zero_f, d_SY0, 128));
                if (sc_n == 2) {
                    const int64_t ch1 = ch0 + 1;
                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                &one_f, d_S_all + (size_t) ch1 * 128u * 128u, 128,
                                                d_q1_eff, 128, &zero_f, d_SQ1, 128));
                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                &one_f, d_S_all + (size_t) ch1 * 128u * 128u, 128,
                                                d_y1_eff, 128, &zero_f, d_SY1, 128));
                }
            } else {
                V3_CU_CHECK(cudaMemcpy2D(d_SQ0, 128u * sizeof(float), d_qf + (size_t) col0, (size_t) K * sizeof(float), 128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                V3_CU_CHECK(cudaMemcpy2D(d_SY0, 128u * sizeof(float), d_Y  + (size_t) col0, (size_t) K * sizeof(float), 128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                if (sc_n == 2) {
                    V3_CU_CHECK(cudaMemcpy(d_SQ1, d_q1_eff, (size_t) M_cur * 128u * sizeof(float), cudaMemcpyDeviceToDevice));
                    V3_CU_CHECK(cudaMemcpy(d_SY1, d_y1_eff, (size_t) M_cur * 128u * sizeof(float), cudaMemcpyDeviceToDevice));
                }
            }
            if (is_aif35) {
                k_v3_aif35_refit_span_scale_hess<<<(unsigned) M_cur, 128>>>(
                    d_qf, d_q1_eff, d_SQ0, d_SY0, (sc_n == 2) ? d_SQ1 : nullptr, (sc_n == 2) ? d_SY1 : nullptr,
                    d_drow, d_dst, M_cur, K, sp, span);
            } else {
                k_v3_aif25_refit_span_scale_hess<<<(unsigned) M_cur, 128>>>(
                    d_qf, d_q1_eff, d_SQ0, d_SY0, (sc_n == 2) ? d_SQ1 : nullptr, (sc_n == 2) ? d_SY1 : nullptr,
                    d_drow, d_dst, M_cur, K, sp, span);
            }
            V3_CU_CHECK(cudaGetLastError());
            return 0;
        };

        if (ggml_is_aif25_v3(type)) {
            const int span = ggml_aif25_v3_span(type);
            const int sc_n = span / 128;
            const int64_t n_sp = K / span;
            const int max_ctas = (int) std::min<int64_t>(384, M_cur * (use_ldlq ? 1 : n_sp));

            if (!use_ldlq) {
                if (span == 256) k_v3_aif25_encode_span_fast<256><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, M_cur, K);
                else             k_v3_aif25_encode_span_fast<128><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, M_cur, K);
                V3_CU_CHECK(cudaGetLastError());
            } else {
                const int n_passes = std::max(1, std::min(2, opts.refine_passes));
                const float one = 1.0f, zero = 0.0f;

                for (int64_t sp = 0; sp < n_sp && rc == 0; ++sp) {
                    // Save Y[:, sp*span ..] for clean 2-pass scale refinement
                    V3_CU_CHECK(cudaMemcpy2D(
                        d_Yspan_save, (size_t) span * sizeof(float),
                        d_Y + (size_t) sp * (size_t) span, (size_t) K * sizeof(float),
                        (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                    k_v3_init_span_scale<<<(unsigned) M_cur, 128>>>(d_Y, d_drow, M_cur, K, sp, span);
                    V3_CU_CHECK(cudaGetLastError());

                    for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                        if (pass > 0) {
                            V3_CU_CHECK(cudaMemcpy2D(
                                d_Y + (size_t) sp * (size_t) span, (size_t) K * sizeof(float),
                                d_Yspan_save, (size_t) span * sizeof(float),
                                (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                        }

                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            const int64_t ch = sp * sc_n + c_in;
                            const int sbw = select_sub_blk(ch);
                            const float * d_Gsub = (sbw == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch * 128u * 128u)
                                                 : (sbw == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch * 128u * 128u) : nullptr;

                            k_v3_aif25_encode_chunk128<<<max_ctas, 256>>>(
                                d_Y, K, ch * 128, d_drow, d_Gsub, d_qbest, d_w10best, d_arg, M_cur, sbw);
                            V3_CU_CHECK(cudaGetLastError());

                            // Optional MM-Viterbi proximal polish on exact S_ch (ZERO broken boundaries, strictly monotonic!)
                            if (sbw == 0 && plan && d_S_all && opts.mm_iters > 0 &&
                                (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
                                const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                                const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                                for (int it = 0; it < opts.mm_iters; ++it) {
                                    // E_best = d*q_best - Y_ch; G_best = E_best @ S_ch; SG = G_best @ S_ch
                                    k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_cur, 1.0f);
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Ebest, 128, &zero, d_Gbest, 128));
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Gbest, 128, &zero, d_SG, 128));
                                    // it == 0 capped at 1/(0.85*lam_max); it >= 1 uncapped (0.0f), matching CPU ai4_v3_encode_cpu.cpp!
                                    const float cap = (it == 0) ? (inv_lam / 0.85f) : 0.0f;
                                    k_v3_mm_make_target<<<(unsigned) M_cur, 128>>>(d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_cur);
                                    k_v3_aif25_encode_chunk128<<<max_ctas, 256>>>(
                                        d_Z, 128, 0, d_drow, nullptr, d_qcand, d_w10cand, d_arg, M_cur, 0);
                                    k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_cur, 1.0f);
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Ecand, 128, &zero, d_Gcand, 128));
                                    k_v3_mm_accept_if_better<<<(unsigned) M_cur, 128>>>(
                                        d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_w10cand, d_qbest, d_w10best, M_cur);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                            }

                            k_v3_aif25_store_chunk_w10_q<<<(unsigned) M_cur, 128>>>(
                                d_qbest, d_w10best, d_qf, d_dst, M_cur, K, sp, c_in, span);
                            V3_CU_CHECK(cudaGetLastError());

                            // Intra-span ch0 -> ch1 propagation ONLY during span passes; defer cross-span
                            // feedback until after final FP16 scale refit so future spans see exact error.
                            if (c_in == 0 && sc_n == 2) {
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                                rc = run_ldlq_128_range(ch, sp * span + 128, (sp + 1) * span);
                            }
                        }

                        if (rc == 0) {
                            rc = launch_joint_span_refit(sp, span, sc_n, /*is_aif35=*/false);
                        }
                    }

                    // Deferred cross-span propagation: propagate ALL chunks in this span to [(sp+1)*span .. K)
                    // using the exact final FP16 scale d_row!
                    const int64_t next_span_col = (sp + 1) * span;
                    if (next_span_col < K) {
                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            const int64_t ch = sp * sc_n + c_in;
                            V3_CU_CHECK(cudaMemcpy2D(
                                d_qbest, 128u * sizeof(float),
                                d_qf + (size_t) ch * 128u, (size_t) K * sizeof(float),
                                128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                            k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                            rc = run_ldlq_128_range(ch, next_span_col, K);
                        }
                    }
                }
            }
        } else if (ggml_is_aif35_v3(type)) {
            const int span = ggml_aif35_v3_span(type);
            const int sc_n = span / 128;
            const int64_t n_sp = K / span;
            const int max_ctas = (int) std::min<int64_t>(384, M_cur * (use_ldlq ? 1 : n_sp));

            if (!use_ldlq) {
                if (span == 256) k_v3_aif35_encode_span_fast<256><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, M_cur, K);
                else             k_v3_aif35_encode_span_fast<128><<<max_ctas, 256>>>(d_Y, d_dst, d_arg, M_cur, K);
                V3_CU_CHECK(cudaGetLastError());
            } else {
                const int n_passes = std::max(1, std::min(2, opts.refine_passes));
                const float one = 1.0f, zero = 0.0f;

                for (int64_t sp = 0; sp < n_sp && rc == 0; ++sp) {
                    V3_CU_CHECK(cudaMemcpy2D(
                        d_Yspan_save, (size_t) span * sizeof(float),
                        d_Y + (size_t) sp * (size_t) span, (size_t) K * sizeof(float),
                        (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                    k_v3_aif35_init_span_scale<<<(unsigned) M_cur, 128>>>(d_Y, d_drow, M_cur, K, sp, span);
                    V3_CU_CHECK(cudaGetLastError());

                    for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                        if (pass > 0) {
                            V3_CU_CHECK(cudaMemcpy2D(
                                d_Y + (size_t) sp * (size_t) span, (size_t) K * sizeof(float),
                                d_Yspan_save, (size_t) span * sizeof(float),
                                (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                        }

                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            const int64_t ch = sp * sc_n + c_in;
                            const int sbw = select_sub_blk(ch);
                            const float * d_Gsub = (sbw == 16 && d_Gsub16) ? (d_Gsub16 + (size_t) ch * 128u * 128u)
                                                 : (sbw == 32 && d_Gsub32) ? (d_Gsub32 + (size_t) ch * 128u * 128u) : nullptr;

                            k_v3_aif35_encode_chunk128<<<max_ctas, 256>>>(
                                d_Y, K, ch * 128, d_drow, d_Gsub, d_qbest, d_wdbest, d_arg, M_cur, sbw);
                            V3_CU_CHECK(cudaGetLastError());

                            if (sbw == 0 && plan && d_S_all && opts.mm_iters > 0 &&
                                (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
                                const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                                const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                                for (int it = 0; it < opts.mm_iters; ++it) {
                                    k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_cur, 1.0f);
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Ebest, 128, &zero, d_Gbest, 128));
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Gbest, 128, &zero, d_SG, 128));
                                    const float cap = (it == 0) ? (inv_lam / 0.85f) : 0.0f;
                                    k_v3_mm_make_target<<<(unsigned) M_cur, 128>>>(d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_cur);
                                    k_v3_aif35_encode_chunk128<<<max_ctas, 256>>>(
                                        d_Z, 128, 0, d_drow, nullptr, d_qcand, d_wdcand, d_arg, M_cur, 0);
                                    k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_cur, 1.0f);
                                    V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                                &one, d_Sch, 128, d_Ecand, 128, &zero, d_Gcand, 128));
                                    k_v3_aif35_mm_accept_if_better<<<(unsigned) M_cur, 128>>>(
                                        d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_wdcand, d_qbest, d_wdbest, M_cur);
                                    V3_CU_CHECK(cudaGetLastError());
                                }
                            }

                            k_v3_aif35_store_chunk_w14_q<<<(unsigned) M_cur, 128>>>(
                                d_qbest, d_wdbest, d_qf, d_dst, M_cur, K, sp, c_in, span);
                            V3_CU_CHECK(cudaGetLastError());

                            // Intra-span ch0 -> ch1 propagation ONLY during span passes; defer cross-span
                            // feedback until after final FP16 scale refit so future spans see exact error.
                            if (c_in == 0 && sc_n == 2) {
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                                rc = run_ldlq_128_range(ch, sp * span + 128, (sp + 1) * span);
                            }
                        }

                        if (rc == 0) {
                            rc = launch_joint_span_refit(sp, span, sc_n, /*is_aif35=*/true);
                        }
                    }

                    // Deferred cross-span propagation: propagate ALL chunks in this span to [(sp+1)*span .. K)
                    // using the exact final FP16 scale d_row!
                    const int64_t next_span_col = (sp + 1) * span;
                    if (next_span_col < K) {
                        for (int c_in = 0; c_in < sc_n && rc == 0; ++c_in) {
                            const int64_t ch = sp * sc_n + c_in;
                            V3_CU_CHECK(cudaMemcpy2D(
                                d_qbest, 128u * sizeof(float),
                                d_qf + (size_t) ch * 128u, (size_t) K * sizeof(float),
                                128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                            k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                            rc = run_ldlq_128_range(ch, next_span_col, K);
                        }
                    }
                }
            }
        } else if (ai4_v3_is_aitk_type(type)) {
            const int kbits = ai4_v3_aitk_k(type);
            const int units = ai4_v3_aitk_units(type);
            const int span  = units * 128;
            const int tw    = 4 * kbits;
            const int64_t n_sp = K / span;
            const int64_t n_slabs_cur = M_cur / 16;
            const int n_passes = std::max(1, std::min(2, opts.refine_passes));
            const int grid_tiles = (int) std::min<int64_t>(aitk_max_ctas, M_cur);
            const int grid_slabs = (int) std::min<int64_t>(aitk_max_ctas, n_slabs_cur);
            const float one = 1.0f, zero = 0.0f;

            // Opt into 64 KB dynamic SMEM per device for k=3 (sm_80/sm_86 supports up to 100 KB; blk8 uses 64 KB + 10.5 KB static = 74.5 KB!)
            if (kbits == 3) {
                static int k3_attr_dev = -1;
                int cur_dev = 0;
                V3_CU_CHECK(cudaGetDevice(&cur_dev));
                if (k3_attr_dev != cur_dev) {
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
                    V3_CU_CHECK(cudaFuncSetAttribute(
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                    k3_attr_dev = cur_dev;
                }
            }

            auto launch_aitk_viterbi = [&](const float * src_m, int64_t src_ld, int64_t src_c0,
                                           const float * d_Gsub8_ch,
                                           float * q_dst, uint32_t * wd_dst) -> int {
                if (d_Gsub8_ch) {
                    if (kbits == 5) {
                        k_v3_aitk_encode_chunk128_blk8<5, 0xAA73876Bu><<<grid_slabs, 256, 16384>>>(
                            src_m, src_ld, src_c0, d_drow, d_Gsub8_ch, q_dst, wd_dst, d_arg, nullptr, n_slabs_cur);
                    } else if (kbits == 4) {
                        k_v3_aitk_encode_chunk128_blk8<4, 0xAA73876Bu><<<grid_slabs, 256, 32768>>>(
                            src_m, src_ld, src_c0, d_drow, d_Gsub8_ch, q_dst, wd_dst, d_arg, nullptr, n_slabs_cur);
                    } else if (kbits == 3) {
                        k_v3_aitk_encode_chunk128_blk8<3, 0x87D8D12Du><<<grid_slabs, 256, 65536>>>(
                            src_m, src_ld, src_c0, d_drow, d_Gsub8_ch, q_dst, wd_dst, d_arg, nullptr, n_slabs_cur);
                    } else {
                        k_v3_aitk_encode_chunk128_blk8<2, 0xC3CCD12Du><<<grid_slabs, 256, 0>>>(
                            src_m, src_ld, src_c0, d_drow, d_Gsub8_ch, q_dst, wd_dst, d_arg, d_aitk_mscr, n_slabs_cur);
                    }
                } else {
                    if (kbits == 5) {
                        k_v3_aitk_encode_chunk128<5, 0xAA73876Bu><<<grid_tiles, 256, 16384>>>(
                            src_m, src_ld, src_c0, d_drow, q_dst, wd_dst, d_arg, nullptr, M_cur);
                    } else if (kbits == 4) {
                        k_v3_aitk_encode_chunk128<4, 0xAA73876Bu><<<grid_tiles, 256, 32768>>>(
                            src_m, src_ld, src_c0, d_drow, q_dst, wd_dst, d_arg, nullptr, M_cur);
                    } else if (kbits == 3) {
                        k_v3_aitk_encode_chunk128<3, 0x87D8D12Du><<<grid_tiles, 256, 65536>>>(
                            src_m, src_ld, src_c0, d_drow, q_dst, wd_dst, d_arg, nullptr, M_cur);
                    } else {
                        k_v3_aitk_encode_chunk128<2, 0xC3CCD12Du><<<grid_tiles, 256, 0>>>(
                            src_m, src_ld, src_c0, d_drow, q_dst, wd_dst, d_arg, d_aitk_mscr, M_cur);
                    }
                }
                V3_CU_CHECK(cudaGetLastError());
                return 0;
            };

            for (int64_t sp = 0; sp < n_sp && rc == 0; ++sp) {
                const int64_t sp_col0 = sp * span;
                const int64_t sp_col_end = sp_col0 + span;
                V3_CU_CHECK(cudaMemcpy2D(
                    d_Yspan_save, (size_t) span * sizeof(float),
                    d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                    (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                const float smul_init = (kbits == 5) ? 1.12f : 1.0f;
                k_v3_aitk_init_span_scale<<<(unsigned) M_cur, 128>>>(d_Y, d_drow, M_cur, K, sp, span, smul_init);
                V3_CU_CHECK(cudaGetLastError());

                for (int pass = 0; pass < n_passes && rc == 0; ++pass) {
                    if (pass > 0) {
                        V3_CU_CHECK(cudaMemcpy2D(
                            d_Y + (size_t) sp_col0, (size_t) K * sizeof(float),
                            d_Yspan_save, (size_t) span * sizeof(float),
                            (size_t) span * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                    }

                    for (int c_in = 0; c_in < units && rc == 0; ++c_in) {
                        const int64_t ch = sp * units + c_in;
                        const float * d_Gsub8_ch = use_blk8 ? (d_Gsub8 + (size_t) ch * 128u * 128u) : nullptr;
                        rc = launch_aitk_viterbi(d_Y, K, ch * 128, d_Gsub8_ch, d_qbest, d_wdbest);
                        if (rc != 0) break;

                        if (!use_blk8 && use_ldlq && plan && d_S_all && opts.mm_iters > 0 &&
                            (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
                            const float * d_Sch = d_S_all + (size_t) ch * 128u * 128u;
                            const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                            for (int it = 0; it < opts.mm_iters && rc == 0; ++it) {
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qbest, d_drow, d_Ebest, M_cur, 1.0f);
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Ebest, 128, &zero, d_Gbest, 128));
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Gbest, 128, &zero, d_SG, 128));
                                const float cap = (it == 0) ? (inv_lam / 0.85f) : (inv_lam * 4.0f);
                                k_v3_mm_make_target<<<(unsigned) M_cur, 128>>>(d_qbest, d_drow, d_Gbest, d_SG, d_Z, inv_lam, cap, M_cur);
                                rc = launch_aitk_viterbi(d_Z, 128, 0, nullptr, d_qcand, d_wdcand);
                                if (rc != 0) break;
                                k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_Y, K, ch * 128, d_qcand, d_drow, d_Ecand, M_cur, 1.0f);
                                V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                            &one, d_Sch, 128, d_Ecand, 128, &zero, d_Gcand, 128));
                                k_v3_aitk_mm_accept_slab<<<(unsigned) n_slabs_cur, 256>>>(
                                    d_Ebest, d_Gbest, d_Ecand, d_Gcand, d_qcand, d_wdcand, d_qbest, d_wdbest, n_slabs_cur, tw);
                                V3_CU_CHECK(cudaGetLastError());
                            }
                        }

                        k_v3_aitk_store_chunk<<<(unsigned) n_slabs_cur, 256>>>(
                            d_qbest, d_wdbest, d_qf, d_dst, n_slabs_cur, K, sp, c_in, kbits, units);
                        V3_CU_CHECK(cudaGetLastError());

                        // Propagate strictly WITHIN the current span during passes; cross-span runs for ALL units after final refit!
                        if (use_ldlq && c_in < units - 1) {
                            k_v3_compute_chunk_err<<<(unsigned) M_cur, 128>>>(d_W_orig, K, ch * 128, d_qbest, d_drow, d_err, M_cur, -1.0f);
                            rc = run_ldlq_128_range(ch, (ch + 1) * 128, sp_col_end);
                        }
                    }

                    // Refit span scale dh[r] across all `units` chunks via Schur-weighted or unweighted formula
                    for (int u = 0; u < units && rc == 0; ++u) {
                        const int64_t ch = sp * units + u;
                        float * sq_u = d_SQ_span + (size_t) u * (size_t) M_cur * 128u;
                        float * sy_u = d_SY_span + (size_t) u * (size_t) M_cur * 128u;
                        if (use_ldlq && plan && d_S_all && opts.hess_scale) {
                            V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                        &one, d_S_all + (size_t) ch * 128u * 128u, 128,
                                                        d_qf + (size_t) ch * 128u, (int) K, &zero, sq_u, 128));
                            V3_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, (int) M_cur, 128,
                                                        &one, d_S_all + (size_t) ch * 128u * 128u, 128,
                                                        d_Y + (size_t) ch * 128u, (int) K, &zero, sy_u, 128));
                        } else {
                            V3_CU_CHECK(cudaMemcpy2D(sq_u, 128u * sizeof(float), d_qf + (size_t) ch * 128u, (size_t) K * sizeof(float), 128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                            V3_CU_CHECK(cudaMemcpy2D(sy_u, 128u * sizeof(float), d_Y  + (size_t) ch * 128u, (size_t) K * sizeof(float), 128u * sizeof(float), (size_t) M_cur, cudaMemcpyDeviceToDevice));
                        }
                    }
                    k_v3_aitk_refit_span_scale_hess<<<(unsigned) M_cur, 128>>>(
                        d_qf, d_SQ_span, d_SY_span, d_drow, d_dst, M_cur, K, sp, kbits, units);
                    V3_CU_CHECK(cudaGetLastError());
                }

                // Propagate ALL `units` chunks of this span using the FINAL refitted scale d_row to [sp_col_end .. K)!
                if (use_ldlq && sp_col_end < K) {
                    for (int u = 0; u < units && rc == 0; ++u) {
                        const int64_t ch_u = sp * units + u;
                        k_v3_compute_chunk_err_strided<<<(unsigned) M_cur, 128>>>(
                            d_W_orig, K, ch_u * 128, d_qf, K, ch_u * 128, d_drow, d_err, M_cur);
                        V3_CU_CHECK(cudaGetLastError());
                        rc = run_ldlq_128_range(ch_u, sp_col_end, K);
                    }
                }
            }
        } else if (type == GGML_TYPE_AI65NL) {
            if (!use_ldlq) {
                dim3 grid((unsigned) M_cur, (unsigned) nch);
                k_v3_ai65nl_encode_chunk<<<grid, 64>>>(d_Y, nullptr, d_dst, nullptr, M_cur, K, 0, nch);
                V3_CU_CHECK(cudaGetLastError());
            } else {
                const bool use_intra_pair = (d_Gpair2 != nullptr && d_Dpair2 != nullptr);
                for (int64_t ch = 0; ch < nch && rc == 0; ++ch) {
                    if (use_intra_pair) {
                        k_v3_ai65nl_encode_chunk_ldlq<<<(unsigned) M_cur, 128>>>(
                            d_Y, d_W_orig,
                            d_Gpair2 + (size_t) ch * 128u * 128u,
                            d_Dpair2 + (size_t) ch * 128u,
                            d_dst, d_err, M_cur, K, ch);
                    } else {
                        dim3 grid((unsigned) M_cur, 1u);
                        k_v3_ai65nl_encode_chunk<<<grid, 64>>>(d_Y, d_W_orig, d_dst, d_err, M_cur, K, ch, 1);
                    }
                    V3_CU_CHECK(cudaGetLastError());
                    rc = run_ldlq_128(ch, false);
                }
            }
        }

        V3_CU_CHECK(cudaEventRecord(ev1));
        V3_CU_CHECK(cudaEventSynchronize(ev1));
        float chunk_ms = 0.0f;
        V3_CU_CHECK(cudaEventElapsedTime(&chunk_ms, ev0, ev1));
        total_ms += chunk_ms;

        V3_CU_CHECK(cudaMemcpy(dst_host + (size_t) (row0 / 16) * slab_b, d_dst, cur_nbytes, cudaMemcpyDeviceToHost));
    }

    if (elapsed_ms) *elapsed_ms = total_ms;

    if (cublas) cublasDestroy(cublas);
    cudaFree(d_W); cudaFree(d_Y); cudaFree(d_dst);
    if (d_W_orig)    cudaFree(d_W_orig);
    if (d_pis_inv)   cudaFree(d_pis_inv);
    if (d_U)         cudaFree(d_U);
    if (d_G01)       cudaFree(d_G01);
    if (d_S_all)     cudaFree(d_S_all);
    if (d_Gsub8)     cudaFree(d_Gsub8);
    if (d_Gsub16)    cudaFree(d_Gsub16);
    if (d_Gsub32)    cudaFree(d_Gsub32);
    if (d_Gpair2)    cudaFree(d_Gpair2);
    if (d_Dpair2)    cudaFree(d_Dpair2);
    if (d_err)       cudaFree(d_err);
    if (d_dopt)      cudaFree(d_dopt);
    if (d_qf)        cudaFree(d_qf);
    if (d_drow)      cudaFree(d_drow);
    if (d_Yspan_save) cudaFree(d_Yspan_save);
    if (d_qbest)     cudaFree(d_qbest);
    if (d_qcand)     cudaFree(d_qcand);
    if (d_Ebest)     cudaFree(d_Ebest);
    if (d_Gbest)     cudaFree(d_Gbest);
    if (d_Ecand)     cudaFree(d_Ecand);
    if (d_Gcand)     cudaFree(d_Gcand);
    if (d_SG)        cudaFree(d_SG);
    if (d_Z)         cudaFree(d_Z);
    if (d_SQ0)       cudaFree(d_SQ0);
    if (d_SY0)       cudaFree(d_SY0);
    if (d_SQ1)       cudaFree(d_SQ1);
    if (d_SY1)       cudaFree(d_SY1);
    if (d_SQ_span)   cudaFree(d_SQ_span);
    if (d_SY_span)   cudaFree(d_SY_span);
    if (d_aitk_mscr) cudaFree(d_aitk_mscr);
    if (d_w10best)   cudaFree(d_w10best);
    if (d_w10cand)   cudaFree(d_w10cand);
    if (d_wdbest)    cudaFree(d_wdbest);
    if (d_wdcand)    cudaFree(d_wdcand);
    if (d_arg)       cudaFree(d_arg);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return rc;
}

int ai4_v3_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    return gpu_encode_impl(type, W_host, M, K, plan, nullptr, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

int ai4_v3_cuda_encode_tensor(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const float * U_rot_host,
        const float * pis_host,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    ai4_v3_encode_opts opts;
    opts.ldlq_mode = AI4_V3_LDLQ_BLK128;
    opts.mm_iters = 0;
    opts.hess_scale = false;
    opts.refine_passes = ai4_v3_is_aitk_type(type) ? 2 : 1;
    return gpu_encode_impl(type, W_host, M, K, nullptr, U_rot_host, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

// =================================================================================================
// 6. L2-Flushed Real-Data GPU Self-Benchmark
// =================================================================================================
static __global__ void k_v3_l2_flush(uint4 * __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u4) buf[i] = make_uint4(seed + (uint32_t) i, seed ^ 0xA5A5u, (uint32_t) i * 3u, seed + 7u);
}

int ai4_v3_cuda_self_bench(int64_t M, int64_t K, int iters) {
    std::mt19937 rng(20261126u);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);

    const size_t flush_bytes = 64u * 1024u * 1024u;
    uint4 * d_flush = nullptr;
    V3_CU_CHECK(cudaMalloc(&d_flush, flush_bytes));
    const size_t n_u4 = flush_bytes / sizeof(uint4);

    const ggml_type types[] = {
        GGML_TYPE_AIT2_U2, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128,
        GGML_TYPE_AIT3_U2, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128,
        GGML_TYPE_AIT4_U2, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL,
    };

    printf("ai4-v3-encode GPU self-bench (M=%lld, K=%lld, iters=%d, L2-flushed 64 MiB, real Gaussian N(0,0.04)):\n",
           (long long) M, (long long) K, iters);
    for (ggml_type t : types) {
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        if (nb == 0) continue;
        std::vector<uint8_t> out(nb);
        float best_ms = 1e30f, sum_ms = 0.0f;
        for (int it = 0; it < iters; ++it) {
            k_v3_l2_flush<<<(unsigned) ((n_u4 + 255) / 256), 256>>>(d_flush, n_u4, (uint32_t) it);
            V3_CU_CHECK(cudaDeviceSynchronize());
            float ms = 0.0f;
            const int rc = ai4_v3_cuda_encode_tensor(t, W.data(), M, K, nullptr, nullptr, out.data(), nb, &ms);
            if (rc != 0) { cudaFree(d_flush); return rc; }
            best_ms = std::min(best_ms, ms);
            sum_ms += ms;
        }
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(t, W.data(), out.data(), nb, M, K, 0.93, false);
        const double avg_ms = (double) sum_ms / (double) iters;
        const double mps = ((double) M * (double) K) / (avg_ms * 1e3);
        printf("  %-13s | avg=%7.2f ms (best=%7.2f ms) | %8.2f M params/s | SQNR=%6.2f dB | min_cos=%.5f | %s\n",
               ggml_type_name(t), avg_ms, best_ms, mps, st.sqnr_db, st.min_cos, st.ok ? "PASS" : "FAIL");
        if (!st.ok) { cudaFree(d_flush); return 4; }
    }
    cudaFree(d_flush);
    return 0;
}
