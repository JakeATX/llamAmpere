// Correctness, regression, and microbenchmark suite for Ampere Dense NVFP4 W8A8 INT8 prefill.
// Standalone build:
//   nvcc -O3 -arch=sm_86 -DGGML_CUDA_NVFP4_W8A8_STANDALONE \
//        -Iggml/src/ggml-cuda tests/test-nvfp4-w8a8-pf.cu ggml/src/ggml-cuda/nvfp4-w8a8-pf.cu -o test-nvfp4-w8a8-pf

#include "nvfp4-w8a8-pf.cuh"

#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#endif

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static const float k_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static float ue4m3_to_f32_host(uint8_t u) {
    uint32_t x = u & 0x7Fu;
    if (x == 0x7Fu) return 0.0f;
    if (x < 8u) return (float) x * ldexpf(1.0f, -10);
    int e = (int) (x >> 3);
    int m = (int) (x & 7);
    return (1.0f + (float) m / 8.0f) * ldexpf(1.0f, e - 8);
}

static void fill_nvfp4(std::vector<uint8_t> & buf, int M, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d_dist(24, 64); // UE4M3 codes 24..64 span ~32x across rows (0.0078..0.25)
    std::uniform_int_distribution<int> q_dist(0, 255);
    const int nb = K / 64;
    buf.resize((size_t) M * nb * 36);
    for (int m = 0; m < M; ++m) {
        int base_d = d_dist(rng);
        for (int b = 0; b < nb; ++b) {
            uint8_t * bp = buf.data() + ((size_t) m * nb + b) * 36;
            for (int s = 0; s < 4; ++s) {
                int delta = (int) (rng() % 13) - 6; // realistic ~1.7x-2.5x within-row scale spread
                bp[s] = (uint8_t) std::clamp(base_d + delta, 1, 126);
            }
            for (int j = 0; j < 32; ++j) {
                bp[4 + j] = (uint8_t) q_dist(rng);
            }
        }
    }
}

static void dequant_nvfp4_host(const std::vector<uint8_t> & buf, int M, int K, float s_t, std::vector<float> & w_f32) {
    const int nb = K / 64;
    w_f32.resize((size_t) M * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * bp = buf.data() + ((size_t) m * nb + b) * 36;
            for (int s = 0; s < 4; ++s) {
                float d = ue4m3_to_f32_host(bp[s]) * s_t;
                for (int j = 0; j < 8; ++j) {
                    uint8_t q = bp[4 + s * 8 + j];
                    w_f32[(size_t) m * K + b * 64 + s * 16 + j]     = d * k_fp4[q & 0x0F];
                    w_f32[(size_t) m * K + b * 64 + s * 16 + 8 + j] = d * k_fp4[q >> 4];
                }
            }
        }
    }
}

static __global__ void k_ref_gemm_f32(
        const float * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (m >= M || n >= N) return;
    double acc = 0.0;
    const float * wr = W + (int64_t) m * K;
    const float * xr = X + (int64_t) n * K;
    for (int k = 0; k < K; ++k) acc += (double) wr[k] * (double) xr[k];
    Y[(int64_t) n * M + m] = (float) acc;
}

static __global__ void k_ref_gemm_i8_exact(
        const int8_t * __restrict__ W, const float * __restrict__ sw,
        const int8_t * __restrict__ X, const float * __restrict__ sa,
        float * __restrict__ Y, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (m >= M || n >= N) return;
    int acc = 0;
    const int8_t * wr = W + (int64_t) m * K;
    const int8_t * xr = X + (int64_t) n * K;
    for (int k = 0; k < K; ++k) acc += (int) wr[k] * (int) xr[k];
    Y[(int64_t) n * M + m] = (float) acc * (sw[m] * sa[n]);
}

static __global__ void k_ref_gemm_g128_exact(
        const int8_t * __restrict__ W, const float * __restrict__ sw,
        const int8_t * __restrict__ X, const float * __restrict__ sa,
        float * __restrict__ Y, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (m >= M || n >= N) return;
    const int n_grp = K >> 7;
    const int8_t * wr = W + (int64_t) m * K;
    const int8_t * xr = X + (int64_t) n * K;
    float acc = 0.0f;
    for (int g = 0; g < n_grp; ++g) {
        int s = 0;
        const int base = g * 128;
        for (int k = 0; k < 128; ++k) {
            s += (int) wr[base + k] * (int) xr[base + k];
        }
        acc = fmaf((float) s, sw[(int64_t) g * M + m] * sa[(int64_t) g * N + n], acc);
    }
    Y[(int64_t) n * M + m] = acc;
}

static __global__ void k_ref_gemm_g64_exact(
        const int8_t * __restrict__ W, const float * __restrict__ sw,
        const int8_t * __restrict__ X, const float * __restrict__ sa,
        float * __restrict__ Y, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (m >= M || n >= N) return;
    const int n_grp = K >> 6;
    const int8_t * wr = W + (int64_t) m * K;
    const int8_t * xr = X + (int64_t) n * K;
    float acc = 0.0f;
    for (int g = 0; g < n_grp; ++g) {
        int s = 0;
        const int base = g * 64;
        for (int k = 0; k < 64; ++k) {
            s += (int) wr[base + k] * (int) xr[base + k];
        }
        acc = fmaf((float) s, sw[(int64_t) g * M + m] * sa[(int64_t) g * N + n], acc);
    }
    Y[(int64_t) n * M + m] = acc;
}

static bool test_unpack_cpu_oracle(int grp, int wceil) {
    const int M = 16, K = 512;
    const int nb = K / 64;
    const int n_grp = K / grp;
    const float s_t = -0.375f; // negative tensor scale
    std::vector<uint8_t> h_w;
    fill_nvfp4(h_w, M, K, 777 + grp * 17 + wceil);

    // Inject edge cases into rows 0..3:
    // Row 0: dominant + half-scale exactness (WCEIL=120 -> {0,10,20,30,40,60,80,120} and {0,5,10,15,20,30,40,60})
    for (int b = 0; b < nb; ++b) {
        uint8_t * bp = h_w.data() + b * 36;
        bp[0] = 0x38; // d=1.0
        bp[1] = 0x30; // d=0.5 (exact half)
        bp[2] = 0x00; // zero sub-block
        bp[3] = 0x7F; // NaN code -> mapped to 0
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < 8; ++j) {
                bp[4 + s * 8 + j] = (uint8_t) (j | ((j + 8) << 4));
            }
        }
    }
    // Row 1: all-zero group
    for (int b = 0; b < 2; ++b) {
        memset(h_w.data() + ((size_t) 1 * nb + b) * 36, 0, 4);
    }
    // Row 2: subnormal scales 1..7 + 0xFF (sign bit masked -> 0x7F -> 0)
    for (int b = 0; b < nb; ++b) {
        uint8_t * bp = h_w.data() + ((size_t) 2 * nb + b) * 36;
        bp[0] = (uint8_t) (1 + (b % 7));
        bp[1] = 0xFF;
        bp[2] = (uint8_t) ((b + 2) % 8);
        bp[3] = 0x07;
    }

    // Independent CPU oracle
    std::vector<int8_t> ref_i8((size_t) M * K, 0);
    std::vector<float>  ref_sw((size_t) n_grp * M, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < n_grp; ++g) {
            const int blk0 = (g * grp) / 64;
            const int nblk = grp / 64;
            float d_max = 0.0f;
            for (int bi = 0; bi < nblk; ++bi) {
                const uint8_t * bp = h_w.data() + ((size_t) m * nb + blk0 + bi) * 36;
                for (int s = 0; s < 4; ++s) {
                    d_max = std::max(d_max, ue4m3_to_f32_host(bp[s]));
                }
            }
            const bool ok = d_max > 0.0f;
            const float step = (wceil == 120) ? (d_max * 0.1f) : (d_max * 12.0f * (1.0f / 127.0f));
            ref_sw[(size_t) g * M + m] = ok ? (step * s_t) : 0.0f;
            const float inv_s = ok ? (127.0f / (d_max * 12.0f)) : 0.0f;
            for (int bi = 0; bi < nblk; ++bi) {
                const uint8_t * bp = h_w.data() + ((size_t) m * nb + blk0 + bi) * 36;
                for (int s = 0; s < 4; ++s) {
                    const float d_j = ue4m3_to_f32_host(bp[s]);
                    const float f = ok ? ((wceil == 120) ? (10.0f * (d_j / d_max)) : (d_j * inv_s)) : 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t q = bp[4 + s * 8 + j];
                        const int base = m * K + (blk0 + bi) * 64 + s * 16;
                        ref_i8[base + j]     = (int8_t) std::lrintf(f * k_fp4[q & 0x0F]);
                        ref_i8[base + 8 + j] = (int8_t) std::lrintf(f * k_fp4[q >> 4]);
                    }
                }
            }
        }
    }

    uint8_t * dw = nullptr; int8_t * dwi = nullptr; float * dsw = nullptr, * dst = nullptr;
    CHECK(cudaMalloc(&dw, h_w.size()));
    CHECK(cudaMalloc(&dwi, (size_t) M * K));
    CHECK(cudaMalloc(&dsw, (size_t) n_grp * M * 4));
    CHECK(cudaMalloc(&dst, 4));
    CHECK(cudaMemcpy(dw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dst, &s_t, 4, cudaMemcpyHostToDevice));
    if (grp == 128) {
        nvfp4_w8a8_pf::launch_unpack_g128_i8(dw, nb, dwi, dsw, M, K, dst, 0, wceil);
    } else {
        nvfp4_w8a8_pf::launch_unpack_g64_i8(dw, nb, dwi, dsw, M, K, dst, 0, wceil);
    }
    CHECK(cudaDeviceSynchronize());

    std::vector<int8_t> got_i8((size_t) M * K);
    std::vector<float>  got_sw((size_t) n_grp * M);
    CHECK(cudaMemcpy(got_i8.data(), dwi, got_i8.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_sw.data(), dsw, got_sw.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dw)); CHECK(cudaFree(dwi)); CHECK(cudaFree(dsw)); CHECK(cudaFree(dst));

    int byte_diff = 0, byte_gt1 = 0, scale_diff = 0;
    for (size_t i = 0; i < got_i8.size(); ++i) {
        int d = abs((int) got_i8[i] - (int) ref_i8[i]);
        if (d > 0) byte_diff++;
        if (d > 1) byte_gt1++;
    }
    for (size_t i = 0; i < got_sw.size(); ++i) {
        if (fabsf(got_sw[i] - ref_sw[i]) > 1e-6f * (1.0f + fabsf(ref_sw[i]))) scale_diff++;
    }
    // Check row 0 dominant/half-scale exactness when wceil==120
    int exact_ok = 1;
    if (wceil == 120) {
        const int exp_dom[8]  = {0, 10, 20, 30, 40, 60, 80, 120};
        const int exp_half[8] = {0,  5, 10, 15, 20, 30, 40,  60};
        for (int j = 0; j < 8; ++j) {
            if (got_i8[j] != exp_dom[j] || got_i8[8 + j] != -exp_dom[j]) exact_ok = 0;
            if (got_i8[16 + j] != exp_half[j] || got_i8[24 + j] != -exp_half[j]) exact_ok = 0;
            if (got_i8[32 + j] != 0 || got_i8[48 + j] != 0) exact_ok = 0;
        }
    }
    const bool pass = (byte_gt1 == 0 && scale_diff == 0 && exact_ok == 1);
    printf("TEST_UNPACK_ORACLE G%3d W%3d | byte_diff=%d(gt1=%d) scale_diff=%d exact120=%d (%s)\n",
           grp, wceil, byte_diff, byte_gt1, scale_diff, exact_ok, pass ? "PASS" : "FAIL");
    return pass;
}

static bool test_g64_correctness(int M, int N, int K, int nsm, int wceil, bool use_scale_t, bool inject_nan) {
    std::vector<uint8_t> h_w_nvfp4;
    fill_nvfp4(h_w_nvfp4, M, K, 6400 + M + K + wceil);
    float s_t = use_scale_t ? 0.375f : 1.0f;
    std::vector<float> h_w_f32;
    dequant_nvfp4_host(h_w_nvfp4, M, K, s_t, h_w_f32);

    std::mt19937 rng(9900 + N + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        if (n == 7 && N > 7) {
            for (int k = 0; k < K; ++k) h_x[(size_t) n * K + k] = 0.0f;
            continue;
        }
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k % 256 == 17) v *= 10.0f;
            h_x[(size_t) n * K + k] = v;
        }
    }
    // Inject NaN in group 0 of token 5 and Inf in group 3 of token 12 (tests group-local 16-lane vote!)
    if (inject_nan && N > 12 && K >= 256) {
        h_x[(size_t) 5 * K + 3] = NAN;
        h_x[(size_t) 12 * K + 3 * 64 + 19] = INFINITY;
    }

    const int n_grp = K / 64;
    uint8_t * dw = nullptr; int8_t * dwi = nullptr, * dxi = nullptr;
    float * dsw = nullptr, * dsa = nullptr, * dx = nullptr, * dy = nullptr, * dy_ref = nullptr, * dwf = nullptr, * dst = nullptr;
    CHECK(cudaMalloc(&dw, h_w_nvfp4.size()));
    CHECK(cudaMalloc(&dwi, (size_t) M * K));
    CHECK(cudaMalloc(&dxi, (size_t) N * K));
    CHECK(cudaMalloc(&dsw, (size_t) n_grp * M * 4));
    CHECK(cudaMalloc(&dsa, (size_t) n_grp * N * 4));
    CHECK(cudaMalloc(&dx, h_x.size() * 4));
    CHECK(cudaMalloc(&dy, (size_t) M * N * 4));
    CHECK(cudaMalloc(&dy_ref, (size_t) M * N * 4));
    CHECK(cudaMalloc(&dwf, h_w_f32.size() * 4));
    if (use_scale_t) {
        CHECK(cudaMalloc(&dst, 4));
        CHECK(cudaMemcpy(dst, &s_t, 4, cudaMemcpyHostToDevice));
    }
    CHECK(cudaMemcpy(dw, h_w_nvfp4.data(), h_w_nvfp4.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dwf, h_w_f32.data(), h_w_f32.size() * 4, cudaMemcpyHostToDevice));

    nvfp4_w8a8_pf::launch_unpack_g64_i8(dw, K / 64, dwi, dsw, M, K, dst, 0, wceil);
    nvfp4_w8a8_pf::launch_quant_act_g64_i8(dx, dxi, dsa, N, K, 0);
    nvfp4_w8a8_pf::launch_gemm_g64_i8(dwi, dsw, dxi, dsa, dy, M, M, N, K, nsm, 0, 0);
    CHECK(cudaDeviceSynchronize());

    // Check group-local NaN isolation: group 1 of token 5 MUST remain finite!
    bool nan_iso_ok = true;
    if (inject_nan && N > 12 && K >= 256) {
        std::vector<float> h_sa((size_t) n_grp * N);
        CHECK(cudaMemcpy(h_sa.data(), dsa, h_sa.size() * 4, cudaMemcpyDeviceToHost));
        if (!std::isnan(h_sa[0 * N + 5]) || !std::isfinite(h_sa[1 * N + 5])) nan_iso_ok = false;
        if (!std::isnan(h_sa[3 * N + 12]) || !std::isfinite(h_sa[2 * N + 12])) nan_iso_ok = false;
    }

    dim3 g((M + 127) / 128, N);
    k_ref_gemm_g64_exact<<<g, 128>>>(dwi, dsw, dxi, dsa, dy_ref, M, N, K);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y((size_t) M * N), h_ref((size_t) M * N);
    CHECK(cudaMemcpy(h_y.data(), dy, h_y.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));

    int mismatch = 0;
    for (size_t i = 0; i < h_y.size(); ++i) {
        if (std::isnan(h_ref[i])) {
            if (!std::isnan(h_y[i])) mismatch++;
        } else if (fabsf(h_y[i] - h_ref[i]) > 1e-5f * (1.0f + fabsf(h_ref[i]))) {
            if (mismatch < 3) {
                fprintf(stderr, "  G64 MISMATCH M=%d N=%d K=%d w=%d idx=%zu got=%.9g ref=%.9g\n", M, N, K, wceil, i, h_y[i], h_ref[i]);
            }
            mismatch++;
        }
    }

    double rel = 0.0, cos_sim = 1.0;
    if (!inject_nan) {
        k_ref_gemm_f32<<<g, 128>>>(dwf, dx, dy_ref, M, N, K);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0, dot = 0.0, ny = 0.0;
        for (size_t i = 0; i < h_y.size(); ++i) {
            double a = h_y[i], b = h_ref[i];
            num += (a - b) * (a - b); den += b * b; dot += a * b; ny += a * a;
        }
        rel = sqrt(num / (den + 1e-30));
        cos_sim = dot / sqrt((ny + 1e-30) * (den + 1e-30));
    }

    CHECK(cudaFree(dw)); CHECK(cudaFree(dwi)); CHECK(cudaFree(dxi));
    CHECK(cudaFree(dsw)); CHECK(cudaFree(dsa)); CHECK(cudaFree(dx));
    CHECK(cudaFree(dy)); CHECK(cudaFree(dy_ref)); CHECK(cudaFree(dwf));
    if (dst) CHECK(cudaFree(dst));

    const bool ok = (mismatch == 0 && nan_iso_ok && (inject_nan || (rel < 0.03 && cos_sim > 0.999)));
    printf("TEST_G64 W%3d M=%4d N=%4d K=%5d st=%d nan=%d | mismatch=%d nan_iso=%d rel=%.4f cos=%.6f (%s)\n",
           wceil, M, N, K, (int) use_scale_t, (int) inject_nan, mismatch, (int) nan_iso_ok, rel, cos_sim, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_g64_swiglu_kernel(int N, int K, bool write_f32) {
    std::mt19937 rng(7001 + N + K);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> hg((size_t) N * K), hu((size_t) N * K), hglu((size_t) N * K);
    for (size_t i = 0; i < hg.size(); ++i) {
        hg[i] = nd(rng);
        hu[i] = nd(rng);
        hglu[i] = (hg[i] / (1.0f + expf(-hg[i]))) * hu[i];
    }
    const int n_grp = K / 64;
    float * dg = nullptr, * du = nullptr, * dglu = nullptr, * dsa = nullptr, * dsa_ref = nullptr;
    int8_t * dxq = nullptr, * dxq_ref = nullptr;
    CHECK(cudaMalloc(&dg, hg.size() * 4));
    CHECK(cudaMalloc(&du, hu.size() * 4));
    CHECK(cudaMalloc(&dglu, hglu.size() * 4));
    CHECK(cudaMalloc(&dxq, hg.size()));
    CHECK(cudaMalloc(&dxq_ref, hg.size()));
    CHECK(cudaMalloc(&dsa, (size_t) n_grp * N * 4));
    CHECK(cudaMalloc(&dsa_ref, (size_t) n_grp * N * 4));
    CHECK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(du, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice));
    nvfp4_w8a8_pf::launch_swiglu_quant_act_g64_i8(dg, du, write_f32 ? dglu : nullptr, dxq, dsa, N, K, 0);
    if (write_f32) {
        nvfp4_w8a8_pf::launch_quant_act_g64_i8(dglu, dxq_ref, dsa_ref, N, K, 0);
    } else {
        CHECK(cudaMemcpy(dglu, hglu.data(), hglu.size() * 4, cudaMemcpyHostToDevice));
        nvfp4_w8a8_pf::launch_quant_act_g64_i8(dglu, dxq_ref, dsa_ref, N, K, 0);
    }
    CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> hq(hg.size()), hqr(hg.size());
    std::vector<float> hs((size_t) n_grp * N), hsr((size_t) n_grp * N);
    CHECK(cudaMemcpy(hq.data(), dxq, hq.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hqr.data(), dxq_ref, hqr.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hs.data(), dsa, hs.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hsr.data(), dsa_ref, hsr.size() * 4, cudaMemcpyDeviceToHost));
    int qd = 0, sd = 0;
    for (size_t i = 0; i < hq.size(); ++i) if (abs((int) hq[i] - (int) hqr[i]) > 1) qd++;
    for (size_t i = 0; i < hs.size(); ++i) if (fabsf(hs[i] - hsr[i]) > 1e-5f * (1.0f + fabsf(hsr[i]))) sd++;
    CHECK(cudaFree(dg)); CHECK(cudaFree(du)); CHECK(cudaFree(dglu));
    CHECK(cudaFree(dxq)); CHECK(cudaFree(dxq_ref)); CHECK(cudaFree(dsa)); CHECK(cudaFree(dsa_ref));
    printf("TEST_SWIGLU_G64 N=%4d K=%5d write_f32=%d | q_diff=%d s_diff=%d (%s)\n",
           N, K, (int) write_f32, qd, sd, (qd == 0 && sd == 0) ? "PASS" : "FAIL");
    return qd == 0 && sd == 0;
}

static bool test_per_row_correctness(int M, int N, int K, int cfg, bool use_scale_t) {
    std::vector<uint8_t> h_w_nvfp4;
    fill_nvfp4(h_w_nvfp4, M, K, 1234 + M + K);
    float s_t = use_scale_t ? 0.375f : 1.0f;

    std::vector<float> h_w_f32;
    dequant_nvfp4_host(h_w_nvfp4, M, K, s_t, h_w_f32);

    std::mt19937 rng(4321 + N + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        if (n == 7 && N > 7) {
            for (int k = 0; k < K; ++k) h_x[(size_t) n * K + k] = 0.0f;
            continue;
        }
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k % 512 == 17) v *= 8.0f;
            h_x[(size_t) n * K + k] = v;
        }
    }

    uint8_t * d_w_nvfp4 = nullptr;
    int8_t  * d_w_i8 = nullptr, * d_x_i8 = nullptr;
    float   * d_sw = nullptr, * d_sa = nullptr, * d_x = nullptr, * d_y = nullptr, * d_y_ref = nullptr, * d_w_f32 = nullptr, * d_st = nullptr;
    CHECK(cudaMalloc(&d_w_nvfp4, h_w_nvfp4.size()));
    CHECK(cudaMalloc(&d_w_i8, (size_t) M * K));
    CHECK(cudaMalloc(&d_x_i8, (size_t) N * K));
    CHECK(cudaMalloc(&d_sw, (size_t) M * sizeof(float)));
    CHECK(cudaMalloc(&d_sa, (size_t) N * sizeof(float)));
    CHECK(cudaMalloc(&d_x, (size_t) N * K * sizeof(float)));
    CHECK(cudaMalloc(&d_y, (size_t) M * N * sizeof(float)));
    CHECK(cudaMalloc(&d_y_ref, (size_t) M * N * sizeof(float)));
    CHECK(cudaMalloc(&d_w_f32, (size_t) M * K * sizeof(float)));
    if (use_scale_t) {
        CHECK(cudaMalloc(&d_st, sizeof(float)));
        CHECK(cudaMemcpy(d_st, &s_t, sizeof(float), cudaMemcpyHostToDevice));
    }

    CHECK(cudaMemcpy(d_w_nvfp4, h_w_nvfp4.data(), h_w_nvfp4.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_w_f32, h_w_f32.data(), h_w_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

    nvfp4_w8a8_pf::launch_unpack_row_i8(d_w_nvfp4, K / 64, d_w_i8, d_sw, M, K, d_st, 0);
    nvfp4_w8a8_pf::launch_quant_act_i8(d_x, d_x_i8, d_sa, N, K, 0);
    nvfp4_w8a8_pf::launch_gemm_i8(d_w_i8, d_sw, d_x_i8, d_sa, d_y, M, M, N, K, cfg, 0, 0);
    CHECK(cudaDeviceSynchronize());

    dim3 g((M + 127) / 128, N);
    k_ref_gemm_i8_exact<<<g, 128>>>(d_w_i8, d_sw, d_x_i8, d_sa, d_y_ref, M, N, K);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y((size_t) M * N), h_ref((size_t) M * N);
    CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int exact_mismatches = 0;
    for (size_t i = 0; i < h_y.size(); ++i) {
        if (h_y[i] != h_ref[i]) {
            if (exact_mismatches < 3) {
                fprintf(stderr, "  ROW MISMATCH cfg=%d M=%d N=%d K=%d idx=%zu got=%.9g ref=%.9g\n", cfg, M, N, K, i, h_y[i], h_ref[i]);
            }
            exact_mismatches++;
        }
    }

    k_ref_gemm_f32<<<g, 128>>>(d_w_f32, d_x, d_y_ref, M, N, K);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double num = 0.0, den = 0.0, dot = 0.0, ny = 0.0;
    for (size_t i = 0; i < h_y.size(); ++i) {
        double a = h_y[i], b = h_ref[i];
        num += (a - b) * (a - b);
        den += b * b;
        dot += a * b;
        ny  += a * a;
    }
    double rel_l2 = den > 0 ? sqrt(num / den) : 0.0;
    double cos_sim = (ny > 0 && den > 0) ? (dot / (sqrt(ny) * sqrt(den))) : 1.0;

    printf("TEST_ROW  cfg=%d M=%5d N=%4d K=%5d scale_t=%.3f | exact_mismatch=%d | vs_fp32: rel_L2=%.5f cos=%.6f\n",
           cfg, M, N, K, s_t, exact_mismatches, rel_l2, cos_sim);

    CHECK(cudaFree(d_w_nvfp4)); CHECK(cudaFree(d_w_i8)); CHECK(cudaFree(d_x_i8));
    CHECK(cudaFree(d_sw)); CHECK(cudaFree(d_sa)); CHECK(cudaFree(d_x));
    CHECK(cudaFree(d_y)); CHECK(cudaFree(d_y_ref)); CHECK(cudaFree(d_w_f32));
    if (d_st) CHECK(cudaFree(d_st));

    return exact_mismatches == 0 && rel_l2 < 0.05 && cos_sim > 0.999;
}

static bool test_g128_correctness(int M, int N, int K, int nsm, bool use_scale_t, bool test_nan_inf) {
    std::vector<uint8_t> h_w_nvfp4;
    fill_nvfp4(h_w_nvfp4, M, K, 2345 + M + K);
    float s_t = use_scale_t ? 0.25f : 1.0f;

    std::vector<float> h_w_f32;
    dequant_nvfp4_host(h_w_nvfp4, M, K, s_t, h_w_f32);

    std::mt19937 rng(5432 + N + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        if (n == 5 && N > 5) { // zero token edge case
            for (int k = 0; k < K; ++k) h_x[(size_t) n * K + k] = 0.0f;
            continue;
        }
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k % 128 == 13) v *= 10.0f; // outlier channel inside a group
            h_x[(size_t) n * K + k] = v;
        }
    }
    if (test_nan_inf && N > 9) {
        h_x[(size_t) 8 * K + 3] = INFINITY;
        h_x[(size_t) 9 * K + 19] = NAN;
    }

    const int n_grp = K / 128;
    uint8_t * d_w_nvfp4 = nullptr;
    int8_t  * d_w_i8 = nullptr, * d_x_i8 = nullptr;
    float   * d_sw = nullptr, * d_sa = nullptr, * d_x = nullptr, * d_y = nullptr, * d_y_ref = nullptr, * d_w_f32 = nullptr, * d_st = nullptr;
    CHECK(cudaMalloc(&d_w_nvfp4, h_w_nvfp4.size()));
    CHECK(cudaMalloc(&d_w_i8, (size_t) M * K));
    CHECK(cudaMalloc(&d_x_i8, (size_t) N * K));
    CHECK(cudaMalloc(&d_sw, (size_t) M * n_grp * sizeof(float)));
    CHECK(cudaMalloc(&d_sa, (size_t) N * n_grp * sizeof(float)));
    CHECK(cudaMalloc(&d_x, (size_t) N * K * sizeof(float)));
    CHECK(cudaMalloc(&d_y, (size_t) M * N * sizeof(float)));
    CHECK(cudaMalloc(&d_y_ref, (size_t) M * N * sizeof(float)));
    CHECK(cudaMalloc(&d_w_f32, (size_t) M * K * sizeof(float)));
    if (use_scale_t) {
        CHECK(cudaMalloc(&d_st, sizeof(float)));
        CHECK(cudaMemcpy(d_st, &s_t, sizeof(float), cudaMemcpyHostToDevice));
    }

    CHECK(cudaMemcpy(d_w_nvfp4, h_w_nvfp4.data(), h_w_nvfp4.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_w_f32, h_w_f32.data(), h_w_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

    nvfp4_w8a8_pf::launch_unpack_g128_i8(d_w_nvfp4, K / 64, d_w_i8, d_sw, M, K, d_st, 0);
    nvfp4_w8a8_pf::launch_quant_act_g128_i8(d_x, d_x_i8, d_sa, N, K, 0);
    nvfp4_w8a8_pf::launch_gemm_g128_i8(d_w_i8, d_sw, d_x_i8, d_sa, d_y, M, M, N, K, nsm, 0, 0);
    CHECK(cudaDeviceSynchronize());

    dim3 g((M + 127) / 128, N);
    k_ref_gemm_g128_exact<<<g, 128>>>(d_w_i8, d_sw, d_x_i8, d_sa, d_y_ref, M, N, K);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y((size_t) M * N), h_ref((size_t) M * N);
    CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs_diff = 0.0;
    int mismatch = 0;
    for (int n = 0; n < N; ++n) {
        const bool bad_tok = test_nan_inf && (n == 8 || n == 9);
        for (int m = 0; m < M; ++m) {
            const size_t i = (size_t) n * M + m;
            if (bad_tok) {
                if (!std::isnan(h_y[i])) {
                    if (mismatch < 3) {
                        fprintf(stderr, "  G128 NAN_INF FAIL tok=%d m=%d got=%.9g (expected NaN)\n", n, m, h_y[i]);
                    }
                    mismatch++;
                }
            } else {
                const double d = std::fabs((double) h_y[i] - (double) h_ref[i]);
                const double tol = 1e-4 * (1.0 + std::fabs((double) h_ref[i]));
                if (!std::isfinite(h_y[i]) || d > tol) {
                    if (mismatch < 3) {
                        fprintf(stderr, "  G128 MISMATCH M=%d N=%d K=%d (m=%d,n=%d) got=%.9g ref=%.9g diff=%.9g\n",
                                M, N, K, m, n, h_y[i], h_ref[i], d);
                    }
                    mismatch++;
                }
                max_abs_diff = std::max(max_abs_diff, d);
            }
        }
    }

    double rel_l2 = 0.0, cos_sim = 1.0;
    if (!test_nan_inf) {
        k_ref_gemm_f32<<<g, 128>>>(d_w_f32, d_x, d_y_ref, M, N, K);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0, dot = 0.0, ny = 0.0;
        for (size_t i = 0; i < h_y.size(); ++i) {
            double a = h_y[i], b = h_ref[i];
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            ny  += a * a;
        }
        rel_l2 = den > 0 ? sqrt(num / den) : 0.0;
        cos_sim = (ny > 0 && den > 0) ? (dot / (sqrt(ny) * sqrt(den))) : 1.0;
    }

    printf("TEST_G128 M=%5d N=%4d K=%5d scale_t=%.3f nan_inf=%d | mismatch=%d max_diff=%.3e | vs_fp32: rel_L2=%.5f cos=%.6f\n",
           M, N, K, s_t, (int) test_nan_inf, mismatch, max_abs_diff, rel_l2, cos_sim);

    CHECK(cudaFree(d_w_nvfp4)); CHECK(cudaFree(d_w_i8)); CHECK(cudaFree(d_x_i8));
    CHECK(cudaFree(d_sw)); CHECK(cudaFree(d_sa)); CHECK(cudaFree(d_x));
    CHECK(cudaFree(d_y)); CHECK(cudaFree(d_y_ref)); CHECK(cudaFree(d_w_f32));
    if (d_st) CHECK(cudaFree(d_st));

    return mismatch == 0 && (test_nan_inf || (rel_l2 < 0.05 && cos_sim > 0.999));
}

static bool test_g128_swiglu_kernel(int N, int K, bool write_f32) {
    std::mt19937 rng(9911 + N + K + (write_f32 ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t ne = (size_t) N * K;
    const int n_grp = K / 128;
    std::vector<float> h_g(ne), h_u(ne), h_glu_ref(ne);
    for (size_t i = 0; i < ne; ++i) {
        h_g[i] = nd(rng);
        h_u[i] = nd(rng);
        float s = h_g[i] / (1.0f + expf(-h_g[i]));
        h_glu_ref[i] = s * h_u[i];
    }

    float * d_g = nullptr, * d_u = nullptr, * d_glu = nullptr, * d_sa = nullptr, * d_sa_ref = nullptr;
    int8_t * d_xq = nullptr, * d_xq_ref = nullptr;
    CHECK(cudaMalloc(&d_g, ne * 4));
    CHECK(cudaMalloc(&d_u, ne * 4));
    CHECK(cudaMalloc(&d_glu, ne * 4));
    CHECK(cudaMalloc(&d_xq, ne));
    CHECK(cudaMalloc(&d_xq_ref, ne));
    CHECK(cudaMalloc(&d_sa, (size_t) N * n_grp * 4));
    CHECK(cudaMalloc(&d_sa_ref, (size_t) N * n_grp * 4));
    CHECK(cudaMemcpy(d_g, h_g.data(), ne * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_u, h_u.data(), ne * 4, cudaMemcpyHostToDevice));
    std::vector<float> h_sentinel(ne, -777.0f);
    CHECK(cudaMemcpy(d_glu, h_sentinel.data(), ne * 4, cudaMemcpyHostToDevice));

    nvfp4_w8a8_pf::launch_swiglu_quant_act_g128_i8(d_g, d_u, write_f32 ? d_glu : nullptr, d_xq, d_sa, N, K, 0);
    CHECK(cudaDeviceSynchronize());

    // Verify F32 output was written iff write_f32 == true
    std::vector<float> h_glu_got(ne);
    CHECK(cudaMemcpy(h_glu_got.data(), d_glu, ne * 4, cudaMemcpyDeviceToHost));
    bool f32_ok = true;
    float max_f32_err = 0.0f;
    for (size_t i = 0; i < ne; ++i) {
        if (write_f32) {
            float err = fabsf(h_glu_got[i] - h_glu_ref[i]);
            max_f32_err = std::max(max_f32_err, err);
            if (err > 1e-4f) { f32_ok = false; break; }
        } else {
            if (h_glu_got[i] != -777.0f) { f32_ok = false; break; }
        }
    }

    // Compare quantized output against separate quant_act_g128 on host SwiGLU
    CHECK(cudaMemcpy(d_glu, h_glu_ref.data(), ne * 4, cudaMemcpyHostToDevice));
    nvfp4_w8a8_pf::launch_quant_act_g128_i8(d_glu, d_xq_ref, d_sa_ref, N, K, 0);
    CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> h_xq(ne), h_xq_ref(ne);
    std::vector<float> h_sa((size_t) N * n_grp), h_sa_ref((size_t) N * n_grp);
    CHECK(cudaMemcpy(h_xq.data(), d_xq, ne, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_xq_ref.data(), d_xq_ref, ne, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_sa.data(), d_sa, (size_t) N * n_grp * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_sa_ref.data(), d_sa_ref, (size_t) N * n_grp * 4, cudaMemcpyDeviceToHost));

    int q_diff = 0;
    for (size_t i = 0; i < ne; ++i) {
        if (abs((int) h_xq[i] - (int) h_xq_ref[i]) > 1) q_diff++;
    }
    int s_diff = 0;
    for (size_t i = 0; i < h_sa.size(); ++i) {
        if (fabsf(h_sa[i] - h_sa_ref[i]) > 1e-5f * (1.0f + fabsf(h_sa_ref[i]))) s_diff++;
    }
    printf("TEST_SWIGLU_G128 N=%4d K=%5d write_f32=%d | f32_ok=%d max_f32_err=%.3e q_diff=%d s_diff=%d\n",
           N, K, (int) write_f32, (int) f32_ok, max_f32_err, q_diff, s_diff);

    CHECK(cudaFree(d_g)); CHECK(cudaFree(d_u)); CHECK(cudaFree(d_glu));
    CHECK(cudaFree(d_xq)); CHECK(cudaFree(d_xq_ref)); CHECK(cudaFree(d_sa)); CHECK(cudaFree(d_sa_ref));
    return f32_ok && q_diff == 0 && s_diff == 0;
}

#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE

static bool test_can_run_guards(int cc) {
    auto check_case = [&](int M, int N, int K, bool expect) -> bool {
        ggml_tensor src0 = {}, src1 = {}, dst = {};
        src0.type = GGML_TYPE_NVFP4;
        src0.ne[0] = K; src0.ne[1] = M; src0.ne[2] = 1; src0.ne[3] = 1;
        src0.nb[0] = 36; src0.nb[1] = (size_t) (K / 64) * 36;
        src0.nb[2] = src0.nb[1] * M; src0.nb[3] = src0.nb[2];

        src1.type = GGML_TYPE_F32;
        src1.ne[0] = K; src1.ne[1] = N; src1.ne[2] = 1; src1.ne[3] = 1;
        src1.nb[0] = 4; src1.nb[1] = (size_t) K * 4;
        src1.nb[2] = src1.nb[1] * N; src1.nb[3] = src1.nb[2];

        dst.type = GGML_TYPE_F32;
        dst.op = GGML_OP_MUL_MAT;
        dst.ne[0] = M; dst.ne[1] = N; dst.ne[2] = 1; dst.ne[3] = 1;
        dst.nb[0] = 4; dst.nb[1] = (size_t) M * 4;
        dst.nb[2] = dst.nb[1] * N; dst.nb[3] = dst.nb[2];

        bool got = ggml_cuda_nvfp4_w8a8_pf_can_run(&src0, &src1, &dst, cc);
        if (got != expect) {
            fprintf(stderr, "  CAN_RUN FAIL M=%d N=%d K=%d got=%d expect=%d\n", M, N, K, (int) got, (int) expect);
            return false;
        }
        return true;
    };

    auto check_named = [&](int M, int N, int K, const char * name, int test_cc, bool expect) -> bool {
        ggml_tensor src0 = {}, src1 = {}, dst = {};
        src0.type = GGML_TYPE_NVFP4;
        src0.ne[0] = K; src0.ne[1] = M; src0.ne[2] = 1; src0.ne[3] = 1;
        src0.nb[0] = 36; src0.nb[1] = (size_t) (K / 64) * 36;
        src0.nb[2] = src0.nb[1] * M; src0.nb[3] = src0.nb[2];
        if (name) { strncpy(src0.name, name, GGML_MAX_NAME - 1); }

        src1.type = GGML_TYPE_F32;
        src1.ne[0] = K; src1.ne[1] = N; src1.ne[2] = 1; src1.ne[3] = 1;
        src1.nb[0] = 4; src1.nb[1] = (size_t) K * 4;
        src1.nb[2] = src1.nb[1] * N; src1.nb[3] = src1.nb[2];

        dst.type = GGML_TYPE_F32;
        dst.op = GGML_OP_MUL_MAT;
        dst.ne[0] = M; dst.ne[1] = N; dst.ne[2] = 1; dst.ne[3] = 1;
        dst.nb[0] = 4; dst.nb[1] = (size_t) M * 4;
        dst.nb[2] = dst.nb[1] * N; dst.nb[3] = dst.nb[2];

        bool got = ggml_cuda_nvfp4_w8a8_pf_can_run(&src0, &src1, &dst, test_cc);
        if (got != expect) {
            fprintf(stderr, "  CAN_RUN FAIL M=%d N=%d K=%d name=%s cc=%d got=%d expect=%d\n",
                    M, N, K, name ? name : "", test_cc, (int) got, (int) expect);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= check_case(256, 255, 1024, false); // below default MIN_N=256
    ok &= check_case(256, 256, 1024, true);  // exact boundary
    ok &= check_case(256, 256, 1088, true);  // K % 64 == 0 allowed in default GRP=64
    ok &= check_case(256, 256,  192, true);  // K % 64 == 0 allowed in default GRP=64
    ok &= check_case(256, 256,   64, true);  // K == 64 allowed in default GRP=64
    ok &= check_case(256, 256,  128, true);
    ok &= check_case(256, 256,   32, false); // K < 64 refused
    // Output head exclusion (default HEAD=0) & tested arch scoping (sm_80/86/89 only)
    ok &= check_named(202048, 512, 6656, "", cc, false);
    ok &= check_named(32000,  512, 6656, "output.weight", cc, false);
    ok &= check_named(256, 256, 1024, "", 900,  false); // Hopper excluded
    ok &= check_named(256, 256, 1024, "", 1200, false); // Blackwell excluded
    printf("TEST_CAN_RUN_GUARDS: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

struct eval_cb_ctx {
    ggml_tensor * target_mm = nullptr;
    std::vector<float> glu_captured;
    bool fired = false;
};

static bool imatrix_like_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<eval_cb_ctx *>(user_data);
    if (ask) {
        return t == st->target_mm;
    }
    if (t == st->target_mm && t->src[1] != nullptr) {
        st->glu_captured.resize((size_t) ggml_nelements(t->src[1]));
        ggml_backend_tensor_get(t->src[1], st->glu_captured.data(), 0, st->glu_captured.size() * sizeof(float));
        st->fired = true;
    }
    return true;
}

static bool test_swiglu_fusion_graph(ggml_backend_t be, int nsm) {
    const int M = 256, K = 256, N = 256;
    std::vector<uint8_t> h_w;
    fill_nvfp4(h_w, M, K, 3333);
    std::mt19937 rng(4444);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_gate((size_t) N * K), h_up((size_t) N * K), h_glu_ref((size_t) N * K);
    for (size_t i = 0; i < h_gate.size(); ++i) {
        h_gate[i] = nd(rng);
        h_up[i] = nd(rng);
        h_glu_ref[i] = (h_gate[i] / (1.0f + expf(-h_gate[i]))) * h_up[i];
    }
    std::vector<float> h_sentinel(h_gate.size(), -999.0f);

    // Independent Group-64/WCEIL=120 reference from host SwiGLU output (matches default GRP=64).
    std::vector<float> mm_ref((size_t) M * N);
    {
        const int n_grp = K / 64;
        uint8_t * dw = nullptr;
        int8_t  * dwi = nullptr, * dxi = nullptr;
        float   * dsw = nullptr, * dsa = nullptr, * dx = nullptr, * dy = nullptr;
        CHECK(cudaMalloc(&dw, h_w.size()));
        CHECK(cudaMalloc(&dwi, (size_t) M * K));
        CHECK(cudaMalloc(&dxi, (size_t) N * K));
        CHECK(cudaMalloc(&dsw, (size_t) M * n_grp * 4));
        CHECK(cudaMalloc(&dsa, (size_t) N * n_grp * 4));
        CHECK(cudaMalloc(&dx, h_glu_ref.size() * 4));
        CHECK(cudaMalloc(&dy, mm_ref.size() * 4));
        CHECK(cudaMemcpy(dw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dx, h_glu_ref.data(), h_glu_ref.size() * 4, cudaMemcpyHostToDevice));
        nvfp4_w8a8_pf::launch_unpack_g64_i8(dw, K / 64, dwi, dsw, M, K, nullptr, 0, 120);
        nvfp4_w8a8_pf::launch_quant_act_g64_i8(dx, dxi, dsa, N, K, 0);
        nvfp4_w8a8_pf::launch_gemm_g64_i8(dwi, dsw, dxi, dsa, dy, M, M, N, K, nsm, 0, 0);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(mm_ref.data(), dy, mm_ref.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaFree(dw)); CHECK(cudaFree(dwi)); CHECK(cudaFree(dxi));
        CHECK(cudaFree(dsw)); CHECK(cudaFree(dsa)); CHECK(cudaFree(dx)); CHECK(cudaFree(dy));
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool ok = true;

    // Case A: sole consumer, no eval callback -> sentinel MUST survive (proves fusion skipped F32 write)
    // Case B: with eval callback (simulates llama-imatrix) -> sentinel MUST be overwritten with exact F32 SwiGLU
    {
        ggml_init_params ipw = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * cw = ggml_init(ipw);
        ggml_tensor * W2 = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * G2 = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_tensor * U2 = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_tensor_set(W2, h_w.data(), 0, h_w.size());
        ggml_backend_tensor_set(G2, h_gate.data(), 0, h_gate.size() * 4);
        ggml_backend_tensor_set(U2, h_up.data(), 0, h_up.size() * 4);

        ggml_init_params ig = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(ig);
        ggml_tensor * glu2 = ggml_swiglu_split(cg, G2, U2);
        ggml_tensor * mm2  = ggml_mul_mat(cg, W2, glu2);
        ggml_cgraph * gf2  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf2, mm2);
        ggml_gallocr_t ga2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(ga2, gf2);
        ggml_backend_tensor_set(glu2, h_sentinel.data(), 0, h_sentinel.size() * 4);

        if (ggml_backend_graph_compute(be, gf2) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "SWIGLU_FUSION Case A compute failed\n");
            ok = false;
        } else {
            std::vector<float> glu_a(h_sentinel.size()), mm_a((size_t) M * N);
            ggml_backend_tensor_get(glu2, glu_a.data(), 0, glu_a.size() * 4);
            ggml_backend_tensor_get(mm2, mm_a.data(), 0, mm_a.size() * 4);
            int sentinel_clobbered = 0;
            for (size_t i = 0; i < glu_a.size(); ++i) {
                if (glu_a[i] != -999.0f) sentinel_clobbered++;
            }
            int mm_diff_a = 0;
            for (size_t i = 0; i < mm_ref.size(); ++i) {
                if (fabsf(mm_a[i] - mm_ref[i]) > 1e-2f * (1.0f + fabsf(mm_ref[i]))) mm_diff_a++;
            }
            printf("TEST_SWIGLU_SOLE_SKIP_F32: sentinel_clobbered=%d mm_diff=%d (%s)\n",
                   sentinel_clobbered, mm_diff_a, (sentinel_clobbered == 0 && mm_diff_a == 0) ? "PASS" : "FAIL");
            if (sentinel_clobbered > 0 || mm_diff_a > 0) ok = false;

            // Case B: with eval callback (simulates llama-imatrix!)
            ggml_backend_tensor_set(glu2, h_sentinel.data(), 0, h_sentinel.size() * 4);
            ggml_backend_t backends[2] = { be, cpu };
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
            eval_cb_ctx cb_st;
            cb_st.target_mm = mm2;
            ggml_backend_sched_set_eval_callback(sched, imatrix_like_cb, &cb_st);
            if (!ggml_backend_sched_alloc_graph(sched, gf2) ||
                ggml_backend_sched_graph_compute(sched, gf2) != GGML_STATUS_SUCCESS ||
                !cb_st.fired) {
                fprintf(stderr, "SWIGLU_FUSION Case B (eval_cb) failed (fired=%d)\n", (int) cb_st.fired);
                ok = false;
            } else {
                float max_err = 0.0f;
                int bad = 0;
                for (size_t i = 0; i < h_glu_ref.size(); ++i) {
                    float err = fabsf(cb_st.glu_captured[i] - h_glu_ref[i]);
                    max_err = std::max(max_err, err);
                    if (!std::isfinite(cb_st.glu_captured[i]) || err > 1e-4f) bad++;
                }
                std::vector<float> mm_b((size_t) M * N);
                ggml_backend_tensor_get(mm2, mm_b.data(), 0, mm_b.size() * 4);
                int mm_diff = 0;
                for (size_t i = 0; i < mm_ref.size(); ++i) {
                    if (fabsf(mm_b[i] - mm_ref[i]) > 1e-2f * (1.0f + fabsf(mm_ref[i]))) mm_diff++;
                }
                printf("TEST_SWIGLU_EVAL_CB: glu_bad=%d max_glu_err=%.3e mm_diff=%d (%s)\n",
                       bad, max_err, mm_diff, (bad == 0 && mm_diff == 0) ? "PASS" : "FAIL");
                if (bad > 0 || mm_diff > 0) ok = false;
            }
            ggml_backend_sched_free(sched);
        }
        ggml_gallocr_free(ga2);
        ggml_free(cg);
        ggml_backend_buffer_free(buf);
        ggml_free(cw);
    }

    // Case C: multi-consumer glu (second consumer reads glu) -> glu must NOT be skipped
    {
        ggml_init_params ipw = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * cw = ggml_init(ipw);
        ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * G = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_tensor * U = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_tensor_set(W, h_w.data(), 0, h_w.size());
        ggml_backend_tensor_set(G, h_gate.data(), 0, h_gate.size() * 4);
        ggml_backend_tensor_set(U, h_up.data(), 0, h_up.size() * 4);

        ggml_init_params ig = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(ig);
        ggml_tensor * glu = ggml_swiglu_split(cg, G, U);
        ggml_tensor * mm  = ggml_mul_mat(cg, W, glu);
        ggml_tensor * aux = ggml_add(cg, glu, glu);
        ggml_cgraph * gf  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, mm);
        ggml_build_forward_expand(gf, aux);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(glu, h_sentinel.data(), 0, h_sentinel.size() * 4);

        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "SWIGLU_FUSION Case C compute failed\n");
            ok = false;
        } else {
            std::vector<float> glu_got(h_glu_ref.size());
            ggml_backend_tensor_get(glu, glu_got.data(), 0, glu_got.size() * 4);
            int bad = 0;
            float max_err = 0.0f;
            for (size_t i = 0; i < h_glu_ref.size(); ++i) {
                float err = fabsf(glu_got[i] - h_glu_ref[i]);
                max_err = std::max(max_err, err);
                if (!std::isfinite(glu_got[i]) || err > 1e-4f) bad++;
            }
            printf("TEST_SWIGLU_MULTICONSUMER: glu_bad=%d max_glu_err=%.3e\n", bad, max_err);
            if (bad > 0) ok = false;
        }
        ggml_gallocr_free(ga);
        ggml_free(cg);
        ggml_backend_buffer_free(buf);
        ggml_free(cw);
    }

    // Case D: OUTPUT-flagged glu (sole consumer, no eval callback) -> glu must NOT be skipped
    {
        ggml_init_params ipw = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * cw = ggml_init(ipw);
        ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * G = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_tensor * U = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_tensor_set(W, h_w.data(), 0, h_w.size());
        ggml_backend_tensor_set(G, h_gate.data(), 0, h_gate.size() * 4);
        ggml_backend_tensor_set(U, h_up.data(), 0, h_up.size() * 4);

        ggml_init_params ig = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(ig);
        ggml_tensor * glu = ggml_swiglu_split(cg, G, U);
        ggml_set_output(glu);
        ggml_tensor * mm  = ggml_mul_mat(cg, W, glu);
        ggml_cgraph * gf  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, mm);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(glu, h_sentinel.data(), 0, h_sentinel.size() * 4);

        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "SWIGLU_FUSION Case D (OUTPUT flag) compute failed\n");
            ok = false;
        } else {
            std::vector<float> glu_got(h_glu_ref.size());
            ggml_backend_tensor_get(glu, glu_got.data(), 0, glu_got.size() * 4);
            int bad = 0;
            float max_err = 0.0f;
            for (size_t i = 0; i < h_glu_ref.size(); ++i) {
                float err = fabsf(glu_got[i] - h_glu_ref[i]);
                max_err = std::max(max_err, err);
                if (!std::isfinite(glu_got[i]) || err > 1e-4f) bad++;
            }
            printf("TEST_SWIGLU_OUTPUT_FLAG: glu_bad=%d max_glu_err=%.3e (%s)\n", bad, max_err, bad == 0 ? "PASS" : "FAIL");
            if (bad > 0) ok = false;
        }
        ggml_gallocr_free(ga);
        ggml_free(cg);
        ggml_backend_buffer_free(buf);
        ggml_free(cw);
    }

    ggml_backend_free(cpu);
    return ok;
}

struct sibling_graph {
    ggml_context * cw = nullptr;
    ggml_context * cg = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_gallocr_t ga = nullptr;
    ggml_tensor * Q = nullptr;
    ggml_tensor * K_out = nullptr;
    ggml_cgraph * gf = nullptr;
    int M = 0, N = 0, K = 0;

    void init(ggml_backend_t be, int m, int n, int k, uint32_t seed) {
        M = m; N = n; K = k;
        std::vector<uint8_t> hwq, hwk;
        fill_nvfp4(hwq, M, K, seed);
        fill_nvfp4(hwk, M, K, seed + 17);
        std::mt19937 rng(seed + 101);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t) N * K);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = nd(rng);

        ggml_init_params ipw = { ggml_tensor_overhead() * 8, nullptr, true };
        cw = ggml_init(ipw);
        ggml_tensor * Wq = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * Wk = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * X  = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
        wbuf = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_tensor_set(Wq, hwq.data(), 0, hwq.size());
        ggml_backend_tensor_set(Wk, hwk.data(), 0, hwk.size());
        ggml_backend_tensor_set(X, hx.data(), 0, hx.size() * 4);

        ggml_init_params ig = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        cg = ggml_init(ig);
        Q     = ggml_mul_mat(cg, Wq, X);
        K_out = ggml_mul_mat(cg, Wk, X);
        gf    = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Q);
        ggml_build_forward_expand(gf, K_out);
        ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(ga, gf);
    }

    void fetch(std::vector<float> & q, std::vector<float> & k) {
        q.resize((size_t) M * N);
        k.resize((size_t) M * N);
        ggml_backend_tensor_get(Q, q.data(), 0, q.size() * 4);
        ggml_backend_tensor_get(K_out, k.data(), 0, k.size() * 4);
    }

    void free_all() {
        if (ga) ggml_gallocr_free(ga);
        if (cg) ggml_free(cg);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (cw) ggml_free(cw);
        ga = nullptr; cg = nullptr; wbuf = nullptr; cw = nullptr;
    }
};

static bool test_cuda_graph_grow_replay(ggml_backend_t be) {
    sibling_graph g_small, g_big1, g_big2;
    g_small.init(be, 512,  300,  512, 7001); // ~0.16 MiB activation cache
    g_big1.init (be, 512, 2048, 2048, 7002); // ~4.1 MiB -> triggers growth #1 & free of old buffer
    g_big2.init (be, 512, 2048, 4096, 7003); // ~8.2 MiB -> triggers growth #2 & free of buffer #2

    bool ok = true;
    std::vector<float> q_ref, k_ref, q_got, k_got;
    // Run 4 times to warm up, capture CUDA graph, and replay at least twice.
    for (int i = 0; i < 4; ++i) {
        if (ggml_backend_graph_compute(be, g_small.gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
    }
    g_small.fetch(q_ref, k_ref);
    const size_t ret0 = ggml_cuda_nvfp4_w8a8_pf_retired_count(0);

    // Grow #1 (old 1 MiB buffer is retired, NOT freed while context is alive)
    for (int i = 0; i < 2; ++i) {
        if (ggml_backend_graph_compute(be, g_big1.gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
    }
    const size_t ret1 = ggml_cuda_nvfp4_w8a8_pf_retired_count(0);
    // Replay small (retired buffer keeps any previously captured graph 100% valid!)
    int diff1 = 0;
    for (int i = 0; i < 4; ++i) {
        if (ggml_backend_graph_compute(be, g_small.gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
        g_small.fetch(q_got, k_got);
        for (size_t j = 0; j < q_ref.size(); ++j) {
            if (q_got[j] != q_ref[j] || k_got[j] != k_ref[j]) diff1++;
        }
    }

    // Grow #2 (previous buffer retired too; capacity doubles)
    for (int i = 0; i < 2; ++i) {
        if (ggml_backend_graph_compute(be, g_big2.gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
    }
    const size_t ret2 = ggml_cuda_nvfp4_w8a8_pf_retired_count(0);
    // Replay small again
    int diff2 = 0;
    for (int i = 0; i < 4; ++i) {
        if (ggml_backend_graph_compute(be, g_small.gf) != GGML_STATUS_SUCCESS) { ok = false; break; }
        g_small.fetch(q_got, k_got);
        for (size_t j = 0; j < q_ref.size(); ++j) {
            if (q_got[j] != q_ref[j] || k_got[j] != k_ref[j]) diff2++;
        }
    }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error after graph grow-replay: %s\n", cudaGetErrorString(err));
        ok = false;
    }
    const bool ret_ok = (ret1 > ret0) && (ret2 >= ret1);
    ok &= (diff1 == 0 && diff2 == 0 && ret_ok);
    printf("TEST_CUDA_GRAPH_GROW_REPLAY: retired=(%zu->%zu->%zu) diff1=%d diff2=%d (%s)\n",
           ret0, ret1, ret2, diff1, diff2, ok ? "PASS" : "FAIL");

    g_small.free_all();
    g_big1.free_all();
    g_big2.free_all();
    return ok;
}

static bool test_multi_strip_g128(ggml_backend_t be, int nsm) {
    // Runs M=4096, K=8192 (W_i8 = 32 MiB > 16 MiB STRIP_MB cap) through the backend when STRIP_MB=16.
    const int M = 4096, K = 8192, N = 256;
    std::vector<uint8_t> h_w;
    fill_nvfp4(h_w, M, K, 6101);
    std::mt19937 rng(6102);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng);

    std::vector<float> h_ref((size_t) M * N);
    {
        const int n_grp = K / 64;
        uint8_t * dw = nullptr;
        int8_t  * dwi = nullptr, * dxi = nullptr;
        float   * dsw = nullptr, * dsa = nullptr, * dx = nullptr, * dy = nullptr;
        CHECK(cudaMalloc(&dw, h_w.size()));
        CHECK(cudaMalloc(&dwi, (size_t) M * K));
        CHECK(cudaMalloc(&dxi, (size_t) N * K));
        CHECK(cudaMalloc(&dsw, (size_t) M * n_grp * 4));
        CHECK(cudaMalloc(&dsa, (size_t) N * n_grp * 4));
        CHECK(cudaMalloc(&dx, h_x.size() * 4));
        CHECK(cudaMalloc(&dy, h_ref.size() * 4));
        CHECK(cudaMemcpy(dw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dx, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        nvfp4_w8a8_pf::launch_unpack_g64_i8(dw, K / 64, dwi, dsw, M, K, nullptr, 0, 120);
        nvfp4_w8a8_pf::launch_quant_act_g64_i8(dx, dxi, dsa, N, K, 0);
        nvfp4_w8a8_pf::launch_gemm_g64_i8(dwi, dsw, dxi, dsa, dy, M, M, N, K, nsm, 0, 0);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_ref.data(), dy, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaFree(dw)); CHECK(cudaFree(dwi)); CHECK(cudaFree(dxi));
        CHECK(cudaFree(dsw)); CHECK(cudaFree(dsa)); CHECK(cudaFree(dx)); CHECK(cudaFree(dy));
    }

    ggml_init_params ipw = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * cw = ggml_init(ipw);
    ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_NVFP4, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, N);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(W, h_w.data(), 0, h_w.size());
    ggml_backend_tensor_set(X, h_x.data(), 0, h_x.size() * 4);

    ggml_init_params ig = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(ig);
    ggml_tensor * Y = ggml_mul_mat(cg, W, X);
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, Y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, gf);

    const size_t s0 = ggml_cuda_nvfp4_w8a8_pf_strip_count();
    const bool comp_ok = (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    const size_t s1 = ggml_cuda_nvfp4_w8a8_pf_strip_count();
    std::vector<float> h_got((size_t) M * N);
    if (comp_ok) ggml_backend_tensor_get(Y, h_got.data(), 0, h_got.size() * 4);

    int diff = 0;
    if (comp_ok) {
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (fabsf(h_got[i] - h_ref[i]) > 1e-3f * (1.0f + fabsf(h_ref[i]))) diff++;
        }
    }
    const size_t strips_used = s1 - s0;
    const bool ok = comp_ok && diff == 0 && strips_used >= 2;
    printf("TEST_MULTI_STRIP_G128: strips_used=%zu diff=%d (%s)\n", strips_used, diff, ok ? "PASS" : "FAIL");

    ggml_gallocr_free(ga);
    ggml_free(cg);
    ggml_backend_buffer_free(buf);
    ggml_free(cw);
    return ok;
}

static bool test_dual_context_isolation() {
    ggml_backend_t beA = ggml_backend_cuda_init(0);
    ggml_backend_t beB = ggml_backend_cuda_init(0);
    if (!beA || !beB) {
        if (beA) ggml_backend_free(beA);
        if (beB) ggml_backend_free(beB);
        return false;
    }

    sibling_graph gA, gB, gB_big;
    gA.init    (beA, 512,  512, 1024, 8001);
    gB.init    (beB, 512,  512, 1024, 8002);
    gB_big.init(beB, 512, 2048, 4096, 8003); // grows ONLY beB's buffer

    std::vector<float> qA_ref, kA_ref, qB_ref, kB_ref;
    bool ok = true;
    ok &= (ggml_backend_graph_compute(beA, gA.gf) == GGML_STATUS_SUCCESS);
    gA.fetch(qA_ref, kA_ref);
    ok &= (ggml_backend_graph_compute(beB, gB.gf) == GGML_STATUS_SUCCESS);
    gB.fetch(qB_ref, kB_ref);

    // 1) Interleaved async launches on same thread
    int interleaved_diff = 0;
    for (int it = 0; it < 10; ++it) {
        ggml_backend_graph_compute_async(beA, gA.gf);
        ggml_backend_graph_compute_async(beB, gB.gf);
        std::vector<float> qA, kA, qB, kB;
        gA.fetch(qA, kA);
        gB.fetch(qB, kB);
        for (size_t j = 0; j < qA_ref.size(); ++j) {
            if (qA[j] != qA_ref[j] || kA[j] != kA_ref[j]) interleaved_diff++;
            if (qB[j] != qB_ref[j] || kB[j] != kB_ref[j]) interleaved_diff++;
        }
    }

    // 2) Concurrent execution on 2 threads: beA repeatedly triggers CUDA-graph captures across distinct
    //    shapes while beB repeatedly grows & retires its own buffer (zero capture disruption allowed!).
    std::vector<sibling_graph> gA_caps(4);
    for (int c = 0; c < 4; ++c) {
        gA_caps[c].init(beA, 256, 256 + c * 16, 256, 8100 + c);
    }
    std::atomic<int> conc_diff{0};
    std::atomic<bool> conc_ok{true};
    std::atomic<bool> stop_grow{false};
    std::thread tB([&]() {
        // Repeatedly allocate fresh contexts on thread B that grow 256 -> 1024 -> 2048 -> 4096 rows while A captures!
        for (int round = 0; round < 6 && conc_ok.load(); ++round) {
            ggml_backend_t btmp = ggml_backend_cuda_init(0);
            if (!btmp) { conc_ok = false; break; }
            sibling_graph s1, s2, s3;
            s1.init(btmp, 256,  300,  512, 8200 + round);
            s2.init(btmp, 256, 1024, 2048, 8300 + round);
            s3.init(btmp, 256, 2048, 4096, 8400 + round);
            if (ggml_backend_graph_compute(btmp, s1.gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(btmp, s2.gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(btmp, s3.gf) != GGML_STATUS_SUCCESS) {
                conc_ok = false;
            }
            s1.free_all(); s2.free_all(); s3.free_all();
            ggml_backend_free(btmp);
        }
        // Also run gB/gB_big against golden ref
        for (int it = 0; it < 12 && conc_ok.load(); ++it) {
            if (it % 3 == 1 && ggml_backend_graph_compute(beB, gB_big.gf) != GGML_STATUS_SUCCESS) {
                conc_ok = false; break;
            }
            if (ggml_backend_graph_compute(beB, gB.gf) != GGML_STATUS_SUCCESS) { conc_ok = false; break; }
            std::vector<float> qB, kB;
            gB.fetch(qB, kB);
            for (size_t j = 0; j < qB_ref.size(); ++j) {
                if (qB[j] != qB_ref[j] || kB[j] != kB_ref[j]) conc_diff.fetch_add(1);
            }
        }
        stop_grow.store(true);
    });
    std::thread tA([&]() {
        for (int it = 0; it < 20 || !stop_grow.load(); ++it) {
            auto & gc = gA_caps[it % gA_caps.size()];
            if (ggml_backend_graph_compute(beA, gc.gf) != GGML_STATUS_SUCCESS) { conc_ok = false; break; }
            if (ggml_backend_graph_compute(beA, gA.gf) != GGML_STATUS_SUCCESS) { conc_ok = false; break; }
            std::vector<float> qA, kA;
            gA.fetch(qA, kA);
            for (size_t j = 0; j < qA_ref.size(); ++j) {
                if (qA[j] != qA_ref[j] || kA[j] != kA_ref[j]) conc_diff.fetch_add(1);
            }
            if (it > 80) break;
        }
    });
    tA.join();
    tB.join();
    for (auto & gc : gA_caps) gc.free_all();

    ok &= (interleaved_diff == 0 && conc_ok.load() && conc_diff.load() == 0);
    printf("TEST_DUAL_CONTEXT_ISOLATION: interleaved_diff=%d conc_diff=%d conc_ok=%d (%s)\n",
           interleaved_diff, conc_diff.load(), (int) conc_ok.load(), ok ? "PASS" : "FAIL");

    gA.free_all();
    gB.free_all();
    gB_big.free_all();
    ggml_backend_free(beA);
    ggml_backend_free(beB);
    return ok;
}

#endif // !GGML_CUDA_NVFP4_W8A8_STANDALONE

int main(int argc, char ** argv) {
#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
    if (argc > 1 && strcmp(argv[1], "--expect-disabled") == 0) {
        const bool en = ggml_cuda_nvfp4_w8a8_pf_enabled();
        printf("TEST_ENV_EXPECT_DISABLED: enabled=%d (%s)\n", (int) en, !en ? "PASS" : "FAIL");
        return !en ? 0 : 1;
    }
    if (argc > 1 && strcmp(argv[1], "--expect-enabled") == 0) {
        const bool en = ggml_cuda_nvfp4_w8a8_pf_enabled();
        printf("TEST_ENV_EXPECT_ENABLED: enabled=%d (%s)\n", (int) en, en ? "PASS" : "FAIL");
        return en ? 0 : 1;
    }
    if (argc > 1 && strcmp(argv[1], "--test-strips") == 0) {
        int dc = 0;
        if (cudaGetDeviceCount(&dc) != cudaSuccess || dc <= 0) return 77;
        cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, 0));
        if (p.major * 100 + p.minor * 10 < 800 || p.major * 100 + p.minor * 10 >= 1000) return 77;
        ggml_backend_t b = ggml_backend_cuda_init(0);
        if (!b) return 1;
        bool pass = test_multi_strip_g128(b, p.multiProcessorCount);
        ggml_backend_free(b);
        return pass ? 0 : 1;
    }
#else
    (void) argc; (void) argv;
#endif

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "No CUDA device available, skipping.\n");
        return 77;
    }
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    const int cc = prop.major * 100 + prop.minor * 10;
    printf("GPU: %s sm_%d%d (%d SMs, %.1f GiB)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    if (cc < 800 || cc >= 1000) {
        fprintf(stderr, "Skipping: requires Ampere/Ada sm_80..sm_89 (got sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    bool ok = true;

    // 0) Independent CPU unpack oracle for G128 & G64 at WCEIL=120 & 127
    ok &= test_unpack_cpu_oracle(128, 120);
    ok &= test_unpack_cpu_oracle(128, 127);
    ok &= test_unpack_cpu_oracle(64,  120);
    ok &= test_unpack_cpu_oracle(64,  127);

    // 1) Group-128 kernel tests
    ok &= test_g128_correctness(137, 255,  128, prop.multiProcessorCount, false, false);
    ok &= test_g128_correctness(137, 256,  128, prop.multiProcessorCount, true,  false);
    ok &= test_g128_correctness(257, 300,  512, prop.multiProcessorCount, true,  false);
    ok &= test_g128_correctness(256, 256, 1024, prop.multiProcessorCount, false, true);  // NaN/Inf propagation
    ok &= test_g128_correctness(257, 513, 6656, prop.multiProcessorCount, true,  false);
    ok &= test_g128_correctness(256, 256, 19968, prop.multiProcessorCount, false, false);
    ok &= test_g128_swiglu_kernel(256, 1024, true);
    ok &= test_g128_swiglu_kernel(256, 1024, false);
    ok &= test_g128_swiglu_kernel(300, 2048, true);

    // 1b) Group-64 kernel tests (incl. K=64/192, tails, group-local NaN isolation, WCEIL=120 & 127)
    ok &= test_g64_correctness(137, 255,    64, prop.multiProcessorCount, 120, false, false);
    ok &= test_g64_correctness(137, 256,   128, prop.multiProcessorCount, 120, true,  false);
    ok &= test_g64_correctness(257, 300,   192, prop.multiProcessorCount, 120, true,  false);
    ok &= test_g64_correctness(256, 256,   512, prop.multiProcessorCount, 127, true,  false);
    ok &= test_g64_correctness(256, 256,  1024, prop.multiProcessorCount, 120, false, true); // group-local NaN/Inf isolation
    ok &= test_g64_correctness(257, 513,  6656, prop.multiProcessorCount, 120, true,  false);
    ok &= test_g64_correctness(256, 256, 19968, prop.multiProcessorCount, 120, false, false);
    ok &= test_g64_swiglu_kernel(256, 1024, true);
    ok &= test_g64_swiglu_kernel(256, 1024, false);
    ok &= test_g64_swiglu_kernel(300, 2048, true);

    // 2) Per-row (opt-in GRP=0) kernel tests
    for (int cfg : {1, 2, 3, 4, 5, 6, 7}) {
        ok &= test_per_row_correctness(137, 193, 128, cfg, false);
        ok &= test_per_row_correctness(256, 128, 256, cfg, true);
    }
    ok &= test_per_row_correctness(257, 513, 6656, 4, true);

#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
    // 3) Backend integration guards & regression tests
    if (!ggml_cuda_nvfp4_w8a8_pf_enabled()) {
        fprintf(stderr, "Expected default enabled=true (run with --expect-disabled for legacy/off tests)\n");
        return 1;
    }
    ok &= test_can_run_guards(cc);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        fprintf(stderr, "ggml_backend_cuda_init(0) failed\n");
        return 1;
    }
    ok &= test_swiglu_fusion_graph(be, prop.multiProcessorCount);
    ok &= test_cuda_graph_grow_replay(be);
    ggml_backend_free(be);
    if (ggml_cuda_nvfp4_w8a8_pf_retired_count(0) != 0) {
        fprintf(stderr, "LEAK: retired buffers not freed after ggml_backend_free!\n");
        ok = false;
    }

    ok &= test_dual_context_isolation();
#endif

    if (!ok) {
        fprintf(stderr, "NVFP4 W8A8 PREFILL TESTS FAILED!\n");
        return 1;
    }
    printf("ALL NVFP4 W8A8 PREFILL TESTS PASSED!\n");
    return 0;
}
