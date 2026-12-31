// Standalone correctness test + microbenchmark for Ampere Dense NVFP4 W8A8 INT8 prefill.
// Build: nvcc -O3 -arch=sm_86 -DGGML_CUDA_NVFP4_W8A8_STANDALONE -Xptxas=-v \
//        -Iggml/src/ggml-cuda tests/test-nvfp4-w8a8-pf.cu ggml/src/ggml-cuda/nvfp4-w8a8-pf.cu -o test-nvfp4-w8a8-pf

#include "nvfp4-w8a8-pf.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
    std::uniform_int_distribution<int> d_dist(24, 64); // realistic UE4M3 range (~0.008..0.5, tight spread ~2x)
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

// GPU naive FP32 reference check (for exact integer check & fast full-shape accuracy check)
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

static bool test_correctness(int M, int N, int K, int cfg, bool use_scale_t) {
    std::vector<uint8_t> h_w_nvfp4;
    fill_nvfp4(h_w_nvfp4, M, K, 1234 + M + K);
    float s_t = use_scale_t ? 0.375f : 1.0f;

    std::vector<float> h_w_f32;
    dequant_nvfp4_host(h_w_nvfp4, M, K, s_t, h_w_f32);

    std::mt19937 rng(4321 + N + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        if (n == 7 && N > 7) { // zero token edge case
            for (int k = 0; k < K; ++k) h_x[(size_t) n * K + k] = 0.0f;
            continue;
        }
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k % 512 == 17) v *= 8.0f; // realistic outlier channels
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

    // 1) Bit-exact check vs exact INT8 reference GEMM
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
                fprintf(stderr, "  MISMATCH cfg=%d M=%d N=%d K=%d idx=%zu got=%.9g ref=%.9g\n", cfg, M, N, K, i, h_y[i], h_ref[i]);
            }
            exact_mismatches++;
        }
    }

    // 2) Accuracy check vs FP32 dequantized NVFP4 reference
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

    printf("TEST cfg=%d M=%5d N=%4d K=%5d scale_t=%.3f | i8_exact_mismatch=%d | vs_fp32: rel_L2=%.5f cos=%.6f\n",
           cfg, M, N, K, s_t, exact_mismatches, rel_l2, cos_sim);

    CHECK(cudaFree(d_w_nvfp4)); CHECK(cudaFree(d_w_i8)); CHECK(cudaFree(d_x_i8));
    CHECK(cudaFree(d_sw)); CHECK(cudaFree(d_sa)); CHECK(cudaFree(d_x));
    CHECK(cudaFree(d_y)); CHECK(cudaFree(d_y_ref)); CHECK(cudaFree(d_w_f32));
    if (d_st) CHECK(cudaFree(d_st));

    return exact_mismatches == 0 && rel_l2 < 0.05 && cos_sim > 0.999;
}

static void bench_shape(int M, int N, int K, int nsm, int cfg_override) {
    std::vector<uint8_t> h_w;
    fill_nvfp4(h_w, M, K, 777 + M + K);
    std::vector<float> h_x((size_t) N * K, 0.25f);

    uint8_t * d_w = nullptr;
    int8_t  * d_wi8 = nullptr, * d_xi8 = nullptr;
    float   * d_sw = nullptr, * d_sa = nullptr, * d_x = nullptr, * d_y = nullptr;
    CHECK(cudaMalloc(&d_w, h_w.size()));
    CHECK(cudaMalloc(&d_wi8, (size_t) M * K));
    CHECK(cudaMalloc(&d_xi8, (size_t) N * K));
    CHECK(cudaMalloc(&d_sw, (size_t) M * sizeof(float)));
    CHECK(cudaMalloc(&d_sa, (size_t) N * sizeof(float)));
    CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_y, (size_t) M * N * sizeof(float)));
    CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    int cfg = nvfp4_w8a8_pf::pick_tile_cfg(M, N, K, nsm, cfg_override);
    cudaEvent_t e0, e1, e2, e3;
    CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    CHECK(cudaEventCreate(&e2)); CHECK(cudaEventCreate(&e3));

    // Warmup
    for (int i = 0; i < 3; ++i) {
        nvfp4_w8a8_pf::launch_unpack_row_i8(d_w, K / 64, d_wi8, d_sw, M, K, nullptr, 0);
        nvfp4_w8a8_pf::launch_quant_act_i8(d_x, d_xi8, d_sa, N, K, 0);
        nvfp4_w8a8_pf::launch_gemm_i8(d_wi8, d_sw, d_xi8, d_sa, d_y, M, M, N, K, cfg, 0, 0);
    }
    CHECK(cudaDeviceSynchronize());

    const int iters = (N >= 2048) ? 20 : 40;
    float t_unp = 0, t_qnt = 0, t_gmm = 0, t_tot = 0;
    for (int i = 0; i < iters; ++i) {
        CHECK(cudaEventRecord(e0));
        nvfp4_w8a8_pf::launch_unpack_row_i8(d_w, K / 64, d_wi8, d_sw, M, K, nullptr, 0);
        CHECK(cudaEventRecord(e1));
        nvfp4_w8a8_pf::launch_quant_act_i8(d_x, d_xi8, d_sa, N, K, 0);
        CHECK(cudaEventRecord(e2));
        nvfp4_w8a8_pf::launch_gemm_i8(d_wi8, d_sw, d_xi8, d_sa, d_y, M, M, N, K, cfg, 0, 0);
        CHECK(cudaEventRecord(e3));
        CHECK(cudaEventSynchronize(e3));
        float a, b, c, d;
        CHECK(cudaEventElapsedTime(&a, e0, e1));
        CHECK(cudaEventElapsedTime(&b, e1, e2));
        CHECK(cudaEventElapsedTime(&c, e2, e3));
        CHECK(cudaEventElapsedTime(&d, e0, e3));
        t_unp += a; t_qnt += b; t_gmm += c; t_tot += d;
    }
    t_unp /= iters; t_qnt /= iters; t_gmm /= iters; t_tot /= iters;
    double ops = 2.0 * (double) M * (double) N * (double) K;
    double tops_gemm = ops / (t_gmm * 1e9);
    double tops_tot  = ops / (t_tot * 1e9);
    double tops_shr  = ops / ((t_unp + t_gmm) * 1e9);
    printf("BENCH cfg=%d M=%5d K=%5d N=%4d | unp=%.3fms qnt=%.3fms gemm=%.3fms tot=%.3fms | GEMM=%.1f TOPS  shared=%.1f TOPS  cold=%.1f TOPS\n",
           cfg, M, K, N, t_unp, t_qnt, t_gmm, t_tot, tops_gemm, tops_shr, tops_tot);

    CHECK(cudaEventDestroy(e0)); CHECK(cudaEventDestroy(e1));
    CHECK(cudaEventDestroy(e2)); CHECK(cudaEventDestroy(e3));
    CHECK(cudaFree(d_w)); CHECK(cudaFree(d_wi8)); CHECK(cudaFree(d_xi8));
    CHECK(cudaFree(d_sw)); CHECK(cudaFree(d_sa)); CHECK(cudaFree(d_x)); CHECK(cudaFree(d_y));
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s sm_%d%d (%d SMs, %.1f GiB)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0));

    bool ok = true;
    for (int cfg : {1, 2, 3, 4, 5, 6, 7}) {
        ok &= test_correctness(137, 193, 128, cfg, false);
        ok &= test_correctness(256, 128, 256, cfg, true);
    }
    ok &= test_correctness(257, 513, 6656, 4, true);
    ok &= test_correctness(256, 256, 19968, 5, false);
    if (!ok) {
        fprintf(stderr, "CORRECTNESS FAILED!\n");
        return 1;
    }
    printf("\n--- Tile Sweep on 19968x6656 @ N=2048 ---\n");
    for (int cfg : {1, 2, 3, 4, 5, 6, 7}) {
        bench_shape(19968, 2048, 6656, prop.multiProcessorCount, cfg);
    }
    printf("\n--- Tile Sweep on 6656x19968 @ N=2048 ---\n");
    for (int cfg : {1, 4, 5, 6, 7}) {
        bench_shape(6656, 2048, 19968, prop.multiProcessorCount, cfg);
    }
    printf("\n--- Fused SwiGLU->INT8 Microbench (K=19968) ---\n");
    for (int N : {512, 2048, 4096}) {
        float * d_g = nullptr, * d_u = nullptr, * d_out = nullptr, * d_sa = nullptr;
        int8_t * d_xq = nullptr;
        size_t sz = (size_t) N * 19968;
        CHECK(cudaMalloc(&d_g, sz * 4));
        CHECK(cudaMalloc(&d_u, sz * 4));
        CHECK(cudaMalloc(&d_out, sz * 4));
        CHECK(cudaMalloc(&d_xq, sz));
        CHECK(cudaMalloc(&d_sa, N * 4));
        CHECK(cudaMemset(d_g, 0, sz * 4));
        CHECK(cudaMemset(d_u, 0, sz * 4));
        cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
        // warmup
        nvfp4_w8a8_pf::launch_swiglu_quant_act_i8(d_g, d_u, nullptr, d_xq, d_sa, N, 19968, 0, 0);
        CHECK(cudaDeviceSynchronize());
        float tf = 0, tu = 0;
        for (int i = 0; i < 20; ++i) {
            CHECK(cudaEventRecord(a));
            nvfp4_w8a8_pf::launch_swiglu_quant_act_i8(d_g, d_u, nullptr, d_xq, d_sa, N, 19968, 0, 0);
            CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
            float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); tf += ms;
        }
        for (int i = 0; i < 20; ++i) {
            CHECK(cudaEventRecord(a));
            nvfp4_w8a8_pf::launch_quant_act_i8(d_out, d_xq, d_sa, N, 19968, 0);
            CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
            float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); tu += ms;
        }
        printf("SWIGLU_Q8 N=%4d K=19968 | fused_skip_f32=%.3fms vs quant_only_2pass=%.3fms (saves %.3fms + F32 SwiGLU!)\n",
               N, tf / 20.0f, tu / 20.0f, (tu - tf) / 20.0f);
        CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
        CHECK(cudaFree(d_g)); CHECK(cudaFree(d_u)); CHECK(cudaFree(d_out)); CHECK(cudaFree(d_xq)); CHECK(cudaFree(d_sa));
    }
    printf("\n--- Muse Glimmer 1.5 Shapes (auto tile) ---\n");
    struct shape { int M, K; };
    std::vector<shape> shapes = {
        {19968, 6656},
        {6656, 19968},
        {4096, 6656},
        {6656, 4096},
        {6656, 6656},
        {256,  6656},
    };
    for (auto s : shapes) {
        for (int N : {128, 256, 512, 2048, 4096}) {
            bench_shape(s.M, N, s.K, prop.multiProcessorCount, 0);
        }
    }
    return 0;
}
