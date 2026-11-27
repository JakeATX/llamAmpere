// Ready-to-run RTX 3090 (SM 8.6) microbenchmark for Option 2:
//   Planar 16B-Aligned NVFP4 Repack + Zero-LUT Subnormal-Scale FP16x2 (HFMA2 M=1..4 & HMMA.16816 M=2..32+)
//   vs Baseline nvfp4moe-kern.cuh (dp4a + f16-act) across M = 1, 2, 4, 5, 8, 16, 32, 128!
//
// Compile (CPU-only):
//   nvcc -ccbin g++-13 -O3 -arch=sm_86 -std=c++17 \
//     -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
//     tests/bench-nvfp4-planar.cu -o /tmp/bench_nvfp4_planar
//
// Run (ONLY when a GPU is free):
//   CUDA_VISIBLE_DEVICES=0 /tmp/bench_nvfp4_planar 200

#include "nvfp4moe-kern.cuh"
#include "nvfp4-planar-kern.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int K = 2304, F = 1152, E = 128, NU = 8;

static __global__ void b_wsum(const float * e, const float * w, float * dst, int n_tok) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp >= K * n_tok) return;
    const int i = warp % K, t = warp / K;
    float v = 0.0f;
    if (lane < NU) {
        v = __fmul_rn(e[((int64_t) t * NU + lane) * K + i], w[t * NU + lane]);
    }
    v = warp_reduce_sum(v);
    if (lane == 0) dst[t * K + i] = v;
}

static __device__ double b_deq_nvfp4(const char * row, int i) {
    const char * blk = row + 36 * (i / 64);
    const int w = i % 64, sb = w / 16, o = w % 16;
    const uint8_t sc = (uint8_t) blk[sb];
    const uint8_t byte = (uint8_t) blk[4 + 8 * sb + (o & 7)];
    const int nib = (o < 8) ? (byte & 15) : (byte >> 4);
    return (double) kvalues_mxfp4[nib] * (double) ggml_cuda_ue4m3_to_fp32(sc);
}

static __global__ void b_ref_gu(const char * W, int64_t nb1, int64_t nb2, const float * x, const int32_t * ids,
        const float * scale, float * act, ink_situ_params p, int T) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    if (f >= F || slot >= T * NU) return;
    const int t = slot / NU;
    const int e = ids[slot];
    const char * rg = W + (int64_t) e * nb2 + (int64_t) f * nb1;
    const char * ru = rg + (int64_t) F * nb1;
    double g = 0.0, u = 0.0;
    for (int i = 0; i < K; ++i) {
        const double xv = (double) x[(int64_t) t * K + i];
        g += b_deq_nvfp4(rg, i) * xv;
        u += b_deq_nvfp4(ru, i) * xv;
    }
    act[(int64_t) slot * F + f] = nvfp4p_situ((float) g * scale[e], (float) u * scale[e], p);
}

static __global__ void b_ref_dn(const char * W, int64_t nb1, int64_t nb2, const float * act, const int32_t * ids,
        const float * scale, const float * w, float * out, int T) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (r >= K || t >= T) return;
    double acc = 0.0;
    for (int k = 0; k < NU; ++k) {
        const int slot = t * NU + k;
        const int e = ids[slot];
        const char * row = W + (int64_t) e * nb2 + (int64_t) r * nb1;
        double v = 0.0;
        for (int i = 0; i < F; ++i) {
            v += b_deq_nvfp4(row, i) * (double) act[(int64_t) slot * F + i];
        }
        acc += v * (double) scale[e] * (double) w[slot];
    }
    out[(int64_t) t * K + r] = (float) acc;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const int NSETS = 32;
    const int TM = 32;

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (%d SMs, sm_%d%d)\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    std::mt19937 rng(1234);
    const int64_t gu_nb1 = (K / 64) * 36, gu_nb2 = gu_nb1 * 2 * F;
    const int64_t dn_nb1 = (F / 64) * 36, dn_nb2 = dn_nb1 * K;

    std::vector<uint8_t> hgu((size_t) E * gu_nb2), hdn((size_t) E * dn_nb2);
    {
        std::uniform_int_distribution<int> byte_d(0, 255), sc_d(0x56, 0x7d); // Inkling-2-Mini real range
        for (size_t b = 0; b < hgu.size(); b += 36) {
            for (int i = 0; i < 4; ++i) hgu[b + i] = (uint8_t) sc_d(rng);
            for (int i = 4; i < 36; ++i) hgu[b + i] = (uint8_t) byte_d(rng);
        }
        for (size_t b = 0; b < hdn.size(); b += 36) {
            for (int i = 0; i < 4; ++i) hdn[b + i] = (uint8_t) sc_d(rng);
            for (int i = 4; i < 36; ++i) hdn[b + i] = (uint8_t) byte_d(rng);
        }
    }

    char * dgu, * ddn, * dgu_p, * ddn_p;
    CK(cudaMalloc(&dgu, hgu.size()));   CK(cudaMemcpy(dgu, hgu.data(), hgu.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ddn, hdn.size()));   CK(cudaMemcpy(ddn, hdn.data(), hdn.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dgu_p, hgu.size())); // EXACT SAME SIZE (0 extra VRAM bytes)
    CK(cudaMalloc(&ddn_p, hdn.size())); // EXACT SAME SIZE (0 extra VRAM bytes)

    // Benchmark load-time planar repack speed
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    {
        const int64_t hb_gu = (int64_t) E * (2 * F) * (K / 32);
        k_nvfp4_repack_planar<<<(unsigned int) ((hb_gu + 255) / 256), 256>>>(dgu, dgu_p, K, 2 * F, E);
        const int64_t hb_dn = (int64_t) E * K * (F / 32);
        k_nvfp4_repack_planar<<<(unsigned int) ((hb_dn + 255) / 256), 256>>>(ddn, ddn_p, F, K, E);
    }
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float repack_ms = 0.0f;
    CK(cudaEventElapsedTime(&repack_ms, e0, e1));
    printf("Load-time planar repack (1 layer = %.1f MB): %.3f ms (%.0f GB/s)\n\n",
           (hgu.size() + hdn.size()) / 1e6, repack_ms, (2.0 * (hgu.size() + hdn.size())) / (repack_ms * 1e6));

    std::vector<float> hs(E);
    std::uniform_real_distribution<float> us(1e-4f, 5e-4f);
    for (auto & v : hs) v = us(rng);
    float * dsgu, * dsdn;
    CK(cudaMalloc(&dsgu, E * 4)); CK(cudaMemcpy(dsgu, hs.data(), E * 4, cudaMemcpyHostToDevice));
    for (auto & v : hs) v = us(rng);
    CK(cudaMalloc(&dsdn, E * 4)); CK(cudaMemcpy(dsdn, hs.data(), E * 4, cudaMemcpyHostToDevice));

    // Correlated specDecode routing sets (pool of 40 experts per set to mimic draft token locality)
    std::vector<int32_t> hids((size_t) NSETS * TM * NU);
    for (int s = 0; s < NSETS; ++s) {
        std::vector<int> perm(E);
        for (int i = 0; i < E; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int> pool(perm.begin(), perm.begin() + 40);
        for (int t = 0; t < TM; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < NU; ++k) hids[((size_t) s * TM + t) * NU + k] = (t == 0) ? perm[k] : pool[k];
        }
    }
    int32_t * dids; CK(cudaMalloc(&dids, hids.size() * 4)); CK(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));

    std::vector<float> hx((size_t) 128 * K), hw((size_t) TM * NU);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : hx) v = nd(rng);
    for (auto & v : hw) v = fabsf(nd(rng)) * 0.2f;
    float * dx, * dw;
    CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dw, hw.size() * 4)); CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));

    __half2 * dxh, * dah; float * dinv_sx, * dinv_sa, * dact, * de_out, * dout_ref, * dout_base, * dout_opt2;
    block_q8_1 * dactq;
    CK(cudaMalloc(&dxh, (size_t) 128 * (K / 2) * sizeof(__half2)));
    CK(cudaMalloc(&dinv_sx, 128 * sizeof(float)));
    CK(cudaMalloc(&dah, (size_t) TM * NU * (F / 2) * sizeof(__half2)));
    CK(cudaMalloc(&dinv_sa, (size_t) TM * NU * sizeof(float)));
    CK(cudaMalloc(&dact, (size_t) TM * NU * F * sizeof(float)));
    CK(cudaMalloc(&dactq, (size_t) TM * NU * (F / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&de_out, (size_t) TM * NU * K * sizeof(float)));
    CK(cudaMalloc(&dout_ref, (size_t) TM * K * sizeof(float)));
    CK(cudaMalloc(&dout_base, (size_t) TM * K * sizeof(float)));
    CK(cudaMalloc(&dout_opt2, (size_t) TM * K * sizeof(float)));

    ink_situ_params sp{ 1.0f / 7.0f, 0.0f, 7.0f, 0.0f, 1.0f / 20.0f, 0.0f, 20.0f, 0.0f, 0, 1 };

    nvfp4moe_params P_base{};
    P_base.w_gu = dgu; P_base.gu_nb1 = gu_nb1; P_base.gu_nb2 = gu_nb2;
    P_base.w_dn = ddn; P_base.dn_nb1 = dn_nb1; P_base.dn_nb2 = dn_nb2;
    P_base.s_gu = dsgu; P_base.s_dn = dsdn; P_base.x = dx; P_base.x_s2 = K; P_base.ids_s1 = NU;
    P_base.rw = dw; P_base.rw_s1 = 1; P_base.rw_s2 = NU;
    P_base.act = dactq; P_base.actf = dact; P_base.acth = (__half2 *) dact;
    P_base.e_out = de_out; P_base.out = dout_base; P_base.situ = sp;
    P_base.K = K; P_base.F = F; P_base.n_used = NU; P_base.write_sum = 1;

    nvfp4moe_params P_opt2 = P_base;
    P_opt2.w_gu = dgu_p; P_opt2.w_dn = ddn_p; P_opt2.out = dout_opt2;

    auto run_base = [&](int set, int T) {
        P_base.ids = dids + (size_t) set * TM * NU; P_base.T = T;
        if (T == 1) {
            k_nvfp4moe_gu1w<8><<<dim3(F / 64, NU), 256>>>(P_base);
            k_nvfp4moe_dn1<<<K / 8, 256>>>(P_base);
        } else if (T <= 16) {
            if (T <= 2) {
                k_nvfp4moe_gu<2, 9><<<dim3(F / 32, T * NU), 256, 2 * (K / 32) * sizeof(block_q8_1)>>>(P_base);
                k_nvfp4moe_dnm<2><<<dim3(K / 64, T * NU), 256, 2 * (F / 32) * sizeof(block_q8_1)>>>(P_base);
            } else if (T <= 4) {
                k_nvfp4moe_gu<4, 9><<<dim3(F / 32, T * NU), 256, 4 * (K / 32) * sizeof(block_q8_1)>>>(P_base);
                k_nvfp4moe_dnm<4><<<dim3(K / 64, T * NU), 256, 4 * (F / 32) * sizeof(block_q8_1)>>>(P_base);
            } else if (T <= 8) {
                k_nvfp4moe_gu<8, 9><<<dim3(F / 32, T * NU), 256, 8 * (K / 32) * sizeof(block_q8_1)>>>(P_base);
                k_nvfp4moe_dnm<8><<<dim3(K / 64, T * NU), 256, 8 * (F / 32) * sizeof(block_q8_1)>>>(P_base);
            } else {
                k_nvfp4moe_gu<16, 9><<<dim3(F / 32, T * NU), 256, 16 * (K / 32) * sizeof(block_q8_1)>>>(P_base);
                k_nvfp4moe_dnm<16><<<dim3(K / 64, T * NU), 256, 16 * (F / 32) * sizeof(block_q8_1)>>>(P_base);
            }
            b_wsum<<<(K * T * 32 + 255) / 256, 256>>>(de_out, dw, dout_base, T);
        }
    };

    auto run_opt2 = [&](int set, int T) {
        P_opt2.ids = dids + (size_t) set * TM * NU; P_opt2.T = T;
        P_opt2.write_sum = (T == 1) ? 1 : 0;
        const int n_act_rows = T * NU;
        k_nvfp4p_f32_to_f16_scaled<<<T, 256>>>(dx, K, dxh, dinv_sx, K, T);
        if (T == 1) {
            k_nvfp4p_moe_gu_hfma2<1, 4><<<dim3(F / 32, NU), 256>>>(P_opt2, dxh, dinv_sx);
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256>>>(dact, F, dah, dinv_sa, F, n_act_rows);
            k_nvfp4p_moe_dn1_hfma2<<<K / 8, 256>>>(P_opt2, dah, dinv_sa);
        } else if (T <= 8) {
            k_nvfp4p_moe_gu_hmma<8, 4><<<dim3(F / 16, n_act_rows), 128>>>(P_opt2, dxh, dinv_sx);
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256>>>(dact, F, dah, dinv_sa, F, n_act_rows);
            k_nvfp4p_moe_dn_hmma<8, 4><<<dim3(K / 16, n_act_rows), 128>>>(P_opt2, dah, dinv_sa);
            b_wsum<<<(K * T * 32 + 255) / 256, 256>>>(de_out, dw, dout_opt2, T);
        } else if (T <= 16) {
            k_nvfp4p_moe_gu_hmma<16, 4><<<dim3(F / 16, n_act_rows), 128>>>(P_opt2, dxh, dinv_sx);
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256>>>(dact, F, dah, dinv_sa, F, n_act_rows);
            k_nvfp4p_moe_dn_hmma<16, 4><<<dim3(K / 16, n_act_rows), 128>>>(P_opt2, dah, dinv_sa);
            b_wsum<<<(K * T * 32 + 255) / 256, 256>>>(de_out, dw, dout_opt2, T);
        } else {
            k_nvfp4p_moe_gu_hmma<32, 4><<<dim3(F / 16, n_act_rows), 128>>>(P_opt2, dxh, dinv_sx);
            k_nvfp4p_f32_to_f16_scaled<<<n_act_rows, 256>>>(dact, F, dah, dinv_sa, F, n_act_rows);
            k_nvfp4p_moe_dn_hmma<32, 4><<<dim3(K / 16, n_act_rows), 128>>>(P_opt2, dah, dinv_sa);
            b_wsum<<<(K * T * 32 + 255) / 256, 256>>>(de_out, dw, dout_opt2, T);
        }
    };

    // 1. Accuracy check vs FP64 reference
    printf("=== MoE Accuracy vs FP64 Reference ===\n");
    for (int T : {1, 4, 8, 16, 32}) {
        const int32_t * ids0 = dids;
        b_ref_gu<<<dim3(F / 128, T * NU), 128>>>(dgu, gu_nb1, gu_nb2, dx, ids0, dsgu, dact, sp, T);
        b_ref_dn<<<dim3(K / 128, T), 128>>>(ddn, dn_nb1, dn_nb2, dact, ids0, dsdn, dw, dout_ref, T);
        run_opt2(0, T);
        CK(cudaDeviceSynchronize());
        std::vector<float> a((size_t) T * K), b((size_t) T * K);
        CK(cudaMemcpy(a.data(), dout_ref, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), dout_opt2, b.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d; den += (double) a[i] * (double) a[i];
        }
        printf("  T=%2d: Opt2 Planar rel_rms vs FP64 = %.4e\n", T, sqrt(num / den));
    }

    // 2. MoE Latency & Effective Bandwidth Sweep (M = 1, 2, 4, 5, 8, 16, 32)
    auto timeit = [&](auto fn) {
        for (int i = 0; i < 20; ++i) fn(i % NSETS);
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) fn(i % NSETS);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.0f * ms / iters;
    };
    auto moe_bytes = [&](int T, int set) {
        std::vector<int> u;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < NU; ++k) u.push_back(hids[((size_t) set * TM + t) * NU + k]);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        return (double) u.size() * (gu_nb2 + dn_nb2);
    };

    printf("\n=== MoE Visit Latency (gate_up + SITU + down + wsum): Baseline vs Option 2 Planar ===\n");
    for (int T : {1, 2, 4, 5, 8, 16, 32}) {
        double by = 0.0;
        for (int s = 0; s < NSETS; ++s) by += moe_bytes(T, s);
        by /= NSETS;
        const float to = timeit([&](int s) { run_opt2(s, T); });
        if (T <= 16) {
            const float tb = timeit([&](int s) { run_base(s, T); });
            printf("  T=%2d (%5.1f MB) | Base %6.1f us (%4.0f GB/s) | Opt2 %6.1f us (%4.0f GB/s) | Speedup %.2fx | Floor@936 %5.1f us\n",
                   T, by / 1e6, tb, by / tb / 1e3, to, by / to / 1e3, tb / to, by / 936e3);
        } else {
            printf("  T=%2d (%5.1f MB) | Base   N/A (max 16)    | Opt2 %6.1f us (%4.0f GB/s) | Floor@936 %5.1f us\n",
                   T, by / 1e6, to, by / to / 1e3, by / 936e3);
        }
    }

    // 3. Dense NVFP4 [2304 x 2304] sweep (M = 1, 2, 4, 8, 16, 32, 128)
    printf("\n=== Dense NVFP4 [2304 x 2304] Planar Sweep (HFMA2 M=1..4, HMMA.16816 M=8..128) ===\n");
    float * dy_dense;
    CK(cudaMalloc(&dy_dense, (size_t) 128 * 2304 * sizeof(float)));
    for (int M : {1, 2, 4, 8, 16, 32, 128}) {
        const double by = (double) gu_nb2; // 2.986 MB
        const double flops = 2.0 * 2304.0 * 2304.0 * M;
        const float td = timeit([&](int) {
            k_nvfp4p_f32_to_f16_scaled<<<M, 256>>>(dx, K, dxh, dinv_sx, K, M);
            if (M == 1)       k_nvfp4p_dense_hfma2<1><<<2304 / 8, 256>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
            else if (M <= 2)  k_nvfp4p_dense_hfma2<2><<<2304 / 8, 256>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
            else if (M <= 4)  k_nvfp4p_dense_hfma2<4><<<2304 / 8, 256>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
            else if (M <= 8)  k_nvfp4p_dense_hmma<8, 4><<<dim3(2304 / 16, 1), 128>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
            else if (M <= 16) k_nvfp4p_dense_hmma<16, 4><<<dim3(2304 / 16, 1), 128>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
            else              k_nvfp4p_dense_hmma<32, 4><<<dim3(2304 / 16, (M + 31) / 32), 128>>>(dgu_p, dxh, dinv_sx, dsgu, dy_dense, 2304, 2304, 2304, M);
        });
        printf("  M=%3d | %6.2f us | Eff BW %4.0f GB/s | %.2f TFLOPS\n", M, td, by / td / 1e3, flops / td / 1e6);
    }

    return 0;
}
