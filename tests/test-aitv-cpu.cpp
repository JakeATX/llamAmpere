// AIT4V, AIT5V and AIT1.75V to AIT3.5V weights in host memory: MUL_MAT and MUL_MAT_ID on the CPU give the product with the decoded weights.
// AIT4V and AIT5V are run on both paths (GGML_CPU_AITV_AVX2=0 and on). "test-aitv-cpu bench [threads]" times them.
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-aitvl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <utility>
#include <vector>

static void set_simd(bool on) {
#ifdef _WIN32
    _putenv_s("GGML_CPU_AITV_AVX2", on ? "1" : "0");
#else
    setenv("GGML_CPU_AITV_AVX2", on ? "1" : "0", 1);
#endif
}

// S > 1: ids has S slots per token and src1 one row that all of them share; "holes" makes some ids invalid
static bool run(ggml_backend_t be, ggml_type type, int64_t K, int64_t M, int64_t N, bool ids, int64_t S = 1, bool holes = false) {
    const int64_t E = ids ? 3 : 1; // experts
    std::mt19937  rng(uint32_t(type*1000 + K + N));

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor *  w   = ggml_new_tensor_3d(ctx, type, K, M, E);
    ggml_tensor *  x   = ids ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor *  id  = ids ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, S, N) : nullptr;
    ggml_tensor *  y   = ids ? ggml_mul_mat_id(ctx, w, x, id) : ggml_mul_mat(ctx, w, x);
    ggml_cgraph *  gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::vector<uint8_t> wd(ggml_nbytes(w));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    if (ggml_is_aitvl(type)) {
        // the reference encoder is slow: 16 encoded rows, repeated
        static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> blocks;
        auto & b = blocks[{ int(type), K }];
        if (b.empty()) {
            std::vector<float> wf(16*K);
            for (auto & v : wf) {
                v = 0.02f*normal(rng);
            }
            b.resize(16*ggml_row_size(type, K));
            ggml_quantize_chunk(type, wf.data(), b.data(), 0, 16, K, nullptr);
        }
        for (size_t o = 0; o < wd.size(); o += b.size()) {
            memcpy(&wd[o], b.data(), b.size());
            // blocks differ by the order of their row scales, where these are the last 16 F16
            if (type == GGML_TYPE_AIT2V || type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT175V) {
                uint16_t h[16];
                memcpy(h, &wd[o + b.size() - sizeof(h)], sizeof(h));
                std::rotate(h, h + (o/b.size()) % 16, h + 16);
                memcpy(&wd[o + b.size() - sizeof(h)], h, sizeof(h));
            }
        }
    } else {
        // blocks of 16 rows and 512 columns: 16 scales as F16, then codes; every code is valid
        for (auto & b : wd) {
            b = uint8_t(rng());
        }
        const size_t block = ggml_row_size(type, 512)*16;
        std::uniform_real_distribution<float> scale(0.0004f, 0.0009f);
        for (size_t o = 0; o < wd.size(); o += block) {
            for (int i = 0; i < 16; i++) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(scale(rng));
                memcpy(&wd[o + i*sizeof(h)], &h, sizeof(h));
            }
        }
    }
    std::vector<float> xd(K*N);
    for (auto & v : xd) {
        v = normal(rng);
    }
    std::vector<int32_t> idd(S*N);
    for (int64_t i = 0; i < S*N; i++) {
        idd[i] = holes && i % 4 == 1 ? -1 : int32_t(i % E);
    }
    ggml_backend_tensor_set(w, wd.data(), 0, wd.size());
    ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));
    if (id) {
        ggml_backend_tensor_set(id, idd.data(), 0, idd.size()*sizeof(int32_t));
    }

    bool ok = ggml_backend_supports_op(be, y) && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> yd(M*S*N, -1.0f);
    if (ok) {
        ggml_backend_tensor_get(y, yd.data(), 0, yd.size()*sizeof(float));
    }
    double err = 0.0;
    double ref = 0.0;
    std::vector<float> slab(16*K);
    for (int64_t i = 0; ok && i < S*N; i++) {
        const int32_t e = idd[i];
        const int64_t n = i/S;
        const uint8_t * we = wd.data() + (e < 0 ? 0 : e)*(wd.size()/E);
        for (int64_t g = 0; ok && g < M/16; g++) {
            ok = ggml_ai4_dequantize_slab(type, we, K, g, slab.data());
            for (int r = 0; r < 16; r++) {
                double s = 0.0;
                for (int64_t k = 0; e >= 0 && k < K; k++) {
                    s += double(slab[r*K + k])*xd[n*K + k];
                }
                const double d = s - yd[i*M + g*16 + r];
                err += d*d;
                ref += s*s;
            }
        }
    }
    ok = ok && std::isfinite(err) && ref > 0.0 && err <= 1e-10*ref;
    printf("%-14s %-10s K %5d M %3d N %2d S %d%s: error %.3g of %.3g %s\n", ggml_type_name(type), ids ? "MUL_MAT_ID" : "MUL_MAT",
           int(K), int(M), int(N), int(S), holes ? " holes" : "", err, ref, ok ? "ok" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// "bench": GB/s of weights per product, the reference path against the SIMD path, on random weights
static void bench(ggml_backend_t be, int threads) {
    const int64_t K = 3072, M = 16384;
    std::mt19937 rng(7);
    for (ggml_type type : { GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512 }) {
        for (int ids = 0; ids < 2; ids++) {
            for (int64_t N : { 1, 8, 32 }) {
                const int64_t E = ids ? 4 : 1;
                ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true });
                ggml_tensor *  w   = ggml_new_tensor_3d(ctx, type, K, M/E, E);
                ggml_tensor *  x   = ids ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_tensor *  id  = ids ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, N) : nullptr; // every expert, every token
                ggml_tensor *  y   = ids ? ggml_mul_mat_id(ctx, w, x, id) : ggml_mul_mat(ctx, w, x);
                ggml_cgraph *  gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                std::vector<uint8_t> wd(ggml_nbytes(w), 0x35);
                for (size_t i = 0; i < wd.size(); i += 3) {
                    wd[i] = uint8_t(rng());
                }
                const size_t block = ggml_row_size(type, 512)*16;
                for (size_t o = 0; o < wd.size(); o += block) {
                    for (int i = 0; i < 16; i++) {
                        const ggml_fp16_t h = ggml_fp32_to_fp16(0.0006f);
                        memcpy(&wd[o + i*sizeof(h)], &h, sizeof(h));
                    }
                }
                std::vector<float> xd(K*N, 0.5f);
                ggml_backend_tensor_set(w, wd.data(), 0, wd.size());
                ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));
                if (id) {
                    std::vector<int32_t> idd(E*N);
                    for (size_t i = 0; i < idd.size(); i++) {
                        idd[i] = int32_t(i % E);
                    }
                    ggml_backend_tensor_set(id, idd.data(), 0, idd.size()*sizeof(int32_t));
                }
                double t[2] = { 0, 0 };
                for (int simd = 0; simd < 2; simd++) {
                    set_simd(simd);
                    ggml_backend_graph_compute(be, gf); // warm up
                    int n = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    do {
                        ggml_backend_graph_compute(be, gf);
                        n++;
                        t[simd] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    } while (t[simd] < 1.0);
                    t[simd] /= n;
                }
                printf("bench %-13s %-10s N %2d threads %d: old %7.1f ms %5.2f GB/s, new %7.1f ms %5.2f GB/s, x%.1f\n",
                       ggml_type_name(type), ids ? "MUL_MAT_ID" : "MUL_MAT", int(N), threads,
                       1e3*t[0], wd.size()/t[0]/1e9, 1e3*t[1], wd.size()/t[1]/1e9, t[0]/t[1]);
                fflush(stdout);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
}

int main(int argc, char ** argv) {
    ggml_backend_t be = ggml_backend_cpu_init();
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        const int threads = argc > 2 ? atoi(argv[2]) : 8;
        ggml_backend_cpu_set_n_threads(be, threads);
        bench(be, threads);
        ggml_backend_free(be);
        return 0;
    }
    int bad = 0;
    for (int simd : { 0, 1 }) {
        set_simd(simd);
        printf("GGML_CPU_AITV_AVX2=%d\n", simd);
        for (int threads : { 1, 3, 7 }) {
            ggml_backend_cpu_set_n_threads(be, threads);
            for (ggml_type type : { GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512 }) {
                for (int64_t K : { 512, 1536 }) {
                    for (int64_t N : { 1, 3, 8, 17, 35 }) {
                        bad += !run(be, type, K, 80, N, false);
                        bad += !run(be, type, K, 80, N, true);
                    }
                    bad += !run(be, type, K, 80, 17, true, 2);
                    bad += !run(be, type, K, 80, 17, true, 5, true);
                }
            }
        }
    }
    for (int threads : { 1, 3 }) {
        ggml_backend_cpu_set_n_threads(be, threads);
        for (ggml_type type : { GGML_TYPE_AIT175V, GGML_TYPE_AIT2V,
                                GGML_TYPE_AIT25V, GGML_TYPE_AIT3V, GGML_TYPE_AIT35V,
                                GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2, GGML_TYPE_AIT25V2 }) {
            for (int64_t K : { 256, 512, 1536 }) {
                for (int64_t N : { 1, 7 }) {
                    bad += !run(be, type, K, 48, N, false);
                    bad += !run(be, type, K, 48, N, true);
                }
            }
        }
    }
    printf("%d failed\n", bad);
    ggml_backend_free(be);
    return bad ? 1 : 0;
}
