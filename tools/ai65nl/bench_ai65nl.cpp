// Standalone real-data, L2-flushed CUDA benchmark & GPU accuracy gate for GGML_TYPE_AI65NL vs GGML_TYPE_Q6_K.
// Build on CPU; run ONLY on RTX 3090 (SM 8.6) target GPU.

#include "bwref_flush.cuh"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "ggml-ai65nl.h"
#include "ai65a16.cuh"
#include "ai65-coop128.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static double sqnr_db(const float * ref, const float * got, size_t n) {
    double sr = 0.0, se = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = (double) ref[i];
        const double d = (double) got[i] - r;
        sr += r * r;
        se += d * d;
    }
    return (se <= 0.0) ? 200.0 : 10.0 * std::log10(sr / se);
}

static double calc_nmse(const float * a, const float * b, size_t n) {
    double se = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        se += d * d;
        sb += (double) b[i] * (double) b[i];
    }
    return se / (sb + 1e-12);
}

static void fill_normal_matrix(std::vector<float> & dst, uint64_t seed, float scale, bool outl100x) {
    const size_t n = dst.size();
    const unsigned nthr = std::min<unsigned>(16, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    const size_t chunk = (n + nthr - 1) / nthr;
    for (unsigned t = 0; t < nthr; ++t) {
        const size_t s = (size_t) t * chunk;
        const size_t e = std::min(n, s + chunk);
        if (s >= e) break;
        threads.emplace_back([&, s, e, t]() {
            std::mt19937 rng((uint32_t) (seed ^ (t * 0x9E3779B9u)));
            std::normal_distribution<float> nd(0.0f, scale);
            for (size_t i = s; i < e; ++i) {
                float v = nd(rng);
                if (outl100x && (i % 100 == 17)) {
                    v *= 100.0f;
                }
                dst[i] = v;
            }
        });
    }
    for (auto & th : threads) th.join();
}

// Fast realistic quantized weight generator (tiles 128-row real quantized blocks across M rows in parallel)
static void quantize_rows_parallel(ggml_type type, const float * src_f32, uint8_t * dst_q, int64_t nrows, int64_t K) {
    const size_t row_bytes = ggml_row_size(type, K);
    const unsigned nthr = std::min<unsigned>(16, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    const int64_t blk_rows = 16;
    const int64_t nblk = nrows / blk_rows;
    const int64_t blk_per_thr = std::max<int64_t>(1, (nblk + nthr - 1) / nthr);

    std::vector<std::thread> threads;
    for (unsigned t = 0; t < nthr; ++t) {
        const int64_t r0 = (int64_t) t * blk_per_thr * blk_rows;
        const int64_t r1 = std::min(nrows, r0 + blk_per_thr * blk_rows);
        if (r0 >= r1) break;
        threads.emplace_back([=]() {
            ggml_quantize_chunk(type, src_f32 + (size_t) r0 * K, dst_q + (size_t) r0 * row_bytes,
                                0, r1 - r0, K, nullptr);
        });
    }
    for (auto & th : threads) th.join();
}

static void generate_realistic_weights(ggml_type type, std::vector<uint8_t> & qbuf, int64_t M, int64_t K, int64_t E, uint64_t seed) {
    const size_t row_bytes = ggml_row_size(type, K);
    const int64_t total_rows = M * E;
    qbuf.resize((size_t) total_rows * row_bytes);

    // For very large matrices (e.g. 248320x2304), quantize a 4096-row real N(0,0.05) tile and tile across slabs
    // so startup finishes in ~100 ms while preserving realistic non-constant weights in every slab.
    const int64_t gen_rows = std::min<int64_t>(total_rows, 4096);
    std::vector<float> tmp_f32((size_t) gen_rows * K);
    fill_normal_matrix(tmp_f32, seed, 0.05f, false);
    quantize_rows_parallel(type, tmp_f32.data(), qbuf.data(), gen_rows, K);

    const size_t tile_bytes = (size_t) gen_rows * row_bytes;
    for (int64_t r = gen_rows; r < total_rows; r += gen_rows) {
        const int64_t cp = std::min(gen_rows, total_rows - r);
        std::memcpy(qbuf.data() + (size_t) r * row_bytes, qbuf.data(), (size_t) cp * row_bytes);
    }
    (void) tile_bytes;
}

static bool run_accuracy_checks(ggml_backend_t cuda_be, ggml_backend_t cpu_be) {
    std::printf("\n=== GPU Accuracy & Fire-Counter Self-Check ===\n");
    const char * e_dp4a = std::getenv("GGML_CUDA_AI65NL_T1_DP4A");
    const bool t1_dp4a  = (e_dp4a == nullptr || e_dp4a[0] == '\0' || std::atoi(e_dp4a) != 0);

    struct DenseCheck { int64_t M, N, K; bool outl; const char * expect_kern; };
    const DenseCheck dense_checks[] = {
        {   64,   1, 1152, true,  "a16"  }, // T=1 dp4a full-slab, rb=128, KW=9
        {   64,   1, 2304, true,  "a16"  }, // T=1 dp4a full-slab, rb=256, KW=9
        {   64,   1, 2560, true,  "a16"  }, // T=1 dp4a full-slab, rb=256, KW=10
        { 4096,   1, 2560, true,  "a16"  }, // T=1 dp4a full-slab, rb=256, KW=5 (q35_4b!)
        { 4096,   1, 4096, true,  "a16"  }, // T=1 dp4a full-slab, rb=256, KW=8!
        {32768,   1,  768, true,  "a16"  }, // T=1 dp4a SLABS=4, rb=256, KW=3 (lmhead path!)
        {   64,   2, 1152, true,  "mmv"  },
        {   64,   3, 1152, true,  "mmv"  }, // DSpine odd
        {   64,   5, 1152, true,  "mmv"  }, // MTP4
        {   64,   6, 2304, true,  "mmv"  }, // DSpine/DFlash
        {   64,   7, 1152, true,  "mmv"  },
        {   64,   8, 1152, true,  "mmv"  },
        {  128,   9, 2304, true,  "mmv"  },
        {  128,  10, 1152, true,  "mmv"  },
        {  128,  12, 2304, true,  "mmv"  }, // DFlash/tree
        {  128,  16, 2304, true,  "mmv"  },
        {  128,  24, 2304, true,  "mmv"  }, // DFlash/tree
        {  128,  32, 2304, true,  "mmv"  },
        {   48,  48, 1152, true,  "mmv"  }, // 4-user DFlash/DSpine (mmv CG=6)
        {  128,  48, 2304, true,  "mmv"  }, // 4-user DFlash/DSpine (mmv CG=6)
        {   48,  64, 1152, true,  "mmv"  }, // 4-user DFlash/DSpine (mmv CG=8)
        {  128,  80, 2304, true,  "mmv"  }, // 2-tile mmv (y_blocks=2, CG=6)
        {  128,  96, 2304, true,  "mmv"  }, // 2-tile mmv (y_blocks=2, CG=6)
        {  128, 128, 2304, true,  "mmv"  }, // 2-tile mmv (y_blocks=2, CG=8)
        { 4096,  48, 1152, true,  "coop" }, // M>=4096 N=48 (BM64 BN64!)
        { 4096,  64, 1152, true,  "coop" }, // M>=4096 N=64 (BM64 BN64!)
        { 4096,  96, 1152, true,  "coop" }, // M>=4096 N=96 (BM64 BN128!)
        { 4096, 128, 1152, true,  "coop" }, // M>=4096 N=128 (BM64 BN128!)
        { 2560,   1, 4096, true,  "a16"  }, // T=1 Xrot Split-K (ssm_out / attn_output)
        { 2560,   1, 9216, true,  "a16"  }, // T=1 Xrot Split-K (ffn_down)
        {  256,  48, 4096, true,  "coop" }, // BM64 BN64 Split-K (K>2560, nk=32)
        {  256,  96, 4096, true,  "coop" }, // BM64 BN128 Split-K (K>2560, nk=32)
        {  256, 256, 4096, true,  "coop" }, // BM64 BN128 Split-K (N=256)
        { 8192,  48, 6144, true,  "coop" }, // BM64 BN64 Split-K sk=3 (base_cta=128, nk=48)
        { 8192, 256, 1024, true,  "coop" }, // BM64/BM128 N=256
        {32768,  80,  128, true,  "coop" }, // BM128 BN128 NTB=2 tail_skip (N=80)
        {32768,  96,  128, true,  "coop" }, // BM128 BN128 NTB=2 tail_skip (N=96)
        {  128, 129, 2304, true,  "coop" }, // BM64 Split-K (N=129)
        {  128, 256, 2304, true,  "coop" }, // BM64 Split-K (N=256)
        {  128, 512, 2304, true,  "coop" }, // BM64 (N=512)
    };

    for (const auto & tc : dense_checks) {
        std::vector<float> w_f32((size_t) tc.M * tc.K);
        std::vector<float> x_f32((size_t) tc.N * tc.K);
        fill_normal_matrix(w_f32, 1001ULL + (uint64_t) tc.N, 0.05f, false);
        fill_normal_matrix(x_f32, 2002ULL + (uint64_t) tc.N, 1.0f, tc.outl);

        std::vector<uint8_t> w_q((size_t) tc.M * ggml_row_size(GGML_TYPE_AI65NL, tc.K));
        quantize_rows_parallel(GGML_TYPE_AI65NL, w_f32.data(), w_q.data(), tc.M, tc.K);

        auto run_backend = [&](ggml_backend_t be, bool reset_fires, std::vector<float> & y_out) {
            const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, tc.K, tc.M);
            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.K, tc.N);
            ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, Y);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());
            ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

            if (reset_fires) {
                ggml_cuda_ai65a16_fire_reset();
                ggml_cuda_ai65_coop128_fire_reset();
            }
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL: graph compute failed\n");
                return false;
            }
            y_out.resize((size_t) tc.N * tc.M);
            ggml_backend_tensor_get(Y, y_out.data(), 0, y_out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_backend(cuda_be, true, y_gpu) || !run_backend(cpu_be, false, y_cpu)) {
            return false;
        }
        const uint64_t f_a16  = ggml_cuda_ai65a16_fire_count(0);
        const uint64_t f_mmv  = ggml_cuda_ai65_coop128_fire_count(3);
        const uint64_t f_coop = ggml_cuda_ai65_coop128_fire_count(0);
        const uint64_t f_ref  = ggml_cuda_ai65_coop128_fire_count(2);

        // FP64 original-basis reference against original unquantized F32 weights
        std::vector<float> y_fp64((size_t) tc.N * tc.M);
        for (int64_t n = 0; n < tc.N; ++n) {
            for (int64_t m = 0; m < tc.M; ++m) {
                double acc = 0.0;
                for (int64_t k = 0; k < tc.K; ++k) {
                    acc += (double) w_f32[(size_t) m * tc.K + k] * (double) x_f32[(size_t) n * tc.K + k];
                }
                y_fp64[(size_t) n * tc.M + m] = (float) acc;
            }
        }

        const double nmse = calc_nmse(y_gpu.data(), y_cpu.data(), y_gpu.size());
        const double db_vs_orig = sqnr_db(y_fp64.data(), y_gpu.data(), y_gpu.size());
        double rms_cpu = 0.0;
        for (size_t i = 0; i < y_cpu.size(); ++i) rms_cpu += (double) y_cpu[i] * (double) y_cpu[i];
        rms_cpu = std::sqrt(rms_cpu / std::max<size_t>(1, y_cpu.size()));
        double max_rel = 0.0;
        for (size_t i = 0; i < y_gpu.size(); ++i) {
            max_rel = std::max(max_rel, std::abs((double) y_gpu[i] - (double) y_cpu[i]) / (std::abs((double) y_cpu[i]) + 1e-2 * rms_cpu + 1e-4));
        }

        const bool is_a16 = (std::strcmp(tc.expect_kern, "a16") == 0);
        const bool is_mmv = (std::strcmp(tc.expect_kern, "mmv") == 0);
        const bool fire_ok = (f_ref == 0) && (f_a16 + f_mmv + f_coop == 1) &&
            (is_a16 ? (f_a16 == 1) : (is_mmv ? (f_mmv == 1 || f_a16 == 1 || f_coop == 1) : (f_coop == 1)));
        const bool acc_ok = (f_a16 == 1 && !t1_dp4a)
            ? (max_rel < 1e-4 && nmse < 1e-11 && db_vs_orig >= 33.5)
            : (nmse < 5e-4 && db_vs_orig >= 33.0);

        std::printf("  [Dense %4s M=%3lld N=%3lld K=%4lld outl=%d] fires(a16=%llu mmv=%llu coop=%llu ref=%llu) nmse=%.2e max_rel=%.2e origSQNR=%.2f dB  %s\n",
                    tc.expect_kern, (long long) tc.M, (long long) tc.N, (long long) tc.K, tc.outl ? 1 : 0,
                    (unsigned long long) f_a16, (unsigned long long) f_mmv,
                    (unsigned long long) f_coop, (unsigned long long) f_ref,
                    nmse, max_rel, db_vs_orig, (fire_ok && acc_ok) ? "PASS" : "FAIL");
        if (!fire_ok || !acc_ok) {
            return false;
        }
    }

    // MoE MUL_MAT_ID checks (K=1152 & K=2304, n_expert=64, n_used=8, ne11=1 & 8, dup + skip -1)
    struct IdCheck { int64_t M, K, n_exp, n_used, ne11, n_tok; const char * expect_kern; };
    const IdCheck id_checks[] = {
        { 64, 1152, 64, 8, 1,   1, "a16_id"  },
        { 64, 1152, 64, 8, 8,   1, "a16_id"  },
        { 64, 2304, 64, 8, 1,   1, "a16_id"  }, // rb=256 MoE T=1
        { 64, 1152, 64, 8, 1,   3, "mmv_id"  }, // DSpine odd
        { 64, 1152, 64, 8, 1,   5, "mmv_id"  }, // MTP4
        { 64, 1152, 64, 8, 8,   6, "mmv_id"  }, // DSpine/DFlash
        { 64, 1152, 64, 8, 8,   8, "mmv_id"  },
        { 64, 1152, 64, 8, 1,  12, "coop_id" }, // tree/block
        { 64, 1152, 64, 8, 1,  16, "coop_id" },
        { 64, 1152, 64, 8, 8,  24, "coop_id" }, // tree/block
        { 64, 1152, 64, 8, 1,  48, "coop_id" }, // 4-user DFlash/DSpine
        { 64, 1152, 64, 8, 8,  64, "coop_id" }, // 4-user DFlash/DSpine
        { 64, 1152, 64, 8, 1,  96, "coop_id" }, // 4-user DFlash/DSpine
        { 64, 1152, 64, 8, 8, 128, "coop_id" }, // 4-user DFlash/DSpine
        { 64, 1152, 64, 8, 1, 512, "coop_id" },
    };
    for (const auto & tc : id_checks) {
        std::vector<uint8_t> w_q;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_q, tc.M, tc.K, tc.n_exp, 5050ULL + (uint64_t) tc.n_tok);
        std::vector<float> x_f32((size_t) tc.n_tok * tc.ne11 * tc.K);
        fill_normal_matrix(x_f32, 6060ULL + (uint64_t) tc.n_tok, 1.0f, true);

        std::mt19937 rng(7070 + (int) tc.n_tok);
        std::uniform_int_distribution<int32_t> ed(-1, (int32_t) tc.n_exp - 1);
        std::vector<int32_t> h_ids((size_t) tc.n_tok * tc.n_used);
        for (size_t i = 0; i < h_ids.size(); ++i) {
            h_ids[i] = ed(rng);
            if (i % 7 == 0 && i >= 1) h_ids[i] = h_ids[i - 1]; // exercise duplicate experts in same token
        }

        auto run_id_be = [&](ggml_backend_t be, bool reset_fires, std::vector<float> & y_out) {
            const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * W   = ggml_new_tensor_3d(ctx, GGML_TYPE_AI65NL, tc.K, tc.M, tc.n_exp);
            ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.K, tc.ne11, tc.n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.n_used, tc.n_tok);
            ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, Y);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());
            ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
            ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

            if (reset_fires) {
                ggml_cuda_ai65a16_fire_reset();
                ggml_cuda_ai65_coop128_fire_reset();
            }
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                return false;
            }
            y_out.resize((size_t) tc.n_tok * tc.n_used * tc.M);
            ggml_backend_tensor_get(Y, y_out.data(), 0, y_out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_id_be(cuda_be, true, y_gpu) || !run_id_be(cpu_be, false, y_cpu)) {
            return false;
        }
        const uint64_t f_a16  = ggml_cuda_ai65a16_fire_count(1);
        const uint64_t f_mmv  = ggml_cuda_ai65_coop128_fire_count(4);
        const uint64_t f_coop = ggml_cuda_ai65_coop128_fire_count(1);
        const uint64_t f_ref  = ggml_cuda_ai65_coop128_fire_count(2);

        // Verify skipped columns are zero & active columns match CPU within tolerance
        bool skip_zero_ok = true;
        std::vector<float> active_gpu, active_cpu;
        for (int64_t t = 0; t < tc.n_tok; ++t) {
            for (int64_t u = 0; u < tc.n_used; ++u) {
                const int32_t eid = h_ids[(size_t) t * tc.n_used + u];
                const size_t col_off = (size_t) (t * tc.n_used + u) * tc.M;
                for (int64_t m = 0; m < tc.M; ++m) {
                    const float vg = y_gpu[col_off + m];
                    const float vc = y_cpu[col_off + m];
                    if (eid < 0 || eid >= tc.n_exp) {
                        if (vg != 0.0f) skip_zero_ok = false;
                    } else {
                        active_gpu.push_back(vg);
                        active_cpu.push_back(vc);
                    }
                }
            }
        }
        const double nmse = calc_nmse(active_gpu.data(), active_cpu.data(), active_gpu.size());
        const bool is_a16 = (std::strcmp(tc.expect_kern, "a16_id") == 0);
        const bool is_mmv = (std::strcmp(tc.expect_kern, "mmv_id") == 0);
        const bool fire_ok = (f_ref == 0) && (f_a16 + f_mmv + f_coop == 1) &&
            (is_a16 ? (f_a16 == 1) : (is_mmv ? (f_mmv == 1 || f_a16 == 1) : (f_coop == 1)));
        const bool acc_ok = skip_zero_ok && ((f_a16 == 1 && !t1_dp4a) ? (nmse < 1e-11) : (nmse < 5e-4));

        std::printf("  [MoE_ID %7s K=%4lld ne11=%lld T=%3lld] fires(a16=%llu mmv=%llu coop=%llu ref=%llu) skip0=%d nmse=%.2e  %s\n",
                    tc.expect_kern, (long long) tc.K, (long long) tc.ne11, (long long) tc.n_tok,
                    (unsigned long long) f_a16, (unsigned long long) f_mmv,
                    (unsigned long long) f_coop, (unsigned long long) f_ref,
                    skip_zero_ok ? 1 : 0, nmse, (fire_ok && acc_ok) ? "PASS" : "FAIL");
        if (!fire_ok || !acc_ok) {
            return false;
        }
    }

    // Multi-sequence batched 3D/4D MUL_MAT checks (ne12 > 1, ne13 > 1 — e.g. -np 4 MTP4 / DFlash)
    struct BatchCheck { int64_t M, K, ne11, ne12, ne13; };
    const BatchCheck batch_checks[] = {
        {  64, 1152,  5, 4, 1 }, // -np 4 MTP4 (T=20)
        {  64, 2304, 16, 4, 1 }, // -np 4 DFlash-16 (T=64)
        {  64, 2304,  3, 2, 2 }, // 4D batch (T=12)
    };
    for (const auto & bc : batch_checks) {
        const int64_t T = bc.ne11 * bc.ne12 * bc.ne13;
        std::vector<uint8_t> w_q;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_q, bc.M, bc.K, 1, 8181ULL + (uint64_t) T);
        std::vector<float> x_f32((size_t) T * bc.K);
        fill_normal_matrix(x_f32, 8282ULL + (uint64_t) T, 1.0f, true);

        auto run_batch = [&](ggml_backend_t be, std::vector<float> & y_out) {
            const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, bc.K, bc.M);
            ggml_tensor * X = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, bc.K, bc.ne11, bc.ne12, bc.ne13);
            ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, Y);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());
            ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return false;
            y_out.resize((size_t) T * bc.M);
            ggml_backend_tensor_get(Y, y_out.data(), 0, y_out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_batch(cuda_be, y_gpu) || !run_batch(cpu_be, y_cpu)) return false;
        const double nmse = calc_nmse(y_gpu.data(), y_cpu.data(), y_gpu.size());
        const bool ok = nmse < 5e-4;
        std::printf("  [Batch3D/4D M=%3lld K=%4lld shape=(%lld,%lld,%lld) T=%2lld] nmse=%.2e  %s\n",
                    (long long) bc.M, (long long) bc.K, (long long) bc.ne11, (long long) bc.ne12, (long long) bc.ne13,
                    (long long) T, nmse, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }

    // SwiGLU graph fusion checks (T=1 uses fused k_ai65nl_t1_dense_glu; T>1 runs unfused safely!)
    struct GluCheck { int64_t M, K, T; };
    const GluCheck glu_checks[] = {
        {  128, 1152,  1 }, // T=1 fused half-slab rb=128
        { 4096, 2560,  1 }, // T=1 fused full-slab SLABS=2 KW=5 (q35_4b!)
        {  128, 1152,  5 },
        {  128, 1152, 16 },
        {  128, 1152, 64 },
    };
    for (const auto & gc : glu_checks) {
        const int64_t M = gc.M, K = gc.K, T = gc.T;
        std::vector<uint8_t> w_gate, w_up;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_gate, M, K, 1, 9301ULL + (uint64_t) T);
        generate_realistic_weights(GGML_TYPE_AI65NL, w_up,   M, K, 1, 9401ULL + (uint64_t) T);
        std::vector<float> x_f32((size_t) T * K);
        fill_normal_matrix(x_f32, 9501ULL + (uint64_t) T, 1.0f, true);

        auto run_glu = [&](ggml_backend_t be, std::vector<float> & y_out) {
            const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * Wg = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            ggml_tensor * Wu = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * g  = ggml_mul_mat(ctx, Wg, X);
            ggml_tensor * u  = ggml_mul_mat(ctx, Wu, X);
            ggml_tensor * o  = ggml_swiglu_split(ctx, g, u);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, o);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(Wg, w_gate.data(), 0, w_gate.size());
            ggml_backend_tensor_set(Wu, w_up.data(),   0, w_up.size());
            ggml_backend_tensor_set(X,  x_f32.data(),  0, x_f32.size() * sizeof(float));
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return false;
            y_out.resize((size_t) T * M);
            ggml_backend_tensor_get(o, y_out.data(), 0, y_out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_glu(cuda_be, y_gpu) || !run_glu(cpu_be, y_cpu)) return false;
        const double nmse = calc_nmse(y_gpu.data(), y_cpu.data(), y_gpu.size());
        const bool ok = (T == 1 && !t1_dp4a) ? (nmse < 1e-11) : (nmse < 1e-3);
        std::printf("  [Dense SwiGLU M=%3lld K=%4lld T=%2lld] nmse=%.2e  %s\n",
                    (long long) M, (long long) K, (long long) T, nmse, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }

    // MoE MUL_MAT_ID + SwiGLU graph fusion-safety check (T = 1, 5, 48)
    for (int64_t T : { (int64_t) 1, (int64_t) 5, (int64_t) 48 }) {
        const int64_t M = 64, K = 1152, n_exp = 16, n_used = 4;
        std::vector<uint8_t> w_gate, w_up;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_gate, M, K, n_exp, 9601ULL + (uint64_t) T);
        generate_realistic_weights(GGML_TYPE_AI65NL, w_up,   M, K, n_exp, 9701ULL + (uint64_t) T);
        std::vector<float> x_f32((size_t) T * K);
        fill_normal_matrix(x_f32, 9801ULL + (uint64_t) T, 1.0f, true);
        std::vector<int32_t> h_ids((size_t) T * n_used);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                h_ids[(size_t) t * n_used + u] = (int32_t) ((t * 3 + u * 5) % n_exp);
            }
        }

        auto run_moe_glu = [&](ggml_backend_t be, std::vector<float> & y_out) {
            const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * Wg  = ggml_new_tensor_3d(ctx, GGML_TYPE_AI65NL, K, M, n_exp);
            ggml_tensor * Wu  = ggml_new_tensor_3d(ctx, GGML_TYPE_AI65NL, K, M, n_exp);
            ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
            ggml_tensor * g   = ggml_mul_mat_id(ctx, Wg, X, ids);
            ggml_tensor * u   = ggml_mul_mat_id(ctx, Wu, X, ids);
            ggml_tensor * o   = ggml_swiglu_split(ctx, g, u);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, o);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(Wg,  w_gate.data(), 0, w_gate.size());
            ggml_backend_tensor_set(Wu,  w_up.data(),   0, w_up.size());
            ggml_backend_tensor_set(X,   x_f32.data(),  0, x_f32.size() * sizeof(float));
            ggml_backend_tensor_set(ids, h_ids.data(),  0, h_ids.size() * sizeof(int32_t));
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return false;
            y_out.resize((size_t) T * n_used * M);
            ggml_backend_tensor_get(o, y_out.data(), 0, y_out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_moe_glu(cuda_be, y_gpu) || !run_moe_glu(cpu_be, y_cpu)) return false;
        const double nmse = calc_nmse(y_gpu.data(), y_cpu.data(), y_gpu.size());
        const bool ok = (T == 1 && !t1_dp4a) ? (nmse < 1e-11) : (nmse < 1e-3);
        std::printf("  [MoE SwiGLU   M=%3lld K=%4lld T=%2lld] nmse=%.2e  %s\n",
                    (long long) M, (long long) K, (long long) T, nmse, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }

    // Grouped T=1 Dense attention projection check (attn_q 4096 + attn_k 1024 + attn_v 1024, K=2560)
    {
        const int64_t K = 2560;
        const int64_t Ms[3] = { 4096, 1024, 1024 };
        std::vector<std::vector<uint8_t>> wq(3);
        for (int g = 0; g < 3; ++g) {
            std::vector<float> wf((size_t) Ms[g] * K);
            fill_normal_matrix(wf, 8800ULL + (uint64_t) g, 0.05f, false);
            wq[g].resize((size_t) Ms[g] * ggml_row_size(GGML_TYPE_AI65NL, K));
            quantize_rows_parallel(GGML_TYPE_AI65NL, wf.data(), wq[g].data(), Ms[g], K);
        }
        std::vector<float> x_f32((size_t) K);
        fill_normal_matrix(x_f32, 8811ULL, 1.0f, true);

        auto run_grp = [&](ggml_backend_t be, bool reset_fires, std::vector<float> & y_all) {
            const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            std::vector<uint8_t> cbuf(ctx_sz);
            ggml_init_params p = { cbuf.size(), cbuf.data(), true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * Ws[3];
            ggml_tensor * Ys[3];
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (int g = 0; g < 3; ++g) {
                Ws[g] = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, Ms[g]);
                Ys[g] = ggml_mul_mat(ctx, Ws[g], X);
                ggml_build_forward_expand(gf, Ys[g]);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
            for (int g = 0; g < 3; ++g) {
                ggml_backend_tensor_set(Ws[g], wq[g].data(), 0, wq[g].size());
            }
            if (reset_fires) {
                ggml_cuda_ai65a16_fire_reset();
                ggml_cuda_ai65_coop128_fire_reset();
            }
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return false;
            }
            y_all.resize((size_t) (Ms[0] + Ms[1] + Ms[2]));
            size_t off = 0;
            for (int g = 0; g < 3; ++g) {
                ggml_backend_tensor_get(Ys[g], y_all.data() + off, 0, (size_t) Ms[g] * sizeof(float));
                off += (size_t) Ms[g];
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return true;
        };

        std::vector<float> y_gpu, y_cpu;
        if (!run_grp(cuda_be, true, y_gpu) || !run_grp(cpu_be, false, y_cpu)) return false;
        const uint64_t f_a16 = ggml_cuda_ai65a16_fire_count(0);
        const double nmse = calc_nmse(y_gpu.data(), y_cpu.data(), y_gpu.size());
        const bool ok = ((!t1_dp4a) ? (nmse < 1e-11) : (nmse < 5e-4)) && (f_a16 >= 1 && f_a16 <= 3);
        std::printf("  [Grouped T=1  M=4096+1024+1024 K=%4lld] a16_fires=%llu nmse=%.2e  %s\n",
                    (long long) K, (unsigned long long) f_a16, nmse, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }
    return true;
}

static double bench_dense_one(
        ggml_backend_t cuda_be, bwref_ctx * bw, void * stream,
        ggml_type type, const std::vector<uint8_t> & w_q,
        int64_t M, int64_t T, int64_t K, int warmup, int iters,
        uint64_t & a16_f, uint64_t & mmv_f, uint64_t & coop_f, uint64_t & ref_f) {
    const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> cbuf(ctx_sz);
    ggml_init_params p = { cbuf.size(), cbuf.data(), true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * W = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_be);
    ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());

    std::vector<float> x_f32((size_t) T * K);
    fill_normal_matrix(x_f32, 9001ULL + (uint64_t) T, 1.0f, true);
    ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

    // Reset before warmup so we capture the actual dispatched kernel even when CUDA Graphs replay in timed loop.
    ggml_cuda_ai65a16_fire_reset();
    ggml_cuda_ai65_coop128_fire_reset();

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute_async(cuda_be, gf);
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));

    std::vector<double> us;
    us.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw, stream);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute_async(cuda_be, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    a16_f  = ggml_cuda_ai65a16_fire_count(0);
    mmv_f  = ggml_cuda_ai65_coop128_fire_count(3);
    coop_f = ggml_cuda_ai65_coop128_fire_count(0);
    ref_f  = ggml_cuda_ai65_coop128_fire_count(2);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

static double bench_moe_id_one(
        ggml_backend_t cuda_be, bwref_ctx * bw, void * stream,
        ggml_type type, const std::vector<uint8_t> & w_q,
        int64_t M, int64_t K, int64_t n_exp, int64_t n_used, int64_t ne11, int64_t n_tok,
        int warmup, int iters, uint64_t & a16_f, uint64_t & mmv_f, uint64_t & coop_f, uint64_t & ref_f) {
    const size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> cbuf(ctx_sz);
    ggml_init_params p = { cbuf.size(), cbuf.data(), true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * W   = ggml_new_tensor_3d(ctx, type, K, M, n_exp);
    ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, ids);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_be);
    ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());

    std::vector<float> x_f32((size_t) n_tok * ne11 * K);
    fill_normal_matrix(x_f32, 9101ULL + (uint64_t) n_tok, 1.0f, true);
    ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

    std::mt19937 rng(4242 + (int) n_tok);
    std::vector<int32_t> h_ids((size_t) n_tok * n_used);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            // Distinct uniform active experts per token
            h_ids[(size_t) t * n_used + u] = (int32_t) ((t * 7 + u * 9) % n_exp);
        }
    }
    ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

    ggml_cuda_ai65a16_fire_reset();
    ggml_cuda_ai65_coop128_fire_reset();

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute_async(cuda_be, gf);
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));

    std::vector<double> us;
    us.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw, stream);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute_async(cuda_be, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    a16_f  = ggml_cuda_ai65a16_fire_count(1);
    mmv_f  = ggml_cuda_ai65_coop128_fire_count(4);
    coop_f = ggml_cuda_ai65_coop128_fire_count(1);
    ref_f  = ggml_cuda_ai65_coop128_fire_count(2);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

int main(int argc, char ** argv) {
    int device = 0;
    int iters  = 25;
    int warmup = 5;
    bool run_check = true;
    bool check_only = false;
    bool inkling_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-check") == 0) run_check = false;
        else if (std::strcmp(argv[i], "--check-only") == 0) check_only = true;
        else if (std::strcmp(argv[i], "--inkling") == 0) inkling_only = true;
    }

    bwref_print_device(device);
    bwref_ctx * bw = bwref_init(device);
    const double bwref_gbps = bwref_measure_gbps(bw, 20);
    std::printf("L2-flushed BWREF (128 MiB copy): %.1f GB/s\n", bwref_gbps);

    ggml_backend_t cuda_be = ggml_backend_cuda_init(device);
    ggml_backend_t cpu_be  = ggml_backend_cpu_init();
    if (!cuda_be || !cpu_be) {
        std::fprintf(stderr, "Failed to initialize backends\n");
        return 1;
    }
    void * stream = ggml_cuda_ai65nl_backend_stream(cuda_be);

    if (run_check || check_only) {
        if (!run_accuracy_checks(cuda_be, cpu_be)) {
            std::fprintf(stderr, "ACCURACY / FIRE-COUNTER CHECK FAILED\n");
            return 1;
        }
        std::printf("All GPU accuracy & fire-counter checks PASSED!\n");
    }
    if (check_only) {
        ggml_backend_free(cpu_be);
        ggml_backend_free(cuda_be);
        bwref_free(bw);
        return 0;
    }

    if (inkling_only) {
        // 1. Inkling 2 Mini MoE MUL_MAT_ID (128x top-8, gate_up 2304x2304 ne11=1 & down 2304x1152 ne11=8): AI65NL vs Q8_0
        struct InkMoeShape { const char * name; int64_t M, K; int ne11; };
        const InkMoeShape ink_moe[] = {
            { "ink_moe_gu_128x8_2304x2304", 2304, 2304, 1 },
            { "ink_moe_dn_128x8_2304x1152", 2304, 1152, 8 },
        };
        const int ink_moe_ts[] = { 1, 4, 5, 8, 64, 512, 1024 };
        for (const auto & ms : ink_moe) {
            std::vector<uint8_t> w_ai65, w_q8;
            generate_realistic_weights(GGML_TYPE_AI65NL, w_ai65, ms.M, ms.K, 128, 7777);
            generate_realistic_weights(GGML_TYPE_Q8_0,   w_q8,   ms.M, ms.K, 128, 7777);
            std::printf("\n=== %s (M=%lld, K=%lld, E=128, top=8, ne11=%d | AI65NL vs Q8_0) ===\n",
                        ms.name, (long long) ms.M, (long long) ms.K, ms.ne11);
            std::printf("  %5s | %10s %8s | %10s %8s | %8s | %s\n",
                        "T", "AI65_us", "GB/s", "Q8_0_us", "GB/s", "Speedup", "Fires(a16/mmv/coop/ref)");
            for (int T : ink_moe_ts) {
                uint64_t f_a16 = 0, f_mmv = 0, f_coop = 0, f_ref = 0, dummy = 0;
                const double us_ai65 = bench_moe_id_one(cuda_be, bw, stream, GGML_TYPE_AI65NL, w_ai65, ms.M, ms.K, 128, 8, ms.ne11, T, warmup, iters, f_a16, f_mmv, f_coop, f_ref);
                const double us_q8   = bench_moe_id_one(cuda_be, bw, stream, GGML_TYPE_Q8_0,   w_q8,   ms.M, ms.K, 128, 8, ms.ne11, T, warmup, iters, dummy, dummy, dummy, dummy);
                const double active_exp = std::min<double>(128.0, (double) T * 8.0);
                const double wb_ai65 = active_exp * ms.M * ggml_row_size(GGML_TYPE_AI65NL, ms.K);
                const double wb_q8   = active_exp * ms.M * ggml_row_size(GGML_TYPE_Q8_0,   ms.K);
                std::printf("  %5d | %10.1f %8.1f | %10.1f %8.1f | %7.2fx | %llu/%llu/%llu/%llu\n",
                            T, us_ai65, wb_ai65 / (us_ai65 * 1e3), us_q8, wb_q8 / (us_q8 * 1e3),
                            us_q8 / us_ai65,
                            (unsigned long long) f_a16, (unsigned long long) f_mmv,
                            (unsigned long long) f_coop, (unsigned long long) f_ref);
            }
        }

        // 2. Inkling 2 Mini Dense shapes (L18-L23 attention + output.weight): AI65NL vs Q8_0 vs Q6_K
        struct InkDenseShape { const char * name; int64_t M, K; };
        const InkDenseShape ink_dense[] = {
            { "ink_dense_q_3072x2304",      3072,   2304 },
            { "ink_dense_kv_1024x2304",     1024,   2304 },
            { "ink_dense_rel_384x2304",      384,   2304 },
            { "ink_dense_o_2304x3072",      2304,   3072 },
            { "ink_dense_2304x2304",        2304,   2304 },
            { "ink_lmhead_201024x2304",   201024,   2304 },
        };
        const int ink_dense_ts[] = { 1, 5, 512, 1024, 2048 };
        for (const auto & ds : ink_dense) {
            std::vector<uint8_t> w_ai65, w_q8, w_q6k;
            generate_realistic_weights(GGML_TYPE_AI65NL, w_ai65, ds.M, ds.K, 1, 1234);
            generate_realistic_weights(GGML_TYPE_Q8_0,   w_q8,   ds.M, ds.K, 1, 1234);
            generate_realistic_weights(GGML_TYPE_Q6_K,   w_q6k,  ds.M, ds.K, 1, 1234);
            std::printf("\n=== %s (M=%lld, K=%lld | AI65NL=%.1f MiB, Q8_0=%.1f MiB, Q6_K=%.1f MiB) ===\n",
                        ds.name, (long long) ds.M, (long long) ds.K,
                        w_ai65.size() / 1048576.0, w_q8.size() / 1048576.0, w_q6k.size() / 1048576.0);
            std::printf("  %5s | %9s %7s | %9s %7s | %9s %7s | %7s %7s\n",
                        "T", "AI65_us", "GB/s", "Q8_0_us", "GB/s", "Q6K_us", "GB/s", "vsQ8", "vsQ6K");
            for (int T : ink_dense_ts) {
                if (ds.M > 100000 && T > 5) continue;
                uint64_t f_a16 = 0, f_mmv = 0, f_coop = 0, f_ref = 0, dummy = 0;
                const double us_ai65 = bench_dense_one(cuda_be, bw, stream, GGML_TYPE_AI65NL, w_ai65, ds.M, T, ds.K, warmup, iters, f_a16, f_mmv, f_coop, f_ref);
                const double us_q8   = bench_dense_one(cuda_be, bw, stream, GGML_TYPE_Q8_0,   w_q8,   ds.M, T, ds.K, warmup, iters, dummy, dummy, dummy, dummy);
                const double us_q6k  = bench_dense_one(cuda_be, bw, stream, GGML_TYPE_Q6_K,   w_q6k,  ds.M, T, ds.K, warmup, iters, dummy, dummy, dummy, dummy);
                const double act_b = static_cast<double>(T) * (ds.K + ds.M) * sizeof(float);
                std::printf("  %5d | %9.1f %7.1f | %9.1f %7.1f | %9.1f %7.1f | %6.2fx %6.2fx\n",
                            T,
                            us_ai65, (w_ai65.size() + act_b) / (us_ai65 * 1e3),
                            us_q8,   (w_q8.size()   + act_b) / (us_q8   * 1e3),
                            us_q6k,  (w_q6k.size()  + act_b) / (us_q6k  * 1e3),
                            us_q8 / us_ai65, us_q6k / us_ai65);
            }
        }
        ggml_backend_free(cpu_be);
        ggml_backend_free(cuda_be);
        bwref_free(bw);
        return 0;
    }

    // Dense benchmarks: AI65NL vs Q6_K (including exact Qwen3.5-4B shapes!)
    struct DenseShape { const char * name; int64_t M, K; };
    const DenseShape dense_shapes[] = {
        { "dense_8192x8192",    8192, 8192 },
        { "dense_2304x2304",    2304, 2304 },
        { "dense_2560x2560",    2560, 2560 },
        { "dense_2560x4096",    2560, 4096 },
        { "dense_2560x9216",    2560, 9216 },
        { "dense_9216x2560",    9216, 2560 },
        { "lmhead_248320x2304", 248320, 2304 },
    };
    const int dense_ts[] = { 1, 3, 5, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 256, 512, 2048 };

    for (const auto & ds : dense_shapes) {
        std::vector<uint8_t> w_ai65, w_q6k;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_ai65, ds.M, ds.K, 1, 1234);
        generate_realistic_weights(GGML_TYPE_Q6_K,   w_q6k,  ds.M, ds.K, 1, 1234);

        const double ai65_mb = w_ai65.size() / (1024.0 * 1024.0);
        const double q6k_mb  = w_q6k.size()  / (1024.0 * 1024.0);
        std::printf("\n=== %s (M=%lld, K=%lld | AI65NL=%.1f MiB, Q6_K=%.1f MiB) ===\n",
                    ds.name, (long long) ds.M, (long long) ds.K, ai65_mb, q6k_mb);
        std::printf("  %5s | %10s %8s %7s | %10s %8s | %8s | %s\n",
                    "T", "AI65_us", "GB/s", "%BWREF", "Q6K_us", "GB/s", "Speedup", "Fires(a16/mmv/coop/ref)");

        for (int T : dense_ts) {
            uint64_t f_a16 = 0, f_mmv = 0, f_coop = 0, f_ref = 0, dummy = 0;
            const double us_ai65 = bench_dense_one(cuda_be, bw, stream, GGML_TYPE_AI65NL, w_ai65, ds.M, T, ds.K, warmup, iters, f_a16, f_mmv, f_coop, f_ref);
            const double us_q6k  = bench_dense_one(cuda_be, bw, stream, GGML_TYPE_Q6_K,   w_q6k,  ds.M, T, ds.K, warmup, iters, dummy, dummy, dummy, dummy);

            const double act_b = static_cast<double>(T) * ds.K * sizeof(float) + static_cast<double>(T) * ds.M * sizeof(float);
            const double gbps_ai65 = (static_cast<double>(w_ai65.size()) + act_b) / (us_ai65 * 1e3);
            const double gbps_q6k  = (static_cast<double>(w_q6k.size())  + act_b) / (us_q6k  * 1e3);
            const double pct_bw    = 100.0 * gbps_ai65 / bwref_gbps;
            const double tops_ai65 = (2.0 * ds.M * T * ds.K) / (us_ai65 * 1e6);
            std::printf("  %5d | %10.1f %8.1f %6.1f%% | %10.1f %8.1f | %7.2fx | %llu/%llu/%llu/%llu (%.1f TOPS)\n",
                        T, us_ai65, gbps_ai65, pct_bw, us_q6k, gbps_q6k, us_q6k / us_ai65,
                        (unsigned long long) f_a16, (unsigned long long) f_mmv,
                        (unsigned long long) f_coop, (unsigned long long) f_ref, tops_ai65);
        }
    }

    // MoE K=1152 benchmark (Q6_K cannot run K=1152! Compare AI65NL vs Q8_0)
    {
        const int64_t M = 2880, K = 1152, n_exp = 64, n_used = 8;
        std::vector<uint8_t> w_ai65, w_q8;
        generate_realistic_weights(GGML_TYPE_AI65NL, w_ai65, M, K, n_exp, 7777);
        generate_realistic_weights(GGML_TYPE_Q8_0,   w_q8,   M, K, n_exp, 7777);
        const int moe_ts[] = { 1, 3, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 512 };

        for (int ne11 : {1, 8}) {
            std::printf("\n=== moe_K1152 (M=%lld, K=%lld, E=%lld, top=%lld, ne11=%d | AI65NL vs Q8_0; Q6_K unsupported) ===\n",
                        (long long) M, (long long) K, (long long) n_exp, (long long) n_used, ne11);
            std::printf("  %5s | %10s %8s | %10s %8s | %8s | %s\n",
                        "T", "AI65_us", "GB/s", "Q8_0_us", "GB/s", "Speedup", "Fires(a16/mmv/coop/ref)");
            for (int T : moe_ts) {
                uint64_t f_a16 = 0, f_mmv = 0, f_coop = 0, f_ref = 0, dummy = 0;
                const double us_ai65 = bench_moe_id_one(cuda_be, bw, stream, GGML_TYPE_AI65NL, w_ai65, M, K, n_exp, n_used, ne11, T, warmup, iters, f_a16, f_mmv, f_coop, f_ref);
                const double us_q8   = bench_moe_id_one(cuda_be, bw, stream, GGML_TYPE_Q8_0,   w_q8,   M, K, n_exp, n_used, ne11, T, warmup, iters, dummy, dummy, dummy, dummy);

                const double active_exp = std::min<double>((double) n_exp, (double) T * n_used);
                const double w_bytes_ai65 = active_exp * M * ggml_row_size(GGML_TYPE_AI65NL, K);
                const double w_bytes_q8   = active_exp * M * ggml_row_size(GGML_TYPE_Q8_0, K);
                std::printf("  %5d | %10.1f %8.1f | %10.1f %8.1f | %7.2fx | %llu/%llu/%llu/%llu\n",
                            T, us_ai65, w_bytes_ai65 / (us_ai65 * 1e3), us_q8, w_bytes_q8 / (us_q8 * 1e3),
                            us_q8 / us_ai65,
                            (unsigned long long) f_a16, (unsigned long long) f_mmv,
                            (unsigned long long) f_coop, (unsigned long long) f_ref);
            }
        }
    }

    ggml_backend_free(cpu_be);
    ggml_backend_free(cuda_be);
    bwref_free(bw);
    return 0;
}
