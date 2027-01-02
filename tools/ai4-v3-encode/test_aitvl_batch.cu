// Standalone Gate G2 + S13 trigger + parity verification for S7 Batched Expert Encode (B=32 / B=16).
// Zero competitor names.

#include "aitvl_encode.h"
#include "aitvl_encode_batch.h"
#include "../../ggml/src/ggml-ai4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void fill_normal(std::vector<float> & v, uint64_t seed, float scale = 0.04f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    for (float & x : v) x = nd(rng);
}

static void make_diag_plan(int64_t K, ggml_type type, uint64_t seed, ai4_v3_hess_plan & plan) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ud(0.25, 4.0);
    std::vector<double> diag((size_t) K);
    for (int64_t i = 0; i < K; ++i) diag[(size_t) i] = ud(rng);
    const bool ok = ai4_v3_build_hess_plan_diag_fp64(diag.data(), K, 256, type, 0.05, nullptr, plan);
    if (!ok) {
        fprintf(stderr, "FATAL: make_diag_plan failed\n");
        std::exit(2);
    }
}

static void make_full_plan(int64_t K, ggml_type type, uint64_t seed, ai4_v3_hess_plan & plan) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.05);
    const int64_t r = 16;
    std::vector<double> B((size_t) r * (size_t) K);
    for (double & x : B) x = nd(rng);
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) H[(size_t) i * K + i] = 1.0;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < K; ++i) {
            const double bi = B[(size_t) k * K + i];
            for (int64_t j = 0; j < K; ++j) {
                H[(size_t) i * K + j] += bi * B[(size_t) k * K + j];
            }
        }
    }
    const bool ok = ai4_v3_build_hess_plan_fp64(H.data(), K, 256, type, 0.05, nullptr, plan);
    if (!ok) {
        fprintf(stderr, "FATAL: make_full_plan failed\n");
        std::exit(2);
    }
}

static void make_row_plan(int64_t M, int64_t br, uint64_t seed, ai4_v3_row_hess_plan & rplan) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.05);
    const int64_t r = 16;
    std::vector<double> B((size_t) r * (size_t) M);
    for (double & x : B) x = nd(rng);
    std::vector<double> A((size_t) M * (size_t) M, 0.0);
    for (int64_t i = 0; i < M; ++i) A[(size_t) i * M + i] = 1.0;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < M; ++i) {
            const double bi = B[(size_t) k * M + i];
            for (int64_t j = 0; j < M; ++j) {
                A[(size_t) i * M + j] += bi * B[(size_t) k * M + j];
            }
        }
    }
    const bool ok = ai4_v3_build_row_hess_plan_fp64(A.data(), M, br, 0.05, rplan);
    if (!ok) {
        fprintf(stderr, "FATAL: make_row_plan failed\n");
        std::exit(2);
    }
}

static double slab_mse(ggml_type type, const std::vector<float> & W, const std::vector<uint8_t> & buf, int64_t M, int64_t K) {
    const int64_t n_slabs = M / AITVL_SLAB_ROWS;
    std::vector<float> Q((size_t) AITVL_SLAB_ROWS * (size_t) K);
    double se = 0.0, ref = 0.0;
    for (int64_t g = 0; g < n_slabs; ++g) {
        if (!ggml_aitvl_dequantize_slab(type, buf.data(), K, g, Q.data())) return 1e30;
        const float * w_g = W.data() + (size_t) g * AITVL_SLAB_ROWS * (size_t) K;
        for (size_t i = 0; i < Q.size(); ++i) {
            const double d = (double) Q[i] - (double) w_g[i];
            se += d * d;
            ref += (double) w_g[i] * (double) w_g[i];
        }
    }
    return (ref > 0.0) ? (se / ref) : se;
}

static size_t first_diff_bytes(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t n = std::min(a.size(), b.size());
    size_t diff = (a.size() != b.size()) ? std::max(a.size(), b.size()) - n : 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) diff++;
    return diff;
}

static double wall_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main(int argc, char ** argv) {
    int n_exp = 64;
    bool quick = false;
    bool only_tail = false;
    std::string only_fmt;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--only-tail") == 0) only_tail = true;
        else if (std::strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) only_fmt = argv[++i];
        else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) n_exp = std::atoi(argv[++i]);
    }
    if (quick) n_exp = 32;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        fprintf(stderr, "FATAL: no CUDA device\n");
        return 1;
    }
    printf("DEVICE: %s | sms=%d | sm=%d.%d | vram=%.1f MiB\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           (double) prop.totalGlobalMem / (1024.0 * 1024.0));
    fflush(stdout);

    int failures = 0;
    size_t free_start = 0, total_mem = 0;
    cudaMemGetInfo(&free_start, &total_mem);

    // -------------------------------------------------------------------------
    // Test 1: Gate G2 — 64 real-shaped Nano down experts (M=768, K=4096, br=16)
    // Shared U_O row plan + per-expert diag-H col plans.
    // -------------------------------------------------------------------------
    printf("\n=== TEST 1: GATE G2 (Nano down M=768 K=4096 br=16, n_exp=%d) ===\n", n_exp);
    const int64_t M_dn = 768, K_dn = 4096, br_dn = 16;
    ai4_v3_row_hess_plan rplan_dn;
    make_row_plan(M_dn, br_dn, 0xA101, rplan_dn);

    std::vector<std::vector<float>> W_dn((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        W_dn[(size_t) e].resize((size_t) M_dn * (size_t) K_dn);
        fill_normal(W_dn[(size_t) e], 0x10000ULL + (uint64_t) e * 97ULL, 0.04f);
    }

    struct FmtCase {
        const char * name;
        ggml_type type;
        bool deterministic;
    };
    const FmtCase fmts[] = {
        { "AIT25V",  GGML_TYPE_AIT25V,  true  },
        { "AIT35V",  GGML_TYPE_AIT35V,  true  },
        { "AIT25V2", GGML_TYPE_AIT25V2, true  },
        { "AIT3V2",  GGML_TYPE_AIT3V2,  true  },
        { "AIT35V2", GGML_TYPE_AIT35V2, true  },
        { "AIT2V",   GGML_TYPE_AIT2V,   false },
    };

    AitvlEncCtx * ctx = aitvl_enc_ctx_create();
    double headline_speedup = 0.0;
    int headline_refine_grid = 0, headline_beam_grid = 0, headline_active_blks = 0;

    for (const auto & fc : fmts) {
        if (only_tail) break;
        if (!only_fmt.empty() && only_fmt != fc.name) continue;
        const size_t sb = ggml_aitvl_slab_nbytes(fc.type, K_dn);
        const size_t dst_b = (size_t) (M_dn / AITVL_SLAB_ROWS) * sb;
        // Per-expert diag-H col plans (exact Nano down shape!)
        std::vector<ai4_v3_hess_plan> cplans((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            make_diag_plan(K_dn, fc.type, 0x20000ULL + (uint64_t) e * 31ULL, cplans[(size_t) e]);
        }

        std::vector<std::vector<uint8_t>> out_b1((size_t) n_exp, std::vector<uint8_t>(dst_b));
        std::vector<std::vector<uint8_t>> out_b32((size_t) n_exp, std::vector<uint8_t>(dst_b));
        std::vector<std::vector<uint8_t>> out_s6((size_t) n_exp, std::vector<uint8_t>(dst_b));
        std::vector<AitvlBatchExpert> ex_b1((size_t) n_exp), ex_b32((size_t) n_exp);
        ai4_v3_encode_opts opts{};
        opts.use_ldlq = true;

        for (int e = 0; e < n_exp; ++e) {
            ex_b1[(size_t) e]  = { W_dn[(size_t) e].data(), nullptr, &cplans[(size_t) e], &rplan_dn, opts, out_b1[(size_t) e].data(),  dst_b, 0, false };
            ex_b32[(size_t) e] = { W_dn[(size_t) e].data(), nullptr, &cplans[(size_t) e], &rplan_dn, opts, out_b32[(size_t) e].data(), dst_b, 0, false };
        }

        // Warmup 1 expert to populate caches/JIT (not included in timed comparison)
        AitvlBatchStats st_warm{};
        AitvlBatchExpert wex = ex_b1[0];
        std::vector<uint8_t> wbuf(dst_b);
        wex.dst_host = wbuf.data();
        aitvl_cuda_encode_batch(ctx, 1, fc.type, M_dn, K_dn, &wex, 1, &st_warm);

        // Timed B=1 across all n_exp experts
        AitvlBatchStats st1{};
        const auto t1_0 = std::chrono::steady_clock::now();
        const int rc1 = aitvl_cuda_encode_batch(ctx, 1, fc.type, M_dn, K_dn, ex_b1.data(), n_exp, &st1);
        const double ms_b1 = wall_ms(t1_0, std::chrono::steady_clock::now());

        // Timed B=32 across all n_exp experts
        AitvlBatchStats st32{};
        const auto t32_0 = std::chrono::steady_clock::now();
        const int rc32 = aitvl_cuda_encode_batch(ctx, 32, fc.type, M_dn, K_dn, ex_b32.data(), n_exp, &st32);
        const double ms_b32 = wall_ms(t32_0, std::chrono::steady_clock::now());

        // Compare vs S6 single-expert baseline on first 4 experts (fast check!)
        const int n_s6_chk = std::min(4, n_exp);
        size_t s6_diff = 0;
        for (int e = 0; e < n_s6_chk; ++e) {
            const int rcs = aitvl_cuda_encode_twosided_ctx(ctx, fc.type, W_dn[(size_t) e].data(), M_dn, K_dn,
                                                           &cplans[(size_t) e], &rplan_dn, nullptr, opts, out_s6[(size_t) e].data(), dst_b, nullptr);
            if (rcs != 0) s6_diff += dst_b;
            else s6_diff += first_diff_bytes(out_s6[(size_t) e], out_b32[(size_t) e]);
        }

        size_t b1_b32_diff = 0;
        double max_dmse_pct = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            const size_t d = first_diff_bytes(out_b1[(size_t) e], out_b32[(size_t) e]);
            b1_b32_diff += d;
            if (d > 0) {
                const double m1 = slab_mse(fc.type, W_dn[(size_t) e], out_b1[(size_t) e], M_dn, K_dn);
                const double m2 = slab_mse(fc.type, W_dn[(size_t) e], out_b32[(size_t) e], M_dn, K_dn);
                if (m1 > 0.0) max_dmse_pct = std::max(max_dmse_pct, std::abs(m2 - m1) / m1 * 100.0);
            }
        }
        const double speedup = (ms_b32 > 0.0) ? (ms_b1 / ms_b32) : 0.0;
        const double gpu_sp  = (st32.gpu_ms > 0.0f) ? ((double) st1.gpu_ms / (double) st32.gpu_ms) : 0.0;
        const bool ok_parity = (rc1 == 0 && rc32 == 0) && (fc.deterministic ? (b1_b32_diff == 0 && s6_diff == 0) : (max_dmse_pct <= 0.5));
        if (!ok_parity) failures++;
        printf("  %-7s | B=1: %7.1f ms (gpu=%7.1f) | B=32: %7.1f ms (gpu=%7.1f) | sp=%.2fx (gpu=%.2fx) | diff_b1_b32=%zu B s6_diff=%zu B dMSE=%.4f%% | %s\n",
               fc.name, ms_b1, st1.gpu_ms, ms_b32, st32.gpu_ms, speedup, gpu_sp, b1_b32_diff, s6_diff, max_dmse_pct, ok_parity ? "PASS" : "FAIL");
        printf("    grids(B=1):  B_blk=%d n_blk_h=%d active_blks=%d full_U=%d h_ldlq=%d beam=%d refine=%d scale=%d dec=%d rowfb=(%d,%d,%d)\n",
               st1.B_blk, st1.n_blk_h, st1.active_blks, st1.has_full_U ? 1 : 0, st1.has_h_ldlq ? 1 : 0,
               st1.beam_grid, st1.refine_grid, st1.scale_acc_grid, st1.decode_grid,
               st1.row_fb_grid_x, st1.row_fb_grid_y, st1.row_fb_grid_z);
        printf("    grids(B=32): B_blk=%d n_blk_h=%d active_blks=%d shared_col=%d shared_row=%d beam=%d refine=%d scale=%d dec=%d rowfb=(%d,%d,%d) batches=%d retries=%d\n",
               st32.B_blk, st32.n_blk_h, st32.active_blks, st32.shared_col_plan ? 1 : 0, st32.shared_row_plan ? 1 : 0,
               st32.beam_grid, st32.refine_grid, st32.scale_acc_grid, st32.decode_grid,
               st32.row_fb_grid_x, st32.row_fb_grid_y, st32.row_fb_grid_z, st32.num_batches, st32.num_retries);
        if (fc.type == GGML_TYPE_AIT25V) {
            headline_speedup = speedup;
            headline_refine_grid = st32.refine_grid;
            headline_beam_grid = st32.beam_grid;
            headline_active_blks = st32.active_blks;
        }
        fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Test 2: Full-U Hessian Parity (B=1 vs B=32 byte-exact + vs cuBLAS distortion + speedup!)
    // -------------------------------------------------------------------------
    printf("\n=== TEST 2: FULL-U HESSIAN PARITY (M=64 K=1024 br=16, 32 experts, AIT25V2 & AIT35V2) ===\n");
    const int64_t M_fu = 64, K_fu = 1024, br_fu = 16;
    const int n_fu = 32;
    ai4_v3_row_hess_plan rplan_fu;
    make_row_plan(M_fu, br_fu, 0xB201, rplan_fu);
    std::vector<std::vector<float>> W_fu((size_t) n_fu);
    for (int e = 0; e < n_fu; ++e) {
        W_fu[(size_t) e].resize((size_t) M_fu * (size_t) K_fu);
        fill_normal(W_fu[(size_t) e], 0x30000ULL + (uint64_t) e * 53ULL, 0.04f);
    }
    for (ggml_type t : { GGML_TYPE_AIT25V2, GGML_TYPE_AIT35V2 }) {
        ai4_v3_hess_plan fplan;
        make_full_plan(K_fu, t, 0x40001ULL, fplan);
        const size_t sb = ggml_aitvl_slab_nbytes(t, K_fu);
        const size_t dst_b = (size_t) (M_fu / AITVL_SLAB_ROWS) * sb;
        std::vector<std::vector<uint8_t>> o1((size_t) n_fu, std::vector<uint8_t>(dst_b));
        std::vector<std::vector<uint8_t>> o32((size_t) n_fu, std::vector<uint8_t>(dst_b));
        std::vector<std::vector<uint8_t>> oref((size_t) n_fu, std::vector<uint8_t>(dst_b));
        std::vector<AitvlBatchExpert> ex1((size_t) n_fu), ex32((size_t) n_fu);
        ai4_v3_encode_opts opts{};
        opts.use_ldlq = true;
        for (int e = 0; e < n_fu; ++e) {
            ex1[(size_t) e]  = { W_fu[(size_t) e].data(), nullptr, &fplan, &rplan_fu, opts, o1[(size_t) e].data(),  dst_b, 0, false };
            ex32[(size_t) e] = { W_fu[(size_t) e].data(), nullptr, &fplan, &rplan_fu, opts, o32[(size_t) e].data(), dst_b, 0, false };
        }
        AitvlBatchStats s1{}, s32{};
        const auto t1_0 = std::chrono::steady_clock::now();
        const int rc1  = aitvl_cuda_encode_batch(ctx, 1, t, M_fu, K_fu, ex1.data(), n_fu, &s1);
        const double ms1 = wall_ms(t1_0, std::chrono::steady_clock::now());
        const auto t32_0 = std::chrono::steady_clock::now();
        const int rc32 = aitvl_cuda_encode_batch(ctx, 32, t, M_fu, K_fu, ex32.data(), n_fu, &s32);
        const double ms32 = wall_ms(t32_0, std::chrono::steady_clock::now());
        size_t diff_b = 0;
        double max_worse_dmse_pct = 0.0;
        double min_signed_dmse_pct = 0.0;
        for (int e = 0; e < n_fu; ++e) {
            diff_b += first_diff_bytes(o1[(size_t) e], o32[(size_t) e]);
            if (e < 8) {
                aitvl_cuda_encode_twosided_ctx(ctx, t, W_fu[(size_t) e].data(), M_fu, K_fu, &fplan, &rplan_fu, nullptr, opts, oref[(size_t) e].data(), dst_b, nullptr);
                const double mr = slab_mse(t, W_fu[(size_t) e], oref[(size_t) e], M_fu, K_fu);
                const double mb = slab_mse(t, W_fu[(size_t) e], o32[(size_t) e], M_fu, K_fu);
                if (mr > 0.0) {
                    const double sd = (mb - mr) / mr * 100.0;
                    min_signed_dmse_pct = std::min(min_signed_dmse_pct, sd);
                    max_worse_dmse_pct  = std::max(max_worse_dmse_pct, sd);
                }
            }
        }
        const bool ok = (rc1 == 0 && rc32 == 0 && diff_b == 0 && max_worse_dmse_pct <= 0.01);
        if (!ok) failures++;
        printf("  %-7s full_U: B=1 %.1f ms vs B=32 %.1f ms (sp=%.2fx) | diff=%zu B | vs S6 cuBLAS signed dMSE=[%+.6f%%, %+.6f%%] | beam=%d->%d active_blks=%d | %s\n",
               ggml_type_name(t), ms1, ms32, ms32 > 0 ? ms1 / ms32 : 0.0, diff_b, min_signed_dmse_pct, max_worse_dmse_pct, s1.beam_grid, s32.beam_grid, s32.active_blks, ok ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // Test 3: Non-twosided (no row_plan) + pis (shared & per-expert) parity
    // -------------------------------------------------------------------------
    printf("\n=== TEST 3: NON-TWOSIDED + PIS PARITY (M=128 K=768, 32 experts, AIT25V) ===\n");
    {
        const int64_t M_up = 128, K_up = 768;
        const int n_up = 32;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V, K_up);
        const size_t dst_b = (size_t) (M_up / AITVL_SLAB_ROWS) * sb;
        std::vector<ai4_v3_hess_plan> cplans((size_t) n_up);
        std::vector<std::vector<float>> Ws((size_t) n_up), pis((size_t) n_up);
        std::vector<std::vector<uint8_t>> o1((size_t) n_up, std::vector<uint8_t>(dst_b));
        std::vector<std::vector<uint8_t>> o32((size_t) n_up, std::vector<uint8_t>(dst_b));
        std::vector<AitvlBatchExpert> ex1((size_t) n_up), ex32((size_t) n_up);
        ai4_v3_encode_opts opts{}; opts.use_ldlq = true;
        for (int e = 0; e < n_up; ++e) {
            make_diag_plan(K_up, GGML_TYPE_AIT25V, 0x50000ULL + e, cplans[(size_t) e]);
            Ws[(size_t) e].resize((size_t) M_up * K_up);
            fill_normal(Ws[(size_t) e], 0x51000ULL + e, 0.04f);
            pis[(size_t) e].resize((size_t) K_up);
            fill_normal(pis[(size_t) e], 0x52000ULL + e, 0.3f);
            for (float & p : pis[(size_t) e]) p = 0.8f + std::fabs(p);
            ex1[(size_t) e]  = { Ws[(size_t) e].data(), pis[(size_t) e].data(), &cplans[(size_t) e], nullptr, opts, o1[(size_t) e].data(),  dst_b, 0, false };
            ex32[(size_t) e] = { Ws[(size_t) e].data(), pis[(size_t) e].data(), &cplans[(size_t) e], nullptr, opts, o32[(size_t) e].data(), dst_b, 0, false };
        }
        AitvlBatchStats s1{}, s32{};
        const int rc1  = aitvl_cuda_encode_batch(ctx, 1, GGML_TYPE_AIT25V, M_up, K_up, ex1.data(), n_up, &s1);
        const int rc32 = aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT25V, M_up, K_up, ex32.data(), n_up, &s32);
        size_t diff_b = 0;
        for (int e = 0; e < n_up; ++e) diff_b += first_diff_bytes(o1[(size_t) e], o32[(size_t) e]);
        const bool ok = (rc1 == 0 && rc32 == 0 && diff_b == 0);
        if (!ok) failures++;
        printf("  AIT25V up+pis: B=1 vs B=32 diff=%zu B | beam=%d | %s\n", diff_b, s32.beam_grid, ok ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // Test 4: Mixed-Batch Retry Exclusion + AMP_ENC_BATCH=1 Kill Switch
    // -------------------------------------------------------------------------
    printf("\n=== TEST 4: MIXED-BATCH RETRY EXCLUSION & AMP_ENC_BATCH=1 KILL SWITCH ===\n");
    {
        const int64_t M_t = 32, K_t = 512;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V, K_t);
        const size_t dst_b = (size_t) (M_t / AITVL_SLAB_ROWS) * sb;
        ai4_v3_hess_plan dp, fp;
        make_diag_plan(K_t, GGML_TYPE_AIT25V, 0x60001, dp);
        make_full_plan(K_t, GGML_TYPE_AIT25V, 0x60002, fp);
        ai4_v3_row_hess_plan rp16, rp32;
        make_row_plan(M_t, 16, 0x60003, rp16);
        make_row_plan(M_t, 32, 0x60004, rp32);
        std::vector<float> W((size_t) M_t * K_t);
        fill_normal(W, 0x60005, 0.04f);
        std::vector<float> p((size_t) K_t, 1.1f);
        std::vector<std::vector<uint8_t>> outs(7, std::vector<uint8_t>(dst_b));
        ai4_v3_encode_opts o0{}; o0.use_ldlq = true;
        ai4_v3_encode_opts o_sink = o0; o_sink.sink_cap = 0.15f;

        std::vector<AitvlBatchExpert> mix = {
            { W.data(), nullptr, &dp, &rp16, o0,     outs[0].data(), dst_b, 0, false }, // 0: anchor (ok)
            { W.data(), nullptr, &fp, &rp16, o0,     outs[1].data(), dst_b, 0, false }, // 1: col full_U mismatch -> retry
            { W.data(), nullptr, &dp, &rp32, o0,     outs[2].data(), dst_b, 0, false }, // 2: row br mismatch -> retry
            { W.data(), p.data(),&dp, &rp16, o0,     outs[3].data(), dst_b, 0, false }, // 3: pis mismatch -> retry
            { W.data(), nullptr, &dp, &rp16, o_sink, outs[4].data(), dst_b, 0, false }, // 4: sink_cap unsupported -> retry
            { W.data(), nullptr, &dp, &rp16, o0,     nullptr,        dst_b, 0, false }, // 5: null dst -> retry
            { W.data(), nullptr, &dp, &rp16, o0,     outs[6].data(), dst_b, 0, false }, // 6: matching -> ok
        };
        AitvlBatchStats sm{};
        const int rcm = aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT25V, M_t, K_t, mix.data(), (int) mix.size(), &sm);
        const bool ok_mix = (rcm == 0) &&
            !mix[0].needs_retry && mix[0].rc == 0 &&
            !mix[6].needs_retry && mix[6].rc == 0 &&
             mix[1].needs_retry && mix[2].needs_retry && mix[3].needs_retry &&
             mix[4].needs_retry && mix[5].needs_retry && sm.num_retries == 5;
        if (!ok_mix) failures++;
        printf("  mixed-batch: ok0=%d ok6=%d retries=%d (expect 5) -> %s\n",
               !mix[0].needs_retry, !mix[6].needs_retry, sm.num_retries, ok_mix ? "PASS" : "FAIL");

        setenv("AMP_ENC_BATCH", "1", 1);
        AitvlBatchExpert ks[2] = {
            { W.data(), nullptr, &dp, &rp16, o0, outs[0].data(), dst_b, 0, false },
            { W.data(), nullptr, &dp, &rp16, o0, outs[6].data(), dst_b, 0, false },
        };
        AitvlBatchStats sks{};
        const int rcks = aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT25V, M_t, K_t, ks, 2, &sks);
        unsetenv("AMP_ENC_BATCH");
        const bool ok_ks = (rcks == 0 && sks.effective_B == 1 && sks.num_batches == 2);
        if (!ok_ks) failures++;
        printf("  AMP_ENC_BATCH=1: eff_B=%d batches=%d (expect 1, 2) -> %s\n",
               sks.effective_B, sks.num_batches, ok_ks ? "PASS" : "FAIL");

        // P1-3: AMP_ENC_CTX=0 kill switch must bypass ctx arena and plan cache.
        AitvlEncCtx * c_empty = aitvl_enc_ctx_create();
        aitvl_enc_ctx_reset_stats(c_empty);
        setenv("AMP_ENC_CTX", "0", 1);
        AitvlBatchStats sctx0{};
        AitvlBatchExpert ex_c0 = { W.data(), nullptr, &dp, &rp16, o0, outs[0].data(), dst_b, 0, false };
        const int rcc0 = aitvl_cuda_encode_batch(c_empty, 32, GGML_TYPE_AIT25V, M_t, K_t, &ex_c0, 1, &sctx0);
        unsetenv("AMP_ENC_CTX");
        AitvlEncCtxStats cs0{};
        aitvl_enc_ctx_get_stats(c_empty, &cs0);
        const bool ok_ctx0 = (rcc0 == 0 && cs0.arena_alloc_count == 0 && cs0.plan_cache_misses == 0 && cs0.uo_cache_misses == 0);
        if (!ok_ctx0) failures++;
        printf("  AMP_ENC_CTX=0: rc=%d alloc=%llu plan_miss=%llu uo_miss=%llu -> %s\n",
               rcc0, (unsigned long long) cs0.arena_alloc_count, (unsigned long long) cs0.plan_cache_misses, (unsigned long long) cs0.uo_cache_misses, ok_ctx0 ? "PASS" : "FAIL");
        aitvl_enc_ctx_destroy(c_empty);

        // Short anchor U_O must be rejected with rc=3 and needs_retry=true (never read past end).
        ai4_v3_row_hess_plan rp_bad = rp16;
        rp_bad.U_O.resize(16); // intentionally short (< M*M)
        AitvlBatchExpert ex_bad[2] = {
            { W.data(), nullptr, &dp, &rp_bad, o0, outs[0].data(), dst_b, 0, false },
            { W.data(), nullptr, &dp, &rp16,   o0, outs[6].data(), dst_b, 0, false },
        };
        AitvlBatchStats sbad{};
        const int rcbad = aitvl_cuda_encode_batch(ctx, 2, GGML_TYPE_AIT25V, M_t, K_t, ex_bad, 2, &sbad);
        const bool ok_bad = (rcbad == 0 && ex_bad[0].needs_retry && ex_bad[0].rc == 3 && !ex_bad[1].needs_retry && ex_bad[1].rc == 0);
        if (!ok_bad) failures++;
        printf("  short-anchor-UO: bad0_retry=%d bad0_rc=%d ok1=%d -> %s\n",
               ex_bad[0].needs_retry ? 1 : 0, ex_bad[0].rc, !ex_bad[1].needs_retry ? 1 : 0, ok_bad ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // Test 4b (P1-1): Chunked AIT175V B=1 vs B=32 with per-expert col_plan
    // -------------------------------------------------------------------------
    printf("\n=== TEST 4b: CHUNKED AIT175V PER-EXPERT COL_PLAN PARITY (P1-1) ===\n");
    {
        // (1) Exact deterministic Viterbi (AMP_AIT175V_EXACT=1) forces multi-chunk (2 GiB budget / ~33 MiB per row = ~62 rows/chunk).
        const int64_t M_ex = 16, K_ex = 1024;
        const int n_ex = 32; // 512 rows -> ~9 chunks!
        const size_t sb_ex = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT175V, K_ex);
        const size_t dst_b_ex = (size_t) (M_ex / AITVL_SLAB_ROWS) * sb_ex;
        std::vector<std::vector<float>> Wex((size_t) n_ex);
        std::vector<ai4_v3_hess_plan> pex((size_t) n_ex);
        std::vector<std::vector<uint8_t>> ox1((size_t) n_ex, std::vector<uint8_t>(dst_b_ex));
        std::vector<std::vector<uint8_t>> ox32((size_t) n_ex, std::vector<uint8_t>(dst_b_ex));
        std::vector<AitvlBatchExpert> exx1((size_t) n_ex), exx32((size_t) n_ex);
        ai4_v3_encode_opts o175{}; o175.use_ldlq = false;
        for (int e = 0; e < n_ex; ++e) {
            Wex[(size_t) e].resize((size_t) M_ex * (size_t) K_ex);
            fill_normal(Wex[(size_t) e], 0x71000ULL + (uint64_t) e * 17ULL, 0.04f);
            std::vector<double> diag((size_t) K_ex, 0.25 + (double) (e + 1) * 0.25);
            for (int64_t c = 0; c < K_ex; ++c) diag[(size_t) c] *= (1.0 + 0.8 * ((c + e * 7) % 13));
            ai4_v3_build_hess_plan_diag_fp64(diag.data(), K_ex, 256, GGML_TYPE_AIT175V, 0.05, nullptr, pex[(size_t) e]);
            exx1[(size_t) e]  = { Wex[(size_t) e].data(), nullptr, &pex[(size_t) e], nullptr, o175, ox1[(size_t) e].data(),  dst_b_ex, 0, false };
            exx32[(size_t) e] = { Wex[(size_t) e].data(), nullptr, &pex[(size_t) e], nullptr, o175, ox32[(size_t) e].data(), dst_b_ex, 0, false };
        }
        setenv("AMP_AIT175V_EXACT", "1", 1);
        AitvlBatchStats sx1{}, sx32{};
        const int rcx1  = aitvl_cuda_encode_batch(ctx, 1,  GGML_TYPE_AIT175V, M_ex, K_ex, exx1.data(),  n_ex, &sx1);
        const int rcx32 = aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT175V, M_ex, K_ex, exx32.data(), n_ex, &sx32);
        unsetenv("AMP_AIT175V_EXACT");
        size_t diff_ex = 0;
        for (int e = 0; e < n_ex; ++e) diff_ex += first_diff_bytes(ox1[(size_t) e], ox32[(size_t) e]);
        const bool ok_ex = (rcx1 == 0 && rcx32 == 0 && diff_ex == 0);
        if (!ok_ex) failures++;
        printf("  AIT175V exact chunked (32x16x1024 = 512 rows, per-exp col_w): B=1 vs B=32 diff=%zu B | beam=%d | %s\n",
               diff_ex, sx32.beam_grid, ok_ex ? "PASS" : "FAIL");

        // (2) Default beam_fast (atomicAdd non-deterministic): compare B=1 vs B=1 control and B=1 vs B=32 MSE spread
        //     on forced multi-chunk 32x192x4096 (6144 rows) with distinct per-expert weights.
        const int64_t M_175 = 192, K_175 = 4096;
        const int n_175 = 32;
        const size_t sb175 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT175V, K_175);
        const size_t dst_b175 = (size_t) (M_175 / AITVL_SLAB_ROWS) * sb175;
        std::vector<std::vector<float>> W175((size_t) n_175);
        std::vector<ai4_v3_hess_plan> p175((size_t) n_175);
        std::vector<std::vector<uint8_t>> o1((size_t) n_175, std::vector<uint8_t>(dst_b175));
        std::vector<std::vector<uint8_t>> o1b((size_t) n_175, std::vector<uint8_t>(dst_b175));
        std::vector<std::vector<uint8_t>> o32((size_t) n_175, std::vector<uint8_t>(dst_b175));
        std::vector<AitvlBatchExpert> ex1((size_t) n_175), ex1b((size_t) n_175), ex32((size_t) n_175);
        for (int e = 0; e < n_175; ++e) {
            W175[(size_t) e].resize((size_t) M_175 * (size_t) K_175);
            fill_normal(W175[(size_t) e], 0x72000ULL + (uint64_t) e * 19ULL, 0.04f);
            std::vector<double> diag((size_t) K_175, 0.25 + (double) (e + 1) * 0.25);
            for (int64_t c = 0; c < K_175; ++c) diag[(size_t) c] *= (1.0 + 0.8 * ((c + e * 7) % 13));
            ai4_v3_build_hess_plan_diag_fp64(diag.data(), K_175, 256, GGML_TYPE_AIT175V, 0.05, nullptr, p175[(size_t) e]);
            ex1[(size_t) e]  = { W175[(size_t) e].data(), nullptr, &p175[(size_t) e], nullptr, o175, o1[(size_t) e].data(),  dst_b175, 0, false };
            ex1b[(size_t) e] = { W175[(size_t) e].data(), nullptr, &p175[(size_t) e], nullptr, o175, o1b[(size_t) e].data(), dst_b175, 0, false };
            ex32[(size_t) e] = { W175[(size_t) e].data(), nullptr, &p175[(size_t) e], nullptr, o175, o32[(size_t) e].data(), dst_b175, 0, false };
        }
        AitvlBatchStats s1_175{}, s1b_175{}, s32_175{};
        const int rc1_175  = aitvl_cuda_encode_batch(ctx, 1,  GGML_TYPE_AIT175V, M_175, K_175, ex1.data(),  n_175, &s1_175);
        const int rc1b_175 = aitvl_cuda_encode_batch(ctx, 1,  GGML_TYPE_AIT175V, M_175, K_175, ex1b.data(), n_175, &s1b_175);
        const int rc32_175 = aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT175V, M_175, K_175, ex32.data(), n_175, &s32_175);
        size_t ctrl_diff = 0, batch_diff = 0;
        double max_dmse_pct = 0.0, max_ctrl_dmse_pct = 0.0;
        // Compute weighted MSE spread across last 8 experts (guaranteed in chunk >= 1!).
        for (int e = n_175 - 8; e < n_175; ++e) {
            ctrl_diff  += first_diff_bytes(o1[(size_t) e], o1b[(size_t) e]);
            batch_diff += first_diff_bytes(o1[(size_t) e], o32[(size_t) e]);
            const double m1  = slab_mse(GGML_TYPE_AIT175V, W175[(size_t) e], o1[(size_t) e],  M_175, K_175);
            const double m1b = slab_mse(GGML_TYPE_AIT175V, W175[(size_t) e], o1b[(size_t) e], M_175, K_175);
            const double m32 = slab_mse(GGML_TYPE_AIT175V, W175[(size_t) e], o32[(size_t) e], M_175, K_175);
            if (m1 > 0.0) {
                max_ctrl_dmse_pct = std::max(max_ctrl_dmse_pct, std::abs(m1b - m1) / m1 * 100.0);
                max_dmse_pct      = std::max(max_dmse_pct,      std::abs(m32 - m1) / m1 * 100.0);
            }
        }
        const double bar_pct = std::max(0.5, max_ctrl_dmse_pct * 3.0);
        const bool ok_175 = (rc1_175 == 0 && rc1b_175 == 0 && rc32_175 == 0 && max_dmse_pct <= bar_pct);
        if (!ok_175) failures++;
        printf("  AIT175V beam_fast chunked (32x192x4096, last-8 exp): B1vB1 diff=%zu B dMSE=%.4f%% | B1vB32 diff=%zu B dMSE=%.4f%% (bar=%.4f%%) | beam=%d | %s\n",
               ctrl_diff, max_ctrl_dmse_pct, batch_diff, max_dmse_pct, bar_pct, s32_175.beam_grid, ok_175 ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // Test 5: Steady-state zero alloc + aitvl_cuda_release_caches() VRAM release
    // -------------------------------------------------------------------------
    printf("\n=== TEST 5: ZERO STEADY-STATE ALLOC & VRAM RELEASE ===\n");
    {
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V, K_dn);
        const size_t dst_b = (size_t) (M_dn / AITVL_SLAB_ROWS) * sb;
        ai4_v3_hess_plan dp;
        make_diag_plan(K_dn, GGML_TYPE_AIT25V, 0x70001, dp);
        std::vector<std::vector<uint8_t>> outs(32, std::vector<uint8_t>(dst_b));
        std::vector<AitvlBatchExpert> ex(32);
        ai4_v3_encode_opts opts{}; opts.use_ldlq = true;
        for (int e = 0; e < 32; ++e) {
            ex[(size_t) e] = { W_dn[(size_t) (e % n_exp)].data(), nullptr, &dp, &rplan_dn, opts, outs[(size_t) e].data(), dst_b, 0, false };
        }
        AitvlBatchStats st{};
        aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT25V, M_dn, K_dn, ex.data(), 32, &st);
        aitvl_enc_ctx_reset_stats(ctx);
        aitvl_cuda_encode_batch(ctx, 32, GGML_TYPE_AIT25V, M_dn, K_dn, ex.data(), 32, &st);
        AitvlEncCtxStats cs{};
        aitvl_enc_ctx_get_stats(ctx, &cs);
        const bool ok_alloc = (cs.arena_alloc_count == 0 && cs.arena_free_count == 0);
        if (!ok_alloc) failures++;
        aitvl_enc_ctx_destroy(ctx);
        ctx = nullptr;
        aitvl_cuda_release_caches();
        size_t free_after = 0, tot_after = 0;
        cudaMemGetInfo(&free_after, &tot_after);
        const double leaked_mib = ((double) free_start - (double) free_after) / (1024.0 * 1024.0);
        const bool ok_rel = (std::fabs(leaked_mib) < 16.0);
        if (!ok_rel) failures++;
        printf("  steady-state: alloc=%llu free=%llu hwm=%.1f MiB | release_delta=%.1f MiB -> %s\n",
               (unsigned long long) cs.arena_alloc_count, (unsigned long long) cs.arena_free_count,
               (double) cs.arena_hwm_bytes / (1024.0 * 1024.0), leaked_mib, (ok_alloc && ok_rel) ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // Test 6: Explicit S13 Trigger Check (t_step in us + RTX 3090 SM fill %)
    // -------------------------------------------------------------------------
    printf("\n=== TEST 6: S13 TRIGGER CHECK (t_step & RTX 3090 SM fill %%) ===\n");
    {
        // Measure single-CTA 1-block AIT25V (S=2048, RING_K=512 -> STEPS=256, ~272 steps total incl warmup)
        // and AIT35V (S=2048, RING_K=512 -> MID=128 + STEPS=256 = 384 steps total).
        const int64_t M_s = 16, K_s = 512;
        std::vector<float> W_s((size_t) M_s * K_s);
        fill_normal(W_s, 0x80001, 0.04f);
        ai4_v3_encode_opts o_nol{}; o_nol.use_ldlq = false;
        AitvlEncCtx * c_s = aitvl_enc_ctx_create();
        const size_t sb25 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V, K_s);
        const size_t sb35 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT35V, K_s);
        std::vector<uint8_t> d25(sb25), d35(sb35);
        float ms25 = 0.0f, ms35 = 0.0f;
        // Warmup
        aitvl_cuda_encode_tensor_ex_ctx(c_s, GGML_TYPE_AIT25V, W_s.data(), M_s, K_s, nullptr, nullptr, o_nol, d25.data(), sb25, &ms25);
        aitvl_cuda_encode_tensor_ex_ctx(c_s, GGML_TYPE_AIT35V, W_s.data(), M_s, K_s, nullptr, nullptr, o_nol, d35.data(), sb35, &ms35);
        // Timed (single 16-row slab runs 16 CTAs < 82 SMs, so each CTA runs uncontended!)
        float sum25 = 0.0f, sum35 = 0.0f;
        const int reps = 5;
        for (int r = 0; r < reps; ++r) {
            aitvl_cuda_encode_tensor_ex_ctx(c_s, GGML_TYPE_AIT25V, W_s.data(), M_s, K_s, nullptr, nullptr, o_nol, d25.data(), sb25, &ms25);
            aitvl_cuda_encode_tensor_ex_ctx(c_s, GGML_TYPE_AIT35V, W_s.data(), M_s, K_s, nullptr, nullptr, o_nol, d35.data(), sb35, &ms35);
            sum25 += ms25; sum35 += ms35;
        }
        const double t_step_25_us = (sum25 / reps) * 1000.0 / 272.0; // 16 warmup + 256 pass1 + 256 pass2 = 528; conservative 272 upper bound
        const double t_step_25_exact_us = (sum25 / reps) * 1000.0 / 528.0;
        const double t_step_35_us = (sum35 / reps) * 1000.0 / 384.0; // 128 pass1 + 256 pass2
        // Conservative SM capacity for 256-thread CTAs on sm_86: 6 CTAs/SM (492) .. 8 CTAs/SM (656).
        // When TEST 1 was skipped (--only-tail), evaluate using verified B=32, br=16 grids (512 full_U / 4096 diag-H).
        const int eval_beam_grid   = (headline_beam_grid > 0)   ? headline_beam_grid   : 512;
        const int eval_refine_grid = (headline_refine_grid > 0) ? headline_refine_grid : 512;
        const int eval_active_blks = (headline_active_blks > 0) ? headline_active_blks : 1;
        const int wave6 = prop.multiProcessorCount * 6;
        const int wave8 = prop.multiProcessorCount * 8;
        const double sm_fill_6_pct = std::min(100.0, (double) std::min(eval_refine_grid, eval_beam_grid) / (double) wave6 * 100.0);
        const double sm_fill_8_pct = std::min(100.0, (double) std::min(eval_refine_grid, eval_beam_grid) / (double) wave8 * 100.0);
        const double t_step_max = std::max(t_step_25_us, t_step_35_us);
        const bool s13_yes = (t_step_max >= 4.0) && (sm_fill_8_pct < 70.0);
        printf("  AIT25V 16x512 mean=%.3f ms -> t_step=%.2f us (528 steps) / %.2f us (272 steps)\n",
               sum25 / reps, t_step_25_exact_us, t_step_25_us);
        printf("  AIT35V 16x512 mean=%.3f ms -> t_step=%.2f us (384 steps)\n",
               sum35 / reps, t_step_35_us);
        printf("  B=32 br=16 grids: beam=%d (active_blks=%d) | refine=%d | SM fill=%.1f%% (vs %d=82x6) / %.1f%% (vs %d=82x8)%s\n",
               eval_beam_grid, eval_active_blks, eval_refine_grid,
               sm_fill_6_pct, wave6, sm_fill_8_pct, wave8,
               (headline_beam_grid > 0) ? "" : " [baseline B=32 br=16 full_U=1 grid]");
        printf("  GATE G2 headline (AIT25V B=32 vs B=1): %.2fx | S13 = %s\n",
               headline_speedup, s13_yes ? "YES" : "NO");
        aitvl_enc_ctx_destroy(c_s);
        aitvl_cuda_release_caches();
    }

    // -------------------------------------------------------------------------
    // Test 7: Separate B=16 Entry Point for AIT4V / AIT5V
    // -------------------------------------------------------------------------
    printf("\n=== TEST 7: AIT4V/AIT5V B=16 ENTRY POINT (M=32 K=1024) ===\n");
    {
        const int64_t M_5 = 32, K_5 = 1024;
        for (ggml_type t5 : { GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512 }) {
            const size_t sb5 = (t5 == GGML_TYPE_AIT5V_U2_512) ? ggml_ait5v_slab_nbytes(K_5) : ggml_ait4v_slab_nbytes(K_5);
            const size_t dst_b = (size_t) (M_5 / AIT5V_SLAB_ROWS) * sb5;
            std::vector<float> W5((size_t) M_5 * K_5);
            fill_normal(W5, 0x90001, 0.04f);
            ai4_v3_hess_plan p5;
            make_diag_plan(K_5, t5, 0x90002, p5);
            ai4_v3_encode_opts o5{}; o5.use_ldlq = true;
            std::vector<std::vector<uint8_t>> out5(2, std::vector<uint8_t>(dst_b));
            AitvlBatchExpert ex5[2] = {
                { W5.data(), nullptr, &p5, nullptr, o5, out5[0].data(), dst_b, 0, false },
                { W5.data(), nullptr, &p5, nullptr, o5, out5[1].data(), dst_b, 0, false },
            };
            AitvlBatchStats st5{};
            const int rc5 = ait5v_cuda_encode_batch_b16(0, t5, M_5, K_5, ex5, 2, 1024, 1, &st5);
            const bool val0 = (t5 == GGML_TYPE_AIT5V_U2_512) ? ggml_ait5v_validate_data(out5[0].data(), dst_b) : ggml_ait4v_validate_data(out5[0].data(), dst_b);
            setenv("AMP_ENC_BATCH", "1", 1);
            AitvlBatchStats st5k{};
            const int rc5k = ait5v_cuda_encode_batch_b16(16, t5, M_5, K_5, ex5, 2, 1024, 1, &st5k);
            unsetenv("AMP_ENC_BATCH");
            const bool ok5 = (rc5 == 0 && rc5k == 0 && val0 && st5.effective_B == 16 && st5k.effective_B == 1 && st5.shared_col_plan);
            if (!ok5) failures++;
            printf("  %s: eff_B=%d kill_B=%d shared_col=%d valid=%d ms=%.1f -> %s\n",
                   ggml_type_name(t5), st5.effective_B, st5k.effective_B, st5.shared_col_plan ? 1 : 0, val0 ? 1 : 0, st5.gpu_ms, ok5 ? "PASS" : "FAIL");
        }
        // P1-2: two-sided row_plan must be rejected cleanly (rc=-31, needs_retry=true), never silently dropped.
        {
            const int64_t M_5r = 32, K_5r = 1024;
            const size_t dst_b = (size_t) (M_5r / AIT5V_SLAB_ROWS) * ggml_ait5v_slab_nbytes(K_5r);
            std::vector<float> W5r((size_t) M_5r * K_5r);
            fill_normal(W5r, 0x90011, 0.04f);
            ai4_v3_hess_plan p5r; make_diag_plan(K_5r, GGML_TYPE_AIT5V_U2_512, 0x90012, p5r);
            ai4_v3_row_hess_plan rp5r; make_row_plan(M_5r, 16, 0x90013, rp5r);
            ai4_v3_encode_opts o5r{}; o5r.use_ldlq = true;
            std::vector<uint8_t> out5r(dst_b);
            AitvlBatchExpert ex5r = { W5r.data(), nullptr, &p5r, &rp5r, o5r, out5r.data(), dst_b, 0, false };
            AitvlBatchStats st5r{};
            const int rc5r = ait5v_cuda_encode_batch_b16(16, GGML_TYPE_AIT5V_U2_512, M_5r, K_5r, &ex5r, 1, 1024, 1, &st5r);
            const bool ok5r = (rc5r != 0 && ex5r.needs_retry && ex5r.rc == -31);
            if (!ok5r) failures++;
            printf("  ait5v_u2_512 row_plan reject (P1-2): rc=%d retry=%d -> %s\n", ex5r.rc, ex5r.needs_retry ? 1 : 0, ok5r ? "PASS" : "FAIL");
        }
        ait5v_cuda_release_caches();
    }

    printf("\n=== OVERALL: %s (failures=%d) ===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
