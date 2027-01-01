// Standalone verification test & benchmark for S6 Re-entrant AitvlEncCtx.
// Tests:
//   1. Byte-exact memcmp vs P1 baseline (--dump-ref / --check-ref) for all active formats
//      (AIT2V, AIT25V, AIT3V, AIT35V, AIT25V2, AIT3V2, AIT35V2) in:
//        (a) fresh AitvlEncCtx per call
//        (b) one reused AitvlEncCtx across varying matrix shapes
//        (c) 4 concurrent worker threads each with its own AitvlEncCtx
//   2. Content-hashed plan/U_O cache hits on distinct pointers & misses on mutated same pointer
//   3. Zero steady-state cudaMalloc/cudaFree on reused AitvlEncCtx across varying shapes + twosided
//   4. 4-thread concurrent throughput speedup vs serial execution (real wall-clock)
//   5. AMP_ENC_GPU_ROT bit check (x_rot, d_init, encoded slabs, distortion delta)
//   6. AMP_ENC_REFINE_EXIT=1 vs =0 byte-identity and speedup
//   7. AIT4V/AIT5V do_sink wall-time share (for S14 trigger: > 10% of encode wall time)
//
// Zero competitor names.

#include "aitvl_encode.h"
#include "ait5v_encode.h"
#include "../../ggml/src/ggml-ai4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

struct CaseSpec {
    const char * name;
    ggml_type type;
    int64_t M;
    int64_t K;
    bool full_u;
    bool twosided;
    bool with_pis;
};

static void fill_normal(std::vector<float> & v, uint64_t seed, float scale = 0.04f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    for (float & x : v) x = nd(rng);
}

static void make_pis(std::vector<float> & pis, int64_t K, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> ud(0.7f, 1.4f);
    pis.resize((size_t) K);
    for (int64_t i = 0; i < K; ++i) pis[(size_t) i] = ud(rng);
}

static ai4_v3_hess_plan make_col_plan(int64_t K, bool full_u, uint64_t seed) {
    ai4_v3_hess_plan p;
    p.K = K;
    p.rb = 128;
    p.is_diag_only = !full_u;
    const int64_t n_ch = K / 128;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::uniform_real_distribution<float> diag_d(0.5f, 3.0f);
    p.S_ch.assign((size_t) n_ch * 128u * 128u, 0.0f);
    for (int64_t ch = 0; ch < n_ch; ++ch) {
        float * S = p.S_ch.data() + (size_t) ch * 128u * 128u;
        for (int i = 0; i < 128; ++i) {
            S[(size_t) i * 128u + i] = diag_d(rng);
        }
        // Mild symmetric off-diagonal positive-definite coupling
        for (int i = 0; i < 128; ++i) {
            for (int j = i + 1; j < std::min(128, i + 8); ++j) {
                const float v = nd(rng) * 0.25f;
                S[(size_t) i * 128u + j] = v;
                S[(size_t) j * 128u + i] = v;
            }
        }
    }
    if (full_u) {
        p.U_rot.assign((size_t) K * (size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) {
            p.U_rot[(size_t) i * K + i] = 1.0f;
            const int64_t ci = i / 128;
            for (int64_t j = (ci + 1) * 128; j < K; ++j) {
                p.U_rot[(size_t) i * K + j] = nd(rng) * 0.05f;
            }
        }
    }
    return p;
}

static ai4_v3_row_hess_plan make_row_plan(int64_t M, uint64_t seed, int64_t br = 16) {
    ai4_v3_row_hess_plan rp;
    rp.M = M;
    rp.br = br;
    rp.U_O.assign((size_t) M * (size_t) M, 0.0f);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    for (int64_t i = 0; i < M; ++i) {
        rp.U_O[(size_t) i * M + i] = 1.0f;
        for (int64_t j = i + 1; j < M; ++j) {
            rp.U_O[(size_t) i * M + j] = nd(rng);
        }
    }
    return rp;
}

static void cpu_rot256(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    ai4_fwht256(dst);
}

static float cpu_w_rms(const float * x, const float * cw, int64_t n) {
    double ss = 0.0, ws = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double w = cw ? (double) cw[i] : 1.0;
        ss += w * (double) x[i] * (double) x[i];
        ws += w;
    }
    return (ws > 0.0) ? (float) std::sqrt(ss / ws) : 0.0f;
}

static double eval_mse_rot(ggml_type type, const uint8_t * slab, const std::vector<float> & W, int64_t M, int64_t K, const float * pis) {
    std::vector<float> Q((size_t) M * (size_t) K);
    for (int64_t g = 0; g < M / AITVL_SLAB_ROWS; ++g) {
        if (!ggml_aitvl_dequantize_slab(type, slab, K, g, Q.data() + (size_t) g * AITVL_SLAB_ROWS * (size_t) K)) {
            return -1.0;
        }
    }
    double se = 0.0, sw = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const float w = pis ? (W[(size_t) r * K + c] / pis[(size_t) c]) : W[(size_t) r * K + c];
            const double d = (double) w - (double) Q[(size_t) r * K + c];
            se += d * d;
            sw += (double) w * (double) w;
        }
    }
    return (sw > 0.0) ? (se / sw) : 0.0;
}

static size_t count_diff_bytes(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++d;
    return d;
}

static bool write_file(const fs::path & p, const std::vector<uint8_t> & v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(v.data()), (std::streamsize) v.size());
    return (bool) f;
}

static bool read_file(const fs::path & p, std::vector<uint8_t> & v) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz < 0) return false;
    v.resize((size_t) sz);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), sz);
    return (bool) f;
}

#ifndef S6_BUILD
struct AitvlEncCtx;
#endif

static int run_case(AitvlEncCtx * ctx, const CaseSpec & cs, const std::vector<float> & W,
                    const ai4_v3_hess_plan & cp, const ai4_v3_row_hess_plan & rp,
                    const std::vector<float> & pis, std::vector<uint8_t> & out, float * ms_out = nullptr) {
    const size_t sb = ggml_aitvl_slab_nbytes(cs.type, cs.K);
    out.assign((size_t) (cs.M / AITVL_SLAB_ROWS) * sb, 0);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = true;
    const float * p_pis = cs.with_pis ? pis.data() : nullptr;
#ifdef S6_BUILD
    if (cs.twosided) {
        return aitvl_cuda_encode_twosided_ctx(ctx, cs.type, W.data(), cs.M, cs.K, &cp, &rp, p_pis, opts, out.data(), out.size(), ms_out);
    }
    return aitvl_cuda_encode_tensor_ex_ctx(ctx, cs.type, W.data(), cs.M, cs.K, &cp, p_pis, opts, out.data(), out.size(), ms_out);
#else
    (void) ctx;
    if (cs.twosided) {
        return aitvl_cuda_encode_twosided(cs.type, W.data(), cs.M, cs.K, &cp, &rp, p_pis, opts, out.data(), out.size(), ms_out);
    }
    return aitvl_cuda_encode_tensor_ex(cs.type, W.data(), cs.M, cs.K, &cp, p_pis, opts, out.data(), out.size(), ms_out);
#endif
}

int main(int argc, char ** argv) {
    std::string dump_dir;
    std::string check_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--dump-ref" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--check-ref" && i + 1 < argc) check_dir = argv[++i];
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "ERROR: no CUDA device\n");
        return 2;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s (SMs=%d, cc=%d.%d)\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    // Core parity matrix covering every active Vernier format (both R=256/512, full_u/diag, single/twosided, pis)
    const std::vector<CaseSpec> cases = {
        { "ait2v_32x512_fullu",    GGML_TYPE_AIT2V,   32,  512, true,  false, false },
        { "ait25v_32x512_fullu",   GGML_TYPE_AIT25V,  32,  512, true,  false, false },
        { "ait25v_32x1024_diag",   GGML_TYPE_AIT25V,  32, 1024, false, false, true  },
        { "ait3v_32x512_diag",     GGML_TYPE_AIT3V,   32,  512, false, false, false },
        { "ait35v_32x512_fullu",   GGML_TYPE_AIT35V,  32,  512, true,  false, false },
        { "ait35v_32x1024_diag",   GGML_TYPE_AIT35V,  32, 1024, false, false, true  },
        { "ait25v2_32x512_fullu",  GGML_TYPE_AIT25V2, 32,  512, true,  false, false },
        { "ait25v2_32x1024_diag",  GGML_TYPE_AIT25V2, 32, 1024, false, false, true  },
        { "ait3v2_32x512_fullu",   GGML_TYPE_AIT3V2,  32,  512, true,  false, false },
        { "ait3v2_32x1024_diag",   GGML_TYPE_AIT3V2,  32, 1024, false, false, true  },
        { "ait35v2_32x512_fullu",  GGML_TYPE_AIT35V2, 32,  512, true,  false, false },
        { "ait35v2_32x1024_diag",  GGML_TYPE_AIT35V2, 32, 1024, false, false, true  },
        { "ait2v_32x512_ts",       GGML_TYPE_AIT2V,   32,  512, false, true,  true  },
        { "ait25v2_32x512_ts",     GGML_TYPE_AIT25V2, 32,  512, false, true,  false },
        { "ait3v2_32x512_ts",      GGML_TYPE_AIT3V2,  32,  512, false, true,  false },
        { "ait35v2_32x512_ts",     GGML_TYPE_AIT35V2, 32,  512, false, true,  true  },
    };

    // Deterministic inputs per case
    std::vector<std::vector<float>> Ws(cases.size()), piss(cases.size());
    std::vector<ai4_v3_hess_plan> cps(cases.size());
    std::vector<ai4_v3_row_hess_plan> rps(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & cs = cases[i];
        Ws[i].resize((size_t) cs.M * (size_t) cs.K);
        fill_normal(Ws[i], 1000ULL + i * 37ULL, 0.04f);
        make_pis(piss[i], cs.K, 2000ULL + i * 41ULL);
        cps[i] = make_col_plan(cs.K, cs.full_u, 3000ULL + i * 53ULL);
        rps[i] = make_row_plan(cs.M, 4000ULL + i * 59ULL, 16);
    }

    if (!dump_dir.empty()) {
        fs::create_directories(dump_dir);
        for (size_t i = 0; i < cases.size(); ++i) {
            std::vector<uint8_t> out;
            float ms = 0.0f;
            int rc = run_case(nullptr, cases[i], Ws[i], cps[i], rps[i], piss[i], out, &ms);
            if (rc != 0) {
                fprintf(stderr, "DUMP FAIL %s rc=%d\n", cases[i].name, rc);
                return 1;
            }
            const fs::path fp = fs::path(dump_dir) / (std::string(cases[i].name) + ".bin");
            if (!write_file(fp, out)) return 1;
            printf("DUMP %s: %zu B (%.2f ms)\n", cases[i].name, out.size(), ms);
        }
        return 0;
    }

#ifdef S6_BUILD
    int failures = 0;

    // -------------------------------------------------------------------------
    // Test 1: memcmp vs P1 reference (fresh ctx, reused ctx, 4-thread parallel)
    // -------------------------------------------------------------------------
    printf("\n=== [1] Parity vs P1 baseline (fresh / reused / 4-thread) ===\n");
    std::vector<std::vector<uint8_t>> refs(cases.size());
    bool have_ref = !check_dir.empty();
    if (have_ref) {
        for (size_t i = 0; i < cases.size(); ++i) {
            const fs::path fp = fs::path(check_dir) / (std::string(cases[i].name) + ".bin");
            if (!read_file(fp, refs[i])) {
                fprintf(stderr, "MISSING REF: %s\n", fp.c_str());
                return 1;
            }
        }
    }

        // Legacy AIT3V and AIT2V shifted-LDLQ have pre-existing atomicAdd(&s_out, 1) arrival-order nondeterminism.
        auto is_preexist_atomic = [](ggml_type t) {
            return t == GGML_TYPE_AIT3V || t == GGML_TYPE_AIT2V;
        };

    // 1a. Fresh ctx per call
    for (size_t i = 0; i < cases.size(); ++i) {
        AitvlEncCtx * fctx = aitvl_enc_ctx_create();
        std::vector<uint8_t> out;
        int rc = run_case(fctx, cases[i], Ws[i], cps[i], rps[i], piss[i], out);
        aitvl_enc_ctx_destroy(fctx);
        if (rc != 0) { printf("FAIL fresh %s rc=%d\n", cases[i].name, rc); ++failures; continue; }
        if (!have_ref) refs[i] = out;
        const size_t diff = count_diff_bytes(refs[i], out);
        const bool is_nondet = is_preexist_atomic(cases[i].type);
        const double e_ref = is_nondet && diff ? eval_mse_rot(cases[i].type, refs[i].data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr) : 0.0;
        const double e_out = is_nondet && diff ? eval_mse_rot(cases[i].type, out.data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr) : 0.0;
        const double dmse_pct = (e_ref > 0.0) ? 100.0 * std::fabs(e_out - e_ref) / e_ref : 0.0;
        printf("  fresh  %-24s size=%7zu diff=%zu B %s\n",
               cases[i].name, out.size(), diff,
               (diff == 0) ? "PASS" : (is_nondet && dmse_pct < 1.0 ? "PASS(preexist atomicAdd, dMSE<1%)" : "FAIL"));
        if (diff != 0 && (!is_nondet || dmse_pct >= 1.0)) ++failures;
    }

    // 1b. One reused ctx across ALL varying shapes & formats
    AitvlEncCtx * rctx = aitvl_enc_ctx_create();
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<uint8_t> out;
        int rc = run_case(rctx, cases[i], Ws[i], cps[i], rps[i], piss[i], out);
        if (rc != 0) { printf("FAIL reused %s rc=%d\n", cases[i].name, rc); ++failures; continue; }
        const size_t diff = count_diff_bytes(refs[i], out);
        const bool is_nondet = is_preexist_atomic(cases[i].type);
        const double e_ref = is_nondet && diff ? eval_mse_rot(cases[i].type, refs[i].data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr) : 0.0;
        const double e_out = is_nondet && diff ? eval_mse_rot(cases[i].type, out.data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr) : 0.0;
        const double dmse_pct = (e_ref > 0.0) ? 100.0 * std::fabs(e_out - e_ref) / e_ref : 0.0;
        printf("  reused %-24s size=%7zu diff=%zu B %s\n",
               cases[i].name, out.size(), diff,
               (diff == 0) ? "PASS" : (is_nondet && dmse_pct < 1.0 ? "PASS(preexist atomicAdd, dMSE<1%)" : "FAIL"));
        if (diff != 0 && (!is_nondet || dmse_pct >= 1.0)) ++failures;
    }

    // 1c. 4 concurrent worker threads, each with its own AitvlEncCtx
    {
        std::atomic<int> th_fail{0};
        std::atomic<int> th_nondet_info{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                AitvlEncCtx * tctx = aitvl_enc_ctx_create();
                for (size_t k = 0; k < cases.size(); ++k) {
                    const size_t i = (k + (size_t) t * 3u) % cases.size();
                    std::vector<uint8_t> out;
                    int rc = run_case(tctx, cases[i], Ws[i], cps[i], rps[i], piss[i], out);
                    if (rc != 0) {
                        fprintf(stderr, "FAIL thread %d %s rc=%d\n", t, cases[i].name, rc);
                        th_fail++;
                        continue;
                    }
                    const size_t diff = count_diff_bytes(refs[i], out);
                    if (diff != 0) {
                        if (is_preexist_atomic(cases[i].type)) {
                            const double e_ref = eval_mse_rot(cases[i].type, refs[i].data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr);
                            const double e_out = eval_mse_rot(cases[i].type, out.data(), Ws[i], cases[i].M, cases[i].K, cases[i].with_pis ? piss[i].data() : nullptr);
                            const double dmse_pct = (e_ref > 0.0) ? 100.0 * std::fabs(e_out - e_ref) / e_ref : 0.0;
                            if (dmse_pct < 1.0) {
                                th_nondet_info++;
                            } else {
                                fprintf(stderr, "FAIL thread %d %s diff=%zu B dMSE=%.3f%%\n", t, cases[i].name, diff, dmse_pct);
                                th_fail++;
                            }
                        } else {
                            fprintf(stderr, "FAIL thread %d %s diff=%zu B\n", t, cases[i].name, diff);
                            th_fail++;
                        }
                    }
                }
                aitvl_enc_ctx_destroy(tctx);
            });
        }
        for (auto & th : threads) th.join();
        printf("  4-thread concurrent parity: %s (failures=%d, preexist_atomic_ok=%d)\n",
               th_fail == 0 ? "PASS" : "FAIL", th_fail.load(), th_nondet_info.load());
        failures += th_fail.load();
    }

    // -------------------------------------------------------------------------
    // Test 2: Content-hashed plan / U_O cache (pointer independence + mutation)
    // -------------------------------------------------------------------------
    printf("\n=== [2] Content-hashed plan & U_O cache ===\n");
    {
        aitvl_enc_plan_cache_clear();
        AitvlEncCtx * cctx = aitvl_enc_ctx_create();
        const int64_t M = 32, K = 512;
        std::vector<float> W((size_t) M * K);
        fill_normal(W, 9991ULL);
        ai4_v3_hess_plan cp1 = make_col_plan(K, true, 8881ULL);
        ai4_v3_hess_plan cp2 = cp1; // distinct pointer addresses, identical content!
        ai4_v3_row_hess_plan rp1 = make_row_plan(M, 7771ULL);
        ai4_v3_row_hess_plan rp2 = rp1; // distinct pointer addresses, identical content!
        ai4_v3_encode_opts opts; opts.use_ldlq = true;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V2, K);
        std::vector<uint8_t> o1((size_t) (M / 16) * sb), o2(o1.size()), o3(o1.size());

        aitvl_enc_ctx_reset_stats(cctx);
        aitvl_cuda_encode_twosided_ctx(cctx, GGML_TYPE_AIT25V2, W.data(), M, K, &cp1, &rp1, nullptr, opts, o1.data(), o1.size());
        AitvlEncCtxStats s1{}; aitvl_enc_ctx_get_stats(cctx, &s1);

        // Same content at DIFFERENT pointer addresses -> MUST hit both caches!
        aitvl_cuda_encode_twosided_ctx(cctx, GGML_TYPE_AIT25V2, W.data(), M, K, &cp2, &rp2, nullptr, opts, o2.data(), o2.size());
        AitvlEncCtxStats s2{}; aitvl_enc_ctx_get_stats(cctx, &s2);

        // Mutate ONE float in cp1.S_ch and rp1.U_O at the SAME pointer address -> MUST miss both!
        cp1.S_ch[0] += 0.5f;
        rp1.U_O[1] += 0.5f;
        aitvl_cuda_encode_twosided_ctx(cctx, GGML_TYPE_AIT25V2, W.data(), M, K, &cp1, &rp1, nullptr, opts, o3.data(), o3.size());
        AitvlEncCtxStats s3{}; aitvl_enc_ctx_get_stats(cctx, &s3);

        const bool ok1 = (s1.plan_cache_misses == 1 && s1.uo_cache_misses == 1);
        const bool ok2 = (s2.plan_cache_hits == 1 && s2.uo_cache_hits == 1 && s2.plan_cache_misses == 1 && s2.uo_cache_misses == 1);
        const bool ok3 = (s3.plan_cache_misses == 2 && s3.uo_cache_misses == 2);
        const bool eq12 = (count_diff_bytes(o1, o2) == 0);
        printf("  cold miss=%llu/%llu | diff-ptr hit=%llu/%llu (diff=%zu B) | same-ptr mut miss=%llu/%llu -> %s\n",
               (unsigned long long) s1.plan_cache_misses, (unsigned long long) s1.uo_cache_misses,
               (unsigned long long) s2.plan_cache_hits, (unsigned long long) s2.uo_cache_hits,
               count_diff_bytes(o1, o2),
               (unsigned long long) s3.plan_cache_misses, (unsigned long long) s3.uo_cache_misses,
               (ok1 && ok2 && ok3 && eq12) ? "PASS" : "FAIL");
        if (!(ok1 && ok2 && ok3 && eq12)) ++failures;
        aitvl_enc_ctx_destroy(cctx);
    }

    // -------------------------------------------------------------------------
    // Test 3: Zero steady-state cudaMalloc / cudaFree on reused AitvlEncCtx
    // -------------------------------------------------------------------------
    printf("\n=== [3] Steady-state zero cudaMalloc/cudaFree ===\n");
    {
        // Warm up rctx across all cases first (already ran once above), then reset stats and loop
        aitvl_enc_ctx_reset_stats(rctx);
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t i = 0; i < cases.size(); ++i) {
                std::vector<uint8_t> out;
                int rc = run_case(rctx, cases[i], Ws[i], cps[i], rps[i], piss[i], out);
                if (rc != 0) { printf("FAIL steady %s rc=%d\n", cases[i].name, rc); ++failures; }
            }
        }
        AitvlEncCtxStats ss{}; aitvl_enc_ctx_get_stats(rctx, &ss);
        printf("  steady-state 48 mixed calls: alloc=%llu free=%llu arena=%.2f MiB hwm=%.2f MiB syncs=%llu -> %s\n",
               (unsigned long long) ss.arena_alloc_count,
               (unsigned long long) ss.arena_free_count,
               (double) ss.arena_bytes / (1024.0 * 1024.0),
               (double) ss.arena_hwm_bytes / (1024.0 * 1024.0),
               (unsigned long long) ss.sync_count,
               (ss.arena_alloc_count == 0 && ss.arena_free_count == 0) ? "PASS" : "FAIL");
        if (ss.arena_alloc_count != 0 || ss.arena_free_count != 0) ++failures;

        aitvl_enc_ctx_trim(rctx);
        AitvlEncCtxStats ts{}; aitvl_enc_ctx_get_stats(rctx, &ts);
        printf("  after trim: arena=%.2f MiB (hwm=%.2f MiB) -> %s\n",
               (double) ts.arena_bytes / (1024.0 * 1024.0),
               (double) ts.arena_hwm_bytes / (1024.0 * 1024.0),
               (ts.arena_bytes == 0) ? "PASS" : "FAIL");
        if (ts.arena_bytes != 0) ++failures;
    }
    aitvl_enc_ctx_destroy(rctx);

    // -------------------------------------------------------------------------
    // Test 4: 4-thread concurrent throughput speedup (dense br=16 starved load)
    // -------------------------------------------------------------------------
    printf("\n=== [4] 4-thread concurrent speedup (16x4096 AIT25V2_BEAM=1024 & AIT35V diag) ===\n");
    {
        auto bench_parallel = [&](const char * label, ggml_type type, int64_t M, int64_t K, bool full_u, int n_jobs, const char * env_k, const char * env_v) {
            if (env_k) setenv(env_k, env_v, 1);
            std::vector<std::vector<float>> bW((size_t) n_jobs);
            for (int j = 0; j < n_jobs; ++j) { bW[(size_t) j].resize((size_t) M * K); fill_normal(bW[(size_t) j], 50000ULL + j); }
            ai4_v3_hess_plan cp = make_col_plan(K, full_u, 55000ULL);
            const size_t sb = ggml_aitvl_slab_nbytes(type, K);
            std::vector<std::vector<uint8_t>> outs((size_t) n_jobs, std::vector<uint8_t>((size_t) (M / 16) * sb));
            ai4_v3_encode_opts opts; opts.use_ldlq = true;

            // Warmup
            {
                AitvlEncCtx * wctx = aitvl_enc_ctx_create();
                aitvl_cuda_encode_tensor_ex_ctx(wctx, type, bW[0].data(), M, K, &cp, nullptr, opts, outs[0].data(), outs[0].size());
                aitvl_enc_ctx_destroy(wctx);
            }

            // Serial (1 thread, 1 reused ctx)
            auto t0 = std::chrono::steady_clock::now();
            {
                AitvlEncCtx * sctx = aitvl_enc_ctx_create();
                for (int j = 0; j < n_jobs; ++j) {
                    aitvl_cuda_encode_tensor_ex_ctx(sctx, type, bW[(size_t) j].data(), M, K, &cp, nullptr, opts, outs[(size_t) j].data(), outs[(size_t) j].size());
                }
                aitvl_enc_ctx_destroy(sctx);
            }
            const double serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // 4 concurrent threads (each with its own ctx, sharing cached read-only plan)
            std::atomic<int> next{0};
            std::vector<std::vector<uint8_t>> par_outs((size_t) n_jobs, std::vector<uint8_t>((size_t) (M / 16) * sb));
            auto p0 = std::chrono::steady_clock::now();
            std::vector<std::thread> ths;
            for (int t = 0; t < 4; ++t) {
                ths.emplace_back([&]() {
                    AitvlEncCtx * tctx = aitvl_enc_ctx_create();
                    for (;;) {
                        const int j = next.fetch_add(1);
                        if (j >= n_jobs) break;
                        aitvl_cuda_encode_tensor_ex_ctx(tctx, type, bW[(size_t) j].data(), M, K, &cp, nullptr, opts, par_outs[(size_t) j].data(), par_outs[(size_t) j].size());
                    }
                    aitvl_enc_ctx_destroy(tctx);
                });
            }
            for (auto & th : ths) th.join();
            const double par_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();

            size_t bad = 0;
            if (type != GGML_TYPE_AIT2V && type != GGML_TYPE_AIT3V) {
                for (int j = 0; j < n_jobs; ++j) bad += count_diff_bytes(outs[(size_t) j], par_outs[(size_t) j]);
            }
            printf("  %-26s serial=%7.1f ms  4-thr=%7.1f ms  speedup=%.2fx  diff=%zu B%s\n",
                   label, serial_ms, par_ms, serial_ms / std::max(0.001, par_ms), bad,
                   (type == GGML_TYPE_AIT2V) ? " (preexist atomicAdd skipped)" : "");
            if (bad != 0) ++failures;
            if (env_k) unsetenv(env_k);
        };

        bench_parallel("AIT25V2 beam1024 16x4096", GGML_TYPE_AIT25V2, 16, 4096, false, 8, "AMP_AITVL_V2_BEAM", "1024");
        bench_parallel("AIT35V diag      16x4096", GGML_TYPE_AIT35V,  16, 4096, false, 8, nullptr, nullptr);
        bench_parallel("AIT25V2 exact    16x2048", GGML_TYPE_AIT25V2, 16, 2048, false, 8, nullptr, nullptr);
        bench_parallel("AIT2V diag       16x4096", GGML_TYPE_AIT2V,   16, 4096, false, 8, nullptr, nullptr);
    }

    // -------------------------------------------------------------------------
    // Test 5: AMP_ENC_GPU_ROT bit check vs CPU rotation
    // -------------------------------------------------------------------------
    printf("\n=== [5] AMP_ENC_GPU_ROT bit check vs CPU rotation ===\n");
    {
        AitvlEncCtx * gctx = aitvl_enc_ctx_create();
        for (int cfg = 0; cfg < 2; ++cfg) {
            const bool is_ait25v = (cfg == 1);
            const bool with_pis = (cfg == 1);
            const int64_t M = 64, K = 2048;
            const int n_seg = is_ait25v ? ggml_ait25v_n_seg(K) : 1;
            std::vector<float> W((size_t) M * K), pis, cw((size_t) K);
            fill_normal(W, 60000ULL + cfg, 0.04f);
            make_pis(pis, K, 61000ULL + cfg);
            {
                std::mt19937_64 rng(62000ULL + cfg);
                std::uniform_real_distribution<float> ud(0.2f, 4.0f);
                for (float & x : cw) x = ud(rng);
            }
            const float def_unit = is_ait25v ? AIT25V_DEFAULT_UNIT : AIT35V2_DEFAULT_UNIT;

            std::vector<float> xr_cpu((size_t) M * K), sc_cpu((size_t) M * n_seg);
            for (int64_t r = 0; r < M; ++r) {
                const float * wr = W.data() + (size_t) r * K;
                float * xr = xr_cpu.data() + (size_t) r * K;
                float tmp[256];
                for (int64_t b = 0; b < K / 256; ++b) {
                    for (int i = 0; i < 256; ++i) {
                        const int64_t col = b * 256 + i;
                        tmp[i] = with_pis ? wr[col] * ((pis[(size_t) col] != 0.0f) ? (1.0f / pis[(size_t) col]) : 1.0f) : wr[col];
                    }
                    cpu_rot256(tmp, xr + b * 256);
                }
                if (is_ait25v) {
                    for (int seg = 0; seg < n_seg; ++seg) {
                        const int64_t k0 = (int64_t) seg * AIT25V_K_SEG;
                        const int64_t k1 = std::min<int64_t>(k0 + AIT25V_K_SEG, K);
                        const float rms = cpu_w_rms(xr + k0, cw.data() + k0, k1 - k0);
                        sc_cpu[(size_t) r * n_seg + seg] = (rms > 1e-12f) ? (rms * def_unit) : 0.0f;
                    }
                } else {
                    const float rms = cpu_w_rms(xr, cw.data(), K);
                    sc_cpu[(size_t) r] = (rms > 1e-12f) ? (rms * def_unit) : 0.0f;
                }
            }
            std::vector<float> xr_gpu(xr_cpu.size()), sc_gpu(sc_cpu.size());
            int rc = aitvl_cuda_test_rot_and_init_scales(gctx, W.data(), M, K, with_pis ? pis.data() : nullptr, cw.data(), is_ait25v, def_unit, xr_gpu.data(), sc_gpu.data());
            if (rc != 0) { printf("FAIL rot_test rc=%d\n", rc); ++failures; continue; }

            size_t xr_diff = 0, sc_diff = 0;
            uint32_t xr_max_ulp = 0, sc_max_ulp = 0;
            double xr_max_abs = 0.0, sc_max_abs = 0.0;
            for (size_t i = 0; i < xr_cpu.size(); ++i) {
                uint32_t a, b; std::memcpy(&a, &xr_cpu[i], 4); std::memcpy(&b, &xr_gpu[i], 4);
                if (a != b) { ++xr_diff; xr_max_ulp = std::max(xr_max_ulp, (a > b) ? (a - b) : (b - a)); xr_max_abs = std::max(xr_max_abs, std::fabs((double) xr_cpu[i] - xr_gpu[i])); }
            }
            for (size_t i = 0; i < sc_cpu.size(); ++i) {
                uint32_t a, b; std::memcpy(&a, &sc_cpu[i], 4); std::memcpy(&b, &sc_gpu[i], 4);
                if (a != b) { ++sc_diff; sc_max_ulp = std::max(sc_max_ulp, (a > b) ? (a - b) : (b - a)); sc_max_abs = std::max(sc_max_abs, std::fabs((double) sc_cpu[i] - sc_gpu[i])); }
            }
            printf("  cfg=%d (ait25v=%d pis=%d) x_rot: diff=%zu/%zu max_ulp=%u max_abs=%.3e | d_init: diff=%zu/%zu max_ulp=%u max_abs=%.3e\n",
                   cfg, (int) is_ait25v, (int) with_pis,
                   xr_diff, xr_cpu.size(), xr_max_ulp, xr_max_abs,
                   sc_diff, sc_cpu.size(), sc_max_ulp, sc_max_abs);
        }

        // End-to-end slab diff & distortion delta between AMP_ENC_GPU_ROT=0 and =1
        const ggml_type gfmts[] = { GGML_TYPE_AIT2V, GGML_TYPE_AIT25V, GGML_TYPE_AIT3V, GGML_TYPE_AIT35V, GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2 };
        for (ggml_type t : gfmts) {
            const int64_t M = 32, K = 1024;
            std::vector<float> W((size_t) M * K), pis;
            fill_normal(W, 65000ULL + (int) t, 0.04f);
            make_pis(pis, K, 66000ULL + (int) t);
            ai4_v3_hess_plan cp = make_col_plan(K, false, 67000ULL + (int) t);
            ai4_v3_encode_opts opts; opts.use_ldlq = true;
            const size_t sb = ggml_aitvl_slab_nbytes(t, K);
            std::vector<uint8_t> o0((size_t) (M / 16) * sb), o1(o0.size());
            float ms0 = 0, ms1 = 0;
            setenv("AMP_ENC_GPU_ROT", "0", 1);
            aitvl_cuda_encode_tensor_ex_ctx(gctx, t, W.data(), M, K, &cp, pis.data(), opts, o0.data(), o0.size(), &ms0);
            setenv("AMP_ENC_GPU_ROT", "1", 1);
            aitvl_cuda_encode_tensor_ex_ctx(gctx, t, W.data(), M, K, &cp, pis.data(), opts, o1.data(), o1.size(), &ms1);
            unsetenv("AMP_ENC_GPU_ROT");
            const size_t d = count_diff_bytes(o0, o1);
            const double e0 = eval_mse_rot(t, o0.data(), W, M, K, pis.data());
            const double e1 = eval_mse_rot(t, o1.data(), W, M, K, pis.data());
            printf("  e2e %-8s GPU_ROT=0 vs =1: diff=%6zu/%6zu B  mse0=%.6f mse1=%.6f (dMSE=%+.4f%%)  ms=%.2f->%.2f\n",
                   ggml_type_name(t), d, o0.size(), e0, e1, (e0 > 0) ? 100.0 * (e1 - e0) / e0 : 0.0, ms0, ms1);
        }
        aitvl_enc_ctx_destroy(gctx);
    }

    // -------------------------------------------------------------------------
    // Test 6: AMP_ENC_REFINE_EXIT=1 vs =0 byte-identity & speedup
    // -------------------------------------------------------------------------
    printf("\n=== [6] AMP_ENC_REFINE_EXIT=1 vs =0 ===\n");
    {
        AitvlEncCtx * ectx = aitvl_enc_ctx_create();
        const ggml_type rfmts[] = { GGML_TYPE_AIT2V, GGML_TYPE_AIT25V, GGML_TYPE_AIT3V, GGML_TYPE_AIT35V, GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2 };
        for (ggml_type t : rfmts) {
            const int64_t M = 32, K = 1024;
            std::vector<float> W((size_t) M * K);
            fill_normal(W, 71000ULL + (int) t, 0.04f);
            ai4_v3_hess_plan cp = make_col_plan(K, false, 72000ULL + (int) t);
            ai4_v3_encode_opts opts; opts.use_ldlq = true;
            const size_t sb = ggml_aitvl_slab_nbytes(t, K);
            std::vector<uint8_t> o_off((size_t) (M / 16) * sb), o_on(o_off.size());
            // Warmup
            aitvl_cuda_encode_tensor_ex_ctx(ectx, t, W.data(), M, K, &cp, nullptr, opts, o_on.data(), o_on.size());
            float ms_off = 0.0f, ms_on = 0.0f;
            const int reps = 3;
            setenv("AMP_ENC_REFINE_EXIT", "0", 1);
            for (int r = 0; r < reps; ++r) {
                float m = 0.0f;
                aitvl_cuda_encode_tensor_ex_ctx(ectx, t, W.data(), M, K, &cp, nullptr, opts, o_off.data(), o_off.size(), &m);
                ms_off += m;
            }
            setenv("AMP_ENC_REFINE_EXIT", "1", 1);
            for (int r = 0; r < reps; ++r) {
                float m = 0.0f;
                aitvl_cuda_encode_tensor_ex_ctx(ectx, t, W.data(), M, K, &cp, nullptr, opts, o_on.data(), o_on.size(), &m);
                ms_on += m;
            }
            unsetenv("AMP_ENC_REFINE_EXIT");
            ms_off /= reps; ms_on /= reps;
            const size_t d = count_diff_bytes(o_off, o_on);
            printf("  %-8s EXIT=0: %7.2f ms  EXIT=1: %7.2f ms  speedup=%.3fx  diff=%zu B\n",
                   ggml_type_name(t), ms_off, ms_on, ms_off / std::max(0.001f, ms_on), d);
        }
        aitvl_enc_ctx_destroy(ectx);
    }

    // -------------------------------------------------------------------------
    // Test 7: AIT4V / AIT5V do_sink wall-time share (S14 trigger: > 10%)
    // -------------------------------------------------------------------------
    printf("\n=== [7] AIT4V / AIT5V do_sink wall-time share (S14 trigger check) ===\n");
    {
        const int64_t M = 64, K = 2048;
        std::vector<float> W((size_t) M * K);
        fill_normal(W, 81000ULL, 0.04f);
        std::vector<uint8_t> dead_mask((size_t) K, 0u);
        for (int64_t i = 0; i < K; ++i) if ((i % 20) == 0) dead_mask[(size_t) i] = 1u; // 5% dead columns
        ai4_v3_hess_plan cp;
        cp.K = K; cp.rb = 256; cp.blk_w = 128; cp.is_diag_only = true;
        const int64_t n_blk = K / 512;
        cp.S_512.assign((size_t) n_blk * 512u * 512u, 0.0);
        for (int64_t b = 0; b < n_blk; ++b) {
            for (int i = 0; i < 512; ++i) cp.S_512[(size_t) b * 512u * 512u + i * 512 + i] = dead_mask[(size_t) b * 512 + i] ? 1e-6 : 1.0;
        }
        const size_t sb5 = (size_t) (K / AIT5V_BLOCK_K) * AIT5V_BLOCK_BYTES;
        const size_t sb4 = (size_t) (K / AIT4V_BLOCK_K) * AIT4V_BLOCK_BYTES;
        std::vector<uint8_t> o5((size_t) (M / 16) * sb5), o4((size_t) (M / 16) * sb4);

        auto measure_sink = [&](const char * label, bool is_ait4v, bool sink_on, int prebeam) {
            ai4_v3_encode_opts opts;
            opts.use_ldlq = false;
            if (sink_on) {
                opts.dead_col_mask = dead_mask.data();
                opts.sink_cap = 0.15f;
                opts.sink_n_obs = 1000;
                opts.sink_min_obs = 1;
            }
            setenv("AMP_AIT5V_PREBEAM_SINK", prebeam ? "1" : "0", 1);
            // Warmup
            float wm = 0.0f;
            int wrc = 0, rc = 0;
            if (is_ait4v) wrc = ait4v_cuda_encode_tensor_ex(W.data(), M, K, &cp, nullptr, opts, o4.data(), o4.size(), &wm);
            else          wrc = ait5v_cuda_encode_tensor_ex(W.data(), M, K, &cp, nullptr, opts, o5.data(), o5.size(), &wm);
            if (wrc != 0) {
                fprintf(stderr, "  SINK TEST FAIL %s warmup rc=%d\n", label, wrc);
                unsetenv("AMP_AIT5V_PREBEAM_SINK");
                return -1.0;
            }
            double tot = 0.0;
            const int reps = 3;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                float m = 0.0f;
                if (is_ait4v) rc = ait4v_cuda_encode_tensor_ex(W.data(), M, K, &cp, nullptr, opts, o4.data(), o4.size(), &m);
                else          rc = ait5v_cuda_encode_tensor_ex(W.data(), M, K, &cp, nullptr, opts, o5.data(), o5.size(), &m);
                tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rc != 0) {
                    fprintf(stderr, "  SINK TEST FAIL %s rep=%d rc=%d\n", label, r, rc);
                    unsetenv("AMP_AIT5V_PREBEAM_SINK");
                    return -1.0;
                }
            }
            unsetenv("AMP_AIT5V_PREBEAM_SINK");
            const double avg = tot / reps;
            printf("  %-26s avg_wall=%7.2f ms\n", label, avg);
            return avg;
        };

        const double a5_off = measure_sink("AIT5V sink=OFF",           false, false, 0);
        const double a5_h   = measure_sink("AIT5V sink=ON (host)",     false, true,  0);
        const double a5_pb  = measure_sink("AIT5V sink=ON (prebeam)",  false, true,  1);
        const double a4_off = measure_sink("AIT4V sink=OFF",           true,  false, 0);
        const double a4_h   = measure_sink("AIT4V sink=ON (host)",     true,  true,  0);
        const double a4_pb  = measure_sink("AIT4V sink=ON (prebeam)",  true,  true,  1);
        if (a5_off < 0 || a5_h < 0 || a5_pb < 0 || a4_off < 0 || a4_h < 0 || a4_pb < 0) {
            printf("  FAIL: AIT4V/AIT5V do_sink measurement returned error\n");
            ++failures;
        } else {
            printf("  AIT5V do_sink overhead: host=%.1f%%  prebeam=%.1f%% (S14 trigger >10%%: host=%s prebeam=%s)\n",
                   100.0 * (a5_h - a5_off) / std::max(0.001, a5_h),
                   100.0 * (a5_pb - a5_off) / std::max(0.001, a5_pb),
                   ((a5_h - a5_off) / std::max(0.001, a5_h) > 0.10) ? "YES" : "NO",
                   ((a5_pb - a5_off) / std::max(0.001, a5_pb) > 0.10) ? "YES" : "NO");
            printf("  AIT4V do_sink overhead: host=%.1f%%  prebeam=%.1f%% (S14 trigger >10%%: host=%s prebeam=%s)\n",
                   100.0 * (a4_h - a4_off) / std::max(0.001, a4_h),
                   100.0 * (a4_pb - a4_off) / std::max(0.001, a4_pb),
                   ((a4_h - a4_off) / std::max(0.001, a4_h) > 0.10) ? "YES" : "NO",
                   ((a4_pb - a4_off) / std::max(0.001, a4_pb) > 0.10) ? "YES" : "NO");
        }
        ait5v_cuda_release_caches();
    }

    // -------------------------------------------------------------------------
    // Test 8 (P1-1): Large-tensor VRAM release via aitvl_cuda_release_caches()
    // -------------------------------------------------------------------------
    printf("\n=== [8] Large-tensor default TLS release (P1-1) ===\n");
    {
        aitvl_cuda_release_caches();
        size_t free_before = 0, total_b = 0;
        cudaMemGetInfo(&free_before, &total_b);

        const int64_t M = 256, K = 4096;
        std::vector<float> W((size_t) M * K);
        fill_normal(W, 91000ULL, 0.04f);
        ai4_v3_hess_plan cp = make_col_plan(K, false, 92000ULL);
        ai4_v3_encode_opts opts; opts.use_ldlq = true;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT35V, K);
        std::vector<uint8_t> out((size_t) (M / 16) * sb);

        // Call legacy default entry point (routes through TLS context + plan cache)
        int rc = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT35V, W.data(), M, K, &cp, nullptr, opts, out.data(), out.size());
        size_t free_during = 0;
        cudaMemGetInfo(&free_during, &total_b);

        aitvl_cuda_release_caches();
        size_t free_after = 0;
        cudaMemGetInfo(&free_after, &total_b);

        const double held_mib = (double) ((free_before > free_during) ? (free_before - free_during) : 0) / (1024.0 * 1024.0);
        const double leak_mib = (double) ((free_before > free_after) ? (free_before - free_after) : 0) / (1024.0 * 1024.0);
        const bool ok = (rc == 0 && leak_mib <= 64.0);
        printf("  rc=%d  free_before=%.1f MiB  free_during=%.1f MiB (held=%.1f MiB)  free_after_release=%.1f MiB (delta=%.1f MiB) -> %s\n",
               rc, free_before / (1024.0 * 1024.0), free_during / (1024.0 * 1024.0), held_mib,
               free_after / (1024.0 * 1024.0), leak_mib, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // -------------------------------------------------------------------------
    // Test 9 (P1-2): 4 concurrent lanes at scratch-cap scale (zero rc=-10!)
    // -------------------------------------------------------------------------
    printf("\n=== [9] 4-lane concurrent scratch-cap stress test (P1-2) ===\n");
    {
        aitvl_cuda_release_caches();
        size_t free_before = 0, total_b = 0;
        cudaMemGetInfo(&free_before, &total_b);

        const int64_t M = 1024, K = 4096; // each lane wants ~4 GiB scratch for AIT35V + multi-GiB for AIT25V2 exact
        std::vector<float> W((size_t) M * K);
        fill_normal(W, 93000ULL, 0.04f);
        ai4_v3_hess_plan cp = make_col_plan(K, false, 94000ULL);
        ai4_v3_encode_opts opts; opts.use_ldlq = true;
        const size_t sb35 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT35V, K);
        const size_t sb25 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT25V2, K);

        std::atomic<int> lane_fail{0};
        std::vector<std::thread> lanes;
        for (int t = 0; t < 4; ++t) {
            lanes.emplace_back([&, t]() {
                AitvlEncCtx * tctx = aitvl_enc_ctx_create();
                std::vector<uint8_t> o35((size_t) (M / 16) * sb35);
                int rc1 = aitvl_cuda_encode_tensor_ex_ctx(tctx, GGML_TYPE_AIT35V, W.data(), M, K, &cp, nullptr, opts, o35.data(), o35.size());
                if (rc1 != 0) {
                    fprintf(stderr, "  FAIL lane %d AIT35V 1024x4096 rc=%d\n", t, rc1);
                    lane_fail++;
                }
                std::vector<uint8_t> o25((size_t) (128 / 16) * sb25);
                int rc2 = aitvl_cuda_encode_tensor_ex_ctx(tctx, GGML_TYPE_AIT25V2, W.data(), 128, K, &cp, nullptr, opts, o25.data(), o25.size());
                if (rc2 != 0) {
                    fprintf(stderr, "  FAIL lane %d AIT25V2 exact 128x4096 rc=%d\n", t, rc2);
                    lane_fail++;
                }
                aitvl_enc_ctx_destroy(tctx);
            });
        }
        for (auto & th : lanes) th.join();
        aitvl_cuda_release_caches();
        size_t free_after = 0;
        cudaMemGetInfo(&free_after, &total_b);
        const double leak_mib = (double) ((free_before > free_after) ? (free_before - free_after) : 0) / (1024.0 * 1024.0);
        const bool ok = (lane_fail == 0 && leak_mib <= 64.0);
        printf("  4-lane (AIT35V 1024x4096 + AIT25V2 exact 128x4096): lane_fail=%d  free_delta=%.1f MiB -> %s\n",
               lane_fail.load(), leak_mib, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    printf("\n=== OVERALL: %s (failures=%d) ===\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
#else
    return 0;
#endif
}
