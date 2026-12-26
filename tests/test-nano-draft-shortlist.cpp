// Unit & CPU integration test for Mistral 5 Nano draft-pass-only vocabulary shortlist
// (LLAMA_NANO_DRAFT_SHORTLIST=<K|file>, src/llama-nano-draft-shortlist.h).
//
// Verifies:
//   (a) Default-OFF env parsing (unset/0/off/false/no/none -> OFF = zero behavior change) and
//       safe fallback on invalid/out-of-range/malformed values.
//   (b) Head layout guards for AI8H_TEST (AI8H), BF16, Q8_0, F32, AI65NL, and rejection of
//       EXL3 / AIT* / misaligned / out-of-range / bad-stride heads.
//   (c) Real ggml_cgraph CPU execution of zero-copy ggml_view_2d prefix slices on AI8H, BF16,
//       Q8_0, and F32 (T = 1, 2, 4): view->data == full->data (0 extra weight bytes) and
//       bit-for-bit identical logits on rows [0, n_sel) vs full-vocab ggml_mul_mat.
//   (d) Real ggml_cgraph top-k and argmax remap through draft_vocab_ids back to original full
//       vocabulary IDs (both identity prefix [0..n_sel-1] and arbitrary non-prefix maps).
//   (e) Exact p/q rejection sampling (common_sampler_verify_pq, beat=false): zero distribution
//       drift across both shortlist tokens and non-shortlist tokens (q=0 -> full residual mass
//       p(j) - 0 = p(j), and 100% OOV target token emitted with probability 1 via residual).

#include "../src/llama-nano-draft-shortlist.h"
#include "../src/llama-mtp-vocab.h"
#include "sampling.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <stdlib.h>
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

static int g_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    }
}

// (a) Flag-OFF = zero behavior change, strict parser, invalid/out-of-range fallback
static void test_env_parsing_and_flag_off() {
    std::printf("[a] env parsing & flag-OFF\n");

    unsetenv("LLAMA_NANO_DRAFT_SHORTLIST");
    unsetenv("LLAMA_NANO_SHORTLIST_FORCE");
    unsetenv("LLAMA_DEFAULTS");
    check(llama_nano_draft_shortlist_env().mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "unset -> OFF");

    // Kill switches: LLAMA_NANO_SHORTLIST_FORCE=0 and LLAMA_DEFAULTS=legacy
    setenv("LLAMA_NANO_DRAFT_SHORTLIST", "65536", 1);
    setenv("LLAMA_NANO_SHORTLIST_FORCE", "0", 1);
    check(llama_nano_draft_shortlist_env().mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "LLAMA_NANO_SHORTLIST_FORCE=0 kills shortlist");
    unsetenv("LLAMA_NANO_SHORTLIST_FORCE");
    setenv("LLAMA_DEFAULTS", "legacy", 1);
    check(llama_nano_draft_shortlist_env().mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "LLAMA_DEFAULTS=legacy kills shortlist");
    setenv("LLAMA_NANO_SHORTLIST_FORCE", "1", 1);
    check(llama_nano_draft_shortlist_env().mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX &&
          llama_nano_draft_shortlist_env().prefix_k == 65536, "LLAMA_NANO_SHORTLIST_FORCE=1 overrides legacy");
    unsetenv("LLAMA_NANO_SHORTLIST_FORCE");
    unsetenv("LLAMA_DEFAULTS");
    unsetenv("LLAMA_NANO_DRAFT_SHORTLIST");

    const char * off_vals[] = { "", "   ", "0", " 0 ", "off", "OFF", "false", "FALSE", "no", "NO", "none", "NONE" };
    for (const char * v : off_vals) {
        setenv("LLAMA_NANO_DRAFT_SHORTLIST", v, 1);
        const auto c = llama_nano_draft_shortlist_env();
        check(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "off literal -> OFF");
    }

    const char * bad_vals[] = {
        "-1", "-32768", "1", "16", "63", "+1",
        "prefix:", "prefix:0", "prefix:32", "prefix:-64", "prefix:abc",
        "999999999999999999999999", "3000000000"
    };
    for (const char * v : bad_vals) {
        const auto c = llama_nano_draft_shortlist_parse(v);
        check(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_INVALID, "invalid numeric/prefix -> INVALID");
    }

    {
        const auto c1 = llama_nano_draft_shortlist_parse("32768");
        check(c1.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c1.prefix_k == 32768, "32768 -> PREFIX 32768");
        const auto c2 = llama_nano_draft_shortlist_parse("  65536  ");
        check(c2.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c2.prefix_k == 65536, "trimmed 65536 -> PREFIX 65536");
        const auto c3 = llama_nano_draft_shortlist_parse("prefix:49152");
        check(c3.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c3.prefix_k == 49152, "prefix:49152 -> PREFIX 49152");
        const auto c4 = llama_nano_draft_shortlist_parse("PREFIX:64");
        check(c4.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c4.prefix_k == 64, "PREFIX:64 -> PREFIX 64");
    }

    {
        const auto cf = llama_nano_draft_shortlist_parse("/path/to/nano_32k.txt");
        check(cf.mode == LLAMA_NANO_DRAFT_SHORTLIST_FILE && cf.file_path == "/path/to/nano_32k.txt", "path -> FILE");
        const auto cf2 = llama_nano_draft_shortlist_parse("  shortlist_v1.map  ");
        check(cf2.mode == LLAMA_NANO_DRAFT_SHORTLIST_FILE && cf2.file_path == "shortlist_v1.map", "trimmed path -> FILE");
    }

    // Prefix ID builder bounds
    check(llama_nano_draft_shortlist_build_prefix_ids(32, 262144).empty(), "build_prefix_ids rejects K < 64");
    check(llama_nano_draft_shortlist_build_prefix_ids(262144, 262144).empty(), "build_prefix_ids rejects K == n_vocab");
    check(llama_nano_draft_shortlist_build_prefix_ids(300000, 262144).empty(), "build_prefix_ids rejects K > n_vocab");
    auto ids = llama_nano_draft_shortlist_build_prefix_ids(128, 262144);
    check(ids.size() == 128 && llama_nano_draft_shortlist_is_identity_prefix(ids.data(), (int64_t) ids.size()),
          "build_prefix_ids(128) is exact identity 0..127");
    ids[5] = 999;
    check(!llama_nano_draft_shortlist_is_identity_prefix(ids.data(), (int64_t) ids.size()),
          "non-identity ids rejected by is_identity_prefix");

    // Malformed shortlist file parser safety
    {
        std::istringstream bad("not-a-valid-header 100 10\n");
        bool threw = false;
        try {
            (void) llama_mtp_vocab_read(bad, 262144);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "llama_mtp_vocab_read rejects malformed header");
    }
    {
        std::istringstream oob("llama-mtp-vocab-v1 262144 2\n0 999999\n");
        bool threw = false;
        try {
            (void) llama_mtp_vocab_read(oob, 262144);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "llama_mtp_vocab_read rejects out-of-range id");
    }

    unsetenv("LLAMA_NANO_DRAFT_SHORTLIST");
}

// (b) Layout eligibility for AI8H_TEST / AI8H, BF16, Q8_0, F32, AI65NL, and unsafe types
static void test_layout_guards() {
    std::printf("[b] head layout eligibility guards\n");

    const int64_t K = 3072;
    const int64_t N = 262144;
    const char * why = nullptr;

    // AI8H_TEST (== AI8H): shipped Nano 3.4 output head
    const size_t ai8h_nb1 = ggml_row_size(GGML_TYPE_AI8H_TEST, K);
    check(llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, 32768, ai8h_nb1, &why),
          "AI8H_TEST 32768 accepted");
    check(llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, 65536, ai8h_nb1, &why),
          "AI8H_TEST 65536 accepted");
    check(!llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, 32769, ai8h_nb1, &why),
          "AI8H_TEST misaligned n_sel % 16 != 0 rejected");
    check(!llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, 32, ai8h_nb1, &why),
          "AI8H_TEST n_sel < 64 rejected");
    check(!llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, N, ai8h_nb1, &why),
          "AI8H_TEST n_sel == N rejected");
    check(!llama_nano_draft_shortlist_prefix_type_ok(GGML_TYPE_AI8H_TEST, K, N, 32768, ai8h_nb1 + 16, &why),
          "AI8H_TEST non-contiguous nb1 rejected");

    // BF16, F16, Q8_0, Q6_K, F32, AI65NL, self-contained local-slab AIT4_U / AIT5_U
    const ggml_type ok_types[] = {
        GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K,
        GGML_TYPE_AI65NL, GGML_TYPE_AIT4_U, GGML_TYPE_AIT5_U
    };
    for (ggml_type t : ok_types) {
        const size_t nb1 = ggml_row_size(t, K);
        check(llama_nano_draft_shortlist_prefix_type_ok(t, K, N, 32768, nb1, &why), "supported head type accepted");
        check(!llama_nano_draft_shortlist_prefix_type_ok(t, K, N, N, nb1, &why), "n_sel == N rejected");
        check(!llama_nano_draft_shortlist_prefix_type_ok(t, K, N, 32768, nb1 + 4, &why), "bad nb1 rejected");
        check(!llama_nano_draft_shortlist_prefix_type_ok(t, K, N, 32776, nb1, &why),
              "n_sel % 16 != 0 rejected (CPU repack / AMX row interleave)");
        if (llama_is_ai_local_slab_type(t)) {
            check(!llama_nano_draft_shortlist_prefix_type_ok(t, K, N, 32769, nb1, &why),
                  "16-row local-slab head rejects n_sel % 16 != 0");
        }
    }

    // Unsafe formats MUST be rejected (AIT2/3/4 have global column-scale side tables; EXL3 has 128-row Hadamard blocks)
    const ggml_type bad_types[] = { GGML_TYPE_AIT2, GGML_TYPE_AIT3, GGML_TYPE_AIT4, GGML_TYPE_EXL3_4 };
    for (ggml_type t : bad_types) {
        const size_t nb1 = ggml_row_size(t, K);
        check(!llama_nano_draft_shortlist_prefix_type_ok(t, K, N, 32768, nb1, &why),
              "global-table/EXL3 head rejected for prefix view");
    }
}

// (c) Real ggml_cgraph zero-copy prefix view execution on CPU: AI8H, BF16, Q8_0, F32
static void test_zero_copy_prefix_matmul_cpu(ggml_backend_t cpu, ggml_type wtype, const char * label) {
    const int64_t K     = 256;
    const int64_t N     = 256;
    const int64_t n_sel = 96; // multiple of 16, >= 64, < N
    const int64_t T_vals[] = { 1, 2, 4 };

    std::mt19937 rng(12345 + (uint32_t) wtype);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> w_f32((size_t) N * K);
    for (float & v : w_f32) {
        v = nd(rng);
    }

    const size_t w_nbytes = ggml_row_size(wtype, K) * (size_t) N;
    std::vector<uint8_t> w_raw(w_nbytes);
    if (wtype == GGML_TYPE_F32) {
        std::memcpy(w_raw.data(), w_f32.data(), w_nbytes);
    } else {
        ggml_quantize_init(wtype);
        const size_t qbytes = ggml_quantize_chunk(wtype, w_f32.data(), w_raw.data(), 0, N, K, nullptr);
        check(qbytes == w_nbytes, "quantize_chunk byte count matches tensor size");
    }

    // Allocate persistent weight tensor on CPU backend
    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * W = ggml_new_tensor_2d(wctx, wtype, K, N);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    check(wbuf != nullptr, "allocated weight buffer");
    ggml_backend_tensor_set(W, w_raw.data(), 0, w_nbytes);

    const char * why = nullptr;
    check(llama_nano_draft_shortlist_prefix_type_ok(W->type, W->ne[0], W->ne[1], n_sel, W->nb[1], &why),
          "prefix_type_ok accepts test tensor");

    for (int64_t T : T_vals) {
        std::vector<float> x_f32((size_t) T * K);
        for (float & v : x_f32) {
            v = nd(rng);
        }

        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * X = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, T);
        ggml_tensor * W_sub = ggml_view_2d(gctx, W, W->ne[0], n_sel, W->nb[1], 0);
        ggml_tensor * Y_full = ggml_mul_mat(gctx, W, X);     // [N, T]
        ggml_tensor * Y_sub  = ggml_mul_mat(gctx, W_sub, X); // [n_sel, T]

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, Y_full);
        ggml_build_forward_expand(gf, Y_sub);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        check(ggml_gallocr_alloc_graph(allocr, gf), "gallocr alloc graph");
        check(W_sub->data == W->data, "zero-copy view shares exact weight pointer (0 extra weight bytes)");

        ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
        check(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU graph compute success");

        std::vector<float> out_full((size_t) T * N);
        std::vector<float> out_sub((size_t) T * n_sel);
        ggml_backend_tensor_get(Y_full, out_full.data(), 0, out_full.size() * sizeof(float));
        ggml_backend_tensor_get(Y_sub,  out_sub.data(),  0, out_sub.size()  * sizeof(float));

        float max_diff = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < n_sel; ++r) {
                const float a = out_full[(size_t) t * N + r];
                const float b = out_sub[(size_t) t * n_sel + r];
                max_diff = std::max(max_diff, std::fabs(a - b));
            }
        }
        std::printf("  [c] %s T=%lld: max|Y_sub - Y_full[0..%lld)| = %.9g\n",
                    label, (long long) T, (long long) n_sel, max_diff);
        check(max_diff == 0.0f, "zero-copy prefix view logits bit-identical to full head");

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// (d) Token ID remapping via ggml_top_k + ggml_get_rows(ids_map) and ggml_argmax + ggml_get_rows
static void test_token_id_remap_graph(ggml_backend_t cpu) {
    std::printf("[d] shortlist top-k & argmax token ID remap back to full vocab IDs\n");

    const int64_t n_sel = 128;
    const int32_t top_k = 10;

    auto run_case = [&](const char * name, const std::vector<int32_t> & ids_map) {
        std::vector<float> logits((size_t) n_sel, -10.0f);
        // Set 10 distinct peak compact indices with strictly decreasing logits
        const int32_t peak_pos[10] = { 127, 0, 64, 17, 93, 5, 42, 88, 11, 73 };
        for (int i = 0; i < top_k; ++i) {
            logits[(size_t) peak_pos[i]] = 20.0f - (float) i * 1.5f;
        }

        ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);

        ggml_tensor * t_logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_sel);
        ggml_tensor * t_ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_sel);

        // Mirrors llama-sampler.cpp (llama_sampler_top_k_backend_apply) + llama-graph.cpp (build_sampling)
        ggml_tensor * t_topk = ggml_top_k(ctx, t_logits, top_k); // compact indices [top_k]
        ggml_tensor * t_ids_2d = ggml_reshape_2d(ctx, t_ids, 1, n_sel);
        ggml_tensor * t_mapped_topk = ggml_reshape_1d(ctx, ggml_get_rows(ctx, t_ids_2d, t_topk), top_k);

        ggml_tensor * t_logits_2d = ggml_reshape_2d(ctx, t_logits, 1, n_sel);
        ggml_tensor * t_mapped_vals = ggml_reshape_1d(ctx, ggml_get_rows(ctx, t_logits_2d, t_topk), top_k);

        ggml_tensor * t_argmax = ggml_argmax(ctx, t_logits);
        ggml_tensor * t_mapped_argmax = ggml_reshape_1d(ctx, ggml_get_rows(ctx, t_ids_2d, t_argmax), 1);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t_mapped_topk);
        ggml_build_forward_expand(gf, t_mapped_vals);
        ggml_build_forward_expand(gf, t_mapped_argmax);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        check(ggml_gallocr_alloc_graph(allocr, gf), "remap graph alloc");
        ggml_backend_tensor_set(t_logits, logits.data(), 0, logits.size() * sizeof(float));
        ggml_backend_tensor_set(t_ids, ids_map.data(), 0, ids_map.size() * sizeof(int32_t));
        check(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "remap graph compute");

        std::vector<int32_t> out_ids(top_k);
        std::vector<float>   out_vals(top_k);
        int32_t out_argmax = -1;
        ggml_backend_tensor_get(t_mapped_topk, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_get(t_mapped_vals, out_vals.data(), 0, out_vals.size() * sizeof(float));
        ggml_backend_tensor_get(t_mapped_argmax, &out_argmax, 0, sizeof(int32_t));

        check(out_argmax == ids_map[(size_t) peak_pos[0]], "argmax maps to exact original full-vocab ID");

        // Sort top-k by logit descending (ggml_top_k may return top-k in arbitrary order)
        std::vector<std::pair<float, int32_t>> got(top_k);
        for (int i = 0; i < top_k; ++i) {
            got[(size_t) i] = { out_vals[(size_t) i], out_ids[(size_t) i] };
        }
        std::sort(got.begin(), got.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

        bool all_match = true;
        for (int i = 0; i < top_k; ++i) {
            const int32_t expect_id  = ids_map[(size_t) peak_pos[i]];
            const float   expect_val = 20.0f - (float) i * 1.5f;
            if (got[(size_t) i].second != expect_id || std::fabs(got[(size_t) i].first - expect_val) > 1e-6f) {
                all_match = false;
            }
        }
        std::printf("  [d] %s: argmax=%d (expect %d), top-%d remap exact=%s\n",
                    name, out_argmax, ids_map[(size_t) peak_pos[0]], top_k, all_match ? "YES" : "NO");
        check(all_match, "all top-k shortlist candidates map cleanly back to original vocab IDs");

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
    };

    // Case 1: Identity prefix [0..127]
    auto prefix_ids = llama_nano_draft_shortlist_build_prefix_ids(n_sel, 262144);
    run_case("identity-prefix [0..127]", prefix_ids);

    // Case 2: Non-prefix arbitrary high full-vocab IDs (spanning Tekken 262K range)
    std::vector<int32_t> custom_ids((size_t) n_sel);
    for (int64_t i = 0; i < n_sel; ++i) {
        custom_ids[(size_t) i] = (int32_t) (262143 - i * 1999);
    }
    run_case("non-prefix arbitrary Tekken IDs", custom_ids);
}

// Helper: sample from discrete candidate distribution using rng
static llama_token draw_categorical(const std::vector<llama_token_data> & dist, std::mt19937 & rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u = u01(rng);
    double acc = 0.0;
    for (const auto & c : dist) {
        acc += (double) c.p;
        if (u < acc) {
            return c.id;
        }
    }
    return dist.back().id;
}

// (e) Exact p/q verification with shortlisted draft q vs full-vocab target p
static void test_pq_exact_distribution() {
    std::printf("[e] exact p/q rejection sampling with shortlist (q=0 on non-shortlist tokens)\n");

    auto run_mc = [&](const char * label,
                      std::vector<llama_token_data> p_vec,
                      std::vector<llama_token_data> q_vec,
                      int n_trials) {
        // Normalize p and q to sum to 1.0
        double sp = 0.0, sq = 0.0;
        for (const auto & c : p_vec) sp += c.p;
        for (const auto & c : q_vec) sq += c.p;
        for (auto & c : p_vec) c.p = (float) (c.p / sp);
        for (auto & c : q_vec) c.p = (float) (c.p / sq);

        // Compute theoretical acceptance rate sum_i min(p(i), q(i))
        std::unordered_map<llama_token, double> q_map;
        for (const auto & c : q_vec) q_map[c.id] = c.p;
        double expected_accept = 0.0;
        for (const auto & c : p_vec) {
            expected_accept += std::min((double) c.p, q_map[c.id]);
        }

        llama_token_data_array p_arr{ p_vec.data(), p_vec.size(), -1, true };
        std::mt19937 rng_d(1001), rng_x(2002), rng_v(3003);
        common_sampler_pq_stats stats{};
        std::unordered_map<llama_token, int64_t> counts;
        int64_t accepted = 0;

        for (int t = 0; t < n_trials; ++t) {
            const llama_token d = draw_categorical(q_vec, rng_d);
            const llama_token x = draw_categorical(p_vec, rng_x);
            const auto res = common_sampler_verify_pq(p_arr, q_vec, d, x, rng_v, /*beat=*/false, stats);
            if (res.accepted) {
                ++accepted;
            }
            counts[res.id]++;
        }

        const double emp_accept = (double) accepted / (double) n_trials;
        double max_abs_err = 0.0;
        double kl = 0.0;
        for (const auto & c : p_vec) {
            const double phat = (double) counts[c.id] / (double) n_trials;
            max_abs_err = std::max(max_abs_err, std::fabs(phat - (double) c.p));
            if (c.p > 0.0f && phat > 0.0) {
                kl += (double) c.p * std::log((double) c.p / phat);
            }
        }
        // Check zero mass leaked to tokens outside support(p)
        int64_t outside_p = 0;
        std::unordered_map<llama_token, bool> in_p;
        for (const auto & c : p_vec) in_p[c.id] = true;
        for (const auto & kv : counts) {
            if (!in_p[kv.first]) outside_p += kv.second;
        }

        std::printf("  [e] %s (|p|=%zu, |q|=%zu, N=%d): accept=%.4f (theory %.4f), max|phat-p|=%.5f, KL=%.6g, outside_p=%lld\n",
                    label, p_vec.size(), q_vec.size(), n_trials, emp_accept, expected_accept, max_abs_err, kl, (long long) outside_p);
        check(outside_p == 0, "zero tokens emitted outside target support");
        check(std::fabs(emp_accept - expected_accept) < 0.004, "empirical acceptance matches theory sum min(p,q)");
        check(max_abs_err < 0.004, "empirical distribution matches exact target p (incl. non-shortlist tokens)");
        check(kl < 0.0002, "KL(p || phat) near zero");
    };

    // Case e1: Wide top-20 p & top-20 shortlisted q (exercises use_q_hash == true in common_sampler_verify_pq_impl!)
    // Non-shortlist tokens 100000, 150000, 262143 carry 40% of target probability mass with q == 0!
    {
        std::vector<llama_token_data> p_vec;
        // 17 shortlist tokens (IDs 10..26, total mass 0.60)
        for (int i = 0; i < 17; ++i) {
            p_vec.push_back({ 10 + i, 0.0f, (i == 0) ? 0.20f : 0.025f });
        }
        // 3 non-shortlist tokens (IDs >= 32768, total mass 0.40, q == 0)
        p_vec.push_back({ 100000, 0.0f, 0.22f });
        p_vec.push_back({ 150000, 0.0f, 0.13f });
        p_vec.push_back({ 262143, 0.0f, 0.05f });

        // 20 shortlisted draft tokens (IDs 10..29, strictly inside [0, 32768), renormalized to sum 1.0)
        std::vector<llama_token_data> q_vec;
        for (int i = 0; i < 20; ++i) {
            q_vec.push_back({ 10 + i, 0.0f, (i == 0) ? 0.35f : (i < 17 ? 0.035f : 0.0183333f) });
        }
        run_mc("wide-hash (40% OOV mass)", p_vec, q_vec, 400000);
    }

    // Case e2: Small support (exercises linear scan path use_q_hash == false) + non-prefix high vocab IDs
    {
        std::vector<llama_token_data> p_vec = {
            { 5,      0.0f, 0.25f }, // in shortlist
            { 180000, 0.0f, 0.20f }, // in non-prefix shortlist
            { 262140, 0.0f, 0.15f }, // in non-prefix shortlist
            { 99999,  0.0f, 0.25f }, // NOT in shortlist (q = 0)
            { 250001, 0.0f, 0.10f }, // NOT in shortlist (q = 0)
            { 42,     0.0f, 0.05f }, // NOT in shortlist (q = 0)
        };
        std::vector<llama_token_data> q_vec = {
            { 5,      0.0f, 0.40f },
            { 180000, 0.0f, 0.30f },
            { 262140, 0.0f, 0.20f },
            { 7,      0.0f, 0.10f }, // drafted token with p = 0 (always rejected!)
        };
        run_mc("small-linear + non-prefix IDs", p_vec, q_vec, 400000);
    }

    // Case e3: Deterministic 100% OOV target token (p(200001) = 1.0, q(200001) = 0.0)
    // Every draft token from shortlist must be rejected and 200001 emitted via residual with prob 1.
    {
        std::vector<llama_token_data> p_vec = { { 200001, 0.0f, 1.0f } };
        std::vector<llama_token_data> q_vec = {
            { 0,  0.0f, 0.5f },
            { 10, 0.0f, 0.3f },
            { 63, 0.0f, 0.2f },
        };
        llama_token_data_array p_arr{ p_vec.data(), p_vec.size(), -1, true };
        std::mt19937 rng_d(4004), rng_v(5005);
        common_sampler_pq_stats stats{};
        int accepted = 0, emitted_oov = 0;
        for (int t = 0; t < 1000; ++t) {
            const llama_token d = draw_categorical(q_vec, rng_d);
            const auto res = common_sampler_verify_pq(p_arr, q_vec, d, 200001, rng_v, /*beat=*/false, stats);
            if (res.accepted) ++accepted;
            if (res.id == 200001) ++emitted_oov;
        }
        std::printf("  [e] 100%% OOV target token 200001: accepted=%d/1000 (expect 0), emitted_200001=%d/1000 (expect 1000)\n",
                    accepted, emitted_oov);
        check(accepted == 0 && emitted_oov == 1000, "100% OOV target token always emitted via residual");
    }
}

int main() {
    test_env_parsing_and_flag_off();
    test_layout_guards();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    check(cpu != nullptr, "ggml_backend_cpu_init");
    if (cpu != nullptr) {
        ggml_backend_cpu_set_n_threads(cpu, 2);
        std::printf("[c] zero-copy ggml_view_2d prefix matmul parity on CPU\n");
        test_zero_copy_prefix_matmul_cpu(cpu, GGML_TYPE_AI8H_TEST, "AI8H_TEST");
        test_zero_copy_prefix_matmul_cpu(cpu, GGML_TYPE_BF16,      "BF16");
        test_zero_copy_prefix_matmul_cpu(cpu, GGML_TYPE_Q8_0,      "Q8_0");
        test_zero_copy_prefix_matmul_cpu(cpu, GGML_TYPE_F32,       "F32");
        test_token_id_remap_graph(cpu);
        ggml_backend_free(cpu);
    }

    test_pq_exact_distribution();

    if (g_fail == 0) {
        std::printf("ALL NANO-DRAFT-SHORTLIST TESTS PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d checks\n", g_fail);
    return 1;
}
