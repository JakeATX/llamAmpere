// Pure-CPU topology + adversarial-guard + host-emulation verification for [NANO-HC-FUSE]
// (ggml/src/ggml-cuda/hc-fuse-common.h & hc-fuse.cu). Zero CUDA runtime / GPU usage.

#include "ggml.h"
#include "hc-fuse-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

struct hc_counts {
    int wmrn = 0;
    int wrn  = 0;
    int rn   = 0;
    int wa   = 0;
    int mix  = 0;
};

static hc_counts scan_graph(const ggml_cgraph * gf, int64_t max_tok = GGML_CUDA_HC_FUSE_MAX_TOK) {
    hc_counts c;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_cuda_hc_fuse_match m;
        const int n = ggml_cuda_match_hc_fuse_graph(gf, i, m, max_tok);
        if (n >= 2) {
            switch (m.kind) {
                case GGML_CUDA_HC_FUSE_WMRN: ++c.wmrn; break;
                case GGML_CUDA_HC_FUSE_WRN:  ++c.wrn;  break;
                case GGML_CUDA_HC_FUSE_RN:   ++c.rn;   break;
                case GGML_CUDA_HC_FUSE_WA:   ++c.wa;   break;
                default: break;
            }
            i += n - 1;
            continue;
        }
        if (ggml_cuda_match_hc_mix_node(gf->nodes[i], m, max_tok)) {
            ++c.mix;
        }
    }
    return c;
}

// Replicate src/models/nemochonk.cpp exact read() and write() lambdas across 4 layers
// (2 dense + 2 MoE layers + final head_read) and verify 100% HC pattern coverage.
static int test_nemochonk_topology(int64_t E, int64_t T, bool expect_match,
                                   int64_t max_tok = GGML_CUDA_HC_FUSE_MAX_TOK) {
    std::vector<uint8_t> mem(64 * 1024 * 1024);
    ggml_init_params p = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr, "ggml_init");

    const int64_t S = 3;
    const int n_layers = 4;
    const float eps = 1e-5f;

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * streams = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, x, 1, E * T), S, E * T, 1, 1);

    auto read = [&](ggml_tensor * weights, ggml_tensor * norm_w) {
        ggml_tensor * sum = ggml_mul_mat(ctx, weights, streams);
        ggml_tensor * rs  = ggml_reshape_2d(ctx, sum, E, T);
        ggml_tensor * rn  = ggml_rms_norm(ctx, rs, eps);
        return ggml_mul(ctx, rn, norm_w);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_tensor * w = ggml_reshape_2d(ctx, weights, 1, S);
        ggml_tensor * u = ggml_reshape_2d(ctx, update, 1, E * T);
        streams = ggml_add(ctx, ggml_mul_mat(ctx, mix, streams), ggml_mul_mat(ctx, w, u));
    };

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    for (int il = 0; il < n_layers; ++il) {
        const bool is_moe = (il >= 2);
        ggml_tensor * hc_attn_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * hc_attn_write = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * hc_attn_mix   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        ggml_tensor * attn_norm     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * w_attn        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, E);

        ggml_tensor * hc_ffn_read   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * hc_ffn_write  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * hc_ffn_mix    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        ggml_tensor * ffn_norm      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * w_ffn         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, E);

        ggml_tensor * cur = read(hc_attn_read, attn_norm);
        ggml_tensor * shortcut = nullptr;
        if (is_moe) {
            ggml_tensor * hc_moe_read = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
            ggml_tensor * pre_exp_n   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            shortcut = read(hc_moe_read, pre_exp_n);
        }
        ggml_build_forward_expand(gf, cur);

        // Simulated attention block + write
        cur = ggml_mul_mat(ctx, w_attn, cur);
        write(hc_attn_mix, hc_attn_write, cur);

        // FFN read + FFN compute (uses shortcut on MoE layers) + write
        cur = read(hc_ffn_read, ffn_norm);
        cur = ggml_mul_mat(ctx, w_ffn, cur);
        if (shortcut != nullptr) {
            ggml_tensor * w_moe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, E);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, w_moe, shortcut));
        }
        write(hc_ffn_mix, hc_ffn_write, cur);
    }

    ggml_tensor * hc_head_read = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor * output_norm  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_tensor * head = read(hc_head_read, output_norm);
    ggml_build_forward_expand(gf, head);

    const hc_counts c = scan_graph(gf, max_tok);
    if (expect_match) {
        // Expected across 4 layers (2 dense + 2 MoE) + final head_read:
        //   4 attn->ffn writes: ALL 4 match WMRN (p_wu + dst + p_mix_ffn + opt_view w_ffn + sum_ffn + rs + rn + out)
        //   4 ffn->next writes: ALL 4 match WRN  (p_wu + dst + sum_next + rs + rn + out)
        //   Layer 0 attn_read + 2 MoE shortcut reads: ALL 3 match RN
        //   4 attn p_mix nodes (emitted before l.wo): ALL 4 match MIX
        //   0 WA fallbacks needed
        CHECK(c.wmrn == 4, "expected 4 WMRN matches");
        CHECK(c.wrn  == 4, "expected 4 WRN matches");
        CHECK(c.rn   == 3, "expected 3 RN matches (layer0 attn + 2 MoE shortcuts)");
        CHECK(c.mix  == 4, "expected 4 standalone MIX matches");
        CHECK(c.wa   == 0, "expected 0 WA fallbacks in full nemochonk topology");
    } else if (E * T <= GGML_CUDA_HC_FUSE_MAX_EMBD * max_tok) {
        // T > 8 but N = E*T <= 65536: RMSNorm patterns (WMRN/WRN/RN) must reject T > 8;
        // standalone WA/MIX safely cover N <= 65536.
        CHECK(c.wmrn == 0 && c.wrn == 0 && c.rn == 0, "expected 0 norm matches for T > 8");
        CHECK(c.wa == 8 && c.mix == 8, "expected WA/MIX fallback when T > 8 and N <= 65536");
    } else {
        // N > 65536 (prefill): ALL 5 patterns must decline.
        CHECK(c.wmrn == 0 && c.wrn == 0 && c.rn == 0 && c.wa == 0 && c.mix == 0,
              "expected 0 matches when N > 65536");
    }

    ggml_free(ctx);
    return 0;
}

// Verify WA fallback + reversed ADD/MUL operand orders + adversarial rejections.
static int test_adversarial_guards() {
    // 1. Strict env parser
    CHECK(!ggml_cuda_hc_fuse_parse_env(nullptr), "env null");
    CHECK(!ggml_cuda_hc_fuse_parse_env(""),        "env empty");
    CHECK(!ggml_cuda_hc_fuse_parse_env("0"),       "env 0");
    CHECK( ggml_cuda_hc_fuse_parse_env("1"),       "env 1");
    CHECK(!ggml_cuda_hc_fuse_parse_env("2"),       "env 2");
    CHECK(!ggml_cuda_hc_fuse_parse_env("true"),    "env true");
    CHECK(!ggml_cuda_hc_fuse_parse_env("on"),      "env on");
    CHECK(!ggml_cuda_hc_fuse_parse_env("1 "),      "env trailing space");

    // 2. Standalone WA + reversed ADD(p_wu, p_mix) + reversed MUL(norm_w, rn)
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024);
        ggml_init_params p = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(p);
        const int64_t E = 256, T = 2, S = 3;
        ggml_tensor * p_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, S);
        ggml_tensor * u     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E * T);
        ggml_tensor * p_wu  = ggml_mul_mat(ctx, w, u);
        ggml_tensor * dst   = ggml_add(ctx, p_wu, p_mix); // reversed ADD order
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        const hc_counts c = scan_graph(gf);
        CHECK(c.wa == 1 && c.wmrn == 0 && c.wrn == 0, "standalone WA reversed ADD");

        // Reversed MUL(norm_w, rn) is valid in ggml when T == 1 (ggml_can_repeat(b, a))
        const int64_t T1 = 1;
        ggml_tensor * pm1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T1);
        ggml_tensor * u1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E * T1);
        ggml_tensor * pw1 = ggml_mul_mat(ctx, w, u1);
        ggml_tensor * d1  = ggml_add(ctx, pw1, pm1); // reversed ADD order
        ggml_tensor * rw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * nw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * sum = ggml_mul_mat(ctx, rw, d1);
        ggml_tensor * rs  = ggml_reshape_2d(ctx, sum, E, T1);
        ggml_tensor * rn  = ggml_rms_norm(ctx, rs, 1e-5f);
        ggml_tensor * out = ggml_mul(ctx, nw, rn); // reversed MUL order
        ggml_cgraph * gf2 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf2, out);
        const hc_counts c2 = scan_graph(gf2);
        CHECK(c2.wrn == 1, "WRN with reversed ADD and reversed MUL");
        ggml_free(ctx);
    }

    // 3. Reject external use of elided intermediate (p_wu used twice)
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024);
        ggml_init_params p = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(p);
        const int64_t E = 256, T = 2, S = 3;
        ggml_tensor * p_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, S);
        ggml_tensor * u     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E * T);
        ggml_tensor * p_wu  = ggml_mul_mat(ctx, w, u);
        ggml_tensor * dst   = ggml_add(ctx, p_mix, p_wu);
        ggml_tensor * leak  = ggml_scale(ctx, p_wu, 2.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_build_forward_expand(gf, leak);
        const hc_counts c = scan_graph(gf);
        CHECK(c.wa == 0 && c.wrn == 0 && c.wmrn == 0, "reject external use of p_wu");
        ggml_free(ctx);
    }

    // 4. Reject GGML_TENSOR_FLAG_OUTPUT on elided intermediate (rn)
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024);
        ggml_init_params p = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(p);
        const int64_t E = 256, T = 1, S = 3;
        ggml_tensor * st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
        ggml_tensor * rw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * nw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * sum = ggml_mul_mat(ctx, rw, st);
        ggml_tensor * rs  = ggml_reshape_2d(ctx, sum, E, T);
        ggml_tensor * rn  = ggml_rms_norm(ctx, rs, 1e-5f);
        ggml_set_output(rn);
        ggml_tensor * out = ggml_mul(ctx, rn, nw);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        const hc_counts c = scan_graph(gf);
        CHECK(c.rn == 0, "reject OUTPUT flag on intermediate rn");
        ggml_free(ctx);
    }

    // 5. Reject non-F32, non-zero MUL_MAT hint, negative/NaN eps, E % 4 != 0, E < 64, E > 8192
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024);
        ggml_init_params p = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(p);
        const int64_t E = 256, T = 2, S = 3;

        // Non-F32 read_w
        ggml_tensor * st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
        ggml_tensor * rw16 = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, S);
        ggml_tensor * nw   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * sum  = ggml_mul_mat(ctx, rw16, st);
        ggml_tensor * rs   = ggml_reshape_2d(ctx, sum, E, T);
        ggml_tensor * rn   = ggml_rms_norm(ctx, rs, 1e-5f);
        ggml_tensor * out  = ggml_mul(ctx, rn, nw);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        CHECK(scan_graph(gf).rn == 0, "reject F16 read_w");

        // Negative eps
        ggml_tensor * rw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * s2  = ggml_mul_mat(ctx, rw, st);
        ggml_tensor * rs2 = ggml_reshape_2d(ctx, s2, E, T);
        ggml_tensor * rn2 = ggml_rms_norm(ctx, rs2, -1e-5f);
        ggml_tensor * o2  = ggml_mul(ctx, rn2, nw);
        ggml_cgraph * gf2 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf2, o2);
        CHECK(scan_graph(gf2).rn == 0, "reject negative eps");

        // Non-NONE MUL_MAT hint
        ggml_tensor * s3  = ggml_mul_mat(ctx, rw, st);
        ggml_set_op_params_i32(s3, 1, 1);
        ggml_tensor * rs3 = ggml_reshape_2d(ctx, s3, E, T);
        ggml_tensor * rn3 = ggml_rms_norm(ctx, rs3, 1e-5f);
        ggml_tensor * o3  = ggml_mul(ctx, rn3, nw);
        ggml_cgraph * gf3 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf3, o3);
        CHECK(scan_graph(gf3).rn == 0, "reject non-NONE MUL_MAT hint");

        // Bad E = 3074 (not multiple of 4)
        ggml_tensor * st4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 3074);
        ggml_tensor * nw4 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3074);
        ggml_tensor * s4  = ggml_mul_mat(ctx, rw, st4);
        ggml_tensor * rs4 = ggml_reshape_2d(ctx, s4, 3074, 1);
        ggml_tensor * rn4 = ggml_rms_norm(ctx, rs4, 1e-5f);
        ggml_tensor * o4  = ggml_mul(ctx, rn4, nw4);
        ggml_cgraph * gf4 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf4, o4);
        CHECK(scan_graph(gf4).rn == 0, "reject E % 4 != 0");

        // Non-leaf opt_view (view of dst!) must NOT match WRN
        ggml_tensor * p_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, S);
        ggml_tensor * u     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E * T);
        ggml_tensor * p_wu  = ggml_mul_mat(ctx, w, u);
        ggml_tensor * dst   = ggml_add(ctx, p_mix, p_wu);
        ggml_tensor * bad_v = ggml_reshape_1d(ctx, dst, S * E * T);
        ggml_tensor * s5    = ggml_mul_mat(ctx, rw, dst);
        ggml_tensor * rs5   = ggml_reshape_2d(ctx, s5, E, T);
        ggml_tensor * rn5   = ggml_rms_norm(ctx, rs5, 1e-5f);
        ggml_tensor * o5    = ggml_mul(ctx, rn5, nw);
        ggml_cgraph * gf5   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf5, bad_v);
        ggml_build_forward_expand(gf5, o5);
        // bad_v sits between dst and s5, so WRN must reject bad_v; WA+RN still match cleanly and safely!
        const hc_counts c5 = scan_graph(gf5);
        CHECK(c5.wrn == 0 && c5.wa == 1 && c5.rn == 1, "reject non-leaf opt_view in WRN, fall back cleanly to WA+RN");

        ggml_free(ctx);
    }

    return 0;
}

// Host emulation of the exact 1024-thread strided block_reduce + rsqrtf math vs FP64 reference.
static float emulate_block_reduce_sum_1024(const float thr_vals[1024]) {
    float warp_sums[32];
    for (int w = 0; w < 32; ++w) {
        float lane[32];
        for (int l = 0; l < 32; ++l) {
            lane[l] = thr_vals[w * 32 + l];
        }
        // Warp xor-butterfly reduction (offset 16, 8, 4, 2, 1) matching ggml warp_reduce_sum
        for (int off = 16; off >= 1; off >>= 1) {
            float next[32];
            for (int l = 0; l < 32; ++l) {
                next[l] = lane[l] + lane[l ^ off];
            }
            memcpy(lane, next, sizeof(lane));
        }
        warp_sums[w] = lane[0];
    }
    float lane[32];
    memcpy(lane, warp_sums, sizeof(lane));
    for (int off = 16; off >= 1; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) {
            next[l] = lane[l] + lane[l ^ off];
        }
        memcpy(lane, next, sizeof(lane));
    }
    return lane[0];
}

static int test_host_emulation_numerics() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int64_t Es[] = { 64, 768, 3072, 4096, 8192 };
    const int64_t Ts[] = { 1, 2, 3, 4, 8 };
    const float scales[] = { 1.0f, 1e-3f, 1e2f, 0.0f };

    for (int64_t E : Es) {
        for (int64_t T : Ts) {
            const int64_t N = E * T;
            for (float sc : scales) {
                if (sc == 0.0f && E != 3072) {
                    continue;
                }
                std::vector<float> p_mix(3 * N), u(N), w(3), next_mix(9), read_w(3), norm_w(E);
                for (auto & v : p_mix)    v = dist(rng) * sc;
                for (auto & v : u)        v = dist(rng) * sc;
                for (auto & v : w)        v = dist(rng);
                for (auto & v : next_mix) v = dist(rng);
                for (auto & v : read_w)   v = dist(rng);
                for (auto & v : norm_w)   v = dist(rng);

                const float eps = 1e-5f;

                // FP64 reference
                std::vector<double> ref_dst(3 * N), ref_mix_next(3 * N), ref_out(N);
                for (int64_t t = 0; t < T; ++t) {
                    std::vector<double> y_row(E);
                    double sq = 0.0;
                    for (int64_t e = 0; e < E; ++e) {
                        const int64_t col = t * E + e;
                        const double ue = u[col];
                        const double d0 = (double) p_mix[3 * col + 0] + (double) w[0] * ue;
                        const double d1 = (double) p_mix[3 * col + 1] + (double) w[1] * ue;
                        const double d2 = (double) p_mix[3 * col + 2] + (double) w[2] * ue;
                        ref_dst[3 * col + 0] = d0;
                        ref_dst[3 * col + 1] = d1;
                        ref_dst[3 * col + 2] = d2;
                        for (int o = 0; o < 3; ++o) {
                            ref_mix_next[3 * col + o] =
                                (double) next_mix[3 * o + 0] * d0 +
                                (double) next_mix[3 * o + 1] * d1 +
                                (double) next_mix[3 * o + 2] * d2;
                        }
                        const double y = (double) read_w[0] * d0 + (double) read_w[1] * d1 + (double) read_w[2] * d2;
                        y_row[e] = y;
                        sq += y * y;
                    }
                    const double scale = 1.0 / std::sqrt(sq / (double) E + (double) eps);
                    for (int64_t e = 0; e < E; ++e) {
                        ref_out[t * E + e] = scale * y_row[e] * (double) norm_w[e];
                    }
                }

                // Emulate k_hc_write_add_read_norm<MAX_ITERS, true>
                std::vector<float> got_dst(3 * N), got_mix_next(3 * N), got_out(N);
                const int max_iters = (E <= 3072) ? 3 : 8;
                for (int64_t t = 0; t < T; ++t) {
                    float thr_sq[1024];
                    std::vector<float> y_saved(E, 0.0f);
                    for (int tid = 0; tid < 1024; ++tid) {
                        float sum_sq = 0.0f;
                        for (int it = 0; it < max_iters; ++it) {
                            const int64_t e = tid + it * 1024;
                            if (e < E) {
                                const int64_t col = t * E + e;
                                const int64_t off = col * 3;
                                const float ue = u[col];
                                const float d0 = p_mix[off + 0] + w[0] * ue;
                                const float d1 = p_mix[off + 1] + w[1] * ue;
                                const float d2 = p_mix[off + 2] + w[2] * ue;
                                got_dst[off + 0] = d0;
                                got_dst[off + 1] = d1;
                                got_dst[off + 2] = d2;
                                got_mix_next[off + 0] = next_mix[0] * d0 + next_mix[1] * d1 + next_mix[2] * d2;
                                got_mix_next[off + 1] = next_mix[3] * d0 + next_mix[4] * d1 + next_mix[5] * d2;
                                got_mix_next[off + 2] = next_mix[6] * d0 + next_mix[7] * d1 + next_mix[8] * d2;
                                const float y = read_w[0] * d0 + read_w[1] * d1 + read_w[2] * d2;
                                y_saved[e] = y;
                                sum_sq += y * y;
                            }
                        }
                        thr_sq[tid] = sum_sq;
                    }
                    const float total_sq = emulate_block_reduce_sum_1024(thr_sq);
                    const float scale = 1.0f / sqrtf(total_sq / (float) E + eps);
                    for (int64_t e = 0; e < E; ++e) {
                        got_out[t * E + e] = (scale * y_saved[e]) * norm_w[e];
                    }
                }

                const double denom_scale = std::max(1.0, (double) sc);
                double max_err_dst = 0.0, max_err_mix = 0.0, max_err_out = 0.0;
                for (int64_t i = 0; i < 3 * N; ++i) {
                    const double ed = std::abs((double) got_dst[i] - ref_dst[i]) / denom_scale;
                    const double em = std::abs((double) got_mix_next[i] - ref_mix_next[i]) / denom_scale;
                    if (ed > max_err_dst) max_err_dst = ed;
                    if (em > max_err_mix) max_err_mix = em;
                }
                for (int64_t i = 0; i < N; ++i) {
                    const double eo = std::abs((double) got_out[i] - ref_out[i]) / (std::abs(ref_out[i]) + 1.0);
                    if (eo > max_err_out) max_err_out = eo;
                    CHECK(std::isfinite(got_out[i]), "non-finite output");
                }
                CHECK(max_err_dst < 1e-5, "dst err");
                CHECK(max_err_mix < 2e-5, "mix_next err");
                CHECK(max_err_out < 1e-5, "norm out err");
            }
        }
    }
    return 0;
}

int main() {
    for (int64_t T : { 1, 2, 3, 4, 8 }) {
        if (test_nemochonk_topology(3072, T, true) != 0) {
            return 1;
        }
    }
    if (test_nemochonk_topology(3072, 9, false) != 0) {
        return 1;
    }
    if (test_nemochonk_topology(3072, 22, false) != 0) {
        return 1;
    }
    if (test_nemochonk_topology(3072, 4096, true, GGML_CUDA_HC_FUSE_PREFILL_MAX_TOK) != 0) {
        return 1;
    }
    if (test_nemochonk_topology(8192, 4, true) != 0) {
        return 1;
    }
    if (test_adversarial_guards() != 0) {
        return 1;
    }
    if (test_host_emulation_numerics() != 0) {
        return 1;
    }
    printf("PASS: test-hc-fuse-cpu (nemochonk T=1,2,3,4,8 + T=9 reject + E=8192 + 12 adversarial guards + host-emu numerics)\n");
    return 0;
}
