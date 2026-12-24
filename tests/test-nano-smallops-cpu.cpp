// Pure-CPU & host-emulation parity and matcher verification for Nano SMALLOPS fusions:
//   1. GGML_CUDA_NANO_BUCKET_REMAP (nano-bucket-remap-common.h)
//   2. GGML_CUDA_NANO_HC_FUSE_EXT  (nano-hc-ext-common.h)
//   3. GGML_CUDA_NANO_RELU_SQR_PREP (nano-relu-prep-common.h)

#include "ggml.h"
#include "ggml-cpu.h"
#include "llama-moe-bucket.h"
#include "nano-bucket-remap-common.h"
#include "nano-hc-ext-common.h"
#include "nano-relu-prep-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static float det_val(uint32_t seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return ((float) (int32_t) (seed & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void fill_f32(ggml_tensor * t, uint32_t base_seed, float scale = 1.0f) {
    float * p = (float *) t->data;
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) {
        p[i] = det_val(base_seed + (uint32_t) i * 2654435761u) * scale;
    }
}

static ggml_tensor * build_hc_read(
        ggml_context * ctx, ggml_tensor * streams, ggml_tensor * rw, ggml_tensor * nw,
        int64_t E, int64_t T, float eps) {
    ggml_tensor * sum = ggml_mul_mat(ctx, rw, streams);
    ggml_tensor * rs  = ggml_reshape_2d(ctx, sum, E, T);
    ggml_tensor * rn  = ggml_rms_norm(ctx, rs, eps);
    return ggml_mul(ctx, rn, nw);
}

static void test_env_parsers() {
    CHECK(!ggml_cuda_nano_bucket_remap_parse_env(nullptr));
    CHECK(!ggml_cuda_nano_bucket_remap_parse_env(""));
    CHECK(!ggml_cuda_nano_bucket_remap_parse_env("0"));
    CHECK(!ggml_cuda_nano_bucket_remap_parse_env("2"));
    CHECK(!ggml_cuda_nano_bucket_remap_parse_env("true"));
    CHECK(ggml_cuda_nano_bucket_remap_parse_env("1"));

    CHECK(!ggml_cuda_nano_hc_ext_parse_env(nullptr));
    CHECK(!ggml_cuda_nano_hc_ext_parse_env(""));
    CHECK(!ggml_cuda_nano_hc_ext_parse_env("0"));
    CHECK(!ggml_cuda_nano_hc_ext_parse_env("2"));
    CHECK(ggml_cuda_nano_hc_ext_parse_env("1"));

    CHECK(!ggml_cuda_nano_relu_prep_parse_env(nullptr));
    CHECK(!ggml_cuda_nano_relu_prep_parse_env(""));
    CHECK(!ggml_cuda_nano_relu_prep_parse_env("0"));
    CHECK(!ggml_cuda_nano_relu_prep_parse_env("2"));
    CHECK(ggml_cuda_nano_relu_prep_parse_env("1"));
}

static void test_bucket_remap_case(int64_t E, int64_t n_used, int64_t T, bool strided_view, bool cold_bucket) {
    const size_t mem = 16u * 1024u * 1024u;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    std::vector<uint16_t> perm((size_t) E);
    int64_t n_hot = E / 4;
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        if ((e % 4) == 0 && hs < n_hot) {
            perm[(size_t) e] = llama_moe_bucket_encode_perm(false, hs++);
        } else {
            perm[(size_t) e] = llama_moe_bucket_encode_perm(true, cs++);
        }
    }
    std::vector<float> hot_map, cold_map;
    llama_moe_bucket_expand_maps(perm.data(), E, hot_map, cold_map);
    const std::vector<float> & chosen_map = cold_bucket ? cold_map : hot_map;

    ggml_tensor * map_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E + 1);
    memcpy(map_t->data, chosen_map.data(), (size_t) (E + 1) * sizeof(float));

    ggml_tensor * full_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, strided_view ? E : n_used, T);
    int32_t * ids_p = (int32_t *) full_ids->data;
    const int64_t stride = strided_view ? E : n_used;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < stride; ++u) {
            int32_t v;
            if (u == 0 && t == 0) {
                v = -1; // EP2 / masked sentinel
            } else if (u == 1 && t == 0) {
                v = -42; // arbitrary negative
            } else if (u == 2 && t == 0) {
                v = 0; // boundary 0
            } else if (u == 3 && t == 0) {
                v = (int32_t) (E - 1); // boundary E-1
            } else {
                v = (int32_t) ((t * 97 + u * 31 + 7) % E);
            }
            ids_p[t * stride + u] = v;
        }
    }

    ggml_tensor * sel = strided_view
        ? ggml_view_2d(ctx, full_ids, n_used, T, full_ids->nb[1], 0)
        : full_ids;

    ggml_tensor * out = llama_moe_bucket_remap_ids(ctx, map_t, sel, E);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    int matched = 0;
    ggml_cuda_nano_bucket_remap_match m;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (ggml_is_view(gf->nodes[i])) {
            continue;
        }
        const int n = ggml_cuda_match_nano_bucket_remap(gf, i, m);
        if (n > 0) {
            matched++;
            CHECK(m.n_used == n_used);
            CHECK(m.n_tokens == T);
            CHECK(m.n_expert == E);
            const int64_t expected_s1 = (strided_view && T > 1) ? stride : n_used;
            CHECK(m.src_s1 == expected_s1);
            CHECK(m.dst == out);
            i += n - 1;
        }
    }
    CHECK(matched == 1);

    // Run CPU reference graph and check BIT-EXACT equality vs host_emu.
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);
    std::vector<int32_t> emu((size_t) (n_used * T), -999);
    ggml_cuda_nano_bucket_remap_host_emu(
            (const int32_t *) m.src_ids->data,
            (const float   *) m.map_f32->data,
            emu.data(),
            m.n_used, m.n_tokens, m.src_s1, m.n_expert);
    const int32_t * ref = (const int32_t *) out->data;
    for (int64_t k = 0; k < n_used * T; ++k) {
        CHECK(emu[(size_t) k] == ref[k]);
    }

    // Verify out-of-range id >= E clamps to sentinel E (-> -1) in host_emu.
    {
        std::vector<int32_t> oor_in = { -1, 0, (int32_t) (E - 1), (int32_t) E, (int32_t) (E + 7) };
        std::vector<int32_t> oor_out(oor_in.size(), -999);
        ggml_cuda_nano_bucket_remap_host_emu(
                oor_in.data(), (const float *) m.map_f32->data, oor_out.data(),
                (int64_t) oor_in.size(), 1, (int64_t) oor_in.size(), E);
        CHECK(oor_out[0] == -1);
        CHECK(oor_out[3] == -1);
        CHECK(oor_out[4] == -1);
    }

    // Adversarial: mark an intermediate node as OUTPUT -> matcher must reject.
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_GET_ROWS) {
            gf->nodes[i]->flags |= GGML_TENSOR_FLAG_OUTPUT;
            break;
        }
    }
    int matched_adv = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_cuda_nano_bucket_remap_match m2;
        if (ggml_cuda_match_nano_bucket_remap(gf, i, m2) > 0) {
            matched_adv++;
        }
    }
    CHECK(matched_adv == 0);

    ggml_free(ctx);
}

static void test_hc_ext_case(int64_t E, int64_t T, bool has_write, bool has_preadd, bool has_read1, bool has_postmix) {
    const size_t mem = 64u * 1024u * 1024u;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    const int64_t S = 3;
    const int64_t N = E * T;
    const float eps0 = 1e-5f;
    const float eps1 = 1e-6f;

    ggml_tensor * streams_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
    ggml_tensor * p_mix      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
    ggml_tensor * w_raw      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor * u_a        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * u_b        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * rw0        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor * nw0        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_tensor * rw1        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor * nw1        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_tensor * mix_w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);

    fill_f32(streams_in, 101u, 0.5f);
    fill_f32(p_mix,      202u, 0.5f);
    fill_f32(w_raw,      303u, 0.3f);
    fill_f32(u_a,        404u, 0.5f);
    fill_f32(u_b,        505u, 0.5f);
    fill_f32(rw0,        606u, 0.4f);
    fill_f32(nw0,        707u, 1.0f);
    fill_f32(rw1,        808u, 0.4f);
    fill_f32(nw1,        909u, 1.0f);
    fill_f32(mix_w,     1010u, 0.4f);

    ggml_tensor * cur_streams = streams_in;
    ggml_tensor * u_direct = nullptr;
    if (has_write) {
        ggml_tensor * w2d = ggml_reshape_2d(ctx, w_raw, 1, S);
        ggml_tensor * upd = has_preadd ? ggml_add(ctx, u_a, u_b) : u_a;
        ggml_tensor * u2d = ggml_reshape_2d(ctx, upd, 1, N);
        u_direct = u2d;
        cur_streams = ggml_add(ctx, p_mix, ggml_mul_mat(ctx, w2d, u2d));
    }

    ggml_tensor * out0 = build_hc_read(ctx, cur_streams, rw0, nw0, E, T, eps0);
    ggml_tensor * out1 = has_read1 ? build_hc_read(ctx, cur_streams, rw1, nw1, E, T, eps1) : nullptr;
    ggml_tensor * p_mix_next = has_postmix ? ggml_mul_mat(ctx, mix_w, cur_streams) : nullptr;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out0);
    if (out1) {
        ggml_build_forward_expand(gf, out1);
    }
    if (p_mix_next) {
        ggml_build_forward_expand(gf, p_mix_next);
    }

    int matched = 0;
    ggml_cuda_nano_hc_ext_match m;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (ggml_is_view(gf->nodes[i])) {
            continue;
        }
        const int n = ggml_cuda_match_nano_hc_ext(gf, i, m);
        if (n > 0) {
            matched++;
            CHECK(m.has_write   == has_write);
            CHECK(m.has_preadd  == has_preadd);
            CHECK(m.has_read1   == has_read1);
            CHECK(m.has_mix     == has_postmix);
            CHECK(m.mix_is_post == has_postmix);
            CHECK(m.n_embd == E && m.n_tokens == T);
            CHECK(m.out0 == out0);
            CHECK(m.out1 == out1);
            CHECK(m.p_mix_next == p_mix_next);
            i += n - 1;
        }
    }
    CHECK(matched == 1);

    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);

    std::vector<float> dst_emu((size_t) (S * N), 0.0f);
    std::vector<float> mix_emu((size_t) (S * N), 0.0f);
    std::vector<float> out0_emu((size_t) N, 0.0f);
    std::vector<float> out1_emu((size_t) N, 0.0f);
    ggml_cuda_nano_hc_ext_host_emu(
            has_preadd ? (const float *) u_a->data : nullptr,
            has_preadd ? (const float *) u_b->data : nullptr,
            (has_write && !has_preadd) ? (const float *) u_direct->data : nullptr,
            has_write ? (const float *) p_mix->data : nullptr,
            has_write ? (const float *) w_raw->data : nullptr,
            !has_write ? (const float *) streams_in->data : nullptr,
            has_postmix ? (const float *) mix_w->data : nullptr,
            (const float *) rw0->data, (const float *) nw0->data,
            has_read1 ? (const float *) rw1->data : nullptr,
            has_read1 ? (const float *) nw1->data : nullptr,
            has_write ? dst_emu.data() : nullptr,
            has_postmix ? mix_emu.data() : nullptr,
            out0_emu.data(),
            has_read1 ? out1_emu.data() : nullptr,
            (int) E, (int) T, eps0, eps1,
            has_write, has_preadd, has_read1, has_postmix);

    auto check_close = [](const float * a, const float * b, int64_t n, float tol) {
        float max_err = 0.0f;
        for (int64_t k = 0; k < n; ++k) {
            const float e = fabsf(a[k] - b[k]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err <= tol);
    };
    if (has_write) {
        check_close(dst_emu.data(), (const float *) cur_streams->data, S * N, 1e-6f);
    }
    if (has_postmix) {
        check_close(mix_emu.data(), (const float *) p_mix_next->data, S * N, 1e-6f);
    }
    check_close(out0_emu.data(), (const float *) out0->data, N, 1e-5f);
    if (has_read1) {
        check_close(out1_emu.data(), (const float *) out1->data, N, 1e-5f);
    }

    ggml_free(ctx);
}

static void test_hc_ext_adversarial() {
    // T = 9 must be rejected (decode/verify T <= 8 only)
    const size_t mem = 32u * 1024u * 1024u;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    const int64_t E = 256, T = 9, S = 3;
    ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, E * T);
    ggml_tensor * rw0     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor * nw0     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_tensor * out0    = build_hc_read(ctx, streams, rw0, nw0, E, T, 1e-5f);
    ggml_cgraph * gf      = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out0);
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_cuda_nano_hc_ext_match m;
        CHECK(ggml_cuda_match_nano_hc_ext(gf, i, m) == 0);
    }
    ggml_free(ctx);
}

static void test_relu_prep_case(int64_t K, int64_t T, float cap) {
    const size_t mem = 16u * 1024u * 1024u;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    fill_f32(x, 12345u, 20.0f);
    float * xp = (float *) x->data;
    xp[0] = -0.0f;
    xp[1] =  0.0f;
    xp[2] = -100.0f;
    xp[3] =  100.0f;
    xp[4] =  1e-7f;
    xp[5] = std::numeric_limits<float>::quiet_NaN();

    ggml_tensor * s0 = ggml_scale(ctx, x, 1.0f / cap);
    ggml_tensor * th = ggml_tanh(ctx, s0);
    ggml_tensor * s1 = ggml_scale(ctx, th, cap);
    ggml_tensor * rl = ggml_relu(ctx, s1);
    ggml_tensor * sq = ggml_sqr(ctx, rl);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sq);

    int matched = 0;
    ggml_cuda_nano_relu_prep_match m;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const int n = ggml_cuda_match_nano_relu_prep(gf, i, m);
        if (n > 0) {
            matched++;
            CHECK(n == 5);
            CHECK(m.ne0 == K && m.n_rows == T && m.n_elems == K * T);
            CHECK(m.src == x && m.dst == sq);
            CHECK(m.cap == cap && m.inv_cap == 1.0f / cap);
            i += n - 1;
        }
    }
    CHECK(matched == 1);

    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);
    const float * ref = (const float *) sq->data;
    for (int64_t k = 0; k < K * T; ++k) {
        const float got = ggml_cuda_nano_relu_prep_host_scalar(xp[k], 1.0f / cap, cap);
        if (std::isnan(xp[k])) {
            // CPU ggml_relu uses x > 0 ? x : 0, so NaN -> 0.0f
            CHECK(got == 0.0f && ref[k] == 0.0f);
        } else {
            CHECK(fabsf(got - ref[k]) <= 1e-5f);
        }
    }

    // Verify all 5 matched ops are ggml_op_can_inplace (invariant relied on for dropping add_alloc_dep).
    CHECK(ggml_op_can_inplace(GGML_OP_SCALE));
    CHECK(ggml_op_can_inplace(GGML_OP_UNARY));
    CHECK(ggml_op_can_inplace(GGML_OP_SQR));

    // Adversarial: mark tanh intermediate as OUTPUT -> must reject
    th->flags |= GGML_TENSOR_FLAG_OUTPUT;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_cuda_nano_relu_prep_match m2;
        CHECK(ggml_cuda_match_nano_relu_prep(gf, i, m2) == 0);
    }

    ggml_free(ctx);
}

int main() {
    test_env_parsers();

    // 1. Bucket remap: strided (argsort view) & contiguous, hot & cold, T=1,3,4,8
    test_bucket_remap_case(512, 10, 1, true,  false);
    test_bucket_remap_case(512, 10, 3, true,  false);
    test_bucket_remap_case(512, 10, 3, true,  true);
    test_bucket_remap_case(512, 10, 4, true,  true);
    test_bucket_remap_case(512, 10, 8, false, false);

    // 2. Extended HC: ADD_WRN2, WRN2, ADD_WRNM, WRNM, RN2, RNM, WRN, RN
    test_hc_ext_case(3072, 3, true,  true,  true,  false); // ADD_WRN2 (20/rd)
    test_hc_ext_case(3072, 4, true,  false, true,  false); // WRN2 (8/rd)
    test_hc_ext_case(3072, 3, true,  true,  false, true);  // ADD_WRNM (8/rd)
    test_hc_ext_case(3072, 3, true,  false, false, true);  // WRNM (3/rd)
    test_hc_ext_case(3072, 3, false, false, true,  true);  // RN2M (layer 0)
    test_hc_ext_case(3072, 1, true,  false, false, false); // WRN (for S128 prep)
    test_hc_ext_case(512,  8, true,  true,  true,  true);  // full combo T=8
    test_hc_ext_adversarial();

    // 3. Softcap ReLU^2 + S128 prep matcher + numerics
    test_relu_prep_case(4096, 3, 16.0f);
    test_relu_prep_case(4096, 4, 16.0f);
    test_relu_prep_case(512, 30, 16.0f);

    printf("PASS: test-nano-smallops-cpu (bucket_remap + hc_ext + relu_prep matchers, adversarial guards, CPU parity)\n");
    return 0;
}
