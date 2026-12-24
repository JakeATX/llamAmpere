// CPU unit & graph-matcher tests for [Q4_V10_FAST] (q4fast-v10-moe).
// Verifies structural matchers on real llama_moe_bucket_remap_ids & MUL_MAT_ID+GLU graphs,
// negative safety controls, ballot-dedup partition invariants, and exact reference parity.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-bucket.h"
#include "../ggml/src/ggml-cuda/q4fast-v10-moe-match.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

static void run_graph_cpu(ggml_cgraph * gf) {
    ggml_cplan cp = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(cp.work_size + 64, 0);
    cp.work_data = work.data();
    ggml_graph_compute(gf, &cp);
}

static void test_b2_remap_matcher_and_parity() {
    const int64_t n_expert = 256;
    const int64_t n_hot    = 56;
    const int64_t n_used   = 8;
    const int64_t n_tok    = 4;

    std::vector<uint16_t> perm((size_t) n_expert);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (e < n_hot) {
            perm[(size_t) e] = llama_moe_bucket_encode_perm(false, hs++);
        } else {
            perm[(size_t) e] = llama_moe_bucket_encode_perm(true, cs++);
        }
    }
    std::vector<float> hot_map, cold_map;
    llama_moe_bucket_expand_maps(perm.data(), n_expert, hot_map, cold_map);

    // Case 1: contiguous selected_experts + sentinel map [n_expert + 1] (Form A, 11 nodes)
    // Case 2: non-contiguous strided VIEW selected_experts (ids_s1=256, Qwen4 router layout) + sentinel map
    for (int strided = 0; strided <= 1; ++strided) {
        const size_t mem = 8u << 20;
        std::vector<uint8_t> buf(mem, 0);
        ggml_init_params p = { mem, buf.data(), false };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * map_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert + 1);
        std::memcpy(map_t->data, hot_map.data(), hot_map.size() * sizeof(float));

        ggml_tensor * sel_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, strided ? n_expert : n_used, n_tok);
        int32_t * sp = (int32_t *) sel_full->data;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < (strided ? n_expert : n_used); ++u) {
                int32_t val = (int32_t) ((t * 37 + u * 19) % n_expert);
                if (u == 7 && t == 2) {
                    val = -1; // negative sentinel test
                }
                sp[t * (strided ? n_expert : n_used) + u] = val;
            }
        }
        ggml_tensor * sel = strided
            ? ggml_view_2d(ctx, sel_full, n_used, n_tok, sel_full->nb[1], 0)
            : sel_full;

        ggml_tensor * remapped = llama_moe_bucket_remap_ids(ctx, map_t, sel, n_expert);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, remapped);

        int matched = 0;
        q4_v10_b2_remap_info info{};
        const int expected_nodes = strided ? 13 : 11;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (q4_v10_match_b2_remap_graph(gf, i, info)) {
                ++matched;
                CHECK(info.node_count == expected_nodes);
                CHECK(info.n_expert == n_expert);
                CHECK(info.dst == remapped);
                CHECK(info.map_f32->ne[1] == n_expert + 1);
                if (strided) {
                    CHECK(info.ids_in == sel);
                    CHECK(info.n_used == (int) n_used);
                    CHECK(info.ids_s1 == (int) n_expert);
                } else {
                    CHECK(ggml_nelements(info.ids_in) == n_used * n_tok);
                    CHECK(info.ids_s1 == 0);
                }
                i += info.node_count - 1;
            }
        }
        CHECK(matched == 1);

        run_graph_cpu(gf);
        const int32_t * got = (const int32_t *) remapped->data;
        const int32_t * in  = (const int32_t *) info.ids_in->data;
        const float   * mf  = (const float *)   info.map_f32->data;
        for (int64_t k = 0; k < n_used * n_tok; ++k) {
            const int32_t id = strided
                ? in[(k / n_used) * info.ids_s1 + (k % n_used)]
                : in[k];
            const int32_t safe = (id >= 0 && id < n_expert) ? id : (int32_t) n_expert;
            const int32_t exp  = (int32_t) mf[safe];
            CHECK(got[k] == exp);
        }

        // Negative control 1: intermediate marked OUTPUT must reject
        gf->nodes[gf->n_nodes - 3]->flags |= GGML_TENSOR_FLAG_OUTPUT;
        int matched_neg = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            q4_v10_b2_remap_info tmp{};
            if (q4_v10_match_b2_remap_graph(gf, i, tmp)) {
                ++matched_neg;
            }
        }
        CHECK(matched_neg == 0);
        ggml_free(ctx);
    }

    // Case 3: legacy non-sentinel map [n_expert] (Form B, 3 nodes)
    {
        const size_t mem = 8u << 20;
        std::vector<uint8_t> buf(mem, 0);
        ggml_init_params p = { mem, buf.data(), false };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * map_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        std::memcpy(map_t->data, cold_map.data(), (size_t) n_expert * sizeof(float));

        ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        int32_t * sp = (int32_t *) sel->data;
        for (int64_t k = 0; k < n_used * n_tok; ++k) {
            sp[k] = (int32_t) ((k * 13 + 7) % n_expert);
        }

        ggml_tensor * remapped = llama_moe_bucket_remap_ids(ctx, map_t, sel, n_expert);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, remapped);

        int matched = 0;
        q4_v10_b2_remap_info info{};
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (q4_v10_match_b2_remap_graph(gf, i, info)) {
                ++matched;
                CHECK(info.node_count == 3);
                CHECK(info.n_expert == n_expert);
                CHECK(info.dst == remapped);
            }
        }
        CHECK(matched == 1);

        run_graph_cpu(gf);
        const int32_t * got = (const int32_t *) remapped->data;
        const int32_t * in  = (const int32_t *) info.ids_in->data;
        const float   * mf  = (const float *)   info.map_f32->data;
        for (int64_t k = 0; k < n_used * n_tok; ++k) {
            CHECK(got[k] == (int32_t) mf[in[k]]);
        }
        ggml_free(ctx);
    }

    std::printf("[PASS] test_b2_remap_matcher_and_parity\n");
}

// [ASTRA 4] a selected_experts view with a ZERO row stride (the same expert ids repeated for every token) must not match:
// the kernel uses ids_s1 == 0 as its "flat input" sentinel and would read n_used*n_tok consecutive ids instead of repeating.
static void test_b2_remap_zero_stride_view_rejected() {
    const int64_t n_expert = 256, n_used = 8, n_tok = 4;   // same shape family as the matcher test above (a control must match)
    std::vector<uint16_t> perm((size_t) n_expert);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < n_expert; ++e) perm[(size_t) e] = (e < 56) ? llama_moe_bucket_encode_perm(false, hs++) : llama_moe_bucket_encode_perm(true, cs++);
    std::vector<float> hot_map, cold_map;
    llama_moe_bucket_expand_maps(perm.data(), n_expert, hot_map, cold_map);
    for (int zero = 0; zero <= 1; ++zero) {
        const size_t mem = 8u << 20;
        std::vector<uint8_t> buf(mem, 0);
        ggml_init_params p = { mem, buf.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * map_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert + 1);
        std::memcpy(map_t->data, hot_map.data(), hot_map.size() * sizeof(float));
        ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        for (int64_t u = 0; u < n_used; ++u) ((int32_t *) base->data)[u] = (int32_t) (3 + 11 * u);
        // zero == 1: broadcast row view (nb[1] = 0, 4 tokens); zero == 0: control, a normal strided view of a [n_used, n_tok] tensor
        ggml_tensor * full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_tok);
        for (int64_t i = 0; i < n_expert * n_tok; ++i) ((int32_t *) full->data)[i] = (int32_t) (i % n_expert);
        ggml_tensor * sel = zero ? ggml_view_2d(ctx, base, n_used, n_tok, 0, 0) : ggml_view_2d(ctx, full, n_used, n_tok, full->nb[1], 0);
        ggml_tensor * remapped = llama_moe_bucket_remap_ids(ctx, map_t, sel, n_expert);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, remapped);
        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            q4_v10_b2_remap_info info{};
            if (q4_v10_match_b2_remap_graph(gf, i, info)) {
                if (info.ids_in == sel) ++matched;   // a match that reads the (possibly strided) view directly; the inner match after the CONT reads a contiguous copy and is safe
                i += info.node_count - 1;            // skip the matched span like the real fusion walk
            }
        }
        if (zero) CHECK(sel->nb[1] == 0 && matched == 0);   // the zero-stride view is never read directly by the fused remap
        else      CHECK(matched == 1);
        ggml_free(ctx);
    }
    std::printf("[PASS] test_b2_remap_zero_stride_view_rejected\n");
}

// [ASTRA 5/6/7] guards that live in CUDA-only code and cannot be executed on a CPU build. These are SOURCE checks: they fail if the
// guard text is removed. A GPU parity/engagement test is still required (BACKLOG); do not read these as proof of CUDA behaviour.
static std::string read_src(const char * rel) {
    std::string here = __FILE__;
    const size_t k = here.find_last_of("/\\");
    std::ifstream f(here.substr(0, k + 1) + "../ggml/src/ggml-cuda/" + rel);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}
static void test_cuda_source_guards() {
    const std::string main_cu = read_src("ggml-cuda.cu"), q4 = read_src("q4fast-v10-moe.cu");
    CHECK(!main_cu.empty() && !q4.empty());
    const size_t add = main_cu.find("ggml_cuda_q4_v10_b2_fuse_enabled() && cuda_ctx->stream_context().concurrent_events.empty()");
    CHECK(add != std::string::npos);
    CHECK(main_cu.substr(add, 900).find("node->view_src == nullptr") != std::string::npos);                         // 5: in-place ADD never fused
    const size_t fe = q4.find("bool ggml_cuda_q4_v10_b2_fuse_enabled()");
    CHECK(fe != std::string::npos && q4.substr(fe, 400).find("GGML_USE_HIP") != std::string::npos);                  // 7: off on HIP/MUSA
    CHECK(q4.find("GGML_CUDA_CC_AMPERE") == std::string::npos);                                                      // 6: no raw physical-cc gates left
    // all three dispatch predicates (U2, AIF dgroup, AIF moeglu) gate on the executable image, not on the physical cc or highest compiled arch
    size_t n_img = 0; for (size_t pos = 0; (pos = q4.find("q4_v10_exec_image_ok(", pos)) != std::string::npos; pos += 10) ++n_img;
    CHECK(n_img >= 4);   // the definition + three call sites
    CHECK(q4.find("ptxVersion") != std::string::npos);
    std::printf("[PASS] test_cuda_source_guards\n");
}

// [ASTRA FIX7] the executable-image predicate: the image the runtime selected must come from PTX/SASS >= 80. A 75-virtual;80-real build on an sm_90
// device selects the JIT-compiled 75 image (an sm_80 cubin cannot run there): that must be refused; native sm_80/86 SASS and a compute_80+ PTX image pass.
static void test_exec_image_predicate() {
    CHECK(!q4_v10_image_ptx_ok(75));   // 75-virtual image JIT-compiled on an sm_90 device: the AIF bodies are empty there
    CHECK(!q4_v10_image_ptx_ok(70));
    CHECK(!q4_v10_image_ptx_ok(0));
    CHECK(q4_v10_image_ptx_ok(80));    // A100 native sm_80
    CHECK(q4_v10_image_ptx_ok(86));    // 3090 / A40 native sm_86 (or 80 cubin run on 86 reports 80)
    CHECK(q4_v10_image_ptx_ok(90));    // compute_90 image
    std::printf("[PASS] test_exec_image_predicate\n");
}

static void test_aif_moeglu_matcher() {
    auto build_and_check = [](ggml_type wt, int64_t K, int64_t M, int64_t n_exp, int64_t n_used, int64_t n_tok,
                              bool strided_ids, bool swap_order, bool clamped, bool mark_out, bool extra_use,
                              bool expect_match) {
        const size_t mem = 4u << 20;
        std::vector<uint8_t> buf(mem, 0);
        ggml_init_params p = { mem, buf.data(), true /* no_alloc */ };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * wg = ggml_new_tensor_3d(ctx, wt, K, M, n_exp);
        ggml_tensor * wu = ggml_new_tensor_3d(ctx, wt, K, M, n_exp);
        ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, strided_ids ? 256 : n_used, n_tok);
        ggml_tensor * ids = strided_ids
            ? ggml_view_2d(ctx, ids_full, n_used, n_tok, ids_full->nb[1], 0)
            : ids_full;

        ggml_tensor * g_out = ggml_mul_mat_id(ctx, wg, x, ids);
        ggml_tensor * u_out = ggml_mul_mat_id(ctx, wu, x, ids);
        if (mark_out) {
            g_out->flags |= GGML_TENSOR_FLAG_OUTPUT;
        }
        ggml_tensor * glu = nullptr;
        if (clamped) {
            glu = ggml_swiglu_oai(ctx, g_out, u_out, 1.0f, 10.0f);
        } else {
            glu = swap_order ? ggml_swiglu_split(ctx, u_out, g_out) : ggml_swiglu_split(ctx, g_out, u_out);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        if (extra_use) {
            ggml_tensor * extra = ggml_scale(ctx, g_out, 2.0f);
            ggml_build_forward_expand(gf, extra);
        }

        int matches = 0;
        q4_v10_aif_moeglu_match m{};
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (q4_v10_match_aif_moeglu(gf, i, m)) {
                ++matches;
                CHECK(m.K == K && m.M == M && m.n_expert == n_exp);
                CHECK(m.n_used == n_used && m.n_tok == n_tok && m.ne11 == 1);
                CHECK(m.ids_s1 == (strided_ids ? 256 : (int) n_used));
                CHECK(m.glu == glu);
            }
        }
        CHECK((matches == 1) == expect_match);
        ggml_free(ctx);
    };

    // Valid Qwen4 2-bucket hot (AIF35_V3) and 1-bucket (AIF25_V3) cases
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8,  1, false, false, false, false, false, true);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8,  4, false, false, false, false, false, true);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8, 30, false, true,  false, false, false, true);
    build_and_check(GGML_TYPE_AIF25_V3, 2048, 512, 256, 8,  4, true,  false, false, false, false, true);
    build_and_check(GGML_TYPE_AIF25_V3, 2048, 512, 256, 8, 32, true,  false, false, false, false, true);

    // Negative controls
    build_and_check(GGML_TYPE_AIT3_U,   2048, 512, 256, 8,  4, true,  false, false, false, false, false);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8, 33, false, false, false, false, false, false);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 6,  4, false, false, false, false, false, false);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8,  4, false, false, true,  false, false, false);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8,  4, false, false, false, true,  false, false);
    build_and_check(GGML_TYPE_AIF35_V3, 2048, 512,  56, 8,  4, false, false, false, false, true,  false);

    std::printf("[PASS] test_aif_moeglu_matcher\n");
}

static void test_ballot_dedup_partition_invariants() {
    const int test_routes[] = { 8, 16, 32, 64, 96, 128, 240, 256 };
    for (int routes : test_routes) {
        const int n_exp = 56;
        std::vector<int32_t> ids((size_t) routes);
        for (int r = 0; r < routes; ++r) {
            ids[(size_t) r] = ((r * 17 + 3) % 5 == 0) ? -1 : ((r * 7 + 1) % n_exp);
        }
        std::vector<int> visit_count((size_t) routes, 0);
        std::vector<int> zero_count((size_t) routes, 0);

        for (int own = 0; own < routes; ++own) {
            const int e = ids[(size_t) own];
            if (e < 0 || e >= n_exp) {
                zero_count[(size_t) own]++;
                continue;
            }
            int before = 0;
            for (int r = 0; r < own; ++r) {
                if (ids[(size_t) r] == e) {
                    ++before;
                }
            }
            if ((before & 7) != 0) {
                continue;
            }
            int N = 0;
            for (int r = own; r < routes && N < 8; ++r) {
                if (ids[(size_t) r] == e) {
                    visit_count[(size_t) r]++;
                    ++N;
                }
            }
            CHECK(N >= 1 && N <= 8);
        }

        for (int r = 0; r < routes; ++r) {
            if (ids[(size_t) r] < 0) {
                CHECK(zero_count[(size_t) r] == 1 && visit_count[(size_t) r] == 0);
            } else {
                CHECK(zero_count[(size_t) r] == 0 && visit_count[(size_t) r] == 1);
            }
        }
    }
    std::printf("[PASS] test_ballot_dedup_partition_invariants\n");
}

static void test_b2_add_reduce_parity() {
    const int64_t n_embd = 64;
    const int64_t n_used = 8;
    const int64_t n_tok  = 4;
    const size_t mem = 4u << 20;
    std::vector<uint8_t> buf(mem, 0);
    ggml_init_params p = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * hot  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tok);
    ggml_tensor * cold = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tok);
    ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);

    float * hp = (float *) hot->data;
    float * cp = (float *) cold->data;
    float * wp = (float *) w->data;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const bool is_hot = ((t + u) % 3 == 0);
            wp[t * n_used + u] = 0.05f * (float) (u + 1);
            for (int64_t c = 0; c < n_embd; ++c) {
                const float v = std::sin((float) (t * 100 + u * 13 + c) * 0.1f);
                hp[(t * n_used + u) * n_embd + c] = is_hot ? v : 0.0f;
                cp[(t * n_used + u) * n_embd + c] = is_hot ? 0.0f : v;
            }
        }
    }

    ggml_tensor * merged   = ggml_add(ctx, hot, cold);
    ggml_tensor * weighted = ggml_mul(ctx, merged, w);
    ggml_tensor * ref_out  = ggml_view_2d(ctx, weighted, n_embd, n_tok, weighted->nb[2], 0);
    for (int64_t u = 1; u < n_used; ++u) {
        ref_out = ggml_add(ctx, ref_out, ggml_view_2d(ctx, weighted, n_embd, n_tok, weighted->nb[2], u * weighted->nb[1]));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref_out);
    run_graph_cpu(gf);

    const float * ref = (const float *) ref_out->data;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t c = 0; c < n_embd; ++c) {
            const uint64_t first = (uint64_t) t * (uint64_t) n_used;
            float sum = (hp[first * n_embd + c] + cp[first * n_embd + c]) * wp[first];
            for (int64_t u = 1; u < n_used; ++u) {
                const uint64_t row = first + (uint64_t) u;
                sum += (hp[row * n_embd + c] + cp[row * n_embd + c]) * wp[row];
            }
            const float r = ref[t * n_embd + c];
            CHECK(std::isfinite(sum) && std::isfinite(r));
            CHECK(std::fabs(sum - r) <= 1e-6f);
        }
    }
    ggml_free(ctx);
    std::printf("[PASS] test_b2_add_reduce_parity\n");
}

int main() {
    test_b2_remap_matcher_and_parity();
    test_b2_remap_zero_stride_view_rejected();
    test_exec_image_predicate();
    test_cuda_source_guards();
    test_aif_moeglu_matcher();
    test_ballot_dedup_partition_invariants();
    test_b2_add_reduce_parity();
    std::printf("=== ALL Q4FAST-V10-MOE CPU TESTS PASSED ===\n");
    return 0;
}
