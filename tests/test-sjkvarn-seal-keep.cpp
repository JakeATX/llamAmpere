// SEALTOP5 phase-1 unit and CUDA parity tests:
//   test-sjkvarn-seal-keep             runs host unit tests + CUDA end-to-end checks (if CUDA available)
//   test-sjkvarn-seal-keep --cpu-only  runs host unit tests only
//   test-sjkvarn-seal-keep --cuda-dump <D> <nq> <type:tq6|q8> <paged:0|1> <out.f32>
//                                      internal helper invoked per env config so process-cached env is clean

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-sjkvarn.h"
#include "ggml-sjkvarn-seal-keep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

static int test_host_helpers() {
    using namespace ggml_sj_kvarn::seal_keep;
    int fails = 0;
    auto check = [&](bool cond, const char * msg) {
        if (!cond) {
            fprintf(stderr, "FAIL host: %s\n", msg);
            ++fails;
        }
    };

    // 1. keep_count rounding at G = 128 and smaller G
    check(keep_count(128, 0.0)   == 0,   "keep_count(128, 0) == 0");
    check(keep_count(128, 2.0)   == 3,   "keep_count(128, 2) == 3");
    check(keep_count(128, 5.0)   == 6,   "keep_count(128, 5) == 6");
    check(keep_count(128, 10.0)  == 13,  "keep_count(128, 10) == 13");
    check(keep_count(128, 50.0)  == 64,  "keep_count(128, 50) == 64");
    check(keep_count(128, 100.0) == 128, "keep_count(128, 100) == 128");
    check(keep_count(128, 0.01)  == 1,   "keep_count(128, 0.01) clamps to >= 1");
    check(keep_count(64,  5.0)   == 3,   "keep_count(64, 5) == 3");
    check(keep_count(32,  5.0)   == 2,   "keep_count(32, 5) == 2");

    // 2. Env parsers (valid + invalid)
    bool emu = true;
    check(parse_emu(nullptr, emu) && !emu, "parse_emu nullptr");
    check(parse_emu("", emu) && !emu,      "parse_emu empty");
    check(parse_emu("0", emu) && !emu,     "parse_emu 0");
    check(parse_emu("1", emu) && emu,      "parse_emu 1");
    check(!parse_emu("2", emu),            "parse_emu rejects 2");
    check(!parse_emu("true", emu),         "parse_emu rejects true");

    double pct = -1.0;
    check(parse_pct(nullptr, pct) && pct == 0.0, "parse_pct nullptr");
    check(parse_pct("", pct) && pct == 0.0,      "parse_pct empty");
    check(parse_pct("0", pct) && pct == 0.0,     "parse_pct 0");
    check(parse_pct("5", pct) && pct == 5.0,     "parse_pct 5");
    check(parse_pct("10.5", pct) && pct == 10.5, "parse_pct 10.5");
    check(parse_pct("100", pct) && pct == 100.0, "parse_pct 100");
    check(!parse_pct("-1", pct),                 "parse_pct rejects negative");
    check(!parse_pct("100.1", pct),              "parse_pct rejects >100");
    check(!parse_pct("5x", pct),                 "parse_pct rejects trailing chars");
    check(!parse_pct("nan", pct),                "parse_pct rejects nan");
    check(!parse_pct("inf", pct),                "parse_pct rejects inf");

    score_mode sm = SCORE_L2;
    check(parse_score(nullptr, sm) && sm == SCORE_MAXABS, "parse_score nullptr");
    check(parse_score("", sm) && sm == SCORE_MAXABS,      "parse_score empty");
    check(parse_score("maxabs", sm) && sm == SCORE_MAXABS,"parse_score maxabs");
    check(parse_score("l2", sm) && sm == SCORE_L2,        "parse_score l2");
    check(!parse_score("l1", sm),                         "parse_score rejects l1");

    // 3. Deterministic tie-breaking + NaN sanitization + mask_slot bijection
    double scores[128];
    for (int t = 0; t < 128; ++t) {
        scores[t] = 1.0;
    }
    scores[70] = 5.0;
    scores[10] = 5.0; // tie with 70 -> 10 beats 70
    scores[99] = 9.0;
    scores[0]  = std::numeric_limits<double>::quiet_NaN(); // NaN must rank last
    scores[63] = 5.0; // tie with 10 and 70 -> 10, 63 beat 70

    uint64_t m0 = 0, m1 = 0;
    uint8_t kept[128] = {};
    const int cnt = select_top_k(scores, 128, 3, m0, m1, kept);
    check(cnt == 3, "select_top_k returns exact k_keep=3");
    check(kept[0] == 10 && kept[1] == 63 && kept[2] == 99, "tie-break picks 99, 10, 63 in ascending token order");
    check(!mask_test(m0, m1, 0),  "NaN row 0 not kept");
    check(!mask_test(m0, m1, 70), "row 70 lost tie to 10 and 63");
    check(mask_test(m0, m1, 10) && mask_slot(m0, m1, 10) == 0, "slot(10) == 0");
    check(mask_test(m0, m1, 63) && mask_slot(m0, m1, 63) == 1, "slot(63) == 1");
    check(mask_test(m0, m1, 99) && mask_slot(m0, m1, 99) == 2, "slot(99) == 2");

    // 4. k_keep = 0 and k_keep = 128 boundary checks
    check(select_top_k(scores, 128, 0, m0, m1, kept) == 0 && m0 == 0 && m1 == 0, "k_keep=0 empty mask");
    check(select_top_k(scores, 128, 128, m0, m1, kept) == 128 && m0 == ~0ULL && m1 == ~0ULL, "k_keep=128 full mask");
    bool slots_ok = true;
    for (int t = 0; t < 128; ++t) {
        if (!mask_test(m0, m1, t) || mask_slot(m0, m1, t) != t) {
            slots_ok = false;
            break;
        }
    }
    check(slots_ok, "k_keep=128 mask_slot is exact identity 0..127");

    // 5. Outlier discrimination: maxabs prefers sharp 1-channel spike; l2 prefers broad energy row
    constexpr int D = 256;
    std::vector<float> row_spike(D, 0.0f);
    row_spike[17] = 10.0f; // maxabs = 10, l2^2 = 100
    std::vector<float> row_broad(D, 1.0f); // maxabs = 1, l2^2 = 256
    double s_max[2] = {0.0, 0.0}, s_l2[2] = {0.0, 0.0};
    for (int d = 0; d < D; ++d) {
        s_max[0] = std::max(s_max[0], (double) std::fabs(row_spike[d]));
        s_max[1] = std::max(s_max[1], (double) std::fabs(row_broad[d]));
        s_l2[0] += (double) row_spike[d] * (double) row_spike[d];
        s_l2[1] += (double) row_broad[d] * (double) row_broad[d];
    }
    select_top_k(s_max, 2, 1, m0, m1, kept);
    check(kept[0] == 0, "maxabs selects sharp spike row");
    select_top_k(s_l2, 2, 1, m0, m1, kept);
    check(kept[0] == 1, "l2 selects broad energy row");

    printf("test-sjkvarn-seal-keep host checks: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails;
}

static ggml_backend_dev_t find_cuda_device() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                std::strstr(ggml_backend_dev_name(dev), "CUDA") != nullptr) {
            return dev;
        }
    }
    return nullptr;
}

// Deterministic synthetic rotated-KV test case with injected high-magnitude outlier K rows
// inside the sealed body [S, B) so that keeping top-5% K rows at TQ6 produces a large,
// unambiguous quality improvement over 4-bit body quantization.
struct synth_case {
    int D = 256;
    int nh = 24;
    int hkv = 4;
    int S = 128;
    int G = 128;
    int n_groups = 2;
    int cap = 512;
    int N = 512;     // S(128) + 2*G(256) + tail(128) = 512
    int n_kv_pad = 512;
    int nq = 8;
    ggml_type kv_type = GGML_TYPE_TQ6_0;
    bool paged = false;
};

static void fill_synth_data(
        const synth_case & sc,
        std::vector<float> & q_f32,
        std::vector<float> & k_f32,
        std::vector<float> & v_f32) {
    std::mt19937 rng(20261218 + sc.D + sc.nq * 7 + (sc.kv_type == GGML_TYPE_Q8_0 ? 101 : 0));
    std::normal_distribution<float> dist(0.0f, 0.35f);

    q_f32.resize((size_t) sc.D * sc.nq * sc.nh);
    k_f32.resize((size_t) sc.N * sc.hkv * sc.D);
    v_f32.resize((size_t) sc.N * sc.hkv * sc.D);
    for (float & x : q_f32) x = dist(rng);
    for (float & x : k_f32) x = dist(rng);
    for (float & x : v_f32) x = dist(rng);

    // Inject 6 outlier K rows per sealed group (4.69% of 128) with sharp channel spikes + broad norm boost
    // and align Q with those outlier directions so attention weights strongly depend on their exact K values.
    const int outlier_toks[6] = { 5, 19, 44, 63, 88, 117 };
    for (int g = 0; g < sc.n_groups; ++g) {
        for (int oi = 0; oi < 6; ++oi) {
            const int pos = sc.S + g * sc.G + outlier_toks[oi];
            for (int h = 0; h < sc.hkv; ++h) {
                float * kr = k_f32.data() + ((size_t) pos * sc.hkv + h) * sc.D;
                for (int d = 0; d < sc.D; ++d) {
                    kr[d] *= 6.0f;
                }
                kr[(oi * 37 + h * 13) % sc.D] += (oi % 2 == 0 ? 18.0f : -18.0f);
            }
        }
    }
}

static int run_cuda_dump(const synth_case & sc, const char * out_path, bool ref_tq6k_4v) {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        fprintf(stderr, "SKIP: no CUDA device found\n");
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    std::vector<float> q_f32, k_f32, v_f32;
    fill_synth_data(sc, q_f32, k_f32, v_f32);

    const int width = sc.hkv * sc.D;
    const int B = sc.S + sc.n_groups * sc.G;
    const int pool_groups = sc.paged ? sc.n_groups + 2 : sc.n_groups;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);

    // Prepare staging rows [S + cap, width] in kv_type (TQ6_0 or Q8_0) plus CPU-decoded F16 copies for reference.
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;
    std::vector<uint8_t> k_ring(row_bytes * ring_rows, 0);
    std::vector<uint8_t> v_ring(row_bytes * ring_rows, 0);
    std::vector<ggml_fp16_t> k_tq6_f16((size_t) sc.N * width);
    std::vector<ggml_fp16_t> k_dec_f16((size_t) sc.N * width);
    std::vector<ggml_fp16_t> v_dec_f16((size_t) sc.N * width);

    std::vector<float> tmp(width);
    std::vector<block_tq6_0> tmp_tq6((size_t) width / QK_TQ6);
    for (int p = 0; p < sc.N; ++p) {
        const int row = p < sc.S ? p : sc.S + (p - sc.S) % sc.cap;
        const float * kp = k_f32.data() + (size_t) p * width;
        const float * vp = v_f32.data() + (size_t) p * width;
        if (sc.kv_type == GGML_TYPE_TQ6_0) {
            quantize_row_tq6_0_rotated_ref(kp, (block_tq6_0 *) (k_ring.data() + (size_t) row * row_bytes), width);
            quantize_row_tq6_0_rotated_ref(vp, (block_tq6_0 *) (v_ring.data() + (size_t) row * row_bytes), width);
            dequantize_row_tq6_0((const block_tq6_0 *) (k_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), k_tq6_f16.data() + (size_t) p * width, width);
            ggml_fp32_to_fp16_row(tmp.data(), k_dec_f16.data() + (size_t) p * width, width);
            dequantize_row_tq6_0((const block_tq6_0 *) (v_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), v_dec_f16.data() + (size_t) p * width, width);
        } else {
            quantize_row_q8_0_ref(kp, (block_q8_0 *) (k_ring.data() + (size_t) row * row_bytes), width);
            quantize_row_q8_0_ref(vp, (block_q8_0 *) (v_ring.data() + (size_t) row * row_bytes), width);
            dequantize_row_q8_0((const block_q8_0 *) (k_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), k_dec_f16.data() + (size_t) p * width, width);
            // Reference TQ6 of the Q8_0 row (what phase 1 stores in side buffer for Q8_0 staging)
            quantize_row_tq6_0_rotated_ref(tmp.data(), tmp_tq6.data(), width);
            dequantize_row_tq6_0(tmp_tq6.data(), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), k_tq6_f16.data() + (size_t) p * width, width);
            dequantize_row_q8_0((const block_q8_0 *) (v_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), v_dec_f16.data() + (size_t) p * width, width);
        }
    }

    // Build causal mask [n_kv_pad, nq] F16
    std::vector<ggml_fp16_t> mask_f16((size_t) sc.n_kv_pad * sc.nq);
    for (int j = 0; j < sc.nq; ++j) {
        for (int p = 0; p < sc.n_kv_pad; ++p) {
            const float mv = p <= (sc.N - sc.nq + j) ? 0.0f : -INFINITY;
            mask_f16[(size_t) j * sc.n_kv_pad + p] = ggml_fp32_to_fp16(mv);
        }
    }

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
    ggml_tensor * t_out  = nullptr;

    ggml_tensor * t_k_ref = nullptr;
    ggml_tensor * t_v_ref = nullptr;
    ggml_tensor * t_k_ring = nullptr;
    ggml_tensor * t_v_ring = nullptr;
    ggml_tensor * t_body = nullptr;
    ggml_tensor * t_desc = nullptr;

    std::vector<ggml_fp16_t> ref_k_h, ref_v_h;
    if (ref_tq6k_4v) {
        // Explicit plain F16 reference: TQ6 K in body [S, B), 4-bit sealed V in body [S, B), staging outside.
        ref_k_h.assign((size_t) sc.n_kv_pad * sc.hkv * sc.D, ggml_fp32_to_fp16(0.0f));
        ref_v_h.assign((size_t) sc.n_kv_pad * sc.hkv * sc.D, ggml_fp32_to_fp16(0.0f));
        std::vector<uint8_t> rec(layout.bytes);
        std::vector<float> vrow(sc.D);
        for (int h = 0; h < sc.hkv; ++h) {
            for (int p = 0; p < sc.N; ++p) {
                const ggml_fp16_t * ks = (p >= sc.S && p < B ? k_tq6_f16.data() : k_dec_f16.data()) + (size_t) p * width + h * sc.D;
                std::memcpy(ref_k_h.data() + ((size_t) h * sc.n_kv_pad + p) * sc.D, ks, (size_t) sc.D * sizeof(ggml_fp16_t));
                if (p < sc.S || p >= B) {
                    const ggml_fp16_t * vs = v_dec_f16.data() + (size_t) p * width + h * sc.D;
                    std::memcpy(ref_v_h.data() + ((size_t) h * sc.n_kv_pad + p) * sc.D, vs, (size_t) sc.D * sizeof(ggml_fp16_t));
                }
            }
            for (int g = 0; g < sc.n_groups; ++g) {
                const int p0 = sc.S + g * sc.G;
                ggml_sj_kvarn::seal_group(
                    k_dec_f16.data() + (size_t) p0 * width + h * sc.D,
                    v_dec_f16.data() + (size_t) p0 * width + h * sc.D,
                    width, layout, 16, rec.data(), false);
                for (int t = 0; t < sc.G; ++t) {
                    ggml_sj_kvarn::decode_v_row(rec.data(), layout, t, vrow.data(), false);
                    ggml_fp32_to_fp16_row(vrow.data(), ref_v_h.data() + ((size_t) h * sc.n_kv_pad + p0 + t) * sc.D, sc.D);
                }
            }
        }
        t_k_ref = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, sc.D, sc.n_kv_pad, sc.hkv, 1);
        t_v_ref = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, sc.D, sc.n_kv_pad, sc.hkv, 1);
        t_out = ggml_flash_attn_ext(ctx, t_q, t_k_ref, t_v_ref, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    } else {
        t_k_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
        t_v_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
        t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * pool_groups);
        t_body->op_params[1] = sc.G;
        t_body->op_params[7] = GGML_TYPE_F32;

        const int desc_len = GGML_SJKVARN_DESC_N_ENTRIES + (sc.paged ? sc.n_groups : 0);
        t_desc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, desc_len);

        ggml_tensor * sealed = ggml_sj_kvarn_seal_dyn(ctx, t_body, t_k_ring, t_v_ring, t_desc, sc.D, sc.G, 4, 4, 16, sc.n_groups);
        const size_t head_bytes = ggml_row_size(sc.kv_type, sc.D);
        ggml_tensor * kv = ggml_view_4d(ctx, t_k_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
        ggml_tensor * vv = ggml_view_4d(ctx, t_v_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
        t_out = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sj_kvarn(t_out, sealed, t_desc, 4, 4, sc.n_kv_pad);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
    if (ref_tq6k_4v) {
        ggml_backend_tensor_set(t_k_ref, ref_k_h.data(), 0, ref_k_h.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_v_ref, ref_v_h.data(), 0, ref_v_h.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(t_k_ring, k_ring.data(), 0, k_ring.size());
        ggml_backend_tensor_set(t_v_ring, v_ring.data(), 0, v_ring.size());
        std::vector<int32_t> desc_h(GGML_SJKVARN_DESC_N_ENTRIES + (sc.paged ? sc.n_groups : 0), 0);
        desc_h[GGML_SJKVARN_DESC_S]         = sc.S;
        desc_h[GGML_SJKVARN_DESC_CAP]       = sc.cap;
        desc_h[GGML_SJKVARN_DESC_B]         = B;
        desc_h[GGML_SJKVARN_DESC_B_OLD]     = sc.S;
        desc_h[GGML_SJKVARN_DESC_N]         = sc.N;
        desc_h[GGML_SJKVARN_DESC_QPOS0]     = sc.N - sc.nq;
        desc_h[GGML_SJKVARN_DESC_G]         = sc.G;
        desc_h[GGML_SJKVARN_DESC_D]         = sc.D;
        desc_h[GGML_SJKVARN_DESC_HKV]       = sc.hkv;
        desc_h[GGML_SJKVARN_DESC_RECBYTES]  = (int32_t) layout.bytes;
        desc_h[GGML_SJKVARN_DESC_TYPE_K]    = (int32_t) sc.kv_type;
        desc_h[GGML_SJKVARN_DESC_TYPE_V]    = (int32_t) sc.kv_type;
        desc_h[GGML_SJKVARN_DESC_BODY_TYPE] = (int32_t) GGML_TYPE_F32;
        desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = (int32_t) sc.kv_type;
        if (sc.paged) {
            desc_h[GGML_SJKVARN_DESC_TABLE] = 1;
            // Non-identity physical group slots to verify paged table mapping.
            desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 0] = 3;
            desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 1] = 1;
        }
        ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));
    }

    ggml_backend_graph_compute(backend, gf);

    std::vector<float> out_h(ggml_nelements(t_out));
    ggml_backend_tensor_get(t_out, out_h.data(), 0, out_h.size() * sizeof(float));

    std::ofstream f(out_path, std::ios::binary);
    f.write((const char *) out_h.data(), (std::streamsize) (out_h.size() * sizeof(float)));
    f.close();

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

#ifndef _WIN32
static std::vector<float> read_f32_file(const char * path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    GGML_ASSERT(f.good());
    const size_t nbytes = (size_t) f.tellg();
    f.seekg(0);
    std::vector<float> v(nbytes / sizeof(float));
    f.read((char *) v.data(), (std::streamsize) nbytes);
    return v;
}

static void calc_err(const std::vector<float> & a, const std::vector<float> & b, double & nmse, double & max_abs) {
    GGML_ASSERT(a.size() == b.size());
    double num = 0.0, den = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
        max_abs = std::max(max_abs, std::fabs(d));
    }
    nmse = den > 0.0 ? num / den : num;
}

static int run_child(const char * exe, const std::string & env_emu, const std::string & env_pct,
                     const std::string & env_score, const std::string & mode,
                     int D, int nq, const char * kv_str, int paged, const std::string & out_path) {
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        setenv("LLAMA_SJKVARN_SEAL_KEEP_EMU", env_emu.c_str(), 1);
        setenv("LLAMA_SJKVARN_SEAL_KEEP_PCT", env_pct.c_str(), 1);
        setenv("LLAMA_SJKVARN_SEAL_KEEP_SCORE", env_score.c_str(), 1);
        const std::string sD = std::to_string(D);
        const std::string sNq = std::to_string(nq);
        const std::string sPaged = std::to_string(paged);
        execl(exe, exe, mode.c_str(), sD.c_str(), sNq.c_str(), kv_str, sPaged.c_str(), out_path.c_str(), (char *) nullptr);
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static int test_cuda_suite(const char * exe) {
    if (find_cuda_device() == nullptr) {
        printf("test-sjkvarn-seal-keep CUDA suite: SKIP (no CUDA device)\n");
        return 0;
    }
    int fails = 0;
    struct spec { int D; int nq; const char * kv; int paged; };
    const spec specs[] = {
        { 256,   8, "tq6", 0 },
        { 256, 128, "tq6", 1 },
        { 512,   8, "q8",  0 },
        { 512, 128, "q8",  1 },
    };
    const std::string tmp_dir = "/tmp/sealtop5_test_" + std::to_string((int) getpid());
    GGML_ASSERT(system(("mkdir -p " + tmp_dir).c_str()) == 0);

    for (const auto & s : specs) {
        const std::string p_ref  = tmp_dir + "/ref.f32";
        const std::string p_base = tmp_dir + "/base.f32";
        const std::string p_p0   = tmp_dir + "/p0.f32";
        const std::string p_p5m  = tmp_dir + "/p5m.f32";
        const std::string p_p5l  = tmp_dir + "/p5l.f32";
        const std::string p_p100 = tmp_dir + "/p100.f32";

        GGML_ASSERT(run_child(exe, "0", "0",   "maxabs", "--cuda-ref",  s.D, s.nq, s.kv, s.paged, p_ref)  == 0);
        GGML_ASSERT(run_child(exe, "0", "0",   "maxabs", "--cuda-dump", s.D, s.nq, s.kv, s.paged, p_base) == 0);
        GGML_ASSERT(run_child(exe, "1", "0",   "maxabs", "--cuda-dump", s.D, s.nq, s.kv, s.paged, p_p0)   == 0);
        GGML_ASSERT(run_child(exe, "1", "5",   "maxabs", "--cuda-dump", s.D, s.nq, s.kv, s.paged, p_p5m)  == 0);
        GGML_ASSERT(run_child(exe, "1", "5",   "l2",     "--cuda-dump", s.D, s.nq, s.kv, s.paged, p_p5l)  == 0);
        GGML_ASSERT(run_child(exe, "1", "100", "maxabs", "--cuda-dump", s.D, s.nq, s.kv, s.paged, p_p100) == 0);

        const auto v_ref  = read_f32_file(p_ref.c_str());
        const auto v_base = read_f32_file(p_base.c_str());
        const auto v_p0   = read_f32_file(p_p0.c_str());
        const auto v_p5m  = read_f32_file(p_p5m.c_str());
        const auto v_p5l  = read_f32_file(p_p5l.c_str());
        const auto v_p100 = read_f32_file(p_p100.c_str());

        double nmse_p0_base = 0, max_p0_base = 0;
        double nmse_p100_ref = 0, max_p100_ref = 0;
        double nmse_p0_ref = 0, max_p0_ref = 0;
        double nmse_p5m_ref = 0, max_p5m_ref = 0;
        double nmse_p5l_ref = 0, max_p5l_ref = 0;

        calc_err(v_p0,   v_base, nmse_p0_base,  max_p0_base);
        calc_err(v_p100, v_ref,  nmse_p100_ref, max_p100_ref);
        calc_err(v_p0,   v_ref,  nmse_p0_ref,   max_p0_ref);
        calc_err(v_p5m,  v_ref,  nmse_p5m_ref,  max_p5m_ref);
        calc_err(v_p5l,  v_ref,  nmse_p5l_ref,  max_p5l_ref);

        const bool ok_p0   = nmse_p0_base  < 1e-4 && max_p0_base  < 5e-2;
        const bool ok_p100 = nmse_p100_ref < 1e-4 && max_p100_ref < 5e-2;
        const bool ok_p5m  = nmse_p5m_ref  < nmse_p0_ref * 0.5;
        const bool ok_p5l  = nmse_p5l_ref  < nmse_p0_ref * 0.5;
        const bool ok = ok_p0 && ok_p100 && ok_p5m && ok_p5l;

        printf("CUDA D=%d nq=%d kv=%s paged=%d: p0_vs_base=%.6f(max=%.4f) p100_vs_ref=%.6f(max=%.4f) "
               "vs_ref[p0=%.6f p5_maxabs=%.6f p5_l2=%.6f] %s\n",
               s.D, s.nq, s.kv, s.paged,
               nmse_p0_base, max_p0_base, nmse_p100_ref, max_p100_ref,
               nmse_p0_ref, nmse_p5m_ref, nmse_p5l_ref,
               ok ? "PASS" : "FAIL");
        if (!ok) {
            ++fails;
        }
    }
    (void) system(("rm -rf " + tmp_dir).c_str());
    return fails;
}
#endif

int main(int argc, char ** argv) {
    if (argc == 7 && (strcmp(argv[1], "--cuda-dump") == 0 || strcmp(argv[1], "--cuda-ref") == 0)) {
        synth_case sc;
        sc.D       = atoi(argv[2]);
        sc.nh      = sc.D == 512 ? 32 : 24;
        sc.hkv     = 4;
        sc.nq      = atoi(argv[3]);
        sc.kv_type = strcmp(argv[4], "q8") == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_TQ6_0;
        sc.paged   = atoi(argv[5]) != 0;
        return run_cuda_dump(sc, argv[6], strcmp(argv[1], "--cuda-ref") == 0);
    }

    int fails = test_host_helpers();
    const bool cpu_only = argc >= 2 && strcmp(argv[1], "--cpu-only") == 0;
#ifndef _WIN32
    if (!cpu_only) {
        fails += test_cuda_suite(argv[0]);
    }
#else
    (void) cpu_only;
#endif
    return fails == 0 ? 0 : 1;
}
