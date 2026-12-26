// SEALTOP5 phase-1 unit and CUDA parity/safety tests:
//   test-sjkvarn-seal-keep             runs host unit tests + llama state-restore guard + CUDA suite (if CUDA available)
//   test-sjkvarn-seal-keep --cpu-only  runs host unit tests + llama state-restore guard only

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-sjkvarn-fp32.h"
#include "ggml-sjkvarn-seal-keep.h"
#include "gguf.h"
#include "llama.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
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

    // 3. State restore rejection predicate (Blocking 1)
    check(!should_reject_state_restore(false, 0.0, 4),   "EMU=0 allows sealed restore");
    check(!should_reject_state_restore(false, 5.0, 4),   "EMU=0 pct=5 predicate false (cfg aborts elsewhere)");
    check(!should_reject_state_restore(true,  0.0, 4),   "EMU=1 pct=0 allows sealed restore");
    check(!should_reject_state_restore(true,  5.0, 0),   "EMU=1 pct=5 n_rec=0 allows unsealed restore");
    check(should_reject_state_restore(true,   5.0, 1),   "EMU=1 pct=5 n_rec=1 rejects sealed restore");
    check(should_reject_state_restore(true, 100.0, 10),  "EMU=1 pct=100 n_rec=10 rejects sealed restore");

    // 4. Deterministic tie-breaking + NaN sanitization + mask_slot bijection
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

    // 5. k_keep = 0 and k_keep = 128 boundary checks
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

    // 6. Outlier discrimination: maxabs prefers sharp 1-channel spike; l2 prefers broad energy row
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

// End-to-end llama_kv_cache::state_read_sj_kvarn test on a tiny synthetic CPU model (Blocking 1).
static void fill_synth_model_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.05f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp((size_t) ggml_nelements(tensor));
    for (float & v : tmp) {
        v = dis(gen);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static int run_state_restore_child(bool expect_sealed_reject) {
    constexpr uint32_t n_vocab = 64, n_layer = 2, head_dim = 256;
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(2048));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(2 * head_dim));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        std::vector<std::string> toks(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            toks[i] = "t" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   toks);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }

    ggml_backend_dev_t no_devs[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = no_devs; // CPU-only so this runs even with --cpu-only
    llama_model * model = llama_model_init_from_user(meta, fill_synth_model_tensor, nullptr, mp);
    gguf_free(meta);
    if (!model) {
        fprintf(stderr, "FAIL state_restore: failed to init synthetic model\n");
        return 1;
    }

    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 1024;
        cp.n_batch = 128;
        cp.n_ubatch = 128;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.sj_kvarn_bits_k = 4;
        cp.sj_kvarn_bits_v = 4;
        cp.sj_kvarn_body_type = GGML_TYPE_F32;
        cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
        cp.sj_kvarn_sink_type = GGML_TYPE_F16;
        cp.sj_kvarn_sink = 128;
        cp.sj_kvarn_tail = 128;
        cp.sj_kvarn_tail_max = 128;
        return llama_init_from_model(model, cp);
    };

    auto eval_tokens = [](llama_context * ctx, int n_tok) {
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        for (int pos = 0; pos < n_tok; pos += 128) {
            const int chunk = std::min(128, n_tok - pos);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < chunk; ++i) {
                const llama_token tok = (llama_token) (((pos + i) * 7 + 3) % 64);
                const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
                const llama_pos p = pos + i;
                llama_batch_ext_set_pos(batch, idx, &p);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                llama_batch_ext_free(batch);
                return false;
            }
        }
        llama_batch_ext_free(batch);
        return true;
    };

    // 1. Save a state with sealed groups (512 tokens > sink 128 + tail 128 => n_rec >= 2)
    llama_context * src_sealed = make_ctx();
    if (!src_sealed || !eval_tokens(src_sealed, 512)) {
        fprintf(stderr, "FAIL state_restore: eval 512 failed\n");
        return 1;
    }
    std::vector<uint8_t> buf_sealed(llama_state_seq_get_size(src_sealed, 0));
    const size_t got_sealed = llama_state_seq_get_data(src_sealed, buf_sealed.data(), buf_sealed.size(), 0);
    llama_free(src_sealed);
    if (got_sealed == 0) {
        fprintf(stderr, "FAIL state_restore: save sealed state failed\n");
        return 1;
    }

    // 2. Save a state with zero sealed groups (64 tokens < sink 128 => n_rec == 0)
    llama_context * src_unsealed = make_ctx();
    if (!src_unsealed || !eval_tokens(src_unsealed, 64)) {
        fprintf(stderr, "FAIL state_restore: eval 64 failed\n");
        return 1;
    }
    std::vector<uint8_t> buf_unsealed(llama_state_seq_get_size(src_unsealed, 0));
    const size_t got_unsealed = llama_state_seq_get_data(src_unsealed, buf_unsealed.data(), buf_unsealed.size(), 0);
    llama_free(src_unsealed);
    if (got_unsealed == 0) {
        fprintf(stderr, "FAIL state_restore: save unsealed state failed\n");
        return 1;
    }

    // 3. Restore sealed state into a fresh context
    llama_context * dst1 = make_ctx();
    const size_t res_sealed = llama_state_seq_set_data(dst1, buf_sealed.data(), got_sealed, 0);
    llama_free(dst1);

    // 4. Restore unsealed state (n_rec == 0) into a fresh context (always allowed)
    llama_context * dst2 = make_ctx();
    const size_t res_unsealed = llama_state_seq_set_data(dst2, buf_unsealed.data(), got_unsealed, 0);
    llama_free(dst2);

    llama_model_free(model);

    const bool sealed_ok = expect_sealed_reject ? (res_sealed == 0) : (res_sealed == got_sealed);
    const bool unsealed_ok = (res_unsealed == got_unsealed);
    if (!sealed_ok || !unsealed_ok) {
        fprintf(stderr, "FAIL state_restore: expect_reject=%d res_sealed=%zu/%zu res_unsealed=%zu/%zu\n",
                expect_sealed_reject ? 1 : 0, res_sealed, got_sealed, res_unsealed, got_unsealed);
        return 1;
    }
    return 0;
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

// Synthetic rotated-KV test case with TWO DISJOINT outlier sets per 128-row sealed group:
//   Set A (6 spike rows):  sharp opposite spikes +-14.0 on 2 channels (huge maxabs ~14, modest L2^2 ~400)
//   Set B (6 broad rows):  broad +-2.2 pattern across all D channels (modest maxabs <=3.2, huge L2^2 >=1200)
//   116 background rows:   small Gaussian (maxabs ~0.8, L2^2 ~16-32)
// This forces SCORE_MAXABS at P=5 to pick EXACTLY Set A and SCORE_L2 at P=5 to pick EXACTLY Set B.
static constexpr int kSpikeToks[6] = {  5, 19, 44, 63, 88, 117 };
static constexpr int kBroadToks[6] = { 11, 27, 51, 74, 96, 121 };

struct synth_case {
    int D = 256;
    int nh = 24;
    int hkv = 4;
    int S = 128;
    int G = 128;
    int n_groups = 2;
    int cap = 512;
    int N = 512; // S(128) + 2*G(256) + tail(128) = 512
    int n_kv_pad = 512;
    int nq = 8;
    ggml_type kv_type = GGML_TYPE_TQ6_0;
    bool paged = false;
    bool strided_q = false;
};

static void fill_synth_data(
        const synth_case & sc,
        std::vector<float> & q_f32,
        std::vector<float> & k_f32,
        std::vector<float> & v_f32) {
    const int type_seed = sc.kv_type == GGML_TYPE_Q8_0 ? 101 : (sc.kv_type == GGML_TYPE_F16 ? 202 : 0);
    std::mt19937 rng(20261218 + sc.D + sc.nq * 7 + type_seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    q_f32.resize((size_t) sc.D * sc.nq * sc.nh);
    k_f32.resize((size_t) sc.N * sc.hkv * sc.D);
    v_f32.resize((size_t) sc.N * sc.hkv * sc.D);
    for (float & x : q_f32) x = dist(rng);
    for (float & x : k_f32) x = dist(rng);
    for (float & x : v_f32) x = dist(rng);

    const int gqa = sc.nh / sc.hkv;
    for (int g = 0; g < sc.n_groups; ++g) {
        // Set A: 6 sharp-spike rows (wins maxabs, loses L2)
        for (int oi = 0; oi < 6; ++oi) {
            const int pos = sc.S + g * sc.G + kSpikeToks[oi];
            for (int h = 0; h < sc.hkv; ++h) {
                float * kr = k_f32.data() + ((size_t) pos * sc.hkv + h) * sc.D;
                float * vr = v_f32.data() + ((size_t) pos * sc.hkv + h) * sc.D;
                const int c1 = (oi * 37 + h * 13 + g * 7) % sc.D;
                const int c2 = (c1 + 73) % sc.D;
                kr[c1] = (oi % 2 == 0) ? 14.0f : -14.0f;
                kr[c2] = (oi % 2 == 0) ? -13.5f : 13.5f;
                for (int d = 0; d < sc.D; ++d) {
                    vr[d] += ((d + oi) % 2 == 0 ? 2.5f : -2.5f);
                }
            }
        }
        // Set B: 6 broad-energy rows (wins L2, loses maxabs)
        for (int oi = 0; oi < 6; ++oi) {
            const int pos = sc.S + g * sc.G + kBroadToks[oi];
            for (int h = 0; h < sc.hkv; ++h) {
                float * kr = k_f32.data() + ((size_t) pos * sc.hkv + h) * sc.D;
                float * vr = v_f32.data() + ((size_t) pos * sc.hkv + h) * sc.D;
                for (int d = 0; d < sc.D; ++d) {
                    const float sign = (((d * 17 + oi * 5 + h * 3 + g) & 1) == 0) ? 1.0f : -1.0f;
                    const float val = sign * (2.2f + 0.4f * (float) ((d + oi) % 3) / 2.0f);
                    kr[d] = std::max(-3.0f, std::min(3.0f, val));
                    vr[d] += (((d + oi + 1) % 3 == 0) ? 3.0f : -1.5f);
                }
            }
        }
    }

    // Align even query heads with Set A (spike rows) and odd query heads with Set B (broad-energy rows)
    // in the unsaturated mid-softmax regime (target logit ~2.6 at both D=256 and D=512) so softmax
    // weights are maximally sensitive to K quantization error on BOTH Set A and Set B.
    const float sqrt_d      = std::sqrt((float) sc.D);
    const float spike_scale = 2.6f * sqrt_d / 378.25f;
    const float broad_scale = 2.6f / (6.0f * sqrt_d);
    for (int h = 0; h < sc.hkv; ++h) {
        for (int gh = 0; gh < gqa; ++gh) {
            const int qh = h * gqa + gh;
            for (int q = 0; q < sc.nq; ++q) {
                float * qr = q_f32.data() + ((size_t) qh * sc.nq + q) * sc.D;
                if (sc.n_groups > 0) {
                    const int g_pick = q % sc.n_groups;
                    const int oi_pick = (q / sc.n_groups) % 6;
                    if (gh % 2 == 0) {
                        const float * ks = k_f32.data() + ((size_t) (sc.S + g_pick * sc.G + kSpikeToks[oi_pick]) * sc.hkv + h) * sc.D;
                        for (int d = 0; d < sc.D; ++d) {
                            qr[d] += spike_scale * ks[d];
                        }
                    } else {
                        const float * kb = k_f32.data() + ((size_t) (sc.S + g_pick * sc.G + kBroadToks[oi_pick]) * sc.hkv + h) * sc.D;
                        for (int d = 0; d < sc.D; ++d) {
                            qr[d] += broad_scale * kb[d];
                        }
                    }
                }
            }
        }
    }
}

enum ref_mode : int {
    REF_NONE      = 0,
    REF_P0        = 1,
    REF_P100      = 2,
    REF_P5_MAXABS = 3,
    REF_P5_L2     = 4,
};

struct staged_kv_data {
    std::vector<uint8_t> k_ring;
    std::vector<uint8_t> v_ring;
    std::vector<ggml_fp16_t> k_tq6_f16;
    std::vector<ggml_fp16_t> k_dec_f16;
    std::vector<ggml_fp16_t> v_dec_f16;
    std::vector<ggml_fp16_t> mask_f16;
};

static staged_kv_data build_staged_kv(
        const synth_case & sc,
        const std::vector<float> & k_f32,
        const std::vector<float> & v_f32) {
    staged_kv_data d;
    const int width = sc.hkv * sc.D;
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;
    d.k_ring.assign(row_bytes * ring_rows, 0);
    d.v_ring.assign(row_bytes * ring_rows, 0);
    d.k_tq6_f16.resize((size_t) sc.N * width);
    d.k_dec_f16.resize((size_t) sc.N * width);
    d.v_dec_f16.resize((size_t) sc.N * width);

    std::vector<float> tmp(width);
    std::vector<block_tq6_0> tmp_tq6((size_t) width / QK_TQ6);
    for (int p = 0; p < sc.N; ++p) {
        const int row = p < sc.S ? p : sc.S + (p - sc.S) % sc.cap;
        const float * kp = k_f32.data() + (size_t) p * width;
        const float * vp = v_f32.data() + (size_t) p * width;
        if (sc.kv_type == GGML_TYPE_TQ6_0) {
            quantize_row_tq6_0_rotated_ref(kp, (block_tq6_0 *) (d.k_ring.data() + (size_t) row * row_bytes), width);
            quantize_row_tq6_0_rotated_ref(vp, (block_tq6_0 *) (d.v_ring.data() + (size_t) row * row_bytes), width);
            dequantize_row_tq6_0((const block_tq6_0 *) (d.k_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.k_tq6_f16.data() + (size_t) p * width, width);
            ggml_fp32_to_fp16_row(tmp.data(), d.k_dec_f16.data() + (size_t) p * width, width);
            dequantize_row_tq6_0((const block_tq6_0 *) (d.v_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.v_dec_f16.data() + (size_t) p * width, width);
        } else if (sc.kv_type == GGML_TYPE_Q8_0) {
            quantize_row_q8_0_ref(kp, (block_q8_0 *) (d.k_ring.data() + (size_t) row * row_bytes), width);
            quantize_row_q8_0_ref(vp, (block_q8_0 *) (d.v_ring.data() + (size_t) row * row_bytes), width);
            dequantize_row_q8_0((const block_q8_0 *) (d.k_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.k_dec_f16.data() + (size_t) p * width, width);
            quantize_row_tq6_0_rotated_ref(tmp.data(), tmp_tq6.data(), width);
            dequantize_row_tq6_0(tmp_tq6.data(), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.k_tq6_f16.data() + (size_t) p * width, width);
            dequantize_row_q8_0((const block_q8_0 *) (d.v_ring.data() + (size_t) row * row_bytes), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.v_dec_f16.data() + (size_t) p * width, width);
        } else {
            ggml_fp16_t * kr = (ggml_fp16_t *) (d.k_ring.data() + (size_t) row * row_bytes);
            ggml_fp16_t * vr = (ggml_fp16_t *) (d.v_ring.data() + (size_t) row * row_bytes);
            ggml_fp32_to_fp16_row(kp, kr, width);
            ggml_fp32_to_fp16_row(vp, vr, width);
            std::memcpy(d.k_dec_f16.data() + (size_t) p * width, kr, (size_t) width * sizeof(ggml_fp16_t));
            std::memcpy(d.v_dec_f16.data() + (size_t) p * width, vr, (size_t) width * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(kr, tmp.data(), width);
            quantize_row_tq6_0_rotated_ref(tmp.data(), tmp_tq6.data(), width);
            dequantize_row_tq6_0(tmp_tq6.data(), tmp.data(), width);
            ggml_fp32_to_fp16_row(tmp.data(), d.k_tq6_f16.data() + (size_t) p * width, width);
        }
    }

    d.mask_f16.resize((size_t) sc.n_kv_pad * sc.nq);
    for (int j = 0; j < sc.nq; ++j) {
        for (int p = 0; p < sc.n_kv_pad; ++p) {
            const float mv = p <= (sc.N - sc.nq + j) ? 0.0f : -INFINITY;
            d.mask_f16[(size_t) j * sc.n_kv_pad + p] = ggml_fp32_to_fp16(mv);
        }
    }
    return d;
}

static int run_cuda_dump(const synth_case & sc, const char * out_path, ref_mode rmode) {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        fprintf(stderr, "SKIP: no CUDA device found\n");
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    std::vector<float> q_f32, k_f32, v_f32;
    fill_synth_data(sc, q_f32, k_f32, v_f32);
    const staged_kv_data skv = build_staged_kv(sc, k_f32, v_f32);

    const int width = sc.hkv * sc.D;
    const int B = sc.S + sc.n_groups * sc.G;
    const int pool_groups = sc.paged ? sc.n_groups + 2 : sc.n_groups;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * t_q_base = nullptr;
    ggml_tensor * t_q      = nullptr;
    std::vector<float> q_strided_h;
    if (sc.strided_q && rmode == REF_NONE) {
        // Construct a Q view whose nb[1] = D*4 (16-byte aligned) and nb[2] = D*nq*4 + 4 (NOT 16-byte aligned).
        const size_t elems_per_head = (size_t) sc.D * sc.nq + 1; // +1 float = +4 bytes unaligned head stride
        t_q_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) (elems_per_head * sc.nh));
        const size_t nb1 = (size_t) sc.D * sizeof(float);
        const size_t nb2 = elems_per_head * sizeof(float);
        const size_t nb3 = nb2 * sc.nh;
        t_q = ggml_view_4d(ctx, t_q_base, sc.D, sc.nq, sc.nh, 1, nb1, nb2, nb3, 0);
        q_strided_h.assign(elems_per_head * sc.nh, 0.0f);
        for (int h = 0; h < sc.nh; ++h) {
            std::memcpy(q_strided_h.data() + (size_t) h * elems_per_head,
                        q_f32.data() + (size_t) h * sc.D * sc.nq,
                        (size_t) sc.D * sc.nq * sizeof(float));
        }
    } else {
        t_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
    }
    ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
    ggml_tensor * t_out  = nullptr;

    ggml_tensor * t_k_ref = nullptr;
    ggml_tensor * t_v_ref = nullptr;
    ggml_tensor * t_k_ring = nullptr;
    ggml_tensor * t_v_ring = nullptr;
    ggml_tensor * t_body = nullptr;
    ggml_tensor * t_desc = nullptr;

    std::vector<ggml_fp16_t> ref_k_h, ref_v_h;
    if (rmode != REF_NONE) {
        using namespace ggml_sj_kvarn::seal_keep;
        ref_k_h.assign((size_t) sc.n_kv_pad * sc.hkv * sc.D, ggml_fp32_to_fp16(0.0f));
        ref_v_h.assign((size_t) sc.n_kv_pad * sc.hkv * sc.D, ggml_fp32_to_fp16(0.0f));
        std::vector<uint8_t> rec(layout.bytes);
        std::vector<float> krow(sc.D), vrow(sc.D);
        for (int h = 0; h < sc.hkv; ++h) {
            for (int p = 0; p < sc.N; ++p) {
                if (p < sc.S || p >= B) {
                    const ggml_fp16_t * ks = skv.k_dec_f16.data() + (size_t) p * width + h * sc.D;
                    const ggml_fp16_t * vs = skv.v_dec_f16.data() + (size_t) p * width + h * sc.D;
                    std::memcpy(ref_k_h.data() + ((size_t) h * sc.n_kv_pad + p) * sc.D, ks, (size_t) sc.D * sizeof(ggml_fp16_t));
                    std::memcpy(ref_v_h.data() + ((size_t) h * sc.n_kv_pad + p) * sc.D, vs, (size_t) sc.D * sizeof(ggml_fp16_t));
                }
            }
            for (int g = 0; g < sc.n_groups; ++g) {
                const int p0 = sc.S + g * sc.G;
                ggml_sj_kvarn::seal_group_op(
                    skv.k_dec_f16.data() + (size_t) p0 * width + h * sc.D,
                    skv.v_dec_f16.data() + (size_t) p0 * width + h * sc.D,
                    width, layout, 16, rec.data(), false);

                uint64_t m0 = 0, m1 = 0;
                uint8_t kept[MAX_G] = {};
                if (rmode == REF_P0) {
                    m0 = 0ULL;
                    m1 = 0ULL;
                } else if (rmode == REF_P100) {
                    m0 = ~0ULL;
                    m1 = ~0ULL;
                } else {
                    double scores[MAX_G] = {};
                    for (int t = 0; t < sc.G; ++t) {
                        const ggml_fp16_t * kr = skv.k_dec_f16.data() + (size_t) (p0 + t) * width + h * sc.D;
                        double acc = 0.0;
                        for (int d = 0; d < sc.D; ++d) {
                            const double v = (double) ggml_fp16_to_fp32(kr[d]);
                            if (rmode == REF_P5_L2) {
                                acc += v * v;
                            } else {
                                acc = std::max(acc, std::fabs(v));
                            }
                        }
                        scores[t] = acc;
                    }
                    const int cnt = select_top_k(scores, sc.G, 6, m0, m1, kept);
                    GGML_ASSERT(cnt == 6);
                    // Verify our synthetic fixture actually separates Set A (maxabs) from Set B (l2)!
                    const int * expected = (rmode == REF_P5_L2) ? kBroadToks : kSpikeToks;
                    for (int i = 0; i < 6; ++i) {
                        GGML_ASSERT((int) kept[i] == expected[i]);
                    }
                }

                for (int t = 0; t < sc.G; ++t) {
                    if (mask_test(m0, m1, t)) {
                        const ggml_fp16_t * ks = skv.k_tq6_f16.data() + (size_t) (p0 + t) * width + h * sc.D;
                        std::memcpy(ref_k_h.data() + ((size_t) h * sc.n_kv_pad + p0 + t) * sc.D, ks, (size_t) sc.D * sizeof(ggml_fp16_t));
                    } else {
                        ggml_sj_kvarn::decode_k_row(rec.data(), layout, t, krow.data(), false);
                        ggml_fp32_to_fp16_row(krow.data(), ref_k_h.data() + ((size_t) h * sc.n_kv_pad + p0 + t) * sc.D, sc.D);
                    }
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

    if (sc.strided_q && rmode == REF_NONE) {
        ggml_backend_tensor_set(t_q_base, q_strided_h.data(), 0, q_strided_h.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    }
    ggml_backend_tensor_set(t_mask, skv.mask_f16.data(), 0, skv.mask_f16.size() * sizeof(ggml_fp16_t));
    if (rmode != REF_NONE) {
        ggml_backend_tensor_set(t_k_ref, ref_k_h.data(), 0, ref_k_h.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_v_ref, ref_v_h.data(), 0, ref_v_h.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(t_k_ring, skv.k_ring.data(), 0, skv.k_ring.size());
        ggml_backend_tensor_set(t_v_ring, skv.v_ring.data(), 0, skv.v_ring.size());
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
        desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = 0; // inline sink in rows [0, S) of staging tensor
        if (sc.paged) {
            desc_h[GGML_SJKVARN_DESC_TABLE] = 1;
            desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 0] = 3;
            desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 1] = 1;
        }
        ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));
    }

    ggml_backend_graph_compute(backend, gf);

    std::vector<float> out_h((size_t) ggml_nelements(t_out));
    ggml_backend_tensor_get(t_out, out_h.data(), 0, out_h.size() * sizeof(float));

    std::ofstream f(out_path, std::ios::binary);
    f.write((const char *) out_h.data(), (std::streamsize) (out_h.size() * sizeof(float)));
    f.close();

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

// Incremental sealing test (Should-Fix 6): seal group 0 first (B_old=S, B=S+G), run FA,
// then seal group 1 (B_old=S+G, B=S+2G), run FA, and dump final output.
static int run_cuda_incremental(const synth_case & sc, const char * out_path) {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) return 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    std::vector<float> q_f32, k_f32, v_f32;
    fill_synth_data(sc, q_f32, k_f32, v_f32);
    const staged_kv_data skv = build_staged_kv(sc, k_f32, v_f32);

    const int width = sc.hkv * sc.D;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;
    const int pool_groups = sc.n_groups + 2;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
    ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
    ggml_tensor * t_k_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_v_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * pool_groups);
    t_body->op_params[1] = sc.G;
    t_body->op_params[7] = GGML_TYPE_F32;
    ggml_tensor * t_desc   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES + sc.n_groups);

    ggml_tensor * sealed = ggml_sj_kvarn_seal_dyn(ctx, t_body, t_k_ring, t_v_ring, t_desc, sc.D, sc.G, 4, 4, 16, sc.n_groups);
    const size_t head_bytes = ggml_row_size(sc.kv_type, sc.D);
    ggml_tensor * kv = ggml_view_4d(ctx, t_k_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * vv = ggml_view_4d(ctx, t_v_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * t_out = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(t_out, sealed, t_desc, 4, 4, sc.n_kv_pad);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, skv.mask_f16.data(), 0, skv.mask_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_k_ring, skv.k_ring.data(), 0, skv.k_ring.size());
    ggml_backend_tensor_set(t_v_ring, skv.v_ring.data(), 0, skv.v_ring.size());

    std::vector<int32_t> desc_h(GGML_SJKVARN_DESC_N_ENTRIES + sc.n_groups, 0);
    desc_h[GGML_SJKVARN_DESC_S]         = sc.S;
    desc_h[GGML_SJKVARN_DESC_CAP]       = sc.cap;
    desc_h[GGML_SJKVARN_DESC_N]         = sc.N;
    desc_h[GGML_SJKVARN_DESC_QPOS0]     = sc.N - sc.nq;
    desc_h[GGML_SJKVARN_DESC_G]         = sc.G;
    desc_h[GGML_SJKVARN_DESC_D]         = sc.D;
    desc_h[GGML_SJKVARN_DESC_HKV]       = sc.hkv;
    desc_h[GGML_SJKVARN_DESC_RECBYTES]  = (int32_t) layout.bytes;
    desc_h[GGML_SJKVARN_DESC_TYPE_K]    = (int32_t) sc.kv_type;
    desc_h[GGML_SJKVARN_DESC_TYPE_V]    = (int32_t) sc.kv_type;
    desc_h[GGML_SJKVARN_DESC_BODY_TYPE] = (int32_t) GGML_TYPE_F32;
    desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = 0; // inline sink in rows [0, S) of staging tensor
    desc_h[GGML_SJKVARN_DESC_TABLE]     = 1;
    desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 0] = 3;
    desc_h[GGML_SJKVARN_DESC_N_ENTRIES + 1] = 1;

    // Step 1: seal group 0 only
    desc_h[GGML_SJKVARN_DESC_B_OLD] = sc.S;
    desc_h[GGML_SJKVARN_DESC_B]     = sc.S + sc.G;
    ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));
    ggml_backend_graph_compute(backend, gf);

    // Step 2: seal group 1 only (group 0's side-buffer entry must survive!)
    desc_h[GGML_SJKVARN_DESC_B_OLD] = sc.S + sc.G;
    desc_h[GGML_SJKVARN_DESC_B]     = sc.S + 2 * sc.G;
    ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> out_h((size_t) ggml_nelements(t_out));
    ggml_backend_tensor_get(t_out, out_h.data(), 0, out_h.size() * sizeof(float));
    std::ofstream f(out_path, std::ios::binary);
    f.write((const char *) out_h.data(), (std::streamsize) (out_h.size() * sizeof(float)));
    f.close();

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

// Short prompt test (Should-Fix 3): B == B_OLD == S -> 0 sealed records, 0 substitutions.
static int run_cuda_no_seal() {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) return 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    synth_case sc;
    sc.N = sc.S;
    sc.n_groups = 0;
    std::vector<float> q_f32, k_f32, v_f32;
    fill_synth_data(sc, q_f32, k_f32, v_f32);
    const staged_kv_data skv = build_staged_kv(sc, k_f32, v_f32);

    const int width = sc.hkv * sc.D;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;
    const int body_groups = 2;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
    ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
    ggml_tensor * t_k_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_v_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * body_groups);
    t_body->op_params[1] = sc.G;
    t_body->op_params[7] = GGML_TYPE_F32;
    ggml_tensor * t_desc   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);

    ggml_tensor * sealed = ggml_sj_kvarn_seal_dyn(ctx, t_body, t_k_ring, t_v_ring, t_desc, sc.D, sc.G, 4, 4, 16, body_groups);
    const size_t head_bytes = ggml_row_size(sc.kv_type, sc.D);
    ggml_tensor * kv = ggml_view_4d(ctx, t_k_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * vv = ggml_view_4d(ctx, t_v_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * t_out = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(t_out, sealed, t_desc, 4, 4, sc.n_kv_pad);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, skv.mask_f16.data(), 0, skv.mask_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_k_ring, skv.k_ring.data(), 0, skv.k_ring.size());
    ggml_backend_tensor_set(t_v_ring, skv.v_ring.data(), 0, skv.v_ring.size());

    std::vector<int32_t> desc_h(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    desc_h[GGML_SJKVARN_DESC_S]         = sc.S;
    desc_h[GGML_SJKVARN_DESC_CAP]       = sc.cap;
    desc_h[GGML_SJKVARN_DESC_B]         = sc.S; // B == B_OLD == S
    desc_h[GGML_SJKVARN_DESC_B_OLD]     = sc.S;
    desc_h[GGML_SJKVARN_DESC_N]         = sc.S;
    desc_h[GGML_SJKVARN_DESC_QPOS0]     = sc.S - sc.nq;
    desc_h[GGML_SJKVARN_DESC_G]         = sc.G;
    desc_h[GGML_SJKVARN_DESC_D]         = sc.D;
    desc_h[GGML_SJKVARN_DESC_HKV]       = sc.hkv;
    desc_h[GGML_SJKVARN_DESC_RECBYTES]  = (int32_t) layout.bytes;
    desc_h[GGML_SJKVARN_DESC_TYPE_K]    = (int32_t) sc.kv_type;
    desc_h[GGML_SJKVARN_DESC_TYPE_V]    = (int32_t) sc.kv_type;
    desc_h[GGML_SJKVARN_DESC_BODY_TYPE] = (int32_t) GGML_TYPE_F32;
    desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = 0; // inline sink in rows [0, S) of staging tensor
    ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));

    ggml_backend_graph_compute(backend, gf);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

// Blocking 2 test: repeatedly create/destroy contexts with alternating D and capacity,
// run each graph 4 times (past CUDA graph warmup=2), and verify VRAM does not leak.
static int run_cuda_lifetime() {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) return 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    size_t free_after_warmup = 0;
    size_t total_mem = 0;
    for (int iter = 0; iter < 8; ++iter) {
        synth_case sc;
        sc.D = (iter % 2 == 0) ? 256 : 512;
        sc.nh = sc.D == 512 ? 32 : 24;
        sc.hkv = 4;
        sc.n_groups = (iter % 2 == 0) ? 2 : 6;
        sc.cap = 1024;
        sc.N = sc.S + sc.n_groups * sc.G + 128;
        sc.n_kv_pad = ((sc.N + 255) / 256) * 256;
        sc.nq = 8;
        sc.kv_type = GGML_TYPE_Q8_0;

        std::vector<float> q_f32, k_f32, v_f32;
        fill_synth_data(sc, q_f32, k_f32, v_f32);
        const staged_kv_data skv = build_staged_kv(sc, k_f32, v_f32);

        const int width = sc.hkv * sc.D;
        const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
        const size_t row_bytes = ggml_row_size(sc.kv_type, width);
        const int ring_rows = sc.S + sc.cap;

        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
        ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
        ggml_tensor * t_k_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
        ggml_tensor * t_v_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
        ggml_tensor * t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * sc.n_groups);
        t_body->op_params[1] = sc.G;
        t_body->op_params[7] = GGML_TYPE_F32;
        ggml_tensor * t_desc   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);

        ggml_tensor * sealed = ggml_sj_kvarn_seal_dyn(ctx, t_body, t_k_ring, t_v_ring, t_desc, sc.D, sc.G, 4, 4, 16, sc.n_groups);
        const size_t head_bytes = ggml_row_size(sc.kv_type, sc.D);
        ggml_tensor * kv = ggml_view_4d(ctx, t_k_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
        ggml_tensor * vv = ggml_view_4d(ctx, t_v_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
        ggml_tensor * t_out = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sj_kvarn(t_out, sealed, t_desc, 4, 4, sc.n_kv_pad);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t_out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
        ggml_backend_tensor_set(t_mask, skv.mask_f16.data(), 0, skv.mask_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_k_ring, skv.k_ring.data(), 0, skv.k_ring.size());
        ggml_backend_tensor_set(t_v_ring, skv.v_ring.data(), 0, skv.v_ring.size());

        std::vector<int32_t> desc_h(GGML_SJKVARN_DESC_N_ENTRIES, 0);
        desc_h[GGML_SJKVARN_DESC_S]         = sc.S;
        desc_h[GGML_SJKVARN_DESC_CAP]       = sc.cap;
        desc_h[GGML_SJKVARN_DESC_B]         = sc.S + sc.n_groups * sc.G;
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
        desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = 0; // inline sink in rows [0, S) of staging tensor
        ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));

        // Run 4 times (past CUDA graph warmup=2) to verify EMU nodes never enter graph capture.
        std::vector<float> first_out((size_t) ggml_nelements(t_out));
        std::vector<float> cur_out((size_t) ggml_nelements(t_out));
        for (int r = 0; r < 4; ++r) {
            if (r == 1) {
                desc_h[GGML_SJKVARN_DESC_B_OLD] = desc_h[GGML_SJKVARN_DESC_B];
                ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));
            }
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_tensor_get(t_out, cur_out.data(), 0, cur_out.size() * sizeof(float));
            if (r == 0) {
                first_out = cur_out;
            } else if (cur_out != first_out) {
                fprintf(stderr, "FAIL lifetime: iter=%d run=%d output drifted\n", iter, r);
                return 1;
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        size_t free_now = 0;
        ggml_backend_dev_memory(dev, &free_now, &total_mem);
        if (iter == 1) {
            free_after_warmup = free_now;
        } else if (iter == 7 && free_after_warmup > free_now + (8ULL << 20)) {
            fprintf(stderr, "FAIL lifetime: VRAM leaked %zu bytes across 6 alloc/free cycles\n",
                    free_after_warmup - free_now);
            return 1;
        }
    }

    ggml_backend_free(backend);
    return 0;
}

// Blocking 1 CUDA-level fail-closed tests:
//   overwrite_existing = true:  seal -> FA succeeds -> overwrite t_body via set_tensor -> FA must trap!
//   overwrite_existing = false: fresh unsealed t_body with B > S -> FA must trap!
static int run_cuda_body_failclosed(bool overwrite_existing) {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) return 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    synth_case sc;
    std::vector<float> q_f32, k_f32, v_f32;
    fill_synth_data(sc, q_f32, k_f32, v_f32);
    const staged_kv_data skv = build_staged_kv(sc, k_f32, v_f32);

    const int width = sc.hkv * sc.D;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);
    ggml_tensor * t_q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 1);
    ggml_tensor * t_mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, sc.n_kv_pad, sc.nq);
    ggml_tensor * t_k_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_v_ring = ggml_new_tensor_2d(ctx, sc.kv_type, width, ring_rows);
    ggml_tensor * t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * sc.n_groups);
    t_body->op_params[1] = sc.G;
    t_body->op_params[7] = GGML_TYPE_F32;
    ggml_tensor * t_desc   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);

    const size_t head_bytes = ggml_row_size(sc.kv_type, sc.D);
    ggml_tensor * kv = ggml_view_4d(ctx, t_k_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * vv = ggml_view_4d(ctx, t_v_ring, sc.D, ring_rows, sc.hkv, 1, row_bytes, head_bytes, row_bytes * ring_rows, 0);
    ggml_tensor * sealed = overwrite_existing
        ? ggml_sj_kvarn_seal_dyn(ctx, t_body, t_k_ring, t_v_ring, t_desc, sc.D, sc.G, 4, 4, 16, sc.n_groups)
        : t_body;
    ggml_tensor * t_out_seal = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(t_out_seal, sealed, t_desc, 4, 4, sc.n_kv_pad);

    ggml_tensor * t_out_noseal = ggml_flash_attn_ext(ctx, t_q, kv, vv, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(t_out_noseal, t_body, t_desc, 4, 4, sc.n_kv_pad);

    ggml_cgraph * gf1 = ggml_new_graph(ctx);
    ggml_cgraph * gf2 = ggml_new_graph(ctx);
    GGML_ASSERT(gf1 != nullptr && gf2 != nullptr);
    ggml_build_forward_expand(gf1, t_out_seal);
    ggml_build_forward_expand(gf2, t_out_noseal);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, skv.mask_f16.data(), 0, skv.mask_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_k_ring, skv.k_ring.data(), 0, skv.k_ring.size());
    ggml_backend_tensor_set(t_v_ring, skv.v_ring.data(), 0, skv.v_ring.size());

    std::vector<int32_t> desc_h(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    desc_h[GGML_SJKVARN_DESC_S]         = sc.S;
    desc_h[GGML_SJKVARN_DESC_CAP]       = sc.cap;
    desc_h[GGML_SJKVARN_DESC_B]         = sc.S + sc.n_groups * sc.G;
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
    desc_h[GGML_SJKVARN_DESC_SINK_TYPE] = 0; // inline sink in rows [0, S) of staging tensor
    ggml_backend_tensor_set(t_desc, desc_h.data(), 0, desc_h.size() * sizeof(int32_t));

    if (overwrite_existing) {
        // First run seals and succeeds.
        ggml_backend_graph_compute(backend, gf1);
        // Simulate restoring another sequence's sealed body bytes over t_body.
        std::vector<uint8_t> restored(layout.bytes, 0);
        ggml_backend_tensor_set(t_body, restored.data(), 0, restored.size());
        // Now running FA without re-sealing must fail closed (trap)!
        ggml_backend_graph_compute(backend, gf2);
    } else {
        // Fresh unsealed body with B > S: FA must fail closed (trap)!
        ggml_backend_graph_compute(backend, gf2);
    }

    ggml_backend_synchronize(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

// Should-Fix 4 test: packed I32 mask + 2-stream SJ-KVaRN must abort fail-closed under EMU=1.
static int run_cuda_packed_ms() {
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) return 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    synth_case sc;
    const int width = sc.hkv * sc.D;
    const auto layout = ggml_sj_kvarn::make_layout(sc.D, sc.G, 4, 4);
    const size_t row_bytes = ggml_row_size(sc.kv_type, width);
    const int ring_rows = sc.S + sc.cap;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sc.D, sc.nq, sc.nh, 2);
    ggml_tensor * t_mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, sc.n_kv_pad / 32, sc.nq, 1, 2);
    ggml_tensor * t_k_ring = ggml_new_tensor_4d(ctx, sc.kv_type, sc.D, ring_rows, sc.hkv, 2);
    ggml_tensor * t_v_ring = ggml_new_tensor_4d(ctx, sc.kv_type, sc.D, ring_rows, sc.hkv, 2);
    ggml_tensor * t_body   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) layout.bytes * sc.hkv * sc.n_groups * 2);
    t_body->op_params[1] = sc.G;
    t_body->op_params[7] = GGML_TYPE_F32;
    ggml_tensor * t_desc   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES, 2);
    (void) row_bytes;

    ggml_tensor * t_out = ggml_flash_attn_ext(ctx, t_q, t_k_ring, t_v_ring, t_mask, 1.0f / std::sqrt((float) sc.D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sj_kvarn(t_out, t_body, t_desc, 4, 4, sc.n_kv_pad);
    const int32_t stream_nkvs[2] = { sc.n_kv_pad, sc.n_kv_pad };
    ggml_flash_attn_ext_set_sj_kvarn_streams(t_out, stream_nkvs, 2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_graph_compute(backend, gf);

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

static std::string read_text_file(const std::string & path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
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

static int run_child_argv(
        const char * exe,
        const std::string & env_emu,
        const std::string & env_pct,
        const std::string & env_score,
        const std::string & env_mib,
        const std::vector<std::string> & args,
        const std::string & stderr_log) {
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        if (!stderr_log.empty()) {
            const int fd = open(stderr_log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0) {
                dup2(fd, STDERR_FILENO);
                close(fd);
            }
        }
        setenv("LLAMA_SJKVARN_SEAL_KEEP_EMU", env_emu.c_str(), 1);
        setenv("LLAMA_SJKVARN_SEAL_KEEP_PCT", env_pct.c_str(), 1);
        setenv("LLAMA_SJKVARN_SEAL_KEEP_SCORE", env_score.c_str(), 1);
        if (!env_mib.empty()) {
            setenv("GGML_SJKVARN_SEAL_KEEP_EMU_MIB", env_mib.c_str(), 1);
        } else {
            unsetenv("GGML_SJKVARN_SEAL_KEEP_EMU_MIB");
        }
        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(exe));
        for (const auto & a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execv(exe, argv.data());
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 1;
}

static int test_state_restore_suite(const char * exe) {
    int fails = 0;
    const std::string tmp_dir = "/tmp/sealtop5_state_" + std::to_string((int) getpid());
    GGML_ASSERT(system(("mkdir -p " + tmp_dir).c_str()) == 0);

    const int rc_off = run_child_argv(exe, "0", "0", "maxabs", "", { "--state-restore-allow" }, tmp_dir + "/off.log");
    const int rc_p0  = run_child_argv(exe, "1", "0", "maxabs", "", { "--state-restore-allow" }, tmp_dir + "/p0.log");
    const int rc_p5  = run_child_argv(exe, "1", "5", "maxabs", "", { "--state-restore-reject" }, tmp_dir + "/p5.log");

    if (rc_off != 0) { fprintf(stderr, "FAIL state_restore EMU=0 (rc=%d)\n", rc_off); ++fails; }
    if (rc_p0  != 0) { fprintf(stderr, "FAIL state_restore EMU=1 PCT=0 (rc=%d)\n", rc_p0); ++fails; }
    if (rc_p5  != 0) { fprintf(stderr, "FAIL state_restore EMU=1 PCT=5 reject (rc=%d)\n", rc_p5); ++fails; }

    if (system(("rm -rf " + tmp_dir).c_str()) != 0) {}
    printf("test-sjkvarn-seal-keep state-restore guard: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails;
}

static int test_cuda_suite(const char * exe) {
    if (find_cuda_device() == nullptr) {
        printf("test-sjkvarn-seal-keep CUDA suite: SKIP (no CUDA device)\n");
        return 0;
    }
    int fails = 0;
    const std::string tmp_dir = "/tmp/sealtop5_test_" + std::to_string((int) getpid());
    GGML_ASSERT(system(("mkdir -p " + tmp_dir).c_str()) == 0);

    // A. Exact mixed-precision parity + score discrimination + F16/TQ6/Q8 staging + paged + grouped scratch
    struct spec { int D; int nq; const char * kv; int paged; const char * mib; int strided_q; };
    const spec specs[] = {
        { 256,   8, "tq6", 0, "",  0 },
        { 256, 128, "f16", 1, "",  0 }, // F16 staging
        { 512,   8, "q8",  0, "",  0 },
        { 512, 128, "q8",  1, "1", 0 }, // grouped scratch (hpg < hkv)
        { 512,   8, "q8",  0, "",  1 }, // Should-Fix 5: D=512 strided Q (nb[1] 16B aligned, nb[2] unaligned)
    };

    for (const auto & s : specs) {
        const std::string p_ref0   = tmp_dir + "/ref0.f32";
        const std::string p_ref100 = tmp_dir + "/ref100.f32";
        const std::string p_ref5m  = tmp_dir + "/ref5m.f32";
        const std::string p_ref5l  = tmp_dir + "/ref5l.f32";
        const std::string p_base   = tmp_dir + "/base.f32";
        const std::string p_p0     = tmp_dir + "/p0.f32";
        const std::string p_p5m    = tmp_dir + "/p5m.f32";
        const std::string p_p5l    = tmp_dir + "/p5l.f32";
        const std::string p_p100   = tmp_dir + "/p100.f32";
        const std::string l_p0     = tmp_dir + "/p0.log";
        const std::string l_p5m    = tmp_dir + "/p5m.log";
        const std::string l_p5l    = tmp_dir + "/p5l.log";

        auto mk_args = [&](const char * mode, const std::string & out) {
            return std::vector<std::string>{
                mode, std::to_string(s.D), std::to_string(s.nq), s.kv,
                std::to_string(s.paged), std::to_string(s.strided_q), out
            };
        };

        GGML_ASSERT(run_child_argv(exe, "0", "0",   "maxabs", "",    mk_args("--cuda-ref0",   p_ref0),   "") == 0);
        GGML_ASSERT(run_child_argv(exe, "0", "0",   "maxabs", "",    mk_args("--cuda-ref100", p_ref100), "") == 0);
        GGML_ASSERT(run_child_argv(exe, "0", "0",   "maxabs", "",    mk_args("--cuda-ref5m",  p_ref5m),  "") == 0);
        GGML_ASSERT(run_child_argv(exe, "0", "0",   "maxabs", "",    mk_args("--cuda-ref5l",  p_ref5l),  "") == 0);
        GGML_ASSERT(run_child_argv(exe, "0", "0",   "maxabs", "",    mk_args("--cuda-dump",   p_base),   "") == 0);
        GGML_ASSERT(run_child_argv(exe, "1", "0",   "maxabs", s.mib, mk_args("--cuda-dump",   p_p0),     l_p0) == 0);
        GGML_ASSERT(run_child_argv(exe, "1", "5",   "maxabs", s.mib, mk_args("--cuda-dump",   p_p5m),    l_p5m) == 0);
        GGML_ASSERT(run_child_argv(exe, "1", "5",   "l2",     s.mib, mk_args("--cuda-dump",   p_p5l),    l_p5l) == 0);
        GGML_ASSERT(run_child_argv(exe, "1", "100", "maxabs", s.mib, mk_args("--cuda-dump",   p_p100),   "") == 0);

        const auto v_ref0   = read_f32_file(p_ref0.c_str());
        const auto v_ref100 = read_f32_file(p_ref100.c_str());
        const auto v_ref5m  = read_f32_file(p_ref5m.c_str());
        const auto v_ref5l  = read_f32_file(p_ref5l.c_str());
        const auto v_base   = read_f32_file(p_base.c_str());
        const auto v_p0     = read_f32_file(p_p0.c_str());
        const auto v_p5m    = read_f32_file(p_p5m.c_str());
        const auto v_p5l    = read_f32_file(p_p5l.c_str());
        const auto v_p100   = read_f32_file(p_p100.c_str());

        double n_p0_ref = 0, m_p0_ref = 0;
        double n_p0_b = 0, m_p0_b = 0;
        double n_p100 = 0, m_p100 = 0;
        double n_p5m  = 0, m_p5m  = 0;
        double n_p5l  = 0, m_p5l  = 0;
        double n_5m_vs_5l = 0, m_tmp = 0;
        double n_5m_vs_100 = 0, n_5l_vs_5m = 0, n_5l_vs_100 = 0;
        double n_5m_vs_p0 = 0, n_5l_vs_p0 = 0;

        calc_err(v_p0,   v_ref0,   n_p0_ref,    m_p0_ref);
        calc_err(v_p0,   s.strided_q ? v_ref0 : v_base, n_p0_b, m_p0_b);
        calc_err(v_p100, v_ref100, n_p100,      m_p100);
        calc_err(v_p5m,  v_ref5m,  n_p5m,       m_p5m);
        calc_err(v_p5l,  v_ref5l,  n_p5l,       m_p5l);
        calc_err(v_p5m,  v_ref5l,  n_5m_vs_5l,  m_tmp);
        calc_err(v_p5m,  v_ref100, n_5m_vs_100, m_tmp);
        calc_err(v_p5l,  v_ref5m,  n_5l_vs_5m,  m_tmp);
        calc_err(v_p5l,  v_ref100, n_5l_vs_100, m_tmp);
        calc_err(v_p5m,  v_p0,     n_5m_vs_p0,  m_tmp);
        calc_err(v_p5l,  v_p0,     n_5l_vs_p0,  m_tmp);

        const std::string log_p0  = read_text_file(l_p0);
        const std::string log_p5m = read_text_file(l_p5m);
        const std::string log_p5l = read_text_file(l_p5l);

        const bool ok_logs =
            log_p0.find("SEALTOP5 seal executed") == std::string::npos &&
            log_p0.find("SEALTOP5 FA substituted") == std::string::npos &&
            log_p0.find("seal_records=0") != std::string::npos &&
            log_p0.find("fa_rows_sub=0/1024") != std::string::npos &&
            log_p5m.find("SEALTOP5 seal executed: records_written=8 rows_kept=48/1024") != std::string::npos &&
            log_p5m.find("SEALTOP5 FA substituted: rows_substituted=48/1024") != std::string::npos &&
            log_p5m.find("active_entries=0 active_bytes=0") != std::string::npos &&
            log_p5m.find("per_head=[h0:seal=12/256") != std::string::npos &&
            log_p5l.find("SEALTOP5 seal executed: records_written=8 rows_kept=48/1024") != std::string::npos &&
            log_p5l.find("SEALTOP5 FA substituted: rows_substituted=48/1024") != std::string::npos &&
            (!s.strided_q || log_p5m.find("q_copy=1") != std::string::npos);

        // At nq > 8, base (EMU=0) uses INT8-QK prefill (I8QKPP), which adds ~1e-4 INT8 quantization
        // noise vs plain F16 FA; p0 vs independent ref0 must always stay < 1e-4.
        const double base_nmse_lim = (s.nq > 8 && s.D == 256) ? 5e-4 : 1e-4;
        const bool ok_parity =
            n_p0_ref < 1e-4 && m_p0_ref < 5e-2 &&
            n_p0_b < base_nmse_lim && m_p0_b < 5e-2 &&
            n_p100 < 1e-4 && m_p100 < 5e-2 &&
            n_p5m  < 1e-4 && m_p5m  < 5e-2 &&
            n_p5l  < 1e-4 && m_p5l  < 5e-2;
        const bool ok_discrim =
            n_5m_vs_5l  > std::max(1e-4, 10.0 * n_p5m) &&
            n_5m_vs_100 > std::max(1e-4, 10.0 * n_p5m) &&
            n_5l_vs_5m  > std::max(1e-4, 10.0 * n_p5l) &&
            n_5l_vs_100 > std::max(1e-4, 10.0 * n_p5l) &&
            n_5m_vs_p0  > std::max(1e-4, 10.0 * n_p5m) &&
            n_5l_vs_p0  > std::max(1e-4, 10.0 * n_p5l);
        const bool ok = ok_parity && ok_discrim && ok_logs;

        printf("CUDA D=%d nq=%d kv=%s paged=%d mib=%s stridedQ=%d: "
               "p0_ref=%.6f p0_base=%.6f p5m=%.6f p5l=%.6f p100=%.6f | "
               "cross[5m_vs_5l=%.5f 5m_vs_100=%.5f 5l_vs_5m=%.5f 5l_vs_100=%.5f] logs=%d %s\n",
               s.D, s.nq, s.kv, s.paged, s.mib[0] ? s.mib : "256", s.strided_q,
               n_p0_ref, n_p0_b, n_p5m, n_p5l, n_p100,
               n_5m_vs_5l, n_5m_vs_100, n_5l_vs_5m, n_5l_vs_100,
               ok_logs ? 1 : 0, ok ? "PASS" : "FAIL");
        if (!ok) {
            if (!ok_logs) {
                fprintf(stderr, "  log_p0:\n%s\n  log_p5m:\n%s\n", log_p0.c_str(), log_p5m.c_str());
            }
            ++fails;
        }
    }

    // B. Incremental sealing test (Should-Fix 6)
    {
        const std::string p_ref5m = tmp_dir + "/inc_ref5m.f32";
        const std::string p_inc   = tmp_dir + "/inc_out.f32";
        const std::string l_inc   = tmp_dir + "/inc.log";
        GGML_ASSERT(run_child_argv(exe, "0", "0", "maxabs", "", { "--cuda-ref5m", "256", "8", "tq6", "1", "0", p_ref5m }, "") == 0);
        GGML_ASSERT(run_child_argv(exe, "1", "5", "maxabs", "", { "--cuda-incremental", "256", "8", "tq6", p_inc }, l_inc) == 0);
        double nmse = 0, max_abs = 0;
        calc_err(read_f32_file(p_inc.c_str()), read_f32_file(p_ref5m.c_str()), nmse, max_abs);
        const std::string log_inc = read_text_file(l_inc);
        const bool ok = nmse < 1e-4 && max_abs < 5e-2 &&
            log_inc.find("seal_records=8 seal_rows_kept=48/1024") != std::string::npos;
        printf("CUDA incremental-seal D=256 paged: nmse=%.6f max=%.4f %s\n", nmse, max_abs, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    }

    // C. Short prompt zero-substitution check (Should-Fix 3: B == B_OLD == S)
    {
        const std::string l_ns = tmp_dir + "/noseal.log";
        const int rc = run_child_argv(exe, "1", "5", "maxabs", "", { "--cuda-no-seal" }, l_ns);
        const std::string log_ns = read_text_file(l_ns);
        const bool ok = rc == 0 &&
            log_ns.find("SEALTOP5 seal executed") == std::string::npos &&
            log_ns.find("SEALTOP5 FA substituted") == std::string::npos &&
            log_ns.find("seal_records=0 seal_rows_kept=0/0") != std::string::npos &&
            log_ns.find("fa_rows_sub=0/0") != std::string::npos;
        printf("CUDA zero-seal (B==B_OLD==S) honesty: rc=%d %s\n", rc, ok ? "PASS" : "FAIL");
        if (!ok) {
            fprintf(stderr, "  log_ns:\n%s\n", log_ns.c_str());
            ++fails;
        }
    }

    // D. Buffer lifetime / VRAM cleanup / repeated calls > graph warmup (Blocking 2)
    {
        const std::string l_life = tmp_dir + "/life.log";
        const int rc = run_child_argv(exe, "1", "100", "maxabs", "", { "--cuda-lifetime" }, l_life);
        const std::string log_life = read_text_file(l_life);
        const bool ok = rc == 0 && log_life.find("active_entries=0 active_bytes=0") != std::string::npos;
        printf("CUDA lifetime + no-leak + no-graph-capture: rc=%d %s\n", rc, ok ? "PASS" : "FAIL");
        if (!ok) {
            fprintf(stderr, "  log_life:\n%s\n", log_life.c_str());
            ++fails;
        }
    }

    // E. Blocking 1 CUDA-level fail-closed on body overwrite / unsealed body (must CUDA trap -> SIGABRT 134, not SIGSEGV 139)
    {
        const std::string l_ov = tmp_dir + "/ov.log";
        const std::string l_un = tmp_dir + "/un.log";
        const int rc_ov = run_child_argv(exe, "1", "100", "maxabs", "", { "--cuda-body-overwrite" }, l_ov);
        const int rc_un = run_child_argv(exe, "1", "5",   "maxabs", "", { "--cuda-unsealed-body" },  l_un);
        const std::string log_ov = read_text_file(l_ov);
        const std::string log_un = read_text_file(l_un);
        const auto has_cuda_trap = [](const std::string & s) {
            return s.find("illegal instruction") != std::string::npos ||
                   s.find("unspecified launch failure") != std::string::npos;
        };
        const bool ok_ov = rc_ov == 134 &&
            log_ov.find("SEALTOP5 seal executed") != std::string::npos &&
            has_cuda_trap(log_ov);
        const bool ok_un = rc_un == 134 &&
            has_cuda_trap(log_un);
        const bool ok = ok_ov && ok_un;
        printf("CUDA body overwrite/unsealed fail-closed: rc_ov=%d(ok=%d) rc_un=%d(ok=%d) %s\n",
               rc_ov, ok_ov ? 1 : 0, rc_un, ok_un ? 1 : 0, ok ? "PASS" : "FAIL");
        if (!ok) {
            fprintf(stderr, "  log_ov:\n%s\n  log_un:\n%s\n", log_ov.c_str(), log_un.c_str());
            ++fails;
        }
    }

    // F. Should-Fix 4: packed I32 mask + 2-stream SJ-KVaRN must abort fail-closed
    {
        const std::string l_ms = tmp_dir + "/ms.log";
        const int rc = run_child_argv(exe, "1", "5", "maxabs", "", { "--cuda-packed-ms" }, l_ms);
        const std::string log_ms = read_text_file(l_ms);
        const bool ok = rc != 0 && log_ms.find("does not support multi-stream SJ-KVaRN") != std::string::npos;
        printf("CUDA packed-mask multi-stream fail-closed: rc=%d %s\n", rc, ok ? "PASS" : "FAIL");
        if (!ok) {
            fprintf(stderr, "  log_ms:\n%s\n", log_ms.c_str());
            ++fails;
        }
    }

    // G. Should-Fix 5: D=512 with GQA=1 rejected by plain F16 dispatcher -> fail closed
    {
        const std::string l_gqa1 = tmp_dir + "/gqa1.log";
        const int rc = run_child_argv(exe, "1", "5", "maxabs", "", { "--cuda-d512-gqa1", tmp_dir + "/gqa1.f32" }, l_gqa1);
        const std::string log_gqa1 = read_text_file(l_gqa1);
        const bool ok = rc != 0 && log_gqa1.find("plain F16 FA dispatcher rejects") != std::string::npos;
        printf("CUDA D=512 GQA=1 fail-closed: rc=%d %s\n", rc, ok ? "PASS" : "FAIL");
        if (!ok) {
            fprintf(stderr, "  log_gqa1:\n%s\n", log_gqa1.c_str());
            ++fails;
        }
    }

    // H. Switch OFF & invalid-env fail-closed checks
    {
        const std::string p_base  = tmp_dir + "/off_base.f32";
        const std::string p_bogus = tmp_dir + "/off_bogus.f32";
        const int rc_base  = run_child_argv(exe, "0", "0", "maxabs", "", { "--cuda-dump", "256", "8", "tq6", "0", "0", p_base },  "");
        const int rc_bogus = run_child_argv(exe, "0", "0", "bogus",  "", { "--cuda-dump", "256", "8", "tq6", "0", "0", p_bogus }, "");
        const int rc_pct   = run_child_argv(exe, "0", "5", "maxabs", "", { "--cuda-dump", "256", "8", "tq6", "0", "0", p_bogus }, tmp_dir + "/err_pct.log");
        const int rc_sc    = run_child_argv(exe, "1", "5", "bogus",  "", { "--cuda-dump", "256", "8", "tq6", "0", "0", p_bogus }, tmp_dir + "/err_sc.log");
        const bool exact = (rc_base == 0 && rc_bogus == 0 && read_f32_file(p_base.c_str()) == read_f32_file(p_bogus.c_str()));
        const bool ok = exact && rc_pct != 0 && rc_sc != 0;
        printf("CUDA switch-OFF & invalid-env: rc_bogus_off=%d exact=%d rc_pct_off=%d rc_bad_score_on=%d %s\n",
               rc_bogus, exact ? 1 : 0, rc_pct, rc_sc, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    }

    if (system(("rm -rf " + tmp_dir).c_str()) != 0) {}
    return fails;
}
#endif

static ggml_type parse_kv_type(const char * s) {
    if (strcmp(s, "q8") == 0)  return GGML_TYPE_Q8_0;
    if (strcmp(s, "f16") == 0) return GGML_TYPE_F16;
    return GGML_TYPE_TQ6_0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "--state-restore-allow") == 0) {
        return run_state_restore_child(/*expect_sealed_reject=*/false);
    }
    if (argc == 2 && strcmp(argv[1], "--state-restore-reject") == 0) {
        return run_state_restore_child(/*expect_sealed_reject=*/true);
    }
    if (argc == 8 && (strcmp(argv[1], "--cuda-dump") == 0 ||
                      strcmp(argv[1], "--cuda-ref0") == 0 ||
                      strcmp(argv[1], "--cuda-ref100") == 0 ||
                      strcmp(argv[1], "--cuda-ref5m") == 0 ||
                      strcmp(argv[1], "--cuda-ref5l") == 0)) {
        synth_case sc;
        sc.D         = atoi(argv[2]);
        sc.nh        = sc.D == 512 ? 32 : 24;
        sc.hkv       = 4;
        sc.nq        = atoi(argv[3]);
        sc.kv_type   = parse_kv_type(argv[4]);
        sc.paged     = atoi(argv[5]) != 0;
        sc.strided_q = atoi(argv[6]) != 0;
        ref_mode rm = REF_NONE;
        if (strcmp(argv[1], "--cuda-ref0") == 0) rm = REF_P0;
        else if (strcmp(argv[1], "--cuda-ref100") == 0) rm = REF_P100;
        else if (strcmp(argv[1], "--cuda-ref5m") == 0) rm = REF_P5_MAXABS;
        else if (strcmp(argv[1], "--cuda-ref5l") == 0) rm = REF_P5_L2;
        return run_cuda_dump(sc, argv[7], rm);
    }
    if (argc == 6 && strcmp(argv[1], "--cuda-incremental") == 0) {
        synth_case sc;
        sc.D       = atoi(argv[2]);
        sc.nh      = sc.D == 512 ? 32 : 24;
        sc.hkv     = 4;
        sc.nq      = atoi(argv[3]);
        sc.kv_type = parse_kv_type(argv[4]);
        sc.paged   = true;
        return run_cuda_incremental(sc, argv[5]);
    }
    if (argc == 2 && strcmp(argv[1], "--cuda-no-seal") == 0) {
        return run_cuda_no_seal();
    }
    if (argc == 2 && strcmp(argv[1], "--cuda-lifetime") == 0) {
        return run_cuda_lifetime();
    }
    if (argc == 2 && strcmp(argv[1], "--cuda-body-overwrite") == 0) {
        return run_cuda_body_failclosed(/*overwrite_existing=*/true);
    }
    if (argc == 2 && strcmp(argv[1], "--cuda-unsealed-body") == 0) {
        return run_cuda_body_failclosed(/*overwrite_existing=*/false);
    }
    if (argc == 2 && strcmp(argv[1], "--cuda-packed-ms") == 0) {
        return run_cuda_packed_ms();
    }
    if (argc == 3 && strcmp(argv[1], "--cuda-d512-gqa1") == 0) {
        synth_case sc;
        sc.D       = 512;
        sc.nh      = 4;
        sc.hkv     = 4; // GQA = 1 -> plain F16 D=512 MMA must reject!
        sc.nq      = 8;
        sc.kv_type = GGML_TYPE_Q8_0;
        return run_cuda_dump(sc, argv[2], REF_NONE);
    }

    int fails = test_host_helpers();
    const bool cpu_only = argc >= 2 && strcmp(argv[1], "--cpu-only") == 0;
#ifndef _WIN32
    fails += test_state_restore_suite(argv[0]);
    if (!cpu_only) {
        fails += test_cuda_suite(argv[0]);
    }
#else
    (void) cpu_only;
#endif
    return fails == 0 ? 0 : 1;
}
