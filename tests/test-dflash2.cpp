// Unit and backend-parity tests for Qwen4 DFlash2 primitives (#9 & #11):
//   1. Built-in tagged shortlist auto:q4df49k (49,152 ids, 512 hot slots, default auto preservation)
//   2. llama_mtp_hot_vocab::promote_live rolling OOV promotion & invariants
//   3. GGML_OP_DFLASH2_CONV fused op vs exact unfused graph on CPU and (when present) CUDA
//   4. DFlash2 fast vs full selector parity across multiple blocks (2-row boundary & shortlist ID remapping)
//      and non-uniform unified-batch guard against mixed block widths.

#include "common.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "test-kv-writer.h"
#include "../src/llama-arch.h"
#include "../src/llama-mtp-vocab.h"
#include "../src/llama-mtp-vocab-builtin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

static std::string df_temp_dir() {
#ifdef _WIN32
    const char * td = std::getenv("TEMP");
    if (!td || !*td) {
        td = std::getenv("TMP");
    }
    return (td && *td) ? std::string(td) : std::string(".");
#else
    return std::string(P_tmpdir);
#endif
}

static void df_set_env(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

#ifdef _WIN32
static std::string df_win_quote(const char * arg) {
    const std::string s(arg ? arg : "");
    if (!s.empty() && s.find_first_of(" \t\"") == std::string::npos) {
        return s;
    }
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : s) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.append(backslashes, '\\');
            out.push_back(c);
            backslashes = 0;
        }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}
#endif

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static float next_f32(float lo, float hi) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = (float) ((g_rng >> 33) & 0xffffffu) / (float) 0x1000000u;
    return lo + u * (hi - lo);
}

static void check_hot_invariants(const llama_mtp_hot_vocab & hv) {
    std::vector<uint8_t> resident((size_t) hv.n_vocab, 0);
    for (int32_t i = 0; i < hv.n_hot; ++i) {
        const int32_t id = hv.slots[i];
        GGML_ASSERT(id >= 0 && id < hv.n_vocab);
        GGML_ASSERT(!hv.static_mask[id]);
        GGML_ASSERT(!resident[id]);
        GGML_ASSERT(hv.slot_of[id] == i);
        resident[id] = 1;
    }
    for (int64_t id = 0; id < hv.n_vocab; ++id) {
        GGML_ASSERT((hv.slot_of[id] >= 0) == (resident[id] != 0));
    }
}

static void test_q4df49k_builtin() {
    const uint64_t fp_q4   = 0x4f951848e41f4b37ULL;
    const int64_t  n_vocab = 248320;

    const char * parsed = llama_mtp_vocab_parse_auto_tag("auto:q4df49k");
    GGML_ASSERT(parsed != nullptr && std::strcmp(parsed, "q4df49k") == 0);

    int32_t n_hot = -1;
    const auto * b = llama_mtp_vocab_builtin_find_tagged(fp_q4, n_vocab, "qwen4exp", "q4df49k", n_hot);
    GGML_ASSERT(b != nullptr);
    GGML_ASSERT(b->n_sel == 49152 && b->n_vocab == n_vocab && b->ordered_ids != nullptr);
    GGML_ASSERT(n_hot == 512);

    const auto ids = llama_mtp_vocab_builtin_ids(*b);
    GGML_ASSERT(ids.size() == 49152);
    std::vector<int32_t> pos_of((size_t) n_vocab, -1);
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const int32_t id = ids[idx];
        GGML_ASSERT(id >= 0 && id < n_vocab && pos_of[id] < 0);
        pos_of[id] = (int32_t) idx;
    }
    // Critical Qwen4 special / chat / tool / thinking output tokens stay inside the static section [0, 48640)
    // (DFlash2 mask_token_id 248077 is an input-only embedding token and does not need an output shortlist slot).
    for (int32_t tok : { 248044, 248045, 248046, 248058, 248059, 248068, 248069, 248076 }) {
        GGML_ASSERT(pos_of[tok] >= 0 && pos_of[tok] < 48640);
    }

    // Default tag (empty/nullptr) and mismatched architectures must not silently select q4df49k
    int32_t nh_def = -1;
    const auto * b_def = llama_mtp_vocab_builtin_find_tagged(fp_q4, n_vocab, "qwen4exp", nullptr, nh_def);
    GGML_ASSERT(b_def != b);

    int32_t nh_q35 = -1;
    const auto * b_q35 = llama_mtp_vocab_builtin_find_tagged(fp_q4, n_vocab, "qwen35", "q4df49k", nh_q35);
    GGML_ASSERT(b_q35 == nullptr && nh_q35 == 0);
}

static void test_glim64h_builtin() {
    const uint64_t fp_g15  = 0xacce799c52257e3bULL;
    const int64_t  n_vocab = 202048;

    const char * parsed = llama_mtp_vocab_parse_auto_tag("auto:glim64h");
    GGML_ASSERT(parsed != nullptr && std::strcmp(parsed, "glim64h") == 0);

    int32_t n_hot = -1;
    const auto * b = llama_mtp_vocab_builtin_find_tagged(fp_g15, n_vocab, "muse-glimmer", "glim64h", n_hot);
    GGML_ASSERT(b != nullptr);
    GGML_ASSERT(b->n_sel == 65536 && b->n_vocab == n_vocab && b->ordered_ids != nullptr);
    GGML_ASSERT(n_hot == 8192);

    const auto ids = llama_mtp_vocab_builtin_ids(*b);
    GGML_ASSERT(ids.size() == 65536);
    std::vector<int32_t> pos_of((size_t) n_vocab, -1);
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const int32_t id = ids[idx];
        GGML_ASSERT(id >= 0 && id < n_vocab && pos_of[id] < 0);
        pos_of[id] = (int32_t) idx;
    }
    // end-of-text / end-of-message / end-of-turn / start / message stay in the static section [0, 57344): live hot-slot
    // promotion can never evict them
    for (int32_t tok : { 200001, 200007, 200008, 200022, 200023 }) {
        GGML_ASSERT(pos_of[tok] >= 0 && pos_of[tok] < 65536 - 8192);
    }

    // plain "auto" (no tag) and other architectures never pick it
    int32_t nh_def = -1;
    GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(fp_g15, n_vocab, "muse-glimmer", nullptr, nh_def) != b);
    int32_t nh_other = -1;
    GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(fp_g15, n_vocab, "qwen4exp", "glim64h", nh_other) == nullptr && nh_other == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp_g15, n_vocab, "muse-glimmer", 0) == nullptr);
}

static void test_promote_live() {
    llama_mtp_hot_vocab hv;
    std::vector<int32_t> init_ids(20);
    for (int32_t i = 0; i < 20; ++i) {
        init_ids[i] = i;
    }
    hv.init(init_ids, 128, 8); // 0..11 static, 12..19 hot
    check_hot_invariants(hv);

    // Static and already-resident hot tokens must do nothing
    GGML_ASSERT(hv.promote_live(init_ids.data(), init_ids.size()).empty());
    GGML_ASSERT(hv.live_cursor == 0);

    // Give slot 0..1 strong scores via observe() + select() so promote_live prefers lower-scored slots later
    const int32_t warm_toks[] = { 40, 40, 40, 40, 41, 41, 41, 41 };
    hv.observe(warm_toks, 8);
    const auto warm_rep = hv.select();
    GGML_ASSERT(warm_rep.size() == 2);
    check_hot_invariants(hv);

    // Promote unseen OOV tokens (with duplicates in batch)
    const int32_t batch1[] = { 50, 50, 51, 0, 40, 52 };
    const auto rep1 = hv.promote_live(batch1, sizeof(batch1) / sizeof(batch1[0]));
    GGML_ASSERT(rep1.size() == 3);
    GGML_ASSERT(hv.slot_of[50] >= 0 && hv.slot_of[51] >= 0 && hv.slot_of[52] >= 0);
    // Warm tokens 40, 41 had higher scores than unscored init slots inside the 16-slot scan window
    GGML_ASSERT(hv.slot_of[40] == 0 && hv.slot_of[41] == 1);
    check_hot_invariants(hv);

    // Repeating same OOV tokens must now be a fast no-op
    GGML_ASSERT(hv.promote_live(batch1, sizeof(batch1) / sizeof(batch1[0])).empty());

    // Over-filling batch (> n_hot unseen tokens) must yield strictly unique slot entries in rep2
    std::vector<int32_t> flood;
    for (int32_t t = 60; t < 80; ++t) {
        flood.push_back(t);
    }
    const auto rep2 = hv.promote_live(flood.data(), flood.size());
    GGML_ASSERT(rep2.size() <= (size_t) hv.n_hot);
    std::vector<uint8_t> seen_slot((size_t) hv.n_hot, 0);
    for (const auto & r : rep2) {
        GGML_ASSERT(r.slot >= 0 && r.slot < hv.n_hot && !seen_slot[r.slot]);
        seen_slot[r.slot] = 1;
        GGML_ASSERT(hv.slots[r.slot] == r.id);
    }
    check_hot_invariants(hv);

    // reset() restores initial state including live_cursor
    const auto back = hv.reset();
    GGML_ASSERT(!back.empty());
    GGML_ASSERT(hv.live_cursor == 0);
    GGML_ASSERT(hv.cands.empty());
    check_hot_invariants(hv);

    // n_hot == 0 must be a safe no-op
    llama_mtp_hot_vocab hv0;
    hv0.init(init_ids, 128, 0);
    GGML_ASSERT(hv0.promote_live(batch1, 6).empty());
}

static ggml_tensor * build_unfused_dflash2_conv(
        ggml_context * ctx,
        ggml_tensor  * hidden,
        ggml_tensor  * dynamic,
        ggml_tensor  * base,
        int64_t        n_blocks,
        int64_t        kernel_size,
        int64_t        group_size,
        int64_t        side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t block_size  = n_tokens / n_blocks;

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx,
            ggml_view_1d(ctx, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx, coeff_all, base_side);
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx,
                ggml_cont(ctx, ggml_view_4d(ctx, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx, weight, values);
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

static std::vector<float> run_conv_graph(
        ggml_backend_t               backend,
        bool                         fused,
        const std::vector<float>   & hidden_data,
        const std::vector<float>   & dynamic_data,
        const std::vector<float>   & base_data,
        int64_t                      C,
        int64_t                      B,
        int64_t                      n_blocks,
        int64_t                      K,
        int64_t                      group_size,
        int64_t                      side) {
    const int64_t n_tokens = B * n_blocks;
    const int64_t G        = C / group_size;

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true });
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, n_tokens);
    ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * K * G, n_tokens);
    ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, K, 2);

    ggml_tensor * out = fused
        ? ggml_dflash2_conv(ctx, hidden, dynamic, base, (int32_t) n_blocks, (int32_t) K, (int32_t) group_size, (int32_t) side)
        : build_unfused_dflash2_conv(ctx, hidden, dynamic, base, n_blocks, K, group_size, side);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    ggml_backend_tensor_set(hidden,  hidden_data.data(),  0, hidden_data.size()  * sizeof(float));
    ggml_backend_tensor_set(dynamic, dynamic_data.data(), 0, dynamic_data.size() * sizeof(float));
    ggml_backend_tensor_set(base,    base_data.data(),    0, base_data.size()    * sizeof(float));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t) (C * n_tokens));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void check_conv_backend(ggml_backend_t backend, const char * tag) {
    struct conv_case {
        int64_t C;
        int64_t group_size;
        int64_t K;
        int64_t B;
        int64_t n_blocks;
        int64_t side;
    };
    const conv_case cases[] = {
        { 2048, 16, 2, 1, 1, 0 }, // anchor-only edge case B < K
        { 2048, 16, 2, 8, 1, 0 }, // single decode block
        { 2048, 16, 2, 8, 3, 1 }, // batched multi-block side 1
        {   72, 18, 3, 5, 2, 1 }, // non-vec4 group_size scalar fallback
    };

    for (const auto & tc : cases) {
        const int64_t n_tokens = tc.B * tc.n_blocks;
        const int64_t G        = tc.C / tc.group_size;

        std::vector<float> h((size_t) (tc.C * n_tokens));
        std::vector<float> d((size_t) (2 * tc.K * G * n_tokens));
        std::vector<float> b((size_t) (tc.C * tc.K * 2));
        for (float & v : h) v = next_f32(-1.5f, 1.5f);
        for (float & v : d) v = next_f32(-0.8f, 0.8f);
        for (float & v : b) v = next_f32(-0.8f, 0.8f);

        const auto ref = run_conv_graph(backend, false, h, d, b, tc.C, tc.B, tc.n_blocks, tc.K, tc.group_size, tc.side);
        const auto got = run_conv_graph(backend, true,  h, d, b, tc.C, tc.B, tc.n_blocks, tc.K, tc.group_size, tc.side);
        GGML_ASSERT(ref.size() == got.size());

        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            GGML_ASSERT(std::isfinite(got[i]));
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
        printf("  [%s] C=%lld gs=%lld K=%lld B=%lld n_blocks=%lld side=%lld -> max_diff=%.3e\n",
                tag, (long long) tc.C, (long long) tc.group_size, (long long) tc.K,
                (long long) tc.B, (long long) tc.n_blocks, (long long) tc.side, (double) max_diff);
        GGML_ASSERT(max_diff < 1e-5f);
    }
}

static void test_dflash2_conv_parity() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    GGML_ASSERT(cpu != nullptr);
    check_conv_backend(cpu, "CPU");
    ggml_backend_free(cpu);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t gdev = ggml_backend_dev_get(i);
        if (gdev == nullptr || ggml_backend_dev_type(gdev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_context * pctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
        GGML_ASSERT(pctx != nullptr);
        ggml_tensor * ph = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, 64, 8);
        ggml_tensor * pd = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, 2 * 2 * 4, 8);
        ggml_tensor * pb = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, 64, 2, 2);
        ggml_tensor * po = ggml_dflash2_conv(pctx, ph, pd, pb, 1, 2, 16, 0);
        const bool ok = ggml_backend_dev_supports_op(gdev, po);
        ggml_free(pctx);
        if (!ok) {
            printf("  [%s] DFLASH2_CONV not supported; skipping\n", ggml_backend_dev_name(gdev));
            continue;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
        if (gpu != nullptr) {
            check_conv_backend(gpu, ggml_backend_dev_name(gdev));
            ggml_backend_free(gpu);
        }
    }
}

constexpr int32_t kDfVocab      = 64;
constexpr int32_t kDfEmbd       = 64;
constexpr int32_t kDfLayer      = 1;
constexpr int32_t kDfHead       = 4;
constexpr int32_t kDfHeadKv     = 2;
constexpr int32_t kDfHeadDim    = 16;
constexpr int32_t kDfFf         = 128;
constexpr int32_t kDfBlockMax   = 8;
constexpr int32_t kDfConvK      = 2;
constexpr int32_t kDfConvG      = 16;
constexpr int32_t kDfRank       = 8;
constexpr int32_t kDfTopK       = 4;
constexpr int32_t kDfShortCount = 32;
constexpr int32_t kDfHotSlots   = 8;
constexpr int32_t kDfHotTokBeg  = 48;

static uint64_t df_fnv1a(const char * s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
        h ^= *p;
        h *= 0x100000001b3ULL;
    }
    return h ? h : 1ULL;
}

static float df_rand_f32(uint64_t & st, float lo, float hi) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = (float) ((st >> 33) & 0xffffffu) / (float) 0x1000000u;
    return lo + u * (hi - lo);
}

static void df_fill_tensor_data(ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16);
    const int64_t n = ggml_nelements(t);
    std::vector<float> fvals((size_t) n);
    float * vals = t->type == GGML_TYPE_F32 ? (float *) t->data : fvals.data();
    uint64_t st = df_fnv1a(t->name);
    const std::string name(t->name);
    const bool is_norm = name.find("norm") != std::string::npos;

    if (name == "output.weight") {
        // Rows 48..55 form 4 antipodal high-norm pairs so whichever sign a non-zero hidden state
        // takes, the top-k contains multiple tokens >= 48 (proving OOV promotion + shortlist ID remapping).
        std::vector<float> basis((size_t) 4 * kDfEmbd);
        for (float & v : basis) {
            v = df_rand_f32(st, -1.5f, 1.5f);
        }
        for (int64_t r = 0; r < kDfVocab; ++r) {
            float * dst = vals + r * kDfEmbd;
            if (r >= kDfHotTokBeg && r < kDfHotTokBeg + kDfHotSlots) {
                const int64_t pair = (r - kDfHotTokBeg) / 2;
                const float   sign = ((r - kDfHotTokBeg) % 2 == 0) ? 1.0f : -1.0f;
                for (int64_t c = 0; c < kDfEmbd; ++c) {
                    dst[c] = sign * basis[(size_t) (pair * kDfEmbd + c)];
                }
            } else {
                const float amp = r < kDfShortCount ? 0.08f : 0.01f;
                for (int64_t c = 0; c < kDfEmbd; ++c) {
                    dst[c] = df_rand_f32(st, -amp, amp);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const float u = df_rand_f32(st, -0.1f, 0.1f);
            vals[(size_t) i] = is_norm ? (1.0f + 0.5f * u) : u;
        }
    }
    if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(fvals.data(), (ggml_fp16_t *) t->data, n);
    }
}

static std::string df_write_gguf_file() {
    LLM_TN tn(LLM_ARCH_DFLASH);
    const int64_t kv_dim    = (int64_t) kDfHeadKv * kDfHeadDim;
    const int64_t q_dim     = (int64_t) kDfHead * kDfHeadDim;
    const int64_t conv_proj = 2 * kDfConvK * (kDfEmbd / kDfConvG);

    struct spec { std::string name; std::vector<int64_t> ne; ggml_type type = GGML_TYPE_F32; };
    const std::vector<spec> specs = {
        { tn(LLM_TENSOR_TOKEN_EMBD,            "weight").str(),    { kDfEmbd, kDfVocab } },
        // Use F16 for output.weight so init_draft_vocab's row decoder and Q4_0 compact-head hot-slot path engage.
        { tn(LLM_TENSOR_OUTPUT,                "weight").str(),    { kDfEmbd, kDfVocab }, GGML_TYPE_F16 },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,  "weight").str(),    { kDfRank, kDfVocab } },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,  "weight").str(),    { kDfRank, kDfVocab } },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN,"weight").str(),    { kDfEmbd, kDfRank } },
        { tn(LLM_TENSOR_FC,                    "weight").str(),    { kDfEmbd, kDfEmbd } },
        { tn(LLM_TENSOR_DFLASH_HIDDEN_NORM,    "weight").str(),    { kDfEmbd } },
        { tn(LLM_TENSOR_OUTPUT_NORM,           "weight").str(),    { kDfEmbd } },
        { tn(LLM_TENSOR_ATTN_NORM,             "weight", 0).str(), { kDfEmbd } },
        { tn(LLM_TENSOR_ATTN_Q,                "weight", 0).str(), { kDfEmbd, q_dim } },
        { tn(LLM_TENSOR_ATTN_K,                "weight", 0).str(), { kDfEmbd, kv_dim } },
        { tn(LLM_TENSOR_ATTN_V,                "weight", 0).str(), { kDfEmbd, kv_dim } },
        { tn(LLM_TENSOR_ATTN_OUT,              "weight", 0).str(), { q_dim, kDfEmbd } },
        { tn(LLM_TENSOR_ATTN_Q_NORM,           "weight", 0).str(), { kDfHeadDim } },
        { tn(LLM_TENSOR_ATTN_K_NORM,           "weight", 0).str(), { kDfHeadDim } },
        { tn(LLM_TENSOR_FFN_NORM,              "weight", 0).str(), { kDfEmbd } },
        { tn(LLM_TENSOR_FFN_GATE,              "weight", 0).str(), { kDfEmbd, kDfFf } },
        { tn(LLM_TENSOR_FFN_DOWN,              "weight", 0).str(), { kDfFf, kDfEmbd } },
        { tn(LLM_TENSOR_FFN_UP,                "weight", 0).str(), { kDfEmbd, kDfFf } },
        { tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, 0).str(),           { kDfEmbd, kDfConvK, 2 } },
        { tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", 0).str(), { kDfEmbd, conv_proj } },
        { tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE,  0).str(),           { kDfEmbd, kDfConvK, 2 } },
        { tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", 0).str(), { kDfEmbd, conv_proj } },
    };

    size_t total_bytes = specs.size() * ggml_tensor_overhead() * 2 + 131072;
    for (const auto & sp : specs) {
        int64_t ne = 1;
        for (int64_t d : sp.ne) {
            ne *= d;
        }
        total_bytes += (size_t) ne * sizeof(float) + 512;
    }

    ggml_context * ctx = ggml_init({ total_bytes, nullptr, false });
    GGML_ASSERT(ctx != nullptr);
    gguf_context * g = gguf_init_empty();
    GGML_ASSERT(g != nullptr);

    test_kv_writer dms(LLM_ARCH_DFLASH, g);
    dms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "dflash");
    dms.add_kv(LLM_KV_VOCAB_SIZE, uint32_t(kDfVocab));
    dms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(128));
    dms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(kDfEmbd));
    dms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(kDfLayer));
    dms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(kDfFf));
    dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(kDfHead));
    dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(kDfHeadKv));
    dms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, uint32_t(kDfHeadDim));
    dms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, uint32_t(kDfHeadDim));
    dms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(kDfHeadDim));
    dms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    dms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE, uint32_t(kDfBlockMax));
    dms.add_kv(LLM_KV_DFLASH_CONV_KERNEL_SIZE, uint32_t(kDfConvK));
    dms.add_kv(LLM_KV_DFLASH_CONV_GROUP_SIZE, uint32_t(kDfConvG));
    dms.add_kv(LLM_KV_DFLASH_SELECTOR_RANK, uint32_t(kDfRank));
    dms.add_kv(LLM_KV_DFLASH_SELECTOR_TOP_K, uint32_t(kDfTopK));
    dms.add_kv(LLM_KV_TARGET_LAYERS, std::vector<int32_t>({ 0 }));
    dms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks(kDfVocab);
    for (int i = 0; i < kDfVocab; ++i) {
        toks[(size_t) i] = "df_" + std::to_string(i);
    }
    dms.add_kv(LLM_KV_TOKENIZER_LIST, toks);
    dms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(kDfVocab, 0.0f));

    for (const auto & sp : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, sp.type, (int) sp.ne.size(), sp.ne.data());
        ggml_set_name(t, sp.name.c_str());
        df_fill_tensor_data(t);
        gguf_add_tensor(g, t);
    }

    std::string path = df_temp_dir() + "/test-dflash2-model-" +
#ifndef _WIN32
            std::to_string((long) getpid()) +
#else
            std::to_string(_getpid()) +
#endif
            ".gguf";
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    GGML_ASSERT(ok);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static llama_model * load_dflash2_model(const char * model_path, bool use_gpu) {
    static ggml_backend_dev_t cpu_only_devs[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = use_gpu ? 999 : 0;
    if (!use_gpu) {
        mp.devices = cpu_only_devs;
    }
    llama_model * model = llama_model_load_from_file(model_path, mp);
    GGML_ASSERT(model != nullptr);
    return model;
}

struct df_graph_obs {
    int64_t res_ne0 = -1;
    int64_t res_ne1 = -1;
};

static bool df_eval_cb(ggml_tensor * t, bool ask, void * ud) {
    if (!ask && t != nullptr && ud != nullptr) {
        auto * obs = (df_graph_obs *) ud;
        if (std::strcmp(t->name, "result_output") == 0) {
            obs->res_ne0 = t->ne[0];
            obs->res_ne1 = t->ne[1];
        }
    }
    return true;
}

static void df_inject_ctx_embd(llama_context * ctx, const std::vector<int32_t> & seq_ids, int32_t embd = kDfEmbd) {
    const int32_t n_seqs = (int32_t) seq_ids.size();
    std::vector<float> storage((size_t) n_seqs * embd);
    common_batch emb(ctx);
    const llama_pos pos0 = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        uint64_t st = df_fnv1a("ctx_embd") ^ (uint64_t) (s + 1) * 0x9e3779b97f4a7c15ULL;
        float * row = storage.data() + (size_t) s * embd;
        for (int32_t d = 0; d < embd; ++d) {
            row[d] = df_rand_f32(st, -0.5f, 0.5f);
        }
        emb.add_embd({ row, 1, (size_t) embd }, &pos0, seq_ids[(size_t) s], false);
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, emb.get());
    GGML_ASSERT(rc == 0);
}

struct df_selector_run {
    df_graph_obs       obs;
    std::vector<float> lattice;
};

static df_selector_run df_decode_uniform_blocks(
        llama_context * ctx, df_graph_obs * obs, int32_t n_blocks, int32_t block, int32_t embd = kDfEmbd, int32_t tok_shift = 0) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<int32_t> seqs((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) {
        seqs[(size_t) b] = b;
    }
    df_inject_ctx_embd(ctx, seqs, embd);

    common_batch batch(ctx);
    for (int32_t b = 0; b < n_blocks; ++b) {
        for (int32_t r = 0; r < block; ++r) {
            const llama_token tok = (r == 0) ? (llama_token) (1 + (b * 7 + tok_shift) % 19) : (llama_token) 63;
            batch.add(tok, 1 + r, b, false);
        }
    }
    if (obs) {
        *obs = {};
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    GGML_ASSERT(rc == 0);

    const float * lat = llama_get_embeddings_nextn(ctx);
    GGML_ASSERT(lat != nullptr);
    const size_t n_floats = (size_t) n_blocks * block * embd;
    return { obs ? *obs : df_graph_obs{}, std::vector<float>(lat, lat + n_floats) };
}

static df_graph_obs df_decode_mixed_3_5(const char * model_path, bool use_gpu) {
    llama_model * model = load_dflash2_model(model_path, use_gpu);
    df_graph_obs obs;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = 128;
    cp.n_batch            = 64;
    cp.n_ubatch           = 64;
    cp.n_seq_max          = 2;
    cp.n_threads          = 2;
    cp.n_threads_batch    = 2;
    cp.kv_unified         = true;
    cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv        = use_gpu;
    cp.cb_eval            = df_eval_cb;
    cp.cb_eval_user_data  = &obs;

    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx != nullptr);
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, false);

    df_inject_ctx_embd(ctx, { 0, 1 });

    // Mixed widths (3 rows on seq 0 + 5 rows on seq 1 = 8 tokens total):
    // 8 is divisible by n_seqs_unq (2), so without explicit per-sequence block-width
    // checking this would misclassify row 4 (seq 1's anchor) as a draft row.
    common_batch batch(ctx);
    for (int32_t r = 0; r < 3; ++r) {
        batch.add(r == 0 ? 5 : 63, 1 + r, 0, false);
    }
    for (int32_t r = 0; r < 5; ++r) {
        batch.add(r == 0 ? 9 : 63, 1 + r, 1, false);
    }
    obs = {};
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    GGML_ASSERT(rc == 0);

    llama_free(ctx);
    llama_model_free(model);
    return obs;
}

static void df_check_lattice_parity(
        const df_selector_run & fast_run,
        const df_selector_run & full_run,
        int32_t                 n_blocks,
        int32_t                 block,
        int32_t                 expected_vocab_width,
        bool                    require_lt32,
        bool                    require_ge48,
        const char            * label) {
    GGML_ASSERT(fast_run.obs.res_ne0 == expected_vocab_width);
    GGML_ASSERT(full_run.obs.res_ne0 == expected_vocab_width);
    GGML_ASSERT(fast_run.obs.res_ne1 == (block - 1) * n_blocks);
    GGML_ASSERT(full_run.obs.res_ne1 == block * n_blocks);
    GGML_ASSERT(fast_run.lattice.size() == (size_t) block * n_blocks * kDfEmbd);
    GGML_ASSERT(fast_run.lattice.size() == full_run.lattice.size());

    float max_score_diff = 0.0f;
    bool saw_lt32 = false;
    bool saw_ge48 = false;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const float * anchor_fast = fast_run.lattice.data() + (size_t) (b * block) * kDfEmbd;
        const float * anchor_full = full_run.lattice.data() + (size_t) (b * block) * kDfEmbd;
        for (int32_t d = 0; d < kDfEmbd; ++d) {
            GGML_ASSERT(anchor_fast[d] == 0.0f && anchor_full[d] == 0.0f);
        }
        for (int32_t p = 1; p < block; ++p) {
            const size_t  row_off = (size_t) (b * block + p) * kDfEmbd;
            const float * rf = fast_run.lattice.data() + row_off;
            const float * ru = full_run.lattice.data() + row_off;
            for (int32_t k = 0; k < kDfTopK; ++k) {
                GGML_ASSERT(std::isfinite(rf[k]) && std::isfinite(ru[k]));
                const int32_t id_fast = (int32_t) std::lround(rf[k]);
                const int32_t id_full = (int32_t) std::lround(ru[k]);
                GGML_ASSERT(id_fast >= 0 && id_fast < kDfVocab);
                GGML_ASSERT(id_fast == id_full);
                if (id_fast < kDfShortCount) {
                    saw_lt32 = true;
                }
                if (id_fast >= kDfHotTokBeg) {
                    saw_ge48 = true;
                }
            }
            for (int32_t j = 0; j < kDfTopK * kDfTopK; ++j) {
                const float sf = rf[kDfTopK + j];
                const float su = ru[kDfTopK + j];
                GGML_ASSERT(std::isfinite(sf) && std::isfinite(su));
                max_score_diff = std::max(max_score_diff, std::fabs(sf - su));
            }
        }
    }
    if (require_lt32) {
        GGML_ASSERT(saw_lt32 && !saw_ge48);
    }
    if (require_ge48) {
        GGML_ASSERT(saw_ge48);
    }
    printf("  [%s] n_blocks=%d block=%d width=%d max_score_diff=%.3e\n",
            label, n_blocks, block, expected_vocab_width, (double) max_score_diff);
    GGML_ASSERT(max_score_diff < 1e-4f);
}

static std::string df_write_shortlist_file() {
    std::string path = df_temp_dir() + "/test-dflash2-shortlist-" +
#ifndef _WIN32
            std::to_string((long) getpid()) +
#else
            std::to_string(_getpid()) +
#endif
            ".txt";
    std::ofstream out(path);
    GGML_ASSERT((bool) out);
    // Shuffled/reversed IDs [31..0] ensure slot indices != token IDs cleanly catch remapping bugs.
    out << "llama-mtp-vocab-v1 " << kDfVocab << " " << kDfShortCount << "\n";
    for (int32_t i = 0; i < kDfShortCount; ++i) {
        out << (kDfShortCount - 1 - i) << (i + 1 < kDfShortCount ? ' ' : '\n');
    }
    out.close();
    GGML_ASSERT((bool) out);
    return path;
}

static int df_run_selector_worker(
        const char * model_path, const char * shortlist_path, bool use_gpu, int32_t n_blocks, int32_t block,
        df_selector_run * out_p0, df_selector_run * out_p1) {
    const bool use_short = shortlist_path != nullptr && std::strcmp(shortlist_path, "-") != 0;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model * model = load_dflash2_model(model_path, use_gpu);
    df_graph_obs obs;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = 128;
    cp.n_batch            = 64;
    cp.n_ubatch           = 64;
    cp.n_seq_max          = std::max<uint32_t>(2, (uint32_t) n_blocks);
    cp.n_threads          = 2;
    cp.n_threads_batch    = 2;
    cp.kv_unified         = true;
    cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv        = use_gpu;
    cp.cb_eval            = df_eval_cb;
    cp.cb_eval_user_data  = &obs;
    if (use_short) {
        cp.draft_vocab_map = shortlist_path;
        cp.draft_vocab_hot = kDfHotSlots;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx != nullptr);
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, false);

    *out_p0 = df_decode_uniform_blocks(ctx, &obs, n_blocks, block);
    if (out_p1 != nullptr && use_short) {
        std::vector<llama_token> promo;
        for (int32_t t = kDfHotTokBeg; t < kDfHotTokBeg + kDfHotSlots; ++t) {
            promo.push_back((llama_token) t);
        }
        const int32_t promoted = llama_draft_vocab_observe_live(ctx, promo.data(), promo.size());
        GGML_ASSERT(promoted == kDfHotSlots);
        *out_p1 = df_decode_uniform_blocks(ctx, &obs, n_blocks, block);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

#ifndef _WIN32
static bool df_write_all(int fd, const void * buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        const ssize_t w = write(fd, (const char *) buf + off, n - off);
        if (w <= 0) {
            return false;
        }
        off += (size_t) w;
    }
    return true;
}

static bool df_read_all(int fd, void * buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        const ssize_t r = read(fd, (char *) buf + off, n - off);
        if (r <= 0) {
            return false;
        }
        off += (size_t) r;
    }
    return true;
}

static df_selector_run df_recv_run(int fd) {
    df_selector_run run;
    uint32_t len = 0;
    GGML_ASSERT(df_read_all(fd, &run.obs, sizeof(run.obs)));
    GGML_ASSERT(df_read_all(fd, &len, sizeof(len)));
    run.lattice.resize(len);
    if (len > 0) {
        GGML_ASSERT(df_read_all(fd, run.lattice.data(), (size_t) len * sizeof(float)));
    }
    return run;
}

static void df_send_run(int fd, const df_selector_run & run) {
    const uint32_t len = (uint32_t) run.lattice.size();
    GGML_ASSERT(df_write_all(fd, &run.obs, sizeof(run.obs)));
    GGML_ASSERT(df_write_all(fd, &len, sizeof(len)));
    if (len > 0) {
        GGML_ASSERT(df_write_all(fd, run.lattice.data(), (size_t) len * sizeof(float)));
    }
}

static std::pair<df_selector_run, df_selector_run> df_spawn_selector_child(
        const char * self_exe, const char * model_path, const char * fast_val, bool use_gpu,
        const char * shortlist_path, int32_t n_blocks, int32_t block) {
    int pfd[2];
    GGML_ASSERT(pipe(pfd) == 0);
    char fd_str[16], gpu_str[8], nb_str[16], blk_str[16];
    std::snprintf(fd_str,  sizeof(fd_str),  "%d", pfd[1]);
    std::snprintf(gpu_str, sizeof(gpu_str), "%d", use_gpu ? 1 : 0);
    std::snprintf(nb_str,  sizeof(nb_str),  "%d", n_blocks);
    std::snprintf(blk_str, sizeof(blk_str), "%d", block);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(pfd[0]);
        char * argv[] = {
            const_cast<char *>(self_exe),
            const_cast<char *>("--selector-child"),
            const_cast<char *>(model_path),
            const_cast<char *>(fast_val),
            gpu_str,
            const_cast<char *>(shortlist_path ? shortlist_path : "-"),
            nb_str,
            blk_str,
            fd_str,
            nullptr,
        };
        execvp(self_exe, argv);
        _exit(127);
    }
    close(pfd[1]);
    df_selector_run p0 = df_recv_run(pfd[0]);
    df_selector_run p1 = df_recv_run(pfd[0]);
    close(pfd[0]);
    int st = 0;
    GGML_ASSERT(waitpid(pid, &st, 0) == pid);
    GGML_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    return { std::move(p0), std::move(p1) };
}

static df_graph_obs df_spawn_mixed_child(const char * self_exe, const char * model_path, bool use_gpu) {
    int pfd[2];
    GGML_ASSERT(pipe(pfd) == 0);
    char fd_str[16], gpu_str[8];
    std::snprintf(fd_str,  sizeof(fd_str),  "%d", pfd[1]);
    std::snprintf(gpu_str, sizeof(gpu_str), "%d", use_gpu ? 1 : 0);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(pfd[0]);
        char * argv[] = {
            const_cast<char *>(self_exe),
            const_cast<char *>("--mixed-child"),
            const_cast<char *>(model_path),
            gpu_str,
            fd_str,
            nullptr,
        };
        execvp(self_exe, argv);
        _exit(127);
    }
    close(pfd[1]);
    df_graph_obs obs;
    GGML_ASSERT(df_read_all(pfd[0], &obs, sizeof(obs)));
    close(pfd[0]);
    int st = 0;
    GGML_ASSERT(waitpid(pid, &st, 0) == pid);
    GGML_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    return obs;
}
#endif

static void test_dflash2_selector_parity(const char * self_exe) {
    ggml_backend_load_all();
    const bool has_gpu = llama_supports_gpu_offload() &&
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    const std::string model_path     = df_write_gguf_file();
    const std::string shortlist_path = df_write_shortlist_file();

    std::vector<bool> backends = { false };
    if (has_gpu) {
        backends.push_back(true);
    }

#ifndef _WIN32
    for (bool use_gpu : backends) {
        const char * btag = use_gpu ? "GPU" : "CPU";
        for (int32_t block : { 2, 5 }) {
            const int32_t n_blocks = 3;
            const auto fast_full = df_spawn_selector_child(self_exe, model_path.c_str(), "1", use_gpu, "-", n_blocks, block);
            const auto ref_full  = df_spawn_selector_child(self_exe, model_path.c_str(), "0", use_gpu, "-", n_blocks, block);
            std::string lfull = std::string(btag) + " full";
            df_check_lattice_parity(fast_full.first, ref_full.first, n_blocks, block, kDfVocab,
                    /*require_lt32=*/false, /*require_ge48=*/true, lfull.c_str());

            const auto fast_short = df_spawn_selector_child(self_exe, model_path.c_str(), "1", use_gpu, shortlist_path.c_str(), n_blocks, block);
            const auto ref_short  = df_spawn_selector_child(self_exe, model_path.c_str(), "0", use_gpu, shortlist_path.c_str(), n_blocks, block);
            std::string ls0 = std::string(btag) + " shortlist-init";
            std::string ls1 = std::string(btag) + " shortlist-hot-oov";
            df_check_lattice_parity(fast_short.first, ref_short.first, n_blocks, block, kDfShortCount,
                    /*require_lt32=*/true, /*require_ge48=*/false, ls0.c_str());
            df_check_lattice_parity(fast_short.second, ref_short.second, n_blocks, block, kDfShortCount,
                    /*require_lt32=*/false, /*require_ge48=*/true, ls1.c_str());
        }

        const df_graph_obs mixed = df_spawn_mixed_child(self_exe, model_path.c_str(), use_gpu);
        printf("  [%s mixed-3+5] result_output=(%lld, %lld)\n",
                btag, (long long) mixed.res_ne0, (long long) mixed.res_ne1);
        GGML_ASSERT(mixed.res_ne0 == kDfVocab && mixed.res_ne1 == 8);
    }
#else
    (void) self_exe;
    // Windows fallback when fork/exec child spawning is skipped: run fast-path smoke and mixed-width guard in-process.
    _putenv_s("LLAMA_DFLASH2_FAST", "1");
    _putenv_s("LLAMA_DRAFT_VOCAB_COMPACT", "1");
    _putenv_s("LLAMA_DRAFT_HEAD_Q4", "1");
    for (bool use_gpu : backends) {
        df_selector_run p0, p1;
        df_run_selector_worker(model_path.c_str(), shortlist_path.c_str(), use_gpu, 3, 2, &p0, &p1);
        GGML_ASSERT(p0.obs.res_ne0 == kDfShortCount && p1.obs.res_ne0 == kDfShortCount);
        const df_graph_obs mixed = df_decode_mixed_3_5(model_path.c_str(), use_gpu);
        GGML_ASSERT(mixed.res_ne0 == kDfVocab && mixed.res_ne1 == 8);
    }
#endif

    std::remove(shortlist_path.c_str());
    std::remove(model_path.c_str());
}

// End-to-end GPU fusion parity tests (cp.cb_eval == nullptr so ggml_backend_sched enables fusion!):
// Exercises Stage A (dflash2_head_topk for Q4_0 / Q6_K / Q8_0 / Q8A16=0 fallback, >256 Stage-2 merge + tie order,
// optional shortlist id_map) + Stage B (k_dflash2_selector_pack for Q8_0 tables) + LLAMA_DFLASH2_PLAN_SLOTS CUDA
// graph capture/replay, plus negative guard tests (FILL(VIEW), CONT(TRANSPOSE)), across POSIX and Windows.
constexpr int32_t kFusVocab      = 512;
constexpr int32_t kFusEmbd       = 256;
constexpr int32_t kFusLayer      = 1;
constexpr int32_t kFusHead       = 8;
constexpr int32_t kFusHeadKv     = 2;
constexpr int32_t kFusHeadDim    = 32;
constexpr int32_t kFusFf         = 512;
constexpr int32_t kFusBlockMax   = 8;
constexpr int32_t kFusConvK      = 2;
constexpr int32_t kFusConvG      = 16;
constexpr int32_t kFusRank       = 32;
constexpr int32_t kFusTopK       = 4;
constexpr int32_t kFusShortCount = 256;

static void df_fill_tensor_quantized(ggml_tensor * t, bool stage2_stress = false) {
    const int64_t ncols = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const int64_t n     = ncols * nrows;
    std::vector<float> vals((size_t) n);
    uint64_t st = df_fnv1a(t->name);
    const std::string name(t->name);
    const bool is_norm = name.find("norm") != std::string::npos;

    if (name == "output.weight") {
        if (stage2_stress) {
            // Increasing tile magnitudes across >= 80 CTAs ensure >256 Stage-2 survivors beat initial tiles,
            // while identical rows in the top tiles test ascending row-index tie-breaking.
            for (int64_t r = 0; r < nrows; ++r) {
                float * row = vals.data() + r * ncols;
                const int64_t tile = r / 256;
                const int64_t lr   = r % 256;
                if (lr < 6) {
                    const float sign_v = (lr % 2 == 0) ? 1.0f : -1.0f;
                    const float base_amp = (tile >= (nrows / 256) - 4) ? 0.85f : (0.05f + 0.01f * (float) tile);
                    for (int64_t c = 0; c < ncols; ++c) {
                        const float pat = (((c / 32) + lr) % 2 == 0) ? base_amp : -0.5f * base_amp;
                        row[c] = (c < 128) ? (sign_v * base_amp) : pat;
                    }
                } else {
                    for (int64_t c = 0; c < ncols; ++c) {
                        row[c] = df_rand_f32(st, -0.02f, 0.02f);
                    }
                }
            }
        } else {
            // Deterministically vary per-row direction & scale so top-k candidates stay well-separated.
            for (int64_t r = 0; r < nrows; ++r) {
                float * row = vals.data() + r * ncols;
                const float amp = (r < 64) ? (0.4f + 0.005f * (float) r) : (0.04f + 0.0002f * (float) r);
                for (int64_t c = 0; c < ncols; ++c) {
                    row[c] = df_rand_f32(st, -amp, amp);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const float u = df_rand_f32(st, -0.08f, 0.08f);
            vals[(size_t) i] = is_norm ? (1.0f + 0.5f * u) : u;
        }
    }

    if (t->type == GGML_TYPE_F32) {
        std::memcpy(t->data, vals.data(), (size_t) n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(vals.data(), (ggml_fp16_t *) t->data, n);
    } else {
        ggml_quantize_init(t->type);
        const size_t rb = t->nb[1];
        for (int64_t r = 0; r < nrows; ++r) {
            ggml_quantize_chunk(t->type, vals.data() + (size_t) r * ncols,
                    (char *) t->data + (size_t) r * rb, 0, 1, ncols, nullptr);
        }
    }
}

static std::string df_write_fusion_gguf_file(
        ggml_type head_type, const char * tag,
        int32_t vocab = kFusVocab, int32_t embd = kFusEmbd, int32_t top_k = kFusTopK, bool stage2_stress = false) {
    LLM_TN tn(LLM_ARCH_DFLASH);
    const int64_t n_head    = embd / kFusHeadDim;
    const int64_t kv_dim    = (int64_t) kFusHeadKv * kFusHeadDim;
    const int64_t q_dim     = (int64_t) n_head * kFusHeadDim;
    const int64_t conv_proj = 2 * kFusConvK * (embd / kFusConvG);
    const ggml_type emb_type = (vocab > 4096) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    struct spec { std::string name; std::vector<int64_t> ne; ggml_type type = GGML_TYPE_F32; };
    const std::vector<spec> specs = {
        { tn(LLM_TENSOR_TOKEN_EMBD,            "weight").str(),    { embd, vocab }, emb_type },
        { tn(LLM_TENSOR_OUTPUT,                "weight").str(),    { embd, vocab }, head_type },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,  "weight").str(),    { kFusRank, vocab }, GGML_TYPE_Q8_0 },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,  "weight").str(),    { kFusRank, vocab }, GGML_TYPE_Q8_0 },
        { tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN,"weight").str(),    { embd, kFusRank } },
        { tn(LLM_TENSOR_FC,                    "weight").str(),    { embd, embd } },
        { tn(LLM_TENSOR_DFLASH_HIDDEN_NORM,    "weight").str(),    { embd } },
        { tn(LLM_TENSOR_OUTPUT_NORM,           "weight").str(),    { embd } },
        { tn(LLM_TENSOR_ATTN_NORM,             "weight", 0).str(), { embd } },
        { tn(LLM_TENSOR_ATTN_Q,                "weight", 0).str(), { embd, q_dim } },
        { tn(LLM_TENSOR_ATTN_K,                "weight", 0).str(), { embd, kv_dim } },
        { tn(LLM_TENSOR_ATTN_V,                "weight", 0).str(), { embd, kv_dim } },
        { tn(LLM_TENSOR_ATTN_OUT,              "weight", 0).str(), { q_dim, embd } },
        { tn(LLM_TENSOR_ATTN_Q_NORM,           "weight", 0).str(), { kFusHeadDim } },
        { tn(LLM_TENSOR_ATTN_K_NORM,           "weight", 0).str(), { kFusHeadDim } },
        { tn(LLM_TENSOR_FFN_NORM,              "weight", 0).str(), { embd } },
        { tn(LLM_TENSOR_FFN_GATE,              "weight", 0).str(), { embd, kFusFf } },
        { tn(LLM_TENSOR_FFN_DOWN,              "weight", 0).str(), { kFusFf, embd } },
        { tn(LLM_TENSOR_FFN_UP,                "weight", 0).str(), { embd, kFusFf } },
        { tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, 0).str(),           { embd, kFusConvK, 2 } },
        { tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", 0).str(), { embd, conv_proj } },
        { tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE,  0).str(),           { embd, kFusConvK, 2 } },
        { tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", 0).str(), { embd, conv_proj } },
    };

    size_t total_bytes = specs.size() * ggml_tensor_overhead() * 2 + 262144;
    for (const auto & sp : specs) {
        int64_t nrows = 1;
        for (size_t d = 1; d < sp.ne.size(); ++d) {
            nrows *= sp.ne[d];
        }
        total_bytes += ggml_row_size(sp.type, sp.ne[0]) * (size_t) nrows + 512;
    }

    ggml_context * ctx = ggml_init({ total_bytes, nullptr, false });
    GGML_ASSERT(ctx != nullptr);
    gguf_context * g = gguf_init_empty();
    GGML_ASSERT(g != nullptr);

    test_kv_writer dms(LLM_ARCH_DFLASH, g);
    dms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "dflash");
    dms.add_kv(LLM_KV_VOCAB_SIZE, uint32_t(vocab));
    dms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(256));
    dms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(embd));
    dms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(kFusLayer));
    dms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(kFusFf));
    dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(n_head));
    dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(kFusHeadKv));
    dms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, uint32_t(kFusHeadDim));
    dms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, uint32_t(kFusHeadDim));
    dms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(kFusHeadDim));
    dms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    dms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE, uint32_t(kFusBlockMax));
    dms.add_kv(LLM_KV_DFLASH_CONV_KERNEL_SIZE, uint32_t(kFusConvK));
    dms.add_kv(LLM_KV_DFLASH_CONV_GROUP_SIZE, uint32_t(kFusConvG));
    dms.add_kv(LLM_KV_DFLASH_SELECTOR_RANK, uint32_t(kFusRank));
    dms.add_kv(LLM_KV_DFLASH_SELECTOR_TOP_K, uint32_t(top_k));
    dms.add_kv(LLM_KV_TARGET_LAYERS, std::vector<int32_t>({ 0 }));
    dms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks((size_t) vocab);
    for (int i = 0; i < vocab; ++i) {
        toks[(size_t) i] = "fus_" + std::to_string(i);
    }
    dms.add_kv(LLM_KV_TOKENIZER_LIST, toks);
    dms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>((size_t) vocab, 0.0f));

    for (const auto & sp : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, sp.type, (int) sp.ne.size(), sp.ne.data());
        ggml_set_name(t, sp.name.c_str());
        df_fill_tensor_quantized(t, stage2_stress);
        gguf_add_tensor(g, t);
    }

    std::string path = df_temp_dir() + "/test-dflash2-fusion-" + tag + "-" +
#ifndef _WIN32
            std::to_string((long) getpid()) +
#else
            std::to_string(_getpid()) +
#endif
            ".gguf";
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    GGML_ASSERT(ok);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static std::string df_write_fusion_shortlist_file() {
    std::string path = df_temp_dir() + "/test-dflash2-fusshort-" +
#ifndef _WIN32
            std::to_string((long) getpid()) +
#else
            std::to_string(_getpid()) +
#endif
            ".txt";
    std::ofstream out(path);
    GGML_ASSERT((bool) out);
    // Shuffled reversed IDs [255..0] verify shortlist index remapping end-to-end inside dflash2_head_topk.
    out << "llama-mtp-vocab-v1 " << kFusVocab << " " << kFusShortCount << "\n";
    for (int32_t i = 0; i < kFusShortCount; ++i) {
        out << (kFusShortCount - 1 - i) << (i + 1 < kFusShortCount ? ' ' : '\n');
    }
    out.close();
    GGML_ASSERT((bool) out);
    return path;
}

struct df_fusion_res {
    uint64_t           head_fires    = 0;
    uint64_t           sel_fires     = 0;
    uint64_t           graph_replays = 0;
    std::vector<float> lat_b2;
    std::vector<float> lat_b5;
    std::vector<float> lat_r1;
    std::vector<float> lat_r2;
    std::vector<float> lat_r3;
    std::vector<float> lat_r4;
};

static df_fusion_res df_run_gpu_fusion_worker(const char * model_path, const char * shortlist_path, int32_t embd) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    ggml_backend_load_all();

    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    using fire_fn_t = uint64_t (*)();
    auto get_head_fires    = cuda_reg ? (fire_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dflash2_head_fire_count") : nullptr;
    auto get_sel_fires     = cuda_reg ? (fire_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dflash2_sel_fire_count")  : nullptr;
    auto get_graph_replays = cuda_reg ? (fire_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_graph_replay_count")      : nullptr;
    const uint64_t h0 = get_head_fires    ? get_head_fires()    : 0;
    const uint64_t s0 = get_sel_fires     ? get_sel_fires()     : 0;
    const uint64_t g0 = get_graph_replays ? get_graph_replays() : 0;

    llama_model * model = load_dflash2_model(model_path, true);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 128;
    cp.n_ubatch        = 128;
    cp.n_seq_max       = 4;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv     = true;
    // CRITICAL: cb_eval MUST stay nullptr so ggml_backend_sched enables CUDA graph fusion!
    cp.cb_eval         = nullptr;
    if (shortlist_path != nullptr && std::strcmp(shortlist_path, "-") != 0) {
        cp.draft_vocab_map = shortlist_path;
        cp.draft_vocab_hot = 0;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx != nullptr);
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, false);

    df_fusion_res res;
    res.lat_b2 = df_decode_uniform_blocks(ctx, nullptr, 3, 2, embd).lattice;
    res.lat_b5 = df_decode_uniform_blocks(ctx, nullptr, 3, 5, embd).lattice;
    // Repeated single-sequence block=8 rounds exercise LLAMA_DFLASH2_PLAN_SLOTS slot reuse, CUDA graph capture (r2),
    // and pure cudaGraphLaunch replays with varied input tokens (r3, r4).
    res.lat_r1 = df_decode_uniform_blocks(ctx, nullptr, 1, 8, embd, 0).lattice;
    res.lat_r2 = df_decode_uniform_blocks(ctx, nullptr, 1, 8, embd, 0).lattice;
    res.lat_r3 = df_decode_uniform_blocks(ctx, nullptr, 1, 8, embd, 5).lattice;
    res.lat_r4 = df_decode_uniform_blocks(ctx, nullptr, 1, 8, embd, 11).lattice;

    const uint64_t h1 = get_head_fires    ? get_head_fires()    : 0;
    const uint64_t s1 = get_sel_fires     ? get_sel_fires()     : 0;
    const uint64_t g1 = get_graph_replays ? get_graph_replays() : 0;
    res.head_fires    = h1 - h0;
    res.sel_fires     = s1 - s0;
    res.graph_replays = g1 - g0;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return res;
}

static void df_check_fus_lat(
        const std::vector<float> & got,
        const std::vector<float> & ref,
        int32_t n_blocks,
        int32_t block,
        int32_t vocab,
        int32_t embd,
        int32_t top_k,
        bool    require_exact_ids,
        const char * label) {
    GGML_ASSERT(got.size() == (size_t) n_blocks * block * embd);
    GGML_ASSERT(got.size() == ref.size());
    float max_diff = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        for (int32_t d = 0; d < embd; ++d) {
            const size_t off = (size_t) (b * block) * embd + (size_t) d;
            GGML_ASSERT(got[off] == 0.0f && ref[off] == 0.0f);
        }
        std::vector<int32_t> perm_prev;
        for (int32_t p = 1; p < block; ++p) {
            const size_t off = (size_t) (b * block + p) * embd;
            std::vector<int32_t> id_g((size_t) top_k), id_r((size_t) top_k), perm((size_t) top_k, -1);
            for (int32_t k = 0; k < top_k; ++k) {
                id_g[(size_t) k] = (int32_t) std::lround(got[off + k]);
                id_r[(size_t) k] = (int32_t) std::lround(ref[off + k]);
                GGML_ASSERT(id_g[(size_t) k] >= 0 && id_g[(size_t) k] < vocab);
                if (require_exact_ids) {
                    GGML_ASSERT(id_g[(size_t) k] == id_r[(size_t) k]);
                }
            }
            for (int32_t kg = 0; kg < top_k; ++kg) {
                for (int32_t kg2 = 0; kg2 < kg; ++kg2) {
                    GGML_ASSERT(id_g[(size_t) kg] != id_g[(size_t) kg2]);
                }
                for (int32_t kr = 0; kr < top_k; ++kr) {
                    if (id_g[(size_t) kg] == id_r[(size_t) kr]) {
                        perm[(size_t) kg] = kr;
                        break;
                    }
                }
                GGML_ASSERT(perm[(size_t) kg] >= 0);
            }
            for (int32_t jg = 0; jg < top_k; ++jg) {
                const int32_t jr = (p == 1) ? jg : perm_prev[(size_t) jg];
                for (int32_t kg = 0; kg < top_k; ++kg) {
                    const int32_t kr = perm[(size_t) kg];
                    const float sg = got[off + top_k + jg * top_k + kg];
                    const float sr = ref[off + top_k + jr * top_k + kr];
                    GGML_ASSERT(std::isfinite(sg) && std::isfinite(sr));
                    max_diff = std::max(max_diff, std::fabs(sg - sr));
                }
            }
            perm_prev = std::move(perm);
        }
    }
    printf("  [GPU-FUSION %s] nb=%d blk=%d max_score_diff=%.3e\n", label, n_blocks, block, (double) max_diff);
    GGML_ASSERT(max_diff < 1e-3f);
}

static void df_write_file_vec(std::FILE * f, const std::vector<float> & v) {
    const uint32_t n = (uint32_t) v.size();
    GGML_ASSERT(std::fwrite(&n, sizeof(n), 1, f) == 1);
    if (n > 0) {
        GGML_ASSERT(std::fwrite(v.data(), sizeof(float), n, f) == n);
    }
}

static std::vector<float> df_read_file_vec(std::FILE * f) {
    uint32_t n = 0;
    GGML_ASSERT(std::fread(&n, sizeof(n), 1, f) == 1);
    std::vector<float> v(n);
    if (n > 0) {
        GGML_ASSERT(std::fread(v.data(), sizeof(float), n, f) == n);
    }
    return v;
}

static void df_write_fusion_res_file(const char * out_path, const df_fusion_res & r) {
    std::FILE * f = std::fopen(out_path, "wb");
    GGML_ASSERT(f != nullptr);
    GGML_ASSERT(std::fwrite(&r.head_fires,    sizeof(r.head_fires),    1, f) == 1);
    GGML_ASSERT(std::fwrite(&r.sel_fires,     sizeof(r.sel_fires),     1, f) == 1);
    GGML_ASSERT(std::fwrite(&r.graph_replays, sizeof(r.graph_replays), 1, f) == 1);
    df_write_file_vec(f, r.lat_b2);
    df_write_file_vec(f, r.lat_b5);
    df_write_file_vec(f, r.lat_r1);
    df_write_file_vec(f, r.lat_r2);
    df_write_file_vec(f, r.lat_r3);
    df_write_file_vec(f, r.lat_r4);
    GGML_ASSERT(std::fclose(f) == 0);
}

static df_fusion_res df_read_fusion_res_file(const char * out_path) {
    std::FILE * f = std::fopen(out_path, "rb");
    GGML_ASSERT(f != nullptr);
    df_fusion_res r;
    GGML_ASSERT(std::fread(&r.head_fires,    sizeof(r.head_fires),    1, f) == 1);
    GGML_ASSERT(std::fread(&r.sel_fires,     sizeof(r.sel_fires),     1, f) == 1);
    GGML_ASSERT(std::fread(&r.graph_replays, sizeof(r.graph_replays), 1, f) == 1);
    r.lat_b2 = df_read_file_vec(f);
    r.lat_b5 = df_read_file_vec(f);
    r.lat_r1 = df_read_file_vec(f);
    r.lat_r2 = df_read_file_vec(f);
    r.lat_r3 = df_read_file_vec(f);
    r.lat_r4 = df_read_file_vec(f);
    std::fclose(f);
    return r;
}

static df_fusion_res df_spawn_fusion_child(
        const char * self_exe, const char * model_path, const char * shortlist_path,
        bool enable_fuse, const char * q8a16_val, const char * topk_amp_val, int32_t embd, const char * tag) {
    const std::string out_path = df_temp_dir() + "/test-dflash2-fusout-" + tag + "-" +
            std::string(enable_fuse ? "on-" : "off-") +
#ifndef _WIN32
            std::to_string((long) getpid()) +
#else
            std::to_string(_getpid()) +
#endif
            ".bin";
    char fuse_str[8], embd_str[16];
    std::snprintf(fuse_str, sizeof(fuse_str), "%d", enable_fuse ? 1 : 0);
    std::snprintf(embd_str, sizeof(embd_str), "%d", embd);
    const char * sl_arg  = shortlist_path ? shortlist_path : "-";
    const char * q8a_arg = q8a16_val ? q8a16_val : "1";
    const char * amp_arg = topk_amp_val ? topk_amp_val : "-";
    std::fflush(stdout);
    std::fflush(stderr);

#ifndef _WIN32
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        char * argv[] = {
            const_cast<char *>(self_exe),
            const_cast<char *>("--fusion-child"),
            const_cast<char *>(model_path),
            const_cast<char *>(sl_arg),
            fuse_str,
            const_cast<char *>(q8a_arg),
            const_cast<char *>(amp_arg),
            embd_str,
            const_cast<char *>(out_path.c_str()),
            nullptr,
        };
        execvp(self_exe, argv);
        _exit(127);
    }
    int st = 0;
    GGML_ASSERT(waitpid(pid, &st, 0) == pid);
    GGML_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0);
#else
    std::string q_exe   = df_win_quote(self_exe);
    std::string q_model = df_win_quote(model_path);
    std::string q_sl    = df_win_quote(sl_arg);
    std::string q_out   = df_win_quote(out_path.c_str());
    const char * argv[] = {
        q_exe.c_str(),
        "--fusion-child",
        q_model.c_str(),
        q_sl.c_str(),
        fuse_str,
        q8a_arg,
        amp_arg,
        embd_str,
        q_out.c_str(),
        nullptr,
    };
    const intptr_t st = _spawnv(_P_WAIT, self_exe, argv);
    GGML_ASSERT(st == 0);
#endif
    df_fusion_res r = df_read_fusion_res_file(out_path.c_str());
    std::remove(out_path.c_str());
    return r;
}

struct df_scoped_env {
    std::string name;
    bool        had_prev = false;
    std::string prev;
    df_scoped_env(const char * n, const char * val) : name(n) {
        const char * old = std::getenv(n);
        if (old != nullptr) {
            had_prev = true;
            prev = old;
        }
        df_set_env(n, val);
    }
    ~df_scoped_env() {
        df_set_env(name.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

static void test_dflash2_fusion_rejects(ggml_backend_reg_t cuda_reg, ggml_backend_dev_t gpu_dev) {
    df_scoped_env env_htk("GGML_CUDA_DFLASH2_HEAD_TOPK", "1");
    df_scoped_env env_sel("GGML_CUDA_DFLASH2_SEL_FAST",  "1");
    using fire_fn_t = uint64_t (*)();
    auto get_head_fires = (fire_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dflash2_head_fire_count");
    auto get_sel_fires  = (fire_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dflash2_sel_fire_count");
    if (!get_head_fires || !get_sel_fires) {
        return;
    }

    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(cpu != nullptr && gpu != nullptr);

    // 1. Negative guard (#4): CONT(TRANSPOSE(TOP_K)) shortlist path must NOT fuse.
    {
        const int64_t K = 32, N = 32, T = 2, k = 4;
        std::vector<float>   w_f((size_t) K * N);
        std::vector<uint8_t> w_q(ggml_row_size(GGML_TYPE_Q4_0, K) * (size_t) N);
        std::vector<float>   x_f((size_t) K * T);
        std::vector<int32_t> sids((size_t) N);
        uint64_t st = df_fnv1a("reject_cont");
        for (float & v : w_f) v = df_rand_f32(st, -0.5f, 0.5f);
        for (float & v : x_f) v = df_rand_f32(st, -0.5f, 0.5f);
        for (int64_t i = 0; i < N; ++i) sids[(size_t) i] = (int32_t) (1000 + i * 3);
        ggml_quantize_init(GGML_TYPE_Q4_0);
        const size_t rb = ggml_row_size(GGML_TYPE_Q4_0, K);
        for (int64_t r = 0; r < N; ++r) {
            ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f.data() + (size_t) r * K, w_q.data() + (size_t) r * rb, 0, 1, K, nullptr);
        }

        auto run_cont = [&](ggml_backend_t be, std::vector<float> & u_out, std::vector<int32_t> & m_out) {
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
            GGML_ASSERT(ctx != nullptr);
            ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
            ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * ids2d = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, N);
            ggml_tensor * mm    = ggml_mul_mat(ctx, w, x);
            ggml_tensor * tk    = ggml_top_k(ctx, mm, (int) k);
            ggml_tensor * un    = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, mm, 1, N, T), ggml_reshape_2d(ctx, tk, k, T)), 1, k, T);
            ggml_tensor * tk_t  = ggml_cont(ctx, ggml_transpose(ctx, tk)); // [T, k] transposed!
            ggml_tensor * mp    = ggml_get_rows(ctx, ids2d, ggml_reshape_2d(ctx, tk_t, k * T, 1));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, un);
            ggml_build_forward_expand(gf, mp);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            GGML_ASSERT(buf != nullptr);
            ggml_backend_tensor_set(w,     w_q.data(),  0, w_q.size());
            ggml_backend_tensor_set(x,     x_f.data(),  0, x_f.size() * sizeof(float));
            ggml_backend_tensor_set(ids2d, sids.data(), 0, sids.size() * sizeof(int32_t));
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            u_out.resize((size_t) k * T);
            m_out.resize((size_t) k * T);
            ggml_backend_tensor_get(un, u_out.data(), 0, u_out.size() * sizeof(float));
            ggml_backend_tensor_get(mp, m_out.data(), 0, m_out.size() * sizeof(int32_t));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };

        // Ensure transposed [T, k] output preserves per-token (mapped_id, unary_score) pairs identically
        // to CPU regardless of intra-row sort permutation (descending argsort vs ascending top-k-ampere).
        std::vector<float>   u_cpu, u_gpu;
        std::vector<int32_t> m_cpu, m_gpu;
        run_cont(cpu, u_cpu, m_cpu);
        run_cont(gpu, u_gpu, m_gpu);
        GGML_ASSERT(m_gpu.size() == (size_t) (k * T) && u_gpu.size() == (size_t) (k * T));
        auto collect_tok_pairs = [&](const std::vector<int32_t> & m, const std::vector<float> & u, int64_t tok) {
            std::vector<std::pair<int32_t, float>> out;
            out.reserve((size_t) k);
            for (int64_t j = 0; j < k; ++j) {
                out.emplace_back(m[(size_t) (j * T + tok)], u[(size_t) (tok * k + j)]);
            }
            std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) {
                return a.first < b.first || (a.first == b.first && a.second < b.second);
            });
            return out;
        };
        const auto t0_ref = collect_tok_pairs(m_cpu, u_cpu, 0);
        const auto t1_ref = collect_tok_pairs(m_cpu, u_cpu, 1);
        const auto t0_got = collect_tok_pairs(m_gpu, u_gpu, 0);
        const auto t1_got = collect_tok_pairs(m_gpu, u_gpu, 1);
        GGML_ASSERT(t0_ref != t1_ref);
        for (size_t j = 0; j < (size_t) k; ++j) {
            GGML_ASSERT(t0_got[j].first == t0_ref[j].first);
            GGML_ASSERT(t1_got[j].first == t1_ref[j].first);
            GGML_ASSERT(std::fabs(t0_got[j].second - t0_ref[j].second) < 1e-2f);
            GGML_ASSERT(std::fabs(t1_got[j].second - t1_ref[j].second) < 1e-2f);
        }
        printf("  [GPU-GUARD] CONT(TRANSPOSE) shortlist rejected (per_tok_set_match=1)\n");
    }

    // 2. Negative guard (#3): in-place FILL(VIEW) over a complete selector-pack graph must NOT fuse nor skip updating backing.
    {
        const int64_t K = 2, R = 8, V = 16, E = 16;
        const int64_t row_used = K + K * K;
        std::vector<float> backing_init((size_t) E * 2, 9.5f);
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
        GGML_ASSERT(ctx != nullptr);
        ggml_tensor * backing  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, 2, 1);
        ggml_tensor * v0       = ggml_view_3d(ctx, backing, E, 1, 1, backing->nb[1], backing->nb[2], 0);
        ggml_tensor * fill0    = ggml_fill_inplace(ctx, v0, 0.0f);
        ggml_tensor * cand     = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, K, 1, 1);
        ggml_tensor * unary    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
        ggml_tensor * gate     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, R, 1, 1);
        ggml_tensor * toks     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        ggml_tensor * sel_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, V);
        ggml_tensor * sel_next = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, V);
        ggml_tensor * cand_b   = ggml_reshape_3d(ctx, cand, K, 1, 1);
        ggml_tensor * un_b     = ggml_reshape_3d(ctx, unary, K, 1, 1);
        ggml_tensor * gt_b     = ggml_reshape_3d(ctx, gate, R, 1, 1);
        ggml_tensor * c_run    = ggml_cont(ctx, ggml_view_3d(ctx, cand_b, K, 1, 1, cand_b->nb[1], cand_b->nb[2], 0));
        ggml_tensor * u_run    = ggml_cont(ctx, ggml_view_3d(ctx, un_b, K, 1, 1, un_b->nb[1], un_b->nb[2], 0));
        ggml_tensor * g_run    = ggml_cont(ctx, ggml_view_3d(ctx, gt_b, R, 1, 1, gt_b->nb[1], gt_b->nb[2], 0));
        ggml_tensor * aid      = ggml_cont(ctx, ggml_view_2d(ctx, toks, 1, 1, 2 * sizeof(int32_t), 0));
        ggml_tensor * p_emb    = ggml_reshape_4d(ctx, ggml_get_rows(ctx, sel_prev, aid), R, 1, 1, 1);
        ggml_tensor * g4       = ggml_reshape_4d(ctx, g_run, R, 1, 1, 1);
        ggml_tensor * cond     = ggml_mul(ctx, p_emb, ggml_repeat_4d(ctx, g4, R, 1, 1, 1));
        ggml_tensor * s_emb    = ggml_reshape_4d(ctx, ggml_get_rows(ctx, sel_next, ggml_reshape_1d(ctx, c_run, K)), R, K, 1, 1);
        ggml_tensor * mm       = ggml_mul_mat(ctx, s_emb, cond);
        ggml_tensor * mm_rep   = ggml_repeat_4d(ctx, mm, K, K, 1, 1);
        ggml_tensor * u_rep    = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, u_run, K, 1, 1, 1), K, K, 1, 1);
        ggml_tensor * sc_row   = ggml_reshape_3d(ctx, ggml_add(ctx, mm_rep, u_rep), K * K, 1, 1);
        ggml_tensor * cat_row  = ggml_concat(ctx, ggml_cast(ctx, c_run, GGML_TYPE_F32), sc_row, 0);
        ggml_tensor * pad      = ggml_pad_ext(ctx, cat_row, 0, (int) (E - row_used), 0, 0, 0, 0, 0, 0);
        ggml_tensor * cat1     = ggml_concat(ctx, fill0, pad, 1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cat1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(backing, backing_init.data(), 0, backing_init.size() * sizeof(float));
        std::vector<int32_t> cand_v = { 1, 2 }, toks_v = { 0, 3 };
        std::vector<float>   un_v   = { 0.2f, 0.3f };
        std::vector<float>   gt_v((size_t) R, 1.0f);
        std::vector<float>   tbl_v((size_t) R * V, 0.1f);
        ggml_backend_tensor_set(cand,     cand_v.data(), 0, cand_v.size() * sizeof(int32_t));
        ggml_backend_tensor_set(toks,     toks_v.data(), 0, toks_v.size() * sizeof(int32_t));
        ggml_backend_tensor_set(unary,    un_v.data(),   0, un_v.size()   * sizeof(float));
        ggml_backend_tensor_set(gate,     gt_v.data(),   0, gt_v.size()   * sizeof(float));
        ggml_backend_tensor_set(sel_prev, tbl_v.data(),  0, tbl_v.size()  * sizeof(float));
        ggml_backend_tensor_set(sel_next, tbl_v.data(),  0, tbl_v.size()  * sizeof(float));
        const uint64_t s0 = get_sel_fires();
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        const uint64_t s1 = get_sel_fires();
        std::vector<float> got_back((size_t) E * 2);
        ggml_backend_tensor_get(backing, got_back.data(), 0, got_back.size() * sizeof(float));
        GGML_ASSERT(s1 == s0);
        for (int64_t i = 0; i < E; ++i) {
            GGML_ASSERT(got_back[(size_t) i] == 0.0f);
            GGML_ASSERT(got_back[(size_t) (E + i)] == 9.5f);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        printf("  [GPU-GUARD] FILL(VIEW) rejected (sel_fires_delta=%llu)\n", (unsigned long long) (s1 - s0));
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
}

static void test_dflash2_gpu_fusion_parity(const char * self_exe) {
    ggml_backend_load_all();
    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    ggml_backend_dev_t gpu_dev  = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!llama_supports_gpu_offload() || !cuda_reg || gpu_dev == nullptr) {
        printf("  [GPU-FUSION] CUDA GPU not present; skipping\n");
        return;
    }

    test_dflash2_fusion_rejects(cuda_reg, gpu_dev);

    const std::string spath = df_write_fusion_shortlist_file();
    struct arm {
        ggml_type    wt;
        const char * name;
        const char * sl;
        int32_t      vocab;
        int32_t      embd;
        int32_t      top_k;
        bool         stage2_stress;
        const char * q8a16_val;
        const char * topk_amp_val;
    };
    const arm arms[] = {
        { GGML_TYPE_Q8_0, "q8_0_full",       "-",           kFusVocab, kFusEmbd, kFusTopK, false, "1", "-" },
        { GGML_TYPE_Q8_0, "q8_0_q8a16_off",  "-",           kFusVocab, kFusEmbd, kFusTopK, false, "0", "1" },
        { GGML_TYPE_Q6_K, "q6_k_full",       "-",           kFusVocab, kFusEmbd, kFusTopK, false, "1", "-" },
        { GGML_TYPE_F16,  "q4_0_shortlist",  spath.c_str(), kFusVocab, kFusEmbd, kFusTopK, false, "1", "-" },
        { GGML_TYPE_Q4_0, "q4_0_stage2_20k", "-",           20480,     512,      16,       true,  "1", "1" },
    };

    const char * q8p_env = std::getenv("GGML_CUDA_Q8P");
    const bool   q8p_on  = q8p_env && q8p_env[0] != '\0' && std::strcmp(q8p_env, "0") != 0;
    const char * amp_env = std::getenv("GGML_CUDA_TOPK_AMPERE");
    const bool   amp_on  = amp_env && amp_env[0] != '\0' && std::strcmp(amp_env, "0") != 0;

    for (const auto & a : arms) {
        const std::string mpath = df_write_fusion_gguf_file(a.wt, a.name, a.vocab, a.embd, a.top_k, a.stage2_stress);
        const df_fusion_res got = df_spawn_fusion_child(self_exe, mpath.c_str(), a.sl, true,  a.q8a16_val, a.topk_amp_val, a.embd, a.name);
        const df_fusion_res ref = df_spawn_fusion_child(self_exe, mpath.c_str(), a.sl, false, a.q8a16_val, a.topk_amp_val, a.embd, a.name);
        printf("  [GPU-FUSION %s] head_fires=%llu sel_fires=%llu graph_replays=%llu (ref=%llu/%llu/%llu)\n",
                a.name,
                (unsigned long long) got.head_fires,
                (unsigned long long) got.sel_fires,
                (unsigned long long) got.graph_replays,
                (unsigned long long) ref.head_fires,
                (unsigned long long) ref.sel_fires,
                (unsigned long long) ref.graph_replays);
        if (q8p_on && a.wt == GGML_TYPE_Q8_0 && std::strcmp(a.q8a16_val, "1") == 0) {
            // Small synthetic Q8_0 output.weight is planarized when GGML_CUDA_Q8P=1 and Q8A16=1; head fusion skips planar while selector stays active.
            GGML_ASSERT(got.head_fires == 0 && got.sel_fires >= 4);
        } else {
            GGML_ASSERT(got.head_fires >= 4 && got.sel_fires >= 4);
        }
        GGML_ASSERT(got.graph_replays >= 2);
        GGML_ASSERT(ref.head_fires == 0 && ref.sel_fires == 0);

        const bool child_amp = amp_on || std::strcmp(a.topk_amp_val, "1") == 0;
        const bool exact_ids = child_amp && (a.stage2_stress || (a.wt == GGML_TYPE_Q8_0 && std::strcmp(a.q8a16_val, "0") == 0));
        df_check_fus_lat(got.lat_b2, ref.lat_b2, 3, 2, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        df_check_fus_lat(got.lat_b5, ref.lat_b5, 3, 5, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        df_check_fus_lat(got.lat_r1, ref.lat_r1, 1, 8, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        df_check_fus_lat(got.lat_r2, ref.lat_r2, 1, 8, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        df_check_fus_lat(got.lat_r3, ref.lat_r3, 1, 8, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        df_check_fus_lat(got.lat_r4, ref.lat_r4, 1, 8, a.vocab, a.embd, a.top_k, exact_ids, a.name);
        // Repeated identical block=8 call on PLAN_SLOTS slot 32 must reproduce identical lattice.
        GGML_ASSERT(got.lat_r1 == got.lat_r2);
        std::remove(mpath.c_str());
    }
    std::remove(spath.c_str());
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 9 && std::strcmp(argv[1], "--fusion-child") == 0) {
        const char * mpath    = argv[2];
        const char * spath    = argv[3];
        const char * fuse     = argv[4];
        const char * q8a16    = argv[5];
        const char * topk_amp = argv[6];
        const int32_t embd    = std::atoi(argv[7]);
        const char * out_path = argv[8];
        df_set_env("LLAMA_DFLASH2_FAST",          "1");
        df_set_env("GGML_CUDA_DFLASH2_HEAD_TOPK", fuse);
        df_set_env("GGML_CUDA_DFLASH2_SEL_FAST",  fuse);
        df_set_env("LLAMA_DFLASH2_PLAN_SLOTS",    fuse);
        df_set_env("GGML_CUDA_Q8A16",             q8a16);
        // This case checks the fused head against the generic kernels. The 1-bit screen would take the Q4_0 head first
        // (test-dflash2-bmma-screen covers it), and amp-mt reads other activations than the fused head, a real difference.
        df_set_env("LLAMA_DFLASH_BMMA_SCREEN",    "0");
        df_set_env("GGML_CUDA_AMP_MT",            "0");
        if (std::strcmp(topk_amp, "-") != 0) {
            df_set_env("GGML_CUDA_TOPK_AMPERE", topk_amp);
        }
        if (std::strcmp(spath, "-") != 0) {
            df_set_env("LLAMA_DRAFT_VOCAB_COMPACT", "1");
            df_set_env("LLAMA_DRAFT_HEAD_Q4",       "1");
            df_set_env("LLAMA_DRAFT_VOCAB_COMPACT_TYPE", nullptr);
        }
        const df_fusion_res res = df_run_gpu_fusion_worker(mpath, spath, embd);
        df_write_fusion_res_file(out_path, res);
        return 0;
    }
#ifndef _WIN32
    if (argc == 9 && std::strcmp(argv[1], "--selector-child") == 0) {
        const char * mpath = argv[2];
        setenv("LLAMA_DFLASH2_FAST", argv[3], 1);
        const bool    use_gpu   = std::atoi(argv[4]) != 0;
        const char  * spath     = argv[5];
        const int32_t n_blocks  = std::atoi(argv[6]);
        const int32_t block     = std::atoi(argv[7]);
        const int     out_fd    = std::atoi(argv[8]);
        if (std::strcmp(spath, "-") != 0) {
            setenv("LLAMA_DRAFT_VOCAB_COMPACT", "1", 1);
            setenv("LLAMA_DRAFT_HEAD_Q4", "1", 1);
            unsetenv("LLAMA_DRAFT_VOCAB_COMPACT_TYPE");
        }
        df_selector_run p0, p1;
        df_run_selector_worker(mpath, spath, use_gpu, n_blocks, block, &p0, &p1);
        df_send_run(out_fd, p0);
        df_send_run(out_fd, p1);
        close(out_fd);
        return 0;
    }
    if (argc == 5 && std::strcmp(argv[1], "--mixed-child") == 0) {
        const char * mpath = argv[2];
        setenv("LLAMA_DFLASH2_FAST", "1", 1);
        const bool use_gpu = std::atoi(argv[3]) != 0;
        const int  out_fd  = std::atoi(argv[4]);
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        llama_backend_init();
        const df_graph_obs obs = df_decode_mixed_3_5(mpath, use_gpu);
        llama_backend_free();
        GGML_ASSERT(df_write_all(out_fd, &obs, sizeof(obs)));
        close(out_fd);
        return 0;
    }
#endif
    const char * self_exe = (argc > 0 && argv[0]) ? argv[0] : "test-dflash2";
    test_q4df49k_builtin();
    test_glim64h_builtin();
    test_promote_live();
    test_dflash2_conv_parity();
    test_dflash2_selector_parity(self_exe);
    test_dflash2_gpu_fusion_parity(self_exe);
    printf("test-dflash2: OK\n");
    return 0;
}
