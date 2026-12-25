// [HEADTIERS] CPU check of the frequency-tiered output head (src/llama-head-tiers.h), no model:
//  1. same type in every tier, rows copied byte for byte in a shuffled order: logits == the single head, bit for bit
//     (1, 2 and 3 tiers; 1 and 5 tokens);
//  2. mixed tier types (Q8_0 / Q4_0 / Q4_0 rows requantized from f32): every logit matches its own row's dot product;
//  3. the drafter view (llama_head_tiers_logits_padded): a padded single head [n_vocab + pad rows] vs tiers of its real
//     rows: same shape, the real columns bit for bit, the padded columns 0;
//  4. the draft vocabulary shortlist over tiers (llama_head_tiers_gather_rows): same-type tiers give the single head's
//     shortlist rows byte for byte (compact type = the head's type); mixed Q8_0/Q4_0 tiers give a Q8_0 compact head with
//     the hot rows copied and the cold rows requantized; a bad id or map entry is refused.
//  5. a 2-tier head converted to a HiLo split (row_perm = inverse map, cold tier padded): GGML_OP_MUL_MAT_HILO == the tiers.

#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-head-tiers.h"
#include "../src/llama-hilo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++n_fail; } } while (0)

static const int64_t n_embd  = 256;
static const int64_t n_vocab = 1000;

// rows of src (type t, ne0 = n_embd) in the order idx[a..b) into a new tensor
static ggml_tensor * copy_rows(ggml_context * ctx, const ggml_tensor * src, const std::vector<int> & idx, size_t a, size_t b) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, src->type, n_embd, (int64_t) (b - a));
    for (size_t i = a; i < b; ++i) {
        memcpy((char *) t->data + (i - a) * t->nb[1], (const char *) src->data + idx[i] * src->nb[1], src->nb[1]);
    }
    return t;
}

static ggml_tensor * quant_rows(ggml_context * ctx, ggml_type type, const std::vector<float> & w, const std::vector<int> & idx, size_t a, size_t b) {
    std::vector<float> f((b - a) * n_embd);
    for (size_t i = a; i < b; ++i) {
        memcpy(f.data() + (i - a) * n_embd, w.data() + (size_t) idx[i] * n_embd, n_embd * sizeof(float));
    }
    ggml_tensor * t = ggml_new_tensor_2d(ctx, type, n_embd, (int64_t) (b - a));
    ggml_quantize_chunk(type, f.data(), t->data, 0, (int64_t) (b - a), n_embd, nullptr);
    return t;
}

static void compute(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
}

int main() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> w((size_t) n_embd * n_vocab);
    for (auto & x : w) x = nd(rng) * 0.05f;

    // token order by "frequency": a fixed shuffle
    std::vector<int> order(n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<int32_t> inv(n_vocab);
    for (int i = 0; i < n_vocab; ++i) inv[order[i]] = i;

    for (int n_tok : {1, 5}) {
        std::vector<float> hv((size_t) n_embd * n_tok);
        for (auto & x : hv) x = nd(rng);

        // 1. same-type tiers == single head
        for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16}) {
            for (int n_tiers = 1; n_tiers <= 3; ++n_tiers) {
                ggml_init_params ip = { 64u << 20, nullptr, false };
                ggml_context * ctx = ggml_init(ip);

                ggml_tensor * head = ggml_new_tensor_2d(ctx, type, n_embd, n_vocab);
                ggml_quantize_chunk(type, w.data(), head->data, 0, n_vocab, n_embd, nullptr);
                ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
                memcpy(h->data, hv.data(), hv.size() * sizeof(float));
                ggml_tensor * map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_vocab);
                memcpy(map->data, inv.data(), inv.size() * sizeof(int32_t));

                const size_t cut[4] = { 0, (size_t) (n_tiers > 1 ? 96 : n_vocab), (size_t) (n_tiers > 2 ? 400 : n_vocab), (size_t) n_vocab };
                ggml_tensor * tiers[3] = {};
                for (int t = 0; t < n_tiers; ++t) {
                    tiers[t] = copy_rows(ctx, head, order, cut[t], t == n_tiers - 1 ? n_vocab : cut[t + 1]);
                }

                ggml_tensor * ref = ggml_mul_mat(ctx, head, h);
                ggml_prec_set_acc(ref, GGML_PREC_F32);
                ggml_tensor * got = llama_head_tiers_logits(ctx, tiers, n_tiers, map, h);
                compute(ctx, ref);
                compute(ctx, got);

                CHECK(got->ne[0] == n_vocab && got->ne[1] == n_tok, "shape %lld x %lld", (long long) got->ne[0], (long long) got->ne[1]);
                const bool same = memcmp(ref->data, got->data, (size_t) n_vocab * n_tok * sizeof(float)) == 0;
                CHECK(same, "%s %d tier(s) %d token(s): tiered logits differ from the single head", ggml_type_name(type), n_tiers, n_tok);
                printf("identity %-5s tiers=%d tokens=%d: %s\n", ggml_type_name(type), n_tiers, n_tok, same ? "bit-exact" : "DIFF");
                ggml_free(ctx);
            }
        }

        // 2. mixed types: each logit is its row's dot product in that row's type
        {
            ggml_init_params ip = { 64u << 20, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            const ggml_type types[3] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 };
            const size_t cut[4] = { 0, 96, 400, (size_t) n_vocab };
            ggml_tensor * tiers[3];
            for (int t = 0; t < 3; ++t) tiers[t] = quant_rows(ctx, types[t], w, order, cut[t], cut[t + 1]);
            ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
            memcpy(h->data, hv.data(), hv.size() * sizeof(float));
            ggml_tensor * map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_vocab);
            memcpy(map->data, inv.data(), inv.size() * sizeof(int32_t));
            ggml_tensor * got = llama_head_tiers_logits(ctx, tiers, 3, map, h);
            ggml_tensor * sep[3];
            for (int t = 0; t < 3; ++t) { sep[t] = ggml_mul_mat(ctx, tiers[t], h); ggml_prec_set_acc(sep[t], GGML_PREC_F32); compute(ctx, sep[t]); }
            compute(ctx, got);
            int bad = 0;
            for (int j = 0; j < n_tok; ++j) {
                for (int v = 0; v < n_vocab; ++v) {
                    const int r = inv[v];
                    const int t = r < (int) cut[1] ? 0 : r < (int) cut[2] ? 1 : 2;
                    const float e = ((const float *) sep[t]->data)[(size_t) j * sep[t]->ne[0] + (r - cut[t])];
                    const float g = ((const float *) got->data)[(size_t) j * n_vocab + v];
                    bad += memcmp(&e, &g, sizeof(float)) != 0;
                }
            }
            CHECK(bad == 0, "mixed tiers %d token(s): %d logits not from their own row", n_tok, bad);
            printf("mixed Q8_0/Q4_0/Q4_0 tokens=%d: %s\n", n_tok, bad == 0 ? "gather exact" : "DIFF");
            ggml_free(ctx);
        }
    }

    // 3. drafter view over a padded head (the borrowed target head of DFlash / DSpark)
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        const int64_t n_pad = 24, n_rows = n_vocab + n_pad;
        std::vector<float> wp((size_t) n_embd * n_rows);
        for (auto & x : wp) x = nd(rng) * 0.05f;   // padded rows are not zero in real heads
        for (int n_tok : {1, 7}) {
            ggml_init_params ip = { 64u << 20, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * head = ggml_new_tensor_2d(ctx, type, n_embd, n_rows);
            ggml_quantize_chunk(type, wp.data(), head->data, 0, n_rows, n_embd, nullptr);
            ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
            for (int64_t i = 0; i < n_embd * n_tok; ++i) ((float *) h->data)[i] = nd(rng);
            ggml_tensor * map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_vocab);
            memcpy(map->data, inv.data(), inv.size() * sizeof(int32_t));
            ggml_tensor * tiers[3] = { copy_rows(ctx, head, order, 0, 96), copy_rows(ctx, head, order, 96, 400),
                                       copy_rows(ctx, head, order, 400, n_vocab) };
            ggml_tensor * ref = ggml_mul_mat(ctx, head, h);
            ggml_prec_set_acc(ref, GGML_PREC_F32);
            ggml_tensor * got = llama_head_tiers_logits_padded(ctx, tiers, 3, map, h, n_rows);
            compute(ctx, ref);
            compute(ctx, got);
            CHECK(got->ne[0] == n_rows && got->ne[1] == n_tok, "padded shape %lld", (long long) got->ne[0]);
            int bad = 0, pad_nz = 0;
            for (int j = 0; j < n_tok; ++j) {
                const float * r = (const float *) ref->data + (size_t) j * n_rows;
                const float * g = (const float *) got->data + (size_t) j * n_rows;
                bad += memcmp(r, g, (size_t) n_vocab * sizeof(float)) != 0;
                for (int64_t v = n_vocab; v < n_rows; ++v) pad_nz += g[v] != 0.0f;
            }
            CHECK(bad == 0 && pad_nz == 0, "drafter view %s %d token(s): %d rows differ, %d padded logits not 0",
                  ggml_type_name(type), n_tok, bad, pad_nz);
            printf("drafter view %-5s tokens=%d: %s\n", ggml_type_name(type), n_tok, bad == 0 && pad_nz == 0 ? "bit-exact, pad 0" : "DIFF");
            ggml_free(ctx);
        }
    }

    // 4. shortlist rows from the tiers
    {
        std::vector<int32_t> ids;
        for (int v = 0; v < n_vocab; v += 3) ids.push_back((v * 7919) % n_vocab);   // a scattered shortlist, both tiers
        const int64_t n_sel = (int64_t) ids.size();
        for (int mixed = 0; mixed <= 1; ++mixed) {
            ggml_init_params ip = { 64u << 20, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * head = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_vocab);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, w.data(), head->data, 0, n_vocab, n_embd, nullptr);
            ggml_tensor * tiers[3] = { copy_rows(ctx, head, order, 0, 96),
                                       mixed ? quant_rows(ctx, GGML_TYPE_Q4_0, w, order, 96, 400) : copy_rows(ctx, head, order, 96, 400),
                                       mixed ? quant_rows(ctx, GGML_TYPE_Q4_0, w, order, 400, n_vocab) : copy_rows(ctx, head, order, 400, n_vocab) };
            ggml_type types[3]; int64_t rows_t[3];
            for (int t = 0; t < 3; ++t) { types[t] = tiers[t]->type; rows_t[t] = tiers[t]->ne[1]; }
            const ggml_type ct = llama_head_tiers_compact_type(types, 3);
            CHECK(ct == GGML_TYPE_Q8_0, "compact type %s", ggml_type_name(ct));
            const size_t rs = ggml_row_size(ct, n_embd);
            std::vector<uint8_t> got((size_t) n_sel * rs);
            auto get_row = [&](int t, int64_t r, void * out) { memcpy(out, (const char *) tiers[t]->data + r * tiers[t]->nb[1], tiers[t]->nb[1]); };
            const bool ok = llama_head_tiers_gather_rows(types, rows_t, 3, inv.data(), n_vocab, ids.data(), n_sel, n_embd, ct, got.data(), get_row);
            CHECK(ok, "gather refused");
            int bad = 0;
            std::vector<float> f(n_embd);
            std::vector<uint8_t> want(rs);
            for (int64_t i = 0; i < n_sel && ok; ++i) {
                const int r = inv[ids[i]];
                const int t = r < 96 ? 0 : r < 400 ? 1 : 2;
                if (!mixed || t == 0) {
                    memcpy(want.data(), (const char *) head->data + (size_t) ids[i] * head->nb[1], rs);   // the single head's row
                } else {
                    const int64_t lr = r - (t == 1 ? 96 : 400);
                    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float((const char *) tiers[t]->data + lr * tiers[t]->nb[1], f.data(), n_embd);
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), want.data(), 0, 1, n_embd, nullptr);
                }
                bad += memcmp(want.data(), got.data() + (size_t) i * rs, rs) != 0;
            }
            CHECK(bad == 0, "shortlist %s: %d of %lld rows differ", mixed ? "mixed" : "same-type", bad, (long long) n_sel);
            printf("shortlist %s tiers: %lld rows %s\n", mixed ? "Q8_0/Q4_0/Q4_0" : "Q8_0 x3", (long long) n_sel,
                   bad == 0 ? (mixed ? "hot copied, cold requantized" : "byte-exact vs single head") : "DIFF");
            // refusals: an id past the vocabulary, a map entry past the tier rows
            std::vector<int32_t> badid = { 0, (int32_t) n_vocab };
            CHECK(!llama_head_tiers_gather_rows(types, rows_t, 3, inv.data(), n_vocab, badid.data(), 2, n_embd, ct, got.data(), get_row), "bad id accepted");
            std::vector<int32_t> badmap(inv);
            badmap[ids[0]] = (int32_t) n_vocab;
            CHECK(!llama_head_tiers_gather_rows(types, rows_t, 3, badmap.data(), n_vocab, ids.data(), 1, n_embd, ct, got.data(), get_row), "bad map accepted");
            ggml_free(ctx);
        }
    }

    // 5. a 2-tier head as a HiLo split: row_perm[map[r]] = r, the cold tier padded to 16 rows, GGML_OP_MUL_MAT_HILO == the tiers
    {
        const int64_t n_hot = 320, n_packed = (n_vocab + 15) / 16 * 16, n_cold = n_packed - n_hot;
        ggml_init_params ip = { 64u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * hot  = quant_rows(ctx, GGML_TYPE_Q8_0, w, order, 0, n_hot);
        ggml_tensor * cold = quant_rows(ctx, GGML_TYPE_Q4_0, w, order, n_hot, n_vocab);
        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, n_cold);
        memset(lo->data, 0, ggml_nbytes(lo));
        memcpy(lo->data, cold->data, ggml_nbytes(cold));
        ggml_tensor * map  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_vocab);
        ggml_tensor * perm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_packed);
        int32_t * pm = (int32_t *) perm->data;
        std::fill(pm, pm + n_packed, -1);
        for (int64_t r = 0; r < n_vocab; ++r) {
            ((int32_t *) map->data)[r] = inv[r];
            pm[inv[r]] = (int32_t) r;
        }
        bool sorted = true;
        const std::string verr = llama_hilo_validate_perm(pm, n_hot, n_packed, 1, n_vocab, &sorted);
        CHECK(verr.empty() && !sorted, "converted map: '%s' sorted=%d", verr.c_str(), (int) sorted);
        std::vector<int32_t> back(n_vocab);
        CHECK(llama_hilo_invert_perm(pm, n_packed, n_vocab, back.data()) && memcmp(back.data(), map->data, n_vocab * sizeof(int32_t)) == 0,
              "inverting row_perm gives the legacy map back");
        for (int n_tok : { 1, 5 }) {
            ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
            for (int64_t i = 0; i < n_embd * n_tok; ++i) ((float *) h->data)[i] = nd(rng);
            ggml_tensor * tiers[2] = { hot, cold };
            ggml_tensor * ref = llama_head_tiers_logits(ctx, tiers, 2, map, h);
            ggml_tensor * got = ggml_mul_mat_hilo(ctx, hot, lo, h, perm, (int32_t) n_vocab, GGML_HILO_FLAG_FP32_ACC);
            compute(ctx, ref);
            compute(ctx, got);
            double max_ref = 0.0, max_diff = 0.0;
            for (int64_t i = 0; i < n_vocab * n_tok; ++i) {
                max_ref  = std::max(max_ref, (double) std::fabs(((float *) ref->data)[i]));
                max_diff = std::max(max_diff, (double) std::fabs(((float *) ref->data)[i] - ((float *) got->data)[i]));
            }
            CHECK(got->ne[0] == n_vocab && got->ne[1] == n_tok && max_diff <= 1e-5 * max_ref,
                  "HiLo head %d token(s): max diff %.3g of %.3g", n_tok, max_diff, max_ref);
            printf("HiLo head (Q8_0 %lld + Q4_0 %lld rows, %lld padding) tokens=%d: max diff %.3g of %.3g\n",
                   (long long) n_hot, (long long) n_cold, (long long) (n_packed - n_vocab), n_tok, max_diff, max_ref);
        }
        ggml_free(ctx);
    }

    // 6. [HEADTIERS] slab-tier (Muse Glimmer 1.5) shortlist behavior & exact byte geometry:
    //    - Q4_0 hot + AIF175_U2 cold: shortlist hitting only hot tier succeeds; hitting cold slab tier cleanly returns false.
    //    - AIT4_U2_512 hot + AIF175_U2 cold: compact type is Q8_0 (not slab), row gather cleanly returns false on slab tiers.
    //    - Exact Muse Glimmer 1.5 geometry: n_embd=6656, n_vocab=202048 = 65536 hot + 136512 cold (all % 16 == 0).
    {
        const ggml_type q4_slab[2]   = { GGML_TYPE_Q4_0,        GGML_TYPE_AIF175_U2 };
        const ggml_type ait4_slab[2] = { GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIF175_U2 };
        const int64_t   rows_2[2]    = { 96, n_vocab - 96 };
        CHECK(llama_head_tiers_compact_type(q4_slab, 2)   == GGML_TYPE_Q4_0, "Q4_0+AIF175 compact type is Q4_0");
        CHECK(llama_head_tiers_compact_type(ait4_slab, 2) == GGML_TYPE_Q8_0, "AIT4_U2_512+AIF175 compact type falls back to Q8_0");

        ggml_init_params ip = { 16u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * hot_q4 = quant_rows(ctx, GGML_TYPE_Q4_0, w, order, 0, 96);
        auto get_hot = [&](int t, int64_t r, void * out) {
            CHECK(t == 0, "unexpected cold slab read");
            memcpy(out, (const char *) hot_q4->data + r * hot_q4->nb[1], hot_q4->nb[1]);
        };
        std::vector<int32_t> hot_only_ids = { order[0], order[17], order[95] };
        std::vector<uint8_t> out_hot(hot_only_ids.size() * ggml_row_size(GGML_TYPE_Q4_0, n_embd));
        CHECK(llama_head_tiers_gather_rows(q4_slab, rows_2, 2, inv.data(), n_vocab, hot_only_ids.data(),
                (int64_t) hot_only_ids.size(), n_embd, GGML_TYPE_Q4_0, out_hot.data(), get_hot),
              "Q4_0+AIF175 hot-only shortlist should succeed");
        std::vector<int32_t> cold_hit_ids = { order[0], order[96] };
        std::vector<uint8_t> out_cold(cold_hit_ids.size() * ggml_row_size(GGML_TYPE_Q4_0, n_embd));
        CHECK(!llama_head_tiers_gather_rows(q4_slab, rows_2, 2, inv.data(), n_vocab, cold_hit_ids.data(),
                (int64_t) cold_hit_ids.size(), n_embd, GGML_TYPE_Q4_0, out_cold.data(), get_hot),
              "Q4_0+AIF175 shortlist hitting cold AIF175_U2 slab tier must cleanly return false");
        CHECK(!llama_head_tiers_gather_rows(ait4_slab, rows_2, 2, inv.data(), n_vocab, hot_only_ids.data(),
                (int64_t) hot_only_ids.size(), n_embd, GGML_TYPE_Q8_0, out_hot.data(), get_hot),
              "AIT4_U2_512+AIF175 shortlist must cleanly return false");
        ggml_free(ctx);

        // Muse Glimmer 1.5 exact head byte geometry
        const int64_t g_embd = 6656, g_vocab = 202048, g_hot = 65536, g_cold = g_vocab - g_hot;
        CHECK(g_hot % 16 == 0 && g_cold % 16 == 0 && g_embd % 512 == 0, "Glimmer head slab alignment");
        const size_t b_ait4  = (size_t) g_hot  * ggml_row_size(GGML_TYPE_AIT4_U2_512, g_embd);
        const size_t b_q4    = (size_t) g_hot  * ggml_row_size(GGML_TYPE_Q4_0,        g_embd);
        const size_t b_175   = (size_t) g_cold * ggml_row_size(GGML_TYPE_AIF175_U2,   g_embd);
        const size_t b_map   = (size_t) g_vocab * sizeof(int32_t);
        const double mib_ait = (double) (b_ait4 + b_175 + b_map) / (1024.0 * 1024.0);
        const double mib_q4  = (double) (b_q4   + b_175 + b_map) / (1024.0 * 1024.0);
        printf("glimmer15 head geometry: AIT4+AIF175+map = %.2f MiB | Q4_0+AIF175+map = %.2f MiB\n", mib_ait, mib_q4);
        CHECK(mib_ait > 402.5 && mib_ait < 404.0, "Glimmer AIT4+AIF175 head ~403 MiB");
        CHECK(mib_q4  > 427.0 && mib_q4  < 428.5, "Glimmer Q4_0+AIF175 head ~428 MiB");
    }

    printf("%s\n", n_fail == 0 ? "test-head-tiers: PASS" : "test-head-tiers: FAIL");
    return n_fail == 0 ? 0 : 1;
}
