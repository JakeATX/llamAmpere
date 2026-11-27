// [HEADTIERS] CPU check of the frequency-tiered output head (src/llama-head-tiers.h), no model:
//  1. same type in every tier, rows copied byte for byte in a shuffled order: logits == the single head, bit for bit
//     (1, 2 and 3 tiers; 1 and 5 tokens);
//  2. mixed tier types (Q8_0 / Q4_0 / Q4_0 rows requantized from f32): every logit matches its own row's dot product;
//  3. the drafter view (llama_head_tiers_logits_padded): a padded single head [n_vocab + pad rows] vs tiers of its real
//     rows: same shape, the real columns bit for bit, the padded columns 0;
//  4. the draft vocabulary shortlist over tiers (llama_head_tiers_gather_rows): same-type tiers give the single head's
//     shortlist rows byte for byte (compact type = the head's type); mixed Q8_0/Q4_0 tiers give a Q8_0 compact head with
//     the hot rows copied and the cold rows requantized; a bad id or map entry is refused.

#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-head-tiers.h"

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

    printf("%s\n", n_fail == 0 ? "test-head-tiers: PASS" : "test-head-tiers: FAIL");
    return n_fail == 0 ? 0 : 1;
}
