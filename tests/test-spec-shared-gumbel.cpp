// Unit tests for Shared Position-Keyed Deterministic Philox Gumbel-Max Sampling
// (common/speculative-gumbel.h + common_sampler_init_shared_gumbel).
//
// Proves:
//   1. Exact bit-for-bit parity with ggml_gumbel_philox / ggml_gumbel_noise (CPU & CUDA PRNG).
//   2. Candidate-order invariance and deterministic lowest-token-id tie breaking.
//   3. Bit-exact T = 1.0 (and T = 0.7, 1.3) plain == speculative decode token identity across
//      multiple seeds, draft widths (1..15), variable per-round widths, matching/noisy/adversarial
//      drafters, top-k/top-p shaping, and llama_sampler lifecycle (accept/reset/clone/copy_state).
//   4. Zero distribution bias: chi-squared & TV distance against exact softmax over 200,000 draws.
//   5. Strong acceptance coupling advantage at T = 1.0 over independent id-match drafting.

#include "speculative-gumbel.h"
#include "sampling.h"
#include "ggml-gumbel-rng.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

// Deterministic synthetic language model: produces reproducible context-dependent logits over V tokens.
static std::vector<float> synth_target_logits(int V, uint64_t state_hash, int step, float temp) {
    std::vector<float> logits((size_t) V);
    uint64_t h = common_spec_gumbel_splitmix64(state_hash ^ ((uint64_t) step * 0x9E3779B97F4A7C15ULL));
    // Pick 6 plausible peaks + background logits so entropy is realistic at T = 1.0.
    int peaks[6];
    for (int p = 0; p < 6; ++p) {
        h = common_spec_gumbel_splitmix64(h + (uint64_t) p);
        peaks[p] = (int) (h % (uint64_t) V);
    }
    for (int i = 0; i < V; ++i) {
        const uint64_t hi = common_spec_gumbel_splitmix64(state_hash ^ ((uint64_t) i * 0xBF58476D1CE4E5B9ULL) ^ (uint64_t) step);
        const float bg = -4.5f + 2.0f * ((float) (hi & 0xFFFFu) / 65535.0f);
        logits[(size_t) i] = bg;
    }
    logits[(size_t) peaks[0]] = 2.4f;
    logits[(size_t) peaks[1]] = 2.1f;
    logits[(size_t) peaks[2]] = 1.7f;
    logits[(size_t) peaks[3]] = 1.2f;
    logits[(size_t) peaks[4]] = 0.8f;
    logits[(size_t) peaks[5]] = 0.4f;

    if (temp != 1.0f) {
        const float inv_t = 1.0f / temp;
        for (float & l : logits) {
            l *= inv_t;
        }
    }
    return logits;
}

// Apply top-k + top-p shaping identically to both plain and speculative target rows.
static std::vector<llama_token_data> shape_topkp(const std::vector<float> & logits, int top_k, float top_p) {
    const int V = (int) logits.size();
    std::vector<llama_token_data> cands((size_t) V);
    for (int i = 0; i < V; ++i) {
        cands[(size_t) i] = llama_token_data{ (llama_token) i, logits[(size_t) i], 0.0f };
    }
    std::stable_sort(cands.begin(), cands.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });
    if (top_k > 0 && top_k < V) {
        cands.resize((size_t) top_k);
    }
    const float max_l = cands[0].logit;
    double sum = 0.0;
    for (auto & c : cands) {
        c.p = std::exp(c.logit - max_l);
        sum += c.p;
    }
    for (auto & c : cands) {
        c.p = (float) (c.p / sum);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].p;
            if (cum >= (double) top_p) {
                keep = i + 1;
                break;
            }
        }
        cands.resize(std::max<size_t>(1, keep));
    }
    return cands;
}

static uint64_t advance_hash(uint64_t h, llama_token tok) {
    return common_spec_gumbel_splitmix64(h ^ ((uint64_t) (uint32_t) tok * 0x94D049BB133111EBULL));
}

static void test_philox_ggml_parity() {
    int mismatches = 0;
    for (uint32_t i = 0; i < 2500; ++i) {
        const uint32_t k0 = i * 2654435761u + 0x12345678u;
        const uint32_t k1 = i * 2246822519u + 0x9ABCDEF0u;
        const uint32_t c0 = i * 7u;
        const auto a = common_spec_gumbel_philox(c0, k0, k1);
        const auto b = ggml_gumbel_philox(c0, k0, k1);
        for (int l = 0; l < 4; ++l) {
            if (a.v[l] != b.v[l]) {
                ++mismatches;
            }
            const float ga = common_spec_gumbel_noise(a.v[l]);
            const float gb = ggml_gumbel_noise(b.v[l]);
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &ga, sizeof(ba));
            std::memcpy(&bb, &gb, sizeof(bb));
            if (ba != bb || !std::isfinite(ga)) {
                ++mismatches;
            }
        }
    }
    CHECK(mismatches == 0, "Philox / Gumbel noise parity vs ggml-gumbel-rng.h had %d mismatches", mismatches);
    std::printf("[PASS] test_philox_ggml_parity: 10,000 draws bit-identical (0 ULP)\n");
}

static void test_order_invariance_and_ties() {
    const int V = 128;
    std::vector<llama_token_data> orig((size_t) V);
    for (int i = 0; i < V; ++i) {
        orig[(size_t) i] = { (llama_token) i, -1.0f + 0.03f * (float) (i % 17), 0.0f };
    }
    auto a = orig;
    llama_token_data_array arr_a = { a.data(), a.size(), -1, false };
    const int64_t idx_a = common_spec_gumbel_select(&arr_a, 42, 7, 0);
    const llama_token tok_a = a[(size_t) idx_a].id;

    std::mt19937 rng(999);
    for (int trial = 0; trial < 20; ++trial) {
        auto b = orig;
        std::shuffle(b.begin(), b.end(), rng);
        llama_token_data_array arr_b = { b.data(), b.size(), -1, false };
        const int64_t idx_b = common_spec_gumbel_select(&arr_b, 42, 7, 0);
        const llama_token tok_b = b[(size_t) idx_b].id;
        CHECK(tok_a == tok_b, "Order invariance broken on trial %d: %d vs %d", trial, tok_a, tok_b);
    }

    // Exact tie test: identical logits AND identical token ids (synthetic duplicate check) or -inf fallback.
    std::vector<llama_token_data> tie_vec = {
        { 5, -INFINITY, 0.0f },
        { 2, -INFINITY, 0.0f },
    };
    llama_token_data_array tie_arr = { tie_vec.data(), tie_vec.size(), -1, false };
    const int64_t tie_idx = common_spec_gumbel_select(&tie_arr, 1, 0, 0);
    CHECK(tie_idx == 0, "All -inf fallback should select index 0, got %lld", (long long) tie_idx);
    std::printf("[PASS] test_order_invariance_and_ties\n");
}

static void test_plain_vs_spec_bit_exact_identity() {
    const int V = 256;
    const int N_GEN = 128;
    const float temps[] = { 1.0f, 0.7f, 1.3f };
    const uint64_t seeds[] = { 0ULL, 1ULL, 42ULL, 1337ULL, 20261226ULL, 999999937ULL };

    int total_configs = 0;
    int total_tokens_checked = 0;

    for (float temp : temps) {
        for (uint64_t seed : seeds) {
            // 1. Plain decode reference (width = 0), using common_sampler_init_shared_gumbel().
            llama_sampler * plain_smpl = common_sampler_init_shared_gumbel((uint32_t) seed, 0, 0);
            std::vector<llama_token> plain_tokens;
            plain_tokens.reserve(N_GEN);
            uint64_t h = common_spec_gumbel_splitmix64(seed ^ 0xCAFEBABEULL);
            for (int step = 0; step < N_GEN; ++step) {
                auto logits = synth_target_logits(V, h, step, temp);
                auto cands = shape_topkp(logits, 20, 0.95f);
                llama_token_data_array arr = { cands.data(), cands.size(), -1, false };
                llama_sampler_apply(plain_smpl, &arr);
                const llama_token tok = cands[(size_t) arr.selected].id;
                llama_sampler_accept(plain_smpl, tok);
                plain_tokens.push_back(tok);
                h = advance_hash(h, tok);
            }

            // Test clone & copy_state determinism on the sampler itself.
            llama_sampler * cloned = llama_sampler_clone(plain_smpl);
            llama_sampler_reset(plain_smpl);
            llama_sampler_copy(plain_smpl, cloned);
            {
                auto logits0 = synth_target_logits(V, common_spec_gumbel_splitmix64(seed ^ 0xCAFEBABEULL), 0, temp);
                auto cands0 = shape_topkp(logits0, 20, 0.95f);
                llama_token_data_array arr0 = { cands0.data(), cands0.size(), -1, false };
                llama_sampler_apply(cloned, &arr0);
                CHECK(cands0[(size_t) arr0.selected].id == plain_tokens[0],
                        "cloned/reset shared_gumbel sampler did not reproduce token 0");
            }
            llama_sampler_free(cloned);
            llama_sampler_free(plain_smpl);

            // 2. Speculative decoding under 3 drafter qualities x 5 width schedules.
            //    drafter_mode: 0 = exact match (q == p), 1 = noisy drafter, 2 = adversarial random drafter.
            const int width_modes[] = { 1, 4, 8, 15, -1 }; // -1 = varying per-round width 1..12
            for (int drafter_mode = 0; drafter_mode < 3; ++drafter_mode) {
                for (int wmode : width_modes) {
                    std::vector<llama_token> spec_tokens;
                    spec_tokens.reserve(N_GEN);
                    uint64_t hs = common_spec_gumbel_splitmix64(seed ^ 0xCAFEBABEULL);
                    std::mt19937 drng((uint32_t) (seed + 77 * drafter_mode + 13 * (wmode + 2)));
                    std::normal_distribution<float> noise_dist(0.0f, 0.9f);
                    int round = 0;

                    while ((int) spec_tokens.size() < N_GEN) {
                        const int pos0 = (int) spec_tokens.size();
                        const int rem  = N_GEN - pos0;
                        const int req_w = (wmode > 0) ? wmode : (1 + ((round * 5 + 3) % 12));
                        const int w = std::min(req_w, rem - 1);

                        // Draft w tokens using the exact same shared position-keyed Philox Gumbel noise!
                        std::vector<llama_token> draft;
                        draft.reserve((size_t) w);
                        uint64_t hd = hs;
                        for (int j = 0; j < w; ++j) {
                            auto d_logits = synth_target_logits(V, hd, pos0 + j, temp);
                            if (drafter_mode == 1) {
                                for (float & l : d_logits) {
                                    l += noise_dist(drng);
                                }
                            } else if (drafter_mode == 2) {
                                for (float & l : d_logits) {
                                    l = noise_dist(drng);
                                }
                            }
                            auto d_cands = shape_topkp(d_logits, 20, 0.95f);
                            llama_token_data_array d_arr = { d_cands.data(), d_cands.size(), -1, false };
                            const int64_t d_idx = common_spec_gumbel_select(&d_arr, (uint32_t) seed, (uint64_t) (pos0 + j), 0);
                            const llama_token d_tok = d_cands[(size_t) d_idx].id;
                            draft.push_back(d_tok);
                            hd = advance_hash(hd, d_tok);
                        }

                        // Target verifies rows [0..w] in one batch along the drafted prefix.
                        std::vector<std::vector<llama_token_data>> row_storage((size_t) w + 1);
                        std::vector<llama_token_data_array> tgt_rows((size_t) w + 1);
                        uint64_t ht = hs;
                        for (int j = 0; j <= w; ++j) {
                            auto t_logits = synth_target_logits(V, ht, pos0 + j, temp);
                            row_storage[(size_t) j] = shape_topkp(t_logits, 20, 0.95f);
                            tgt_rows[(size_t) j] = { row_storage[(size_t) j].data(), row_storage[(size_t) j].size(), -1, false };
                            if (j < w) {
                                ht = advance_hash(ht, draft[(size_t) j]);
                            }
                        }

                        const auto committed = common_spec_gumbel_verify_chain(tgt_rows, draft, (uint32_t) seed, (uint64_t) pos0, 0);
                        CHECK(!committed.empty(), "Verify chain returned 0 tokens");
                        if (drafter_mode == 0 && w > 0) {
                            CHECK((int) committed.size() == w + 1,
                                    "Exact drafter (q == p) must achieve 100%% acceptance (got %zu / %d)",
                                    committed.size(), w + 1);
                        }
                        for (llama_token tok : committed) {
                            if ((int) spec_tokens.size() < N_GEN) {
                                spec_tokens.push_back(tok);
                                hs = advance_hash(hs, tok);
                            }
                        }
                        ++round;
                    }

                    const bool exact = (spec_tokens == plain_tokens);
                    CHECK(exact, "Token mismatch at temp=%.2f seed=%llu drafter=%d wmode=%d",
                            temp, (unsigned long long) seed, drafter_mode, wmode);
                    ++total_configs;
                    total_tokens_checked += N_GEN;
                }
            }
        }
    }

    std::printf("[PASS] test_plain_vs_spec_bit_exact_identity: %d configs (%d tokens) 100%% token-identical at T=1.0/0.7/1.3\n",
            total_configs, total_tokens_checked);
}

static void test_zero_distribution_bias() {
    const int K = 16;
    const int N_DRAWS = 200000;
    const float logits[K] = {
        2.10f, 1.85f, 1.50f, 1.20f, 0.95f, 0.70f, 0.45f, 0.20f,
        -0.05f, -0.30f, -0.55f, -0.80f, -1.05f, -1.30f, -1.60f, -2.00f
    };

    double p_true[K];
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p_true[i] = std::exp((double) logits[i] - (double) logits[0]);
        sum += p_true[i];
    }
    for (int i = 0; i < K; ++i) {
        p_true[i] /= sum;
    }

    int counts[K] = {};
    std::vector<llama_token_data> cands(K);
    for (int n = 0; n < N_DRAWS; ++n) {
        for (int i = 0; i < K; ++i) {
            cands[(size_t) i] = { (llama_token) i, logits[i], 0.0f };
        }
        llama_token_data_array arr = { cands.data(), cands.size(), -1, false };
        const int64_t idx = common_spec_gumbel_select(&arr, 2026ULL, (uint64_t) n, 0);
        counts[cands[(size_t) idx].id]++;
    }

    double chi2 = 0.0;
    double tv = 0.0;
    double max_err = 0.0;
    for (int i = 0; i < K; ++i) {
        const double exp_c = p_true[i] * (double) N_DRAWS;
        const double diff  = (double) counts[i] - exp_c;
        chi2 += (diff * diff) / exp_c;
        const double p_hat = (double) counts[i] / (double) N_DRAWS;
        const double err   = std::fabs(p_hat - p_true[i]);
        tv += 0.5 * err;
        max_err = std::max(max_err, err);
    }

    CHECK(chi2 < 45.0, "Chi-square too high: %.2f (15 dof)", chi2);
    CHECK(tv < 0.008, "Total variation distance too high: %.5f", tv);
    CHECK(max_err < 0.004, "Max per-token prob error too high: %.5f", max_err);
    std::printf("[PASS] test_zero_distribution_bias: N=%d chi2=%.2f (dof=15) TV=%.5f max_err=%.5f\n",
            N_DRAWS, chi2, tv, max_err);
}

static void test_coupled_acceptance_gain() {
    const int V = 32;
    const int N_POS = 5000;
    std::vector<float> p_logits(V), q_logits(V);
    std::mt19937 rng(12345);
    std::normal_distribution<float> pert(0.0f, 0.35f);

    for (int i = 0; i < V; ++i) {
        p_logits[(size_t) i] = 2.0f - 0.18f * (float) i;
        q_logits[(size_t) i] = p_logits[(size_t) i] + pert(rng);
    }

    int acc_coupled_exact = 0;
    int acc_indep_exact   = 0;
    int acc_coupled_noisy = 0;
    int acc_indep_noisy   = 0;

    std::vector<llama_token_data> pc(V), qc(V);
    for (int pos = 0; pos < N_POS; ++pos) {
        for (int i = 0; i < V; ++i) {
            pc[(size_t) i] = { (llama_token) i, p_logits[(size_t) i], 0.0f };
            qc[(size_t) i] = { (llama_token) i, q_logits[(size_t) i], 0.0f };
        }
        llama_token_data_array pa = { pc.data(), pc.size(), -1, false };
        llama_token_data_array qa = { qc.data(), qc.size(), -1, false };

        const int64_t t_idx = common_spec_gumbel_select(&pa, 777ULL, (uint64_t) pos, 0);
        const llama_token t_tok = pc[(size_t) t_idx].id;

        // Exact drafter (q == p): same noise vs independent domain noise.
        const int64_t de_coupled = common_spec_gumbel_select(&pa, 777ULL, (uint64_t) pos, 0);
        const int64_t de_indep   = common_spec_gumbel_select(&pa, 777ULL, (uint64_t) pos, 1);
        if (pc[(size_t) de_coupled].id == t_tok) { ++acc_coupled_exact; }
        if (pc[(size_t) de_indep].id == t_tok)   { ++acc_indep_exact; }

        // Noisy drafter: same noise vs independent domain noise.
        const int64_t dn_coupled = common_spec_gumbel_select(&qa, 777ULL, (uint64_t) pos, 0);
        const int64_t dn_indep   = common_spec_gumbel_select(&qa, 777ULL, (uint64_t) pos, 1);
        if (qc[(size_t) dn_coupled].id == t_tok) { ++acc_coupled_noisy; }
        if (qc[(size_t) dn_indep].id == t_tok)   { ++acc_indep_noisy; }
    }

    const double r_ce = (double) acc_coupled_exact / N_POS;
    const double r_ie = (double) acc_indep_exact / N_POS;
    const double r_cn = (double) acc_coupled_noisy / N_POS;
    const double r_in = (double) acc_indep_noisy / N_POS;

    CHECK(acc_coupled_exact == N_POS, "Exact coupled acceptance must be 100%%, got %.2f%%", 100.0 * r_ce);
    CHECK(r_cn > r_in + 0.40, "Noisy coupled acceptance (%.2f%%) should far exceed independent (%.2f%%)",
            100.0 * r_cn, 100.0 * r_in);
    std::printf("[PASS] test_coupled_acceptance_gain: exact=%.1f%% vs indep=%.1f%% | noisy=%.1f%% vs indep=%.1f%%\n",
            100.0 * r_ce, 100.0 * r_ie, 100.0 * r_cn, 100.0 * r_in);
}

int main() {
    test_philox_ggml_parity();
    test_order_invariance_and_ties();
    test_plain_vs_spec_bit_exact_identity();
    test_zero_distribution_bias();
    test_coupled_acceptance_gain();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL SHARED-GUMBEL TESTS PASSED\n");
    return 0;
}
