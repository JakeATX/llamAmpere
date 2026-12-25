#undef NDEBUG

#include "arch-defaults.h"
#include "common.h"
#include "ggml-mtp-draft-ahead.h"
#include "gguf.h"
#include "sampling.h"
#include "spec-defaults.h"
#include "speculative.h"
#include "speculative-chain.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

struct scoped_env {
    std::string key;
    bool        had_old = false;
    std::string old_val;

    explicit scoped_env(const char * k) : key(k) {
        const char * v = std::getenv(k);
        if (v != nullptr) {
            had_old = true;
            old_val = v;
        }
    }
    ~scoped_env() {
        set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
};

// (a) Pre-MTP suffix lookup: match >= 4 (short cap 4), match >= 6 (full T=8 / 7 drafts),
//     deep context >= 32K NOT gated at cold_min=16, periodic repeat, and bad-bucket backoff.
static void test_pre_mtp_lookup() {
    common_spec_chain_config cfg;
    cfg.enabled          = true;
    cfg.max_total_drafts = 7;
    cfg.pre_min_match    = 4;
    cfg.pre_full_match   = 6;
    cfg.short_match_cap  = 4;

    common_spec_hybrid_ngram_index idx;
    common_spec_chain_controller   ctrl;

    // Seed steady MTP throughput baseline (e.g. 2.2 tok / 18 ms = 0.122 tok/ms)
    // and verify timings T=1..8 (10 ms base + 1.5 ms/row -> T=8 is 20.5 ms).
    for (int r = 0; r < 6; ++r) {
        ctrl.note_mtp_draft(2, 4096);
        ctrl.on_accept(1, 2);
        ctrl.observe_timing(3, 13.0, 2.0);
    }
    for (int t = 1; t <= 8; ++t) {
        for (int r = 0; r < 4; ++r) {
            ctrl.observe_timing(t, 10.0 + 1.5 * (double) (t - 1), -1.0);
        }
    }

    // 1. Short 4-token suffix match -> capped at short_match_cap (4 drafts), even at 40K context depth!
    llama_tokens hist(40000);
    for (size_t i = 0; i < hist.size(); ++i) {
        hist[i] = (llama_token) (10000 + (i * 131 + 7) % 50000);
    }
    // Plant an exact 4-token pattern at offset 12000 with known continuation [501..507]
    const int32_t src_pos = 12000;
    const llama_token pat4[4] = { 42, 43, 44, 45 };
    for (int i = 0; i < 4; ++i) {
        hist[src_pos + i] = pat4[i];
    }
    for (int i = 0; i < 7; ++i) {
        hist[src_pos + 4 + i] = (llama_token) (501 + i);
    }
    // End of 40K history has pat4[0..2], and id_last = pat4[3]
    hist[hist.size() - 3] = pat4[0];
    hist[hist.size() - 2] = pat4[1];
    hist[hist.size() - 1] = pat4[2];
    const llama_token id_last_4 = pat4[3];

    llama_tokens span4 = ctrl.try_pre_lookup(cfg, idx, hist.data(), (int32_t) hist.size(), id_last_4, 7);
    assert(!span4.empty());
    assert((int32_t) span4.size() <= 4); // 4-token match must stay <= short_match_cap (4)
    for (size_t i = 0; i < span4.size(); ++i) {
        assert(span4[i] == (llama_token) (501 + i));
    }
    assert(ctrl.active_kind == COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP);
    ctrl.on_accept((int32_t) span4.size(), (int32_t) span4.size());

    // 2. Strong 6-token suffix match at 40K context -> fills full T=8 (7 drafts)!
    const int32_t src_pos6 = 25000;
    const llama_token pat6[6] = { 61, 62, 63, 64, 65, 66 };
    for (int i = 0; i < 6; ++i) {
        hist[src_pos6 + i] = pat6[i];
    }
    for (int i = 0; i < 7; ++i) {
        hist[src_pos6 + 6 + i] = (llama_token) (701 + i);
    }
    for (int i = 0; i < 5; ++i) {
        hist[hist.size() - 5 + i] = pat6[i];
    }
    const llama_token id_last_6 = pat6[5];
    idx.clear(); // force clean index rebuild after editing hist in-place
    llama_tokens span6 = ctrl.try_pre_lookup(cfg, idx, hist.data(), (int32_t) hist.size(), id_last_6, 7);
    assert(span6.size() >= 5 && span6.size() <= 7); // >= 6-token match lifts past short_match_cap=4
    for (size_t i = 0; i < span6.size(); ++i) {
        assert(span6[i] == (llama_token) (701 + i));
    }
    ctrl.on_accept((int32_t) span6.size(), (int32_t) span6.size());

    // 2b. Strong 12-token suffix match at 40K context -> fills full T=8 (7 drafts)!
    const int32_t src_pos12 = 30000;
    for (int i = 0; i < 12; ++i) {
        hist[src_pos12 + i] = (llama_token) (80 + i);
    }
    for (int i = 0; i < 7; ++i) {
        hist[src_pos12 + 12 + i] = (llama_token) (801 + i);
    }
    for (int i = 0; i < 11; ++i) {
        hist[hist.size() - 11 + i] = (llama_token) (80 + i);
    }
    const llama_token id_last_12 = 91;
    idx.clear();
    llama_tokens span12 = ctrl.try_pre_lookup(cfg, idx, hist.data(), (int32_t) hist.size(), id_last_12, 7);
    assert(span12.size() == 7); // full T=8 verify window!
    for (size_t i = 0; i < 7; ++i) {
        assert(span12[i] == (llama_token) (801 + i));
    }
    ctrl.on_accept(7, 7);

    // 3. Periodic repetition wrap-around (match overlapping its own suffix)
    llama_tokens periodic = { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5 };
    common_spec_hybrid_ngram_index idx_p;
    idx_p.update(periodic.data(), (int32_t) periodic.size());
    const auto mp = common_spec_chain_find_virtual(idx_p, periodic.data(), (int32_t) periodic.size(), 6, nullptr, 0, 4);
    assert(mp.next_idx >= 0 && mp.match_len >= 6 && mp.period == 6);
    const llama_tokens ext_p = common_spec_chain_extract_span(mp, periodic.data(), (int32_t) periodic.size(), 6, nullptr, 0, 7);
    assert(ext_p == (llama_tokens{ 1, 2, 3, 4, 5, 6, 1 }));

    // 4. Poor acceptance on 4-token bucket drives its rate below MTP throughput -> stops displacing MTP
    for (int r = 0; r < 12; ++r) {
        ctrl.active_kind      = COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP;
        ctrl.active_pre_k     = 4;
        ctrl.active_match_len = 4;
        ctrl.active_ctx_len   = 4096;
        ctrl.on_accept(0, 4);
    }
    assert(ctrl.est_lookup_rate(4) < 0.35);
    assert(ctrl.choose_pre_lookup_len(cfg, 7, 4, 4096) == 0);

    printf("  test_pre_mtp_lookup OK\n");
}

// (b) MTP-only path: no suffix match -> falls through cleanly to MTP and updates MTP stats.
static void test_mtp_only_path() {
    common_spec_chain_config cfg;
    cfg.enabled = true;

    common_spec_hybrid_ngram_index idx;
    common_spec_chain_controller   ctrl;

    llama_tokens hist(200);
    for (size_t i = 0; i < hist.size(); ++i) {
        hist[i] = (llama_token) (1000 + i); // all unique tokens -> zero 4-gram repeats
    }

    const llama_tokens pre = ctrl.try_pre_lookup(cfg, idx, hist.data(), (int32_t) hist.size(), 9999, 7);
    assert(pre.empty());
    assert(ctrl.active_kind == COMMON_SPEC_CHAIN_ROUND_NONE);

    // Neural MTP proposes 3 unique tokens
    const llama_tokens mtp = { 2001, 2002, 2003 };
    ctrl.note_mtp_draft(3, (int32_t) hist.size());
    assert(ctrl.active_kind == COMMON_SPEC_CHAIN_ROUND_MTP_ONLY);

    const llama_tokens tail = ctrl.try_tail_chain(cfg, idx, hist.data(), (int32_t) hist.size(), 9999, mtp.data(), 3, 7);
    assert(tail.empty());
    assert(ctrl.active_kind == COMMON_SPEC_CHAIN_ROUND_MTP_ONLY);

    int32_t out_blk = -1, out_acc = -1;
    const auto kind = ctrl.on_accept(2, 3, &out_blk, &out_acc);
    assert(kind == COMMON_SPEC_CHAIN_ROUND_MTP_ONLY);
    assert(out_blk == 3 && out_acc == 2);

    ctrl.observe_timing(4, 14.5, 2.4);
    assert(ctrl.n_mtp_rounds == 1);
    assert(ctrl.n_pre_rounds == 0);
    assert(ctrl.n_tail_rounds == 0);
    assert(ctrl.mtp_rounds_ema > 0.0);
    assert(std::fabs(ctrl.est_verify_ms(4) - 14.5) < 1e-6);

    printf("  test_mtp_only_path OK\n");
}

// (c) MTP -> suffix-lookup tail chaining triggering on virtual stream (history ++ id_last ++ mtp_drafts)
//     even when (history ++ id_last) alone had NO match!
static void test_mtp_to_lookup_tail_chaining() {
    common_spec_chain_config cfg;
    cfg.enabled          = true;
    cfg.max_total_drafts = 7;
    cfg.pre_min_match    = 4;
    cfg.pre_full_match   = 6;
    cfg.short_match_cap  = 4;
    cfg.tail_min_match   = 4;

    common_spec_hybrid_ngram_index idx;
    common_spec_chain_controller   ctrl;

    // Fast CPU-split verify curve (10 ms + 1.2 ms/extra row) & healthy MTP acceptance
    for (int t = 1; t <= 8; ++t) {
        for (int r = 0; r < 4; ++r) {
            ctrl.observe_timing(t, 10.0 + 1.2 * (double) (t - 1), -1.0);
        }
    }
    for (int r = 0; r < 10; ++r) {
        ctrl.note_mtp_draft(3, 4096);
        ctrl.on_accept(3, 3);
        ctrl.observe_timing(4, 13.6, 2.0);
    }

    // Build history containing a repeated code snippet:
    //   [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    llama_tokens hist;
    for (int i = 0; i < 64; ++i) {
        hist.push_back(5000 + i);
    }
    for (int i = 0; i < 12; ++i) {
        hist.push_back(100 + i);
    }
    for (int i = 0; i < 64; ++i) {
        hist.push_back(6000 + i);
    }
    // Current token id_last = 100 (only 1 token matches history — NO pre-MTP 4-gram match!)
    const llama_token id_last = 100;

    const llama_tokens pre = ctrl.try_pre_lookup(cfg, idx, hist.data(), (int32_t) hist.size(), id_last, 7);
    assert(pre.empty()); // pre-MTP MUST miss because only [100] matched so far!

    // Neural MTP predicts 3 bridge tokens [101, 102, 103] with sampled distributions q!
    llama_tokens draft = { 101, 102, 103 };
    std::vector<std::vector<llama_token_data>> draft_q = {
        { { 101, 0.0f, 0.85f }, { 999, 0.0f, 0.15f } },
        { { 102, 0.0f, 0.90f }, { 998, 0.0f, 0.10f } },
        { { 103, 0.0f, 0.92f }, { 997, 0.0f, 0.08f } },
    };

    ctrl.note_mtp_draft((int32_t) draft.size(), (int32_t) hist.size());
    // Virtual stream (hist ++ 100 ++ [101, 102, 103]) now matches 4-gram [100, 101, 102, 103]!
    const llama_tokens tail = ctrl.try_tail_chain(
            cfg, idx, hist.data(), (int32_t) hist.size(), id_last,
            draft.data(), (int32_t) draft.size(), 7);
    assert(!tail.empty() && tail.size() <= 4); // triggers on 4-gram virtual match, cost-bounded
    for (size_t i = 0; i < tail.size(); ++i) {
        assert(tail[i] == (llama_token) (104 + i));
    }
    assert(ctrl.active_kind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL);

    const size_t expected_total = 3 + tail.size();
    common_spec_chain_append_tail(draft, &draft_q, tail);
    assert(draft.size() == expected_total);
    assert(draft_q.size() == expected_total);
    assert(!draft_q[0].empty() && !draft_q[1].empty() && !draft_q[2].empty());
    for (size_t i = 3; i < expected_total; ++i) {
        assert(draft_q[i].empty());
    }

    // Split feedback Case 1: MTP block missed at pos 1 (tail never reached -> lookup bucket untouched!)
    const double lk_fail_before = ctrl.lk_fail[0];
    const uint64_t tail_reached_before = ctrl.n_tail_reached;
    int32_t out_blk = -1, out_acc = -1;
    auto kind = ctrl.on_accept(1, (int32_t) expected_total, &out_blk, &out_acc);
    assert(kind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL);
    assert(out_blk == 3 && out_acc == 1);
    assert(ctrl.n_tail_reached == tail_reached_before);
    assert(std::fabs(ctrl.lk_fail[0] - lk_fail_before) < 1e-12);

    // Split feedback Case 2: strong 12-token virtual match (2 MTP + 5 lookup tail = 7 drafts -> T=8!)
    // Plant a 17-token block [200..216] earlier in hist, end hist with [200..208], id_last=209, MTP=[210,211] -> 12-tok virtual match!
    for (int i = 0; i < 17; ++i) {
        hist.push_back(200 + i);
    }
    for (int i = 0; i < 32; ++i) {
        hist.push_back(7000 + i);
    }
    for (int i = 0; i < 9; ++i) {
        hist.push_back(200 + i);
    }
    const llama_token id_last2 = 209;
    idx.update(hist.data(), (int32_t) hist.size());
    llama_tokens draft2 = { 210, 211 };
    ctrl.note_mtp_draft(2, (int32_t) hist.size());
    const llama_tokens tail2 = ctrl.try_tail_chain(
            cfg, idx, hist.data(), (int32_t) hist.size(), id_last2,
            draft2.data(), 2, 7);
    assert(tail2.size() == 5); // 2 MTP + 5 lookup tail = 7 drafts (full T=8 verify window!)
    assert(tail2 == (llama_tokens{ 212, 213, 214, 215, 216 }));

    kind = ctrl.on_accept(6, 7, &out_blk, &out_acc);
    assert(kind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL);
    assert(out_blk == 2 && out_acc == 2); // MTP adaptive ctrl sees only its own block (2/2)!
    assert(ctrl.n_tail_reached == tail_reached_before + 1);
    assert(ctrl.n_tail_acc == 4);
    assert(ctrl.max_total_draft == 7);

    printf("  test_mtp_to_lookup_tail_chaining OK\n");
}

// (d) Exact rejection-sampling distribution invariance (zero bias!) on chained T=8 drafts
//     (MTP sampled q rows + empty point-mass lookup tail rows), plus GPU draft-ahead exact parity.
static void test_exact_rejection_sampling_invariance() {
    constexpr int V = 6; // small vocabulary so every token gets ~30K+ samples in 200K trials
    constexpr int N_TRIALS = 200000;

    // Distinct non-trivial target distributions p[pos][tok] for positions 0..7
    const float p_tab[8][V] = {
        { 0.42f, 0.25f, 0.14f, 0.10f, 0.06f, 0.03f }, // pos 0 (MTP)
        { 0.10f, 0.45f, 0.20f, 0.12f, 0.08f, 0.05f }, // pos 1 (MTP)
        { 0.05f, 0.15f, 0.48f, 0.17f, 0.10f, 0.05f }, // pos 2 (chained lookup tail 0 - empty q)
        { 0.35f, 0.25f, 0.15f, 0.12f, 0.08f, 0.05f }, // pos 3 (chained lookup tail 1 - empty q)
        { 0.20f, 0.20f, 0.20f, 0.20f, 0.10f, 0.10f }, // pos 4 (chained lookup tail 2 - empty q)
        { 0.50f, 0.20f, 0.10f, 0.10f, 0.05f, 0.05f }, // pos 5 (chained lookup tail 3 - empty q)
        { 0.15f, 0.15f, 0.30f, 0.20f, 0.10f, 0.10f }, // pos 6 (chained lookup tail 4 - empty q)
        { 0.25f, 0.25f, 0.15f, 0.15f, 0.10f, 0.10f }, // pos 7 (bonus row)
    };
    // Intentionally mismatched draft distributions q for MTP positions 0 and 1
    const float q_tab[2][V] = {
        { 0.20f, 0.40f, 0.05f, 0.20f, 0.10f, 0.05f },
        { 0.30f, 0.25f, 0.30f, 0.05f, 0.05f, 0.05f },
    };

    std::vector<std::vector<llama_token_data>> p_rows(8, std::vector<llama_token_data>(V));
    for (int r = 0; r < 8; ++r) {
        for (int v = 0; v < V; ++v) {
            p_rows[r][v] = { (llama_token) v, 0.0f, p_tab[r][v] };
        }
    }

    std::vector<llama_token_data> q0(V), q1(V);
    for (int v = 0; v < V; ++v) {
        q0[v] = { (llama_token) v, 0.0f, q_tab[0][v] };
        q1[v] = { (llama_token) v, 0.0f, q_tab[1][v] };
    }

    // Fixed adversarial lookup tail tokens (mix of high-p and low-p tokens)
    const llama_tokens tail_toks = { 2, 0, 4, 1, 5 };

    std::mt19937 rng_draw(20261225);
    std::mt19937 rng_pq(987654321);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    auto sample_cat = [&](const float * probs) -> llama_token {
        double u = uni(rng_draw);
        for (int v = 0; v < V - 1; ++v) {
            u -= (double) probs[v];
            if (u <= 0.0) {
                return (llama_token) v;
            }
        }
        return (llama_token) (V - 1);
    };

    uint64_t counts[4][V] = {};
    uint64_t reached[4]   = {};

    common_sampler_mb_params mb_exact;
    common_sampler_pq_stats  pq_stats;

    for (int trial = 0; trial < N_TRIALS; ++trial) {
        // Draw MTP block from q0, q1; chain lookup tail with empty q rows
        llama_tokens draft = { sample_cat(q_tab[0]), sample_cat(q_tab[1]) };
        std::vector<std::vector<llama_token_data>> draft_q = { q0, q1 };
        common_spec_chain_append_tail(draft, &draft_q, tail_toks);
        assert(draft.size() == 7 && draft_q.size() == 7);

        // Draw target samples x_r ~ p_r for all 8 verify rows
        std::vector<common_sampler_dev_accept_row> rows(8);
        for (int r = 0; r < 8; ++r) {
            rows[r].x     = sample_cat(p_tab[r]);
            rows[r].p     = { p_rows[r].data(), (size_t) V, 0, true };
            rows[r].cpu_p = true;
            rows[r].top1  = p_tab[r][0];
        }

        const auto res = common_sampler_dev_accept_batch_pq(
                rows, draft, draft_q, rng_pq, /*spec_lossy=*/false, mb_exact, pq_stats,
                /*vocab=*/nullptr, /*replay=*/false, /*record_pq_trace=*/false);

        assert(!res.tokens.empty() && res.tokens.size() <= 8);
        for (size_t pos = 0; pos < res.tokens.size() && pos < 4; ++pos) {
            const llama_token tok = res.tokens[pos];
            assert(tok >= 0 && tok < V);
            counts[pos][tok]++;
            reached[pos]++;
        }
    }

    // Verify exact target distribution invariance at MTP positions (0, 1) AND chained lookup tail positions (2, 3)!
    assert(reached[0] == (uint64_t) N_TRIALS);
    assert(reached[1] > 50000);
    assert(reached[2] > 20000);
    assert(reached[3] > 8000);
    for (int pos = 0; pos < 4; ++pos) {
        for (int v = 0; v < V; ++v) {
            const double p_true = (double) p_tab[pos][v];
            const double p_emp  = (double) counts[pos][v] / (double) reached[pos];
            const double se     = std::sqrt(p_true * (1.0 - p_true) / (double) reached[pos]);
            const double tol    = 5.5 * se + 1e-4;
            if (std::fabs(p_emp - p_true) > tol) {
                fprintf(stderr, "FAIL distribution bias at pos=%d tok=%d: p_true=%.5f p_emp=%.5f diff=%.5f tol=%.5f (n=%llu)\n",
                        pos, v, p_true, p_emp, std::fabs(p_emp - p_true), tol, (unsigned long long) reached[pos]);
                assert(false);
            }
        }
    }

    // Also verify exact bit-parity between host common_sampler_dev_accept_batch_pq and
    // device ggml_mtp_ahead_compute_accept_pq on chained T=8 batches (2 MTP q rows + 5 empty tail rows).
    for (int trial = 0; trial < 1000; ++trial) {
        llama_tokens draft = { sample_cat(q_tab[0]), sample_cat(q_tab[1]) };
        std::vector<std::vector<llama_token_data>> draft_q = { q0, q1 };
        common_spec_chain_append_tail(draft, &draft_q, tail_toks);

        std::vector<common_sampler_dev_accept_row> rows(8);
        int32_t verify_ids[8];
        float   p_probs_flat[8 * V];
        int32_t p_cands_flat[8 * V];
        for (int r = 0; r < 8; ++r) {
            verify_ids[r] = sample_cat(p_tab[r]);
            rows[r].x     = verify_ids[r];
            rows[r].p     = { p_rows[r].data(), (size_t) V, 0, true };
            rows[r].cpu_p = true;
            for (int v = 0; v < V; ++v) {
                p_probs_flat[r * V + v] = p_tab[r][v];
                p_cands_flat[r * V + v] = v;
            }
        }

        // Peek sequential uniform draws from a copy of rng_pq
        std::mt19937 rng_peek = rng_pq;
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double u_draws[8];
        for (int j = 0; j < 8; ++j) {
            u_draws[j] = udist(rng_peek);
        }

        int32_t q_len[GGML_MTP_AHEAD_MAX_DRAFT] = {};
        int32_t q_ids_flat[GGML_MTP_AHEAD_MAX_DRAFT * GGML_MTP_AHEAD_PQ_MAX_Q] = {};
        float   q_probs_flat[GGML_MTP_AHEAD_MAX_DRAFT * GGML_MTP_AHEAD_PQ_MAX_Q] = {};
        for (int j = 0; j < 7; ++j) {
            q_len[j] = (int32_t) draft_q[j].size();
            for (size_t k = 0; k < draft_q[j].size(); ++k) {
                q_ids_flat[j * GGML_MTP_AHEAD_PQ_MAX_Q + k]   = draft_q[j][k].id;
                q_probs_flat[j * GGML_MTP_AHEAD_PQ_MAX_Q + k] = draft_q[j][k].p;
            }
        }

        int32_t dev_acc = -1, dev_anchor = -1;
        const bool ok = ggml_mtp_ahead_compute_accept_pq(
                verify_ids, p_probs_flat, p_cands_flat, V,
                draft.data(), q_len, q_ids_flat, q_probs_flat, u_draws,
                7, V, dev_acc, dev_anchor);
        assert(ok);

        const auto host_res = common_sampler_dev_accept_batch_pq(
                rows, draft, draft_q, rng_pq, /*spec_lossy=*/false, mb_exact, pq_stats,
                /*vocab=*/nullptr, /*replay=*/false, /*record_pq_trace=*/false);
        const int32_t host_acc    = (int32_t) host_res.tokens.size() - 1;
        const int32_t host_anchor = host_res.tokens.back();
        assert(dev_acc == host_acc);
        assert(dev_anchor == host_anchor);
    }

    printf("  test_exact_rejection_sampling_invariance OK (reached: p0=%llu p1=%llu tail0=%llu tail1=%llu)\n",
           (unsigned long long) reached[0], (unsigned long long) reached[1],
           (unsigned long long) reached[2], (unsigned long long) reached[3]);
}

// (e) Online cost-aware draft depth controller: shrinks cap on low-acceptance prose & 100K deep ctx,
//     ramps to T=8 (7 drafts) on high-acceptance code streams, isolates context bands, clamps outliers.
static void test_cost_aware_cap_shrink_and_burst_ramp() {
    common_spec_chain_config cfg;
    cfg.enabled          = true;
    cfg.cost_ctrl        = true;
    cfg.max_total_drafts = 7;

    // Scenario 1: Low-acceptance prose at 100K context with steep per-row verify cost
    {
        common_spec_chain_controller ctrl;
        const int32_t ctx_100k = 100000;
        // Teach 100K verify curve: T=1 -> 12 ms, +3.5 ms per extra verify row; draft step = 1.4 ms
        for (int t = 1; t <= 8; ++t) {
            for (int r = 0; r < 5; ++r) {
                ctrl.note_mtp_draft(std::max(1, t - 1), ctx_100k);
                // Low acceptance: mostly 0 or 1 accepted out of drafted tokens
                const int32_t acc = (r % 3 == 0) ? 1 : 0;
                ctrl.on_accept(acc, std::max(1, t - 1));
                ctrl.observe_timing(t, 12.0 + 3.5 * (double) (t - 1), 1.4 * (double) std::max(1, t - 1));
            }
        }
        // Inject a huge stall outlier (500 ms) and confirm it does not corrupt verify_ms(2)
        const double before_v2 = ctrl.est_verify_ms(2);
        ctrl.observe_timing(2, 500.0, -1.0);
        assert(ctrl.est_verify_ms(2) < before_v2 * 1.15);

        const int32_t cap_prose = ctrl.plan_mtp_cap(cfg, 7, 1, ctx_100k);
        assert(cap_prose <= 2); // Must shrink aggressively on low-acceptance 100K prose!
        assert(ctrl.n_cost_shrinks > 0);
    }

    // Scenario 2: High-acceptance structured code at 4K context with fast verify cost
    {
        common_spec_chain_controller ctrl;
        const int32_t ctx_4k = 4096;
        // Teach 4K verify curve: T=1 -> 10 ms, +1.0 ms per extra verify row; draft step = 0.5 ms
        for (int r = 0; r < 40; ++r) {
            const int32_t k = 1 + (r % 7);
            ctrl.note_mtp_draft(k, ctx_4k);
            // ~95% per-position acceptance: full accept on 19/20 rounds
            const int32_t acc = (r % 20 == 0) ? std::max(0, k - 1) : k;
            ctrl.on_accept(acc, k);
            ctrl.observe_timing(k + 1, 10.0 + 1.0 * (double) k, 0.5 * (double) k);
        }
        const int32_t cap_code = ctrl.plan_mtp_cap(cfg, 7, 1, ctx_4k);
        assert(cap_code >= 6); // Ramps aggressively into T=7..8 on high-acceptance code!

        // Switching to 100K band with steep verify cost must shrink cap without corrupting 4K band
        const int32_t ctx_100k = 100000;
        ctrl.set_context(ctx_100k);
        for (int t = 1; t <= 8; ++t) {
            for (int r = 0; r < 6; ++r) {
                ctrl.observe_timing(t, 12.0 + 8.0 * (double) (t - 1), -1.0);
            }
        }
        const int32_t cap_100k = ctrl.plan_mtp_cap(cfg, 7, 1, ctx_100k);
        const int32_t cap_4k_after = ctrl.plan_mtp_cap(cfg, 7, 1, ctx_4k);
        assert(cap_100k < cap_4k_after);
        assert(cap_4k_after >= 6);
    }

    printf("  test_cost_aware_cap_shrink_and_burst_ramp OK\n");
}

// (f) Kill switches (LLAMA_SPEC_MTP_LOOKUP_CHAIN=0, LLAMA_DEFAULTS=legacy) & nemochonk T=8 defaults.
static void test_kill_switches_and_nemochonk_defaults() {
    scoped_env save_chain("LLAMA_SPEC_MTP_LOOKUP_CHAIN");
    scoped_env save_legacy("LLAMA_DEFAULTS");
    scoped_env save_wide("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE");
    scoped_env save_prior("LLAMA_MOE_CACHE_PRIOR_BONUS");
    scoped_env save_cs("GGML_MOE_CPU_SPLIT");

    // 1. Default nemochonk family default -> n_max = 7 (T=8 verify window), n_min_adaptive = 2
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
    {
        common_params_speculative sp;
        const auto * row = common_speculative_apply_family_default(sp, "nemochonk", 1);
        assert(row != nullptr);
        assert(sp.draft.n_max == 7);
        assert(sp.draft.n_min_adaptive == 2);
        assert(sp.need_n_rs_seq() == 7); // fits 2x8 GDP tapefold with 0 extra VRAM
    }

    // 2. Kill switch LLAMA_SPEC_MTP_LOOKUP_CHAIN=0 -> reverts to n_max = 3 and chain disabled
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", "0");
    set_env_var("LLAMA_DEFAULTS", nullptr);
    {
        assert(!common_spec_chain_config::default_enabled_for_arch("nemochonk"));
        assert(!common_spec_chain_config::from_env(/*default_on=*/true).enabled);
        common_params_speculative sp;
        const auto * row = common_speculative_apply_family_default(sp, "nemochonk", 1);
        assert(row != nullptr);
        assert(sp.draft.n_max == 3);
        assert(sp.draft.n_min_adaptive == 2);
    }

    // 3. Kill switch LLAMA_DEFAULTS=legacy -> reverts to n_max = 3 and chain disabled
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", "legacy");
    {
        assert(!common_spec_chain_config::default_enabled_for_arch("nemochonk"));
        assert(!common_spec_chain_config::from_env(/*default_on=*/true).enabled);
        common_params_speculative sp;
        const auto * row = common_speculative_apply_family_default(sp, "nemochonk", 1);
        assert(row != nullptr);
        assert(sp.draft.n_max == 3);
    }

    // 4. Non-nemochonk family (qwen35) untouched (stays n_max = 4)
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
    {
        common_params_speculative sp;
        const auto * row = common_speculative_apply_family_default(sp, "qwen35", 1);
        assert(row != nullptr);
        assert(sp.draft.n_max == 4);
    }

    // 5. arch-defaults sets LLAMA_SPEC_MTP_LOOKUP_CHAIN=1 for single-slot nemochonk,
    //    respects user override =0, np=2, and LLAMA_DEFAULTS=legacy.
    const std::string tmp_gguf = (std::filesystem::temp_directory_path() / "test_spec_chain_nemochonk.gguf").string();
    {
        gguf_context * gctx = gguf_init_empty();
        assert(gctx != nullptr);
        gguf_set_val_str(gctx, "general.architecture", "nemochonk");
        assert(gguf_write_to_file(gctx, tmp_gguf.c_str(), true));
        gguf_free(gctx);
    }

    common_params p;
    p.model.path = tmp_gguf;
    p.n_parallel = 1;

    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN") != nullptr &&
           std::strcmp(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN"), "1") == 0);

    // np=2 leaves unset
    p.n_parallel = 2;
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN") == nullptr);

    // User kill switch =0 preserved
    p.n_parallel = 1;
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", "0");
    set_env_var("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(std::strcmp(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN"), "0") == 0);

    // LLAMA_DEFAULTS=legacy leaves unset
    set_env_var("LLAMA_SPEC_MTP_LOOKUP_CHAIN", nullptr);
    set_env_var("LLAMA_DEFAULTS", "legacy");
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN") == nullptr);

    common_arch_defaults_rearm();
    std::remove(tmp_gguf.c_str());

    printf("  test_kill_switches_and_nemochonk_defaults OK\n");
}

int main() {
    printf("test-spec-chain: running...\n");
    test_pre_mtp_lookup();
    test_mtp_only_path();
    test_mtp_to_lookup_tail_chaining();
    test_exact_rejection_sampling_invariance();
    test_cost_aware_cap_shrink_and_burst_ramp();
    test_kill_switches_and_nemochonk_defaults();
    printf("test-spec-chain: ALL TESTS PASSED\n");
    return 0;
}
