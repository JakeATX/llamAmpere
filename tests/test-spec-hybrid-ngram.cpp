#undef NDEBUG

#include "arch-defaults.h"
#include "common.h"
#include "gguf.h"
#include "speculative.h"
#include "speculative-hybrid-ngram.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

typedef std::vector<llama_token> toks;

// Brute-force reference over the newest MAX_CHAIN occurrences of the 4-gram ending at id_last.
static common_spec_hybrid_ngram_match ref_find_4gram(
        const toks & hist, llama_token id_last, int32_t min_len, int32_t scan_max = 0) {
    const int32_t n = (int32_t) hist.size();
    common_spec_hybrid_ngram_match best;
    if (n < 3) {
        return best;
    }
    const int32_t req = std::max<int32_t>(4, min_len);
    const int32_t p_lo = std::max<int32_t>(3, scan_max > 0 ? n - scan_max : 3);
    const llama_token t0 = hist[n - 3];
    const llama_token t1 = hist[n - 2];
    const llama_token t2 = hist[n - 1];
    const llama_token t3 = id_last;

    for (int32_t p = n - 1; p >= p_lo; --p) {
        if (hist[p] == t3 && hist[p - 1] == t2 && hist[p - 2] == t1 && hist[p - 3] == t0) {
            int32_t len = 4;
            while (len < common_spec_hybrid_ngram_index::MAX_LEN &&
                    p - len >= 0 && n - len >= 0 && hist[p - len] == hist[n - len]) {
                ++len;
            }
            if (len > best.len) {
                best.next = p + 1;
                best.len  = len;
                if (best.len >= common_spec_hybrid_ngram_index::MAX_LEN) {
                    break;
                }
            }
        }
    }
    return best.len >= req ? best : common_spec_hybrid_ngram_match{};
}

static void test_index_correctness_and_edge_cases(void) {
    common_spec_hybrid_ngram_index idx;
    std::mt19937 rng(4242);

    // Random histories where 4-gram bucket chains stay small (exact agreement with brute-force)
    for (int it = 0; it < 1500; ++it) {
        const int n = 4 + (int) (rng() % 180);
        toks h((size_t) n);
        const int vocab = (it % 3 == 0) ? 16 : 64;
        for (auto & t : h) {
            t = (llama_token) (rng() % vocab);
        }
        // Plant an exact 4-gram or 10-gram repeat at a random earlier offset
        if (n > 30 && (it % 2 == 0)) {
            const int src = (int) (rng() % (n - 20));
            const int mlen = (it % 4 == 0) ? 4 : 10;
            for (int k = 0; k < mlen; ++k) {
                h[(size_t) (n - mlen + k)] = h[(size_t) (src + k)];
            }
        }
        const llama_token id_last = h.back();
        h.pop_back();

        idx.clear();
        // Incremental update in two steps to test partial indexing
        const int mid = (int) h.size() / 2;
        idx.update(h.data(), mid);
        idx.update(h.data(), (int32_t) h.size());

        const int32_t min_len = (it % 2 == 0) ? 4 : 6;
        const int32_t scan_max = (it % 5 == 0) ? 64 : 0;
        const auto got = idx.find(h.data(), (int32_t) h.size(), id_last, min_len, scan_max);
        const auto ref = ref_find_4gram(h, id_last, min_len, scan_max);

        // If ref found a match, our index must find a valid match (identical when chain <= MAX_CHAIN)
        if (got.next >= 0) {
            assert(got.len >= min_len);
            assert(got.next >= 4 && got.next <= (int32_t) h.size());
            const int32_t p = got.next - 1;
            assert(h[(size_t) p] == id_last);
            for (int32_t k = 1; k < got.len; ++k) {
                assert(h[(size_t) (p - k)] == h[(size_t) ((int32_t) h.size() - k)]);
            }
        }
        if (vocab >= 64) {
            assert(got.next == ref.next && got.len == ref.len);
        }
    }

    // Tie-breaking: newest occurrence wins when match lengths are equal, longer match beats shorter
    {
        // Two 4-gram occurrences of {10, 11, 12, 13}: earlier followed by 100, newer followed by 200
        toks h = { 1, 2, 10, 11, 12, 13, 100, 9, 8, 10, 11, 12, 13, 200, 7, 10, 11, 12 };
        idx.clear();
        idx.update(h.data(), (int32_t) h.size());
        auto m = idx.find(h.data(), (int32_t) h.size(), 13, 4);
        assert(m.next == 13 && h[(size_t) m.next] == 200 && m.len == 4);

        // Now make the earlier occurrence a 6-gram match {1, 2, 10, 11, 12, 13}
        toks h2 = { 1, 2, 10, 11, 12, 13, 100, 9, 8, 10, 11, 12, 13, 200, 1, 2, 10, 11, 12 };
        idx.clear();
        idx.update(h2.data(), (int32_t) h2.size());
        auto m2 = idx.find(h2.data(), (int32_t) h2.size(), 13, 4);
        assert(m2.next == 6 && h2[(size_t) m2.next] == 100 && m2.len == 6);
    }

    // Periodic self-overlapping continuation (virtual stream hist ++ id_last ++ span)
    {
        common_spec_hybrid_ngram_params cfg;
        cfg.enabled  = true;
        cfg.cold_min = 4;
        cfg.hot_min  = 4;
        cfg.k_start  = 8;
        cfg.k_max    = 32;

        common_spec_hybrid_ngram_state st;
        st.reset();
        toks h = { 1, 2, 3, 4, 1, 2, 3 };
        toks span = st.propose(cfg, h.data(), (int32_t) h.size(), 4, 8, -1);
        assert((span == toks{ 1, 2, 3, 4, 1, 2, 3, 4 }));
    }

    // Context shift (history shrinks) & in-place prefix mutation trigger clean rebuild
    {
        common_spec_hybrid_ngram_params cfg;
        cfg.enabled  = true;
        cfg.cold_min = 4;
        cfg.hot_min  = 4;
        cfg.k_start  = 4;

        common_spec_hybrid_ngram_state st;
        st.reset();
        toks h = { 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30 };
        toks s1 = st.propose(cfg, h.data(), (int32_t) h.size(), 40, 4, -1);
        assert((s1 == toks{ 50, 60, 70, 80 }));

        // Simulate context shift / shorter history with new tokens
        toks h_shift = { 99, 98, 97, 96, 95, 99, 98, 97 };
        toks s2 = st.propose(cfg, h_shift.data(), (int32_t) h_shift.size(), 96, 4, -1);
        assert((s2 == toks{ 95, 99, 98, 97 }));

        // Same length, mutated prefix sentinel
        toks h_mut = { 11, 22, 33, 44, 55, 11, 22, 33 };
        toks s3 = st.propose(cfg, h_mut.data(), (int32_t) h_mut.size(), 44, 4, -1);
        assert((s3 == toks{ 55, 11, 22, 33 }));
    }

    printf("  test_index_correctness_and_edge_cases OK\n");
}

static void test_per_slot_isolation(void) {
    common_spec_hybrid_ngram_params cfg;
    cfg.enabled  = true;
    cfg.cold_min = 4;
    cfg.hot_min  = 4;
    cfg.k_start  = 6;
    cfg.k_max    = 31;

    std::vector<common_spec_hybrid_ngram_state> slots(4);
    for (auto & s : slots) {
        s.reset();
    }

    // Populate 4 distinct slots with completely disjoint secret token sequences
    toks h0 = { 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
    toks h1 = { 200, 201, 202, 203, 204, 205, 206, 207, 208, 209 };
    toks h2 = { 300, 301, 302, 303, 304, 305, 306, 307, 308, 309 };
    toks h3 = { 400, 401, 402, 403, 404, 405, 406, 407, 408, 409 };

    // Index all 4 slots
    assert(slots[0].propose(cfg, h0.data(), (int32_t) h0.size(), 999, 6, -1).empty());
    assert(slots[1].propose(cfg, h1.data(), (int32_t) h1.size(), 999, 6, -1).empty());
    assert(slots[2].propose(cfg, h2.data(), (int32_t) h2.size(), 999, 6, -1).empty());
    assert(slots[3].propose(cfg, h3.data(), (int32_t) h3.size(), 999, 6, -1).empty());

    // Query slot 1 with slot 0's 4-gram: MUST miss (zero cross-user leakage)
    toks h1_q = h1;
    h1_q.insert(h1_q.end(), { 100, 101, 102 });
    assert(slots[1].propose(cfg, h1_q.data(), (int32_t) h1_q.size(), 103, 6, -1).empty());

    // Query slot 0 with its own 4-gram: MUST hit
    toks h0_q = h0;
    h0_q.insert(h0_q.end(), { 100, 101, 102 });
    toks got0 = slots[0].propose(cfg, h0_q.data(), (int32_t) h0_q.size(), 103, 6, -1);
    assert((got0 == toks{ 104, 105, 106, 107, 108, 109 }));
    slots[0].on_draft((int32_t) got0.size());
    slots[0].on_accept(cfg, 6);

    // Resetting slot 0 must NOT affect slots 1..3
    slots[0].reset();
    assert(slots[0].n_rounds == 0 && slots[0].index.n == 0);
    toks h2_q = h2;
    h2_q.insert(h2_q.end(), { 300, 301, 302 });
    toks got2 = slots[2].propose(cfg, h2_q.data(), (int32_t) h2_q.size(), 303, 6, -1);
    assert((got2 == toks{ 304, 305, 306, 307, 308, 309 }));

    printf("  test_per_slot_isolation OK\n");
}

static void test_aimd_cooldown_and_hot_decay(void) {
    common_spec_hybrid_ngram_params cfg;
    cfg.enabled        = true;
    cfg.cold_min       = 6;
    cfg.hot_min        = 4;
    cfg.k_start        = 7;
    cfg.k_max          = 31;
    cfg.k_step         = 8;
    cfg.rs_step_streak = 2;
    cfg.cool_base      = 4;
    cfg.rs_wide        = true;

    common_spec_hybrid_ngram_state st;
    st.reset();

    // Build a prompt with a 64-token unique block
    toks prompt;
    for (int i = 0; i < 64; ++i) {
        prompt.push_back(1000 + i);
    }

    // 1. Cold state: 4-gram alone must NOT trigger when cold_min == 6
    toks h_short = prompt;
    h_short.insert(h_short.end(), { 9999, 1000, 1001, 1002 });
    assert(st.propose(cfg, h_short.data(), (int32_t) h_short.size(), 1003, 31, -1).empty());

    // 2. Cold state: 6-gram triggers immediately at k_start = 7 (non-RS)
    toks h6 = prompt;
    h6.insert(h6.end(), { 9999, 1000, 1001, 1002, 1003, 1004 });
    toks s1 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, -1);
    assert(s1.size() == 7 && s1[0] == 1006);
    st.on_draft(7);
    st.on_accept(cfg, 7); // full accept -> hot=true, k_cur = 15
    assert(st.hot && st.k_cur == 15 && st.streak == 1);

    // 3. Hot state: pure 4-gram now triggers immediately at AIMD width 15!
    toks s2 = st.propose(cfg, h_short.data(), (int32_t) h_short.size(), 1003, 31, -1);
    assert(s2.size() == 15 && s2[0] == 1004);
    st.on_draft(15);
    st.on_accept(cfg, 15); // full accept -> k_cur = 23
    assert(st.k_cur == 23 && st.streak == 2);

    // Next step: 23 -> 31
    toks s3 = st.propose(cfg, h_short.data(), (int32_t) h_short.size(), 1003, 31, -1);
    assert(s3.size() == 23);
    st.on_draft(23);
    st.on_accept(cfg, 23); // full accept -> k_cur = 31
    assert(st.k_cur == 31 && st.streak == 3);

    toks s4 = st.propose(cfg, h_short.data(), (int32_t) h_short.size(), 1003, 31, -1);
    assert(s4.size() == 31);
    st.on_draft(31);
    // Decent partial accept (20/31 >= 50%): drops back to k_start=7, stays hot, ZERO cooldown
    st.on_accept(cfg, 20);
    assert(st.k_cur == 7 && st.streak == 0 && st.hot && st.cool == 0 && st.n_fail == 0);

    // 4. Poor accept (2/7 < 50%): drops hot, enters cooldown = 4
    toks s5 = st.propose(cfg, h_short.data(), (int32_t) h_short.size(), 1003, 31, -1);
    assert(s5.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 2);
    assert(!st.hot && st.cool == 4 && st.n_fail == 1 && st.n_poor == 1);

    // During cooldown: even a 6-gram returns empty for 4 rounds
    for (int i = 0; i < 4; ++i) {
        assert(st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, -1).empty());
    }
    assert(st.cool == 0 && st.n_cooled == 4);

    // Next poor accept doubles cooldown to 8
    toks s6 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, -1);
    assert(s6.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 1);
    assert(st.cool == 8 && st.n_fail == 2);

    // 5. RS target (e.g. Qwen4 GDN with rs_cap = 7 or MTP rs_cap = 3):
    // Requires BOTH rs_step_streak >= 2 AND streak_toks >= rs_wide_min_toks (21) before crossing rs_cap!
    st.reset();
    toks r1 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
    assert(r1.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 7); // streak=1, streak_toks=7 < 21 -> stays at 7 (in-place!)
    assert(st.k_cur == 7 && st.streak == 1 && st.streak_toks == 7);

    toks r2 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
    assert(r2.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 7); // streak=2, streak_toks=14 < 21 -> stays at 7 (in-place!)
    assert(st.k_cur == 7 && st.streak == 2 && st.streak_toks == 14);

    toks r3 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
    assert(r3.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 7); // streak=3, streak_toks=21 >= 21 -> steps up to 15!
    assert(st.k_cur == 15 && st.streak == 3 && st.streak_toks == 21);

    toks r4 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
    assert(r4.size() == 15);
    st.on_draft(15);
    st.on_accept(cfg, 15); // already past rs_cap -> steps up to 23!
    assert(st.k_cur == 23 && st.wide_fail == 0);

    // Wide-RS partial accept (10/23): triggers wide_cool = 8 (stays in-place at <= 7 while wide_cool > 0!)
    toks r5 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
    assert(r5.size() == 23);
    st.on_draft(23);
    st.on_accept(cfg, 10);
    assert(st.k_cur == 7 && st.wide_fail == 1 && st.wide_cool == 8 && st.cool == 4);

    // MTP rs_cap = 4: stays at 4 until streak_toks >= 21 (6 full rounds = 24 toks), then jumps directly to 15
    st.reset();
    for (int r = 0; r < 5; ++r) {
        toks m = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 4);
        assert(m.size() == 4);
        st.on_draft(4);
        st.on_accept(cfg, 4);
        assert(st.k_cur == 4);
    }
    toks m6 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 4);
    assert(m6.size() == 4);
    st.on_draft(4);
    st.on_accept(cfg, 4); // streak_toks = 24 >= 21 -> jumps directly to 15 (amortizing checkpoint save!)
    assert(st.k_cur == 15);

    // Depth-aware RS guard: when rs_cap >= 7 and n_hist > rs_wide_max_ctx_w8, stay strictly in-place (<= 7)
    {
        common_spec_hybrid_ngram_params cfg_d = cfg;
        cfg_d.rs_wide_max_ctx_w8 = 50; // small threshold for unit test (h6 has 70 tokens > 50)
        st.reset();
        for (int r = 0; r < 5; ++r) {
            toks d = st.propose(cfg_d, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
            assert(d.size() == 7);
            st.on_draft(7);
            st.on_accept(cfg_d, 7);
            assert(st.k_cur == 7);
        }
        // Narrow rs_cap = 4 still crosses at deep context (MTP benefits at 100K!)
        st.reset();
        for (int r = 0; r < 6; ++r) {
            toks d = st.propose(cfg_d, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 4);
            assert(d.size() == 4);
            st.on_draft(4);
            st.on_accept(cfg_d, 4);
        }
        assert(st.k_cur == 15);
    }

    // rs_wide_entry = 31: from the in-place width straight to 31, on the same evidence as before
    {
        common_spec_hybrid_ngram_params cfg_e = cfg;
        cfg_e.rs_wide_entry = 31;
        common_spec_hybrid_ngram_state se;
        se.reset();
        for (int r = 0; r < 3; ++r) {
            toks d = se.propose(cfg_e, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
            assert(d.size() == 7);
            se.on_draft(7);
            se.on_accept(cfg_e, 7);
        }
        assert(se.k_cur == 31);
        assert(se.propose(cfg_e, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7).size() == 31);
        assert(se.propose(cfg_e, h6.data(), (int32_t) h6.size(), 1005, 20, /*rs_cap=*/ 7).size() == 20); // the caller's cap holds
    }

    // edit_run = 16: a reject behind 16 copied tokens neither pauses nor drops hot mode; behind fewer it does, as before
    for (const int32_t n_full : { 0, 1, 2 }) {
        common_spec_hybrid_ngram_params cfg_r = cfg;
        cfg_r.edit_run = 16;
        common_spec_hybrid_ngram_state sr;
        sr.reset();
        for (int32_t r = 0; r <= n_full; ++r) {
            toks d = sr.propose(cfg_r, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7);
            assert(d.size() == 7);
            sr.on_draft(7);
            sr.on_accept(cfg_r, r < n_full ? 7 : 2);
        }
        const bool edit = n_full * 7 + 2 >= 16;
        assert(sr.k_cur == 7 && sr.streak_toks == 0);
        assert(sr.cool == (edit ? 0 : 4) && sr.hot == edit && sr.n_fail == (edit ? 0 : 1));
        assert(sr.propose(cfg_r, h6.data(), (int32_t) h6.size(), 1005, 31, /*rs_cap=*/ 7).empty() == !edit);
    }

    // 6. Hot TTL decay: after HOT_TTL_INIT consecutive miss rounds, hot decays to false
    assert(st.hot);
    toks h_miss = prompt;
    h_miss.insert(h_miss.end(), { 8000, 8001, 8002 });
    for (int i = 0; i < common_spec_hybrid_ngram_state::HOT_TTL_INIT; ++i) {
        assert(st.propose(cfg, h_miss.data(), (int32_t) h_miss.size(), 8003 + i, 31, -1).empty());
    }
    assert(!st.hot);

    // 7. Grammar truncation: n_drafted < active_n scores against truncated count
    st.reset();
    toks g1 = st.propose(cfg, h6.data(), (int32_t) h6.size(), 1005, 31, -1);
    assert(g1.size() == 7);
    st.on_draft(7);
    st.on_accept(cfg, 3, /*n_drafted=*/ 3); // all 3 truncated tokens accepted -> full accept, no cooldown
    assert(st.n_full == 1 && st.cool == 0 && st.hot);

    printf("  test_aimd_cooldown_and_hot_decay OK\n");
}

static void test_500k_scaling_and_latency(void) {
    common_spec_hybrid_ngram_params cfg;
    cfg.enabled  = true;
    cfg.cold_min = 4;
    cfg.hot_min  = 4;
    cfg.k_start  = 7;
    cfg.k_max    = 31;

    common_spec_hybrid_ngram_state st;
    st.reset();

    // 500,000-token context (tests 500K+ depth requirement)
    const int32_t N = 500000;
    toks h((size_t) N);
    std::mt19937 rng(20261208);
    for (int32_t i = 0; i < N; ++i) {
        h[(size_t) i] = (llama_token) (rng() % 200000);
    }
    // Plant needles at both early (offset 1000) and mid (offset 123456) positions across 500K context
    // to verify K_BUCKETS=262144 + MAX_HOPS=32 reliably finds early needles despite hash collisions
    for (int k = 0; k < 16; ++k) {
        h[(size_t) (1000 + k)]   = 205000 + k;
        h[(size_t) (123456 + k)] = 210000 + k;
    }

    // Initial index build on 500K tokens
    const auto t0 = std::chrono::steady_clock::now();
    assert(st.propose(cfg, h.data(), (int32_t) h.size(), 249999, 31, -1).empty());
    const auto t1 = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Match the early needle at offset 1000
    h.push_back(205000);
    h.push_back(205001);
    h.push_back(205002);
    toks hit_early = st.propose(cfg, h.data(), (int32_t) h.size(), 205003, 31, -1);
    assert(hit_early.size() == 7 && hit_early[0] == 205004 && hit_early[6] == 205010);

    // Append 3 tokens of the mid needle and time 1,000 incremental lookups
    h.push_back(210000);
    h.push_back(210001);
    h.push_back(210002);
    toks hit = st.propose(cfg, h.data(), (int32_t) h.size(), 210003, 31, -1);
    assert(hit.size() == 7 && hit[0] == 210004 && hit[6] == 210010);

    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) {
        h.push_back(220000 + (i % 50000));
        auto r = st.propose(cfg, h.data(), (int32_t) h.size(), 249998, 31, -1);
        (void) r;
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double per_lookup_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / 1000.0;
    printf("  test_500k_scaling_and_latency OK (500K init=%.2f ms, incremental lookup=%.3f us/round)\n",
            init_ms, per_lookup_us);
    assert(per_lookup_us < 20.0); // generous ceiling even on slow/debug CI; typically < 0.2 us
}

static void test_set_env(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

static void test_deep_context_dflash_cold_min(void) {
    // Isolate from any ambient environment overrides
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN", nullptr);
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_DEEP_COLD_MIN", nullptr);
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_DEEP_CTX", nullptr);
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_HOT_MIN", nullptr);

    // 1. Drafter-type policy: DFlash and built-in MTP default-on and tighten cold_min 8 -> 16 at >=32K;
    //    DSpark is opt-in (default-off) and stays at cold_min 8 when explicitly enabled.
    assert(common_speculative_hybrid_ngram_default_on(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH));
    assert(common_speculative_hybrid_ngram_default_on(COMMON_SPECULATIVE_TYPE_DRAFT_MTP));
    assert(common_speculative_hybrid_ngram_default_on(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE));
    assert(!common_speculative_hybrid_ngram_default_on(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
    assert(!common_speculative_hybrid_ngram_default_on(COMMON_SPECULATIVE_TYPE_NONE));

    {
        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sp.hybrid_ngram = -1;
        assert(common_speculative_hybrid_ngram_max(&sp) == 0);
        sp.hybrid_ngram = 1;
        assert(common_speculative_hybrid_ngram_max(&sp) == 31);
        sp.hybrid_ngram = -1;
        test_set_env("LLAMA_SPEC_HYBRID_NGRAM", "1");
        assert(common_speculative_hybrid_ngram_max(&sp) == 31);
        test_set_env("LLAMA_SPEC_HYBRID_NGRAM", nullptr);
    }

    assert(common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH));
    assert(common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_MTP));
    assert(common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE));
    assert(!common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
    assert(!common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_NONE));

    // Default DFlash/MTP config from_env: cold_min=8 (<32K), deep_cold_min=16 (>=32K), hot_min=4
    const auto cfg_df = common_spec_hybrid_ngram_params::from_env(
            /*cli_setting=*/ 1, /*default_on=*/ true,
            /*deep_cold_16=*/ common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH));
    const auto cfg_mtp = common_spec_hybrid_ngram_params::from_env(
            /*cli_setting=*/ 1, /*default_on=*/ true,
            /*deep_cold_16=*/ common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE));
    for (const auto & cfg_deep : { cfg_df, cfg_mtp }) {
        assert(cfg_deep.enabled);
        assert(cfg_deep.cold_min == 8);
        assert(cfg_deep.deep_cold_ctx == 32768);
        assert(cfg_deep.deep_cold_min == 16);
        assert(cfg_deep.hot_min == 4);
        assert(cfg_deep.effective_cold_min(32767) == 8);
        assert(cfg_deep.effective_cold_min(32768) == 16);
        assert(cfg_deep.effective_cold_min(100000) == 16);
    }

    // DSpark (deep_cold_16=false): stays at cold_min=8 across all depths
    const auto cfg_dspark = common_spec_hybrid_ngram_params::from_env(
            /*cli_setting=*/ 1, /*default_on=*/ true,
            /*deep_cold_16=*/ common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
    assert(cfg_dspark.cold_min == 8);
    assert(cfg_dspark.deep_cold_min == 0);
    assert(cfg_dspark.effective_cold_min(32767) == 8);
    assert(cfg_dspark.effective_cold_min(32768) == 8);
    assert(cfg_dspark.effective_cold_min(100000) == 8);

    // Explicit LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN overrides deep_cold_min=16 on MTP/DFlash
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN", "6");
    const auto cfg_mtp_ovr = common_spec_hybrid_ngram_params::from_env(
            /*cli_setting=*/ 1, /*default_on=*/ true,
            /*deep_cold_16=*/ common_speculative_hybrid_ngram_deep_cold_16(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE));
    assert(cfg_mtp_ovr.cold_min == 6 && cfg_mtp_ovr.deep_cold_min == 0);
    assert(cfg_mtp_ovr.effective_cold_min(100000) == 6);
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN", nullptr);

    // 2. Short context (< 32K): 8-token match triggers immediately on DFlash
    {
        common_spec_hybrid_ngram_state st;
        st.reset();
        toks h(4096);
        for (int32_t i = 0; i < (int32_t) h.size(); ++i) {
            h[(size_t) i] = 100000 + i;
        }
        // Plant an 8-gram repeat (7 tokens in history + id_last)
        for (int i = 0; i < 7; ++i) {
            h.push_back(h[(size_t) (100 + i)]);
        }
        assert(h.size() < 32768);
        toks s_short = st.propose(cfg_df, h.data(), (int32_t) h.size(), h[107], 31, /*rs_cap=*/ 7);
        assert(s_short.size() == 7 && s_short[0] == h[108]);
    }

    // 3. Deep context (>= 32K) on DFlash:
    //    - 8-gram and 15-gram cold matches MUST miss (eliminates false positives at 100K)
    //    - 16-gram cold match MUST hit
    //    - Once locked (hot=true), 4-gram match MUST re-lock immediately (hot_min=4)
    //    - Poor accept drops hot, sets cooled_last during cooldown, and reverts to 16-gram cold threshold
    {
        common_spec_hybrid_ngram_state st;
        st.reset();
        toks base(32768);
        for (int32_t i = 0; i < (int32_t) base.size(); ++i) {
            base[(size_t) i] = 200000 + i;
        }

        // 8-gram at >= 32K while cold -> MISS
        toks h8 = base;
        for (int i = 0; i < 7; ++i) {
            h8.push_back(base[(size_t) (500 + i)]);
        }
        assert(st.propose(cfg_df, h8.data(), (int32_t) h8.size(), base[507], 31, /*rs_cap=*/ 7).empty());
        assert(!st.cooled_last);

        // 15-gram at >= 32K while cold -> MISS
        toks h15 = base;
        for (int i = 0; i < 14; ++i) {
            h15.push_back(base[(size_t) (500 + i)]);
        }
        assert(st.propose(cfg_df, h15.data(), (int32_t) h15.size(), base[514], 31, /*rs_cap=*/ 7).empty());

        // 16-gram at >= 32K while cold -> HIT (k_start = 7)
        toks h16 = base;
        for (int i = 0; i < 15; ++i) {
            h16.push_back(base[(size_t) (500 + i)]);
        }
        toks s16 = st.propose(cfg_df, h16.data(), (int32_t) h16.size(), base[515], 31, /*rs_cap=*/ 7);
        assert(s16.size() == 7 && s16[0] == base[516]);
        st.on_draft(7);
        st.on_accept(cfg_df, 7);
        assert(st.hot);

        // Now hot=true: pure 4-gram at >= 32K MUST re-lock immediately!
        toks h4 = h16;
        h4.push_back(999999); // break suffix
        for (int i = 0; i < 3; ++i) {
            h4.push_back(base[(size_t) (700 + i)]);
        }
        toks s4 = st.propose(cfg_df, h4.data(), (int32_t) h4.size(), base[703], 31, /*rs_cap=*/ 7);
        assert(s4.size() == 7 && s4[0] == base[704]);
        st.on_draft(7);
        // Decent partial accept (5/7, end of copied block) at >= 32K: no cooldown, drops hot cleanly
        st.on_accept(cfg_df, 5);
        assert(!st.hot && st.cool == 0 && st.n_fail == 0);

        // Re-lock with 16-gram, then verify 1 miss round decays hot at >= 32K
        s16 = st.propose(cfg_df, h16.data(), (int32_t) h16.size(), base[515], 31, /*rs_cap=*/ 7);
        assert(s16.size() == 7);
        st.on_draft(7);
        st.on_accept(cfg_df, 7);
        assert(st.hot && st.hot_ttl == 1);
        assert(st.propose(cfg_df, h15.data(), (int32_t) h15.size(), 999998, 31, /*rs_cap=*/ 7).empty());
        assert(!st.hot);

        // Re-lock with 16-gram, then poor accept (1/7 < 50%): drops hot and enters cooldown
        s16 = st.propose(cfg_df, h16.data(), (int32_t) h16.size(), base[515], 31, /*rs_cap=*/ 7);
        assert(s16.size() == 7);
        st.on_draft(7);
        st.on_accept(cfg_df, 1);
        assert(!st.hot && st.cool == 4);

        // During cooldown: cooled_last is set and even 16-gram misses
        for (int i = 0; i < 4; ++i) {
            assert(st.propose(cfg_df, h16.data(), (int32_t) h16.size(), base[515], 31, /*rs_cap=*/ 7).empty());
            assert(st.cooled_last);
        }
        // After cooldown expires, cooled_last clears and 15-gram still misses while cold
        assert(st.propose(cfg_df, h15.data(), (int32_t) h15.size(), base[514], 31, /*rs_cap=*/ 7).empty());
        assert(!st.cooled_last);
    }

    printf("  test_deep_context_dflash_cold_min OK\n");
}

static void test_spec_max_helper(void) {
    common_params_speculative sp;
    sp.hybrid_ngram = 0;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    assert(common_speculative_hybrid_ngram_max(&sp) == 0);

    sp.hybrid_ngram = 1;
    assert(common_speculative_hybrid_ngram_max(&sp) == 31);

    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
    assert(common_speculative_hybrid_ngram_max(&sp) == 31);

    sp.types = { COMMON_SPECULATIVE_TYPE_NONE };
    assert(common_speculative_hybrid_ngram_max(&sp) == 0);

    // Synthetic acceptance disables hybrid ngram
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    sp.synth_rates = { 0.8, 0.6 };
    assert(common_speculative_hybrid_ngram_max(&sp) == 0);

    printf("  test_spec_max_helper OK\n");
}

static void test_rs_wide_disabled_and_nemochonk_default() {
    // 1. With rs_wide = false, even after >= 10 consecutive full-accept w3 streaks (>= 30 streak_toks > rs_wide_min_toks=21),
    //    AIMD must NEVER jump to w15/w23/w31 and must stay strictly <= rs_cap (3).
    common_spec_hybrid_ngram_params cfg;
    cfg.enabled          = true;
    cfg.rs_wide          = false;
    cfg.k_start          = 7;
    cfg.k_step           = 8;
    cfg.k_max            = 31;
    cfg.rs_step_streak   = 2;
    cfg.rs_wide_min_toks = 21;
    cfg.cold_min         = 4;
    cfg.hot_min          = 4;

    common_spec_hybrid_ngram_state st;
    toks hist;
    for (int i = 0; i < 64; ++i) {
        hist.push_back(100 + i);
    }
    // Append a matching suffix so every lookup hits at cold_min=4
    for (int i = 0; i < 8; ++i) {
        hist.push_back(100 + i);
    }
    const int32_t rs_cap = 3;
    for (int r = 0; r < 12; ++r) {
        const llama_token id_last = 100 + 8 + r * (rs_cap + 1);
        auto span = st.propose(cfg, hist.data(), (int32_t) hist.size(), id_last, /*cap=*/31, /*rs_cap=*/rs_cap);
        assert((int32_t) span.size() == rs_cap);
        st.on_draft((int32_t) span.size());
        st.on_accept(cfg, (int32_t) span.size(), (int32_t) span.size());
        hist.push_back(id_last);
        for (llama_token t : span) {
            hist.push_back(t);
        }
    }
    assert(st.max_k == rs_cap);

    // 2. Verify nemochonk arch-defaults sets LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE=0,
    //    LLAMA_MOE_CACHE_PRIOR_BONUS=0.04, and GGML_MOE_CPU_SPLIT=1 (np=1 only),
    //    honoring explicit user overrides and LLAMA_DEFAULTS=legacy.
    const std::string tmp_gguf = (std::filesystem::temp_directory_path() / "test_nemochonk_rs_wide_default.gguf").string();
    {
        struct gguf_context * gctx = gguf_init_empty();
        assert(gctx != nullptr);
        gguf_set_val_str(gctx, "general.architecture", "nemochonk");
        assert(gguf_write_to_file(gctx, tmp_gguf.c_str(), true));
        gguf_free(gctx);
    }
    auto restore_env = [](const char * k, const char * old_v) {
        test_set_env(k, old_v);
    };
    const char * old_wide  = std::getenv("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE");
    const std::string old_wide_s = old_wide ? old_wide : "";
    const char * old_prior = std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS");
    const std::string old_prior_s = old_prior ? old_prior : "";
    const char * old_cs    = std::getenv("GGML_MOE_CPU_SPLIT");
    const std::string old_cs_s = old_cs ? old_cs : "";
    const char * old_def   = std::getenv("LLAMA_DEFAULTS");
    const std::string old_def_s = old_def ? old_def : "";

    common_params p;
    p.model.path = tmp_gguf;
    p.n_parallel = 1;

    // Default nemochonk (np=1) -> sets RS_WIDE=0, CACHE_PRIOR=0.04, CPU_SPLIT=1
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", nullptr);
    test_set_env("LLAMA_MOE_CACHE_PRIOR_BONUS", nullptr);
    test_set_env("GGML_MOE_CPU_SPLIT", nullptr);
    test_set_env("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(!common_spec_hybrid_ngram_params::rs_wide_enabled());
    assert(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS") != nullptr &&
           std::strcmp(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS"), "0.04") == 0);
    assert(std::getenv("GGML_MOE_CPU_SPLIT") != nullptr &&
           std::strcmp(std::getenv("GGML_MOE_CPU_SPLIT"), "1") == 0);

    // Multi-user (np=2) -> CPU_SPLIT stays unset, CACHE_PRIOR still 0.04
    p.n_parallel = 2;
    test_set_env("LLAMA_MOE_CACHE_PRIOR_BONUS", nullptr);
    test_set_env("GGML_MOE_CPU_SPLIT", nullptr);
    test_set_env("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(std::getenv("GGML_MOE_CPU_SPLIT") == nullptr);
    assert(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS") != nullptr &&
           std::strcmp(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS"), "0.04") == 0);

    // Explicit user overrides -> preserved
    p.n_parallel = 1;
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", "1");
    test_set_env("LLAMA_MOE_CACHE_PRIOR_BONUS", "0");
    test_set_env("GGML_MOE_CPU_SPLIT", "0");
    test_set_env("LLAMA_DEFAULTS", nullptr);
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(common_spec_hybrid_ngram_params::rs_wide_enabled());
    assert(std::strcmp(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS"), "0") == 0);
    assert(std::strcmp(std::getenv("GGML_MOE_CPU_SPLIT"), "0") == 0);

    // LLAMA_DEFAULTS=legacy -> does not set RS_WIDE=0, CACHE_PRIOR, or CPU_SPLIT
    test_set_env("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", nullptr);
    test_set_env("LLAMA_MOE_CACHE_PRIOR_BONUS", nullptr);
    test_set_env("GGML_MOE_CPU_SPLIT", nullptr);
    test_set_env("LLAMA_DEFAULTS", "legacy");
    common_arch_defaults_rearm();
    common_arch_defaults_apply(p);
    assert(common_spec_hybrid_ngram_params::rs_wide_enabled());
    assert(std::getenv("LLAMA_MOE_CACHE_PRIOR_BONUS") == nullptr);
    assert(std::getenv("GGML_MOE_CPU_SPLIT") == nullptr);

    restore_env("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", old_wide ? old_wide_s.c_str() : nullptr);
    restore_env("LLAMA_MOE_CACHE_PRIOR_BONUS", old_prior ? old_prior_s.c_str() : nullptr);
    restore_env("GGML_MOE_CPU_SPLIT", old_cs ? old_cs_s.c_str() : nullptr);
    restore_env("LLAMA_DEFAULTS", old_def ? old_def_s.c_str() : nullptr);
    common_arch_defaults_rearm();
    std::remove(tmp_gguf.c_str());

    printf("  test_rs_wide_disabled_and_nemochonk_default OK\n");
}

static void test_deep_cap() {
    using P = common_spec_hybrid_ngram_params;
    const int32_t deep = P::DEEP_CAP_CTX + 1;
    assert(P::deep_cap(31, true,  false, false, deep, 24576) == 15);
    assert(P::deep_cap(31, true,  false, false, deep, 24110) == 15);
    assert(P::deep_cap(31, true,  false, false, 786432, 12288) == 15);
    assert(P::deep_cap(31, false, false, false, deep, 24576) == 31);              // off
    assert(P::deep_cap(31, true,  true,  false, deep, 24576) == 31);              // LLAMA_SPEC_HYBRID_NGRAM_MAX set
    assert(P::deep_cap(31, true,  false, true,  deep, 24576) == 31);              // recurrent target
    assert(P::deep_cap(31, true,  false, false, P::DEEP_CAP_CTX, 24576) == 31);   // not deeper
    assert(P::deep_cap(31, true,  false, false, 110592, 24576) == 31);
    assert(P::deep_cap(31, true,  false, false, deep, 32768) == 31);              // larger card
    assert(P::deep_cap(31, true,  false, false, deep, 0) == 31);                  // no card
    assert(P::deep_cap(7,  true,  false, false, deep, 24576) == 7);               // never raises
    assert(P::deep_cap(0,  true,  false, false, deep, 24576) == 0);

    // with the cap a long copy stops at 16 rows, without it it goes on to 32
    for (const int32_t cap : { 15, 31 }) {
        std::vector<llama_token> hist;
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < 400; ++i) {
                hist.push_back(1000 + i);
            }
        }
        P cfg;
        cfg.enabled = true;
        common_spec_hybrid_ngram_state st;
        int32_t n = 440, widest = 0;
        for (int round = 0; round < 8 && n + 40 < (int32_t) hist.size(); ++round) {
            const auto span = st.propose(cfg, hist.data(), n, hist[n], cap);
            assert((int32_t) span.size() <= cap);
            widest = std::max(widest, (int32_t) span.size());
            st.active_n = (int32_t) span.size(); // as the caller records a round
            st.on_accept(cfg, (int32_t) span.size());
            n += (int32_t) span.size() + 1;
        }
        assert(widest == cap);
    }
    printf("  test_deep_cap OK\n");
}

int main(void) {
    printf("test-spec-hybrid-ngram: running...\n");
    test_index_correctness_and_edge_cases();
    test_per_slot_isolation();
    test_aimd_cooldown_and_hot_decay();
    test_deep_context_dflash_cold_min();
    test_500k_scaling_and_latency();
    test_spec_max_helper();
    test_deep_cap();
    test_rs_wide_disabled_and_nemochonk_default();
    printf("test-spec-hybrid-ngram: ALL TESTS PASSED\n");
    return 0;
}
