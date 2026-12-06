#pragma once

// INKDEPTH_MU_B (MU4X lever b, second implementation next to cand's LLAMA_INKDEPTH_MU idp_mu; ignored while that is on): per-sequence DSpark draft depth when several sequences draft in one round.
//
// Why: at 4 users one drafter decode and one verify serve every sequence, so a round costs about the same whatever
// one sequence keeps; fixed depths 2, 3 and 6 for every sequence were all slower than depth 4 (INKMU4X, 4 x ~100K,
// 1 seed: -13.1 / -15.2 / -15.8 %). Shorter drafts barely cut the verify (48 -> 46 ms) and longer ones add rows to
// every user (65 ms at depth 6). So this lever keeps the verify width of depth 4 (the row budget) and only moves rows
// between sequences: a sequence whose next draft slot is likely to be accepted gets it, one whose slot is likely to
// be rejected gives it up.
//
// Signal (explicit): for sequence s and draft slot k the expected-accept value
//     v(s, k) = prod_{j <= k} a_s(j, qmax_s(j))
// where qmax_s(j) is the drafter's top probability at slot j of s (known before slot j's token is drawn) and
// a_s(j, q) is s's own acceptance rate at slot j for q-bin q: decayed counts of s's verified rounds (half-life ~90
// rounds), shrunk toward the rate pooled over all sequences, which is shrunk toward the INKDEPTH prior. A new request
// on a slot drops that slot's own counts (the pooled rate stays).
// Allocation: every sequence keeps its first `floor` slots; the remaining budget (default: the fixed depth x drafting
// sequences, i.e. the rows depth 4 would verify) goes one slot at a time to the sequence whose next slot has the
// highest v (ties: lower slot, then lower seq id), up to the walk W; a slot with v < vmin is never added.
// Exact under p/q: the walk W is fixed for the process, so whether slot k of s is kept depends on s's slots < k, s's
// qmax at k and the other sequences' rounds (drawn from their own noise streams), never on the token drawn at slot k
// or later in s (a slot is picked before the next slot of the same sequence is looked at). The verifier's draws are
// never read.
//
// Env (all default off / derived): LLAMA_INKDEPTH_MU_B=1 on   LLAMA_INKDEPTH_MU_B_WALK=W (0 = fixed depth + 2, <= 7)
//      LLAMA_INKDEPTH_MU_B_ROWS=R kept draft slots per drafting sequence on average (0 = the fixed depth)
//      LLAMA_INKDEPTH_MU_B_VMIN=v (0 = off)   LLAMA_INKDEPTH_MU_B_LOG=N stats line every N rounds (0 = at exit only)

#include "speculative-inkdepth.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct common_inkdepth_mu {
    static constexpr int MAXD = common_inkdepth::MAXD;
    static constexpr int NQB  = common_inkdepth::NQB;

    struct config {
        bool  on        = false;
        int   walk      = 0;     // 0 = derived from the fixed depth
        int   rows      = 0;     // 0 = the fixed depth
        float vmin      = 0.0f;
        int   log_every = 0;
        float decay     = 1.0f - 1.0f/128.0f;
        float n0_seq    = 8.0f;  // pseudo counts of a seq's (slot, bin) cell toward the pooled cell
        float n0_pool   = 8.0f;  // pseudo counts of a pooled cell toward the INKDEPTH prior
    };

    static const config & cfg() {
        static const config c = [] {
            config r;
            r.on        = common_inkdepth::env_i("LLAMA_INKDEPTH_MU_B", 0) != 0;
            r.walk      = std::max(0, std::min(MAXD - 1, common_inkdepth::env_i("LLAMA_INKDEPTH_MU_B_WALK", 0)));
            r.rows      = std::max(0, std::min(MAXD - 1, common_inkdepth::env_i("LLAMA_INKDEPTH_MU_B_ROWS", 0)));
            r.log_every = std::max(0, common_inkdepth::env_i("LLAMA_INKDEPTH_MU_B_LOG", 0));
            if (const char * v = getenv("LLAMA_INKDEPTH_MU_B_VMIN")) {
                r.vmin = std::max(0.0f, std::min(1.0f, (float) atof(v)));
            }
            return r;
        }();
        return c;
    }

    // the walk for a fixed depth `legacy` (what the drafter decodes for every seq in a multi-seq round)
    static int walk_for(int legacy) {
        const int w = cfg().walk > 0 ? cfg().walk : legacy + 2;
        return std::max(1, std::min(MAXD - 1, w));
    }

    struct seq_state {
        float ok[MAXD][NQB]  = {};
        float cnt[MAXD][NQB] = {};
        // round in flight
        bool  pend = false;
        int   kept = 0;
        float q[MAXD] = {};
    };

    std::vector<seq_state> seqs;
    float okp[MAXD][NQB]  = {};
    float cntp[MAXD][NQB] = {};
    int   legacy = 4;
    int   walk   = 6;
    // stats
    long long rounds = 0, kept_hist[MAXD] = {}, budget_sum = 0, kept_sum = 0;

    common_inkdepth_mu(int n_seq, int legacy_depth, int walk_depth) : seqs(std::max(0, n_seq)), legacy(legacy_depth), walk(walk_depth) {}
    ~common_inkdepth_mu() { log_state("end"); }
    common_inkdepth_mu(const common_inkdepth_mu &) = delete;
    common_inkdepth_mu & operator=(const common_inkdepth_mu &) = delete;

    bool valid(int s) const { return s >= 0 && s < (int) seqs.size(); }

    void reset_seq(int s) {
        if (valid(s)) {
            seqs[s] = seq_state();
        }
    }

    float rate(int s, int k, float q) const {
        const config & c = cfg();
        k = std::max(1, std::min(MAXD - 1, k));
        const int b = common_inkdepth::qbin(q);
        const float rp = (okp[k][b] + c.n0_pool*common_inkdepth::accept_prior(b)) / (cntp[k][b] + c.n0_pool);
        const seq_state & st = seqs[s];
        return std::min(1.0f, (st.ok[k][b] + c.n0_seq*rp) / (st.cnt[k][b] + c.n0_seq));
    }

    // one multi-seq round: seq_ids[i] drafted w[i] slots with pre-draw features q[i][1..w[i]]; every seq keeps at least
    // min(floor_n, w[i]) slots; returns keep[i]. Called once per round after every seq's walk is read.
    void allocate(const std::vector<int> & seq_ids, const std::vector<int> & w, const std::vector<const float *> & q,
                  int floor_n, std::vector<int> & keep) {
        const config & c = cfg();
        const size_t ns = seq_ids.size();
        keep.assign(ns, 0);
        std::vector<float> v(ns, 1.0f); // value of the slots kept so far (product of rates)
        const int per = c.rows > 0 ? c.rows : legacy;
        int budget = per * (int) ns;
        budget_sum += budget;
        for (size_t i = 0; i < ns; ++i) {
            const int f = std::min(std::max(0, floor_n), w[i]);
            for (int k = 1; k <= f; ++k) {
                v[i] *= rate(seq_ids[i], k, q[i][k]);
            }
            keep[i] = f;
            budget -= f;
        }
        while (budget > 0) {
            int   best   = -1;
            float best_v = -1.0f;
            for (size_t i = 0; i < ns; ++i) {
                const int k = keep[i] + 1;
                if (k > w[i]) {
                    continue;
                }
                const float vk = v[i] * rate(seq_ids[i], k, q[i][k]);
                // ties: the lower next slot, then the lower seq (index order = seq id order)
                if (vk > best_v || (vk == best_v && best >= 0 && k < keep[best] + 1)) {
                    best   = (int) i;
                    best_v = vk;
                }
            }
            if (best < 0 || best_v < c.vmin) {
                break;
            }
            v[best] *= rate(seq_ids[best], keep[best] + 1, q[best][keep[best] + 1]);
            keep[best]++;
            budget--;
        }
        for (size_t i = 0; i < ns; ++i) {
            seq_state & st = seqs[seq_ids[i]];
            st.pend = keep[i] > 0;
            st.kept = keep[i];
            for (int k = 1; k <= std::min(w[i], MAXD - 1); ++k) {
                st.q[k] = q[i][k];
            }
            kept_hist[std::min(keep[i], MAXD - 1)]++;
            kept_sum += keep[i];
        }
        rounds++;
        if (c.log_every > 0 && rounds % c.log_every == 0) {
            log_state("state");
        }
    }

    // verified: n_drafted slots of seq s reached the verifier (after any caller cut), n_acc were accepted
    void accept(int s, int n_drafted, int n_acc) {
        if (!valid(s) || !seqs[s].pend) {
            return;
        }
        const config & c = cfg();
        seq_state & st = seqs[s];
        st.pend = false;
        const int n = std::max(0, std::min(st.kept, n_drafted));
        const int a = std::max(0, std::min(n_acc, n));
        for (int k = 1; k <= std::min(a + 1, n); ++k) {
            const float g = k <= a ? 1.0f : 0.0f;
            const int   b = common_inkdepth::qbin(st.q[k]);
            st.ok[k][b]  = st.ok[k][b]*c.decay + g;
            st.cnt[k][b] = st.cnt[k][b]*c.decay + 1.0f;
            okp[k][b]    = okp[k][b]*c.decay + g;
            cntp[k][b]   = cntp[k][b]*c.decay + 1.0f;
        }
    }

    // a round that did not reach the verifier for s
    void cancel(int s) {
        if (valid(s)) {
            seqs[s].pend = false;
        }
    }

    void log_state(const char * why) const {
        if (rounds == 0) {
            return;
        }
        fprintf(stderr, "[inkdepth-mu-b] %s rounds=%lld walk=%d legacy=%d mean_budget=%.2f mean_kept_per_round=%.2f kept=", why, rounds, walk,
                legacy, (double) budget_sum / rounds, (double) kept_sum / rounds);
        for (int n = 0; n < MAXD; ++n) {
            if (kept_hist[n]) {
                fprintf(stderr, "n%d:%lld ", n, kept_hist[n]);
            }
        }
        fprintf(stderr, "| pooled rate(k=1..%d, q=0.85):", walk);
        for (int k = 1; k <= walk; ++k) {
            const int b = common_inkdepth::qbin(0.85f);
            fprintf(stderr, " %.2f", (okp[k][b] + 8.0f*common_inkdepth::accept_prior(b)) / (cntp[k][b] + 8.0f));
        }
        fprintf(stderr, "\n");
    }
};
