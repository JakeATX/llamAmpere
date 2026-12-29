#pragma once

// DFlash2 / DSpine lattice walk and the opt-in verify-length planner (LLAMA_SPEC_LATTICE_PLAN=1).
//
// Lattice row layout (one row per draft position i = 1..n_pos, n_embd floats apart):
//   [ cand[0..k) as float token ids, scores[k * k] predecessor-major ]
// scores + j * k are the k candidate logits of this position given candidate j of the previous position
// (row 1: every predecessor row holds the anchor's scores, so predecessor 0 is used).
//
// Exactness (temperature > 0, sampled walk, p/q verification): every quantity the planner reads before it decides
// whether to draft position i is a function of the drafter's lattice, of the tokens already drafted at positions < i
// and of the calibration state left by earlier rounds. It never reads the token it is about to draw, and it draws no
// random numbers. So the draft length is a stopping time of the draft process, each kept position i is drawn from the
// q_i recorded for it, and p/q verification emits the target distribution at every position (see
// S/DSPINE/V07/DESIGN_dspine_v07.md, "T=1 exactness").

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

// verify cost model: milliseconds of one target verify of `rows` rows (draft + 1), piecewise linear over the given
// points, flat outside them; draft_ms is the fixed per-round drafting cost
struct common_lattice_cost {
    static constexpr int32_t EMA_MAX_ROWS = 32;

    std::vector<std::pair<int32_t, float>> pts; // (rows, ms), rows strictly increasing
    float draft_ms = 5.5f;

    // Optional online round-latency EMA (LLAMA_SPEC_COST_EMA=1 or Muse Glimmer DFlash-2 tuning):
    // rescales the initial curve on the first valid verify observation, then tracks per-width latency via EMA.
    bool                  ema_enabled     = false;
    bool                  ema_seeded      = false;
    float                 ema_alpha       = 0.2f;
    std::vector<uint32_t> ema_count;      // per-entry observation counts matching pts
    uint32_t              draft_ema_count = 0;
    uint32_t              cold_skips      = 0;

    // Readings more than 1.4x off a price, all on one side and in a row: how many, and the one nearest to the price.
    struct far_off {
        int8_t side = 0; // 1 = above the price, -1 = below, 0 = none waiting
        int8_t n = 0;
        float  closest = 0.0f;
    };
    std::vector<far_off>  held;                 // per pts entry
    far_off               held_draft;

    // One reading. More than 1.4x off the price it only waits; when n_up (above) or 2 (below) of them come in a row, the
    // price moves to the nearest of them. So a single stall never sets a price, and a wrong price never keeps out the
    // readings that would correct it. A width that is priced too high is not used, so not read again: it takes 3.
    void learn(float & price, uint32_t & count, far_off & w, float obs, int8_t n_up) const {
        const int8_t side = obs > 1.4f * price ? 1 : 1.4f * obs < price ? -1 : 0;
        if (side == 0) {
            w     = {};
            price = count == 0 ? obs : (1.0f - ema_alpha) * price + ema_alpha * obs;
            count++;
            return;
        }
        if (w.side != side) {
            w = { side, 0, obs };
        }
        w.n++;
        w.closest = side > 0 ? std::min(w.closest, obs) : std::max(w.closest, obs);
        if (w.n >= (side > 0 ? n_up : 2)) {
            price = w.closest;
            w     = {};
            count++;
        }
    }

    void observe(int32_t verify_rows, float obs_verify_ms, float obs_draft_ms = -1.0f) {
        if (!ema_enabled) {
            return;
        }
        if (verify_rows >= 1 && verify_rows <= EMA_MAX_ROWS &&
                std::isfinite(obs_verify_ms) && obs_verify_ms > 0.05f && obs_verify_ms < 5000.0f) {
            const int32_t target_max = std::max<int32_t>(16, verify_rows);
            if (!ema_seeded) {
                const float pred  = verify_ms(verify_rows);
                // Ignore a one-off cold CUDA graph capture spike (>1.4x prior) before seeding the curve.
                if (pred > 1.0f && obs_verify_ms > 1.4f * pred && cold_skips < 2) {
                    cold_skips++;
                    return;
                }
                const float scale = std::max(0.2f, std::min(5.0f, obs_verify_ms / std::max(pred, 0.1f)));
                std::vector<std::pair<int32_t, float>> dense;
                dense.reserve((size_t) target_max);
                for (int32_t r = 1; r <= target_max; ++r) {
                    dense.emplace_back(r, verify_ms(r) * scale);
                }
                pts = std::move(dense);
                ema_count.assign(pts.size(), 0);
                held.assign(pts.size(), far_off{});
                ema_seeded = true;
            } else if (pts.size() < (size_t) verify_rows) {
                const float tail = pts.empty() ? obs_verify_ms : pts.back().second;
                const int32_t start_r = pts.empty() ? 1 : (pts.back().first + 1);
                for (int32_t r = start_r; r <= verify_rows; ++r) {
                    pts.emplace_back(r, tail);
                    ema_count.push_back(0);
                    held.push_back(far_off{});
                }
            }
            size_t idx = pts.size();
            for (size_t i = 0; i < pts.size(); ++i) {
                if (pts[i].first == verify_rows) {
                    idx = i;
                    break;
                }
            }
            if (idx < pts.size()) {
                uint32_t & cnt  = ema_count[idx];
                float    & prev = pts[idx].second;
                if (cnt == 0) {
                    // Reject a single cold-capture spike on a newly visited width so it does not invert the curve.
                    if (prev > 1.0f && obs_verify_ms > 1.4f * prev && cold_skips < 6) {
                        cold_skips++;
                    } else {
                        prev = obs_verify_ms;
                        cnt  = 1;
                    }
                } else {
                    learn(prev, cnt, held[idx], obs_verify_ms, 3);
                }
            }
        }
        if (std::isfinite(obs_draft_ms) && obs_draft_ms > 0.05f && obs_draft_ms < 1000.0f) {
            if (draft_ema_count == 0 && obs_draft_ms <= draft_ms) {
                draft_ms        = obs_draft_ms; // below the prior: no stall
                draft_ema_count = 1;
                held_draft       = {};
            } else {
                learn(draft_ms, draft_ema_count, held_draft, obs_draft_ms, 2); // the first draft is often a slow one
            }
        }
    }

    float verify_ms(int32_t rows) const {
        if (pts.empty()) {
            return 1.0f;
        }
        if (rows <= pts.front().first) {
            return pts.front().second;
        }
        if (rows >= pts.back().first) {
            return pts.back().second;
        }
        for (size_t i = 1; i < pts.size(); ++i) {
            if (rows <= pts[i].first) {
                const auto & a = pts[i - 1];
                const auto & b = pts[i];
                const float t = float(rows - a.first) / float(b.first - a.first);
                return a.second + t * (b.second - a.second);
            }
        }
        return pts.back().second;
    }

    // "rows:ms,rows:ms,..." with rows strictly increasing and ms > 0; false (out untouched) on any error
    static bool parse(const char * s, common_lattice_cost & out) {
        if (s == nullptr || *s == '\0') {
            return false;
        }
        std::vector<std::pair<int32_t, float>> pts;
        std::string str(s);
        size_t pos = 0;
        while (pos <= str.size()) {
            const size_t end = std::min(str.find(',', pos), str.size());
            const std::string item = str.substr(pos, end - pos);
            const size_t colon = item.find(':');
            if (colon == std::string::npos) {
                return false;
            }
            char * e1 = nullptr;
            char * e2 = nullptr;
            const std::string r = item.substr(0, colon);
            const std::string m = item.substr(colon + 1);
            const long  rows = std::strtol(r.c_str(), &e1, 10);
            const float ms   = std::strtof(m.c_str(), &e2);
            if (r.empty() || m.empty() || *e1 != '\0' || *e2 != '\0' || rows < 1 || rows > 1024 || !(ms > 0.0f) ||
                    !std::isfinite(ms) || (!pts.empty() && rows <= pts.back().first)) {
                return false;
            }
            pts.emplace_back((int32_t) rows, ms);
            pos = end + 1;
        }
        out.pts = std::move(pts);
        return true;
    }

    // DSPINE 11-09 measurement (Taichi 3090, Swift 27B IQ4_XS-M, SJ-KVaRN 4/4, coding 64K, verify ms by rows 5..16);
    // the 1-row point is extrapolated from the 5..8 slope (about 1.6 ms per row) so that short drafts are priced too.
    // Only the shape matters to the planner. Set LLAMA_SPEC_VERIFY_COST (measured, stage A1) for another file, card or
    // context.
    static common_lattice_cost defaults() {
        common_lattice_cost c;
        c.pts = { { 1, 24.8f }, { 5, 31.2f }, { 6, 32.7f }, { 8, 36.4f }, { 9, 49.6f }, { 16, 54.3f } };
        c.draft_ms = 5.5f;
        return c;
    }
};

// per-sequence acceptance calibration: the planner predicts the chance that draft position j is accepted, given
// that every earlier one was, as min(1, beta_j * conf_j), conf_j = the drafter's probability of the drafted token.
// beta_j = (accepted_j + prior) / (sum of conf_j over rounds that reached j + prior), decayed per round.
struct common_lattice_calib {
    static constexpr int32_t N = 32;
    double acc [N] = {};
    double conf[N] = {};
    double prior = 4.0;
    double decay = 0.98;

    void reset() {
        std::fill(acc,  acc  + N, 0.0);
        std::fill(conf, conf + N, 0.0);
    }

    float beta(int32_t j) const {
        if (j < 0 || j >= N) {
            return 1.0f;
        }
        return (float) ((acc[j] + prior) / (conf[j] + prior));
    }

    // c[0..n_drafted) = conf of the drafted tokens; the first n_accepted were accepted, position n_accepted (if
    // drafted) was rejected, later ones were never checked
    void update(const float * c, int32_t n_drafted, int32_t n_accepted) {
        if (c == nullptr || n_drafted <= 0) {
            return;
        }
        n_accepted = std::max(0, std::min(n_accepted, n_drafted));
        const int32_t reached = std::min(N, std::min(n_drafted, n_accepted + 1));
        for (int32_t j = 0; j < N; ++j) {
            acc [j] *= decay;
            conf[j] *= decay;
        }
        for (int32_t j = 0; j < reached; ++j) {
            conf[j] += c[j];
            acc [j] += j < n_accepted ? 1.0 : 0.0;
        }
    }
};

// the draft length L in [l_min, n_pos] that maximises (expected tokens per round) / (draft_ms + verify_ms(L + 1)),
// expected tokens = 1 + sum_{j <= L} prod_{m <= j} a_m; a[0..n_pos) are the per-position acceptance predictions.
// Ties keep the shorter draft.
static inline int32_t common_lattice_best_len(const float * a, int32_t n_pos, int32_t l_min, const common_lattice_cost & cost) {
    l_min = std::max(0, std::min(l_min, n_pos));
    double e    = 1.0;
    double prod = 1.0;
    for (int32_t j = 0; j < l_min; ++j) {
        prod *= a[j];
        e    += prod;
    }
    int32_t best   = l_min;
    double  best_r = e / (cost.draft_ms + cost.verify_ms(l_min + 1));
    for (int32_t j = l_min; j < n_pos; ++j) {
        prod *= a[j];
        e    += prod;
        const double r = e / (cost.draft_ms + cost.verify_ms(j + 2));
        if (r > best_r) {
            best_r = r;
            best   = j + 1;
        }
    }
    return best;
}

struct common_lattice_walk_params {
    int32_t top_k  = 0;
    float   temp   = 1.0f;  // softmax temperature of the candidate scores (the request's when sampling)
    float   p_min  = 0.0f;  // stop before a position whose top candidate has a lower probability
    bool    sample = false; // sample each position and record q, else take the argmax
    // [AUDIT3 F1] LLAMA_DSPINE_NUCLEUS=1: the request's top_k / top_p / min_p cut the sampled q (renormalised) as the
    // reference serial sampler does; q stays the true proposal, so p/q stays exact. Defaults = no cut.
    int32_t f_top_k = 0;
    float   f_top_p = 1.0f;
    float   f_min_p = 0.0f;

    // planner (nullptr = off: the walk is the plain DFlash2 walk)
    const common_lattice_cost  * cost  = nullptr;
    const common_lattice_calib * calib = nullptr;
    int32_t l_min = 0;      // never plan fewer drafts than this

    // LLAMA_G15_DRAFT_SELECT=1 (default off): greedy walks take the maximum joint-probability path over the lattice
    // (Viterbi on per-predecessor log-softmax) instead of the per-row argmax chain. Ignored (exact old walk) when
    // sampling, planning, filtering with p_min or collecting tree candidates.
    bool viterbi = false;
};

// softmax(scores / temp) probability of the argmax, and the argmax
static inline float common_lattice_top_prob(const float * scores, int32_t k, float temp, int32_t * arg) {
    const int32_t am = (int32_t) std::distance(scores, std::max_element(scores, scores + k));
    float sum = 0.0f;
    for (int32_t c = 0; c < k; ++c) {
        sum += std::exp((scores[c] - scores[am]) / temp);
    }
    if (arg) {
        *arg = am;
    }
    return 1.0f / sum;
}

// walk lattice rows 1..n_pos (row i at lattice + i * stride). Appends the drafted tokens to `out`; when sampling, one
// q row per drafted token to *q_out; when planning, the drafted tokens' probabilities to *conf_out.
// TREESRC (cand_out != nullptr): one candidate row per drafted token, the position's k candidates with
// softmax(scores / temp) given the drafted predecessor (the q row when sampling). It reads the lattice only and
// draws nothing, so the walk, q_out, conf_out and the rng stream are the same with and without it.
static inline void common_lattice_walk(const float * lattice, size_t stride, int32_t n_pos,
        const common_lattice_walk_params & wp, std::mt19937 * rng,
        std::vector<llama_token> & out,
        std::vector<std::vector<llama_token_data>> * q_out,
        std::vector<float> * conf_out,
        std::vector<std::vector<llama_token_data>> * cand_out = nullptr) {
    const int32_t top_k = wp.top_k;
    const float   temp  = wp.temp;
    const bool    plan  = wp.cost != nullptr;

    std::vector<float>   probs;
    std::vector<int32_t> sorted_idx;
    std::vector<float>   a;      // planner: acceptance predictions for positions 1..n_pos (0-based)

    // Selector-chain idea from the Muse Glimmer 1.5 sm_86 engine (alesha-pro, MIT): score each position's candidates
    // given the predecessor candidate and walk the chain. That engine takes the per-row argmax; with the full k x k
    // lattice at hand this takes the best whole path (still one proposal, so verification stays exact).
    if (wp.viterbi && !wp.sample && !plan && !cand_out && wp.p_min <= 0.0f && n_pos >= 1 && top_k >= 1) {
        const size_t K = (size_t) top_k;
        std::vector<float>   dp(K), dp2(K);
        std::vector<int32_t> back((size_t) n_pos * K, 0);
        std::vector<float>   lsm(K);
        auto log_softmax_row = [&](const float * sc) {
            const float t  = (std::isfinite(temp) && temp > 0.0f) ? temp : 1.0f;
            const float mx = *std::max_element(sc, sc + K);
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                sum += std::exp((sc[k] - mx) / t);
            }
            const float lz = std::log(sum);
            for (size_t k = 0; k < K; ++k) {
                lsm[k] = (sc[k] - mx) / t - lz;
            }
        };
        {
            log_softmax_row(lattice + stride + K); // row 1: predecessor 0 holds the anchor's scores
            for (size_t k = 0; k < K; ++k) {
                dp[k] = lsm[k];
            }
        }
        for (int32_t i = 2; i <= n_pos; ++i) {
            const float * scores = lattice + (size_t) i * stride + K;
            std::fill(dp2.begin(), dp2.end(), -INFINITY);
            for (size_t j = 0; j < K; ++j) {
                log_softmax_row(scores + j * K);
                for (size_t k = 0; k < K; ++k) {
                    const float v = dp[j] + lsm[k];
                    if (v > dp2[k]) { // first maximum wins ties, as the argmax chain does
                        dp2[k] = v;
                        back[(size_t) (i - 1) * K + k] = (int32_t) j;
                    }
                }
            }
            dp.swap(dp2);
        }
        int32_t cur = (int32_t) std::distance(dp.begin(), std::max_element(dp.begin(), dp.end()));
        std::vector<int32_t> path((size_t) n_pos);
        for (int32_t i = n_pos; i >= 1; --i) {
            path[(size_t) i - 1] = cur;
            cur = back[(size_t) (i - 1) * K + (size_t) cur];
        }
        for (int32_t i = 1; i <= n_pos; ++i) {
            out.push_back((llama_token) (lattice + (size_t) i * stride)[path[(size_t) i - 1]]);
        }
        return;
    }

    if (plan) {
        a.assign(n_pos, 0.0f);
    }

    int32_t predecessor = 0;
    for (int32_t i = 1; i <= n_pos; ++i) {
        const float * row    = lattice + (size_t) i * stride;
        const float * scores = row + top_k + (size_t) predecessor * top_k;

        if (plan) {
            // forecast positions i..n_pos along the argmax chain from the token drafted at i - 1; positions < i keep
            // the predictions of the tokens actually drafted there
            int32_t pf = predecessor;
            for (int32_t j = i; j <= n_pos; ++j) {
                const float * rj = lattice + (size_t) j * stride;
                int32_t am = 0;
                const float c = common_lattice_top_prob(rj + top_k + (size_t) pf * top_k, top_k, temp, &am);
                a[j - 1] = std::min(1.0f, (wp.calib ? wp.calib->beta(j - 1) : 1.0f) * c);
                pf = am;
            }
            const int32_t best = common_lattice_best_len(a.data(), n_pos, std::max(i - 1, wp.l_min), *wp.cost);
            if (best < i) {
                break;
            }
        }

        predecessor = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
        if (wp.p_min > 0.0f || wp.sample || plan || cand_out) {
            // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
            probs.resize(top_k);
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                sum += probs[k];
            }
            if (1.0f / sum < wp.p_min) {
                break;
            }
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] /= sum;
            }
        }
        if (wp.sample && (wp.f_top_k > 0 || wp.f_top_p < 1.0f || wp.f_min_p > 0.0f)) {
            // rank by probability (ties: lower slot first); keep rank < top_k, mass before <= top_p, p >= min_p * p_max
            sorted_idx.resize(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                sorted_idx[k] = k;
            }
            std::stable_sort(sorted_idx.begin(), sorted_idx.end(), [&probs](int32_t x, int32_t y) { return probs[x] > probs[y]; });
            const float p_max = probs[sorted_idx[0]];
            float before = 0.0f, kept = 0.0f;
            for (int32_t r = 0; r < top_k; ++r) {
                const int32_t k = sorted_idx[r];
                const bool keep = r == 0 || ((wp.f_top_k <= 0 || r < wp.f_top_k) && before <= wp.f_top_p && probs[k] >= wp.f_min_p * p_max);
                before += probs[k];
                probs[k] = keep ? probs[k] : 0.0f;
                kept += probs[k];
            }
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] /= kept;
            }
        }
        if (wp.sample) {
            GGML_ASSERT(rng != nullptr);
            // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
            sorted_idx.resize(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                sorted_idx[k] = k;
            }
            std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t x, int32_t y) { return row[x] < row[y]; });

            // a round-off overshoot keeps the argmax, which has q > 0
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng);
            for (const int32_t k : sorted_idx) {
                u -= probs[k];
                if (u < 0.0) {
                    predecessor = k;
                    break;
                }
            }

            if (q_out) {
                auto & q = q_out->emplace_back();
                q.reserve(top_k);
                for (int32_t k = 0; k < top_k; ++k) {
                    q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                }
            }
        }
        if (cand_out) {
            auto & c = cand_out->emplace_back();
            c.reserve(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                c.push_back({ (llama_token) row[k], scores[k], probs[k] });
            }
        }
        if (plan) {
            const float c = probs[predecessor];
            a[i - 1] = std::min(1.0f, (wp.calib ? wp.calib->beta(i - 1) : 1.0f) * c);
            if (conf_out) {
                conf_out->push_back(c);
            }
        }
        out.push_back((llama_token) row[predecessor]);
    }
}

// Lossless two-tier acceptance-EMA width switch for lattice drafters (LLAMA_DSPINE_ADAPT_B=1).
// Uses only past verified acceptance counts so the draft length never depends on current draws.
struct common_dspine_adapt_params {
    int32_t lo       = 7;
    int32_t hi       = 15;
    float   alpha    = 0.20f;
    float   up       = 4.0f;
    float   dn       = 3.2f;
    bool    start_hi = false;
};

struct common_dspine_adapt {
    int32_t cur       = 7;
    float   ema       = 3.6f;
    int64_t n_updates = 0;
    int64_t n_switches = 0;

    void reset(const common_dspine_adapt_params & cfg) {
        cur        = cfg.start_hi ? cfg.hi : cfg.lo;
        ema        = cfg.start_hi ? cfg.up : 0.5f * (cfg.up + cfg.dn);
        n_updates  = 0;
        n_switches = 0;
    }

    int32_t update(const common_dspine_adapt_params & cfg, int32_t n_drafted, int32_t n_accepted) {
        if (n_drafted <= 0) {
            return cur;
        }
        const int32_t acc = std::max<int32_t>(0, std::min(n_accepted, n_drafted));
        ema += cfg.alpha * ((float) acc - ema);
        n_updates++;
        const int32_t prev = cur;
        if (cur == cfg.lo && ema >= cfg.up) {
            cur = cfg.hi;
        } else if (cur == cfg.hi && ema < cfg.dn) {
            cur = cfg.lo;
        }
        if (cur != prev) {
            n_switches++;
        }
        return cur;
    }
};
