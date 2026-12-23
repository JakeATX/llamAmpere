#pragma once
// Top-K agreement and sampler-aware Expected Acceptance Rate (EAR) metrics for the KL-divergence scorer.
//
//   KL@K         KL(base || q) over the base model's K most likely tokens, both distributions renormalized over those K.
//   EAR@K        sum over the same K tokens of min(p, q), both renormalized: the acceptance rate a speculative-sampling
//                verifier (the base model) would give a drafter that samples from q, restricted to those K tokens.
//                1 = identical predictions.
//   AGREE@K      |top-K(base) intersect top-K(q)| / K: set overlap of the two top-K sets, order ignored.
//   EAR          sum over the whole vocabulary of min(p, q) = 1 - total variation distance (no renormalization).
//   EAR_sampler  apply the runtime sampler (top-k, temp, min-p, top-p, renorm) independently to BOTH distributions,
//                then sum min(p_s, q_s) over the intersection of their supports.
//
// Header-only and free of llama.cpp types so that tests/test-kld-topk.cpp can check it against hand-made distributions.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace kld_topk {

constexpr int K = 10;
constexpr int MAX_SAMPLER_K = 256;

// Running top-N of log-probs or logits, largest first. Ties keep the lower token id (pushes come in id order and only
// a strictly larger value moves ahead of an equal one).
template <int N>
struct top_k_n {
    int   n = 0;
    int   id[N];
    float lp[N];

    void push(int i, float v) {
        if (n == N && !(v > lp[N - 1])) {
            return;
        }
        int j = n < N ? n++ : N - 1;
        while (j > 0 && v > lp[j - 1]) {
            id[j] = id[j - 1];
            lp[j] = lp[j - 1];
            --j;
        }
        id[j] = i;
        lp[j] = v;
    }
};

using top_k = top_k_n<K>;

// One token's term of the full-vocabulary EAR: min(p, q) from natural log-probs.
inline float accept(float lp_base, float lp_q) {
    return expf(lp_base < lp_q ? lp_base : lp_q);
}

struct result {
    double kl  = 0.0; // KL@N
    double ear = 0.0; // EAR@N
};

// lp_base[k], lp_q[k]: natural log-probs of the same n tokens under base and q (any common offset per side is fine:
// both sides are renormalized over the n tokens).
inline result over(const float * lp_base, const float * lp_q, int n) {
    result r;
    if (n <= 0) {
        return r;
    }
    double mb = lp_base[0], mq = lp_q[0];
    for (int k = 1; k < n; ++k) {
        mb = lp_base[k] > mb ? lp_base[k] : mb;
        mq = lp_q[k]    > mq ? lp_q[k]    : mq;
    }
    double sb = 0.0, sq = 0.0;
    for (int k = 0; k < n; ++k) {
        sb += exp(lp_base[k] - mb);
        sq += exp(lp_q[k]    - mq);
    }
    const double lb = mb + log(sb), lq = mq + log(sq);
    for (int k = 0; k < n; ++k) {
        const double a = lp_base[k] - lb, b = lp_q[k] - lq;
        const double p = exp(a), q = exp(b);
        r.kl  += p * (a - b);
        r.ear += p < q ? p : q;
    }
    return r;
}

// AGREE@N: set overlap of two top-N id lists (each list has distinct ids), divided by N
template <int N>
inline double agree_n(const top_k_n<N> & a, const top_k_n<N> & b) {
    int hit = 0;
    for (int i = 0; i < a.n; ++i) {
        for (int j = 0; j < b.n; ++j) {
            hit += a.id[i] == b.id[j];
        }
    }
    return (double) hit / N;
}

inline double agree(const top_k & a, const top_k & b) {
    return agree_n<K>(a, b);
}

// Runtime sampler parameters for sampler-aware EAR.
struct sampler_params {
    int    top_k = 20;
    double temp  = 1.0;
    double top_p = 0.95;
    double min_p = 0.0;
};

struct sampler_dist {
    int    n = 0;
    int    id[MAX_SAMPLER_K];
    double p[MAX_SAMPLER_K];
};

// Apply runtime sampler (top-k, temperature, min-p, top-p, renormalize) to a descending top-M candidate list.
// vals[0..n_in-1] may be raw logits or log-probs (any additive constant cancels).
inline sampler_dist apply_sampler_from_sorted(
        const int * ids,
        const double * vals,
        int n_in,
        const sampler_params & sp) {
    sampler_dist out;
    if (n_in <= 0 || !ids || !vals) {
        return out;
    }
    int k_lim = n_in;
    if (sp.top_k > 0 && sp.top_k < k_lim) {
        k_lim = sp.top_k;
    }
    if (k_lim > MAX_SAMPLER_K) {
        k_lim = MAX_SAMPLER_K;
    }
    const double inv_t = (sp.temp > 1e-6) ? (1.0 / sp.temp) : 1.0;

    // Softmax over top-k_lim candidates (vals[0] is max since sorted descending).
    const double v0 = vals[0];
    double sum_e = 0.0;
    for (int i = 0; i < k_lim; ++i) {
        const double w = exp((vals[i] - v0) * inv_t);
        out.id[i] = ids[i];
        out.p[i]  = w;
        sum_e += w;
    }
    if (!(sum_e > 0.0)) {
        out.n = 1;
        out.id[0] = ids[0];
        out.p[0]  = 1.0;
        return out;
    }
    for (int i = 0; i < k_lim; ++i) {
        out.p[i] /= sum_e;
    }

    // min-p filter (relative to top-1 prob; always keep at least 1 token).
    int keep = k_lim;
    if (sp.min_p > 0.0) {
        const double thresh = sp.min_p * out.p[0];
        keep = 1;
        while (keep < k_lim && out.p[keep] >= thresh) {
            ++keep;
        }
    }

    // top-p (nucleus) filter: keep minimal prefix whose cumulative mass >= top_p (always keep >= 1).
    if (sp.top_p > 0.0 && sp.top_p < 1.0 && keep > 1) {
        double cum = 0.0;
        int nuc = 0;
        for (int i = 0; i < keep; ++i) {
            cum += out.p[i];
            nuc = i + 1;
            if (cum >= sp.top_p) {
                break;
            }
        }
        keep = nuc;
    }

    // Final renormalization over surviving support.
    double renorm = 0.0;
    for (int i = 0; i < keep; ++i) {
        renorm += out.p[i];
    }
    if (renorm > 0.0) {
        for (int i = 0; i < keep; ++i) {
            out.p[i] /= renorm;
        }
    } else {
        keep = 1;
        out.p[0] = 1.0;
    }
    out.n = keep;
    return out;
}

template <int N>
inline sampler_dist apply_sampler_from_topk(const top_k_n<N> & tk, const sampler_params & sp) {
    double vals[N];
    for (int i = 0; i < tk.n; ++i) {
        vals[i] = (double) tk.lp[i];
    }
    return apply_sampler_from_sorted(tk.id, vals, tk.n, sp);
}

// Single-pass top-k selection + runtime sampler transform from a full-vocab logit or log-prob array.
template <typename Scalar>
inline sampler_dist apply_sampler(const Scalar * logits, int n_vocab, const sampler_params & sp) {
    sampler_dist out;
    if (!logits || n_vocab <= 0) {
        return out;
    }
    int k_cap = (sp.top_k > 0 && sp.top_k <= MAX_SAMPLER_K) ? sp.top_k : MAX_SAMPLER_K;
    if (k_cap > n_vocab) {
        k_cap = n_vocab;
    }
    int    ids[MAX_SAMPLER_K];
    double vals[MAX_SAMPLER_K];
    int    n = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const double v = (double) logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        if (n == k_cap && !(v > vals[k_cap - 1])) {
            continue;
        }
        int j = n < k_cap ? n++ : k_cap - 1;
        while (j > 0 && v > vals[j - 1]) {
            ids[j]  = ids[j - 1];
            vals[j] = vals[j - 1];
            --j;
        }
        ids[j]  = i;
        vals[j] = v;
    }
    return apply_sampler_from_sorted(ids, vals, n, sp);
}

// Sampler-aware EAR = sum_{v in supp(p) intersect supp(q)} min(p_v, q_v).
inline double sampler_ear(const sampler_dist & p, const sampler_dist & q) {
    double acc = 0.0;
    for (int i = 0; i < p.n; ++i) {
        const int tid = p.id[i];
        for (int j = 0; j < q.n; ++j) {
            if (q.id[j] == tid) {
                acc += p.p[i] < q.p[j] ? p.p[i] : q.p[j];
                break;
            }
        }
    }
    return acc;
}

// Tail-lumped mass-clipped KL divergence (non-renormalized).
// Given a reference support S (e.g., base top-K or nucleus covering >= tau mass),
// collapses the complement V \ S into one tail bucket so probability mass leaking
// outside S is explicitly penalized:
//   KL_lumped(p || q; S) = sum_{i in S} p_i * (lp_i - lq_i) + p_tail * log(p_tail / q_tail).
// By the data-processing inequality, for nested supports S1 subset S2 subset V:
//   0 <= KL_lumped(S1) <= KL_lumped(S2) <= KL_full.
constexpr double LUMPED_KL_MIN_PROB = 1e-300;
constexpr double LUMPED_KL_MIN_LOGQ = -690.7755278982137; // std::log(LUMPED_KL_MIN_PROB)

inline double lumped_kl_over(
        const double * lp_base,
        const double * lp_q,
        int n,
        bool has_explicit_tail = false,
        double p_tail_in = 0.0,
        double q_tail_in = 0.0) {
    if (n <= 0 || !lp_base || !lp_q) {
        return 0.0;
    }
    double kl = 0.0;
    double sum_p = 0.0;
    double sum_q = 0.0;
    for (int k = 0; k < n; ++k) {
        const double lb = lp_base[k];
        const double lq = lp_q[k];
        if (std::isnan(lb) || std::isnan(lq) || lb == INFINITY || lq == INFINITY) {
            return NAN;
        }
        const double p = (lb == -INFINITY) ? 0.0 : std::exp(lb);
        if (!has_explicit_tail) {
            sum_p += p;
            sum_q += (lq == -INFINITY) ? 0.0 : std::exp(lq);
        }
        if (p > 0.0 && lb != lq) {
            if (lq == -INFINITY) {
                if (lb > LUMPED_KL_MIN_LOGQ) {
                    kl += p * (lb - LUMPED_KL_MIN_LOGQ);
                }
            } else {
                kl += p * (lb - lq);
            }
        }
    }
    if (has_explicit_tail && (!std::isfinite(p_tail_in) || !std::isfinite(q_tail_in) || p_tail_in < 0.0 || q_tail_in < 0.0)) {
        return NAN;
    }
    const double p_tail = has_explicit_tail ? p_tail_in : (sum_p < 1.0 ? 1.0 - sum_p : 0.0);
    const double q_tail = has_explicit_tail ? q_tail_in : (sum_q < 1.0 ? 1.0 - sum_q : 0.0);
    if (p_tail > 0.0 && p_tail != q_tail) {
        if (q_tail > 0.0) {
            kl += p_tail * (std::log(p_tail) - std::log(q_tail));
        } else if (p_tail > LUMPED_KL_MIN_PROB) {
            kl += p_tail * (std::log(p_tail) - LUMPED_KL_MIN_LOGQ);
        }
    }
    if (kl < 0.0 && kl > -1e-12) {
        kl = 0.0;
    }
    return kl;
}

struct mass_kl_result {
    double kl_top20  = 0.0;
    double kl_top100 = 0.0;
    double kl_p95    = 0.0;
    double kl_p99    = 0.0;
};

namespace detail {

inline bool has_nonfinite_logp(const double * lp_base, const double * lp_q, int n_vocab) {
    for (int i = 0; i < n_vocab; ++i) {
        const double lb = lp_base[i];
        const double lq = lp_q[i];
        if (std::isnan(lb) || std::isnan(lq) || lb == INFINITY || lq == INFINITY) {
            return true;
        }
    }
    return false;
}

inline int nucleus_keep_count(const double * sorted_p, int n, double target_mass) {
    double cum = 0.0;
    for (int j = 0; j < n; ++j) {
        cum += sorted_p[j];
        if (cum >= target_mass) {
            return j + 1;
        }
    }
    return n;
}

inline void sort_vocab_by_base_desc(const double * lp_base, int n_vocab, std::vector<int> & order) {
    order.resize(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [lp_base](int a, int b) {
        if (lp_base[a] != lp_base[b]) {
            return lp_base[a] > lp_base[b];
        }
        return a < b;
    });
}

} // namespace detail

// Compute kl_top20, kl_top100, kl_p95, kl_p99 in one pass over normalized full-vocabulary natural log-probs.
// Fast path handles peaked distributions (top-100 mass >= 0.99) with zero heap allocation.
inline mass_kl_result compute_mass_kl(const double * lp_base, const double * lp_q, int n_vocab) {
    mass_kl_result out;
    if (n_vocab <= 0 || !lp_base || !lp_q) {
        return out;
    }
    constexpr int CAP = 100;
    int    top_id[CAP];
    double top_lb[CAP];
    int    n_top = 0;

    for (int i = 0; i < n_vocab; ++i) {
        const double lb = lp_base[i];
        const double lq = lp_q[i];
        if (std::isnan(lb) || std::isnan(lq) || lb == INFINITY || lq == INFINITY) {
            return {NAN, NAN, NAN, NAN};
        }
        if (n_top == CAP && !(lb > top_lb[CAP - 1])) {
            continue;
        }
        int j = n_top < CAP ? n_top++ : CAP - 1;
        while (j > 0 && lb > top_lb[j - 1]) {
            top_id[j] = top_id[j - 1];
            top_lb[j] = top_lb[j - 1];
            --j;
        }
        top_id[j] = i;
        top_lb[j] = lb;
    }

    double top_p[CAP];
    double top_q[CAP];
    double top_lq[CAP];
    double cum_p = 0.0;
    for (int j = 0; j < n_top; ++j) {
        const double lb = top_lb[j];
        const double lq = lp_q[top_id[j]];
        top_lq[j] = lq;
        top_p[j]  = (lb == -INFINITY) ? 0.0 : std::exp(lb);
        top_q[j]  = (lq == -INFINITY) ? 0.0 : std::exp(lq);
        cum_p    += top_p[j];
    }

    if (cum_p >= 0.99 || n_top == n_vocab) {
        int sorted_ids[CAP];
        for (int j = 0; j < n_top; ++j) {
            sorted_ids[j] = top_id[j];
        }
        std::sort(sorted_ids, sorted_ids + n_top);
        double p_tail_top = 0.0;
        double q_tail_top = 0.0;
        int ptr = 0;
        for (int i = 0; i < n_vocab; ++i) {
            if (ptr < n_top && sorted_ids[ptr] == i) {
                ++ptr;
                continue;
            }
            const double lb = lp_base[i];
            const double lq = lp_q[i];
            p_tail_top += (lb == -INFINITY) ? 0.0 : std::exp(lb);
            q_tail_top += (lq == -INFINITY) ? 0.0 : std::exp(lq);
        }
        double tail_p[CAP + 1];
        double tail_q[CAP + 1];
        tail_p[n_top] = p_tail_top;
        tail_q[n_top] = q_tail_top;
        for (int j = n_top - 1; j >= 0; --j) {
            tail_p[j] = tail_p[j + 1] + top_p[j];
            tail_q[j] = tail_q[j + 1] + top_q[j];
        }
        const int n20  = n_top < 20 ? n_top : 20;
        const int n100 = n_top;
        const int n95  = detail::nucleus_keep_count(top_p, n_top, 0.95);
        const int n99  = detail::nucleus_keep_count(top_p, n_top, 0.99);
        out.kl_top20  = lumped_kl_over(top_lb, top_lq, n20,  true, tail_p[n20],  tail_q[n20]);
        out.kl_top100 = lumped_kl_over(top_lb, top_lq, n100, true, tail_p[n100], tail_q[n100]);
        out.kl_p95    = lumped_kl_over(top_lb, top_lq, n95,  true, tail_p[n95],  tail_q[n95]);
        out.kl_p99    = lumped_kl_over(top_lb, top_lq, n99,  true, tail_p[n99],  tail_q[n99]);
        return out;
    }

    // Slow path for flat distributions where top-100 mass < 0.99.
    std::vector<int> order;
    detail::sort_vocab_by_base_desc(lp_base, n_vocab, order);
    std::vector<double> ord_lb(n_vocab), ord_lq(n_vocab), ord_p(n_vocab), tail_p(n_vocab + 1), tail_q(n_vocab + 1);
    tail_p[n_vocab] = 0.0;
    tail_q[n_vocab] = 0.0;
    for (int j = 0; j < n_vocab; ++j) {
        const int id = order[j];
        ord_lb[j] = lp_base[id];
        ord_lq[j] = lp_q[id];
        ord_p[j]  = (ord_lb[j] == -INFINITY) ? 0.0 : std::exp(ord_lb[j]);
    }
    for (int j = n_vocab - 1; j >= 0; --j) {
        const double lq = ord_lq[j];
        tail_p[j] = tail_p[j + 1] + ord_p[j];
        tail_q[j] = tail_q[j + 1] + ((lq == -INFINITY) ? 0.0 : std::exp(lq));
    }
    const int n20  = n_vocab < 20  ? n_vocab : 20;
    const int n100 = n_vocab < 100 ? n_vocab : 100;
    const int n95  = detail::nucleus_keep_count(ord_p.data(), n_vocab, 0.95);
    const int n99  = detail::nucleus_keep_count(ord_p.data(), n_vocab, 0.99);
    out.kl_top20  = lumped_kl_over(ord_lb.data(), ord_lq.data(), n20,  true, tail_p[n20],  tail_q[n20]);
    out.kl_top100 = lumped_kl_over(ord_lb.data(), ord_lq.data(), n100, true, tail_p[n100], tail_q[n100]);
    out.kl_p95    = lumped_kl_over(ord_lb.data(), ord_lq.data(), n95,  true, tail_p[n95],  tail_q[n95]);
    out.kl_p99    = lumped_kl_over(ord_lb.data(), ord_lq.data(), n99,  true, tail_p[n99],  tail_q[n99]);
    return out;
}

inline double kl_topk_lumped(const double * lp_base, const double * lp_q, int n_vocab, int k) {
    if (n_vocab <= 0 || k <= 0 || !lp_base || !lp_q) {
        return 0.0;
    }
    if (detail::has_nonfinite_logp(lp_base, lp_q, n_vocab)) {
        return NAN;
    }
    std::vector<int> order;
    detail::sort_vocab_by_base_desc(lp_base, n_vocab, order);
    const int keep = k < n_vocab ? k : n_vocab;
    std::vector<double> head_lb(keep), head_lq(keep);
    for (int j = 0; j < keep; ++j) {
        const int id = order[j];
        head_lb[j] = lp_base[id];
        head_lq[j] = lp_q[id];
    }
    double p_tail = 0.0, q_tail = 0.0;
    for (int j = keep; j < n_vocab; ++j) {
        const int id = order[j];
        const double lb = lp_base[id];
        const double lq = lp_q[id];
        p_tail += (lb == -INFINITY) ? 0.0 : std::exp(lb);
        q_tail += (lq == -INFINITY) ? 0.0 : std::exp(lq);
    }
    return lumped_kl_over(head_lb.data(), head_lq.data(), keep, true, p_tail, q_tail);
}

inline double kl_nucleus_lumped(const double * lp_base, const double * lp_q, int n_vocab, double target_mass) {
    if (n_vocab <= 0 || !lp_base || !lp_q) {
        return 0.0;
    }
    if (!std::isfinite(target_mass) || target_mass <= 0.0 || target_mass > 1.0) {
        return NAN;
    }
    if (detail::has_nonfinite_logp(lp_base, lp_q, n_vocab)) {
        return NAN;
    }
    std::vector<int> order;
    detail::sort_vocab_by_base_desc(lp_base, n_vocab, order);
    std::vector<double> ord_lb(n_vocab), ord_lq(n_vocab), ord_p(n_vocab);
    for (int j = 0; j < n_vocab; ++j) {
        const int id = order[j];
        ord_lb[j] = lp_base[id];
        ord_lq[j] = lp_q[id];
        ord_p[j]  = (ord_lb[j] == -INFINITY) ? 0.0 : std::exp(ord_lb[j]);
    }
    const int keep = detail::nucleus_keep_count(ord_p.data(), n_vocab, target_mass);
    double p_tail = 0.0, q_tail = 0.0;
    for (int j = keep; j < n_vocab; ++j) {
        const double lq = ord_lq[j];
        p_tail += ord_p[j];
        q_tail += (lq == -INFINITY) ? 0.0 : std::exp(lq);
    }
    return lumped_kl_over(ord_lb.data(), ord_lq.data(), keep, true, p_tail, q_tail);
}

inline double kl_top20(const double * lp_base, const double * lp_q, int n_vocab) {
    return (n_vocab <= 0 || !lp_base || !lp_q) ? 0.0 : compute_mass_kl(lp_base, lp_q, n_vocab).kl_top20;
}

inline double kl_top100(const double * lp_base, const double * lp_q, int n_vocab) {
    return (n_vocab <= 0 || !lp_base || !lp_q) ? 0.0 : compute_mass_kl(lp_base, lp_q, n_vocab).kl_top100;
}

inline double kl_p95(const double * lp_base, const double * lp_q, int n_vocab) {
    return (n_vocab <= 0 || !lp_base || !lp_q) ? 0.0 : compute_mass_kl(lp_base, lp_q, n_vocab).kl_p95;
}

inline double kl_p99(const double * lp_base, const double * lp_q, int n_vocab) {
    return (n_vocab <= 0 || !lp_base || !lp_q) ? 0.0 : compute_mass_kl(lp_base, lp_q, n_vocab).kl_p99;
}

} // namespace kld_topk
