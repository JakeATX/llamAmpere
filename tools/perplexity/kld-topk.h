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

#include <cmath>
#include <cstddef>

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

} // namespace kld_topk
