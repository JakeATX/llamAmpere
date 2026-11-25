#include "spec-tree-light.h"

#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

static float env_float(const char * name, float def, float lo, float hi) {
    const char * e = getenv(name);
    if (!e || !*e) {
        return def;
    }
    const float v = (float) atof(e);
    return std::isfinite(v) ? std::min(hi, std::max(lo, v)) : def;
}

bool common_spec_tree_light() {
    static const bool on = [] { const char * e = getenv("LLAMA_SPEC_TREE_LIGHT"); return e && atoi(e) > 0; }();
    return on && common_spec_tree_paths() == 0;
}

bool common_spec_tree_any() {
    return common_spec_tree_paths() > 0 || common_spec_tree_light();
}

int32_t common_spec_tree_light_rows() {
    static const int32_t n = (int32_t) env_float("LLAMA_SPEC_TREE_LIGHT_ROWS", 8.0f, 3.0f, 64.0f);
    return n;
}

float common_spec_tree_light_min() {
    static const float v = env_float("LLAMA_SPEC_TREE_LIGHT_MIN", 0.02f, 0.0f, 1.0f);
    return v;
}

float common_spec_tree_light_acc() {
    static const float v = env_float("LLAMA_SPEC_TREE_LIGHT_ACC", 0.8f, 0.01f, 0.99f);
    return v;
}

int32_t common_spec_tree_light_check() {
    static const int32_t mode = [] { const char * e = getenv("LLAMA_SPEC_TREE_LIGHT_CHECK"); return e ? std::max(0, std::min(3, atoi(e))) : 0; }();
    return mode;
}

common_spec_tree_light_cmp common_spec_tree_light_compare(const float * ref, const float * other, size_t n) {
    common_spec_tree_light_cmp res;
    if (ref == nullptr || other == nullptr || n == 0) {
        res.kld         = INFINITY;
        res.dmax        = INFINITY;
        res.n_nonfinite = n;
        return res;
    }

    double ma = -INFINITY, mb = -INFINITY;
    float  dmax = 0.0f;
    size_t a0 = 0, a1 = 0;
    bool   has_fin = false;

    for (size_t i = 0; i < n; ++i) {
        const float r = ref[i];
        const float o = other[i];
        const bool r_fin = std::isfinite(r);
        const bool o_fin = std::isfinite(o);
        if (r_fin && o_fin) {
            if (!has_fin) {
                a0 = i;
                a1 = i;
                has_fin = true;
            } else {
                if (o > other[a0]) {
                    a0 = i;
                }
                if (r > ref[a1]) {
                    a1 = i;
                }
            }
            ma = std::max(ma, (double) r);
            mb = std::max(mb, (double) o);
            dmax = std::max(dmax, std::fabs(r - o));
            res.n_finite += 1;
        } else if (std::isinf(r) && r < 0.0f && std::isinf(o) && o < 0.0f) {
            continue; // masked in both rows
        } else {
            res.n_nonfinite += 1; // NaN, +inf, or finite in exactly one row
        }
    }

    if (res.n_finite == 0) {
        if (res.n_nonfinite == 0) {
            res.n_nonfinite = n; // all -inf in both rows: no valid distribution
        }
        res.kld  = INFINITY;
        res.dmax = INFINITY;
        return res;
    }
    if (res.n_nonfinite > 0) {
        res.kld  = INFINITY;
        res.dmax = INFINITY;
        return res;
    }

    double za = 0.0, zb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(ref[i]) && std::isfinite(other[i])) {
            za += std::exp((double) ref[i] - ma);
            zb += std::exp((double) other[i] - mb);
        }
    }
    const double la = ma + std::log(za), lb = mb + std::log(zb);
    double kld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(ref[i]) && std::isfinite(other[i])) {
            const double pa = (double) ref[i] - la;
            kld += std::exp(pa) * (pa - ((double) other[i] - lb));
        }
    }
    res.kld         = std::isfinite(kld) ? std::max(0.0, kld) : INFINITY;
    res.dmax        = dmax;
    res.argmax_same = a0 == a1;
    return res;
}

double common_spec_tree_light_kld(const float * ref, const float * other, size_t n) {
    return common_spec_tree_light_compare(ref, other, n).kld;
}

bool common_spec_tree_light_logits_finite(const float * logits, size_t n) {
    if (logits == nullptr || n == 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            return false;
        }
    }
    return true;
}

common_spec_tree_leaf common_spec_tree_light_pick(const common_spec_tree_marg & m, size_t n_depth, float acc, float min_gain) {
    common_spec_tree_leaf best;
    if (n_depth == 0 || m.chain.size() < n_depth || m.cand.size() < n_depth) {
        return best;
    }
    float reach = 1.0f; // the chain's tokens before this depth were all accepted
    for (size_t d = 0; d < n_depth; ++d, reach *= acc) {
        float       p_chain = -1.0f;
        float       p_alt   = 0.0f;
        llama_token alt     = LLAMA_TOKEN_NULL;
        for (const auto & c : m.cand[d]) {
            if (c.id == m.chain[d]) {
                p_chain = c.p;
            } else if (std::isfinite(c.p) && (c.p > p_alt || (c.p == p_alt && alt != LLAMA_TOKEN_NULL && c.id < alt))) {
                p_alt = c.p;
                alt   = c.id;
            }
        }
        if (p_chain < 0.0f || alt == LLAMA_TOKEN_NULL || p_alt <= 0.0f) {
            continue; // the chain's token is not a candidate here, or it is the only one
        }
        const float rest = std::max(1.0f - p_chain, p_alt);
        const float gain = reach * (1.0f - acc) * p_alt / rest;
        if (gain > best.gain) {
            best.depth = (int32_t) d;
            best.token = alt;
            best.gain  = gain;
        }
    }
    if (best.gain < min_gain) {
        best = common_spec_tree_leaf();
    }
    return best;
}

llama_token common_spec_tree_light_extend(struct common_sampler * gsmpl, struct llama_context * ctx, int32_t row) {
    const llama_token y = common_sampler_sample(gsmpl, ctx, row);
    common_sampler_accept(gsmpl, y, true);
    return y;
}
