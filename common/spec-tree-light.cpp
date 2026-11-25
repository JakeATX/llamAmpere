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
    static const int32_t mode = [] { const char * e = getenv("LLAMA_SPEC_TREE_LIGHT_CHECK"); return e ? std::max(0, std::min(2, atoi(e))) : 0; }();
    return mode;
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
