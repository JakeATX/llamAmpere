#include "spec-tree-ctx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void spec_tree_ctx_pair(const char * name, double & a, double & b) {
    const char * e = std::getenv(name);
    double x = 0.0, y = 0.0;
    if (e && std::sscanf(e, "%lf,%lf", &x, &y) == 2 && std::isfinite(x) && std::isfinite(y) && x >= 0.0 && y >= 0.0) {
        a = x;
        b = y;
    }
}

const common_spec_tree_ctx_cfg & common_spec_tree_ctx() {
    static const common_spec_tree_ctx_cfg cfg = [] {
        common_spec_tree_ctx_cfg c;
        const char * e = std::getenv("LLAMA_SPEC_TREE_CTX");
        c.on = e && std::atoi(e) != 0;
        spec_tree_ctx_pair("LLAMA_SPEC_TREE_CTX_GROW", c.grow_lo, c.grow_hi);
        double lo = (double) c.ctx_lo, hi = (double) c.ctx_hi;
        spec_tree_ctx_pair("LLAMA_SPEC_TREE_CTX_RANGE", lo, hi);
        if (hi > lo) {
            c.ctx_lo = (int64_t) lo;
            c.ctx_hi = (int64_t) hi;
        }
        spec_tree_ctx_pair("LLAMA_SPEC_TREE_CTX_ROW_MS", c.ms_lo, c.ms_hi);
        if (const char * b = std::getenv("LLAMA_SPEC_TREE_CTX_BUDGET_MS")) {
            const double v = std::atof(b);
            if (std::isfinite(v) && v >= 0.0) {
                c.budget_ms = v;
            }
        }
        return c;
    }();
    return cfg;
}

static double spec_tree_ctx_frac(const common_spec_tree_ctx_cfg & cfg, int64_t n_past) {
    return (double) (n_past - cfg.ctx_lo) / (double) (cfg.ctx_hi - cfg.ctx_lo);
}

double common_spec_tree_ctx_min_reach(const common_spec_tree_ctx_cfg & cfg, int64_t n_past) {
    const double f = std::min(1.0, std::max(0.0, spec_tree_ctx_frac(cfg, n_past)));
    return cfg.grow_lo + f*(cfg.grow_hi - cfg.grow_lo);
}

double common_spec_tree_ctx_row_ms(const common_spec_tree_ctx_cfg & cfg, int64_t n_past) {
    // linear in the context (attention reads every cell for each row), extrapolated past ctx_hi, floored at ctx_lo
    const double f = std::max(0.0, spec_tree_ctx_frac(cfg, n_past));
    return std::max(1e-3, cfg.ms_lo + f*(cfg.ms_hi - cfg.ms_lo));
}

int32_t common_spec_tree_ctx_max_rows(const common_spec_tree_ctx_cfg & cfg, int64_t n_past) {
    const double n = std::floor(cfg.budget_ms / common_spec_tree_ctx_row_ms(cfg, n_past));
    return (int32_t) std::max(0.0, std::min(n, 4096.0));
}
