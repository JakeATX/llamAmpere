#include "spec-xtree.h"

#include "ggml-defaults.h"
#include "sampling-hash.h"
#include "spec-lattice.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>

static std::atomic<int> g_xtree_force{0};

static std::string string_format_xt(const char * fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf, (size_t) std::max(0, std::min(n, (int) sizeof(buf) - 1)));
}

void common_spec_xtree_force(bool on) {
    g_xtree_force.store(on ? 1 : 0);
}

bool common_spec_xtree_on() {
    static const bool env = [] {
        const char * e = std::getenv("LLAMA_SPEC_XTREE");
        return e && std::atoi(e) != 0;
    }();
    return env || g_xtree_force.load() != 0;
}

bool common_spec_xtree_mu_on() {
    static const bool on = [] {
        if (ggml_defaults_legacy()) {
            return false;
        }
        const char * e = std::getenv("LLAMA_SPEC_XTREE_MU");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0; // opt-in for v0.9.4.1 (=1)
    }();
    return on;
}

int32_t common_spec_xtree_mu_max_users() {
    static const int32_t max_u = [] {
        if (const char * em = std::getenv("LLAMA_SPEC_XTREE_MU_MAX_USERS"); em && *em) {
            return std::max(1, std::atoi(em));
        }
        if (const char * e = std::getenv("LLAMA_SPEC_XTREE_MU"); e && *e && std::atoi(e) > 0) {
            return INT32_MAX; // explicit opt-in enables 4+ users too
        }
        return 3; // 4+ users held opt-in pending 4u ABBA vs v0.9.4
    }();
    return max_u;
}

int32_t common_spec_xtree_mu_rows(int32_t n_users) {
    const auto & cfg = common_spec_xtree_get_cfg();
    static const int32_t env_r = [] {
        const char * e = std::getenv("LLAMA_SPEC_XTREE_MU_ROWS");
        if (e == nullptr || *e == '\0') {
            return 0;
        }
        return std::atoi(e);
    }();
    if (env_r > 0) {
        return std::max(4, std::min(cfg.max_rows, env_r));
    }
    const int32_t u = std::max(2, n_users);
    if (u >= 5 && common_spec_mu_fair_on()) {
        const int32_t max_m = common_spec_mu_batch_max_m(u);
        const int32_t r = std::max(4, std::min(8, max_m / u));
        return std::min(cfg.max_rows, r);
    }
    const int32_t r = std::max(4, std::min(8, 16 / u));
    return std::min(cfg.max_rows, r);
}

static float xtree_env_f(const char * name, float def, float lo, float hi) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def;
    }
    char * end = nullptr;
    const float v = std::strtof(e, &end);
    if (end == e || !std::isfinite(v)) {
        return def;
    }
    return std::max(lo, std::min(hi, v));
}

const common_spec_xtree_cfg & common_spec_xtree_get_cfg() {
    static const common_spec_xtree_cfg cfg = [] {
        common_spec_xtree_cfg c;
        // wide64 off: step 8, rows up to 32 (unchanged); on: step 4, rows up to 64 by default
        const bool  wide     = common_spec_wide64_on();
        const float rows_cap = wide ? (float) COMMON_SPEC_XTREE_WIDE_MAX_ROWS : 32.0f;
        c.row_step   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_ROW_STEP", wide ? 4.0f : 8.0f, 4.0f, 8.0f);
        c.row_step   = (c.row_step <= 4) ? 4 : 8;
        c.max_rows   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_ROWS", rows_cap, 8.0f, rows_cap);
        c.max_rows   = std::max(8, c.max_rows / c.row_step * c.row_step);
        c.min_rows   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_MIN_ROWS", 8.0f, 8.0f, rows_cap);
        c.min_rows   = std::min(c.max_rows, std::max(8, c.min_rows / c.row_step * c.row_step));
        c.max_fixed  = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_FIXED", 3.0f, 0.0f, 16.0f);
        c.suffix     = xtree_env_f("LLAMA_SPEC_XTREE_SUFFIX", 1.0f, 0.0f, 1.0f) != 0.0f;
        c.suffix_scan = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_SUFFIX_SCAN", 256.0f, 1.0f, 4096.0f);
        c.pad        = xtree_env_f("LLAMA_SPEC_XTREE_PAD", 1.0f, 0.0f, 1.0f) != 0.0f;
        c.grow_margin = xtree_env_f("LLAMA_SPEC_XTREE_MARGIN", 0.0f, -0.5f, 2.0f);
        if (const char * g = std::getenv("LLAMA_SPEC_XTREE_GROW"); g && *g) {
            float v[4] = { c.grow[0], c.grow[1], c.grow[2], c.grow1_hi };
            const int n = std::sscanf(g, "%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3]);
            if (n >= 1) {
                c.grow_fixed = true;
                c.grow[0] = v[0];
                c.grow[1] = n >= 2 ? v[1] : c.grow[1];
                c.grow[2] = n >= 3 ? v[2] : c.grow[2];
                c.grow1_hi = n >= 4 ? v[3] : std::max(c.grow[0], c.grow1_hi);
            }
        }
        c.cal       = xtree_env_f("LLAMA_SPEC_XTREE_CAL", 1.0f, 0.0f, 1.0f) != 0.0f;
        c.ts0       = xtree_env_f("LLAMA_SPEC_XTREE_TS", 0.85f, 0.2f, 2.0f);
        c.trim0     = xtree_env_f("LLAMA_SPEC_XTREE_TRIM", 0.02f, 0.0f, 0.5f);
        c.depth_cap = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_DEPTH", 0.0f, 0.0f, 31.0f);
        c.log       = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_LOG", 1.0f, 0.0f, 2.0f);
        c.fit       = xtree_env_f("LLAMA_SPEC_XTREE_FIT", 1.0f, 0.0f, 1.0f) != 0.0f;
        c.fix_n     = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_FIX_N", 8.0f, 0.0f, 32.0f);
        c.explore   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_EXPLORE", 256.0f, 0.0f, 100000.0f);
        c.explore_once = xtree_env_f("LLAMA_SPEC_XTREE_EXPLORE_ONCE", 0.0f, 0.0f, 1.0f) != 0.0f;
        {
            const char * md = std::getenv("LLAMA_SPEC_XTREE_MULTIDRAWN");
            if (md == nullptr || *md == '\0') {
                c.max_drawn = 0; // opt-in (=4); default v5 deterministic top-residual siblings win on 4K+ replies
            } else {
                const int v = std::atoi(md);
                c.max_drawn = (v <= 0) ? 0 : (v == 1 ? 4 : std::min(8, v));
            }
        }
        c.ts_extra   = xtree_env_f("LLAMA_SPEC_XTREE_TS_EXTRA", 0.90f, 0.2f, 2.0f);
        c.trim_extra = xtree_env_f("LLAMA_SPEC_XTREE_TRIM_EXTRA", 0.01f, 0.0f, 0.5f);
        if (const char * rc = std::getenv("LLAMA_SPEC_XTREE_ROWCOST"); rc && *rc) {
            float lo = c.rowcost_lo, hi = c.rowcost_hi;
            const int n = std::sscanf(rc, "%f,%f", &lo, &hi);
            if (n >= 1 && std::isfinite(lo) && lo >= 0.0f) {
                c.rowcost_lo = lo;
                c.rowcost_hi = (n >= 2 && std::isfinite(hi) && hi >= 0.0f) ? hi : lo;
            }
        }
        return c;
    }();
    return cfg;
}

// "a" for every depth bucket or "a,b,c,d"
static void xtree_env_f4(const char * name, float (&v)[4]) {
    const char * e = std::getenv(name);
    float x[4];
    const int n = e ? std::sscanf(e, "%f,%f,%f,%f", &x[0], &x[1], &x[2], &x[3]) : 0;
    if ((n != 1 && n != 4) || !std::all_of(x, x + n, [](float f) { return std::isfinite(f); })) {
        return;
    }
    for (int i = 0; i < 4; ++i) {
        v[i] = x[n == 4 ? i : 0];
    }
}

const common_spec_coupled_cfg & common_spec_coupled_get_cfg() {
    static const common_spec_coupled_cfg cfg = [] {
        common_spec_coupled_cfg c;
        xtree_env_f4("LLAMA_SPEC_COUPLED_LOGIT", c.logit);
        xtree_env_f4("LLAMA_SPEC_COUPLED_NOISE", c.noise);
        xtree_env_f4("LLAMA_SPEC_COUPLED_OTHER", c.other);
        c.nuc   = xtree_env_f("LLAMA_SPEC_COUPLED_NUC",   c.nuc,   0.0f,  1.0f);
        c.nuc_w = xtree_env_f("LLAMA_SPEC_COUPLED_NUC_W", c.nuc_w, 0.01f, 100.0f);
        c.sfx   = xtree_env_f("LLAMA_SPEC_COUPLED_SFX",   c.sfx,   0.0f,  1.9f);
        return c;
    }();
    return cfg;
}

//
// v5 fitted calibration
//

// fitted offline on verify traces of non-eval prompts (Python library source, encyclopedia prose; 6K and 30K context;
// Meta INT4 Q4_K and UD-IQ4_XS targets with their DFlash 2 drafters), see the lane report
static const float k_xtree_fit_default[] = {
#include "spec-xtree-fit.inc"
};
static_assert(sizeof(k_xtree_fit_default) / sizeof(float) >=
        2 * common_spec_xtree_fit::NDB * common_spec_xtree_fit::NTB + common_spec_xtree_fit::NA + common_spec_xtree_fit::NT,
        "spec-xtree-fit.inc size");

static bool xtree_fit_from(const float * v, size_t n, common_spec_xtree_fit & f) {
    const size_t need = 2 * common_spec_xtree_fit::NDB * common_spec_xtree_fit::NTB + common_spec_xtree_fit::NA + common_spec_xtree_fit::NT;
    if (n < need) {
        return false;
    }
    size_t i = 0;
    for (auto & r : f.qts)   { for (auto & x : r) { x = v[i++]; } }
    for (auto & r : f.qtrim) { for (auto & x : r) { x = v[i++]; } }
    for (auto & x : f.wa)    { x = v[i++]; }
    for (auto & x : f.wt)    { x = v[i++]; }
    // optional tail: H, then tw1 (NT x H, input-major), tw2 (H), tb2
    f.th = 0;
    if (n > i) {
        const int h = (int) v[i];
        const size_t need_h = 1 + (size_t) h * common_spec_xtree_fit::NT + (size_t) h + 1;
        if (h > 0 && h <= common_spec_xtree_fit::MAXH && n >= i + need_h) {
            ++i;
            for (int a = 0; a < common_spec_xtree_fit::NT; ++a) {
                for (int b = 0; b < h; ++b) {
                    f.tw1[a][b] = v[i++];
                }
            }
            for (int b = 0; b < h; ++b) {
                f.tw2[b] = v[i++];
            }
            f.tb2 = v[i++];
            f.th  = h;
        }
    }
    for (auto & r : f.qts)   { for (auto & x : r) { x = std::max(0.2f, std::min(2.0f, std::isfinite(x) ? x : 1.0f)); } }
    for (auto & r : f.qtrim) { for (auto & x : r) { x = std::max(0.0f, std::min(0.5f, std::isfinite(x) ? x : 0.0f)); } }
    return true;
}

const common_spec_xtree_fit & common_spec_xtree_get_fit() {
    static const common_spec_xtree_fit fit = [] {
        common_spec_xtree_fit f{};
        xtree_fit_from(k_xtree_fit_default, sizeof(k_xtree_fit_default) / sizeof(float), f);
        if (const char * path = std::getenv("LLAMA_SPEC_XTREE_MODEL"); path && *path) {
            std::vector<float> v;
            if (FILE * fp = std::fopen(path, "r")) {
                float x;
                while (std::fscanf(fp, "%f", &x) == 1) {
                    v.push_back(x);
                }
                std::fclose(fp);
            }
            common_spec_xtree_fit g{};
            if (xtree_fit_from(v.data(), v.size(), g)) {
                f = g;
            } else {
                std::fprintf(stderr, "XTREE: LLAMA_SPEC_XTREE_MODEL=%s unreadable or short (%zu numbers), built-in model kept\n", path, v.size());
            }
        }
        return f;
    }();
    return fit;
}

static inline float xtree_lg(float x) {
    return std::log(std::max(x, 1e-4f)) / 3.0f;
}

void common_spec_xtree_fit::xa(float q_d, float p_d, float top1, float H, int depth, float ent, bool in_lat, float a_raw, float * x) {
    x[0] = 1.0f;
    x[1] = xtree_lg(q_d);
    x[2] = xtree_lg(p_d);
    x[3] = xtree_lg(top1);
    x[4] = H / 3.0f;
    x[5] = (float) depth / 8.0f;
    x[6] = ent / 3.0f;
    x[7] = in_lat ? 1.0f : 0.0f;
    x[8] = xtree_lg(a_raw);
}

void common_spec_xtree_fit::xt(float p_c, float q_c, float p_d, float q_d, float a_d, int depth, float ent, bool in_lat,
        bool is_sfx, int sfx_len, int rank, bool c_in_lat, float * x) {
    x[0]  = 1.0f;
    x[1]  = xtree_lg(p_c);
    x[2]  = xtree_lg(q_c);
    x[3]  = xtree_lg(p_d);
    x[4]  = xtree_lg(q_d);
    x[5]  = xtree_lg(1.0f - a_d);
    x[6]  = (float) depth / 8.0f;
    x[7]  = ent / 3.0f;
    x[8]  = in_lat ? 1.0f : 0.0f;
    x[9]  = is_sfx ? 1.0f : 0.0f;
    x[10] = is_sfx ? std::log1p((float) sfx_len) / 3.0f : 0.0f;
    x[11] = (float) rank / 8.0f;
    x[12] = c_in_lat ? 1.0f : 0.0f;
}

static inline float xtree_sigmoid(float z) {
    return 1.0f / (1.0f + std::exp(-std::max(-30.0f, std::min(30.0f, z))));
}

float common_spec_xtree_fit::accept(const float * x) const {
    float z = 0.0f;
    for (int i = 0; i < NA; ++i) {
        z += wa[i] * x[i];
    }
    return xtree_sigmoid(z);
}

float common_spec_xtree_fit::take(const float * x) const {
    float z = 0.0f;
    if (th > 0) {
        z = tb2;
        for (int b = 0; b < th; ++b) {
            float a = 0.0f;
            for (int i = 0; i < NT; ++i) {
                a += x[i] * tw1[i][b];
            }
            z += tw2[b] * std::tanh(a);
        }
        return xtree_sigmoid(z);
    }
    for (int i = 0; i < NT; ++i) {
        z += wt[i] * x[i];
    }
    return xtree_sigmoid(z);
}

//
// calibration
//

const float common_spec_xtree_calib::TS[common_spec_xtree_calib::NT]   = { 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f };
const float common_spec_xtree_calib::TRIM[common_spec_xtree_calib::NC] = { 0.0f, 0.01f, 0.02f, 0.05f };

void common_spec_xtree_calib::pick(int depth, float & ts, float & trim) const {
    const auto & cfg = common_spec_xtree_get_cfg();
    ts   = cfg.ts0;
    trim = cfg.trim0;
    const int b = bucket(depth);
    if (!cfg.cal || w[b] < (double) min_obs) {
        return;
    }
    // argmax of the decayed mean acceptance; the prior cell wins ties (and near-ties below 0.1%)
    double best = -1.0;
    int bt = -1, bc = -1;
    for (int t = 0; t < NT; ++t) {
        for (int c = 0; c < NC; ++c) {
            if (acc[b][t][c] > best) {
                best = acc[b][t][c];
                bt = t;
                bc = c;
            }
        }
    }
    double prior = -1.0;
    for (int t = 0; t < NT; ++t) {
        for (int c = 0; c < NC; ++c) {
            if (std::fabs(TS[t] - cfg.ts0) < 1e-4f && std::fabs(TRIM[c] - cfg.trim0) < 1e-6f) {
                prior = acc[b][t][c];
            }
        }
    }
    if (bt >= 0 && !(prior >= 0.0 && best <= prior * 1.001)) {
        ts   = TS[bt];
        trim = TRIM[bc];
    }
}

float common_spec_xtree_calib::beta(int depth) const {
    const int b = bucket(depth);
    if (w_a[b] < (double) min_obs || a_est[b] <= 0.0) {
        return 1.0f;
    }
    return (float) std::max(0.3, std::min(1.5, a_obs[b] / a_est[b]));
}

float common_spec_xtree_calib::gamma(int kind) const {
    if (g_w[kind] < (double) min_obs || g_est[kind] <= 0.0) {
        return 1.0f;
    }
    return (float) std::max(0.02, std::min(1.5, g_obs[kind] / g_est[kind]));
}

//
// proposal
//

// Scores of the children row given predecessor slot pred. pred < 0 (the token is not a lattice candidate): the uniform
// mixture of the K predecessor-conditioned laws at temperature temp, returned as temp * log(mixture) so that
// softmax(scores / temp) is that mixture.
static void xtree_row_scores(const float * row, int32_t k, int32_t pred, float temp, std::vector<float> & sc) {
    sc.resize((size_t) k);
    if (pred >= 0) {
        const float * s = row + k + (size_t) pred * k;
        std::copy(s, s + k, sc.begin());
        return;
    }
    const float t = (std::isfinite(temp) && temp > 0.0f) ? temp : 1.0f;
    std::vector<double> mix((size_t) k, 0.0);
    for (int32_t j = 0; j < k; ++j) {
        const float * s = row + k + (size_t) j * k;
        float m = -INFINITY;
        for (int32_t c = 0; c < k; ++c) {
            m = std::max(m, s[c]);
        }
        double z = 0.0;
        for (int32_t c = 0; c < k; ++c) {
            z += std::exp((double) (s[c] - m) / t);
        }
        for (int32_t c = 0; c < k; ++c) {
            mix[c] += std::exp((double) (s[c] - m) / t) / (z * k);
        }
    }
    for (int32_t c = 0; c < k; ++c) {
        sc[c] = (float) (t * std::log(std::max(mix[c], 1e-30)));
    }
}

void common_spec_xtree_proposal_excl(const float * row, int32_t k, int32_t pred, float temp, float ts, float trim,
        int32_t f_top_k, float f_top_p, float f_min_p, const std::vector<llama_token> & excl,
        std::vector<llama_token_data> & q, std::vector<float> * p_hat) {
    q.clear();
    std::vector<float> sc;
    xtree_row_scores(row, k, pred, temp, sc);
    const float * scores = sc.data();
    const float t_p = (std::isfinite(temp) && temp > 0.0f) ? temp : 1.0f;
    const float t_q = t_p * ((std::isfinite(ts) && ts > 0.0f) ? ts : 1.0f);
    auto is_excl = [&](llama_token tok) {
        for (const llama_token ex : excl) {
            if (ex == tok) {
                return true;
            }
        }
        return false;
    };
    float smax = -INFINITY;
    for (int32_t c = 0; c < k; ++c) {
        if (!is_excl((llama_token) row[c])) {
            smax = std::max(smax, scores[c]);
        }
    }
    if (!std::isfinite(smax)) {
        if (p_hat) {
            p_hat->assign((size_t) k, 0.0f);
        }
        return;
    }
    // the drafter's own law at the request temperature, and its nucleus (the request's cut, ranked by probability,
    // ties: lower slot first; the top non-excluded candidate always stays)
    std::vector<float> ph((size_t) k, 0.0f);
    double z = 0.0;
    for (int32_t c = 0; c < k; ++c) {
        if (!is_excl((llama_token) row[c])) {
            ph[c] = std::exp((scores[c] - smax) / t_p);
            z += ph[c];
        }
    }
    if (!(z > 0.0)) {
        if (p_hat) {
            p_hat->assign((size_t) k, 0.0f);
        }
        return;
    }
    for (int32_t c = 0; c < k; ++c) {
        ph[c] = (float) (ph[c] / z);
    }
    std::vector<uint8_t> keep((size_t) k, 0);
    for (int32_t c = 0; c < k; ++c) {
        if (!is_excl((llama_token) row[c])) {
            keep[c] = 1;
        }
    }
    if (f_top_k > 0 || f_top_p < 1.0f || f_min_p > 0.0f) {
        std::vector<int32_t> idx;
        idx.reserve((size_t) k);
        for (int32_t c = 0; c < k; ++c) {
            if (keep[c]) {
                idx.push_back(c);
            }
        }
        std::stable_sort(idx.begin(), idx.end(), [&ph](int32_t a, int32_t b) { return ph[a] > ph[b]; });
        const float pmax = ph[idx[0]];
        float before = 0.0f;
        for (size_t r = 0; r < idx.size(); ++r) {
            const int32_t c = idx[r];
            keep[c] = r == 0 || ((f_top_k <= 0 || (int32_t) r < f_top_k) && before <= f_top_p && ph[c] >= f_min_p * pmax);
            before += ph[c];
        }
    }
    if (p_hat) {
        p_hat->assign(ph.begin(), ph.end());
        double zk = 0.0;
        for (int32_t c = 0; c < k; ++c) {
            zk += keep[c] ? ph[c] : 0.0f;
        }
        for (int32_t c = 0; c < k; ++c) {
            (*p_hat)[c] = (keep[c] && zk > 0.0) ? (float) (ph[c] / zk) : 0.0f;
        }
    }
    // q: sharpened law over the nucleus, tail trimmed, renormalized
    std::vector<double> e((size_t) k, 0.0);
    double emax = 0.0;
    for (int32_t c = 0; c < k; ++c) {
        if (keep[c]) {
            e[c] = std::exp((double) (scores[c] - smax) / t_q);
            emax = std::max(emax, e[c]);
        }
    }
    double zq = 0.0;
    for (int32_t c = 0; c < k; ++c) {
        if (e[c] > 0.0 && e[c] < (double) trim * emax) {
            e[c] = 0.0;
        }
        zq += e[c];
    }
    if (!(zq > 0.0)) {
        return;
    }
    // ids ascending: the draw walks q in this order, so a seed's draft does not depend on the lattice slot order
    std::vector<int32_t> ord;
    ord.reserve((size_t) k);
    for (int32_t c = 0; c < k; ++c) {
        if (e[c] > 0.0) {
            ord.push_back(c);
        }
    }
    std::sort(ord.begin(), ord.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });
    q.reserve(ord.size());
    for (const int32_t c : ord) {
        q.push_back({ (llama_token) row[c], scores[c], (float) (e[c] / zq) });
    }
}

void common_spec_xtree_proposal(const float * row, int32_t k, int32_t pred, float temp, float ts, float trim,
        int32_t f_top_k, float f_top_p, float f_min_p, std::vector<llama_token_data> & q, std::vector<float> * p_hat) {
    static const std::vector<llama_token> empty_excl;
    common_spec_xtree_proposal_excl(row, k, pred, temp, ts, trim, f_top_k, f_top_p, f_min_p, empty_excl, q, p_hat);
}

//
// prompt-match index
//

static inline uint64_t xtree_key(llama_token a, llama_token b) {
    return ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
}

void common_spec_xtree_suffix::sync(const llama_token * toks, size_t n) {
    bool extend = n >= hist.size();
    if (extend && !hist.empty()) {
        // cheap prefix check: a few tokens spread over the indexed part
        const size_t m = hist.size();
        const size_t probe[4] = { 0, m / 3, (2 * m) / 3, m - 1 };
        for (size_t i : probe) {
            if (toks[i] != hist[i]) {
                extend = false;
                break;
            }
        }
    }
    if (!extend) {
        hist.clear();
        pos.clear();
    }
    const size_t m0 = hist.size();
    hist.insert(hist.end(), toks + m0, toks + n);
    for (size_t i = std::max<size_t>(1, m0); i < hist.size(); ++i) {
        pos[xtree_key(hist[i - 1], hist[i])].push_back((int32_t) i);
    }
}

llama_token common_spec_xtree_suffix::propose(const std::vector<llama_token> & tail, int32_t min_len, int32_t scan,
        int32_t & len_out) const {
    len_out = 0;
    // the virtual sequence is hist ++ tail; its last two tokens key the lookup
    const size_t nt = tail.size();
    const size_t n  = hist.size() + nt;
    if (n < 2 || min_len < 2) {
        return LLAMA_TOKEN_NULL;
    }
    auto at = [&](size_t i) { return i < hist.size() ? hist[i] : tail[i - hist.size()]; };
    auto it = pos.find(xtree_key(at(n - 2), at(n - 1)));
    if (it == pos.end()) {
        return LLAMA_TOKEN_NULL;
    }
    const auto & v = it->second;
    int32_t     best_len = 0;
    llama_token best_tok = LLAMA_TOKEN_NULL;
    int32_t scanned = 0;
    for (auto r = v.rbegin(); r != v.rend() && scanned < scan; ++r) {
        const int32_t i = *r; // hist[i - 1], hist[i] match the last two of the virtual sequence
        if ((size_t) i + 1 >= hist.size()) {
            continue; // no next token in the history (or it is the virtual sequence's own end)
        }
        ++scanned;
        int32_t len = 2;
        while (len < 32 && i - len >= 0 && (size_t) len < n && hist[i - len] == at(n - 1 - len)) {
            ++len;
        }
        if (len > best_len) {
            best_len = len;
            best_tok = hist[i + 1];
        }
    }
    if (best_len < min_len) {
        return LLAMA_TOKEN_NULL;
    }
    len_out = best_len;
    return best_tok;
}

//
// build
//

// whether the online cost model has measured this verify width
static bool xtree_cost_seen(const common_lattice_cost & c, int32_t rows) {
    for (size_t i = 0; i < c.pts.size(); ++i) {
        if (c.pts[i].first == rows) {
            return i < c.ema_count.size() && c.ema_count[i] > 0;
        }
    }
    return false;
}

// position of the context depth on the ctx_lo..ctx_hi ramp, 0..1
static double xtree_ctx_ramp(const common_spec_xtree_cfg & cfg, int64_t n_past) {
    return cfg.ctx_hi > cfg.ctx_lo
        ? std::min(1.0, std::max(0.0, (double) (n_past - cfg.ctx_lo) / (double) (cfg.ctx_hi - cfg.ctx_lo)))
        : 0.0;
}

namespace {

struct xopt_fx {
    float       w;     // take chance after the adapter
    float       w0;    // fitted take chance (before the adapter)
    llama_token tok;
    int32_t     slot;  // lattice slot in the children row, -1 = none
    uint8_t     kind;  // XTREE_FIXED / XTREE_SUFFIX
};

struct xnode {
    llama_token tok;
    int32_t     parent;
    int32_t     depth;
    int32_t     slot;       // index among the lattice candidates of row `depth`, -1 = not a candidate (root: 0)
    float       reach;
    uint8_t     kind;
    int32_t     drawn = -1; // node index of the drawn child
    std::vector<int32_t> kids;
    std::vector<llama_token_data> q;
    std::vector<float>    phat;
    bool        has_prop = false;
    float       alpha_hat = 0.0f;
    float       alpha_raw = 0.0f;
    llama_token sfx_tok = LLAMA_TOKEN_NULL;
    int32_t     sfx_len = 0;
    // v5
    float       top1 = 0.0f, ent_d = 0.0f; // drafter nucleus law of the children row: top-1 probability, entropy
    float       west = 0.0f;               // fitted take chance given the parent is reached (before the adapters)
    std::vector<xopt_fx> fx;               // ranked fixed candidates after the draw, opened in order
    size_t      fx_next = 0;
    // exact sequential without-replacement multi-drawn children (m = 0..max_drawn-1)
    std::vector<int32_t>                         drawn_nodes;
    std::vector<llama_token>                     drawn_toks;
    std::vector<std::vector<llama_token_data>>   drawn_qs;
    float                                        rem_prob = 1.0f;
    std::vector<llama_token_data>                next_q;
    float                                        next_acc = 0.0f;
    bool                                         sfx_pushed = false;
};

struct xopt {
    float   key;
    uint64_t seq;
    int32_t node;
    uint8_t type;  // XTREE_DRAWN / XTREE_FIXED / XTREE_SUFFIX
    llama_token tok;
    int32_t slot;  // lattice slot of tok in the child row, -1 = none
    float   w;     // reach factor given the parent is reached
    bool operator<(const xopt & o) const { // max-heap on key, earlier first on ties
        return key < o.key || (key == o.key && seq > o.seq);
    }
};

} // namespace

common_spec_xtree common_spec_xtree_build(const common_spec_xtree_lattice & lat, llama_token anchor,
        const common_spec_xtree_params & prm, std::mt19937 & rng) {
    const auto & cfg = common_spec_xtree_get_cfg();
    common_spec_xtree xt;
    xt.temp    = prm.temp;
    xt.f_top_k = prm.f_top_k;
    xt.f_top_p = prm.f_top_p;
    xt.f_min_p = prm.f_min_p;
    const int32_t max_depth = std::min(prm.max_depth, lat.n_pos);
    if (lat.data == nullptr || lat.k <= 0 || max_depth < 1) {
        return xt;
    }
    const int32_t K = lat.k;
    auto row_of = [&](int32_t i) { return lat.data + (size_t) i * lat.stride; };
    // v5 fitted model (off: the online grid calibration and drafter-law estimates of v4)
    const common_spec_xtree_fit * fitm = cfg.fit ? &common_spec_xtree_get_fit() : nullptr;
    const float ent = prm.ent_ema >= 0.0f ? prm.ent_ema : 1.0f;
    const int32_t eff_max_drawn = prm.max_drawn_override >= 0 ? std::min(8, prm.max_drawn_override) : cfg.max_drawn;

    std::vector<xnode> nodes;
    nodes.reserve(64);
    std::priority_queue<xopt> heap;
    uint64_t seq = 0;

    auto path_tail = [&](int32_t v) {
        std::vector<llama_token> t;
        for (int32_t u = v; u >= 0; u = nodes[u].parent) {
            t.push_back(nodes[u].tok);
        }
        std::reverse(t.begin(), t.end());
        return t; // anchor first
    };

    auto make = [&](int32_t parent, llama_token tok, int32_t slot, float reach, uint8_t kind) {
        xnode n;
        n.tok    = tok;
        n.parent = parent;
        n.depth  = parent < 0 ? 0 : nodes[parent].depth + 1;
        n.slot   = slot;
        n.reach  = reach;
        n.kind   = kind;
        const int32_t id = (int32_t) nodes.size();
        nodes.push_back(std::move(n));
        if (parent >= 0) {
            nodes[parent].kids.push_back(id);
        }
        xnode & v = nodes[id];
        if (v.depth >= max_depth) {
            return id; // no children rows
        }
        const int32_t crow = v.depth + 1;
        {   // a token outside the lattice gets the predecessor mixture row (slot -1)
            float ts, trim;
            if (prm.calib) {
                prm.calib->pick(crow, ts, trim);
            } else {
                ts   = cfg.ts0;
                trim = cfg.trim0;
            }
            if (prm.ts_fixed > 0.0f) {
                ts = prm.ts_fixed;
            }
            if (prm.trim_fixed >= 0.0f) {
                trim = prm.trim_fixed;
            }
            common_spec_xtree_proposal(row_of(crow), K, v.slot, prm.temp, ts, trim, prm.f_top_k, prm.f_top_p, prm.f_min_p,
                    v.q, &v.phat);
            if (fitm && !v.phat.empty()) {
                // v5: (ts, trim) from the fitted table by depth and the drafter's top-1 probability (read before any draw)
                float top1 = 0.0f, h = 0.0f;
                for (const float x : v.phat) {
                    top1 = std::max(top1, x);
                    h -= x > 0.0f ? x * std::log(x) : 0.0f;
                }
                v.top1  = top1;
                v.ent_d = h;
                if (prm.ts_fixed <= 0.0f && prm.trim_fixed < 0.0f) {
                    const int db = common_spec_xtree_calib::bucket(crow);
                    const int tb = common_spec_xtree_fit::top1_bucket(top1);
                    const float ts2 = fitm->qts[db][tb], trim2 = fitm->qtrim[db][tb];
                    if (ts2 != ts || trim2 != trim) {
                        common_spec_xtree_proposal(row_of(crow), K, v.slot, prm.temp, ts2, trim2, prm.f_top_k, prm.f_top_p,
                                prm.f_min_p, v.q, nullptr);
                    }
                }
            }
            v.has_prop = !v.q.empty();
        }
        const float beta = prm.calib ? prm.calib->beta(crow) : 1.0f;
        std::vector<float> qs((size_t) K, 0.0f);
        if (v.has_prop) {
            const float * r = row_of(crow);
            for (const auto & c : v.q) {
                for (int32_t s = 0; s < K; ++s) {
                    if ((llama_token) r[s] == c.id) {
                        qs[s] = c.p;
                        break;
                    }
                }
            }
            double a = 0.0;
            for (int32_t s = 0; s < K; ++s) {
                a += std::min(v.phat[s], qs[s]);
            }
            v.alpha_raw = (float) std::min(1.0, a);
            v.alpha_hat = (float) std::min(1.0, a * beta);
            if (fitm) {
                // v5: expected acceptance of the draw = sum_d q(d) * A(d), A the fitted accept model
                double e = 0.0;
                float x[common_spec_xtree_fit::NA];
                for (int32_t s = 0; s < K; ++s) {
                    if (qs[s] > 0.0f) {
                        common_spec_xtree_fit::xa(qs[s], v.phat[s], v.top1, v.ent_d, crow, ent, v.slot >= 0, v.alpha_raw, x);
                        e += qs[s] * fitm->accept(x);
                    }
                }
                v.alpha_hat = (float) std::min(1.0, e * beta);
            }
            heap.push({ v.reach * v.alpha_hat, seq++, id, XTREE_DRAWN, LLAMA_TOKEN_NULL, -1, v.alpha_hat });
            // fixed lattice children: best residual mass max(0, p_hat - q)
            if (cfg.max_fixed > 0 && !fitm) {
                std::vector<std::pair<float, int32_t>> res;
                for (int32_t s = 0; s < K; ++s) {
                    const float m = v.phat[s] - qs[s];
                    if (m > 0.0f) {
                        res.emplace_back(m, s);
                    }
                }
                std::sort(res.begin(), res.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                // reached when the drawn child is rejected (1 - beta * alpha_hat, the calibrated rejection chance) and the
                // residual picks it (its share of the drafter-estimated residual mass)
                const float rej     = std::max(0.0f, 1.0f - v.alpha_hat);
                const float rej_raw = std::max(1e-6f, 1.0f - (float) std::min(1.0, a));
                for (size_t j = 0; j < res.size() && (int32_t) j < cfg.max_fixed; ++j) {
                    const float wj = std::min(1.0f, rej * res[j].first / rej_raw) * (prm.calib ? prm.calib->gamma(0) : 1.0f);
                    heap.push({ v.reach * wj, seq++, id, XTREE_FIXED, (llama_token) r[res[j].second], res[j].second, wj });
                }
            }
        }
        if (cfg.suffix && prm.sfx) {
            int32_t len = 0;
            const llama_token t = prm.sfx->propose(path_tail(id), cfg.suffix_min, cfg.suffix_scan, len);
            nodes[id].sfx_tok = t;
            nodes[id].sfx_len = t != LLAMA_TOKEN_NULL ? len : 0;
            if (t != LLAMA_TOKEN_NULL && !fitm) {
                int32_t s_t = -1;
                const float * r = row_of(crow);
                for (int32_t s = 0; s < K; ++s) {
                    if ((llama_token) r[s] == t) {
                        s_t = s;
                        break;
                    }
                }
                // reach factor: the residual mass when the drafter knows the token, at least a prior that grows with
                // the match length (a long copy keeps going); without a proposal the copy is the only way on
                const float prior = std::min(0.9f, 0.08f * (float) len);
                float wt;
                if (v.has_prop) {
                    const float res_t = s_t >= 0 ? std::max(0.0f, v.phat[s_t] - qs[s_t]) : 0.0f;
                    wt = std::max(res_t, prior * (1.0f - v.alpha_hat));
                } else {
                    wt = prior;
                }
                wt *= prm.calib ? prm.calib->gamma(1) : 1.0f;
                if (wt > 0.0f) {
                    heap.push({ v.reach * wt, seq++, id, XTREE_SUFFIX, t, s_t, wt });
                }
            }
        }
        return id;
    };

    auto find_kid = [&](int32_t v, llama_token t) {
        for (const int32_t c : nodes[v].kids) {
            if (nodes[c].tok == t) {
                return c;
            }
        }
        return -1;
    };

    // v5: queue the next ranked fixed candidate of v (one at a time, so a taken one is replaced by the next)
    auto push_fx = [&](int32_t v) {
        auto & nv = nodes[v];
        while (nv.fx_next < nv.fx.size()) {
            const xopt_fx & f = nv.fx[nv.fx_next++];
            if (find_kid(v, f.tok) >= 0) {
                continue;
            }
            heap.push({ nv.reach * f.w, seq++, v, f.kind, f.tok, f.slot, f.w });
            return;
        }
    };

    // Multi-drawn: queue the next exact without-replacement drawn child of v (decided strictly before drawing)
    auto queue_next_drawn = [&](int32_t v) -> bool {
        if (eff_max_drawn < 2 || nodes[v].depth >= max_depth || !nodes[v].has_prop) {
            return false;
        }
        auto & nv = nodes[v];
        if ((int32_t) nv.drawn_nodes.size() >= eff_max_drawn) {
            return false;
        }
        const int32_t crow = nv.depth + 1;
        const float ts_e   = prm.ts_fixed > 0.0f ? prm.ts_fixed : cfg.ts_extra;
        const float trim_e = prm.trim_fixed >= 0.0f ? prm.trim_fixed : cfg.trim_extra;
        std::vector<float> ph_rem;
        common_spec_xtree_proposal_excl(row_of(crow), K, nv.slot, prm.temp, ts_e, trim_e,
                prm.f_top_k, prm.f_top_p, prm.f_min_p, nv.drawn_toks, nv.next_q, &ph_rem);
        if (nv.next_q.empty()) {
            return false;
        }
        const float * r = row_of(crow);
        double a_raw = 0.0;
        for (const auto & e : nv.next_q) {
            for (int32_t s = 0; s < K; ++s) {
                if ((llama_token) r[s] == e.id) {
                    a_raw += std::min(ph_rem[s], e.p);
                    break;
                }
            }
        }
        const float beta = prm.calib ? prm.calib->beta(crow) : 1.0f;
        const float acc_next = std::max(0.02f, std::min(0.95f, (float) (a_raw * beta * 0.65)));
        float w_step = nv.rem_prob * acc_next;
        if (fitm) {
            // Cap extra-drawn sibling priority by the v5 fitted take chance of the next un-opened fixed sibling
            // so multi-drawn never steals rows from deeper chain extensions.
            float fx_cap = -1.0f;
            for (const auto & f : nv.fx) {
                if (f.kind == XTREE_FIXED && find_kid(v, f.tok) < 0) {
                    fx_cap = f.w;
                    break;
                }
            }
            if (fx_cap >= 0.0f) {
                w_step = std::min(w_step, fx_cap);
            }
        }
        nv.next_acc = nv.rem_prob > 1e-6f ? std::min(0.95f, w_step / nv.rem_prob) : acc_next;
        if (w_step > 0.0f) {
            heap.push({ nv.reach * w_step, seq++, v, XTREE_DRAWN, LLAMA_TOKEN_NULL, -1, w_step });
            return true;
        }
        return false;
    };

    // Push only the prompt-match (SUFFIX) entry from v.fx when multi-drawn handles lattice siblings.
    auto push_sfx_only = [&](int32_t v) {
        auto & nv = nodes[v];
        if (nv.sfx_pushed) {
            return;
        }
        nv.sfx_pushed = true;
        for (const auto & f : nv.fx) {
            if (f.kind == XTREE_SUFFIX && find_kid(v, f.tok) < 0) {
                heap.push({ nv.reach * f.w, seq++, v, f.kind, f.tok, f.slot, f.w });
                return;
            }
        }
    };

    auto draw_from = [&](const std::vector<llama_token_data> & q) {
        // one uniform, q walked in its stored (id-ascending) order; a round-off overshoot keeps the last entry
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        size_t pick = q.size() - 1;
        for (size_t j = 0; j < q.size(); ++j) {
            u -= q[j].p;
            if (u < 0.0) {
                pick = j;
                break;
            }
        }
        return pick;
    };

    auto draw = [&](int32_t v) {
        return draw_from(nodes[v].q);
    };

    auto take_drawn = [&](int32_t v) {
        const size_t j  = draw(v);
        const llama_token d = nodes[v].q[j].id;
        const int32_t crow = nodes[v].depth + 1;
        int32_t s_d = -1;
        const float * r = row_of(crow);
        for (int32_t s = 0; s < K; ++s) {
            if ((llama_token) r[s] == d) {
                s_d = s;
                break;
            }
        }
        const float pd = s_d >= 0 ? nodes[v].phat[s_d] : 0.0f;
        const float qd = nodes[v].q[j].p;
        const float beta = prm.calib ? prm.calib->beta(crow) : 1.0f;
        float acc = std::min(1.0f, beta * pd / std::max(1e-12f, qd));
        float a_fit = 0.0f;
        if (fitm) {
            float x[common_spec_xtree_fit::NA];
            common_spec_xtree_fit::xa(qd, pd, nodes[v].top1, nodes[v].ent_d, crow, ent, nodes[v].slot >= 0, nodes[v].alpha_raw, x);
            a_fit = fitm->accept(x);
            acc = std::min(1.0f, beta * a_fit);
            // v5: the fixed candidates of v, ranked by their fitted take chance given this draw (all read before the
            // target is run; the draw itself is the only random input)
            const xnode & nv = nodes[v];
            std::vector<int32_t> ord;
            for (int32_t s = 0; s < K; ++s) {
                if (s != s_d && nv.phat[s] > 0.0f) {
                    ord.push_back(s);
                }
            }
            std::stable_sort(ord.begin(), ord.end(), [&nv](int32_t a, int32_t b) { return nv.phat[a] > nv.phat[b]; });
            if ((int32_t) ord.size() > cfg.fix_n) {
                ord.resize((size_t) std::max(0, cfg.fix_n));
            }
            std::vector<float> qsl((size_t) K, 0.0f);
            for (const auto & c : nv.q) {
                for (int32_t s = 0; s < K; ++s) {
                    if ((llama_token) r[s] == c.id) {
                        qsl[s] = c.p;
                        break;
                    }
                }
            }
            const bool sfx_ok = cfg.suffix && nv.sfx_tok != LLAMA_TOKEN_NULL && nv.sfx_tok != d;
            int32_t s_sfx = -1;
            if (sfx_ok) {
                for (int32_t s = 0; s < K; ++s) {
                    if ((llama_token) r[s] == nv.sfx_tok) {
                        s_sfx = s;
                        break;
                    }
                }
                if (s_sfx >= 0 && std::find(ord.begin(), ord.end(), s_sfx) == ord.end()) {
                    ord.push_back(s_sfx);
                }
            }
            std::vector<xopt_fx> fx;
            float x2[common_spec_xtree_fit::NT];
            for (size_t i = 0; i < ord.size(); ++i) {
                const int32_t s = ord[i];
                const bool is_sfx = sfx_ok && s == s_sfx;
                common_spec_xtree_fit::xt(nv.phat[s], qsl[s], pd, qd, a_fit, crow, ent, nv.slot >= 0, is_sfx, nv.sfx_len,
                        (int) i, true, x2);
                const float w0 = fitm->take(x2);
                const float g  = prm.calib ? prm.calib->gamma(is_sfx ? 1 : 0) : 1.0f;
                fx.push_back({ std::min(1.0f, w0 * g), w0, (llama_token) r[s], s, (uint8_t) (is_sfx ? XTREE_SUFFIX : XTREE_FIXED) });
            }
            if (sfx_ok && s_sfx < 0) {
                common_spec_xtree_fit::xt(0.0f, 0.0f, pd, qd, a_fit, crow, ent, nv.slot >= 0, true, nv.sfx_len,
                        (int) ord.size(), false, x2);
                const float w0 = fitm->take(x2);
                const float g  = prm.calib ? prm.calib->gamma(1) : 1.0f;
                fx.push_back({ std::min(1.0f, w0 * g), w0, nv.sfx_tok, -1, (uint8_t) XTREE_SUFFIX });
            }
            std::stable_sort(fx.begin(), fx.end(), [](const xopt_fx & a, const xopt_fx & b) { return a.w > b.w; });
            nodes[v].fx = std::move(fx);
            nodes[v].fx_next = 0;
        }
        const int32_t old = find_kid(v, d);
        int32_t kid_id = old;
        bool added = false;
        if (old >= 0) {
            nodes[v].drawn = old;
            nodes[old].reach = std::max(nodes[old].reach, nodes[v].reach * acc);
            nodes[old].west  = a_fit;
        } else {
            const int32_t id = make(v, d, s_d, nodes[v].reach * acc, XTREE_DRAWN);
            nodes[v].drawn = id;
            nodes[id].west = a_fit;
            kid_id = id;
            added = true;
        }
        nodes[v].drawn_nodes.push_back(kid_id);
        nodes[v].drawn_toks.push_back(d);
        nodes[v].drawn_qs.push_back(nodes[v].q);
        nodes[v].rem_prob = std::max(0.0f, 1.0f - acc);
        if (eff_max_drawn >= 2) {
            const bool queued = queue_next_drawn(v);
            if (fitm) {
                if (queued) {
                    push_sfx_only(v);
                } else {
                    push_fx(v);
                }
            }
        } else if (fitm) {
            push_fx(v);
        }
        return added;
    };

    auto take_drawn_next = [&](int32_t v) {
        if (nodes[v].next_q.empty() || nodes[v].depth >= max_depth) {
            return false;
        }
        const std::vector<llama_token_data> q_cur = std::move(nodes[v].next_q);
        nodes[v].next_q.clear();
        const float acc_m = nodes[v].next_acc;
        const size_t j = draw_from(q_cur);
        const llama_token d = q_cur[j].id;
        const int32_t crow = nodes[v].depth + 1;
        int32_t s_d = -1;
        const float * r = row_of(crow);
        for (int32_t s = 0; s < K; ++s) {
            if ((llama_token) r[s] == d) {
                s_d = s;
                break;
            }
        }
        const float step_reach = nodes[v].reach * nodes[v].rem_prob * acc_m;
        nodes[v].rem_prob *= std::max(0.0f, 1.0f - acc_m);
        const int32_t old = find_kid(v, d);
        int32_t kid_id = old;
        bool added = false;
        if (old >= 0) {
            nodes[old].reach = std::max(nodes[old].reach, step_reach);
        } else {
            const int32_t id = make(v, d, s_d, step_reach, XTREE_DRAWN);
            nodes[id].west = nodes[v].rem_prob > 0.0f ? acc_m : 0.0f;
            kid_id = id;
            added = true;
        }
        nodes[v].drawn_nodes.push_back(kid_id);
        nodes[v].drawn_toks.push_back(d);
        nodes[v].drawn_qs.push_back(std::move(q_cur));
        if (!queue_next_drawn(v) && fitm) {
            push_fx(v);
        }
        return added;
    };

    // root and its drawn child first: the drawn path from the root is the chain the server verifies first
    make(-1, anchor, 0, 1.0f, XTREE_ANCHOR);
    if (!nodes[0].has_prop) {
        return xt;
    }
    const int32_t eff_max_rows = prm.max_rows_override > 0 ? std::min(cfg.max_rows, std::max(4, prm.max_rows_override)) : cfg.max_rows;
    const int32_t eff_min_rows = prm.min_rows_override > 0 ? std::min(eff_max_rows, std::max(4, prm.min_rows_override)) : std::min(cfg.min_rows, eff_max_rows);
    int32_t rows = 1;
    int32_t S = eff_min_rows;
    {
        // consume the root's drawn option now
        std::vector<xopt> keep;
        while (!heap.empty()) {
            xopt o = heap.top();
            heap.pop();
            if (!(o.node == 0 && o.type == XTREE_DRAWN)) {
                keep.push_back(o);
            }
        }
        for (auto & o : keep) {
            heap.push(o);
        }
        rows += take_drawn(0) ? 1 : 0;
    }

    const float draft_ms = prm.cost ? prm.cost->draft_ms : 0.0f;
    auto est_tokens = [&]() {
        double e = 1.0;
        for (size_t i = 1; i < nodes.size(); ++i) {
            e += nodes[i].reach;
        }
        return e;
    };
    bool explored = false;
    // wide64: the step cost model over 4-row buckets up to 64 rows, read before any draw like the rules below
    const bool wide = common_spec_wide64_on() && !cfg.grow_fixed;
    common_spec_step_cost wide_cost;
    int32_t wide_nudge = 0;
    if (wide) {
        static const common_spec_learned_cost wide_seed;
        const common_spec_learned_cost & lc = prm.wide_cost ? *prm.wide_cost : wide_seed;
        wide_cost = lc.current();
        if (prm.cost) {
            wide_cost.draft_ms[1] = prm.cost->draft_ms;
        }
        wide_nudge = common_spec_learned_cost::nudge_at(prm.round, cfg.explore > 0 ? lc.explore_period : 0);
    }
    auto want_grow_wide = [&](int32_t s_now) {
        std::priority_queue<xopt> h = heap;
        std::vector<float> gains;
        while (!h.empty() && (int32_t) gains.size() < eff_max_rows - s_now) {
            gains.push_back(h.top().key);
            h.pop();
        }
        common_spec_plan_params pp;
        pp.max_total_rows = eff_max_rows;
        pp.min_total_rows = s_now;
        pp.row_round_step = cfg.row_step;
        pp.margin         = cfg.grow_margin;
        const int32_t target = common_spec_plan_rows_single(s_now, est_tokens(), gains.data(), (int32_t) gains.size(),
                (double) prm.n_past / 1000.0, wide_cost, pp, prm.wide_rate);
        // one scheduled exploration per round number: one block past the plan, or stop one block before its end
        if (!explored && wide_nudge > 0 && target <= s_now) {
            explored = true;
            return true;
        }
        if (!explored && wide_nudge < 0 && target > s_now && target <= s_now + cfg.row_step) {
            explored = true;
            return false;
        }
        return target > s_now;
    };
    auto want_grow = [&](int32_t s_now) {
        if (s_now + cfg.row_step > eff_max_rows || heap.empty()) {
            return false;
        }
        if (wide) {
            return want_grow_wide(s_now);
        }
        if (cfg.grow_fixed || prm.cost == nullptr) {
            const int32_t gi = std::min(2, s_now / cfg.row_step - 1);
            float thr = cfg.grow[std::max(0, gi)];
            if (gi <= 0) {
                thr = (float) (cfg.grow[0] + xtree_ctx_ramp(cfg, prm.n_past) * (cfg.grow1_hi - cfg.grow[0]));
            }
            return heap.top().key > thr;
        }
        // cost rule: the best row_step pending options are the next block's gain (an estimate, read before any draw)
        std::priority_queue<xopt> h = heap;
        double gain = 0.0;
        for (int32_t j = 0; j < cfg.row_step && !h.empty(); ++j) {
            gain += h.top().key;
            h.pop();
        }
        const double e  = est_tokens();
        const double c0 = (double) prm.cost->verify_ms(s_now) + draft_ms;
        double       c1 = (double) prm.cost->verify_ms(s_now + cfg.row_step) + draft_ms;
        if (fitm && !xtree_cost_seen(*prm.cost, s_now + cfg.row_step)) {
            // a width the online model has not measured yet: the context-ramped cost per extra row (attention makes
            // every row dearer as the context grows), never below what the curve says
            const double per_row = cfg.rowcost_lo + xtree_ctx_ramp(cfg, prm.n_past) * (cfg.rowcost_hi - cfg.rowcost_lo);
            c1 = std::max(c1, c0 + per_row * cfg.row_step);
        }
        const bool win = c0 > 0.0 && c1 > 0.0 && (e + gain) / c1 > (e / c0) * (1.0 + cfg.grow_margin);
        if (!win && fitm && cfg.explore > 0 && !explored && !(cfg.explore_once && xtree_cost_seen(*prm.cost, s_now + cfg.row_step)) &&
                prm.round % (uint64_t) cfg.explore == (uint64_t) cfg.explore / 2) {
            // a scheduled exploration block (the round counter is known before any draw): keeps the cost model of the
            // next width current, so cheaper rows (other kernels, shorter context) get noticed
            explored = true;
            return true;
        }
        return win;
    };

    while (!heap.empty()) {
        if (rows >= S) {
            if (!want_grow(S)) {
                break;
            }
            S += cfg.row_step;
        }
        const xopt o = heap.top();
        heap.pop();
        const int32_t v = o.node;
        if (o.type == XTREE_DRAWN) {
            if (nodes[v].drawn < 0) {
                rows += take_drawn(v) ? 1 : 0;
            } else if (eff_max_drawn >= 2) {
                rows += take_drawn_next(v) ? 1 : 0;
            }
            continue;
        }
        if (find_kid(v, o.tok) >= 0 || nodes[v].depth >= max_depth) {
            if (fitm && (eff_max_drawn < 2 || (int32_t) nodes[v].drawn_nodes.size() >= eff_max_drawn || nodes[v].next_q.empty())) {
                push_fx(v);
            }
            continue;
        }
        const int32_t id = make(v, o.tok, o.slot, nodes[v].reach * o.w, o.type);
        rows++;
        if (fitm) {
            const float g = prm.calib ? prm.calib->gamma(o.type == XTREE_SUFFIX ? 1 : 0) : 1.0f;
            nodes[id].west = g > 0.0f ? std::min(1.0f, o.w / g) : o.w;
            if (eff_max_drawn < 2 || (int32_t) nodes[v].drawn_nodes.size() >= eff_max_drawn || nodes[v].next_q.empty()) {
                push_fx(v);
            }
        }
    }
    xt.exp_tokens    = (float) est_tokens();
    xt.n_rows_opened = std::max(rows, S);
    if (cfg.pad && rows < S) {
        // distinct root children (valid fixed candidates; they only shape the batch)
        llama_token t = 0;
        while (rows < S) {
            if (find_kid(0, t) < 0) {
                xnode n;
                n.tok = t; n.parent = 0; n.depth = 1; n.slot = -1; n.reach = 0.0f; n.kind = XTREE_PAD;
                nodes.push_back(n);
                nodes[0].kids.push_back((int32_t) nodes.size() - 1);
                rows++;
                xt.n_pad++;
            }
            ++t;
        }
    }

    // layout: depth-first pre-order, the drawn child first at every node (so the drawn chain is columns 1..L)
    std::vector<int32_t> col_of(nodes.size(), -1);
    std::vector<int32_t> order;
    std::vector<int32_t> st = { 0 };
    while (!st.empty()) {
        const int32_t v = st.back();
        st.pop_back();
        col_of[v] = (int32_t) order.size();
        order.push_back(v);
        std::vector<int32_t> kids;
        if (nodes[v].drawn >= 0) {
            kids.push_back(nodes[v].drawn);
        }
        for (const int32_t c : nodes[v].kids) {
            if (c != nodes[v].drawn) {
                kids.push_back(c);
            }
        }
        for (auto it = kids.rbegin(); it != kids.rend(); ++it) {
            st.push_back(*it);
        }
    }
    const int32_t n = (int32_t) order.size();
    auto & t = xt.tree;
    t.tok.resize(n);
    t.parent.resize(n);
    t.depth.resize(n);
    t.anc.resize(n);
    t.path_k.resize(n);
    xt.drawn.assign(n, -1);
    xt.q.assign(n, {});
    xt.drawn_cols.assign(n, {});
    xt.drawn_q.assign(n, {});
    xt.kind.assign(n, 0);
    xt.reach.assign(n, 0.0f);
    xt.ahat.assign(n, 0.0f);
    xt.west.assign(n, 0.0f);
    xt.crow.assign(n, -1);
    xt.cids.assign(n, {});
    xt.cscore.assign(n, {});
    xt.pslot.assign(n, -1);
    xt.sfx_tok.assign(n, LLAMA_TOKEN_NULL);
    xt.sfx_len.assign(n, 0);
    xt.n_past  = prm.n_past;
    xt.ent_ema = prm.ent_ema;
    // chain membership: follow drawn from the root
    std::vector<uint8_t> on_chain(nodes.size(), 0);
    for (int32_t v = 0; v >= 0; v = nodes[v].drawn) {
        on_chain[v] = 1;
        if (v != 0) {
            xt.chain.push_back(nodes[v].tok);
            xt.chain_q.push_back(nodes[nodes[v].parent].q);
        }
    }
    for (int32_t c = 0; c < n; ++c) {
        const xnode & v = nodes[order[c]];
        t.tok[c]    = v.tok;
        t.parent[c] = v.parent < 0 ? -1 : col_of[v.parent];
        t.depth[c]  = v.depth;
        t.anc[c]    = (t.parent[c] < 0 ? 0 : t.anc[t.parent[c]]) | (uint64_t(1) << c);
        t.path_k[c] = on_chain[order[c]] ? -1 : 0;
        xt.kind[c]  = v.kind;
        xt.reach[c] = v.reach;
        xt.pslot[c] = (int16_t) v.slot;
        xt.west[c]  = v.west;
        xt.sfx_tok[c] = v.sfx_tok;
        xt.sfx_len[c] = (int16_t) v.sfx_len;
        if (v.drawn >= 0) {
            xt.drawn[c] = col_of[v.drawn];
            xt.q[c]     = v.q;
            xt.ahat[c]  = fitm ? nodes[v.drawn].west : v.alpha_raw;
        }
        if (!v.drawn_nodes.empty()) {
            xt.drawn_cols[c].reserve(v.drawn_nodes.size());
            for (const int32_t dn : v.drawn_nodes) {
                xt.drawn_cols[c].push_back(col_of[dn]);
            }
            xt.drawn_q[c] = v.drawn_qs;
        }
        if (v.has_prop) {
            const int32_t crow = v.depth + 1;
            const float * r = row_of(crow);
            xt.crow[c] = crow;
            xt.cids[c].resize(K);
            for (int32_t s = 0; s < K; ++s) {
                xt.cids[c][s] = (llama_token) r[s];
            }
            xtree_row_scores(r, K, v.slot, prm.temp, xt.cscore[c]);
        }
    }
    return xt;
}

//
// noise-coupled build
//

void common_spec_coupled_row(const float * row, int32_t k, int32_t pred, int32_t crow, const common_spec_xtree_params & prm,
        llama_token sfx_tok, int32_t sfx_len, std::vector<common_spec_coupled_cand> & out) {
    out.clear();
    const auto & cc = common_spec_coupled_get_cfg();
    const int b = common_spec_xtree_calib::bucket(crow);
    std::vector<float> sc;
    xtree_row_scores(row, k, pred, 1.0f, sc);
    std::vector<int32_t> ord;
    for (int32_t s = 0; s < k; ++s) {
        if (std::isfinite(sc[s]) && row[s] >= 0.0f) {
            ord.push_back(s);
        }
    }
    std::stable_sort(ord.begin(), ord.end(), [&sc](int32_t x, int32_t y) { return sc[x] > sc[y]; });
    if (ord.empty() && sfx_tok == LLAMA_TOKEN_NULL) {
        return;
    }
    // log p of the listed candidates, and the edge of the request's nucleus on the drafter's own law: the middle between
    // the last kept and the first cut score
    double z = 0.0, zn = 0.0;
    const double nt = std::isfinite(prm.nuc_temp) && prm.nuc_temp > 0.0f ? prm.nuc_temp : 1.0;
    for (const int32_t s : ord) {
        z  += std::exp((double) sc[s] - sc[ord[0]]);
        zn += std::exp(((double) sc[s] - sc[ord[0]]) / nt);
    }
    size_t keep = 0;
    for (double cum = 0.0; keep < ord.size(); ++keep) {
        const double p = std::exp(((double) sc[ord[keep]] - sc[ord[0]]) / nt);
        if (keep > 0 && ((prm.f_top_k > 0 && (int32_t) keep >= prm.f_top_k) || cum >= prm.f_top_p * zn || p < prm.f_min_p)) {
            break;
        }
        cum += p;
    }
    const double edge = keep < ord.size() ? 0.5 * ((double) sc[ord[keep - 1]] + sc[ord[keep]]) : -INFINITY;

    // the prompt-match token gets a share r of the row's mass, by match length
    double r = 0.0;
    if (sfx_tok != LLAMA_TOKEN_NULL && sfx_len > 0) {
        r = std::min(0.95, (double) cc.sfx * (sfx_len <= 4 ? 0.15 : sfx_len <= 8 ? 0.3 : 0.5));
    }
    const double   temp = std::isfinite(prm.temp) && prm.temp > 0.0f ? prm.temp : 1.0;
    const uint64_t n    = prm.noise_pos + (uint64_t) (crow - 1);
    std::vector<double> v;
    auto add = [&](llama_token id, int32_t slot, double p, double in, bool sfx) {
        const double g    = rtb::hash_gumbel(prm.noise_seed, n, id);
        const double damp = g > 0.0 ? 1.0 - cc.nuc * (1.0 - in) : 1.0;
        v.push_back(cc.logit[b] * std::log(std::max(p, 1e-30)) + cc.noise[b] * temp * damp * g);
        out.push_back({ id, slot, 0.0f, sfx });
    };
    bool listed = false;
    for (const int32_t s : ord) {
        const llama_token id = (llama_token) row[s];
        const bool   sfx = r > 0.0 && id == sfx_tok;
        const double in  = sfx || !std::isfinite(edge) ? 1.0 : 1.0 / (1.0 + std::exp((edge - sc[s]) / cc.nuc_w));
        add(id, s, (1.0 - r) * std::exp((double) sc[s] - sc[ord[0]]) / z + (sfx ? r : 0.0), in, sfx);
        listed = listed || sfx;
    }
    if (r > 0.0 && !listed) {
        add(sfx_tok, -1, r, 1.0, true);
    }
    double vmax = cc.other[b];
    for (const double x : v) {
        vmax = std::max(vmax, x);
    }
    double zv = std::exp(cc.other[b] - vmax);
    for (const double x : v) {
        zv += std::exp(x - vmax);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].take = (float) (std::exp(v[i] - vmax) / zv);
    }
    std::sort(out.begin(), out.end(), [](const common_spec_coupled_cand & x, const common_spec_coupled_cand & y) {
        return x.take > y.take || (x.take == y.take && x.id < y.id);
    });
}

namespace {

struct cnode {
    llama_token tok;
    int32_t     parent;
    int32_t     depth;
    int32_t     slot;
    float       reach;
    float       west;                          // take estimate before the online adapters
    uint8_t     kind;
    bool        scored  = false;
    llama_token sfx_tok = LLAMA_TOKEN_NULL;
    int32_t     sfx_len = 0;
    std::vector<int32_t> kids;                 // best first
    std::vector<common_spec_coupled_cand> opt; // best first
    size_t      next = 0;                      // first option not queued yet
};

// nodes in the order they were added: parents first, and any prefix is itself a best-first tree
struct coupled_grower {
    const common_spec_xtree_lattice & lat;
    const common_spec_xtree_params  & prm;
    const common_spec_xtree_cfg     & cfg;
    const int32_t max_depth;
    std::vector<cnode> nodes;

    coupled_grower(const common_spec_xtree_lattice & lat, llama_token anchor, const common_spec_xtree_params & prm)
        : lat(lat), prm(prm), cfg(common_spec_xtree_get_cfg()),
          max_depth(lat.data != nullptr && lat.k > 0 ? std::min(prm.max_depth, lat.n_pos) : 0) {
        add(-1, { anchor, 0, 1.0f, false }, 1.0f);
    }

    const float * row_of(int32_t i) const { return lat.data + (size_t) i * lat.stride; }

    // take chance of option j of node v after the online adapters
    float take(int32_t v, size_t j) const {
        const auto & o = nodes[v].opt[j];
        const float  g = !prm.calib ? 1.0f : j == 0 ? prm.calib->beta(nodes[v].depth + 1) : prm.calib->gamma(o.sfx ? 1 : 0);
        return std::min(0.98f, o.take * g);
    }

    int32_t add(int32_t parent, const common_spec_coupled_cand & c, float reach) {
        const int32_t id = (int32_t) nodes.size();
        cnode n;
        n.tok    = c.id;
        n.parent = parent;
        n.depth  = parent < 0 ? 0 : nodes[parent].depth + 1;
        n.slot   = c.slot;
        n.reach  = reach;
        n.west   = c.take;
        n.kind   = (uint8_t) (parent < 0 ? XTREE_ANCHOR : nodes[parent].kids.empty() ? XTREE_DRAWN : c.sfx ? XTREE_SUFFIX : XTREE_FIXED);
        if (n.depth < max_depth && !(parent >= 0 && prm.is_eog && prm.is_eog(n.tok))) {
            if (cfg.suffix && prm.sfx) {
                std::vector<llama_token> path = { n.tok };
                for (int32_t u = parent; u >= 0; u = nodes[u].parent) {
                    path.push_back(nodes[u].tok);
                }
                std::reverse(path.begin(), path.end());
                n.sfx_tok = prm.sfx->propose(path, cfg.suffix_min, cfg.suffix_scan, n.sfx_len);
            }
            common_spec_coupled_row(row_of(n.depth + 1), lat.k, n.slot, n.depth + 1, prm, n.sfx_tok, n.sfx_len, n.opt);
            n.scored = true;
        }
        if (parent >= 0) {
            nodes[parent].kids.push_back(id);
        }
        nodes.push_back(std::move(n));
        return id;
    }

    void grow(int32_t max_rows) {
        struct item { float key; uint64_t seq; int32_t node; size_t opt; };
        const auto worse = [](const item & a, const item & b) { return a.key < b.key || (a.key == b.key && a.seq > b.seq); };
        std::priority_queue<item, std::vector<item>, decltype(worse)> heap(worse);
        uint64_t seq = 0;
        auto push_next = [&](int32_t v) {
            auto & n = nodes[v];
            const auto dup = [&](llama_token t) {
                return std::any_of(n.kids.begin(), n.kids.end(), [&](int32_t c) { return nodes[c].tok == t; });
            };
            while (n.next < n.opt.size() && dup(n.opt[n.next].id)) {
                n.next++;
            }
            if (n.next < n.opt.size()) {
                // the best child goes first whatever the adapters say: it is the path the chain follows
                float key = n.reach * take(v, n.next);
                if (n.next > 0) {
                    key = std::min(key, nodes[n.kids.back()].reach);
                }
                heap.push({ key, seq++, v, n.next++ });
            }
        };
        push_next(0);
        while (!heap.empty() && (int32_t) nodes.size() < max_rows) {
            const item it = heap.top();
            heap.pop();
            const int32_t id = add(it.node, nodes[it.node].opt[it.opt], it.key);
            push_next(it.node);
            push_next(id);
        }
    }
};

// verify rows to open for the grown list: the block size with the most estimated tokens per ms
int32_t coupled_pick_rows(const std::vector<cnode> & nodes, const common_spec_xtree_cfg & cfg, const common_spec_xtree_params & prm) {
    const int32_t n = (int32_t) nodes.size();
    int32_t last = cfg.min_rows;
    while (last < n && last + cfg.row_step <= cfg.max_rows) {
        last += cfg.row_step;
    }
    if (prm.cost == nullptr) {
        return last;
    }
    const double per_row = cfg.rowcost_lo + xtree_ctx_ramp(cfg, prm.n_past) * (cfg.rowcost_hi - cfg.rowcost_lo);
    int32_t best = cfg.min_rows;
    double  best_rate = 0.0, ms = 0.0, e = 0.0;
    int32_t i = 0;
    for (int32_t s = cfg.min_rows; s <= last; s += cfg.row_step) {
        for (; i < std::min(s, n); ++i) {
            e += nodes[i].reach;
        }
        double c = prm.cost->verify_ms(s);
        if (s > cfg.min_rows && !xtree_cost_seen(*prm.cost, s)) {
            c = std::max(c, ms + per_row * cfg.row_step); // not measured yet: the context-ramped cost per extra row
        }
        ms = c;
        const double rate = e / std::max(1e-6, c + prm.cost->draft_ms);
        if (s == cfg.min_rows || rate > best_rate * (1.0 + cfg.grow_margin)) {
            best      = s;
            best_rate = rate;
        }
    }
    if (cfg.explore > 0 && best < last && prm.round % (uint64_t) cfg.explore == (uint64_t) cfg.explore / 2) {
        best += cfg.row_step; // scheduled: keeps the cost of the next width current
    }
    return best;
}

} // namespace

common_spec_xtree common_spec_coupled_build(const common_spec_xtree_lattice & lat, llama_token anchor,
        const common_spec_xtree_params & prm) {
    common_spec_xtree xt;
    coupled_grower g(lat, anchor, prm);
    if (!g.nodes[0].scored || g.nodes[0].opt.empty()) {
        return xt;
    }
    g.grow(g.cfg.max_rows);
    auto & nodes = g.nodes;
    const int32_t rows = coupled_pick_rows(nodes, g.cfg, prm);
    if ((int32_t) nodes.size() > rows) {
        nodes.resize((size_t) rows);
        for (auto & v : nodes) {
            v.kids.erase(std::remove_if(v.kids.begin(), v.kids.end(), [&](int32_t c) { return c >= rows; }), v.kids.end());
        }
    }
    for (const auto & v : nodes) {
        xt.exp_tokens += v.reach;
    }
    for (llama_token t = 0; g.cfg.pad && (int32_t) nodes.size() < rows; ++t) {
        // distinct root children keep the batch at its block size
        const auto & kids = nodes[0].kids;
        if (std::none_of(kids.begin(), kids.end(), [&](int32_t c) { return nodes[c].tok == t; })) {
            cnode n;
            n.tok = t; n.parent = 0; n.depth = 1; n.slot = -1; n.reach = 0.0f; n.west = 0.0f; n.kind = XTREE_PAD;
            nodes[0].kids.push_back((int32_t) nodes.size());
            nodes.push_back(std::move(n));
            xt.n_pad++;
        }
    }

    // depth-first pre-order, best child first
    const int32_t n = (int32_t) nodes.size();
    std::vector<int32_t> col_of(nodes.size(), -1), order, st = { 0 };
    while (!st.empty()) {
        const int32_t v = st.back();
        st.pop_back();
        col_of[v] = (int32_t) order.size();
        order.push_back(v);
        st.insert(st.end(), nodes[v].kids.rbegin(), nodes[v].kids.rend());
    }
    auto & t = xt.tree;
    t.tok.resize(n);
    t.parent.resize(n);
    t.depth.resize(n);
    t.anc.resize(n);
    t.path_k.assign(n, 0);
    xt.drawn.assign(n, -1);
    xt.q.assign(n, {});
    xt.kind.resize(n);
    xt.reach.resize(n);
    xt.ahat.assign(n, 0.0f);
    xt.west.resize(n);
    xt.crow.assign(n, -1);
    xt.cids.assign(n, {});
    xt.cscore.assign(n, {});
    xt.pslot.resize(n);
    xt.sfx_tok.resize(n);
    xt.sfx_len.resize(n);
    for (int32_t c = 0; c < n; ++c) {
        const cnode & v = nodes[order[c]];
        t.tok[c]      = v.tok;
        t.parent[c]   = v.parent < 0 ? -1 : col_of[v.parent];
        t.depth[c]    = v.depth;
        t.anc[c]      = (v.parent < 0 ? 0 : t.anc[t.parent[c]]) | (uint64_t(1) << c);
        xt.kind[c]    = v.kind;
        xt.reach[c]   = v.reach;
        xt.west[c]    = v.west;
        xt.pslot[c]   = (int16_t) v.slot;
        xt.sfx_tok[c] = v.sfx_tok;
        xt.sfx_len[c] = (int16_t) v.sfx_len;
        if (!v.kids.empty()) {
            xt.drawn[c] = col_of[v.kids[0]];
            xt.ahat[c]  = nodes[v.kids[0]].west;
        }
        if (v.scored) {
            const float * r = g.row_of(v.depth + 1);
            xt.crow[c] = v.depth + 1;
            xt.cids[c].assign(r, r + lat.k);
            xtree_row_scores(r, lat.k, v.slot, 1.0f, xt.cscore[c]);
        }
    }
    t.path_k[0] = -1;
    for (int32_t c = xt.drawn[0]; c >= 0; c = xt.drawn[c]) {
        t.path_k[c] = -1;
        xt.chain.push_back(t.tok[c]);
    }
    xt.coupled       = true;
    xt.n_rows_opened = rows;
    xt.n_past  = prm.n_past;
    xt.ent_ema = prm.ent_ema;
    xt.temp    = prm.temp;
    xt.f_top_k = prm.f_top_k;
    xt.f_top_p = prm.f_top_p;
    xt.f_min_p = prm.f_min_p;
    return xt;
}

void common_spec_coupled_chain(const common_spec_xtree_lattice & lat, llama_token anchor, const common_spec_xtree_params & prm,
        std::vector<llama_token> & out, std::vector<float> & take) {
    take.clear();
    coupled_grower g(lat, anchor, prm);
    for (int32_t v = 0; !g.nodes[v].opt.empty(); ) {
        const auto c = g.nodes[v].opt[0];
        out.push_back(c.id);
        take.push_back(c.take);
        v = g.add(v, c, g.nodes[v].reach * c.take);
    }
}

//
// walk
//

size_t common_spec_xtree_walk_result::n_chain_accepted(size_t n_chain) const {
    size_t k = 0;
    while (k < n_chain && k < cols.size() && cols[k] == (int32_t) k + 1) {
        ++k;
    }
    return k;
}

void common_spec_xtree_rate::observe(int32_t n_chain, int32_t n_branch, float round_ms) {
    const int32_t n_tokens = n_chain + n_branch;
    if (last < 0 || n_tokens <= 0 || !(round_ms > 0.0f)) {
        return;
    }
    tok[last] = tok[last] * 0.995 + (double) n_tokens;
    ms[last]  = ms[last]  * 0.995 + (double) round_ms;
    tpm[last] = tok[last] / ms[last];
    n[last]  += 1;
}

common_spec_xtree_walk_result common_spec_xtree_walk(const common_spec_xtree & xt,
        const std::function<llama_token(int32_t col, const std::vector<llama_token_data> * q, llama_token d)> & emit,
        const std::function<bool(llama_token)> & stop) {
    common_spec_xtree_walk_result r;
    if (xt.size() == 0) {
        return r;
    }
    int32_t col = 0;
    for (;;) {
        const int32_t dc = xt.drawn[col];
        const std::vector<llama_token_data> * q = dc >= 0 && !xt.q[col].empty() ? &xt.q[col] : nullptr;
        const llama_token d = q ? xt.tree.tok[dc] : LLAMA_TOKEN_NULL;
        const llama_token y = emit(col, q, d);
        r.tokens.push_back(y);
        if (q || (xt.coupled && dc >= 0)) {
            (y == xt.tree.tok[dc] ? r.n_drawn_acc : r.n_drawn_rej)++;
        }
        if (stop && stop(y)) {
            r.stopped = true;
            break;
        }
        const int32_t c = xt.tree.child(col, y);
        if (c < 0) {
            break;
        }
        if (c != dc) {
            bool is_extra_drawn = false;
            if ((size_t) col < xt.drawn_cols.size()) {
                for (size_t m = 1; m < xt.drawn_cols[col].size(); ++m) {
                    if (xt.drawn_cols[col][m] == c) {
                        is_extra_drawn = true;
                        break;
                    }
                }
            }
            if (is_extra_drawn) {
                r.n_drawn_extra_hit++;
                r.n_fixed_hit++;
            } else {
                switch (xt.kind[c]) {
                    case XTREE_SUFFIX: r.n_suffix_hit++; break;
                    case XTREE_PAD:    r.n_pad_hit++;    break;
                    default:           r.n_fixed_hit++;  break;
                }
            }
        }
        r.cols.push_back(c);
        col = c;
    }
    return r;
}

//
// calibration feed
//

void common_spec_xtree_observe(common_spec_xtree_calib & cal, const common_spec_xtree & xt, int32_t col,
        const llama_token_data * p, size_t n_p) {
    if (col < 0 || col >= (int32_t) xt.size() || xt.crow[col] < 1 || xt.cids[col].empty() || xt.q[col].empty() || n_p == 0) {
        return;
    }
    const int32_t K = (int32_t) xt.cids[col].size();
    // p of each lattice candidate
    std::vector<float> pc((size_t) K, 0.0f);
    for (int32_t s = 0; s < K; ++s) {
        const llama_token id = xt.cids[col][s];
        for (size_t j = 0; j < n_p; ++j) {
            if (p[j].id == id) {
                pc[s] = p[j].p;
                break;
            }
        }
    }
    // a row view as the proposal function reads it: [ids][scores of predecessor 0]
    std::vector<float> row((size_t) 2 * K);
    for (int32_t s = 0; s < K; ++s) {
        row[s]     = (float) xt.cids[col][s];
        row[K + s] = xt.cscore[col][s];
    }
    const int b = common_spec_xtree_calib::bucket(xt.crow[col]);
    for (int t = 0; t < common_spec_xtree_calib::NT; ++t) {
        for (int c = 0; c < common_spec_xtree_calib::NC; ++c) {
            cal.acc[b][t][c] *= cal.decay;
        }
    }
    cal.w[b]     = cal.w[b] * cal.decay + 1.0;
    cal.w_a[b]   = cal.w_a[b] * cal.decay + 1.0;
    cal.a_obs[b] *= cal.decay;
    cal.a_est[b] *= cal.decay;
    std::vector<llama_token_data> q;
    std::vector<float> ph;
    for (int t = 0; t < common_spec_xtree_calib::NT; ++t) {
        for (int c = 0; c < common_spec_xtree_calib::NC; ++c) {
            common_spec_xtree_proposal(row.data(), K, 0, xt.temp, common_spec_xtree_calib::TS[t], common_spec_xtree_calib::TRIM[c],
                    xt.f_top_k, xt.f_top_p, xt.f_min_p, q, (t == 0 && c == 0) ? &ph : nullptr);
            double a = 0.0;
            for (const auto & e : q) {
                for (int32_t s = 0; s < K; ++s) {
                    if (xt.cids[col][s] == e.id) {
                        a += std::min(e.p, pc[s]);
                        break;
                    }
                }
            }
            cal.acc[b][t][c] += a;
        }
    }
    // accept model: the true alpha of the q used vs the drafter's own estimate of it
    double ao = 0.0, ae = 0.0;
    if (common_spec_xtree_get_cfg().fit && xt.drawn[col] >= 0) {
        // v5: the exact accept chance of the token that was drawn, min(1, p(d)/q(d)), vs the fitted A(d)
        const llama_token d = xt.tree.tok[xt.drawn[col]];
        float pd = 0.0f, qd = 0.0f;
        for (size_t j = 0; j < n_p; ++j) {
            if (p[j].id == d) {
                pd = p[j].p;
                break;
            }
        }
        for (const auto & e : xt.q[col]) {
            if (e.id == d) {
                qd = e.p;
                break;
            }
        }
        ao = qd > 0.0f ? std::min(1.0f, pd / qd) : 0.0f;
        ae = xt.ahat[col];
    } else
    for (const auto & e : xt.q[col]) {
        for (int32_t s = 0; s < K; ++s) {
            if (xt.cids[col][s] == e.id) {
                ao += std::min(e.p, pc[s]);
                ae += std::min(e.p, ph[s]);
                break;
            }
        }
    }
    cal.a_obs[b] += ao;
    cal.a_est[b] += ae;
    cal.n_obs++;
}

void common_spec_xtree_observe_chain(common_spec_xtree_calib & cal, const common_spec_xtree & xt, int32_t n_accepted) {
    const int32_t L = (int32_t) xt.chain.size();
    for (int32_t c = 0; c < L && c <= n_accepted; ++c) {
        if (c >= (int32_t) xt.drawn.size() || xt.drawn[c] != c + 1 || xt.crow[c] < 0 || xt.ahat[c] <= 0.0f) {
            break;
        }
        const int b = common_spec_xtree_calib::bucket(xt.crow[c]);
        cal.w_a[b]   = cal.w_a[b] * cal.decay + 1.0;
        cal.a_obs[b] = cal.a_obs[b] * cal.decay + (c < n_accepted ? 1.0 : 0.0);
        cal.a_est[b] = cal.a_est[b] * cal.decay + xt.ahat[c];
    }
}

void common_spec_xtree_observe_walk(common_spec_xtree_calib & cal, const common_spec_xtree & xt,
        const common_spec_xtree_walk_result & w) {
    const int32_t n = (int32_t) xt.size();
    if (n == 0 || w.tokens.empty()) {
        return;
    }
    // parent column of each emitted token: tokens[0] at column 0, tokens[j + 1] at cols[j]
    for (size_t i = 0; i < w.tokens.size(); ++i) {
        const int32_t pc = i == 0 ? 0 : (i - 1 < w.cols.size() ? w.cols[i - 1] : -1);
        if (pc < 0 || pc >= n || xt.reach[pc] <= 0.0f) {
            continue;
        }
        if (xt.coupled && xt.drawn[pc] >= 0) {
            const int b = common_spec_xtree_calib::bucket(xt.crow[pc]);
            cal.w_a[b]   = cal.w_a[b] * cal.decay + 1.0;
            cal.a_obs[b] = cal.a_obs[b] * cal.decay + (w.tokens[i] == xt.tree.tok[xt.drawn[pc]] ? 1.0 : 0.0);
            cal.a_est[b] = cal.a_est[b] * cal.decay + xt.ahat[pc];
        }
        for (int32_t c = pc + 1; c < n; ++c) {
            if (xt.tree.parent[c] != pc || xt.drawn[pc] == c || (xt.kind[c] != XTREE_FIXED && xt.kind[c] != XTREE_SUFFIX)) {
                continue;
            }
            const int k = xt.kind[c] == XTREE_FIXED ? 0 : 1;
            cal.g_w[k]   = cal.g_w[k] * cal.decay + 1.0;
            cal.g_obs[k] = cal.g_obs[k] * cal.decay + (w.tokens[i] == xt.tree.tok[c] ? 1.0 : 0.0);
            const float est = xt.coupled || common_spec_xtree_get_cfg().fit ? xt.west[c] : std::min(1.0f, xt.reach[c] / xt.reach[pc]);
            cal.g_est[k] = cal.g_est[k] * cal.decay + est;
        }
    }
}

void common_spec_xtree_observe_entropy(common_spec_xtree_calib & cal, const llama_token_data * p, size_t n_p) {
    if (p == nullptr || n_p == 0) {
        return;
    }
    double h = 0.0, z = 0.0;
    for (size_t j = 0; j < n_p; ++j) {
        z += p[j].p;
    }
    if (!(z > 0.0)) {
        return;
    }
    for (size_t j = 0; j < n_p; ++j) {
        const double v = p[j].p / z;
        if (v > 0.0) {
            h -= v * std::log(v);
        }
    }
    cal.ent_ema = cal.ent_ema < 0.0 ? h : 0.875 * cal.ent_ema + 0.125 * h;
}

//
// trace (LLAMA_SPEC_XTREE_TRACE)
//

void common_spec_xtree_law_from_logits(const float * logits, const llama_token * ids, int32_t n_vocab, float temp,
        int32_t top_k, float top_p, float min_p, std::vector<llama_token_data> & out) {
    out.clear();
    if (logits == nullptr || n_vocab <= 0) {
        return;
    }
    const int32_t k = top_k > 0 ? std::min(top_k, n_vocab) : n_vocab;
    std::vector<int32_t> idx((size_t) n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        idx[i] = i;
    }
    auto gt = [logits](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    if (k < n_vocab) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), gt);
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(), gt);
    const float m = logits[idx[0]];
    std::vector<double> e(idx.size());
    double z = 0.0;
    for (size_t j = 0; j < idx.size(); ++j) {
        e[j] = std::exp((double) (logits[idx[j]] - m));
        z += e[j];
    }
    size_t keep = idx.size();
    if (top_p < 1.0f) {
        double cum = 0.0;
        for (size_t j = 0; j < idx.size(); ++j) {
            cum += e[j] / z;
            if (cum >= top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    if (min_p > 0.0f) {
        size_t j = 1;
        while (j < keep && e[j] / e[0] >= min_p) {
            ++j;
        }
        keep = j;
    }
    const double t = (std::isfinite(temp) && temp > 0.0f) ? temp : 1.0;
    double zt = 0.0;
    std::vector<double> et(keep);
    for (size_t j = 0; j < keep; ++j) {
        et[j] = std::exp((double) (logits[idx[j]] - m) / t);
        zt += et[j];
    }
    out.reserve(keep);
    for (size_t j = 0; j < keep; ++j) {
        out.push_back({ ids ? ids[idx[j]] : (llama_token) idx[j], logits[idx[j]], (float) (et[j] / zt) });
    }
}

static FILE * xtree_trace_file() {
    static FILE * f = [] () -> FILE * {
        const char * e = std::getenv("LLAMA_SPEC_XTREE_TRACE");
        if (e == nullptr || *e == '\0') {
            return nullptr;
        }
        FILE * h = std::fopen(e, "a");
        if (h == nullptr) {
            std::fprintf(stderr, "XTREE: cannot open trace file %s\n", e);
        }
        return h;
    }();
    return f;
}

bool common_spec_xtree_trace_on() {
    return xtree_trace_file() != nullptr;
}

void common_spec_xtree_trace_round(const common_spec_xtree & xt, const common_spec_xtree_walk_result & w,
        const std::function<void(int32_t col, std::vector<llama_token_data> & p)> & law) {
    FILE * f = xtree_trace_file();
    const int32_t n = (int32_t) xt.size();
    if (f == nullptr || n == 0) {
        return;
    }
    static uint64_t round_id = 0;
    ++round_id;
    // emitted token per walked column: tokens[0] at column 0, tokens[j + 1] at cols[j]
    std::vector<llama_token> emitted((size_t) n, LLAMA_TOKEN_NULL);
    for (size_t i = 0; i < w.tokens.size(); ++i) {
        const int32_t c = i == 0 ? 0 : (i - 1 < w.cols.size() ? w.cols[i - 1] : -1);
        if (c >= 0 && c < n) {
            emitted[c] = w.tokens[i];
        }
    }
    std::vector<llama_token_data> p;
    std::string line;
    for (int32_t c = 0; c < n; ++c) {
        if (c == 0 && xt.crow[c] < 1) {
            continue;
        }
        law(c, p); // leaves (no lattice row) too: their take chance is read from the parent's line
        if (p.empty()) {
            continue;
        }
        const int32_t K = (int32_t) xt.cids[c].size();
        const int32_t dc = xt.drawn[c];
        line.clear();
        line += string_format_xt("X %llu %d %d %d %d %d %d %lld %.4f %d %d %d %d %d %.4g |",
                (unsigned long long) round_id, n, c, xt.tree.parent[c], xt.crow[c], (int) xt.kind[c], (int) xt.pslot[c],
                (long long) xt.n_past, (double) xt.ent_ema, (int) xt.sfx_len[c], (int) xt.sfx_tok[c],
                dc >= 0 ? (int) xt.tree.tok[dc] : -1, (int) emitted[c], (int) xt.tree.tok[c], (double) xt.reach[c]);
        for (int32_t s = 0; s < K; ++s) {
            line += string_format_xt(" %d", (int) xt.cids[c][s]);
        }
        line += " |";
        for (int32_t s = 0; s < K; ++s) {
            line += string_format_xt(" %.4g", (double) xt.cscore[c][s]);
        }
        line += " |";
        // the q the drawn child came from (id:p), then the target law (id:p, p >= 1e-5)
        if (dc >= 0) {
            for (const auto & e : xt.q[c]) {
                line += string_format_xt(" %d:%.5g", (int) e.id, (double) e.p);
            }
        }
        line += " |";
        for (const auto & e : p) {
            if (e.p >= 1e-5f) {
                line += string_format_xt(" %d:%.5g", (int) e.id, (double) e.p);
            }
        }
        line += "\n";
        std::fputs(line.c_str(), f);
    }
    std::fflush(f);
}

//
// Multi-user N>=5 fairness & cross-stream best-first speculative tree growth
//

bool common_spec_mu_fair_on() {
    if (ggml_defaults_legacy()) {
        return false;
    }
    const char * e = std::getenv("LLAMA_SPEC_MU_FAIR");
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
        std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0 ||
        std::strcmp(e, "no") == 0 || std::strcmp(e, "NO") == 0) {
        return false;
    }
    return true;
}

int32_t common_spec_mu_batch_max_m(int32_t n_spec) {
    if (n_spec <= 4 || !common_spec_mu_fair_on()) {
        return 64;
    }
    return 40;
}

float common_spec_mu_grow_tail_lambda(int32_t n_spec) {
    if (n_spec <= 4) {
        return COMMON_SPEC_MU_GROW_TAIL_LAMBDA;
    }
    if (!common_spec_mu_fair_on()) {
        return 0.0f;
    }
    switch (n_spec) {
        case 5:  return 0.01f;
        case 6:  return 0.02f;
        case 7:  return 0.03f;
        default: return COMMON_SPEC_MU_GROW_TAIL_LAMBDA;
    }
}

int32_t common_spec_mu_suffix_cap(int32_t n_spec, int32_t max_verify_m) {
    const int32_t m = std::max(1, max_verify_m);
    if (n_spec <= 4 || !common_spec_mu_fair_on()) {
        if (m <= 32) {
            return 10;
        }
        if (m <= 48) {
            return 14;
        }
        return 24;
    }
    return std::max(1, std::min(m / n_spec + 3, 8));
}

int32_t common_spec_mu_canonical_pad_m(int32_t used, int32_t max_m) {
    const int32_t raw_cap = std::min(max_m, 128);
    const int32_t cap = (raw_cap >= 16) ? ((raw_cap / 8) * 8) : std::max(1, raw_cap);
    int32_t p = 16;
    if (used <= 16) {
        p = 16;
    } else if (used <= 64) {
        p = ((used + 7) / 8) * 8;
    } else {
        p = ((used + 15) / 16) * 16;
    }
    return std::min(p, cap);
}

int32_t common_spec_mu_choose_k_draft(int32_t n_spec, int32_t df_max_m, int32_t max_verify_m) {
    if (n_spec <= 0 || n_spec > 16 || df_max_m <= 0) {
        return 0;
    }
    if (n_spec >= 5 && n_spec <= 8 && max_verify_m <= 32 && n_spec * 4 <= df_max_m) {
        return 4;
    }
    if (n_spec >= 5 && n_spec <= 8 && max_verify_m <= 48 && n_spec * 6 <= df_max_m) {
        return 6;
    }
    if (n_spec <= 8 && n_spec * 16 <= df_max_m && (n_spec <= 4 || max_verify_m >= 96)) {
        return 16;
    }
    if (n_spec <= 8 && n_spec * 8 <= df_max_m && (n_spec <= 4 || max_verify_m >= 48)) {
        return 8;
    }
    if (n_spec <= 8 && n_spec * 6 <= df_max_m && max_verify_m >= 24) {
        return 6;
    }
    if (n_spec * 4 <= df_max_m) {
        return 4;
    }
    return 0;
}

common_spec_xtree_growth_cursor common_spec_xtree_growth_cursor::from_xtree(
        common_spec_xtree xt,
        std::vector<float> pre_draw_worths,
        int32_t max_nodes) {
    common_spec_xtree_growth_cursor c;
    const int32_t n = (int32_t) xt.size();
    c.xt = std::move(xt);
    if (n <= 0) {
        c.used = 0;
        c.max_nodes = 0;
        return c;
    }
    // Count only non-padding prefix columns so XTREE_PAD rows can never steal budget.
    int32_t real_n = n;
    for (int32_t i = 0; i < n && (size_t) i < c.xt.kind.size(); ++i) {
        if (c.xt.kind[i] == XTREE_PAD) {
            real_n = i;
            break;
        }
    }
    if (real_n < 1) {
        real_n = 1;
    }
    if ((int32_t) pre_draw_worths.size() != n) {
        // Depth-based structural fallback (never reads xt.reach).
        // Because a node's depth in a built XTREE can depend on earlier draws,
        // finish() unconditionally resets off-chain and extra drawn children so
        // rejection sampling stays distribution-exact even when row count varies.
        pre_draw_worths.assign((size_t) n, 0.0f);
        for (int32_t i = 0; i < real_n; ++i) {
            if (i == 0) {
                pre_draw_worths[0] = 1.0f;
            } else {
                const int32_t d = ((size_t) i < c.xt.tree.depth.size()) ? c.xt.tree.depth[i] : 1;
                pre_draw_worths[i] = std::pow(0.85f, (float) d);
            }
        }
    }
    for (int32_t i = 0; i < n && (size_t) i < c.xt.kind.size(); ++i) {
        if (c.xt.kind[i] == XTREE_PAD) {
            pre_draw_worths[i] = -1.0f;
        }
    }
    c.worths = std::move(pre_draw_worths);
    c.used = 1;
    c.max_nodes = std::max(1, std::min(max_nodes, real_n));
    return c;
}

common_spec_xtree_growth_cursor common_spec_xtree_growth_cursor::from_suffix_linear(
        llama_token anchor,
        const std::vector<llama_token> & draft,
        int32_t max_nodes) {
    common_spec_xtree_growth_cursor c;
    const int32_t cap_nodes = std::max(1, std::min(max_nodes, 64));
    const int32_t cap_draft = std::max(0, std::min(cap_nodes - 1, (int32_t) draft.size()));
    const int32_t n = 1 + cap_draft;

    c.xt.tree.tok.resize((size_t) n);
    c.xt.tree.parent.resize((size_t) n);
    c.xt.tree.depth.resize((size_t) n);
    c.xt.tree.anc.resize((size_t) n);
    c.xt.tree.path_k.assign((size_t) n, -1);
    c.xt.drawn.assign((size_t) n, -1);
    c.xt.q.resize((size_t) n);
    c.xt.drawn_cols.resize((size_t) n);
    c.xt.drawn_q.resize((size_t) n);
    c.xt.kind.assign((size_t) n, XTREE_SUFFIX);
    c.xt.reach.assign((size_t) n, 0.0f);
    c.xt.ahat.assign((size_t) n, 0.0f);
    c.xt.west.assign((size_t) n, 0.0f);
    c.xt.crow.assign((size_t) n, -1);
    c.xt.cids.resize((size_t) n);
    c.xt.cscore.resize((size_t) n);
    c.xt.pslot.assign((size_t) n, -1);
    c.xt.sfx_tok.assign((size_t) n, LLAMA_TOKEN_NULL);
    c.xt.sfx_len.assign((size_t) n, 0);

    c.worths.resize((size_t) n);
    c.xt.tree.tok[0]    = anchor;
    c.xt.tree.parent[0] = -1;
    c.xt.tree.depth[0]  = 0;
    c.xt.tree.anc[0]    = 1ULL;
    c.xt.kind[0]        = XTREE_ANCHOR;
    c.xt.reach[0]       = 1.0f;
    c.worths[0]         = 1.0f;

    for (int32_t j = 0; j < cap_draft; ++j) {
        const int32_t col = j + 1;
        c.xt.tree.tok[col]    = draft[j];
        c.xt.tree.parent[col] = col - 1;
        c.xt.tree.depth[col]  = col;
        c.xt.tree.anc[col]    = c.xt.tree.anc[col - 1] | (col < 64 ? (1ULL << col) : 0ULL);
        c.worths[col]         = 0.92f * std::pow(0.98f, (float) j);
        c.xt.reach[col]       = c.worths[col];
        c.xt.chain.push_back(draft[j]);
    }
    c.xt.n_rows_opened = n;
    c.used = 1;
    c.max_nodes = n;
    return c;
}

bool common_spec_xtree_growth_cursor::peek_marginal(float & out_worth) const {
    if (used < max_nodes && used < (int32_t) xt.size() && used < (int32_t) worths.size()) {
        if ((size_t) used < xt.kind.size() && xt.kind[used] == XTREE_PAD) {
            return false;
        }
        out_worth = worths[used];
        return true;
    }
    return false;
}

bool common_spec_xtree_growth_cursor::take_next() {
    float dummy = 0.0f;
    if (!peek_marginal(dummy)) {
        return false;
    }
    used += 1;
    return true;
}

common_spec_xtree common_spec_xtree_growth_cursor::finish() {
    const int32_t old_n = (int32_t) xt.size();
    const int32_t n = std::max(0, std::min(used, old_n));
    auto trunc = [n](auto & vec) {
        if ((int32_t) vec.size() > n) {
            vec.resize((size_t) n);
        }
    };
    trunc(xt.tree.tok);
    trunc(xt.tree.parent);
    trunc(xt.tree.depth);
    trunc(xt.tree.anc);
    trunc(xt.tree.path_k);
    trunc(xt.drawn);
    trunc(xt.q);
    trunc(xt.drawn_cols);
    trunc(xt.drawn_q);
    trunc(xt.kind);
    trunc(xt.reach);
    trunc(xt.ahat);
    trunc(xt.west);
    trunc(xt.crow);
    trunc(xt.cids);
    trunc(xt.cscore);
    trunc(xt.pslot);
    trunc(xt.sfx_tok);
    trunc(xt.sfx_len);

    const size_t max_chain = (n > 1) ? (size_t) (n - 1) : 0u;
    if (xt.chain.size() > max_chain) {
        xt.chain.resize(max_chain);
    }
    if (xt.chain_q.size() > max_chain) {
        xt.chain_q.resize(max_chain);
    }

    // Unconditionally keep ONLY fixed-position chain-edge primary drawn children
    // (dropping ALL extra drawn children m >= 1 and resetting ALL off-chain drawn
    // children). Even when row count varies across draws via depth-based fallback
    // worths, this guarantees exact rejection sampling (max TV = machine epsilon).
    for (int32_t i = 0; i < n; ++i) {
        const bool has_dc = ((size_t) i < xt.drawn_cols.size() && !xt.drawn_cols[i].empty());
        if (has_dc) {
            const bool is_chain_edge = (i < (int32_t) xt.chain.size()) && (xt.drawn_cols[i][0] == i + 1);
            const size_t max_keep = (is_chain_edge && (i + 1) < n) ? 1u : 0u;
            size_t keep = 0;
            while (keep < max_keep && keep < xt.drawn_cols[i].size() &&
                   xt.drawn_cols[i][keep] >= 0 && xt.drawn_cols[i][keep] < n) {
                ++keep;
            }
            if (keep == 0) {
                if ((size_t) i < xt.drawn.size()) { xt.drawn[i] = -1; }
                if ((size_t) i < xt.q.size())     { xt.q[i].clear(); }
                if ((size_t) i < xt.ahat.size())  { xt.ahat[i] = 0.0f; }
                xt.drawn_cols[i].clear();
                if ((size_t) i < xt.drawn_q.size()) { xt.drawn_q[i].clear(); }
            } else {
                xt.drawn_cols[i].resize(keep);
                if ((size_t) i < xt.drawn_q.size() && xt.drawn_q[i].size() > keep) {
                    xt.drawn_q[i].resize(keep);
                }
                if ((size_t) i < xt.drawn.size()) {
                    xt.drawn[i] = xt.drawn_cols[i][0];
                }
                if ((size_t) i < xt.q.size() && (size_t) i < xt.drawn_q.size() && !xt.drawn_q[i].empty()) {
                    xt.q[i] = xt.drawn_q[i][0];
                }
            }
        } else if ((size_t) i < xt.drawn.size() && xt.drawn[i] >= 0) {
            const bool is_chain_edge = (i < (int32_t) xt.chain.size()) && (xt.drawn[i] == i + 1);
            if (xt.drawn[i] >= n || !is_chain_edge) {
                xt.drawn[i] = -1;
                if ((size_t) i < xt.q.size())    { xt.q[i].clear(); }
                if ((size_t) i < xt.ahat.size()) { xt.ahat[i] = 0.0f; }
            }
        }
    }

    xt.n_rows_opened = n;
    int32_t pads = 0;
    float exp_tok = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        if ((size_t) i < xt.kind.size() && xt.kind[i] == XTREE_PAD) {
            ++pads;
        }
        if ((size_t) i < xt.reach.size()) {
            exp_tok += xt.reach[i];
        }
    }
    xt.n_pad = pads;
    xt.exp_tokens = exp_tok;
    return std::move(xt);
}

static bool mu_best_marginal(
        const std::vector<common_spec_xtree_growth_cursor> & cursors,
        int32_t max_used_filter,
        int32_t & out_idx,
        float & out_w) {
    bool found = false;
    int32_t best_i = -1;
    float best_w = -INFINITY;
    for (size_t i = 0; i < cursors.size(); ++i) {
        if (max_used_filter >= 0 && cursors[i].used_count() >= max_used_filter) {
            continue;
        }
        float w = 0.0f;
        if (cursors[i].peek_marginal(w) && w > best_w) {
            best_w = w;
            best_i = (int32_t) i;
            found = true;
        }
    }
    if (found) {
        out_idx = best_i;
        out_w = best_w;
    }
    return found;
}

std::vector<int32_t> common_spec_mu_allocate_budgets(
        const std::vector<std::vector<float>> & pre_draw_worths,
        const std::vector<int32_t> & caps,
        int32_t spec_budget,
        float tail_lambda) {
    const int32_t n_spec = (int32_t) pre_draw_worths.size();
    std::vector<int32_t> used((size_t) n_spec, 1);
    if (n_spec <= 0 || spec_budget <= 0) {
        return std::vector<int32_t>((size_t) std::max(0, n_spec), 0);
    }
    std::vector<int32_t> eff_cap((size_t) n_spec, 1);
    int32_t total_used = 0;
    for (int32_t i = 0; i < n_spec; ++i) {
        const int32_t c_in = ((size_t) i < caps.size()) ? caps[i] : (int32_t) pre_draw_worths[i].size();
        eff_cap[i] = std::max(1, std::min(c_in, (int32_t) pre_draw_worths[i].size()));
        total_used += used[i];
    }
    if (total_used >= spec_budget) {
        return used;
    }
    const bool use_fair = (n_spec >= 5) && common_spec_mu_fair_on();
    const int32_t fair_share = use_fair ? (spec_budget / n_spec) : 0;
    const int32_t soft_floor_start = n_spec * 4;

    // Phase 1: hard fair floor; lift every stream to min(fair_share, cap) first.
    if (use_fair) {
        while (total_used < spec_budget) {
            int32_t pick_i = -1;
            float best_w = -INFINITY;
            for (int32_t i = 0; i < n_spec; ++i) {
                if (used[i] < fair_share && used[i] < eff_cap[i]) {
                    const float w = pre_draw_worths[i][used[i]];
                    if (w > best_w) {
                        best_w = w;
                        pick_i = i;
                    }
                }
            }
            if (pick_i < 0) {
                break;
            }
            used[pick_i] += 1;
            total_used += 1;
        }
    }

    // Phase 2: greedy surplus allocation up to each stream's cap, pruned by tail_lambda.
    while (total_used < spec_budget) {
        int32_t pick_i = -1;
        float best_w = -INFINITY;
        for (int32_t i = 0; i < n_spec; ++i) {
            if (used[i] < eff_cap[i]) {
                const float w = pre_draw_worths[i][used[i]];
                if (w > best_w) {
                    best_w = w;
                    pick_i = i;
                }
            }
        }
        if (pick_i < 0) {
            break;
        }
        if (total_used >= soft_floor_start && best_w < tail_lambda) {
            break;
        }
        used[pick_i] += 1;
        total_used += 1;
    }
    return used;
}

int32_t common_spec_mu_grow_together(
        std::vector<common_spec_xtree_growth_cursor> & cursors,
        int32_t spec_budget,
        float tail_lambda) {
    int32_t total_used = 0;
    for (const auto & c : cursors) {
        total_used += c.used_count();
    }
    const int32_t n_spec = (int32_t) cursors.size();
    if (n_spec <= 0 || total_used >= spec_budget) {
        return total_used;
    }
    const int32_t soft_floor_start = n_spec * 4;
    const bool use_fair = (n_spec >= 5) && common_spec_mu_fair_on();
    const int32_t fair_share = use_fair ? (spec_budget / n_spec) : 0;

    // Phase 1: hard fair floor; bring every stream to min(fair_share, cap) before
    // any stream can consume surplus slots (prevents cold-stream starvation to 1 row).
    if (use_fair) {
        while (total_used < spec_budget) {
            int32_t pick_i = -1;
            float best_w = 0.0f;
            if (!mu_best_marginal(cursors, fair_share, pick_i, best_w)) {
                break;
            }
            if (cursors[(size_t) pick_i].take_next()) {
                total_used += 1;
            } else {
                break;
            }
        }
    }

    // Phase 2: greedy surplus allocation up to each cursor's cap, honoring tail_lambda.
    while (total_used < spec_budget) {
        int32_t pick_i = -1;
        float best_w = 0.0f;
        if (!mu_best_marginal(cursors, -1, pick_i, best_w)) {
            break;
        }
        if (total_used >= soft_floor_start && best_w < tail_lambda) {
            break;
        }
        if (cursors[(size_t) pick_i].take_next()) {
            total_used += 1;
        } else {
            break;
        }
    }
    return total_used;
}

int32_t common_spec_mu_fill_bucket_free_slots(
        std::vector<common_spec_xtree_growth_cursor> & cursors,
        int32_t spec_budget,
        int32_t n_plain,
        int32_t total_used) {
    const int32_t padded = common_spec_mu_canonical_pad_m(total_used + n_plain, spec_budget + n_plain);
    const int32_t target_spec = std::max(0, padded - n_plain);
    while (total_used < target_spec) {
        int32_t pick_i = -1;
        float best_w = 0.0f;
        if (!mu_best_marginal(cursors, -1, pick_i, best_w)) {
            break;
        }
        if (cursors[(size_t) pick_i].take_next()) {
            total_used += 1;
        } else {
            break;
        }
    }
    return total_used;
}
