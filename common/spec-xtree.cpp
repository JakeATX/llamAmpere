#include "spec-xtree.h"

#include "spec-lattice.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>

static std::atomic<int> g_xtree_force{0};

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
        c.row_step   = 8;
        c.max_rows   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_ROWS", 32.0f, 8.0f, 32.0f);
        c.max_rows   = std::max(8, c.max_rows / 8 * 8);
        c.min_rows   = (int32_t) xtree_env_f("LLAMA_SPEC_XTREE_MIN_ROWS", 8.0f, 8.0f, 32.0f);
        c.min_rows   = std::min(c.max_rows, std::max(8, c.min_rows / 8 * 8));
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
        return c;
    }();
    return cfg;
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

void common_spec_xtree_proposal(const float * row, int32_t k, int32_t pred, float temp, float ts, float trim,
        int32_t f_top_k, float f_top_p, float f_min_p, std::vector<llama_token_data> & q, std::vector<float> * p_hat) {
    q.clear();
    const float * scores = row + k + (size_t) pred * k;
    const float t_p = (std::isfinite(temp) && temp > 0.0f) ? temp : 1.0f;
    const float t_q = t_p * ((std::isfinite(ts) && ts > 0.0f) ? ts : 1.0f);
    float smax = -INFINITY;
    for (int32_t c = 0; c < k; ++c) {
        smax = std::max(smax, scores[c]);
    }
    // the drafter's own law at the request temperature, and its nucleus (the request's cut, ranked by probability,
    // ties: lower slot first; the top candidate always stays)
    std::vector<float> ph((size_t) k);
    double z = 0.0;
    for (int32_t c = 0; c < k; ++c) {
        ph[c] = std::exp((scores[c] - smax) / t_p);
        z += ph[c];
    }
    for (int32_t c = 0; c < k; ++c) {
        ph[c] = (float) (ph[c] / z);
    }
    std::vector<uint8_t> keep((size_t) k, 1);
    if (f_top_k > 0 || f_top_p < 1.0f || f_min_p > 0.0f) {
        std::vector<int32_t> idx((size_t) k);
        for (int32_t c = 0; c < k; ++c) {
            idx[c] = c;
        }
        std::stable_sort(idx.begin(), idx.end(), [&ph](int32_t a, int32_t b) { return ph[a] > ph[b]; });
        const float pmax = ph[idx[0]];
        float before = 0.0f;
        for (int32_t r = 0; r < k; ++r) {
            const int32_t c = idx[r];
            keep[c] = r == 0 || ((f_top_k <= 0 || r < f_top_k) && before <= f_top_p && ph[c] >= f_min_p * pmax);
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
            (*p_hat)[c] = keep[c] ? (float) (ph[c] / zk) : 0.0f;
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

namespace {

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
        if (v.slot >= 0) {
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
            heap.push({ v.reach * v.alpha_hat, seq++, id, XTREE_DRAWN, LLAMA_TOKEN_NULL, -1, v.alpha_hat });
            // fixed lattice children: best residual mass max(0, p_hat - q)
            if (cfg.max_fixed > 0) {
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
            if (t != LLAMA_TOKEN_NULL) {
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

    auto draw = [&](int32_t v) {
        // one uniform, q walked in its stored (id-ascending) order; a round-off overshoot keeps the last entry
        const auto & q = nodes[v].q;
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
        const float beta = prm.calib ? prm.calib->beta(crow) : 1.0f;
        const float acc = std::min(1.0f, beta * pd / std::max(1e-12f, nodes[v].q[j].p));
        const int32_t old = find_kid(v, d);
        if (old >= 0) {
            nodes[v].drawn = old;
            nodes[old].reach = std::max(nodes[old].reach, nodes[v].reach * acc);
            return false; // no new row
        }
        const int32_t id = make(v, d, s_d, nodes[v].reach * acc, XTREE_DRAWN);
        nodes[v].drawn = id;
        return true;
    };

    // root and its drawn child first: the drawn path from the root is the chain the server verifies first
    make(-1, anchor, 0, 1.0f, XTREE_ANCHOR);
    if (!nodes[0].has_prop) {
        return xt;
    }
    int32_t rows = 1;
    int32_t S = std::min(cfg.min_rows, cfg.max_rows);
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
    auto want_grow = [&](int32_t s_now) {
        if (s_now + cfg.row_step > cfg.max_rows || heap.empty()) {
            return false;
        }
        if (cfg.grow_fixed || prm.cost == nullptr) {
            const int32_t gi = std::min(2, s_now / cfg.row_step - 1);
            float thr = cfg.grow[std::max(0, gi)];
            if (gi <= 0) {
                const double f = cfg.ctx_hi > cfg.ctx_lo
                    ? std::min(1.0, std::max(0.0, (double) (prm.n_past - cfg.ctx_lo) / (double) (cfg.ctx_hi - cfg.ctx_lo)))
                    : 0.0;
                thr = (float) (cfg.grow[0] + f * (cfg.grow1_hi - cfg.grow[0]));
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
        const double c1 = (double) prm.cost->verify_ms(s_now + cfg.row_step) + draft_ms;
        return c0 > 0.0 && c1 > 0.0 && (e + gain) / c1 > (e / c0) * (1.0 + cfg.grow_margin);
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
            }
            continue;
        }
        if (find_kid(v, o.tok) >= 0 || nodes[v].depth >= max_depth) {
            continue;
        }
        make(v, o.tok, o.slot, nodes[v].reach * o.w, o.type);
        rows++;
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
    xt.kind.assign(n, 0);
    xt.reach.assign(n, 0.0f);
    xt.ahat.assign(n, 0.0f);
    xt.crow.assign(n, -1);
    xt.cids.assign(n, {});
    xt.cscore.assign(n, {});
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
        if (v.drawn >= 0) {
            xt.drawn[c] = col_of[v.drawn];
            xt.q[c]     = v.q;
            xt.ahat[c]  = v.alpha_raw;
        }
        if (v.has_prop) {
            const int32_t crow = v.depth + 1;
            const float * r = row_of(crow);
            xt.crow[c] = crow;
            xt.cids[c].resize(K);
            for (int32_t s = 0; s < K; ++s) {
                xt.cids[c][s] = (llama_token) r[s];
            }
            const float * sc = r + K + (size_t) v.slot * K;
            xt.cscore[c].assign(sc, sc + K);
        }
    }
    return xt;
}

//
// walk
//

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
        if (q) {
            (y == d ? r.n_drawn_acc : r.n_drawn_rej)++;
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
            switch (xt.kind[c]) {
                case XTREE_SUFFIX: r.n_suffix_hit++; break;
                case XTREE_PAD:    r.n_pad_hit++;    break;
                default:           r.n_fixed_hit++;  break;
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
        for (int32_t c = pc + 1; c < n; ++c) {
            if (xt.tree.parent[c] != pc || xt.drawn[pc] == c || (xt.kind[c] != XTREE_FIXED && xt.kind[c] != XTREE_SUFFIX)) {
                continue;
            }
            const int k = xt.kind[c] == XTREE_FIXED ? 0 : 1;
            cal.g_w[k]   = cal.g_w[k] * cal.decay + 1.0;
            cal.g_obs[k] = cal.g_obs[k] * cal.decay + (w.tokens[i] == xt.tree.tok[c] ? 1.0 : 0.0);
            cal.g_est[k] = cal.g_est[k] * cal.decay + std::min(1.0f, xt.reach[c] / xt.reach[pc]);
        }
    }
}
