#include "spec-tree1seq.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

bool common_tree1seq_on() {
    static const bool v = [] {
        const char * e = std::getenv("LLAMA_TREE1SEQ");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

int32_t common_tree1seq_cols() {
    static const int32_t v = [] {
        const char * e = std::getenv("LLAMA_TREE1SEQ_COLS");
        return e ? std::max(2, std::min(64, std::atoi(e))) : 16;
    }();
    return v;
}

int32_t common_tree1seq::child(int32_t col, llama_token t) const {
    // children of col are later columns with parent == col; the subtree of col is contiguous after it
    for (int32_t j = col + 1; j < (int32_t) size() && depth[j] > depth[col]; ++j) {
        if (parent[j] == col && tok[j] == t) {
            return j;
        }
    }
    return -1;
}

common_tree1seq common_tree1seq_build(llama_token anchor, const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token>> & paths, int32_t max_cols) {
    // trie, children in insertion order (the chain's child first)
    struct node {
        llama_token tok;
        int32_t     path_k;
        std::vector<int32_t> kids;
    };
    std::vector<node> nodes = { { anchor, -1, {} } };
    auto find_kid = [&](int32_t n, llama_token t) {
        for (const int32_t k : nodes[n].kids) {
            if (nodes[k].tok == t) {
                return k;
            }
        }
        return -1;
    };
    auto n_new = [&](const std::vector<llama_token> & p) {
        int32_t n = 0, cur = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            const int32_t k = cur < 0 ? -1 : find_kid(cur, p[i]);
            if (k < 0) {
                n += (int32_t) (p.size() - i);
                break;
            }
            cur = k;
        }
        return n;
    };
    auto insert = [&](const std::vector<llama_token> & p, int32_t path_k) {
        int32_t cur = 0;
        for (const llama_token t : p) {
            int32_t k = find_kid(cur, t);
            if (k < 0) {
                k = (int32_t) nodes.size();
                nodes.push_back({ t, path_k, {} });
                nodes[cur].kids.push_back(k);
            }
            cur = k;
        }
    };
    max_cols = std::max<int32_t>(1, std::min<int32_t>(64, max_cols));
    std::vector<llama_token> ch(chain.begin(), chain.begin() + std::min<size_t>(chain.size(), (size_t) max_cols - 1));
    insert(ch, -1);
    for (size_t k = 0; k < paths.size(); ++k) {
        const int32_t add = n_new(paths[k]);
        if (add > 0 && (int32_t) nodes.size() + add <= max_cols) {
            insert(paths[k], (int32_t) k);
        }
    }

    // depth-first pre-order
    common_tree1seq t;
    std::vector<std::pair<int32_t, int32_t>> stack = { { 0, -1 } }; // (node, parent column)
    while (!stack.empty()) {
        const auto [n, pcol] = stack.back();
        stack.pop_back();
        const int32_t col = (int32_t) t.size();
        t.tok.push_back(nodes[n].tok);
        t.parent.push_back(pcol);
        t.depth.push_back(pcol < 0 ? 0 : t.depth[pcol] + 1);
        t.anc.push_back((pcol < 0 ? 0 : t.anc[pcol]) | (uint64_t(1) << col));
        t.path_k.push_back(nodes[n].path_k);
        for (auto it = nodes[n].kids.rbegin(); it != nodes[n].kids.rend(); ++it) {
            stack.push_back({ *it, col });
        }
    }
    return t;
}

std::vector<int32_t> common_tree1seq_path_cols(const common_tree1seq & t, const std::vector<llama_token> & path) {
    std::vector<int32_t> cols = { 0 };
    for (const llama_token y : path) {
        const int32_t c = t.child(cols.back(), y);
        if (c < 0) {
            break;
        }
        cols.push_back(c);
    }
    return cols;
}

bool common_tree1seq_valid(const common_tree1seq & t, size_t n_chain) {
    const int32_t n = (int32_t) t.size();
    if (n == 0 || n > 64 || t.parent[0] != -1 || t.depth[0] != 0 || t.anc[0] != 1) {
        return false;
    }
    for (int32_t c = 1; c < n; ++c) {
        const int32_t p = t.parent[c];
        if (p < 0 || p >= c || t.depth[c] != t.depth[p] + 1 || t.anc[c] != (t.anc[p] | (uint64_t(1) << c))) {
            return false;
        }
        // pre-order: the parent's subtree is contiguous, so every column between p and c is a descendant of p
        for (int32_t j = p + 1; j < c; ++j) {
            if (!(t.anc[j] >> p & 1)) {
                return false;
            }
        }
        for (int32_t j = p + 1; j < c; ++j) {
            if (t.parent[j] == p && t.tok[j] == t.tok[c]) {
                return false;
            }
        }
    }
    for (size_t i = 1; i <= n_chain && (int32_t) i < n; ++i) {
        if (t.parent[i] != (int32_t) i - 1 || t.path_k[i] != -1) {
            return false;
        }
    }
    return true;
}

common_tree1seq_walk_result common_tree1seq_walk(const common_tree1seq & t, int32_t c0, llama_token y0,
        const std::function<llama_token(int32_t)> & sample, const std::function<bool(llama_token)> & stop) {
    common_tree1seq_walk_result r;
    int32_t     col = c0;
    llama_token y   = y0 != LLAMA_TOKEN_NULL ? y0 : sample(c0);
    while (true) {
        r.tokens.push_back(y);
        if (stop && stop(y)) {
            r.stopped = true;
            break;
        }
        const int32_t c = t.child(col, y);
        if (c < 0) {
            break;
        }
        r.cols.push_back(c);
        col = c;
        y   = sample(c);
    }
    return r;
}

std::vector<std::pair<int32_t, int32_t>> common_tree1seq_compact_moves(const common_tree1seq & t,
        const std::vector<int32_t> & path_cols) {
    std::vector<std::pair<int32_t, int32_t>> mv;
    (void) t;
    for (size_t d = 1; d < path_cols.size(); ++d) {
        const int32_t c = path_cols[d];
        if (c != (int32_t) d) {
            mv.push_back({ c, (int32_t) d });
        }
    }
    return mv;
}

bool common_q4s_tree_on() {
    static const bool v = [] {
        const char * e = std::getenv("LLAMA_Q4S_TREE");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

int32_t common_q4s_tree_leaves() {
    static const int32_t v = [] {
        const char * e = std::getenv("LLAMA_Q4S_TREE_LEAVES");
        if (!e || !*e) {
            return 2;
        }
        return std::max<int32_t>(0, std::min<int32_t>(3, std::atoi(e)));
    }();
    return v;
}

common_q4s_tree_plan common_q4s_tree_build(
        llama_token anchor,
        const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        int32_t max_leaves,
        int32_t max_cols,
        std::mt19937 & rng) {
    common_q4s_tree_plan plan;
    if (chain.empty() || max_leaves <= 0 || draft_q.size() != chain.size()) {
        return plan;
    }
    const int32_t col_cap = std::max<int32_t>(1, std::min<int32_t>(64, max_cols));
    const int32_t room    = col_cap - ((int32_t) chain.size() + 1);
    if (room <= 0) {
        return plan;
    }
    const int32_t budget = std::min<int32_t>({ max_leaves, 3, room });
    const int32_t n_depths = chain.size() >= 2 ? 2 : 1;

    // tried[d] starts with the chain token chain[d]; each leaf drawn at depth d is added without replacement
    std::vector<llama_token> tried[2];
    std::vector<llama_token> drawn[2];
    for (int32_t d = 0; d < n_depths; ++d) {
        tried[d].push_back(chain[(size_t) d]);
    }

    auto is_tried = [&](int32_t d, llama_token tok) -> bool {
        for (const llama_token t : tried[d]) {
            if (t == tok) {
                return true;
            }
        }
        return false;
    };

    auto rem_mass = [&](int32_t d) -> double {
        if (d >= n_depths || draft_q[(size_t) d].empty()) {
            return 0.0;
        }
        double s = 0.0;
        for (const auto & c : draft_q[(size_t) d]) {
            if (c.p > 0.0f && !is_tried(d, c.id)) {
                s += (double) c.p;
            }
        }
        return s;
    };

    double q0_c0 = 0.0;
    double q0_tot = 0.0;
    if (!draft_q[0].empty()) {
        for (const auto & c : draft_q[0]) {
            if (c.p > 0.0f) {
                q0_tot += (double) c.p;
                if (c.id == chain[0]) {
                    q0_c0 += (double) c.p;
                }
            }
        }
        if (q0_tot > 0.0) {
            q0_c0 = std::max(0.0, std::min(1.0, q0_c0 / q0_tot));
        }
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int32_t step = 0; step < budget; ++step) {
        const double rem0 = rem_mass(0);
        const double rem1 = n_depths >= 2 ? rem_mass(1) : 0.0;
        const double sc0  = rem0 > 1e-6 ? rem0 : 0.0;
        const double sc1  = (n_depths >= 2 && rem1 > 1e-6) ? (q0_c0 * rem1) : 0.0;
        if (sc0 <= 0.0 && sc1 <= 0.0) {
            break;
        }
        const int32_t d_best = (sc1 > sc0) ? 1 : 0;
        const double  z      = d_best == 0 ? rem0 : rem1;
        const double  target = uniform(rng) * z;
        double run = 0.0;
        llama_token pick = LLAMA_TOKEN_NULL;
        for (const auto & c : draft_q[(size_t) d_best]) {
            if (c.p <= 0.0f || is_tried(d_best, c.id)) {
                continue;
            }
            pick = c.id;
            run += (double) c.p;
            if (run >= target) {
                break;
            }
        }
        if (pick == LLAMA_TOKEN_NULL) {
            break;
        }
        tried[d_best].push_back(pick);
        drawn[d_best].push_back(pick);
    }

    const int32_t total_leaves = (int32_t) (drawn[0].size() + drawn[1].size());
    if (total_leaves == 0) {
        return plan;
    }

    // Build via common_tree1seq_build so DFS pre-order (chain 0..w, depth-1 leaves, depth-0 leaves) is guaranteed.
    std::vector<std::vector<llama_token>> paths;
    paths.reserve((size_t) total_leaves);
    for (const llama_token tok : drawn[1]) {
        paths.push_back({ chain[0], tok });
    }
    for (const llama_token tok : drawn[0]) {
        paths.push_back({ tok });
    }

    common_tree1seq tree = common_tree1seq_build(anchor, chain, paths, col_cap);
    if (tree.size() <= chain.size() + 1 || !common_tree1seq_valid(tree, chain.size())) {
        return plan;
    }

    plan.depth_leaves.resize(chain.size());
    int32_t placed = 0;
    for (int32_t d = 0; d < n_depths; ++d) {
        for (const llama_token tok : drawn[d]) {
            const int32_t col = tree.child(d, tok);
            if (col > (int32_t) chain.size()) {
                plan.depth_leaves[(size_t) d].push_back({ tok, col, d });
                placed++;
            }
        }
    }
    if (placed == 0) {
        plan.depth_leaves.clear();
        return plan;
    }
    plan.tree     = std::move(tree);
    plan.n_leaves = placed;
    return plan;
}

bool common_nano_hybrid_tree_on() {
    static const bool v = [] {
        const char * e = std::getenv("LLAMA_NANO_HYBRID_TREE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

float common_nano_hybrid_tree_hi() {
    static const float v = [] {
        const char * e = std::getenv("LLAMA_NANO_HT_HI");
        if (!e || !*e) {
            return 0.70f;
        }
        const float f = std::strtof(e, nullptr);
        return std::isfinite(f) ? std::max(0.0f, std::min(1.0f, f)) : 0.70f;
    }();
    return v;
}

float common_nano_hybrid_tree_lo() {
    static const float v = [] {
        const float hi = common_nano_hybrid_tree_hi();
        const char * e = std::getenv("LLAMA_NANO_HT_LO");
        if (!e || !*e) {
            return std::min(0.45f, hi);
        }
        const float f = std::strtof(e, nullptr);
        return std::isfinite(f) ? std::max(0.0f, std::min(hi, f)) : std::min(0.45f, hi);
    }();
    return v;
}

common_q4s_tree_plan common_nano_hybrid_tree_build(
        llama_token anchor,
        const std::vector<llama_token> & chain,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        int32_t max_cols,
        std::mt19937 & rng) {
    common_q4s_tree_plan plan;
    if (chain.empty() || draft_q.size() != chain.size() || draft_q[0].empty()) {
        return plan;
    }
    const int32_t col_cap = std::max<int32_t>(1, std::min<int32_t>(8, max_cols));
    if ((int32_t) chain.size() + 2 > col_cap) {
        return plan;
    }

    const llama_token c0 = chain[0];
    double q0_tot = 0.0;
    double q0_c0  = 0.0;
    double rem    = 0.0;
    for (const auto & c : draft_q[0]) {
        if (c.p > 0.0f) {
            q0_tot += (double) c.p;
            if (c.id == c0) {
                q0_c0 += (double) c.p;
            } else {
                rem += (double) c.p;
            }
        }
    }
    if (!(q0_tot > 0.0) || !(rem > 1e-6)) {
        return plan;
    }
    const double conf = q0_c0 / q0_tot;
    if (conf >= (double) common_nano_hybrid_tree_hi()) {
        return plan; // confident round: keep plain chain (e.g. 3-row M2)
    }

    // Sample 1 depth-0 sibling B without replacement from draft_q[0] \ {c0}
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double target = uniform(rng) * rem;
    double run = 0.0;
    llama_token pick = LLAMA_TOKEN_NULL;
    for (const auto & c : draft_q[0]) {
        if (c.p <= 0.0f || c.id == c0) {
            continue;
        }
        pick = c.id;
        run += (double) c.p;
        if (run >= target) {
            break;
        }
    }
    if (pick == LLAMA_TOKEN_NULL) {
        return plan;
    }

    std::vector<std::vector<llama_token>> paths = { { pick } };
    common_tree1seq tree = common_tree1seq_build(anchor, chain, paths, col_cap);
    if (tree.size() != chain.size() + 2 || !common_tree1seq_valid(tree, chain.size())) {
        return plan;
    }
    const int32_t col = tree.child(0, pick);
    if (col <= (int32_t) chain.size()) {
        return plan;
    }
    plan.depth_leaves.resize(chain.size());
    plan.depth_leaves[0].push_back({ pick, col, 0 });
    plan.tree     = std::move(tree);
    plan.n_leaves = 1;
    return plan;
}
