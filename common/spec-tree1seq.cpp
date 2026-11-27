#include "spec-tree1seq.h"

#include <algorithm>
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
