#include "server-prefix-radix.h"

#include <algorithm>
#include <cstdlib>

static bool radix_env_on(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

bool server_prefix_radix_enabled() {
    static const bool on = radix_env_on("LLAMA_CACHE_RADIX");
    return on;
}

bool server_prefix_radix_verify() {
    static const bool on = radix_env_on("LLAMA_CACHE_RADIX_VERIFY");
    return on;
}

bool server_prefix_radix_share() {
    static const bool on = server_prefix_radix_enabled() && radix_env_on("LLAMA_CACHE_RADIX_SHARE");
    return on;
}

// LLAMA_CACHE_RADIX_SHARE_PREFIX=1 (default off, needs the share): a share that resumes by a cut restores only the
// shared prefix of the entry (llama_state_seq_set_data_upto), not the whole entry followed by a cut
bool server_prefix_radix_share_prefix() {
    static const bool on = server_prefix_radix_share() && radix_env_on("LLAMA_CACHE_RADIX_SHARE_PREFIX");
    return on;
}

size_t server_prefix_radix_share_min() {
    static const size_t n = [] () -> size_t {
        const char * e = getenv("LLAMA_CACHE_RADIX_SHARE_MIN");
        if (e == nullptr || e[0] == '\0') {
            return 1024;
        }
        char * end = nullptr;
        const long long v = strtoll(e, &end, 10);
        if (end == e) {
            return 1024;
        }
        return v < 1 ? 1 : (size_t) v;
    }();
    return n;
}

server_prefix_radix_counts & server_prefix_radix_stats() {
    static server_prefix_radix_counts counts;
    return counts;
}

void server_prefix_radix::clear() {
    root.kids.clear();
    root.ids.clear();
    where.clear();
    nodes = 0;
}

std::vector<uint64_t> server_prefix_radix::ids() const {
    std::vector<uint64_t> res;
    res.reserve(where.size());
    for (const auto & kv : where) {
        res.push_back(kv.first);
    }
    return res;
}

void server_prefix_radix::insert(uint64_t id, const token * toks, size_t n) {
    erase(id);
    node * cur = &root;
    size_t i = 0;
    while (i < n) {
        auto it = cur->kids.find(toks[i]);
        if (it == cur->kids.end()) {
            // nothing shares the next token: the rest of the sequence becomes one new leaf
            auto leaf = std::make_unique<node>();
            leaf->label.assign(toks + i, toks + n);
            leaf->parent = cur;
            node * raw = leaf.get();
            cur->kids.emplace(toks[i], std::move(leaf));
            nodes++;
            cur = raw;
            break;
        }
        node * kid = it->second.get();
        const size_t m = std::min(kid->label.size(), n - i);
        size_t k = 0;
        while (k < m && kid->label[k] == toks[i + k]) {
            k++;
        }
        if (k < kid->label.size()) {
            // the sequence leaves this edge after k tokens (k >= 1): split it, the shared part becomes a new node
            auto mid = std::make_unique<node>();
            mid->label.assign(kid->label.begin(), kid->label.begin() + k);
            mid->parent = cur;
            node * mid_raw = mid.get();
            std::unique_ptr<node> old = std::move(it->second);
            old->label.erase(old->label.begin(), old->label.begin() + k);
            old->parent = mid_raw;
            const token first = old->label[0];
            mid_raw->kids.emplace(first, std::move(old));
            it->second = std::move(mid);
            nodes++;
            kid = mid_raw;
        }
        cur = kid;
        i += k;
    }
    cur->ids.push_back(id);
    where[id] = cur;
}

bool server_prefix_radix::erase(uint64_t id) {
    const auto w = where.find(id);
    if (w == where.end()) {
        return false;
    }
    node * nd = w->second;
    where.erase(w);
    nd->ids.erase(std::remove(nd->ids.begin(), nd->ids.end(), id), nd->ids.end());
    // drop nodes that hold nothing any more, upwards
    while (nd != &root && nd->ids.empty() && nd->kids.empty()) {
        node * up = nd->parent;
        const token first = nd->label[0];
        up->kids.erase(first); // frees nd
        nodes--;
        nd = up;
    }
    // a node left with no sequence and one child: join the two edges (keeps the tree compressed)
    if (nd != &root && nd->ids.empty() && nd->kids.size() == 1) {
        std::unique_ptr<node> kid = std::move(nd->kids.begin()->second);
        nd->kids.clear();
        nd->label.insert(nd->label.end(), kid->label.begin(), kid->label.end());
        nd->ids  = std::move(kid->ids);
        nd->kids = std::move(kid->kids);
        for (auto & g : nd->kids) {
            g.second->parent = nd;
        }
        for (const uint64_t x : nd->ids) {
            where[x] = nd;
        }
        nodes--;
    }
    return true;
}

void server_prefix_radix::collect(const node & nd, size_t lcp, std::vector<std::pair<uint64_t, size_t>> & out) {
    for (const uint64_t id : nd.ids) {
        out.emplace_back(id, lcp);
    }
    for (const auto & kv : nd.kids) {
        collect(*kv.second, lcp, out);
    }
}

size_t server_prefix_radix::match(const token * q, size_t n, std::vector<std::pair<uint64_t, size_t>> & out) const {
    out.clear();
    const node * cur = &root;
    size_t d = 0; // query tokens matched down to `cur`
    for (;;) {
        // a sequence that ends at `cur` is a prefix of the query: it shares all of its d tokens
        for (const uint64_t id : cur->ids) {
            out.emplace_back(id, d);
        }
        const node * next = nullptr;
        size_t k = 0;
        if (d < n) {
            const auto it = cur->kids.find(q[d]);
            if (it != cur->kids.end()) {
                next = it->second.get();
                const size_t m = std::min(next->label.size(), n - d);
                while (k < m && next->label[k] == q[d + k]) {
                    k++;
                }
            }
        }
        // every other branch leaves the query right here
        for (const auto & kv : cur->kids) {
            if (kv.second.get() != next) {
                collect(*kv.second, d, out);
            }
        }
        if (next == nullptr) {
            break;
        }
        if (k < next->label.size()) {
            // the query ends or leaves inside this edge: everything below shares d + k tokens
            collect(*next, d + k, out);
            break;
        }
        cur = next;
        d += k;
    }
    size_t longest = 0;
    for (const auto & h : out) {
        longest = std::max(longest, h.second);
    }
    return longest;
}
