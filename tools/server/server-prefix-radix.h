#pragma once

// [RADIX] token-prefix index of the RAM prompt cache (radix tree: shared prompt starts are stored once).
//
// LLAMA_CACHE_RADIX=1 (default off; unset/0 = off): server_prompt_cache::load takes the common-prefix length of every
// text-only RAM entry with the new prompt from ONE walk of this tree instead of one token comparison per entry.
// The lengths are the same numbers the comparison gives, so the entry that is picked does not change.
// LLAMA_CACHE_RADIX_VERIFY=1 (default off, needs LLAMA_CACHE_RADIX=1): every lookup is also done by comparison and a
// difference is counted, logged and replaced by the compared value (gate / debug aid).

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

bool server_prefix_radix_enabled();
bool server_prefix_radix_verify();

class server_prefix_radix {
public:
    typedef int32_t token;

    // add the sequence `toks[0..n)` under `id` (an id that is already present is replaced)
    void insert(uint64_t id, const token * toks, size_t n);
    bool erase(uint64_t id);
    bool contains(uint64_t id) const { return where.count(id) != 0; }
    void clear();

    size_t size()    const { return where.size(); } // sequences
    size_t n_nodes() const { return nodes; }        // tree nodes below the root
    std::vector<uint64_t> ids() const;

    // out = (id, common prefix length with q[0..n)) for EVERY indexed sequence, in one walk: O(n + nodes), no
    // per-sequence token comparison. Returns the longest common prefix found (0 when the index is empty).
    size_t match(const token * q, size_t n, std::vector<std::pair<uint64_t, size_t>> & out) const;

private:
    struct node {
        std::vector<token>                     label;  // tokens on the edge from the parent
        node *                                 parent = nullptr;
        std::map<token, std::unique_ptr<node>> kids;   // by first label token
        std::vector<uint64_t>                  ids;    // sequences that end exactly here
    };

    static void collect(const node & nd, size_t lcp, std::vector<std::pair<uint64_t, size_t>> & out);

    node                               root;
    std::unordered_map<uint64_t, node *> where;
    size_t                             nodes = 0;
};
