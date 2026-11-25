#pragma once

// [RADIX] token-prefix index of the RAM prompt cache (radix tree: shared prompt starts are stored once).
//
// LLAMA_CACHE_RADIX=1 (default off; unset/0 = off): server_prompt_cache::load takes the common-prefix length of every
// text-only RAM entry with the new prompt from ONE walk of this tree instead of one token comparison per entry.
// The lengths are the same numbers the comparison gives, so the entry that is picked does not change.
// LLAMA_CACHE_RADIX_VERIFY=1 (default off, needs LLAMA_CACHE_RADIX=1): every lookup is also done by comparison and a
// difference is counted, logged and replaced by the compared value (gate / debug aid).

//
// LLAMA_CACHE_RADIX_SHARE=1 (default off, needs LLAMA_CACHE_RADIX=1): cross-chat prefix share. A request whose slot can
// reuse less of its prompt than a RAM entry holds restores a COPY of that entry (the entry stays in the cache for its own
// conversation and for later chats with the same start) and resumes at the entry's deepest prompt checkpoint inside the
// shared prefix (or at the shared prefix itself when the model's memory can be cut anywhere). Without the flag an entry
// is only loaded when at least a quarter of it is shared, and a loaded entry leaves the cache.
// LLAMA_CACHE_RADIX_SHARE_MIN=N (default 1024): smallest gain in tokens over what the slot can already reuse.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

bool server_prefix_radix_enabled();
bool server_prefix_radix_verify();
bool   server_prefix_radix_share();
size_t server_prefix_radix_share_min();
bool   server_prefix_radix_share_prefix();

// running counts for the "prefix share ENGAGED" log line (server thread only)
struct server_prefix_radix_counts {
    uint64_t engaged = 0; // shares done
    uint64_t tokens  = 0; // prompt tokens taken from cache entries
    uint64_t failed  = 0; // shares given up after an entry was picked (the slot then reads the full prompt)
};
server_prefix_radix_counts & server_prefix_radix_stats();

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
