#include "server-prefix-borrow.h"

#include <cstdlib>

static int64_t borrow_env_num(const char * name, int64_t def) {
    const char * e = getenv(name);
    if (!e || !e[0]) {
        return def;
    }
    char * end = nullptr;
    const long long v = strtoll(e, &end, 10);
    return end == e ? def : (int64_t) v;
}

bool server_prefix_borrow_enabled() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW", 0) == 1;
    return on;
}

bool server_prefix_borrow_swa() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW_SWA", 0) == 1;
    return on;
}

bool server_prefix_borrow_part() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW_PART", 0) == 1;
    return on;
}

bool server_prefix_borrow_route() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW_ROUTE", 0) == 1;
    return on;
}

size_t server_prefix_borrow_part_len(size_t donor_tokens, size_t lcp, size_t prompt_len, size_t have, size_t min_gain) {
    if (prompt_len < 2) {
        return 0;
    }
    size_t n = lcp < donor_tokens ? lcp : donor_tokens;
    n = n < prompt_len - 1 ? n : prompt_len - 1;
    if (min_gain < 1) {
        min_gain = 1;
    }
    return n > have && n - have >= min_gain ? n : 0;
}

bool server_prefix_borrow_route_away(size_t slot_tokens, size_t lcp, size_t min_gain) {
    if (min_gain < 1) {
        min_gain = 1;
    }
    return slot_tokens > lcp && slot_tokens - lcp >= min_gain;
}

bool server_prefix_borrow_busy_donor() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW_BUSY", 1) != 0;
    return on;
}

bool server_prefix_borrow_started_donor() {
    static const bool on = borrow_env_num("LLAMA_CACHE_BORROW_STARTED", 0) == 1;
    return on;
}

size_t server_prefix_borrow_min_gain() {
    static const size_t n = [] {
        const int64_t v = borrow_env_num("LLAMA_CACHE_BORROW_MIN", 256);
        return (size_t) (v < 1 ? 1 : v);
    }();
    return n;
}

int server_prefix_borrow_pick(const std::vector<server_prefix_borrow_ckpt> & ckpts,
        size_t donor_tokens, size_t lcp, size_t have, size_t min_gain) {
    int    best_i = -1;
    size_t best   = have;
    if (min_gain < 1) {
        min_gain = 1;
    }
    for (size_t i = 0; i < ckpts.size(); ++i) {
        const auto & c = ckpts[i];
        if (!c.restorable || c.n_tokens <= 1 || c.pos_min < 0 || c.pos_max < c.pos_min) {
            continue;
        }
        const size_t n = (size_t) c.n_tokens;
        if (n > donor_tokens || n > lcp || (size_t) c.pos_max >= lcp) {
            continue;
        }
        // n - have >= min_gain without overflow; later entries win only when strictly larger
        if (n <= best || n < have || n - have < min_gain) {
            continue;
        }
        best   = n;
        best_i = (int) i;
    }
    return best_i;
}

bool server_prefix_borrow_bytes(size_t ckpt_bytes, size_t ckpt_struct_bytes, size_t n_tokens, size_t token_bytes, size_t & need) {
    need = 0;
    if (token_bytes != 0 && n_tokens > SIZE_MAX / token_bytes) {
        return false;
    }
    const size_t parts[3] = { ckpt_bytes, ckpt_struct_bytes, n_tokens * token_bytes };
    size_t sum = 0;
    for (const size_t p : parts) {
        if (p > SIZE_MAX - sum) {
            return false;
        }
        sum += p;
    }
    need = sum;
    return true;
}

server_prefix_borrow_counts & server_prefix_borrow_stats() {
    static server_prefix_borrow_counts counts;
    return counts;
}
