#include "llama-verify-ragged.h"

#include "llama-impl.h"

#include <cstdlib>

bool llama_verify_ragged_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_VERIFY_RAGGED");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

uint32_t llama_verify_ragged_rows_max() {
    if (!llama_verify_ragged_on()) {
        return 0;
    }
    // W-NEON-DW3: the graph side (far / near / SWA views per stream, rel positions, D2 node, logit rows) flips this
    static const bool warned = [] {
        LLAMA_LOG_WARN("%s: LLAMA_VERIFY_RAGGED=1: the KV cache takes ragged ubatches, the graph side is not in this build: "
                "equal splits kept\n", __func__);
        return true;
    }();
    (void) warned;
    return 0;
}

bool llama_verify_ragged_fits(const std::vector<uint32_t> & rows, uint32_t n_ubatch, uint32_t rows_max, uint32_t total_max) {
    if (rows.size() < 2 || rows_max == 0) {
        return false;
    }
    uint32_t sum = 0;
    bool equal = true;
    for (const uint32_t r : rows) {
        if (r == 0 || r > rows_max) {
            return false;
        }
        sum += r;
        equal = equal && r == rows[0];
    }
    return !equal && sum <= n_ubatch && sum <= total_max;
}
