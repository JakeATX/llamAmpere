#include "llama-verify-ragged.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string>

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
    static const uint32_t rows = [] {
        const char * e = getenv("GGML_CUDA_INKATTN_RAG");
        return e == nullptr || atoi(e) == 0 ? 0u : (uint32_t) LLAMA_VERIFY_RAGGED_ROWS_MAX;
    }();
    static std::atomic<int> logged{-1}; // outside the static init: the muted --fit pass must not use it up
    if (llama_log_once(logged)) {
        if (rows == 0) {
            LLAMA_LOG_WARN("%s: LLAMA_VERIFY_RAGGED=1 needs GGML_CUDA_INKATTN_RAG=1 (the ragged window-attention node): "
                    "equal splits kept\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: [VERIFY-RAGGED] on: unequal verify widths of several users in one ubatch (<= %u rows per user, "
                    "<= %u per ubatch)\n", __func__, LLAMA_VERIFY_RAGGED_ROWS_MAX, LLAMA_VERIFY_RAGGED_TOTAL_MAX);
        }
    }
    return rows;
}

void llama_verify_ragged_note(const std::vector<uint32_t> & rows) {
    static std::atomic<uint64_t> n_seen{0};
    const uint64_t n = ++n_seen;
    if (n == 1 || n == 64 || n % 4096 == 0) {
        std::string r;
        for (const uint32_t x : rows) {
            r += (r.empty() ? "" : "/") + std::to_string(x);
        }
        LLAMA_LOG_WARN("[VERIFY-RAGGED] ENGAGED: ragged ubatch %llu (rows %s)\n", (unsigned long long) n, r.c_str());
    }
}

uint32_t llama_verify_ragged_row_groups(const std::vector<uint32_t> & rows) {
    uint32_t g = 0;
    uint32_t r = 0;
    for (const uint32_t x : rows) {
        GGML_ASSERT(r < 32);
        g |= 1u << r;
        r += x;
    }
    return g;
}

void llama_verify_ragged_conv_maps(const std::vector<uint32_t> & rows, uint32_t n_past, std::vector<int32_t> & pad,
        std::vector<int32_t> & out) {
    const uint32_t S = (uint32_t) rows.size();
    uint32_t T = 0;
    uint32_t t_max = 0;
    for (const uint32_t x : rows) {
        T += x;
        t_max = std::max(t_max, x);
    }
    const uint32_t W = n_past + t_max;
    pad.assign((size_t) S*W, 0);
    out.assign(T, 0);
    uint32_t off = 0;
    for (uint32_t s = 0; s < S; ++s) {
        const int32_t lead = (int32_t) (t_max - rows[s]);
        for (uint32_t j = 0; j < W; ++j) {
            const int32_t p = (int32_t) j - lead; // position in this stream's [past | rows]
            pad[(size_t) s*W + j] = p < (int32_t) n_past ? (int32_t) (s*n_past) + std::max(p, 0) :
                                    (int32_t) (S*n_past + off) + (p - (int32_t) n_past);
        }
        for (uint32_t j = 0; j < rows[s]; ++j) {
            out[off + j] = (int32_t) (s*t_max) + lead + (int32_t) j;
        }
        off += rows[s];
    }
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
