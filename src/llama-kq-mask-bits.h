#pragma once

// Attention masks of one bit per cell (bit j%32 of word j/32, set = visible), written without the F16 mask of the same shape.

#include "llama-batch.h"
#include "llama-kv-cells.h"

#include <algorithm>
#include <map>

// the first n_visible cells
static inline void llama_kq_mask_prefix_bits(uint32_t * row, const int64_t n_w, const int64_t n_visible) {
    int64_t end = n_visible/32;
    std::fill(row, row + end, ~uint32_t(0));
    if (n_visible%32) {
        row[end++] = (uint32_t(1) << (n_visible%32)) - 1;
    }
    std::fill(row + end, row + n_w, uint32_t(0));
}

// Rows of any sequences, each over the cells of its own stream, no sliding window. The first row of a sequence looks at every cell; the others
// are the row before them in the same sequence with the cells between the two positions changed.
static inline void llama_kq_mask_seq_bits(const std::vector<llama_kv_cells> & v_cells, const std::vector<uint32_t> & seq_to_stream, const llama_ubatch & ubatch,
        const int64_t n_kv, const int64_t n_w, const bool causal, uint32_t * words) {
    const bool is_2d = causal && ubatch.is_pos_2d();
    std::map<llama_seq_id, uint32_t> last; // the row of the sequence written last
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_seq_id seq = ubatch.seq_id[i][0];
        const auto &       cells = v_cells.at(seq_to_stream.at(seq));
        const llama_pos    p1  = causal ? ubatch.pos[i] : std::numeric_limits<llama_pos>::max();
        const auto &       pos = cells.seq_pos_get(seq); // (position, cell) in order
        uint32_t *         row = words + i*n_w;
        auto put = [&](const uint32_t c, const bool on) {
            if ((int64_t) c < n_kv) {
                const uint32_t b = uint32_t(1) << (c%32);
                row[c/32] = on ? row[c/32] | b : row[c/32] & ~b;
            }
        };
        const auto l = last.find(seq);
        if (l == last.end()) {
            std::fill(row, row + n_w, uint32_t(0));
            for (int64_t c = 0; c < n_kv; ++c) {
                if (!cells.is_empty(c) && cells.seq_has(c, seq) && cells.pos_get(c) <= p1) {
                    row[c/32] |= uint32_t(1) << (c%32);
                }
            }
        } else {
            std::copy(words + l->second*n_w, words + l->second*n_w + n_w, row);
            const llama_pos p0 = causal ? ubatch.pos[l->second] : p1;
            if (causal) {
                for (auto it = pos.lower_bound({ std::min(p0, p1), 0 }); it != pos.end() && it->first <= std::max(p0, p1); ++it) {
                    put(it->second, it->first <= p1);
                }
            }
        }
        last[seq] = i;
        if (is_2d) { // M-RoPE: cells at the same position count by row and column
            for (auto it = pos.lower_bound({ p1, 0 }); it != pos.end() && it->first == p1; ++it) {
                if (cells.ext_get(it->second).is_2d_gt(ubatch.pos[i + ubatch.n_tokens*2], ubatch.pos[i + ubatch.n_tokens])) {
                    put(it->second, false);
                }
            }
        }
    }
}
