#pragma once

// LLAMA_KQ_POSMASK (default off): build the position-compare descriptor of a KQ mask (ggml-pos-mask.h).

#include "llama-kv-cells.h"
#include "ggml-pos-mask.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

// p carries causal and the SWA fields; n_kv, n_rows, n_groups and tail_c0 are set here (tail_c0 = -1).
// cells_of(seq) returns the llama_kv_cells holding that sequence. Returns false when the ubatch does not fit the
// descriptor (more than GGML_POS_MASK_MAX_GROUPS sequences, negative positions).
template <typename CellsOf>
static bool llama_pos_mask_build(const llama_pos * q_pos, const llama_seq_id * q_seq, uint32_t n_tokens, int64_t n_kv,
        CellsOf && cells_of, ggml_pos_mask_params & p, std::vector<int32_t> & desc) {
    if (n_tokens == 0 || n_tokens > GGML_POS_MASK_MAX_ROWS || n_kv <= 0 || n_kv > INT32_MAX) {
        return false;
    }
    llama_seq_id groups[GGML_POS_MASK_MAX_GROUPS];
    int32_t n_groups = 0;
    std::vector<int32_t> row_group(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (q_pos[i] < 0 || q_seq[i] < 0) {
            return false;
        }
        int32_t g = 0;
        while (g < n_groups && groups[g] != q_seq[i]) {
            ++g;
        }
        if (g == n_groups) {
            if (n_groups == GGML_POS_MASK_MAX_GROUPS) {
                return false;
            }
            groups[n_groups++] = q_seq[i];
        }
        row_group[i] = g;
    }

    p.n_kv     = (int32_t) n_kv;
    p.n_rows   = (int32_t) n_tokens;
    p.n_groups = n_groups;
    p.tail_c0  = -1;

    desc.resize((size_t) ggml_pos_mask_desc_ints(p));
    for (int32_t g = 0; g < n_groups; ++g) {
        const llama_kv_cells & cells = cells_of(groups[g]);
        if (n_kv > (int64_t) cells.size()) {
            return false;
        }
        int32_t * kv_pos = desc.data() + (size_t) g*n_kv;
        for (int64_t j = 0; j < n_kv; ++j) {
            const uint32_t c = (uint32_t) j;
            kv_pos[j] = !cells.is_empty(c) && cells.seq_has(c, groups[g]) ? cells.pos_get(c) : -1;
        }
    }
    ggml_pos_mask_qrow * rows = (ggml_pos_mask_qrow *) (desc.data() + (size_t) n_groups*n_kv);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        rows[i] = { q_pos[i], row_group[i], ~0u, ~0u };
    }
    return true;
}

// TREE1SEQ (LLAMA_KQ_POSMASK_TREE): the row of column ci hides the cell of every column cj >= 1 that is not its
// ancestor (tree1seq_patch_mask). Span: the cells of columns 1..n-1 below n_kv, accumulated over the live trees.
static void llama_pos_mask_tree_span(const uint32_t * col_cell, int32_t n, int64_t n_kv, int64_t & c_min, int64_t & c_max) {
    for (int32_t cj = 1; cj < n; ++cj) {
        if ((int64_t) col_cell[cj] < n_kv) {
            c_min = std::min<int64_t>(c_min, col_cell[cj]);
            c_max = std::max<int64_t>(c_max, col_cell[cj]);
        }
    }
}

// clear the keep bits (window from c0, see llama_pos_mask_tree_span) of the columns' rows in this ubatch (col_here)
static bool llama_pos_mask_tree_fold(const uint64_t * anc, const int32_t * col_ub, const uint32_t * col_cell, const uint8_t * col_here,
        int32_t n, int64_t n_kv, int64_t c0, ggml_pos_mask_qrow * rows, int32_t n_rows) {
    for (int32_t ci = 0; ci < n; ++ci) {
        if (!col_here[ci]) {
            continue;
        }
        const int32_t r = col_ub[ci];
        if (r < 0 || r >= n_rows) {
            return false;
        }
        uint64_t keep = ((uint64_t) rows[r].keep_hi << 32) | rows[r].keep_lo;
        for (int32_t cj = 1; cj < n; ++cj) {
            const int64_t cell = (int64_t) col_cell[cj];
            if ((anc[ci] >> cj & 1) || cell >= n_kv) {
                continue;
            }
            if (cell < c0 || cell - c0 >= 64) {
                return false;
            }
            keep &= ~(1ull << (cell - c0));
        }
        rows[r].keep_lo = (uint32_t) keep;
        rows[r].keep_hi = (uint32_t) (keep >> 32);
    }
    return true;
}
