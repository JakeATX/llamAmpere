#pragma once

// LLAMA_KQ_POSMASK (default off): build the position-compare descriptor of a KQ mask (ggml-pos-mask.h).

#include "llama-kv-cells.h"
#include "ggml-pos-mask.h"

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
