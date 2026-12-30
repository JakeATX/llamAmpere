#pragma once

// self-draft: self-drafting with a suffix LoRA on the target model itself, no draft model and no second KV cache.
//
// One-pass ubatch, one sequence, V + D rows (base = position of the last sampled token):
//
//   row 0 .. V-1     causal verify rows, no LoRA: [id_last, draft_1 .. draft_k, padding]. The first n_real = k + 1 are real
//   row V .. V+D-1   draft rows, LoRA on: every token is the mask token, row j predicts the token AT position base + 1 + j
//
// A draft row sees the prefix, the real verify cells and all draft cells (both directions). The cells are stored at the
// consecutive physical positions base + row, so the KV cache sees a plain chain whose suffix is always removed again.
// Only what a row READS uses the logical position (rotary position, sliding window).
//
// The next round starts at pos0 = base + a + 1 after a accepted drafts, its first draft sits at pos0 + 1 = row a + 1.
//
// Two-pass (n_verify = 0): the draft call holds [id_last, mask x d] at their own positions, LoRA on, bidirectional.
//
// Header-only arithmetic, unit tested without a model (tests/test-selfdraft.cpp).

#include "ggml-gpu-mask.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#define LLAMA_SELFDRAFT_ROWS_DEFAULT 16 // V + D of the default one-pass schedule
#define LLAMA_SELFDRAFT_ROWS_MAX     64
#define LLAMA_SELFDRAFT_DRAFT_DEFAULT 5

struct llama_adapter_lora;

struct llama_solo_layout {
    const llama_adapter_lora * adapter = nullptr;

    int32_t n_verify   = 0; // V, part of the graph topology
    int32_t n_real     = 0; // verify rows that hold real tokens, mask contents only
    int32_t n_draft    = 0; // D
    int32_t base       = 0; // position of row 0
    int32_t mask_token = -1;

    bool    active()        const { return n_draft > 0; }
    int32_t rows()          const { return n_verify + n_draft; }
    bool    is_draft(int32_t row) const { return row >= n_verify; }

    // rotary / window position of a row
    int32_t logical(int32_t row) const {
        return n_verify > 0 && is_draft(row) ? base + 1 + (row - n_verify) : base + row;
    }

    // may `row` attend a cell of its sequence stored at physical position p0 (the sliding window is a separate test)
    bool visible(int32_t row, int32_t p0) const {
        if (!is_draft(row)) {
            return p0 <= base + row;
        }
        return p0 < base + n_real || (p0 >= base + n_verify && p0 < base + rows());
    }

    // the same rule as cell intervals, for a cache whose cell c0 + i holds position base + i and whose cells below c0
    // are the prefix
    ggml_gpu_mask_row mask_row(int32_t row, int64_t c0, int64_t n_kv) const {
        ggml_gpu_mask_row r = { 0, 0, 0 };
        if (!is_draft(row)) {
            r.win_end = (int32_t) (c0 + row + 1);
        } else {
            r.sink_end = (int32_t) (c0 + n_real);
            r.win_beg  = (int32_t) (c0 + n_verify);
            r.win_end  = (int32_t) (c0 + rows());
        }
        return ggml_gpu_mask_normalize_row(r, n_kv);
    }

    // same graph: base and n_real only change input contents
    bool same_topology(const llama_solo_layout & o) const {
        return adapter == o.adapter && n_verify == o.n_verify && n_draft == o.n_draft && mask_token == o.mask_token;
    }
};

// V / D for a draft length of d tokens
struct llama_solo_schedule {
    int32_t n_verify = 0;
    int32_t n_draft  = 0;

    // up to 5 drafts fill 16 rows; an explicit longer draft uses 3d + 2 rows, so that a fully accepted round still has d
    // drafts left for the next one
    static llama_solo_schedule one_pass(int32_t d) {
        d = std::max(1, std::min(d, (LLAMA_SELFDRAFT_ROWS_MAX - 2)/3));
        const int32_t V = d + 1;
        return { V, d <= LLAMA_SELFDRAFT_DRAFT_DEFAULT ? LLAMA_SELFDRAFT_ROWS_DEFAULT - V : 2*d + 1 };
    }

    static llama_solo_schedule two_pass(int32_t d) {
        d = std::max(1, std::min(d, LLAMA_SELFDRAFT_ROWS_MAX - 1));
        return { 0, d + 1 };
    }

    int32_t rows() const { return n_verify + n_draft; }
};

struct llama_solo_slice {
    int32_t first = 0; // first draft row
    int32_t count = 0;
};

// the draft rows of the round at `base` that continue a sequence whose last sampled token sits at pos0. Empty if the
// rows do not cover pos0 + 1 (another request, a rollback below the round, or nothing left)
inline llama_solo_slice llama_solo_next_drafts(int32_t base, int32_t pos0, int32_t n_real, int32_t n_draft, int32_t n_max) {
    const int64_t first = (int64_t) pos0 - base;
    if (first < 1 || first > n_real || first >= n_draft || n_max <= 0) {
        return {};
    }
    return { (int32_t) first, (int32_t) std::min<int64_t>(n_draft - first, n_max) };
}

// self-draft only pays off when the extra rows are nearly free, that is with the whole target on the GPU.
// n_gpu_layers < 0 = all layers. host_bytes = target weights the CPU computes with, total_bytes = all target weights
inline bool llama_solo_target_spilled(int32_t n_gpu_layers, int32_t n_layer, uint64_t host_bytes, uint64_t total_bytes) {
    if (n_gpu_layers >= 0 && n_gpu_layers < n_layer) {
        return true;
    }
    // small host leftovers (token embeddings) are normal
    return total_bytes > 0 && host_bytes > total_bytes/8;
}
