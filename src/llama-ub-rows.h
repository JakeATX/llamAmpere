#pragma once

#include <algorithm>
#include <cstdint>

// Row decisions of llama_context::prompt_buffers_resize() that do not need the context, so they can be tested alone.

// Rows of the boot reserve on the dynamic ubatch path: LLAMA_UB_FIT_ROWS when set (fit_rows_env > 0), else what the memory
// fit kept room for (n_ubatch_reserve > 0), else 512.
static inline uint32_t llama_ub_reserve_rows(uint32_t fit_rows_env, uint32_t n_ubatch_reserve) {
    return fit_rows_env ? fit_rows_env : n_ubatch_reserve ? std::max(n_ubatch_reserve, 64u) : 512u;
}

// First guess for the rows a call needs, before the decode, prompt and ladder rules: the rows of the boot compute
// reserve, so a call that needs no more than the boot reserve keeps it (and its allocated graphs). 512 before the
// first reserve, as before.
static inline uint32_t llama_ub_resize_start_rows(uint32_t boot_rows) {
    return boot_rows ? boot_rows : 512u;
}

// LLAMA_LADDER_SWA_ROWS: a single-sequence SWA prompt above 512 rows runs at its own size (rounded up to 512, at
// least the current reserve, at most n_ubatch). It applies while no earlier rule has changed the rows from their
// start value (`eligible` carries the model/context conditions). This used to test `rows == 512`, the old fixed
// start; it now tests the start value itself, so a smaller boot reserve keeps the rule.
static inline bool llama_ub_swa_full_rows_applies(uint32_t rows, uint32_t start_rows, uint32_t n_tokens, bool eligible) {
    return eligible && rows == start_rows && n_tokens > 512u;
}

static inline uint32_t llama_ub_swa_full_rows(uint32_t n_tokens, uint32_t n_ubatch, uint32_t sched_reserve_tokens) {
    const uint32_t padded = (n_tokens + 511u) / 512u * 512u;
    return std::min(n_ubatch, std::max(padded, sched_reserve_tokens));
}
