#pragma once
// Rows of the layer input device buffer (layer_inp_dev, docs/dspark-dev-inject.md) that are tried between the full batch and the 64 rows of decode steps.
// Pure, tested by tests/test-dev-rows.cpp.

#include <algorithm>
#include <cstdint>

constexpr int64_t LLAMA_DEV_ROWS_COMPACT = 64;

// set: LLAMA_DSPARK_DEV_INJECT_UBATCH_ROWS, 0 = off, 1 = one ubatch, more = that many rows, below 0 (not set) = one ubatch, at most 512:
// with the dynamic ladder the ubatch is as large as the batch.
// 0: no such step. Without the pipeline (pipe_mode 0) the graph takes the buffer for every ubatch, whatever its rows, so it has to be the full one there.
static inline int64_t llama_dev_rows_ubatch(const int set, const int pipe_mode, const int64_t n_batch, const int64_t n_ubatch, const bool experts = false) {
    const int64_t rows = set < 0 ? std::min<int64_t>(n_ubatch, 512) : set == 1 ? n_ubatch : set;
    return pipe_mode > 0 && !experts && rows > LLAMA_DEV_ROWS_COMPACT && rows < n_batch ? rows : 0;
}
