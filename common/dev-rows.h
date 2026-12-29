#pragma once
// The server's prompt chunk when the layer input device buffer (docs/dspark-dev-inject.md) holds fewer rows than a batch: only a call that fits the buffer
// keeps the drafter's features on the card. Pure, tested by tests/test-dev-rows.cpp.

#include <cstdint>

// rows: llama_layer_inp_dev_rows(). 0 = no buffer, 64 and less = for decode steps only: the chunk stays the batch
static inline int32_t common_dev_rows_chunk(const int32_t n_batch, const int32_t rows) {
    return rows > 64 && rows < n_batch ? rows : n_batch;
}
