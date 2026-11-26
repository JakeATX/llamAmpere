#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// On-stream row compaction for SJ-KVaRN tree verify commit.
// Copies src_rows[m] -> dst_rows[m] in order for each tensor region on the backend compute stream.
bool ggml_backend_cuda_sj_kvarn_compact_rows(
        ggml_backend_t        backend,
        ggml_tensor * const * tensors,
        const size_t        * base_offs,
        const size_t        * row_bytes,
        int                   n_tensors,
        const uint32_t      * src_rows,
        const uint32_t      * dst_rows,
        int                   n_moves);
