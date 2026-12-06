#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// On-stream row compaction for TREE1SEQ verify commit (shared by SJ-KVaRN N3 and plain-KV N4).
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
