#pragma once

#include "common.cuh"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>

// Standalone ingredient-slot writer for GGML_OP_GATED_DELTA_NET (emit_mode 1 or 2).
// Writes the exact bytes skipped when GGML_GDN_FLAG_NO_RECORD is set on `gdn`.
// Reads `ctx.gdn_replay_directs` without mutating it; falls back to `gdn`'s own slot region.
void ggml_cuda_gdn_record(ggml_backend_cuda_context & ctx, const ggml_tensor * gdn, cudaStream_t stream);

// Explicit-destination variant for host wiring or tests:
// - ingr_dst == nullptr: writes into `gdn`'s own ingredient slot region.
// - ingr_dst != nullptr: writes sequence `seq` at row `dst_rows ? dst_rows[seq] : seq`,
//   row stride `row_stride > 0 ? row_stride : K * ingr_w * H` floats, slot stride `ingr_w * H`.
void ggml_cuda_gdn_record_to(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         gdn,
        float *                     ingr_dst,
        int64_t                     row_stride,
        const int32_t *             dst_rows,
        cudaStream_t                stream);

// Backend proc-address entry point for tests.
bool ggml_backend_cuda_gdn_record(
        ggml_backend_t      backend,
        const ggml_tensor * gdn,
        float *             ingr_dst,
        int64_t             row_stride,
        const int32_t *     dst_rows);
