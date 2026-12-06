#pragma once

#include "ggml.h"
#include "ggml-backend-impl.h"

#include <cstdint>

struct ggml_backend_cuda_context;

// [MTP-DRAFT-FAST] Opt-in fast MTP draft-step fusion kernels (GGML_CUDA_MTP_DRAFT_FAST=1, default OFF):
//   1. Fused Q4_0 shortlist LM head GEMV + Top-K + chain-sample (or sequential top-k gather):
//      Eliminates global quantize_q8_1, 256 KB logit write/read, separate top_k, and 23 chain-sample ops.
//      Note: Q8_1 quantization is bit-identical; Q4_0 per-row reduction order differs from mmvq.
//   2. Fused mtp_chain pool_cells live-masking (range-mask 16->1, F16-mask 9->1, 0 ULP).
//   3. Fused blk.40 QSA store (FILL(0) + CONCAT + SET_ROWS -> 1 launch, 0 ULP).

bool ggml_cuda_mtp_draft_fast_enabled();

// Monotonic count of fused host kernel launches (not CUDA-graph replays; exported via get_proc_address for tests).
uint64_t ggml_cuda_mtp_draft_fast_fire_count();

void ggml_cuda_mtp_draft_fast_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params);

int ggml_cuda_try_fuse_mtp_draft_fast(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        bool (*is_local)(const ggml_backend_cuda_context &, const ggml_tensor *));
