#pragma once

#include "common.cuh"

// GGML_OP_GDP_NET (mode == GGML_GDP_MODE_TAPEFOLD):
// Deferred tape-folding + single-kernel SMEM-fused GDP recurrence for NemoChonk recurrent layers.
// Per (head, seq) CTA: loads committed state/conv ONCE, folds pending accepted tape tokens in registers,
// writes committed state/conv ONCE, then runs conv1d + SiLU + q/k L2Norm + beta/decay gates +
// rank-3 sequential GDP recurrence + gated per-head RMSNorm in SMEM for T = 1..8 verify/decode tokens
// (or T = 0 flush-only commit).
bool ggml_cuda_gdp_tapefold_supported(const ggml_tensor * op);
void ggml_cuda_gdp_tapefold(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

uint64_t ggml_cuda_gdp_tapefold_dispatch_count(int device);
