#pragma once

#include "common.cuh"

// [NANO-CLIMB Unit B] N=1 Ampere (sm_86) fused wide-residual hyper-connection write + read(s) + RMSNorm.
// Gated by LLAMA_NANO_FUSE_TAIL=1 (default OFF). Handles N=1 (T=1) GGML_OP_M5_RES nodes when inputs and
// output are 16-byte aligned and E-innermost contiguous; falls back to ggml_cuda_m5_res otherwise.
bool    ggml_cuda_nano_hc_tail_enabled(void);
bool    ggml_cuda_nano_hc_tail_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
int64_t ggml_cuda_nano_hc_tail_launch_count(int device);
