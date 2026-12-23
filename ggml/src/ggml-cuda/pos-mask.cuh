#pragma once

#include "ggml-backend.h"
#include "ggml-pos-mask.h"

// LLAMA_KQ_POSMASK: expand a position-compare descriptor (ggml-pos-mask.h) into the F16/F32 mask or the one-bit
// packed I32 mask on the card. desc holds ggml_pos_mask_desc_ints(*p) ints; it is staged and copied before return.
bool ggml_backend_cuda_pos_mask_fill(ggml_backend_t backend, ggml_tensor * dst, const ggml_pos_mask_params * p, const int32_t * desc);
