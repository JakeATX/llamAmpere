// This file has been hand-created (GEMKV2: D=512 q8_0/q8_0 fused MMA decode/verify, Gemma 4 global layers).
// Do NOT run generate_cu_files.py over it.

#include "../fattn-mma-f16.cuh"
#include "../fattn-mma-turbo.cuh"

DECL_FATTN_MMA_TURBO_CASE(512, 512, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_TURBO_CASE(512, 512, 2, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_TURBO_CASE(512, 512, 4, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
