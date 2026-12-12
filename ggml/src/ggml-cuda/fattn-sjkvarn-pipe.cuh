#pragma once

#include "common.cuh"

// SJKV-PIPE (fork): opt-in restructured SJ-KVaRN 4/4 decode kernel for native 256-wide heads, GQA 6, 4..8 query rows,
// FP32-accumulate mode 1 (see fattn-sjkvarn-pipe.cu). GGML_SJKVARN_PIPE=<lever mask> turns it on (unset = off, default);
// returns false when the shape is not covered so the caller falls back to the fast kernel.
bool ggml_cuda_fattn_sj_kvarn_pipe_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool rot);
