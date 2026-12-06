#pragma once
// MUSPEED Q8TC-W32 (q8tc-wide.cu): Q8_0 x f32 at T = 9..32 columns in one Q8TC launch (GGML_CUDA_Q8TC_W32=1, default off).
#include "common.cuh"
#include "q8a16-kern.cuh"

bool ggml_cuda_q8tc_w32_on();
// a: filled q8a16_args (members, no ids), T = 9..32 columns; launches and returns true when taken, false = nothing launched
bool ggml_cuda_q8tc_w32_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, const ggml_tensor * w, bool group);
// plain Q8_0 x f32 mul_mat at T = 9..32 columns in one Q8TC-W32 launch; false = nothing launched
bool ggml_cuda_q8tc_w32_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
