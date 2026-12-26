#pragma once
// Q4_K, Q5_K, Q6_K and Q8_0 prompt mat-muls with many rows and columns (amp-mm2-kernel.cuh). false: not taken, the caller runs amp-mm-kernel.cuh.
// GGML_CUDA_AMP_MM2=0 turns it off, GGML_CUDA_AMP_MM=0 both.
#include "common.cuh"

struct amp_mm_args;
bool ggml_cuda_amp_mm2_launch(int device, ggml_type type, amp_mm_args a, cudaStream_t stream);
