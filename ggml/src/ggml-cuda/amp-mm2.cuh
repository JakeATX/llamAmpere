#pragma once
// Q4_K, Q5_K, Q6_K and Q8_0 prompt mat-muls with many rows and columns (amp-mm2-kernel.cuh). false: not taken, the caller runs amp-mm-kernel.cuh.
// GGML_CUDA_AMP_MM2=0 turns it off, GGML_CUDA_AMP_MM=0 both.
#include "common.cuh"

struct amp_mm_args;
// Q8_0 and Q6_K weights as 8-bit values in shared memory: GGML_CUDA_AMP_MM8 = 0 off, 1 only Q8_0, 2 only Q6_K, 3 both (default). Q8_0 is exact. Q6_K gets
// one scale per 32 values instead of 16, which adds about 4% to the noise of the format
bool ggml_cuda_amp_mm8(ggml_type type);
bool ggml_cuda_amp_mm2_launch(int device, ggml_type type, amp_mm_args a, cudaStream_t stream);
