#pragma once
// Q4_K, Q5_K, Q6_K and Q8_0 prompt mat-muls with many rows and columns (amp-mm2-kernel.cuh). false: not taken, the caller runs amp-mm-kernel.cuh.
// GGML_CUDA_AMP_MM2=0 turns it off, GGML_CUDA_AMP_MM=0 both.
#include "common.cuh"

struct amp_mm_args;
// Q8_0 and Q6_K weights as 8-bit values in shared memory: GGML_CUDA_AMP_MM8 = 0 off, 1 only Q8_0, 2 only Q6_K, 3 both (default). Q8_0 is exact. Q6_K gets
// one scale per 32 values instead of 16, which adds about 4% to the noise of the format
bool ggml_cuda_amp_mm8(ggml_type type);
// The same for IQ4_XS and IQ4_NL, exact: GGML_CUDA_AMP_MM_IQ4=1 turns it on, default 0
bool ggml_cuda_amp_mm_iq4(ggml_type type);
// Types whose blocks only the two-group kernel reads; their activation has F32 scales and no sums (MMQ_Q8_1_DS_LAYOUT_D4)
static inline bool ggml_cuda_amp_mm_conv(const ggml_type type) {
    return type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL;
}
// Weights of this type, m rows and n columns in this many blocks: the kernel is on, has the type, and the launch fills the card
bool ggml_cuda_amp_mm2_takes(int device, ggml_type type, int64_t m, int64_t n, size_t nbx, int64_t blocks);
bool ggml_cuda_amp_mm2_launch(int device, ggml_type type, amp_mm_args a, cudaStream_t stream);
