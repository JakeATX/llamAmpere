#pragma once
// Prompt mat-mul of plain K-quant weights on Ampere (amp-mm-kernel.cuh): Q4_K and Q5_K times many F32 rows, on the activation the
// generic path has quantized. GGML_CUDA_AMP_MM=0 or LLAMA_DEFAULTS=legacy: the generic kernels.
#include "common.cuh"

struct ggml_cuda_amp_mm {
    ggml_type    type;
    const char * x;     // weights [m][K]
    size_t       nbx;   // bytes from row to row
    const char * y;     // block_q8_1_mmq [K/128][n], scales and sums as F16 pairs
    float *      dst;   // [n][ld]
    int64_t      ld, m, n, K;
};

bool ggml_cuda_amp_mm_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream);

// How long they take in us for m rows of K weights and n columns
double ggml_cuda_amp_mm_us(int device, int64_t m, int64_t n, int64_t K);

// The fewest columns these kernels take on this device, 0: none
int ggml_cuda_amp_mm_min_cols(int device);

// Prompt: MUL_MAT gate, MUL_MAT up, their GLU, and `down`, the mat-mul that is the only reader of it. One launch (amp-mmg.cu) computes 64 rows of gate and the
// same 64 of up per block and writes act(gate)*up only as the 8-bit activation of `down`; gate, up and glu are not written, so the caller runs `down`
// right behind it. The caller has checked that each result has the one reader, that both weights are plain, and that all three mat-muls take the MMQ route.
// false: nothing launched. GGML_CUDA_AMP_MM_PAIR=0 turns it off
int  ggml_cuda_amp_mm_pair(); // GGML_CUDA_AMP_MM_PAIR: 1 dense nets, 2 experts, 3 both, 0 (default) neither
bool ggml_cuda_amp_mm_pair_try(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, const ggml_tensor * down);
