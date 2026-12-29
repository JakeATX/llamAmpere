#pragma once
// RMS norm of F32 rows of 1,024 to 8,192 values on Ampere, alone, times a factor, times a weight row, or that plus a row: 256 threads that read four values at a time
// and ask for all of a row at once, instead of 1,024 threads that read one value after the other. The squares are added up in the order of rms_norm_f32<1024>, so the
// bits are the same. GGML_CUDA_AMP_RMS=0 = as before.
#include "common.cuh"

struct ggml_cuda_amp_rms_args {
    const float * x;
    float *       dst;
    const float * mul;        // or nullptr
    const float * add;        // or nullptr, only with mul
    int64_t       x_stride;   // values from row to row
    int64_t       mul_stride; // 0: one row for all
    int64_t       add_stride;
    int           K;
    float         eps;
    float         factor;     // used without mul only
};

bool ggml_cuda_amp_rms_takes(int64_t K);
void ggml_cuda_amp_rms(const ggml_cuda_amp_rms_args & a, int64_t rows, bool with_factor, cudaStream_t stream);
