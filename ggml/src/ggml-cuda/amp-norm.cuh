#pragma once
// RMS norm of rows of K values, times a weight row, and their activation in the layouts of amp-mv.cuh, spread over blocks (amp-act.cu does all of a row in one block).
// Together with it the end of the layer before in models that norm the output of a layer as well: h = (o normed * post_gamma + res) * scale, x = h.
// The same results as the launches it replaces but for the order of one sum (mb138: 2 of 234 rows end one last bit apart). GGML_CUDA_AMP_NORM: bit 0 = the norm, bit 1 = with the end of the layer before,
// bit 2 = these, and the sum ahead of a norm, also if no product behind wants another form of the row (Q8_0 weights, which take F32 values),
// bit 3 = bits 0 and 1 also for 2 to 8 rows whose reader is amp-mq8 (Q8_0 weights, F16 activation); default 0.
#include "amp-mv.cuh"

struct ggml_cuda_amp_norm_post {
    const float * o;     // nullptr: no such part
    const float * gamma;
    float         eps;
    const float * res;
    const float * scale; // one value, or nullptr
    float *       h;
};

int  ggml_cuda_amp_norm_mode(int device);
bool ggml_cuda_amp_norm_takes(ggml_cuda_amp_fmt fmt, int64_t K, int64_t n);
// meet: an output lies on an input
void ggml_cuda_amp_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_norm_post & post, const float * x, const float * gamma, float eps, float * dst, char * act,
        ggml_cuda_amp_fmt fmt, int64_t K, int64_t n, bool meet);
// 1 to 8 rows x = a + b, written to sum, and ggml_cuda_amp_norm_quantize of them (amp-act.cu). sum may lie on a or b, dst on a or b, row on row
void ggml_cuda_amp_sum_norm_quantize(const float * a, const float * b, float * sum, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
        int64_t K, int64_t n, cudaStream_t stream);
