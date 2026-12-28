#pragma once
// RMS norm of rows of K values, times a weight row, and their activation in the layouts of amp-mv.cuh, spread over blocks (amp-act.cu does all of a row in one block).
// Together with it the end of the layer before in models that norm the output of a layer as well: h = (o normed * post_gamma + res) * scale, x = h.
// The same results as the launches it replaces but for the order of one sum (mb138: 2 of 234 rows end one last bit apart). GGML_CUDA_AMP_NORM: bit 0 = the norm, bit 1 = with the end of the layer before,
// bit 2 = these, and the sum ahead of a norm, also if no product behind wants another form of the row (Q8_0 weights, which take F32 values),
// bit 3 = bits 0 and 1 also for 2 to 8 rows whose reader is amp-mq8 (Q8_0 weights, F16 activation),
// bit 4 = bit 1 also where the output of the layer is the sum of two normed halves (a dense net beside experts: their norms and the sum join the launch, up to 4096 values
// a row), and where the next norm has a factor (the row a router reads); default 30,
// bit 5 = with bit 1: two or three norms of h with weights of their own, one behind the other in the graph, leave one launch (amp-norm-outs.cu). A graph has them that way with
// LLAMA_NORMS_FIRST=1 (a dense net, experts and a router that read one row), which turns the bit on as well; off by default.
#include "amp-mv.cuh"

struct ggml_cuda_amp_norm_post {
    const float * o;     // nullptr: no such part
    const float * gamma;
    float         eps;
    const float * res;
    const float * scale; // one value, or nullptr
    float *       h;
    const float * o1       = nullptr; // o is only a part of the launch: o2 normed * o2_gamma + o1 normed * o1_gamma
    const float * o1_gamma = nullptr;
    float         o1_eps   = 0.0f;
    const float * o2       = nullptr;
    const float * o2_gamma = nullptr;
    float         o2_eps   = 0.0f;
    float         factor   = 1.0f;    // of the last norm, ahead of its weight row
    bool          meet     = false;   // h or dst lies on o, res, o1 or o2
};

static constexpr int64_t GGML_CUDA_AMP_NORM_PRE_MAX = 4096; // values of a row whose o1 and o2 are normed as well

int  ggml_cuda_amp_norm_mode(int device);
bool ggml_cuda_amp_norm_takes(ggml_cuda_amp_fmt fmt, int64_t K, int64_t n);
// meet: an output lies on an input
void ggml_cuda_amp_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_norm_post & post, const float * x, const float * gamma, float eps, float * dst, char * act,
        ggml_cuda_amp_fmt fmt, int64_t K, int64_t n, bool meet);
// The same launch with more than one norm of h
struct ggml_cuda_amp_norm_out {
    const float *     gamma;
    float *           dst;
    char *            act;
    float             eps;
    float             factor; // ahead of gamma
    ggml_cuda_amp_fmt fmt;    // of act, GGML_CUDA_AMP_FMT_NONE: no act
};
void ggml_cuda_amp_norm_outs(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_norm_post & post, const ggml_cuda_amp_norm_out * outs, int n_outs, int64_t K, int64_t n);
// 1 to 8 rows x = a + b, written to sum, and ggml_cuda_amp_norm_quantize of them (amp-act.cu). sum may lie on a or b, dst on a or b, row on row
void ggml_cuda_amp_sum_norm_quantize(const float * a, const float * b, float * sum, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
        int64_t K, int64_t n, cudaStream_t stream);
