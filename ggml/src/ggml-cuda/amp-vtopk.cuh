#pragma once
// The k largest of a row of logits, their columns and their values, in one launch (amp-vtopk.cu): TOP_K, or TOP_K and the GET_ROWS that gathers the
// values, for the samplers that take their candidates from the card. Descending, equal values by the lower column: the order of top-k.cu's threshold path.
// GGML_CUDA_AMP_VTOPK=1 turns it on; otherwise top-k.cu and get_rows.cu.
#include "common.cuh"

constexpr int AMP_VT_ROWS = 32;
struct ggml_cuda_amp_vtopk_rows {
    const float * x[AMP_VT_ROWS];
    int32_t *     ids[AMP_VT_ROWS];
    float *       vals[AMP_VT_ROWS]; // or nullptr
    int           n;
    int           ncols;
    int           k;
};

bool ggml_cuda_amp_vtopk_fits(int device, int64_t ncols, int64_t k);
bool ggml_cuda_amp_vtopk_takes(int device, const ggml_tensor * top_k);
void ggml_cuda_amp_vtopk_run(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_vtopk_rows & r);
size_t ggml_cuda_amp_vtopk_scratch(const ggml_cuda_amp_vtopk_rows & r);
// done: r.n counters, zero before the first launch; every launch leaves them at zero
void ggml_cuda_amp_vtopk(const ggml_cuda_amp_vtopk_rows & r, void * scratch, unsigned int * done, cudaStream_t stream);
