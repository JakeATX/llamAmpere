// Attention over a cache whose F16 rows do not fit at once: amp-fa writes the undivided sums of one range of cells after the other, this
// kernel adds them up per row (amp-fa.cuh: ggml_cuda_amp_fa_part). One warp per row of 256 values.
#include "amp-fa.cuh"

static __global__ void amp_fa_chunk_add(const float * part, const float2 * part_ml, float * acc, float2 * acc_ml, const int64_t rows, const int segs, const bool first) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (row >= rows) {
        return;
    }
    constexpr int N = 256/32;
    const float2 had = first ? make_float2(-INFINITY, 0.0f) : acc_ml[row];
    float m = had.x, l = 0.0f, o[N];
    for (int s = 0; s < segs; ++s) {
        m = fmaxf(m, part_ml[s*rows + row].x);
    }
    const float f0 = had.x > -INFINITY ? exp2f(had.x - m) : 0.0f; // no visible cell so far: nothing to keep
    l = f0*had.y;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        o[i] = f0 > 0.0f ? f0*acc[row*256 + i*32 + threadIdx.x] : 0.0f;
    }
    for (int s = 0; s < segs; ++s) {
        const int64_t pr = s*rows + row;
        const float2 ml = part_ml[pr];
        if (ml.x == -INFINITY) {
            continue;
        }
        const float f = exp2f(ml.x - m);
        l += f*ml.y;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            o[i] += f*part[pr*256 + i*32 + threadIdx.x];
        }
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        acc_ml[row] = make_float2(m, l);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        acc[row*256 + i*32 + threadIdx.x] = o[i];
    }
}

void ggml_cuda_amp_fa_chunk_add(const ggml_cuda_amp_fa_part & p, float * acc, float2 * acc_ml, const int64_t rows, const bool first, cudaStream_t stream) {
    amp_fa_chunk_add<<<(unsigned) ((rows + 7)/8), dim3(32, 8, 1), 0, stream>>>(p.sums, p.ml, acc, acc_ml, rows, p.segs, first);
    CUDA_CHECK(cudaGetLastError());
}
