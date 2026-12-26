// Decode attention of amp-attn.cuh with K and V in Q8_0
#include "amp-attn-q8-kernel.cuh"

void ggml_cuda_amp_attn_launch_q8(const amp_attn_args & a, const int64_t streams, const ggml_cuda_amp_fmt fmt, cudaStream_t stream) {
    amp_attn_launch<amp_cache_q8, 128>(a, streams, fmt, stream);
}
