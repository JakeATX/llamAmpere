#pragma once
// amp-mt-iq4.cu: the launches of amp-mt.cu for IQ4_XS weights (GGML_CUDA_AMP_MT_IQ4)
#include "amp-mt-kernel.cuh"

void ggml_cuda_amp_mt_launch_iq4_xs(const amp_mt_args & a, bool long_rows, cudaStream_t stream);
void ggml_cuda_amp_mt_group_launch_iq4_xs(const amp_mt_group_args & s, int blocks, cudaStream_t stream);
