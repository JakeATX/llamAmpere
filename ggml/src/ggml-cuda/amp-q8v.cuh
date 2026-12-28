#pragma once
// Plain Q8_0 products of one token on F32 values (as q8a16.cu) with aligned 8-byte loads of the weights instead of 2-byte ones, 48 registers instead of 68, and rows per block chosen
// by shape. RTX 3090, 300 W: 4096 x 2816 values in 18.0 us instead of 21.5, 3584 x 3584 in 19.2 instead of 20.4, 2816 x 2048 the same, 3584 x 18944 in 85.6 instead of 87.3; gate, up
// and their GLU in one launch, 2816 x 2112: 18.0 instead of 21.8 us and the GLU, 3584 x 18944: 167 instead of 175.
// GGML_CUDA_AMP_Q8V: 1 products, 2 gate + up + GLU where the result lies on the activation, 4 gate + up + GLU elsewhere (instead of 8-bit activations), default 0
#include "common.cuh"

struct q8a16_args;

bool ggml_cuda_amp_q8v_on(int device, int part);

// the members of a, all on one activation; nb: blocks per row. false: not taken, nothing launched
bool ggml_cuda_amp_q8v(ggml_backend_cuda_context & ctx, const q8a16_args & a, int nb);

// glu = glu_op(gate*x, up*x), one row, which may lie on x. The caller has checked the shapes. false: not taken, nothing launched
bool ggml_cuda_amp_q8v_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * x, ggml_tensor * glu);
