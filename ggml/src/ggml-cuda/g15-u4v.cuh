#pragma once
// [G15-U4V] Few-column (1..32) verify GEMM for packed uniform-G256 Q4_K weights (layout of g15-q4u-s4), with a fused
// gate + up + SwiGLU launch. Kill switch GGML_CUDA_U4V=0 (falls back to the older g15-q4u-s4 kernels).
//   GGML_CUDA_U4V_BITS=16 (default) or 12: activation integer width (4 or 3 nibble planes).
//   GGML_CUDA_U4V_GLU=0 disables the fused gate + up + SwiGLU launch.

#include "common.cuh"

bool g15_u4v_enabled();
int  g15_u4v_planes();

// y = W x for a packed weight (n_rows x n_cols, both multiples of 16 / 256) and 1..32 f32 columns. false = declined.
bool g15_u4v_mul_mat(ggml_backend_cuda_context & ctx, const void * w, int n_rows, int n_cols,
                     const ggml_tensor * src1, ggml_tensor * dst);

// MUL_MAT(gate), MUL_MAT(up), GLU(SWIGLU) at node i on packed weights -> one launch. Returns nodes consumed (0 = no match).
int g15_u4v_try_glu(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// 2..12 consecutive packed Q4U MUL_MATs sharing one f32 activation -> one segmented launch. Returns extra nodes consumed.
bool g15_u4v_group_enabled();
int  g15_u4v_try_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
