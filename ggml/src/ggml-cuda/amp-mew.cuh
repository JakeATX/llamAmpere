#pragma once
// Check passes of several users with a drafter: 9 to 32 tokens with their selected experts (MUL_MAT_ID) on Ampere. Between the kernels for the rows of a reply
// (amp-me.cuh, up to 8 tokens) and those for a prompt (amp-mx.cuh, from 64). Such a batch picks 1 to 2 tokens per expert, so tiles of 8 or 64 columns stay empty and
// the time is that of reading the weights: gate and up run in one launch with the GLU, tokens with the same expert share its rows.
#include "amp-mx.cuh"

#define GGML_CUDA_AMP_MEW_TOKENS 32

// GGML_CUDA_AMP_MEW, off until measured: 1 gate, up and GLU, 2 the down projection and the weighted sum behind it. 0: the general product, as before
int ggml_cuda_amp_mew();

// MUL_MAT_ID gate, MUL_MAT_ID up (either order), GLU and, with 2, the MUL_MAT_ID behind them with `sum`: number of nodes run after node i, 0: not taken
int ggml_cuda_try_fuse_amp_mew(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local);
