#pragma once
#include "common.cuh"

// Prompt mat-muls of mixture-of-experts layers with Q4_K, Q5_K, Q6_K and Q8_0 weights on Ampere, with the tensor-core kernels of the dense prompt (amp-mm-kernel.cuh,
// amp-mm2-kernel.cuh) on the columns of one expert per block. Gate, up and SwiGLU run in one launch, which writes the 8-bit activation of the down
// projection where that follows here too. GGML_CUDA_AMP_MX=0 (or LLAMA_DEFAULTS=legacy): off, the paths before it.

using amp_mx_is_local_fn = bool (*)(const ggml_backend_cuda_context & ctx, const ggml_tensor * t);

// The weighted sum over the experts right behind the down projection, if nothing else reads that one: the products stay F16, half the bytes to write
// and to read back. So does the gate product, which waits in memory for the up product of its tile.
// MXFP4 weights (GGML_CUDA_AMP_N32 with 4): the biases of gate, up and down and the bounded SwiGLU behind them are part of the launches.
// GGML_CUDA_AMP_MX_F16: 1 the sum, 2 the gate product, 3 both, 0 (default) F32 in both places
struct ggml_cuda_amp_mx_sum {
    const ggml_tensor * weights = nullptr; // [1, experts, tokens]
    ggml_tensor *       dst     = nullptr; // [M, tokens]; nullptr: no such sum
    int                 nodes   = 0;
};
bool ggml_cuda_amp_mx_sum_on();
// for tests: launches so far with weights of this type whose rows end within a step of 128 values, -1: not a card it runs on
int64_t ggml_cuda_amp_mx_launches(int device, ggml_type type);

// true if the experts of a batch get too few rows each for the prompt kernels, whose tiles cost their full width of 64 or 128: the general product is faster.
// GGML_CUDA_MOE_PF_ROWS: least rows per expert on average, default 18; 0 = prompt kernels from 64 tokens on, as before
bool ggml_cuda_moe_few_rows(int64_t n_used, int64_t n_tok, int64_t n_experts);

// MUL_MAT_ID gate, MUL_MAT_ID up (either order), SwiGLU and, if it fits, the MUL_MAT_ID after it with that sum: number of nodes run after node i, 0: not taken
int  ggml_cuda_try_fuse_amp_mx(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local);
// Will a gate or up MUL_MAT_ID read the 8-bit activation an earlier launch left for its rows (prefill-glue.cu)
bool ggml_cuda_amp_mx_reads_q8(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local);
// The same for gate and up weights that are the rows of one matrix: g and u are its halves, gate its product (memory to work in), at: node of the GLU, whose
// inputs nobody else reads. Number of nodes run after `at`, -1: not taken
int  ggml_cuda_amp_mx_halves(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int at, const ggml_tensor * g, const ggml_tensor * u, const ggml_tensor * gate,
        const ggml_tensor * x, const ggml_tensor * ids, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local);
// F32 scales without sums in the 8-bit activation for weights of this type
bool ggml_cuda_amp_mx_d4(ggml_type type);
// A single MUL_MAT_ID
bool ggml_cuda_amp_mx_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local);
