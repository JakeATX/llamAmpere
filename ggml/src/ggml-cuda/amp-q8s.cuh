#pragma once
// Q8_0 mat-vecs with few rows (gates, small projections) in the planar layout on Ampere: 8 warps share one row, so the launch no longer
// waits for one warp to walk the whole row. GGML_CUDA_AMP_Q8S=0 or LLAMA_DEFAULTS=legacy: one warp per row (k_q8p_mmv).
#include "common.cuh"

struct q8a16_args;
struct amp_q8s_gates_args;

bool ggml_cuda_amp_q8s_on(); // the switch and the card

// T columns (1 to 8), nb blocks of 32 values per row, all rows of the group in rows; true = launched (at most 160 rows of 2048 or more values:
// above that the rows alone fill the card)
bool ggml_cuda_amp_q8s_launch(int T, q8a16_args & a, int nb, int64_t rows, cudaStream_t stream);

// The gates of a gated delta net from two planar weights (rows rows each) in one launch, bit for bit what the kernel above and the add,
// softplus, mul and sigmoid kernels give. GGML_CUDA_AMP_Q8S_GATES=0: separate launches.
bool ggml_cuda_amp_q8s_gates_can(int device, const ggml_tensor * w, int64_t rows);
void ggml_cuda_amp_q8s_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * w_alpha, int64_t row_alpha, const ggml_tensor * w_beta,
                             int64_t row_beta, int64_t rows, const ggml_tensor * y, const ggml_tensor * dt, const ggml_tensor * a,
                             float * gate, float * beta);

// How many columns the gates' launch takes: 8, or 32 with GGML_CUDA_AMP_GATES_WIDE=1 (off by default). With several users every check batch
// has more than 8 rows; without it each gate matrix is a launch of its own there, 3 blocks for 48 rows, followed by those of the epilogue.
int  ggml_cuda_amp_q8s_gates_cols();
void ggml_cuda_amp_q8s_gates_wide(const amp_q8s_gates_args & a, int cols, cudaStream_t stream); // 9 to 32 columns, the same sums as with 8
