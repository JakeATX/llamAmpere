// GGML_CUDA_MMQ_Q3K_Q8=0: the Q3_K prompt kernel with blocks of 16 values and their float scales, as before. All of mmq.cuh is file-local except
// mul_mat_q_case, which gets a name of its own here.
#define GGML_CUDA_MMQ_Q3_K_LAYOUT GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K
#define mul_mat_q_case ggml_cuda_mmq_q3k_old_case
#include "mmq.cuh"

template void ggml_cuda_mmq_q3k_old_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
