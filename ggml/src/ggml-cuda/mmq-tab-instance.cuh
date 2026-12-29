#pragma once
// The tile kernels of mmq.cuh with the codebook of the weights in shared memory, for template-instances/mmq-tab-instance-*.cu.
// One file for each weight type: a file is loaded as a whole when its first kernel runs.

#define GGML_CUDA_MMQ_TAB 1
#define mul_mat_q_switch_J mul_mat_q_switch_J_tab
#define mul_mat_q_case     mul_mat_q_case_tab
#include "mmq.cuh"
