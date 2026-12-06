#pragma once
// fork NVMOEGRP: NVFP4 MoE for 9..32 tokens (2-4 users x verify) in one NVFP4MT-style launch pair that streams each
// touched expert's weights once across all its rows (kernels in nvfp4mt-group-kern.cuh). Per row bit-identical to the
// <= 8-token NVFP4MT kernel, so to MTSPLIT. default on (GGML_CUDA_NVFP4MT_GROUP=0 turns it off); when on it runs before
// MTSPLIT for T = 9..32. GGML_CUDA_NVFP4MT_GROUP_NCAP=8|10|16 (tuning): rows per expert held in shared memory per pass.

#include "nvfp4moe.cuh"

bool ggml_cuda_nvfp4mt_group_enabled();
// launches x -> q8_1, gate_up + SITU, down for P.T = 9..32 and writes P.e_out (the caller sums); false = nothing launched
bool ggml_cuda_nvfp4mt_group_launch(const nvfp4moe_params & P, cudaStream_t stream);
// number of grouped launches so far (test-backend-ops fusion counter "nvfp4mt_group")
int64_t ggml_cuda_nvfp4mt_group_count();
