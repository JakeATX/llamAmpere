#pragma once

#include "common.cuh"

// [Q4F-MTP-HC] Opt-in Ampere Q5_K 4-Stream Hyper-Connection Fusion for MTP draft (blk.40)
// (GGML_CUDA_Q4F_MTP_HC=1, default off; zero trunk touch):
//   - Q5_K HC down (+ optional folded identity-comb hc_post) with fused atomic-arrival finish
//   - Q5_K HC up + sigmoid gate + stream mean (+ optional fused q8_1 epilogue when GGML_CUDA_HC_UP_Q8=1)

bool    ggml_cuda_q4f_mtp_hc_enabled();
int64_t ggml_cuda_q4f_mtp_hc_down_count();
int64_t ggml_cuda_q4f_mtp_hc_up_count();

bool ggml_cuda_q4f_hc_down_q5k_supported(const ggml_tensor * op);
bool ggml_cuda_q4f_hc_up_q5k_supported(const ggml_tensor * op);
bool ggml_cuda_q4f_hc_up_q5k_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

void ggml_cuda_q4f_hc_down_q5k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost);
void ggml_cuda_q4f_hc_up_q5k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle);
