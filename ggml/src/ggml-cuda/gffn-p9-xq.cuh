#pragma once

#include "common.cuh"
#include "inkglue.cuh"
#include "nk-pf-mm.cuh"

#include <cstdint>

// [GFFN-P9-XQ] Opt-in (GGML_CUDA_GFFN_P9_XQ=1, default OFF): emit KF=64 int8 activation
// (xq/xs) in the NK_PF_MM gate_up SITU epilogue and publish it to ctx.prefill_act_cache
// so the down NVFP4PF GEMM skips k_nvfp4pf_xq<64>.
bool    ggml_cuda_gffn_p9_xq_on();
int64_t ggml_cuda_gffn_p9_xq_count();

bool ggml_cuda_gffn_p9_xq_try_launch(
        ggml_backend_cuda_context & ctx,
        const char * w, int64_t stride_blk,
        const int8_t * xq_in, const float * xs_in,
        ggml_tensor * act, const ggml_tensor * ids,
        int M, int K, int n_expert, int n_used, int n_tok, int bn,
        const nk_pf_map & nk_map, int max_tiles,
        const float * s_exp, const ink_situ_params & situ, int KF);
