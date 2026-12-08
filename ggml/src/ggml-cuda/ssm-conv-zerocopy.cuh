#pragma once

#include "common.cuh"

// Zero-copy prefill conv1d + fused SiLU + fused GDN Q/K RMSNorm+Scale
// Kill switch: GGML_CUDA_SSM_CONV_ZEROCOPY=0 (default ON = 1).
bool ggml_cuda_ssm_conv_zerocopy_enabled();

bool ggml_cuda_op_ssm_conv_norm_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * conv,
        ggml_tensor * mixed,
        ggml_tensor * q,
        ggml_tensor * k,
        float eps,
        bool write_qk_mixed);
