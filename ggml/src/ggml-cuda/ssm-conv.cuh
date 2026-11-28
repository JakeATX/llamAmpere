#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// Optional decode-only conv/SiLU/QK normalization, using the existing history plan.
bool ggml_cuda_op_ssm_conv_norm(ggml_backend_cuda_context & ctx, ggml_tensor * conv,
        ggml_tensor * mixed, ggml_tensor * q, ggml_tensor * k, float eps);

// [CONVRING4U] GGML_CUDA_CONV_RING_MU_EPI=1 (default off): the Inkling conv epilogue below also for n_seqs > 1 (tokens
// sequence-major, as the graph's [channels, n_tokens] rows are)
static inline bool ggml_cuda_conv_ring_mu_epi_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CONV_RING_MU_EPI"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// [INKGLUE] planned conv ring + SCALE(ADD(x, conv)) epilogue into out; res: then ADD(res, that) (the residual)
bool ggml_cuda_op_ssm_conv_ring_epi(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * x,
        ggml_tensor * out, float scale, float bias, const ggml_tensor * res = nullptr);
int64_t ggml_cuda_conv_ring_epi_count();
