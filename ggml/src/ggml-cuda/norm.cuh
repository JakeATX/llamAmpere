#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// dst_override: write the result there instead of mul_tensor->data (same layout as mul_tensor)
// dst_bf16: also write a BF16 copy of the result there (same layout, round to nearest even)
void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 float * dst_override = nullptr, nv_bfloat16 * dst_bf16 = nullptr);

void ggml_cuda_op_rms_norm_mmq_fused(ggml_backend_cuda_context & ctx, ggml_tensor * norm, ggml_tensor * mul,
                                     void * q8_dst, int64_t ncols_padded);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// [#46] ADD -> RMS_NORM -> MUL(gamma) in one kernel (add keeps its output, the residual). With q8_dst != nullptr it also
// writes the MUL output as q8_1 in the MMVQ activation layout for weights of q8_type (quantize_row_q8_1_cuda's layout).
void ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                   ggml_tensor *               add,
                                   ggml_tensor *               rms_norm,
                                   ggml_tensor *               mul,
                                   void *                      q8_dst,
                                   ggml_type                   q8_type);

// [GATEDNORM] RMS_NORM(x) -> MUL(weight) -> MUL(sigmoid/silu(gate)) in one kernel, bit-identical to the three ops (rows of
// at most 256 columns, one weight row, gate of x's shape; dst contiguous, may alias x or gate exactly)
bool ggml_cuda_rms_norm_mul_gate_supported(const ggml_tensor * norm);
void ggml_cuda_op_rms_norm_mul_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * weight,
                                    const ggml_tensor * gate, float * dst, bool silu = false);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
