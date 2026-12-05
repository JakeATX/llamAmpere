#include "qwen4-gate-mul.cuh"

#include <algorithm>
#include <cstdint>

static constexpr int QWEN4_GATE_MUL_THREADS = 256;

static __device__ __forceinline__ float qwen4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __global__ void k_qwen4_attn_gate_mul_vec4(
        const float4 * __restrict__ cur4,
        const float4 * __restrict__ q_full4,
        float4       * __restrict__ dst4,
        int64_t                     n_vec,
        int64_t                     head_dim4) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx4 < n_vec; idx4 += stride) {
        const int64_t chunk_idx = idx4 / head_dim4;
        const int64_t d4        = idx4 - chunk_idx * head_dim4;
        const float4 a = cur4[idx4];
        const float4 g = q_full4[chunk_idx * (2 * head_dim4) + head_dim4 + d4];
        dst4[idx4] = make_float4(
            a.x * qwen4_sigmoid_f32(g.x),
            a.y * qwen4_sigmoid_f32(g.y),
            a.z * qwen4_sigmoid_f32(g.z),
            a.w * qwen4_sigmoid_f32(g.w));
    }
}

static __global__ void k_qwen4_attn_gate_mul_f32(
        const float * __restrict__ cur,
        const float * __restrict__ q_full,
        float       * __restrict__ dst,
        int64_t                    n_elems,
        int64_t                    head_dim) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n_elems; idx += stride) {
        const int64_t chunk_idx = idx / head_dim;
        const int64_t d         = idx - chunk_idx * head_dim;
        const float g = q_full[chunk_idx * (2 * head_dim) + head_dim + d];
        dst[idx] = cur[idx] * qwen4_sigmoid_f32(g);
    }
}

bool ggml_cuda_qwen4_attn_gate_mul_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_QWEN4_ATTN_GATE_MUL) {
        return false;
    }
    const ggml_tensor * cur    = op->src[0];
    const ggml_tensor * q_full = op->src[1];
    if (cur == nullptr || q_full == nullptr ||
        cur->type != GGML_TYPE_F32 || q_full->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(cur) || !ggml_is_contiguous(q_full) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t head_dim = ggml_get_op_params_i32(op, 0);
    if (head_dim <= 0 || cur->ne[0] % head_dim != 0) {
        return false;
    }
    return q_full->ne[0] == 2 * cur->ne[0] &&
           q_full->ne[1] == cur->ne[1] &&
           q_full->ne[2] == cur->ne[2] &&
           q_full->ne[3] == cur->ne[3] &&
           ggml_are_same_shape(cur, op);
}

void ggml_cuda_qwen4_attn_gate_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qwen4_attn_gate_mul_supported(dst));
    const ggml_tensor * cur    = dst->src[0];
    const ggml_tensor * q_full = dst->src[1];

    const int64_t n_elems  = ggml_nelements(dst);
    const int64_t head_dim = ggml_get_op_params_i32(dst, 0);
    if (n_elems <= 0) {
        return;
    }

    const float * cur_p    = (const float *) cur->data;
    const float * q_full_p = (const float *) q_full->data;
    float       * dst_p    = (float *)       dst->data;

    cudaStream_t stream = ctx.stream();
    const bool aligned16 = ((((uintptr_t) cur_p | (uintptr_t) q_full_p | (uintptr_t) dst_p) & 15u) == 0);
    if (aligned16 && (head_dim % 4) == 0) {
        const int64_t n_vec = n_elems / 4;
        const int blocks = (int) std::min<int64_t>((n_vec + QWEN4_GATE_MUL_THREADS - 1) / QWEN4_GATE_MUL_THREADS, 65535);
        k_qwen4_attn_gate_mul_vec4<<<blocks, QWEN4_GATE_MUL_THREADS, 0, stream>>>(
            (const float4 *) cur_p,
            (const float4 *) q_full_p,
            (float4 *)       dst_p,
            n_vec,
            head_dim / 4);
    } else {
        const int blocks = (int) std::min<int64_t>((n_elems + QWEN4_GATE_MUL_THREADS - 1) / QWEN4_GATE_MUL_THREADS, 65535);
        k_qwen4_attn_gate_mul_f32<<<blocks, QWEN4_GATE_MUL_THREADS, 0, stream>>>(
            cur_p, q_full_p, dst_p, n_elems, head_dim);
    }
}
