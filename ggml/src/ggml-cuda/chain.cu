#include "chain.cuh"
#include "unary.cuh"

#define TQ_CHAIN_BLOCK 256

// The op loop is uniform across threads (k is the same for every lane), so the switch costs a
// few scalar instructions per op and never diverges. Everything between ops stays in a register.
static __global__ void k_elem_chain(const float * __restrict__ src,
                                    float * __restrict__ dst,
                                    const tq_chain_desc desc,
                                    const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * TQ_CHAIN_BLOCK + threadIdx.x;
    if (i >= n) {
        return;
    }

    float v = desc.src_s1 == desc.src_ne0 ? src[i] : src[(i / desc.src_ne0) * desc.src_s1 + i % desc.src_ne0];

#pragma unroll 1
    for (int k = 0; k < desc.n_ops; ++k) {
        const float * o_ptr = desc.other[k];
        const float   o     = o_ptr ? (desc.bcast[k] ? o_ptr[0] : o_ptr[i]) : 0.0f;

        switch (desc.code[k]) {
            case TQ_CHAIN_ADD:      v = v + o; break;
            case TQ_CHAIN_MUL:      v = v * o; break;
            case TQ_CHAIN_DIV:      v = desc.chain_is_lhs[k] ? (v / o) : (o / v); break;
            case TQ_CHAIN_SCALE:    v = v * desc.p0[k] + desc.p1[k]; break;
            case TQ_CHAIN_CLAMP:    v = fminf(fmaxf(v, desc.p0[k]), desc.p1[k]); break;
            case TQ_CHAIN_SILU:     v = v / (1.0f + expf(-v)); break;
            case TQ_CHAIN_SIGMOID:  v = 1.0f / (1.0f + expf(-v)); break;
            case TQ_CHAIN_SOFTPLUS: v = (v > 20.0f) ? v : logf(1.0f + expf(v)); break;  // same form as op_softplus
            case TQ_CHAIN_GELU:     v = ggml_cuda_op_gelu_single(v); break;  // same form as op_gelu
            case TQ_CHAIN_RELU:     v = fmaxf(v, 0.0f); break;
            case TQ_CHAIN_NEG:      v = -v; break;
            case TQ_CHAIN_SQR:      v = v * v; break;
            case TQ_CHAIN_TANH:     v = tanhf(v); break;
            default: break;
        }
    }

    dst[i] = v;
}

static __device__ __forceinline__ float chain_apply_op(
        const uint8_t code, const uint8_t chain_is_lhs,
        const float p0, const float p1, float v, const float o) {
    switch (code) {
        case TQ_CHAIN_ADD:      return v + o;
        case TQ_CHAIN_MUL:      return v * o;
        case TQ_CHAIN_DIV:      return chain_is_lhs ? (v / o) : (o / v);
        case TQ_CHAIN_SCALE:    return v * p0 + p1;
        case TQ_CHAIN_CLAMP:    return fminf(fmaxf(v, p0), p1);
        case TQ_CHAIN_SILU:     return v / (1.0f + expf(-v));
        case TQ_CHAIN_SIGMOID:  return 1.0f / (1.0f + expf(-v));
        case TQ_CHAIN_SOFTPLUS: return (v > 20.0f) ? v : logf(1.0f + expf(v));
        case TQ_CHAIN_GELU:     return ggml_cuda_op_gelu_single(v);
        case TQ_CHAIN_RELU:     return fmaxf(v, 0.0f);
        case TQ_CHAIN_NEG:      return -v;
        case TQ_CHAIN_SQR:      return v * v;
        case TQ_CHAIN_TANH:     return tanhf(v);
        default:                return v;
    }
}

static __global__ void k_elem_chain_vec4(const float4 * src,
                                         float4 * dst,
                                         const tq_chain_desc desc,
                                         const int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * TQ_CHAIN_BLOCK + threadIdx.x;
    if (i >= n4) {
        return;
    }

    float4 v = src[i];

#pragma unroll 1
    for (int k = 0; k < desc.n_ops; ++k) {
        const float * o_ptr = desc.other[k];
        float4 o;
        if (!o_ptr) {
            o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else if (desc.bcast[k]) {
            const float ov = o_ptr[0];
            o = make_float4(ov, ov, ov, ov);
        } else {
            o = ((const float4 *) o_ptr)[i];
        }
        const uint8_t code = desc.code[k];
        const uint8_t lhs  = desc.chain_is_lhs[k];
        const float   p0   = desc.p0[k];
        const float   p1   = desc.p1[k];
        v.x = chain_apply_op(code, lhs, p0, p1, v.x, o.x);
        v.y = chain_apply_op(code, lhs, p0, p1, v.y, o.y);
        v.z = chain_apply_op(code, lhs, p0, p1, v.z, o.z);
        v.w = chain_apply_op(code, lhs, p0, p1, v.w, o.w);
    }

    dst[i] = v;
}

static __device__ __forceinline__ float relu_softcap_sqr_f32(float x, float inv_cap, float cap) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    const float t = tanhf(x * inv_cap) * cap;
    return t * t;
}

static __global__ void k_relu_softcap_sqr_vec4(const float4 * __restrict__ src,
                                               float4 * __restrict__ dst,
                                               const float inv_cap,
                                               const float cap,
                                               const int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * TQ_CHAIN_BLOCK + threadIdx.x;
    if (i >= n4) {
        return;
    }
    const float4 v = src[i];
    float4 o;
    o.x = relu_softcap_sqr_f32(v.x, inv_cap, cap);
    o.y = relu_softcap_sqr_f32(v.y, inv_cap, cap);
    o.z = relu_softcap_sqr_f32(v.z, inv_cap, cap);
    o.w = relu_softcap_sqr_f32(v.w, inv_cap, cap);
    dst[i] = o;
}

void ggml_cuda_op_elem_chain(ggml_backend_cuda_context & ctx,
                             const float * src, float * dst, int64_t n,
                             const tq_chain_desc & desc) {
    static const bool use_vec4 = [] {
        const char * e = getenv("GGML_CUDA_CHAIN_VEC4");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    if (use_vec4 && desc.src_s1 == desc.src_ne0 && n >= 4096 && (n % 4) == 0 &&
            ((uintptr_t) src & 15u) == 0u && ((uintptr_t) dst & 15u) == 0u) {
        // Fast path for clamped squared-ReLU: SCALE(1/L) -> TANH -> SCALE(L) -> RELU -> SQR.
        // Skips tanhf on all x <= 0.0f (bit-exact with softcap -> relu -> sqr for positive L).
        if (desc.n_ops == 5 &&
                desc.code[0] == TQ_CHAIN_SCALE && desc.code[1] == TQ_CHAIN_TANH &&
                desc.code[2] == TQ_CHAIN_SCALE && desc.code[3] == TQ_CHAIN_RELU &&
                desc.code[4] == TQ_CHAIN_SQR &&
                desc.other[0] == nullptr && desc.other[1] == nullptr && desc.other[2] == nullptr &&
                desc.other[3] == nullptr && desc.other[4] == nullptr &&
                desc.p1[0] == 0.0f && desc.p1[2] == 0.0f &&
                desc.p0[0] > 0.0f && desc.p0[2] > 0.0f) {
            const int64_t n4 = n / 4;
            const int64_t nblocks = (n4 + TQ_CHAIN_BLOCK - 1) / TQ_CHAIN_BLOCK;
            k_relu_softcap_sqr_vec4<<<(unsigned) nblocks, TQ_CHAIN_BLOCK, 0, ctx.stream()>>>(
                (const float4 *) src, (float4 *) dst, desc.p0[0], desc.p0[2], n4);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        bool aligned = true;
        for (int k = 0; k < desc.n_ops; ++k) {
            if (desc.other[k] != nullptr && !desc.bcast[k] && (((uintptr_t) desc.other[k] & 15u) != 0u)) {
                aligned = false;
                break;
            }
        }
        if (aligned) {
            const int64_t n4 = n / 4;
            const int64_t nblocks = (n4 + TQ_CHAIN_BLOCK - 1) / TQ_CHAIN_BLOCK;
            k_elem_chain_vec4<<<(unsigned) nblocks, TQ_CHAIN_BLOCK, 0, ctx.stream()>>>(
                (const float4 *) src, (float4 *) dst, desc, n4);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const int64_t nblocks = (n + TQ_CHAIN_BLOCK - 1) / TQ_CHAIN_BLOCK;
    k_elem_chain<<<(unsigned) nblocks, TQ_CHAIN_BLOCK, 0, ctx.stream()>>>(src, dst, desc, n);
    CUDA_CHECK(cudaGetLastError());
}
