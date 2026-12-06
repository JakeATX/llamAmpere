#include "dflash2-conv.cuh"

#include <algorithm>
#include <cstdint>

static constexpr int DFLASH2_CONV_THREADS = 256;

// Fused DFlash2 per-block causal 1D grouped convolution with dynamic+base kernels.
// hidden:  [C, n_tokens] (F32, n_tokens = n_blocks * block_size)
// dynamic: [2 * kernel_size * n_groups, n_tokens] (F32, n_groups = C / group_size)
// base:    [C, kernel_size, 2] (F32)
// dst[c, tok] = sum_{tap < min(K, B), pos >= tap} (dynamic[g, tap, side, tok] + base[c, tap, side]) * hidden[c, tok - tap]
static __global__ void k_dflash2_conv_vec4(
        const float4 * __restrict__ hidden4,
        const float  * __restrict__ dynamic,
        const float4 * __restrict__ base4,
        float4       * __restrict__ dst4,
        int64_t                     n_vec,
        int64_t                     C4,
        int64_t                     B,
        int64_t                     K,
        int64_t                     G,
        int64_t                     group_size4,
        int64_t                     side) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n_taps = K < B ? K : B;
    for (int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx4 < n_vec; idx4 += stride) {
        const int64_t tok = idx4 / C4;
        const int64_t c4  = idx4 - tok * C4;
        const int64_t pos = tok % B;
        const int64_t g   = c4 / group_size4;

        const float * dyn_tok  = dynamic + ((tok * 2 + side) * K) * G + g;
        const float4 * base_s  = base4 + (side * K) * C4 + c4;

        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t tap = 0; tap < n_taps; ++tap) {
            if (pos >= tap) {
                const float  d = dyn_tok[tap * G];
                const float4 b = base_s[tap * C4];
                const float4 x = hidden4[(tok - tap) * C4 + c4];
                acc.x = __fadd_rn(acc.x, __fmul_rn(__fadd_rn(d, b.x), x.x));
                acc.y = __fadd_rn(acc.y, __fmul_rn(__fadd_rn(d, b.y), x.y));
                acc.z = __fadd_rn(acc.z, __fmul_rn(__fadd_rn(d, b.z), x.z));
                acc.w = __fadd_rn(acc.w, __fmul_rn(__fadd_rn(d, b.w), x.w));
            }
        }
        dst4[idx4] = acc;
    }
}

static __global__ void k_dflash2_conv_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float       * __restrict__ dst,
        int64_t                    n_elems,
        int64_t                    C,
        int64_t                    B,
        int64_t                    K,
        int64_t                    G,
        int64_t                    group_size,
        int64_t                    side) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n_taps = K < B ? K : B;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n_elems; idx += stride) {
        const int64_t tok = idx / C;
        const int64_t c   = idx - tok * C;
        const int64_t pos = tok % B;
        const int64_t g   = c / group_size;

        const float * dyn_tok = dynamic + ((tok * 2 + side) * K) * G + g;
        const float * base_s  = base + (side * K) * C + c;

        float acc = 0.0f;
        for (int64_t tap = 0; tap < n_taps; ++tap) {
            if (pos >= tap) {
                const float w = __fadd_rn(dyn_tok[tap * G], base_s[tap * C]);
                acc = __fadd_rn(acc, __fmul_rn(w, hidden[(tok - tap) * C + c]));
            }
        }
        dst[idx] = acc;
    }
}

bool ggml_cuda_dflash2_conv_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_DFLASH2_CONV) {
        return false;
    }
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    if (hidden == nullptr || dynamic == nullptr || base == nullptr) {
        return false;
    }
    if (hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 ||
        base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) ||
        !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t B          = ggml_get_op_params_i32(op, 0);
    const int64_t n_blocks   = ggml_get_op_params_i32(op, 1);
    const int64_t K          = ggml_get_op_params_i32(op, 2);
    const int64_t group_size = ggml_get_op_params_i32(op, 3);
    const int64_t side       = ggml_get_op_params_i32(op, 4);
    if (B <= 0 || n_blocks <= 0 || K <= 0 || group_size <= 0 || (side != 0 && side != 1)) {
        return false;
    }
    const int64_t C        = hidden->ne[0];
    const int64_t n_tokens = hidden->ne[1];
    if (C <= 0 || C % group_size != 0 || n_tokens != B * n_blocks ||
        hidden->ne[2] != 1 || hidden->ne[3] != 1) {
        return false;
    }
    const int64_t G = C / group_size;
    return dynamic->ne[0] == 2 * K * G && dynamic->ne[1] == n_tokens &&
           dynamic->ne[2] == 1 && dynamic->ne[3] == 1 &&
           base->ne[0] == C && base->ne[1] == K && base->ne[2] == 2 && base->ne[3] == 1 &&
           ggml_are_same_shape(hidden, op);
}

void ggml_cuda_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_dflash2_conv_supported(dst));
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int64_t n_elems = ggml_nelements(dst);
    if (n_elems <= 0) {
        return;
    }

    const int64_t C          = hidden->ne[0];
    const int64_t B          = ggml_get_op_params_i32(dst, 0);
    const int64_t K          = ggml_get_op_params_i32(dst, 2);
    const int64_t group_size = ggml_get_op_params_i32(dst, 3);
    const int64_t side       = ggml_get_op_params_i32(dst, 4);
    const int64_t G          = C / group_size;

    const float * hidden_p  = (const float *) hidden->data;
    const float * dynamic_p = (const float *) dynamic->data;
    const float * base_p    = (const float *) base->data;
    float       * dst_p     = (float *)       dst->data;

    cudaStream_t stream = ctx.stream();
    const bool aligned16 = ((((uintptr_t) hidden_p | (uintptr_t) base_p | (uintptr_t) dst_p) & 15u) == 0);
    if (aligned16 && (C % 4) == 0 && (group_size % 4) == 0) {
        const int64_t n_vec = n_elems / 4;
        const int blocks = (int) std::min<int64_t>((n_vec + DFLASH2_CONV_THREADS - 1) / DFLASH2_CONV_THREADS, 65535);
        k_dflash2_conv_vec4<<<blocks, DFLASH2_CONV_THREADS, 0, stream>>>(
            (const float4 *) hidden_p,
            dynamic_p,
            (const float4 *) base_p,
            (float4 *)       dst_p,
            n_vec,
            C / 4,
            B,
            K,
            G,
            group_size / 4,
            side);
    } else {
        const int blocks = (int) std::min<int64_t>((n_elems + DFLASH2_CONV_THREADS - 1) / DFLASH2_CONV_THREADS, 65535);
        k_dflash2_conv_f32<<<blocks, DFLASH2_CONV_THREADS, 0, stream>>>(
            hidden_p,
            dynamic_p,
            base_p,
            dst_p,
            n_elems,
            C,
            B,
            K,
            G,
            group_size,
            side);
    }
}
