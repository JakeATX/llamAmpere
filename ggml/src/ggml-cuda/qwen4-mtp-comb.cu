#include "qwen4-mtp-comb.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

static constexpr int QWEN4_MTP_COMB_THREADS = 256;

template <typename W_E_T, typename W_H_T>
static __global__ void k_qwen4_mtp_comb_kernel(
        const float * __restrict__ token,
        const float * __restrict__ hidden,
        const W_E_T * __restrict__ w_enorm,
        const W_H_T * __restrict__ w_hnorm,
        const float * __restrict__ su_eh,
        float       * __restrict__ dst,
        int64_t                    E,
        int64_t                    W,
        int                        hc,
        float                      eps,
        bool                       hnorm_has_hc,
        bool                       su_has_hc) {
    __shared__ float s_sum[32];

    const int tid = threadIdx.x;
    const int stream_slot = blockIdx.y; // 0: e_norm broadcast to [0..E) across hc streams; 1..hc: h_norm[s] to [E..2E)

    for (int64_t w = blockIdx.x; w < W; w += gridDim.x) {
        if (stream_slot == 0) {
            const float * x = token + w * E;
            float sum = 0.0f;
            for (int64_t c = tid; c < E; c += QWEN4_MTP_COMB_THREADS) {
                const float xi = x[c];
                sum += xi * xi;
            }
            sum = block_reduce<block_reduce_method::SUM, QWEN4_MTP_COMB_THREADS>(sum, s_sum);
            const float scale = rsqrtf(sum / (float) E + eps);

            for (int64_t c = tid; c < E; c += QWEN4_MTP_COMB_THREADS) {
                const float e_val = (x[c] * scale) * ggml_cuda_cast<float>(w_enorm[c]);
                if (su_eh != nullptr) {
                    if (su_has_hc) {
                        for (int s = 0; s < hc; ++s) {
                            dst[(w * hc + s) * (2 * E) + c] = e_val * su_eh[s * (2 * E) + c];
                        }
                    } else {
                        const float sv = e_val * su_eh[c];
                        for (int s = 0; s < hc; ++s) {
                            dst[(w * hc + s) * (2 * E) + c] = sv;
                        }
                    }
                } else {
                    for (int s = 0; s < hc; ++s) {
                        dst[(w * hc + s) * (2 * E) + c] = e_val;
                    }
                }
            }
        } else {
            const int s = stream_slot - 1;
            const float * x = hidden + (w * hc + s) * E;
            float sum = 0.0f;
            for (int64_t c = tid; c < E; c += QWEN4_MTP_COMB_THREADS) {
                const float xi = x[c];
                sum += xi * xi;
            }
            sum = block_reduce<block_reduce_method::SUM, QWEN4_MTP_COMB_THREADS>(sum, s_sum);
            const float scale = rsqrtf(sum / (float) E + eps);

            const W_H_T * wh = w_hnorm + (hnorm_has_hc ? (int64_t) s * E : 0);
            float * d = dst + (w * hc + s) * (2 * E) + E;
            if (su_eh != nullptr) {
                const float * su = su_eh + (su_has_hc ? (int64_t) s * (2 * E) : 0) + E;
                for (int64_t c = tid; c < E; c += QWEN4_MTP_COMB_THREADS) {
                    d[c] = ((x[c] * scale) * ggml_cuda_cast<float>(wh[c])) * su[c];
                }
            } else {
                for (int64_t c = tid; c < E; c += QWEN4_MTP_COMB_THREADS) {
                    d[c] = (x[c] * scale) * ggml_cuda_cast<float>(wh[c]);
                }
            }
        }
        __syncthreads();
    }
}

static bool qwen4_mtp_comb_wtype_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

bool ggml_cuda_qwen4_mtp_comb_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_QWEN4_MTP_COMB || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * token   = op->src[0];
    const ggml_tensor * hidden  = op->src[1];
    const ggml_tensor * w_enorm = op->src[2];
    const ggml_tensor * w_hnorm = op->src[3];
    const ggml_tensor * su_eh   = op->src[4];
    if (token == nullptr || hidden == nullptr || w_enorm == nullptr || w_hnorm == nullptr) {
        return false;
    }
    if (token->type != GGML_TYPE_F32 || hidden->type != GGML_TYPE_F32 ||
        !qwen4_mtp_comb_wtype_ok(w_enorm->type) || !qwen4_mtp_comb_wtype_ok(w_hnorm->type)) {
        return false;
    }
    if (!ggml_is_contiguous(token) || !ggml_is_contiguous(hidden) ||
        !ggml_is_contiguous(w_enorm) || !ggml_is_contiguous(w_hnorm) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t E  = token->ne[0];
    const int64_t W  = token->ne[1];
    const int32_t hc = ggml_get_op_params_i32(op, 1);
    if (E <= 0 || W <= 0 || hc <= 0 || hc > 16 || token->ne[2] != 1 || token->ne[3] != 1) {
        return false;
    }
    if (op->ne[0] != 2 * E || op->ne[1] != hc || op->ne[2] != W || op->ne[3] != 1) {
        return false;
    }
    if (ggml_nelements(hidden) != E * hc * W) {
        return false;
    }
    if (w_enorm->ne[0] != E || ggml_nelements(w_enorm) != E) {
        return false;
    }
    if (w_hnorm->ne[0] != E || !(ggml_nelements(w_hnorm) == E || (w_hnorm->ne[1] == hc && ggml_nelements(w_hnorm) == E * hc))) {
        return false;
    }
    if (su_eh != nullptr) {
        if (su_eh->type != GGML_TYPE_F32 || !ggml_is_contiguous(su_eh) || su_eh->ne[0] != 2 * E ||
            !(ggml_nelements(su_eh) == 2 * E || (su_eh->ne[1] == hc && ggml_nelements(su_eh) == 2 * E * hc))) {
            return false;
        }
    }
    return true;
}

template <typename W_E_T, typename W_H_T>
static void dispatch_qwen4_mtp_comb_typed(
        const ggml_tensor * token,
        const ggml_tensor * hidden,
        const ggml_tensor * w_enorm,
        const ggml_tensor * w_hnorm,
        const ggml_tensor * su_eh,
        ggml_tensor       * dst,
        float               eps,
        int                 hc,
        cudaStream_t        stream) {
    const int64_t E = token->ne[0];
    const int64_t W = token->ne[1];
    const bool hnorm_has_hc = w_hnorm->ne[1] == hc && ggml_nelements(w_hnorm) == E * hc;
    const bool su_has_hc    = su_eh != nullptr && su_eh->ne[1] == hc && ggml_nelements(su_eh) == 2 * E * hc;
    const dim3 grid((unsigned int) std::min<int64_t>(W, 65535), (unsigned int) (1 + hc), 1);

    k_qwen4_mtp_comb_kernel<W_E_T, W_H_T><<<grid, QWEN4_MTP_COMB_THREADS, 0, stream>>>(
        (const float *) token->data,
        (const float *) hidden->data,
        (const W_E_T *) w_enorm->data,
        (const W_H_T *) w_hnorm->data,
        su_eh ? (const float *) su_eh->data : nullptr,
        (float *)       dst->data,
        E, W, hc, eps, hnorm_has_hc, su_has_hc);
}

template <typename W_E_T>
static void dispatch_qwen4_mtp_comb_we(
        const ggml_tensor * token,
        const ggml_tensor * hidden,
        const ggml_tensor * w_enorm,
        const ggml_tensor * w_hnorm,
        const ggml_tensor * su_eh,
        ggml_tensor       * dst,
        float               eps,
        int                 hc,
        cudaStream_t        stream) {
    switch (w_hnorm->type) {
        case GGML_TYPE_F32:  dispatch_qwen4_mtp_comb_typed<W_E_T, float>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        case GGML_TYPE_F16:  dispatch_qwen4_mtp_comb_typed<W_E_T, half>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        case GGML_TYPE_BF16: dispatch_qwen4_mtp_comb_typed<W_E_T, nv_bfloat16>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        default: GGML_ABORT("unsupported w_hnorm type");
    }
}

void ggml_cuda_qwen4_mtp_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qwen4_mtp_comb_supported(dst));
    const ggml_tensor * token   = dst->src[0];
    const ggml_tensor * hidden  = dst->src[1];
    const ggml_tensor * w_enorm = dst->src[2];
    const ggml_tensor * w_hnorm = dst->src[3];
    const ggml_tensor * su_eh   = dst->src[4];

    float eps = 0.0f;
    std::memcpy(&eps, dst->op_params, sizeof(float));
    const int hc = ggml_get_op_params_i32(dst, 1);

    cudaStream_t stream = ctx.stream();
    switch (w_enorm->type) {
        case GGML_TYPE_F32:  dispatch_qwen4_mtp_comb_we<float>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        case GGML_TYPE_F16:  dispatch_qwen4_mtp_comb_we<half>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        case GGML_TYPE_BF16: dispatch_qwen4_mtp_comb_we<nv_bfloat16>(token, hidden, w_enorm, w_hnorm, su_eh, dst, eps, hc, stream); break;
        default: GGML_ABORT("unsupported w_enorm type");
    }
}
