#include "gdn-record.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdint>

static __device__ __forceinline__ void gdn_rec_copy_128(
        float * __restrict__ dst, const float * __restrict__ src, const int lane) {
    const uintptr_t bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((bits & 15u) == 0u) {
        reinterpret_cast<float4 *>(dst)[lane] = reinterpret_cast<const float4 *>(src)[lane];
    } else if ((bits & 7u) == 0u) {
        const float2 a = reinterpret_cast<const float2 *>(src)[lane];
        const float2 b = reinterpret_cast<const float2 *>(src)[lane + 32];
        reinterpret_cast<float2 *>(dst)[lane]      = a;
        reinterpret_cast<float2 *>(dst)[lane + 32] = b;
    } else {
        const float v0 = src[lane];
        const float v1 = src[lane + 32];
        const float v2 = src[lane + 64];
        const float v3 = src[lane + 96];
        dst[lane]      = v0;
        dst[lane + 32] = v1;
        dst[lane + 64] = v2;
        dst[lane + 96] = v3;
    }
}

static __device__ __forceinline__ void gdn_rec_fill_128(
        float * __restrict__ dst, const float val, const int lane) {
    const uintptr_t bits = reinterpret_cast<uintptr_t>(dst);
    if ((bits & 15u) == 0u) {
        reinterpret_cast<float4 *>(dst)[lane] = make_float4(val, val, val, val);
    } else if ((bits & 7u) == 0u) {
        const float2 v2 = make_float2(val, val);
        reinterpret_cast<float2 *>(dst)[lane]      = v2;
        reinterpret_cast<float2 *>(dst)[lane + 32] = v2;
    } else {
        dst[lane]      = val;
        dst[lane + 32] = val;
        dst[lane + 64] = val;
        dst[lane + 96] = val;
    }
}

// Fast path for S_v == 128 on 32-lane warps: one block per (head, written slot, seq).
// Warp 0 writes k (and compact scalar g/beta); warp 1 writes v; warp 2 writes g (mode 1 or KDA);
// warp 3 writes beta (mode 1). Alignment-checked 128/64/32-bit coalesced vector ops handle
// both emit_mode 1 (stride 512 floats) and emit_mode 2 (stride 258 or 385 floats).
template <int emit_mode_t, bool KDA>
__global__ void __launch_bounds__(32 * (emit_mode_t == 1 ? 4 : (KDA ? 3 : 2)), 4)
gdn_record_128_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__ dst_base,
        const int32_t * __restrict__ dst_rows,
        int64_t t0,
        int64_t slot0,
        int64_t sk1,
        int64_t sk2,
        int64_t sk3,
        int64_t sv1,
        int64_t sv2,
        int64_t sv3,
        int64_t sb1,
        int64_t sb2,
        int64_t sb3,
        const uint3 nek1_magic,
        const uint3 rq3_magic,
        int ingr_w,
        int64_t dst_slot_stride,
        int64_t dst_seq_stride) {
    constexpr int S_v = 128;

    const uint32_t h    = blockIdx.x;
    const int64_t  s_ix = blockIdx.y;
    const uint32_t seq  = blockIdx.z;
    const int      lane = threadIdx.x;
    const int      warp = threadIdx.y;

    const int64_t  t    = t0 + s_ix;
    const int64_t  slot = slot0 + s_ix;
    const uint32_t ik1  = fastmodulo(h, nek1_magic);
    const uint32_t ik3  = fastdiv(seq, rq3_magic);

    ggml_cuda_pdl_sync();

    const int64_t seq_row = dst_rows != nullptr ? (int64_t) dst_rows[seq] : (int64_t) seq;
    float * ingr_slot = dst_base + seq_row * dst_seq_stride + slot * dst_slot_stride + (int64_t) h * (int64_t) ingr_w;

    if (warp == 0) {
        const float * k_t = k + (int64_t) ik3 * sk3 + t * sk2 + (int64_t) ik1 * sk1;
        gdn_rec_copy_128(ingr_slot, k_t, lane);
        if constexpr (emit_mode_t != 1) {
            if (lane == 0) {
                const int64_t gb_off = (int64_t) seq * sb3 + t * sb2 + (int64_t) h * sb1;
                if constexpr (KDA) {
                    ingr_slot[3 * S_v] = beta[gb_off];
                } else {
                    const float g_val = g[gb_off];
                    const float b_val = beta[gb_off];
                    float * gb_dst = ingr_slot + 2 * S_v;
                    if ((reinterpret_cast<uintptr_t>(gb_dst) & 7u) == 0u) {
                        *reinterpret_cast<float2 *>(gb_dst) = make_float2(g_val, b_val);
                    } else {
                        gb_dst[0] = g_val;
                        gb_dst[1] = b_val;
                    }
                }
            }
        }
    } else if (warp == 1) {
        const float * v_t = v + (int64_t) seq * sv3 + t * sv2 + (int64_t) h * sv1;
        gdn_rec_copy_128(ingr_slot + S_v, v_t, lane);
    } else if constexpr (emit_mode_t == 1 || KDA) {
        if (warp == 2) {
            const int64_t gb_off = (int64_t) seq * sb3 + t * sb2 + (int64_t) h * sb1;
            if constexpr (KDA) {
                const float * g_t = g + gb_off * S_v;
                gdn_rec_copy_128(ingr_slot + 2 * S_v, g_t, lane);
            } else {
                gdn_rec_fill_128(ingr_slot + 2 * S_v, g[gb_off], lane);
            }
        } else if constexpr (emit_mode_t == 1) {
            const int64_t gb_off = (int64_t) seq * sb3 + t * sb2 + (int64_t) h * sb1;
            gdn_rec_fill_128(ingr_slot + 3 * S_v, beta[gb_off], lane);
        }
    }
}

// Generic fallback for S_v != 128 or non-32-lane devices.
__global__ void __launch_bounds__(128, 4)
gdn_record_generic_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__ dst_base,
        const int32_t * __restrict__ dst_rows,
        int64_t S_v,
        int64_t t0,
        int64_t slot0,
        int64_t sk1,
        int64_t sk2,
        int64_t sk3,
        int64_t sv1,
        int64_t sv2,
        int64_t sv3,
        int64_t sb1,
        int64_t sb2,
        int64_t sb3,
        const uint3 nek1_magic,
        const uint3 rq3_magic,
        int emit_mode,
        bool kda,
        int ingr_w,
        int64_t dst_slot_stride,
        int64_t dst_seq_stride) {
    const uint32_t h    = blockIdx.x;
    const int64_t  s_ix = blockIdx.y;
    const uint32_t seq  = blockIdx.z;

    const int64_t  t    = t0 + s_ix;
    const int64_t  slot = slot0 + s_ix;
    const uint32_t ik1  = fastmodulo(h, nek1_magic);
    const uint32_t ik3  = fastdiv(seq, rq3_magic);

    ggml_cuda_pdl_sync();

    const float * k_t    = k + (int64_t) ik3 * sk3 + t * sk2 + (int64_t) ik1 * sk1;
    const float * v_t    = v + (int64_t) seq * sv3 + t * sv2 + (int64_t) h * sv1;
    const int64_t gb_off = (int64_t) seq * sb3 + t * sb2 + (int64_t) h * sb1;
    const float * g_t    = g + gb_off * (kda ? S_v : 1);
    const float   b_val  = beta[gb_off];
    const float   g_val  = kda ? 0.0f : *g_t;

    const int64_t seq_row = dst_rows != nullptr ? (int64_t) dst_rows[seq] : (int64_t) seq;
    float * ingr_slot = dst_base + seq_row * dst_seq_stride + slot * dst_slot_stride + (int64_t) h * (int64_t) ingr_w;

    const bool compact = (emit_mode != 1);
    for (int64_t i = threadIdx.x; i < S_v; i += blockDim.x) {
        ingr_slot[i]       = k_t[i];
        ingr_slot[S_v + i] = v_t[i];
        if (kda) {
            ingr_slot[2 * S_v + i] = g_t[i];
        } else if (!compact) {
            ingr_slot[2 * S_v + i] = g_val;
        }
        if (!compact) {
            ingr_slot[3 * S_v + i] = b_val;
        }
    }
    if (compact && threadIdx.x == 0) {
        if (!kda) {
            ingr_slot[2 * S_v] = g_val;
        }
        ingr_slot[2 * S_v + (kda ? S_v : 1)] = b_val;
    }
}

void ggml_cuda_gdn_record_to(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         gdn,
        float *                     ingr_dst,
        int64_t                     row_stride,
        const int32_t *             dst_rows,
        cudaStream_t                stream) {
    GGML_ASSERT(gdn != nullptr && gdn->op == GGML_OP_GATED_DELTA_NET);

    const int K         = ggml_get_op_params_i32(gdn, 0);
    const int emit_mode = ggml_get_op_params_i32(gdn, 1);
    if (emit_mode == 0 || K <= 0) {
        return;
    }
    GGML_ASSERT(emit_mode == 1 || emit_mode == 2);

    const ggml_tensor * src_k    = gdn->src[1];
    const ggml_tensor * src_v    = gdn->src[2];
    const ggml_tensor * src_g    = gdn->src[3];
    const ggml_tensor * src_beta = gdn->src[4];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t n_write  = std::min<int64_t>(n_tokens, (int64_t) K);
    if (n_write <= 0 || H <= 0 || n_seqs <= 0 || S_v <= 0) {
        return;
    }

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(src_k->type == GGML_TYPE_F32 && src_v->type == GGML_TYPE_F32 &&
                src_g->type == GGML_TYPE_F32 && src_beta->type == GGML_TYPE_F32);
    GGML_ASSERT(src_k->ne[0] == S_v && src_k->ne[1] > 0);
    GGML_ASSERT(src_k->ne[3] > 0 && n_seqs >= src_k->ne[3] && n_seqs % src_k->ne[3] == 0);
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(n_write <= 65535 && n_seqs <= 65535);

    const int64_t nek1 = src_k->ne[1];
    const int64_t rq3  = n_seqs / src_k->ne[3];
    const int64_t t0    = n_tokens - n_write;
    const int64_t slot0 = (int64_t) K - n_write;

    const int64_t sk1 = (int64_t) (src_k->nb[1] / sizeof(float));
    const int64_t sk2 = (int64_t) (src_k->nb[2] / sizeof(float));
    const int64_t sk3 = (int64_t) (src_k->nb[3] / sizeof(float));
    const int64_t sv1 = (int64_t) (src_v->nb[1] / sizeof(float));
    const int64_t sv2 = (int64_t) (src_v->nb[2] / sizeof(float));
    const int64_t sv3 = (int64_t) (src_v->nb[3] / sizeof(float));
    const int64_t sb1 = (int64_t) (src_beta->nb[1] / sizeof(float));
    const int64_t sb2 = (int64_t) (src_beta->nb[2] / sizeof(float));
    const int64_t sb3 = (int64_t) (src_beta->nb[3] / sizeof(float));

    const int ingr_w = (int) ggml_gated_delta_net_ingr_width(S_v, src_g->ne[0], emit_mode);

    float * dst_base        = nullptr;
    int64_t dst_slot_stride = 0;
    int64_t dst_seq_stride  = 0;
    if (ingr_dst != nullptr) {
        dst_base        = ingr_dst;
        dst_slot_stride = (int64_t) ingr_w * H;
        dst_seq_stride  = row_stride > 0 ? row_stride : (int64_t) K * ingr_w * H;
    } else {
        GGML_ASSERT(gdn->data != nullptr && dst_rows == nullptr);
        dst_base        = (float *) gdn->data + S_v * H * n_tokens * n_seqs;
        dst_slot_stride = (int64_t) ingr_w * H * n_seqs;
        dst_seq_stride  = (int64_t) ingr_w * H;
    }

    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const uint3 nek1_magic = init_fastdiv_values(nek1);
    const uint3 rq3_magic  = init_fastdiv_values(rq3);
    const dim3  grid_dims((unsigned int) H, (unsigned int) n_write, (unsigned int) n_seqs);

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (S_v == 128 && warp_size == 32) {
#define GDN_REC_LAUNCH(EMIT_, KDA_) \
        do { \
            constexpr int nwarps = ((EMIT_) == 1) ? 4 : ((KDA_) ? 3 : 2); \
            const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(32, nwarps, 1), 0, stream); \
            ggml_cuda_kernel_launch(gdn_record_128_kernel<EMIT_, KDA_>, lp, \
                k_d, v_d, g_d, b_d, dst_base, dst_rows, t0, slot0, \
                sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, \
                nek1_magic, rq3_magic, ingr_w, dst_slot_stride, dst_seq_stride); \
        } while (0)
        if (emit_mode == 1) {
            if (kda) { GDN_REC_LAUNCH(1, true); } else { GDN_REC_LAUNCH(1, false); }
        } else {
            if (kda) { GDN_REC_LAUNCH(2, true); } else { GDN_REC_LAUNCH(2, false); }
        }
#undef GDN_REC_LAUNCH
        return;
    }

    const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(128, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(gdn_record_generic_kernel, lp,
        k_d, v_d, g_d, b_d, dst_base, dst_rows, S_v, t0, slot0,
        sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
        nek1_magic, rq3_magic, emit_mode, kda, ingr_w, dst_slot_stride, dst_seq_stride);
}

void ggml_cuda_gdn_record(ggml_backend_cuda_context & ctx, const ggml_tensor * gdn, cudaStream_t stream) {
    if (gdn == nullptr) {
        return;
    }
    // Read-only lookup: ggml_cuda_op_gated_delta_net_impl owns `e.used`, and record may run before,
    // after, or beside the recurrence op.
    float * ingr_dst = nullptr;
    for (const auto & e : ctx.gdn_replay_directs) {
        if (e.gdn == gdn) {
            ingr_dst = e.ingr_dst;
            break;
        }
    }
    ggml_cuda_gdn_record_to(ctx, gdn, ingr_dst, 0, nullptr, stream);
}

bool ggml_backend_cuda_gdn_record(
        ggml_backend_t      backend,
        const ggml_tensor * gdn,
        float *             ingr_dst,
        int64_t             row_stride,
        const int32_t *     dst_rows) {
    if (backend == nullptr || gdn == nullptr || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (ingr_dst == nullptr && dst_rows == nullptr && row_stride == 0) {
        ggml_cuda_gdn_record(*cuda_ctx, gdn, cuda_ctx->stream());
    } else {
        ggml_cuda_gdn_record_to(*cuda_ctx, gdn, ingr_dst, row_stride, dst_rows, cuda_ctx->stream());
    }
    return true;
}
