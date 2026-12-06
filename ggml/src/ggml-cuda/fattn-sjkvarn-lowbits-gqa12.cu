// GQA-12 low-bit SJ-KVaRN kernel instantiations (BC-238, env GGML_SJKVARN_GQA12=1, default OFF).
// Kept in a separate translation unit so the existing low-bit TU does not gain extra instantiations.

#include "fattn-sjkvarn-lowbits-stream.cuh"
#include "sjkvarn-seal.cuh"

#include <cstdlib>
#include <cstring>

bool ggml_cuda_sj_kvarn_gqa12_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_SJKVARN_GQA12");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

// Tile kernel (ncols1 = 16, ncols2 = 4) for GQA-12 low-bit prefill (n_q >= 16):
// 12 heads divide evenly into 3 z-tiles of 4 columns (0 idle columns, 25% fewer KV reads than 8x8).
template <int bits_k, int bits_v, bool rot>
static void ggml_cuda_lowbits_gqa12_tile16x4_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int DKQ = 256;
    constexpr int DV = 256;
    constexpr int ncols1 = 16;
    constexpr int ncols2 = 4;
    constexpr int ncols = ncols1 * ncols2;
    constexpr ggml_type type_K = GGML_TYPE_I8;
    constexpr ggml_type type_V = GGML_TYPE_I8;
    constexpr bool V_is_K_view = false;

    const ggml_tensor * KQV = dst;
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    GGML_ASSERT(dst->src[5] != nullptr && dst->src[6] != nullptr);
    GGML_ASSERT(ggml_get_op_params_i32(KQV, 5) == (((bits_k & 7) << 8) | bits_v));
    GGML_ASSERT(rot == ggml_cuda_fattn_sj_kvarn_rot(dst));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    GGML_ASSERT(logit_softcap == 0.0f);

    const int  nthreads       = ggml_cuda_fattn_mma_get_nthreads      (DKQ, DV, ncols, cc);
    const int  nbatch_fa      = ggml_cuda_fattn_mma_get_nbatch_fa     (DKQ, DV, ncols, cc);
    const int  nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols, cc);
    const int  nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols, cc);
    const int  nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols, cc);
    const bool Q_in_reg       = ggml_cuda_fattn_mma_get_Q_in_reg      (DKQ, DV, ncols, cc);

    const int cols_per_warp  = std::min(ncols, get_cols_per_warp(cc));
    const int warp_size_host = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps         = nthreads / warp_size_host;

    const int stride_tile_K = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_K2, cc);
    const int stride_tile_V = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_V2, cc);
    const size_t nbytes_shared_KV      = nbatch_fa * std::max(stride_tile_K, stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_Q       = ncols * (DKQ/2 + 4) * sizeof(half2);
    const size_t nbytes_shared_mask    = ncols1 * (nbatch_fa/2 + 4) * sizeof(half2);
    const size_t nbytes_shared_combine = nwarps * cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t nbytes_shared_total   = std::max(nbytes_shared_combine, Q_in_reg ?
        std::max(nbytes_shared_Q, nbytes_shared_KV + nbytes_shared_mask) :
                 nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask);

#if defined(GGML_USE_HIP)
    using fattn_kernel_ptr_t = const void *;
#else
    using fattn_kernel_ptr_t = fattn_kernel_t;
#endif
    fattn_kernel_t fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, V_is_K_view, false, type_K, type_V, bits_k, bits_v, rot>;
#if !defined(GGML_USE_MUSA)
    static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!shared_memory_limit_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total));
        shared_memory_limit_raised[id] = true;
    }
#endif
    launch_fattn<DV, ncols1, ncols2>(ctx, dst, fattn_kernel, nwarps, nbytes_shared_total, nbatch_fa,
        false, false, true, false, warp_size_host);
}

template <int bits_k, int bits_v>
static void ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool rot) {
    if (rot) {
        ggml_cuda_sj_kvarn_lowbits_width<bits_k, bits_v, true, 2>(ctx, dst);
    } else {
        ggml_cuda_sj_kvarn_lowbits_width<bits_k, bits_v, false, 2>(ctx, dst);
    }
}

void ggml_cuda_sj_kvarn_lowbits_gqa12_width(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int bits_k, const int bits_v, const bool rot) {
    switch ((bits_k << 8) | bits_v) {
        case (4 << 8) | 3:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<4,     3>(ctx, dst, rot); break;
        case (3 << 8) | 3:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<3,     3>(ctx, dst, rot); break;
        case (4 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<4,     2>(ctx, dst, rot); break;
        case (2 << 8) | 4:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<2,     4>(ctx, dst, rot); break;
        case (3 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<3,     2>(ctx, dst, rot); break;
        case (2 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<2,     2>(ctx, dst, rot); break;
        case ((3 | 8) << 8) | 3: ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<3 | 8, 3>(ctx, dst, rot); break;
        case ((3 | 8) << 8) | 2: ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<3 | 8, 2>(ctx, dst, rot); break;
        case ((2 | 8) << 8) | 2: ggml_cuda_sj_kvarn_lowbits_gqa12_width_pair<2 | 8, 2>(ctx, dst, rot); break;
        default: GGML_ABORT("Unsupported SJ-KVaRN GQA-12 width pair (%d/%d)", bits_k, bits_v);
    }
}

template <int bits_k, int bits_v>
static void ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool rot) {
    if (rot) {
        ggml_cuda_lowbits_gqa12_tile16x4_case<bits_k, bits_v, true>(ctx, dst);
    } else {
        ggml_cuda_lowbits_gqa12_tile16x4_case<bits_k, bits_v, false>(ctx, dst);
    }
}

void ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int bits_k, const int bits_v, const bool rot) {
    switch ((bits_k << 8) | bits_v) {
        case (4 << 8) | 3:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<4,     3>(ctx, dst, rot); break;
        case (3 << 8) | 3:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<3,     3>(ctx, dst, rot); break;
        case (4 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<4,     2>(ctx, dst, rot); break;
        case (2 << 8) | 4:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<2,     4>(ctx, dst, rot); break;
        case (3 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<3,     2>(ctx, dst, rot); break;
        case (2 << 8) | 2:       ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<2,     2>(ctx, dst, rot); break;
        case ((3 | 8) << 8) | 3: ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<3 | 8, 3>(ctx, dst, rot); break;
        case ((3 | 8) << 8) | 2: ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<3 | 8, 2>(ctx, dst, rot); break;
        case ((2 | 8) << 8) | 2: ggml_cuda_sj_kvarn_lowbits_gqa12_tile16x4_pair<2 | 8, 2>(ctx, dst, rot); break;
        default: GGML_ABORT("Unsupported SJ-KVaRN GQA-12 tile pair (%d/%d)", bits_k, bits_v);
    }
}
