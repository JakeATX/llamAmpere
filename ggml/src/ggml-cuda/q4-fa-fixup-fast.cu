// [Q4_FA_FIXUP_FAST] Shared-metadata, empty-split-skipping uniform Stream-K fixup for D = 256 (!compact_q5g6).
//
// In stock flash_attn_stream_k_fixup_uniform (fattn-common.cuh), all 256 threads in a block serially loop
// over all blocks_per_tile Stream-K splits, issuing 256x redundant block-uniform dst_fixup loads and
// expf() calls, and reading dst_fixup_data even for empty Stream-K splits (fattn-mma-f16 writes
// KQ_max = -FLT_MAX/2 and KQ_rowsum = 0.0f with VKQ_C = 0.0f for splits that execute no KV tiles).
//
// Here:
//   1. Threads tid < bpt preload all bpt float2 metadata entries in parallel into shared memory.
//   2. Thread 0 computes the sequential max_val / scale_val / scale_add recurrence, skips empty
//      splits (tmp.y == 0 && tmp.x <= -FLT_MAX * 0.25f) when scale_val == 1.0f, and compacts only
//      active splits into shared memory. (Under normal finite inputs this matches stock bitwise;
//      empty splits with NaN in dst_add or -0.0f dst_val are not expected from fattn-mma-f16.)
//   3. All 256 threads execute only the active splits' FMA updates with zero expf() and zero empty-split loads.
//
// Switch: GGML_CUDA_Q4_FA_FIXUP_FAST=0|1|2 (default 0).

#include "q4-fa-fixup-fast.cuh"
#include "q4-qsa-gate-fuse.cuh"
#include "q4-s128-prep.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

int ggml_cuda_q4_fa_fixup_fast_mode() {
    static const int m = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_FA_FIXUP_FAST");
        if (!e || !*e || std::strcmp(e, "0") == 0 ||
                std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
                std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) {
            return 0;
        }
        return std::strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4_fa_fixup_uniform_256_try(
        float *, const float2 *, int, int, int, int, int, int, int, int, int,
        uint3, uint3, uint3, float *, cudaStream_t) {
    return false;
}

void ggml_cuda_q4_fa_fixup_cmp_u32(
        const void *, const void *, size_t, int, cudaStream_t) {
}

bool ggml_cuda_q4_qsa_gate_fuse_fixup_uniform_256_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const float2 *,
        int, int, int, int, int, int, int, int, int, uint3, uint3, uint3, const float *, const float *) {
    return false;
}

#else

namespace q4_fafix {

static constexpr int   MAX_BPT               = 256;
static constexpr float SOFTMAX_FTZ_THRESHOLD = -20.0f;

template <int ROT_MODE = 0, bool GATE_FUSE = false, bool EMIT_S128 = false>
static __global__ void __launch_bounds__(256, 2) k_q4_fa_fixup_uniform_256(
        float        * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int                   ne01,
        const int                   ne02,
        const int                   nblocks_stream_k,
        const int                   gqa_ratio,
        const int                   blocks_per_tile,
        const int                   ncols1,
        const int                   ncols2,
        const uint3                 fd_iter_j_z_ne12,
        const uint3                 fd_iter_j_z,
        const uint3                 fd_iter_j,
        float        * __restrict__ lse,
        float        * __restrict__ gate_dst,
        const float  * __restrict__ q_full,
        int8_t       * __restrict__ Xq,
        float        * __restrict__ Xs) {
    const int j        = (int) blockIdx.y;
    const int c        = (int) blockIdx.z;
    const int jc       = j * ncols2 + c;
    const int ncols    = ncols1 * ncols2;
    const int tile_idx = (int) blockIdx.x;
    const int tid      = (int) threadIdx.x;

    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV * gqa_ratio + zt_gqa * ncols2;
    if (jt * ncols1 + j >= ne01 || zt_gqa * ncols2 + c >= gqa_ratio) {
        return;
    }

    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    __shared__ float2 s_meta[MAX_BPT];
    __shared__ int    s_bidx[MAX_BPT];
    __shared__ float  s_sv[MAX_BPT];
    __shared__ float  s_sa[MAX_BPT];
    __shared__ int    s_n_act;
    __shared__ int    s_zero_init;
    __shared__ float  s_rowsum;

    // Parallel preload of all previous blocks' metadata (b_first .. b_last - 1) and b_last metadata.
    if (tid < blocks_per_tile - 1) {
        s_meta[tid] = __ldg(&dst_fixup[(nblocks_stream_k + b_first + tid) * ncols + jc]);
    } else if (tid == blocks_per_tile - 1) {
        s_meta[tid] = __ldg(&dst_fixup[b_last * ncols + jc]);
    }
    __syncthreads();

    if (tid == 0) {
        const float2 m_last = s_meta[blocks_per_tile - 1];
        float max_val = m_last.x;
        float rowsum  = m_last.y;
        int   n_act   = 0;
        int   zero_init = 0;

        for (int k = blocks_per_tile - 2; k >= 0; --k) {
            const float2 tmp = s_meta[k];
            const float max_val_new = fmaxf(max_val, tmp.x);
            const float diff_val    = max_val - max_val_new;
            const float diff_add    = tmp.x   - max_val_new;
            const float scale_val   = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
            const float scale_add   = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

            rowsum  = scale_val * rowsum + scale_add * tmp.y;
            max_val = max_val_new;

            // Empty Stream-K split (fattn-mma-f16 initializes KQ_max = -FLT_MAX/2, KQ_rowsum = 0, VKQ_C = 0):
            //   - When scale_val == 1.0f (either max_val > tmp.x so scale_add == 0, or both are -FLT_MAX/2 so
            //     dst_add == 0 and scale_add*0 == 0): dst_val is unchanged -> skip global dst_fixup_data load.
            //   - When scale_val == 0.0f && scale_add == 0.0f (e.g. -Inf empty split): dst_val becomes 0.0f.
            const bool is_empty_split = (tmp.y == 0.0f) && (tmp.x <= (-FLT_MAX * 0.25f));
            if (is_empty_split) {
                if (scale_val == 1.0f) {
                    continue;
                }
                if (scale_val == 0.0f && scale_add == 0.0f) {
                    n_act     = 0;
                    zero_init = 1;
                    continue;
                }
            }
            s_bidx[n_act] = b_first + k;
            s_sv[n_act]   = scale_val;
            s_sa[n_act]   = scale_add;
            ++n_act;
        }
        s_n_act     = n_act;
        s_zero_init = zero_init;
        s_rowsum    = rowsum;
        if (lse != nullptr) {
            const int row = (sequence * ne01 + jt * ncols1 + j) * ne02 + zt_Q + c;
            lse[row] = rowsum > 0.0f ? max_val + logf(rowsum) : -INFINITY;
        }
    }
    __syncthreads();

    constexpr int D = 256;
    const int64_t row_idx = ((int64_t) sequence * ne01 + (int64_t) (jt * ncols1 + j)) * ne02 + (zt_Q + c);
    float * dst_row = dst + row_idx * D + tid;

    float dst_val = s_zero_init ? (0.0f * (*dst_row)) : *dst_row;
    const int n_act = s_n_act;
    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k * (2 * 2 * ncols);

    for (int a = 0; a < n_act; ++a) {
        const int   bidx    = s_bidx[a];
        const float dst_add = dst_fixup_data[bidx * ncols * D + jc * D + tid];
        dst_val = s_sv[a] * dst_val + s_sa[a] * dst_add;
    }

    __shared__ typename std::conditional<
        (ROT_MODE != 0 || EMIT_S128), float4, char>::type s_buf_raw[(ROT_MODE != 0 || EMIT_S128) ? 64 : 1];
    float * s_buf = reinterpret_cast<float *>(s_buf_raw);

    q4_fa_epilogue_write<ROT_MODE, GATE_FUSE, EMIT_S128>(
        dst_val / s_rowsum, tid, row_idx, ne02,
        dst_row, gate_dst, q_full, Xq, Xs, s_buf);
}

template <int ROT_MODE, bool GATE_FUSE, bool EMIT_S128>
static void launch_fixup_uniform_256(
        const dim3     grid,
        cudaStream_t   stream,
        float        * dst,
        const float2 * dst_fixup,
        int            ne01,
        int            ne02,
        int            nblocks_stream_k,
        int            gqa_ratio,
        int            blocks_per_tile,
        int            ncols1,
        int            ncols2,
        uint3          fd0,
        uint3          fd1,
        uint3          fd2,
        float        * lse,
        float        * gate_dst,
        const float  * q_full,
        int8_t       * Xq,
        float        * Xs) {
    k_q4_fa_fixup_uniform_256<ROT_MODE, GATE_FUSE, EMIT_S128><<<grid, 256, 0, stream>>>(
        dst, dst_fixup, ne01, ne02, nblocks_stream_k, gqa_ratio, blocks_per_tile, ncols1, ncols2,
        fd0, fd1, fd2, lse, gate_dst, q_full, Xq, Xs);
}

} // namespace q4_fafix

bool ggml_cuda_q4_fa_fixup_uniform_256_try(
        float        * dst,
        const float2 * dst_fixup,
        int            ne01,
        int            ne02,
        int            ne12,
        int            nblocks_stream_k,
        int            gqa_ratio,
        int            blocks_per_tile,
        int            ntiles_dst,
        int            ncols1,
        int            ncols2,
        uint3          fd_iter_j_z_ne12,
        uint3          fd_iter_j_z,
        uint3          fd_iter_j,
        float        * lse,
        cudaStream_t   stream) {
    GGML_UNUSED(ne12);
    const int mode = ggml_cuda_q4_fa_fixup_fast_mode();
    if (mode == 0 || blocks_per_tile < 2 || blocks_per_tile > q4_fafix::MAX_BPT ||
            ntiles_dst <= 0 || ncols1 <= 0 || ncols2 <= 0) {
        return false;
    }
    const dim3 blocks_num_combine((unsigned) ntiles_dst, (unsigned) ncols1, (unsigned) ncols2);
    q4_fafix::launch_fixup_uniform_256<0, false, false>(
        blocks_num_combine, stream,
        dst, dst_fixup, ne01, ne02, nblocks_stream_k, gqa_ratio, blocks_per_tile, ncols1, ncols2,
        fd_iter_j_z_ne12, fd_iter_j_z, fd_iter_j, lse, nullptr, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_WARN("ggml_cuda_q4_fa_fixup_uniform_256_try: [Q4_FA_FIXUP_FAST] engaged (mode=%d, ntiles=%d, bpt=%d, ncols=%dx%d)\n",
                mode, ntiles_dst, blocks_per_tile, ncols1, ncols2);
    }
    return true;
}

void ggml_cuda_q4_fa_fixup_cmp_u32(
        const void * got,
        const void * ref,
        size_t       n_u32,
        int          tag,
        cudaStream_t stream) {
    ggml_cuda_q4_aop_cmp_u32(got, ref, n_u32, tag, GGML_CUDA_Q4_CMP_FA_FIXUP_FAST, stream);
}

bool ggml_cuda_q4_qsa_gate_fuse_fixup_uniform_256_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * KQV,
        const ggml_tensor         * Q,
        const float2              * dst_fixup,
        int                         ne01,
        int                         ne02,
        int                         ne12,
        int                         nblocks_stream_k,
        int                         gqa_ratio,
        int                         blocks_per_tile,
        int                         ntiles_dst,
        int                         ncols1,
        int                         ncols2,
        uint3                       fd_iter_j_z_ne12,
        uint3                       fd_iter_j_z,
        uint3                       fd_iter_j,
        const float               * lse_ptr,
        const float               * ref_fa_ptr) {
    GGML_UNUSED(ne12);
    if (blocks_per_tile < 2 || blocks_per_tile > q4_fafix::MAX_BPT ||
            ntiles_dst <= 0 || ncols1 <= 0 || ncols2 <= 0) {
        return false;
    }
    if (ggml_cuda_q4_fa_fixup_fast_explicit_off() || ggml_cuda_q4_fa_fixup_fast_mode() == 2) {
        return false;
    }
    ggml_cuda_q4_qsa_gate_fuse_active info;
    if (!ggml_cuda_q4_qsa_gate_fuse_query_fa(KQV, Q, lse_ptr, info)) {
        return false;
    }

    ggml_cuda_q4_qsa_gate_fuse_verify_state vstate(ctx.pool());
    bool emit_s128 = false;
    int8_t * q_out = nullptr;
    float  * s_out = nullptr;
    ggml_cuda_q4_qsa_gate_fuse_begin(
        ctx, info, ref_fa_ptr, /*ref_fa_already_rotated=*/false, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr);

    const dim3 blocks_num_combine((unsigned) ntiles_dst, (unsigned) ncols1, (unsigned) ncols2);
    cudaStream_t stream = ctx.stream();
    float * dst = (float *) KQV->data;

    const int rot_mode = info.apply_sj_rot ? 2 : (info.apply_wht ? 1 : 0);
    auto dispatch_emit = [&](auto rot_c) {
        constexpr int RM = decltype(rot_c)::value;
        if (emit_s128) {
            q4_fafix::launch_fixup_uniform_256<RM, true,  true >(
                blocks_num_combine, stream,
                dst, dst_fixup, ne01, ne02, nblocks_stream_k, gqa_ratio, blocks_per_tile, ncols1, ncols2,
                fd_iter_j_z_ne12, fd_iter_j_z, fd_iter_j, nullptr,
                info.gate_dst, info.q_full, q_out, s_out);
        } else {
            q4_fafix::launch_fixup_uniform_256<RM, true,  false>(
                blocks_num_combine, stream,
                dst, dst_fixup, ne01, ne02, nblocks_stream_k, gqa_ratio, blocks_per_tile, ncols1, ncols2,
                fd_iter_j_z_ne12, fd_iter_j_z, fd_iter_j, nullptr,
                info.gate_dst, info.q_full, nullptr, nullptr);
        }
    };
    if (rot_mode == 2) {
        dispatch_emit(std::integral_constant<int, 2>{});
    } else if (rot_mode == 1) {
        dispatch_emit(std::integral_constant<int, 1>{});
    } else {
        dispatch_emit(std::integral_constant<int, 0>{});
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_q4_qsa_gate_fuse_commit(
        ctx, info, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr, "fixup_uniform_256");
    return true;
}

#endif
