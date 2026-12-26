#include "common.cuh"
#include "topk-bitmap-compact.cuh"

#include <cstdlib>

bool ggml_cuda_topk_bitmap_compact_enabled() {
    static const bool enabled = ggml_cuda_topk_bitmap_compact_flag_enabled(std::getenv("GGML_CUDA_TOPK_BITMAP_COMPACT"));
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int MAX_KV_COLS>
static __global__ void __launch_bounds__(TOPK_BITMAP_THREADS) k_topk_bitmap_compact(
        const half    * __restrict__ orig_mask,
        const int32_t * __restrict__ top_k,
        int32_t       * __restrict__ indices,
        int32_t       * __restrict__ counts,
        const int                    n_kv,
        const int                    n_queries,
        const int                    n_top,
        const int                    ncols1,
        const int                    n_kv_max,
        const int                    m1,
        const int                    m3,
        const int64_t                sm1,
        const int64_t                sm3,
        const int64_t                sk1,
        const int64_t                sk3) {
    ggml_cuda_pdl_sync();

    __shared__ uint32_t s_bitmap[MAX_KV_COLS / 32];
    __shared__ int      s_warp_totals[TOPK_BITMAP_THREADS / TOPK_BITMAP_WARP];

    const int tid     = threadIdx.x;
    const int group   = blockIdx.x;
    const int seq     = blockIdx.y;
    const int n_words = (n_kv + 31) >> 5;

    for (int w = tid; w < n_words; w += TOPK_BITMAP_THREADS) {
        s_bitmap[w] = 0u;
    }
    __syncthreads();

    const int q0 = group * ncols1;
    const int m  = min(ncols1, n_queries - q0);
    for (int ql = 0; ql < m; ++ql) {
        const int q = q0 + ql;
        const half    * mask_row = orig_mask + (q % m1) * sm1 + (seq % m3) * sm3;
        const int32_t * tk_row   = top_k + (int64_t) q * sk1 + (int64_t) seq * sk3;
        for (int pos = tid; pos < n_top; pos += TOPK_BITMAP_THREADS) {
            const int32_t col = __ldg(tk_row + pos);
            if (col >= 0 && col < n_kv && isfinite(__half2float(__ldg(mask_row + col)))) {
                atomicOr(&s_bitmap[col >> 5], 1u << (col & 31));
            }
        }
    }
    __syncthreads();

    // contiguous ascending word slice per thread
    const int per_thread = (n_words + TOPK_BITMAP_THREADS - 1) / TOPK_BITMAP_THREADS;
    const int w0 = min(tid * per_thread, n_words);
    const int w1 = min(w0 + per_thread, n_words);
    int run = 0;
    for (int w = w0; w < w1; ++w) {
        run += __popc(s_bitmap[w]);
    }

    const int lane = tid % TOPK_BITMAP_WARP;
    const int warp = tid / TOPK_BITMAP_WARP;
    int incl = run;
#pragma unroll
    for (int off = 1; off < TOPK_BITMAP_WARP; off *= 2) {
        const int v = __shfl_up_sync(0xffffffffu, incl, off);
        incl += lane >= off ? v : 0;
    }
    if (lane == TOPK_BITMAP_WARP - 1) {
        s_warp_totals[warp] = incl;
    }
    __syncthreads();

    int out_pos = incl - run;
    int total   = 0;
#pragma unroll
    for (int iw = 0; iw < TOPK_BITMAP_THREADS / TOPK_BITMAP_WARP; ++iw) {
        out_pos += iw < warp ? s_warp_totals[iw] : 0;
        total   += s_warp_totals[iw];
    }

    const int64_t list_idx = (int64_t) seq * gridDim.x + group;
    int32_t * out = indices + list_idx * n_kv_max;
    for (int w = w0; w < w1 && out_pos < n_kv_max; ++w) {
        for (uint32_t word = s_bitmap[w]; word != 0 && out_pos < n_kv_max; word &= word - 1) {
            out[out_pos++] = (w << 5) + __ffs(word) - 1;
        }
    }

    const int count = min(total, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += TOPK_BITMAP_THREADS) {
        out[i] = -1;
    }
    if (tid == 0) {
        counts[list_idx] = count;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

bool ggml_cuda_topk_bitmap_compact_launch(
        const void *    orig_mask,
        const int32_t * top_k,
        int32_t *       indices,
        int32_t *       counts,
        const int32_t   n_kv,
        const int32_t   n_queries,
        const int32_t   n_seqs,
        const int32_t   n_top,
        const int32_t   ncols1,
        const int32_t   n_kv_max,
        const int32_t   m1,
        const int32_t   m3,
        const int64_t   sm1,
        const int64_t   sm3,
        const int64_t   sk1,
        const int64_t   sk3,
        cudaStream_t    stream) {
    if (!ggml_cuda_topk_bitmap_compact_eligible(n_kv, ncols1)) {
        return false;
    }

    const dim3 grid((unsigned) ((n_queries + ncols1 - 1) / ncols1), (unsigned) n_seqs, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(TOPK_BITMAP_THREADS, 1, 1), 0, stream);

    const int tier = ggml_cuda_topk_bitmap_compact_tier(n_kv);
    const auto kernel = tier == 36864 ? k_topk_bitmap_compact<36864> :
                        tier == 65536 ? k_topk_bitmap_compact<65536> :
                                        k_topk_bitmap_compact<TOPK_BITMAP_MAX_KV>;
    ggml_cuda_kernel_launch(kernel, lp,
        static_cast<const half *>(orig_mask), top_k, indices, counts,
        n_kv, n_queries, n_top, ncols1, n_kv_max, m1, m3, sm1, sm3, sk1, sk3);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
