// Deterministic, zero-scratch Ampere sm_86 radix Top-K:
//  - single-pass register-cached 256-bin (N <= 4096) and 2048-bin (N <= 32768) select
//  - L2-streaming 2048-bin select for N > 32768 (e.g. 256K QSA pools)
//  - normalizes -0.0f to +0.0f, breaks ties strictly by lowest column index,
//    emits indices in strictly ascending order c_0 < c_1 < ... < c_{k-1},
//    uses 0 bytes of global pool scratch, and exits immediately on k == ncols or uniform rows.

#include "top-k-ampere.cuh"

#include <climits>

static __device__ __forceinline__ uint32_t topk_ampere_ord_key(const float v) {
    uint32_t b = __float_as_uint(v);
    b = (b == 0x80000000u) ? 0u : b;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

template <int BLOCK>
static __device__ __forceinline__ int topk_ampere_scan_excl(const int v, int * s_warp, int * total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = lane < (BLOCK / 32) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            w += lane >= o ? y : 0;
        }
        if (lane < (BLOCK / 32)) {
            s_warp[lane] = w;
        }
    }
    __syncthreads();
    *total = s_warp[BLOCK / 32 - 1];
    const int excl = x - v + (warp > 0 ? s_warp[warp - 1] : 0);
    __syncthreads();
    return excl;
}

template <int BLOCK>
static __device__ __forceinline__ bool topk_ampere_check_uniform(
        uint32_t lmin, uint32_t lmax, uint32_t * s_min, uint32_t * s_max) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (lane == 0) {
        s_min[warp] = lmin;
        s_max[warp] = lmax;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t gmin = (lane < (BLOCK / 32)) ? s_min[lane] : 0xffffffffu;
        uint32_t gmax = (lane < (BLOCK / 32)) ? s_max[lane] : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gmin = min(gmin, __shfl_xor_sync(0xffffffffu, gmin, o));
            gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
        }
        if (lane == 0) {
            s_min[0] = (gmin == gmax) ? 1u : 0u;
        }
    }
    __syncthreads();
    return s_min[0] != 0u;
}

static __global__ void __launch_bounds__(256) topk_ampere_iota_kernel(
        int * __restrict__ dst, const int k) {
    int * out = dst + (size_t) blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += 256) {
        out[i] = i;
    }
}

template <int BLOCK, int PER, int BINS>
static __global__ void __launch_bounds__(BLOCK) topk_ampere_reg_kernel(
        const float * __restrict__ src,
        int * __restrict__         dst,
        const int                  ncols,
        const int                  k) {
    constexpr int W          = BLOCK / 32;
    constexpr int BPT        = BINS / BLOCK;
    constexpr int NUM_PASSES = (BINS == 256) ? 4 : 3;
    static_assert(BPT >= 1 && BINS % BLOCK == 0, "bad block/bins");
    static_assert(BINS == 256 || BINS == 2048, "bad bins");

    __shared__ int      hist[BINS];
    __shared__ int      s_warp[W];
    __shared__ int      s_eq[W];
    __shared__ uint32_t s_digit;
    __shared__ int      s_rank;

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const float * row  = src + (size_t) blockIdx.x * ncols;
    int *         out  = dst + (size_t) blockIdx.x * k;
    const int     seg  = (((ncols + W - 1) / W) + 31) & ~31;
    const int     c0   = min(ncols, warp * seg);
    const int     c1   = min(ncols, c0 + seg);

    uint32_t keys[PER];
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = c0 + lane + 32 * j;
        if (c < c1) {
            const uint32_t key = topk_ampere_ord_key(row[c]);
            keys[j] = key;
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        } else {
            keys[j] = 0u;
        }
    }

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = i;
        }
        return;
    }

    uint32_t prefix = 0u;
    uint32_t pmask  = 0u;
    int      rank   = k;

#pragma unroll 1
    for (int pass = 0; pass < NUM_PASSES; ++pass) {
        const int      shift = (BINS == 256) ? (24 - 8 * pass) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
        const uint32_t dmask = (BINS == 256) ? 0xffu : (pass == 2 ? 0x3ffu : 0x7ffu);

        for (int i = tid; i < BINS; i += BLOCK) {
            hist[i] = 0;
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const bool     valid = (c0 + lane + 32 * j < c1) && ((keys[j] & pmask) == prefix);
            const uint32_t bin   = valid ? ((keys[j] >> shift) & dmask) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (valid && lane == __ffs((int) peers) - 1) {
                atomicAdd(&hist[bin], __popc(peers));
            }
#else
            if (valid) {
                atomicAdd(&hist[bin], 1);
            }
#endif
        }
        __syncthreads();

        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[BINS - 1 - BPT * tid - j];
        }
        int total;
        int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = BINS - 1 - BPT * tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                s_digit = (uint32_t) b;
                s_rank  = rank - above;
            }
            above += h;
        }
        __syncthreads();
        prefix |= s_digit << shift;
        pmask  |= dmask << shift;
        rank    = s_rank;
        __syncthreads();
    }

    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool in = c0 + lane + 32 * j < c1;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && keys[j] > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && keys[j] == prefix));
    }

    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane] : 0;
        const int gv = g;
        const int ev = e;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) {
                g += yg;
                e += ye;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
        }
    }
    __syncthreads();

    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int      c       = c0 + lane + 32 * j;
        const bool     in      = c < c1;
        const bool     is_gt   = in && keys[j] > prefix;
        const bool     is_eq   = in && keys[j] == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = c;
        }
        gt_off += __popc(bg);
        eq_off += __popc(be);
    }
}

template <int BLOCK, int BINS>
static __global__ void __launch_bounds__(BLOCK) topk_ampere_stream_kernel(
        const float * __restrict__ src,
        int * __restrict__         dst,
        const int                  ncols,
        const int                  k) {
    constexpr int W   = BLOCK / 32;
    constexpr int BPT = BINS / BLOCK;
    static_assert(BPT >= 1 && BINS % BLOCK == 0 && BINS == 2048, "bad stream bins");

    __shared__ int      hist[BINS];
    __shared__ int      s_warp[W];
    __shared__ int      s_eq[W];
    __shared__ uint32_t s_digit;
    __shared__ int      s_rank;

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const float * row  = src + (size_t) blockIdx.x * ncols;
    int *         out  = dst + (size_t) blockIdx.x * k;
    const int     seg  = (((ncols + W - 1) / W) + 31) & ~31;
    const int     c0   = min(ncols, warp * seg);
    const int     c1   = min(ncols, c0 + seg);

    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    for (int i = tid; i < BINS; i += BLOCK) {
        hist[i] = 0;
    }
    __syncthreads();

    // Pass 0 combined with uniform min/max check to avoid an extra full read pass
    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     valid = c < c1;
        const uint32_t key   = valid ? topk_ampere_ord_key(row[c]) : 0u;
        if (valid) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        }
        const uint32_t bin   = valid ? ((key >> 21) & 0x7ffu) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (valid && lane == __ffs((int) peers) - 1) {
            atomicAdd(&hist[bin], __popc(peers));
        }
#else
        if (valid) {
            atomicAdd(&hist[bin], 1);
        }
#endif
    }
    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = i;
        }
        return;
    }

    uint32_t prefix = 0u;
    uint32_t pmask  = 0u;
    int      rank   = k;

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t dmask = pass == 2 ? 0x3ffu : 0x7ffu;

        if (pass > 0) {
            for (int i = tid; i < BINS; i += BLOCK) {
                hist[i] = 0;
            }
            __syncthreads();
            for (int c = c0 + lane; c - lane < c1; c += 32) {
                const bool     in    = c < c1;
                const uint32_t key   = in ? topk_ampere_ord_key(row[c]) : 0u;
                const bool     valid = in && ((key & pmask) == prefix);
                const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (valid && lane == __ffs((int) peers) - 1) {
                    atomicAdd(&hist[bin], __popc(peers));
                }
#else
                if (valid) {
                    atomicAdd(&hist[bin], 1);
                }
#endif
            }
            __syncthreads();
        }

        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[BINS - 1 - BPT * tid - j];
        }
        int total;
        int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = BINS - 1 - BPT * tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                s_digit = (uint32_t) b;
                s_rank  = rank - above;
            }
            above += h;
        }
        __syncthreads();
        prefix |= s_digit << shift;
        pmask  |= dmask << shift;
        rank    = s_rank;
        __syncthreads();
    }

    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     in  = c < c1;
        const uint32_t key = in ? topk_ampere_ord_key(row[c]) : 0u;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && key > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && key == prefix));
    }

    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane] : 0;
        const int gv = g;
        const int ev = e;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) {
                g += yg;
                e += ye;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
        }
    }
    __syncthreads();

    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = n_gt;
    for (int c = c0 + lane; c - lane < c1 && (gt_rem > 0 || eq_off < rank); c += 32) {
        const bool     in      = c < c1;
        const uint32_t key     = in ? topk_ampere_ord_key(row[c]) : 0u;
        const bool     is_gt   = in && key > prefix;
        const bool     is_eq   = in && key == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
}

bool ggml_cuda_top_k_ampere_launch(
        const float * src,
        int *         dst,
        int64_t       ncols,
        int64_t       nrows,
        int64_t       k,
        cudaStream_t  stream) {
    if (ncols <= 0 || k <= 0 || k > ncols || ncols > INT_MAX || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }

    const int n_cols = (int) ncols;
    const int n_rows = (int) nrows;
    const int k_top  = (int) k;

    if (k_top == n_cols) {
        topk_ampere_iota_kernel<<<n_rows, 256, 0, stream>>>(dst, k_top);
    } else if (n_cols <= 128) {
        topk_ampere_reg_kernel<128, 1, 256><<<n_rows, 128, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 512) {
        topk_ampere_reg_kernel<128, 4, 256><<<n_rows, 128, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 1024) {
        topk_ampere_reg_kernel<256, 4, 256><<<n_rows, 256, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 2048) {
        topk_ampere_reg_kernel<256, 8, 256><<<n_rows, 256, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 4096) {
        topk_ampere_reg_kernel<256, 16, 256><<<n_rows, 256, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 8192) {
        topk_ampere_reg_kernel<512, 16, 2048><<<n_rows, 512, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 16384) {
        topk_ampere_reg_kernel<512, 32, 2048><<<n_rows, 512, 0, stream>>>(src, dst, n_cols, k_top);
    } else if (n_cols <= 32768) {
        topk_ampere_reg_kernel<512, 64, 2048><<<n_rows, 512, 0, stream>>>(src, dst, n_cols, k_top);
    } else {
        topk_ampere_stream_kernel<512, 2048><<<n_rows, 512, 0, stream>>>(src, dst, n_cols, k_top);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
