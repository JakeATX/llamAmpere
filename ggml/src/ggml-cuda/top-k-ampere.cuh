#pragma once

#include "common.cuh"

bool ggml_cuda_top_k_ampere_launch(
        const float * src,
        int *         dst,
        int64_t       ncols,
        int64_t       nrows,
        int64_t       k,
        cudaStream_t  stream);

#ifdef __CUDACC__
static __device__ __forceinline__ uint32_t topk_ampere_ord_key(const float v) {
    uint32_t b = __float_as_uint(v);
    // Normalize NaNs strictly below -Inf (0u < ~0xff800000u) and collapse -0.0f to +0.0f.
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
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
    const bool uniform = s_min[0] != 0u;
    __syncthreads();
    return uniform;
}
#endif // __CUDACC__
