#include "gumbel-sample.cuh"

#include "../ggml-gumbel-rng.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int GS_THREADS = 256;
constexpr int GS_MIN_CHUNK = 1024;

struct gs_part {
    double v;
    int    idx;
};

// scores are kept in double: logit + noise must not lose the noise when |logit| is large (a float step at 1e8 is 8)
__device__ __forceinline__ bool gs_better(double v, int i, double bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

template <bool GUMBEL>
static __global__ void k_split_a(const float * __restrict__ x, const int32_t * __restrict__ keys, gs_part * __restrict__ part,
        const int64_t n, const int64_t chunk, const int splits) {
    const int row   = blockIdx.y;
    const int split = blockIdx.x;
    const float * xr = x + (int64_t) row * n;

    const int64_t beg = (int64_t) split * chunk;
    const int64_t end = min(n, beg + chunk);

    uint32_t k0 = 0, k1 = 0;
    if (GUMBEL) {
        k0 = (uint32_t) keys[2 * row + 0];
        k1 = (uint32_t) keys[2 * row + 1];
    }

    double bv = -INFINITY;
    int    bi = 0x7fffffff;

    // chunk is a multiple of 4, so beg is too: a group of 4 consecutive elements shares one Philox block
    for (int64_t g = beg / 4 + threadIdx.x; g * 4 < end; g += GS_THREADS) {
        ggml_gumbel_u4 u = {};
        if (GUMBEL) {
            u = ggml_gumbel_philox((uint32_t) g, k0, k1);
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int64_t i = g * 4 + l;
            if (i >= end) {
                break;
            }
            const float x0 = xr[i];
            if (!(x0 == x0)) {
                continue;
            }
            double v = (double) x0;
            if (GUMBEL) {
                v += (double) ggml_gumbel_noise(u.v[l]);
            }
            if (gs_better(v, (int) i, bv, bi)) {
                bv = v;
                bi = (int) i;
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int    oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (gs_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ double sv[GS_THREADS / 32];
    __shared__ int   si[GS_THREADS / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < GS_THREADS / 32 ? sv[lane] : -INFINITY;
        bi = lane < GS_THREADS / 32 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const double ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int    oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (gs_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            part[(int64_t) row * splits + split] = { bv, bi };
        }
    }
}

static __global__ void k_split_b(const gs_part * __restrict__ part, int32_t * __restrict__ dst, const int splits, const int64_t n) {
    const int row = blockIdx.x;
    double bv = -INFINITY;
    int    bi = 0x7fffffff;
    for (int s = threadIdx.x; s < splits; s += blockDim.x) {
        const gs_part p = part[(int64_t) row * splits + s];
        if (gs_better(p.v, p.idx, bv, bi)) {
            bv = p.v;
            bi = p.idx;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int    oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (gs_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ double sv[32];
    __shared__ int   si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        bv = lane < nw ? sv[lane] : -INFINITY;
        bi = lane < nw ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int    oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (gs_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            dst[row] = (bi >= 0 && bi < n) ? bi : 0; // an all-NaN / all -inf row falls back to index 0
        }
    }
}

template <bool GUMBEL>
static void gs_launch(ggml_backend_cuda_context & ctx, const float * x, const int32_t * keys, int32_t * dst, int64_t n, int64_t rows) {
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t max_splits = std::max<int64_t>(1, (n + GS_MIN_CHUNK - 1) / GS_MIN_CHUNK);
    int splits = (int) std::min<int64_t>(std::min<int64_t>(256, max_splits), std::max<int64_t>(1, (4 * nsm + rows - 1) / rows));
    int64_t chunk = (n + splits - 1) / splits;
    chunk = (chunk + 3) & ~(int64_t) 3;
    splits = (int) ((n + chunk - 1) / chunk);

    ggml_cuda_pool_alloc<gs_part> part(ctx.pool(), (size_t) rows * splits);
    cudaStream_t stream = ctx.stream();
    k_split_a<GUMBEL><<<dim3(splits, (unsigned) rows), GS_THREADS, 0, stream>>>(x, keys, part.get(), n, chunk, splits);
    CUDA_CHECK(cudaGetLastError());
    const int tb = splits >= 128 ? 128 : 32;
    k_split_b<<<(unsigned) rows, tb, 0, stream>>>(part.get(), dst, splits, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_gumbel_sample_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_GUMBEL_SAMPLE || op->type != GGML_TYPE_I32) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * k = op->src[1];
    return a && k && a->type == GGML_TYPE_F32 && k->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(k) && ggml_is_contiguous(op) &&
           a->ne[0] > 0 && a->ne[0] < INT32_MAX && a->ne[1] > 0 && a->ne[1] < 65536 && a->ne[2] == 1 && a->ne[3] == 1 &&
           k->ne[0] == 2 && k->ne[1] == a->ne[1] && k->ne[2] == 1 && k->ne[3] == 1 &&
           op->ne[0] == 1 && op->ne[1] == a->ne[1] && op->ne[2] == 1 && op->ne[3] == 1;
}

void ggml_cuda_gumbel_sample(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_gumbel_sample_supported(dst));
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    if (a->ne[0] <= 0 || a->ne[1] <= 0) {
        return;
    }
    gs_launch<true>(ctx, (const float *) a->data, (const int32_t *) k->data, (int32_t *) dst->data, a->ne[0], a->ne[1]);
}

static bool gs_argmax_flag() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_SAMPLER_GUMBEL_GPU");
        return v != nullptr && *v != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

bool ggml_cuda_argmax_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t n    = src0->ne[0];
    const int64_t rows = ggml_nrows(src0);
    if (!gs_argmax_flag() || n < 16384 || rows > 64 || rows < 1 || n >= INT32_MAX) {
        return false;
    }
    gs_launch<false>(ctx, (const float *) src0->data, nullptr, (int32_t *) dst->data, n, rows);
    return true;
}
