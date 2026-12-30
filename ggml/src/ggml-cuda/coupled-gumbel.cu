#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "coupled-gumbel.cuh"

#include <algorithm>
#include <climits>

namespace {

constexpr int CG_THREADS   = 128;
constexpr int CG_CHUNK     = 32 * CG_THREADS; // vocab entries per split block
constexpr int CG_MAX_SPLIT = 64;

struct cg_best {
    double  v;
    int32_t id;
    int32_t pad;
};

__device__ __forceinline__ bool cg_wins(double v, int32_t id, double bv, int32_t bid) {
    return v > bv || (v == bv && id < bid);
}

// one candidate against the running best
__device__ __forceinline__ void cg_offer(float logit, float temp, uint64_t row_key, int32_t id, double & bv, int32_t & bid) {
    if ((__float_as_uint(logit) & 0x7f800000u) == 0x7f800000u) {
        return; // inf or nan (a bit test: fast-math builds may drop isfinite)
    }
    // the correctly rounded float quotient, as the host's temperature sampler computes it
    const double v = (double) __fdiv_rn(logit, temp) + coupled_gumbel_noise(row_key, id);
    if (cg_wins(v, id, bv, bid)) {
        bv  = v;
        bid = id;
    }
}

template <int N>
__device__ __forceinline__ void cg_fold(double & bv, int32_t & bid) {
#pragma unroll
    for (int off = N / 2; off > 0; off >>= 1) {
        const double  ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bid, off);
        if (cg_wins(ov, oi, bv, bid)) {
            bv  = ov;
            bid = oi;
        }
    }
}

// best over the block, valid on thread 0
__device__ __forceinline__ void cg_reduce(double & bv, int32_t & bid) {
    __shared__ double  sv[CG_THREADS / 32];
    __shared__ int32_t si[CG_THREADS / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    cg_fold<32>(bv, bid);
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bid;
    }
    __syncthreads();
    if (warp == 0) {
        const bool in = lane < CG_THREADS / 32;
        bv  = in ? sv[lane] : -INFINITY;
        bid = in ? si[lane] : INT_MAX;
        cg_fold<CG_THREADS / 32>(bv, bid);
    }
}

__global__ void k_coupled_compact(const int32_t * __restrict__ ids, const float * __restrict__ logits, const int32_t * __restrict__ count,
        const int stride, const ggml_cuda_coupled_gumbel_key * __restrict__ keys, int32_t * __restrict__ out) {
    const int      row  = blockIdx.x;
    const uint64_t key  = coupled_gumbel_row_key(keys[row].seed, keys[row].pos);
    const float    temp = keys[row].temp;
    const int      n    = min(count[row], stride);
    const int64_t  base = (int64_t) row * stride;

    double  bv  = -INFINITY;
    int32_t bid = INT_MAX;
    for (int i = threadIdx.x; i < n; i += CG_THREADS) {
        cg_offer(logits[base + i], temp, key, ids[base + i], bv, bid);
    }
    cg_reduce(bv, bid);
    if (threadIdx.x == 0) {
        out[row] = bid == INT_MAX ? -1 : bid;
    }
}

__global__ void k_coupled_vocab_split(const float * __restrict__ logits, const int n_vocab, const int chunk,
        const ggml_cuda_coupled_gumbel_key * __restrict__ keys, cg_best * __restrict__ part) {
    const int      row  = blockIdx.y;
    const uint64_t key  = coupled_gumbel_row_key(keys[row].seed, keys[row].pos);
    const float    temp = keys[row].temp;
    const float *  x    = logits + (int64_t) row * n_vocab;
    const int      beg  = blockIdx.x * chunk;
    const int      end  = min(n_vocab, beg + chunk);

    double  bv  = -INFINITY;
    int32_t bid = INT_MAX;
    for (int i = beg + threadIdx.x; i < end; i += CG_THREADS) {
        cg_offer(x[i], temp, key, i, bv, bid);
    }
    cg_reduce(bv, bid);
    if (threadIdx.x == 0) {
        part[row * gridDim.x + blockIdx.x] = { bv, bid, 0 };
    }
}

__global__ void k_coupled_vocab_join(const cg_best * __restrict__ part, const int n_split, int32_t * __restrict__ out) {
    const int row = blockIdx.x;
    double  bv  = -INFINITY;
    int32_t bid = INT_MAX;
    if (threadIdx.x < n_split) { // n_split <= CG_MAX_SPLIT <= CG_THREADS
        const cg_best p = part[row * n_split + threadIdx.x];
        bv  = p.v;
        bid = p.id;
    }
    cg_reduce(bv, bid);
    if (threadIdx.x == 0) {
        out[row] = bid == INT_MAX ? -1 : bid;
    }
}

static_assert(CG_MAX_SPLIT <= CG_THREADS, "one part per thread in the join");

int cg_n_split(int32_t n_vocab) {
    return (int) std::min<int64_t>(CG_MAX_SPLIT, ((int64_t) n_vocab + CG_CHUNK - 1) / CG_CHUNK);
}

} // namespace

cudaError_t ggml_cuda_coupled_gumbel_pick_compact(const int32_t * ids, const float * logits, const int32_t * count, int32_t stride,
        const ggml_cuda_coupled_gumbel_key * keys, int32_t * out, int32_t n_rows, cudaStream_t stream) {
    if (n_rows <= 0) {
        return cudaSuccess;
    }
    if (!ids || !logits || !count || !keys || !out || stride <= 0) {
        return cudaErrorInvalidValue;
    }
    k_coupled_compact<<<n_rows, CG_THREADS, 0, stream>>>(ids, logits, count, stride, keys, out);
    return cudaPeekAtLastError();
}

size_t ggml_cuda_coupled_gumbel_vocab_work_size(int32_t n_vocab, int32_t n_rows) {
    return n_vocab > 0 && n_rows > 0 ? (size_t) cg_n_split(n_vocab) * (size_t) n_rows * sizeof(cg_best) : 0;
}

cudaError_t ggml_cuda_coupled_gumbel_pick_vocab(const float * logits, int32_t n_vocab, const ggml_cuda_coupled_gumbel_key * keys,
        void * work, size_t work_size, int32_t * out, int32_t n_rows, cudaStream_t stream) {
    if (n_rows <= 0) {
        return cudaSuccess;
    }
    if (!logits || !keys || !work || !out || n_vocab <= 0 || n_rows > 65535 ||
            work_size < ggml_cuda_coupled_gumbel_vocab_work_size(n_vocab, n_rows)) {
        return cudaErrorInvalidValue;
    }
    const int n_split = cg_n_split(n_vocab);
    const int chunk   = (int) (((int64_t) n_vocab + n_split - 1) / n_split);
    k_coupled_vocab_split<<<dim3(n_split, n_rows), CG_THREADS, 0, stream>>>(logits, n_vocab, chunk, keys, (cg_best *) work);
    k_coupled_vocab_join<<<n_rows, CG_THREADS, 0, stream>>>((const cg_best *) work, n_split, out);
    return cudaPeekAtLastError();
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
