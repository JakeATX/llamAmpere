// A block takes 8,192 columns of a row. The k-th largest of the maxima of 128 groups of 64 columns is a lower bound for the k-th largest column, so what is
// below it is out; the rest, a few more than k, goes out for the last block of the row, which does the same once more over all of it and ranks what is left.
#include "amp-vtopk.cuh"

#include <atomic>

constexpr int AMP_VT_TILE = 8192;
constexpr int AMP_VT_KEEP = 2048; // keys in shared memory
constexpr unsigned int AMP_VT_MANY = 0x10000u;

struct amp_vtopk_args {
    ggml_cuda_amp_vtopk_rows r;
    uint64_t *     cand; // [rows][tiles][CAP]
    unsigned int * done;
    int            tiles;
};

// larger = larger value, NaN below -inf, -0 is +0
static __device__ __forceinline__ uint32_t amp_vt_key(const float v) {
    uint32_t b = __float_as_uint(v);
    b = b == 0x80000000u ? 0u : b;
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return v != v ? 1u : b;
}

static __device__ __forceinline__ uint32_t amp_vt_max(const uint32_t a, const uint32_t b) { return a > b ? a : b; }
static __device__ __forceinline__ uint64_t amp_vt_max(const uint64_t a, const uint64_t b) { return a > b ? a : b; }
static __device__ __forceinline__ uint32_t amp_vt_pair_max(const uint32_t a) { return amp_vt_max(a, (uint32_t) __shfl_xor_sync(0xffffffffu, a, 1)); }
static __device__ __forceinline__ uint64_t amp_vt_pair_max(const uint64_t a) {
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, (uint32_t) a, 1), hi = __shfl_xor_sync(0xffffffffu, (uint32_t) (a >> 32), 1);
    return amp_vt_max(a, ((uint64_t) hi << 32) | lo);
}

// m: the largest key of a thread. The k-th largest of the 128 maxima of two threads each (with 0 for "nothing there")
template <typename T>
static __device__ __forceinline__ T amp_vt_bound(const T m, const int k, T * s_max, T * s_thr) {
    const int tid = threadIdx.x, g = tid >> 1;
    const T mine = amp_vt_pair_max(m);
    if ((tid & 1) == 0) {
        s_max[g] = mine;
    }
    __syncthreads();
    int above = 0;
    constexpr int V = 16/sizeof(T);
#pragma unroll
    for (int j = 0; j < 64; j += V) { // one half of the maxima per thread
        const int at = 64*(tid & 1) + j;
        const uint4 q = *(const uint4 *) (s_max + at);
        if constexpr (sizeof(T) == 4) {
            above += (q.x > mine || (q.x == mine && at + 0 < g)) + (q.y > mine || (q.y == mine && at + 1 < g)) + (q.z > mine || (q.z == mine && at + 2 < g)) + (q.w > mine || (q.w == mine && at + 3 < g));
        } else {
            const uint64_t a = ((uint64_t) q.y << 32) | q.x, b = ((uint64_t) q.w << 32) | q.z;
            above += (a > mine || (a == mine && at + 0 < g)) + (b > mine || (b == mine && at + 1 < g));
        }
    }
    above += __shfl_xor_sync(0xffffffffu, above, 1);
    if (above == k - 1 && (tid & 1) == 0) {
        *s_thr = mine;
    }
    __syncthreads();
    return *s_thr;
}

// the number of the n keys above `key`
static __device__ __forceinline__ int amp_vt_rank(const uint64_t * s_key, const int n, const uint64_t key) {
    int r = 0;
    for (int j = 0; j < n; ++j) {
        r += s_key[j] > key;
    }
    return r;
}

template <int CAP>
static __global__ void __launch_bounds__(256) amp_vtopk_kernel(const amp_vtopk_args a) {
    const int tid = threadIdx.x, row = blockIdx.y, tile = blockIdx.x, k = a.r.k, ncols = a.r.ncols;
    const float * x = a.r.x[row];
    __shared__ __align__(16) uint64_t s_key[AMP_VT_KEEP];
    __shared__ __align__(16) uint64_t s_max[128];
    __shared__ uint64_t s_thr;
    __shared__ int      s_n;
    __shared__ unsigned int s_state;
    uint64_t * out = a.cand + ((size_t) row*a.tiles + tile)*CAP;
    {
        uint32_t key[32], m = 0;
        float4   v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = tile*AMP_VT_TILE + 4*(tid + 256*i);
            v[i] = c < ncols ? *(const float4 *) (x + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool in = tile*AMP_VT_TILE + 4*(tid + 256*i) < ncols;
            key[4*i + 0] = in ? amp_vt_key(v[i].x) : 0;
            key[4*i + 1] = in ? amp_vt_key(v[i].y) : 0;
            key[4*i + 2] = in ? amp_vt_key(v[i].z) : 0;
            key[4*i + 3] = in ? amp_vt_key(v[i].w) : 0;
            m = amp_vt_max(amp_vt_max(m, amp_vt_max(key[4*i], key[4*i + 1])), amp_vt_max(key[4*i + 2], key[4*i + 3]));
        }
        if (tid == 0) {
            s_n = 0;
        }
        const uint32_t bound = amp_vt_max(amp_vt_bound<uint32_t>(m, k, (uint32_t *) s_max, (uint32_t *) &s_thr), 1u);
        if (m >= bound) {
            int n = 0;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                n += key[i] >= bound;
            }
            int at = atomicAdd(&s_n, n);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (key[i] >= bound) {
                    if (at < AMP_VT_KEEP) {
                        s_key[at] = ((uint64_t) key[i] << 32) | (uint32_t) (ncols - 1 - (tile*AMP_VT_TILE + 4*(tid + 256*(i >> 2)) + (i & 3)));
                    }
                    ++at;
                }
            }
        }
    }
    __syncthreads();
    int  n    = s_n;
    bool many = n > AMP_VT_KEEP; // a mass of equal values
    if (n <= CAP || many) {
        if (tid < CAP) {
            out[tid] = tid < n && !many ? s_key[tid] : 0;
        }
    } else {
        if (tid >= k && tid < CAP) {
            out[tid] = 0;
        }
        for (int i = tid; i < n; i += 256) {
            const int r = amp_vt_rank(s_key, n, s_key[i]);
            if (r < k) {
                out[r] = s_key[i];
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_state = atomicAdd(a.done + row, many ? AMP_VT_MANY + 1 : 1) + (many ? AMP_VT_MANY : 0);
        __threadfence();
        s_n = 0;
    }
    __syncthreads();
    if ((s_state & (AMP_VT_MANY - 1)) != (unsigned int) a.tiles - 1) {
        return;
    }
    // the last block of the row
    if (tid == 0) {
        a.done[row] = 0;
    }
    uint64_t bound = 0;
    if (s_state >= AMP_VT_MANY) { // the k-th largest key of the row bit by bit
        __shared__ int s_part[8];
        for (int bit = 63; bit >= 0; --bit) {
            const uint64_t t = bound | (1ull << bit);
            int c = 0;
            for (int i = tid; i < ncols; i += 256) {
                c += (((uint64_t) amp_vt_key(x[i]) << 32) | (uint32_t) (ncols - 1 - i)) >= t;
            }
            c = warp_reduce_sum<32>(c);
            if (tid % 32 == 0) {
                s_part[tid/32] = c;
            }
            __syncthreads();
            c = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c += s_part[i];
            }
            __syncthreads();
            if (c >= k) {
                bound = t;
            }
        }
        for (int i = tid; i < ncols; i += 256) {
            const uint64_t key = ((uint64_t) amp_vt_key(x[i]) << 32) | (uint32_t) (ncols - 1 - i);
            if (key >= bound) {
                s_key[atomicAdd(&s_n, 1)] = key;
            }
        }
    } else {
        const uint64_t * in = a.cand + (size_t) row*a.tiles*CAP;
        const int total = a.tiles*CAP; // up to 4,096
        uint64_t c[16], m = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            c[i] = tid + 256*i < total ? in[tid + 256*i] : 0;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            m = amp_vt_max(m, c[i]);
        }
        bound = amp_vt_max(amp_vt_bound<uint64_t>(m, k, s_max, &s_thr), (uint64_t) 1);
        if (m >= bound) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (c[i] >= bound) {
                    s_key[atomicAdd(&s_n, 1)] = c[i]; // at most 32 per group of the k largest groups
                }
            }
        }
    }
    __syncthreads();
    n = s_n;
    for (int i = tid; i < n; i += 256) {
        const uint64_t key = s_key[i];
        const int      r   = amp_vt_rank(s_key, n, key);
        if (r < k) {
            const int c = ncols - 1 - (int) (uint32_t) key;
            a.r.ids[row][r] = c;
            if (a.r.vals[row]) {
                const uint32_t b = (uint32_t) (key >> 32);
                a.r.vals[row][r] = b == 1u ? x[c] : __uint_as_float((b & 0x80000000u) ? b ^ 0x80000000u : ~b);
            }
        }
    }
}

static int amp_vt_cap(const int64_t k) {
    return k <= 40 ? 96 : 128;
}

bool ggml_cuda_amp_vtopk_fits(const int device, const int64_t ncols, const int64_t k) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_VTOPK");
        return e != nullptr && atoi(e) != 0; // off until it is measured in replies
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return on && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE && k >= 1 && k <= 64 && ncols % 4 == 0 && ncols >= 4*AMP_VT_TILE &&
        (ncols + AMP_VT_TILE - 1)/AMP_VT_TILE*amp_vt_cap(k) <= 4096;
}

size_t ggml_cuda_amp_vtopk_scratch(const ggml_cuda_amp_vtopk_rows & r) {
    return (size_t) r.n*((r.ncols + AMP_VT_TILE - 1)/AMP_VT_TILE)*amp_vt_cap(r.k)*sizeof(uint64_t);
}

void ggml_cuda_amp_vtopk(const ggml_cuda_amp_vtopk_rows & r, void * scratch, unsigned int * done, cudaStream_t stream) {
    const amp_vtopk_args a = { r, (uint64_t *) scratch, done, (r.ncols + AMP_VT_TILE - 1)/AMP_VT_TILE };
    const ggml_cuda_kernel_launch_params lp(dim3(a.tiles, r.n), dim3(256), 0, stream);
    if (amp_vt_cap(r.k) == 96) {
        ggml_cuda_kernel_launch(amp_vtopk_kernel<96>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_vtopk_kernel<128>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_vtopk_takes(const int device, const ggml_tensor * top_k) {
    const ggml_tensor * x = top_k->src[0];
    static const bool other = [] { // a path of top-k.cu asked for by hand
        const char * s = getenv("GGML_CUDA_TOPK_SELECT"), * u = getenv("GGML_CUDA_TOPK_UPSTREAM");
        return (s != nullptr && atoi(s) != 0) || (u != nullptr && atoi(u) != 0);
    }();
    return !other && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && (uintptr_t) x->data % sizeof(float4) == 0 && ggml_nrows(x) <= AMP_VT_ROWS && top_k->op_params[0] == 0 &&
        top_k->op_params[1] == 0 && ggml_cuda_amp_vtopk_fits(device, x->ne[0], top_k->ne[0]);
}

void ggml_cuda_amp_vtopk_run(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_vtopk_rows & r) {
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), ggml_cuda_amp_vtopk_scratch(r));
    ggml_cuda_amp_vtopk(r, scratch.get(), ctx.router_f32_done + 1, ctx.stream());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_VTOPK] the %d largest of %d logits in one launch%s (first: %d row(s)); GGML_CUDA_AMP_VTOPK=0 = top-k.cu\n", r.k, r.ncols, r.vals[0] ? " with their values" : "", r.n);
    }
}
