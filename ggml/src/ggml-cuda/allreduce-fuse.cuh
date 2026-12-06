#pragma once

#include "common.cuh"

#include <cstdint>

// Must match GGML_CUDA_AR_ARRIVAL_STRIDE and GGML_CUDA_AR_KERNEL_BLOCKS in allreduce.cu.
static constexpr size_t GGML_CUDA_AR_FUSE_ARRIVAL_STRIDE = 64;
static constexpr int    GGML_CUDA_AR_FUSE_KERNEL_BLOCKS  = 8;

// Deterministic FP32 add: IEEE-754 round-to-nearest-even without fast-math or FMA contraction.
// The fused all-reduce + residual epilogue always evaluates fl(x + fl(p_own + p_peer)):
// p_own + p_peer is commutative in IEEE-754 so both cards get identical bits, and replicated x
// is added last on both cards (never (x + p_own) + p_peer, which would differ per card).
static __device__ __forceinline__ float ggml_cuda_ar_fadd_rn(const float a, const float b) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

static __device__ __forceinline__ float ggml_cuda_ar_reduce_add_f32(
        const float x, const float p_own, const float p_peer) {
    const float sum = ggml_cuda_ar_fadd_rn(p_own, p_peer);
    return ggml_cuda_ar_fadd_rn(x, sum);
}

static __device__ __forceinline__ void ggml_cuda_ar_fuse_signal_set(int * p, int token) {
    *(volatile int *) p = token;
}

static __device__ __forceinline__ int ggml_cuda_ar_fuse_signal_get(const int * p) {
    return *(const volatile int *) p;
}

// Copy-engine fused epilogue: dst[i] = fl(x[i] + fl(p_own[i] + p_peer[i])).
// Requires 16-B aligned pointers; supports any positive count (handles non-multiple-of-4 tails).
// Aliasing: dst may equal p_own or x (exact base match) or be disjoint; p_peer is pipeline scratch.
static __global__ void __launch_bounds__(256) ggml_cuda_ar_add_fuse_kernel(
        float       *                dst,
        const float *                p_own,
        const float * __restrict__   p_peer,
        const float *                x,
        const int                    count) {
    const int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt        = gridDim.x * blockDim.x;
    const int count_vec = count / 4;
    const int tail      = count_vec * 4;

    const float4 * p_own_v  = reinterpret_cast<const float4 *>(p_own);
    const float4 * p_peer_v = reinterpret_cast<const float4 *>(p_peer);
    const float4 * x_v      = reinterpret_cast<const float4 *>(x);
    float4       * dst_v    = reinterpret_cast<float4 *>(dst);

    for (int i = tid; i < count_vec; i += nt) {
        const float4 po = p_own_v[i];
        const float4 pp = p_peer_v[i];
        const float4 xv = x_v[i];
        float4 out;
        out.x = ggml_cuda_ar_reduce_add_f32(xv.x, po.x, pp.x);
        out.y = ggml_cuda_ar_reduce_add_f32(xv.y, po.y, pp.y);
        out.z = ggml_cuda_ar_reduce_add_f32(xv.z, po.z, pp.z);
        out.w = ggml_cuda_ar_reduce_add_f32(xv.w, po.w, pp.w);
        dst_v[i] = out;
    }

    if (tid < count - tail) {
        const int idx = tail + tid;
        dst[idx] = ggml_cuda_ar_reduce_add_f32(x[idx], p_own[idx], p_peer[idx]);
    }
}

// Chunked host-staged AllReduce (FP32 wire) with fused residual ADD in phase 3:
// dst[i] = fl(x[i] + fl(p_own[i] + p_peer[i])).
// Reuses the exact staging buffer and per-block arrival token protocol of ggml_cuda_ar_kernel.
// Aliasing: dst may equal p_own or x (exact base match) or be disjoint.
static __global__ void __launch_bounds__(256) ggml_cuda_ar_chunk_fuse_add_kernel(
        const float *                p_own,
        const float *                x,
        float       *                dst,
        float       * __restrict__   host_mine,
        const float * __restrict__   host_other,
        const int                    count,
        int         *                arrival_mine,
        const int   *                arrival_other,
        const int                    token) {
    constexpr int ARRIVAL_INTS = (int) (GGML_CUDA_AR_FUSE_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / 4;
    const int tail      = count_vec * 4;

    const float4 * p_own_v      = reinterpret_cast<const float4 *>(p_own);
    const float4 * x_v          = reinterpret_cast<const float4 *>(x);
    float4       * dst_v        = reinterpret_cast<float4 *>(dst);
    float4       * host_mine_v  = reinterpret_cast<float4 *>(host_mine);
    const float4 * host_other_v = reinterpret_cast<const float4 *>(host_other);

    // Phase 1: write local FP32 partial vectors to pinned host memory.
    for (int i = gtid; i < count_vec; i += gnt) {
        host_mine_v[i] = p_own_v[i];
    }
    if (bid == 0 && tid < count - tail) {
        host_mine[tail + tid] = p_own[tail + tid];
    }

    __threadfence_system();
    __syncthreads();

    // Phase 2: per-block arrival signal and spin-wait for peer.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_fuse_signal_set(my_slot, token);
        __threadfence_system();

        while (ggml_cuda_ar_fuse_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif
        }
    }

    __syncthreads();
    __threadfence_system();

    // Phase 3: read peer FP32 vectors, compute fl(x + fl(p_own + p_peer)) into dst.
    for (int i = gtid; i < count_vec; i += gnt) {
        const float4 pp = host_other_v[i];
        const float4 po = p_own_v[i];
        const float4 xv = x_v[i];
        float4 out;
        out.x = ggml_cuda_ar_reduce_add_f32(xv.x, po.x, pp.x);
        out.y = ggml_cuda_ar_reduce_add_f32(xv.y, po.y, pp.y);
        out.z = ggml_cuda_ar_reduce_add_f32(xv.z, po.z, pp.z);
        out.w = ggml_cuda_ar_reduce_add_f32(xv.w, po.w, pp.w);
        dst_v[i] = out;
    }
    if (bid == 0 && tid < count - tail) {
        const int idx = tail + tid;
        dst[idx] = ggml_cuda_ar_reduce_add_f32(x[idx], p_own[idx], host_other[idx]);
    }
}

static inline void ggml_cuda_ar_launch_add_fuse(
        float       * dst,
        const float * p_own,
        const float * p_peer,
        const float * x,
        const int     count,
        const int     nsm,
        cudaStream_t  stream) {
    if (count <= 0) {
        return;
    }
    constexpr int block_size = 256;
    const int count_vec = count / 4;
    const int needed    = (count_vec + block_size - 1) / block_size;
    // Cap at 12 blocks/SM (2 full waves of 6 blocks/SM on sm_86) to avoid wave-tail loss.
    const int max_blks  = nsm > 0 ? nsm * 12 : 1024;
    const int capped    = needed < max_blks ? needed : max_blks;
    const int n_blocks  = capped > 1 ? capped : 1;
    ggml_cuda_ar_add_fuse_kernel<<<n_blocks, block_size, 0, stream>>>(
        dst, p_own, p_peer, x, count);
}

static inline void ggml_cuda_ar_launch_chunk_fuse_add(
        const float * p_own,
        const float * x,
        float       * dst,
        float       * host_mine,
        const float * host_other,
        const int     count,
        int         * arrival_mine,
        const int   * arrival_other,
        const int     token,
        cudaStream_t  stream) {
    ggml_cuda_ar_chunk_fuse_add_kernel<<<dim3(GGML_CUDA_AR_FUSE_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
        p_own, x, dst, host_mine, host_other, count, arrival_mine, arrival_other, token);
}
