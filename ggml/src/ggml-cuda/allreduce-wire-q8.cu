#include "allreduce-wire-q8.cuh"
#include "allreduce-lockstep.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>

static constexpr int AR_Q8_THREADS = 256;
static constexpr int AR_Q8_WARPS   = AR_Q8_THREADS / 32; // 8 warps = 8 Q8 blocks per wave

static __device__ __forceinline__ void ggml_cuda_ar_q8_store_release_sys(uint32_t * p, uint32_t val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(val) : "memory");
#else
    __threadfence_system();
    *(volatile uint32_t *) p = val;
    __threadfence_system();
#endif
}

static __device__ __forceinline__ uint32_t ggml_cuda_ar_q8_load_relaxed_sys(const uint32_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(p));
    return val;
#else
    return *(const volatile uint32_t *) p;
#endif
}

static __device__ __forceinline__ void ggml_cuda_ar_q8_fence_sys() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

template <int nbytes>
static __device__ __forceinline__ void ggml_cuda_ar_q8_load_cv(void * __restrict__ dst, const void * __restrict__ src) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if constexpr (nbytes == 16) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src));
        memcpy(dst, &v, 16);
    } else if constexpr (nbytes == 2) {
        uint16_t v;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(src));
        memcpy(dst, &v, 2);
    } else {
        ggml_cuda_memcpy_1<nbytes>(dst, src);
    }
#else
    ggml_cuda_memcpy_1<nbytes>(dst, src);
#endif
}

static __device__ __forceinline__ float ggml_cuda_ar_q8_fadd_rn(const float a, const float b) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

// GGML_CUDA_AR_Q8_ROT=1 (default off): rotate every 32-element Q8 block before int8 + scale and rotate the summed block
// back after. R = H * D / sqrt(32) (H = 32-point Walsh-Hadamard, D = fixed +-1 sign diagonal) is orthonormal and linear,
// so sum(R x_i) = R sum(x_i): each card rotates only its own partial, both cards sum identical rotated blocks in the same
// order and run the identical inverse D * H / sqrt(32), so the two results stay bit-identical. The rotation spreads a
// block's outliers over all 32 lanes, which lowers the block scale and the int8 rounding error of the other elements.
// Non-finite input: plain Q8 zeroes only a NaN element (an Inf zeroes its block via the scale); with the rotation a NaN or
// Inf in a block spreads to all 32 rotated lanes, so the whole block is sent as zeros.
static constexpr uint32_t AR_Q8_ROT_SIGNS = 0x6A09E667u; // bit l set -> lane l sign -1
static constexpr float    AR_Q8_ROT_NORM  = 0.17677669529663687f; // 1 / sqrt(32)

// Whole warp must call this (5 shuffle stages); lane l holds element l of the block.
template <bool inverse>
static __device__ __forceinline__ float ggml_cuda_ar_q8_rot32(float v, const int lane) {
    const float sgn = ((AR_Q8_ROT_SIGNS >> lane) & 1u) ? -1.0f : 1.0f;
    if constexpr (!inverse) {
        v *= sgn;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (other - v) : (v + other);
    }
    v *= AR_Q8_ROT_NORM;
    if constexpr (inverse) {
        v *= sgn;
    }
    return v;
}

bool ggml_cuda_ar_q8_rot_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AR_Q8_ROT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Quantize one 32-element block deterministically into (half scale, int8 quant).
// Every active warp lane runs uniformly; elements >= count contribute 0.0f.
// rot: quantize R x instead of x (the whole warp must be active).
template <typename T_dst, bool rot = false>
static __device__ __forceinline__ void ggml_cuda_ar_q8_quant_block(
        const T_dst * __restrict__ src,
        size_t                     qb,
        size_t                     count,
        int                        lane,
        half                     & d_out,
        int8_t                   & q_out) {
    const size_t idx = qb * GGML_CUDA_AR_Q8_BLOCK_SIZE + (size_t) lane;
    float        val = idx < count ? ggml_cuda_cast<float>(src[idx]) : 0.0f;
    if constexpr (rot) {
        val = ggml_cuda_ar_q8_rot32<false>(val, lane);
    }

    float amax = fabsf(val);
    amax = warp_reduce_max<32>(amax);

    const float scale_raw     = amax * (1.0f / 127.0f);
    const float scale_clamped = isfinite(scale_raw) ? fminf(scale_raw, 65504.0f) : 0.0f;
    const half  d_q           = __float2half_rn(scale_clamped);
    const float d_f           = __half2float(d_q);
    const float inv_d         = (d_f > 0.0f && isfinite(d_f)) ? (1.0f / d_f) : 0.0f;
    const int   q_i           = (inv_d > 0.0f && isfinite(val))
        ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f))
        : 0;

    d_out = d_q;
    q_out = static_cast<int8_t>(q_i);
}

// One-stage chunked / P2P Q8_0 SoA AllReduce kernel.
template <typename T_dst, bool rot>
static __global__ void __launch_bounds__(AR_Q8_THREADS) ggml_cuda_ar_q8_kernel(
        const T_dst    *              sendbuf,
        T_dst          *              recvbuf,
        uint8_t        * __restrict__ stage_out,
        const uint8_t  * __restrict__ stage_in,
        int                           count,
        uint32_t       * __restrict__ dev_counter_mine,
        uint32_t                      host_token,
        uint32_t       *              arrival_out,
        const uint32_t *              arrival_in,
        uint64_t                      timeout_ns,
        uint32_t       *              err_mine) {

    constexpr int ARRIVAL_WORDS = (int) (GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE / sizeof(uint32_t));

    alignas(16) __shared__ int8_t s_qs[AR_Q8_WARPS * 32];
    alignas(16) __shared__ half   s_d[AR_Q8_WARPS];
    __shared__ int s_timed_out;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int bid    = blockIdx.x;
    const int n_ctas = gridDim.x;

    const int n_q8_blocks = (count + (int) GGML_CUDA_AR_Q8_BLOCK_SIZE - 1) / (int) GGML_CUDA_AR_Q8_BLOCK_SIZE;
    const int n_chunks8   = (n_q8_blocks + AR_Q8_WARPS - 1) / AR_Q8_WARPS;
    const int c0          = (bid * n_chunks8) / n_ctas;
    const int c1          = ((bid + 1) * n_chunks8) / n_ctas;
    const int b0          = c0 * AR_Q8_WARPS;
    const int b1          = min(n_q8_blocks, c1 * AR_Q8_WARPS);

    int8_t       * out_qs = reinterpret_cast<int8_t *>(stage_out);
    half         * out_d  = reinterpret_cast<half *>(out_qs + (size_t) n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);
    const int8_t * in_qs  = reinterpret_cast<const int8_t *>(stage_in);
    const half   * in_d   = reinterpret_cast<const half *>(in_qs + (size_t) n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);

    uint32_t next_tok = host_token;
    if (tid == 0 && dev_counter_mine != nullptr) {
        next_tok = dev_counter_mine[bid] + 1u;
        dev_counter_mine[bid] = next_tok;
    }

    // Phase 1: quantize local sendbuf into Q8_0 SoA staging (aligned 16 B bursts).
    for (int w = b0; w < b1; w += AR_Q8_WARPS) {
        const int active = min(AR_Q8_WARPS, b1 - w);
        const int qb     = w + wid;
        if (qb < b1) {
            half   d_q = __float2half_rn(0.0f);
            int8_t q_i = 0;
            ggml_cuda_ar_q8_quant_block<T_dst, rot>(sendbuf, (size_t) qb, (size_t) count, lane, d_q, q_i);
            s_qs[wid * 32 + lane] = q_i;
            if (lane == 0) {
                s_d[wid] = d_q;
            }
        }
        __syncthreads();

        if (tid < active * 2) {
            const size_t qoff = (size_t) w * 32 + (size_t) tid * 16;
            ggml_cuda_memcpy_1<16>(&out_qs[qoff], &s_qs[tid * 16]);
        } else if (active == AR_Q8_WARPS && tid == AR_Q8_WARPS * 2) {
            ggml_cuda_memcpy_1<16>(&out_d[w], &s_d[0]);
        } else if (active < AR_Q8_WARPS && tid >= active * 2 && tid < active * 3) {
            const int di = tid - active * 2;
            ggml_cuda_memcpy_1<2>(&out_d[w + di], &s_d[di]);
        }
        __syncthreads();
    }

    // Wait for empty-CTA edge case or completed last wave before signaling.
    if (b0 >= b1) {
        __syncthreads();
    }

    // Phase 2: signal arrival and spin until peer's arrival token matches.
    if (tid == 0) {
        uint32_t       * my_slot    = arrival_out + bid * ARRIVAL_WORDS;
        const uint32_t * other_slot = arrival_in  + bid * ARRIVAL_WORDS;

        ggml_cuda_ar_q8_store_release_sys(my_slot, next_tok);

        int            timed_out = 0;
        const uint64_t t0        = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
        const uint32_t err_code  = dev_counter_mine != nullptr ? GGML_CUDA_AR_ERR_LOCKSTEP : GGML_CUDA_AR_ERR_CHUNKED;
        int spins = 0;
        while (ggml_cuda_ar_q8_load_relaxed_sys(other_slot) != next_tok) {
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, err_code)) {
                timed_out = 1;
                break;
            }
#ifdef GGML_USE_HIP
            if (spins < 32) {
                __builtin_amdgcn_s_sleep(4);
            } else if (spins < 128) {
                __builtin_amdgcn_s_sleep(16);
            } else {
                __builtin_amdgcn_s_sleep(40);
            }
            ++spins;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(spins < 32 ? 100u : (spins < 128 ? 400u : 1000u));
            ++spins;
#else
            GGML_UNUSED(spins);
            NO_DEVICE_CODE;
#endif
        }

        ggml_cuda_ar_q8_fence_sys();
        s_timed_out = timed_out;
    }

    __syncthreads();

    if (s_timed_out) {
        return;
    }

    // Phase 3: load peer Q8_0 blocks bypassing L1, round local through identical Q8_0, and sum.
    for (int w = b0; w < b1; w += AR_Q8_WARPS) {
        const int active = min(AR_Q8_WARPS, b1 - w);
        const int qb     = w + wid;

        if (tid < active * 2) {
            const size_t qoff = (size_t) w * 32 + (size_t) tid * 16;
            ggml_cuda_ar_q8_load_cv<16>(&s_qs[tid * 16], &in_qs[qoff]);
        } else if (active == AR_Q8_WARPS && tid == AR_Q8_WARPS * 2) {
            ggml_cuda_ar_q8_load_cv<16>(&s_d[0], &in_d[w]);
        } else if (active < AR_Q8_WARPS && tid >= active * 2 && tid < active * 3) {
            const int di = tid - active * 2;
            ggml_cuda_ar_q8_load_cv<2>(&s_d[di], &in_d[w + di]);
        }

        half   my_d = __float2half_rn(0.0f);
        int8_t my_q = 0;
        if (qb < b1) {
            ggml_cuda_ar_q8_quant_block<T_dst, rot>(sendbuf, (size_t) qb, (size_t) count, lane, my_d, my_q);
        }
        __syncthreads();

        if (qb < b1) { // warp-uniform: the inverse rotation below needs all 32 lanes
            const size_t idx = (size_t) qb * 32 + (size_t) lane;
            const float  a   = __half2float(my_d) * static_cast<float>(my_q);
            const float  b   = __half2float(s_d[wid]) * static_cast<float>(s_qs[wid * 32 + lane]);
            float        sum = ggml_cuda_ar_q8_fadd_rn(a, b);
            if constexpr (rot) {
                sum = ggml_cuda_ar_q8_rot32<true>(sum, lane);
            }
            if (idx < (size_t) count) {
                recvbuf[idx] = ggml_cuda_cast<T_dst>(sum);
            }
        }
        __syncthreads();
    }
}

template <typename T_dst, bool rot>
static __global__ void __launch_bounds__(AR_Q8_THREADS) ggml_cuda_ar_q8_quantize_kernel(
        const T_dst * __restrict__ src,
        uint8_t     * __restrict__ dst_soa,
        size_t                     ne) {
    alignas(16) __shared__ int8_t s_qs[AR_Q8_WARPS * 32];

    const size_t n_q8_blocks = ggml_cuda_ar_q8_num_blocks(ne);
    int8_t * out_qs = reinterpret_cast<int8_t *>(dst_soa);
    half   * out_d  = reinterpret_cast<half *>(out_qs + n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);

    const size_t gwid   = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t gwarps = ((size_t) gridDim.x * blockDim.x) >> 5;
    const int    wid    = threadIdx.x >> 5;
    const int    lane   = threadIdx.x & 31;

    for (size_t qb = gwid; qb < n_q8_blocks; qb += gwarps) {
        half   d_q = __float2half_rn(0.0f);
        int8_t q_i = 0;
        ggml_cuda_ar_q8_quant_block<T_dst, rot>(src, qb, ne, lane, d_q, q_i);
        s_qs[wid * 32 + lane] = q_i;
        __syncwarp();
        if (lane < 2) {
            ggml_cuda_memcpy_1<16>(&out_qs[qb * 32 + (size_t) lane * 16], &s_qs[wid * 32 + lane * 16]);
        }
        if (lane == 0) {
            out_d[qb] = d_q;
        }
    }
}

template <typename T_dst>
static __global__ void __launch_bounds__(AR_Q8_THREADS) ggml_cuda_ar_q8_add_kernel(
        T_dst         * __restrict__ dst,
        const uint8_t * __restrict__ my_soa,
        const uint8_t * __restrict__ peer_soa,
        size_t                       ne) {
    const size_t   n_q8_blocks = ggml_cuda_ar_q8_num_blocks(ne);
    const int8_t * my_qs       = reinterpret_cast<const int8_t *>(my_soa);
    const half   * my_d        = reinterpret_cast<const half *>(my_qs + n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);
    const int8_t * pe_qs       = reinterpret_cast<const int8_t *>(peer_soa);
    const half   * pe_d        = reinterpret_cast<const half *>(pe_qs + n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);

    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nt  = (size_t) gridDim.x * blockDim.x;
    for (size_t i = tid; i < ne; i += nt) {
        const size_t qb = i >> 5;
        const float  a  = __half2float(my_d[qb]) * static_cast<float>(my_qs[i]);
        const float  b  = __half2float(pe_d[qb]) * static_cast<float>(pe_qs[i]);
        dst[i]          = ggml_cuda_cast<T_dst>(ggml_cuda_ar_q8_fadd_rn(a, b));
    }
}

// Rotated variant of the add kernel: one warp per Q8 block (the inverse rotation mixes the 32 lanes of a block).
template <typename T_dst>
static __global__ void __launch_bounds__(AR_Q8_THREADS) ggml_cuda_ar_q8_add_rot_kernel(
        T_dst         * __restrict__ dst,
        const uint8_t * __restrict__ my_soa,
        const uint8_t * __restrict__ peer_soa,
        size_t                       ne) {
    const size_t   n_q8_blocks = ggml_cuda_ar_q8_num_blocks(ne);
    const int8_t * my_qs       = reinterpret_cast<const int8_t *>(my_soa);
    const half   * my_d        = reinterpret_cast<const half *>(my_qs + n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);
    const int8_t * pe_qs       = reinterpret_cast<const int8_t *>(peer_soa);
    const half   * pe_d        = reinterpret_cast<const half *>(pe_qs + n_q8_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE);

    const size_t gwid   = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t gwarps = ((size_t) gridDim.x * blockDim.x) >> 5;
    const int    lane   = threadIdx.x & 31;
    for (size_t qb = gwid; qb < n_q8_blocks; qb += gwarps) {
        const size_t i = qb * 32 + (size_t) lane; // qs holds n_q8_blocks * 32 entries (tail padded), so i is in bounds
        const float  a = __half2float(my_d[qb]) * static_cast<float>(my_qs[i]);
        const float  b = __half2float(pe_d[qb]) * static_cast<float>(pe_qs[i]);
        const float  s = ggml_cuda_ar_q8_rot32<true>(ggml_cuda_ar_q8_fadd_rn(a, b), lane);
        if (i < ne) {
            dst[i] = ggml_cuda_cast<T_dst>(s);
        }
    }
}

void ggml_cuda_ar_q8_grid(
        size_t count,
        int  * n_blocks_out,
        int  * block_threads_out) {
    const size_t n_q8_blocks = ggml_cuda_ar_q8_num_blocks(count);
    const size_t n_waves8    = (n_q8_blocks + (size_t) AR_Q8_WARPS - 1) / (size_t) AR_Q8_WARPS;
    const int    n_blocks    = static_cast<int>(std::max<size_t>(1, std::min<size_t>(
        GGML_CUDA_AR_Q8_MAX_BLOCKS, n_waves8)));
    *n_blocks_out      = n_blocks;
    *block_threads_out = AR_Q8_THREADS;
}

void ggml_cuda_ar_q8_launch(
        ggml_type        input_type,
        const void     * sendbuf,
        void           * recvbuf,
        void           * stage_out,
        const void     * stage_in,
        int              count,
        uint32_t       * dev_counter_mine,
        uint32_t         host_token,
        uint32_t       * arrival_out,
        const uint32_t * arrival_in,
        uint64_t         timeout_ns,
        uint32_t       * err_mine,
        cudaStream_t     stream) {
    int n_blocks = 1;
    int block_threads = AR_Q8_THREADS;
    ggml_cuda_ar_q8_grid(static_cast<size_t>(count), &n_blocks, &block_threads);

    const bool rot = ggml_cuda_ar_q8_rot_enabled();
#define LAUNCH_AR_Q8_R(T_dst, ROT) \
    ggml_cuda_ar_q8_kernel<T_dst, ROT><<<dim3(n_blocks), dim3(block_threads), 0, stream>>>( \
        reinterpret_cast<const T_dst *>(sendbuf), \
        reinterpret_cast<T_dst *>(recvbuf), \
        reinterpret_cast<uint8_t *>(stage_out), \
        reinterpret_cast<const uint8_t *>(stage_in), \
        count, \
        dev_counter_mine, \
        host_token, \
        arrival_out, \
        arrival_in, \
        timeout_ns, \
        err_mine)
#define LAUNCH_AR_Q8(T_dst) do { if (rot) { LAUNCH_AR_Q8_R(T_dst, true); } else { LAUNCH_AR_Q8_R(T_dst, false); } } while (0)

    switch (input_type) {
        case GGML_TYPE_F32:  LAUNCH_AR_Q8(float);       break;
        case GGML_TYPE_F16:  LAUNCH_AR_Q8(half);        break;
        case GGML_TYPE_BF16: LAUNCH_AR_Q8(nv_bfloat16); break;
        default: GGML_ASSERT(false);
    }

#undef LAUNCH_AR_Q8
#undef LAUNCH_AR_Q8_R
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ar_q8_quantize_launch(
        ggml_type    input_type,
        const void * src,
        void       * dst_soa,
        size_t       ne,
        cudaStream_t stream) {
    const size_t n_q8_blocks = ggml_cuda_ar_q8_num_blocks(ne);
    const size_t n_threads   = n_q8_blocks * 32;
    int n_blocks = static_cast<int>((n_threads + AR_Q8_THREADS - 1) / AR_Q8_THREADS);
    n_blocks = std::max(1, std::min(n_blocks, 1024));

    const bool rot = ggml_cuda_ar_q8_rot_enabled();
#define LAUNCH_Q8_QUANT_R(T_dst, ROT) \
    ggml_cuda_ar_q8_quantize_kernel<T_dst, ROT><<<n_blocks, AR_Q8_THREADS, 0, stream>>>( \
        reinterpret_cast<const T_dst *>(src), \
        reinterpret_cast<uint8_t *>(dst_soa), \
        ne)
#define LAUNCH_Q8_QUANT(T_dst) do { if (rot) { LAUNCH_Q8_QUANT_R(T_dst, true); } else { LAUNCH_Q8_QUANT_R(T_dst, false); } } while (0)

    switch (input_type) {
        case GGML_TYPE_F32:  LAUNCH_Q8_QUANT(float);       break;
        case GGML_TYPE_F16:  LAUNCH_Q8_QUANT(half);        break;
        case GGML_TYPE_BF16: LAUNCH_Q8_QUANT(nv_bfloat16); break;
        default: GGML_ASSERT(false);
    }

#undef LAUNCH_Q8_QUANT
#undef LAUNCH_Q8_QUANT_R
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ar_q8_add_launch(
        ggml_type    dst_type,
        void       * dst,
        const void * my_soa,
        const void * peer_soa,
        size_t       ne,
        cudaStream_t stream) {
    int n_blocks = static_cast<int>((ne + AR_Q8_THREADS - 1) / AR_Q8_THREADS);
    n_blocks = std::max(1, std::min(n_blocks, 1024));

    const bool rot = ggml_cuda_ar_q8_rot_enabled();
    if (rot) { // one warp per Q8 block
        const size_t n_q8_threads = ggml_cuda_ar_q8_num_blocks(ne) * 32;
        n_blocks = static_cast<int>(std::max<size_t>(1, std::min<size_t>((n_q8_threads + AR_Q8_THREADS - 1) / AR_Q8_THREADS, 1024)));
    }
#define LAUNCH_Q8_ADD_R(KERNEL, T_dst) \
    KERNEL<T_dst><<<n_blocks, AR_Q8_THREADS, 0, stream>>>( \
        reinterpret_cast<T_dst *>(dst), \
        reinterpret_cast<const uint8_t *>(my_soa), \
        reinterpret_cast<const uint8_t *>(peer_soa), \
        ne)
#define LAUNCH_Q8_ADD(T_dst) do { if (rot) { LAUNCH_Q8_ADD_R(ggml_cuda_ar_q8_add_rot_kernel, T_dst); } else { LAUNCH_Q8_ADD_R(ggml_cuda_ar_q8_add_kernel, T_dst); } } while (0)

    switch (dst_type) {
        case GGML_TYPE_F32:  LAUNCH_Q8_ADD(float);       break;
        case GGML_TYPE_F16:  LAUNCH_Q8_ADD(half);        break;
        case GGML_TYPE_BF16: LAUNCH_Q8_ADD(nv_bfloat16); break;
        default: GGML_ASSERT(false);
    }

#undef LAUNCH_Q8_ADD
#undef LAUNCH_Q8_ADD_R
    CUDA_CHECK(cudaGetLastError());
}

#else // defined(GGML_USE_MUSA)

bool ggml_cuda_ar_q8_rot_enabled() {
    return false;
}
void ggml_cuda_ar_q8_grid(size_t, int * n_blocks_out, int * block_threads_out) {
    *n_blocks_out      = 1;
    *block_threads_out = 256;
}
void ggml_cuda_ar_q8_launch(
        ggml_type, const void *, void *, void *, const void *, int,
        uint32_t *, uint32_t, uint32_t *, const uint32_t *, uint64_t, uint32_t *, cudaStream_t) {
}
void ggml_cuda_ar_q8_quantize_launch(ggml_type, const void *, void *, size_t, cudaStream_t) {
}
void ggml_cuda_ar_q8_add_launch(ggml_type, void *, const void *, const void *, size_t, cudaStream_t) {
}

#endif // !defined(GGML_USE_MUSA)
