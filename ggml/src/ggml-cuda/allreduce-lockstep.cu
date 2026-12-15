#include "allreduce-lockstep.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"

#include <algorithm>
#include <cstring>
#include <type_traits>

// System-scope release store to mapped pinned host memory.
static __device__ __forceinline__ void ggml_cuda_ar_ls_store_release_sys(uint32_t * p, uint32_t val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(val) : "memory");
#else
    __threadfence_system();
    *(volatile uint32_t *) p = val;
    __threadfence_system();
#endif
}

// System-scope relaxed load from mapped pinned host memory (used inside the
// spin loop so each poll avoids a full system fence).
static __device__ __forceinline__ uint32_t ggml_cuda_ar_ls_load_relaxed_sys(const uint32_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(p));
    return val;
#else
    return *(const volatile uint32_t *) p;
#endif
}

// System-scope acquire fence executed once after the spin exits, strictly
// before __syncthreads() so every thread in the CTA causally observes host_other.
static __device__ __forceinline__ void ggml_cuda_ar_ls_fence_acq_rel_sys() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

// Cache-bypassing global load (.cv) for Phase 3 reads from mapped pinned host
// memory, preventing stale L1 reads across slot reuses.
template <int nbytes>
static __device__ __forceinline__ void ggml_cuda_ar_ls_load_cv(void * __restrict__ dst, const void * __restrict__ src) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if constexpr (nbytes == 16) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src));
        memcpy(dst, &v, 16);
    } else if constexpr (nbytes == 8) {
        uint2 v;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(src));
        memcpy(dst, &v, 8);
    } else if constexpr (nbytes == 4) {
        uint32_t v;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(src));
        memcpy(dst, &v, 4);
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

// Capture-safe 2-GPU chunked AllReduce kernel.
// No host-provided token argument: each (slot, rank, block) owns a monotonic
// uint32_t counter in local GPU VRAM (dev_counter_mine[bid]), avoiding a
// non-posted PCIe read before signalling and staying invariant across CUDA
// graph replays.
template <typename T_dst, typename T_wire, bool L2PF = false, bool P2P_SPIN = false>
static __global__ void ggml_cuda_ar_lockstep_kernel(
        const T_dst    *              sendbuf,
        T_dst          *              recvbuf,
        T_wire         * __restrict__ host_mine,
        const T_wire   * __restrict__ host_other,
        int                           count,
        uint32_t       * __restrict__ dev_counter_mine,
        uint32_t       *              arrival_mine,
        const uint32_t *              arrival_other,
        uint64_t                      timeout_ns,
        uint32_t       *              err_mine,
        int                           n_ar_blocks,
        ggml_cuda_ar_l2pf_desc        pf_desc) {

    const int bid = blockIdx.x;
    if constexpr (L2PF) {
        if (bid >= n_ar_blocks) {
            ggml_cuda_ar_l2pf_run(pf_desc, bid - n_ar_blocks, gridDim.x - n_ar_blocks);
            return;
        }
    }

    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_WORDS = (int) (GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE / sizeof(uint32_t));
    constexpr uintptr_t VEC_ALIGN_MASK = sizeof(T_wire) * ELEMS_PER_VEC - 1;

    const int  tid       = threadIdx.x;
    const int  nt        = blockDim.x;
    const int  gtid      = bid * nt + tid;
    const int  gnt       = (L2PF ? n_ar_blocks : (int) gridDim.x) * nt;
    const int  count_vec = count / ELEMS_PER_VEC;
    const int  tail      = count_vec * ELEMS_PER_VEC;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(sendbuf) | reinterpret_cast<uintptr_t>(recvbuf)) & VEC_ALIGN_MASK) == 0;

    // Advance this (slot, rank, block) monotonic counter in local VRAM; single
    // writer on a FIFO stream, unsigned wrap is well-defined and safe with !=.
    uint32_t next_tok = 0;
    if (tid == 0) {
        next_tok = dev_counter_mine[bid] + 1u;
        dev_counter_mine[bid] = next_tok;
    }

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) as max-width vectors.
    for (int i = gtid; i < count_vec; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        alignas(16) T_wire wire[ELEMS_PER_VEC];
        if constexpr (std::is_same_v<T_dst, T_wire>) {
            if (aligned16) {
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &sendbuf[off]);
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = sendbuf[off + k];
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
    }
    if (bid == 0 && tid < count - tail) {
        host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
    }

    // Wait for all threads in this CTA to issue Phase 1 stores.
    __syncthreads();

    // Phase 2: thread 0 publishes next_tok with system-scope release, spins on
    // peer's counter with backoff, then acquires strictly BEFORE __syncthreads().
    // A bounded wait (timeout_ns > 0) that expires skips Phase 3 for the block.
    __shared__ int s_timed_out;
    if (tid == 0) {
        uint32_t       * my_slot    = arrival_mine  + bid * ARRIVAL_WORDS;
        const uint32_t * other_slot = arrival_other + bid * ARRIVAL_WORDS;

        ggml_cuda_ar_ls_store_release_sys(my_slot, next_tok);

        int            timed_out = 0;
        const uint64_t t0        = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
        int spins = 0;
        while (ggml_cuda_ar_ls_load_relaxed_sys(other_slot) != next_tok) {
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                timed_out = 1;
                break;
            }
#ifdef GGML_USE_HIP
            // s_sleep needs a constant argument
            if (spins < 32) {
                __builtin_amdgcn_s_sleep(4);
            } else if (spins < 128) {
                __builtin_amdgcn_s_sleep(16);
            } else {
                __builtin_amdgcn_s_sleep(40);
            }
            ++spins;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            if constexpr (P2P_SPIN) {
                // Polling local VRAM (zero PCIe read traffic): tight-spin first 128 polls to cut wake latency.
                if (spins >= 128) {
                    __nanosleep(spins < 256 ? 32u : (spins < 512 ? 256u : 1000u));
                }
            } else {
                __nanosleep(spins < 32 ? 100u : (spins < 128 ? 400u : 1000u));
            }
            if (spins < 512) {
                ++spins;
            }
#else
            GGML_UNUSED(spins);
            NO_DEVICE_CODE;
#endif
        }

        ggml_cuda_ar_ls_fence_acq_rel_sys();
        s_timed_out = timed_out;
    }

    __syncthreads();

    if (s_timed_out) {
        return; // peer never arrived: recvbuf keeps the local partial, host aborts on the error word
    }

    // Phase 3: load peer T_wire vectors bypassing L1, round local sendbuf
    // through T_wire for bit-equivalence, sum in FP32, and store to recvbuf.
    for (int i = gtid; i < count_vec; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        alignas(16) T_wire peer_wire[ELEMS_PER_VEC];
        ggml_cuda_ar_ls_load_cv<sizeof(peer_wire)>(peer_wire, &host_other[off]);
        if constexpr (std::is_same_v<T_dst, T_wire>) {
            if (aligned16) {
                alignas(16) T_dst local_vec[ELEMS_PER_VEC];
                alignas(16) T_dst out_vec[ELEMS_PER_VEC];
                ggml_cuda_memcpy_1<sizeof(local_vec)>(local_vec, &sendbuf[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    out_vec[k] = ggml_cuda_cast<T_dst>(
                        ggml_cuda_cast<float>(local_vec[k]) + ggml_cuda_cast<float>(peer_wire[k]));
                }
                ggml_cuda_memcpy_1<sizeof(out_vec)>(&recvbuf[off], out_vec);
            } else {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                        ggml_cuda_cast<float>(sendbuf[off + k]) + ggml_cuda_cast<float>(peer_wire[k]));
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(peer_wire[k]));
            }
        }
    }
    if (bid == 0 && tid < count - tail) {
        T_wire peer_val;
        ggml_cuda_ar_ls_load_cv<sizeof(T_wire)>(&peer_val, &host_other[tail + tid]);
        const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(peer_val));
    }
}

void ggml_cuda_ar_lockstep_grid(
        size_t chunk_elems,
        size_t wire_elem_bytes,
        int  * n_blocks_out,
        int  * block_threads_out,
        bool   is_p2p) {
    const size_t wire_bytes = chunk_elems * wire_elem_bytes;
    int n_blocks = 1;
    int block_threads = 512;
    if (is_p2p) {
        // Multi-block posted P2P push improves PCIe write parallelism even at 10-40 KiB decode sizes.
        n_blocks = wire_bytes <= 16384 ? 4 : GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;
        block_threads = 256;
    } else if (wire_bytes > 32768) {
        // 24 KiB per block above 32 KiB: 36-40 KiB -> 2, 80-84 KiB -> 4, >= 192 KiB -> 8.
        const size_t blocks_needed = (wire_bytes + 24575) / 24576;
        n_blocks = static_cast<int>(std::min<size_t>(
            std::max<size_t>(blocks_needed, 2), GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS));
        block_threads = 256;
    }
    *n_blocks_out      = n_blocks;
    *block_threads_out = block_threads;
}

void ggml_cuda_ar_lockstep_launch_l2pf(
        ggml_type                      input_type,
        bool                           use_bf16,
        const void                   * sendbuf,
        void                         * recvbuf,
        void                         * host_mine,
        const void                   * host_other,
        int                            count,
        uint32_t                     * dev_counter_mine,
        uint32_t                     * arrival_mine,
        const uint32_t               * arrival_other,
        uint64_t                       timeout_ns,
        uint32_t                     * err_mine,
        const ggml_cuda_ar_l2pf_desc * pf_desc,
        int                            n_pf_blocks,
        cudaStream_t                   stream,
        bool                           is_p2p) {
    const size_t wire_elem_bytes = use_bf16 ? sizeof(nv_bfloat16) : ggml_type_size(input_type);
    int n_blocks = 1;
    int block_threads = 256;
    ggml_cuda_ar_lockstep_grid(static_cast<size_t>(count), wire_elem_bytes, &n_blocks, &block_threads, is_p2p);

    const bool use_l2pf = pf_desc != nullptr &&
                          pf_desc->mode != GGML_CUDA_AR_L2PF_NONE &&
                          n_pf_blocks > 0;
    const ggml_cuda_ar_l2pf_desc desc = use_l2pf ? *pf_desc : ggml_cuda_ar_l2pf_desc{};
    const int total_blocks = use_l2pf ? (n_blocks + n_pf_blocks) : n_blocks;

#define LAUNCH_AR_LOCKSTEP_IMPL(T_dst, T_wire, L2PF_FLAG, P2P_FLAG) \
    ggml_cuda_ar_lockstep_kernel<T_dst, T_wire, L2PF_FLAG, P2P_FLAG><<<dim3(total_blocks), dim3(block_threads), 0, stream>>>( \
        reinterpret_cast<const T_dst *>(sendbuf), \
        reinterpret_cast<T_dst *>(recvbuf), \
        reinterpret_cast<T_wire *>(host_mine), \
        reinterpret_cast<const T_wire *>(host_other), \
        count, \
        dev_counter_mine, \
        arrival_mine, \
        arrival_other, \
        timeout_ns, \
        err_mine, \
        n_blocks, \
        desc)

#define LAUNCH_AR_LOCKSTEP(T_dst, T_wire) \
    do { \
        if (use_l2pf) { \
            if (is_p2p) { LAUNCH_AR_LOCKSTEP_IMPL(T_dst, T_wire, true, true); } \
            else        { LAUNCH_AR_LOCKSTEP_IMPL(T_dst, T_wire, true, false); } \
        } else { \
            if (is_p2p) { LAUNCH_AR_LOCKSTEP_IMPL(T_dst, T_wire, false, true); } \
            else        { LAUNCH_AR_LOCKSTEP_IMPL(T_dst, T_wire, false, false); } \
        } \
    } while (0)

    if (use_bf16) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        LAUNCH_AR_LOCKSTEP(float, nv_bfloat16);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  LAUNCH_AR_LOCKSTEP(float,       float);       break;
            case GGML_TYPE_F16:  LAUNCH_AR_LOCKSTEP(half,        half);        break;
            case GGML_TYPE_BF16: LAUNCH_AR_LOCKSTEP(nv_bfloat16, nv_bfloat16); break;
            default: GGML_ASSERT(false);
        }
    }

#undef LAUNCH_AR_LOCKSTEP
#undef LAUNCH_AR_LOCKSTEP_IMPL
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ar_lockstep_launch(
        ggml_type        input_type,
        bool             use_bf16,
        const void     * sendbuf,
        void           * recvbuf,
        void           * host_mine,
        const void     * host_other,
        int              count,
        uint32_t       * dev_counter_mine,
        uint32_t       * arrival_mine,
        const uint32_t * arrival_other,
        uint64_t         timeout_ns,
        uint32_t       * err_mine,
        cudaStream_t     stream) {
    ggml_cuda_ar_lockstep_launch_l2pf(
        input_type, use_bf16, sendbuf, recvbuf, host_mine, host_other,
        count, dev_counter_mine, arrival_mine, arrival_other,
        timeout_ns, err_mine, nullptr, 0, stream);
}

#else // defined(GGML_USE_MUSA)

void ggml_cuda_ar_lockstep_grid(size_t, size_t, int * n_blocks_out, int * block_threads_out, bool) {
    *n_blocks_out      = 1;
    *block_threads_out = 256;
}

void ggml_cuda_ar_lockstep_launch_l2pf(
        ggml_type, bool, const void *, void *, void *, const void *, int,
        uint32_t *, uint32_t *, const uint32_t *, uint64_t, uint32_t *,
        const ggml_cuda_ar_l2pf_desc *, int, cudaStream_t, bool) {
    GGML_ABORT("allreduce-lockstep: unsupported on MUSA");
}

void ggml_cuda_ar_lockstep_launch(
        ggml_type, bool, const void *, void *, void *, const void *, int,
        uint32_t *, uint32_t *, const uint32_t *, uint64_t, uint32_t *, cudaStream_t) {
    GGML_ABORT("allreduce-lockstep: unsupported on MUSA");
}

#endif // !defined(GGML_USE_MUSA)
