#include "allreduce-mapped.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <type_traits>

// Device-scope acquire/release helpers for the local VRAM generation counter.
static __device__ __forceinline__ uint64_t ggml_cuda_ar_mapped_load_acquire_gpu_u64(const uint64_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(p) : "memory");
    return val;
#else
    const uint64_t val = *(const volatile uint64_t *) p;
    __threadfence();
    return val;
#endif
}

static __device__ __forceinline__ void ggml_cuda_ar_mapped_store_release_gpu_u64(uint64_t * p, uint64_t val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(val) : "memory");
#else
    __threadfence();
    *(volatile uint64_t *) p = val;
    __threadfence();
#endif
}

// System-scope release store / relaxed load / acquire fence for mapped pinned host memory.
static __device__ __forceinline__ void ggml_cuda_ar_mapped_store_release_sys_u64(uint64_t * p, uint64_t val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(val) : "memory");
#else
    __threadfence_system();
    *(volatile uint64_t *) p = val;
    __threadfence_system();
#endif
}

static __device__ __forceinline__ uint64_t ggml_cuda_ar_mapped_load_relaxed_sys_u64(const uint64_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint64_t val;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(p));
    return val;
#else
    return *(const volatile uint64_t *) p;
#endif
}

static __device__ __forceinline__ void ggml_cuda_ar_mapped_fence_acq_rel_sys() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

// Cache-bypassing global load (.cv) so Phase 3 reads from mapped pinned host memory
// never observe stale L1 lines across ring slot wraparound.
template <int nbytes>
static __device__ __forceinline__ void ggml_cuda_ar_mapped_load_cv(void * __restrict__ dst, const void * __restrict__ src) {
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

// Whole-step in-graph zero-copy mapped-host AllReduce kernel.
//
// Synchronization invariant:
//   - Both GPUs run identical sequences of mapped AllReduce chunks on their respective
//     FIFO streams.  Every chunk advances dev_state->gen by +1 once all CTAs retire.
//   - Because kernel K+1 on a CUDA stream cannot begin until all CTAs of kernel K have
//     retired, every CTA of kernel K observes the exact same generation `s_gen = gen + 1`
//     and selects `slot = s_gen & (RING_SLOTS - 1)`.
//   - A GPU cannot enter generation `g + 2` before completing Phase 2 of generation `g + 1`,
//     which requires observing the peer's arrival at `g + 1`, which the peer only publishes
//     after retiring generation `g`.  With RING_SLOTS == 4 (>= 2), a slot is never overwritten
//     while the peer is still reading it, even across single-AR graphs, odd-AR graphs,
//     multi-chunk ARs, variable CTA counts, or back-to-back zero-sync graph replays.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_mapped_kernel(
        const T_dst                   *              sendbuf,
        T_dst                         *              recvbuf,
        uint8_t                       * __restrict__ stage_mine_base,
        const uint8_t                 * __restrict__ stage_peer_base,
        size_t                                       slot_bytes,
        uint8_t                       *              arrival_base,
        int                                          rank,
        int                                          count,
        ggml_cuda_ar_mapped_dev_state *              dev_state,
        uint64_t                                     timeout_ns,
        uint32_t                      *              err_mine) {

    constexpr int       ELEMS_PER_VEC  = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr uintptr_t VEC_ALIGN_MASK = sizeof(T_wire) * ELEMS_PER_VEC - 1;
    constexpr size_t    ARR_RANK_BYTES = (size_t) GGML_CUDA_AR_MAPPED_MAX_BLOCKS * GGML_CUDA_AR_MAPPED_ARRIVAL_STRIDE;
    constexpr size_t    ARR_SLOT_BYTES = 2u * ARR_RANK_BYTES;

    const int  tid       = threadIdx.x;
    const int  nt        = blockDim.x;
    const int  bid       = blockIdx.x;
    const int  gtid      = bid * nt + tid;
    const int  gnt       = gridDim.x * nt;
    const int  count_vec = count / ELEMS_PER_VEC;
    const int  tail      = count_vec * ELEMS_PER_VEC;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(sendbuf) | reinterpret_cast<uintptr_t>(recvbuf)) & VEC_ALIGN_MASK) == 0;

    __shared__ uint64_t s_gen;
    __shared__ int      s_aborted;
    __shared__ int      s_timed_out;
    if (tid == 0) {
        s_aborted   = (atomicAdd(&dev_state->aborted, 0u) != 0u) ? 1 : 0;
        s_gen       = s_aborted ? 0ull : (ggml_cuda_ar_mapped_load_acquire_gpu_u64(&dev_state->gen) + 1ull);
        s_timed_out = 0;
    }
    __syncthreads();

    if (s_aborted) {
        // An earlier AR timed out: do not write host_mine/arrival or advance gen, preventing
        // ring wraparound over a stalled peer's slot inside an in-flight CUDA graph.
        return;
    }

    const uint64_t gen  = s_gen;
    const uint32_t slot = static_cast<uint32_t>(gen & (uint64_t) (GGML_CUDA_AR_MAPPED_RING_SLOTS - 1));

    T_wire       * host_mine  = reinterpret_cast<T_wire *>(stage_mine_base + (size_t) slot * slot_bytes);
    const T_wire * host_other = reinterpret_cast<const T_wire *>(stage_peer_base + (size_t) slot * slot_bytes);

    // Phase 1: cast/copy local partial sendbuf -> mapped host staging buffer for this slot.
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

    // Ensure all threads in this CTA issued their Phase 1 stores before publishing arrival.
    __syncthreads();

    // Phase 2: thread 0 publishes monotonic generation `gen` to mapped host memory with
    // system-scope release, spins on peer's arrival line, and executes a system-scope
    // acquire fence strictly before __syncthreads().
    if (tid == 0) {
        const int peer = 1 - rank;
        uint64_t * my_flag = reinterpret_cast<uint64_t *>(
            arrival_base + (size_t) slot * ARR_SLOT_BYTES + (size_t) rank * ARR_RANK_BYTES +
            (size_t) bid * GGML_CUDA_AR_MAPPED_ARRIVAL_STRIDE);
        const uint64_t * peer_flag = reinterpret_cast<const uint64_t *>(
            arrival_base + (size_t) slot * ARR_SLOT_BYTES + (size_t) peer * ARR_RANK_BYTES +
            (size_t) bid * GGML_CUDA_AR_MAPPED_ARRIVAL_STRIDE);

        ggml_cuda_ar_mapped_store_release_sys_u64(my_flag, gen);

        int            timed_out = 0;
        const uint64_t t0        = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
        int            spins     = 0;
        while (ggml_cuda_ar_mapped_load_relaxed_sys_u64(peer_flag) != gen) {
            if (timeout_ns != 0 && atomicAdd(&dev_state->aborted, 0u) != 0u) {
                timed_out = 1;
                break;
            }
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_MAPPED)) {
                atomicExch(&dev_state->aborted, 1u);
                timed_out = 1;
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(spins < 32 ? 100u : (spins < 128 ? 400u : 1000u));
            ++spins;
#else
            GGML_UNUSED(spins);
            NO_DEVICE_CODE;
#endif
        }

        ggml_cuda_ar_mapped_fence_acq_rel_sys();
        s_timed_out = timed_out;
    }

    __syncthreads();

    // Phase 3: read peer's staged vectors bypassing L1 (.cv), sum with local partial
    // (rounded through T_wire when T_wire != T_dst for cross-GPU bit-exactness), write recvbuf.
    if (!s_timed_out) {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire peer_wire[ELEMS_PER_VEC];
            ggml_cuda_ar_mapped_load_cv<sizeof(peer_wire)>(peer_wire, &host_other[off]);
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
            ggml_cuda_ar_mapped_load_cv<sizeof(T_wire)>(&peer_val, &host_other[tail + tid]);
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(peer_val));
        }
    }

    // Phase 4: CTA retirement barrier.  Always resets blocks_retired cleanly; only advances
    // dev_state->gen when no CTA timed out/aborted so the 4-slot ring never wraps over a stalled peer.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&dev_state->blocks_retired, 1u);
        if (prev == static_cast<uint32_t>(gridDim.x - 1)) {
            atomicExch(&dev_state->blocks_retired, 0u);
            if (!s_timed_out && atomicAdd(&dev_state->aborted, 0u) == 0u) {
                ggml_cuda_ar_mapped_store_release_gpu_u64(&dev_state->gen, gen);
            }
        }
    }
}

bool ggml_cuda_ar_mapped_init(
        ggml_cuda_ar_mapped_state * state,
        const int                   devices[2],
        size_t                      slot_bytes,
        char                      * diag_buf,
        size_t                      diag_cap) {
    *state = {};
    state->devices[0] = devices[0];
    state->devices[1] = devices[1];
    state->slot_bytes = slot_bytes;
    if (diag_buf && diag_cap > 0) {
        diag_buf[0] = '\0';
    }

    if (devices[0] == devices[1]) {
        if (diag_buf && diag_cap > 0) {
            std::snprintf(diag_buf, diag_cap, "identical device IDs (%d)", devices[0]);
        }
        return false;
    }

    if (slot_bytes < 16 || (slot_bytes & 0xFu) != 0) {
        if (diag_buf && diag_cap > 0) {
            std::snprintf(diag_buf, diag_cap, "slot_bytes (%zu) must be >= 16 and 16-byte aligned", slot_bytes);
        }
        return false;
    }

    // Verify both GPUs support mapping host memory into the device address space.
    for (int i = 0; i < 2; ++i) {
        int can_map = 0;
        cudaError_t err = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, devices[i]);
        if (err != cudaSuccess || can_map == 0) {
            (void) cudaGetLastError();
            if (diag_buf && diag_cap > 0) {
                std::snprintf(diag_buf, diag_cap, "dev %d does not support mapped host memory", devices[i]);
            }
            return false;
        }
    }

    const size_t stage_total = (size_t) GGML_CUDA_AR_MAPPED_RING_SLOTS * slot_bytes;
    const size_t arrival_total =
        (size_t) GGML_CUDA_AR_MAPPED_RING_SLOTS * 2u *
        (size_t) GGML_CUDA_AR_MAPPED_MAX_BLOCKS * GGML_CUDA_AR_MAPPED_ARRIVAL_STRIDE;

    ggml_cuda_set_device(devices[0]);
    for (int r = 0; r < 2; ++r) {
        cudaError_t err = cudaHostAlloc(
            reinterpret_cast<void **>(&state->host_stage[r]),
            stage_total,
            cudaHostAllocPortable | cudaHostAllocMapped);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (diag_buf && diag_cap > 0) {
                std::snprintf(diag_buf, diag_cap, "cudaHostAlloc stage[%d] (%zu bytes) failed: %s",
                              r, stage_total, cudaGetErrorString(err));
            }
            ggml_cuda_ar_mapped_free(state);
            return false;
        }
        std::memset(state->host_stage[r], 0, stage_total);
    }

    {
        cudaError_t err = cudaHostAlloc(
            reinterpret_cast<void **>(&state->host_arrival),
            arrival_total,
            cudaHostAllocPortable | cudaHostAllocMapped);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (diag_buf && diag_cap > 0) {
                std::snprintf(diag_buf, diag_cap, "cudaHostAlloc arrival (%zu bytes) failed: %s",
                              arrival_total, cudaGetErrorString(err));
            }
            ggml_cuda_ar_mapped_free(state);
            return false;
        }
        std::memset(state->host_arrival, 0, arrival_total);
    }

    // Retrieve device-side mapped pointers for each GPU independently (UVA and non-UVA safe)
    // and allocate the 16-byte local VRAM generation state per GPU.
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(devices[d]);
        for (int r = 0; r < 2; ++r) {
            cudaError_t err = cudaHostGetDevicePointer(
                reinterpret_cast<void **>(&state->dev_stage[d][r]), state->host_stage[r], 0);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                if (diag_buf && diag_cap > 0) {
                    std::snprintf(diag_buf, diag_cap, "cudaHostGetDevicePointer stage[%d] on dev %d failed: %s",
                                  r, devices[d], cudaGetErrorString(err));
                }
                ggml_cuda_ar_mapped_free(state);
                return false;
            }
        }
        {
            cudaError_t err = cudaHostGetDevicePointer(
                reinterpret_cast<void **>(&state->dev_arrival[d]), state->host_arrival, 0);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                if (diag_buf && diag_cap > 0) {
                    std::snprintf(diag_buf, diag_cap, "cudaHostGetDevicePointer arrival on dev %d failed: %s",
                                  devices[d], cudaGetErrorString(err));
                }
                ggml_cuda_ar_mapped_free(state);
                return false;
            }
        }
        cudaError_t e1 = cudaMalloc(reinterpret_cast<void **>(&state->dev_state[d]), sizeof(ggml_cuda_ar_mapped_dev_state));
        cudaError_t e2 = e1 == cudaSuccess ? cudaMemset(state->dev_state[d], 0, sizeof(ggml_cuda_ar_mapped_dev_state)) : e1;
        cudaError_t e3 = e2 == cudaSuccess ? cudaDeviceSynchronize() : e2;
        if (e3 != cudaSuccess) {
            (void) cudaGetLastError();
            if (diag_buf && diag_cap > 0) {
                std::snprintf(diag_buf, diag_cap, "VRAM gen state alloc failed on dev %d: %s",
                              devices[d], cudaGetErrorString(e3));
            }
            ggml_cuda_ar_mapped_free(state);
            return false;
        }
    }

    state->enabled = true;
    if (diag_buf && diag_cap > 0) {
        std::snprintf(diag_buf, diag_cap, "devices %d<->%d (%d-slot ring, %zu MiB mapped host/GPU, 16 B VRAM/GPU)",
                      devices[0], devices[1], GGML_CUDA_AR_MAPPED_RING_SLOTS, stage_total >> 20);
    }
    return true;
}

void ggml_cuda_ar_mapped_free(ggml_cuda_ar_mapped_state * state) {
    if (!state) {
        return;
    }
    for (int d = 0; d < 2; ++d) {
        if (state->dev_state[d]) {
            ggml_cuda_set_device(state->devices[d]);
            (void) cudaFree(state->dev_state[d]);
            state->dev_state[d] = nullptr;
        }
        state->dev_arrival[d] = nullptr;
        state->dev_stage[d][0] = nullptr;
        state->dev_stage[d][1] = nullptr;
    }
    if (state->host_arrival) {
        (void) cudaFreeHost(state->host_arrival);
        state->host_arrival = nullptr;
    }
    for (int r = 0; r < 2; ++r) {
        if (state->host_stage[r]) {
            (void) cudaFreeHost(state->host_stage[r]);
            state->host_stage[r] = nullptr;
        }
    }
    state->enabled = false;
}

void ggml_cuda_ar_mapped_grid(
        size_t chunk_elems,
        size_t wire_elem_bytes,
        int  * n_blocks_out,
        int  * block_threads_out) {
    ggml_cuda_ar_lockstep_grid(chunk_elems, wire_elem_bytes, n_blocks_out, block_threads_out);
}

void ggml_cuda_ar_mapped_launch(
        const ggml_cuda_ar_mapped_state * state,
        int                               rank,
        ggml_type                         input_type,
        bool                              use_bf16,
        const void                      * sendbuf,
        void                            * recvbuf,
        int                               count,
        uint64_t                          timeout_ns,
        uint32_t                        * err_mine,
        cudaStream_t                      stream) {
    GGML_ASSERT(state != nullptr && state->enabled);
    GGML_ASSERT(rank == 0 || rank == 1);
    GGML_ASSERT(count > 0);
    const int peer = 1 - rank;

    const size_t wire_elem_bytes = use_bf16 ? sizeof(nv_bfloat16) : ggml_type_size(input_type);
    GGML_ASSERT(static_cast<size_t>(count) * wire_elem_bytes <= state->slot_bytes);
    int n_blocks = 1;
    int block_threads = 256;
    ggml_cuda_ar_mapped_grid(static_cast<size_t>(count), wire_elem_bytes, &n_blocks, &block_threads);

#define LAUNCH_AR_MAPPED(T_dst, T_wire) \
    ggml_cuda_ar_mapped_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(block_threads), 0, stream>>>( \
        reinterpret_cast<const T_dst *>(sendbuf), \
        reinterpret_cast<T_dst *>(recvbuf), \
        state->dev_stage[rank][rank], \
        state->dev_stage[rank][peer], \
        state->slot_bytes, \
        state->dev_arrival[rank], \
        rank, \
        count, \
        state->dev_state[rank], \
        timeout_ns, \
        err_mine)

    if (use_bf16) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        LAUNCH_AR_MAPPED(float, nv_bfloat16);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  LAUNCH_AR_MAPPED(float,       float);       break;
            case GGML_TYPE_F16:  LAUNCH_AR_MAPPED(half,        half);        break;
            case GGML_TYPE_BF16: LAUNCH_AR_MAPPED(nv_bfloat16, nv_bfloat16); break;
            default: GGML_ASSERT(false);
        }
    }

#undef LAUNCH_AR_MAPPED
    CUDA_CHECK(cudaGetLastError());
}

#else // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ar_mapped_init(
        ggml_cuda_ar_mapped_state * state,
        const int                   devices[2],
        size_t,
        char                      * diag_buf,
        size_t                      diag_cap) {
    *state = {};
    state->devices[0] = devices[0];
    state->devices[1] = devices[1];
    if (diag_buf && diag_cap > 0) {
        std::snprintf(diag_buf, diag_cap, "mapped-host AllReduce is CUDA-only");
    }
    return false;
}

void ggml_cuda_ar_mapped_free(ggml_cuda_ar_mapped_state * state) {
    if (state) {
        state->enabled = false;
    }
}

void ggml_cuda_ar_mapped_grid(size_t, size_t, int * n_blocks_out, int * block_threads_out) {
    *n_blocks_out      = 1;
    *block_threads_out = 256;
}

void ggml_cuda_ar_mapped_launch(
        const ggml_cuda_ar_mapped_state *, int, ggml_type, bool,
        const void *, void *, int, uint64_t, uint32_t *, cudaStream_t) {
    GGML_ABORT("allreduce-mapped: CUDA-only");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
