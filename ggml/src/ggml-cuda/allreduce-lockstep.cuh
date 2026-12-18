#pragma once

#include "common.cuh"
#include "allreduce-l2pf.cuh"

#include <cstddef>
#include <cstdint>

// Lockstep capture-safe chunked AllReduce (GGML_CUDA_AR_LOCKSTEP=1).
// Uses a 3-slot staging/arrival ring and per-(slot, rank, block) monotonic
// device counters so consecutive ARs never share a slot, eliminating host
// cudaEventSynchronize and enabling whole-chain CUDA graph capture.
static constexpr int    GGML_CUDA_AR_LOCKSTEP_POOL_SIZE      = 3;
static constexpr size_t GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE = 64;
static constexpr int    GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS     = 8;

// Canonical 3-slot schedule for capturing n_ar >= 2 ARs into a CUDA graph:
//   ar_idx < n_ar - 1 : alternates 0, 1, 0, 1, ...
//   ar_idx == n_ar - 1: 1 (even n_ar) or 2 (odd n_ar >= 3).
// Guarantees first_slot (0) != last_slot (1 or 2) and no consecutive slot
// reuse inside a graph or across any graph-to-graph replay boundary.
static inline int ggml_cuda_ar_lockstep_graph_slot(int ar_idx, int n_ar) {
    if (n_ar >= 3 && (n_ar & 1) && ar_idx == n_ar - 1) {
        return 2;
    }
    return ar_idx & 1;
}

// Bounded peer wait (GGML_CUDA_AR_TIMEOUT_MS=<ms>, default 0 = off, CUDA only).
// A spinning thread that has waited longer than timeout_ns for the peer stops
// waiting, writes a nonzero code into its rank's error word (mapped pinned host
// memory) and skips the add.  The host reads the word (no sync) at the start of
// every AllReduce it issues and aborts with a named message once a timeout is
// visible, usually one token later.  Scope: the in-kernel spin loops only; host
// waits (slot-reuse cudaEventSynchronize, copy-engine cross-device events,
// backend synchronize) stay unbounded.  Pick a bound well above the longest
// legitimate gap between the cards' arrivals (prefill steps, host work between
// ARs): >= 10000 ms is safe; small values abort healthy runs.
// With timeout_ns == 0 the spin loops are unchanged (no clock reads).
static constexpr uint32_t GGML_CUDA_AR_ERR_CHUNKED  = 1u; // stock chunked kernel timed out
static constexpr uint32_t GGML_CUDA_AR_ERR_LOCKSTEP = 2u; // lockstep kernel timed out

static __device__ __forceinline__ uint64_t ggml_cuda_ar_wall_ns() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif
}

// True once the wait that started at t0 has used up timeout_ns; records code
// in err_word (only this rank's blocks write it, all the same code, so a plain
// system-visible store).
static __device__ __forceinline__ bool ggml_cuda_ar_wait_expired(
        uint64_t t0, uint64_t timeout_ns, uint32_t * err_word, uint32_t code) {
    if (timeout_ns == 0 || ggml_cuda_ar_wall_ns() - t0 < timeout_ns) {
        return false;
    }
    if (err_word != nullptr) {
        *(volatile uint32_t *) err_word = code;
        __threadfence_system();
    }
    return true;
}

// Compute lean block and thread counts from payload wire size.
// Both GPUs derive identical geometry purely from (chunk_elems, wire_elem_bytes)
// so per-block arrival slots stay aligned.
void ggml_cuda_ar_lockstep_grid(
    size_t chunk_elems,
    size_t wire_elem_bytes,
    int  * n_blocks_out,
    int  * block_threads_out,
    bool   is_p2p = false);

// Launch one lockstep chunked AllReduce kernel on `stream`.
// Arithmetic matches ggml_cuda_ar_kernel bit-for-bit; requires no host sync.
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
    uint64_t         timeout_ns,   // 0 = unbounded wait (default)
    uint32_t       * err_mine,     // this rank's error word, nullptr when timeout_ns == 0
    cudaStream_t     stream);

// Variant with optional extra L2-prefetch CTAs (blockIdx.x >= n_ar_blocks).
// When pf_desc == nullptr or n_pf_blocks <= 0, launches the unmodified base kernel.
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
    bool                           is_p2p = false);
