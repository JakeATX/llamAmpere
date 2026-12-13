#pragma once

#include "common.cuh"
#include "allreduce-lockstep.cuh"

#include <cstddef>
#include <cstdint>

// Whole-step in-graph zero-copy mapped-pinned-memory 2-GPU AllReduce (GGML_CUDA_AR_MAPPED=1).
//
// Targets Windows and non-P2P Linux setups where direct GPU-to-GPU BAR1 P2P is unavailable.
// Uses cudaHostAllocPortable | cudaHostAllocMapped staging and arrival rings combined with a
// tiny per-GPU VRAM monotonic generation counter (16 bytes/GPU).  Each kernel dynamically
// derives its ring slot from (gen & (RING_SLOTS - 1)) and updates gen only when the final
// CTA of the kernel retires, so:
//   - ZERO host cudaEventSynchronize / CPU involvement on the hot path;
//   - 100% CUDA Graph capturable and replayable for ANY AR count (including n_ar == 1,
//     odd counts, multi-chunk reductions, and arbitrary eager <-> graph mixing) without
//     requiring external capture_begin / capture_end / note_graph_replay hooks;
//   - Works identically on Windows (WDDM/TCC) and Linux without P2P;
//   - Produces bit-exact (0-ULP) sums matching the stock host-staged AllReduce kernel.

static constexpr int      GGML_CUDA_AR_MAPPED_RING_SLOTS     = 4; // power of 2
static constexpr size_t   GGML_CUDA_AR_MAPPED_ARRIVAL_STRIDE = GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE; // 64 B
static constexpr int      GGML_CUDA_AR_MAPPED_MAX_BLOCKS     = GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;     // 8
static constexpr uint32_t GGML_CUDA_AR_ERR_MAPPED            = 4u;

static_assert((GGML_CUDA_AR_MAPPED_RING_SLOTS & (GGML_CUDA_AR_MAPPED_RING_SLOTS - 1)) == 0,
              "GGML_CUDA_AR_MAPPED_RING_SLOTS must be a power of 2");
static_assert(GGML_CUDA_AR_MAPPED_RING_SLOTS >= 2,
              "GGML_CUDA_AR_MAPPED_RING_SLOTS must be >= 2");

struct ggml_cuda_ar_mapped_dev_state {
    uint64_t gen;            // monotonic generation counter completed on this GPU
    uint32_t blocks_retired; // intra-kernel CTA retirement counter (reset to 0 by last CTA)
    uint32_t aborted;        // sticky non-zero once any CTA times out; prevents ring wraparound
};

struct ggml_cuda_ar_mapped_state {
    bool      enabled          = false;
    int       devices[2]       = {};
    size_t    slot_bytes       = 0;

    // Mapped pinned host staging buffers: one per rank (RING_SLOTS * slot_bytes each).
    // dev_stage[view_dev][owner_rank] is owner_rank's staging buffer mapped for view_dev.
    uint8_t * host_stage[2]    = {};
    uint8_t * dev_stage[2][2]  = {};

    // Mapped pinned host arrival counters: [RING_SLOTS][2 ranks][MAX_BLOCKS] x ARRIVAL_STRIDE bytes.
    // dev_arrival[view_dev] is the arrival ring mapped for view_dev.
    uint8_t * host_arrival     = nullptr;
    uint8_t * dev_arrival[2]   = {};

    // Per-GPU local VRAM generation + CTA-retirement state (16 bytes per GPU).
    ggml_cuda_ar_mapped_dev_state * dev_state[2] = {};
};

// Allocate mapped pinned host rings and per-GPU VRAM generation counters.
// Returns true on success; on failure leaves `state` cleanly unallocated.
bool ggml_cuda_ar_mapped_init(
    ggml_cuda_ar_mapped_state * state,
    const int                   devices[2],
    size_t                      slot_bytes,
    char                      * diag_buf,
    size_t                      diag_cap);

// Free all host and device resources owned by `state`.
void ggml_cuda_ar_mapped_free(ggml_cuda_ar_mapped_state * state);

// Compute deterministic (n_blocks, block_threads) geometry purely from payload size.
void ggml_cuda_ar_mapped_grid(
    size_t chunk_elems,
    size_t wire_elem_bytes,
    int  * n_blocks_out,
    int  * block_threads_out);

// Launch one mapped-host in-graph AllReduce chunk on `stream` for `rank` (0 or 1).
// Safe for both eager execution and CUDA Graph capture/replay without host synchronization.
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
    cudaStream_t                      stream);
