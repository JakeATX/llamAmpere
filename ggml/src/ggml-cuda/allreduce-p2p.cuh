#pragma once

#include "common.cuh"
#include "allreduce-lockstep.cuh"

#include <cstddef>
#include <cstdint>

// Single-process 2-GPU PCIe / NVLink peer-to-peer AllReduce support (TSPLIT-P2P-1STAGE).
// When cudaDeviceCanAccessPeer succeeds and an active bidirectional BAR1 canary write
// passes at init, small/medium reductions push directly into the peer GPU's VRAM staging
// buffer via posted PCIe/NVLink writes and poll an arrival counter in local VRAM (0 PCIe
// polling traffic, 0 host synchronization), while large reductions use direct
// cudaMemcpyPeerAsync between device buffers without pinned-host bounce copies.
// GGML_CUDA_AR_P2P=0/unset = off (default, flag-off), 1 = auto-enable when verified, 2 = require (abort on fail).
// 3 = sized (flag-off): auto + a 64 KiB word-for-word canary both ways (SM stores and copy engine);
// P2P only for reductions >= GGML_CUDA_AR_P2P_MIN_BYTES (default 1 MiB), host-staged below; any canary failure = host-staged run.

static constexpr int    GGML_CUDA_AR_P2P_POOL_SIZE      = GGML_CUDA_AR_LOCKSTEP_POOL_SIZE; // 3 slots
// Default per-GPU P2P copy-engine send buffer cap (32 MiB, matching GGML_CUDA_AR_COPY_MAX_BYTES).
// Platform gates (ggml_cuda_ar_p2p_platform_ok) enforce BAR1 >= VRAM (full ReBAR), so a 32 MiB
// send buffer fits comfortably while eliminating 1 MiB outer slicing on large prefill AllReduces.
// Override via GGML_CUDA_AR_P2P_COPY_MAX_BYTES if tighter VRAM budgeting is needed.
static constexpr size_t GGML_CUDA_AR_P2P_MAX_COPY_BYTES = 32 * 1024 * 1024; // 32 MiB

struct ggml_cuda_ar_p2p_state {
    bool       enabled          = false;
    bool       native_atomic    = false; // true on NVLink, false on standard PCIe P2P
    int        devices[2]       = {};
    int        n_slots          = GGML_CUDA_AR_P2P_POOL_SIZE;
    size_t     buf_bytes        = 0;
    size_t     copy_bytes       = 0;
    int        last_slot        = -1;
    int        saved_last_slot  = -1;
    uint8_t  * dev_stage[2]     = {}; // peer-writable VRAM staging per GPU (n_slots * buf_bytes)
    uint32_t * dev_arrival[2]   = {}; // peer-writable arrival flags in local VRAM (polled locally)
    uint32_t * dev_counter[2]   = {}; // per-(slot, block) local VRAM monotonic counter
    uint8_t  * dev_send[2]      = {}; // cudaMalloc copy-engine P2P source buffer (VMM-independent)
};

// Initialize P2P peer access + active bidirectional canary check + allocate VRAM rings.
// Returns true iff P2P is verified and active. On false, `state` is left cleanly unallocated
// and `diag_buf` holds a human-readable diagnostic string.
bool ggml_cuda_ar_p2p_init(
    ggml_cuda_ar_p2p_state * state,
    const int                devices[2],
    size_t                   buf_bytes,
    size_t                   copy_bytes,
    int                      mode, // 0 = off, 1 = auto, 2 = force fail-fast, 3 = sized (auto + full canary)
    char                   * diag_buf,
    size_t                   diag_cap);

// Free all VRAM resources owned by `state`.
void ggml_cuda_ar_p2p_free(ggml_cuda_ar_p2p_state * state);

// Return total per-GPU VRAM/BAR1 scratch bytes allocated by `state` (0 when disabled).
size_t ggml_cuda_ar_p2p_vram_bytes(const ggml_cuda_ar_p2p_state * state);

// Query whether the CUDA backend's global P2P probe already marked (a, b) broken.
bool ggml_cuda_is_peer_broken(int a, int b);

// P2P platform gates (user confirm + BAR1 >= VRAM on PCIe + no earlier canary failure); diag says why on false.
// cudaDeviceCanAccessPeer is checked by the callers.
bool ggml_cuda_p2p_platform_ok(int a, int b, char * diag_buf, size_t diag_cap);
void ggml_cuda_p2p_latch_off();
// true once any P2P data canary failed in this process: every AllReduce pipeline must stop using P2P
bool ggml_cuda_p2p_killed();
// defined in ggml-cuda.cu: kill ALL P2P for the process (peer access, copy paths, VMM peer mappings)
void ggml_cuda_p2p_disable_all();

// Acquire next slot index for P2P 1-stage kernel (capture-aware or eager {1, 2} alternation).
int ggml_cuda_ar_p2p_next_slot(
    ggml_cuda_ar_p2p_state * state,
    int                      capture_n,
    int                    * capture_idx);

static inline uint32_t * ggml_cuda_ar_p2p_arrival_ptr(
        const ggml_cuda_ar_p2p_state * state, int slot, int owner_rank) {
    const size_t block_words = GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE / sizeof(uint32_t);
    const size_t slot_words  = (size_t) GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * block_words;
    return state->dev_arrival[owner_rank] + (size_t) slot * slot_words;
}

static inline uint32_t * ggml_cuda_ar_p2p_counter_ptr(
        const ggml_cuda_ar_p2p_state * state, int slot, int rank) {
    return state->dev_counter[rank] + (size_t) slot * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;
}

// Launch direct GPU-to-GPU chunked cudaMemcpyPeerAsync for copy-engine AllReduce.
// Copies peer's source slice into dev_tmp[i] across chunked transfers.
void ggml_cuda_ar_p2p_copy_peer_chunks(
    int          dst_dev,
    void       * dst_ptr,
    int          src_dev,
    const void * src_ptr,
    size_t       nbytes,
    size_t       chunk_bytes,
    cudaStream_t stream);
