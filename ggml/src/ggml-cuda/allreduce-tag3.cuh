#pragma once

#include "common.cuh"
#include "allreduce-fuse-norm.cuh"
#include "allreduce-lockstep.cuh"

#include <cstddef>
#include <cstdint>

// Compact 1.33x one-way tagged-word AllReduce (GGML_CUDA_AR_TAG3=1, sm_80+ CUDA).
// Packs 3 x BF16 (48 bits) + 16-bit non-zero sequence tag (1..65535) into one
// 64-bit word (8 B per 3 elems = 2.67 B/elem vs 4.0 B/elem for 32-bit-tagged
// 2xBF16). Eliminates the separate arrival flag write/poll RTT and system fence
// on both mapped pinned host staging and direct BAR1 P2P VRAM.
//
// Eager-only in production: ggml-backend-meta launches AllReduce eagerly between
// per-device CUDA subgraphs, so the host epoch guard clears each slot before its
// 16-bit tag reaches 65535 (tags stay strictly unique in 1..65534 regardless of
// tensor size changes). Any future caller that captures variable-size tag3 ARs
// into CUDA graphs must invoke a host epoch reset before 65,534 launches per slot,
// summed over replays.
static constexpr int      GGML_CUDA_AR_TAG3_POOL_SIZE       = GGML_CUDA_AR_LOCKSTEP_POOL_SIZE; // 3
static constexpr int      GGML_CUDA_AR_TAG3_BLOCKS          = 8;
static constexpr int      GGML_CUDA_AR_TAG3_THREADS         = 256;
static constexpr size_t   GGML_CUDA_AR_TAG3_SLOT_BYTES      = 256u * 1024u; // 32,768 u64 words = 98,304 F32 elems
static constexpr size_t   GGML_CUDA_AR_TAG3_MAX_CHUNK_ELEMS = (GGML_CUDA_AR_TAG3_SLOT_BYTES / sizeof(uint64_t)) * 3u;
static constexpr uint64_t GGML_CUDA_AR_TAG3_EPOCH_LIMIT     = 65534ull;     // eager clear before 16-bit tag wraps

// Per-row fixed word stride for fused AR+ADD+RMSNorm tag3 staging:
// each row r in [0, 8) owns a disjoint 16-byte-aligned region of 5,462 u64 words
// (43,696 B/row -> 349,568 B/slot -> 1.00 MiB/GPU across 3 slots), allowing
// independent per-row counters across variable nrows (1..8) and variable ncols (<=16384).
static constexpr size_t   GGML_CUDA_AR_TAG3_FN_ROW_WORDS    = (((static_cast<size_t>(GGML_CUDA_AR_FUSE_NORM_MAX_COLS) + 2u) / 3u) + 1u) & ~static_cast<size_t>(1u);
static constexpr size_t   GGML_CUDA_AR_TAG3_FN_SLOT_BYTES   = static_cast<size_t>(GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS) * GGML_CUDA_AR_TAG3_FN_ROW_WORDS * sizeof(uint64_t);

// Launch capture-safe 2-GPU 3xBF16+16b-tag one-way push AllReduce on `stream`.
// Bit-identical to stock BF16 wire: recvbuf[i] = fl(float(bf16(sendbuf[i])) + float(bf16(peer[i]))).
// Safe for in-place (sendbuf == recvbuf) and out-of-place.
void ggml_cuda_ar_tag3_bf16_launch(
    const float    * sendbuf,
    float          * recvbuf,
    uint64_t       * stage_out,
    const uint64_t * stage_in,
    int              count,
    uint32_t       * dev_counter_mine,
    uint64_t         timeout_ns,
    uint32_t       * err_mine,
    cudaStream_t     stream,
    bool             is_p2p = false);

// Launch capture-safe 2-GPU 3xBF16+16b-tag one-way push Fused AllReduce + Residual ADD + RMSNorm * gamma.
// Bit-identical to unfused BF16-wire AR -> ADD -> RMS_NORM -> MUL and ggml_cuda_ar_fuse_norm_launch.
// Aliasing preconditions match ggml_cuda_ar_fuse_norm_launch.
void ggml_cuda_ar_fuse_norm_tag3_launch(
    const float    * p_own,
    const float    * x_res,
    float          * res_dst,
    const float    * gamma,
    float          * norm_dst,
    uint64_t       * stage_out,
    const uint64_t * stage_in,
    int              ncols,
    int              nrows,
    float            eps,
    uint32_t       * dev_counter_mine,
    uint64_t         timeout_ns,
    uint32_t       * err_mine,
    cudaStream_t     stream,
    const ggml_cuda_ar_sandwich_args * sw = nullptr, // non-null: sandwich-norm epilogue (allreduce-fuse-sandwich.cuh)
    bool             is_p2p = false);
