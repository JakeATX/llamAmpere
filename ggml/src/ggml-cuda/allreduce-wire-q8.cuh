#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Block-32 Q8_0 SoA compressed wire for 2-GPU AllReduce (TSPLIT-WIRE-Q8).
// Layout inside a buffer staging `count` elements (n_blocks = (count + 31) / 32):
//   [0 .. n_blocks * 32)              : int8_t qs[n_blocks * 32] (32-byte aligned)
//   [n_blocks * 32 .. n_blocks * 34)  : half   d[n_blocks]       (32-byte aligned)
// Wire size = 34 B per 32 elements = 1.0625 B/elem (1.882x smaller than BF16/F16,
// 3.765x smaller than F32). Both GPUs round through identical (half d, int8 q) pairs
// and accumulate with IEEE-754 __fadd_rn so multi-card results match bit-for-bit.

static constexpr size_t GGML_CUDA_AR_Q8_BLOCK_SIZE  = 32;
static constexpr size_t GGML_CUDA_AR_Q8_BLOCK_BYTES = 34; // 32 * int8 + 1 * half
static constexpr int    GGML_CUDA_AR_Q8_MAX_BLOCKS  = 8;  // max CTAs (matches kernel arrival stride)

#if defined(__CUDACC__) || defined(__HIPCC__)
static __host__ __device__ __forceinline__ size_t ggml_cuda_ar_q8_num_blocks(size_t ne) {
    return (ne + GGML_CUDA_AR_Q8_BLOCK_SIZE - 1) / GGML_CUDA_AR_Q8_BLOCK_SIZE;
}

static __host__ __device__ __forceinline__ size_t ggml_cuda_ar_q8_qs_bytes(size_t ne) {
    return ggml_cuda_ar_q8_num_blocks(ne) * GGML_CUDA_AR_Q8_BLOCK_SIZE;
}

static __host__ __device__ __forceinline__ size_t ggml_cuda_ar_q8_wire_bytes(size_t ne) {
    return ggml_cuda_ar_q8_num_blocks(ne) * GGML_CUDA_AR_Q8_BLOCK_BYTES;
}

static __host__ __device__ __forceinline__ size_t ggml_cuda_ar_q8_max_elems(size_t max_bytes) {
    return (max_bytes / GGML_CUDA_AR_Q8_BLOCK_BYTES) * GGML_CUDA_AR_Q8_BLOCK_SIZE;
}
#else
static inline size_t ggml_cuda_ar_q8_num_blocks(size_t ne) {
    return (ne + GGML_CUDA_AR_Q8_BLOCK_SIZE - 1) / GGML_CUDA_AR_Q8_BLOCK_SIZE;
}

static inline size_t ggml_cuda_ar_q8_qs_bytes(size_t ne) {
    return ggml_cuda_ar_q8_num_blocks(ne) * GGML_CUDA_AR_Q8_BLOCK_SIZE;
}

static inline size_t ggml_cuda_ar_q8_wire_bytes(size_t ne) {
    return ggml_cuda_ar_q8_num_blocks(ne) * GGML_CUDA_AR_Q8_BLOCK_BYTES;
}

static inline size_t ggml_cuda_ar_q8_max_elems(size_t max_bytes) {
    return (max_bytes / GGML_CUDA_AR_Q8_BLOCK_BYTES) * GGML_CUDA_AR_Q8_BLOCK_SIZE;
}
#endif

// GGML_CUDA_AR_Q8_ROT=1 (default off, read once): every Q8 block is rotated by a fixed orthonormal 32-point
// sign-flipped Walsh-Hadamard before int8 + scale and rotated back after the sum (all three launchers below).
GGML_BACKEND_API bool ggml_cuda_ar_q8_rot_enabled();

// Compute CTA and thread counts for a chunk of `count` elements.
void ggml_cuda_ar_q8_grid(
    size_t count,
    int  * n_blocks_out,
    int  * block_threads_out);

// Launch 1-stage chunked (or P2P push-staging) Q8_0 SoA AllReduce kernel on `stream`.
// - If dev_counter_mine != nullptr: lockstep mode (per-block monotonic VRAM counter).
// - If dev_counter_mine == nullptr: token mode using `host_token`.
// - Works identically with SysRAM staging pointers or peer BAR1 + local VRAM pointers.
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
    cudaStream_t     stream);

// Standalone quantize (F32/F16/BF16 -> Q8_0 SoA) for copy-engine / P2P-CE large reductions.
void ggml_cuda_ar_q8_quantize_launch(
    ggml_type    input_type,
    const void * src,
    void       * dst_soa,
    size_t       ne,
    cudaStream_t stream);

// Standalone dequantize+sum (my Q8_0 SoA + peer Q8_0 SoA -> F32/F16/BF16) for CE / P2P-CE.
void ggml_cuda_ar_q8_add_launch(
    ggml_type    dst_type,
    void       * dst,
    const void * my_soa,
    const void * peer_soa,
    size_t       ne,
    cudaStream_t stream);
