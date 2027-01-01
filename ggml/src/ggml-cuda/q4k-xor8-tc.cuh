#pragma once

// Native non-uniform Q4_K XOR-8 Tensor Core GEMM & drafter engine for Ampere (sm_80..sm_89).
//
// Packed layout (exact 144 B/block == sizeof(block_q4_K), zero per-block expansion):
//   - W slab: [n_tiles][n_groups][4 k4][32 lanes][16 B] = 128 B/block
//       low nibble  = q_lo (0..15) for row r
//       high nibble = (q_hi ^ 8) & 0xF for row r + 8 -> signed int8 16 * (q_hi - 8)
//   - H slab: [n_tiles][n_groups][8 r][2 rows][16 B] = 16 B/block
//       raw half2(d, dmin) + 12 B packed 6-bit sc/mn scales
//
// Integration note:
//   GGML integration uses a safe lazy shadow cache keyed on (buffer, data, ne0, ne1, device)
//   with a 512 MiB free-VRAM headroom guard so raw block_q4_K tensor bytes are never mutated.
//   Only immutable weight tensors named "blk.*" or "output.weight" are cached. Every tensor
//   write, buffer clear, and buffer free invalidates matching entries and bumps a generation
//   counter checked by captured CUDA graphs.
//
// Env controls (both default OFF; remain OFF under LLAMA_DEFAULTS=legacy when unset):
//   GGML_CUDA_Q4K_XOR8_TC=0|1             Phase 1: draft-graph Q4_K acceleration
//   GGML_CUDA_Q4K_XOR8_TC_GRP=0|64|32     Activation quant group for draft (default 0 = per-token s8)
//   GGML_CUDA_Q4K_XOR8_TARGET=0|1         Phase 2: opt-in target-graph Q4_K acceleration
//   GGML_CUDA_Q4K_XOR8_TARGET_GRP=32|64|0 Activation quant group for target (default 32 = per-32 s8)
//   GGML_CUDA_Q4K_XOR8_MAX_M=64           Max batch width (default 64, clamp 2..128)

#include "common.cuh"
#include <cstdint>
#include <cstddef>

// GGML backend integration (called from ggml-cuda.cu).
bool ggml_cuda_q4k_xor8_any_enabled();
uint64_t ggml_cuda_q4k_xor8_generation();

bool ggml_cuda_q4k_xor8_try_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool is_draft_graph);

void ggml_cuda_q4k_xor8_on_tensor_write(const ggml_tensor * tensor, size_t offset, size_t size);
void ggml_cuda_q4k_xor8_on_buffer_clear(ggml_backend_buffer_t buffer);
void ggml_cuda_q4k_xor8_on_buffer_free(ggml_backend_buffer_t buffer);

// Standalone low-level C++ API for unit testing and microbenchmarking.
// Layout sizes: w_bytes + h_bytes == rows * (cols / 256) * 144.
size_t q4k_xor8_w_bytes(int rows, int cols);
size_t q4k_xor8_h_bytes(int rows, int cols);
size_t q4k_xor8_act_scratch_bytes(int cols, int m_pad, int act_grp);

void q4k_xor8_repack_raw(
        const void * src_q4k,
        void * dst_w,
        void * dst_h,
        int rows,
        int cols,
        cudaStream_t stream);

void q4k_xor8_unpack_raw(
        const void * src_w,
        const void * src_h,
        void * dst_q4k,
        int rows,
        int cols,
        cudaStream_t stream);

void q4k_xor8_quant_x_raw(
        const float * x_f32,
        void * act_scratch,
        int cols,
        int M,
        int m_pad,
        int x_ld,
        int act_grp,
        cudaStream_t stream);

// mode: 0 = auto dispatch, 1 = force tc_warpsplit, 2 = force tc_fast, 3 = force persistent
// k_q_override: 0 = auto wave-tail K-split, 1..16 = explicit K-split factor (persistent only)
// ws_key: nullptr uses dedicated standalone slot; non-null selects a per-key slot (e.g. per-stream test).
bool q4k_xor8_matmul_raw(
        const void * W,
        const void * H,
        const void * act_scratch,
        float * Y_f32,
        int rows,
        int cols,
        int M,
        int m_pad,
        int y_ld,
        int act_grp,
        int mode,
        int k_q_override,
        int device,
        cudaStream_t stream,
        const void * ws_key = nullptr);

// Optional explicit workspace init for a device (safe to call before graph capture).
bool q4k_xor8_init_device(int device, cudaStream_t stream);
void q4k_xor8_free_device_ws(int device);
