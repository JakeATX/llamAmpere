#pragma once

// W4A8 prefill and wide verify (N >= 17) for uniform group-256 Q4_K weights on Ampere (sm_80..sm_89).
//
// Weights (raw 144 B Q4_K blocks, or the compact 133 B Q4U tiles of g15-q4u-s4) are repacked once per tensor into a
// cached layout that a single AND per register turns into m16n8k32 s8 A fragments; activations are INT8 per token.
// Every group of 256 columns is folded into the row's int32 sum as an integer, so the output bits of a (row, token)
// do not depend on N, on the tile shape or on how K is split among blocks.
//
// Default OFF:
//   GGML_CUDA_W4A8_PREFILL=1          enable
//   GGML_CUDA_W4A8_PREFILL_MIN_N      smallest N taken (default 17)
//   GGML_CUDA_W4A8_PREFILL_MAX_N      largest N taken (default 0 = no limit)
//   GGML_CUDA_W4A8_PREFILL_CACHE_MB   cap of the repacked weight cache (default 12288)
//   GGML_CUDA_W4A8_PREFILL_EPHEMERAL  1 = repack uncached layers into pool scratch (slow, for full-layer KLD checks; default 0)
//   GGML_CUDA_W4A8_PREFILL_GRID_SAFE  1 = one extra bit of headroom in the per-row integer grid (default 0)

#include <cstddef>
#include <cstdint>

#ifdef GGML_CUDA_W4A8_STANDALONE
#include <cuda_runtime.h>
#else
#include "common.cuh"

// Returns true if this MUL_MAT ran on the W4A8 kernels. src0 holds compact Q4U tiles (try_q4u) or raw Q4_K (try_q4k).
bool ggml_cuda_w4a8_prefill_try_q4u(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_w4a8_prefill_try_q4k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_w4a8_prefill_on_buffer_free(ggml_backend_buffer_t buffer);
#endif

// Low-level entry points, also used by tests/test-w4a8-imma-prefill.cu. Pointers are device pointers, calls are
// asynchronous on `stream` and return 0 on success.
namespace ampw4a8 {

enum src_kind {
    SRC_Q4K = 0, // raw block_q4_K rows, [M][K / 256] blocks of 144 B
    SRC_Q4U = 1, // compact Q4U tiles, [M / 16][K / 256] tiles of 2128 B
};

// Repacked weights, one allocation: tiles [M / 16][K / 256][4][32] uint4 | factors [M / 16][K / 256][8] float4 | grid [M] float.
size_t weight_bytes(int M, int K);
void   weight_views(void * base, int M, int K, void ** tiles, void ** factors, float ** grid);

// Repack M x K weights. *bad_dev (zeroed by the caller) becomes nonzero if a group's 8 sub-block scales or mins differ
// or a factor is not finite; the result must then not be used. grid_shift: 22 (default) or 21 (GRID_SAFE).
int repack(const void * src, int kind, int M, int K, void * wbase, int * bad_dev, int grid_shift, cudaStream_t stream);

// Activations, one allocation: xq [T][K] int8 in 64-column lane order | xs [K / 256][ldt] float | sx [ldt] float.
size_t act_bytes(int K, int T);
void   act_views(void * base, int K, int T, uint8_t ** xq, float ** xs, float ** sx, int * ldt);
int    quant_act(const float * x, int x_ld, int K, int T, void * act, cudaStream_t stream);

// y [T][y_ld] (row r of the weights at y[t * y_ld + r]). nsm: blocks of the persistent grid (one per SM).
size_t gemm_ws_bytes(int M, int K, int T, int nsm);
int    gemm(const void * wbase, const void * act, float * y, int M, int K, int T, int y_ld, int nsm,
            void * ws, cudaStream_t stream);

int smem_bytes_max();

} // namespace ampw4a8
