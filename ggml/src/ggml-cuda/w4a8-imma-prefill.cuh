#pragma once

// W4A8 prefill and wide verify (N >= 17) for uniform group-256 Q4_K weights on Ampere (sm_80..sm_89).
//
// The kernels read the resident weights as they are (compact 133 B/block Q4U tiles of g15-q4u-s4, or raw 144 B Q4_K blocks): no repack, no weight copy, no write to src0.
// Activations are INT8 with one scale per group of 64 (or 32) columns.
// Group terms are accumulated in FP32 in column order, so a (row, token) has the same bits for every N and tile shape as long as its unit is not split along K.
// Split units (tail of the last wave) add their pieces in a fixed order: deterministic, but the last bits can differ from the unsplit sum.
//
// Default OFF:
//   GGML_CUDA_W4A8_PREFILL=1          enable
//   GGML_CUDA_W4A8_PREFILL_GRP        activation scale group: 64 (default), 32, or 0 = one scale per token (A/B only, poor quality)
//   GGML_CUDA_W4A8_PREFILL_MIN_N      smallest N taken (default 33: 17 to 32 rows are check passes of several users, they keep 16-bit activations)
//   GGML_CUDA_W4A8_PREFILL_MAX_N      largest N taken (default 0 = no limit)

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

// Low-level entry points, also used by tests/test-w4a8-imma-prefill.cu. Pointers are device pointers, calls are asynchronous on `stream` and return 0 on success.
namespace ampw4a8 {

enum src_kind {
    SRC_Q4K = 0, // raw block_q4_K rows, [M][K / 256] blocks of 144 B
    SRC_Q4U = 1, // compact Q4U tiles, [M / 16][K / 256] tiles of 2128 B
};

// *bad_dev (zeroed by the caller) becomes nonzero if the 8 sub-block scales or mins of a raw Q4_K group differ or a factor is not finite; gemm must then not be used.
int check_q4k(const void * src, int M, int K, int * bad_dev, cudaStream_t stream);

// Activations, one allocation (grp = 64, 32 or 0):
//   xq [T][K] int8, permuted inside each 64 columns to match the weights of `kind`
//   sx [K / S][ldt] float = scale / 16 of columns S k .. (S = 32 for grp 32, else 64)
//   xs [K / 256][ldt] float = sum over 256 columns of xq * scale
size_t act_bytes(int K, int T, int grp);
void   act_views(void * base, int K, int T, int grp, uint8_t ** xq, float ** sx, float ** xs, int * ldt);
int    quant_act(const float * x, int x_ld, int K, int T, int kind, int grp, void * act, cudaStream_t stream);

// Byte position of column k in a token's row of xq
static inline int act_pos(int kind, int k) {
    const int c = k & 63;
    return (k & ~63) + (kind == SRC_Q4U ? ((c >> 3) & 3) * 16 + (c >> 5) * 8 + (c & 1) * 4 + ((c & 7) >> 1)
                                        : ((c >> 2) & 3) * 16 + (c >> 4) * 4 + (c & 3));
}

// y [T][y_ld] (row r of the weights at y[t * y_ld + r]). nsm: blocks of the persistent grid (one per SM); 1 never splits along K.
size_t gemm_ws_bytes(int M, int K, int T, int nsm);
int    gemm(const void * w, int kind, const void * act, int grp, float * y, int M, int K, int T, int y_ld, int nsm,
            void * ws, cudaStream_t stream);

int smem_bytes_max();

} // namespace ampw4a8
