#pragma once
// [G15-Q4U-S4] Clean-room uniform-G256 Q4_K compact repack (144 -> 133 B/block) +
// bit-sliced m16n8k64.s4 Tensor Core matmul for Ampere (sm_80..sm_89).
// Default OFF: enabled by LLAMA_G15_Q4U_S4=1.
//   LLAMA_G15_Q4U_S4_PLANES=3 (default, 12-bit activations) or 4 (16-bit activations).
//   LLAMA_G15_Q4U_S4_ALL=1 also routes T=1 and T>16 (enabled automatically whenever a tensor
//   is packed in place so every matmul consumer reads the packed layout).
//   LLAMA_G15_Q4U_S4_MODE=0 (direct LDG.128, default) or 1 (cp.async ring).

#include "common.cuh"
#include <cstdint>

static constexpr int G15_Q4U_TILE_ROWS   = 16;
static constexpr int G15_Q4U_GROUP_K     = 256;
static constexpr int G15_Q4U_BLK_BYTES   = 133;
static constexpr int G15_Q4U_TILE_BYTES  = G15_Q4U_TILE_ROWS * G15_Q4U_BLK_BYTES; // 2128 B, 16B aligned
static constexpr int G15_Q4U_QS_BYTES    = G15_Q4U_TILE_ROWS * 128;               // 2048 B = 4 * 512 B
static constexpr int G15_Q4U_DM_OFFSET   = G15_Q4U_QS_BYTES;                      // 2048 B
static constexpr int G15_Q4U_M_OFFSET    = G15_Q4U_QS_BYTES + G15_Q4U_TILE_ROWS * 4; // 2112 B

bool g15_q4u_s4_enabled();
int  g15_q4u_s4_planes();
bool g15_q4u_s4_active();
bool g15_q4u_s4_touches(const ggml_tensor * t);

void g15_q4u_s4_on_buffer_clear(ggml_backend_buffer_t buffer);
void g15_q4u_s4_on_buffer_free(ggml_backend_buffer_t buffer);

// Returns true if this MUL_MAT was executed by the G15 Q4U s4 kernel.
// Safe to call at the top of ggml_cuda_mul_mat (or inside ggml_cuda_mul_mat_q_few).
bool g15_q4u_s4_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                            const ggml_tensor * src1, ggml_tensor * dst);

// Low-level APIs exposed for standalone unit testing and microbenchmarking.
int  g15_q4u_s4_check_and_pack_raw(const void * src_q4k, void * dst_q4u,
                                   int n_rows, int n_cols, cudaStream_t stream);
void g15_q4u_s4_gemm_raw(const void * w_q4u, const float * x_f32, float * y_f32,
                         int n_rows, int n_cols, int t_cols, int x_ld, int y_ld,
                         int planes, int mode, void * act_scratch, size_t act_scratch_bytes,
                         cudaStream_t stream);
size_t g15_q4u_s4_act_scratch_bytes(int n_cols, int t_cols, int planes);

// [Q4U-COMPACT] LLAMA_G15_Q4U_S4_COMPACT=1: pack eligible Q4_K weights while they upload into a 133 B/block allocation.
bool   g15_q4u_s4_compact_candidate(int device, const ggml_tensor * t);   // alloc size and upload use the same test
size_t g15_q4u_s4_compact_bytes(const ggml_tensor * t);
bool   g15_q4u_s4_compact_upload(ggml_backend_buffer_t buffer, int device, ggml_tensor * t, const void * data,
                                 size_t offset, size_t size, cudaStream_t stream);   // true = handled (in-order chunks)
bool   g15_q4u_s4_is_packed(const ggml_tensor * t);    // whole (non-view) weight held in the packed layout
bool   g15_q4u_s4_prompt_copy(const ggml_tensor * t, int64_t n); // n columns run on the stock kernels, on a Q4_K copy made for the launch
bool   g15_q4u_s4_is_compact(const ggml_tensor * t);   // t or its view base lives in a compact (133 B) allocation
void   g15_q4u_s4_log_compact_summary();
// Rebuild the Q4_K bytes of a packed weight into dst (ggml_nbytes(t) bytes), for the stock kernels.
void   g15_q4u_s4_unpack_q4k(const ggml_tensor * t, void * dst, cudaStream_t stream);
