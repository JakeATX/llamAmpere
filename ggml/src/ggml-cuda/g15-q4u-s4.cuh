#pragma once
// [G15-Q4U-S4] Clean-room uniform-G256 Q4_K compact repack (144 -> 134 B/block) +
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
static constexpr int G15_Q4U_BLK_BYTES   = 134;
static constexpr int G15_Q4U_TILE_BYTES  = G15_Q4U_TILE_ROWS * G15_Q4U_BLK_BYTES; // 2144 B, 32B aligned
static constexpr int G15_Q4U_QS_BYTES    = G15_Q4U_TILE_ROWS * 128;               // 2048 B = 4 * 512 B
static constexpr int G15_Q4U_DM_OFFSET   = G15_Q4U_QS_BYTES;                      // 2048 B: half2(d, dmin)[16]
static constexpr int G15_Q4U_SM_OFFSET   = G15_Q4U_QS_BYTES + G15_Q4U_TILE_ROWS * 4; // 2112 B: uchar2(s0, m0)[16]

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
void g15_q4u_s4_unpack_raw(const void * src_q4u, void * dst_q4k,
                           int n_rows, int n_cols, cudaStream_t stream);
void g15_q4u_s4_gemm_raw(const void * w_q4u, const float * x_f32, float * y_f32,
                         int n_rows, int n_cols, int t_cols, int x_ld, int y_ld,
                         int planes, int mode, void * act_scratch, size_t act_scratch_bytes,
                         cudaStream_t stream);
size_t g15_q4u_s4_act_scratch_bytes(int n_cols, int t_cols, int planes);

// [Q4U-COMPACT] LLAMA_G15_Q4U_S4_COMPACT=1: pack eligible Q4_K weights while they upload into a 134 B/block allocation.
bool   g15_q4u_s4_compact_candidate(int device, const ggml_tensor * t);   // alloc size and upload use the same test
size_t g15_q4u_s4_compact_bytes(const ggml_tensor * t);
bool   g15_q4u_s4_compact_upload(ggml_backend_buffer_t buffer, int device, ggml_tensor * t, const void * data,
                                 size_t offset, size_t size, cudaStream_t stream);   // true = handled (in-order chunks)
bool   g15_q4u_s4_is_packed(const ggml_tensor * t);    // whole (non-view) weight held in the packed layout
bool   g15_q4u_s4_is_compact(const ggml_tensor * t);   // t or its view base lives in a compact (134 B) allocation
void   g15_q4u_s4_log_compact_summary();
// Rebuild the Q4_K bytes of a packed weight into dst (ggml_nbytes(t) bytes), for the stock kernels.
void   g15_q4u_s4_unpack_q4k(const ggml_tensor * t, void * dst, cudaStream_t stream);

struct mmq_args;
bool   g15_q4u_s4_mmq_enabled();
bool   g15_q4u_s4_weight_eligible(const ggml_tensor * t);
void   ggml_cuda_mul_mat_q_q4u(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
bool   g15_q4u_s4_pf_stock_takes(const ggml_tensor * src0, int t_cols);
bool   g15_q4u_s4_prefill_glu_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
                                  const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu,
                                  bool allow_skip_f32 = true);

// Helpers implemented in prefill-glue.cu (declared here to avoid touching prefill-glue.cuh).
bool   ggml_cuda_prefill_mmq_take_n(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t n_rows, int K,
                                    int64_t k_padded, int ds_layout, bool swizzle_iq4, const char * & q8, int consume_uses);
bool   ggml_cuda_prefill_mmq_glu_epi_reserve(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
                                             const ggml_tensor * glu, int ds_layout, bool & write_f32, void * & vy_out,
                                             bool allow_skip_f32 = true);
bool   ggml_cuda_prefill_g15_sandwich_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
                                          ggml_tensor * n0, ggml_tensor * n1, ggml_tensor * n2, ggml_tensor * n3, ggml_tensor * n4,
                                          bool allow_skip_f32 = true);
bool   ggml_cuda_prefill_g15_ew_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
                                    int mode, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * out,
                                    bool allow_skip_f32 = true);
