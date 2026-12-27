#pragma once

// AmpInt HiLo v1: within-tensor high/low row split for the H256 AmpereInt formats
// (AI65NL, AIT5V_U2_512, AIT4_U2_512, AIT3_U2_512, AIT2_U2_512), see the shared contract
// (sibling tensors <base>.hi / <base>.lo / <base>.row_perm, row_perm = packed -> logical, -1 = padded row).
//
// One shared activation prep (H256 WHT + Q8 + FP32 Xd/Xs per 256 K) feeds both tiers, and a single launch runs the
// slabs of both tiers (grid.x = hi CTAs then lo CTAs) with the row_perm scatter fused into the epilogue.
//
// The header only needs ggml.h and the CUDA runtime types, so standalone tools can include it.

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

struct ggml_backend_cuda_context;

// op_params[1] flag bits (hints only, the kernels never rely on them)
#define AMP_HILO_FLAG_FP32_ACC      1
#define AMP_HILO_FLAG_SORTED_TIERS  2

bool ggml_cuda_ampint_hilo_format_supported(enum ggml_type type);
bool ggml_cuda_ampint_hilo_pair_supported(enum ggml_type type_hi, enum ggml_type type_lo);

// ids == nullptr: GGML_OP_MUL_MAT_HILO shapes, else GGML_OP_MUL_MAT_HILO_ID shapes.
bool ggml_cuda_ampint_hilo_supported(
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x,
        const ggml_tensor * row_perm, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// Reads the contract slots: src[4] != nullptr selects the _ID layout (src[3] = ids, src[4] = row_perm).
bool ggml_cuda_ampint_hilo_op_supported(const ggml_tensor * dst, int cc);

// Always false: MoE routing is resolved on the device, the launches are CUDA graph capture safe.
bool ggml_cuda_ampint_hilo_id_needs_sync(int cc);

// inv_perm[r] = packed row of logical row r (r < M_logical). Returns false (inv_perm filled as far as valid) when
// row_perm is not a bijection onto [0, M_logical) plus exactly M_packed - M_logical sentinels.
bool amp_hilo_invert_perm(const int32_t * row_perm, int64_t M_packed, int64_t M_logical, int32_t * inv_perm);

// Shared activation prep, identical math to ggml_cuda_ait5v_prep_q8: Xq[N, K] s8, Xd[N, K/256], Xs[N, K/256] FP32.
void ggml_cuda_ampint_hilo_prep_q8(
        const float * X, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs,
        cudaStream_t stream);

// Registers, static shared memory and resident CTAs per SM (current device, max shared carveout applied) of the kernel
// that runs the (type_hi, type_lo) pair. kind: 0 = N 1, 1 = N 2..8, 2 = N 9..16 or MoE grouped, 3 = N > 16, 4 = MoE tiles.
bool ggml_cuda_ampint_hilo_kernel_info(enum ggml_type type_hi, enum ggml_type type_lo, int kind,
        int * n_regs, int * smem_bytes, int * ctas_per_sm);

// Scratch bytes for mul_mat_id_raw (0 when n_tok == 1).
size_t ggml_cuda_ampint_hilo_id_scratch_bytes(int64_t n_expert, int64_t n_used, int64_t n_tok);

// Dense / output head. W_hi = [K, M_hi] slabs, W_lo = [K, M_lo] slabs (either M may be 0 for a single-tier run).
// row_perm = [M_hi + M_lo] packed -> logical (nullptr = identity: hi rows 0..M_hi-1, lo rows M_hi..M_hi+M_lo-1).
// Y[n * ldy + logical_row] for n < N; rows whose perm entry is -1 are not written.
void ggml_cuda_ampint_hilo_mul_mat_raw(
        enum ggml_type type_hi, const void * W_hi, int64_t M_hi,
        enum ggml_type type_lo, const void * W_lo, int64_t M_lo,
        const int32_t * row_perm,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t N, int64_t K, int64_t ldy,
        cudaStream_t stream);

// MoE. W_hi = [K, M_hi, E] (expert stride nb02_hi bytes), W_lo likewise. row_perm = [M_packed] (perm_stride = 0) or
// [M_packed, E] (perm_stride = M_packed); nullptr = identity. ids [n_used, n_tok] (byte strides ids_nb0/ids_nb1).
// Xq rows: tok (ne11 == 1) or tok * ne11 + slot. Y[slot * ldy1 + tok * ldy2 + logical_row]; a route with ids < 0
// (or >= n_expert) gets 0.0f in rows [0, M_logical). scratch: ggml_cuda_ampint_hilo_id_scratch_bytes() bytes.
void ggml_cuda_ampint_hilo_mul_mat_id_raw(
        enum ggml_type type_hi, const void * W_hi, int64_t M_hi, int64_t nb02_hi,
        enum ggml_type type_lo, const void * W_lo, int64_t M_lo, int64_t nb02_lo,
        const int32_t * row_perm, int64_t perm_stride, int64_t M_logical,
        const int32_t * ids, int64_t ids_nb0, int64_t ids_nb1,
        int64_t n_expert, int64_t n_used, int64_t n_tok, int64_t ne11,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy1, int64_t ldy2, int64_t K,
        void * scratch, cudaStream_t stream);

// Tensor-argument entry points (usable before the GGML_OP_MUL_MAT_HILO{,_ID} ops exist in ggml.h).
// m_logical <= 0 means M_hi + M_lo.
void ggml_cuda_ampint_hilo_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x, const ggml_tensor * row_perm,
        ggml_tensor * dst, int32_t m_logical, int32_t flags);

void ggml_cuda_ampint_hilo_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const ggml_tensor * x, const ggml_tensor * ids,
        const ggml_tensor * row_perm, ggml_tensor * dst, int32_t m_logical, int32_t flags);

// Op entry points: src[0] = w_hi, src[1] = w_lo, src[2] = x, src[3] = row_perm (dense) or ids (_ID),
// src[4] = row_perm (_ID), op_params[0] = M_logical, op_params[1] = flags.
void ggml_cuda_op_mul_mat_hilo(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_hilo_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
