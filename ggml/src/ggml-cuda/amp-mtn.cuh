#pragma once
// Plain Q4_K, Q5_K, Q6_K, Q4_0 and IQ4_XS weights times 9 to some hundred F32 rows on the int8 tensor cores of Ampere (amp-mtn-kernel.cuh): the next turn of a chat, a tool
// result. The work is cut by rows and by keys, so few rows of weights keep all SMs busy too (amp-mm.cu: 64 columns on 1024 rows are 8 tiles). It reads the
// activation of the generic path, which the norm or the GLU in front may have written.
// GGML_CUDA_AMP_MTN, bits: 1 = 9 to 32 rows, 2 = with that also several matrices on the same rows in one launch (Q, K and V, gate and up), 4 = with that more
// rows (Q6_K up to 40), 8 = weights of every size, for tests, 16 = Q4_0 weights too, 32 = IQ4_XS weights with 9 to 32 rows in place of mmvq-iq4xs-wide.cuh; default 7, 0 = mmq-few.cu, amp-mm.cu and the generic kernels.
#include "amp-mm.cuh"
#include "amp-mt.cuh"

// whether n rows on one matrix of m rows and K columns take this path
bool ggml_cuda_amp_mtn_takes(int device, ggml_type type, int64_t m, int64_t K, int64_t n);
// the same for a Q4_K weight that is packed 16 rows by 256 values (g15-q4u-s4.cuh). GGML_CUDA_AMP_MTN_PACKED = fewest rows, default 33, 0 = never
int ggml_cuda_amp_mtn_packed_rows(); // INT_MAX: never
bool ggml_cuda_amp_mtn_packed(int device, const ggml_tensor * w, int64_t n);
bool ggml_cuda_amp_mtn_packed_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * dst);
// false: not taken, nothing launched
bool ggml_cuda_amp_mtn_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream);

// Several weights on the same rows x in one launch: whether w may join, how many of the n members to take from the first one on (one type), the launch
bool ggml_cuda_amp_mtn_groups(int device, const ggml_tensor * w, const ggml_tensor * x);
int  ggml_cuda_amp_mtn_group_fits(int device, const ggml_cuda_amp_mt_member * it, int n, int64_t rows);
void ggml_cuda_amp_mtn_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);
