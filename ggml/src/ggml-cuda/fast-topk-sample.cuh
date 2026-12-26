#pragma once

#include "common.cuh"

// [FTK] exact two-launch top-k for wide rows (target verify / tree rows over 64K..262K vocabularies), see fast-topk-kernels.cuh.
// Output: the k first entries of a stable descending sort (lower column first on ties, -0 == +0, NaN last), deterministic.
// GGML_CUDA_FAST_TOPK: 1 (default) = (a) rows of >= 16,384 columns with k <= 64 that the split path would take (same list
// as the split path), (b) with GGML_CUDA_TOPK_SELECT unset, rows of > 32,768 columns with k 65..128 that would fall to the
// full-row fallback (that fallback, CUB DeviceTopK where available, keeps the same set up to ties at the k-th value, but
// unsorted). 0 = off (previous routes).
// GGML_CUDA_TOPK_SELECT=2/3, GGML_CUDA_TOPK_SPLIT=0/2, GGML_CUDA_TOPK_THR and the opt-in bisect / histogram / radix routes
// that run first keep their own routes. CUDA only (32-lane warps); HIP / MUSA builds keep the previous routes.
bool ggml_cuda_fast_topk_enabled();
bool ggml_cuda_fast_topk_try(ggml_cuda_pool & pool, const float * src, int * dst, int64_t ncols, int64_t nrows, int64_t k,
                             cudaStream_t stream);
