#pragma once

#include "common.cuh"

// Decode attention on a Q8_0 or Q4_0 K/V cache with heads of 128 or 256: every cell is read once for all query rows (query heads x tokens) of
// its KV head, where the vector kernels read it once per row. Up to 64 query rows per KV head. Any extra source or parameter of the node
// (SJ-KVaRN, sparse attention, streamed rows, position bias) is declined.
// On by default; GGML_CUDA_FATTN_Q8_TC=0 (or LLAMA_DEFAULTS=legacy): the vector kernels.
bool ggml_cuda_fattn_q8_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// The mask of a sliding window's ring (ggml_kq_mask_window) of which a fifth or more is out of every query's sight: the decode kernels then read the cells a
// query can see only. GGML_CUDA_FATTN_WINDOW=0 = all cells
bool ggml_cuda_fattn_window(const ggml_tensor * mask, int64_t n_kv);

// the kernel would take this node (its mask may be a descriptor without data)
bool ggml_cuda_fattn_q8_tc_takes(int device, const ggml_tensor * dst);
