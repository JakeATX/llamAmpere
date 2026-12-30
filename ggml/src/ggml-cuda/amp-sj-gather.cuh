#pragma once
// Prompts on an SJ-KVaRN 4/4 cache of which the card holds a part (kv-tier-buf.cu, Stage 3). The prompt kernels then get what they get on a cache that lies on the card as
// a whole: either the records themselves, put together from their strips, or the F16 rows of the sealed cells. Without this each batch reads all sealed cells in host
// memory. GGML_CUDA_AMP_SJ_TIER + 4 turns it on.
#include "common.cuh"

struct ggml_cuda_amp_sj_part {
    const ggml_tensor * body = nullptr;
    const ggml_tensor * desc = nullptr;
    int                 heads = 0; // of 256 channels, in a record: heads of 256 or pairs of 128
    int                 n_kv  = 0;
};

// body is such a cache
bool ggml_cuda_amp_sj_part_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c);

// Of the heads [first, first + n): their records one behind the other, at to (16-byte aligned), and behind them the descriptor that belongs to them
size_t          ggml_cuda_amp_sj_part_bytes (const ggml_cuda_amp_sj_part & c, int n);
const int32_t * ggml_cuda_amp_sj_part_gather(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c, int first, int n, char * to);
// the sealed ones of the cells [from, from + rows) as F16, a plane of rows rows by head, or two planes with 128 channels each
void            ggml_cuda_amp_sj_part_expand(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_part & c, int first, int n, half2 * k, half2 * v, int from, int rows, bool halves);
