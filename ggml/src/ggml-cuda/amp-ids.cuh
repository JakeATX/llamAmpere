#pragma once
// The map from experts to token rows of a prompt's mixture-of-experts layer (moe-prefill-var.cu: header, active experts, their rows and tiles), built by
// several blocks: count per block, prefix sums in one block, fill per block; under 4,096 pairs all three in one block. An expert's rows are sorted by token,
// so a prompt gives the same bits in every run: kernels whose min terms depend on the tile (Q5_K) otherwise change in the last bits with the timing.
// GGML_CUDA_AMP_IDS=0 (or LLAMA_DEFAULTS=legacy): the one-block kernel. GGML_CUDA_AMP_IDS_SORTED=0: rows in the order of arrival, short prompts as with =0.
#include "common.cuh"

struct ggml_cuda_amp_ids_args {
    const char * ids;      // I32 [n_used, n_tok]
    int64_t      nb0, nb1;
    int          n_used, n_tok;
    int          ne11;     // rows per token of the activation: 1 or n_used
    int          n_expert;
    int          max_tiles[3]; // of 128, 64 and 32 rows
    int *        out;      // 5 + n_expert + (n_expert + 1) + 2*n_pairs + 2*(tiles) values
    int *        hist;     // ggml_cuda_amp_ids_scratch(n_expert) values
};

int64_t ggml_cuda_amp_ids_scratch(int n_expert);
bool    ggml_cuda_amp_ids(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ids_args & a); // false: nothing launched
