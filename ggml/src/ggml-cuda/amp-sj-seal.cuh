#pragma once
// Seals scalar 4/4 records of SJ-KVaRN caches (heads of 128 or 256 channels, 128 tokens) in float arithmetic: ../ggml-sjkvarn-fp32.h, byte for byte.
// The kernel of sjkvarn-seal.cu takes 0.5 ms per record, most of it for its sums in double precision.
#include "common.cuh"

struct ggml_cuda_amp_sj_seal {
    const char *    k;           // rows that are not sealed, F16, Q8_0 or TQ6_0
    const char *    v;
    uint8_t *       body;        // records
    const int32_t * desc;        // descriptor of the cache, or nullptr: rows and records in order
    size_t          k_nb1, v_nb1;
    int             type_k, type_v;
    int             D, hkv, groups, iters;
};

bool ggml_cuda_amp_sj_seal_fits(int device, int D, int G, int bits_k, int bits_v);
void ggml_cuda_amp_sj_seal_launch(const ggml_cuda_amp_sj_seal & a, cudaStream_t stream);
