#pragma once

// Keyed Gumbel-max pick on the card for noise-coupled speculation (LLAMA_SPEC_COUPLED_GUMBEL=1).
//
// token = argmax_i (logit_i / temp + G(seed, pos, id_i)), ties: lowest id, non-finite logits skipped. The key hash and the
// uniform are the integer / exact-double steps of common/sampling-hash.h and match it bit for bit; G adds two double
// logs, where the device and host math libraries may differ in the last bit. The hash part compiles as plain C++ too.
//
// Not wired into a graph yet: the C API at the end is for a fused verify and for parity tests.

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define COUPLED_GUMBEL_FN __host__ __device__ __forceinline__
#else
#define COUPLED_GUMBEL_FN inline
#endif

COUPLED_GUMBEL_FN uint64_t coupled_gumbel_fmix(uint64_t x) {
    x = (x ^ (x >> 33)) * 0xff51afd7ed558ccdULL;
    x = (x ^ (x >> 33)) * 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

// the part of the key shared by every id of one row
COUPLED_GUMBEL_FN uint64_t coupled_gumbel_row_key(uint64_t seed, uint64_t pos) {
    return coupled_gumbel_fmix(seed * 0x9e3779b97f4a7c15ULL + 0x632be59bd9b4e019ULL) ^ coupled_gumbel_fmix(pos + 0x8cb92ba72f3d8dd7ULL);
}

COUPLED_GUMBEL_FN double coupled_gumbel_uniform(uint64_t row_key, int32_t id) {
    const uint64_t h = coupled_gumbel_fmix(row_key ^ ((uint64_t) (uint32_t) id * 0xd1342543de82ef95ULL));
    return ((double) (h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
}

COUPLED_GUMBEL_FN double coupled_gumbel_noise(uint64_t row_key, int32_t id) {
    return -log(-log(coupled_gumbel_uniform(row_key, id)));
}

// one per row; temp > 0 is the request temperature
struct ggml_cuda_coupled_gumbel_key {
    uint64_t seed;
    uint64_t pos;
    float    temp;
    int32_t  reserved;
};

#if defined(__CUDACC__)
#include <cuda_runtime.h>

extern "C" {

// Compact rows (survivors of the request's filters): ids / logits hold n_rows rows of `stride` entries, count[r] of them
// valid. out[r] = the picked token id, -1 for a row without a finite logit. All pointers are device pointers.
cudaError_t ggml_cuda_coupled_gumbel_pick_compact(const int32_t * ids, const float * logits, const int32_t * count, int32_t stride,
        const ggml_cuda_coupled_gumbel_key * keys, int32_t * out, int32_t n_rows, cudaStream_t stream);

// Full rows of n_vocab logits (no filter: top_k = 0, top_p = 1, min_p = 0). work holds the per-split winners.
size_t ggml_cuda_coupled_gumbel_vocab_work_size(int32_t n_vocab, int32_t n_rows);
cudaError_t ggml_cuda_coupled_gumbel_pick_vocab(const float * logits, int32_t n_vocab, const ggml_cuda_coupled_gumbel_key * keys,
        void * work, size_t work_size, int32_t * out, int32_t n_rows, cudaStream_t stream);

}
#endif
