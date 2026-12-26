#pragma once
// Prompt attention on Ampere tensor cores for F16 K and V (head sizes 64, 128, 256): one head and 128 queries per block, two warp groups that
// take turns on the tensor cores, F32 sums of P V. Same products as the generic kernel (F16 q, k, v and p), but p keeps its small values and the
// sums are F32, so the result is closer to the exact one. GGML_CUDA_AMP_FA=0 or LLAMA_DEFAULTS=legacy: the generic kernel.
#include "common.cuh"

struct amp_sjp_row;

// sj: K and V are in the basis of an SJ-KVaRN 4/4 cache of paired heads, the launch rotates the result back; with sj->x also the queries are read from there, and
// their norm and rotations done where they are loaded. Q only gives the shape then
bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const amp_sjp_row * sj = nullptr);

// Fewest tokens of a batch that ggml_cuda_amp_fa_try takes if several query heads share a KV head: GGML_CUDA_AMP_FA_FEW, 0 = the default of 96. Up to 64 tokens
// a tile of 128 rows then holds 2, 4, 8 or 16 query heads of the same KV head (amp-fa-few.cu), so that it is full and K and V are read as many times less.
int ggml_cuda_amp_fa_few();
// Tokens of one head per tile (8, 16, 32 or 64) for a batch of T tokens, 0: a tile holds one head
static inline int ggml_cuda_amp_fa_few_rows(const int64_t T, const int64_t gqa) {
    if (T > 64 || gqa < 2) {
        return 0;
    }
    const int per = T <= 8 && gqa > 8 ? 8 : T <= 16 ? 16 : T <= 32 ? 32 : 64; // 8 heads fill a tile with 16 rows each
    const int64_t tiles = (gqa*per + 127)/128;
    return 5*gqa*T >= 2*tiles*128 ? per : 0; // at least 40% of the rows are tokens
}
// batches of 9 to 95 tokens that are worth it
static inline bool ggml_cuda_amp_fa_few_takes(const int64_t T, const int64_t gqa) {
    const int from = ggml_cuda_amp_fa_few();
    return from > 0 && T >= from && (T > 64 || ggml_cuda_amp_fa_few_rows(T, gqa) > 0);
}

// prompt batches on this card may come with a mask of one bit per cell (I32) instead of F16
bool ggml_cuda_amp_fa_mask_bits(int device);

// One attention block runs per SM, so the blocks of a launch finish in waves and the last one can leave most of the card idle. Number of key
// ranges to split every row into so that it is filled best: each range is a block of its own that writes partial sums (part_bytes per range, at
// most part_limit for all of them), a small kernel adds them up. 1 = no split. wide: few blocks with little to add up, down to one key tile per range as
// long as every SM gets one block at most.
static inline int ggml_cuda_amp_fa_segs(const int64_t blocks, const int nsm, const int n_ktiles, const int64_t part_bytes, const int64_t part_limit, const bool wide = false) {
    if (wide && blocks*8 <= nsm && n_ktiles > 1) {
        const int64_t s = std::min<int64_t>({ nsm/blocks, n_ktiles, 32, std::max<int64_t>(1, part_limit/part_bytes) });
        return (int) s;
    }
    double best = 0.0;
    int segs = 1;
    for (int s = 1; s <= 8 && (s == 1 || (s*part_bytes <= part_limit && n_ktiles >= 8*s)); ++s) {
        const int64_t waves = (blocks*s + nsm - 1)/nsm;
        const double fill = (double) (blocks*s)/(double) (waves*nsm) - 0.01*(s - 1);
        if (fill > best + 0.02) {
            best = fill;
            segs = s;
        }
    }
    return segs;
}
