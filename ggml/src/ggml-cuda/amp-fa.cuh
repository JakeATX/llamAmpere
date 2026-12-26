#pragma once
// Prompt attention on Ampere tensor cores for F16 K and V (head sizes 64, 128, 256): one head and 128 queries per block, two warp groups that
// take turns on the tensor cores, F32 sums of P V. Same products as the generic kernel (F16 q, k, v and p), but p keeps its small values and the
// sums are F32, so the result is closer to the exact one. GGML_CUDA_AMP_FA=0 or LLAMA_DEFAULTS=legacy: the generic kernel.
#include "common.cuh"

struct amp_sjp_row;

// sj: K and V are in the basis of an SJ-KVaRN 4/4 cache of paired heads, the launch rotates the result back; with sj->x also the queries are read from there, and
// their norm and rotations done where they are loaded. Q only gives the shape then
bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const amp_sjp_row * sj = nullptr);

// prompt batches on this card may come with a mask of one bit per cell (I32) instead of F16
bool ggml_cuda_amp_fa_mask_bits(int device);

// One attention block runs per SM, so the blocks of a launch finish in waves and the last one can leave most of the card idle. Number of key
// ranges to split every row into so that it is filled best: each range is a block of its own that writes partial sums (part_bytes per range, at
// most part_limit for all of them), a small kernel adds them up. 1 = no split.
static inline int ggml_cuda_amp_fa_segs(const int64_t blocks, const int nsm, const int n_ktiles, const int64_t part_bytes, const int64_t part_limit) {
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
