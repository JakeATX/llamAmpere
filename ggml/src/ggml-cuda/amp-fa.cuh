#pragma once
// Prompt attention on Ampere tensor cores for F16 K and V (head sizes 64, 128, 256): one head and 128 queries per block, two warp groups that
// take turns on the tensor cores, F32 sums of P V. Same products as the generic kernel (F16 q, k, v and p), but p keeps its small values and the
// sums are F32, so the result is closer to the exact one. GGML_CUDA_AMP_FA=0 or LLAMA_DEFAULTS=legacy: the generic kernel.
#include "common.cuh"

struct amp_sjp_row;

// sj: K and V are in the basis of an SJ-KVaRN 4/4 cache of paired heads, the launch rotates the result back; with sj->x also the queries are read from there, and
// their norm and rotations done where they are loaded. Q only gives the shape then
// rec: K and V only hold the cells of that cache that are not sealed, the kernel reads the others from the records (amp-fa-rec.cuh)
struct ggml_cuda_amp_fa_records {
    const char *    body; // of the first of these heads
    const int32_t * desc;
    int64_t         n_kv;
    // set: the kernel takes the other cells from the q8_0 rows of the cache (two heads each), K and V only give the shape
    const char *    k, * v;
    size_t          k_row, k_head, v_row, v_head; // bytes from cell to cell, from pair to pair
};
bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const amp_sjp_row * sj = nullptr, const ggml_cuda_amp_fa_records * rec = nullptr);

// Batches of T tokens for which the sealed cells are not written out as F16 first. GGML_CUDA_AMP_FA_REC: sum of 1 = less than 128 tokens, 2 = less than 384, 4 = more; default 0. 8 = the cells that
// are not sealed are not written out either, if the cache has them in q8_0.
// Needs GGML_CUDA_AMP_SJP_FUSE
bool ggml_cuda_amp_fa_rec_on(int device, int64_t T);
bool ggml_cuda_amp_fa_raw_on();

// Fewest tokens of a batch that ggml_cuda_amp_fa_try takes if several query heads share a KV head: GGML_CUDA_AMP_FA_FEW, 0 = the default of 96. The tiles of 128
// rows then hold the tokens of all these heads one head after the other (amp-fa-few.cu), so that they are full and K and V are read as many times less.
constexpr int64_t GGML_CUDA_AMP_FA_PACKED = 512; // tokens, more fill tiles of their own
int ggml_cuda_amp_fa_few();
// Rows of one head (tokens rounded up to 8 or 16) for a batch of T tokens, 0: every head begins a tile
static inline int ggml_cuda_amp_fa_few_rows(const int64_t T, const int64_t gqa) {
    if (T > GGML_CUDA_AMP_FA_PACKED || gqa < 2) {
        return 0;
    }
    const auto tiles = [&](const int64_t per) { return (gqa*per + 127)/128; };
    const int64_t p8 = (T + 7)/8*8, p16 = (T + 15)/16*16, per = tiles(p8) < tiles(p16) ? p8 : p16; // a warp has 16 rows, of two heads with 8 each
    return tiles(per) < gqa*((T + 127)/128) && 5*gqa*T >= 2*tiles(per)*128 ? (int) per : 0; // at least 40% of the rows are tokens
}
// batches of less than 96 tokens that are worth it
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
