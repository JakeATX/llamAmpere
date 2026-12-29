#pragma once
// Prompt attention on Ampere tensor cores for F16 K and V (head sizes 64, 128, 256; 512 in amp-fa-wide.cu): one head and 128 queries per block, two warp groups that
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
};
// part: K, V and the mask are one range of the cells. dst only gives the shape, the undivided sums of the range go to part: segs sets (the range is cut into
// that many pieces, each a block of its own) of [D, heads, T] sums and [heads, T] pairs of the largest exponent (base 2) and the sum of P
struct ggml_cuda_amp_fa_part {
    float  * sums;
    float2 * ml;
    int      segs;
};
bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const amp_sjp_row * sj = nullptr, const ggml_cuda_amp_fa_records * rec = nullptr,
        const ggml_cuda_amp_fa_part * part = nullptr);
// adds the sums of a range to acc and acc_ml, rows = T*heads of 256 values; first: they hold nothing yet (amp-fa-chunk.cu)
void ggml_cuda_amp_fa_chunk_add(const ggml_cuda_amp_fa_part & p, float * acc, float2 * acc_ml, int64_t rows, bool first, cudaStream_t stream);

// Batches of T tokens for which the sealed cells are not written out as F16 first. GGML_CUDA_AMP_FA_REC: sum of 1 = less than 128 tokens, 2 = less than 384, 4 = more,
// 8 = any batch if neither the F16 rows nor the int8 keys of one pair of heads fit their memory (no_room); default 11. Needs GGML_CUDA_AMP_SJP_FUSE
bool ggml_cuda_amp_fa_rec_on(int device, int64_t T, bool no_room = false);
// GGML_CUDA_AMP_FA_REC has 8 and dst is a prompt with a one-bit mask on 4/4 records of a single pair of 128-wide KV heads (other shapes were not measured). Its reserve
// may then grow to the F16 rows of the pair; where these do not fit, the int8 launch takes the mask, and where its rows do not fit either the records are read
bool ggml_cuda_amp_fa_long(int device, const ggml_tensor * dst);

// Fewest tokens of a batch that ggml_cuda_amp_fa_try takes if several query heads share a KV head: GGML_CUDA_AMP_FA_FEW, default 9, in caches of up to 8,192 cells
// (sliding windows) 4, 0 = 96. The tiles of 128 rows then hold the tokens of all these heads one head after the other (amp-fa-few.cu), so that they are full and K and V are read as many times less.
constexpr int64_t GGML_CUDA_AMP_FA_PACKED = 512; // tokens, more fill tiles of their own
int ggml_cuda_amp_fa_few(int64_t n_kv);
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
static inline bool ggml_cuda_amp_fa_few_takes(const int64_t T, const int64_t gqa, const int64_t n_kv) {
    const int from = ggml_cuda_amp_fa_few(n_kv);
    return from > 0 && T >= from && (T > 64 || ggml_cuda_amp_fa_few_rows(T, gqa) > 0);
}

// Heads of 512 values, amp-fa-wide.cu: 64 queries per block, key tiles of 32 cells. GGML_CUDA_AMP_FA_WIDE: sum of 1 = K of 512 values, 2 = K of 576 (latent
// attention); default 1. 0 (or LLAMA_DEFAULTS=legacy) = the generic kernel, which adds up in F16
constexpr int GGML_CUDA_AMP_FA_WIDE_ROWS = 64, GGML_CUDA_AMP_FA_WIDE_KEYS = 32;
bool ggml_cuda_amp_fa_wide_takes(int64_t DK, int64_t DV);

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
