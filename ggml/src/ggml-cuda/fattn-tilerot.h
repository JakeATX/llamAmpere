#pragma once

// [TILEROT] index math for the rotated K/V tile order of the multi-stage f16 MMA flash-attention kernel
// (GGML_CUDA_FA_KVROT=1, port of upstream #32407). Host + device so tests/test-fa-tilerot.cpp can check the
// stream-K partition on the CPU: every (output tile, live K/V tile) pair is read by exactly one CUDA block.

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
#define GGML_FA_TILEROT_HD __host__ __device__
#else
#define GGML_FA_TILEROT_HD
#endif

// Start (in continuous kbc space) of the CUDA block that holds kbc_tile_start, the first kbc of an output tile.
// Block b covers [b*nkbc/nblocks, (b+1)*nkbc/nblocks); this inverts that formula.
static inline GGML_FA_TILEROT_HD int ggml_fa_tilerot_block_start(const int64_t kbc_tile_start, const int64_t nkbc, const int64_t nblocks) {
    const int64_t b_first = ((kbc_tile_start + 1)*nblocks - 1) / nkbc;
    return (int) (b_first*nkbc / nblocks);
}

// A block reads K/V tiles [kb0_start, kb0_stop) of a rotated range (kb0_stop may exceed iter_k: those wrap to 0).
// Tiles >= kb0_max are fully masked and skipped. Returns the number of tiles read; *kb_first = the first one.
static inline GGML_FA_TILEROT_HD int ggml_fa_tilerot_count(const int kb0_start, const int kb0_stop, const int kb0_max, const int iter_k,
        int * kb_first) {
    const int pre  = kb0_stop < kb0_max ? kb0_stop - kb0_start : kb0_max - kb0_start;
    const int post = kb0_stop - iter_k < kb0_max ? kb0_stop - iter_k : kb0_max;
    const int nkb_pre  = pre  > 0 ? pre  : 0;
    const int nkb_post = post > 0 ? post : 0;
    *kb_first = nkb_pre == 0 && nkb_post > 0 ? 0 : kb0_start;
    return nkb_pre + nkb_post;
}

// Next K/V tile after kb in the rotated order (wraps at the first fully masked tile).
static inline GGML_FA_TILEROT_HD int ggml_fa_tilerot_next(const int kb, const int kb0_max) {
    return kb + 1 == kb0_max ? 0 : kb + 1;
}

// Host: does the rotation change any block's K/V start tile for this stream-K grid (no causal mask)? A block that
// starts inside an output tile is rotated when the block that opened that tile started in an earlier tile, and every
// later tile of a block that started mid-tile is rotated by its start offset. Grids of whole tiles are unchanged.
static inline bool ggml_fa_tilerot_changes_order(const int64_t nblocks, const int64_t ntiles, const int iter_k) {
    const int64_t nkbc = ntiles*iter_k;
    if (nblocks <= 0 || iter_k <= 1) {
        return false;
    }
    for (int64_t b = 0; b < nblocks; ++b) {
        const int64_t kbc      = b*nkbc / nblocks;
        const int64_t kbc_stop = (b + 1)*nkbc / nblocks;
        const int     kb0      = (int) (kbc % iter_k);
        if (kbc >= kbc_stop || kb0 == 0) {
            continue;
        }
        if ((kbc - ggml_fa_tilerot_block_start(kbc - kb0, nkbc, nblocks)) % iter_k != kb0) {
            return true; // first tile rotated
        }
        if (kbc_stop > kbc - kb0 + iter_k) {
            return true; // reaches a later tile, rotated by -kb0
        }
    }
    return false;
}
