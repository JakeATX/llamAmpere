#pragma once

// Slot copy into a managed sparse-down bank (moe-sparse-down-bank.cu) for kernels that copy expert slots
// from host memory. ggml_cuda_msd_cm_copy handles a (src, dst, bytes) copy whose destination lies in a
// managed bank held channel-major: src holds whole row-major slots and is written converted. It returns
// false (and does nothing) for any other destination, which the caller copies as before. A destination
// in a channel-major bank that is not a run of whole slots is a broken invariant of the cache: trap.
// Each block of the caller takes tiles part, part + n_parts, ... of the copy. Every thread of the block
// must make the call with the same arguments: the tile loop synchronizes the block.

#include "moe-sparse-down.cuh"

static constexpr int GGML_CUDA_MSD_CM_ROWS = 32; // rows per tile: one 32-byte write per plane
static constexpr int GGML_CUDA_MSD_CM_BLKS = 16; // 32-input blocks per tile: 272 or 288 contiguous source bytes per row
static constexpr int GGML_CUDA_MSD_CM_WORDS = 8; // 4-byte source loads in flight per thread

static __device__ __forceinline__ bool ggml_cuda_msd_cm_copy(
        const ggml_cuda_msd_cm_table * tab, const uint8_t * src, uint8_t * dst, size_t bytes, int part, int n_parts) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(tab); GGML_UNUSED(src); GGML_UNUSED(dst); GGML_UNUSED(bytes); GGML_UNUSED(part); GGML_UNUSED(n_parts);
    return false;
#else
    if (tab == nullptr || bytes == 0) {
        return false;
    }
    const unsigned long long d = (uintptr_t) dst;
    const int n = tab->n;
    int hit = -1;
    for (int i = 0; i < n; ++i) {
        if (d < tab->e[i].hi && d + bytes > tab->e[i].lo) {
            hit = i;
            break;
        }
    }
    if (hit < 0) {
        return false;
    }
    const ggml_cuda_msd_cm_entry & e = tab->e[hit];
    if (*e.layout != GGML_CUDA_MSD_LAYOUT_CM) {
        return false;
    }
    if (d < e.lo || d + bytes > e.hi || (d - e.lo) % e.stride != 0 || bytes % e.stride != 0) {
        __trap();
    }

    // odd word pitch: the plane pass (one row per lane) hits 32 different banks
    __shared__ uint8_t tile[GGML_CUDA_MSD_CM_ROWS * (GGML_CUDA_MSD_CM_BLKS * 18 + 4)];
    const int    blk   = e.fmt == GGML_CUDA_MSD_Q4_0 ? 18 : 17;
    const int    sb    = blk - 16;
    const int    pitch = GGML_CUDA_MSD_CM_BLKS * blk + 4;
    const int    M     = e.M;
    const int    G     = e.G;
    const size_t rb    = (size_t) G * blk;
    const int    tr    = (M + GGML_CUDA_MSD_CM_ROWS - 1) / GGML_CUDA_MSD_CM_ROWS;
    const int    tg    = (G + GGML_CUDA_MSD_CM_BLKS - 1) / GGML_CUDA_MSD_CM_BLKS;
    const long long per_slot = (long long) tr * tg;
    const long long n_tiles  = (long long) (bytes / e.stride) * per_slot;

    for (long long ti = part; ti < n_tiles; ti += n_parts) {
        const long long slot = ti / per_slot;
        const int       rem  = (int) (ti - slot * per_slot);
        const int       r0   = (rem / tg) * GGML_CUDA_MSD_CM_ROWS;
        const int       g0   = (rem % tg) * GGML_CUDA_MSD_CM_BLKS;
        const int       nr   = min(GGML_CUDA_MSD_CM_ROWS, M - r0);
        const int       cb   = min(GGML_CUDA_MSD_CM_BLKS, G - g0) * blk;
        const uint8_t * sp   = src + (size_t) slot * e.stride + (size_t) r0 * rb + (size_t) g0 * blk;
        uint8_t *       dp   = dst + (size_t) slot * e.stride;

        // the source span of a row, [lo, lo + cb), is read as the aligned words that overlap it
        const int wpr = (cb + 2) / 4 + 1;
        const int nw  = nr * wpr;
        for (int i0 = threadIdx.x; i0 < nw; i0 += GGML_CUDA_MSD_CM_WORDS * blockDim.x) {
            uint32_t v[GGML_CUDA_MSD_CM_WORDS];
#pragma unroll
            for (int k = 0; k < GGML_CUDA_MSD_CM_WORDS; ++k) {
                const int i = i0 + k * blockDim.x;
                v[k] = 0;
                if (i < nw) {
                    const int       row = i / wpr;
                    const uintptr_t lo  = (uintptr_t) (sp + (size_t) row * rb);
                    const uintptr_t a   = (lo & ~(uintptr_t) 3) + 4 * (uintptr_t) (i - row * wpr);
                    if (a >= lo && a + 4 <= lo + cb) {
                        v[k] = __ldcs((const unsigned int *) a);
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            if (a + j >= lo && a + j < lo + cb) {
                                v[k] |= (uint32_t) *(const uint8_t *) (a + j) << (8 * j);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < GGML_CUDA_MSD_CM_WORDS; ++k) {
                const int i = i0 + k * blockDim.x;
                if (i < nw) {
                    const int       row = i / wpr;
                    const uintptr_t lo  = (uintptr_t) (sp + (size_t) row * rb);
                    const uintptr_t a   = (lo & ~(uintptr_t) 3) + 4 * (uintptr_t) (i - row * wpr);
                    for (int j = 0; j < 4; ++j) {
                        const long long c = (long long) (a + j) - (long long) lo;
                        if (c >= 0 && c < cb) {
                            tile[row * pitch + (int) c] = (uint8_t) (v[k] >> (8 * j));
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nr * cb; i += blockDim.x) {
            const int    row  = i % nr;
            const int    rest = i / nr;
            const int    b    = rest % blk;
            const int    g    = rest / blk;
            const size_t gb   = (size_t) (g0 + g) * blk * (size_t) M;
            const size_t off  = b < sb ? gb + (size_t) (r0 + row) * sb + b : gb + (size_t) sb * M + (size_t) (b - sb) * M + (size_t) (r0 + row);
            dp[off] = tile[row * pitch + g * blk + b];
        }
        __syncthreads();
    }
    return true;
#endif
}
