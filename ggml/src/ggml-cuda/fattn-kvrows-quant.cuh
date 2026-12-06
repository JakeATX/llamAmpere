// Indirect kv_rows tile loaders, SMEM layout, and cp.async staging helpers for fattn-mma-f16/turbo.
// Included by fattn-mma-f16.cuh right after the base tile helpers.

#pragma once

struct fattn_mma_kvrows_smem_layout {
    size_t stage_off;
    size_t tile_idx_off;
    size_t nbytes_total;
};

static constexpr __host__ __device__ size_t ggml_cuda_fattn_align16_sz(const size_t x) {
    return (x + 15) & ~size_t(15);
}

static constexpr __host__ __device__ fattn_mma_kvrows_smem_layout ggml_cuda_fattn_mma_compute_smem_layout(
        const bool   Q_in_reg,
        const size_t nbytes_Q,
        const size_t nbytes_KV,
        const size_t nbytes_mask,
        const size_t nbytes_combine,
        const bool   turbo_stage,
        const size_t raw_bytes,
        const bool   has_kv_rows,
        const int    nbatch_fa) {
    // When Q_in_reg is true, tile_Q is dead once Q is loaded into Q_B registers before the KV loop starts,
    // and combine reuses SMEM after the KV loop finishes. Placing raw staging and tile_idx after KV+mask
    // (instead of max(nbytes_Q, KV+mask)) reclaims ~16.7 KiB on D=256 (8,8), keeping Q8/TQ/T4 <= 34 KiB (2 CTAs/SM).
    // Review 12-04 (QWEN4DAY0): the Q-overlap saving changed occupancy (stream-k split, summation order) of every model's
    // turbo/Q8/TQ attention. Keep the stock offset max(Q, KV+mask); kv_rows only appends its tile_idx after the staging.
    const size_t kv_mask      = nbytes_KV + nbytes_mask;
    const size_t kv_end       = Q_in_reg ? (nbytes_Q > kv_mask ? nbytes_Q : kv_mask) : (nbytes_Q + kv_mask);
    const size_t stage_off    = ggml_cuda_fattn_align16_sz(kv_end);
    const size_t after_stage  = turbo_stage ? stage_off + raw_bytes : kv_end;
    const size_t tile_idx_off = ggml_cuda_fattn_align16_sz(after_stage);
    const size_t loop_end     = has_kv_rows ? (tile_idx_off + size_t(2 * nbatch_fa) * sizeof(int32_t)) : after_stage;
    const size_t q_or_comb    = nbytes_Q > nbytes_combine ? nbytes_Q : nbytes_combine;
    const size_t total        = q_or_comb > loop_end ? q_or_comb : loop_end;
    return fattn_mma_kvrows_smem_layout{stage_off, tile_idx_off, total};
}

template<int nwarps, int nbatch_fa>
static __device__ __forceinline__ void flash_attn_ext_kvrows_load_indices(
        int32_t * const __restrict__ dst_idx,
        const int32_t * const __restrict__ indices,
        const int k_0,
        const int n_valid_rows) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    for (int i = tid; i < nbatch_fa; i += nwarps * warp_size) {
        const int pos = k_0 + i;
        dst_idx[i] = (pos < n_valid_rows) ? __ldg(indices + pos) : -1;
    }
}

template<int row_bytes>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_layout_rows(
        const char * src_base, const int stride_bytes, int & pitch, int & off) {
    pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes);
    off   = flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes) ? (int) ((uintptr_t) src_base & 15) : 0;
}

template<int nthreads, int nrows, int row_bytes, bool cache_global>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_issue_rows(
        const unsigned int dst32, char * const __restrict__ dst_generic,
        const char * const __restrict__ src_base, const int stride_bytes,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes);
    const int tid = threadIdx.y * ggml_cuda_get_physical_warp_size() + threadIdx.x;
    if constexpr (row_bytes % 16 == 0) {
        constexpr int chunks_per_row = row_bytes / 16;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            const int32_t idx = tile_idx[row];
            if (idx >= 0) {
                flash_attn_ext_turbo_stage_cp16<cache_global>(
                    dst32 + row * pitch + off, src_base + int64_t(idx) * stride_bytes + off);
            } else {
                *(uint4 *) (dst_generic + row * pitch + off) = uint4{};
            }
        }
        return;
    }
    if (flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes)) {
        const int a = (int) ((uintptr_t) src_base & 15);
        const char * aligned_base = src_base - a;
        const int chunks_per_row = (a + row_bytes + 15) / 16;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            const int32_t idx = tile_idx[row];
            if (idx >= 0) {
                flash_attn_ext_turbo_stage_cp16<cache_global>(
                    dst32 + row * pitch + off, aligned_base + int64_t(idx) * stride_bytes + off);
            } else {
                *(uint4 *) (dst_generic + row * pitch + off) = uint4{};
            }
        }
    } else {
        static_assert(row_bytes % 4 == 0, "packed rows are 4-byte multiples");
        constexpr int chunks_per_row = row_bytes / 4;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 4;
            const int32_t idx = tile_idx[row];
            if (idx >= 0) {
                cp_async_ca_4(dst32 + row * pitch + off, src_base + int64_t(idx) * stride_bytes + off);
            } else {
                *(uint32_t *) (dst_generic + row * pitch + off) = 0u;
            }
        }
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_q8_0_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 4");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    const half2 bias = __ushort_as_half2_pair(0x6480);

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const int i0 = 2 * (col_offset + col);
        const block_q8_0 * blocks = (const block_q8_0 *) (KV_base + int64_t(kv_row) * stride_bytes);
        const block_q8_0 & block = blocks[i0 / QK8_0];
        const int iq = i0 % QK8_0;
        const half2 d2 = __half2half2(block.d);
        const uint16_t * qp = (const uint16_t *) (block.qs + iq);
        const uint32_t w0 = __byte_perm((uint32_t) qp[0], (uint32_t) qp[1], 0x5410) ^ 0x80808080u;
        const uint32_t w1 = __byte_perm((uint32_t) qp[2], (uint32_t) qp[3], 0x5410) ^ 0x80808080u;
        uint4 decoded;
        half2 * values = reinterpret_cast<half2 *>(&decoded);
        values[0] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x5140)), bias);
        values[1] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x7362)), bias);
        values[2] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x5140)), bias);
        values[3] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x7362)), bias);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_q5_1_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 4");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    const half2 bias = __ushort_as_half2_pair(0x6400);

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const int i0 = 2 * (col_offset + col);
        const block_q5_1 * blocks = (const block_q5_1 *) (KV_base + int64_t(kv_row) * stride_bytes);
        const block_q5_1 & block = blocks[i0 / QK5_1];
        const int iq = i0 % QK5_1;
        const half2 dm = block.dm;
        const half2 d2 = __low2half2(dm);
        const half2 m2 = __high2half2(dm);
        const uint16_t * qhp = (const uint16_t *) block.qh;
        const uint16_t * qsp = (const uint16_t *) (block.qs + (iq & 15));
        const uint32_t qh    = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
        const int      shift = (iq & 16) >> 2;
        const uint32_t n0    = (__byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410) >> shift) & 0x0F0F0F0Fu;
        const uint32_t n1    = (__byte_perm((uint32_t) qsp[2], (uint32_t) qsp[3], 0x5410) >> shift) & 0x0F0F0F0Fu;
        const uint32_t hb    = qh >> iq;
        const uint32_t h0    = ((hb & 0x01u) << 4) | ((hb & 0x02u) << 11) | ((hb & 0x04u) << 18) | ((hb & 0x08u) << 25);
        const uint32_t h1    = ((hb & 0x10u)     ) | ((hb & 0x20u) <<  7) | ((hb & 0x40u) << 14) | ((hb & 0x80u) << 21);
        const uint32_t w0    = n0 | h0;
        const uint32_t w1    = n1 | h1;
        uint4 decoded;
        half2 * values = reinterpret_cast<half2 *>(&decoded);
        values[0] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x5140)), bias), m2);
        values[1] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x7362)), bias), m2);
        values[2] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x5140)), bias), m2);
        values[3] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x7362)), bias), m2);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo4_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            for (int c = 0; c < D2; ++c) {
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            }
            continue;
        }
        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;
            const int blk_idx     = col / (QK_TURBO4 / 2);
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO4 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo4_0 * blk = (const block_turbo4_0 *) (row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *) &blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif
            half scaled[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_4BIT_FATTN[i] * norm);
            }
            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO4 / 2);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t byte = __ldcs(&blk->qs[in_blk]);
#else
                const uint8_t byte = blk->qs[in_blk];
#endif
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[byte & 0xF], scaled[byte >> 4]));
            }
        }
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads = true>
static __device__ __forceinline__ void flash_attn_ext_turbo4_load_tile_flat_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 16;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 16");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
#pragma unroll
            for (int c = 0; c < half2_per_chunk; c += 4) {
                turbo_store_u4<stride_tile, swz>(tile_KV, row, col + c, uint4{});
            }
            continue;
        }

        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        const int j0 = 2 * (col_offset + col);
        const block_turbo4_0 * blk = (const block_turbo4_0 *) row_ptr + j0 / QK_TURBO4;
        const int in_blk = j0 % QK_TURBO4;
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 2);
        float norm; uint32_t x[4];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) {
            norm = __half2float(__ldcs((const half *) &blk->norm));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                x[w] = __byte_perm((uint32_t) __ldcs(qsp + 2*w), (uint32_t) __ldcs(qsp + 2*w + 1), 0x5410);
            }
        } else
#endif
        {
            norm = __half2float(blk->norm);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                x[w] = __byte_perm((uint32_t) qsp[2*w], (uint32_t) qsp[2*w + 1], 0x5410);
            }
        }

        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.011349f * norm, 0.034299f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.058050f * norm, 0.083292f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.111036f * norm, 0.143016f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.182877f * norm, 0.241529f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531);
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531);

#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t hi   = (x[w] >> 3) & 0x11111111u;
            const uint32_t idx  = (x[w] & 0x77777777u) ^ ((hi ^ 0x11111111u) * 7u);
            const uint32_t neg  = hi ^ 0x11111111u;

            const uint32_t sel0 = idx & 0xFFFFu, sel1 = idx >> 16;
            const uint32_t lo0 = __byte_perm(A_lo, B_lo, sel0), hi0 = __byte_perm(A_hi, B_hi, sel0);
            const uint32_t lo1 = __byte_perm(A_lo, B_lo, sel1), hi1 = __byte_perm(A_hi, B_hi, sel1);
            uint4 decoded;
            decoded.x = __byte_perm(lo0, hi0, 0x5140) ^ ((((neg      ) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.y = __byte_perm(lo0, hi0, 0x7362) ^ ((((neg >>  8) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.z = __byte_perm(lo1, hi1, 0x5140) ^ ((((neg >> 16) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.w = __byte_perm(lo1, hi1, 0x7362) ^ ((((neg >> 24) & 0x11u) * 0x08008000u) & 0x80008000u);
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4*w, decoded);
        }
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads>
static __device__ __forceinline__ void flash_attn_ext_tq5_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 16;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 16");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
#pragma unroll
            for (int c = 0; c < half2_per_chunk; c += 4) {
                turbo_store_u4<stride_tile, swz>(tile_KV, row, col + c, uint4{});
            }
            continue;
        }

        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        const int j0 = 2 * (col_offset + col);
        const block_tq5_0 * blk = (const block_tq5_0 *) row_ptr + j0 / QK_TQ5;
        const int in_blk = j0 % QK_TQ5;
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 2);
        const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk / 8);
        float norm; uint32_t qs[4]; uint32_t qh;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) {
            norm = __half2float(__ldcs((const half *) &blk->norm));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                qs[w] = __byte_perm((uint32_t) __ldcs(qsp + 2*w), (uint32_t) __ldcs(qsp + 2*w + 1), 0x5410);
            }
            qh = __byte_perm((uint32_t) __ldcs(qhp), (uint32_t) __ldcs(qhp + 1), 0x5410);
        } else
#endif
        {
            norm = __half2float(blk->norm);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                qs[w] = __byte_perm((uint32_t) qsp[2*w], (uint32_t) qsp[2*w + 1], 0x5410);
            }
            qh = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
        }

        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.005827f * norm, 0.017515f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.029304f * norm, 0.041269f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.053491f * norm, 0.066064f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.079097f * norm, 0.092730f * norm));
        const uint32_t W4 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.107141f * norm, 0.122569f * norm));
        const uint32_t W5 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.139353f * norm, 0.158003f * norm));
        const uint32_t W6 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.179348f * norm, 0.204892f * norm));
        const uint32_t W7 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.237892f * norm, 0.288236f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531);
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531);
        const uint32_t C_lo = __byte_perm(W4, W5, 0x6420), C_hi = __byte_perm(W4, W5, 0x7531);
        const uint32_t D_lo = __byte_perm(W6, W7, 0x6420), D_hi = __byte_perm(W6, W7, 0x7531);

        uint4 decoded[4];
        uint32_t * out = reinterpret_cast<uint32_t *>(decoded);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t idx32 = qs[w];
            const uint32_t idxs4 = idx32 << 4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = (idx32 >> (16*h)) & 0x7777u;
                const uint32_t bm3 = turbo_prmt(idxs4, idx32, h ? 0xFBEA : 0xD9C8);
                const uint32_t neg = (qh >> (8*w + 4*h)) & 0xFu;
                const uint32_t sgn = (neg * 0x10204080u) & 0x80808080u;
                const uint32_t lo  = (__byte_perm(A_lo, B_lo, sel) & ~bm3) | (__byte_perm(C_lo, D_lo, sel) & bm3);
                const uint32_t hi  = ((__byte_perm(A_hi, B_hi, sel) & ~bm3) | (__byte_perm(C_hi, D_hi, sel) & bm3)) ^ sgn;
                out[4*w + 2*h    ] = __byte_perm(lo, hi, 0x5140);
                out[4*w + 2*h + 1] = __byte_perm(lo, hi, 0x7362);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4*c, decoded[c]);
        }
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads>
static __device__ __forceinline__ void flash_attn_ext_tq6_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid  = threadIdx.y * warp_size + threadIdx.x;
    const int lane = threadIdx.x % warp_size;
    constexpr int half2_per_chunk = 8;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 8");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;
    static_assert(nchunks % nthreads == 0, "nchunks must be a multiple of nthreads");

    const float mag = TQ6_CENTROIDS[32 + lane];

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        const bool dead = (oob_check && row >= i_sup) || kv_row < 0;

        float norm = 0.0f;
        uint32_t qs0 = 0, qs1 = 0, qh = 0;
        if (!dead) {
            const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
            const int j0 = 2 * (col_offset + col);
            const block_tq6_0 * blk = (const block_tq6_0 *) row_ptr + j0 / QK_TQ6;
            const int in_blk = j0 % QK_TQ6;
            const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 2);
            const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk / 4);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if constexpr (stream_loads) {
                norm = __half2float(__ldcs((const half *) &blk->norm));
                qs0  = __byte_perm((uint32_t) __ldcs(qsp + 0), (uint32_t) __ldcs(qsp + 1), 0x5410);
                qs1  = __byte_perm((uint32_t) __ldcs(qsp + 2), (uint32_t) __ldcs(qsp + 3), 0x5410);
                qh   = __byte_perm((uint32_t) __ldcs(qhp + 0), (uint32_t) __ldcs(qhp + 1), 0x5410);
            } else
#endif
            {
                norm = __half2float(blk->norm);
                qs0  = __byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410);
                qs1  = __byte_perm((uint32_t) qsp[2], (uint32_t) qsp[3], 0x5410);
                qh   = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
            }
        }

        uint4 decoded[2];
        half2 * values = reinterpret_cast<half2 *>(decoded);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qsw = k < 4 ? qs0 : qs1;
            const int idx0 = ((qsw >> (8*(k & 3)    )) & 0xF) | (((qh >> (4*k    )) & 0x3) << 4);
            const int idx1 = ((qsw >> (8*(k & 3) + 4)) & 0xF) | (((qh >> (4*k + 2)) & 0x3) << 4);
            values[k] = __floats2half2_rn(flash_attn_ext_tq6_centroid(mag, idx0) * norm,
                                          flash_attn_ext_tq6_centroid(mag, idx1) * norm);
        }
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col,     dead ? uint4{} : decoded[0]);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4, dead ? uint4{} : decoded[1]);
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads, int ncols = 0>
static __device__ __forceinline__ void flash_attn_ext_tq6_load_tile_fa66_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "FA66 tq6 loader assumes 32-lane warps");
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int l16 = threadIdx.x & 15;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % (QK_TQ6 / 2) == 0, "D2 must be whole tq6 blocks");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;
    static_assert(nthreads % warp_size == 0 && nchunks % nthreads == 0, "every lane must reach the shuffles");
    constexpr int niter = nchunks / nthreads;

    const float mag_lo = TQ6_CENTROIDS[32 + l16];
    const float mag_hi = TQ6_CENTROIDS[48 + l16];

    constexpr int group_max = GGML_CUDA_FA66_GROUP > 0 ? GGML_CUDA_FA66_GROUP : (ncols >= 64 ? 4 : 8);
    constexpr int group = niter < group_max ? niter : group_max;
    static_assert(niter % group == 0, "niter must be a multiple of the load group");

#pragma unroll 1
    for (int it0 = 0; it0 < niter; it0 += group) {
        uint32_t qsw[group];
        uint32_t hnw[group];
        uint32_t dead_mask = 0;
#pragma unroll
        for (int ig = 0; ig < group; ++ig) {
            const int linear = tid + (it0 + ig) * nthreads;
            const int row = linear / chunks_per_row;
            const int col = (linear - row * chunks_per_row) * half2_per_chunk;
            const int32_t kv_row = tile_idx ? tile_idx[row] : row;
            const bool dead = (oob_check && row >= i_sup) || kv_row < 0;
            dead_mask |= uint32_t(dead) << ig;
            qsw[ig] = 0;
            hnw[ig] = 0;
            if (!dead) {
                const int j0 = 2 * (col_offset + col);
                const block_tq6_0 * blk = (const block_tq6_0 *) (KV_base + int64_t(kv_row) * stride_bytes) + j0 / QK_TQ6;
                const int in_blk = j0 % QK_TQ6;
                const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 2);
                const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk / 4);
                const uint16_t * nrp = (const uint16_t *) &blk->norm;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if constexpr (stream_loads) {
                    qsw[ig] = __byte_perm((uint32_t) __ldcs(qsp), (uint32_t) __ldcs(qsp + 1), 0x5410);
                    hnw[ig] = __byte_perm((uint32_t) __ldcs(qhp), (uint32_t) __ldcs(nrp),     0x5410);
                } else
#endif
                {
                    qsw[ig] = __byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410);
                    hnw[ig] = __byte_perm((uint32_t) qhp[0], (uint32_t) nrp[0], 0x5410);
                }
            }
        }

        // Every lane reaches fa66_tq6_lookup4 width-16 shuffles unconditionally; dead entries are zeroed right after.
#pragma unroll
        for (int ig = 0; ig < group; ++ig) {
            const int linear = tid + (it0 + ig) * nthreads;
            const int row = linear / chunks_per_row;
            const int col = (linear - row * chunks_per_row) * half2_per_chunk;
            const float norm = __half2float(__ushort_as_half((unsigned short) (hnw[ig] >> 16)));
            const half2 T2 = __floats2half2_rn(mag_lo * norm, mag_hi * norm);
            const uint32_t q = qsw[ig];
            const uint2 a = fa66_tq6_lookup4(fa66_tq6_quad(__byte_perm(q, 0u, 0x1100), hnw[ig]        & 0xFFu), T2);
            const uint2 b = fa66_tq6_lookup4(fa66_tq6_quad(__byte_perm(q, 0u, 0x3322), (hnw[ig] >> 8) & 0xFFu), T2);
            uint4 decoded = make_uint4(a.x, a.y, b.x, b.y);
            if ((dead_mask >> ig) & 1u) {
                decoded = uint4{};
            }
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
        }
    }
}

#if GGML_CUDA_FA66_TQ6_LOADER
#define FA66_TQ6_LOADER_ROWS flash_attn_ext_tq6_load_tile_fa66_rows
#else
#define FA66_TQ6_LOADER_ROWS flash_attn_ext_tq6_load_tile_rows
#endif

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo3_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            for (int c = 0; c < D2; ++c) {
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            }
            continue;
        }
        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;
            const int blk_idx     = col / (QK_TURBO3 / 2);
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO3 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo3_0 * blk = (const block_turbo3_0 *) (row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *) &blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif
            half scaled[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_3BIT_FATTN[i] * norm);
            }
            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO3 / 2);
                const int j0     = in_blk * 2;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t qs_byte  = __ldcs(&blk->qs[j0 / 4]);
                const uint8_t sgn_byte = __ldcs(&blk->signs[j0 / 8]);
#else
                const uint8_t qs_byte  = blk->qs[j0 / 4];
                const uint8_t sgn_byte = blk->signs[j0 / 8];
#endif
                const int     shift    = (j0 % 4) * 2;
                const uint8_t idx0 = ((qs_byte >> shift)     & 0x3) | (((sgn_byte >> (j0 % 8))     & 0x1) << 2);
                const uint8_t idx1 = ((qs_byte >> (shift+2)) & 0x3) | (((sgn_byte >> (j0 % 8 + 1)) & 0x1) << 2);
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[idx0], scaled[idx1]));
            }
        }
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads = true>
static __device__ __forceinline__ void flash_attn_ext_turbo3_load_tile_flat_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        const int j0 = 2 * (col_offset + col);
        const block_turbo3_0 * blk = (const block_turbo3_0 *) row_ptr + j0 / QK_TURBO3;
        const int in_blk = j0 % QK_TURBO3;
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 4);
        float norm; uint32_t qs16, sgn;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) {
            norm = __half2float(__ldcs((const half *) &blk->norm));
            qs16 = __ldcs(qsp);
            sgn  = __ldcs(&blk->signs[in_blk / 8]);
        } else
#endif
        {
            norm = __half2float(blk->norm);
            qs16 = *qsp;
            sgn  = blk->signs[in_blk / 8];
        }

        uint32_t x = qs16;
        x = (x | (x << 8)) & 0x00FF00FFu;
        x = (x | (x << 4)) & 0x0F0F0F0Fu;
        x = (x | (x << 2)) & 0x33333333u;
        uint32_t s = sgn;
        s = (s | (s << 12)) & 0x000F000Fu;
        s = (s | (s << 6))  & 0x03030303u;
        s = (s | (s << 3))  & 0x11111111u;
        const uint32_t idx = x | (s << 2);

        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(-0.190207f * norm, -0.118786f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(-0.066822f * norm, -0.021663f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn( 0.021663f * norm,  0.066822f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn( 0.118786f * norm,  0.190207f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531);
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531);

        const uint32_t sel0 = idx & 0xFFFFu, sel1 = idx >> 16;
        const uint32_t lo0 = __byte_perm(A_lo, B_lo, sel0), hi0 = __byte_perm(A_hi, B_hi, sel0);
        const uint32_t lo1 = __byte_perm(A_lo, B_lo, sel1), hi1 = __byte_perm(A_hi, B_hi, sel1);
        uint4 decoded;
        decoded.x = __byte_perm(lo0, hi0, 0x5140);
        decoded.y = __byte_perm(lo0, hi0, 0x7362);
        decoded.z = __byte_perm(lo1, hi1, 0x5140);
        decoded.w = __byte_perm(lo1, hi1, 0x7362);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo2_load_tile_rows(
        const char * const __restrict__ KV_base, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup,
        const int32_t * const __restrict__ tile_idx) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        const int32_t kv_row = tile_idx ? tile_idx[row] : row;
        if ((oob_check && row >= i_sup) || kv_row < 0) {
            for (int c = 0; c < D2; ++c) {
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            }
            continue;
        }
        const char * row_ptr = KV_base + int64_t(kv_row) * stride_bytes;
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;
            const int blk_idx     = col / (QK_TURBO2 / 2);
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO2 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo2_0 * blk = (const block_turbo2_0 *) (row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *) &blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif
            half scaled[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_2BIT_FATTN[i] * norm);
            }
            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO2 / 2);
                const int j0     = in_blk * 2;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t qs_byte = __ldcs(&blk->qs[j0 / 4]);
#else
                const uint8_t qs_byte = blk->qs[j0 / 4];
#endif
                const int     shift = (j0 % 4) * 2;
                const uint8_t idx0 = (qs_byte >> shift)     & 0x3;
                const uint8_t idx1 = (qs_byte >> (shift+2)) & 0x3;
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[idx0], scaled[idx1]));
            }
        }
    }
}
