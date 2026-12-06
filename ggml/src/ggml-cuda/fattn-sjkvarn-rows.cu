#include "fattn-sjkvarn-rows.cuh"
#include "fattn-common.cuh"
#include "fattn-i8qk.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-prefill-policy.h"
#include "fattn-sjkvarn-rot.cuh"
#include "qsa-resident.cuh"
#include "qsa-resident-clock.cuh"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

static size_t fattn_sj_rows_prefill_budget() {
    static const size_t budget = [] {
        const char * value = getenv("GGML_SJKVARN_PREFILL_MIB");
        if (value == nullptr || *value == '\0') {
            return size_t(256) << 20;
        }
        char * end = nullptr;
        const long mib = strtol(value, &end, 10);
        if (end == value || *end != '\0' || mib < 0 || mib > 16384) {
            return size_t(256) << 20;
        }
        return size_t(mib) << 20;
    }();
    return budget;
}

static bool fattn_sj_rows_i8qk_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_SJKVARN_ROWS_I8QK");
        if (value != nullptr && *value != '\0') {
            return atoi(value) != 0;
        }
        return ggml_cuda_fattn_i8qk_enabled() && ggml_cuda_fattn_i8qk_sj_enabled();
    }();
    return enabled;
}

static __device__ __forceinline__ half fattn_sj_rows_code(
        const char * payload, const int token, const int d, const bool is_v) {
    const uint32_t bit  = ggml_sj_kvarn::code_bit(token, d, is_v, 256, 128, 4);
    const uint32_t word = __ldg((const uint32_t *) payload + (bit >> 5));
    return __float2half_rn(float((word >> (bit & 31)) & 15));
}

// Warp-uniform decode for one row slot `p` (all 32 lanes of the warp must pass the same `p`).
static __device__ __forceinline__ void fattn_sj_rows_decode_slot_warp(
        const char * K, const char * V, const fattn_sj_kvarn_ctx & kv,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        const int visible_end, const int head, const int32_t p, const float tq6_mag,
        half2 * __restrict__ k_dst, half2 * __restrict__ v_dst) {
    const int lane = threadIdx.x;
    if (p < 0 || p >= visible_end) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int pair = lane + iter * 32;
            k_dst[pair] = make_half2(0.0f, 0.0f);
            v_dst[pair] = make_half2(0.0f, 0.0f);
        }
        return;
    }
    if (p >= kv.S && p < kv.B) {
        const int group = (p - kv.S) / kv.G;
        const int token = (p - kv.S) % kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        if (kv.resident_map && kv.resident_map->ctl[3]) {
            const int record = (int) ((rec - kv.body) / kv.rec_stride);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int pair = lane + iter * 32;
                k_dst[pair] = fattn_sj_resident_pair<false>(kv, record, token, pair);
                v_dst[pair] = fattn_sj_resident_pair<true>(kv, record, token, pair);
            }
            return;
        }
        const half2 ktok = __half2half2(__ldg((const half *) (rec + kv.k_tok) + token));
        const half2 vs   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
        const half2 vz   = __half2half2(__ldg((const half *) (rec + kv.v_zero) + token));
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int pair = lane + iter * 32;
            const int d    = 2 * pair;
            const int kd   = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd / 2);
            const half2 kz = __ldg((const half2 *) (rec + kv.k_zero)  + kd / 2);
            const half2 kc = __halves2half2(
                fattn_sj_rows_code(rec, token, d,     false),
                fattn_sj_rows_code(rec, token, d + 1, false));
            k_dst[pair] = __hmul2(__hfma2(kc, ks, kz), ktok);

            const half2 vc = __halves2half2(
                fattn_sj_rows_code(rec + kv.v_payload, token, d,     true),
                fattn_sj_rows_code(rec + kv.v_payload, token, d + 1, true));
            const half2 vch = __halves2half2(
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)),
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
            v_dst[pair] = __hmul2(__hfma2(vc, vs, vz), vch);
        }
        return;
    }

    const int  row      = p < kv.S ? p : kv.S + (p - kv.S) % kv.cap;
    const bool f16_sink = p < kv.S && kv.sink_type == GGML_TYPE_F16;
    const char * kh = K + (size_t) head * k_head_stride;
    const char * vh = V + (size_t) head * v_head_stride;
    const char * kr = f16_sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + (size_t) row * k_row_stride;
    const char * vr = f16_sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true)  : vh + (size_t) row * v_row_stride;
    const ggml_type tk = f16_sink ? GGML_TYPE_F16 : (ggml_type) kv.type_k;
    const ggml_type tv = f16_sink ? GGML_TYPE_F16 : (ggml_type) kv.type_v;
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int pair = lane + iter * 32;
        k_dst[pair] = fattn_sj_kvarn_ring_pair_warp(kr, pair, tk, tq6_mag);
        v_dst[pair] = fattn_sj_kvarn_ring_pair_warp(vr, pair, tv, tq6_mag);
    }
}

// Cooperative 4-slot quad gather for decode/verify: amortizes per-record rmeta loads across 4 slots of the same 4/4 record.
// Grid: ((n_res / 4 + 3) / 4, hkv, n_slices), Block: (32, 4).
static __global__ void __launch_bounds__(128) fattn_sj_rows_gather_quad(
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const char    * __restrict__ body,
        const int32_t * __restrict__ desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        const int32_t * __restrict__ sel_rows,
        const int32_t * __restrict__ kv_counts,
        half2         * __restrict__ k_out,
        half2         * __restrict__ v_out,
        const int n_res,
        const int slice_base) {
    const int quad  = blockIdx.x * blockDim.y + threadIdx.y;
    const int r0    = quad * 4;
    if (r0 >= n_res) {
        return;
    }
    const int head      = blockIdx.y;
    const int hkv       = gridDim.y;
    const int s_local   = blockIdx.z;
    const int slice     = slice_base + s_local;
    const int lane      = threadIdx.x;

    const int32_t cnt        = kv_counts ? max(0, min(n_res, __ldg(kv_counts + slice))) : n_res;
    const int32_t padded_cnt = min(n_res, max(256, (cnt + 255) & ~255));
    if (r0 >= padded_cnt) {
        return;
    }

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    const int visible_end = desc[GGML_SJKVARN_DESC_N];
    const int32_t * rows_s = sel_rows + (int64_t) slice * n_res + r0;

    int32_t p[4];
    int32_t rec_grp = -1;
    bool    quad_same_rec = !(kv.resident_map && kv.resident_map->ctl[3]);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int32_t pq = (r0 + q < cnt) ? __ldg(rows_s + q) : -1;
        p[q] = (pq >= 0 && pq < visible_end) ? pq : -1;
        if (p[q] >= 0) {
            if (p[q] >= kv.S && p[q] < kv.B) {
                const int32_t g = (p[q] - kv.S) / kv.G;
                if (rec_grp < 0) {
                    rec_grp = g;
                } else if (rec_grp != g) {
                    quad_same_rec = false;
                }
            } else {
                quad_same_rec = false;
            }
        }
    }

    const size_t base_out = ((size_t) s_local * hkv + head) * (size_t) n_res * 128 + (size_t) r0 * 128;
    if (quad_same_rec && rec_grp >= 0) {
        const char * rec = fattn_sj_kvarn_rec(kv, rec_grp);
        half2 ktok[4];
        half2 vs[4];
        half2 vz[4];
        int   tok[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (p[q] >= 0) {
                tok[q]  = (p[q] - kv.S) % kv.G;
                ktok[q] = __half2half2(__ldg((const half *) (rec + kv.k_tok)   + tok[q]));
                vs[q]   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + tok[q]));
                vz[q]   = __half2half2(__ldg((const half *) (rec + kv.v_zero)  + tok[q]));
            } else {
                tok[q]  = 0;
                ktok[q] = make_half2(0.0f, 0.0f);
                vs[q]   = make_half2(0.0f, 0.0f);
                vz[q]   = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int pair = lane + iter * 32;
            const int d    = 2 * pair;
            const int kd   = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd / 2);
            const half2 kz = __ldg((const half2 *) (rec + kv.k_zero)  + kd / 2);
            const half2 vch = __halves2half2(
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)),
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const size_t dst_idx = base_out + (size_t) q * 128 + pair;
                if (p[q] >= 0) {
                    const half2 kc = __halves2half2(
                        fattn_sj_rows_code(rec, tok[q], d,     false),
                        fattn_sj_rows_code(rec, tok[q], d + 1, false));
                    k_out[dst_idx] = __hmul2(__hfma2(kc, ks, kz), ktok[q]);

                    const half2 vc = __halves2half2(
                        fattn_sj_rows_code(rec + kv.v_payload, tok[q], d,     true),
                        fattn_sj_rows_code(rec + kv.v_payload, tok[q], d + 1, true));
                    v_out[dst_idx] = __hmul2(__hfma2(vc, vs[q], vz[q]), vch);
                } else {
                    k_out[dst_idx] = make_half2(0.0f, 0.0f);
                    v_out[dst_idx] = make_half2(0.0f, 0.0f);
                }
            }
        }
        return;
    }

    const float tq6_mag = TQ6_CENTROIDS[32 + lane];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t slot_out = base_out + (size_t) q * 128;
        fattn_sj_rows_decode_slot_warp(
            K, V, kv, k_row_stride, k_head_stride, v_row_stride, v_head_stride,
            visible_end, head, p[q], tq6_mag, k_out + slot_out, v_out + slot_out);
    }
}

// Populate [n_slices, tiles_per_slice] KV_max bounds + optional validated I32 masks (`nullptr` or user `I32` mask).
static __global__ void __launch_bounds__(256) fattn_sj_rows_prepare_i32_mask(
        const int32_t * __restrict__ sel_rows,
        const int32_t * __restrict__ kv_counts,
        const int32_t * __restrict__ desc,
        const char    * __restrict__ src_mask,
        const size_t src_nb1,
        const size_t src_nb3,
        const int src_ne33,
        int32_t       * __restrict__ kv_max_out,
        uint32_t      * __restrict__ mask_out,
        const int n_res,
        const int n_slices,
        const int slice_base,
        const int n_q_slice,
        const int tiles_per_slice,
        const int w_row) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int total_bounds = n_slices * tiles_per_slice;
    for (int idx = tid; idx < total_bounds; idx += stride) {
        const int s_local = idx / tiles_per_slice;
        const int cnt     = kv_counts ? max(0, min(n_res, kv_counts[slice_base + s_local])) : n_res;
        kv_max_out[idx]   = min(n_res, max(256, (cnt + 255) & ~255));
    }
    if (!mask_out) {
        return;
    }
    const int visible_end     = max(0, desc[GGML_SJKVARN_DESC_N]);
    const int total_col_words = n_slices * w_row;
    for (int idx = tid; idx < total_col_words; idx += stride) {
        const int s_local = idx / w_row;
        const int w       = idx % w_row;
        const int slice   = slice_base + s_local;
        const int cnt     = kv_counts ? max(0, min(n_res, kv_counts[slice])) : n_res;
        const int r0      = w * 32;
        const int r_lim   = min(32, cnt - r0);
        uint32_t valid    = 0u;
        if (r_lim > 0) {
            const int32_t * rows_w = sel_rows + (int64_t) slice * n_res + r0;
            for (int b = 0; b < r_lim; ++b) {
                const int32_t p = __ldg(rows_w + b);
                if (p >= 0 && p < visible_end) {
                    valid |= (1u << b);
                }
            }
        }
        for (int q = 0; q < n_q_slice; ++q) {
            uint32_t out_word = valid;
            if (src_mask && out_word != 0u) {
                const uint32_t * m_w = (const uint32_t *) (src_mask + (size_t) (slice % src_ne33) * src_nb3 + (size_t) q * src_nb1);
                out_word &= __ldg(m_w + w);
            }
            mask_out[((size_t) s_local * n_q_slice + q) * w_row + w] = out_word;
        }
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_rows_copy_f16_mask(
        const char    * __restrict__ src_mask,
        const size_t nb1, const size_t nb3, const int ne33,
        const int32_t * __restrict__ sel_rows,
        const int32_t * __restrict__ kv_counts,
        const int32_t * __restrict__ desc,
        half          * __restrict__ dst_mask,
        const int n_res,
        const int n_slices,
        const int slice_base,
        const int n_q_slice) {
    const int visible_end = max(0, desc[GGML_SJKVARN_DESC_N]);
    const size_t total = (size_t) n_slices * n_q_slice * n_res;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int s_local = (int) (idx / ((size_t) n_q_slice * n_res));
        const int rem     = (int) (idx % ((size_t) n_q_slice * n_res));
        const int q       = rem / n_res;
        const int r       = rem % n_res;
        const int slice   = slice_base + s_local;
        const int cnt     = kv_counts ? max(0, min(n_res, kv_counts[slice])) : n_res;
        const int32_t p   = r < cnt ? __ldg(sel_rows + (int64_t) slice * n_res + r) : -1;
        if (p >= 0 && p < visible_end) {
            const half * m = (const half *) (src_mask + (size_t) (slice % ne33) * nb3 + (size_t) q * nb1);
            dst_mask[idx] = m[r];
        } else {
            dst_mask[idx] = __float2half(-INFINITY);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Prefill Tier A: bitset union + Blelloch compaction across all slices, remap + expand unique K/V
// ------------------------------------------------------------------------------------------------

constexpr int UNION_CHUNK_WORDS = 64; // 64 words = 2048 positions per chunk

static __global__ void __launch_bounds__(256) fattn_sj_rows_union_mark(
        const int32_t * __restrict__ sel_rows,
        const int32_t * __restrict__ kv_counts,
        const int32_t * __restrict__ desc,
        uint32_t      * __restrict__ bits,
        const int n_res,
        const int n_slices,
        const int n_kv_pad) {
    const int s = blockIdx.y;
    const int visible_end = max(0, min(n_kv_pad, desc[GGML_SJKVARN_DESC_N]));
    const int cnt = kv_counts ? max(0, min(n_res, __ldg(kv_counts + s))) : n_res;
    const int32_t * rows_s = sel_rows + (int64_t) s * n_res;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < cnt; r += gridDim.x * blockDim.x) {
        const int32_t p = __ldg(rows_s + r);
        if (p >= 0 && p < visible_end) {
            atomicOr(&bits[p >> 5], 1u << (p & 31));
        }
    }
}

static __global__ void __launch_bounds__(64) fattn_sj_rows_union_count_chunks(
        const uint32_t * __restrict__ bits,
        int32_t        * __restrict__ chunk_counts,
        const int n_words) {
    const int chunk = blockIdx.x;
    const int tid   = threadIdx.x;
    const int widx  = chunk * UNION_CHUNK_WORDS + tid;
    const uint32_t w = widx < n_words ? bits[widx] : 0u;
    int sum = __popc(w);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    __shared__ int s_warp[2];
    if ((tid & 31) == 0) {
        s_warp[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        chunk_counts[chunk] = s_warp[0] + s_warp[1];
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_rows_union_scan_chunks(
        const int32_t * __restrict__ chunk_counts,
        int32_t       * __restrict__ chunk_offsets,
        int32_t       * __restrict__ union_meta,
        const int n_chunks) {
    __shared__ int32_t s_warp[8];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t running = 0;

    for (int c0 = 0; c0 < n_chunks; c0 += blockDim.x) {
        const int idx = c0 + tid;
        const int32_t val = idx < n_chunks ? chunk_counts[idx] : 0;
        int32_t x = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t y = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) {
                x += y;
            }
        }
        if (lane == 31) {
            s_warp[warp] = x;
        }
        __syncthreads();
        if (warp == 0) {
            int32_t ws = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t y = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) {
                    ws += y;
                }
            }
            if (lane < 8) {
                s_warp[lane] = ws;
            }
        }
        __syncthreads();
        const int32_t warp_excl = warp > 0 ? s_warp[warp - 1] : 0;
        const int32_t incl = running + warp_excl + x;
        if (idx < n_chunks) {
            chunk_offsets[idx] = incl - val;
        }
        running += s_warp[7];
        __syncthreads();
    }

    if (tid == 0) {
        union_meta[0] = running;
        union_meta[1] = max(256, (running + 255) & ~255);
    }
}

static __global__ void __launch_bounds__(64) fattn_sj_rows_union_emit(
        const uint32_t * __restrict__ bits,
        const int32_t  * __restrict__ chunk_offsets,
        int32_t        * __restrict__ union_rows,
        int32_t        * __restrict__ remap,
        const int n_words,
        const int n_kv_pad) {
    const int chunk = blockIdx.x;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int widx  = chunk * UNION_CHUNK_WORDS + tid;
    uint32_t w      = widx < n_words ? bits[widx] : 0u;
    const int c     = __popc(w);

    int x = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
            x += y;
        }
    }
    __shared__ int s_warp0;
    if (tid == 31) {
        s_warp0 = x;
    }
    __syncthreads();

    const int excl = chunk_offsets[chunk] + (warp ? s_warp0 : 0) + (x - c);
    int out_pos = excl;
    while (w != 0u) {
        const int b = __ffs((int) w) - 1;
        const int p = widx * 32 + b;
        if (p < n_kv_pad) {
            union_rows[out_pos] = p;
            remap[p] = out_pos;
        }
        ++out_pos;
        w &= (w - 1u);
    }
}

// Expand U_batch unique KV slots (`union_rows[0..U_batch-1]`) into contiguous [256, U_pad, hkv, 1] F16 K/V, zeroing [U_batch, U_pad).
static __global__ void __launch_bounds__(128) fattn_sj_rows_expand_union(
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const char    * __restrict__ body,
        const int32_t * __restrict__ desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        const int32_t * __restrict__ union_rows,
        const int U_batch,
        const int U_pad,
        half2         * __restrict__ k_out,
        half2         * __restrict__ v_out) {
    const int u    = blockIdx.x * blockDim.y + threadIdx.y;
    const int head = blockIdx.y;
    if (u >= U_pad) {
        return;
    }
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    const int visible_end = desc[GGML_SJKVARN_DESC_N];
    const int32_t p = u < U_batch ? __ldg(union_rows + u) : -1;
    const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
    const size_t out_off = ((size_t) head * U_pad + u) * 128;
    fattn_sj_rows_decode_slot_warp(
        K, V, kv, k_row_stride, k_head_stride, v_row_stride, v_head_stride,
        visible_end, head, p, tq6_mag, k_out + out_off, v_out + out_off);
}

static __global__ void __launch_bounds__(256) fattn_sj_rows_build_union_mask_i32(
        const int32_t  * __restrict__ sel_rows,
        const int32_t  * __restrict__ kv_counts,
        const int32_t  * __restrict__ desc,
        const int32_t  * __restrict__ remap,
        const uint32_t * __restrict__ src_bits,
        const int32_t  * __restrict__ src_meta_stride_w, // unused helper: pass stride ints directly
        uint32_t       * __restrict__ union_bits,
        const int n_res,
        const int n_kv_pad,
        const int U_batch,
        const int n_q_slice,
        const size_t src_nb1_words,
        const size_t src_nb3_words,
        const int src_ne33,
        const int union_stride_words) {
    GGML_UNUSED(src_meta_stride_w);
    const int q_flat  = blockIdx.y;
    const int s       = q_flat / n_q_slice;
    const int q_in_s  = q_flat % n_q_slice;
    const int visible_end = max(0, min(n_kv_pad, desc[GGML_SJKVARN_DESC_N]));
    const int cnt     = kv_counts ? max(0, min(n_res, __ldg(kv_counts + s))) : n_res;
    const int r       = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cnt) {
        return;
    }
    if (src_bits) {
        const uint32_t * row_bits = src_bits + (size_t) (s % src_ne33) * src_nb3_words + (size_t) q_in_s * src_nb1_words;
        if (((row_bits[r >> 5] >> (r & 31)) & 1u) == 0u) {
            return;
        }
    }
    const int32_t p = __ldg(sel_rows + (int64_t) s * n_res + r);
    if (p < 0 || p >= visible_end) {
        return;
    }
    const int32_t u = __ldg(remap + p);
    if (u >= 0 && u < U_batch) {
        atomicOr(&union_bits[(size_t) q_flat * union_stride_words + (u >> 5)], 1u << (u & 31));
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_rows_init_f16_mask(
        half * __restrict__ dst,
        const size_t n_elems) {
    const half ninf = __float2half(-INFINITY);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = ninf;
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_rows_build_union_mask_f16(
        const int32_t * __restrict__ sel_rows,
        const int32_t * __restrict__ kv_counts,
        const int32_t * __restrict__ desc,
        const int32_t * __restrict__ remap,
        const char    * __restrict__ src_mask,
        half          * __restrict__ union_mask,
        const int n_res,
        const int n_kv_pad,
        const int U_batch,
        const int U_pad,
        const int n_q_slice,
        const size_t src_nb1,
        const size_t src_nb3,
        const int src_ne33) {
    const int q_flat = blockIdx.y;
    const int s      = q_flat / n_q_slice;
    const int q_in_s = q_flat % n_q_slice;
    const int visible_end = max(0, min(n_kv_pad, desc[GGML_SJKVARN_DESC_N]));
    const int cnt    = kv_counts ? max(0, min(n_res, __ldg(kv_counts + s))) : n_res;
    const int r      = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cnt) {
        return;
    }
    const int32_t p = __ldg(sel_rows + (int64_t) s * n_res + r);
    if (p < 0 || p >= visible_end) {
        return;
    }
    const int32_t u = __ldg(remap + p);
    if (u >= 0 && u < U_batch) {
        const half * m = (const half *) (src_mask + (size_t) (s % src_ne33) * src_nb3 + (size_t) q_in_s * src_nb1);
        union_mask[(size_t) q_flat * U_pad + u] = m[r];
    }
}

struct sj_rows_tile {
    int ncols1;
    int ncols2;
};

static sj_rows_tile fattn_sj_rows_pick_tile(
        ggml_backend_cuda_context & ctx, const ggml_tensor * out, const bool allow_prefill_policy) {
    const ggml_tensor * Q = out->src[0];
    const ggml_tensor * K = out->src[1];
    const int cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int gqa  = (int) (Q->ne[2] / K->ne[2]);
    const int n_q  = (int) Q->ne[1];

    if (allow_prefill_policy) {
        const int arm = ggml_cuda_fa_prefill_ncols2_env();
        if (arm != 0) {
            switch (ggml_cuda_fa_prefill_ncols2_pick(arm, cc, 256, 256, n_q, gqa, Q->ne[3] == 1, true)) {
                case 1: return { 64,  1 };
                case 2: return { 32,  2 };
                case 8: return {  8,  8 };
                default: break;
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int g16 = ggml_cuda_fa_sparse_g16();
        if (g16 != 0 && gqa > 8 && gqa <= 16 && cc >= GGML_CUDA_CC_AMPERE &&
                n_q >= ggml_cuda_fa_sparse_g16_minq() &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, out, g16, 16)) {
            return { g16 == 4 ? 4 : 2, 16 };
        }
#endif
    }

    if (gqa > 4) {
        if (n_q <= 1)      return {  1, 8 };
        if (n_q <= 2)      return {  2, 8 };
        if (n_q <= 4)      return {  4, 8 };
        return { 8, 8 };
    }
    if (gqa > 2) {
        if (n_q <= 2)      return {  2, 4 };
        if (n_q <= 4)      return {  4, 4 };
        if (n_q <= 8)      return {  8, 4 };
        return { 16, 4 };
    }
    if (gqa > 1) {
        if (n_q <= 4)      return {  4, 2 };
        if (n_q <= 8)      return {  8, 2 };
        if (n_q <= 16)     return { 16, 2 };
        return { 32, 2 };
    }
    if (n_q <= 8)          return {  8, 1 };
    if (n_q <= 16)         return { 16, 1 };
    if (n_q <= 32)         return { 32, 1 };
    return { 64, 1 };
}

static void fattn_sj_rows_launch_mma_f16_d256_tile(
        ggml_backend_cuda_context & ctx, ggml_tensor * out, const sj_rows_tile tile) {
    switch ((tile.ncols1 << 8) | tile.ncols2) {
        case ( 1 << 8) |  8: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  1,  8>(ctx, out); return;
        case ( 2 << 8) |  8: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2,  8>(ctx, out); return;
        case ( 4 << 8) |  8: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  8>(ctx, out); return;
        case ( 8 << 8) |  8: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  8>(ctx, out); return;
        case ( 2 << 8) |  4: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2,  4>(ctx, out); return;
        case ( 4 << 8) |  4: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  4>(ctx, out); return;
        case ( 8 << 8) |  4: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  4>(ctx, out); return;
        case (16 << 8) |  4: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16,  4>(ctx, out); return;
        case ( 4 << 8) |  2: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  2>(ctx, out); return;
        case ( 8 << 8) |  2: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  2>(ctx, out); return;
        case (16 << 8) |  2: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16,  2>(ctx, out); return;
        case (32 << 8) |  2: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 32,  2>(ctx, out); return;
        case ( 8 << 8) |  1: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  1>(ctx, out); return;
        case (16 << 8) |  1: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16,  1>(ctx, out); return;
        case (32 << 8) |  1: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 32,  1>(ctx, out); return;
        case (64 << 8) |  1: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 64,  1>(ctx, out); return;
        case ( 4 << 8) | 16: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4, 16>(ctx, out); return;
        case ( 2 << 8) | 16: ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2, 16>(ctx, out); return;
        default: GGML_ABORT("fattn_sj_rows: unsupported (ncols1=%d, ncols2=%d)", tile.ncols1, tile.ncols2);
    }
}

static void fattn_sj_rows_launch_mma_f16_d256(ggml_backend_cuda_context & ctx, ggml_tensor * out, const bool allow_prefill_policy) {
    fattn_sj_rows_launch_mma_f16_d256_tile(ctx, out, fattn_sj_rows_pick_tile(ctx, out, allow_prefill_policy));
}

static void fattn_sj_rows_init_kv_f16(ggml_tensor & t, const ggml_tensor * tmpl, const int64_t n_rows, const int64_t n_slices, half * ptr) {
    t = *tmpl;
    t.type = GGML_TYPE_F16;
    t.ne[0] = 256;
    t.ne[1] = n_rows;
    t.ne[3] = n_slices;
    t.nb[0] = sizeof(half);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        t.nb[d] = t.nb[d - 1] * t.ne[d - 1];
    }
    t.data = ptr;
    t.buffer = nullptr;
    t.view_src = nullptr;
    t.view_offs = 0;
}

static void fattn_sj_rows_init_mask(
        ggml_tensor & m, const ggml_type type, const int64_t width_cols, const int64_t n_q, const int64_t n_slices, void * ptr) {
    m = {};
    m.type = type;
    m.ne[0] = width_cols;
    m.ne[1] = n_q;
    m.ne[2] = 1;
    m.ne[3] = n_slices;
    m.nb[0] = type == GGML_TYPE_I32 ? sizeof(uint32_t) : sizeof(half);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        m.nb[d] = m.nb[d - 1] * m.ne[d - 1];
    }
    m.data = ptr;
}

static size_t fattn_sj_rows_decode_scratch_bytes(const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    const int64_t n_res    = kv_rows->ne[0];
    const int64_t n_slices = Q->ne[3];
    const int64_t n_q      = Q->ne[1];
    const int64_t hkv      = K->ne[2];

    const size_t kv_bytes = GGML_PAD(size_t(n_slices) * n_res * hkv * 256 * sizeof(half), 128);
    size_t mask_bytes = 0;
    if (mask == nullptr || mask->type == GGML_TYPE_I32) {
        mask_bytes = GGML_PAD(size_t(n_slices) * n_q * size_t(n_res / 32) * sizeof(uint32_t), 128);
    } else if (mask->type == GGML_TYPE_F16) {
        mask_bytes = GGML_PAD(size_t(n_slices) * n_q * size_t(n_res) * sizeof(half), 128);
    }
    const size_t meta_bytes = GGML_PAD(size_t(n_slices) * size_t(n_q) * sizeof(int32_t), 128);
    return 2 * kv_bytes + mask_bytes + meta_bytes;
}

// Run slice batch [slice_base, slice_base + count_slices) directly via cooperative quad gather + mma_f16.
static void fattn_sj_rows_run_slice_batch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        char * scratch_base,
        const int slice_base,
        const int count_slices,
        const int n_q_slice,
        const bool allow_prefill_policy) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    const int n_res = (int) kv_rows->ne[0];
    const int hkv   = (int) K->ne[2];
    const int w_row = n_res / 32;
    cudaStream_t stream = ctx.stream();

    const size_t kv_bytes   = GGML_PAD(size_t(count_slices) * n_res * hkv * 256 * sizeof(half), 128);
    const bool need_i32_m   = (mask == nullptr || mask->type == GGML_TYPE_I32);
    const bool need_f16_m   = (mask != nullptr && mask->type == GGML_TYPE_F16);
    const size_t mask_bytes = need_i32_m ? GGML_PAD(size_t(count_slices) * n_q_slice * w_row * sizeof(uint32_t), 128) :
                              need_f16_m ? GGML_PAD(size_t(count_slices) * n_q_slice * n_res * sizeof(half), 128) : 0;

    half * k_ptr = (half *) scratch_base;
    half * v_ptr = (half *) (scratch_base + kv_bytes);
    char * m_ptr = scratch_base + 2 * kv_bytes;
    int32_t * kv_max_ptr = (int32_t *) (m_ptr + mask_bytes);

    ggml_tensor q = *Q;
    q.ne[3] = count_slices;
    q.data  = (char *) Q->data + (size_t) slice_base * Q->nb[3];
    q.view_src = nullptr;
    q.view_offs = 0;
    q.buffer = nullptr;

    ggml_tensor k, v, m;
    fattn_sj_rows_init_kv_f16(k, K, n_res, count_slices, k_ptr);
    fattn_sj_rows_init_kv_f16(v, V, n_res, count_slices, v_ptr);
    if (need_i32_m) {
        fattn_sj_rows_init_mask(m, GGML_TYPE_I32, w_row, n_q_slice, count_slices, m_ptr);
    } else {
        fattn_sj_rows_init_mask(m, GGML_TYPE_F16, n_res, n_q_slice, count_slices, m_ptr);
    }

    ggml_tensor out = *dst;
    out.ne[3] = count_slices;
    out.data  = (char *) dst->data + (size_t) slice_base * dst->nb[3];
    out.buffer = nullptr;
    out.view_src = nullptr;
    out.view_offs = 0;
    out.src[0] = &q;
    out.src[1] = &k;
    out.src[2] = &v;
    out.src[3] = &m;
    out.src[5] = nullptr;
    out.src[6] = nullptr;
    out.src[7] = nullptr;
    out.src[8] = nullptr;
    out.src[9] = nullptr;
    for (int i : {4, 5, 6, 7}) {
        ggml_set_op_params_i32(&out, i, 0);
    }

    const sj_rows_tile tile = fattn_sj_rows_pick_tile(ctx, &out, allow_prefill_policy);
    const int tiles_per_slice = (n_q_slice + tile.ncols1 - 1) / tile.ncols1;
    const int32_t * desc_ptr = (const int32_t *) dst->src[6]->data;

    {
        const dim3 blocks(((n_res / 4) + 3) / 4, hkv, count_slices);
        const dim3 threads(32, 4, 1);
        fattn_sj_rows_gather_quad<<<blocks, threads, 0, stream>>>(
            (const char *) K->data, (const char *) V->data,
            ggml_cuda_qsa_resident_body(dst->src[5]), desc_ptr,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            (const int32_t *) kv_rows->data, counts ? (const int32_t *) counts->data : nullptr,
            (half2 *) k_ptr, (half2 *) v_ptr, n_res, slice_base);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const int work_items = need_i32_m ? std::max(count_slices * tiles_per_slice, count_slices * w_row) : count_slices * tiles_per_slice;
        const int blocks = std::min(1024, (std::max(1, work_items) + 255) / 256);
        fattn_sj_rows_prepare_i32_mask<<<blocks, 256, 0, stream>>>(
            (const int32_t *) kv_rows->data,
            counts ? (const int32_t *) counts->data : nullptr,
            desc_ptr,
            (mask != nullptr && mask->type == GGML_TYPE_I32) ? (const char *) mask->data : nullptr,
            mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0, mask ? (int) mask->ne[3] : 1,
            kv_max_ptr, need_i32_m ? (uint32_t *) m_ptr : nullptr,
            n_res, count_slices, slice_base, n_q_slice, tiles_per_slice, w_row);
        CUDA_CHECK(cudaGetLastError());
    }

    if (need_f16_m) {
        const size_t total = (size_t) count_slices * n_q_slice * n_res;
        const int blocks = (int) std::min<size_t>(4096, (total + 255) / 256);
        fattn_sj_rows_copy_f16_mask<<<blocks, 256, 0, stream>>>(
            (const char *) mask->data, mask->nb[1], mask->nb[3], (int) mask->ne[3],
            (const int32_t *) kv_rows->data, counts ? (const int32_t *) counts->data : nullptr,
            desc_ptr, (half *) m_ptr, n_res, count_slices, slice_base, n_q_slice);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_cuda_fattn_kv_max_override       = kv_max_ptr;
    ggml_cuda_fattn_kv_max_override_multi = true;
    fattn_sj_rows_launch_mma_f16_d256_tile(ctx, &out, tile);
    ggml_cuda_fattn_kv_max_override_multi = false;
    ggml_cuda_fattn_kv_max_override       = nullptr;
}

static bool fattn_sj_rows_run_prefill_tier_a(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    const int n_slices  = (int) Q->ne[3];
    const int n_q_slice = (int) Q->ne[1];
    const int total_q   = n_slices * n_q_slice;

    // Zero-copy flattening across slices requires adjacent slice stride == n_q_slice * row_stride.
    if (n_slices > 1 && (Q->nb[3] != (size_t) n_q_slice * Q->nb[1] || dst->nb[3] != (size_t) n_q_slice * dst->nb[2])) {
        return false;
    }

    const int n_res    = (int) kv_rows->ne[0];
    const int hkv      = (int) K->ne[2];
    const int n_kv_pad = ggml_get_op_params_i32(dst, 6);
    const int cc       = ggml_cuda_info().devices[ctx.device].cc;
    const size_t budget = std::max(fattn_sj_rows_prefill_budget(), size_t(32) << 20);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const int n_words  = (n_kv_pad + 31) / 32;
    const int n_chunks = (n_words + UNION_CHUNK_WORDS - 1) / UNION_CHUNK_WORDS;

    ggml_cuda_pool_alloc<uint32_t> bits(pool, n_words);
    ggml_cuda_pool_alloc<int32_t>  chunk_counts(pool, n_chunks);
    ggml_cuda_pool_alloc<int32_t>  chunk_offsets(pool, n_chunks);
    ggml_cuda_pool_alloc<int32_t>  union_rows(pool, n_kv_pad);
    ggml_cuda_pool_alloc<int32_t>  remap(pool, n_kv_pad);
    ggml_cuda_pool_alloc<int32_t>  union_meta(pool, 2);

    CUDA_CHECK(cudaMemsetAsync(bits.ptr, 0, (size_t) n_words * sizeof(uint32_t), stream));
    const int32_t * desc_ptr = (const int32_t *) dst->src[6]->data;
    {
        const dim3 blocks((n_res + 255) / 256, n_slices);
        fattn_sj_rows_union_mark<<<blocks, 256, 0, stream>>>(
            (const int32_t *) kv_rows->data, counts ? (const int32_t *) counts->data : nullptr,
            desc_ptr, bits.ptr, n_res, n_slices, n_kv_pad);
        CUDA_CHECK(cudaGetLastError());
    }
    fattn_sj_rows_union_count_chunks<<<n_chunks, 64, 0, stream>>>(bits.ptr, chunk_counts.ptr, n_words);
    CUDA_CHECK(cudaGetLastError());
    fattn_sj_rows_union_scan_chunks<<<1, 256, 0, stream>>>(chunk_counts.ptr, chunk_offsets.ptr, union_meta.ptr, n_chunks);
    CUDA_CHECK(cudaGetLastError());
    fattn_sj_rows_union_emit<<<n_chunks, 64, 0, stream>>>(bits.ptr, chunk_offsets.ptr, union_rows.ptr, remap.ptr, n_words, n_kv_pad);
    CUDA_CHECK(cudaGetLastError());

    int32_t host_meta[2] = {0, 256};
    CUDA_CHECK(cudaMemcpyAsync(host_meta, union_meta.ptr, sizeof(host_meta), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int U_batch = host_meta[0];
    const int U_pad   = host_meta[1];
    if (U_batch == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return true;
    }

    const int  mask_rows  = GGML_PAD(total_q, 64);
    const bool use_f16_m  = (mask != nullptr && mask->type == GGML_TYPE_F16);
    const size_t mask_row_bytes = use_f16_m ? size_t(U_pad) * sizeof(half) : size_t(U_pad / 32) * sizeof(uint32_t);

    const size_t kv_bytes   = GGML_PAD(size_t(U_pad) * hkv * 256 * sizeof(half), 128);
    const size_t mask_bytes = GGML_PAD(size_t(mask_rows) * mask_row_bytes, 128);

    // Build flattened Q descriptor to test whether i8qk applies before deciding scratch budget.
    ggml_tensor q_flat = *Q;
    q_flat.ne[1] = total_q;
    q_flat.ne[3] = 1;
    q_flat.nb[3] = (size_t) total_q * q_flat.nb[1];
    q_flat.view_src = nullptr;
    q_flat.view_offs = 0;
    q_flat.buffer = nullptr;

    ggml_tensor dst_flat = *dst;
    dst_flat.ne[2] = total_q;
    dst_flat.ne[3] = 1;
    dst_flat.nb[3] = (size_t) total_q * dst_flat.nb[2];
    dst_flat.view_src = nullptr;
    dst_flat.view_offs = 0;
    dst_flat.buffer = nullptr;

    ggml_tensor k_union, v_union, m_union;
    fattn_sj_rows_init_kv_f16(k_union, K, U_pad, 1, nullptr);
    fattn_sj_rows_init_kv_f16(v_union, V, U_pad, 1, nullptr);
    fattn_sj_rows_init_mask(m_union, use_f16_m ? GGML_TYPE_F16 : GGML_TYPE_I32,
                            use_f16_m ? U_pad : U_pad / 32, mask_rows, 1, nullptr);

    ggml_tensor out_probe = dst_flat;
    out_probe.src[0] = &q_flat;
    out_probe.src[1] = &k_union;
    out_probe.src[2] = &v_union;
    out_probe.src[3] = &m_union;
    out_probe.src[5] = nullptr;
    out_probe.src[6] = nullptr;
    out_probe.src[7] = nullptr;
    out_probe.src[8] = nullptr;
    out_probe.src[9] = nullptr;
    for (int i : {4, 5, 6, 7}) {
        ggml_set_op_params_i32(&out_probe, i, 0);
    }

    const bool can_i8qk = fattn_sj_rows_i8qk_enabled() && ggml_cuda_fattn_i8qk_applies_f16kv(cc, &out_probe);
    const size_t i8_bytes = can_i8qk ? GGML_PAD(size_t(U_pad) * hkv * 256, 128) : 0;
    const size_t need_bytes = 2 * kv_bytes + mask_bytes + i8_bytes;

    const size_t dst_off = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && ((uintptr_t) dst->data % 128) == 0 &&
                          dst_off + need_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);

    if (!reserved && need_bytes > budget) {
        return false; // Escalate to Tier B bounded memory chunking.
    }

    ggml_cuda_pool_alloc<char> scratch_pool(pool);
    char * scratch_ptr = reserved ? ((char *) dst->data + dst_off) : scratch_pool.alloc(need_bytes);
    half * k_ptr = (half *) scratch_ptr;
    half * v_ptr = (half *) (scratch_ptr + kv_bytes);
    char * m_ptr = scratch_ptr + 2 * kv_bytes;
    void * i8_ptr = can_i8qk ? (void *) (m_ptr + mask_bytes) : nullptr;

    {
        const dim3 blocks((U_pad + 3) / 4, hkv);
        const dim3 threads(32, 4, 1);
        fattn_sj_rows_expand_union<<<blocks, threads, 0, stream>>>(
            (const char *) K->data, (const char *) V->data,
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            union_rows.ptr, U_batch, U_pad,
            (half2 *) k_ptr, (half2 *) v_ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    if (use_f16_m) {
        const size_t n_elems = (size_t) mask_rows * U_pad;
        const int blocks = (int) std::min<size_t>(4096, (n_elems + 255) / 256);
        fattn_sj_rows_init_f16_mask<<<blocks, 256, 0, stream>>>((half *) m_ptr, n_elems);
        CUDA_CHECK(cudaGetLastError());

        const dim3 b((n_res + 255) / 256, total_q);
        fattn_sj_rows_build_union_mask_f16<<<b, 256, 0, stream>>>(
            (const int32_t *) kv_rows->data, counts ? (const int32_t *) counts->data : nullptr, desc_ptr, remap.ptr,
            (const char *) mask->data, (half *) m_ptr, n_res, n_kv_pad, U_batch, U_pad,
            n_q_slice, mask->nb[1], mask->nb[3], (int) mask->ne[3]);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemsetAsync(m_ptr, 0, (size_t) mask_rows * (U_pad / 32) * sizeof(uint32_t), stream));
        const dim3 b((n_res + 255) / 256, total_q);
        fattn_sj_rows_build_union_mask_i32<<<b, 256, 0, stream>>>(
            (const int32_t *) kv_rows->data, counts ? (const int32_t *) counts->data : nullptr, desc_ptr, remap.ptr,
            mask ? (const uint32_t *) mask->data : nullptr, nullptr, (uint32_t *) m_ptr,
            n_res, n_kv_pad, U_batch, n_q_slice,
            mask ? mask->nb[1] / sizeof(uint32_t) : 0,
            mask ? mask->nb[3] / sizeof(uint32_t) : 0,
            mask ? (int) mask->ne[3] : 1,
            U_pad / 32);
        CUDA_CHECK(cudaGetLastError());
    }

    k_union.data = k_ptr;
    v_union.data = v_ptr;
    m_union.data = m_ptr;

    if (can_i8qk) {
        ggml_cuda_flash_attn_ext_i8qk(ctx, &out_probe, 0, hkv, i8_ptr, nullptr);
    } else {
        fattn_sj_rows_launch_mma_f16_d256(ctx, &out_probe, /*allow_prefill_policy=*/true);
    }
    return true;
}

static size_t fattn_sj_rows_slice_scratch_bytes(const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    const int64_t n_res     = kv_rows->ne[0];
    const int64_t n_q_slice = Q->ne[1];
    const int64_t hkv       = K->ne[2];
    const size_t kv_slice   = 2 * GGML_PAD(size_t(n_res) * size_t(hkv) * 256 * sizeof(half), 128);
    const size_t mask_slice = (mask == nullptr || mask->type == GGML_TYPE_I32) ? GGML_PAD(size_t(n_q_slice) * (n_res / 32) * sizeof(uint32_t), 128) :
                              (mask->type == GGML_TYPE_F16) ? GGML_PAD(size_t(n_q_slice) * n_res * sizeof(half), 128) : 0;
    const size_t meta_slice = GGML_PAD(size_t(n_q_slice) * sizeof(int32_t), 128);
    return kv_slice + mask_slice + meta_slice;
}

static void fattn_sj_rows_run_prefill_tier_b(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const int n_slices    = (int) Q->ne[3];
    const int n_q_slice   = (int) Q->ne[1];

    const size_t per_slice_all = fattn_sj_rows_slice_scratch_bytes(dst);
    const size_t tier_b_cap    = std::max(size_t(32) << 20, per_slice_all);
    const size_t dst_off       = GGML_PAD(ggml_nbytes(dst), 128);
    const bool   reserved      = dst->buffer != nullptr && dst->view_src == nullptr && ((uintptr_t) dst->data % 128) == 0 &&
                                 dst_off + tier_b_cap <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);

    const int batch_slices     = std::max(1, std::min<int>(n_slices, int(tier_b_cap / per_slice_all)));
    const size_t scratch_bytes = size_t(batch_slices) * per_slice_all;
    ggml_cuda_pool_alloc<char> scratch_pool(ctx.pool());
    char * scratch_ptr = reserved ? ((char *) dst->data + dst_off) : scratch_pool.alloc(scratch_bytes);
    for (int s0 = 0; s0 < n_slices; s0 += batch_slices) {
        const int sc = std::min(batch_slices, n_slices - s0);
        fattn_sj_rows_run_slice_batch(ctx, dst, scratch_ptr, s0, sc, n_q_slice, /*allow_prefill_policy=*/false);
    }
}

} // namespace
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_flash_attn_ext_sj_kvarn_rows_is_prefill(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const int64_t total_q = Q->ne[1] * Q->ne[3];
    return Q->ne[1] > 16 || (Q->ne[1] > 1 && Q->ne[3] > 1 && total_q > 16) || Q->ne[3] > 32;
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_rows_supported(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return false;
#else
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * body    = dst->src[5];
    const ggml_tensor * desc    = dst->src[6];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    if (!Q || !K || !V || !body || !desc || !kv_rows) {
        return false;
    }
    if (dst->src[7] != nullptr || (dst->src[8] != nullptr && counts == nullptr) ||
            ggml_flash_attn_ext_get_lsa_block(dst) != 0 ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            Q->nb[0] != sizeof(float) || !ggml_is_contiguous(dst) ||
            Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || dst->ne[0] != 256) {
        return false;
    }
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) || V->type != K->type) {
        return false;
    }
    if (K->ne[2] <= 0 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32) {
        return false;
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad <= 0 || kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[0] <= 0 || kv_rows->ne[0] % 256 != 0 || kv_rows->ne[1] != Q->ne[3]) {
        return false;
    }
    if (counts && (!ggml_is_contiguous(counts) || ggml_nelements(counts) != Q->ne[3])) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != Q->ne[2])) {
        return false;
    }
    if (Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || (Q->ne[3] > 1 && Q->nb[3] % 16 != 0)) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (mask != nullptr) {
        const int64_t mask_width = mask->ne[0] * (mask->type == GGML_TYPE_I32 ? 32 : 1);
        if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_I32) ||
                mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                mask->ne[1] < Q->ne[1] || mask_width < kv_rows->ne[0] ||
                mask->nb[1] % 16 != 0 || (mask->ne[3] > 1 && mask->nb[3] % 16 != 0)) {
            return false;
        }
    }
    // Bound Tier B slice scratch to <= 40 MiB so extreme head*row sizes cleanly reject instead of OOMing.
    if (ggml_cuda_flash_attn_ext_sj_kvarn_rows_is_prefill(dst)) {
        if (fattn_sj_rows_slice_scratch_bytes(dst) > (size_t(40) << 20)) {
            return false;
        }
    }
    return true;
#endif
}

size_t ggml_cuda_flash_attn_ext_sj_kvarn_rows_alloc_size(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return ggml_nbytes(dst);
#else
    if (!ggml_cuda_flash_attn_ext_sj_kvarn_rows_supported(device, dst)) {
        return ggml_nbytes(dst);
    }
    const size_t base = GGML_PAD(ggml_nbytes(dst), 128);
    if (!ggml_cuda_flash_attn_ext_sj_kvarn_rows_is_prefill(dst)) {
        return base + fattn_sj_rows_decode_scratch_bytes(dst);
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const int64_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    const int64_t n_res    = kv_rows->ne[0];
    const int64_t total_q  = Q->ne[1] * Q->ne[3];
    const int64_t U_max    = GGML_PAD(std::min<int64_t>(n_kv_pad, Q->ne[3] * n_res), 256);
    const size_t  budget   = std::max(fattn_sj_rows_prefill_budget(), size_t(32) << 20);
    const size_t  m_row_b  = (mask && mask->type == GGML_TYPE_F16) ? size_t(U_max) * sizeof(half) : size_t(U_max / 32) * sizeof(uint32_t);
    const size_t  worst_a  = 2 * GGML_PAD(size_t(U_max) * K->ne[2] * 256 * sizeof(half), 128) +
                             GGML_PAD(size_t(GGML_PAD(total_q, 64)) * m_row_b, 128) +
                             (fattn_sj_rows_i8qk_enabled() ? GGML_PAD(size_t(U_max) * K->ne[2] * 256, 128) : 0);
    const size_t  tier_b_floor = std::max(size_t(32) << 20, fattn_sj_rows_slice_scratch_bytes(dst));
    return base + std::max(tier_b_floor, std::min(budget, worst_a));
#endif
}

void ggml_cuda_flash_attn_ext_sj_kvarn_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("SJ-KVaRN rows requires CUDA Ampere+");
#else
    if (ggml_cuda_fattn_sj_kvarn_rot(dst)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused(ctx, dst, ggml_cuda_flash_attn_ext_sj_kvarn_rows);
        return;
    }

    GGML_ASSERT(ggml_cuda_flash_attn_ext_sj_kvarn_rows_supported(ctx.device, dst));
    ggml_cuda_qsa_clock_prepare(ctx, dst);

    if (!ggml_cuda_flash_attn_ext_sj_kvarn_rows_is_prefill(dst)) {
        const ggml_tensor * Q = dst->src[0];
        const size_t dst_off  = GGML_PAD(ggml_nbytes(dst), 128);
        const size_t need     = fattn_sj_rows_decode_scratch_bytes(dst);
        const bool reserved   = dst->buffer != nullptr && dst->view_src == nullptr && ((uintptr_t) dst->data % 128) == 0 &&
                                dst_off + need <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
        ggml_cuda_pool_alloc<char> scratch_pool(ctx.pool());
        char * scratch_ptr = reserved ? ((char *) dst->data + dst_off) : scratch_pool.alloc(need);
        fattn_sj_rows_run_slice_batch(ctx, dst, scratch_ptr, 0, (int) Q->ne[3], (int) Q->ne[1], /*allow_prefill_policy=*/false);
        return;
    }

    if (fattn_sj_rows_run_prefill_tier_a(ctx, dst)) {
        return;
    }
    fattn_sj_rows_run_prefill_tier_b(ctx, dst);
#endif
}
