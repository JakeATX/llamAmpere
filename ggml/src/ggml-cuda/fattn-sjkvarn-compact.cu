#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-sjkvarn-wide.cuh"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

// fork: keep the union in original position order; the n_kv_max contract bounds its fixed graph-safe storage.
// Two phases over 2048-position chunks so the whole card scans the mask (one block per chunk) instead of one block
// walking all positions: phase 1 counts the live positions of each chunk, phase 2 turns the chunk counts into offsets
// and writes the ordered position list plus the -1 padding. Both phases use the same liveness test, so the list is the
// exact union of the finite mask entries of every query row.
constexpr int FATTN_SJ_COMPACT_CHUNK = 256*8;

static __device__ __forceinline__ uint32_t fattn_sj_compact_live_ballot(
        const half * mask, const int pitch, const int queries, const int positions, const int p) {
    bool live = false;
    if (p < positions) {
        for (int q = 0; q < queries; ++q) {
            live |= __half2float(mask[size_t(q)*pitch + p]) != -INFINITY;
        }
    }
    return __ballot_sync(0xFFFFFFFF, live);
}

static __global__ void fattn_sj_compact_count(
        const half * mask, const int pitch, const int queries, const int positions, int32_t * chunk_counts) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 256/warp_size;
    __shared__ int warp_counts[nwarps];
    const int tid = threadIdx.x;
    const int warp = tid/warp_size;
    const int lane = tid%warp_size;
    const int p0 = blockIdx.x*FATTN_SJ_COMPACT_CHUNK;
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp*8 + item)*warp_size + lane;
        count += __popc(fattn_sj_compact_live_ballot(mask, pitch, queries, positions, p));
    }
    if (lane == 0) {
        warp_counts[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int w = 0; w < nwarps; ++w) {
            total += warp_counts[w];
        }
        chunk_counts[blockIdx.x] = total;
    }
}

static __global__ void fattn_sj_compact_indices(
        const half * mask, const int pitch, const int queries, const int positions,
        const int32_t * chunk_counts, const int n_chunks, int32_t * indices, int32_t * total_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 256/warp_size;
    __shared__ int warp_offsets[nwarps];
    __shared__ int before, total;
    const int tid = threadIdx.x;
    const int warp = tid/warp_size;
    const int lane = tid%warp_size;
    if (tid == 0) {
        int sum_before = 0, sum_all = 0;
        for (int c = 0; c < n_chunks; ++c) {
            sum_all += chunk_counts[c];
            sum_before += c < blockIdx.x ? chunk_counts[c] : 0;
        }
        before = sum_before;
        total = sum_all;
    }
    __syncthreads();
    if (total > capacity) {
        if (tid == 0 && blockIdx.x == 0) {
            printf("SJ compact: mask union %d exceeds n_kv_max bound %d\n", total, capacity);
            __trap();
        }
        return;
    }
    const int p0 = blockIdx.x*FATTN_SJ_COMPACT_CHUNK;
    uint32_t selected[8];
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp*8 + item)*warp_size + lane;
        selected[item] = fattn_sj_compact_live_ballot(mask, pitch, queries, positions, p);
        count += __popc(selected[item]);
    }
    if (lane == 0) {
        warp_offsets[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int prefix = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int count_w = warp_offsets[w];
            warp_offsets[w] = prefix;
            prefix += count_w;
        }
    }
    __syncthreads();
    const uint32_t earlier = lane == 0 ? 0 : (uint32_t(1) << lane) - 1;
    int item_prefix = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int dst = before + warp_offsets[warp] + item_prefix + __popc(selected[item] & earlier);
        if (selected[item] & (uint32_t(1) << lane)) {
            indices[dst] = p0 + (warp*8 + item)*warp_size + lane;
        }
        item_prefix += __popc(selected[item]);
    }
    // -1 padding after the last live position, spread over all blocks
    for (int i = total + blockIdx.x*256 + tid; i < capacity; i += gridDim.x*256) {
        indices[i] = -1;
    }
    if (blockIdx.x == 0 && tid == 0) {
        // [0] live count, [1] the attended row bound: live count padded to whole 256-row strides, at least one stride
        total_out[0] = total;
        total_out[1] = max(256, int(GGML_PAD(total, 256)));
    }
}

static __global__ void fattn_sj_compact_mask(
        const half * src, const int pitch, const int32_t * indices, half * dst, const int capacity, const int queries) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < capacity*queries) {
        const int q = i/capacity;
        const int p = indices[i%capacity];
        dst[i] = p < 0 ? __float2half(-INFINITY) : src[size_t(q)*pitch + p];
    }
}

// [Q4_SJKVARN_COMPACT_PACKED] Direct 1-bit packed mask (GGML_TYPE_I32, n_kv/32 words/row) kernels:
// skips ggml_cuda_fattn_mask_expand (50 KB -> 800 KB at 100K T=4) and shrinks count/indices mask bandwidth 16x.
// Bit-for-bit identical indices, live_count, and compact_mask to the F16 expanded path.
static __global__ void __launch_bounds__(64) fattn_sj_compact_count_packed(
        const uint32_t * __restrict__ mask, const int pitch_u32, const int queries,
        const int n_words, int32_t * __restrict__ chunk_counts) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact packed count requires 32-lane warps");
    __shared__ int warp_counts[2];
    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int w_idx = blockIdx.x * 64 + tid;
    uint32_t live = 0;
    if (w_idx < n_words) {
        for (int q = 0; q < queries; ++q) {
            live |= mask[size_t(q) * pitch_u32 + w_idx];
        }
    }
    int c = __popc(live);
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        c += __shfl_down_sync(0xFFFFFFFFu, c, offset);
    }
    if (lane == 0) {
        warp_counts[warp] = c;
    }
    __syncthreads();
    if (tid == 0) {
        chunk_counts[blockIdx.x] = warp_counts[0] + warp_counts[1];
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_compact_indices_packed(
        const uint32_t * __restrict__ mask, const int pitch_u32, const int queries,
        const int n_words, const int32_t * __restrict__ chunk_counts, const int n_chunks,
        int32_t * __restrict__ indices, int32_t * __restrict__ total_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact packed indices requires 32-lane warps");
    constexpr int nwarps = 256 / warp_size;
    __shared__ int warp_offsets[nwarps];
    __shared__ int before, total;
    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    if (tid == 0) {
        int sum_before = 0, sum_all = 0;
        for (int c = 0; c < n_chunks; ++c) {
            sum_all += chunk_counts[c];
            sum_before += c < blockIdx.x ? chunk_counts[c] : 0;
        }
        before = sum_before;
        total = sum_all;
    }
    __syncthreads();
    if (total > capacity) {
        if (tid == 0 && blockIdx.x == 0) {
            printf("SJ compact packed: mask union %d exceeds n_kv_max bound %d\n", total, capacity);
            __trap();
        }
        return;
    }
    const int p0 = blockIdx.x * FATTN_SJ_COMPACT_CHUNK;
    const int w0 = blockIdx.x * 64 + warp * 8;
    uint32_t selected[8];
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int w_idx = w0 + item;
        uint32_t live = 0;
        if (w_idx < n_words) {
            for (int q = 0; q < queries; ++q) {
                live |= mask[size_t(q) * pitch_u32 + w_idx];
            }
        }
        selected[item] = live;
        count += __popc(live);
    }
    if (lane == 0) {
        warp_offsets[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int prefix = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int count_w = warp_offsets[w];
            warp_offsets[w] = prefix;
            prefix += count_w;
        }
    }
    __syncthreads();
    const uint32_t earlier = lane == 0 ? 0u : (1u << lane) - 1u;
    int item_prefix = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int dst = before + warp_offsets[warp] + item_prefix + __popc(selected[item] & earlier);
        if (selected[item] & (1u << lane)) {
            indices[dst] = p0 + (warp * 8 + item) * warp_size + lane;
        }
        item_prefix += __popc(selected[item]);
    }
    for (int i = total + blockIdx.x * 256 + tid; i < capacity; i += gridDim.x * 256) {
        indices[i] = -1;
    }
    if (blockIdx.x == 0 && tid == 0) {
        total_out[0] = total;
        total_out[1] = max(256, int(GGML_PAD(total, 256)));
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_compact_mask_packed(
        const uint32_t * __restrict__ src, const int pitch_u32,
        const int32_t * __restrict__ indices, half * __restrict__ dst,
        const int capacity, const int queries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity * queries) {
        const int q = i / capacity;
        const int p = indices[i % capacity];
        if (p < 0) {
            dst[i] = __float2half(-INFINITY);
        } else {
            const uint32_t w = src[size_t(q) * pitch_u32 + (p >> 5)];
            dst[i] = ((w >> (p & 31)) & 1u) ? __float2half(0.0f) : __float2half(-INFINITY);
        }
    }
}

static __device__ __forceinline__ half fattn_sj_compact_code(
        const char * payload, const int token, const int d, const bool is_v) {
    const uint32_t bit = ggml_sj_kvarn::code_bit(token, d, is_v, 256, 128, 4);
    const uint32_t word = __ldg((const uint32_t *) payload + bit/32);
    return __float2half_rn(float((word >> (bit%32)) & 15));
}

static __global__ void fattn_sj_compact_gather(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride, const size_t v_row_stride, const size_t v_head_stride,
        const int32_t * indices, half2 * k_out, half2 * v_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row_out = blockIdx.x*blockDim.y + threadIdx.y;
    // rows past the live union still get finite zeros: a stream-K block whose KV range starts beyond the device KV
    // bound runs its first tile anyway (the kernel's last iteration is unconditional), and 0*garbage could be NaN
    if (row_out >= capacity) {
        return;
    }
    const int p = indices[row_out];
    const int head = blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
    const size_t out = (size_t(head)*capacity + row_out)*128;
    if (kv.G != 128 || kv.body_type != GGML_TYPE_F32) {
        if (threadIdx.x == 0) {
            printf("SJ compact: expected scalar4/4 D256/G128 descriptor\n");
            __trap();
        }
        return;
    }
    if (p >= kv.S && p < kv.B) {
        const int group = (p - kv.S)/kv.G;
        const int token = (p - kv.S)%kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        if (kv.resident_map && kv.resident_map->ctl[3]) {
            const int record = (rec - kv.body)/kv.rec_stride;
            for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
                k_out[out + pair] = fattn_sj_resident_pair<false>(kv, record, token, pair);
                v_out[out + pair] = fattn_sj_resident_pair<true>(kv, record, token, pair);
            }
            return;
        }
        const half2 ktok = __half2half2(__ldg((const half *) (rec + kv.k_tok) + token));
        const half2 vs = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
        const half2 vz = __half2half2(__ldg((const half *) (rec + kv.v_zero) + token));
        for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
            const int d = 2*pair;
            const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd/2);
            const half2 kz = __ldg((const half2 *) (rec + kv.k_zero) + kd/2);
            const half2 kcode = __halves2half2(fattn_sj_compact_code(rec, token, d, false), fattn_sj_compact_code(rec, token, d + 1, false));
            k_out[out + pair] = __hmul2(__hfma2(kcode, ks, kz), ktok);
            const half2 vcode = __halves2half2(fattn_sj_compact_code(rec + kv.v_payload, token, d, true), fattn_sj_compact_code(rec + kv.v_payload, token, d + 1, true));
            const half2 vch = __halves2half2(
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d, 256, 128, 4)),
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
            v_out[out + pair] = __hmul2(__hfma2(vcode, vs, vz), vch);
        }
    } else {
        const int row = p < kv.S ? p : kv.S + (p - kv.S)%kv.cap;
        const bool sink = p >= 0 && p < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * kh = K + size_t(head)*k_head_stride;
        const char * vh = V + size_t(head)*v_head_stride;
        const char * kr = p < 0 ? nullptr : sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + size_t(row)*k_row_stride;
        const char * vr = p < 0 ? nullptr : sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true) : vh + size_t(row)*v_row_stride;
        for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
            k_out[out + pair] = p < 0 ? make_half2(0.0f, 0.0f) : fattn_sj_kvarn_ring_pair_warp(kr, pair, sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
            v_out[out + pair] = p < 0 ? make_half2(0.0f, 0.0f) : fattn_sj_kvarn_ring_pair_warp(vr, pair, sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
        }
    }
}

static __global__ void fattn_sj_compact_compare(const float * ref, const float * actual, const int n) {
    __shared__ float difference[256], reference[256], maximum[256];
    __shared__ int words[256], invalid[256];
    const int tid = threadIdx.x;
    float diff = 0.0f, norm = 0.0f, error = 0.0f;
    int mismatches = 0, nonfinite = 0;
    for (int i = tid; i < n; i += 256) {
        const float a = ref[i], b = actual[i];
        const float delta = a - b;
        diff += delta*delta;
        norm += a*a;
        error = fmaxf(error, fabsf(delta));
        mismatches += __float_as_uint(a) != __float_as_uint(b);
        nonfinite |= !isfinite(a) || !isfinite(b);
    }
    difference[tid] = diff;
    reference[tid] = norm;
    maximum[tid] = error;
    words[tid] = mismatches;
    invalid[tid] = nonfinite;
    __syncthreads();
    for (int step = 128; step > 0; step /= 2) {
        if (tid < step) {
            difference[tid] += difference[tid + step];
            reference[tid] += reference[tid + step];
            maximum[tid] = fmaxf(maximum[tid], maximum[tid + step]);
            words[tid] += words[tid + step];
            invalid[tid] |= invalid[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float relative_l2_squared = difference[0]/fmaxf(reference[0], 1e-30f);
        printf("SJ compact check: relative_l2_squared=%g maxabs=%g changed_words=%d/%d nonfinite=%d\n", relative_l2_squared, maximum[0], words[0], n, invalid[0]);
        if (invalid[0] || !isfinite(relative_l2_squared) || relative_l2_squared > 1e-4f) {
            __trap();
        }
    }
}

static __global__ void fattn_sj_compact_gather_check(
        const char * body, const int32_t * desc, const size_t k_head_stride, const size_t v_head_stride,
        const int32_t * indices, const half2 * k, const half2 * v, const int capacity) {
    const int row = blockIdx.x;
    const int p = indices[row];
    const int head = blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    if (p < kv.S || p >= kv.B) {
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const int token = (p - kv.S)%128;
    const int first = token/16*16;
    const char * rec = fattn_sj_kvarn_rec(kv, (p - kv.S)/128);
    extern __shared__ half2 tile[];
    for (int is_v = 0; is_v < 2; ++is_v) {
        if (is_v) {
            flash_attn_ext_sj_kvarn_load_tile<128, false, 16, 128, 128, false, true>(rec, first, kv, tile, 16);
        } else {
            flash_attn_ext_sj_kvarn_load_tile<128, false, 16, 128, 128, false, false>(rec, first, kv, tile, 16);
        }
        __syncthreads();
        const uint32_t expected = ((const uint32_t *) tile)[(token - first)*128 + tid];
        const uint32_t actual = ((const uint32_t *) (is_v ? v : k))[(size_t(head)*capacity + row)*128 + tid];
        if (expected != actual) {
            printf("SJ compact gather: row=%d head=%d V=%d pair=%d differs %08x vs %08x\n", row, head, is_v, tid, expected, actual);
            __trap();
        }
        __syncthreads();
    }
}

static bool sj_kvarn_compact_eligible(
        const int device, const ggml_tensor * dst, const bool packed_mask,
        int & mode_out, int & capacity_out, bool & q4_heads16_out) {
    static const int mode = [] {
        // Default on (VATTN2 READY 2026-10-22: KL inside same-setup yardsticks, +15% writing); 0 = off, 2 = in-op check.
        const char * value = getenv("GGML_SJKVARN_COMPACT");
        return !value || !*value ? 1 : strcmp(value, "1") == 0 ? 1 : strcmp(value, "2") == 0 ? 2 : 0;
    }();
    // GGML_SJKVARN_COMPACT_MAX_BOUND: largest per-row n_kv_max bound taken (default 4096; the opt-in LSA probe on
    // SJ-KVaRN sets it, its kept set is ~10-20K cells); larger bounds keep the dense SJ-KVaRN kernels
    static const int64_t max_bound = [] {
        const char * value = getenv("GGML_SJKVARN_COMPACT_MAX_BOUND");
        return value && *value ? std::min<int64_t>(std::max<int64_t>(atoll(value), 1), 1 << 18) : 4096;
    }();
    // GGML_SJKVARN_COMPACT_HEADS4=1: also take 4 KV heads (Swift / Qwen3.8-27B). Set only by the opt-in LSA probe
    // (LLAMA_LSA_SJ_COMPACT=1); unset = the shipped 2-KV-head behaviour, so default runs never compact a 4-head cache
    static const bool heads4 = [] {
        const char * value = getenv("GGML_SJKVARN_COMPACT_HEADS4");
        return value && strcmp(value, "1") == 0;
    }();
    // [Q4_SJKVARN_COMPACT] Opt-in unlock for 16-query-head / 2-KV-head (gqa=8 == ncols2) QSA models (default OFF).
    static const bool q4_heads16 = [] {
        const char * value = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT");
        return value && atoi(value) != 0;
    }();
    // [Q4_SJKVARN_COMPACT_PACKED] Opt-in direct 1-bit packed mask path (skips mask_expand, 16x less mask scan BW, default OFF).
    static const bool q4_packed = [] {
        const char * value = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_PACKED");
        return value && atoi(value) != 0;
    }();
    mode_out = mode;
    q4_heads16_out = q4_heads16;
    if (mode == 0) {
        return false;
    }
    if (packed_mask && (!q4_packed || mode != 1)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int64_t bound = ggml_get_op_params_i32(dst, 4);
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    const int cc = ggml_cuda_info().devices[device].cc;
    float max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(max_bias));
    const bool heads_ok = (Q->ne[2] == 24 && (K->ne[2] == 2 || (heads4 && K->ne[2] == 4))) ||
            (q4_heads16 && Q->ne[2] == 16 && K->ne[2] == 2);
    if ((cc != 800 && cc != 860) || !ampere_mma_available(cc) || max_bias != 0.0f || dst->src[5] == nullptr || dst->src[6] == nullptr ||
            ggml_flash_attn_ext_get_lse(dst) != nullptr ||
            ggml_flash_attn_ext_get_lsa_block(dst) != 0 || ggml_flash_attn_ext_get_lsa_vk(dst) ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0 ||
            ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 ||
            ggml_cuda_fattn_sj_kvarn_rot(dst) || Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->nb[0] != sizeof(float) ||
            Q->ne[1] < 1 || Q->ne[1] > 5 || !heads_ok || Q->ne[3] != 1 ||
            K->ne[0] != 256 || V->ne[0] != 256 || V->ne[2] != K->ne[2] || K->ne[3] != 1 || V->ne[3] != 1 ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) || V->type != K->type ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || mask == nullptr ||
            mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 || Q->nb[1]%16 != 0 ||
            bound <= 0 || bound > max_bound || positions <= 0 || positions > (1 << 20) || positions%256 != 0) {
        return false;
    }
    if (packed_mask) {
        // Resident and CLOCK body fetchers expect F16 visibility; packed compact applies only to regular VRAM bodies.
        const ggml_tensor * body_root = dst->src[5];
        while (body_root && body_root->view_src) {
            body_root = body_root->view_src;
        }
        if (body_root && body_root->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(body_root->buffer);
            if (ggml_cuda_qsa_resident_is_buft(buft) || ggml_cuda_qsa_clock_is_buft(buft)) {
                return false;
            }
        }
        if (mask->type != GGML_TYPE_I32 || mask->nb[0] != sizeof(uint32_t) ||
                mask->ne[0] * 32 < positions || (mask->nb[1] % sizeof(uint32_t)) != 0 ||
                (mask->nb[1] / sizeof(uint32_t)) > INT32_MAX ||
                ((uintptr_t) mask->data % sizeof(uint32_t)) != 0) {
            return false;
        }
    } else {
        if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) ||
                mask->ne[0] < positions || mask->nb[1]%16 != 0 || mask->nb[1]/sizeof(half) > INT32_MAX) {
            return false;
        }
    }
    const int capacity = int(GGML_PAD(std::min(positions, bound*Q->ne[1]), 256));
    if (capacity >= positions/2) {
        return false;
    }
    capacity_out = capacity;
    return true;
}

} // namespace
#endif

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_packed_ok(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    return sj_kvarn_compact_eligible(device, dst, /*packed_mask=*/true, mode, capacity, q4_heads16);
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run_reference)(ggml_backend_cuda_context &, ggml_tensor *)) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst, run_reference);
    return false;
#else
    if (ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(dst)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run(ctx, dst);
        return true;
    }
    const ggml_tensor * mask = dst->src[3];
    const bool packed_mask = mask != nullptr && mask->type == GGML_TYPE_I32;
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    if (!sj_kvarn_compact_eligible(ctx.device, dst, packed_mask, mode, capacity, q4_heads16)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int64_t bound = ggml_get_op_params_i32(dst, 4);
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    if (packed_mask) {
        static std::atomic<bool> logged_packed{false};
        if (!logged_packed.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT_PACKED] engaged (n_q=%lld, hq=%lld, hkv=%lld, pos=%lld, bound=%lld, cap=%d)\n",
                (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[2],
                (long long) positions, (long long) bound, capacity);
        }
    } else if (q4_heads16 && Q->ne[2] == 16) {
        static std::atomic<bool> logged_q4{false};
        if (!logged_q4.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT] engaged (n_q=%lld, hq=%lld, hkv=%lld, pos=%lld, bound=%lld, cap=%d)\n",
                (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[2],
                (long long) positions, (long long) bound, capacity);
        }
    }
    const int queries = int(Q->ne[1]);
    const int hkv = int(K->ne[2]); // 2 (main model of the QSA lane) or 4 (Swift / Qwen3.8-27B)
    const size_t elements = size_t(capacity)*256*hkv;
    ggml_cuda_pool_alloc<int32_t> indices(ctx.pool(), capacity);
    ggml_cuda_pool_alloc<half> compact_mask(ctx.pool(), size_t(capacity)*queries);
    ggml_cuda_pool_alloc<half> kv(ctx.pool(), 2*elements);
    ggml_cuda_pool_alloc<float> reference(ctx.pool());
    if (mode == 2) {
        reference.alloc(ggml_nelements(dst));
        run_reference(ctx, dst);
        CUDA_CHECK(cudaMemcpyAsync(reference.ptr, dst->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    const int n_chunks = int((positions + FATTN_SJ_COMPACT_CHUNK - 1)/FATTN_SJ_COMPACT_CHUNK);
    ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(), n_chunks);
    ggml_cuda_pool_alloc<int32_t> live_count(ctx.pool(), 2);
    if (packed_mask) {
        const uint32_t * m_u32 = (const uint32_t *) mask->data;
        const int pitch_u32 = int(mask->nb[1] / sizeof(uint32_t));
        const int n_words = int(positions >> 5);
        fattn_sj_compact_count_packed<<<n_chunks, 64, 0, ctx.stream()>>>(
            m_u32, pitch_u32, queries, n_words, chunk_counts.ptr);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_indices_packed<<<n_chunks, 256, 0, ctx.stream()>>>(
            m_u32, pitch_u32, queries, n_words,
            chunk_counts.ptr, n_chunks, indices.ptr, live_count.ptr, capacity);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_mask_packed<<<(capacity*queries + 255)/256, 256, 0, ctx.stream()>>>(
            m_u32, pitch_u32, indices.ptr, compact_mask.ptr, capacity, queries);
        CUDA_CHECK(cudaGetLastError());
    } else {
        fattn_sj_compact_count<<<n_chunks, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), queries, int(positions), chunk_counts.ptr);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_indices<<<n_chunks, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), queries, int(positions),
            chunk_counts.ptr, n_chunks, indices.ptr, live_count.ptr, capacity);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_mask<<<(capacity*queries + 255)/256, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), indices.ptr, compact_mask.ptr, capacity, queries);
        CUDA_CHECK(cudaGetLastError());
    }
    fattn_sj_compact_gather<<<dim3((capacity + 3)/4, hkv), dim3(32, 4), 0, ctx.stream()>>>(
        (const char *) K->data, (const char *) V->data, ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
        K->nb[1], K->nb[2], V->nb[1], V->nb[2], indices.ptr, (half2 *) kv.ptr, (half2 *) (kv.ptr + elements), capacity);
    CUDA_CHECK(cudaGetLastError());
    if (mode == 2) {
        fattn_sj_compact_gather_check<<<dim3(capacity, hkv), dim3(32, 4), 16*128*sizeof(half2), ctx.stream()>>>(
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data, K->nb[2], V->nb[2],
            indices.ptr, (const half2 *) kv.ptr, (const half2 *) (kv.ptr + elements), capacity);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_tensor k = *K, v = *V, m = *mask, out = *dst;
    for (ggml_tensor * t : {&k, &v}) {
        t->type = GGML_TYPE_F16;
        t->ne[1] = capacity;
        t->nb[0] = sizeof(half);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            t->nb[d] = t->nb[d - 1]*t->ne[d - 1];
        }
        t->view_src = nullptr;
        t->view_offs = 0;
        t->buffer = nullptr;
    }
    k.data = kv.ptr;
    v.data = kv.ptr + elements;
    m.type = GGML_TYPE_F16;
    m.data = compact_mask.ptr;
    m.ne[0] = capacity;
    m.ne[1] = queries;
    m.nb[0] = sizeof(half);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        m.nb[d] = m.nb[d - 1]*m.ne[d - 1];
    }
    m.view_src = nullptr;
    m.view_offs = 0;
    m.buffer = nullptr;
    out.src[1] = &k;
    out.src[2] = &v;
    out.src[3] = &m;
    out.src[5] = nullptr;
    out.src[6] = nullptr;
    out.src[8] = nullptr;
    for (int i : {4, 5, 6, 7}) {
        ggml_set_op_params_i32(&out, i, 0);
    }
    GGML_ASSERT(ggml_flash_attn_ext_get_lse(dst) == nullptr && "SJ-KVaRN compact gather writes no LSE output");
    // one query tile and one sequence: the kernel stops at live_count[1] instead of walking the whole capacity
    ggml_cuda_fattn_kv_max_override = live_count.ptr + 1;
    if (queries == 1) {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 1, 8>(ctx, &out, false);
    } else if (queries <= 4) { // 2-4 verify rows share one 4-row query tile
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 4, 8>(ctx, &out, false);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 8, 8>(ctx, &out, false);
    }
    ggml_cuda_fattn_kv_max_override = nullptr;
    if (mode == 2) {
        fattn_sj_compact_compare<<<1, 256, 0, ctx.stream()>>>(reference.ptr, (const float *) dst->data, int(ggml_nelements(dst)));
        CUDA_CHECK(cudaGetLastError());
    }
    ++ctx.fusion_stats.sj_compact;
    return true;
#endif
}
