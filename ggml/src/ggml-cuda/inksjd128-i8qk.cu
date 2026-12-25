// Fused D=128 SJ-KVaRN 4/4 (basis128) -> INT8 K + F16 V prefill expand for I8QKPP.
//
// In basis128 mode, each 128-channel K/V head is already independently 128-point Hadamard-rotated
// (zero-mean / outlier-free across channels). Expanding the 4-bit K records directly into INT8 Kq
// + per-token f32 scale Ksc in registers eliminates writing F16 K (256 B/tok/head) and eliminates
// reading F16 K twice in i8qk_k_mean_partial + i8qk_k_quant, cutting K/V prep traffic by 2.78x vs q8_0.
// Kill switch: GGML_CUDA_INK_SJ_D128_I8QK=0.

#include "inksjd128-i8qk.cuh"
#include "fattn-common.cuh"
#include "fattn-i8qk.cuh"
#include "fattn-mma-f16.cuh"
#include "ggml-defaults.h"

#include <cstdlib>

bool ggml_cuda_ink_sj_d128_i8qk_enabled() {
    static const bool on = [] {
        if (!ggml_cuda_fattn_i8qk_enabled()) {
            return false;
        }
        const char * e = getenv("GGML_CUDA_INK_SJ_D128_I8QK");
        if (e != nullptr && e[0] != '\0') {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

static __device__ __forceinline__ int i8qk_sj_q8(const float x, const float inv) {
    const int q = __float2int_rn(x * inv);
    return max(-127, min(127, q));
}

static __device__ __forceinline__ uint32_t i8qk_sj_pack4(const int a, const int b, const int c, const int d) {
    return (uint32_t(a) & 0xFFu) | ((uint32_t(b) & 0xFFu) << 8) |
           ((uint32_t(c) & 0xFFu) << 16) | ((uint32_t(d) & 0xFFu) << 24);
}

// Each block expands 16 tokens x 1 packed 256-wide head (= 2 independent 128-wide KV heads):
//   warp w (0..7) processes rows 2w and 2w+1;
//   lanes 0..15 hold all 128 channels of KV head (2*blockIdx.y + 0) (8 channels/lane);
//   lanes 16..31 hold all 128 channels of KV head (2*blockIdx.y + 1) (8 channels/lane).
static __global__ void k_ink_sj_d128_expand_i8qk(
        const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ body, const int32_t * __restrict__ desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        int8_t * __restrict__ Kq_out, float * __restrict__ Ksc_out, half2 * __restrict__ Vs_out,
        const int n_kv, const int head0,
        const char * __restrict__ mask, const size_t mask_pitch, const int mask_queries) {
    constexpr int D2 = 128;
    constexpr int rows = 16;
    extern __shared__ half2 tile[];
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int lane = threadIdx.x;
    const int p0   = blockIdx.x * rows;
    const int head = head0 + blockIdx.y;

    const int half_l = lane >> 4;   // 0 for lanes 0..15, 1 for lanes 16..31
    const int l16    = lane & 15;   // 0..15 within half
    const size_t plane = (size_t) (2 * blockIdx.y + half_l);
    const size_t kq_base  = (plane * (size_t) n_kv + (size_t) p0) * 128 + (size_t) (8 * l16);
    const size_t ksc_base = plane * (size_t) n_kv + (size_t) p0;
    const size_t vs_base  = (plane * (size_t) n_kv + (size_t) p0) * 64 + (size_t) (4 * l16); // half2 units

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 2 * D2, 4, 4, k_head_stride, v_head_stride);

    auto quant_store_k = [&](const half2 * src_tile) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = 2 * threadIdx.y + rr;
            float x[8];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(src_tile[r * D2 + 4 * lane + j]);
                x[2 * j + 0] = f.x;
                x[2 * j + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 16));
            }
            const float sc  = amax * (1.0f / 127.0f);
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const uint32_t q0 = i8qk_sj_pack4(
                i8qk_sj_q8(x[0], inv), i8qk_sj_q8(x[1], inv),
                i8qk_sj_q8(x[2], inv), i8qk_sj_q8(x[3], inv));
            const uint32_t q1 = i8qk_sj_pack4(
                i8qk_sj_q8(x[4], inv), i8qk_sj_q8(x[5], inv),
                i8qk_sj_q8(x[6], inv), i8qk_sj_q8(x[7], inv));
            *reinterpret_cast<uint2 *>(Kq_out + kq_base + (size_t) r * 128) = make_uint2(q0, q1);
            if (l16 == 0) {
                Ksc_out[ksc_base + (size_t) r] = sc;
            }
        }
    };

    auto store_v = [&](const half2 * src_tile) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = 2 * threadIdx.y + rr;
            const uint4 pkt = *reinterpret_cast<const uint4 *>(src_tile + r * D2 + 4 * lane);
            *reinterpret_cast<uint4 *>(Vs_out + vs_base + (size_t) r * 64) = pkt;
        }
    };

    if (p0 >= kv.S && p0 < kv.B) {
        if ((reinterpret_cast<uintptr_t>(body) & 1) && mask) {
            bool visible = false;
            for (int q0 = 0; q0 < mask_queries; q0 += 16) {
                const int q = q0 + tid / rows;
                const int p = p0 + tid % rows;
                const bool live = q < mask_queries &&
                    __half2float(reinterpret_cast<const half *>(mask + (size_t) q * mask_pitch)[p]) > -INFINITY;
                if (__syncthreads_or(live)) {
                    visible = true;
                    break;
                }
            }
            if (!visible) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = 2 * threadIdx.y + rr;
                    *reinterpret_cast<uint2 *>(Kq_out + kq_base + (size_t) r * 128) = make_uint2(0u, 0u);
                    if (l16 == 0) {
                        Ksc_out[ksc_base + (size_t) r] = 0.0f;
                    }
                    *reinterpret_cast<uint4 *>(Vs_out + vs_base + (size_t) r * 64) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
        }
        const int group = (p0 - kv.S) / kv.G;
        const int token = (p0 - kv.S) % kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, false>(rec, token, kv, tile, rows);
        __syncthreads();
        quant_store_k(tile);
        __syncthreads();
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, true>(rec, token, kv, tile, rows);
        __syncthreads();
        store_v(tile);
    } else {
        const int visible_end = desc[GGML_SJKVARN_DESC_N];
        static_assert(D2 % 32 == 0, "fattn_sj_kvarn_ring_pair_warp: warp-uniform rows");
        const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
        half2 * tile_v = tile + rows * D2;
        for (int i = tid; i < rows * D2; i += 256) {
            const int pos = p0 + i / D2;
            const int col = i % D2;
            half2 k = make_half2(0.0f, 0.0f);
            half2 v = make_half2(0.0f, 0.0f);
            if (pos < visible_end) {
                const int row = pos < kv.S ? pos : kv.S + (pos - kv.S) % kv.cap;
                const bool f16_sink = pos < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * kh = K + (size_t) head * k_head_stride;
                const char * vh = V + (size_t) head * v_head_stride;
                k = fattn_sj_kvarn_ring_pair_warp(
                    f16_sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + (size_t) row * k_row_stride,
                    col, f16_sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
                v = fattn_sj_kvarn_ring_pair_warp(
                    f16_sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true) : vh + (size_t) row * v_row_stride,
                    col, f16_sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
            }
            tile[i]   = k;
            tile_v[i] = v;
        }
        __syncthreads();
        quant_store_k(tile);
        store_v(tile_v);
    }
}

void ggml_cuda_ink_sj_d128_expand_i8qk(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        int8_t * Kq_out, float * Ksc_out, half2 * Vs_out,
        const int n_kv, const int head0, const int Gc,
        const char * mask, const size_t mask_pitch, const int mask_queries,
        cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(
        dim3(n_kv / 16, Gc, 1), dim3(32, 8, 1), 2 * 16 * 128 * sizeof(half2), stream);
    ggml_cuda_kernel_launch(k_ink_sj_d128_expand_i8qk, lp,
        K, V, body, desc, k_row_stride, k_head_stride, v_row_stride, v_head_stride,
        Kq_out, Ksc_out, Vs_out, n_kv, head0, mask, mask_pitch, mask_queries);
    CUDA_CHECK(cudaGetLastError());
}
