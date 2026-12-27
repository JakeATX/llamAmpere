#pragma once
// Weight types of 32 values a block with their low four bits in 16 bytes, rows of any number of blocks: Q4_0, Q4_1, Q5_0 and Q5_1 for the kernels of
// amp-mv.cuh and amp-me.cuh. One lane per block. The activation is plain int8 with { scale, sum } per 32 values (fmt B32), so a row may begin on any
// 2 bytes (Q4_1: 4, Q5_1: 8): the words around a block are shifted into place.
#include "amp-mv-types.cuh"

template <ggml_type T>
struct amp_n32 {
    static_assert(T == GGML_TYPE_Q4_0 || T == GGML_TYPE_Q4_1 || T == GGML_TYPE_Q5_0 || T == GGML_TYPE_Q5_1, "nibbles in blocks of 32");
    static constexpr ggml_type type = T;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_B32;
    static constexpr bool MIN  = T == GGML_TYPE_Q4_1 || T == GGML_TYPE_Q5_1; // an F16 minimum behind the F16 scale
    static constexpr bool FIVE = T == GGML_TYPE_Q5_0 || T == GGML_TYPE_Q5_1; // then the fifth bits, one word
    static constexpr int  HDR  = 2 + (MIN ? 2 : 0) + (FIVE ? 4 : 0);
    static constexpr int  qk = 32, step = 32, bs = HDR + 16;
    static constexpr int  ALIGN = bs % 8 == 0 ? 8 : bs % 4 == 0 ? 4 : 2; // of a block's address
    static constexpr int  NW = (8 - ALIGN + bs + 7)/8;                   // aligned 8-byte words around it, at most
    static_assert(bs == (T == GGML_TYPE_Q4_0 ? sizeof(block_q4_0) : T == GGML_TYPE_Q4_1 ? sizeof(block_q4_1) : T == GGML_TYPE_Q5_0 ? sizeof(block_q5_0) : sizeof(block_q5_1)), "block");
    struct lane {};
    struct act { int4 a, b; float2 d; };
    struct hot { uint2 w[NW]; };

    static __device__ __forceinline__ lane mk_lane(const int) { return {}; }
    static __device__ __forceinline__ int  blk(const int i) { return i; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane &) {
        const int     r = (int) ((uintptr_t) b & 7), last = (r + bs - 1) >> 3; // no word without a byte of the block
        const uint2 * p = (const uint2 *) (b - r);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            w.w[i] = __ldg(p + min(i, last));
        }
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane &) {
        const int4 * p = (const int4 *) a + 2*k;
        return { __ldg(p), __ldg(p + 1), __ldg((const float2 *) (a + K) + k) };
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane &, const char * b) {
        uint32_t W[2*NW + 1];
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            W[2*i]     = w.w[i].x;
            W[2*i + 1] = w.w[i].y;
        }
        W[2*NW] = 0;
        const int v[8] = { y.a.x, y.a.y, y.a.z, y.a.w, y.b.x, y.b.y, y.b.z, y.b.w };
        const int r = (int) ((uintptr_t) b & 7) & (8 - ALIGN); // 0 for Q5_1, 0 or 4 for Q4_1, else 0, 2, 4 or 6
        // word j of the block's bytes from byte `from` on
        const auto at = [&](const int from, const int j) {
            const int o  = r + from;
            const int sh = 8*(o & 2);
            // o/4 is one of two or three neighbours for a type: picked, not indexed, so that the words stay in registers
            uint32_t lo = 0, hi = 0;
#pragma unroll
            for (int q = 0; q < 2*NW; ++q) {
                if (q >= from/4 + j && q <= (8 - ALIGN + from)/4 + j) {
                    lo = q == o/4 + j ? W[q]     : lo;
                    hi = q == o/4 + j ? W[q + 1] : hi;
                }
            }
            return __funnelshift_r(lo, hi, sh);
        };
        const uint32_t head = at(0, 0);
        const uint32_t five = FIVE ? at(HDR - 4, 0) : 0u;
        int s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q  = at(HDR, j);
            uint32_t       lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
            if constexpr (FIVE) { // bits i to i + 3 of a word to bit 4 of its bytes
                lo |= (((five >> 4*j)        & 15u)*0x02040810u) & 0x10101010u;
                hi |= (((five >> (4*j + 16)) & 15u)*0x02040810u) & 0x10101010u;
            }
            s = __dp4a((int) lo, v[j],     s);
            s = __dp4a((int) hi, v[4 + j], s);
        }
        const int qs = __float_as_int(y.d.y);
        if constexpr (MIN) {
            return y.d.x*(amp_lo(head)*amp_i2f(s + AMP_I2F_BIAS) + amp_hi(head)*amp_i2f(qs + AMP_I2F_BIAS));
        } else {
            return amp_lo(head)*(y.d.x*amp_i2f(s - (FIVE ? 16 : 8)*qs + AMP_I2F_BIAS));
        }
    }
};

typedef amp_n32<GGML_TYPE_Q4_0> amp_q4_0u; // Q4_0 whose rows are no multiple of 256 values
typedef amp_n32<GGML_TYPE_Q4_1> amp_q4_1;
typedef amp_n32<GGML_TYPE_Q5_0> amp_q5_0;
typedef amp_n32<GGML_TYPE_Q5_1> amp_q5_1;

// What a switch over the weight type of a launch does for them. X(type name, struct)
#define AMP_N32_TYPES(X) X(GGML_TYPE_Q4_1, amp_q4_1) X(GGML_TYPE_Q5_0, amp_q5_0) X(GGML_TYPE_Q5_1, amp_q5_1)
