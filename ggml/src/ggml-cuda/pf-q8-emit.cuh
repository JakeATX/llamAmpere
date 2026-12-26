#pragma once
// Rows of 128 values to the 8-bit activation of the MMQ kernels, same bytes as quantize_mmq_q8_1.
#include "common.cuh"

#include <cstdint>
#include <cstring>

// block_q8_1_mmq and mmq_q8_1_ds_layout without mmq.cuh, which brings kernels of its own along; prefill-glue.cu checks that both are the same
struct pf_q8_block {
    union {
        float d4[4];
        half2 ds4[4];
        half  d2s6[8];
    };
    int8_t qs[128];
};
enum pf_q8_layout { PF_Q8_D4, PF_Q8_DS4, PF_Q8_D2S6 };

// A warp holds 128 values, lane l values 4 l .. 4 l + 3; iqs = 4 l
template <pf_q8_layout DS_LAYOUT, bool SWIZZLE_IQ4>
static __device__ __forceinline__ void pf_q8_emit(
        const float (&xf)[4], pf_q8_block * y, int64_t ib, int iqs, const bool qsum) {
    constexpr int vals_per_scale = DS_LAYOUT == PF_Q8_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = DS_LAYOUT == PF_Q8_D2S6 ? 16 : 32;

    float amax = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP_SIZE));
    }
    float sum = 0.0f;
    if constexpr (DS_LAYOUT != PF_Q8_D4) {
        sum = xf[0] + xf[1] + xf[2] + xf[3];
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, offset, WARP_SIZE);
        }
    }
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xf[0] * d_inv);
    q.y = roundf(xf[1] * d_inv);
    q.z = roundf(xf[2] * d_inv);
    q.w = roundf(xf[3] * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    // [MMQ_QSUM] same rule as quantize_mmq_q8_1: sum of the quantized values unless GGML_CUDA_MMQ_QSUM=0 (qsum is warp-uniform)
    if constexpr (DS_LAYOUT != PF_Q8_D4) {
        if (qsum) {
            int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
            for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
                sum_q += __shfl_xor_sync(0xffffffff, sum_q, offset, WARP_SIZE);
            }
            sum = d * float(sum_q);
        }
    }

    if constexpr (SWIZZLE_IQ4) {
        int packed;
        std::memcpy(&packed, &q, sizeof(packed));
        const int t = threadIdx.x & 7;
        const int lo = __shfl_sync(0xffffffff, packed, t / 2, 8);
        const int hi = __shfl_sync(0xffffffff, packed, t / 2 + 4, 8);
        const int permuted = __byte_perm(lo, hi, (t & 1) ? 0x7362 : 0x5140);
        std::memcpy(&q, &permuted, sizeof(q));
    }

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs / 4] = q;

    if constexpr (DS_LAYOUT == PF_Q8_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = sum;
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs / 64] = d;
            }
        }
    } else if (iqs % 32 == 0) {
        if constexpr (DS_LAYOUT == PF_Q8_DS4) {
            y[ib].ds4[iqs / 32] = make_half2(d, sum);
        } else {
            y[ib].d4[iqs / 32] = d;
        }
    }
}

// Where a prompt's attention writes the activation of the mat-mul that alone reads its result, see amp-fa-act.cuh
struct amp_fa_act {
    pf_q8_block * y;       // [rows, K/128], nullptr: the F32 result is written instead
    int64_t          rows;
    int64_t          row0;    // first row and first chunk of 128 values this launch writes
    int              chunk0;
    int              layout;  // pf_q8_layout
    bool             swizzle; // the order of values the Q4_0-like prefill kernels read
};

// chunk c of row r of the launch, values held as for pf_q8_emit
static __device__ __forceinline__ void amp_fa_emit(const amp_fa_act & a, const int64_t r, const int c, const float (&v)[4], const int lane) {
    const int64_t ib = (a.chunk0 + c)*a.rows + a.row0 + r;
    if (a.layout == PF_Q8_D2S6) {
        pf_q8_emit<PF_Q8_D2S6, false>(v, a.y, ib, 4*lane, true);
    } else if (a.layout == PF_Q8_DS4) {
        a.swizzle ? pf_q8_emit<PF_Q8_DS4, true>(v, a.y, ib, 4*lane, true) : pf_q8_emit<PF_Q8_DS4, false>(v, a.y, ib, 4*lane, true);
    } else {
        a.swizzle ? pf_q8_emit<PF_Q8_D4, true>(v, a.y, ib, 4*lane, true) : pf_q8_emit<PF_Q8_D4, false>(v, a.y, ib, 4*lane, true);
    }
}

// Four lanes hold a row, lane t values 8 i + 2 t and 8 i + 2 t + 1 (tensor core fragments): D/128 chunks from chunk c on
template <int D, pf_q8_layout L>
static __device__ __forceinline__ void amp_fa_emit4(const amp_fa_act & a, const int64_t r, const int c, const float (&x)[D/8][2], const int t) {
    constexpr int NS = L == PF_Q8_D2S6 ? 64 : 32, NI = NS/8; // values, pairs of a lane per scale
#pragma unroll
    for (int b = 0; b < D/128; ++b) {
        pf_q8_block & y = a.y[(a.chunk0 + c + b)*a.rows + a.row0 + r];
        const auto max4 = [](float m) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1)); return fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2)); };
        const auto sum4 = [](int m)   { m += __shfl_xor_sync(0xFFFFFFFFu, m, 1); return m + __shfl_xor_sync(0xFFFFFFFFu, m, 2); };
        signed char q[16][2];
        float d[128/NS];
#pragma unroll
        for (int k = 0; k < 128/NS; ++k) {
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                m = fmaxf(m, fmaxf(fabsf(x[16*b + k*NI + i][0]), fabsf(x[16*b + k*NI + i][1])));
            }
            const float amax = max4(m), d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            d[k] = amax == 0.0f ? 0.0f : 1.0f / d_inv;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                q[k*NI + i][0] = roundf(x[16*b + k*NI + i][0] * d_inv);
                q[k*NI + i][1] = roundf(x[16*b + k*NI + i][1] * d_inv);
            }
        }
        if constexpr (L == PF_Q8_D2S6) {
#pragma unroll
            for (int s = 0; s < 6; ++s) {
                const int n = sum4(int(q[2*s][0]) + int(q[2*s][1]) + int(q[2*s + 1][0]) + int(q[2*s + 1][1]));
                if (t == 0) {
                    y.d2s6[2 + s] = d[s/4] * float(n);
                }
            }
            if (t == 0) {
                y.d2s6[0] = d[0];
                y.d2s6[1] = d[1];
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int n = 0;
#pragma unroll
                for (int i = 0; L == PF_Q8_DS4 && i < 4; ++i) {
                    n += int(q[4*k + i][0]) + int(q[4*k + i][1]);
                }
                if constexpr (L == PF_Q8_DS4) {
                    n = sum4(n);
                }
                if (t == 0) {
                    if constexpr (L == PF_Q8_DS4) {
                        y.ds4[k] = make_half2(d[k], d[k] * float(n));
                    } else {
                        y.d4[k] = d[k];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (a.swizzle) { // the first and the second 16 of 32 values take turns
                const int j = i%4 < 2 ? 32*(i/4) + 2*(8*(i%4) + 2*t) : 32*(i/4) + 2*(8*(i%4) - 16 + 2*t) + 1;
                y.qs[j]     = q[i][0];
                y.qs[j + 2] = q[i][1];
            } else {
                *(uint16_t *) (y.qs + 8*i + 2*t) = (uint16_t) ((uint8_t) q[i][0] | (uint32_t) (uint8_t) q[i][1] << 8);
            }
        }
    }
}
