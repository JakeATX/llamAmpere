#pragma once
// Kernel of amp-mq8n.cu (also built by a small benchmark): Q8_0 weights times 2 to 8 F32 rows where a row is not a multiple of 256 values, so the
// tensor-core kernel of amp-mq8 does not fit (2880 values: 90 blocks of 34 bytes, every other row only 4-byte aligned). The activation is read as
// F32 as in q8a16; here the warps of a block share a row, so that small matrices do not wait for one long walk, and several matrices (Q, K and V with
// their biases) go into one launch.
#include "amp-mt-kernel.cuh"

// 8 weights as floats: byte ^ 0x80 in the mantissa of 2^23
static __device__ __forceinline__ void amp_mq8n_cvt(const uint32_t q, float * f) {
    const uint32_t u = q ^ 0x80808080u;
    f[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
    f[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
    f[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
    f[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
}

// R rows of one matrix per block and T >= n columns; warp p takes the values 256*(p + P*i), lane l the values 8*(l & 3) .. + 7 of block l >> 2 of them.
// The activation: column c at act + c*act_stride, F32, 16-byte aligned
template <int T, int R, int P, int MB>
__launch_bounds__(32*P, MB)
static __global__ void amp_mq8n_kernel(const amp_mt_group_args s) {
    static_assert(R*T <= 32, "one lane per result");
    int first;
    const amp_mt_item it = amp_mt_pick(s, first);
    const int lane = threadIdx.x, warp = threadIdx.y, row0 = ((int) blockIdx.x - first)*R, nb = s.a.K/32, n = s.a.n, iq = lane & 3;
    const int lr = lane/T, lt = lane - lr*T;
    const bool out = lr < R && lt < n && row0 + lr < it.m;
    const float bias = warp == 0 && out && it.bias ? __ldg(it.bias + row0 + lr) : 0.0f;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    for (int ib = 8*warp + (lane >> 2); ib < nb; ib += 8*P) {
        float4 x0[T], x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xp = (const float4 *) (s.a.act + (t < n ? t : 0)*s.a.act_stride) + 8*ib + 2*iq;
            x0[t] = __ldg(xp);
            x1[t] = __ldg(xp + 1);
        }
        uint2    w[R][2];
        uint16_t d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char *    b = it.x + (size_t) min(row0 + r, it.m - 1)*it.nbx + (size_t) ib*34; // a row behind the last one: the last one again, not written
            const uintptr_t q = (uintptr_t) b + 2 + 8*iq;
            const uint2 *   p = (const uint2 *) (q & ~(uintptr_t) 7);
            w[r][0] = __ldg(p);
            w[r][1] = __ldg(p + ((q & 7) != 0 ? 1 : 0));
            d[r]    = __ldg((const uint16_t *) b);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o  = (uint32_t) ((uintptr_t) it.x + (size_t) min(row0 + r, it.m - 1)*it.nbx + (size_t) ib*34 + 2) & 7; // 0, 2, 4 or 6
            const uint32_t a0 = o & 4 ? w[r][0].y : w[r][0].x, a1 = o & 4 ? w[r][1].x : w[r][0].y, a2 = o & 4 ? w[r][1].y : w[r][1].x;
            const uint32_t sh = 8*(o & 2);
            float f[8];
            amp_mq8n_cvt(__funnelshift_r(a0, a1, sh), f);
            amp_mq8n_cvt(__funnelshift_r(a1, a2, sh), f + 4);
            const half  dh = *(const half *) &d[r];
            const float df = __half2float(dh);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float p = f[0]*x0[t].x;
                p = fmaf(f[1], x0[t].y, p);
                p = fmaf(f[2], x0[t].z, p);
                p = fmaf(f[3], x0[t].w, p);
                p = fmaf(f[4], x1[t].x, p);
                p = fmaf(f[5], x1[t].y, p);
                p = fmaf(f[6], x1[t].z, p);
                p = fmaf(f[7], x1[t].w, p);
                acc[r][t] = fmaf(df, p, acc[r][t]);
            }
        }
    }
    float y = 0.0f; // lane r*T + t: the sum of row r, column t
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_reduce_sum<32>(acc[r][t]);
            y = lane == r*T + t ? v : y;
        }
    }
    if constexpr (P > 1) {
        __shared__ float part[P > 1 ? P - 1 : 1][32];
        if (warp > 0) {
            part[warp - 1][lane] = y;
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
            y += part[l][lane];
        }
    }
    if (out) {
        it.dst[(size_t) lt*it.m + row0 + lr] = y + bias;
    }
}
