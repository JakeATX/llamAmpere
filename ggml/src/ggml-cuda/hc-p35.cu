// [P35-HCUP] see hc-p35.cuh
#include "hc-p35.cuh"

#include <atomic>
#include <cstdlib>

static constexpr int P35_UP_WARPS = 16;   // embedding columns per CTA (as hcf_up_gate_q8)

bool ggml_cuda_p35_hc_up_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_P35_HC_UP");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ uint32_t p35_q8_load_u32(const void * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

static __device__ __forceinline__ float4 p35_q8_unpack4(uint32_t v, float d) {
    const int8_t q0 = (int8_t) (v >>  0);
    const int8_t q1 = (int8_t) (v >>  8);
    const int8_t q2 = (int8_t) (v >> 16);
    const int8_t q3 = (int8_t) (v >> 24);
    return make_float4(d * (float) q0, d * (float) q1, d * (float) q2, d * (float) q3);
}

// Grid: ceil(n_embd / 16), Block: 512 (16 warps, one embedding column i per warp; lanes 8s..8s+7 own stream s).
template <int NIT>
static __global__ void __launch_bounds__(P35_UP_WARPS*WARP_SIZE, 2)
p35_hc_up_q8_t1(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ act, const float * __restrict__ r,
        const char * __restrict__ wu, const int64_t su,
        const int n_embd, const float out_scale, float * __restrict__ dst) {
    constexpr int R  = NIT*64;
    constexpr int hc = 4;
    __shared__ float4 act_s[R/4];
    __shared__ float  r_s[hc];

    const int  warp = threadIdx.x / WARP_SIZE;
    const int  lane = threadIdx.x % WARP_SIZE;
    const int  i    = blockIdx.x*P35_UP_WARPS + warp;
    const bool live = i < n_embd;
    const int  s    = lane / 8;
    const int  l8   = lane % 8;
    const int  j    = s*n_embd + i;

    // weight loads first (independent of the staged activations)
    const block_q8_0 * rp = (const block_q8_0 *) (wu + (int64_t) (live ? j : 0)*su) + (l8 >> 2);
    const int q_off = (l8 & 3)*8;
    half     dq[NIT];
    uint32_t q0[NIT];
    uint32_t q1[NIT];
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const block_q8_0 * bp = rp + it*2;
        dq[it] = bp->d;
        q0[it] = p35_q8_load_u32(bp->qs + q_off + 0);
        q1[it] = p35_q8_load_u32(bp->qs + q_off + 4);
    }

    for (int idx = threadIdx.x; idx < R/4; idx += blockDim.x) {
        act_s[idx] = ((const float4 *) act)[idx];
    }
    if (threadIdx.x < hc) {
        r_s[threadIdx.x] = r[threadIdx.x];
    }
    __syncthreads();
    if (!live) {
        return;
    }

    float g = 0.0f;
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const float d = __half2float(dq[it]);
        const int   u = it*8 + l8;
        const float4 wlo = p35_q8_unpack4(q0[it], d);
        const float4 a0  = act_s[2*u + 0];
        g += wlo.x*a0.x + wlo.y*a0.y + wlo.z*a0.z + wlo.w*a0.w;
        const float4 whi = p35_q8_unpack4(q1[it], d);
        const float4 a1  = act_s[2*u + 1];
        g += whi.x*a1.x + whi.y*a1.y + whi.z*a1.z + whi.w*a1.w;
    }

    const float wnj = wn[j];
    g += __shfl_xor_sync(0xFFFFFFFF, g, 4);
    g += __shfl_xor_sync(0xFFFFFFFF, g, 2);
    g += __shfl_xor_sync(0xFFFFFFFF, g, 1);
    const float xnv = (x[j]*r_s[s])*wnj;
    float v = xnv*(1.0f/(1.0f + expf(-g)));
    v += __shfl_xor_sync(0xFFFFFFFF, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFF, v, 16);
    if (lane == 0) {
        dst[i] = out_scale*v;
    }
}

bool ggml_cuda_p35_hc_up_q8(cudaStream_t stream, int T, const float * x, const float * wn, const float * act, const float * r,
        const char * wu, int64_t su, int n_embd, int R, float out_scale, float * dst) {
    if (T != 1 || (R != 256 && R != 512) || (((uintptr_t) act) % 16) != 0) {
        return false;
    }
    const dim3 grid((n_embd + P35_UP_WARPS - 1)/P35_UP_WARPS);
    const dim3 block(P35_UP_WARPS*WARP_SIZE);
    if (R == 256) {
        p35_hc_up_q8_t1<4><<<grid, block, 0, stream>>>(x, wn, act, r, wu, su, n_embd, out_scale, dst);
    } else {
        p35_hc_up_q8_t1<8><<<grid, block, 0, stream>>>(x, wn, act, r, wu, su, n_embd, out_scale, dst);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[P35-HCUP] engaged: decode hc up Q8_0 with preloaded weights (n_embd=%d, R=%d)\n", n_embd, R);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// [P35-HCDOWN] see hc-p35.cuh
static constexpr int P35_CHUNK      = 512;
static constexpr int P35_DOWN_WARPS = 8;
static constexpr int P35_DOWN_ROWS  = 4;
static constexpr int P35_CNT_SLOTS  = 16;
static constexpr int P35_CNT_RB     = 64;
static __device__ unsigned int p35_down_arrive[P35_CNT_SLOTS * P35_CNT_RB];

// GGML_CUDA_P35_HC_DOWN: 0/unset = off, 1 = on, 2 = on with all weight loads issued before the tail-word smem stores,
// 3 = on with 2 rows per warp instead of 4 (twice the CTAs)
static int p35_hc_down_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_P35_HC_DOWN");
        return e != nullptr ? atoi(e) : 0;
    }();
    return m;
}

static int p35_hc_down_rows() {
    return p35_hc_down_mode() == 3 ? 2 : P35_DOWN_ROWS;
}

int ggml_cuda_p35_hc_down_n_rb(int n_rows) {
    const int rpb = P35_DOWN_WARPS * p35_hc_down_rows();
    return (n_rows + rpb - 1) / rpb;
}

bool ggml_cuda_p35_hc_down_enabled() {
    static const bool on = p35_hc_down_mode() != 0;
    return on;
}

static __device__ __forceinline__ float p35_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

// identical to q4p_q8_unpack4_raw (exact int8 -> f32 via the 2^23 mantissa trick)
static __device__ __forceinline__ float4 p35_q8_unpack4_raw(const uint32_t v) {
    const uint32_t u = v ^ 0x80808080u;
    const float f0 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), -8388736.0f);
    const float f1 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), -8388736.0f);
    const float f2 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), -8388736.0f);
    const float f3 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), -8388736.0f);
    return make_float4(f0, f1, f2, f3);
}

// identical to q4p_post_val4 (h = fmaf(blk, post, res), bit-identical to dsv4_hc_post_f32<false>)
static __device__ __forceinline__ float4 p35_post_val4(
        const p35_post_fold & pf, const int s, const int i0, const int j) {
    const float4 bv = *(const float4 *) (pf.blk + i0);
    const float  pv = pf.post[s * pf.sp0];
    const float4 rv = *(const float4 *) (pf.res + j);
    return make_float4(__fmaf_rn(bv.x, pv, rv.x), __fmaf_rn(bv.y, pv, rv.y), __fmaf_rn(bv.z, pv, rv.z), __fmaf_rn(bv.w, pv, rv.w));
}

// Grid: (ceil(n_rows/32), hc_dim/512), Block: 256 (8 warps, 4 rows/warp). Weights must be 4-byte aligned (rows and stride).
// HOIST: the lane<2 tail words go to registers first and to smem after the load loop, so the 16 weight loads of a lane
// are all in flight together (storing each row's tail word right after its load made the next row's loads wait on it).
// Same values in the same places: bit-identical to HOIST=false.
// ROWS: rows per warp (4 = mode 1/2; 2 = mode 3: twice the CTAs, each row's arithmetic unchanged, bit-identical).
template <bool FOLD, bool HOIST, int ROWS>
static __global__ void __launch_bounds__(P35_DOWN_WARPS * WARP_SIZE, 2)
p35_hc_down_q8_t1(
        const float * __restrict__ x, const float * __restrict__ wn,
        const char * __restrict__ wd, const int64_t sd,
        const char * __restrict__ wi, const int64_t si,
        const int R, const int n_rows, const int hc_dim,
        float * __restrict__ P, float * __restrict__ ssq,
        const int cnt_off, const int n_embd, const float eps, const float lo_scale, const float inj_scale,
        float * __restrict__ dst, const p35_post_fold pf) {
    constexpr int NG  = P35_CHUNK / 128;
    constexpr int RPB = P35_DOWN_WARPS * ROWS;
    constexpr int hc  = 4;
    __shared__ float4   xs[P35_CHUNK / 4];
    __shared__ uint32_t w1_s[P35_DOWN_WARPS][ROWS][NG][2];
    __shared__ float    rr[hc];
    __shared__ float    sq_s[4][WARP_SIZE];
    __shared__ float    part_s[hc][RPB];
    __shared__ int      last_s;

    const int c        = blockIdx.y;
    const int j0       = c * P35_CHUNK;
    const int warp     = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int n_chunks = gridDim.y;
    const int k_base   = blockIdx.x * RPB + warp * ROWS;
    const int blk_c    = j0 / QK8_0;
    const int blk_in_g = lane >> 3;

    // weight loads first (independent of the activations)
    uint32_t w0[ROWS][NG];
    uint32_t w1r[ROWS][NG];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const int k = k_base + q;
        if (k < n_rows) {
            const char * row = k < R ? wd + (int64_t) k * sd : wi + (int64_t) (k - R) * si;
            const block_q8_0 * rp = (const block_q8_0 *) row + blk_c;
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const uint32_t * p32 = (const uint32_t *) (rp + g * 4);
                w0[q][g] = __ldg(p32 + lane);
                if (lane < 2) {
                    if constexpr (HOIST) {
                        w1r[q][g] = __ldg(p32 + 32 + lane);
                    } else {
                        w1_s[warp][q][g][lane] = __ldg(p32 + 32 + lane);
                    }
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                w0[q][g] = 0u;
                if (lane < 2) {
                    if constexpr (HOIST) {
                        w1r[q][g] = 0u;
                    } else {
                        w1_s[warp][q][g][lane] = 0u;
                    }
                }
            }
        }
    }
    if constexpr (HOIST) {
        if (lane < 2) {
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    w1_s[warp][q][g][lane] = w1r[q][g];
                }
            }
        }
    }

    // staging: warp w handles the base loop's iteration it = w (e = w*32 + lane)
    const int s_c  = j0 / n_embd;
    const int i0_c = j0 - s_c * n_embd;
    if (warp < 4) {
        const int e = warp * WARP_SIZE + lane;
        float4 xv;
        if constexpr (FOLD) {
            xv = p35_post_val4(pf, s_c, i0_c + 4 * e, j0 + 4 * e);
            if (blockIdx.x == 0) {
                *((float4 *) (pf.h + j0) + e) = xv;
            }
        } else {
            xv = *((const float4 *) (x + j0) + e);
        }
        const float4 gv = *((const float4 *) (wn + j0) + e);
        xs[e] = make_float4(xv.x * gv.x, xv.y * gv.y, xv.z * gv.z, xv.w * gv.w);
        sq_s[warp][lane] = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    __syncthreads();
    if (warp == 0) {
        float s = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            s += sq_s[it][lane];
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            ssq[(int64_t) blockIdx.x * n_chunks + c] = s;
        }
    }

    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = 0.0f;
    }
    const int d_src = blk_in_g == 0 ? 0 : (blk_in_g == 1 ? 8 : (blk_in_g == 2 ? 17 : 25));
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        float4 wf[ROWS];
        float  wd_sc[ROWS];
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            uint32_t wq_val;
            const uint32_t ww = w0[q][g];
            const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, ww, 1);
            const uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, ww, 2);
            const uint32_t dw = __shfl_sync(0xFFFFFFFFu, ww, d_src);
            const uint16_t dh = (blk_in_g & 1) ? (uint16_t) (dw >> 16) : (uint16_t) (dw & 0xFFFFu);
            if (blk_in_g == 0) {
                wq_val = __byte_perm(ww, p1, 0x5432);
            } else if (blk_in_g == 1) {
                wq_val = p1;
            } else if (blk_in_g == 2) {
                wq_val = __byte_perm(p1, p2, 0x5432);
            } else {
                wq_val = lane < 30 ? p2 : w1_s[warp][q][g][lane - 30];
            }
            wf[q]    = p35_q8_unpack4_raw(wq_val);
            wd_sc[q] = __half2float(__ushort_as_half(dh));
        }
        const float4 xv = xs[g * WARP_SIZE + lane];
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            float p = wf[q].x * xv.x;
            p = fmaf(wf[q].y, xv.y, p);
            p = fmaf(wf[q].z, xv.z, p);
            p = fmaf(wf[q].w, xv.w, p);
            acc[q] = fmaf(wd_sc[q], p, acc[q]);
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = warp_reduce_sum(acc[q]);
    }
    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const int k = k_base + q;
            if (k < n_rows) {
                P[(int64_t) c * n_rows + k] = acc[q];
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&p35_down_arrive[cnt_off + blockIdx.x], 1u);
        last_s = prev == (unsigned int) (n_chunks - 1);
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    const int cps = n_embd / P35_CHUNK;   // 4 for n_embd 2048 (asserted by the launcher)
    const float * ssq_rb = ssq + (int64_t) blockIdx.x * n_chunks;
    if (threadIdx.x < hc) {
        const int s = threadIdx.x;
        float sq = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq += __ldcg(ssq_rb + s * cps + cc);
        }
        const float rv = rsqrtf(sq / n_embd + eps);
        rr[s] = rv;
        if (blockIdx.x == 0) {
            dst[n_rows + s] = rv;
        }
    }
    if (threadIdx.x < hc * RPB) {
        const int o = threadIdx.x % RPB;
        const int s = threadIdx.x / RPB;
        const int k = blockIdx.x * RPB + o;
        float part = 0.0f;
        if (k < n_rows) {
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                part += __ldcg(P + (int64_t) (s * cps + cc) * n_rows + k);
            }
        }
        part_s[s][o] = part;
    }
    __syncthreads();
    if (threadIdx.x < RPB) {
        const int o = threadIdx.x;
        const int k = blockIdx.x * RPB + o;
        if (k < n_rows) {
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < hc; ++s) {
                v += rr[s] * part_s[s][o];
            }
            if (k < R) {
                const float a = p35_opaque(lo_scale * v);
                dst[k] = a / (1.0f + expf(-a));
            } else {
                const float b = p35_opaque(inj_scale * v);
                dst[k] = 2.0f * (1.0f / (1.0f + expf(-b)));
            }
        }
    }
    if (threadIdx.x == 0) {
        p35_down_arrive[cnt_off + blockIdx.x] = 0u;
    }
}

bool ggml_cuda_p35_hc_down_q8(cudaStream_t stream, bool fold, const float * x, const float * wn,
        const char * wd, int64_t sd, const char * wi, int64_t si, int R, int n_rows, int hc_dim,
        float * P, float * ssq, int cnt_off, int n_embd, float eps, float lo_scale, float inj_scale,
        float * dst, const p35_post_fold & pf) {
    const int n_rb = ggml_cuda_p35_hc_down_n_rb(n_rows);   // the caller sizes ssq for this many row blocks
    const bool aligned4 = ((uintptr_t) wd) % 4 == 0 && sd % 4 == 0 && (wi == nullptr || (((uintptr_t) wi) % 4 == 0 && si % 4 == 0));
    if (n_embd != 4 * P35_CHUNK || hc_dim != 4 * n_embd || cnt_off < 0 || n_rb > P35_CNT_RB ||
            cnt_off + n_rb > P35_CNT_SLOTS * P35_CNT_RB || !aligned4) {
        return false;
    }
    const dim3 grid(n_rb, hc_dim / P35_CHUNK, 1);
    const bool hoist = p35_hc_down_mode() == 2;
    const int  rows  = p35_hc_down_rows();
#define P35_DOWN_LAUNCH(FO, HO) p35_hc_down_q8_t1<FO, HO, P35_DOWN_ROWS><<<grid, P35_DOWN_WARPS * WARP_SIZE, 0, stream>>>(x, wn, wd, sd, wi, si, \
        R, n_rows, hc_dim, P, ssq, cnt_off, n_embd, eps, lo_scale, inj_scale, dst, pf)
#define P35_DOWN_LAUNCH_R2(FO) p35_hc_down_q8_t1<FO, false, 2><<<grid, P35_DOWN_WARPS * WARP_SIZE, 0, stream>>>(x, wn, wd, sd, wi, si, \
        R, n_rows, hc_dim, P, ssq, cnt_off, n_embd, eps, lo_scale, inj_scale, dst, pf)
    if (rows == 2) {
        if (fold) { P35_DOWN_LAUNCH_R2(true); } else { P35_DOWN_LAUNCH_R2(false); }
    } else if (fold) {
        if (hoist) { P35_DOWN_LAUNCH(true, true); } else { P35_DOWN_LAUNCH(true, false); }
    } else {
        if (hoist) { P35_DOWN_LAUNCH(false, true); } else { P35_DOWN_LAUNCH(false, false); }
    }
#undef P35_DOWN_LAUNCH
#undef P35_DOWN_LAUNCH_R2
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[P35-HCDOWN] engaged: decode hc down Q8_0 exact, 4-warp staging + 128-thread finish (fold=%d, n_rows=%d, hoist=%d, rows=%d)\n",
            fold ? 1 : 0, n_rows, hoist ? 1 : 0, rows);
    }
    return true;
}
