// [Q4P-HC] Ampere fused hyper-connection kernels for Q8_0 down/inject + Q6_K up (GGML_CUDA_Q4P_HC=1).
//
// Two kernels per HC mix read for T = 1..8 tokens (n_embd % 512 == 0, hc == 4):
//   1. q4p_down_partial_q8: split-K (512-col chunks) over Q8_0 W_down and W_inject with optional folded
//      identity-comb hc_post (h = fmaf(blk, post, res), bit-identical to dsv4_hc_post_f32<false>).
//      Single-pass staging computes x*w_norm and chunk sum-of-squares in one read of x (or hc_post inputs),
//      overlapped with coalesced 32-bit Q8_0 weight loads (4-byte aligned fast path with 2-byte fallback).
//      The last CTA of each row block finishes silu(lo_scale*v) and 2*sigmoid(inj_scale*v) in place.
//   2. q4p_up_gate_q6k: one warp per embedding column i (8 warps/CTA, 8 lanes per stream) over Q6_K W_up,
//      preloading block 0 via 4-byte aligned 32-bit loads before staging f32 activations into shared memory,
//      exact 6-bit dequantization in FP32, sigmoid gate, stream mean, and optional fused q8_1 output
//      (plain or IQ4_XS-swizzled) for downstream shared-quantize cache consumers.

#include "hc-q4p.cuh"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>

static_assert(sizeof(block_q8_0) == 34, "hc-q4p: unexpected block_q8_0 size");
static_assert(sizeof(block_q6_K) == 210, "hc-q4p: unexpected block_q6_K size");
static_assert(QK8_0 == 32 && QK8_1 == 32 && QK_K == 256, "hc-q4p: unexpected quant block size");

static constexpr int Q4P_CHUNK      = 512;
static constexpr int Q4P_DOWN_WARPS = 8;
static constexpr int Q4P_DOWN_ROWS  = 4;
static constexpr int Q4P_UP_WARPS   = 8;
static constexpr int Q4P_UP_MAX_R   = 1024;
static constexpr int Q4P_MAX_T      = 8;
static constexpr int Q4P_CNT_SLOTS  = 16;
static constexpr int Q4P_CNT_RB     = 64;   // max row blocks: n_rows <= 64*32 = 2048
static constexpr int Q4P_UP_CNT     = 256;  // max q8_1 blocks: n_embd <= 8192

static __device__ unsigned int q4p_down_arrive[Q4P_CNT_SLOTS * Q4P_CNT_RB];
static __device__ unsigned int q4p_up_arrive[Q4P_CNT_SLOTS * Q4P_UP_CNT];

bool ggml_cuda_q4p_hc_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_Q4P_HC");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static bool q4p_fused_finish_enabled() {
    static const bool fuse = [] {
        const char * e = getenv("GGML_CUDA_HC_FUSED_FINISH");
        return e == nullptr || atoi(e) != 0;
    }();
    return fuse;
}

static int q4p_down_cnt_slot(const ggml_backend_cuda_context & ctx) {
    if (!q4p_fused_finish_enabled()) {
        return -1;
    }
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < Q4P_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

static int q4p_up_cnt_slot(const ggml_backend_cuda_context & ctx) {
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < Q4P_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

// Folded identity-comb hc_post inputs: h = __fmaf_rn(blk, post, res) (matches dsv4_hc_post_f32<false> bit-for-bit).
struct q4p_post_fold {
    const float * blk;
    const float * post;
    const float * res;
    float *       h;
    int64_t       sb1;
    int64_t       sp0;
    int64_t       sp1;
};

static __device__ __forceinline__ float4 q4p_post_val4(
        const q4p_post_fold & pf, const int t, const int s, const int i0, const int j, const int hc_dim) {
    const float4 bv = *(const float4 *) (pf.blk + (int64_t) t * pf.sb1 + i0);
    const float  pv = pf.post[s * pf.sp0 + t * pf.sp1];
    const float4 rv = *(const float4 *) (pf.res + (int64_t) t * hc_dim + j);
    return make_float4(
        __fmaf_rn(bv.x, pv, rv.x),
        __fmaf_rn(bv.y, pv, rv.y),
        __fmaf_rn(bv.z, pv, rv.z),
        __fmaf_rn(bv.w, pv, rv.w));
}

// 2-byte aligned load for block_q8_0::qs when row pointer or stride is only 2-byte aligned.
static __device__ __forceinline__ uint32_t q4p_load_u32_b2(const void * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

// Exact int8x4 -> f32x4 via 2^23 mantissa trick (exact for all int8 values in [-128, 127]), scaled by d.
static __device__ __forceinline__ float4 q4p_q8_unpack4(const uint32_t v, const float d) {
    const uint32_t u = v ^ 0x80808080u;
    const float f0 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), -8388736.0f);
    const float f1 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), -8388736.0f);
    const float f2 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), -8388736.0f);
    const float f3 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), -8388736.0f);
    return make_float4(d * f0, d * f1, d * f2, d * f3);
}

// Split-K Q8_0 hyper-connection down + inject kernel with optional folded hc_post and fused finish.
// Grid: (ceil(n_rows/32), hc_dim/512), Block: 256 (8 warps, 4 rows/warp).
template <int T, bool FOLD, bool ALIGNED4>
static __global__ void __launch_bounds__(Q4P_DOWN_WARPS * WARP_SIZE, 2)
q4p_down_partial_q8(
        const float * __restrict__ x, const float * __restrict__ wn,
        const char * __restrict__ wd, const int64_t sd,
        const char * __restrict__ wi, const int64_t si,
        const int R, const int n_rows, const int hc_dim,
        float * __restrict__ P, float * __restrict__ ssq,
        const int cnt_off, const int n_embd, const float eps, const float lo_scale, const float inj_scale,
        float * __restrict__ dst, const q4p_post_fold pf) {
    constexpr int NG = Q4P_CHUNK / 128; // 4 groups of 4 block_q8_0 (136 B each)
    __shared__ float4   xs[T][Q4P_CHUNK / 4];
    __shared__ uint32_t w1_s[Q4P_DOWN_WARPS][Q4P_DOWN_ROWS][NG][2];
    __shared__ float    rr[4][T];
    __shared__ int      last_s;

    const int c           = blockIdx.y;
    const int j0          = c * Q4P_CHUNK;
    const int warp        = threadIdx.x / WARP_SIZE;
    const int lane        = threadIdx.x % WARP_SIZE;
    const int n_chunks    = gridDim.y;
    const bool fuse_finish = cnt_off >= 0;

    const int k_base   = blockIdx.x * (Q4P_DOWN_WARPS * Q4P_DOWN_ROWS) + warp * Q4P_DOWN_ROWS;
    const int blk_c    = j0 / QK8_0;
    const int blk_in_g = lane >> 3;

    // Issue all Q8_0 weight loads before staging activations so DRAM latency overlaps staging + ssq.
    uint32_t w0[Q4P_DOWN_ROWS][NG];
    uint32_t wd_pk[Q4P_DOWN_ROWS][NG / 2];
    (void) w1_s;
    (void) wd_pk;
    if constexpr (ALIGNED4) {
#pragma unroll
        for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
            const int k = k_base + q;
            if (k < n_rows) {
                const char * row = k < R ? wd + (int64_t) k * sd : wi + (int64_t) (k - R) * si;
                const block_q8_0 * rp = (const block_q8_0 *) row + blk_c;
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const uint32_t * p32 = (const uint32_t *) (rp + g * 4);
                    w0[q][g] = __ldg(p32 + lane);
                    if (lane < 2) {
                        w1_s[warp][q][g][lane] = __ldg(p32 + 32 + lane);
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    w0[q][g] = 0u;
                    if (lane < 2) {
                        w1_s[warp][q][g][lane] = 0u;
                    }
                }
            }
        }
    } else {
        const int q_off = (lane & 7) * 4;
#pragma unroll
        for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
            const int k = k_base + q;
            if (k < n_rows) {
                const char * row = k < R ? wd + (int64_t) k * sd : wi + (int64_t) (k - R) * si;
                const block_q8_0 * rp = (const block_q8_0 *) row + blk_c;
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const block_q8_0 * bp = rp + g * 4 + blk_in_g;
                    const uint16_t dh = __half_as_ushort(bp->d);
                    if ((g & 1) == 0) {
                        wd_pk[q][g >> 1] = (uint32_t) dh;
                    } else {
                        wd_pk[q][g >> 1] |= ((uint32_t) dh) << 16;
                    }
                    w0[q][g] = q4p_load_u32_b2(bp->qs + q_off);
                }
            } else {
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    w0[q][g] = 0u;
                }
#pragma unroll
                for (int p = 0; p < NG / 2; ++p) {
                    wd_pk[q][p] = 0u;
                }
            }
        }
    }

    // Single-pass staging of x*w_norm into SMEM + chunk sum-of-squares (one warp per token for T <= 8).
    const int s_c  = j0 / n_embd;
    const int i0_c = j0 - s_c * n_embd;
    if (warp < T) {
        const int t = warp;
        float s = 0.0f;
#pragma unroll
        for (int it = 0; it < Q4P_CHUNK / 4 / WARP_SIZE; ++it) {
            const int e = it * WARP_SIZE + lane;
            float4 xv;
            if constexpr (FOLD) {
                xv = q4p_post_val4(pf, t, s_c, i0_c + 4 * e, j0 + 4 * e, hc_dim);
                if (blockIdx.x == 0) {
                    *((float4 *) (pf.h + (int64_t) t * hc_dim + j0) + e) = xv;
                }
            } else {
                xv = *((const float4 *) (x + (int64_t) t * hc_dim + j0) + e);
            }
            const float4 gv = *((const float4 *) (wn + j0) + e);
            xs[t][e] = make_float4(xv.x * gv.x, xv.y * gv.y, xv.z * gv.z, xv.w * gv.w);
            s += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        if (fuse_finish || blockIdx.x == 0) {
            s = warp_reduce_sum(s);
            if (lane == 0) {
                ssq[((int64_t) blockIdx.x * n_chunks + c) * T + t] = s;
            }
        }
    }

    __syncthreads();

    float acc[Q4P_DOWN_ROWS][T];
#pragma unroll
    for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[q][t] = 0.0f;
        }
    }

    const int d_src = blk_in_g == 0 ? 0 : (blk_in_g == 1 ? 8 : (blk_in_g == 2 ? 17 : 25));
    (void) d_src;

#pragma unroll
    for (int g = 0; g < NG; ++g) {
        float4 wf[Q4P_DOWN_ROWS];
#pragma unroll
        for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
            if constexpr (ALIGNED4) {
                const uint32_t ww = w0[q][g];
                const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, ww, 1);
                const uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, ww, 2);
                const uint32_t dw = __shfl_sync(0xFFFFFFFFu, ww, d_src);
                const uint16_t dh = (blk_in_g & 1) ? (uint16_t) (dw >> 16) : (uint16_t) (dw & 0xFFFFu);
                uint32_t wq_val;
                if (blk_in_g == 0) {
                    wq_val = __byte_perm(ww, p1, 0x5432);
                } else if (blk_in_g == 1) {
                    wq_val = p1;
                } else if (blk_in_g == 2) {
                    wq_val = __byte_perm(p1, p2, 0x5432);
                } else {
                    wq_val = lane < 30 ? p2 : w1_s[warp][q][g][lane - 30];
                }
                wf[q] = q4p_q8_unpack4(wq_val, __half2float(__ushort_as_half(dh)));
            } else {
                const uint16_t dh = (uint16_t) (wd_pk[q][g >> 1] >> (16 * (g & 1)));
                wf[q] = q4p_q8_unpack4(w0[q][g], __half2float(__ushort_as_half(dh)));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = xs[t][g * WARP_SIZE + lane];
#pragma unroll
            for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
                acc[q][t] += wf[q].x * xv.x + wf[q].y * xv.y + wf[q].z * xv.z + wf[q].w * xv.w;
            }
        }
    }

#pragma unroll
    for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[q][t] = warp_reduce_sum(acc[q][t]);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < Q4P_DOWN_ROWS; ++q) {
            const int k = k_base + q;
            if (k < n_rows) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    P[((int64_t) c * n_rows + k) * T + t] = acc[q][t];
                }
            }
        }
    }

    if (!fuse_finish) {
        return;
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&q4p_down_arrive[cnt_off + blockIdx.x], 1u);
        last_s = prev == (unsigned int) (n_chunks - 1);
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    constexpr int hc = 4;
    const int cps = n_embd / Q4P_CHUNK;
    const float * ssq_rb = ssq + (int64_t) blockIdx.x * n_chunks * T;
    if (threadIdx.x < hc * T) {
        const int s = threadIdx.x / T;
        const int t = threadIdx.x % T;
        float sq = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq += __ldcg(ssq_rb + (s * cps + cc) * T + t);
        }
        const float rv = rsqrtf(sq / n_embd + eps);
        rr[s][t] = rv;
        if (blockIdx.x == 0) {
            dst[n_rows * T + t * hc + s] = rv;
        }
    }
    __syncthreads();

    for (int base = 0; base < (Q4P_DOWN_WARPS * Q4P_DOWN_ROWS) * T; base += blockDim.x) {
        const int o = base + threadIdx.x;
        const int k = blockIdx.x * (Q4P_DOWN_WARPS * Q4P_DOWN_ROWS) + o / T;
        const int t = o % T;
        if (o >= (Q4P_DOWN_WARPS * Q4P_DOWN_ROWS) * T || k >= n_rows) {
            continue;
        }
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) {
            float part = 0.0f;
#pragma unroll 8
            for (int cc = 0; cc < cps; ++cc) {
                part += __ldcg(P + ((int64_t) (s * cps + cc) * n_rows + k) * T + t);
            }
            v += rr[s][t] * part;
        }
        if (k < R) {
            const float a = lo_scale * v;
            dst[t * R + k] = a / (1.0f + expf(-a));
        } else {
            dst[R * T + t * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
        }
    }

    if (threadIdx.x == 0) {
        q4p_down_arrive[cnt_off + blockIdx.x] = 0u;
    }
}

static __global__ void q4p_down_finish(
        const float * __restrict__ P, const float * __restrict__ ssq,
        const int T, const int R, const int hc_inj, const int hc, const int n_embd,
        const float eps, const float lo_scale, const float inj_scale,
        float * __restrict__ dst) {
    const int n_rows = R + hc_inj;
    const int cps    = n_embd / Q4P_CHUNK;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= (n_rows + hc) * T) {
        return;
    }

    if (idx >= n_rows * T) {
        const int u = idx - n_rows * T;
        const int t = u / hc;
        const int s = u % hc;
        float sq = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq += ssq[(s * cps + cc) * T + t];
        }
        dst[n_rows * T + t * hc + s] = rsqrtf(sq / n_embd + eps);
        return;
    }

    const int k = idx / T;
    const int t = idx % T;
    float v = 0.0f;
    for (int s = 0; s < hc; ++s) {
        float sq   = 0.0f;
        float part = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            const int c = s * cps + cc;
            sq   += ssq[c * T + t];
            part += P[((int64_t) c * n_rows + k) * T + t];
        }
        v += rsqrtf(sq / n_embd + eps) * part;
    }

    if (k < R) {
        const float a = lo_scale * v;
        dst[t * R + k] = a / (1.0f + expf(-a));
    } else {
        dst[R * T + t * hc_inj + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
    }
}

// Raw 210-byte block_q6_K payload distributed across 8 lanes (l8 = 0..7) before alignment fixup.
struct q4p_q6k_raw {
    uint32_t w0, w1, w2, w3, w4, w5, w6;
    uint16_t edge;
};

static __device__ __forceinline__ q4p_q6k_raw q4p_q6k_issue_load(
        const block_q6_K * bp, const int l8, const bool aligned4) {
    q4p_q6k_raw r;
    const char * base = (const char *) bp;
    if (aligned4) {
        const uint32_t * p32 = (const uint32_t *) base;
        r.w0   = __ldg(p32 +  0 + l8);                   // ql[0..31]
        r.w1   = __ldg(p32 +  8 + l8);                   // ql[32..63]
        r.w2   = __ldg(p32 + 16 + l8);                   // ql[64..95]
        r.w3   = __ldg(p32 + 24 + l8);                   // ql[96..127]
        r.w4   = __ldg(p32 + 32 + l8);                   // qh[0..31]
        r.w5   = __ldg(p32 + 40 + l8);                   // qh[32..63]
        r.w6   = l8 < 4 ? __ldg(p32 + 48 + l8) : 0u;     // scales[0..15]
        r.edge = l8 == 0 ? __ldg((const uint16_t *) (base + 208)) : 0u; // d
    } else {
        const uint32_t * p32 = (const uint32_t *) (base + 2);
        r.edge = l8 == 0 ? __ldg((const uint16_t *) base) : 0u; // ql[0..1]
        r.w0   = __ldg(p32 +  0 + l8);                   // bytes 2..33
        r.w1   = __ldg(p32 +  8 + l8);                   // bytes 34..65
        r.w2   = __ldg(p32 + 16 + l8);                   // bytes 66..97
        r.w3   = __ldg(p32 + 24 + l8);                   // bytes 98..129
        r.w4   = __ldg(p32 + 32 + l8);                   // bytes 130..161
        r.w5   = __ldg(p32 + 40 + l8);                   // bytes 162..193
        r.w6   = l8 < 4 ? __ldg(p32 + 48 + l8) : 0u;     // bytes 194..209
    }
    return r;
}

template <int T>
static __device__ __forceinline__ void q4p_q6k_acc4(
        const uint32_t u, const float ds, const float * __restrict__ act_s,
        const int R, const int k_off, float (&g)[T]) {
    // Each byte of u is an unsigned 6-bit code in [0, 63]; subtracting 2^23 + 32 recovers exact (float)(u6 - 32).
    const float w0 = ds * __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), -8388640.0f);
    const float w1 = ds * __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), -8388640.0f);
    const float w2 = ds * __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), -8388640.0f);
    const float w3 = ds * __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), -8388640.0f);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 a = *(const float4 *) (act_s + t * R + k_off);
        g[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w;
    }
}

template <int T>
static __device__ __forceinline__ void q4p_q6k_half(
        const uint32_t ql_lo, const uint32_t ql_hi, const uint32_t qh,
        const uint32_t sc_lo, const uint32_t sc_hi, const float d,
        const int l8, const float * __restrict__ act_s, const int R, const int k_base,
        float (&g)[T]) {
    const int is = l8 >> 2;
    const int k4 = k_base + 4 * l8;

    const uint32_t u1 =  (ql_lo       & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
    const int8_t   s0 = (int8_t) (sc_lo >> (8 * (is + 0)));
    q4p_q6k_acc4<T>(u1, d * (float) s0, act_s, R, k4 +  0, g);

    const uint32_t u2 =  (ql_hi       & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
    const int8_t   s2 = (int8_t) (sc_lo >> (8 * (is + 2)));
    q4p_q6k_acc4<T>(u2, d * (float) s2, act_s, R, k4 + 32, g);

    const uint32_t u3 = ((ql_lo >> 4) & 0x0F0F0F0Fu) |  (qh & 0x30303030u);
    const int8_t   s4 = (int8_t) (sc_hi >> (8 * (is + 0)));
    q4p_q6k_acc4<T>(u3, d * (float) s4, act_s, R, k4 + 64, g);

    const uint32_t u4 = ((ql_hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
    const int8_t   s6 = (int8_t) (sc_hi >> (8 * (is + 2)));
    q4p_q6k_acc4<T>(u4, d * (float) s6, act_s, R, k4 + 96, g);
}

template <int T>
static __device__ __forceinline__ void q4p_q6k_dot_block(
        const q4p_q6k_raw & r, const bool aligned4, const int l8,
        const float * __restrict__ act_s, const int R, const int blk_idx,
        float (&g)[T]) {
    const int k0 = blk_idx * QK_K;

    if (aligned4) {
        const uint16_t dh = (uint16_t) __shfl_sync(0xFFFFFFFFu, (uint32_t) r.edge, 0, 8);
        const float d = __half2float(__ushort_as_half(dh));

        const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, r.w6, 0, 8);
        const uint32_t sc_w1 = __shfl_sync(0xFFFFFFFFu, r.w6, 1, 8);
        q4p_q6k_half<T>(r.w0, r.w1, r.w4, sc_w0, sc_w1, d, l8, act_s, R, k0 + 0, g);

        const uint32_t sc_w2 = __shfl_sync(0xFFFFFFFFu, r.w6, 2, 8);
        const uint32_t sc_w3 = __shfl_sync(0xFFFFFFFFu, r.w6, 3, 8);
        q4p_q6k_half<T>(r.w2, r.w3, r.w5, sc_w2, sc_w3, d, l8, act_s, R, k0 + 128, g);
    } else {
        auto realign = [&](uint32_t cur, uint32_t edge_prev) -> uint32_t {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, cur, 1, 8);
            if (l8 == 0) {
                up = edge_prev;
            }
            return __byte_perm(up, cur, 0x5432);
        };
        const uint32_t g3 = __shfl_sync(0xFFFFFFFFu, r.w6, 3, 8);
        const float d = __half2float(__ushort_as_half((uint16_t) (g3 >> 16)));

        const uint32_t ql_lo0 = realign(r.w0, ((uint32_t) r.edge) << 16);
        const uint32_t ql_hi0 = realign(r.w1, __shfl_sync(0xFFFFFFFFu, r.w0, 7, 8));
        const uint32_t qh0    = realign(r.w4, __shfl_sync(0xFFFFFFFFu, r.w3, 7, 8));
        const uint32_t g0     = __shfl_sync(0xFFFFFFFFu, r.w6, 0, 8);
        const uint32_t g1     = __shfl_sync(0xFFFFFFFFu, r.w6, 1, 8);
        const uint32_t sc_w0  = __byte_perm(__shfl_sync(0xFFFFFFFFu, r.w5, 7, 8), g0, 0x5432);
        const uint32_t sc_w1  = __byte_perm(g0, g1, 0x5432);
        q4p_q6k_half<T>(ql_lo0, ql_hi0, qh0, sc_w0, sc_w1, d, l8, act_s, R, k0 + 0, g);

        const uint32_t ql_lo1 = realign(r.w2, __shfl_sync(0xFFFFFFFFu, r.w1, 7, 8));
        const uint32_t ql_hi1 = realign(r.w3, __shfl_sync(0xFFFFFFFFu, r.w2, 7, 8));
        const uint32_t qh1    = realign(r.w5, __shfl_sync(0xFFFFFFFFu, r.w4, 7, 8));
        const uint32_t g2     = __shfl_sync(0xFFFFFFFFu, r.w6, 2, 8);
        const uint32_t sc_w2  = __byte_perm(g1, g2, 0x5432);
        const uint32_t sc_w3  = __byte_perm(g2, g3, 0x5432);
        q4p_q6k_half<T>(ql_lo1, ql_hi1, qh1, sc_w2, sc_w3, d, l8, act_s, R, k0 + 128, g);
    }
}

// Same per-block quantization expressions as quantize_row_q8_1_cuda (bit-identical bytes).
template <bool swizzle_iq4>
static __device__ __forceinline__ void q4p_up_q8_block(const float xi, block_q8_1 * y, const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    if constexpr (swizzle_iq4) {
        y->qs[2 * (iqs % 16) + iqs / 16] = q;
    } else {
        y->qs[iqs] = q;
    }
    const float sum = warp_reduce_sum<QK8_1>((float) q);

    if (iqs > 0) {
        return;
    }
    y->ds = make_half2(d, d * sum);
}

// Q6_K hyper-connection up + sigmoid gate + stream mean (+ optional fused q8_1 output).
// Grid: (n_embd / 8), Block: 256 (8 warps/CTA, 1 warp per embedding column, 8 lanes per stream).
template <int T, int Q = 0>
static __global__ void __launch_bounds__(Q4P_UP_WARPS * WARP_SIZE, 3)
q4p_up_gate_q6k(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ act, const float * __restrict__ r,
        const char * __restrict__ wu, const int64_t su,
        const int n_embd, const int R, const float out_scale,
        float * __restrict__ dst, block_q8_1 * __restrict__ q8 = nullptr, const int cnt_off = 0) {
    extern __shared__ float act_s[]; // [T][R]
    constexpr int hc = 4;
    __shared__ float r_s[Q4P_MAX_T * hc];

    const int warp  = threadIdx.x / WARP_SIZE;
    const int lane  = threadIdx.x % WARP_SIZE;
    const int i     = blockIdx.x * Q4P_UP_WARPS + warp;
    const bool live = i < n_embd;

    const int s  = lane / 8;
    const int l8 = lane % 8;
    const int j  = s * n_embd + (live ? i : 0);

    const block_q6_K * rp = (const block_q6_K *) (wu + (int64_t) j * su);
    // n_embd % 512 == 0 and su % 2 == 0 guarantee (s * n_embd * su) % 4 == 0, so aligned4 is warp-uniform.
    const bool aligned4_0 = (((uintptr_t) rp) & 3u) == 0u;
    const int  n_blk      = R / QK_K;

    // Preload block 0 (the entire row for R == 256) before staging act_s into shared memory.
    q4p_q6k_raw raw0 = {};
    if (live) {
        raw0 = q4p_q6k_issue_load(rp, l8, aligned4_0);
    }

    for (int idx = threadIdx.x; idx < T * R / 4; idx += blockDim.x) {
        ((float4 *) act_s)[idx] = ((const float4 *) act)[idx];
    }
    if (threadIdx.x < T * hc) {
        r_s[threadIdx.x] = r[threadIdx.x];
    }
    __syncthreads();

    if (!live) {
        return;
    }

    float g[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g[t] = 0.0f;
    }

    q4p_q6k_dot_block<T>(raw0, aligned4_0, l8, act_s, R, 0, g);

#pragma unroll 1
    for (int b = 1; b < n_blk; ++b) {
        const block_q6_K * bp = rp + b;
        const bool aligned4_b = (((uintptr_t) bp) & 3u) == 0u;
        const q4p_q6k_raw raw = q4p_q6k_issue_load(bp, l8, aligned4_b);
        q4p_q6k_dot_block<T>(raw, aligned4_b, l8, act_s, R, b, g);
    }

    const float wnj = wn[j];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float gt = g[t];
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 4);
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 2);
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 1);
        const float xnv = (x[(int64_t) t * hc * n_embd + j] * r_s[t * hc + s]) * wnj;
        float v = xnv * (1.0f / (1.0f + expf(-gt)));
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (lane == t) {
            dst[(int64_t) t * n_embd + i] = out_scale * v;
        }
    }

    if constexpr (Q != 0) {
        static_assert(32 % Q4P_UP_WARPS == 0, "two or more CTAs per q8 block");
        constexpr unsigned int n_cta = 32 / Q4P_UP_WARPS;
        __shared__ unsigned int last_s;
        const int blk = blockIdx.x * Q4P_UP_WARPS / 32;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int * cnt = q4p_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = old == n_cta - 1;
            if (old == n_cta - 1) {
                cnt[blk] = 0u;
            }
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            for (int t = warp; t < T; t += Q4P_UP_WARPS) {
                const float xi = __ldcg(dst + (int64_t) t * n_embd + blk * 32 + lane);
                q4p_up_q8_block<Q == 2>(xi, q8 + (int64_t) t * (n_embd / QK8_1) + blk, lane);
            }
        }
    }
}

static void q4p_log_down_once(int T, int n_embd, int R, int hc_inj, bool folded, bool aligned4) {
    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P-HC] dsv4_hc_down Q8_0 active (T=%d, n_embd=%d, R=%d, inject=%d, folded=%d, aligned4=%d)\n",
                T, n_embd, R, hc_inj != 0 ? 1 : 0, folded ? 1 : 0, aligned4 ? 1 : 0);
    }
}

static void q4p_log_up_once(int T, int n_embd, int R, bool q8_out) {
    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P-HC] dsv4_hc_up Q6_K active (T=%d, n_embd=%d, R=%d, q8_out=%d)\n",
                T, n_embd, R, q8_out ? 1 : 0);
    }
}

bool ggml_cuda_q4p_hc_up_q6k_supported(const ggml_tensor * op) {
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * wn   = op->src[1];
    const ggml_tensor * down = op->src[2];
    const ggml_tensor * wu   = op->src[3];
    if (x == nullptr || wn == nullptr || down == nullptr || wu == nullptr) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && wn->type == GGML_TYPE_F32 && down->type == GGML_TYPE_F32 &&
        op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(wn) && ggml_is_contiguous(down) && ggml_is_contiguous(op) &&
        x->view_offs % 16 == 0 && wn->view_offs % 16 == 0 && down->view_offs % 16 == 0 &&
        ((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0 && ((uintptr_t) down->data) % 16 == 0 &&
        x->ne[1] == 4 && x->ne[2] >= 1 && x->ne[2] <= Q4P_MAX_T && x->ne[3] == 1 &&
        x->ne[0] % Q4P_CHUNK == 0 &&
        wu->type == GGML_TYPE_Q6_K && wu->nb[0] == sizeof(block_q6_K) &&
        wu->ne[0] >= QK_K && wu->ne[0] <= Q4P_UP_MAX_R && wu->ne[0] % QK_K == 0 &&
        wu->ne[1] == 4 * x->ne[0] && wu->ne[2] == 1 && wu->ne[3] == 1 &&
        wu->nb[1] % 2 == 0 && wu->view_offs % 2 == 0 && ((uintptr_t) wu->data) % 2 == 0;
}

bool ggml_cuda_q4p_hc_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int64_t n_embd = dst->src[0]->ne[0];
    return n_embd % QK8_1 == 0 && n_embd / QK8_1 <= Q4P_UP_CNT && q4p_up_cnt_slot(ctx) >= 0 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_nelements(dst) == n_embd * dst->src[0]->ne[2];
}

template <int T>
static void q4p_down_q8_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wi = dst->src[3];

    const float   eps       = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);
    const float   lo_scale  = ggml_get_op_params_f32(dst, 2);
    const float   inj_scale = ggml_get_op_params_f32(dst, 3);

    const int n_embd = (int) x->ne[0];
    const int hc     = (int) x->ne[1];
    const int hc_dim = hc * n_embd;
    const int R      = (int) wd->ne[1];
    const int n_rows = R + hc_inj;

    GGML_ASSERT(hc == 4);
    GGML_ASSERT(((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0);
    GGML_ASSERT(wd->type == GGML_TYPE_Q8_0 && ((uintptr_t) wd->data) % 2 == 0 && wd->nb[1] % 2 == 0);
    GGML_ASSERT(wi == nullptr || (wi->type == GGML_TYPE_Q8_0 && ((uintptr_t) wi->data) % 2 == 0 && wi->nb[1] % 2 == 0));

    q4p_post_fold pf = {};
    if (hpost != nullptr) {
        pf.blk  = (const float *) hpost->src[0]->data;
        pf.res  = (const float *) hpost->src[1]->data;
        pf.post = (const float *) hpost->src[2]->data;
        pf.h    = (float *) hpost->data;
        pf.sb1  = hpost->src[0]->nb[1] / sizeof(float);
        pf.sp0  = hpost->src[2]->nb[0] / sizeof(float);
        pf.sp1  = hpost->src[2]->nb[1] / sizeof(float);
        GGML_ASSERT(pf.h == x->data);
    }

    const bool aligned4 = (((uintptr_t) wd->data) % 4 == 0) && (wd->nb[1] % 4 == 0) &&
        (wi == nullptr || ((((uintptr_t) wi->data) % 4 == 0) && (wi->nb[1] % 4 == 0)));

    const int n_chunks = hc_dim / Q4P_CHUNK;
    const int n_rb     = (n_rows + Q4P_DOWN_WARPS * Q4P_DOWN_ROWS - 1) / (Q4P_DOWN_WARPS * Q4P_DOWN_ROWS);
    const int slot     = n_rb <= Q4P_CNT_RB ? q4p_down_cnt_slot(ctx) : -1;
    const int cnt_off  = slot >= 0 ? slot * Q4P_CNT_RB : -1;

    q4p_log_down_once(T, n_embd, R, hc_inj, hpost != nullptr, aligned4);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> P(ctx.pool(), (size_t) n_chunks * n_rows * T);
    ggml_cuda_pool_alloc<float> ssq(ctx.pool(), (size_t) (cnt_off >= 0 ? n_rb : 1) * n_chunks * T);
    const dim3 grid(n_rb, n_chunks, 1);

    auto launch = [&](auto fold, auto aligned) {
        constexpr bool F = decltype(fold)::value;
        constexpr bool A = decltype(aligned)::value;
        q4p_down_partial_q8<T, F, A><<<grid, Q4P_DOWN_WARPS * WARP_SIZE, 0, stream>>>(
            (const float *) x->data, (const float *) wn->data,
            (const char *) wd->data, wd->nb[1],
            wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
            R, n_rows, hc_dim, P.get(), ssq.get(),
            cnt_off, n_embd, eps, lo_scale, inj_scale, (float *) dst->data, pf);
    };
    if (hpost != nullptr) {
        if (aligned4) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (aligned4) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (cnt_off < 0) {
        const int n_out = (n_rows + hc) * T;
        q4p_down_finish<<<(n_out + 255) / 256, 256, 0, stream>>>(
            P.get(), ssq.get(), T, R, hc_inj, hc, n_embd, eps, lo_scale, inj_scale, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int T>
static void q4p_up_q6k_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * wn   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * wu   = dst->src[3];

    const float   out_scale = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);

    const int n_embd = (int) x->ne[0];
    const int R      = (int) wu->ne[0];

    const float * act = (const float *) down->data;
    const float * r   = act + (int64_t) (R + hc_inj) * T;

    GGML_ASSERT(((uintptr_t) act) % 16 == 0);
    GGML_ASSERT(wu->type == GGML_TYPE_Q6_K && ((uintptr_t) wu->data) % 2 == 0 && wu->nb[1] % 2 == 0);
    GGML_ASSERT(R >= QK_K && R <= Q4P_UP_MAX_R && R % QK_K == 0);

    const size_t smem = (size_t) R * T * sizeof(float);
    GGML_ASSERT(smem <= 48 * 1024);

    q4p_log_up_once(T, n_embd, R, q8 != nullptr);
    const dim3 grid((n_embd + Q4P_UP_WARPS - 1) / Q4P_UP_WARPS);
    const dim3 block(Q4P_UP_WARPS * WARP_SIZE);

    if (q8 == nullptr) {
        q4p_up_gate_q6k<T, 0><<<grid, block, smem, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, wu->nb[1], n_embd, R, out_scale, (float *) dst->data, nullptr, 0);
    } else {
        const int slot = q4p_up_cnt_slot(ctx);
        GGML_ASSERT(slot >= 0 && n_embd % QK8_1 == 0 && n_embd / QK8_1 <= Q4P_UP_CNT);
        auto kernel = swizzle ? q4p_up_gate_q6k<T, 2> : q4p_up_gate_q6k<T, 1>;
        kernel<<<grid, block, smem, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, wu->nb[1], n_embd, R, out_scale, (float *) dst->data,
            (block_q8_1 *) q8, slot * Q4P_UP_CNT);
    }
    CUDA_CHECK(cudaGetLastError());
}

#define Q4P_HC_DISPATCH(fn, T_, ...)                                     \
    switch (T_) {                                                        \
        case 1: fn<1>(__VA_ARGS__); break;                               \
        case 2: fn<2>(__VA_ARGS__); break;                               \
        case 3: fn<3>(__VA_ARGS__); break;                               \
        case 4: fn<4>(__VA_ARGS__); break;                               \
        case 5: fn<5>(__VA_ARGS__); break;                               \
        case 6: fn<6>(__VA_ARGS__); break;                               \
        case 7: fn<7>(__VA_ARGS__); break;                               \
        case 8: fn<8>(__VA_ARGS__); break;                               \
        default: GGML_ABORT("q4p hc fused: unsupported token count");    \
    }

void ggml_cuda_q4p_hc_down_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    Q4P_HC_DISPATCH(q4p_down_q8_launch, (int) dst->src[0]->ne[2], ctx, dst, hpost);
}

void ggml_cuda_q4p_hc_up_q6k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    Q4P_HC_DISPATCH(q4p_up_q6k_launch, (int) dst->src[0]->ne[2], ctx, dst, q8, swizzle);
}
