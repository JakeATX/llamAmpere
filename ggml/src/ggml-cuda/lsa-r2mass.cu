// GGML_OP_LSA_R2_MASS (fork, opt-in LLAMA_LSA_R2_FUSED; see ggml.h).
// Single-pass K-read tensor-core scorer (Ampere m16n8k16 f16 MMA with split-f16 Q for fp32 accuracy):
//   1. Per 64-cell chunk and KV head: compact active cells, run 16-cell MMA tiles in one K pass, compute
//      chunk (max, sum exp) in shared memory, emit fp16 relative weights p_ch = exp(l - m_ch) in [0, 1].
//   2. Per (q head, row): combine chunk partials in ascending chunk order -> lse and ch_scale = exp(m_ch - lse).
//   3. Per active (cell, row): sum p_ch * ch_scale across heads 0..H-1 in fixed order; -1e30 outside shortlist.
// Deterministic (no atomics, fixed reduction order).

#include "lsa-r2mass.cuh"
#include "lsa-r2sj.cuh"

#include <cfloat>
#include <cmath>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int LSA_R2M_CHUNK    = 64;
static constexpr int LSA_R2M_WARPS    = 4;
static constexpr int LSA_R2M_MAX_T    = 8;
static constexpr int LSA_R2M_MAX_COLS = 64;

static size_t lsa_r2m_smem_bytes(const ggml_type ktype, const int g, const int T) {
    const int n_cols      = g * T;
    const int n_pad       = ((n_cols + 7) / 8) * 8;
    const int bk          = (ktype == GGML_TYPE_Q8_0) ? 32 : 16;
    const int q_h2_stride = bk / 2 + 4; // 12 (bk=16) or 20 (bk=32) -> 0-way bank-conflict-free B reads
    const size_t head_b   = (size_t) LSA_R2M_CHUNK * sizeof(int) + (size_t) LSA_R2M_CHUNK * T * sizeof(float);
    const size_t q_b      = (size_t) 2 * n_pad * q_h2_stride * sizeof(uint32_t);
    const size_t logit_b  = (size_t) n_cols * LSA_R2M_CHUNK * sizeof(float);
    return head_b + (q_b > logit_b ? q_b : logit_b);
}

static __device__ __forceinline__ uint32_t lsa_r2m_h2_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ void lsa_r2m_split_f2(const float x, const float y, uint32_t & hi_u, uint32_t & lo_u) {
    const half2  hi = __floats2half2_rn(x, y);
    const float2 hf = __half22float2(hi);
    const half2  lo = __floats2half2_rn(x - hf.x, y - hf.y);
    hi_u = lsa_r2m_h2_u32(hi);
    lo_u = lsa_r2m_h2_u32(lo);
}

static __device__ __forceinline__ void lsa_r2m_mma_f16(
        float & d0, float & d1, float & d2, float & d3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type KTYPE, int MAX_NT>
static __global__ void __launch_bounds__(WARP_SIZE * LSA_R2M_WARPS, 2) k_lsa_r2m_score_tc(
        const char  * __restrict__ k,
        const float * __restrict__ q,
        const float * __restrict__ msk,
        float2      * __restrict__ part,
        half        * __restrict__ p_ch,
        const int64_t nb1,
        const size_t  hb,
        const int     n_kv,
        const int     n_chunk,
        const int     D,
        const int     H,
        const int     g,
        const int     T,
        const float   scale) {
    constexpr int BK          = (KTYPE == GGML_TYPE_Q8_0) ? 32 : 16;
    constexpr int Q_H2_STRIDE = BK / 2 + 4;

    const int lane   = threadIdx.x;
    const int w      = threadIdx.y;
    const int tid    = w * WARP_SIZE + lane;
    const int ch     = blockIdx.x;
    const int hk     = blockIdx.y;
    const int c0     = ch * LSA_R2M_CHUNK;
    const int nc     = min(LSA_R2M_CHUNK, n_kv - c0);
    const int n_cols = g * T;
    const int n_nt   = (n_cols + 7) / 8;
    const int n_pad  = n_nt * 8;

    extern __shared__ __align__(16) char smem[];
    int   * s_act   = (int *) smem;
    float * s_msk   = (float *) (smem + LSA_R2M_CHUNK * sizeof(int));
    char  * s_union = smem + LSA_R2M_CHUNK * sizeof(int) + (size_t) LSA_R2M_CHUNK * T * sizeof(float);
    int   * s_cnt   = (int *) s_union;

    // Step 1: compact shortlisted cells in this 64-cell chunk into s_act[0..n_act-1] in ascending order.
    bool act = false;
    if (w < 2) {
        const int i = w * WARP_SIZE + lane;
        if (i < nc) {
            for (int t = 0; t < T; ++t) {
                if (msk[(int64_t) t * n_kv + (c0 + i)] > -1e29f) {
                    act = true;
                    break;
                }
            }
        }
        const unsigned bm = __ballot_sync(0xffffffffu, act);
        if (lane == 0) {
            s_cnt[w] = __popc(bm);
        }
    }
    __syncthreads();

    const int cnt0  = s_cnt[0];
    const int n_act = cnt0 + s_cnt[1];
    if (n_act == 0) {
        for (int p = tid; p < n_cols; p += LSA_R2M_WARPS * WARP_SIZE) {
            const int r = p / T;
            const int t = p % T;
            const int h = hk * g + r;
            part[((int64_t) t * H + h) * n_chunk + ch] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    if (w < 2) {
        const unsigned bm = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int pos = (w == 1 ? cnt0 : 0) + __popc(bm & ((1u << lane) - 1u));
            s_act[pos] = w * WARP_SIZE + lane;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < n_act * T; idx += LSA_R2M_WARPS * WARP_SIZE) {
        const int a = idx / T;
        const int t = idx % T;
        s_msk[idx] = msk[(int64_t) t * n_kv + (c0 + s_act[a])];
    }

    // Step 2: single pass over K using f16 mma.m16n8k16 with split-f16 Q. Each warp owns 16 active cells.
    uint32_t * s_qhi = (uint32_t *) s_union;
    uint32_t * s_qlo = s_qhi + n_pad * Q_H2_STRIDE;

    const int  gid   = lane >> 2;
    const int  t4    = lane & 3;
    const int  a0    = w * 16 + gid;
    const int  a1    = a0 + 8;
    const bool v0    = a0 < n_act;
    const bool v1    = a1 < n_act;
    const char * krow0 = v0 ? (k + (int64_t) (c0 + s_act[a0]) * nb1 + (int64_t) hk * hb) : nullptr;
    const char * krow1 = v1 ? (k + (int64_t) (c0 + s_act[a1]) * nb1 + (int64_t) hk * hb) : nullptr;

    float acc[MAX_NT][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int d0 = 0; d0 < D; d0 += BK) {
        for (int idx = tid; idx < n_pad * (BK / 2); idx += LSA_R2M_WARPS * WARP_SIZE) {
            const int col = idx / (BK / 2);
            const int j2  = idx % (BK / 2);
            uint32_t hi = 0u, lo = 0u;
            if (col < n_cols) {
                const int r = col / T;
                const int t = col % T;
                const float * qp = q + ((int64_t) t * H + hk * g + r) * D + d0 + 2 * j2;
                lsa_r2m_split_f2(qp[0], qp[1], hi, lo);
            }
            s_qhi[col * Q_H2_STRIDE + j2] = hi;
            s_qlo[col * Q_H2_STRIDE + j2] = lo;
        }
        __syncthreads();

        if (w * 16 < n_act) {
            if constexpr (KTYPE == GGML_TYPE_F16) {
                const half2 * k0h = (const half2 *) krow0;
                const half2 * k1h = (const half2 *) krow1;
                const uint32_t m0 = v0 ? lsa_r2m_h2_u32(k0h[d0 / 2 + t4])     : 0u;
                const uint32_t m2 = v0 ? lsa_r2m_h2_u32(k0h[d0 / 2 + t4 + 4]) : 0u;
                const uint32_t m1 = v1 ? lsa_r2m_h2_u32(k1h[d0 / 2 + t4])     : 0u;
                const uint32_t m3 = v1 ? lsa_r2m_h2_u32(k1h[d0 / 2 + t4 + 4]) : 0u;
#pragma unroll
                for (int nt = 0; nt < MAX_NT; ++nt) {
                    if (nt < n_nt) {
                        const int qb = (nt * 8 + gid) * Q_H2_STRIDE + t4;
                        lsa_r2m_mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], m0, m1, m2, m3, s_qhi[qb], s_qhi[qb + 4]);
                        lsa_r2m_mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], m0, m1, m2, m3, s_qlo[qb], s_qlo[qb + 4]);
                    }
                }
            } else if constexpr (KTYPE == GGML_TYPE_F32) {
                uint32_t ah0 = 0u, ah1 = 0u, ah2 = 0u, ah3 = 0u;
                uint32_t al0 = 0u, al1 = 0u, al2 = 0u, al3 = 0u;
                if (v0) {
                    const float * f0 = (const float *) krow0 + d0;
                    lsa_r2m_split_f2(f0[2 * t4],     f0[2 * t4 + 1], ah0, al0);
                    lsa_r2m_split_f2(f0[2 * t4 + 8], f0[2 * t4 + 9], ah2, al2);
                }
                if (v1) {
                    const float * f1 = (const float *) krow1 + d0;
                    lsa_r2m_split_f2(f1[2 * t4],     f1[2 * t4 + 1], ah1, al1);
                    lsa_r2m_split_f2(f1[2 * t4 + 8], f1[2 * t4 + 9], ah3, al3);
                }
#pragma unroll
                for (int nt = 0; nt < MAX_NT; ++nt) {
                    if (nt < n_nt) {
                        const int qb = (nt * 8 + gid) * Q_H2_STRIDE + t4;
                        const uint32_t qh0 = s_qhi[qb], qh1 = s_qhi[qb + 4];
                        const uint32_t ql0 = s_qlo[qb], ql1 = s_qlo[qb + 4];
                        lsa_r2m_mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ah0, ah1, ah2, ah3, qh0, qh1);
                        lsa_r2m_mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ah0, ah1, ah2, ah3, ql0, ql1);
                        lsa_r2m_mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], al0, al1, al2, al3, qh0, qh1);
                    }
                }
            } else {
                // Q8_0: qs integers [-128..127] are exact in fp16; apply per-32 scale b->d after the 32-elem dot.
                const block_q8_0 * b0 = v0 ? ((const block_q8_0 *) krow0 + d0 / QK8_0) : nullptr;
                const block_q8_0 * b1 = v1 ? ((const block_q8_0 *) krow1 + d0 / QK8_0) : nullptr;
                const float ds0 = v0 ? __half2float(b0->d) : 0.0f;
                const float ds1 = v1 ? __half2float(b1->d) : 0.0f;
                const uint32_t m00 = v0 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b0->qs[2 * t4],      (float) b0->qs[2 * t4 + 1]))  : 0u;
                const uint32_t m02 = v0 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b0->qs[2 * t4 + 8],  (float) b0->qs[2 * t4 + 9]))  : 0u;
                const uint32_t m10 = v0 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b0->qs[2 * t4 + 16], (float) b0->qs[2 * t4 + 17])) : 0u;
                const uint32_t m12 = v0 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b0->qs[2 * t4 + 24], (float) b0->qs[2 * t4 + 25])) : 0u;
                const uint32_t m01 = v1 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b1->qs[2 * t4],      (float) b1->qs[2 * t4 + 1]))  : 0u;
                const uint32_t m03 = v1 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b1->qs[2 * t4 + 8],  (float) b1->qs[2 * t4 + 9]))  : 0u;
                const uint32_t m11 = v1 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b1->qs[2 * t4 + 16], (float) b1->qs[2 * t4 + 17])) : 0u;
                const uint32_t m13 = v1 ? lsa_r2m_h2_u32(__floats2half2_rn((float) b1->qs[2 * t4 + 24], (float) b1->qs[2 * t4 + 25])) : 0u;
#pragma unroll
                for (int nt = 0; nt < MAX_NT; ++nt) {
                    if (nt < n_nt) {
                        const int qb = (nt * 8 + gid) * Q_H2_STRIDE + t4;
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        lsa_r2m_mma_f16(p0, p1, p2, p3, m00, m01, m02, m03, s_qhi[qb],     s_qhi[qb + 4]);
                        lsa_r2m_mma_f16(p0, p1, p2, p3, m00, m01, m02, m03, s_qlo[qb],     s_qlo[qb + 4]);
                        lsa_r2m_mma_f16(p0, p1, p2, p3, m10, m11, m12, m13, s_qhi[qb + 8], s_qhi[qb + 12]);
                        lsa_r2m_mma_f16(p0, p1, p2, p3, m10, m11, m12, m13, s_qlo[qb + 8], s_qlo[qb + 12]);
                        acc[nt][0] = fmaf(ds0, p0, acc[nt][0]);
                        acc[nt][1] = fmaf(ds0, p1, acc[nt][1]);
                        acc[nt][2] = fmaf(ds1, p2, acc[nt][2]);
                        acc[nt][3] = fmaf(ds1, p3, acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Step 3: stage chunk logits in smem, reduce (m_ch, s_ch), and emit fp16 relative weights p_ch = exp(l - m_ch).
    float * s_logits = (float *) s_union;
    if (w * 16 < n_act) {
#pragma unroll
        for (int nt = 0; nt < MAX_NT; ++nt) {
            if (nt < n_nt) {
#pragma unroll
                for (int qi = 0; qi < 2; ++qi) {
                    const int col = nt * 8 + 2 * t4 + qi;
                    if (col < n_cols) {
                        const int t = col % T;
                        if (v0) {
                            const float mv0 = s_msk[a0 * T + t];
                            s_logits[col * LSA_R2M_CHUNK + a0] = (mv0 > -1e29f) ? (scale * acc[nt][qi] + mv0) : -INFINITY;
                        }
                        if (v1) {
                            const float mv1 = s_msk[a1 * T + t];
                            s_logits[col * LSA_R2M_CHUNK + a1] = (mv1 > -1e29f) ? (scale * acc[nt][qi + 2] + mv1) : -INFINITY;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int col = w; col < n_cols; col += LSA_R2M_WARPS) {
        const int r = col / T;
        const int t = col % T;
        const int h = hk * g + r;
        const int64_t th = (int64_t) t * H + h;
        const float l0 = (lane < n_act) ? s_logits[col * LSA_R2M_CHUNK + lane] : -INFINITY;
        const float l1 = (lane + WARP_SIZE < n_act) ? s_logits[col * LSA_R2M_CHUNK + lane + WARP_SIZE] : -INFINITY;
        float mx = fmaxf(l0, l1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, WARP_SIZE));
        }
        const float e0 = (mx == -INFINITY || l0 == -INFINITY) ? 0.0f : expf(l0 - mx);
        const float e1 = (mx == -INFINITY || l1 == -INFINITY) ? 0.0f : expf(l1 - mx);
        float s = e0 + e1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, o, WARP_SIZE);
        }
        if (lane == 0) {
            part[th * n_chunk + ch] = make_float2(mx, s);
        }
        half * ph = p_ch + th * n_kv + c0;
        if (lane < n_act) {
            ph[s_act[lane]] = __float2half_rn(e0);
        }
        if (lane + WARP_SIZE < n_act) {
            ph[s_act[lane + WARP_SIZE]] = __float2half_rn(e1);
        }
    }
}

// Pass 2: one warp per (t, h); reduces chunk partials in deterministic ascending order and writes ch_scale.
static __global__ void __launch_bounds__(WARP_SIZE * 4) k_lsa_r2m_lse(
        const float2 * __restrict__ part,
        float        * __restrict__ ch_scale,
        const int n_chunk,
        const int HT) {
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= HT) {
        return;
    }
    const float2 * pr = part + (int64_t) row * n_chunk;
    const int per = (n_chunk + WARP_SIZE - 1) / WARP_SIZE;
    const int c0  = lane * per;
    const int c1  = min(c0 + per, n_chunk);
    float mm = -INFINITY, ss = 0.0f;
    for (int ch = c0; ch < c1; ++ch) {
        const float2 x = pr[ch];
        if (x.x == -INFINITY) {
            continue;
        }
        const float mn = fmaxf(mm, x.x);
        ss = ss * expf(mm - mn) + x.y * expf(x.x - mn);
        mm = mn;
    }
    // Fixed binary-tree combine across lanes 0..31 in deterministic order.
#pragma unroll
    for (int o = 1; o < WARP_SIZE; o <<= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, mm, o, WARP_SIZE);
        const float os = __shfl_xor_sync(0xffffffffu, ss, o, WARP_SIZE);
        if (om != -INFINITY) {
            if (mm == -INFINITY) {
                mm = om;
                ss = os;
            } else {
                const float mn = fmaxf(mm, om);
                ss = ss * expf(mm - mn) + os * expf(om - mn);
                mm = mn;
            }
        }
    }
    float lse = (mm == -INFINITY) ? INFINITY : (mm + logf(ss));
    lse = __shfl_sync(0xffffffffu, lse, 0, WARP_SIZE);
    float * cr = ch_scale + (int64_t) row * n_chunk;
    for (int ch = lane; ch < n_chunk; ch += WARP_SIZE) {
        const float mx = pr[ch].x;
        cr[ch] = (mx == -INFINITY || lse == INFINITY) ? 0.0f : expf(mx - lse);
    }
}

// Pass 3: per (c, t), sum fp16 p_ch * ch_scale across heads 0..H-1 in fixed order; -1e30 outside shortlist.
static __global__ void __launch_bounds__(256) k_lsa_r2m_combine(
        const half  * __restrict__ p_ch,
        const float * __restrict__ ch_scale,
        const float * __restrict__ msk,
        float       * __restrict__ out,
        const int n_kv,
        const int n_chunk,
        const int chunk_sz,
        const int H,
        const float masked_val) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= n_kv) {
        return;
    }
    const int64_t idx = (int64_t) t * n_kv + c;
    if (msk[idx] <= -1e29f) {
        out[idx] = masked_val;
        return;
    }
    const int ch = c / chunk_sz;
    float acc = 0.0f;
    for (int h = 0; h < H; ++h) {
        const int64_t th = (int64_t) t * H + h;
        const float sc = ch_scale[th * n_chunk + ch];
        if (sc != 0.0f) {
            acc += __half2float(p_ch[th * n_kv + c]) * sc;
        }
    }
    out[idx] = acc;
}

void ggml_cuda_lsa_r2m_finish(
        ggml_backend_cuda_context & ctx,
        const float2 * part,
        const half   * p_ch,
        const float  * msk,
        float        * out,
        const int      n_kv,
        const int      n_chunk,
        const int      chunk_sz,
        const int      H,
        const int      T,
        const float    masked_val) {
    cudaStream_t stream = ctx.stream();
    const int HT = H * T;
    ggml_cuda_pool_alloc<float> ch_scale(ctx.pool(), (size_t) HT * n_chunk);
    k_lsa_r2m_lse<<<(HT + 3) / 4, dim3(WARP_SIZE, 4), 0, stream>>>(part, ch_scale.get(), n_chunk, HT);
    k_lsa_r2m_combine<<<dim3((n_kv + 255) / 256, T), 256, 0, stream>>>(
        p_ch, ch_scale.get(), msk, out, n_kv, n_chunk, chunk_sz, H, masked_val);
}

template <ggml_type KTYPE>
static void lsa_r2m_dispatch_nt(
        const char * k, const float * q, const float * msk, float2 * part, half * p_ch,
        int64_t nb1, size_t hb, int n_kv, int n_chunk, int D, int H, int H_kv, int g, int T, float scale,
        size_t smem, cudaStream_t stream) {
    const dim3 grid(n_chunk, H_kv);
    const dim3 block(WARP_SIZE, LSA_R2M_WARPS);
    const int n_nt = (g * T + 7) / 8;
    if (n_nt <= 1) {
        k_lsa_r2m_score_tc<KTYPE, 1><<<grid, block, smem, stream>>>(k, q, msk, part, p_ch, nb1, hb, n_kv, n_chunk, D, H, g, T, scale);
    } else if (n_nt <= 4) {
        k_lsa_r2m_score_tc<KTYPE, 4><<<grid, block, smem, stream>>>(k, q, msk, part, p_ch, nb1, hb, n_kv, n_chunk, D, H, g, T, scale);
    } else {
        k_lsa_r2m_score_tc<KTYPE, 8><<<grid, block, smem, stream>>>(k, q, msk, part, p_ch, nb1, hb, n_kv, n_chunk, D, H, g, T, scale);
    }
}

bool ggml_cuda_lsa_r2_mass_supported(const ggml_tensor * op, int device) {
    if (op->src[3] != nullptr) {
        return ggml_cuda_lsa_r2_sj_supported(op, device);
    }
    const ggml_tensor * k   = op->src[0];
    const ggml_tensor * q   = op->src[1];
    const ggml_tensor * msk = op->src[2];
    if (!k || !q || !msk) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || msk->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(q) || !ggml_is_contiguous(msk) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t H_kv = ggml_get_op_params_i32(op, 0);
    const int64_t D    = q->ne[0];
    const int64_t H    = q->ne[1];
    const int64_t T    = q->ne[2];
    if (H_kv <= 0 || H <= 0 || H % H_kv != 0 || T < 1 || T > LSA_R2M_MAX_T) {
        return false;
    }
    if (D < 16 || D % 16 != 0 || (k->type == GGML_TYPE_Q8_0 && D % QK8_0 != 0)) {
        return false;
    }
    if (k->ne[0] != D * H_kv || k->ne[1] != msk->ne[0] || k->ne[1] <= 0 || k->ne[1] > INT32_MAX) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 && k->nb[1] % 4 != 0) {
        return false;
    }
    const int g = (int) (H / H_kv);
    if (g * (int) T > LSA_R2M_MAX_COLS) {
        return false;
    }
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const size_t smem = lsa_r2m_smem_bytes(k->type, g, (int) T);
    return smem <= ggml_cuda_info().devices[device].smpb;
}

void ggml_cuda_lsa_r2_mass(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[3] != nullptr) {
        ggml_cuda_lsa_r2_sj(ctx, dst);
        return;
    }
    const ggml_tensor * k   = dst->src[0];
    const ggml_tensor * q   = dst->src[1];
    const ggml_tensor * msk = dst->src[2];
    const int   H_kv  = ggml_get_op_params_i32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);
    const int   D     = (int) q->ne[0];
    const int   H     = (int) q->ne[1];
    const int   T     = (int) q->ne[2];
    const int   n_kv  = (int) msk->ne[0];
    const int   g     = H / H_kv;
    const int   n_ch  = (n_kv + LSA_R2M_CHUNK - 1) / LSA_R2M_CHUNK;
    const size_t hb   = ggml_row_size(k->type, D);
    const size_t smem = lsa_r2m_smem_bytes(k->type, g, T);

    ggml_cuda_pool_alloc<float2> part(ctx.pool(), (size_t) H * T * n_ch);
    ggml_cuda_pool_alloc<half>   p_ch(ctx.pool(), (size_t) H * T * n_kv);
    cudaStream_t stream = ctx.stream();

    const char  * kp = (const char *) k->data;
    const float * qp = (const float *) q->data;
    const float * mp = (const float *) msk->data;
    if (k->type == GGML_TYPE_F16) {
        lsa_r2m_dispatch_nt<GGML_TYPE_F16>(kp, qp, mp, part.get(), p_ch.get(), k->nb[1], hb, n_kv, n_ch, D, H, H_kv, g, T, scale, smem, stream);
    } else if (k->type == GGML_TYPE_F32) {
        lsa_r2m_dispatch_nt<GGML_TYPE_F32>(kp, qp, mp, part.get(), p_ch.get(), k->nb[1], hb, n_kv, n_ch, D, H, H_kv, g, T, scale, smem, stream);
    } else {
        lsa_r2m_dispatch_nt<GGML_TYPE_Q8_0>(kp, qp, mp, part.get(), p_ch.get(), k->nb[1], hb, n_kv, n_ch, D, H, H_kv, g, T, scale, smem, stream);
    }
    const float masked_val = ggml_get_op_params_i32(dst, 5) != 0 ? 0.0f : -1e30f;
    ggml_cuda_lsa_r2m_finish(ctx, part.get(), p_ch.get(), mp, (float *) dst->data, n_kv, n_ch, LSA_R2M_CHUNK, H, T, masked_val);
}

#else

bool ggml_cuda_lsa_r2_mass_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_lsa_r2_mass(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_LSA_R2_MASS is not implemented on this backend");
}

void ggml_cuda_lsa_r2m_finish(
        ggml_backend_cuda_context &, const float2 *, const half *, const float *, float *, int, int, int, int, int, float) {
}

#endif
