// Clean-room Ampere (sm_80+) FP16 Tensor-Core Sparse-MQA prefill kernel (H=16, D=256, 1 K/V head).
//
// Directly gathers each query's top-K indices (no bitmask materialization, no multi-query union bloat),
// decodes F16 / Q8_0 ring/sink rows and SJ-KVaRN 4/4 sealed records into bank-conflict-free shared memory,
// and computes QK^T and PV using Ampere mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with online softmax.
//
// Toggle: GGML_CUDA_SMQA_PREFILL_TC (default ON on sm_80+; =0 reverts to scalar sparse-mqa.cu).

#include "smqa-prefill-tc.cuh"
#include "../ggml-sparse-mqa.h"
#include "mma.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_smqa_prefill_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#else // NVIDIA CUDA

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static constexpr int SMQA_TC_D          = 256;
static constexpr int SMQA_TC_H          = 16;
static constexpr int SMQA_TC_BK         = 32;  // gathered keys per loop iteration (8 per warp)
static constexpr int SMQA_TC_NW         = 4;   // 4 warps = 128 threads/CTA
static constexpr int SMQA_TC_QS_H2      = 132; // 264 halfs = 528 B/row (16-byte aligned, 0-way bank conflict)
static constexpr int SMQA_TC_PS_H2      = 20;  // 40 halfs  = 80 B/row  (16-byte aligned, 0-way bank conflict)

struct smqa_tc_params {
    const char * q;    size_t nbq1, nbq2, nbq3;
    const char * k;    size_t nbk1, nbk3;
    const char * v;    size_t nbv1, nbv3;
    const char * body;
    const char * idx;  size_t nbi1, nbi3;
    const char * desc; size_t nbd1;
    char       * dst;  size_t nbo1, nbo2, nbo3;
    float scale;
    int   T, topk, type_kv;
    int   desc_len;
    int   n_rec;
    int   k_rows;
    int64_t k_span, v_span;
    int   group;
    int   rec_bytes;
};

static bool smqa_prefill_tc_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_SMQA_PREFILL_TC");
        if (e == nullptr || e[0] == '\0') {
            return true;
        }
        return std::atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ bool smqa_tc_stream_ok(const smqa_tc_params & prm, const int32_t * dd) {
    const int64_t S = dd[GGML_SJKVARN_DESC_S], cap = dd[GGML_SJKVARN_DESC_CAP],
                  B = dd[GGML_SJKVARN_DESC_B], N   = dd[GGML_SJKVARN_DESC_N];
    if (S < 0 || cap < 0 || B < S || N < 0 || S + cap > prm.k_rows || N > B + cap) {
        return false;
    }
    if (S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) {
        if ((S + cap) * (int64_t) prm.nbk1 + S * SMQA_TC_D * 2 > prm.k_span ||
            (S + cap) * (int64_t) prm.nbv1 + S * SMQA_TC_D * 2 > prm.v_span) {
            return false;
        }
    }
    if (B > S) {
        if (prm.body == nullptr || dd[GGML_SJKVARN_DESC_G] != prm.group || dd[GGML_SJKVARN_DESC_D] != SMQA_TC_D ||
            (B - S) % prm.group != 0 || dd[GGML_SJKVARN_DESC_BODY_TYPE] != 0 ||
            dd[GGML_SJKVARN_DESC_RECBYTES] != prm.rec_bytes) {
            return false;
        }
        const int64_t n_groups = (B - S) / prm.group;
        if (dd[GGML_SJKVARN_DESC_TABLE] ? n_groups > (int64_t) prm.desc_len - GGML_SJKVARN_DESC_N_ENTRIES
                                        : n_groups > prm.n_rec) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1: causal filter + warp-accelerated bitonic sort of per-query picks (ascending).
// Eliminates all intra-warp __syncthreads() stages (j <= 16) via __shfl_xor_sync.
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(1024) smqa_tc_sort_kernel(
        const smqa_tc_params prm, int32_t * __restrict__ out, int32_t * __restrict__ counts, const int P) {
    extern __shared__ int32_t keys[];
    __shared__ int s_warp_cnt[32];
    __shared__ int ok_stream;

    const int t = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x, nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nth >> 5;

    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s * prm.nbd1);
    const int limit = (int) min((int64_t) dd[GGML_SJKVARN_DESC_N], (int64_t) dd[GGML_SJKVARN_DESC_QPOS0] + t + 1);
    const int32_t * pi = (const int32_t *) (prm.idx + (size_t) t * prm.nbi1 + (size_t) s * prm.nbi3);

    if (tid == 0) {
        ok_stream = smqa_tc_stream_ok(prm, dd);
    }
    __syncthreads();

    // Load and immediately complete all intra-warp bitonic stages kk = 2, 4, 8, 16, 32 in registers.
    const bool ok = ok_stream != 0;
    for (int base = warp * 32; base < P; base += nwarps * 32) {
        const int idx = base + lane;
        const int p = idx < prm.topk ? pi[idx] : -1;
        int val = (ok && p >= 0 && p < limit) ? p : INT_MAX;
        const int max_kk = min(P, 32);
        for (int kk = 2; kk <= max_kk; kk <<= 1) {
            const bool up = (idx & kk) == 0;
            for (int j = kk >> 1; j >= 1; j >>= 1) {
                const int other = __shfl_xor_sync(0xffffffffu, val, j);
                const bool lo = (lane & j) == 0;
                val = (up == lo) ? min(val, other) : max(val, other);
            }
        }
        keys[idx] = val;
    }
    __syncthreads();

    // Cross-warp stages kk = 64..P: shared memory for j >= 32, warp shuffles for j = 16..1.
    for (int kk = 64; kk <= P; kk <<= 1) {
        for (int j = kk >> 1; j >= 32; j >>= 1) {
            for (int i = tid; i < P; i += nth) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = keys[i], b = keys[ixj];
                    const bool up = (i & kk) == 0;
                    if ((a > b) == up) {
                        keys[i]   = b;
                        keys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
        for (int base = warp * 32; base < P; base += nwarps * 32) {
            const int idx = base + lane;
            int val = keys[idx];
            const bool up = (idx & kk) == 0;
#pragma unroll
            for (int j = 16; j >= 1; j >>= 1) {
                const int other = __shfl_xor_sync(0xffffffffu, val, j);
                const bool lo = (lane & j) == 0;
                val = (up == lo) ? min(val, other) : max(val, other);
            }
            keys[idx] = val;
        }
        __syncthreads();
    }

    int32_t * o = out + (size_t) (s * prm.T + t) * P;
    int local_cnt = 0;
    for (int i = tid; i < P; i += nth) {
        const int v = keys[i];
        o[i] = v;
        if (v != INT_MAX) {
            ++local_cnt;
        }
    }
    // Warp + block reduction for valid pick count (zero SMEM atomics).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, off);
    }
    if (lane == 0) {
        s_warp_cnt[warp] = local_cnt;
    }
    __syncthreads();
    if (warp == 0) {
        int tot = lane < nwarps ? s_warp_cnt[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) {
            counts[s * prm.T + t] = tot;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Row decoders: 8 channels per lane (channels 8*lane .. 8*lane+7), packed directly to 4 half2 values.
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void smqa_tc_ring_row8(
        const char * row, const int type, const int lane, half2 (&out)[4]) {
    if (type == GGML_TYPE_F16) {
        const int4 raw = *(const int4 *) (row + 16 * lane);
        const half2 * h = (const half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = h[i];
        }
    } else { // Q8_0: 34-byte blocks of 32 channels
        const char * blk = row + 34 * (lane >> 2);
        const float d = __half2float(*(const half *) blk);
        const int8_t * qs = (const int8_t *) (blk + 2 + 8 * (lane & 3));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = __floats2half2_rn(d * (float) qs[2 * i], d * (float) qs[2 * i + 1]);
        }
    }
}

static __device__ __forceinline__ void smqa_tc_body_row8(
        const char * rec, const int G, const int tk, const int lane, half2 (&kh)[4], half2 (&vh)[4]) {
    const int c = lane >> 1, h = lane & 1;
    const int strip = tk >> 4, tt = tk & 15;

    const int v_payload = SMQA_TC_D / 2 * G;
    const int k_scale   = v_payload + SMQA_TC_D / 2 * G;
    const int k_zero    = k_scale + 2 * SMQA_TC_D;
    const int k_tok     = k_zero  + 2 * SMQA_TC_D;
    const int v_ch      = k_tok   + 2 * G;
    const int v_scale   = v_ch    + 2 * SMQA_TC_D;
    const int v_zero    = v_scale + 2 * G;

    {
        const uint32_t * w = (const uint32_t *) (rec + 4 * ((size_t) (strip * (SMQA_TC_D / 16) + c) * 32 + 4 * (tt & 7)));
        const int l = (tt >> 3) + 2 * h;
        const float ktok = __half2float(*(const half *) (rec + k_tok + 2 * tk));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = w[j];
            const half2 sc = *(const half2 *) (rec + k_scale + 2 * (j * (SMQA_TC_D / 4) + 4 * c + 2 * h));
            const half2 zp = *(const half2 *) (rec + k_zero  + 2 * (j * (SMQA_TC_D / 4) + 4 * c + 2 * h));
            const float q0 = (float) ((wj >> (4 * l)) & 15u);
            const float q1 = (float) ((wj >> (4 * (l + 4))) & 15u);
            const float f0 = (q0 * __low2float(sc)  + __low2float(zp))  * ktok;
            const float f1 = (q1 * __high2float(sc) + __high2float(zp)) * ktok;
            kh[j] = __floats2half2_rn(f0, f1);
        }
    }
    {
        const uint32_t * w = (const uint32_t *) (rec + v_payload) + (strip * (SMQA_TC_D / 16) + c) * 32 + ((tt >> 1) & 3);
        const int nib = h + 2 * (tt >> 3) + 4 * (tt & 1);
        const float vs = __half2float(*(const half *) (rec + v_scale + 2 * tk));
        const float vz = __half2float(*(const half *) (rec + v_zero  + 2 * tk));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float q0  = (float) ((w[4 * (2 * i)]     >> (4 * nib)) & 15u);
            const float q1  = (float) ((w[4 * (2 * i + 1)] >> (4 * nib)) & 15u);
            const float ch0 = __half2float(*(const half *) (rec + v_ch + 2 * ((2 * i)     * (SMQA_TC_D / 8) + 2 * c + h)));
            const float ch1 = __half2float(*(const half *) (rec + v_ch + 2 * ((2 * i + 1) * (SMQA_TC_D / 8) + 2 * c + h)));
            vh[i] = __floats2half2_rn((q0 * vs + vz) * ch0, (q1 * vs + vz) * ch1);
        }
    }
}

static __device__ __forceinline__ bool smqa_tc_load_row(
        const smqa_tc_params & prm, const int32_t * dd, const int s, const int p, const int lane,
        half2 (&kh)[4], half2 (&vh)[4]) {
    const int S = dd[GGML_SJKVARN_DESC_S], cap = dd[GGML_SJKVARN_DESC_CAP], B = dd[GGML_SJKVARN_DESC_B];
    if (p >= S && p < B) {
        const int G  = dd[GGML_SJKVARN_DESC_G];
        const int g  = (p - S) / G;
        const int tk = (p - S) - g * G;
        const int rec_i = dd[GGML_SJKVARN_DESC_TABLE] ? dd[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if ((unsigned) rec_i >= (unsigned) prm.n_rec) {
            return false;
        }
        const char * rec = prm.body + (size_t) rec_i * (size_t) dd[GGML_SJKVARN_DESC_RECBYTES];
        smqa_tc_body_row8(rec, G, tk, lane, kh, vh);
        return true;
    }
    const bool f16_sink = p < S && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;
    const int  r = p < S ? p : S + (p - S) % cap;
    const char * kr = f16_sink ? prm.k + (size_t) (S + cap) * prm.nbk1 + (size_t) s * prm.nbk3 + (size_t) p * SMQA_TC_D * sizeof(half)
                               : prm.k + (size_t) r * prm.nbk1 + (size_t) s * prm.nbk3;
    const char * vr = f16_sink ? prm.v + (size_t) (S + cap) * prm.nbv1 + (size_t) s * prm.nbv3 + (size_t) p * SMQA_TC_D * sizeof(half)
                               : prm.v + (size_t) r * prm.nbv1 + (size_t) s * prm.nbv3;
    const int type = f16_sink ? GGML_TYPE_F16 : prm.type_kv;
    smqa_tc_ring_row8(kr, type, lane, kh);
    smqa_tc_ring_row8(vr, type, lane, vh);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2: Ampere FP16 Tensor-Core Sparse-MQA Prefill (1 CTA per query, 4 warps = 128 threads, BK = 32 keys/iter).
// Block dim: (32, 4, 1) so threadIdx.x == lane (required by ggml_cuda_mma::load_ldmatrix).
// Static SMEM: ~43.1 KiB -> 2 CTAs/SM on RTX 3090 (sm_86, 100 KiB SMEM/SM).
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(SMQA_TC_NW * 32, 2) smqa_tc_prefill_kernel(
        const smqa_tc_params prm, const int32_t * __restrict__ sorted, const int32_t * __restrict__ counts, const int P) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using namespace ggml_cuda_mma;

    const int t    = blockIdx.x;
    const int s    = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    __shared__ __align__(16) half2 Qs_h2[SMQA_TC_H][SMQA_TC_QS_H2];
    __shared__ __align__(16) half2 Ks_h2[SMQA_TC_BK][SMQA_TC_QS_H2];
    __shared__ __align__(16) half2 Vs_h2[SMQA_TC_BK][SMQA_TC_QS_H2];
    __shared__ __align__(16) half2 Ps_h2[SMQA_TC_H][SMQA_TC_PS_H2];
    __shared__ float S_wmax[SMQA_TC_H][SMQA_TC_NW];
    __shared__ float S_wsum[SMQA_TC_H][SMQA_TC_NW];
    __shared__ int   rv[SMQA_TC_BK];

    const int32_t * dd  = (const int32_t *) (prm.desc + (size_t) s * prm.nbd1);
    const int       cnt = counts[s * prm.T + t];
    const int32_t * pk  = sorted + (size_t) (s * prm.T + t) * P;

    // Load Q[16][256] (F32 -> FP16) into Qs_h2: each warp loads 4 heads, each lane loads 8 floats (2 x float4).
    {
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int h = warp * 4 + hi;
            const float4 * src = (const float4 *) (prm.q + (size_t) h * prm.nbq1 + (size_t) t * prm.nbq2 + (size_t) s * prm.nbq3);
            const float4 q0 = src[2 * lane + 0];
            const float4 q1 = src[2 * lane + 1];
            half2 qh[4];
            qh[0] = __floats2half2_rn(q0.x, q0.y);
            qh[1] = __floats2half2_rn(q0.z, q0.w);
            qh[2] = __floats2half2_rn(q1.x, q1.y);
            qh[3] = __floats2half2_rn(q1.z, q1.w);
            *(int4 *) &Qs_h2[h][4 * lane] = *(const int4 *) qh;
        }
    }

    // Persistent FP32 accumulators for O[16, 64] per warp (4 tiles of 16x16 = 32 FP32 regs/thread).
    tile<16, 16, float> O_acc[4];
    const int h0 = lane >> 2;       // 0..7
    const int h1 = h0 + 8;          // 8..15
    const int g_col = (lane & 3) * 2; // 0, 2, 4, 6 (key pair inside warp's 8-key slice)

    float m_run0 = -INFINITY, m_run1 = -INFINITY;
    float l_run0 = 0.0f,      l_run1 = 0.0f;

    const half2 zero_h2 = __floats2half2_rn(0.0f, 0.0f);

    for (int c0 = 0; c0 < cnt; c0 += SMQA_TC_BK) {
        // Step A: Decode 32 K & V rows (warp w decodes contiguous sorted slice 8*w .. 8*w+7 for L1 record reuse).
        const int r_base = warp * 8;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = r_base + it;
            const int i = c0 + r;
            bool valid = i < cnt && (i == 0 || pk[i] != pk[i - 1]);
            half2 kh[4], vh[4];
            if (valid) {
                valid = smqa_tc_load_row(prm, dd, s, pk[i], lane, kh, vh);
            }
            if (!valid) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kh[e] = zero_h2;
                    vh[e] = zero_h2;
                }
            }
            *(int4 *) &Ks_h2[r][4 * lane] = *(const int4 *) kh;
            *(int4 *) &Vs_h2[r][4 * lane] = *(const int4 *) vh;
            if (lane == 0) {
                rv[r] = valid ? 1 : 0;
            }
        }
        __syncthreads();

        // Step B: QK^T via Ampere FP16 MMA (warp w computes [16 heads, 8 keys] for keys r_base .. r_base+7).
        tile<16, 8, float> S_tile;
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 8) {
            tile<16, 8, half2> A_q;
            tile<8,  8, half2> B_k;
            load_ldmatrix(A_q, &Qs_h2[0][k0], SMQA_TC_QS_H2);
            load_ldmatrix(B_k, &Ks_h2[r_base][k0], SMQA_TC_QS_H2);
            mma(S_tile, A_q, B_k);
        }

        const bool v0 = rv[r_base + g_col + 0] != 0;
        const bool v1 = rv[r_base + g_col + 1] != 0;
        const float s00 = v0 ? S_tile.x[0] * prm.scale : -INFINITY;
        const float s01 = v1 ? S_tile.x[1] * prm.scale : -INFINITY;
        const float s10 = v0 ? S_tile.x[2] * prm.scale : -INFINITY;
        const float s11 = v1 ? S_tile.x[3] * prm.scale : -INFINITY;

        // Step C: Online softmax across 4 warps (32 keys) for all 16 heads in parallel.
        float mx0 = fmaxf(s00, s01);
        float mx1 = fmaxf(s10, s11);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if ((lane & 3) == 0) {
            S_wmax[h0][warp] = mx0;
            S_wmax[h1][warp] = mx1;
        }
        __syncthreads();

        const float tile_m0 = fmaxf(fmaxf(S_wmax[h0][0], S_wmax[h0][1]), fmaxf(S_wmax[h0][2], S_wmax[h0][3]));
        const float tile_m1 = fmaxf(fmaxf(S_wmax[h1][0], S_wmax[h1][1]), fmaxf(S_wmax[h1][2], S_wmax[h1][3]));
        const float m_new0  = fmaxf(m_run0, tile_m0);
        const float m_new1  = fmaxf(m_run1, tile_m1);
        const float alpha0  = (m_new0 == -INFINITY) ? 1.0f : (m_run0 == -INFINITY ? 0.0f : expf(m_run0 - m_new0));
        const float alpha1  = (m_new1 == -INFINITY) ? 1.0f : (m_run1 == -INFINITY ? 0.0f : expf(m_run1 - m_new1));

        const float p00 = (m_new0 == -INFINITY || s00 == -INFINITY) ? 0.0f : expf(s00 - m_new0);
        const float p01 = (m_new0 == -INFINITY || s01 == -INFINITY) ? 0.0f : expf(s01 - m_new0);
        const float p10 = (m_new1 == -INFINITY || s10 == -INFINITY) ? 0.0f : expf(s10 - m_new1);
        const float p11 = (m_new1 == -INFINITY || s11 == -INFINITY) ? 0.0f : expf(s11 - m_new1);

        Ps_h2[h0][warp * 4 + (lane & 3)] = __floats2half2_rn(p00, p01);
        Ps_h2[h1][warp * 4 + (lane & 3)] = __floats2half2_rn(p10, p11);

        float ls0 = p00 + p01;
        float ls1 = p10 + p11;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        if ((lane & 3) == 0) {
            S_wsum[h0][warp] = ls0;
            S_wsum[h1][warp] = ls1;
        }

        // Rescale O_acc in registers before the barrier (hides SMEM latency).
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            O_acc[dt].x[0] *= alpha0;
            O_acc[dt].x[1] *= alpha0;
            O_acc[dt].x[4] *= alpha0;
            O_acc[dt].x[5] *= alpha0;
            O_acc[dt].x[2] *= alpha1;
            O_acc[dt].x[3] *= alpha1;
            O_acc[dt].x[6] *= alpha1;
            O_acc[dt].x[7] *= alpha1;
        }
        __syncthreads();

        l_run0 = l_run0 * alpha0 + (S_wsum[h0][0] + S_wsum[h0][1] + S_wsum[h0][2] + S_wsum[h0][3]);
        l_run1 = l_run1 * alpha1 + (S_wsum[h1][0] + S_wsum[h1][1] + S_wsum[h1][2] + S_wsum[h1][3]);
        m_run0 = m_new0;
        m_run1 = m_new1;

        // Step D: PV via Ampere FP16 MMA (warp w owns D columns 64*w .. 64*w+63 = 4 tiles of 16x16).
#pragma unroll
        for (int bk = 0; bk < 2; ++bk) {
            tile<16, 8, half2> A_p;
            load_ldmatrix(A_p, &Ps_h2[0][bk * 8], SMQA_TC_PS_H2);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                tile<16, 8, half2> B_v;
                load_ldmatrix_trans(B_v, &Vs_h2[bk * 16][warp * 32 + dt * 8], SMQA_TC_QS_H2);
                mma(O_acc[dt], A_p, B_v);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize and write coalesced float2 pairs to dst[256, 16, T, ns].
    const float inv0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
    const float inv1 = (l_run1 > 0.0f) ? (1.0f / l_run1) : 0.0f;

    char * dst_h0 = prm.dst + (size_t) h0 * prm.nbo1 + (size_t) t * prm.nbo2 + (size_t) s * prm.nbo3;
    char * dst_h1 = prm.dst + (size_t) h1 * prm.nbo1 + (size_t) t * prm.nbo2 + (size_t) s * prm.nbo3;

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d_lo = warp * 64 + dt * 16 + g_col;
        const int d_hi = d_lo + 8;
        *(float2 *) (dst_h0 + (size_t) d_lo * sizeof(float)) = make_float2(O_acc[dt].x[0] * inv0, O_acc[dt].x[1] * inv0);
        *(float2 *) (dst_h1 + (size_t) d_lo * sizeof(float)) = make_float2(O_acc[dt].x[2] * inv1, O_acc[dt].x[3] * inv1);
        *(float2 *) (dst_h0 + (size_t) d_hi * sizeof(float)) = make_float2(O_acc[dt].x[4] * inv0, O_acc[dt].x[5] * inv0);
        *(float2 *) (dst_h1 + (size_t) d_hi * sizeof(float)) = make_float2(O_acc[dt].x[6] * inv1, O_acc[dt].x[7] * inv1);
    }
#else
    GGML_UNUSED_VARS(prm, sorted, counts, P);
    NO_DEVICE_CODE;
#endif
}

} // namespace

bool ggml_cuda_smqa_prefill_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!smqa_prefill_tc_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }

    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * idx  = dst->src[3];
    const ggml_tensor * desc = dst->src[4];
    const ggml_tensor * body = dst->src[5];

    const int T    = (int) q->ne[2];
    const int ns   = (int) q->ne[3];
    const int topk = (int) idx->ne[0];

    // Prefill path only (T > 8); decode/draft stays on split-K scalar kernel in sparse-mqa.cu.
    if (T <= 8) {
        return false;
    }
    if ((((uintptr_t) dst->data | dst->nb[1] | dst->nb[2] | dst->nb[3]) & 7u) != 0u) {
        return false;
    }

    smqa_tc_params prm;
    prm.q         = (const char *) q->data;    prm.nbq1 = q->nb[1]; prm.nbq2 = q->nb[2]; prm.nbq3 = q->nb[3];
    prm.k         = (const char *) k->data;    prm.nbk1 = k->nb[1]; prm.nbk3 = k->nb[3];
    prm.v         = (const char *) v->data;    prm.nbv1 = v->nb[1]; prm.nbv3 = v->nb[3];
    prm.body      = body ? (const char *) body->data : nullptr;
    prm.idx       = (const char *) idx->data;  prm.nbi1 = idx->nb[1]; prm.nbi3 = idx->nb[3];
    prm.desc      = (const char *) desc->data; prm.nbd1 = desc->nb[1];
    prm.dst       = (char *) dst->data;        prm.nbo1 = dst->nb[1]; prm.nbo2 = dst->nb[2]; prm.nbo3 = dst->nb[3];
    std::memcpy(&prm.scale, (const float *) dst->op_params + 0, sizeof(float));
    prm.T         = T;
    prm.topk      = topk;
    prm.type_kv   = k->type;
    prm.desc_len  = (int) desc->ne[0];
    prm.k_rows    = (int) k->ne[1];
    prm.k_span    = (int64_t) (k->ne[1] - 1) * (int64_t) k->nb[1] + (int64_t) ggml_row_size(k->type, SMQA_TC_D);
    prm.v_span    = (int64_t) (v->ne[1] - 1) * (int64_t) v->nb[1] + (int64_t) ggml_row_size(v->type, SMQA_TC_D);
    prm.group     = body ? dst->op_params[4] : 0;
    prm.rec_bytes = body ? (int) ggml_sj_kvarn_rec_bytes(SMQA_TC_D, prm.group, 4, 4) : 0;
    prm.n_rec     = body ? (int) std::min<int64_t>(INT_MAX, (int64_t) ggml_nbytes(body) / prm.rec_bytes) : 0;

    cudaStream_t stream = ctx.stream();

    int P = 32;
    while (P < topk) {
        P <<= 1;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[SMQA-PREFILL-TC] Ampere FP16-TC sparse-MQA prefill engaged (T=%d, ns=%d, topk=%d, kv=%s, sj_body=%d)\n",
                T, ns, topk, ggml_type_name(k->type), body != nullptr ? 1 : 0);
    }

    ggml_cuda_pool_alloc<int32_t> sorted(ctx.pool(), (size_t) ns * T * P);
    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), (size_t) ns * T);

    {
        // Round thread count up to multiple of 32 (required by warp-shuffle stages).
        const int nth = std::min(1024, std::max(32, (P / 2) & ~31));
        smqa_tc_sort_kernel<<<dim3(T, ns), nth, (size_t) P * sizeof(int32_t), stream>>>(
                prm, sorted.get(), counts.get(), P);
        CUDA_CHECK(cudaGetLastError());
    }

    smqa_tc_prefill_kernel<<<dim3(T, ns, 1), dim3(32, SMQA_TC_NW, 1), 0, stream>>>(
            prm, sorted.get(), counts.get(), P);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // NVIDIA CUDA
