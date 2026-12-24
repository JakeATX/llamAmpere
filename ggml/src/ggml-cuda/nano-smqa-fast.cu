// Fast bit-exact Ampere (sm_80+) kernels for GGML_OP_SPARSE_MQA (Mistral 5 Nano).
// Lever 1: GGML_CUDA_NANO_SMQA_MERGE=1 (default OFF)
//   Replaces the (T, ns) merge grid with (16, T, ns) so all 16 query heads run in parallel across SMs,
//   stages m[nsplit]/l[nsplit]/w[nsplit] once in warp 0 (1 __syncthreads(), 1 expf per split instead of 256),
//   and preserves exact j = 0..nsplit-1 FP32 accumulation order (0-ULP bit-identical to stock smqa_merge_kernel).

#include "nano-smqa-fast.cuh"
#include "../ggml-sparse-mqa.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int NANO_SMQA_D          = 256;
constexpr int NANO_SMQA_H          = 16;
constexpr int NANO_SMQA_CH         = 8;
constexpr int NANO_SMQA_THREADS    = 256;
constexpr int NANO_SMQA_QSTRIDE    = 260;
constexpr int NANO_SMQA_KSTRIDE    = 260;
constexpr int NANO_SMQA_PART       = NANO_SMQA_H * NANO_SMQA_D + 2 * NANO_SMQA_H;
constexpr int NANO_SMQA_MAX_NSPLIT = 32;

static bool nano_smqa_parse_env_on(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; val[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = val[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 ||
        std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return false;
    }
    if (std::strcmp(lo, "on") == 0 || std::strcmp(lo, "true") == 0 || std::strcmp(lo, "yes") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(val, &end, 10);
    return end != val && *end == '\0' && v != 0;
}

static bool nano_smqa_merge_enabled() {
    static const bool on = nano_smqa_parse_env_on(std::getenv("GGML_CUDA_NANO_SMQA_MERGE"));
    return on;
}

static bool nano_smqa_sort_enabled() {
    static const bool on = nano_smqa_parse_env_on(std::getenv("GGML_CUDA_NANO_SMQA_SORT"));
    return on;
}

static bool nano_smqa_attn_enabled() {
    static const bool on = nano_smqa_parse_env_on(std::getenv("GGML_CUDA_NANO_SMQA_ATTN"));
    return on;
}

static std::atomic<bool>     g_nano_smqa_merge_logged{false};
static std::atomic<bool>     g_nano_smqa_sort_logged{false};
static std::atomic<bool>     g_nano_smqa_attn_logged{false};
static std::atomic<bool>     g_nano_smqa_atexit_reg{false};
static std::atomic<uint64_t> g_nano_smqa_merge_runs{0};
static std::atomic<uint64_t> g_nano_smqa_sort_runs{0};
static std::atomic<uint64_t> g_nano_smqa_attn_runs{0};
static std::atomic<uint64_t> g_nano_smqa_attn_nsplit1_runs{0};
static std::atomic<uint64_t> g_nano_smqa_attn_split_runs{0};

static void nano_smqa_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t n_merge = g_nano_smqa_merge_runs.load(std::memory_order_relaxed);
    const uint64_t n_sort  = g_nano_smqa_sort_runs.load(std::memory_order_relaxed);
    const uint64_t n_attn  = g_nano_smqa_attn_runs.load(std::memory_order_relaxed);
    if (n_merge > 0) {
        std::fprintf(stderr, "[NANO-SMQA-MERGE] runs=%llu\n", (unsigned long long) n_merge);
    }
    if (n_sort > 0) {
        std::fprintf(stderr, "[NANO-SMQA-SORT] runs=%llu\n", (unsigned long long) n_sort);
    }
    if (n_attn > 0) {
        std::fprintf(stderr, "[NANO-SMQA-ATTN] runs=%llu (nsplit1=%llu split=%llu)\n",
            (unsigned long long) n_attn,
            (unsigned long long) g_nano_smqa_attn_nsplit1_runs.load(std::memory_order_relaxed),
            (unsigned long long) g_nano_smqa_attn_split_runs.load(std::memory_order_relaxed));
    }
    if (n_merge > 0 || n_sort > 0 || n_attn > 0) {
        std::fflush(stderr);
    }
}

static void nano_smqa_register_atexit() {
    if (!g_nano_smqa_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nano_smqa_log_stats);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ bool nano_smqa_stream_ok(
        const ggml_cuda_nano_smqa_params & prm,
        const int32_t * dd) {
    const int64_t S   = dd[GGML_SJKVARN_DESC_S];
    const int64_t cap = dd[GGML_SJKVARN_DESC_CAP];
    const int64_t B   = dd[GGML_SJKVARN_DESC_B];
    const int64_t N   = dd[GGML_SJKVARN_DESC_N];
    if (S < 0 || cap < 0 || B < S || N < 0 || S + cap > prm.k_rows || N > B + cap) {
        return false;
    }
    if (S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) {
        if ((S + cap) * (int64_t) prm.nbk1 + S * NANO_SMQA_D * 2 > prm.k_span ||
            (S + cap) * (int64_t) prm.nbv1 + S * NANO_SMQA_D * 2 > prm.v_span) {
            return false;
        }
    }
    if (B > S) {
        if (prm.body == nullptr || dd[GGML_SJKVARN_DESC_G] != prm.group || dd[GGML_SJKVARN_DESC_D] != NANO_SMQA_D ||
            (B - S) % prm.group != 0 || dd[GGML_SJKVARN_DESC_BODY_TYPE] != 0 || dd[GGML_SJKVARN_DESC_RECBYTES] != prm.rec_bytes) {
            return false;
        }
        const int64_t n_groups = (B - S) / prm.group;
        if (dd[GGML_SJKVARN_DESC_TABLE] ? n_groups > (int64_t) prm.desc_len - GGML_SJKVARN_DESC_N_ENTRIES : n_groups > prm.n_rec) {
            return false;
        }
    }
    return true;
}

// Fast causal filter + ascending sort for one query's picks.
// Fast path: 1 hardware __syncthreads_and verifies already-sorted keys (100% of calls after k_topk_hist12_finalize)
// and skips all 66 bitonic barriers. Unsorted fallback uses warp-shuffle register bitonic for all j <= 16.
// Valid count is computed via the unique sorted boundary with zero atomicAdd.
static __global__ void __launch_bounds__(1024) k_nano_smqa_sort(
        const ggml_cuda_nano_smqa_params prm,
        int32_t * __restrict__ out,
        int32_t * __restrict__ counts,
        const int P) {
    extern __shared__ int32_t keys[];
    __shared__ int ok_stream;

    const int t    = (int) blockIdx.x;
    const int s    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int nth  = (int) blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s * prm.nbd1);
    const int limit = (int) min((int64_t) dd[GGML_SJKVARN_DESC_N], (int64_t) dd[GGML_SJKVARN_DESC_QPOS0] + t + 1);
    const int32_t * pi = (const int32_t *) (prm.idx + (size_t) t * prm.nbi1 + (size_t) s * prm.nbi3);

    if (tid == 0) {
        ok_stream = nano_smqa_stream_ok(prm, dd) ? 1 : 0;
    }
    __syncthreads();

    const int ok = ok_stream;
    for (int i = tid; i < P; i += nth) {
        const int p = i < prm.topk ? pi[i] : -1;
        keys[i] = (ok && p >= 0 && p < limit) ? p : INT_MAX;
    }
    __syncthreads();

    bool sorted_ok = true;
    for (int i = tid; i < P - 1; i += nth) {
        if (keys[i] > keys[i + 1]) {
            sorted_ok = false;
        }
    }
    const bool already_sorted = (__syncthreads_and(sorted_ok) != 0);

    if (!already_sorted) {
        // Phase 1: intra-warp stages kk = 2 .. min(P, 32) in registers
        const int p_warp_max = P < 32 ? P : 32;
        for (int base = warp * 32; base < P; base += nth) {
            const int idx = base + lane;
            int val = (idx < P) ? keys[idx] : INT_MAX;
            for (int kk = 2; kk <= p_warp_max; kk <<= 1) {
                const bool up = ((idx & kk) == 0);
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
            }
            if (idx < P) {
                keys[idx] = val;
            }
        }
        __syncthreads();

        // Phase 2: inter-warp stages kk = 64 .. P
        for (int kk = 64; kk <= P; kk <<= 1) {
            for (int j = kk >> 1; j >= 32; j >>= 1) {
                for (int i = tid; i < P; i += nth) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = keys[i];
                        const int b = keys[ixj];
                        const bool up = (i & kk) == 0;
                        if ((a > b) == up) {
                            keys[i]   = b;
                            keys[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }

            // Intra-warp finish j = 16, 8, 4, 2, 1 in registers
            for (int base = warp * 32; base < P; base += nth) {
                const int idx = base + lane;
                int val = keys[idx];
                const bool up = ((idx & kk) == 0);
#pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
                keys[idx] = val;
            }
            __syncthreads();
        }
    }

    int32_t * o = out + (size_t) (s * prm.T + t) * P;
    for (int i = tid; i < P; i += nth) {
        const int v = keys[i];
        o[i] = v;
        if (v != INT_MAX && (i == P - 1 || keys[i + 1] == INT_MAX)) {
            counts[s * prm.T + t] = i + 1;
        }
    }
    if (tid == 0 && keys[0] == INT_MAX) {
        counts[s * prm.T + t] = 0;
    }
}

struct nano_smqa_rec_cache {
    int   rec_i;
    half2 ksc[4];
    half2 kzp[4];
    half  vch[8];
};

static __device__ __forceinline__ void nano_smqa_ring_row8(
        const char * row, const int type, const int lane, float (&out)[8]) {
    if (type == GGML_TYPE_F16) {
        const half2 * h = (const half2 *) (row + 16 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(__ldg(&h[i]));
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    } else {
        const char * blk = row + 34 * (lane >> 2);
        const float d = __half2float(__ldg((const half *) blk));
        const int8_t * qs = (const int8_t *) (blk + 2 + 8 * (lane & 3));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * (float) __ldg(&qs[i]);
        }
    }
}

static __device__ __forceinline__ void nano_smqa_body_row8_cached(
        const char * rec, const int rec_i, const int G, const int tk, const int lane,
        nano_smqa_rec_cache & rc, float (&kf)[8], float (&vf)[8]) {
    const int c = lane >> 1;
    const int h = lane & 1;
    const int strip = tk >> 4;
    const int tt    = tk & 15;

    const int v_payload = (NANO_SMQA_D / 2) * G;
    const int k_scale   = v_payload + (NANO_SMQA_D / 2) * G;
    const int k_zero    = k_scale + 2 * NANO_SMQA_D;
    const int k_tok     = k_zero  + 2 * NANO_SMQA_D;
    const int v_ch      = k_tok   + 2 * G;
    const int v_scale   = v_ch    + 2 * NANO_SMQA_D;
    const int v_zero    = v_scale + 2 * G;

    if (rc.rec_i != rec_i) {
        rc.rec_i = rec_i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rc.ksc[j] = __ldg((const half2 *) (rec + k_scale + 2 * (j * (NANO_SMQA_D / 4) + 4 * c + 2 * h)));
            rc.kzp[j] = __ldg((const half2 *) (rec + k_zero  + 2 * (j * (NANO_SMQA_D / 4) + 4 * c + 2 * h)));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rc.vch[i] = __ldg((const half *) (rec + v_ch + 2 * (i * (NANO_SMQA_D / 8) + 2 * c + h)));
        }
    }

    // K: 16-byte aligned uint4 payload load when rec is 16B aligned
    {
        const uint32_t * w = (const uint32_t *) (rec + 4 * ((size_t) (strip * (NANO_SMQA_D / 16) + c) * 32 + 4 * (tt & 7)));
        uint32_t ww[4];
        if ((((uintptr_t) w) & 15u) == 0u) {
            const uint4 w4 = __ldg((const uint4 *) w);
            ww[0] = w4.x; ww[1] = w4.y; ww[2] = w4.z; ww[3] = w4.w;
        } else {
            ww[0] = __ldg(&w[0]); ww[1] = __ldg(&w[1]); ww[2] = __ldg(&w[2]); ww[3] = __ldg(&w[3]);
        }
        const int l = (tt >> 3) + 2 * h;
        const float ktok = __half2float(__ldg((const half *) (rec + k_tok + 2 * tk)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = ww[j];
            const half2 sc = rc.ksc[j];
            const half2 zp = rc.kzp[j];
            const float q0 = (float) ((wj >> (4 * l)) & 15u);
            const float q1 = (float) ((wj >> (4 * (l + 4))) & 15u);
            kf[2 * j]     = (q0 * __low2float(sc)  + __low2float(zp))  * ktok;
            kf[2 * j + 1] = (q1 * __high2float(sc) + __high2float(zp)) * ktok;
        }
    }

    // V
    {
        const uint32_t * w = (const uint32_t *) (rec + v_payload) + (strip * (NANO_SMQA_D / 16) + c) * 32 + ((tt >> 1) & 3);
        const int nib = h + 2 * (tt >> 3) + 4 * (tt & 1);
        const float vs = __half2float(__ldg((const half *) (rec + v_scale + 2 * tk)));
        const float vz = __half2float(__ldg((const half *) (rec + v_zero  + 2 * tk)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q  = (float) ((__ldg(&w[4 * i]) >> (4 * nib)) & 15u);
            const float ch = __half2float(rc.vch[i]);
            vf[i] = (q * vs + vz) * ch;
        }
    }
}

// Fast 0-ULP sparse MQA attention kernel:
// - Hoists descriptor constants out of the pick loop
// - Caches per-record Kscale/Kzero/Vch across consecutive sorted picks in the same 128-tok record
// - Uses uint4 __ldg for K payload and __ldg for all KV/metadata reads
// - Eliminates Sc[] SMEM and the QK->softmax barrier via in-warp 16-lane/head parallel softmax (8x parallel expf)
static __global__ void __launch_bounds__(NANO_SMQA_THREADS, 2) k_nano_smqa_attn(
        const ggml_cuda_nano_smqa_params prm,
        const int32_t * __restrict__ sorted,
        const int32_t * __restrict__ counts,
        const int P,
        const int nsplit,
        float * __restrict__ part) {
    const int split = (int) blockIdx.x;
    const int t     = (int) blockIdx.y;
    const int s     = (int) blockIdx.z;
    const int tid   = (int) threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    __shared__ __align__(16) float qs[NANO_SMQA_H * NANO_SMQA_QSTRIDE];
    __shared__ __align__(16) float Ks[NANO_SMQA_CH * NANO_SMQA_KSTRIDE];
    __shared__ __align__(16) float Vs[NANO_SMQA_CH * NANO_SMQA_D];
    __shared__ float Pm[NANO_SMQA_H * NANO_SMQA_CH];
    __shared__ float Al[NANO_SMQA_H];
    __shared__ float Ls[NANO_SMQA_H];
    __shared__ int   rv[NANO_SMQA_CH];

    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s * prm.nbd1);
    const int d_S         = __ldg(&dd[GGML_SJKVARN_DESC_S]);
    const int d_cap       = __ldg(&dd[GGML_SJKVARN_DESC_CAP]);
    const int d_B         = __ldg(&dd[GGML_SJKVARN_DESC_B]);
    const int d_G         = __ldg(&dd[GGML_SJKVARN_DESC_G]);
    const int d_has_table = __ldg(&dd[GGML_SJKVARN_DESC_TABLE]);
    const int d_rec_bytes = __ldg(&dd[GGML_SJKVARN_DESC_RECBYTES]);
    const bool d_sink_f16 = __ldg(&dd[GGML_SJKVARN_DESC_SINK_TYPE]) == GGML_TYPE_F16;

    const int cnt   = counts[s * prm.T + t];
    const int per   = (((cnt + nsplit - 1) / nsplit) + NANO_SMQA_CH - 1) / NANO_SMQA_CH * NANO_SMQA_CH;
    const int begin = split * per;
    const int end   = min(cnt, begin + per);
    const int32_t * pk = sorted + (size_t) (s * prm.T + t) * P;

    // Load Q into SMEM (16 heads x 256)
    {
        const int h  = tid >> 4;
        const int d0 = (tid & 15) * 16;
        const float4 * src  = (const float4 *) (prm.q + (size_t) h * prm.nbq1 + (size_t) t * prm.nbq2 + (size_t) s * prm.nbq3) + (d0 >> 2);
        float4 * dstq = (float4 *) (qs + h * NANO_SMQA_QSTRIDE + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dstq[i] = __ldg(&src[i]);
        }
    }

    float acc[NANO_SMQA_H];
#pragma unroll
    for (int h = 0; h < NANO_SMQA_H; ++h) {
        acc[h] = 0.0f;
    }

    // Per-head softmax state held in the half-warp that computes QK for head h_qk
    const int h_qk        = tid >> 4;
    const int r_qk        = (tid & 15) >> 1;
    const int dh_qk       = tid & 1;
    const int h_base_lane = (h_qk & 1) << 4;
    float m_run_h = -INFINITY;
    float l_run_h = 0.0f;

    nano_smqa_rec_cache rc;
    rc.rec_i = -1;

    const char * k_stream = prm.k + (size_t) s * prm.nbk3;
    const char * v_stream = prm.v + (size_t) s * prm.nbv3;
    const size_t f16_sink_off_k = (size_t) (d_S + d_cap) * prm.nbk1;
    const size_t f16_sink_off_v = (size_t) (d_S + d_cap) * prm.nbv1;

    for (int c0 = begin; c0 < end; c0 += NANO_SMQA_CH) {
        // 1. Decode 8 picks (one per warp) into Ks and Vs
        {
            const int i = c0 + warp;
            const int p = (i < end) ? __ldg(&pk[i]) : -1;
            bool valid  = (i < end) && (i == 0 || p != __ldg(&pk[i - 1]));
            float kf[8], vf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = 0.0f;
                vf[e] = 0.0f;
            }
            if (valid) {
                if (p >= d_S && p < d_B) {
                    const int g     = (p - d_S) / d_G;
                    const int tk    = (p - d_S) - g * d_G;
                    const int rec_i = d_has_table ? __ldg(&dd[GGML_SJKVARN_DESC_N_ENTRIES + g]) : g;
                    if ((unsigned) rec_i < (unsigned) prm.n_rec) {
                        const char * rec = prm.body + (size_t) rec_i * (size_t) d_rec_bytes;
                        nano_smqa_body_row8_cached(rec, rec_i, d_G, tk, lane, rc, kf, vf);
                    } else {
                        valid = false;
                    }
                } else {
                    const bool f16_sink = (p < d_S) && d_sink_f16;
                    const int  r_row    = (p < d_S) ? p : d_S + (p - d_S) % d_cap;
                    const char * kr = f16_sink ? (k_stream + f16_sink_off_k + (size_t) p * NANO_SMQA_D * sizeof(half))
                                               : (k_stream + (size_t) r_row * prm.nbk1);
                    const char * vr = f16_sink ? (v_stream + f16_sink_off_v + (size_t) p * NANO_SMQA_D * sizeof(half))
                                               : (v_stream + (size_t) r_row * prm.nbv1);
                    const int type = f16_sink ? GGML_TYPE_F16 : prm.type_kv;
                    nano_smqa_ring_row8(kr, type, lane, kf);
                    nano_smqa_ring_row8(vr, type, lane, vf);
                }
            }
            float4 * kd = (float4 *) (Ks + warp * NANO_SMQA_KSTRIDE + 8 * lane);
            float4 * vd = (float4 *) (Vs + warp * NANO_SMQA_D + 8 * lane);
            kd[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            kd[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            vd[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            vd[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
            if (lane == 0) {
                rv[warp] = valid ? 1 : 0;
            }
        }
        __syncthreads();

        // 2. QK dot products + fused in-warp parallel softmax (0-ULP exact, eliminates Sc[] and 1 barrier)
        {
            const float4 * qp = (const float4 *) (qs + h_qk * NANO_SMQA_QSTRIDE + 128 * dh_qk);
            const float4 * kp = (const float4 *) (Ks + r_qk * NANO_SMQA_KSTRIDE + 128 * dh_qk);
            float a = 0.0f;
#pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                const float4 x = qp[i];
                const float4 y = kp[i];
                a += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            }
            a += __shfl_xor_sync(0xffffffffu, a, 1);

            const float sv = (dh_qk == 0 && rv[r_qk]) ? (a * prm.scale) : -INFINITY;
            float mx = sv;
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));

            const float m_new = fmaxf(m_run_h, mx);
            float p = 0.0f;
            float alpha = 1.0f;
            if (m_new != -INFINITY) {
                if (dh_qk == 0) {
                    p = (sv == -INFINITY) ? 0.0f : expf(sv - m_new);
                    if (r_qk == 0) {
                        alpha = (m_run_h == -INFINITY) ? 0.0f : expf(m_run_h - m_new);
                    }
                }
            }
            if (dh_qk == 0) {
                Pm[h_qk * NANO_SMQA_CH + r_qk] = p;
            }

            float ls = 0.0f;
#pragma unroll
            for (int rr = 0; rr < NANO_SMQA_CH; ++rr) {
                const float pr = __shfl_sync(0xffffffffu, p, h_base_lane + 2 * rr);
                ls += pr;
            }
            if (dh_qk == 0) {
                if (r_qk == 0) {
                    l_run_h = l_run_h * alpha + ls;
                    Al[h_qk] = alpha;
                }
                m_run_h = m_new;
            }
        }
        __syncthreads();

        // 3. PV accumulation (thread = channel 0..255)
        {
            float vv[NANO_SMQA_CH];
#pragma unroll
            for (int r = 0; r < NANO_SMQA_CH; ++r) {
                vv[r] = Vs[r * NANO_SMQA_D + tid];
            }
#pragma unroll
            for (int h = 0; h < NANO_SMQA_H; ++h) {
                float a = acc[h] * Al[h];
#pragma unroll
                for (int r = 0; r < NANO_SMQA_CH; ++r) {
                    a += Pm[h * NANO_SMQA_CH + r] * vv[r];
                }
                acc[h] = a;
            }
        }
        if (c0 + NANO_SMQA_CH < end) {
            __syncthreads();
        }
    }

    if (part == nullptr) {
        if (dh_qk == 0 && r_qk == 0) {
            Ls[h_qk] = l_run_h;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < NANO_SMQA_H; ++h) {
            const float inv = Ls[h] == 0.0f ? 0.0f : 1.0f / Ls[h];
            *(float *) (prm.dst + (size_t) h * prm.nbo1 + (size_t) t * prm.nbo2 + (size_t) s * prm.nbo3 + (size_t) tid * sizeof(float)) = acc[h] * inv;
        }
    } else {
        float * base = part + ((size_t) (s * prm.T + t) * (size_t) nsplit + (size_t) split) * NANO_SMQA_PART;
#pragma unroll
        for (int h = 0; h < NANO_SMQA_H; ++h) {
            base[h * NANO_SMQA_D + tid] = acc[h];
        }
        if (dh_qk == 0 && r_qk == 0) {
            base[NANO_SMQA_H * NANO_SMQA_D + h_qk]              = m_run_h;
            base[NANO_SMQA_H * NANO_SMQA_D + NANO_SMQA_H + h_qk] = l_run_h;
        }
    }
}

// Grid: (NANO_SMQA_H=16, T, ns), Block: 256 (d = channel 0..255).
// Requires 1 < nsplit <= 32.
static __global__ void __launch_bounds__(NANO_SMQA_THREADS, 4) k_nano_smqa_merge(
        const ggml_cuda_nano_smqa_params prm,
        const float * __restrict__ part,
        const int nsplit) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int s = (int) blockIdx.z;
    const int d = (int) threadIdx.x;

    const float * base = part + (size_t) (s * prm.T + t) * (size_t) nsplit * NANO_SMQA_PART;

    __shared__ float s_m[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_l[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_w[NANO_SMQA_MAX_NSPLIT];
    __shared__ float s_M;
    __shared__ float s_den;

    if (d < 32) {
        const bool active = d < nsplit;
        const float mj = active ? base[(size_t) d * NANO_SMQA_PART + NANO_SMQA_H * NANO_SMQA_D + h] : -INFINITY;
        const float lj = active ? base[(size_t) d * NANO_SMQA_PART + NANO_SMQA_H * NANO_SMQA_D + NANO_SMQA_H + h] : 0.0f;
        s_m[d] = mj;
        s_l[d] = lj;
        __syncwarp();

        float M = -INFINITY;
        if (d == 0) {
            for (int j = 0; j < nsplit; ++j) {
                M = fmaxf(M, s_m[j]);
            }
            s_M = M;
        }
        M = __shfl_sync(0xffffffffu, M, 0);

        const float wj = (active && M != -INFINITY && mj != -INFINITY) ? expf(mj - M) : 0.0f;
        s_w[d] = wj;
        __syncwarp();

        if (d == 0) {
            float den = 0.0f;
            if (M != -INFINITY) {
                for (int j = 0; j < nsplit; ++j) {
                    if (s_m[j] != -INFINITY) {
                        den += s_w[j] * s_l[j];
                    }
                }
            }
            s_den = den;
        }
    }
    __syncthreads();

    const float M   = s_M;
    const float den = s_den;
    float num = 0.0f;
    if (M != -INFINITY) {
        const float * p_col = base + (size_t) h * NANO_SMQA_D + d;
        for (int j = 0; j < nsplit; ++j) {
            if (s_m[j] != -INFINITY) {
                num += s_w[j] * p_col[(size_t) j * NANO_SMQA_PART];
            }
        }
    }
    *(float *) (prm.dst + (size_t) h * prm.nbo1 + (size_t) t * prm.nbo2 + (size_t) s * prm.nbo3 + (size_t) d * sizeof(float)) =
        den > 0.0f ? num / den : 0.0f;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_smqa_sort_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        int32_t * out,
        int32_t * counts,
        int P,
        int ns,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, prm, out, counts, P, ns, stream);
    return false;
#else
    if (!nano_smqa_sort_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || P < 2 || (P & (P - 1)) != 0 || P > 4096) {
        return false;
    }

    if (!g_nano_smqa_sort_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-SMQA-SORT] engaged device=%d T=%d ns=%d topk=%d P=%d\n",
                ctx.device, prm.T, ns, prm.topk, P);
    }
    nano_smqa_register_atexit();
    g_nano_smqa_sort_runs.fetch_add(1, std::memory_order_relaxed);

    const int nth = std::min(1024, std::max(32, P / 2));
    k_nano_smqa_sort<<<dim3(prm.T, ns), nth, (size_t) P * sizeof(int32_t), stream>>>(prm, out, counts, P);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

bool ggml_cuda_nano_smqa_attn_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        const int32_t * sorted,
        const int32_t * counts,
        int P,
        int nsplit,
        int ns,
        float * part,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, prm, sorted, counts, P, nsplit, ns, part, stream);
    return false;
#else
    if (!nano_smqa_attn_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || nsplit < 1) {
        return false;
    }

    if (!g_nano_smqa_attn_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-SMQA-ATTN] engaged device=%d T=%d ns=%d topk=%d nsplit=%d\n",
                ctx.device, prm.T, ns, prm.topk, nsplit);
    }
    nano_smqa_register_atexit();
    g_nano_smqa_attn_runs.fetch_add(1, std::memory_order_relaxed);
    if (part == nullptr) {
        g_nano_smqa_attn_nsplit1_runs.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nano_smqa_attn_split_runs.fetch_add(1, std::memory_order_relaxed);
    }

    k_nano_smqa_attn<<<dim3(nsplit, prm.T, ns), NANO_SMQA_THREADS, 0, stream>>>(
        prm, sorted, counts, P, nsplit, part);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

bool ggml_cuda_nano_smqa_merge_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        const float * part,
        int nsplit,
        int ns,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, prm, part, nsplit, ns, stream);
    return false;
#else
    if (!nano_smqa_merge_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || nsplit <= 1 || nsplit > NANO_SMQA_MAX_NSPLIT) {
        return false;
    }

    if (!g_nano_smqa_merge_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-SMQA-MERGE] engaged device=%d T=%d ns=%d nsplit=%d\n",
                ctx.device, prm.T, ns, nsplit);
    }
    nano_smqa_register_atexit();
    g_nano_smqa_merge_runs.fetch_add(1, std::memory_order_relaxed);

    k_nano_smqa_merge<<<dim3(NANO_SMQA_H, prm.T, ns), NANO_SMQA_THREADS, 0, stream>>>(prm, part, nsplit);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
