// Cooperative SMEM KV tile-sharing kernels for GGML_OP_SPARSE_MQA on Ampere+ (sm_80+).
//
// Clean-room implementation targeting Mistral 5 Nano sparse MQA (H = 16, D = 256, 1 KV head,
// SJ-KVaRN 4/4 G = 128 sealed body + F16 / Q8_0 ring and F16 sink) across decode and
// speculative verify batches (1 <= T <= 8, 1u / 2u / 4u multi-stream).
//
// Key design points:
//   - 8 warps (256 threads) cooperatively load & dequantize 8 KV rows into 16 KB lane-major,
//     bank-conflict-free SMEM (vs 34 KB in the scalar kernel).
//   - Each warp owns 2 MQA query heads (Q, online softmax state, and FP32 accumulators)
//     permanently in registers (16 heads total across 8 warps), eliminating qs[], Sc[], Pm[],
//     and Al[] shared memory and cutting per-tile barriers from 4 to 2.
//   - Splits lying wholly inside the SJ-KVaRN 4/4 sealed body take a branchless sealed-only
//     fast loop with per-record metadata caching (Kscale/Kzero/Vch kept in registers).
//   - Head-parallel split-K merge grid (16, T, ns) keeps all 16 heads parallel across SMs.
//   - Verified 0 B stack frame and 0 B register spill (ptxas -v on sm_86).

#include "nano-smqa-coop.cuh"
#include "../ggml-sparse-mqa.h"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_nano_smqa_coop_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#else // NVIDIA CUDA

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int COOP_D          = 256;
constexpr int COOP_H          = 16;
constexpr int COOP_MAX_T      = 8;
constexpr int COOP_MAX_NSPLIT = 32;
constexpr int COOP_WARPS      = 8;
constexpr int COOP_THREADS    = COOP_WARPS * 32; // 256
constexpr int COOP_PART_SIZE  = COOP_H * COOP_D + 2 * COOP_H; // 4128 floats

struct coop_smqa_args {
    const char * q;    size_t nbq1, nbq2, nbq3;
    const char * k;    size_t nbk1, nbk3;
    const char * v;    size_t nbv1, nbv3;
    const char * body;
    const char * idx;  size_t nbi1, nbi3;
    const char * desc; size_t nbd1;
    char       * dst;  size_t nbo1, nbo2, nbo3;
    float        scale;
    int          T;
    int          topk;
    int          type_kv;
    int          desc_len;
    int          n_rec;
    int          k_rows;
    int64_t      k_span;
    int64_t      v_span;
    int          group;
    int          rec_bytes;
};

static bool coop_parse_env_bool(const char * val, bool default_val) {
    if (val == nullptr || val[0] == '\0') {
        return default_val;
    }
    char lo[12] = {};
    for (size_t i = 0; val[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = val[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 ||
        std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return false;
    }
    if (std::strcmp(lo, "1") == 0 || std::strcmp(lo, "on") == 0 ||
        std::strcmp(lo, "true") == 0 || std::strcmp(lo, "yes") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(val, &end, 10);
    if (end != val && *end == '\0') {
        return v != 0;
    }
    return default_val;
}

static bool coop_smqa_enabled() {
    static const bool enabled = []() -> bool {
        const char * e = std::getenv("GGML_CUDA_NANO_SMQA_COOP");
        if (e != nullptr && e[0] != '\0') {
            return coop_parse_env_bool(e, true);
        }
        const char * defs = std::getenv("LLAMA_DEFAULTS");
        if (defs != nullptr && std::strcmp(defs, "legacy") == 0) {
            return false;
        }
        // Respect explicit opt-in to legacy GGML_CUDA_NANO_SMQA_ATTN when COOP is unset.
        const char * legacy_attn = std::getenv("GGML_CUDA_NANO_SMQA_ATTN");
        if (legacy_attn != nullptr && coop_parse_env_bool(legacy_attn, false)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

static std::atomic<bool>     g_coop_logged{false};
static std::atomic<uint64_t> g_coop_runs{0};

// Lane-major SMEM row: lane l owns vec[0][l] (ch 8l..8l+3) and vec[1][l] (ch 8l+4..8l+7).
// Every read/write across a warp maps 1-to-1 to distinct SMEM banks (0-way bank conflict).
struct coop_kv_row_smem {
    float4 vec[2][32];

    __device__ __forceinline__ void store_lane(int lane, const float (&x)[8]) {
        vec[0][lane] = make_float4(x[0], x[1], x[2], x[3]);
        vec[1][lane] = make_float4(x[4], x[5], x[6], x[7]);
    }

    __device__ __forceinline__ void load_lane(int lane, float (&x)[8]) const {
        const float4 a = vec[0][lane];
        const float4 b = vec[1][lane];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
};

struct coop_rec_meta_cache {
    int   rec_idx;
    half2 k_sc[4];
    half2 k_zp[4];
    half  v_ch[8];
};

static __device__ __forceinline__ bool coop_stream_valid(
        const coop_smqa_args & args,
        const int32_t * dd) {
    const int64_t S   = dd[GGML_SJKVARN_DESC_S];
    const int64_t cap = dd[GGML_SJKVARN_DESC_CAP];
    const int64_t B   = dd[GGML_SJKVARN_DESC_B];
    const int64_t N   = dd[GGML_SJKVARN_DESC_N];
    if (S < 0 || cap < 0 || B < S || N < 0 || S + cap > args.k_rows || N > B + cap) {
        return false;
    }
    if (S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) {
        if ((S + cap) * (int64_t) args.nbk1 + S * COOP_D * 2 > args.k_span ||
            (S + cap) * (int64_t) args.nbv1 + S * COOP_D * 2 > args.v_span) {
            return false;
        }
    }
    if (B > S) {
        if (args.body == nullptr || dd[GGML_SJKVARN_DESC_G] != args.group ||
            dd[GGML_SJKVARN_DESC_D] != COOP_D || (B - S) % args.group != 0 ||
            dd[GGML_SJKVARN_DESC_BODY_TYPE] != 0 || dd[GGML_SJKVARN_DESC_RECBYTES] != args.rec_bytes) {
            return false;
        }
        const int64_t n_groups = (B - S) / args.group;
        if (dd[GGML_SJKVARN_DESC_TABLE]
                ? n_groups > (int64_t) args.desc_len - GGML_SJKVARN_DESC_N_ENTRIES
                : n_groups > args.n_rec) {
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ void coop_decode_ring_row(
        const char * row, int type_kv, int lane, float (&out)[8]) {
    if (type_kv == GGML_TYPE_F16) {
        const half2 * hp = (const half2 *) (row + 16 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(__ldg(&hp[i]));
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

static __device__ __forceinline__ void coop_decode_sealed_row(
        const char * rec, int rec_idx, int G, int tk, int lane,
        coop_rec_meta_cache & cache, float (&kf)[8], float (&vf)[8]) {
    const int c     = lane >> 1;
    const int h     = lane & 1;
    const int strip = tk >> 4;
    const int tt    = tk & 15;

    const int v_pay   = (COOP_D / 2) * G;
    const int k_scale = v_pay + (COOP_D / 2) * G;
    const int k_zero  = k_scale + 2 * COOP_D;
    const int k_tok   = k_zero  + 2 * COOP_D;
    const int v_ch    = k_tok   + 2 * G;
    const int v_scale = v_ch    + 2 * COOP_D;
    const int v_zero  = v_scale + 2 * G;

    if (cache.rec_idx != rec_idx) {
        cache.rec_idx = rec_idx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cache.k_sc[j] = __ldg((const half2 *) (rec + k_scale + 2 * (j * (COOP_D / 4) + 4 * c + 2 * h)));
            cache.k_zp[j] = __ldg((const half2 *) (rec + k_zero  + 2 * (j * (COOP_D / 4) + 4 * c + 2 * h)));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            cache.v_ch[i] = __ldg((const half *) (rec + v_ch + 2 * (i * (COOP_D / 8) + 2 * c + h)));
        }
    }

    // Decode 8 Key channels for this lane
    {
        const uint32_t * kw = (const uint32_t *) (rec + 4 * ((size_t) (strip * (COOP_D / 16) + c) * 32 + 4 * (tt & 7)));
        uint32_t wv[4];
        if ((((uintptr_t) kw) & 15u) == 0u) {
            const uint4 w4 = __ldg((const uint4 *) kw);
            wv[0] = w4.x; wv[1] = w4.y; wv[2] = w4.z; wv[3] = w4.w;
        } else {
            wv[0] = __ldg(&kw[0]); wv[1] = __ldg(&kw[1]);
            wv[2] = __ldg(&kw[2]); wv[3] = __ldg(&kw[3]);
        }
        const int nib_lo = (tt >> 3) + 2 * h;
        const float kt = __half2float(__ldg((const half *) (rec + k_tok + 2 * tk)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = wv[j];
            const half2 sc = cache.k_sc[j];
            const half2 zp = cache.k_zp[j];
            const float q0 = (float) ((wj >> (4 * nib_lo)) & 15u);
            const float q1 = (float) ((wj >> (4 * (nib_lo + 4))) & 15u);
            kf[2 * j]     = (q0 * __low2float(sc)  + __low2float(zp))  * kt;
            kf[2 * j + 1] = (q1 * __high2float(sc) + __high2float(zp)) * kt;
        }
    }

    // Decode 8 Value channels for this lane
    {
        const uint32_t * vw = (const uint32_t *) (rec + v_pay) + (strip * (COOP_D / 16) + c) * 32 + ((tt >> 1) & 3);
        const int v_nib = h + 2 * (tt >> 3) + 4 * (tt & 1);
        const float vs = __half2float(__ldg((const half *) (rec + v_scale + 2 * tk)));
        const float vz = __half2float(__ldg((const half *) (rec + v_zero  + 2 * tk)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qv = (float) ((__ldg(&vw[4 * i]) >> (4 * v_nib)) & 15u);
            const float ch = __half2float(cache.v_ch[i]);
            vf[i] = (qv * vs + vz) * ch;
        }
    }
}

template <bool SealedOnly>
static __device__ __forceinline__ bool coop_load_kv_row(
        const coop_smqa_args & args,
        const int32_t * dd,
        int d_S, int d_cap, int d_B, int d_G, int d_has_table, int d_rec_bytes, bool d_sink_f16,
        const char * k_stream, const char * v_stream,
        size_t f16_sink_off_k, size_t f16_sink_off_v,
        int p, int lane, coop_rec_meta_cache & cache,
        float (&kf)[8], float (&vf)[8]) {
    if (SealedOnly || (p >= d_S && p < d_B)) {
        const int g     = (p - d_S) / d_G;
        const int tk    = (p - d_S) - g * d_G;
        const int rec_i = d_has_table ? __ldg(&dd[GGML_SJKVARN_DESC_N_ENTRIES + g]) : g;
        if ((unsigned) rec_i >= (unsigned) args.n_rec) {
            return false;
        }
        const char * rec = args.body + (size_t) rec_i * (size_t) d_rec_bytes;
        coop_decode_sealed_row(rec, rec_i, d_G, tk, lane, cache, kf, vf);
        return true;
    }
    const bool f16_sink = (p < d_S) && d_sink_f16;
    const int  r_row    = (p < d_S) ? p : d_S + (p - d_S) % d_cap;
    const char * kr = f16_sink
        ? (k_stream + f16_sink_off_k + (size_t) p * COOP_D * sizeof(half))
        : (k_stream + (size_t) r_row * args.nbk1);
    const char * vr = f16_sink
        ? (v_stream + f16_sink_off_v + (size_t) p * COOP_D * sizeof(half))
        : (v_stream + (size_t) r_row * args.nbv1);
    const int kv_type = f16_sink ? GGML_TYPE_F16 : args.type_kv;
    coop_decode_ring_row(kr, kv_type, lane, kf);
    coop_decode_ring_row(vr, kv_type, lane, vf);
    return true;
}

static __device__ __forceinline__ void coop_online_update(
        const float (&qv)[8],
        const float (&kv)[8],
        const float (&vv)[8],
        float scale,
        float & m_run,
        float & l_run,
        float (&acc)[8]) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(qv[j], kv[j], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    const float score = dot * scale;
    const float m_new = fmaxf(m_run, score);
    const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
    const float w     = expf(score - m_new);
    l_run = fmaf(l_run, alpha, w);
    m_run = m_new;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = fmaf(w, vv[j], alpha * acc[j]);
    }
}

static __device__ __forceinline__ void coop_load_q_lane(
        const char * q_row, int lane, float (&qv)[8]) {
    const float4 * qp = (const float4 *) (q_row + (size_t) lane * 8 * sizeof(float));
    const float4 a = __ldg(&qp[0]);
    const float4 b = __ldg(&qp[1]);
    qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w;
    qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
}

static __device__ __forceinline__ void coop_store_lane_scaled(
        char * dst_row, int lane, const float (&acc)[8], float inv_l) {
    float4 * dp = (float4 *) (dst_row + (size_t) lane * 8 * sizeof(float));
    dp[0] = make_float4(acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
    dp[1] = make_float4(acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l);
}

static __device__ __forceinline__ void coop_store_part_lane(
        float * part_base, int h, int lane, const float (&acc)[8], float m_run, float l_run) {
    float4 * dp = (float4 *) (part_base + h * COOP_D + 8 * lane);
    dp[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dp[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_base[COOP_H * COOP_D + h]          = m_run;
        part_base[COOP_H * COOP_D + COOP_H + h] = l_run;
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 1: causal filter + sorted-prefix bypass + warp-shuffle bitonic sort per (t, s).
// -------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(1024) k_coop_smqa_sort(
        const coop_smqa_args args,
        int32_t * __restrict__ sorted_out,
        int32_t * __restrict__ counts_out,
        const int P) {
    extern __shared__ int32_t s_keys[];
    __shared__ int s_stream_ok;

    const int t    = (int) blockIdx.x;
    const int s    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int nth  = (int) blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t * dd = (const int32_t *) (args.desc + (size_t) s * args.nbd1);
    const int limit = (int) min((int64_t) dd[GGML_SJKVARN_DESC_N], (int64_t) dd[GGML_SJKVARN_DESC_QPOS0] + t + 1);
    const int32_t * pi = (const int32_t *) (args.idx + (size_t) t * args.nbi1 + (size_t) s * args.nbi3);

    if (tid == 0) {
        s_stream_ok = coop_stream_valid(args, dd) ? 1 : 0;
    }
    __syncthreads();

    const int ok = s_stream_ok;
    for (int i = tid; i < P; i += nth) {
        const int p = i < args.topk ? __ldg(&pi[i]) : -1;
        s_keys[i] = (ok && p >= 0 && p < limit) ? p : INT_MAX;
    }
    __syncthreads();

    bool is_sorted = true;
    for (int i = tid; i < P - 1; i += nth) {
        if (s_keys[i] > s_keys[i + 1]) {
            is_sorted = false;
        }
    }
    if (__syncthreads_and(is_sorted) == 0) {
        const int p_warp_max = P < 32 ? P : 32;
        for (int base = warp * 32; base < P; base += nth) {
            const int idx = base + lane;
            int val = (idx < P) ? s_keys[idx] : INT_MAX;
            for (int kk = 2; kk <= p_warp_max; kk <<= 1) {
                const bool up = ((idx & kk) == 0);
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
            }
            if (idx < P) {
                s_keys[idx] = val;
            }
        }
        __syncthreads();

        for (int kk = 64; kk <= P; kk <<= 1) {
            for (int j = kk >> 1; j >= 32; j >>= 1) {
                for (int i = tid; i < P; i += nth) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = s_keys[i];
                        const int b = s_keys[ixj];
                        const bool up = (i & kk) == 0;
                        if ((a > b) == up) {
                            s_keys[i]   = b;
                            s_keys[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
            for (int base = warp * 32; base < P; base += nth) {
                const int idx = base + lane;
                int val = s_keys[idx];
                const bool up = ((idx & kk) == 0);
#pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool keep_min = ((lane & j) == 0) ? up : !up;
                    val = keep_min ? min(val, other) : max(val, other);
                }
                s_keys[idx] = val;
            }
            __syncthreads();
        }
    }

    int32_t * out_row = sorted_out + (size_t) (s * args.T + t) * P;
    for (int i = tid; i < P; i += nth) {
        const int v = s_keys[i];
        out_row[i] = v;
        if (v != INT_MAX && (i == P - 1 || s_keys[i + 1] == INT_MAX)) {
            counts_out[s * args.T + t] = i + 1;
        }
    }
    if (tid == 0 && s_keys[0] == INT_MAX) {
        counts_out[s * args.T + t] = 0;
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 2: Cooperative 8-row SMEM KV tile shared across all 16 MQA heads (2 heads/warp in regs).
// Grid: (nsplit, T, ns), Block: 256 threads (8 warps), 16.4 KB SMEM, 0 B register spill.
// -------------------------------------------------------------------------------------------------
template <bool SealedOnly>
static __device__ __forceinline__ void coop_tile_run_loop(
        const coop_smqa_args & args,
        const int32_t * dd,
        const int32_t * pk,
        int begin, int end,
        int d_S, int d_cap, int d_B, int d_G, int d_has_table, int d_rec_bytes, bool d_sink_f16,
        const char * k_stream, const char * v_stream,
        size_t f16_sink_off_k, size_t f16_sink_off_v,
        int warp, int lane,
        coop_kv_row_smem (&s_k)[COOP_WARPS],
        coop_kv_row_smem (&s_v)[COOP_WARPS],
        uint8_t (&s_ok)[COOP_WARPS],
        const float (&q0)[8], const float (&q1)[8],
        float & m0, float & l0, float (&acc0)[8],
        float & m1, float & l1, float (&acc1)[8]) {
    coop_rec_meta_cache cache;
    cache.rec_idx = -1;

    for (int c0 = begin; c0 < end; c0 += COOP_WARPS) {
        const int i = c0 + warp;
        const int p = (i < end) ? __ldg(&pk[i]) : -1;
        bool valid = (i < end) && (i == 0 || p != __ldg(&pk[i - 1]));
        if (valid) {
            float kf[8], vf[8];
            valid = coop_load_kv_row<SealedOnly>(
                args, dd, d_S, d_cap, d_B, d_G, d_has_table, d_rec_bytes, d_sink_f16,
                k_stream, v_stream, f16_sink_off_k, f16_sink_off_v,
                p, lane, cache, kf, vf);
            if (valid) {
                s_k[warp].store_lane(lane, kf);
                s_v[warp].store_lane(lane, vf);
            }
        }
        if (lane == 0) {
            s_ok[warp] = valid ? 1u : 0u;
        }
        __syncthreads();

        const int rem = min(COOP_WARPS, end - c0);
#pragma unroll 1
        for (int r = 0; r < rem; ++r) {
            if (s_ok[r] == 0u) {
                continue;
            }
            float kv[8], vv[8];
            s_k[r].load_lane(lane, kv);
            s_v[r].load_lane(lane, vv);
            coop_online_update(q0, kv, vv, args.scale, m0, l0, acc0);
            coop_online_update(q1, kv, vv, args.scale, m1, l1, acc1);
        }
        if (c0 + COOP_WARPS < end) {
            __syncthreads();
        }
    }
}

static __global__ void __launch_bounds__(COOP_THREADS, 2) k_coop_smqa_tile(
        const coop_smqa_args args,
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

    __shared__ coop_kv_row_smem s_k[COOP_WARPS];
    __shared__ coop_kv_row_smem s_v[COOP_WARPS];
    __shared__ uint8_t          s_ok[COOP_WARPS];

    const int32_t * dd = (const int32_t *) (args.desc + (size_t) s * args.nbd1);
    const int d_S         = __ldg(&dd[GGML_SJKVARN_DESC_S]);
    const int d_cap       = __ldg(&dd[GGML_SJKVARN_DESC_CAP]);
    const int d_B         = __ldg(&dd[GGML_SJKVARN_DESC_B]);
    const int d_G         = __ldg(&dd[GGML_SJKVARN_DESC_G]);
    const int d_has_table = __ldg(&dd[GGML_SJKVARN_DESC_TABLE]);
    const int d_rec_bytes = __ldg(&dd[GGML_SJKVARN_DESC_RECBYTES]);
    const bool d_sink_f16 = __ldg(&dd[GGML_SJKVARN_DESC_SINK_TYPE]) == GGML_TYPE_F16;

    const int cnt   = counts[s * args.T + t];
    const int per   = (((cnt + nsplit - 1) / nsplit) + COOP_WARPS - 1) / COOP_WARPS * COOP_WARPS;
    const int begin = split * per;
    const int end   = min(cnt, begin + per);
    const int32_t * pk = sorted + (size_t) (s * args.T + t) * P;

    const int h0 = warp * 2;
    const int h1 = h0 + 1;
    const char * q_ts = args.q + (size_t) t * args.nbq2 + (size_t) s * args.nbq3;
    float q0[8], q1[8];
    coop_load_q_lane(q_ts + (size_t) h0 * args.nbq1, lane, q0);
    coop_load_q_lane(q_ts + (size_t) h1 * args.nbq1, lane, q1);

    float acc0[8], acc1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const char * k_stream = args.k + (size_t) s * args.nbk3;
    const char * v_stream = args.v + (size_t) s * args.nbv3;
    const size_t f16_sink_off_k = (size_t) (d_S + d_cap) * args.nbk1;
    const size_t f16_sink_off_v = (size_t) (d_S + d_cap) * args.nbv1;

    if (begin < end) {
        const int first_p = __ldg(&pk[begin]);
        const int last_p  = __ldg(&pk[end - 1]);
        const bool all_sealed = (args.body != nullptr) && (first_p >= d_S) && (last_p < d_B);
        if (all_sealed) {
            coop_tile_run_loop<true>(
                args, dd, pk, begin, end,
                d_S, d_cap, d_B, d_G, d_has_table, d_rec_bytes, d_sink_f16,
                k_stream, v_stream, f16_sink_off_k, f16_sink_off_v,
                warp, lane, s_k, s_v, s_ok, q0, q1, m0, l0, acc0, m1, l1, acc1);
        } else {
            coop_tile_run_loop<false>(
                args, dd, pk, begin, end,
                d_S, d_cap, d_B, d_G, d_has_table, d_rec_bytes, d_sink_f16,
                k_stream, v_stream, f16_sink_off_k, f16_sink_off_v,
                warp, lane, s_k, s_v, s_ok, q0, q1, m0, l0, acc0, m1, l1, acc1);
        }
    }

    if (part == nullptr) {
        const float inv0 = (l0 == 0.0f) ? 0.0f : (1.0f / l0);
        const float inv1 = (l1 == 0.0f) ? 0.0f : (1.0f / l1);
        char * dst_ts = args.dst + (size_t) t * args.nbo2 + (size_t) s * args.nbo3;
        coop_store_lane_scaled(dst_ts + (size_t) h0 * args.nbo1, lane, acc0, inv0);
        coop_store_lane_scaled(dst_ts + (size_t) h1 * args.nbo1, lane, acc1, inv1);
    } else {
        float * base = part + ((size_t) (s * args.T + t) * (size_t) nsplit + (size_t) split) * COOP_PART_SIZE;
        coop_store_part_lane(base, h0, lane, acc0, m0, l0);
        coop_store_part_lane(base, h1, lane, acc1, m1, l1);
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 3: head-parallel split-K merge. Grid: (16, T, ns), Block: 256 threads (channel d).
// -------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(256, 4) k_coop_smqa_merge(
        const coop_smqa_args args,
        const float * __restrict__ part,
        const int nsplit) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int s = (int) blockIdx.z;
    const int d = (int) threadIdx.x;

    const float * base = part + (size_t) (s * args.T + t) * (size_t) nsplit * COOP_PART_SIZE;

    __shared__ float s_m[COOP_MAX_NSPLIT];
    __shared__ float s_l[COOP_MAX_NSPLIT];
    __shared__ float s_w[COOP_MAX_NSPLIT];
    __shared__ float s_M;
    __shared__ float s_den;

    if (d < 32) {
        const bool active = d < nsplit;
        const float mj = active ? base[(size_t) d * COOP_PART_SIZE + COOP_H * COOP_D + h] : -INFINITY;
        const float lj = active ? base[(size_t) d * COOP_PART_SIZE + COOP_H * COOP_D + COOP_H + h] : 0.0f;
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
        const float * p_col = base + (size_t) h * COOP_D + d;
        for (int j = 0; j < nsplit; ++j) {
            if (s_m[j] != -INFINITY) {
                num += s_w[j] * p_col[(size_t) j * COOP_PART_SIZE];
            }
        }
    }
    *(float *) (args.dst + (size_t) h * args.nbo1 + (size_t) t * args.nbo2 + (size_t) s * args.nbo3 + (size_t) d * sizeof(float)) =
        (den > 0.0f) ? (num / den) : 0.0f;
}

} // namespace

bool ggml_cuda_nano_smqa_coop_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!coop_smqa_enabled()) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE) {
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

    // Decode & verify regime (1 <= T <= 8); prefill T > 8 is handled by smqa-prefill-tc.
    if (T < 1 || T > COOP_MAX_T || topk < 1 || topk > 4096) {
        return false;
    }
    // Vector float4 stores into dst require 16-byte row alignment.
    if ((((uintptr_t) dst->data | dst->nb[1] | dst->nb[2] | dst->nb[3]) & 15u) != 0u) {
        return false;
    }

    coop_smqa_args args;
    args.q         = (const char *) q->data;    args.nbq1 = q->nb[1]; args.nbq2 = q->nb[2]; args.nbq3 = q->nb[3];
    args.k         = (const char *) k->data;    args.nbk1 = k->nb[1]; args.nbk3 = k->nb[3];
    args.v         = (const char *) v->data;    args.nbv1 = v->nb[1]; args.nbv3 = v->nb[3];
    args.body      = body ? (const char *) body->data : nullptr;
    args.idx       = (const char *) idx->data;  args.nbi1 = idx->nb[1]; args.nbi3 = idx->nb[3];
    args.desc      = (const char *) desc->data; args.nbd1 = desc->nb[1];
    args.dst       = (char *) dst->data;        args.nbo1 = dst->nb[1]; args.nbo2 = dst->nb[2]; args.nbo3 = dst->nb[3];
    std::memcpy(&args.scale, (const float *) dst->op_params + 0, sizeof(float));
    args.T         = T;
    args.topk      = topk;
    args.type_kv   = k->type;
    args.desc_len  = (int) desc->ne[0];
    args.k_rows    = (int) k->ne[1];
    args.k_span    = (int64_t) (k->ne[1] - 1) * (int64_t) k->nb[1] + (int64_t) ggml_row_size(k->type, COOP_D);
    args.v_span    = (int64_t) (v->ne[1] - 1) * (int64_t) v->nb[1] + (int64_t) ggml_row_size(v->type, COOP_D);
    args.group     = body ? dst->op_params[4] : 0;
    args.rec_bytes = body ? (int) ggml_sj_kvarn_rec_bytes(COOP_D, args.group, 4, 4) : 0;
    args.n_rec     = body ? (int) std::min<int64_t>(INT_MAX, (int64_t) ggml_nbytes(body) / args.rec_bytes) : 0;

    int P = 2;
    while (P < topk) {
        P <<= 1;
    }
    if (P > 4096) {
        return false;
    }

    if (!g_coop_logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[NANO-SMQA-COOP] cooperative SMEM MQA tile sharing engaged (device=%d, T=%d, ns=%d, topk=%d, kv=%s, sj_body=%d)\n",
                ctx.device, T, ns, topk, ggml_type_name(k->type), body != nullptr ? 1 : 0);
    }
    g_coop_runs.fetch_add(1, std::memory_order_relaxed);

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    ggml_cuda_pool_alloc<int32_t> sorted(ctx.pool(), (size_t) ns * T * P);
    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), (size_t) ns * T);

    {
        const int nth = std::min(1024, std::max(32, P / 2));
        k_coop_smqa_sort<<<dim3(T, ns), nth, (size_t) P * sizeof(int32_t), stream>>>(
                args, sorted.get(), counts.get(), P);
        CUDA_CHECK(cudaGetLastError());
    }

    const int Q = T * ns;
    int nsplit = 1;
    if (Q < 2 * nsm) {
        nsplit = std::min(COOP_MAX_NSPLIT, (2 * nsm + Q - 1) / Q);
        nsplit = std::min(nsplit, std::max(1, topk / 64));
    }

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (nsplit > 1) {
        part.alloc((size_t) Q * nsplit * COOP_PART_SIZE);
    }

    k_coop_smqa_tile<<<dim3(nsplit, T, ns), COOP_THREADS, 0, stream>>>(
            args, sorted.get(), counts.get(), P, nsplit, nsplit > 1 ? part.get() : nullptr);
    CUDA_CHECK(cudaGetLastError());

    if (nsplit > 1) {
        k_coop_smqa_merge<<<dim3(COOP_H, T, ns), 256, 0, stream>>>(args, part.get(), nsplit);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

#endif // NVIDIA CUDA
