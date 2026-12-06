// Multi-stream SJ-KVaRN 4/4 far attention at n_q = 1 (D = 256, GQA 6, scalar F32 body).
//
// Batches S in [2..8] independent KV streams (different lengths, separate ring/mask/descriptor planes)
// into one kernel launch and one parallel-block combine. Opt-in via GGML_SJKVARN_MS=1 (default OFF).

#include "fattn-sjkvarn-ms.cuh"
#include "cp-async.cuh"
#include "fattn-common.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "mma.cuh"
#include "ggml-inksj.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fattn_sj_kvarn_ms {

using namespace ggml_cuda_mma;

constexpr int D               = 256;
constexpr int NTC             = D / 16;          // 16 channel tiles per row
constexpr int NCOLS2          = 8;               // 8 head columns per warp (GQA 6 padded to 8)
constexpr int GQA             = 6;
constexpr int KW              = 4;               // 4 intra-block KV splits (NT = 1, 4 warps = 128 threads)
constexpr int UNIT            = 128;             // 128 positions per work unit
constexpr int NSTAGE_DEFAULT  = 2;               // 45,824 B smem -> 2 CTA/SM on sm_86

constexpr int STRIP_BYTES     = NTC*WARP_SIZE*4; // 2048 B per K or V strip
constexpr int META_BYTES      = 96;              // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK       = 2*STRIP_BYTES;
constexpr int META_VS         = META_KTOK + 32;
constexpr int META_VZ         = META_VS   + 32;
constexpr int STAGE_BYTES     = 2*STRIP_BYTES + META_BYTES; // 4192 B
constexpr int EXACT_ROW_BYTES = D*2;                        // 512 B
constexpr int EXACT_BYTES     = 16*EXACT_ROW_BYTES;         // 8192 B
constexpr int RMETA_KZ        = 2*D;
constexpr int RMETA_VCH       = 4*D;
constexpr int RMETA_BYTES     = 6*D;                        // 1536 B

constexpr int COL_STRIDE      = D + 4;
constexpr int SLOT_FLOATS     = NCOLS2*COL_STRIDE + 2*NCOLS2;
constexpr size_t SLOT_BYTES   = SLOT_FLOATS*sizeof(float);

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

// Scalar fields selected by switch(stream) avoid runtime-indexed param arrays, preventing local-memory copies.
struct sj_kvarn_ms_args {
    int32_t n_kv_0, n_kv_1, n_kv_2, n_kv_3, n_kv_4, n_kv_5, n_kv_6, n_kv_7;
    int32_t pb_0,   pb_1,   pb_2,   pb_3,   pb_4,   pb_5,   pb_6,   pb_7;
    int32_t desc_stride_i32;
    int32_t n_streams;
};

static __device__ __forceinline__ int32_t ms_select_n_kv(const sj_kvarn_ms_args & a, const int s) {
    switch (s) {
        case 0: return a.n_kv_0;
        case 1: return a.n_kv_1;
        case 2: return a.n_kv_2;
        case 3: return a.n_kv_3;
        case 4: return a.n_kv_4;
        case 5: return a.n_kv_5;
        case 6: return a.n_kv_6;
        default: return a.n_kv_7;
    }
}

static __device__ __forceinline__ int32_t ms_select_pb(const sj_kvarn_ms_args & a, const int s) {
    switch (s) {
        case 0: return a.pb_0;
        case 1: return a.pb_1;
        case 2: return a.pb_2;
        case 3: return a.pb_3;
        case 4: return a.pb_4;
        case 5: return a.pb_5;
        case 6: return a.pb_6;
        default: return a.pb_7;
    }
}

static __host__ __forceinline__ void ms_set_stream_args(sj_kvarn_ms_args & a, const int s, const int32_t n_kv, const int32_t pb) {
    switch (s) {
        case 0: a.n_kv_0 = n_kv; a.pb_0 = pb; break;
        case 1: a.n_kv_1 = n_kv; a.pb_1 = pb; break;
        case 2: a.n_kv_2 = n_kv; a.pb_2 = pb; break;
        case 3: a.n_kv_3 = n_kv; a.pb_3 = pb; break;
        case 4: a.n_kv_4 = n_kv; a.pb_4 = pb; break;
        case 5: a.n_kv_5 = n_kv; a.pb_5 = pb; break;
        case 6: a.n_kv_6 = n_kv; a.pb_6 = pb; break;
        default: a.n_kv_7 = n_kv; a.pb_7 = pb; break;
    }
}

static constexpr __host__ __device__ __forceinline__ size_t split_bytes(const int nstage) {
    return (size_t) nstage*STAGE_BYTES + 2*RMETA_BYTES;
}

static constexpr __host__ __device__ __forceinline__ size_t ring_bytes(const int nstage) {
    return (size_t) KW * split_bytes(nstage);
}

static __host__ __forceinline__ size_t shared_bytes(const int nstage) {
    return std::max(ring_bytes(nstage), (size_t) (KW/2)*SLOT_BYTES);
}

static __device__ __forceinline__ float * slot_acc (float * base, const int slot) { return base + slot*SLOT_FLOATS; }
static __device__ __forceinline__ float * slot_meta(float * base, const int slot) { return base + slot*SLOT_FLOATS + NCOLS2*COL_STRIDE; }

static __device__ __forceinline__ half2 u32_as_half2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

static __device__ __forceinline__ uint32_t lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return (x & mask) | magic;
#else
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
#endif
}

static __device__ __forceinline__ void raw_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ r) {
    const uint32_t y = x >> 8;
    r[0] = u32_as_half2(lop3_and_or(x, 0x000F000FU, magic));
    r[1] = u32_as_half2(lop3_and_or(x, 0x00F000F0U, magic));
    r[2] = u32_as_half2(lop3_and_or(y, 0x000F000FU, magic));
    r[3] = u32_as_half2(lop3_and_or(y, 0x00F000F0U, magic));
}

static __device__ __forceinline__ void decode_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ q) {
    const half2 m1024 = make_half2(1024.0f, 1024.0f);
    const half2 c16   = make_half2(0.0625f, 0.0625f);
    const half2 m64   = make_half2(-64.0f, -64.0f);
    half2 r[4];
    raw_pairs(x, magic, r);
    q[0] = __hsub2(r[0], m1024);
    q[1] = __hfma2(r[1], c16, m64);
    q[2] = __hsub2(r[2], m1024);
    q[3] = __hfma2(r[3], c16, m64);
}

static __device__ __forceinline__ void cp_async_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int n>
static __device__ __forceinline__ void cp_async_wait_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int NSTAGE, bool rot>
__launch_bounds__(WARP_SIZE*KW, 2)
static __global__ void flash_attn_ext_sj_kvarn_ms(
        const char    * __restrict__ Q,
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const char    * __restrict__ mask,
        float         * __restrict__ dst,
        float2        * __restrict__ dst_meta,
        float         * __restrict__ lse,
        const float                  scale,
        const int32_t ne02, const int32_t nb02, const int64_t nb03,
        const int32_t ne12, const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int64_t nb33,
        const char    * __restrict__ sj_kvarn_body,
        const int32_t * __restrict__ sj_kvarn_desc,
        const sj_kvarn_ms_args       args) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char smem[];

    const int lane      = threadIdx.x;
    const int kw        = threadIdx.y;
    const int stream    = (int) blockIdx.z / ne12;
    const int z_KV      = (int) blockIdx.z % ne12;
    const int head0     = z_KV * GQA;
    const int pb_stream = ms_select_pb(args, stream);

    // Blocks past this stream's active split count exit immediately with a neutral partial.
    if ((int) blockIdx.y >= pb_stream) {
        if (kw == 0) {
            const size_t row_stream = (size_t) stream * ne02;
#pragma unroll
            for (int l = 0; l < 4; l += 2) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2*(lane & 3) + e;
                    if (col < GQA) {
                        float * out = dst + ((row_stream + head0 + col)*gridDim.y + blockIdx.y)*D;
#pragma unroll
                        for (int c = 0; c < NTC; ++c) {
                            const int d = 16*c + (lane >> 2) + 8*(l >> 1);
                            out[d] = 0.0f;
                        }
                    }
                }
            }
            if (lane < 4) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2*lane + e;
                    if (col < GQA) {
                        dst_meta[(row_stream + head0 + col)*gridDim.y + blockIdx.y] = make_float2(-FLT_MAX/2, 0.0f);
                    }
                }
            }
        }
        return;
    }

    const int  hcol   = lane >> 2;
    const bool hvalid = hcol < GQA;

    const char    * Q_s    = Q + (size_t) stream*nb03;
    const char    * K_s    = K + (size_t) stream*nb13;
    const char    * V_s    = V + (size_t) stream*nb23;
    const half    * mrow_h = (const half *) (mask + (size_t) stream*nb33);
    const int32_t * desc_s = sj_kvarn_desc + (size_t) stream*args.desc_stride_i32;
    const int       n_kv_s = ms_select_n_kv(args, stream);

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, desc_s, z_KV, D, 4, 4, nb12, nb22);
    const int G16 = kv.G / 16;

    const int nsplit    = pb_stream * KW;
    const int split     = (int) blockIdx.y * KW + kw;
    const int n_ex_sink = min(kv.S, n_kv_s) / 16;
    const int sb0       = kv.S / 16;
    const int sb1       = kv.B > kv.S ? max(sb0, min(kv.B, n_kv_s) / 16) : sb0;
    const int nbody     = sb1 - sb0;
    const int s_lo      = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi      = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);
    const int far_end   = desc_s[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_start  = kv.B > kv.S ? kv.B : min(kv.S, n_kv_s);
    const int ex_end    = far_end > 0 ? min(n_kv_s, max(ex_start, 16*((far_end + 15)/16))) : n_kv_s;
    const int n_ex      = n_ex_sink + max(0, ex_end - ex_start) / 16;

    const float * Qf = (const float *) (Q_s + (size_t) (head0 + (hvalid ? hcol : 0))*nb02);
    const char  * Kh = K_s + (size_t) z_KV*nb12;
    const char  * Vh = V_s + (size_t) z_KV*nb22;

    static_assert(NSTAGE*STAGE_BYTES >= EXACT_BYTES, "ring must hold one exact strip");
    char * ring  = smem + (size_t) kw*split_bytes(NSTAGE);
    char * rmeta = ring + NSTAGE*STAGE_BYTES;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE*STAGE_BYTES;

    const uint32_t magic = 0x64006400U;

    T_B   qp[NTC];
    float c_r[2]    = {0.0f, 0.0f};
    T_C   acc[NTC];
    float kq_max[2] = {-FLT_MAX/2, -FLT_MAX/2};
    float kq_sum[2] = {0.0f, 0.0f};
    float ps[2]     = {0.0f, 0.0f};
    float pz[2]     = {0.0f, 0.0f};

    auto load_q = [&](const int c, float2 & q0, float2 & q1) {
        if (hvalid) {
            q0 = *(const float2 *) (Qf + 16*c + 2*(lane & 3));
            q1 = *(const float2 *) (Qf + 16*c + 2*(lane & 3) + 8);
            q0.x *= scale; q0.y *= scale; q1.x *= scale; q1.y *= scale;
        } else {
            q0 = make_float2(0.0f, 0.0f);
            q1 = make_float2(0.0f, 0.0f);
        }
    };

    auto setup_body = [&](const char * rm) {
        const uint2 * ks2 = (const uint2 *) (rm            + 2*(lane & 3)*(D/4));
        const uint2 * kz2 = (const uint2 *) (rm + RMETA_KZ + 2*(lane & 3)*(D/4));
        float cr = 0.0f;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            const uint2 ks = ks2[c];
            const uint2 kz = kz2[c];
            float2 q0, q1;
            load_q(c, q0, q1);
            const half2 ks0 = u32_as_half2(ks.x), ks1 = u32_as_half2(ks.y);
            const float2 kz0 = __half22float2(u32_as_half2(kz.x));
            const float2 kz1 = __half22float2(u32_as_half2(kz.y));
            qp[c].x[0] = __hmul2(__floats2half2_rn(q0.x, q0.y), ks0);
            qp[c].x[1] = __hmul2(__floats2half2_rn(q1.x, q1.y), ks1);
            cr += q0.x*kz0.x + q0.y*kz0.y + q1.x*kz1.x + q1.y*kz1.y;
        }
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 1, WARP_SIZE);
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 2, WARP_SIZE);
        c_r[0] = __shfl_sync(0xFFFFFFFF, cr, 8*(lane & 3),     WARP_SIZE);
        c_r[1] = __shfl_sync(0xFFFFFFFF, cr, 8*(lane & 3) + 4, WARP_SIZE);
    };

    auto setup_exact = [&]() {
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            float2 q0, q1;
            load_q(c, q0, q1);
            qp[c].x[0] = __floats2half2_rn(q0.x, q0.y);
            qp[c].x[1] = __floats2half2_rn(q1.x, q1.y);
        }
        c_r[0] = 0.0f;
        c_r[1] = 0.0f;
    };

    auto record_change = [&](const char * rec_old, const char * rec_new) {
        if (rec_old != nullptr) {
            float p0s = ps[0] + __shfl_xor_sync(0xFFFFFFFF, ps[0], 4, WARP_SIZE);
            float p1s = ps[1] + __shfl_xor_sync(0xFFFFFFFF, ps[1], 4, WARP_SIZE);
            float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 4, WARP_SIZE);
            float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 4, WARP_SIZE);
#pragma unroll
            for (int off = 8; off < WARP_SIZE; off <<= 1) {
                p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, off, WARP_SIZE);
                p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, off, WARP_SIZE);
                z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
            }
            const float lo0 = z0s - 1024.0f*p0s,       lo1 = z1s - 1024.0f*p1s;
            const float hi0 = 16.0f*z0s - 1024.0f*p0s, hi1 = 16.0f*z1s - 1024.0f*p1s;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] += lo0; acc[c].x[1] += lo1; acc[c].x[2] += hi0; acc[c].x[3] += hi1;
            }
            ps[0] = 0.0f; ps[1] = 0.0f;
            pz[0] = 0.0f; pz[1] = 0.0f;
        }
        const uint32_t * vo = rec_old != nullptr ? (const uint32_t *) (rec_old + RMETA_VCH + 2*((lane >> 2)*(D/8))) : nullptr;
        const uint32_t * vn = rec_new != nullptr ? (const uint32_t *) (rec_new + RMETA_VCH + 2*((lane >> 2)*(D/8))) : nullptr;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            float r_lo = 1.0f, r_hi = 1.0f;
            if (vo != nullptr) {
                const float2 v = __half22float2(u32_as_half2(vo[c]));
                r_lo = v.x; r_hi = 0.0625f*v.y;
            }
            if (vn != nullptr) {
                const float2 v = __half22float2(u32_as_half2(vn[c]));
                r_lo = __fdividef(r_lo, v.x); r_hi = __fdividef(r_hi, 0.0625f*v.y);
            }
            acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo; acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
        }
    };

    auto softmax = [&](T_C & kq) -> T_B {
        float mx0 = fmaxf(kq.x[0], kq.x[2]);
        float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, off, WARP_SIZE));
        }
        const float nm0 = fmaxf(kq_max[0], mx0);
        const float nm1 = fmaxf(kq_max[1], mx1);
        const bool changed = nm0 != kq_max[0] || nm1 != kq_max[1];
        if (__any_sync(0xFFFFFFFF, changed)) {
            const float sc0 = expf(kq_max[0] - nm0);
            const float sc1 = expf(kq_max[1] - nm1);
            kq_max[0] = nm0;
            kq_max[1] = nm1;
            kq_sum[0] *= sc0;
            kq_sum[1] *= sc1;
            ps[0] *= sc0; ps[1] *= sc1;
            pz[0] *= sc0; pz[1] *= sc1;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] *= sc0; acc[c].x[1] *= sc1; acc[c].x[2] *= sc0; acc[c].x[3] *= sc1;
            }
        }
        kq.x[0] = expf(kq.x[0] - nm0);
        kq.x[1] = expf(kq.x[1] - nm1);
        kq.x[2] = expf(kq.x[2] - nm0);
        kq.x[3] = expf(kq.x[3] - nm1);
        kq_sum[0] += kq.x[0] + kq.x[2];
        kq_sum[1] += kq.x[1] + kq.x[3];
        return get_transposed(get_half2(kq));
    };

    auto issue = [&](const int g, const int sl, const int stage, const bool with_meta) {
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl*STRIP_BYTES;
        const char * vs  = ks + kv.v_payload;
        const uint32_t dst_s = ring_s + stage*STAGE_BYTES;

        if (with_meta) {
            const uint32_t dst_m = rmeta_s + (g & 1)*RMETA_BYTES;
#pragma unroll
            for (int q = lane; q < RMETA_VCH/16; q += WARP_SIZE) {
                cp_async_cg_16<0>(dst_m + 16*q, rec + kv.k_scale + 16*q);
            }
#pragma unroll
            for (int q = lane; q < (RMETA_BYTES - RMETA_VCH)/16; q += WARP_SIZE) {
                cp_async_cg_16<0>(dst_m + RMETA_VCH + 16*q, rec + kv.v_ch + 16*q);
            }
        }
#pragma unroll
        for (int q = lane; q < STRIP_BYTES/16; q += WARP_SIZE) {
            cp_async_cg_16<0>(dst_s + 16*q, ks + 16*q);
        }
#pragma unroll
        for (int q = lane; q < STRIP_BYTES/16; q += WARP_SIZE) {
            cp_async_cg_16<0>(dst_s + STRIP_BYTES + 16*q, vs + 16*q);
        }
        if (lane < 6) {
            const int half_off = 16*(lane & 1);
            const char * src = lane < 2 ? rec + kv.k_tok   + sl*32 + half_off
                             : lane < 4 ? rec + kv.v_scale + sl*32 + half_off
                             :            rec + kv.v_zero  + sl*32 + half_off;
            cp_async_cg_16<0>(dst_s + 2*STRIP_BYTES + 16*lane, src);
        }
        cp_async_commit();
    };

    auto issue_exact = [&](const char * rows, const size_t nb, const int type) {
        const float tq6_mag = type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
        for (int q = lane; q < EXACT_BYTES/16; q += WARP_SIZE) {
            const int r = q / (EXACT_ROW_BYTES/16);
            const int j = q % (EXACT_ROW_BYTES/16);
            if (type != GGML_TYPE_F16) {
                half2 * out = (half2 *) (ring + r*EXACT_ROW_BYTES + 16*(j ^ (r & 7)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r*nb, 4*j + i, type, tq6_mag);
                }
            } else {
                cp_async_cg_16<0>(ring_s + r*EXACT_ROW_BYTES + 16*(j ^ (r & 7)), rows + (size_t) r*nb + 16*j);
            }
        }
        cp_async_commit();
    };

    auto exact_word = [&](const int r, const int cp) -> uint32_t {
        return *(const uint32_t *) (ring + r*EXACT_ROW_BYTES + 16*((cp >> 2) ^ (r & 7)) + 4*(cp & 3));
    };

    int gi = 0, sli = 0;
    if (s_lo < s_hi) {
        const int off0 = 16*s_lo - kv.S;
        gi  = off0 / kv.G;
        sli = (off0 - gi*kv.G) / 16;
    }
    int gc = gi, slc = sli, p0c = 16*s_lo;
    int stage_i = 0, stage_c = 0;

#pragma unroll
    for (int i = 0; i < NSTAGE - 1; ++i) {
        if (s_lo + i < s_hi) {
            issue(gi, sli, stage_i, i == 0 || sli == 0);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
    }

    int cur_id = INT_MIN;
    const char * cur_rm = nullptr;

    for (int s = s_lo; s < s_hi; ++s) {
        if (s + NSTAGE - 1 < s_hi) {
            issue(gi, sli, stage_i, sli == 0);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
        cp_async_wait_group<NSTAGE - 1>();
        __syncwarp();

        const int id = gc;
        const char * rm = rmeta + (gc & 1)*RMETA_BYTES;
        if (id != cur_id) {
            if (cur_id != INT_MIN) {
                record_change(cur_rm, rm);
            }
            setup_body(rm);
            cur_id = id;
            cur_rm = rm;
        }

        const char * st = ring + stage_c*STAGE_BYTES;
        const uint32_t * kwp = (const uint32_t *) st + lane;
        const uint32_t * vwp = (const uint32_t *) (st + STRIP_BYTES) + lane;

        T_C kq;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
            decode_pairs(kwp[c*WARP_SIZE], magic, a.x);
            mma(kq, a, qp[c]);
        }

        const half * ktok = (const half *) (st + META_KTOK);
        const half * vsh  = (const half *) (st + META_VS);
        const half * vzh  = (const half *) (st + META_VZ);
        const float tok0  = __half2float(ktok[lane >> 2]);
        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
        const float mk0   = __half2float(mrow_h[p0c + (lane >> 2)]);
        const float mk1   = __half2float(mrow_h[p0c + (lane >> 2) + 8]);
        kq.x[0] = tok0*(kq.x[0] + c_r[0]) + mk0;
        kq.x[1] = tok0*(kq.x[1] + c_r[1]) + mk0;
        kq.x[2] = tok1*(kq.x[2] + c_r[0]) + mk1;
        kq.x[3] = tok1*(kq.x[3] + c_r[1]) + mk1;

        T_B P = softmax(kq);

        const half2 vs_b0 = *(const half2 *) (vsh + 2*(lane & 3));
        const half2 vs_b1 = *(const half2 *) (vsh + 2*(lane & 3) + 8);
        P.x[0] = __hmul2(P.x[0], vs_b0);
        P.x[1] = __hmul2(P.x[1], vs_b1);
        const half2 vs_c = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);
        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
        const float2 pe0 = __half22float2(__hmul2(make_half2(kq.x[0], kq.x[2]), vs_c));
        const float2 pe1 = __half22float2(__hmul2(make_half2(kq.x[1], kq.x[3]), vs_c));
        ps[0] += pe0.x + pe0.y;
        ps[1] += pe1.x + pe1.y;
        pz[0] += kq.x[0]*vz_c.x + kq.x[2]*vz_c.y;
        pz[1] += kq.x[1]*vz_c.x + kq.x[3]*vz_c.y;

#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
            raw_pairs(vwp[c*WARP_SIZE], magic, a.x);
            mma(acc[c], a, P);
        }

        __syncwarp();
        p0c += 16;
        if (++slc == G16) { slc = 0; ++gc; }
        stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
    }

    if (cur_id != INT_MIN) {
        record_change(cur_rm, nullptr);
    }
    cp_async_wait_all();
    __syncwarp();

    if (split < n_ex) {
        setup_exact();
    }

    auto exact_kq = [&](const int p0) -> T_B {
        T_C kq;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = (lane >> 2) + 8*(l & 1);
                const int cp  = 8*c + 4*(l >> 1) + (lane & 3);
                a.x[l] = u32_as_half2(exact_word(row, cp));
            }
            mma(kq, a, qp[c]);
        }
        const float mk0 = __half2float(mrow_h[p0 + (lane >> 2)]);
        const float mk1 = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
        kq.x[0] += mk0; kq.x[1] += mk0;
        kq.x[2] += mk1; kq.x[3] += mk1;
        return softmax(kq);
    };

    auto exact_pv = [&](const T_B & P) {
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = 8*(l >> 1) + (lane >> 2);
                const int cp  = 8*c + 4*(l & 1) + (lane & 3);
                a.x[l] = ggml_cuda_movmatrix(u32_as_half2(exact_word(row, cp)));
            }
            mma(acc[c], a, P);
        }
    };

    auto exact_p0   = [&](const int e)  { return e < n_ex_sink ? 16*e : ex_start + 16*(e - n_ex_sink); };
    auto exact_row0 = [&](const int p0) { return p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap; };

    // At NSTAGE=2, split_bytes(2) - EXACT_BYTES = 3264 B < 3328 B (16 TQ6_0 rows), so exact strips take the direct path.
    for (int e = split; e < n_ex; e += nsplit) {
        const int p0 = exact_p0(e);
        const int row0 = exact_row0(p0);
        const bool f16_sink = p0 < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, nb11, row0, false) : Kh + (size_t) row0*nb11;
        const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, nb21, row0, true)  : Vh + (size_t) row0*nb21;

        issue_exact(Kr, f16_sink ? kv.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k);
        cp_async_wait_all();
        __syncwarp();
        const T_B P = exact_kq(p0);

        __syncwarp();
        issue_exact(Vr, f16_sink ? kv.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v);
        cp_async_wait_all();
        __syncwarp();
        exact_pv(P);
        __syncwarp();
    }

#pragma unroll
    for (int off = 4; off < WARP_SIZE; off <<= 1) {
        kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], off, WARP_SIZE);
        kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], off, WARP_SIZE);
    }

    float * smem_combine = (float *) smem;
    __syncthreads();
    for (int hf = KW/2; hf >= 1; hf >>= 1) {
        if (kw >= hf && kw < 2*hf) {
            const int slot = kw - hf;
            float * a = slot_acc (smem_combine, slot);
            float * m = slot_meta(smem_combine, slot);
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int col = 2*(lane & 3) + (l & 1);
                    const int d   = 16*c + (lane >> 2) + 8*(l >> 1);
                    a[col*COL_STRIDE + d] = acc[c].x[l];
                }
            }
            if (lane < 4) {
                m[2*(2*lane + 0) + 0] = kq_max[0]; m[2*(2*lane + 0) + 1] = kq_sum[0];
                m[2*(2*lane + 1) + 0] = kq_max[1]; m[2*(2*lane + 1) + 1] = kq_sum[1];
            }
        }
        __syncthreads();
        if (kw < hf) {
            const int slot = kw;
            const float * a = slot_acc (smem_combine, slot);
            const float * m = slot_meta(smem_combine, slot);
            const float om0 = m[2*(2*(lane & 3) + 0) + 0], os0 = m[2*(2*(lane & 3) + 0) + 1];
            const float om1 = m[2*(2*(lane & 3) + 1) + 0], os1 = m[2*(2*(lane & 3) + 1) + 1];
            const float nm0 = fmaxf(kq_max[0], om0), nm1 = fmaxf(kq_max[1], om1);
            const float sa0 = expf(kq_max[0] - nm0), sb0 = expf(om0 - nm0);
            const float sa1 = expf(kq_max[1] - nm1), sb1 = expf(om1 - nm1);
            kq_max[0] = nm0; kq_max[1] = nm1;
            kq_sum[0] = sa0*kq_sum[0] + sb0*os0;
            kq_sum[1] = sa1*kq_sum[1] + sb1*os1;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int col = 2*(lane & 3) + (l & 1);
                    const int d   = 16*c + (lane >> 2) + 8*(l >> 1);
                    const float sa = (l & 1) ? sa1 : sa0;
                    const float sb = (l & 1) ? sb1 : sb0;
                    acc[c].x[l] = sa*acc[c].x[l] + sb*a[col*COL_STRIDE + d];
                }
            }
        }
        __syncthreads();
    }

    if (kw != 0) {
        return;
    }

    const bool single = gridDim.y == 1;
    const size_t row_stream = (size_t) ((int) blockIdx.z / ne12) * ne02;
    if (single && lse != nullptr && lane < 4) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2*lane + e;
            if (col < GQA) {
                lse[row_stream + head0 + col] = kq_sum[e] > 0.0f ? kq_max[e] + logf(kq_sum[e]) : -INFINITY;
            }
        }
    }
    if constexpr (rot) {
        if (single) {
            const float inv0 = kq_sum[0] > 0.0f ? 1.0f/kq_sum[0] : 0.0f;
            const float inv1 = kq_sum[1] > 0.0f ? 1.0f/kq_sum[1] : 0.0f;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    acc[c].x[l] *= (l & 1) ? inv1 : inv0;
                }
            }
            sj_kvarn_rot256_frag<T_C, NTC>(acc, lane);
            kq_sum[0] = 1.0f;
            kq_sum[1] = 1.0f;
        }
    }
#pragma unroll
    for (int l = 0; l < 4; l += 2) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2*(lane & 3) + e;
            if (col >= GQA) {
                continue;
            }
            const float inv = single ? (kq_sum[e] > 0.0f ? 1.0f/kq_sum[e] : 0.0f) : 1.0f;
            float * out = dst + ((row_stream + head0 + col)*gridDim.y + blockIdx.y)*D;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int d = 16*c + (lane >> 2) + 8*(l >> 1);
                out[d] = acc[c].x[l + e]*inv;
            }
        }
    }
    if (!single && lane < 4) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2*lane + e;
            if (col < GQA) {
                dst_meta[(row_stream + head0 + col)*gridDim.y + blockIdx.y] = make_float2(kq_max[e], kq_sum[e]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, dst, dst_meta, lse, scale, ne02, nb02, nb03, ne12, nb11, nb12, nb13, nb21, nb22, nb23,
                     nb33, sj_kvarn_body, sj_kvarn_desc, args);
    NO_DEVICE_CODE;
#endif
}

static bool ms_env_nonzero(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

static bool ms_env_truthy_explicit(const char * name) {
    const char * e = getenv(name);
    if (e == nullptr || *e == '\0') {
        return false;
    }
    std::string w(e);
    for (char & c : w) {
        c = (char) tolower((unsigned char) c);
    }
    return w == "1" || w == "on" || w == "true" || w == "yes";
}

static bool ms_env_enabled() {
    return ms_env_nonzero("GGML_SJKVARN_MS");
}

static bool ms_rot_separate_env() {
    return ms_env_nonzero("GGML_SJKVARN_FUSED_ROT_SEPARATE");
}

// Guard parity: decline under every env/opt-in that disables or reroutes the stock 4/4 direct/stream path.
static bool ms_decline_envs() {
    if (getenv("GGML_SJKVARN_NO_DIRECT") != nullptr) {
        return true;
    }
    if (ms_env_nonzero("GGML_SJKVARN_V16") ||
            ms_env_nonzero("GGML_SJKVARN_W8") ||
            ms_env_nonzero("GGML_SJKVARN_COMPACT") ||
            ms_env_truthy_explicit("GGML_SJKVARN_COMPACT_OCC") ||
            ms_env_truthy_explicit("GGML_SJKVARN_COMPACT_W78") ||
            ms_env_nonzero("GGML_SJKVARN_COMPACT8W") ||
            ms_env_nonzero("GGML_SJKVARN_KQX") ||
            ms_env_truthy_explicit("GGML_SJKVARN_COMPACT16") ||
            ms_env_truthy_explicit("GGML_SJKVARN_ROWSPLIT") ||
            ms_env_nonzero("GGML_SJKVARN_MU_SPLIT") ||
            ms_env_nonzero("GGML_SJKVARN_DIRECT_VERIFY") ||
            ms_env_nonzero("GGML_SJKVARN_STREAM_PV16") ||
            ms_env_nonzero("GGML_SJKVARN_STREAM_I8QK") ||
            getenv("GGML_SJKVARN_DIRECT_KW8") != nullptr ||
            ms_env_nonzero("GGML_SJKVARN_DIRECT_NSTAGE") ||
            ms_env_nonzero("GGML_SJKVARN_DIRECT_STABLE") ||
            ms_env_nonzero("GGML_SJKVARN_TILE_SKIP") ||
            ms_env_nonzero("GGML_SJKVARN_LIVE_RECORDS")) {
        return true;
    }
    if (const char * e = getenv("GGML_SJKVARN_LIVE_STRIPS"); e != nullptr && *e != '\0' && atoi(e) > 0) {
        return true;
    }
    if (const char * e = getenv("GGML_CUDA_SJ_FILL"); e != nullptr && strcmp(e, "1") == 0) {
        return true;
    }
    if (const char * e = getenv("GGML_SJKVARN_DIRECT_STREAM_MAX"); e != nullptr && *e != '\0' && atoi(e) < 1) {
        return true;
    }
    return false;
}

template <int NSTAGE, bool rot>
static const void * ms_kernel_ptr(const int id) {
    const void * fn = reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_ms<NSTAGE, rot>);
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {false};
    if (id >= 0 && id < GGML_CUDA_MAX_DEVICES && !initialized[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        initialized[id] = true;
    }
    return fn;
}

template <int NSTAGE, bool rot>
static int ms_ctas_per_sm(const int id) {
    if (id < 0 || id >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES];
    const int v = cached[id].load(std::memory_order_relaxed);
    if (v != 0) {
        return v - 1;
    }
    const size_t shared = shared_bytes(NSTAGE);
    int blocks = 0;
    if (shared <= ggml_cuda_info().devices[id].smpbo) {
        const int prev_dev = ggml_cuda_get_device();
        if (prev_dev != id) {
            ggml_cuda_set_device(id);
        }
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, ms_kernel_ptr<NSTAGE, rot>(id), WARP_SIZE*KW, shared));
        if (prev_dev != id) {
            ggml_cuda_set_device(prev_dev);
        }
    }
    cached[id].store(blocks + 1, std::memory_order_relaxed);
    return blocks;
}

static bool ms_guard_check(const int cc, const ggml_tensor * dst, int32_t * n_kv_out, int32_t & ns_out, int32_t & max_nkv_out) {
    if (!ms_env_enabled() || ms_decline_envs()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !cp_async_available(cc) || !turing_mma_available(cc)) {
        return false;
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr || ggml_cuda_fattn_sj_live_force) {
        return false;
    }
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[5] == nullptr || dst->src[6] == nullptr) {
        return false;
    }
    int32_t n_kv_s[GGML_SJKVARN_MAX_STREAMS] = {};
    const int32_t ns = ggml_flash_attn_ext_get_sj_kvarn_streams(dst, n_kv_s, GGML_SJKVARN_MAX_STREAMS);
    if (ns < 2 || ns > GGML_SJKVARN_MAX_STREAMS) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * body = dst->src[5];
    const ggml_tensor * desc = dst->src[6];
    const ggml_tensor * lse  = ggml_flash_attn_ext_get_lse(dst);

    // Guard 1: n_q == 1 and stream dimensions
    if (Q->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != ns) {
        return false;
    }

    // Guard 2: one-stream 4/4 direct route exclusions
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
            ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 4) > 0 ||
            ggml_flash_attn_ext_get_lsa_block(dst) > 0 ||
            ggml_flash_attn_ext_get_lsa_vk(dst) ||
            dst->src[4] != nullptr || dst->src[7] != nullptr || dst->src[8] != nullptr ||
            (dst->src[9] != nullptr && lse == nullptr) ||
            ggml_flash_attn_ext_get_row_groups(dst) != 0) {
        return false;
    }
    if (body->buffer != nullptr) {
        const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(body->buffer);
        if (ggml_cuda_qsa_resident_is_buft(buft) || ggml_cuda_qsa_clock_is_buft(buft)) {
            return false;
        }
    }
    if (ggml_cuda_qsa_strip_body(body)) {
        return false;
    }
    if (body->data != nullptr && (reinterpret_cast<uintptr_t>(ggml_cuda_qsa_resident_body(body)) & 3) != 0) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // Guard 3: shapes, types, per-stream lengths, and pointer/stride alignments
    if (Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || dst->ne[0] != D ||
            Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || dst->ne[1] != Q->ne[2] ||
            K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] != GQA*K->ne[2]) {
        return false;
    }
    if (lse != nullptr && (lse->type != GGML_TYPE_F32 || !ggml_is_contiguous(lse) ||
            lse->ne[0] != Q->ne[2] || lse->ne[1] != Q->ne[1] || lse->ne[2] != ns || lse->ne[3] != 1)) {
        return false;
    }
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) ||
            (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_TQ6_0)) {
        return false;
    }
    if (K->ne[3] != ns || V->ne[3] != ns || mask == nullptr || mask->ne[3] != ns ||
            mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[1] < Q->ne[1] ||
            desc->type != GGML_TYPE_I32 || desc->ne[0] < GGML_SJKVARN_DESC_N_ENTRIES ||
            desc->ne[1] != ns || desc->ne[2] != 1 || desc->ne[3] != 1 ||
            body->type != GGML_TYPE_I8 || !ggml_is_contiguous(body)) {
        return false;
    }

    int32_t max_nkv = 0;
    for (int32_t s = 0; s < ns; ++s) {
        if (n_kv_s[s] <= 0 || n_kv_s[s] % 64 != 0) {
            return false;
        }
        if (n_kv_s[s] > max_nkv) {
            max_nkv = n_kv_s[s];
        }
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad < max_nkv || n_kv_pad % 64 != 0 || mask->ne[0] < max_nkv) {
        return false;
    }

    // Alignments assumed by kernel loads (matching stock direct_supported):
    //   Q: 16 B (float2 loads + rot256 Q pre-pass)
    //   K/V: 16 B for F16 (cp.async 16 B), 4 B for Q8_0/TQ6_0 (cp.async 4 B + half2 ring loader)
    //   mask: 16 B on data, view_offs, nb[1], nb[3] (parity with fattn-sjkvarn-direct.cuh:938)
    //   body: 16 B (cp.async 16 B)
    //   desc: 4 B (int32)
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || Q->nb[3] % 16 != 0 ||
            Q->view_offs % 16 != 0 || (Q->data != nullptr && ((uintptr_t) Q->data % 16) != 0)) {
        return false;
    }
    for (const ggml_tensor * kv : {K, V}) {
        const size_t align = kv->type == GGML_TYPE_F16 ? 16 : 4;
        if (kv->nb[0] != ggml_type_size(kv->type) || kv->nb[1] % align != 0 || kv->nb[2] % align != 0 ||
                kv->nb[3] % align != 0 || kv->view_offs % align != 0 ||
                (kv->data != nullptr && ((uintptr_t) kv->data % align) != 0)) {
            return false;
        }
    }
    if (mask->nb[0] != sizeof(half) || mask->nb[1] % 16 != 0 || mask->nb[3] % 16 != 0 ||
            mask->view_offs % 16 != 0 || (mask->data != nullptr && ((uintptr_t) mask->data % 16) != 0)) {
        return false;
    }
    if (body->view_offs % 16 != 0 || (body->data != nullptr && ((uintptr_t) body->data % 16) != 0)) {
        return false;
    }
    if (desc->nb[0] != sizeof(int32_t) || desc->nb[1] % sizeof(int32_t) != 0 ||
            desc->view_offs % sizeof(int32_t) != 0 || (desc->data != nullptr && ((uintptr_t) desc->data % sizeof(int32_t)) != 0)) {
        return false;
    }

    if (n_kv_out != nullptr) {
        memcpy(n_kv_out, n_kv_s, (size_t) ns*sizeof(int32_t));
    }
    ns_out      = ns;
    max_nkv_out = max_nkv;
    return true;
}

static int ms_compute_pb(
        const int nsm, const int occ, const int ne12,
        const int32_t * n_kv_s, const int ns, const int32_t max_nkv,
        int32_t * pb_s_out) {
    const int ntiles_KV = std::max(1, (max_nkv + UNIT - 1) / UNIT);
    int64_t sum_nkv = 0;
    for (int s = 0; s < ns; ++s) {
        sum_nkv += n_kv_s[s];
    }
    const int ntiles_eff = std::max(ne12, (int) llround((double) ne12 * (double) sum_nkv / (double) max_nkv));
    int parallel_blocks = std::min(occ, ntiles_KV);
    const int blocks_per_wave = nsm * occ;
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int pb_test = parallel_blocks; pb_test <= ntiles_KV; ++pb_test) {
        const int nblocks_total = ntiles_eff * pb_test;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int efficiency_percent = 100 * nblocks_total / (nwaves * blocks_per_wave);
        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (efficiency_percent > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = efficiency_percent;
            parallel_blocks = pb_test;
        }
    }
    int pb_max = 1;
    for (int s = 0; s < ns; ++s) {
        const int ntiles_s = std::max(1, (n_kv_s[s] + UNIT - 1) / UNIT);
        int pbs = (int) std::ceil((double) parallel_blocks * (double) n_kv_s[s] / (double) max_nkv);
        pbs = std::max(1, std::min(pbs, std::min(parallel_blocks, ntiles_s)));
        pb_s_out[s] = pbs;
        if (pbs > pb_max) {
            pb_max = pbs;
        }
    }
    return pb_max;
}

template <int NSTAGE, bool rot>
static void ms_launch(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_tensor * Q,
        const int32_t * n_kv_s,
        const int32_t ns,
        const int32_t max_nkv,
        const int ctas) {
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * body = dst->src[5];
    const ggml_tensor * desc = dst->src[6];
    ggml_tensor       * lse  = ggml_flash_attn_ext_get_lse(dst);

    const int id  = ctx.device;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const size_t shared = shared_bytes(NSTAGE);

    int32_t pb_arr[GGML_SJKVARN_MAX_STREAMS] = {};
    int parallel_blocks = ms_compute_pb(nsm, ctas, (int) K->ne[2], n_kv_s, ns, max_nkv, pb_arr);
    if (ggml_cuda_sj_wavefill_enabled()) {
        const int pb_before = parallel_blocks;
        int active_before = 0;
        for (int s = 0; s < ns; ++s) {
            active_before += (int) K->ne[2] * pb_arr[s];
        }
        int active_after = 0;
        parallel_blocks = ggml_cuda_sj_wavefill_ms_split(
            nsm, ctas, (int) K->ne[2], n_kv_s, ns, max_nkv, UNIT, D,
            ggml_nrows(dst), ggml_cuda_info().devices[id].smpb, pb_arr, &active_after);
        if (parallel_blocks != pb_before) {
            char kname[64];
            snprintf(kname, sizeof(kname), "sj_kvarn_ms_n%d_r%d", NSTAGE, (int) rot);
            const double wave_cap = (double) (nsm * std::max(1, ctas));
            ggml_cuda_sj_wavefill_log_once(
                kname, (int) K->ne[2] * ns, pb_before, parallel_blocks,
                (double) active_before / wave_cap, (double) active_after / wave_cap);
        }
    }

    sj_kvarn_ms_args args = {};
    for (int s = 0; s < ns; ++s) {
        ms_set_stream_args(args, s, n_kv_s[s], pb_arr[s]);
    }
    args.desc_stride_i32 = (int32_t) (desc->nb[1] / sizeof(int32_t));
    args.n_streams       = ns;

    const void * fn = ms_kernel_ptr<NSTAGE, rot>(id);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
        GGML_LOG_INFO("SJKVARN MS: S=%d n_q=1 pb=%d nstage=%d rot=%d -> %d CTA/SM (regs %d, local %zu B, smem %zu B)\n",
            ns, parallel_blocks, NSTAGE, (int) rot, ctas, attr.numRegs, attr.localSizeBytes, shared);
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    ggml_cuda_pool_alloc<float>  dst_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(ctx.pool());
    if (parallel_blocks > 1) {
        dst_tmp.alloc((size_t) parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc((size_t) parallel_blocks * ggml_nrows(dst));
    }

    cudaStream_t main_stream = ctx.stream();
    const dim3 blocks_num(1, (unsigned) parallel_blocks, (unsigned) (K->ne[2] * ns));
    const dim3 block_dim(WARP_SIZE, KW, 1);

    flash_attn_ext_sj_kvarn_ms<NSTAGE, rot><<<blocks_num, block_dim, shared, main_stream>>>(
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        (const char *) mask->data,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        parallel_blocks > 1 ? dst_tmp_meta.ptr : nullptr,
        lse ? (float *) lse->data : nullptr,
        scale,
        (int32_t) Q->ne[2], (int32_t) Q->nb[2], (int64_t) Q->nb[3],
        (int32_t) K->ne[2], (int32_t) K->nb[1], (int32_t) K->nb[2], (int64_t) K->nb[3],
                            (int32_t) V->nb[1], (int32_t) V->nb[2], (int64_t) V->nb[3],
                            (int64_t) mask->nb[3],
        (const char *) body->data,
        (const int32_t *) desc->data,
        args);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(D, 1, 1);
        const dim3 blocks_num_combine(1, (unsigned) Q->ne[2], (unsigned) ns);
        const size_t nbytes_shared_combine = (size_t) parallel_blocks * sizeof(float2);
        const bool bmerge = ggml_cuda_fa_bounded_merge();
        float * lse_ptr = lse ? (float *) lse->data : nullptr;
        if constexpr (rot) {
            auto combine = bmerge ? flash_attn_combine_results<D, true, true> : flash_attn_combine_results<D, true, false>;
            combine<<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>(
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks, lse_ptr,
                /*l2_discard=*/false);  // [L2HINT] not wired for the multi-stream path
        } else {
            auto combine = bmerge ? flash_attn_combine_results<D, false, true> : flash_attn_combine_results<D, false, false>;
            combine<<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>(
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks, lse_ptr,
                /*l2_discard=*/false);  // [L2HINT] not wired for the multi-stream path
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

static void make_stream_slice(
        const ggml_tensor * dst,
        const int32_t       s,
        const int32_t       slice_nkv,
        ggml_tensor       & q_s,
        ggml_tensor       & k_s,
        ggml_tensor       & v_s,
        ggml_tensor       & m_s,
        ggml_tensor       & d_s,
        ggml_tensor       & lse_s,
        ggml_tensor       & dst_s) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * desc = dst->src[6];
    const ggml_tensor * lse  = ggml_flash_attn_ext_get_lse(dst);

    q_s = *Q;
    q_s.ne[3]     = 1;
    q_s.data      = Q->data ? (char *) Q->data + (size_t) s*Q->nb[3] : nullptr;
    q_s.view_src  = Q->view_src ? Q->view_src : const_cast<ggml_tensor *>(Q);
    q_s.view_offs = Q->view_offs + (size_t) s*Q->nb[3];

    k_s = *K;
    k_s.ne[3]     = 1;
    k_s.data      = K->data ? (char *) K->data + (size_t) s*K->nb[3] : nullptr;
    k_s.view_src  = K->view_src ? K->view_src : const_cast<ggml_tensor *>(K);
    k_s.view_offs = K->view_offs + (size_t) s*K->nb[3];

    v_s = *V;
    v_s.ne[3]     = 1;
    v_s.data      = V->data ? (char *) V->data + (size_t) s*V->nb[3] : nullptr;
    v_s.view_src  = V->view_src ? V->view_src : const_cast<ggml_tensor *>(V);
    v_s.view_offs = V->view_offs + (size_t) s*V->nb[3];

    if (mask != nullptr) {
        m_s = *mask;
        m_s.ne[3]     = 1;
        m_s.data      = mask->data ? (char *) mask->data + (size_t) s*mask->nb[3] : nullptr;
        m_s.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
        m_s.view_offs = mask->view_offs + (size_t) s*mask->nb[3];
    }

    d_s = *desc;
    d_s.ne[1]     = 1;
    d_s.ne[2]     = 1;
    d_s.ne[3]     = 1;
    d_s.nb[2]     = d_s.nb[1];
    d_s.nb[3]     = d_s.nb[1];
    d_s.data      = desc->data ? (char *) desc->data + (size_t) s*desc->nb[1] : nullptr;
    d_s.view_src  = desc->view_src ? desc->view_src : const_cast<ggml_tensor *>(desc);
    d_s.view_offs = desc->view_offs + (size_t) s*desc->nb[1];

    if (lse != nullptr) {
        lse_s = *lse;
        lse_s.ne[2]     = 1;
        lse_s.ne[3]     = 1;
        lse_s.nb[3]     = lse_s.nb[2];
        lse_s.data      = lse->data ? (char *) lse->data + (size_t) s*lse->nb[2] : nullptr;
        lse_s.view_src  = lse->view_src ? lse->view_src : const_cast<ggml_tensor *>(lse);
        lse_s.view_offs = lse->view_offs + (size_t) s*lse->nb[2];
    }

    dst_s = *dst;
    dst_s.ne[3]     = 1;
    dst_s.data      = dst->data ? (char *) dst->data + (size_t) s*dst->nb[3] : nullptr;
    dst_s.view_src  = dst->view_src ? dst->view_src : const_cast<ggml_tensor *>(dst);
    dst_s.view_offs = dst->view_offs + (size_t) s*dst->nb[3];
    dst_s.src[0]    = &q_s;
    dst_s.src[1]    = &k_s;
    dst_s.src[2]    = &v_s;
    dst_s.src[3]    = mask != nullptr ? &m_s : nullptr;
    dst_s.src[6]    = &d_s;
    if (lse != nullptr) {
        dst_s.src[9] = &lse_s;
    }
    ggml_set_op_params_i32(&dst_s, 6,  slice_nkv);
    ggml_set_op_params_i32(&dst_s, 9,  0);
    ggml_set_op_params_i32(&dst_s, 11, 0);
    ggml_set_op_params_i32(&dst_s, 13, 0);
    ggml_set_op_params_i32(&dst_s, 14, 0);
}

// Single source of truth shared by ms_supported() and ms_try() so supported() == "try will serve it".
static bool ms_plan_ok(
        const int device, const ggml_tensor * dst,
        int32_t * n_kv_out, int32_t & ns_out, int32_t & max_nkv_out,
        int & ctas_out, bool & use_fused_rot_out, bool & use_unfused_rot_out) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ms_guard_check(cc, dst, n_kv_out, ns_out, max_nkv_out)) {
        return false;
    }
    if (shared_bytes(NSTAGE_DEFAULT) > ggml_cuda_info().devices[device].smpbo) {
        return false;
    }
    const int ctas_plain = ms_ctas_per_sm<NSTAGE_DEFAULT, false>(device);
    if (ctas_plain <= 0) {
        return false;
    }
    const bool rot = ggml_cuda_fattn_sj_kvarn_rot(dst);
    if (!rot) {
        ctas_out            = ctas_plain;
        use_fused_rot_out   = false;
        use_unfused_rot_out = false;
        return true;
    }
    if (ms_rot_separate_env()) {
        ctas_out            = ctas_plain;
        use_fused_rot_out   = false;
        use_unfused_rot_out = true;
        return true;
    }
    if (!ggml_cuda_fattn_sj_kvarn_rot_q_aligned(dst->src[0])) {
        return false;
    }
    const int ctas_rot = ms_ctas_per_sm<NSTAGE_DEFAULT, true>(device);
    if (ctas_rot <= 0 || ctas_rot != ctas_plain) {
        return false;
    }
    ctas_out            = ctas_rot;
    use_fused_rot_out   = true;
    use_unfused_rot_out = false;
    return true;
}

static void ms_run_unrotated(ggml_backend_cuda_context & ctx, ggml_tensor * d2) {
    int32_t n_kv_s[GGML_SJKVARN_MAX_STREAMS] = {};
    int32_t ns = 0, max_nkv = 0;
    int ctas = 0;
    bool use_fused_rot = false, use_unfused_rot = false;
    const bool ok = ms_plan_ok(ctx.device, d2, n_kv_s, ns, max_nkv, ctas, use_fused_rot, use_unfused_rot);
    GGML_ASSERT(ok && !use_fused_rot && !use_unfused_rot);
    ms_launch<NSTAGE_DEFAULT, false>(ctx, d2, d2->src[0], n_kv_s, ns, max_nkv, ctas);
}

} // namespace fattn_sj_kvarn_ms

bool ggml_cuda_fattn_sj_kvarn_ms_supported(const int device, const ggml_tensor * dst) {
    int32_t ns = 0, max_nkv = 0;
    int ctas = 0;
    bool use_fused_rot = false, use_unfused_rot = false;
    return fattn_sj_kvarn_ms::ms_plan_ok(device, dst, nullptr, ns, max_nkv, ctas, use_fused_rot, use_unfused_rot);
}

bool ggml_cuda_fattn_sj_kvarn_ms_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    int32_t n_kv_s[GGML_SJKVARN_MAX_STREAMS] = {};
    int32_t ns = 0, max_nkv = 0;
    int ctas = 0;
    bool use_fused_rot = false, use_unfused_rot = false;
    if (!fattn_sj_kvarn_ms::ms_plan_ok(ctx.device, dst, n_kv_s, ns, max_nkv, ctas, use_fused_rot, use_unfused_rot)) {
        return false;
    }
    if (use_unfused_rot) {
        ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused(ctx, dst, fattn_sj_kvarn_ms::ms_run_unrotated);
        return true;
    }
    if (use_fused_rot) {
        ggml_cuda_pool_alloc<float> q_rot(ctx.pool(), ggml_nelements(dst->src[0]));
        ggml_tensor q2;
        ggml_cuda_sj_kvarn_rot256_q_pass(ctx, dst->src[0], q_rot.ptr, &q2);
        fattn_sj_kvarn_ms::ms_launch<fattn_sj_kvarn_ms::NSTAGE_DEFAULT, true>(ctx, dst, &q2, n_kv_s, ns, max_nkv, ctas);
        return true;
    }
    fattn_sj_kvarn_ms::ms_launch<fattn_sj_kvarn_ms::NSTAGE_DEFAULT, false>(ctx, dst, dst->src[0], n_kv_s, ns, max_nkv, ctas);
    return true;
}

bool ggml_cuda_fattn_sj_kvarn_ms_fallback_supported(
        const int cc, const ggml_tensor * dst, bool (*single_supported)(int, const ggml_tensor *)) {
    int32_t n_kv_s[GGML_SJKVARN_MAX_STREAMS] = {};
    const int32_t ns = ggml_flash_attn_ext_get_sj_kvarn_streams(dst, n_kv_s, GGML_SJKVARN_MAX_STREAMS);
    if (ns < 2 || ns > GGML_SJKVARN_MAX_STREAMS) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * desc = dst->src[6];
    const ggml_tensor * lse  = ggml_flash_attn_ext_get_lse(dst);
    if (Q->ne[3] != ns || K->ne[3] != ns || V->ne[3] != ns || dst->ne[3] != ns ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            mask == nullptr || mask->ne[3] != ns ||
            desc == nullptr || desc->ne[1] != ns || desc->ne[2] != 1 || desc->ne[3] != 1) {
        return false;
    }
    if (lse != nullptr && (lse->ne[2] != ns || lse->ne[3] != 1 || !ggml_is_contiguous(lse))) {
        return false;
    }
    const int32_t W = ggml_get_op_params_i32(dst, 6);
    const int64_t mask_width = mask->type == GGML_TYPE_I32 ? mask->ne[0]*32 : mask->ne[0];
    for (int32_t s = 0; s < ns; ++s) {
        // Pass each stream's exact attended length (no 256-padding), matching today's per-stream graph route.
        const int32_t slice_nkv = n_kv_s[s];
        if (slice_nkv <= 0 || slice_nkv > W || slice_nkv > mask_width) {
            return false;
        }
        ggml_tensor q_s, k_s, v_s, m_s, d_s, lse_s, dst_s;
        fattn_sj_kvarn_ms::make_stream_slice(dst, s, slice_nkv, q_s, k_s, v_s, m_s, d_s, lse_s, dst_s);
        if (!single_supported(cc, &dst_s)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_fattn_sj_kvarn_ms_fallback(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run)(ggml_backend_cuda_context &, ggml_tensor *)) {
    int32_t n_kv_s[GGML_SJKVARN_MAX_STREAMS] = {};
    const int32_t ns = ggml_flash_attn_ext_get_sj_kvarn_streams(dst, n_kv_s, GGML_SJKVARN_MAX_STREAMS);
    GGML_ASSERT(ns >= 2 && ns <= GGML_SJKVARN_MAX_STREAMS);
    const int32_t W = ggml_get_op_params_i32(dst, 6);
    for (int32_t s = 0; s < ns; ++s) {
        const int32_t slice_nkv = n_kv_s[s];
        GGML_ASSERT(slice_nkv > 0 && slice_nkv <= W);
        ggml_tensor q_s, k_s, v_s, m_s, d_s, lse_s, dst_s;
        fattn_sj_kvarn_ms::make_stream_slice(dst, s, slice_nkv, q_s, k_s, v_s, m_s, d_s, lse_s, dst_s);
        run(ctx, &dst_s);
    }
}
