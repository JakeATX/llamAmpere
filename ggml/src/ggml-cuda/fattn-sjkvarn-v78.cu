// SJ-KVaRN 4/4 verify attention for widths 7..8 at GQA 6 (W = 6 compact warps, sm_80+, opt-in GGML_SJKVARN_V78=1).
//
// Single lever vs FAST mode 1: replaces the 16 FP32-accum HMMA K tiles (768 cyc/strip) with 8 INT8 IMMA
// (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32, 192 cyc/strip) using per-64-channel int8 Q' scales and
// exact 7.5 * sum(eps) DC bias folding. Keeping qi[16] (16 regs vs qp[16] 32 regs) and scoping the exact-strip
// path after the body loop also eliminates FAST mode 1's 64 B/thread local spill while keeping 11,456 B smem
// (NSTAGE = 2, 2 CTAs/SM, full L1 cache) and FAST mode 1's exact raw_pairs FP32-accum V path.

#include "fattn-sjkvarn-v78.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "mma.cuh"
#include "qsa-resident-clock.cuh"
#include "ggml-inksj.h"

#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fattn_sj_kvarn_v78 {

using namespace ggml_cuda_mma;

constexpr int D               = 256;
constexpr int NTC             = D / 16;               // 16 channel tiles per row
constexpr int NCOLS2          = 8;                    // 8 columns per warp
constexpr int UNIT            = 128;                  // 128 positions per record
constexpr int V78_WARPS       = 6;                    // ceil(6 * n_q / 8) for n_q in {7, 8}
constexpr int V78_NSTAGE      = 2;                    // 2-stage cp.async ring (11,456 B smem)
constexpr int STRIP_BYTES     = NTC * WARP_SIZE * 4;  // 2048 B per K or V strip
constexpr int META_BYTES      = 96;                   // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK       = 2 * STRIP_BYTES;
constexpr int META_VS         = META_KTOK + 32;
constexpr int META_VZ         = META_VS   + 32;
constexpr int STAGE_BYTES     = 2 * STRIP_BYTES + META_BYTES; // 4192 B
constexpr int EXACT_ROW_BYTES = D * 2;                        // 512 B
constexpr int EXACT_BYTES     = 16 * EXACT_ROW_BYTES;         // 8192 B
constexpr int RMETA_KZ        = 2 * D;
constexpr int RMETA_VCH       = 4 * D;
constexpr int RMETA_BYTES     = 6 * D;                        // 1536 B
constexpr size_t V78_SHARED_BYTES = (size_t) V78_NSTAGE * STAGE_BYTES + 2 * RMETA_BYTES; // 11,456 B

static_assert(V78_NSTAGE * STAGE_BYTES >= EXACT_BYTES, "V78 ring must hold one exact strip");

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

static bool v78_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_V78");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    return on;
}

static bool v78_stable_env() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_DIRECT_STABLE");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    return on;
}

static bool v78_live_env() {
    static const bool on = [] {
        const char * ts = getenv("GGML_SJKVARN_TILE_SKIP");
        if (ts && *ts && atoi(ts) != 0) {
            return true;
        }
        const char * ls = getenv("GGML_SJKVARN_LIVE_STRIPS");
        if (ls && *ls && atoi(ls) > 0) {
            return true;
        }
        const char * lr = getenv("GGML_SJKVARN_LIVE_RECORDS");
        return lr && *lr && atoi(lr) != 0;
    }();
    return on;
}

static __device__ __forceinline__ void imma_u8s8(
        int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

static __device__ __forceinline__ void raw_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ r) {
    const uint32_t y = x >> 8;
    r[0] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x000F000FU, magic));
    r[1] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x00F000F0U, magic));
    r[2] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x000F000FU, magic));
    r[3] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x00F000F0U, magic));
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

static __device__ __forceinline__ int clamp_i8(const float x) {
    const int v = __float2int_rn(x);
    return max(-127, min(127, v));
}

template <bool rot>
__launch_bounds__(WARP_SIZE * V78_WARPS, 2)
static __global__ void flash_attn_ext_sj_kvarn_v78(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const int  * __restrict__ KV_rows,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const char    * __restrict__ sj_kvarn_body,
        const int32_t * __restrict__ sj_kvarn_desc) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne03, nb03, ne10, ne12, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int nt     = threadIdx.y;
    const int tid_s  = nt * WARP_SIZE + lane;
    const int n_q    = int(ne01.z);
    const int z_KV   = blockIdx.z;
    const int head0  = z_KV * 6;
    const int hcol   = lane >> 2;
    const int npair  = 6 * n_q;
    const int nsplit = gridDim.y;
    const int split  = blockIdx.y;

    auto col_query = [&](const int col) -> int  { return 8 * nt + col < npair ? (8 * nt + col) / 6 : 0; };
    auto col_head  = [&](const int col) -> int  { return (8 * nt + col) % 6; };
    auto col_valid = [&](const int col) -> bool { return 8 * nt + col < npair; };
    const bool hvalid = col_valid(hcol);

    const float * Qf     = (const float *) (Q + (size_t) col_query(hcol) * nb01 +
                                                (size_t) (head0 + (hvalid ? col_head(hcol) : 0)) * nb02);
    const half  * mrow_h = (const half  *) (mask + (size_t) col_query(2 * (lane & 3)) * nb31);

    char * ring  = smem;
    char * rmeta = ring + V78_NSTAGE * STAGE_BYTES;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + V78_NSTAGE * STAGE_BYTES;

    T_C   acc[NTC];
    float kq_max[2] = {-FLT_MAX / 2, -FLT_MAX / 2};
    float kq_sum[2] = {0.0f, 0.0f};

    auto load_q = [&](const int c, float2 & q0, float2 & q1) {
        if (hvalid) {
            q0 = __ldg((const float2 *) (Qf + 16 * c + 2 * (lane & 3)));
            q1 = __ldg((const float2 *) (Qf + 16 * c + 2 * (lane & 3) + 8));
            q0.x *= scale; q0.y *= scale; q1.x *= scale; q1.y *= scale;
        } else {
            q0 = make_float2(0.0f, 0.0f);
            q1 = make_float2(0.0f, 0.0f);
        }
    };

    // Scope 1: sealed 4/4 body loop (exact-strip context and fp16 qp[] live strictly outside this scope).
    {
        const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
        const int G16   = kv.G / 16;
        const int sb0   = kv.S / 16;
        const int sb1   = kv.B / 16;
        const int nbody = sb1 - sb0;
        const int s_lo  = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
        const int s_hi  = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);

        const uint32_t magic = 0x64006400U;
        uint32_t qi[NTC];
        float qsc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float c_r[2]    = {0.0f, 0.0f};
        float ps[2]     = {0.0f, 0.0f};
        float pz[2]     = {0.0f, 0.0f};

        // Per-64-channel symmetric int8 Q' quantization with exact 7.5 * sum(eps) DC bias fold.
        auto setup_body = [&](const char * rm) {
            const uint2 * ks2 = (const uint2 *) (rm            + 2 * (lane & 3) * (D / 4));
            const uint2 * kz2 = (const uint2 *) (rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
            float am[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float cr    = 0.0f;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const uint2 ks = ks2[c];
                const uint2 kz = kz2[c];
                float2 q0, q1;
                load_q(c, q0, q1);
                const float2 ks0 = __half22float2(fattn_sj_kvarn_u32_as_half2(ks.x));
                const float2 ks1 = __half22float2(fattn_sj_kvarn_u32_as_half2(ks.y));
                const float2 kz0 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.x));
                const float2 kz1 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.y));
                const int g = c >> 2;
                const float m01 = fmaxf(fabsf(q0.x * ks0.x), fabsf(q0.y * ks0.y));
                const float m23 = fmaxf(fabsf(q1.x * ks1.x), fabsf(q1.y * ks1.y));
                am[g] = fmaxf(am[g], fmaxf(m01, m23));
                cr += q0.x * kz0.x + q0.y * kz0.y + q1.x * kz1.x + q1.y * kz1.y;
            }
            float sc_g[4], iv_g[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                am[g] = fmaxf(am[g], __shfl_xor_sync(0xFFFFFFFF, am[g], 1, WARP_SIZE));
                am[g] = fmaxf(am[g], __shfl_xor_sync(0xFFFFFFFF, am[g], 2, WARP_SIZE));
                sc_g[g] = am[g] * (1.0f / 127.0f);
                iv_g[g] = am[g] > 0.0f ? (127.0f / am[g]) : 0.0f;
            }
            float eps = 0.0f;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const uint2 ks = ks2[c];
                float2 q0, q1;
                load_q(c, q0, q1);
                const float2 ks0 = __half22float2(fattn_sj_kvarn_u32_as_half2(ks.x));
                const float2 ks1 = __half22float2(fattn_sj_kvarn_u32_as_half2(ks.y));
                const int   g  = c >> 2;
                const float iv = iv_g[g];
                const float sc = sc_g[g];
                const float p0 = q0.x * ks0.x;
                const float p1 = q1.x * ks1.x;
                const float p2 = q0.y * ks0.y;
                const float p3 = q1.y * ks1.y;
                const int v0 = clamp_i8(p0 * iv);
                const int v1 = clamp_i8(p1 * iv);
                const int v2 = clamp_i8(p2 * iv);
                const int v3 = clamp_i8(p3 * iv);
                qi[c] = ((uint32_t) (v0 & 0xFF))       | (((uint32_t) (v1 & 0xFF)) << 8) |
                        (((uint32_t) (v2 & 0xFF)) << 16) | (((uint32_t) (v3 & 0xFF)) << 24);
                eps += (p0 - sc * (float) v0) + (p1 - sc * (float) v1) +
                       (p2 - sc * (float) v2) + (p3 - sc * (float) v3);
            }
            cr += 7.5f * eps;
            cr += __shfl_xor_sync(0xFFFFFFFF, cr, 1, WARP_SIZE);
            cr += __shfl_xor_sync(0xFFFFFFFF, cr, 2, WARP_SIZE);
            c_r[0] = __shfl_sync(0xFFFFFFFF, cr, 8 * (lane & 3),     WARP_SIZE);
            c_r[1] = __shfl_sync(0xFFFFFFFF, cr, 8 * (lane & 3) + 4, WARP_SIZE);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                qsc[g][0] = __shfl_sync(0xFFFFFFFF, sc_g[g], 8 * (lane & 3),     WARP_SIZE);
                qsc[g][1] = __shfl_sync(0xFFFFFFFF, sc_g[g], 8 * (lane & 3) + 4, WARP_SIZE);
            }
        };

        auto record_change_mid = [&](const char * rec_old, const char * rec_new) {
            float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 4, WARP_SIZE);
            float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 4, WARP_SIZE);
            float p0s = ps[0] + __shfl_xor_sync(0xFFFFFFFF, ps[0], 4, WARP_SIZE);
            float p1s = ps[1] + __shfl_xor_sync(0xFFFFFFFF, ps[1], 4, WARP_SIZE);
#pragma unroll
            for (int off = 8; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
                p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, off, WARP_SIZE);
                p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, off, WARP_SIZE);
            }
            const float lo0 = z0s - 1024.0f * p0s,        lo1 = z1s - 1024.0f * p1s;
            const float hi0 = 16.0f * z0s - 1024.0f * p0s, hi1 = 16.0f * z1s - 1024.0f * p1s;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] += lo0; acc[c].x[1] += lo1; acc[c].x[2] += hi0; acc[c].x[3] += hi1;
            }
            ps[0] = 0.0f; ps[1] = 0.0f;
            pz[0] = 0.0f; pz[1] = 0.0f;

            const uint32_t * vo = (const uint32_t *) (rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
            const uint32_t * vn = (const uint32_t *) (rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[c]));
                const float2 n = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[c]));
                const float r_lo = __fdividef(o.x, n.x);
                const float r_hi = __fdividef(o.y, n.y);
                acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo; acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
            }
        };

        auto record_change_end = [&](const char * rec_old) {
            float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 4, WARP_SIZE);
            float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 4, WARP_SIZE);
            float p0s = ps[0] + __shfl_xor_sync(0xFFFFFFFF, ps[0], 4, WARP_SIZE);
            float p1s = ps[1] + __shfl_xor_sync(0xFFFFFFFF, ps[1], 4, WARP_SIZE);
#pragma unroll
            for (int off = 8; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
                p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, off, WARP_SIZE);
                p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, off, WARP_SIZE);
            }
            const float lo0 = z0s - 1024.0f * p0s,        lo1 = z1s - 1024.0f * p1s;
            const float hi0 = 16.0f * z0s - 1024.0f * p0s, hi1 = 16.0f * z1s - 1024.0f * p1s;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] += lo0; acc[c].x[1] += lo1; acc[c].x[2] += hi0; acc[c].x[3] += hi1;
            }
            ps[0] = 0.0f; ps[1] = 0.0f;
            pz[0] = 0.0f; pz[1] = 0.0f;

            const uint32_t * vo = (const uint32_t *) (rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[c]));
                const float r_lo = o.x;
                const float r_hi = 0.0625f * o.y;
                acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo; acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
            }
        };

        auto softmax_body = [&](T_C & kq) -> T_B {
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
                const float sc0 = __expf(kq_max[0] - nm0);
                const float sc1 = __expf(kq_max[1] - nm1);
                kq_max[0] = nm0; kq_max[1] = nm1;
                kq_sum[0] *= sc0; kq_sum[1] *= sc1;
                ps[0]     *= sc0; ps[1]     *= sc1;
                pz[0]     *= sc0; pz[1]     *= sc1;
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    acc[c].x[0] *= sc0; acc[c].x[1] *= sc1; acc[c].x[2] *= sc0; acc[c].x[3] *= sc1;
                }
            }
            kq.x[0] = __expf(kq.x[0] - nm0);
            kq.x[1] = __expf(kq.x[1] - nm1);
            kq.x[2] = __expf(kq.x[2] - nm0);
            kq.x[3] = __expf(kq.x[3] - nm1);
            kq_sum[0] += kq.x[0] + kq.x[2];
            kq_sum[1] += kq.x[1] + kq.x[3];
            return get_transposed(get_half2(kq));
        };

        auto issue_fast = [&](const int g, const int sl, const int stage, const bool with_meta) {
            const char * rec = fattn_sj_kvarn_rec(kv, g);
            const char * ks  = rec + sl * STRIP_BYTES;
            const char * vs  = ks + kv.v_payload;
            const uint32_t dst_s = ring_s + stage * STAGE_BYTES;

            if (with_meta) {
                const uint32_t dst_m = rmeta_s + (g & 1) * RMETA_BYTES;
                if (tid_s < RMETA_VCH / 16) {
                    cp_async_cg_16<0>(dst_m + 16 * tid_s, rec + kv.k_scale + 16 * tid_s);
                } else if (tid_s < RMETA_BYTES / 16) {
                    const int q = tid_s - RMETA_VCH / 16;
                    cp_async_cg_16<0>(dst_m + RMETA_VCH + 16 * q, rec + kv.v_ch + 16 * q);
                }
            }
            if (tid_s < STRIP_BYTES / 16) {
                cp_async_cg_16<0>(dst_s               + 16 * tid_s, ks + 16 * tid_s);
                cp_async_cg_16<0>(dst_s + STRIP_BYTES + 16 * tid_s, vs + 16 * tid_s);
            }
            if (tid_s < 6) {
                const int half_off = 16 * (tid_s & 1);
                const char * src = tid_s < 2 ? rec + kv.k_tok   + sl * 32 + half_off
                                 : tid_s < 4 ? rec + kv.v_scale + sl * 32 + half_off
                                 :             rec + kv.v_zero  + sl * 32 + half_off;
                cp_async_cg_16<0>(dst_s + 2 * STRIP_BYTES + 16 * tid_s, src);
            }
            cp_async_commit();
        };

        int gi = 0, sli = 0;
        if (s_lo < s_hi) {
            const int off0 = 16 * s_lo - kv.S;
            gi  = off0 / kv.G;
            sli = (off0 - gi * kv.G) / 16;
        }
        int gc = gi, slc = sli, p0c = 16 * s_lo;
        int stage_i = 0, stage_c = 0;

        if (s_lo < s_hi) {
            issue_fast(gi, sli, stage_i, true);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = 1;
        } else {
            cp_async_commit();
        }

        int cur_id = INT_MIN;
        const char * cur_rm = nullptr;

        for (int s = s_lo; s < s_hi; ++s) {
            if (s + 1 < s_hi) {
                issue_fast(gi, sli, stage_i, sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i ^= 1;
            } else {
                cp_async_commit();
            }
            cp_async_wait_group<1>();
            __syncthreads();

            const int id = gc;
            const char * rm = rmeta + (gc & 1) * RMETA_BYTES;
            if (id != cur_id) {
                if (cur_id != INT_MIN) {
                    record_change_mid(cur_rm, rm);
                }
                setup_body(rm);
                cur_id = id;
                cur_rm = rm;
            }

            const char * st = ring + stage_c * STAGE_BYTES;
            const uint32_t * kwp = (const uint32_t *) st + lane;
            const uint32_t * vwp = (const uint32_t *) (st + STRIP_BYTES) + lane;

            // 8 INT8 u8.s8 IMMAs (4 groups x 2 IMMAs) with exact (float) conversion (max |i| = 1.95M < 2^24).
            float kq0 = 0.0f, kq1 = 0.0f, kq2 = 0.0f, kq3 = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int c = 4 * g + 2 * k;
                    const uint32_t x0 = kwp[c * WARP_SIZE];
                    const uint32_t x1 = kwp[(c + 1) * WARP_SIZE];
                    imma_u8s8(i0, i1, i2, i3,
                              x0 & 0x0F0F0F0FU, x0 & 0xF0F0F0F0U,
                              x1 & 0x0F0F0F0FU, x1 & 0xF0F0F0F0U,
                              qi[c], qi[c + 1]);
                }
                kq0 = fmaf((float) i0, qsc[g][0], kq0);
                kq1 = fmaf((float) i1, qsc[g][1], kq1);
                kq2 = fmaf((float) i2, qsc[g][0], kq2);
                kq3 = fmaf((float) i3, qsc[g][1], kq3);
            }

            const half * ktok = (const half *) (st + META_KTOK);
            const half * vsh  = (const half *) (st + META_VS);
            const half * vzh  = (const half *) (st + META_VZ);
            const float tok0  = __half2float(ktok[lane >> 2]);
            const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
            const float mk0   = __half2float(mrow_h[p0c + (lane >> 2)]);
            const float mk1   = __half2float(mrow_h[p0c + (lane >> 2) + 8]);

            T_C kq;
            kq.x[0] = tok0 * (kq0 + c_r[0]) + mk0;
            kq.x[1] = tok0 * (kq1 + c_r[1]) + mk0;
            kq.x[2] = tok1 * (0.0625f * kq2 + c_r[0]) + mk1;
            kq.x[3] = tok1 * (0.0625f * kq3 + c_r[1]) + mk1;

            T_B P = softmax_body(kq);

            const half2 vs_b0 = *(const half2 *) (vsh + 2 * (lane & 3));
            const half2 vs_b1 = *(const half2 *) (vsh + 2 * (lane & 3) + 8);
            P.x[0] = __hmul2(P.x[0], vs_b0);
            P.x[1] = __hmul2(P.x[1], vs_b1);
            const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
            pz[0] += kq.x[0] * vz_c.x + kq.x[2] * vz_c.y;
            pz[1] += kq.x[1] * vz_c.x + kq.x[3] * vz_c.y;

            const half2 vs_c = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);
            const float2 pe0 = __half22float2(__hmul2(make_half2(kq.x[0], kq.x[2]), vs_c));
            const float2 pe1 = __half22float2(__hmul2(make_half2(kq.x[1], kq.x[3]), vs_c));
            ps[0] += pe0.x + pe0.y;
            ps[1] += pe1.x + pe1.y;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
                raw_pairs(vwp[c * WARP_SIZE], magic, a.x);
                mma(acc[c], a, P);
            }

            __syncthreads();
            p0c += 16;
            if (++slc == G16) { slc = 0; ++gc; }
            stage_c ^= 1;
        }

        if (cur_id != INT_MIN) {
            record_change_end(cur_rm);
        }
        cp_async_wait_all();
        __syncthreads();
    }

    // Scope 2: exact sink + recent ring strips (full FP32 HMMA, identical to FAST mode 1).
    {
        const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
        const int n_ex_sink = kv.S / 16;
        const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
        const int ex_end    = far_end > 0 ? min(ne11, max(kv.B, 16 * ((far_end + 15) / 16))) : ne11;
        const int n_ex      = n_ex_sink + (ex_end - kv.B) / 16;

        if (split < n_ex) {
            const char * Kh = K + (size_t) z_KV * nb12;
            const char * Vh = V + (size_t) z_KV * nb22;
            constexpr int nthr_s = V78_WARPS * WARP_SIZE;

            T_B qp[NTC];
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                float2 q0, q1;
                load_q(c, q0, q1);
                qp[c].x[0] = __floats2half2_rn(q0.x, q0.y);
                qp[c].x[1] = __floats2half2_rn(q1.x, q1.y);
            }

            auto issue_exact = [&](const char * rows, const size_t nb, const int type) {
                const float tq6_mag = type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
                for (int q = tid_s; q < EXACT_BYTES / 16; q += nthr_s) {
                    const int r = q / (EXACT_ROW_BYTES / 16);
                    const int j = q % (EXACT_ROW_BYTES / 16);
                    if (type != GGML_TYPE_F16) {
                        half2 * out = (half2 *) (ring + r * EXACT_ROW_BYTES + 16 * (j ^ (r & 7)));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, tq6_mag);
                        }
                    } else {
                        cp_async_cg_16<0>(ring_s + r * EXACT_ROW_BYTES + 16 * (j ^ (r & 7)), rows + (size_t) r * nb + 16 * j);
                    }
                }
                cp_async_commit();
            };

            auto exact_word = [&](const int r, const int cp) -> uint32_t {
                return *(const uint32_t *) (ring + r * EXACT_ROW_BYTES + 16 * ((cp >> 2) ^ (r & 7)) + 4 * (cp & 3));
            };

            auto softmax_exact = [&](T_C & kq) -> T_B {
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
                    const float sc0 = __expf(kq_max[0] - nm0);
                    const float sc1 = __expf(kq_max[1] - nm1);
                    kq_max[0] = nm0; kq_max[1] = nm1;
                    kq_sum[0] *= sc0; kq_sum[1] *= sc1;
#pragma unroll
                    for (int c = 0; c < NTC; ++c) {
                        acc[c].x[0] *= sc0; acc[c].x[1] *= sc1; acc[c].x[2] *= sc0; acc[c].x[3] *= sc1;
                    }
                }
                kq.x[0] = __expf(kq.x[0] - nm0);
                kq.x[1] = __expf(kq.x[1] - nm1);
                kq.x[2] = __expf(kq.x[2] - nm0);
                kq.x[3] = __expf(kq.x[3] - nm1);
                kq_sum[0] += kq.x[0] + kq.x[2];
                kq_sum[1] += kq.x[1] + kq.x[3];
                return get_transposed(get_half2(kq));
            };

            for (int e = split; e < n_ex; e += nsplit) {
                const int p0   = e < n_ex_sink ? 16 * e : kv.B + 16 * (e - n_ex_sink);
                const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
                const bool f16_sink = p0 < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, nb11, row0, false) : Kh + (size_t) row0 * nb11;
                const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

                issue_exact(Kr, f16_sink ? kv.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k);
                cp_async_wait_all();
                __syncthreads();

                T_C kq;
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    T_A a;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = (lane >> 2) + 8 * (l & 1);
                        const int cp  = 8 * c + 4 * (l >> 1) + (lane & 3);
                        a.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp));
                    }
                    mma(kq, a, qp[c]);
                }
                const float mk0 = __half2float(mrow_h[p0 + (lane >> 2)]);
                const float mk1 = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
                kq.x[0] += mk0; kq.x[1] += mk0; kq.x[2] += mk1; kq.x[3] += mk1;
                const T_B P = softmax_exact(kq);

                __syncthreads();
                issue_exact(Vr, f16_sink ? kv.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v);
                cp_async_wait_all();
                __syncthreads();
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    T_A a;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = 8 * (l >> 1) + (lane >> 2);
                        const int cp  = 8 * c + 4 * (l & 1) + (lane & 3);
                        a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp)));
                    }
                    mma(acc[c], a, P);
                }
                __syncthreads();
            }
        }
    }

    // Finish lane-partial sums and write outputs.
#pragma unroll
    for (int off = 4; off < WARP_SIZE; off <<= 1) {
        kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], off, WARP_SIZE);
        kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], off, WARP_SIZE);
    }

    const bool single = gridDim.y == 1;
    if constexpr (rot) {
        if (single) {
            const float inv0 = 1.0f / kq_sum[0];
            const float inv1 = 1.0f / kq_sum[1];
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
            const int col = 2 * (lane & 3) + e;
            if (!col_valid(col)) {
                continue;
            }
            const int head  = head0 + col_head(col);
            const float inv = single ? 1.0f / kq_sum[e] : 1.0f;
            float * out = dst + ((size_t) (col_query(col) * ne02 + head) * gridDim.y + blockIdx.y) * D;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int d = 16 * c + (lane >> 2) + 8 * (l >> 1);
                out[d] = acc[c].x[l + e] * inv;
            }
        }
    }
    if (!single && lane < 4) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2 * lane + e;
            if (col_valid(col)) {
                dst_meta[(size_t) (col_query(col) * ne02 + head0 + col_head(col)) * gridDim.y + blockIdx.y] =
                    make_float2(kq_max[e], kq_sum[e]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2,
                     logit_softcap, ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12,
                     nb13, nb21, nb22, nb23, ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <bool rot>
static fattn_kernel_t v78_kernel() {
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_v78<rot>;
    const int id = ggml_cuda_get_device();
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {false};
    if (!initialized[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        initialized[id] = true;
    }
    return kernel;
}

template <bool rot>
static int v78_ctas_per_sm() {
    const int id = ggml_cuda_get_device();
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES];
    if (id >= 0 && id < GGML_CUDA_MAX_DEVICES) {
        const int v = cached[id].load(std::memory_order_relaxed);
        if (v != 0) {
            return v - 1;
        }
    }
    int blocks = 0;
    if (V78_SHARED_BYTES <= ggml_cuda_info().devices[id].smpbo) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, v78_kernel<rot>(), WARP_SIZE * V78_WARPS, V78_SHARED_BYTES));
    }
    if (id >= 0 && id < GGML_CUDA_MAX_DEVICES) {
        cached[id].store(blocks + 1, std::memory_order_relaxed);
    }
    return blocks;
}

template <bool rot>
static void v78_launch_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = v78_kernel<rot>();
    const int ctas = v78_ctas_per_sm<rot>();
    GGML_ASSERT(ctas > 0);

    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        GGML_LOG_INFO("SJKVARN V78: W=%d (n_q=%d, n_kv=%d) at %d CTA/SM (regs %d, local %zu B, smem %zu B, nstage %d, rot %d)\n",
            V78_WARPS, (int) dst->src[0]->ne[1], ggml_get_op_params_i32(dst, 6),
            ctas, attr.numRegs, attr.localSizeBytes, V78_SHARED_BYTES, V78_NSTAGE, (int) rot);
    }

    launch_fattn<D, NCOLS2, NCOLS2>(
        ctx, dst, kernel, V78_WARPS, V78_SHARED_BYTES, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/1);
}

static void v78_launch_rot_checked(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool rot) {
    if (!rot) {
        v78_launch_impl<false>(ctx, dst);
        return;
    }
    // Keep fused rot=true bit-exact against unfused rot=false + WHT by requiring equal CTA/SM occupancy.
    const int ctas_rot   = v78_ctas_per_sm<true>();
    const int ctas_plain = v78_ctas_per_sm<false>();
    if (ctas_rot != ctas_plain) {
        static std::atomic_flag logged_fb = ATOMIC_FLAG_INIT;
        if (!logged_fb.test_and_set()) {
            GGML_LOG_INFO("SJKVARN V78: rot unfused fallback (ctas_rot %d, ctas_plain %d)\n", ctas_rot, ctas_plain);
        }
        ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused(ctx, dst, ::ggml_cuda_flash_attn_ext_sj_kvarn_v78);
        return;
    }
    ggml_cuda_pool_alloc<float> q_rot(ctx.pool(), ggml_nelements(dst->src[0]));
    ggml_tensor q2;
    ggml_cuda_sj_kvarn_rot256_q_pass(ctx, dst->src[0], q_rot.ptr, &q2);
    ggml_tensor d2 = *dst;
    d2.src[0] = &q2;
    v78_launch_impl<true>(ctx, &d2);
}

} // namespace fattn_sj_kvarn_v78

bool ggml_cuda_flash_attn_ext_sj_kvarn_v78_supported(const ggml_tensor * dst) {
    using namespace fattn_sj_kvarn_v78;
    if (!v78_enabled() || v78_stable_env() || v78_live_env() || !dst || dst->src[6] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
            ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lsa_block(dst) > 0 || ggml_get_op_params_i32(dst, 4) > 0 ||
            ggml_flash_attn_ext_get_row_groups(dst) != 0u ||
            dst->src[4] != nullptr || dst->src[7] != nullptr ||
            dst->src[8] != nullptr || dst->src[9] != nullptr ||
            ggml_cuda_fattn_sj_live_records != nullptr) {
        return false;
    }
    if (dst->src[5] && ((dst->src[5]->buffer &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst->src[5]->buffer))) ||
            ggml_cuda_qsa_strip_body(dst->src[5]))) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    const int64_t n_q = Q->ne[1];
    if (n_q < 7 || n_q > 8 || dst->ne[2] != n_q) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || Q->nb[0] != sizeof(float) ||
            dst->ne[0] != D || dst->ne[1] != Q->ne[2] ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[1] < n_q || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const auto ring_type_ok = [](const ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_TQ6_0;
    };
    if (!ring_type_ok(K->type) || !ring_type_ok(V->type)) {
        return false;
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad <= 0 || n_kv_pad % FATTN_KQ_STRIDE != 0 || mask->ne[0] < n_kv_pad) {
        return false;
    }
    if (((uintptr_t) mask->data) % 16 != 0 || mask->nb[1] % 16 != 0 ||
            ((uintptr_t) Q->data) % 8 != 0 || Q->nb[1] % 16 != 0 || Q->nb[2] % 8 != 0) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] != 6 * K->ne[2]) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cp_async_available(cc) && ampere_mma_available(cc) &&
           V78_SHARED_BYTES <= ggml_cuda_info().devices[dev].smpbo;
}

void ggml_cuda_flash_attn_ext_sj_kvarn_v78(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fattn_sj_kvarn_v78;
    const bool rot = ggml_cuda_fattn_sj_kvarn_rot(dst);
    v78_launch_rot_checked(ctx, dst, rot);
}
