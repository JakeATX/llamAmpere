// SJKV-PIPE (fork, opt-in GGML_SJKVARN_PIPE=<lever mask>, default 0 = off): restructured SJ-KVaRN 4/4 decode kernel for
// native 256-wide heads with GQA 6 and 4..8 query rows (the 27B verify shape), FP32-accumulate mode 1 only.
//
// Same math as flash_attn_ext_sj_kvarn_fast<W, NSTAGE, rot, compact = true, fast_mode = 1> (fattn-sjkvarn-fast.cu), in its
// own translation unit so the fast kernel and its instances are untouched. Levers are added one at a time behind a mask:
//   lever 0 (mask 0): straight copy of the fast kernel (harness control: must time and score exactly like the fast kernel)
//   lever 1 (mask 1): scaled Q fragments (qp, 32 registers) live in a per-warp shared-memory slot instead of registers;
//                     each lane writes and reads only its own words, so no barrier is needed. Bit-identical results.
//   lever 2 (mask 2, with 1 = 3): software pipeline. While strip s's P.V runs on the tensor cores, the same warp issues strip
//                     s+1's K.Q (independent accumulators), so the tensor pipe is not idle during the next softmax. 4-stage
//                     ring + 4 record-metadata slots let the copy for strip s+2 go out before the barrier: 1 barrier per
//                     strip instead of 2. The mask for strip s+1 is loaded with its K.Q. Same operations in the same order
//                     per accumulator: bit-identical results.

#include "fattn-sjkvarn-pipe.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "mma.cuh"
#include "ggml-inksj.h" // GGML_INKSJ_DESC_FLAGS, GGML_INKSJ_FAR_END_SHIFT

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>

namespace fattn_sj_kvarn_pipe {

using namespace ggml_cuda_mma;

constexpr int D           = 256;
constexpr int NTC         = D / 16;
constexpr int NCOLS2      = 8;
constexpr int UNIT        = 128;
constexpr int STRIP_BYTES = NTC*WARP_SIZE*4; // 2048 B per K or V strip
constexpr int META_BYTES  = 96;
constexpr int META_KTOK   = 2*STRIP_BYTES;
constexpr int META_VS     = META_KTOK + 32;
constexpr int META_VZ     = META_VS   + 32;
constexpr int STAGE_BYTES = 2*STRIP_BYTES + META_BYTES; // 4192 B
constexpr int EXACT_ROW_BYTES = D*2;
constexpr int EXACT_BYTES = 16*EXACT_ROW_BYTES;
constexpr int RMETA_KZ    = 2*D;
constexpr int RMETA_VCH   = 4*D;
constexpr int RMETA_BYTES = 6*D;
constexpr int QP_WARP_BYTES = NTC*WARP_SIZE*8;          // 4096 B per warp (lever 1)

constexpr int LEV_QP_SMEM = 1;
constexpr int LEV_PIPE    = 2;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

static __host__ __device__ __forceinline__ constexpr int n_rmeta(const int lev) {
    return (lev & LEV_PIPE) ? 4 : 2;
}
static __host__ __device__ __forceinline__ size_t ring_bytes(const int nstage, const int lev) {
    return (size_t) nstage*STAGE_BYTES + (size_t) n_rmeta(lev)*RMETA_BYTES;
}
static __host__ __forceinline__ size_t smem_bytes(const int W, const int nstage, const int lev) {
    return ring_bytes(nstage, lev) + ((lev & LEV_QP_SMEM) ? (size_t) W*QP_WARP_BYTES : 0);
}

static __device__ __forceinline__ void bar_sync1(const int nthreads) {
    asm volatile("bar.sync 1, %0;" :: "r"(nthreads) : "memory");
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

static __device__ __forceinline__ uint32_t h2_bits(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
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

// W warps x 8 columns = 6 heads x n_q rows (compact), one CTA per KV head and KV split.
template <int W, int NSTAGE, bool rot, int lev>
__launch_bounds__(WARP_SIZE*W, 2)
static __global__ void flash_attn_ext_sj_kvarn_pipe(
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
#if defined(FLASH_ATTN_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, nb03, ne10, ne13,
                     nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    constexpr bool qp_smem = (lev & LEV_QP_SMEM) != 0;
    constexpr bool pipe    = (lev & LEV_PIPE) != 0;
    constexpr int  RMS     = n_rmeta(lev) - 1; // record-metadata slot mask
    static_assert(!pipe || NSTAGE == 4, "lever 2 needs the 4-stage ring");
    constexpr int NTHR = W*WARP_SIZE;

    extern __shared__ __align__(16) char smem[];

    const int lane = threadIdx.x;
    const int nt   = threadIdx.y; // warp = column tile

    const int z_KV  = blockIdx.z;
    const int gqa   = ne02 / ne12;
    const int head0 = z_KV*gqa;
    const int hcol  = lane >> 2;
    const int n_q   = int(ne01.z);
    const int npair = 6*n_q;
    auto col_query = [&](const int col) -> int  { return 8*nt + col < npair ? (8*nt + col)/6 : 0; };
    auto col_head  = [&](const int col) -> int  { return (8*nt + col) % 6; };
    auto col_valid = [&](const int col) -> bool { return 8*nt + col < npair; };
    const bool hvalid = col_valid(hcol);

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
    const int n_kv_pad = ne11;
    const int G16 = kv.G/16;

    const int nsplit  = gridDim.y;
    const int split   = blockIdx.y;
    const int sb0     = kv.S/16;
    const int sb1     = kv.B/16;
    const int nbody   = sb1 - sb0;
    const int s_lo    = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi    = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);
    const int n_ex_sink = kv.S/16;
    const int far_end = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT; // ggml-inksj.h
    const int ex_end  = far_end > 0 ? min(n_kv_pad, max(kv.B, 16*((far_end + 15)/16))) : n_kv_pad;
    const int n_ex    = n_ex_sink + (ex_end - kv.B)/16;

    const float * Qf = (const float *) (Q + (size_t) col_query(hcol)*nb01 + (size_t) (head0 + (hvalid ? col_head(hcol) : 0))*nb02);
    const half  * mrow_h = (const half *) (mask + (size_t) col_query(2*(lane & 3))*nb31);
    const char  * Kh = K + (size_t) z_KV*nb12;
    const char  * Vh = V + (size_t) z_KV*nb22;

    char * ring  = smem;
    char * rmeta = ring + NSTAGE*STAGE_BYTES;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE*STAGE_BYTES;
    // lever 1: this warp's qp slot; lane l owns words [c*32 + l] only (no barrier needed)
    uint2 * const sqp = reinterpret_cast<uint2 *>(smem + ring_bytes(NSTAGE, lev) + (size_t) nt*QP_WARP_BYTES);
    GGML_UNUSED(sqp);

    auto sync_split = [&]() { bar_sync1(NTHR); };

    const uint32_t magic = 0x64006400U;

    T_B   qp[qp_smem ? 1 : NTC];
    float c_r[2]    = {0.0f, 0.0f};
    float c_r_hi[2] = {0.0f, 0.0f};
    T_C   acc[NTC];
    float kq_max[2] = {-FLT_MAX/2, -FLT_MAX/2};
    float kq_sum[2] = {0.0f, 0.0f};
    float ps[2]     = {0.0f, 0.0f};
    float pz[2]     = {0.0f, 0.0f};

    auto put_qp = [&](const int c, const half2 a, const half2 b) {
        if constexpr (qp_smem) {
            sqp[c*WARP_SIZE + lane] = make_uint2(h2_bits(a), h2_bits(b));
        } else {
            qp[c].x[0] = a;
            qp[c].x[1] = b;
        }
    };
    auto get_qp = [&](const int c) -> T_B {
        if constexpr (qp_smem) {
            const uint2 r = sqp[c*WARP_SIZE + lane];
            T_B b;
            b.x[0] = fattn_sj_kvarn_u32_as_half2(r.x);
            b.x[1] = fattn_sj_kvarn_u32_as_half2(r.y);
            return b;
        } else {
            return qp[c];
        }
    };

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
        float qs = 0.0f;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            const uint2 ks = ks2[c];
            const uint2 kz = kz2[c];
            float2 q0, q1;
            load_q(c, q0, q1);
            const half2 hq0 = __floats2half2_rn(q0.x, q0.y);
            const half2 hq1 = __floats2half2_rn(q1.x, q1.y);
            const half2 ks0 = fattn_sj_kvarn_u32_as_half2(ks.x), ks1 = fattn_sj_kvarn_u32_as_half2(ks.y);
            const float2 kz0 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.x));
            const float2 kz1 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.y));
            const half2 qp0 = __hmul2(hq0, ks0);
            const half2 qp1 = __hmul2(hq1, ks1);
            put_qp(c, qp0, qp1);
            cr += q0.x*kz0.x + q0.y*kz0.y + q1.x*kz1.x + q1.y*kz1.y;
            const float2 fq0 = __half22float2(qp0);
            const float2 fq1 = __half22float2(qp1);
            qs += fq0.x + fq0.y + fq1.x + fq1.y;
        }
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 1, WARP_SIZE);
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 2, WARP_SIZE);
        qs += __shfl_xor_sync(0xFFFFFFFF, qs, 1, WARP_SIZE);
        qs += __shfl_xor_sync(0xFFFFFFFF, qs, 2, WARP_SIZE);
        const float cr_lo = cr - 1024.0f*qs;
        const float cr_hi = 16.0f*cr - 1024.0f*qs;
        c_r[0]    = __shfl_sync(0xFFFFFFFF, cr_lo, 8*(lane & 3),     WARP_SIZE);
        c_r[1]    = __shfl_sync(0xFFFFFFFF, cr_lo, 8*(lane & 3) + 4, WARP_SIZE);
        c_r_hi[0] = __shfl_sync(0xFFFFFFFF, cr_hi, 8*(lane & 3),     WARP_SIZE);
        c_r_hi[1] = __shfl_sync(0xFFFFFFFF, cr_hi, 8*(lane & 3) + 4, WARP_SIZE);
    };

    auto setup_exact = [&]() {
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            float2 q0, q1;
            load_q(c, q0, q1);
            put_qp(c, __floats2half2_rn(q0.x, q0.y), __floats2half2_rn(q1.x, q1.y));
        }
        c_r[0] = 0.0f;
        c_r[1] = 0.0f;
    };

    // Fold the per-record V zero/bias sums into acc (raw V = 1024 + q (lo) / 1024 + 16 q (hi)), then rescale acc from the
    // old record's V channel scales to the new record's (rec_new == nullptr: final unscale).
    auto record_change = [&](const char * rec_old, const char * rec_new) {
        float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 4, WARP_SIZE);
        float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 4, WARP_SIZE);
#pragma unroll
        for (int off = 8; off < WARP_SIZE; off <<= 1) {
            z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
            z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
        }
        float p0s = ps[0] + __shfl_xor_sync(0xFFFFFFFF, ps[0], 4, WARP_SIZE);
        float p1s = ps[1] + __shfl_xor_sync(0xFFFFFFFF, ps[1], 4, WARP_SIZE);
#pragma unroll
        for (int off = 8; off < WARP_SIZE; off <<= 1) {
            p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, off, WARP_SIZE);
            p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, off, WARP_SIZE);
        }
        const float lo0 = z0s - 1024.0f*p0s,       lo1 = z1s - 1024.0f*p1s;
        const float hi0 = 16.0f*z0s - 1024.0f*p0s, hi1 = 16.0f*z1s - 1024.0f*p1s;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            acc[c].x[0] += lo0; acc[c].x[1] += lo1; acc[c].x[2] += hi0; acc[c].x[3] += hi1;
        }
        ps[0] = 0.0f; ps[1] = 0.0f;
        pz[0] = 0.0f; pz[1] = 0.0f;

        const uint32_t * vo = (const uint32_t *) (rec_old + RMETA_VCH + 2*((lane >> 2)*(D/8)));
        if (rec_new) {
            const uint32_t * vn = (const uint32_t *) (rec_new + RMETA_VCH + 2*((lane >> 2)*(D/8)));
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[c]));
                const float2 n = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[c]));
                const float r_lo = __fdividef(o.x, n.x);
                const float r_hi = __fdividef(o.y, n.y);
                acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo; acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
            }
        } else {
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[c]));
                const float r_lo = o.x;
                const float r_hi = 0.0625f*o.y;
                acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo; acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
            }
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
            const float sc0 = __expf(kq_max[0] - nm0);
            const float sc1 = __expf(kq_max[1] - nm1);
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
        kq.x[0] = __expf(kq.x[0] - nm0);
        kq.x[1] = __expf(kq.x[1] - nm1);
        kq.x[2] = __expf(kq.x[2] - nm0);
        kq.x[3] = __expf(kq.x[3] - nm1);
        kq_sum[0] += kq.x[0] + kq.x[2];
        kq_sum[1] += kq.x[1] + kq.x[3];
        return get_transposed(get_half2(kq));
    };

    const int tid_s = nt*WARP_SIZE + lane;

    auto issue_fast = [&](const int g, const int sl, const int stage, const bool with_meta) {
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl*STRIP_BYTES;
        const char * vs  = ks + kv.v_payload;
        const uint32_t dst_s = ring_s + stage*STAGE_BYTES;
        if (with_meta) {
            const uint32_t dst_m = rmeta_s + (g & RMS)*RMETA_BYTES;
            if (tid_s < RMETA_VCH/16) {
                cp_async_cg_16<0>(dst_m + 16*tid_s, rec + kv.k_scale + 16*tid_s);
            } else if (tid_s < RMETA_BYTES/16) {
                const int q = tid_s - RMETA_VCH/16;
                cp_async_cg_16<0>(dst_m + RMETA_VCH + 16*q, rec + kv.v_ch + 16*q);
            }
        }
        if constexpr (NTHR == 128) {
            cp_async_cg_16<0>(dst_s               + 16*tid_s, ks + 16*tid_s);
            cp_async_cg_16<0>(dst_s + STRIP_BYTES + 16*tid_s, vs + 16*tid_s);
        } else if constexpr (NTHR > 128) {
            if (tid_s < STRIP_BYTES/16) {
                cp_async_cg_16<0>(dst_s               + 16*tid_s, ks + 16*tid_s);
                cp_async_cg_16<0>(dst_s + STRIP_BYTES + 16*tid_s, vs + 16*tid_s);
            }
        } else {
#pragma unroll
            for (int q = tid_s; q < STRIP_BYTES/16; q += NTHR) {
                cp_async_cg_16<0>(dst_s + 16*q, ks + 16*q);
            }
#pragma unroll
            for (int q = tid_s; q < STRIP_BYTES/16; q += NTHR) {
                cp_async_cg_16<0>(dst_s + STRIP_BYTES + 16*q, vs + 16*q);
            }
        }
        if (tid_s < 6) {
            const int half_off = 16*(tid_s & 1);
            const char * src = tid_s < 2 ? rec + kv.k_tok   + sl*32 + half_off
                             : tid_s < 4 ? rec + kv.v_scale + sl*32 + half_off
                             :             rec + kv.v_zero  + sl*32 + half_off;
            cp_async_cg_16<0>(dst_s + 2*STRIP_BYTES + 16*tid_s, src);
        }
        cp_async_commit();
    };

    auto issue_exact = [&](const char * rows, const size_t nb, const int type) {
        const float tq6_mag = type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
        for (int q = tid_s; q < EXACT_BYTES/16; q += NTHR) {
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

    int cur_id = INT_MIN;
    const char * cur_rm = nullptr;

    if constexpr (!pipe) {
    #pragma unroll
        for (int i = 0; i < NSTAGE - 1; ++i) {
            if (s_lo + i < s_hi) {
                issue_fast(gi, sli, stage_i, i == 0 || sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
            } else {
                cp_async_commit();
            }
        }

        for (int s = s_lo; s < s_hi; ++s) {
            if (s + NSTAGE - 1 < s_hi) {
                issue_fast(gi, sli, stage_i, sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
            } else {
                cp_async_commit();
            }
            cp_async_wait_group<NSTAGE - 1>();
            sync_split();

            const int id = gc;
            const char * rm = rmeta + (gc & RMS)*RMETA_BYTES;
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
                raw_pairs(kwp[c*WARP_SIZE], magic, a.x);
                mma(kq, a, get_qp(c));
            }

            const half * ktok = (const half *) (st + META_KTOK);
            const half * vsh  = (const half *) (st + META_VS);
            const half * vzh  = (const half *) (st + META_VZ);
            const float tok0  = __half2float(ktok[lane >> 2]);
            const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
            const float mk0   = __half2float(mrow_h[p0c + (lane >> 2)]);
            const float mk1   = __half2float(mrow_h[p0c + (lane >> 2) + 8]);

            const float tok1_s = 0.0625f*tok1;
            kq.x[0] = tok0  *(kq.x[0] + c_r[0])    + mk0;
            kq.x[1] = tok0  *(kq.x[1] + c_r[1])    + mk0;
            kq.x[2] = tok1_s*(kq.x[2] + c_r_hi[0]) + mk1;
            kq.x[3] = tok1_s*(kq.x[3] + c_r_hi[1]) + mk1;

            T_B P = softmax(kq);

            const half2 vs_b0 = *(const half2 *) (vsh + 2*(lane & 3));
            const half2 vs_b1 = *(const half2 *) (vsh + 2*(lane & 3) + 8);
            P.x[0] = __hmul2(P.x[0], vs_b0);
            P.x[1] = __hmul2(P.x[1], vs_b1);
            const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
            pz[0] += kq.x[0]*vz_c.x + kq.x[2]*vz_c.y;
            pz[1] += kq.x[1]*vz_c.x + kq.x[3]*vz_c.y;

            const half2 vs_c = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);
            const float2 pe0 = __half22float2(__hmul2(make_half2(kq.x[0], kq.x[2]), vs_c));
            const float2 pe1 = __half22float2(__hmul2(make_half2(kq.x[1], kq.x[3]), vs_c));
            ps[0] += pe0.x + pe0.y;
            ps[1] += pe1.x + pe1.y;
    #pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
                raw_pairs(vwp[c*WARP_SIZE], magic, a.x);
                mma(acc[c], a, P);
            }

            sync_split();
            p0c += 16;
            if (++slc == G16) { slc = 0; ++gc; }
            stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
        }
    } else {
        // ---- lever 2: K.Q(s+1) overlapped with P.V(s); 1 barrier per strip ----
        GGML_UNUSED_VARS(gc, slc, p0c, stage_i, stage_c);
        // Strip t lives in ring stage (t - s_lo) & 3: its K is read in iteration t-1, its metadata and V in iteration t.
        // The copy for strip s+2 is issued at the top of iteration s, before the barrier; it overwrites strip s-2's stage,
        // last read in iteration s-2, which every warp has finished once it passed the barrier of iteration s-1.
        // Record metadata of record g sits in slot g & 3 (written with g's first strip, last read 3 records later at most).
        auto stage_ptr = [&](const int t) -> const char * { return ring + ((t - s_lo) & 3)*STAGE_BYTES; };
        auto kq_strip = [&](const int t, T_C & kq, float & mk0, float & mk1) {
            const uint32_t * kwp = (const uint32_t *) stage_ptr(t) + lane;
            const int p0 = 16*t;
            mk0 = __half2float(mrow_h[p0 + (lane >> 2)]);
            mk1 = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
                raw_pairs(kwp[c*WARP_SIZE], magic, a.x);
                mma(kq, a, get_qp(c));
            }
        };
        auto kq_scale = [&](const int t, T_C & kq, const float mk0, const float mk1) {
            const half * ktok = (const half *) (stage_ptr(t) + META_KTOK);
            const float tok0  = __half2float(ktok[lane >> 2]);
            const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
            const float tok1_s = 0.0625f*tok1;
            kq.x[0] = tok0  *(kq.x[0] + c_r[0])    + mk0;
            kq.x[1] = tok0  *(kq.x[1] + c_r[1])    + mk0;
            kq.x[2] = tok1_s*(kq.x[2] + c_r_hi[0]) + mk1;
            kq.x[3] = tok1_s*(kq.x[3] + c_r_hi[1]) + mk1;
        };
        // softmax(s) + the per-strip V scale / zero bookkeeping; returns P for strip s
        auto p_strip = [&](const int t, T_C & kq) -> T_B {
            const char * st = stage_ptr(t);
            const half * vsh = (const half *) (st + META_VS);
            const half * vzh = (const half *) (st + META_VZ);
            T_B P = softmax(kq);
            const half2 vs_b0 = *(const half2 *) (vsh + 2*(lane & 3));
            const half2 vs_b1 = *(const half2 *) (vsh + 2*(lane & 3) + 8);
            P.x[0] = __hmul2(P.x[0], vs_b0);
            P.x[1] = __hmul2(P.x[1], vs_b1);
            const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
            pz[0] += kq.x[0]*vz_c.x + kq.x[2]*vz_c.y;
            pz[1] += kq.x[1]*vz_c.x + kq.x[3]*vz_c.y;
            const half2 vs_c = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);
            const float2 pe0 = __half22float2(__hmul2(make_half2(kq.x[0], kq.x[2]), vs_c));
            const float2 pe1 = __half22float2(__hmul2(make_half2(kq.x[1], kq.x[3]), vs_c));
            ps[0] += pe0.x + pe0.y;
            ps[1] += pe1.x + pe1.y;
            return P;
        };
        auto pv_strip = [&](const int t, const T_B & P) {
            const uint32_t * vwp = (const uint32_t *) (stage_ptr(t) + STRIP_BYTES) + lane;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
                raw_pairs(vwp[c*WARP_SIZE], magic, a.x);
                mma(acc[c], a, P);
            }
        };
        // strip -> record id / slot pointer (G16 strips per record, body starts at sb0)
        auto rec_of = [&](const int t) -> int { return (16*t - kv.S) / kv.G; };
        auto rm_of  = [&](const int g) -> const char * { return rmeta + (g & RMS)*RMETA_BYTES; };

        if (s_lo < s_hi) {
            for (int i = 0; i < 2; ++i) { // strips s_lo, s_lo + 1
                if (s_lo + i < s_hi) {
                    issue_fast(gi, sli, (i & 3), i == 0 || sli == 0);
                    if (++sli == G16) { sli = 0; ++gi; }
                } else {
                    cp_async_commit();
                }
            }
            cp_async_wait_group<1>();
            sync_split();
            cur_id = rec_of(s_lo);
            cur_rm = rm_of(cur_id);
            setup_body(cur_rm);
            T_C kq;
            float mk0, mk1;
            kq_strip(s_lo, kq, mk0, mk1);
            kq_scale(s_lo, kq, mk0, mk1);

            for (int s = s_lo; s < s_hi; ++s) {
                if (s + 2 < s_hi) {
                    issue_fast(gi, sli, (s + 2 - s_lo) & 3, sli == 0);
                    if (++sli == G16) { sli = 0; ++gi; }
                } else {
                    cp_async_commit();
                }
                cp_async_wait_group<1>(); // strips <= s+1 landed (this thread's copies)
                sync_split();             // ... and every thread's

                const T_B P = p_strip(s, kq);
                if (s + 1 < s_hi) {
                    const int g1 = rec_of(s + 1);
                    T_C kq1;
                    float mk0n, mk1n;
                    if (g1 == cur_id) {
                        // independent accumulators: the scheduler interleaves the two HMMA streams
                        const uint32_t * kwp = (const uint32_t *) stage_ptr(s + 1) + lane;
                        const uint32_t * vwp = (const uint32_t *) (stage_ptr(s) + STRIP_BYTES) + lane;
                        const int p0 = 16*(s + 1);
                        mk0n = __half2float(mrow_h[p0 + (lane >> 2)]);
                        mk1n = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
#pragma unroll
                        for (int c = 0; c < NTC; ++c) {
                            T_A ak, av;
                            raw_pairs(kwp[c*WARP_SIZE], magic, ak.x);
                            mma(kq1, ak, get_qp(c));
                            raw_pairs(vwp[c*WARP_SIZE], magic, av.x);
                            mma(acc[c], av, P);
                        }
                    } else {
                        pv_strip(s, P);
                        const char * rm1 = rm_of(g1);
                        record_change(cur_rm, rm1);
                        setup_body(rm1);
                        cur_id = g1;
                        cur_rm = rm1;
                        kq_strip(s + 1, kq1, mk0n, mk1n);
                    }
                    kq_scale(s + 1, kq1, mk0n, mk1n);
                    kq = kq1;
                } else {
                    pv_strip(s, P);
                }
            }
        }
    }

    if (cur_id != INT_MIN) {
        record_change(cur_rm, nullptr);
    }
    cp_async_wait_all();
    sync_split();

    // Exact f16/ring strips (sink + recent ring), full FP32 HMMA.
    if (split < n_ex) {
        setup_exact();
    }
    for (int e = split; e < n_ex; e += nsplit) {
        const int p0   = e < n_ex_sink ? 16*e : kv.B + 16*(e - n_ex_sink);
        const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
        const bool f16_sink = p0 < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, nb11, row0, false) : Kh + (size_t) row0*nb11;
        const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, nb21, row0, true)  : Vh + (size_t) row0*nb21;

        issue_exact(Kr, f16_sink ? kv.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k);
        cp_async_wait_all();
        sync_split();

        T_C kq;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = (lane >> 2) + 8*(l & 1);
                const int cp  = 8*c + 4*(l >> 1) + (lane & 3);
                a.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp));
            }
            mma(kq, a, get_qp(c));
        }
        const float mk0 = __half2float(mrow_h[p0 + (lane >> 2)]);
        const float mk1 = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
        kq.x[0] += mk0; kq.x[1] += mk0; kq.x[2] += mk1; kq.x[3] += mk1;
        const T_B P = softmax(kq);

        sync_split();
        issue_exact(Vr, f16_sink ? kv.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v);
        cp_async_wait_all();
        sync_split();
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = 8*(l >> 1) + (lane >> 2);
                const int cp  = 8*c + 4*(l & 1) + (lane & 3);
                a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp)));
            }
            mma(acc[c], a, P);
        }
        sync_split();
    }

#pragma unroll
    for (int off = 4; off < WARP_SIZE; off <<= 1) {
        kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], off, WARP_SIZE);
        kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], off, WARP_SIZE);
    }

    const bool single = gridDim.y == 1;
    if constexpr (rot) {
        if (single) {
            const float inv0 = 1.0f/kq_sum[0], inv1 = 1.0f/kq_sum[1];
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
            if (!col_valid(col)) {
                continue;
            }
            const int head = head0 + col_head(col);
            const float inv = single ? 1.0f/kq_sum[e] : 1.0f;
            float * out = dst + ((size_t) (col_query(col)*ne02 + head)*gridDim.y + blockIdx.y)*D;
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
            if (col_valid(col)) {
                dst_meta[(size_t) (col_query(col)*ne02 + head0 + col_head(col))*gridDim.y + blockIdx.y] = make_float2(kq_max[e], kq_sum[e]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
                     ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <int W, int NSTAGE, bool rot, int lev>
static void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_pipe<W, NSTAGE, rot, lev>;
    const int id = ggml_cuda_get_device();
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {false};
    if (!initialized[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ggml_cuda_info().devices[id].smpbo));
        initialized[id] = true;
    }
    const size_t nbytes = smem_bytes(W, NSTAGE, lev);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE*W, nbytes));
        GGML_LOG_INFO("ENGAGED GGML_SJKVARN_PIPE: lever mask %d warps %d nstage %d rot %d -> %d CTA/SM (regs %d, local %zu B, smem %zu B)\n",
            lev, W, NSTAGE, (int) rot, ctas, attr.numRegs, attr.localSizeBytes, nbytes);
    }
    char kname[64];
    snprintf(kname, sizeof(kname), "sj_kvarn_pipe_w%d_n%d_r%d_l%d", W, NSTAGE, (int) rot, lev);
    launch_fattn<D, NCOLS2, NCOLS2>(
        ctx, dst, kernel, W, nbytes, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/1,
        /*skip_dead_tiles=*/false, /*sj_fill_route=*/SJ_FILL_ROUTE_FAST, /*sj_kernel_name=*/kname);
}

template <int W, bool rot>
static bool launch_lev(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int lev) {
    switch (lev) {
        case 0: launch<W, 2, rot, 0>(ctx, dst); return true;
        case 1: launch<W, 2, rot, LEV_QP_SMEM>(ctx, dst); return true;
        case 3: launch<W, 4, rot, LEV_QP_SMEM | LEV_PIPE>(ctx, dst); return true;
        default: return false;
    }
}

} // namespace fattn_sj_kvarn_pipe

static int ggml_cuda_fattn_sj_kvarn_pipe_mask() {
    static const int m = [] {
        const char * e = getenv("GGML_SJKVARN_PIPE");
        return e && *e ? std::max(0, atoi(e)) : -1; // -1 = off (default)
    }();
    return m;
}

bool ggml_cuda_fattn_sj_kvarn_pipe_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool rot) {
    if (ggml_cuda_fattn_sj_live_records != nullptr) {
        return false;
    }
    const int lev = ggml_cuda_fattn_sj_kvarn_pipe_mask();
    if (lev < 0) {
        return false;
    }
    const int n_q = (int) dst->src[0]->ne[1];
    const int gqa = (int) (dst->src[0]->ne[2] / dst->src[1]->ne[2]);
    if (n_q < 4 || n_q > 8 || gqa != 6 || dst->src[0]->ne[0] != fattn_sj_kvarn_pipe::D) {
        return false;
    }
    const int W = (6*n_q + 7)/8; // 4->3, 5->4, 6->5, 7/8->6
    using namespace fattn_sj_kvarn_pipe;
    if (smem_bytes(W, (lev & LEV_PIPE) ? 4 : 2, lev) > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    switch (W) {
        case 3:  return rot ? launch_lev<3, true>(ctx, dst, lev) : launch_lev<3, false>(ctx, dst, lev);
        case 4:  return rot ? launch_lev<4, true>(ctx, dst, lev) : launch_lev<4, false>(ctx, dst, lev);
        case 5:  return rot ? launch_lev<5, true>(ctx, dst, lev) : launch_lev<5, false>(ctx, dst, lev);
        default: return rot ? launch_lev<6, true>(ctx, dst, lev) : launch_lev<6, false>(ctx, dst, lev);
    }
}
