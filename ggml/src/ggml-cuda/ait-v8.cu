// SM86 warp-pair cp.async SMEM ring kernel for AIT3 and AIT4 at NT = 7..8.
// Opt-in via GGML_CUDA_AIT_V8=1 (default OFF). Bit-for-bit equal to stock k_ait_mmv.

#include "ait-v8.cuh"
#include "ggml-defaults.h"
#include "../ggml-ait.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <tuple>

namespace {

std::atomic<int64_t> g_ait_v8_launch_count{0};

void ait_v8_log_once(const char * kernel, const int M, const int K, const int k, const int NT, const int det, const bool is_v8) {
    static std::mutex mu;
    static std::set<std::tuple<int, int, int, int, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert(std::make_tuple(M, K, k, NT, det, is_v8 ? 1 : 0)).second) {
        fprintf(stderr, "[ait-v8] M=%d K=%d k=%d NT=%d det=%d: kernel=%s (v8_launches=%lld)\n",
                M, K, k, NT, det, kernel, (long long) g_ait_v8_launch_count.load(std::memory_order_relaxed));
        fflush(stderr);
    }
}

} // namespace

bool ggml_cuda_ait_v8_enabled() {
    const char * e = getenv("GGML_CUDA_AIT_V8");
    if (e != nullptr && *e != '\0') {
        return atoi(e) != 0;
    }
    return !ggml_defaults_legacy();
}

bool ggml_cuda_ait_v8_log_enabled() {
    const char * e = getenv("GGML_CUDA_AIT_V8_LOG");
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

void ggml_cuda_ait_v8_log_stock(const int M, const int K, const int k, const int NT, const int det) {
    ait_v8_log_once("k_ait_mmv", M, K, k, NT, det, false);
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

int ggml_cuda_ait_v8_kern_abba_iters(cudaStream_t) {
    return 0;
}

bool ggml_cuda_ait_v8_try(
        ggml_backend_cuda_context &, const char *, const int8_t *, const float *,
        float *, int, int, int, int, float *, int) {
    return false;
}

bool ggml_cuda_ait_v8_kern_abba(
        ggml_backend_cuda_context &, const char *, const int8_t *, const float *,
        float *, int, int, int, int, float *, int, int, void (*)(void *), void *) {
    return false;
}

#else

namespace ait_v8 {

static __device__ __forceinline__ void cp_async16_cg(const uint32_t smem_addr, const void * gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem));
#else
    __trap(); (void) smem_addr; (void) gmem;
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

static __device__ __forceinline__ void bar_sync64(const uint32_t bar_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("bar.sync %0, 64;\n" :: "r"(bar_id) : "memory");
#else
    __trap(); (void) bar_id;
#endif
}

static __device__ __forceinline__ void mma_s8(
        int * c, const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap(); (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

template <int KB>
static __device__ __forceinline__ uint32_t lv1(const uint32_t st) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __dp4a(st * AIT_MUL_FOR_K(KB), 0x40404040u, 128u - 32768u);
#else
    __trap(); (void) st; return 0u;
#endif
}

static __device__ __forceinline__ uint32_t pack4(
        const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

template <int KB>
static __device__ __forceinline__ void cp_async_group(
        const uint32_t dst_lane, const char * gmem_group, const int lane) {
    if constexpr (KB == 4) {
        cp_async16_cg(dst_lane, gmem_group + lane * 16);
    } else if (lane < 24) {
        cp_async16_cg(dst_lane, gmem_group + lane * 16);
    }
}

// Decode two adjacent tiles (t0, t1) for MMA half U (0 or 1).
// KB = 4 uses compile-time r = 0; KB = 3 uses byte-aligned permute windows sel_a / sel_b.
template <int KB, int U>
static __device__ __forceinline__ void decode_pair_u(
        const uint32_t t0_r0, const uint32_t t0_r1, const uint32_t t1_r0, const uint32_t t1_r1,
        const uint32_t sel_a, const uint32_t sel_b, uint32_t & p0, uint32_t & p1) {
    if constexpr (KB == 4) {
        (void) sel_a; (void) sel_b;
        if constexpr (U == 0) {
            (void) t0_r1; (void) t1_r1;
            const uint32_t a4 = t0_r0 >> 4, b4 = t1_r0 >> 4;
            p0 = pack4(lv1<4>(t0_r0 & 0xFFFFu), lv1<4>(a4 & 0xFFFFu),
                       lv1<4>(t1_r0 & 0xFFFFu), lv1<4>(b4 & 0xFFFFu));
            p1 = pack4(lv1<4>(__byte_perm(t0_r0, 0u, 0x4421)), lv1<4>(__byte_perm(a4, 0u, 0x4421)),
                       lv1<4>(__byte_perm(t1_r0, 0u, 0x4421)), lv1<4>(__byte_perm(b4, 0u, 0x4421)));
        } else {
            const uint32_t u0 = __funnelshift_r(t0_r0, t0_r1, 20);
            const uint32_t u1 = __funnelshift_r(t1_r0, t1_r1, 20);
            p0 = pack4(lv1<4>(t0_r0 >> 16), lv1<4>(u0 & 0xFFFFu),
                       lv1<4>(t1_r0 >> 16), lv1<4>(u1 & 0xFFFFu));
            p1 = pack4(lv1<4>(__byte_perm(t0_r0, t0_r1, 0x0043) & 0xFFFFu), lv1<4>(__byte_perm(u0, 0u, 0x4421)),
                       lv1<4>(__byte_perm(t1_r0, t1_r1, 0x0043) & 0xFFFFu), lv1<4>(__byte_perm(u1, 0u, 0x4421)));
        }
    } else if constexpr (U == 0) {
        (void) sel_b;
        const uint32_t a0 = __byte_perm(t0_r0, t0_r1, sel_a);
        const uint32_t a1 = __byte_perm(t1_r0, t1_r1, sel_a);
        p0 = pack4(lv1<3>(a0 & 0xFFFFu),        lv1<3>((a0 >> 3) & 0xFFFFu),
                   lv1<3>(a1 & 0xFFFFu),        lv1<3>((a1 >> 3) & 0xFFFFu));
        p1 = pack4(lv1<3>((a0 >> 6) & 0xFFFFu), lv1<3>((a0 >> 9) & 0xFFFFu),
                   lv1<3>((a1 >> 6) & 0xFFFFu), lv1<3>((a1 >> 9) & 0xFFFFu));
    } else {
        (void) sel_a;
        const uint32_t b0 = __byte_perm(t0_r0, t0_r1, sel_b);
        const uint32_t b1 = __byte_perm(t1_r0, t1_r1, sel_b);
        p0 = pack4(lv1<3>((b0 >> 4)  & 0xFFFFu), lv1<3>((b0 >> 7)  & 0xFFFFu),
                   lv1<3>((b1 >> 4)  & 0xFFFFu), lv1<3>((b1 >> 7)  & 0xFFFFu));
        p1 = pack4(lv1<3>((b0 >> 10) & 0xFFFFu), lv1<3>((b0 >> 13) & 0xFFFFu),
                   lv1<3>((b1 >> 10) & 0xFFFFu), lv1<3>((b1 >> 13) & 0xFFFFu));
    }
}

template <int KB, int NT>
static __device__ __forceinline__ void compute_group(
        const uint4 cur0, const uint4 cur1, const uint32_t sel_a, const uint32_t sel_b,
        const char * xs_g, const bool live, int (&c)[2][4]) {
    uint2 b = make_uint2(0, 0);
    if (NT == 8 || live) {
        b = __ldg((const uint2 *) xs_g);
    }
    uint32_t a0, a1, a2, a3;
    decode_pair_u<KB, 0>(cur0.x, cur1.x, cur0.y, cur1.y, sel_a, sel_b, a0, a1);
    decode_pair_u<KB, 0>(cur0.z, cur1.z, cur0.w, cur1.w, sel_a, sel_b, a2, a3);
    mma_s8(c[0], a0, a1, a2, a3, b.x, b.y);
    decode_pair_u<KB, 1>(cur0.x, cur1.x, cur0.y, cur1.y, sel_a, sel_b, a0, a1);
    decode_pair_u<KB, 1>(cur0.z, cur1.z, cur0.w, cur1.w, sel_a, sel_b, a2, a3);
    mma_s8(c[1], a0, a1, a2, a3, b.x, b.y);
}

template <int KB, int NT, int STAGE>
static __device__ __forceinline__ void step_group(
        const uint32_t cp_dst_nxt, const char * gp_nxt,
        const uint4 * sm0_a, const uint4 * sm0_b,
        const uint32_t sel_a, const uint32_t sel_b,
        const char * xs_g, const bool live, const int lane, int (&c)[2][4]) {
    constexpr int OFF = STAGE == 0 ? 0 : 8 * KB;
    cp_async_group<KB>(cp_dst_nxt, gp_nxt, lane);
    cp_async_commit();
    cp_async_wait<1>();
    __syncwarp();
    const uint4 cur0 = sm0_a[OFF];
    const uint4 cur1 = sm0_b[OFF];
    __syncwarp();
    compute_group<KB, NT>(cur0, cur1, sel_a, sel_b, xs_g, live, c);
}

template <int KB, int NT>
static constexpr size_t smem_bytes_for(const bool use_det) {
    constexpr size_t gb = (size_t) (128 * KB);
    constexpr size_t ring_b = 24u * 2u * gb;
    constexpr size_t pair_b = 12u * 64u * sizeof(int4);
    constexpr size_t det_b  = (12u * 2u * (size_t) NT * 33u + 24u) * sizeof(float);
    return ring_b + pair_b + (use_det ? det_b : 0u);
}

// 24 warps/CTA = 12 warp-pairs/CTA on gridDim.x = nsm (same W_ = 12 * nsm as stock k_ait_mmv).
// Each pair splits a 512-K chunk into groups 0..7 (half 0) and 8..15 (half 1), combines exact int32
// accumulators via a 2-warp named barrier, and preserves stock FP32 scaling and CTA-sum order.
template <int KB, int NT>
static __global__ void __launch_bounds__(768, 1) k_ait_mmv_v8(
        const char * __restrict__ W, const int8_t * __restrict__ X, const float * __restrict__ SA,
        float * __restrict__ Y, const int M, const int K, float * __restrict__ partial, const int det) {
    static_assert(KB == 3 || KB == 4, "KB must be 3 or 4");
    static_assert(NT == 7 || NT == 8, "NT must be 7 or 8");

    constexpr int NW = 12, BQ = 8 * KB, GB = 16 * BQ, CS = 2048 * KB + 64;
    constexpr size_t OFF_PAIR = 24u * 2u * (size_t) GB;
    constexpr size_t OFF_DFS  = OFF_PAIR + 12u * 64u * sizeof(int4);

    extern __shared__ __align__(16) uint8_t smem[];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pair = warp >> 1, half = warp & 1;

    const int S = K / 512, items = (M / 32) * S, W_ = gridDim.x * NW;
    const int w = blockIdx.x * NW + pair;
    const int i0 = (int) ((int64_t) w * items / W_);
    const int i1 = (int) ((int64_t) (w + 1) * items / W_);
    if (i0 >= i1) {
        return;
    }

    float * dfs = (float *) (smem + OFF_DFS);
    int * dti = (int *) (dfs + NW * 2 * NT * 33);
    if (det != 0 && half == 0 && lane == 0) {
        dti[2 * pair]     = i0 / S;
        dti[2 * pair + 1] = (i1 - 1) / S - i0 / S + 1;
    }

    uint4 * sm_ring = (uint4 *) (smem + (size_t) (warp * 2) * GB);
    const int wq  = (KB == 4) ? lane : ((lane * BQ) >> 5);
    const int wq1 = (KB == 4) ? ((lane + 1) & 31) : (wq + 1 == BQ ? 0 : wq + 1);
    const uint4 * sm0_a = sm_ring + wq;
    const uint4 * sm0_b = sm_ring + wq1;

    const uint32_t cp_dst0 = (uint32_t) __cvta_generic_to_shared(sm_ring) + (uint32_t) (lane * 16);
    const uint32_t cp_dst1 = cp_dst0 + (uint32_t) GB;

    const uint32_t r_byte = (KB == 3) ? (uint32_t) (((lane * 24) & 31) >> 3) : 0u;
    const uint32_t sel_a  = (KB == 3) ? (0x3210u + 0x1111u * r_byte) : 0u;
    const uint32_t sel_b  = (KB == 3) ? (0x4321u + 0x1111u * r_byte) : 0u;

    const int g = lane >> 2, q = lane & 3, n0 = q * 2;
    const bool live = g < NT;

    const char * const xb_half = (const char *) X + g * 32 + q * 8 + half * (8 * NT * 32);
    int t = i0 / S, ks = i0 - t * S;
    const int t0 = t;
    const char * xs = xb_half + ks * (16 * NT * 32);
    const char * gp = W + (int64_t) i0 * CS + half * (8 * GB);

    int4 * pc = (int4 *) (smem + OFF_PAIR) + pair * 64;
    const uint32_t bar_id = (uint32_t) (pair + 1);

    float cf[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
    uint32_t rp0 = 0u, rp1 = 0u;

    // Prologue: prefetch local group 0 of chunk i0 into stage 0.
    cp_async_group<KB>(cp_dst0, gp, lane);
    cp_async_commit();

#pragma unroll 1
    for (int it = i0; it < i1; ++it) {
        const bool more = it + 1 < i1;

        float s0 = 0.0f, s1 = 0.0f;
        if (half == 0) {
            if (n0 < NT)     { s0 = __ldg(SA + n0 * S + ks); }
            if (n0 + 1 < NT) { s1 = __ldg(SA + (n0 + 1) * S + ks); }
            // Row scales are shared across adjacent K-slices (2m, 2m + 1).
            if (it == i0 || (ks & 1) == 0) {
                const char * sb_base = gp - (ks & 1) * CS + 2048 * KB;
                const unsigned short * sb0 = (const unsigned short *) sb_base;
                const unsigned short * sb1 = (const unsigned short *) (sb_base + CS);
                rp0 = (uint32_t) __ldg(sb0 + g) | ((uint32_t) __ldg(sb0 + g + 8) << 16);
                rp1 = (uint32_t) __ldg(sb1 + g) | ((uint32_t) __ldg(sb1 + g + 8) << 16);
            }
        }

        int c[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        const char * gp_g = gp;
        const char * xs_g = xs;

#pragma unroll 1
        for (int p = 0; p < 3; ++p) {
            gp_g += GB;
            step_group<KB, NT, 0>(cp_dst1, gp_g, sm0_a, sm0_b, sel_a, sel_b, xs_g, live, lane, c);
            xs_g += NT * 32;
            gp_g += GB;
            step_group<KB, NT, 1>(cp_dst0, gp_g, sm0_a, sm0_b, sel_a, sel_b, xs_g, live, lane, c);
            xs_g += NT * 32;
        }

        // Group 6 (stage 0 -> prefetch group 7 into stage 1).
        gp_g += GB;
        step_group<KB, NT, 0>(cp_dst1, gp_g, sm0_a, sm0_b, sel_a, sel_b, xs_g, live, lane, c);
        xs_g += NT * 32;

        // Group 7 (stage 1 -> prefetch next chunk's group 0 into stage 0 if more).
        gp += CS;
        if (more) {
            cp_async_group<KB>(cp_dst0, gp, lane);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        {
            const uint4 cur0 = sm0_a[BQ];
            const uint4 cur1 = sm0_b[BQ];
            if (more) {
                __syncwarp();
            }
            compute_group<KB, NT>(cur0, cur1, sel_a, sel_b, xs_g, live, c);
        }

        // Combine exact int32 sums across the warp pair.
        if (half != 0) {
            pc[lane]      = make_int4(c[0][0], c[0][1], c[0][2], c[0][3]);
            pc[32 + lane] = make_int4(c[1][0], c[1][1], c[1][2], c[1][3]);
        }
        bar_sync64(bar_id);
        int4 p0 = make_int4(0, 0, 0, 0), p1 = make_int4(0, 0, 0, 0);
        if (half == 0) {
            p0 = pc[lane];
            p1 = pc[32 + lane];
        }
        // Release half 1 immediately after half 0 reads pair scratch.
        if (more) {
            bar_sync64(bar_id);
        }

        xs += 16 * NT * 32;
        ++ks;

        if (half == 0) {
            c[0][0] += p0.x; c[0][1] += p0.y; c[0][2] += p0.z; c[0][3] += p0.w;
            c[1][0] += p1.x; c[1][1] += p1.y; c[1][2] += p1.z; c[1][3] += p1.w;

            const uint32_t rp[2] = { rp0, rp1 };
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float r0 = __half2float(__ushort_as_half((unsigned short) (rp[u] & 0xFFFFu)));
                const float r1 = __half2float(__ushort_as_half((unsigned short) (rp[u] >> 16)));
                cf[u][0] += s0 * r0 * (float) c[u][0]; cf[u][1] += s1 * r0 * (float) c[u][1];
                cf[u][2] += s0 * r1 * (float) c[u][2]; cf[u][3] += s1 * r1 * (float) c[u][3];
            }

            if (it + 1 == i1 || ks == S) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if (det != 0) {
                        float * fs = dfs + (pair * 2 + (t - t0)) * NT * 33;
                        const int rr = 16 * u + g;
                        if (n0 < NT)     { fs[n0 * 33 + rr] = cf[u][0];       fs[n0 * 33 + rr + 8] = cf[u][2]; }
                        if (n0 + 1 < NT) { fs[(n0 + 1) * 33 + rr] = cf[u][1]; fs[(n0 + 1) * 33 + rr + 8] = cf[u][3]; }
                    } else if (partial) {
                        const int m0 = t * 32 + 16 * u + g, m1 = m0 + 8;
                        const int first = (int) ((int64_t) t * S * W_ / items);
                        float * out = partial + (int64_t) (w - first) * NT * M;
                        if (n0 < NT)     { out[n0 * M + m0] = cf[u][0];       out[n0 * M + m1] = cf[u][2]; }
                        if (n0 + 1 < NT) { out[(n0 + 1) * M + m0] = cf[u][1]; out[(n0 + 1) * M + m1] = cf[u][3]; }
                    }
                    cf[u][0] = cf[u][1] = cf[u][2] = cf[u][3] = 0.0f;
                }
                ks = 0;
                ++t;
                xs = xb_half;
            }
        } else if (ks == S) {
            ks = 0;
            xs = xb_half;
        }
    }

    if (det != 0) {
        __syncthreads();
        const int w0 = blockIdx.x * NW;
        const int c0 = (int) ((int64_t) w0 * items / W_);
        const int c1 = (int) ((int64_t) (w0 + NW) * items / W_);
        const int ta = c0 / S, ntl = (c1 - 1) / S - ta + 1;
        if (det == 2) {
            const int ws = lane < NW ? dti[2 * lane] : 0;
            const int wc = lane < NW ? dti[2 * lane + 1] : 0;
            for (int pr = warp; pr < ntl * NT; pr += 24) {
                const int tile = ta + pr / NT, n = pr % NT;
                unsigned int m = __ballot_sync(0xffffffffu, lane < NW && tile >= ws && tile < ws + wc);
                float sum = 0.0f;
                while (m != 0) {
                    const int wl = __ffs(m) - 1;
                    m &= m - 1;
                    sum += dfs[((wl * 2 + (tile - dti[2 * wl])) * NT + n) * 33 + lane];
                }
                atomicAdd(Y + (int64_t) n * M + tile * 32 + lane, sum);
            }
            return;
        }
        for (int e = threadIdx.x; e < ntl * NT * 32; e += 768) {
            const int tile = ta + e / (NT * 32), n = (e / 32) % NT, row = e & 31;
            float sum = 0.0f;
            for (int wl = 0; wl < NW; ++wl) {
                const int sl = tile - dti[2 * wl];
                if (sl >= 0 && sl < dti[2 * wl + 1]) {
                    sum += dfs[((wl * 2 + sl) * NT + n) * 33 + row];
                }
            }
            atomicAdd(Y + (int64_t) n * M + tile * 32 + row, sum);
        }
    }
}

template <int KB, int NT>
static void launch_v8(
        const int nsm, cudaStream_t stream,
        const char * w, const int8_t * xq, const float * sa, float * Y,
        const int M, const int K, float * partial, const int det) {
    constexpr size_t max_smem = smem_bytes_for<KB, NT>(true);
    if constexpr (max_smem > 48u * 1024u) {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmv_v8<KB, NT>), (int) max_smem);
    }
    const size_t smem = smem_bytes_for<KB, NT>(det != 0);
    k_ait_mmv_v8<KB, NT><<<dim3(nsm), dim3(768), smem, stream>>>(w, xq, sa, Y, M, K, partial, det);
}

} // namespace ait_v8

int ggml_cuda_ait_v8_kern_abba_iters(cudaStream_t stream) {
    const char * e = getenv("GGML_TEST_AIT_V8_KERN_ABBA");
    if (e == nullptr || *e == '\0') {
        return 0;
    }
    const int iters = atoi(e);
    if (iters <= 0) {
        return 0;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return 0;
    }
    return iters;
}

bool ggml_cuda_ait_v8_try(
        ggml_backend_cuda_context & ctx, const char * w, const int8_t * xq, const float * sa,
        float * Y, const int M, const int K, const int k, const int NT, float * partial, const int det) {
    if ((k != 3 && k != 4) || (NT != 7 && NT != 8)) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (k == 4) {
        if (NT == 8) { ait_v8::launch_v8<4, 8>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
        else         { ait_v8::launch_v8<4, 7>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
    } else {
        if (NT == 8) { ait_v8::launch_v8<3, 8>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
        else         { ait_v8::launch_v8<3, 7>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
    }
    g_ait_v8_launch_count.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> logged_once{false};
    if (!logged_once.exchange(true)) {
        GGML_LOG_INFO("[ait-v8] engaged on sm_%d (first launch: M=%d K=%d k=%d NT=%d; GGML_CUDA_AIT_V8=0 disables)\n",
                      dev.cc / 10, M, K, k, NT);
    }
    if (ggml_cuda_ait_v8_log_enabled()) {
        ait_v8_log_once("k_ait_mmv_v8", M, K, k, NT, det, true);
    }
    return true;
}

bool ggml_cuda_ait_v8_kern_abba(
        ggml_backend_cuda_context & ctx, const char * w, const int8_t * xq, const float * sa,
        float * Y, const int M, const int K, const int k, const int NT, float * partial, const int det,
        const int iters, void (*launch_stock)(void *), void * stock_arg) {
    if ((k != 3 && k != 4) || (NT != 7 && NT != 8) || iters <= 0 || launch_stock == nullptr) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    auto launch_v8_once = [&]() {
        if (k == 4) {
            if (NT == 8) { ait_v8::launch_v8<4, 8>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
            else         { ait_v8::launch_v8<4, 7>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
        } else {
            if (NT == 8) { ait_v8::launch_v8<3, 8>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
            else         { ait_v8::launch_v8<3, 7>(dev.nsm, stream, w, xq, sa, Y, M, K, partial, det); }
        }
    };

    g_ait_v8_launch_count.fetch_add(1, std::memory_order_relaxed);
    if (ggml_cuda_ait_v8_log_enabled()) {
        ait_v8_log_once("k_ait_mmv", M, K, k, NT, det, false);
        ait_v8_log_once("k_ait_mmv_v8", M, K, k, NT, det, true);
    }

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Settle steady-state 300 W clocks before ABBA legs (~2,000 kernel launches, ~100-130 ms).
    for (int s = 0; s < 20; ++s) {
        if (det != 0) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) NT * (size_t) M * sizeof(float), stream));
        }
        for (int i = 0; i < 50; ++i) { launch_stock(stock_arg); }
        for (int i = 0; i < 50; ++i) { launch_v8_once(); }
    }

    auto time_leg = [&](const bool use_v8) -> double {
        if (det != 0) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) NT * (size_t) M * sizeof(float), stream));
        }
        for (int i = 0; i < 20; ++i) {
            if (use_v8) { launch_v8_once(); } else { launch_stock(stock_arg); }
        }
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) {
            if (use_v8) { launch_v8_once(); } else { launch_stock(stock_arg); }
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (double) ms * 1000.0 / (double) iters;
    };

    const double a0 = time_leg(false);
    const double b0 = time_leg(true);
    const double b1 = time_leg(true);
    const double a1 = time_leg(false);
    const double base_us = 0.5 * (a0 + a1);
    const double v8_us   = 0.5 * (b0 + b1);
    const double pct     = 100.0 * (v8_us - base_us) / base_us;
    const double wbytes  = (double) (M / 32) * (double) (K / 512) * (double) AIT_CHUNK_BYTES(k);

    printf("  [kern-only] AIT%d %5dx%-5d N=%d (det=%d, base=k_ait_mmv, cand=k_ait_mmv_v8): base %6.2f us (%6.1f GB/s) -> v8 %6.2f us (%6.1f GB/s) | %+6.2f%% (ABBA: %.2f/%.2f vs %.2f/%.2f)\n",
           k, M, K, NT, det, base_us, wbytes / (base_us * 1e3), v8_us, wbytes / (v8_us * 1e3), pct, a0, a1, b0, b1);

    // Emit weighted 27B N=8 FFN slice once all four N=8 FFN cases are timed.
    static std::mutex slice_mu;
    static int slice_mask = 0;
    static double slice_base[4] = {};
    static double slice_v8[4]   = {};
    if (NT == 8) {
        int idx = -1;
        if (k == 4 && M == 17408 && K ==  5120) { idx = 0; }
        if (k == 4 && M ==  5120 && K == 17408) { idx = 1; }
        if (k == 3 && M == 17408 && K ==  5120) { idx = 2; }
        if (k == 3 && M ==  5120 && K == 17408) { idx = 3; }
        if (idx >= 0) {
            std::lock_guard<std::mutex> lk(slice_mu);
            slice_base[idx] = base_us;
            slice_v8[idx]   = v8_us;
            slice_mask |= (1 << idx);
            if (slice_mask == 0xF) {
                const double b_ait4 = (2.0 * slice_base[0] + slice_base[1]) / 3.0;
                const double v_ait4 = (2.0 * slice_v8[0]   + slice_v8[1])   / 3.0;
                const double b_ait3 = (2.0 * slice_base[2] + slice_base[3]) / 3.0;
                const double v_ait3 = (2.0 * slice_v8[2]   + slice_v8[3])   / 3.0;
                const double b_ms   = (126.7 * b_ait4 + 74.1 * b_ait3) / 1000.0;
                const double v_ms   = (126.7 * v_ait4 + 74.1 * v_ait3) / 1000.0;
                const double s_pct  = 100.0 * (v_ms - b_ms) / b_ms;
                printf("  [kern-only] 27B N=8 FFN-weighted slice (126.7 AIT4 + 74.1 AIT3): base %.3f ms -> v8 %.3f ms (%+.2f%%; kill bar <= -5.0%%, target <= -9.7%%)\n",
                       b_ms, v_ms, s_pct);
                slice_mask = 0;
            }
        }
    }
    fflush(stdout);

    if (det != 0) {
        CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) NT * (size_t) M * sizeof(float), stream));
    }
    launch_v8_once();
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return true;
}

#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
