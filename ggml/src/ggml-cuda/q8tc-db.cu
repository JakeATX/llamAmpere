// Single-stage SM 8.6 Q8_0 Tensor Core matvec with L2::evict_first cp.async weight streaming.
// See q8tc-db.cuh for design summary.

#include "q8tc-db.cuh"
#include "q8tc-db-ia.cuh"
#include "q8tc.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8tc-kern.cuh"
#endif

#include <atomic>
#include <cstdlib>

namespace {

static int q8tc_db_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_Q8TC_DB");
        return e && *e ? atoi(e) : 0;
    }();
    return m;
}

static bool q8tc_db_head_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q8TC_DB_HEAD");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t q8db_evict_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void q8db_cp16(void * smem, const void * gmem, const uint64_t policy) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sa), "l"(gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sa), "l"(gmem), "l"(policy) : "memory");
#endif
#else
    GGML_UNUSED_VARS(smem, gmem, policy);
#endif
}

template <int NW, bool HILO, int MINB>
static __global__ void __launch_bounds__(32 * NW, MINB) k_q8tc_evict(const q8a16_args a, const int nb, const int T) {
#ifdef AMPERE_MMA_AVAILABLE
    extern __shared__ __align__(16) uint32_t sw3[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    int k = 0;
    while (k < a.n - 1 && blockIdx.x >= a.blk_end[k]) {
        ++k;
    }
    const int tile = blockIdx.x - (k == 0 ? 0 : a.blk_end[k - 1]);
    const int nr   = a.nrows[k];
    const char * vx = a.vx[k] + (int64_t) tile * 16 * a.srow[k];
    const int64_t srow = a.srow[k];
    const int rmax = nr - 1 - tile * 16;
    const int nch  = nb / 8;
    const bool colok = gid < T;
    const float * xc = a.x[k] + (int64_t) (colok ? gid : 0) * a.sx[k] + 4 * tig;
    uint32_t * S  = sw3 + w * 16 * 68;
    uint32_t * S0 = S + gid * 68, * S1 = S + (gid + 8) * 68;
    const uint64_t l2p = q8db_evict_policy();

    auto ldx = [&](float4 (&v)[2][2], const int ch, const int j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float * xb = xc + (8 * ch + 2 * j + e) * QK8_0;
            v[e][0] = colok ? *reinterpret_cast<const float4 *>(xb)      : make_float4(0.f, 0.f, 0.f, 0.f);
            v[e][1] = colok ? *reinterpret_cast<const float4 *>(xb + 16) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = w; ch < nch; ch += NW) {
#pragma unroll
        for (int i0 = 0; i0 < 9; ++i0) {
            const int i = i0 * 32 + lane;
            if (i < 16 * 17) {
                const int r = i / 17, c = i - r * 17;
                q8db_cp16(&S[r * 68 + c * 4],
                    vx + (int64_t) min(r, rmax) * srow + (int64_t) ch * Q8TC_CHUNK_BYTES + c * 16, l2p);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        float4 xv[2][2][2];
        ldx(xv[0], ch, 0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < 3) {
                ldx(xv[(j + 1) & 1], ch, j + 1);
            }
            const uint32_t * W0 = S0 + 17 * j;
            const uint32_t * W1 = S1 + 17 * j;
            uint32_t q0[2][2], q1[2][2];
            q0[0][0] = __byte_perm(W0[tig], W0[tig + 1], 0x5432);
            q0[0][1] = __byte_perm(W0[tig + 4], W0[tig + 5], 0x5432);
            q1[0][0] = __byte_perm(W1[tig], W1[tig + 1], 0x5432);
            q1[0][1] = __byte_perm(W1[tig + 4], W1[tig + 5], 0x5432);
            q0[1][0] = W0[9 + tig];  q0[1][1] = W0[13 + tig];
            q1[1][0] = W1[9 + tig];  q1[1][1] = W1[13 + tig];
            const float dw0[2] = { __half2float(((const half *) W0)[0]), __half2float(((const half *) W0)[17]) };
            const float dw1[2] = { __half2float(((const half *) W1)[0]), __half2float(((const half *) W1)[17]) };
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint32_t a0, a2, a1, a3;
                    q8tc_i8_f16(q0[e][s], a0, a2);
                    q8tc_i8_f16(q1[e][s], a1, a3);
                    const float4 v = xv[j & 1][e][s];
                    const uint32_t b0 = q8tc_h2(v.x, v.y), b1 = q8tc_h2(v.z, v.w);
                    q8tc_mma16(c, a0, a1, a2, a3, b0, b1);
                    if constexpr (HILO) {
                        const half2 h0 = *(const half2 *) &b0, h1 = *(const half2 *) &b1;
                        const uint32_t l0 = q8tc_h2(v.x - __low2float(h0), v.y - __high2float(h0));
                        const uint32_t l1 = q8tc_h2(v.z - __low2float(h1), v.w - __high2float(h1));
                        q8tc_mma16(c, a0, a1, a2, a3, l0, l1);
                    }
                }
                acc[0] += c[0] * dw0[e];
                acc[1] += c[1] * dw0[e];
                acc[2] += c[2] * dw1[e];
                acc[3] += c[3] * dw1[e];
            }
        }
        __syncwarp();
    }

    if constexpr (NW > 1) {
        __syncthreads();
        float * red = (float *) sw3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            red[(w * 32 + lane) * 4 + i] = acc[i];
        }
        __syncthreads();
        if (w > 0) {
            return;
        }
        for (int v = 1; v < NW; ++v) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += red[(v * 32 + lane) * 4 + i];
            }
        }
    }
    float * dst = a.dst[k];
    const int64_t sd = a.sd[k];
    const int r0 = tile * 16 + gid, r1 = r0 + 8, c0 = 2 * tig, c1 = 2 * tig + 1;
    if (r0 < nr) {
        if (c0 < T) { dst[c0 * sd + r0] = acc[0]; }
        if (c1 < T) { dst[c1 * sd + r0] = acc[1]; }
    }
    if (r1 < nr) {
        if (c0 < T) { dst[c0 * sd + r1] = acc[2]; }
        if (c1 < T) { dst[c1 * sd + r1] = acc[3]; }
    }
#else
    GGML_UNUSED_VARS(a, nb, T);
    NO_DEVICE_CODE;
#endif
}

template <int NW, bool HILO, int MINB>
static void q8evict_launch(const q8a16_args & a, int T, int nb, cudaStream_t st) {
    constexpr size_t smem = (size_t) NW * 16 * 68 * sizeof(uint32_t);
    k_q8tc_evict<NW, HILO, MINB><<<a.blk_end[a.n - 1], 32 * NW, smem, st>>>(a, nb, T);
}

#endif

} // namespace

bool ggml_cuda_q8tc_db_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, int tc_mode) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int db_mode = q8tc_db_mode();
    if (db_mode == 0) {
        return false;
    }
    if (tc_mode == 0 || T < ggml_cuda_q8tc_min_t() || T > 8 || nb < 8 || nb % 8 != 0 || a.ids != nullptr || a.n < 1 ||
            ggml_cuda_q8tc_pipe() ||
            !ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const bool use_ia = (tc_mode == 2 && ggml_cuda_q8tc_ia());
    if (use_ia && !ggml_cuda_q8tc_db_ia_enabled()) {
        return false;
    }
    const int max_rows = q8tc_db_head_on() ? 262144 : 16384;
    for (int k = 0; k < a.n; ++k) {
        if (a.srow[k] % 16 != 0 || (uintptr_t) a.vx[k] % 16 != 0 || (uintptr_t) a.x[k] % 16 != 0 || a.sx[k] % 4 != 0 ||
                a.nrows[k] < 1 || a.nrows[k] > max_rows) {
            return false;
        }
    }
    uint32_t blk = 0;
    for (int k = 0; k < a.n; ++k) {
        blk += (uint32_t) ((a.nrows[k] + 15) / 16);
        a.blk_end[k] = blk;
    }
    cudaStream_t st = ctx.stream();
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_Q8TC_DB: %s first launch T=%d nb=%d n=%d\n",
            use_ia ? "k_q8tc_evict_ia" : "k_q8tc_evict", T, nb, a.n);
    }
    // Single-stage identical SMEM/occupancy to stock k_q8tc3, with L2::evict_first cache hint
    if (use_ia) {
        ggml_cuda_q8tc_db_ia_launch(a, T, nb, st);
    } else {
        const bool use_nw3 = (nb / 8 <= 9);
        if (tc_mode == 1) {
            use_nw3 ? q8evict_launch<3, false, 4>(a, T, nb, st) : q8evict_launch<6, false, 2>(a, T, nb, st);
        } else {
            use_nw3 ? q8evict_launch<3, true, 4>(a, T, nb, st) : q8evict_launch<6, true, 2>(a, T, nb, st);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, a, T, nb, tc_mode);
    return false;
#endif
}
