// Prompt product of AIT5V_U2_512 weights, 128 rows x 128 columns a block, see ait5v-igemm2.cuh. Fragments, copies and shared memory as in ait5v-igemm.cu.
#include "ait5v-igemm2.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ait5v_igemm2_on() { return false; }

void ggml_cuda_ait5v_igemm2_launch(const uint8_t *, const uint4 *, const int8_t *, const float *, const float *, float *, int64_t, int, int, int, cudaStream_t) {
    GGML_ABORT("not built");
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace ait5v_ig2 {

using namespace ait5v_kern;

constexpr int SLABS       = 8;                 // BM = 128 rows
constexpr int BN          = 128;
constexpr int STAGES      = 3;
constexpr int THREADS     = 256;               // 8 warps = 2 (M) x 4 (N), warp tile 64 x 32
constexpr int A_BYTES     = SLABS*2048;
constexpr int X_BYTES     = BN*128;
constexpr int STAGE_BYTES = A_BYTES + X_BYTES;
constexpr int SC_D        = SLABS*32;          // fp16 row scales of the current 512-K block
constexpr int SC_BYTES    = SC_D + 2*BN*4;     // + xd, xs of the current H256
constexpr int SMEM_BYTES  = STAGES*STAGE_BYTES + 2*SC_BYTES;
static_assert(SMEM_BYTES <= 101376, "SM 8.6 shared memory");

static __device__ __forceinline__ void mma_u8s8(int (&c)[4], const uint4 & a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

static __global__ void __launch_bounds__(THREADS, 1) k_ait5v_igemm2(
        const uint8_t * __restrict__ W, const uint4 * __restrict__ D,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int64_t ldy, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int n0     = blockIdx.x*BN;
    const int slab0  = blockIdx.y*SLABS;
    const int nslab  = M >> 4;
    const int nk     = K >> 7;
    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    constexpr float neg_c = neg_centre_eff<3, true>();

    const int a_u  = tid & 127;
    const int a_s0 = tid >> 7;
    const int x_u  = tid & 7;
    const int x_c0 = tid >> 3;
    const uint32_t x_sw = (uint32_t) ((x_u ^ (x_c0 & 7))*16);

    auto load_stage = [&](int kc) {
        const uint32_t st = sbase + (uint32_t) ((kc % STAGES)*STAGE_BYTES);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s = a_s0 + 2*r;
            const bool ok = slab0 + s < nslab;
            const uint4 * src = ok ? D + ((int64_t) (slab0 + s)*nk + kc)*128 + a_u : D;
            cp_async_cg16_z(st + (uint32_t) ((s*128 + a_u)*16), src, ok);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int c = x_c0 + 32*r;
            const bool ok = n0 + c < N;
            const int8_t * src = ok ? Xq + (int64_t) (n0 + c)*K + kc*128 + x_u*16 : Xq;
            cp_async_cg16_z(st + (uint32_t) (A_BYTES + c*128) + x_sw, src, ok);
        }
        if ((kc & 1) == 0) {
            const int h = kc >> 1;
            const uint32_t sc = sbase + (uint32_t) (STAGES*STAGE_BYTES + (h & 1)*SC_BYTES);
            if (tid < 2*SLABS) {
                const int s = tid >> 1;
                const bool ok = slab0 + s < nslab;
                const uint8_t * src = ok ? W + ((int64_t) (slab0 + s)*n_blk + (kc >> 2))*BLK_B + (tid & 1)*16 : W;
                cp_async_cg16_z(sc + (uint32_t) (tid*16), src, ok);
            }
            const int c = tid & (BN - 1);
            const bool ok = n0 + c < N;
            if (tid < BN) {
                cp_async_ca4_z(sc + (uint32_t) (SC_D + c*4), ok ? Xd + (int64_t) (n0 + c)*n_h256 + h : Xd, ok);
            } else {
                cp_async_ca4_z(sc + (uint32_t) (SC_D + BN*4 + c*4), ok ? Xs + (int64_t) (n0 + c)*n_h256 + h : Xs, ok);
            }
        }
    };

    int   p[4][4][4];
    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[mt][nt][i]   = 0;
                acc[mt][nt][i] = 0.0f;
            }
        }
    }
    float xd[4][2], xs[4][2], d[4][2]; // scales of the 256 values that end with this step: columns 2 t, 2 t + 1 of 8, rows g, g + 8 of 16
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xd[i][0] = xd[i][1] = xs[i][0] = xs[i][1] = d[i][0] = d[i][1] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        cp_async_commit();
    }

    // The sums of 16 rows into their results, the arithmetic of k_ait5v_prefill_imma
    const auto scale = [&](const int mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[mt][nt][i] = fmaf(d[mt][i/2], fmaf((float) p[mt][nt][i], xd[nt][i%2], xs[nt][i%2]), acc[mt][nt][i]);
                p[mt][nt][i]   = 0;
            }
        }
    };

    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * stp = smem + (kc % STAGES)*STAGE_BYTES;
        const uint4   * sa  = reinterpret_cast<const uint4 *>(stp) + wm*4*128;
        const uint8_t * sx  = stp + A_BYTES;

        uint4 xb[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = wn*32 + nt*8 + g;   // c & 7 == g
            xb[nt][0] = *reinterpret_cast<const uint4 *>(sx + c*128 + (((2*t)     ^ g)*16));
            xb[nt][1] = *reinterpret_cast<const uint4 *>(sx + c*128 + (((2*t + 1) ^ g)*16));
        }
        const auto products = [&](const int mt, const int j0) { // 64 of the 128 values of K for 16 rows
#pragma unroll
            for (int j = j0; j < j0 + 2; ++j) {
                const uint4 a = sa[mt*128 + j*32 + lane];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint4 & x = xb[nt][j >> 1];
                    mma_u8s8(p[mt][nt], a, (j & 1) ? x.z : x.x, (j & 1) ? x.w : x.y);
                }
            }
        };
        const auto copies = [&]() { // the place of step kc + STAGES - 1 was last read in step kc - 1
            if (kc + STAGES - 1 < nk) {
                load_stage(kc + STAGES - 1);
            }
            cp_async_commit();
        };

        if (kc & 1) {
            const uint8_t * sc  = smem + STAGES*STAGE_BYTES + ((kc >> 1) & 1)*SC_BYTES;
            const __half  * sd  = reinterpret_cast<const __half *>(sc) + wm*4*16;
            const float   * sxd = reinterpret_cast<const float *>(sc + SC_D);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float2 a = *reinterpret_cast<const float2 *>(sxd + wn*32 + nt*8 + 2*t);
                const float2 b = *reinterpret_cast<const float2 *>(sxd + BN + wn*32 + nt*8 + 2*t);
                xd[nt][0] = a.x;
                xd[nt][1] = a.y;
                xs[nt][0] = b.x*neg_c;
                xs[nt][1] = b.y*neg_c;
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                d[mt][0] = __half2float(sd[mt*16 + g]);
                d[mt][1] = __half2float(sd[mt*16 + g + 8]);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                products(mt, 0);
                if (mt > 0) {
                    scale(mt - 1);
                }
                products(mt, 2);
                if (mt == 0) {
                    copies();
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                products(mt, 0);
                if (mt == 1) {
                    scale(3); // of the step before, for the first step: zeros
                }
                products(mt, 2);
                if (mt == 0) {
                    copies();
                }
            }
        }
    }
    cp_async_wait<0>();
    scale(3);

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int slab = slab0 + wm*4 + mt;
        if (slab >= nslab) {
            continue;
        }
        const int r = slab*16 + g;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = n0 + wn*32 + nt*8 + 2*t;
            if (c < N) {
                Y[(int64_t) c*ldy + r]     = acc[mt][nt][0];
                Y[(int64_t) c*ldy + r + 8] = acc[mt][nt][2];
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1)*ldy + r]     = acc[mt][nt][1];
                Y[(int64_t) (c + 1)*ldy + r + 8] = acc[mt][nt][3];
            }
        }
    }
#else
    (void) W; (void) D; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

} // namespace ait5v_ig2

bool ggml_cuda_ait5v_igemm2_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AIT5V_IGEMM_OVERLAP");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}

void ggml_cuda_ait5v_igemm2_launch(const uint8_t * W, const uint4 * D, const int8_t * Xq, const float * Xd, const float * Xs,
                                   float * Y, const int64_t ldy, const int M, const int N, const int K, cudaStream_t stream) {
    using namespace ait5v_ig2;
    static std::atomic<uint64_t> raised{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 64 || !(raised.load(std::memory_order_acquire) >> dev & 1)) {
        CUDA_CHECK(cudaFuncSetAttribute(k_ait5v_igemm2, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(k_ait5v_igemm2, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        if (dev < 64) {
            raised.fetch_or(uint64_t(1) << dev, std::memory_order_release);
        }
    }
    const dim3 grid((unsigned) ((N + BN - 1)/BN), (unsigned) ((M/16 + SLABS - 1)/SLABS));
    k_ait5v_igemm2<<<grid, THREADS, SMEM_BYTES, stream>>>(W, D, Xq, Xd, Xs, Y, ldy, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AIT5V_IGEMM2] prompt products scale their sums under the next products (%d x %d, %d columns); "
                "GGML_CUDA_AIT5V_IGEMM_OVERLAP=0 turns it off\n", M, K, N);
    }
}

#endif // NVIDIA CUDA
