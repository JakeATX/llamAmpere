// AIT5V_U2_512 strip-staged prefill IGEMM, see ait5v-igemm.cuh.
//
// Fragment layout D: [slab][kc = K/128][j = 0..3][lane] uint4 (2048 B per slab chunk). The k order inside a 128-K chunk
// is permuted so the GEMM reads each token's activations with two conflict-free 16 B shared loads per chunk: lane
// (g, t) at k32 step j holds group t of the chunk, steps 2j (a0 / a1, rows g / g+8) and 2j+1 (a2 / a3), and the
// activation registers b0 / b1 are bytes 32t+8j .. 32t+8j+7 of the chunk. Both sides use the same map, so the int32
// sums are the plain dot products.

#include "ait5v-igemm.cuh"
#include "ai4-igemm-glue.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ait5v_igemm_try(ggml_backend_cuda_context &, const uint8_t *, const int8_t *, const float *, const float *,
                               float *, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    return false;
}

void ggml_cuda_ait5v_igemm_raw(const uint8_t *, void *, size_t, const int8_t *, const float *, const float *,
                               float *, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace ait5v_ig {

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

// fine bits of step m (0..7) of an 8-step group, << 3
static __device__ __forceinline__ uint32_t fine_sh3(uint32_t p0, uint32_t p1, uint32_t p2, int m) {
    const uint32_t lo_w = (m < 4) ? p0 : p1;
    return (((lo_w >> ((m & 3) << 1)) & 0x03030303u) << 3) | (((p2 >> m) & 0x01010101u) << 5);
}

// one CTA per 16 x 512 block (blockIdx.x = slab*n_blk + blk of this strip), warp w = chunk w of the block
static __global__ void __launch_bounds__(128) k_ait5v_decode_frag(
        const uint8_t * __restrict__ W, uint4 * __restrict__ D) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_blk[BLK_B];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * src = W + (int64_t) blockIdx.x*BLK_B;
    const uint64_t pol = l2_evict_first_pol();
    const uint32_t sb = (uint32_t) __cvta_generic_to_shared(s_blk);
    for (int i = tid; i < BLK_B/16; i += 128) {
        cp_async_cg16_ef(sb + (uint32_t) (i*16), src + (size_t) i*16u, pol);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int grp = warp*4 + t;
    const uint32_t * cw_lo = reinterpret_cast<const uint32_t *>(s_blk + CW_OFF) + g*32;
    const uint32_t * cw_hi = cw_lo + 8*32;
    const uint32_t * fw_lo = reinterpret_cast<const uint32_t *>(s_blk + FW_OFF) + g*48 + grp*3;
    const uint32_t * fw_hi = fw_lo + 8*48;
    // words of group grp: [0] = the last word of the previous group (ring wraps), [1] steps 0..3, [2] steps 4..7
    const uint32_t wl[3] = { cw_lo[(grp*2 - 1) & 31], cw_lo[grp*2], cw_lo[grp*2 + 1] };
    const uint32_t wh[3] = { cw_hi[(grp*2 - 1) & 31], cw_hi[grp*2], cw_hi[grp*2 + 1] };
    const uint32_t fl0 = fw_lo[0], fl1 = fw_lo[1], fl2 = fw_lo[2];
    const uint32_t fh0 = fw_hi[0], fh1 = fw_hi[1], fh2 = fw_hi[2];

    uint4 * out = D + ((int64_t) blockIdx.x*4 + warp)*128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int m0 = 2*j;
        const int m1 = 2*j + 1;
        const int w0 = m0 >> 2;
        const int w1 = m1 >> 2;
        const uint32_t pm0 = 0x1234u + 0x1111u*(uint32_t) (m0 & 3);
        const uint32_t pm1 = 0x1234u + 0x1111u*(uint32_t) (m1 & 3);
        const uint32_t k00 = c_k0[m0 & 3], k10 = c_k1[m0 & 3];
        const uint32_t k01 = c_k0[m1 & 3], k11 = c_k1[m1 & 3];
        uint4 a;
        a.x = decode_q4<3, true>(wl[w0], wl[w0 + 1], pm0, k00, k10, fine_sh3(fl0, fl1, fl2, m0));
        a.y = decode_q4<3, true>(wh[w0], wh[w0 + 1], pm0, k00, k10, fine_sh3(fh0, fh1, fh2, m0));
        a.z = decode_q4<3, true>(wl[w1], wl[w1 + 1], pm1, k01, k11, fine_sh3(fl0, fl1, fl2, m1));
        a.w = decode_q4<3, true>(wh[w1], wh[w1 + 1], pm1, k01, k11, fine_sh3(fh0, fh1, fh2, m1));
        out[j*32 + lane] = a;
    }
#else
    (void) W; (void) D;
#endif
}

static __device__ __forceinline__ void mma_u8s8(int (&c)[4], const uint4 & a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

// grid = (token tiles, M tiles of this strip). W / D / Y start at the strip's first row.
static __global__ void __launch_bounds__(THREADS, 1) k_ait5v_igemm(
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

    // copy roles: A rows (tid >> 7) + 2r, uint4 (tid & 127); X columns (tid >> 3) + 32r, 16 B unit (tid & 7)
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

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * stp = smem + (kc % STAGES)*STAGE_BYTES;
        const uint4   * sa  = reinterpret_cast<const uint4 *>(stp) + wm*4*128;
        const uint8_t * sx  = stp + A_BYTES;

#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            uint4 xb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = wn*32 + nt*8 + g;   // c & 7 == g
                xb[nt] = *reinterpret_cast<const uint4 *>(sx + c*128 + (((2*t + jh) ^ g)*16));
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const uint4 a = sa[mt*128 + (2*jh + jj)*32 + lane];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_u8s8(p[mt][nt], a, jj ? xb[nt].z : xb[nt].x, jj ? xb[nt].w : xb[nt].y);
                    }
                }
            }
            if (jh == 0) {
                // the slot of chunk kc + STAGES - 1 was last read in iteration kc - 1, freed by this iteration's barrier
                if (kc + STAGES - 1 < nk) {
                    load_stage(kc + STAGES - 1);
                }
                cp_async_commit();
            }
        }

        if (kc & 1) {
            // end of H256 kc >> 1: the exact k_ait5v_prefill_imma epilogue
            const uint8_t * sc  = smem + STAGES*STAGE_BYTES + ((kc >> 1) & 1)*SC_BYTES;
            const __half  * sd  = reinterpret_cast<const __half *>(sc) + wm*4*16;
            const float   * sxd = reinterpret_cast<const float *>(sc + SC_D);
            const float   * sxs = sxd + BN;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = wn*32 + nt*8 + 2*t;
                const float xd0 = sxd[c];
                const float xd1 = sxd[c + 1];
                const float xs0 = sxs[c]*neg_c;
                const float xs1 = sxs[c + 1]*neg_c;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const float d_lo = __half2float(sd[mt*16 + g]);
                    const float d_hi = __half2float(sd[mt*16 + g + 8]);
                    acc[mt][nt][0] = fmaf(d_lo, fmaf((float) p[mt][nt][0], xd0, xs0), acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(d_lo, fmaf((float) p[mt][nt][1], xd1, xs1), acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(d_hi, fmaf((float) p[mt][nt][2], xd0, xs0), acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(d_hi, fmaf((float) p[mt][nt][3], xd1, xs1), acc[mt][nt][3]);
                    p[mt][nt][0] = 0;
                    p[mt][nt][1] = 0;
                    p[mt][nt][2] = 0;
                    p[mt][nt][3] = 0;
                }
            }
        }
    }
    cp_async_wait<0>();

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

static void set_smem_attr() {
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && !done[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_ait5v_igemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(k_ait5v_igemm, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        done[dev] = true;
    }
}

// rows per strip: whole 128-row tiles, balanced, fragment scratch (m_strip*K bytes) under cap
static int64_t strip_rows(int64_t M, int64_t K, size_t cap) {
    const int64_t tiles     = (M + 127)/128;
    const int64_t max_tiles = std::max<int64_t>(1, (int64_t) (cap/(128*(size_t) K)));
    const int64_t n_strips  = (tiles + max_tiles - 1)/max_tiles;
    const int64_t s_tiles   = (tiles + n_strips - 1)/n_strips;
    return std::min(M, s_tiles*128);
}

static void run_strips(const uint8_t * W, uint4 * D, int64_t m_strip,
                       const int8_t * Xq, const float * Xd, const float * Xs,
                       float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    set_smem_attr();
    const int64_t n_blk = K/512;
    const int64_t slab_bytes = n_blk*BLK_B;
    for (int64_t m0 = 0; m0 < M; m0 += m_strip) {
        const int64_t m_cur = std::min(m_strip, M - m0);
        const uint8_t * Ws = W + (m0/16)*slab_bytes;
        k_ait5v_decode_frag<<<(unsigned) ((m_cur/16)*n_blk), 128, 0, stream>>>(Ws, D);
        const dim3 grid((unsigned) ((N + BN - 1)/BN), (unsigned) ((m_cur/16 + SLABS - 1)/SLABS));
        k_ait5v_igemm<<<grid, THREADS, SMEM_BYTES, stream>>>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, (int) m_cur, (int) N, (int) K);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool env_legacy() {
    const char * d = std::getenv("LLAMA_DEFAULTS");
    return d != nullptr && std::strcmp(d, "legacy") == 0;
}

// 0 = off, 1 = forced on, 2 = auto (VRAM gate)
static int igemm_mode() {
    static const int v = [] {
        const char * e = std::getenv("GGML_CUDA_AIT5V_IGEMM");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0 ? 1 : 0;
        }
        return env_legacy() ? 0 : 2;
    }();
    return v;
}

static int64_t igemm_min_n() {
    static const int64_t v = [] {
        const char * e = std::getenv("GGML_CUDA_AIT5V_IGEMM_MIN_N");
        const long n = (e != nullptr && e[0] != '\0') ? std::atol(e) : 256;
        return (int64_t) std::max(17L, n);
    }();
    return v;
}

static size_t strip_cap() {
    static const size_t v = [] {
        const char * e = std::getenv("GGML_CUDA_AIT5V_IGEMM_STRIP_MB");
        const long mb = (e != nullptr && e[0] != '\0') ? std::atol(e) : 48;
        return (size_t) std::max(8L, mb) << 20;
    }();
    return v;
}

} // namespace ait5v_ig

bool ggml_cuda_ait5v_igemm_try(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        cudaStream_t stream) {
    const int mode = ait5v_ig::igemm_mode();
    if (mode == 0 || N < ait5v_ig::igemm_min_n() || N > INT32_MAX || M <= 0 || M > INT32_MAX || (M % 16) != 0 ||
            K <= 0 || K > INT32_MAX || (K % 512) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(Xq)) & 15u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (mode == 2 && !ggml_cuda_igemm_vram_ok(ctx.device)) {
        return false;
    }
    const int64_t m_strip = ait5v_ig::strip_rows(M, K, ait5v_ig::strip_cap());
    ggml_cuda_pool_alloc<uint8_t> dec(ctx.pool(), (size_t) m_strip*(size_t) K);
    if (dec.get() == nullptr || (reinterpret_cast<uintptr_t>(dec.get()) & 15u) != 0u) {
        return false;
    }
    ait5v_ig::run_strips(W, reinterpret_cast<uint4 *>(dec.get()), m_strip, Xq, Xd, Xs, Y, ldy, M, N, K, stream);
    return true;
}

void ggml_cuda_ait5v_igemm_raw(
        const uint8_t * W, void * D, size_t D_bytes,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        cudaStream_t stream) {
    GGML_ASSERT(M > 0 && (M % 16) == 0 && K > 0 && (K % 512) == 0 && N > 0);
    GGML_ASSERT(D != nullptr && D_bytes >= (size_t) 128*(size_t) K);
    const int64_t m_strip = ait5v_ig::strip_rows(M, K, D_bytes);
    ait5v_ig::run_strips(W, reinterpret_cast<uint4 *>(D), m_strip, Xq, Xd, Xs, Y, ldy, M, N, K, stream);
}

#endif // NVIDIA CUDA
