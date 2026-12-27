// See amp-aif25.cuh. A state times the format's multiplier is a product p of eight nibbles n0 .. n7 and gives two weights,
// w0 = n7 + n6 + n2 and w1 = n5 + n4 + n3. With l = p & 0x0F0F0F0F, by bytes p = l + 16 h, and with activations x0, x1
//   w0 x0 + w1 x1 = l.(0, x0, x1, x0) + h.(0, x1, x1, x0) = l.c0 + (p.c1 - l.c1)/16
// so the tensor cores take l and p as they are, against two columns c0 and c1 for each token: one multiply-add and one AND for a pair
// of weights. All sums are integers, the division leaves no rest
#include "amp-aif25.cuh"
#include "common.cuh"
#include "rq4.cuh"

#include <algorithm>
#include <cstdlib>

namespace {

constexpr uint32_t MUL   = 0x87D8D12Du;
constexpr float    BIAS  = -22.5f;
constexpr int      CHUNK = 640; // bytes of 16 rows x 128 columns
constexpr int      SCALE = 32;  // bytes of 16 scales in front of each span

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#ifdef RQ4_PRE_AMPERE
    __trap(); (void) d; (void) a; (void) b0; (void) b1;
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t prmt(const uint32_t a, const uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(a), "r"(sel));
    return d;
}

// One block: SLABS slabs of 16 rows; each warp takes every WARPS-th chunk of 128 columns, two chunks wait in shared memory.
// Lane g*4 + t: rows g and g + 8, tokens t
template <int SPAN, int SLABS, int WARPS>
constexpr int smem_bytes() {
    return std::max(WARPS*2*SLABS*CHUNK, (WARPS - 1)*SLABS*2*128);
}

template <int SPAN, int SLABS, int WARPS>
__global__ void __launch_bounds__(WARPS*32, SLABS == 2 ? 6 : 4) amp_aif25(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ X, const float2 * __restrict__ Xds, float * __restrict__ Y,
        const int M, const int K, const int N) {
    constexpr int CS = SPAN/128, BLOCK = SCALE + CS*CHUNK, STAGE = SLABS*CHUNK;
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nk = K/128;
    const int64_t slab_bytes = (int64_t) (nk/CS)*BLOCK;

    const uint8_t * slab[SLABS]; // the second one of the last block may not exist: it reads the first again and writes nothing
    bool live[SLABS];
#pragma unroll
    for (int i = 0; i < SLABS; ++i) {
        const int s = (int) blockIdx.x*SLABS + i;
        live[i] = s*16 < M;
        slab[i] = W + (int64_t) (live[i] ? s : (int) blockIdx.x*SLABS)*slab_bytes;
    }

    uint8_t * ring = smem + warp*2*STAGE;
    auto load = [&](const int kc, const int stage) {
#pragma unroll
        for (int i = 0; i < SLABS; ++i) {
            const uint8_t * src = slab[i] + (int64_t) (kc/CS)*BLOCK + SCALE + (kc % CS)*CHUNK;
            uint8_t *       dst = ring + stage*STAGE + i*CHUNK;
            rq4::cp_async16(dst + lane*16, src + lane*16, true);
            if (lane < 8) {
                rq4::cp_async16(dst + 512 + lane*16, src + 512 + lane*16, true);
            }
        }
        rq4::cp_async_commit();
    };

    // the 80 bits of this lane's 32 columns start in word wb of its row, 16 bits in for odd t; the last word wraps around
    const int      wb = (t*5) >> 1, w3 = wb + 3 == 10 ? 0 : wb + 3;
    const uint32_t sh = (t & 1)*16;
    // column 2n of the tensor cores: c0 of token n, column 2n + 1: c1. Lane group g feeds bytes of token g/2
    const uint32_t s0 = g & 1 ? 0x0114u : 0x0104u, s1 = g & 1 ? 0x2334u : 0x2324u;

    float acc[SLABS][2] = {};
    load(warp, 0);

    auto step = [&](const int kc, const int stage) {
        uint4 x[2] = {};
        if (g/2 < N) {
            const uint4 * p = (const uint4 *) (X + (int64_t) (g/2)*K + kc*128 + t*32);
            x[0] = __ldg(p);
            x[1] = __ldg(p + 1);
        }
        const float2 ds = t < N ? __ldg(Xds + (int64_t) t*nk + kc) : make_float2(0.0f, 0.0f);
        float r[SLABS][2];
#pragma unroll
        for (int i = 0; i < SLABS; ++i) {
            const half * p = (const half *) (slab[i] + (int64_t) (kc/CS)*BLOCK);
            r[i][0] = __half2float(__ldg(p + g));
            r[i][1] = __half2float(__ldg(p + g + 8));
        }
        rq4::cp_async_wait<0>();
        __syncwarp();
        if (kc + WARPS < nk) {
            load(kc + WARPS, stage ^ 1);
        }

        uint32_t u[SLABS][2][3];
#pragma unroll
        for (int i = 0; i < SLABS; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t * p = (const uint32_t *) (ring + stage*STAGE + i*CHUNK) + (g + 8*h)*10;
                const uint32_t a = p[wb], b = p[wb + 1], c = p[wb + 2], d = p[w3];
                u[i][h][0] = __funnelshift_r(a, b, sh);
                u[i][h][1] = __funnelshift_r(b, c, sh);
                u[i][h][2] = __funnelshift_r(c, d, sh);
            }
        }
        const uint32_t xw[8] = { x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w };
        int cl[SLABS][4] = {}, cp[SLABS][4] = {};
#pragma unroll
        for (int q = 0; q < 4; ++q) { // 8 columns: four states of 16 bits, 5 bits apart
#pragma unroll
            for (int i = 0; i < SLABS; ++i) {
                uint32_t f[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    f[h] = q == 0 ? u[i][h][0] : __funnelshift_r(u[i][h][q == 1 ? 0 : 1], u[i][h][q == 1 ? 1 : 2], q == 1 ? 20u : q == 2 ? 8u : 28u);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t p[4] = {
                        ((f[0] >> 10*h      ) & 0xFFFFu)*MUL, ((f[1] >> 10*h      ) & 0xFFFFu)*MUL,
                        ((f[0] >> (10*h + 5)) & 0xFFFFu)*MUL, ((f[1] >> (10*h + 5)) & 0xFFFFu)*MUL };
                    const uint32_t l[4] = { p[0] & 0x0F0F0F0Fu, p[1] & 0x0F0F0F0Fu, p[2] & 0x0F0F0F0Fu, p[3] & 0x0F0F0F0Fu };
                    const uint32_t b0 = prmt(xw[2*q + h], s0), b1 = prmt(xw[2*q + h], s1);
                    mma_u8s8(cl[i], l, b0, b1);
                    mma_u8s8(cp[i], p, b0, b1);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < SLABS; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sum = cl[i][2*h] + ((cp[i][2*h + 1] - cl[i][2*h + 1]) >> 4);
                acc[i][h] += r[i][h]*__fmaf_rn(ds.y, BIAS, (float) sum*ds.x);
            }
        }
    };
#pragma unroll 1
    for (int kc = warp; kc < nk; kc += 2*WARPS) {
        step(kc, 0);
        if (kc + WARPS < nk) {
            step(kc + WARPS, 1);
        }
    }

    rq4::cp_async_wait<0>();
    __syncthreads();
    float * red = (float *) smem;
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < SLABS*2; ++i) {
            red[((warp - 1)*SLABS*2 + i)*32 + lane] = acc[i/2][i & 1];
        }
    }
    __syncthreads();
    if (warp > 0 || t >= N) {
        return;
    }
#pragma unroll
    for (int i = 0; i < SLABS*2; ++i) {
        float sum = acc[i/2][i & 1];
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            sum += red[(w*SLABS*2 + i)*32 + lane];
        }
        if (live[i/2]) {
            Y[(int64_t) t*M + ((int) blockIdx.x*SLABS + i/2)*16 + g + 8*(i & 1)] = sum;
        }
    }
}

template <int SPAN, int SLABS, int WARPS>
void launch(const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y, int M, int K, int N, cudaStream_t stream) {
    const int blocks = (M/16 + SLABS - 1)/SLABS;
    amp_aif25<SPAN, SLABS, WARPS><<<blocks, WARPS*32, smem_bytes<SPAN, SLABS, WARPS>(), stream>>>(W, X_q8, X_ds, Y, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_amp_aif25_try(const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y, const int M, const int K, const int N,
                             const int span, cudaStream_t stream) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_AIF25");
        return e && atoi(e) != 0;
    }();
    // up to 2,560 rows k_aif25v3_decode_* share the columns out differently
    if (!on || N > 4 || M <= 2560 || M % 16 != 0) {
        return false;
    }
    static const bool logged = [] {
        GGML_LOG_WARN("[AMP_AIF25] fractional 2.5-bit weights times 1 to 4 tokens without unpacking (GGML_CUDA_AMP_AIF25=0: as before)\n");
        return true;
    }();
    (void) logged;
    const bool wide = M <= 6144 && K >= 4096; // the warps as in dispatch_dense_slice: the same order of additions
    if (span == 256) {
        wide ? launch<256, 1, 8>(W, X_q8, X_ds, Y, M, K, N, stream) : launch<256, 2, 4>(W, X_q8, X_ds, Y, M, K, N, stream);
    } else {
        wide ? launch<128, 1, 8>(W, X_q8, X_ds, Y, M, K, N, stream) : launch<128, 2, 4>(W, X_q8, X_ds, Y, M, K, N, stream);
    }
    return true;
}
