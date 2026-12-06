#pragma once

// [I8X] int8 Q.K for the Inkling INKREL / INKGQA prefill routes (inkfa.cu, inkgqa.cu). Opt-in: only an explicit
// GGML_CUDA_FA_I8QK_F16=1 (not the GGML_CUDA_FA_I8QK_SJ follow-on, so SJ=1 arms keep their old routes), and
// GGML_CUDA_FA_I8QK=0 turns it off. Off = the f16 kernels, byte-identical.
//
//   pre-pass : K f16 [128, n_kv, Hkv] -> int8 rows [Hkv][n_kv_pad][128] + one f32 scale per key (amax/127), rows past
//              n_kv zero (scale 0), so tile loads need no predicate
//   Q        : per (row, head) amax/127 scale, rounded to int8 in registers (A fragments of m16n8k32)
//   S        = int32 Q.K (mma m16n8k32 s8) * q scale * key scale * softmax scale; the C layout is the m16n8k16 one, so
//              bias, softmax and P.V (f16) are unchanged
// Shared K tile (per buffer, inside the f16 tile's bytes): BN rows of I8_LD bytes, then BN f32 key scales.
// m16n8k32 s8 fragments (lane = 4 gr + tq): A a0 (gr, 4tq..+3), a1 (gr+8, 4tq..), a2 (gr, 16+4tq..), a3 (gr+8, 16+4tq..);
// B b0 (k 4tq..+3, n gr), b1 (k 16+4tq.., n gr).

#include "common.cuh"
#include "fattn-i8qk.cuh"

#include <cstdlib>

constexpr int INK_I8_D  = 128;
constexpr int INK_I8_LD = INK_I8_D + 16; // shared row stride in bytes: 36 words, the 8 rows x 4 words of a B load on distinct banks
constexpr int INK_I8_PAD = 64;           // keys per head padded to this (16-byte aligned scale rows, whole tiles)

static inline bool ink_i8qk_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_F16");
        return ggml_cuda_fattn_i8qk_enabled() && e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

struct ink_i8_k {
    const int8_t * q;   // [Hkv][n_kv_pad][128]
    const float  * s;   // [Hkv][n_kv_pad]
    int n_kv_pad;
};

// one warp per key row: 4 halves per lane
static __global__ void ink_i8_quant_k(const char * __restrict__ K, const int64_t nbk1, const int64_t nbk2, const int n_kv,
        const int n_kv_pad, int8_t * __restrict__ kq, float * __restrict__ ks) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int key  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int kvh  = blockIdx.y;
    if (key >= n_kv_pad) {
        return;
    }
    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (key < n_kv) {
        const half2 * kr = (const half2 *) (K + (int64_t) kvh*nbk2 + (int64_t) key*nbk1) + 2*lane;
        const float2 a = __half22float2(kr[0]);
        const float2 b = __half22float2(kr[1]);
        x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
    }
    float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFF, am, off));
    }
    const float inv = am > 0.0f ? 127.0f/am : 0.0f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(x[i]*inv)));
        w |= ((uint32_t) (q & 0xFF)) << (8*i);
    }
    const int64_t row = (int64_t) kvh*n_kv_pad + key;
    reinterpret_cast<uint32_t *>(kq + row*INK_I8_D)[lane] = w;
    if (lane == 0) {
        ks[row] = am/127.0f;
    }
}

// host: quantize K of a node into pool buffers owned by the caller
static inline ink_i8_k ink_i8_prepare(ggml_backend_cuda_context & ctx, const char * K, const int64_t nbk1, const int64_t nbk2,
        const int n_kv, const int Hkv, ggml_cuda_pool_alloc<int8_t> & kq, ggml_cuda_pool_alloc<float> & ks) {
    const int n_kv_pad = (n_kv + INK_I8_PAD - 1)/INK_I8_PAD*INK_I8_PAD;
    kq.alloc(ctx.pool(), (size_t) Hkv*n_kv_pad*INK_I8_D);
    ks.alloc(ctx.pool(), (size_t) Hkv*n_kv_pad);
    ink_i8_quant_k<<<dim3(n_kv_pad/8, Hkv), 8*WARP_SIZE, 0, ctx.stream()>>>(K, nbk1, nbk2,
        n_kv, n_kv_pad, kq.get(), ks.get());
    CUDA_CHECK(cudaGetLastError());
    return { kq.get(), ks.get(), n_kv_pad };
}

static __device__ __forceinline__ void ink_i8_mma(int (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

static __device__ __forceinline__ uint32_t ink_i8_pack(const float * x, const float inv) {
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(x[i]*inv)));
        w |= ((uint32_t) (q & 0xFF)) << (8*i);
    }
    return w;
}

// A fragments of rows qa / qb (f32, 128 values; nullptr = zero row) and their scales (amax/127, times mul)
static __device__ __forceinline__ void ink_i8_load_q(const float * qa, const float * qb, const int tq, const float mul,
        uint32_t (&qi)[INK_I8_D/32][4], float & sa, float & sb) {
    float xa[INK_I8_D/32][8], xb[INK_I8_D/32][8];
    float ama = 0.0f, amb = 0.0f;
#pragma unroll
    for (int ks = 0; ks < INK_I8_D/32; ++ks) {
#pragma unroll
        for (int hlf = 0; hlf < 2; ++hlf) {
            const int d = ks*32 + hlf*16 + 4*tq;
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                const float2 a = qa ? *reinterpret_cast<const float2 *>(qa + d + i) : make_float2(0.0f, 0.0f);
                const float2 b = qb ? *reinterpret_cast<const float2 *>(qb + d + i) : make_float2(0.0f, 0.0f);
                xa[ks][4*hlf + i] = a.x; xa[ks][4*hlf + i + 1] = a.y;
                xb[ks][4*hlf + i] = b.x; xb[ks][4*hlf + i + 1] = b.y;
                ama = fmaxf(ama, fmaxf(fabsf(a.x), fabsf(a.y)));
                amb = fmaxf(amb, fmaxf(fabsf(b.x), fabsf(b.y)));
            }
        }
    }
    ama = fmaxf(ama, __shfl_xor_sync(0xFFFFFFFF, ama, 1));
    ama = fmaxf(ama, __shfl_xor_sync(0xFFFFFFFF, ama, 2));
    amb = fmaxf(amb, __shfl_xor_sync(0xFFFFFFFF, amb, 1));
    amb = fmaxf(amb, __shfl_xor_sync(0xFFFFFFFF, amb, 2));
    const float ia = ama > 0.0f ? 127.0f/ama : 0.0f;
    const float ib = amb > 0.0f ? 127.0f/amb : 0.0f;
#pragma unroll
    for (int ks = 0; ks < INK_I8_D/32; ++ks) {
        qi[ks][0] = ink_i8_pack(&xa[ks][0], ia);
        qi[ks][1] = ink_i8_pack(&xb[ks][0], ib);
        qi[ks][2] = ink_i8_pack(&xa[ks][4], ia);
        qi[ks][3] = ink_i8_pack(&xb[ks][4], ib);
    }
    sa = ama/127.0f*mul;
    sb = amb/127.0f*mul;
}

// int8 K rows [k0, k0 + BN) of one KV head and their scales into a shared tile (cp.async, 16-byte chunks; the padded
// buffer holds every row the tile lists can name)
template <int NT, int BN>
static __device__ __forceinline__ void ink_i8_load_k(char * dst, const ink_i8_k & k, const int kvh, const int k0, const int tid) {
#ifdef AMPERE_MMA_AVAILABLE
    const int8_t * src = k.q + ((int64_t) kvh*k.n_kv_pad + k0)*INK_I8_D;
    constexpr int chunks = BN*(INK_I8_D/16);
#pragma unroll
    for (int c0 = 0; c0 < chunks; c0 += NT) {
        const int c = c0 + tid;
        if (chunks % NT == 0 || c < chunks) {
            const int row = c / (INK_I8_D/16);
            const int col = (c % (INK_I8_D/16))*16;
            const unsigned a = (unsigned) __cvta_generic_to_shared(dst + row*INK_I8_LD + col);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src + row*INK_I8_D + col) : "memory");
        }
    }
    if (tid < BN/4) {
        const float * s = k.s + (int64_t) kvh*k.n_kv_pad + k0;
        const unsigned a = (unsigned) __cvta_generic_to_shared(dst + BN*INK_I8_LD + 16*tid);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(s + 4*tid) : "memory");
    }
#else
    GGML_UNUSED_VARS(dst, k, kvh, k0, tid);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// s[j] (C layout, keys 8 j + 2 tq + e) = Q.K of n8 key block j of the shared tile, scaled
static __device__ __forceinline__ void ink_i8_qk(float (&s)[4], const char * tile, const int BN, const int j, const int gr,
        const int tq, const uint32_t (&qi)[INK_I8_D/32][4], const float sa, const float sb) {
    int c[4] = {0, 0, 0, 0};
    const char * kr = tile + (8*j + gr)*INK_I8_LD + 4*tq;
#pragma unroll
    for (int ks = 0; ks < INK_I8_D/32; ++ks) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(kr + 32*ks);
        const uint32_t b1 = *reinterpret_cast<const uint32_t *>(kr + 32*ks + 16);
        ink_i8_mma(c, qi[ks], b0, b1);
    }
    const float2 ksc = *reinterpret_cast<const float2 *>(tile + BN*INK_I8_LD + (8*j + 2*tq)*sizeof(float));
    s[0] = (float) c[0]*sa*ksc.x;
    s[1] = (float) c[1]*sa*ksc.y;
    s[2] = (float) c[2]*sb*ksc.x;
    s[3] = (float) c[3]*sb*ksc.y;
}
