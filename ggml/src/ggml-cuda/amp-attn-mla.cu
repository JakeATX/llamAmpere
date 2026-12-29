// See amp-attn.cuh: decode attention on the F16 cache of a multi-head latent attention, one query token per user.
// All query heads attend to one KV head: its key is the latent state and the rotary part (512 + 64 channels), its value the latent state. The generic kernel has a
// block per query head, so every one of them reads that KV head again. Here a block reads a strip of 16 cells once for all heads:
//   - each of its 8 warps takes 72 channels of K and 64 of V (mma.sync m16n8k16, fragment layout: PTX ISA 9.7.13.4.8, 16 query heads per product)
//   - a score is a sum over the warps. Every warp adds up those of two (four) query heads, keeps their maximum and sum and hands the weights back as F16
//   - the results stay in the registers. Blocks meet in pairs on a tree: the first of two leaves its part and ends, the second one adds it. Which of the two is
//     first does not change a bit: the part of the lower strips always comes first in the sum
#include "amp-attn-kernel.cuh"
#include "fattn-common.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

static constexpr int AMP_MLA_DK    = 576;
static constexpr int AMP_MLA_DV    = 512;
static constexpr int AMP_MLA_W     = 8;
static constexpr int AMP_MLA_NK    = 5;   // products with K, the last one has 8 channels
static constexpr int AMP_MLA_NV    = 8;   // products with V
static constexpr int AMP_MLA_NODES = 128; // counters of a user, enough for 80 blocks
static_assert(AMP_ATTN_COUNTERS >= 8*AMP_MLA_NODES, "a tree per user");

struct amp_mla_args {
    const char * q;            // F32 [streams][H][576]
    size_t       nbq, nbqs;
    const char * k;            // F16 [streams][cells][576]
    size_t       nbk1, nbks;
    const char * v;            // F16 [streams][cells][512]
    size_t       nbv1, nbvs;
    const half * mask;
    size_t       mask_stride;
    float *      dst;          // [streams][H][512]
    float *      part;         // [streams][blocks][16 G][512]
    float2 *     part_ms;      // [streams][blocks][16 G]: maximum, sum
    uint32_t *   count;        // [streams][AMP_MLA_NODES]
    int          strips, blocks, H;
    float        scale;
};

// all 16 rows of A, unlike amp_attn_mma
static __device__ __forceinline__ void amp_mla_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
#endif
}

struct amp_mla_tile { // what a lane needs of 16 cells
    uint4    k[2][2]; // cells g and g + 8, channels 32j + 8q .. +7 of the warp
    uint32_t kl[2];   // and 64 + 2q, 65 + 2q
    uint4    v[4];    // cells 2q, 2q + 1, 2q + 8, 2q + 9, channels 8g .. +7 of the warp
    half2    m;       // the mask of the two cells whose scores the lane adds up

    __device__ __forceinline__ void load(const amp_mla_args & a, const char * kh, const char * vh, const half * mh, const int t, const int g, const int q) {
        const int warp = threadIdx.y;
        const char * kt = kh + (size_t) t*16*a.nbk1 + warp*(AMP_MLA_DK/AMP_MLA_W)*sizeof(half);
        const char * vt = vh + (size_t) t*16*a.nbv1 + warp*(AMP_MLA_DV/AMP_MLA_W)*sizeof(half);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const char * kc = kt + (size_t) (g + 8*e)*a.nbk1;
            k[e][0] = __ldg((const uint4 *) kc + q);
            k[e][1] = __ldg((const uint4 *) kc + 4 + q);
            kl[e]   = __ldg((const uint32_t *) (kc + 128) + q);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            v[e] = __ldg((const uint4 *) (vt + (size_t) (2*q + (e & 1) + 8*(e >> 1))*a.nbv1) + g);
        }
        m = ((const half2 *) (mh + (size_t) t*16))[threadIdx.x & 7];
    }
    __device__ __forceinline__ void k_frag(const int e, const int s, uint32_t & b0, uint32_t & b1) const {
        b0 = s == 4 ? kl[e] : amp_word(k[e][s >> 1], 2*(s & 1));
        b1 = s == 4 ? 0u    : amp_word(k[e][s >> 1], 2*(s & 1) + 1);
    }
    __device__ __forceinline__ void v_frag(const int i, uint32_t & b0, uint32_t & b1) const {
        const uint32_t sel = (i & 1) ? 0x7632 : 0x5410;
        b0 = __byte_perm(amp_word(v[0], i >> 1), amp_word(v[1], i >> 1), sel);
        b1 = __byte_perm(amp_word(v[2], i >> 1), amp_word(v[3], i >> 1), sel);
    }
};

template <int G> // groups of 16 query heads
struct amp_mla_shared {
    float2 part[AMP_MLA_W][16*G][8]; // the warps' parts of the scores, two cells each
    half2  p[16*G][8];               // weights
    float  f[16*G];                  // what the results so far are to be multiplied with
    int    rose[AMP_MLA_W];          // a maximum of this warp's rows rose
    float2 ms[16*G];
    uint32_t met;
};

template <int G>
__launch_bounds__(32*AMP_MLA_W, 1)
static __global__ void amp_attn_mla_kernel(const amp_mla_args a) {
    constexpr int W = AMP_MLA_W;
    constexpr int R = 2*G; // rows whose scores a warp adds up
    const int st   = blockIdx.y;
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const bool lead = warp == 0 && lane == 0;
    __shared__ __align__(16) amp_mla_shared<G> sh;

    uint32_t qa[G][AMP_MLA_NK][4]; // rows g + 8h of group e: F16 of q*scale
#pragma unroll
    for (int e = 0; e < G; ++e) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = 16*e + 8*h + g;
            const float * x = (const float *) (a.q + st*a.nbqs + (size_t) (row < a.H ? row : 0)*a.nbq) + warp*(AMP_MLA_DK/W);
            const float scale = row < a.H ? a.scale : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float4 y = __ldg((const float4 *) (x + 32*(s >> 1) + 8*q + 4*(s & 1)));
                qa[e][s][h]     = amp_h2u(y.x*scale, y.y*scale);
                qa[e][s][2 + h] = amp_h2u(y.z*scale, y.w*scale);
            }
            const float2 y = __ldg((const float2 *) (x + 64 + 2*q));
            qa[e][4][h]     = amp_h2u(y.x*scale, y.y*scale);
            qa[e][4][2 + h] = 0;
        }
    }
    const char * kh = a.k + st*a.nbks;
    const char * vh = a.v + st*a.nbvs;
    const half * mh = a.mask + st*a.mask_stride;
    const int t0 = (int) ((int64_t) a.strips*b/a.blocks);
    const int t1 = (int) ((int64_t) a.strips*(b + 1)/a.blocks);

    float o[G][AMP_MLA_NV][4] = {}; // rows g and g + 8, columns 2q and 2q + 1 of product i
    const int  mrow = warp*R + (lane >> 3); // the row this lane adds up, cells 2 mc and 2 mc + 1
    const int  mc   = lane & 7;
    const bool adds = (lane >> 3) < R;
    float mx  = -INFINITY;
    float sum = 0.0f;
    amp_mla_tile next;
    if (t0 < t1) {
        next.load(a, kh, vh, mh, t0, g, q);
    }
    for (int t = t0; t < t1; ++t) {
        const amp_mla_tile c = next;
        if (t + 1 < t1) {
            next.load(a, kh, vh, mh, t + 1, g, q);
        }
        float s[2][G][4] = {};
#pragma unroll
        for (int j = 0; j < AMP_MLA_NK; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                uint32_t b0, b1;
                c.k_frag(e, j, b0, b1);
#pragma unroll
                for (int i = 0; i < G; ++i) {
                    amp_mla_mma(s[e][i], qa[i][j], b0, b1);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2*G; ++i) {
            sh.part[warp][8*i + g][q]     = make_float2(s[0][i >> 1][2*(i & 1)], s[0][i >> 1][2*(i & 1) + 1]);
            sh.part[warp][8*i + g][q + 4] = make_float2(s[1][i >> 1][2*(i & 1)], s[1][i >> 1][2*(i & 1) + 1]);
        }
        __syncthreads();
        if (adds) {
            float2 x = __half22float2(c.m);
            float2 y = sh.part[0][mrow][mc];
#pragma unroll
            for (int l = 1; l < W; ++l) {
                const float2 z = sh.part[l][mrow][mc];
                y.x += z.x;
                y.y += z.y;
            }
            x.x += y.x;
            x.y += y.y;
            float nm = fmaxf(fmaxf(x.x, x.y), mx);
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu >> (32 - 8*R), nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu >> (32 - 8*R), nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu >> (32 - 8*R), nm, 1));
            const bool  up = nm > mx;
            const float f  = !up ? 1.0f : mx == -INFINITY ? 0.0f : expf(mx - nm);
            sum *= f;
            mx = nm;
            if (nm == -INFINITY) {
                nm = 0.0f; // no visible cell yet: every weight is exp(-inf) = 0
            }
            x.x = expf(x.x - nm);
            x.y = expf(x.y - nm);
            sum += x.x + x.y;
            sh.p[mrow][mc] = make_half2(x.x, x.y);
            if (mc == 0) {
                sh.f[mrow] = f;
            }
            const bool any = __any_sync(0xffffffffu >> (32 - 8*R), up);
            if (lane == 0) {
                sh.rose[warp] = any;
            }
        }
        __syncthreads();
        const int4 * rose = (const int4 *) sh.rose;
        if (((rose[0].x | rose[0].y) | (rose[0].z | rose[0].w)) | ((rose[1].x | rose[1].y) | (rose[1].z | rose[1].w))) {
#pragma unroll
            for (int i = 0; i < 2*G; ++i) {
                const float f = sh.f[8*i + g];
#pragma unroll
                for (int j = 0; j < AMP_MLA_NV; ++j) {
                    o[i >> 1][j][2*(i & 1)]     *= f;
                    o[i >> 1][j][2*(i & 1) + 1] *= f;
                }
            }
        }
        uint32_t p[G][4];
#pragma unroll
        for (int i = 0; i < 2*G; ++i) {
            const half2 p0 = sh.p[8*i + g][q];
            const half2 p1 = sh.p[8*i + g][q + 4];
            memcpy(&p[i >> 1][i & 1],       &p0, sizeof(p0));
            memcpy(&p[i >> 1][2 + (i & 1)], &p1, sizeof(p1));
        }
#pragma unroll
        for (int j = 0; j < AMP_MLA_NV; ++j) {
            uint32_t b0, b1;
            c.v_frag(j, b0, b1);
#pragma unroll
            for (int i = 0; i < G; ++i) {
                amp_mla_mma(o[i][j], p[i], b0, b1);
            }
        }
    }
    if (adds) {
        sum += __shfl_xor_sync(0xffffffffu >> (32 - 8*R), sum, 4);
        sum += __shfl_xor_sync(0xffffffffu >> (32 - 8*R), sum, 2);
        sum += __shfl_xor_sync(0xffffffffu >> (32 - 8*R), sum, 1);
        if (mc == 0) {
            sh.ms[mrow] = make_float2(mx, sum);
        }
    }
    __syncthreads();
    float2 ms[2*G];
#pragma unroll
    for (int i = 0; i < 2*G; ++i) {
        ms[i] = sh.ms[8*i + g];
    }

    // values 8 (2q + u) + 4d .. of the warp's 64, row 8i + g
    const auto each = [&](float * to, const auto & f) {
#pragma unroll
        for (int i = 0; i < 2*G; ++i) {
            const int row = 8*i + g;
            if (row < a.H) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        const int k = 2*(i & 1) + u;
                        f(*((float4 *) (to + row*AMP_MLA_DV + warp*(AMP_MLA_DV/W)) + 2*(2*q + u) + d), i,
                          o[i >> 1][4*d][k], o[i >> 1][4*d + 1][k], o[i >> 1][4*d + 2][k], o[i >> 1][4*d + 3][k]);
                    }
                }
            }
        }
    };
    float *  const parts = a.part    + (size_t) st*a.blocks*16*G*AMP_MLA_DV;
    float2 * const pms   = a.part_ms + (size_t) st*a.blocks*16*G;
    uint32_t * node = a.count + st*AMP_MLA_NODES;
    for (int n = a.blocks, i = b; n > 1; node += (n + 1)/2, n = (n + 1)/2, i >>= 1) {
        if ((i ^ 1) >= n) {
            continue; // nobody to meet on this level
        }
        uint32_t * const at = node + (i >> 1);
        if (lead) {
            sh.met = *(volatile uint32_t *) at;
        }
        __syncthreads();
        uint32_t met = sh.met;
        if (met == 0) {
            each(parts + (size_t) b*16*G*AMP_MLA_DV, [&](float4 & to, int, const float x, const float y, const float z, const float w) { to = make_float4(x, y, z, w); });
            if (q == 0 && warp == 0) {
#pragma unroll
                for (int j = 0; j < 2*G; ++j) {
                    pms[b*16*G + 8*j + g] = ms[j];
                }
            }
            __threadfence();
            __syncthreads();
            if (lead) {
                sh.met = atomicExch(at, (uint32_t) b + 1);
            }
            __syncthreads();
            met = sh.met;
            if (met == 0) {
                return; // the other one adds this part
            }
        }
        __threadfence();
        __syncthreads();
        if (lead) {
            *(volatile uint32_t *) at = 0; // for the next launch
        }
        const bool low = (i & 1) == 0; // this block has the lower strips
        float fa[2*G], fb[2*G];
#pragma unroll
        for (int j = 0; j < 2*G; ++j) {
            const float2 y  = pms[(met - 1)*16*G + 8*j + g];
            const float  m  = fmaxf(ms[j].x, y.x);
            const float  f0 = ms[j].x == -INFINITY ? 0.0f : expf(ms[j].x - m);
            const float  f1 = y.x     == -INFINITY ? 0.0f : expf(y.x - m);
            fa[j] = low ? f0 : f1;
            fb[j] = low ? f1 : f0;
            ms[j] = make_float2(m, (low ? ms[j].y : y.y)*fa[j] + (low ? y.y : ms[j].y)*fb[j]);
        }
        each(parts + (size_t) (met - 1)*16*G*AMP_MLA_DV, [&](const float4 & from, const int j, float & x, float & y, float & z, float & w) {
            const float4 r = from;
            x = (low ? x : r.x)*fa[j] + (low ? r.x : x)*fb[j];
            y = (low ? y : r.y)*fa[j] + (low ? r.y : y)*fb[j];
            z = (low ? z : r.z)*fa[j] + (low ? r.z : z)*fb[j];
            w = (low ? w : r.w)*fa[j] + (low ? r.w : w)*fb[j];
        });
        __syncthreads();
    }
    float z[2*G];
#pragma unroll
    for (int j = 0; j < 2*G; ++j) {
        z[j] = ms[j].y > 0.0f ? 1.0f/ms[j].y : 0.0f; // no visible cell: zeros
    }
    each(a.dst + (size_t) st*a.H*AMP_MLA_DV, [&](float4 & to, const int j, const float x, const float y, const float u, const float w) {
        to = make_float4(x*z[j], y*z[j], u*z[j], w*z[j]);
    });
}

// 0 off, 1 any number of streams, 2 from two streams on (one stream is faster in the generic kernel: its tiles share the blocks better)
static int amp_attn_mla_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN_MLA");
        return e && *e ? atoi(e) : 0;
    }();
    return m;
}

bool ggml_cuda_amp_attn_mla_fits(const int device, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (amp_attn_mla_mode() <= 0 || (amp_attn_mla_mode() == 2 && dst->src[0]->ne[3] < 2) || !ampere_mma_available(cc) || cc < 800 || cc >= 890) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || M == nullptr || M->type != GGML_TYPE_F16) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // sinks, the fork's extra inputs
        }
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) { // 3: precision, the sums here are FP32
        const int32_t p = ggml_get_op_params_i32(dst, i);
        if (p != 0 && !(i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT)) {
            return false;
        }
    }
    const int64_t H = Q->ne[2], n_kv = K->ne[1], S = Q->ne[3]; // S: users with a cache of their own, one query token each
    if (Q->ne[0] != AMP_MLA_DK || K->ne[0] != AMP_MLA_DK || V->ne[0] != AMP_MLA_DV || Q->ne[1] != 1 || K->ne[2] != 1 || V->ne[2] != 1 || V->ne[1] != n_kv ||
            H < 2 || H > 32 || S < 1 || S > AMP_ATTN_COUNTERS/AMP_MLA_NODES || K->ne[3] != S || V->ne[3] != S || n_kv % 16 != 0 || n_kv < 256 || n_kv > (1 << 24) ||
            M->ne[0] < n_kv || M->ne[2] != 1 || M->ne[3] != S || M->nb[0] != sizeof(half) || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) ||
            V->nb[0] != sizeof(half) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uintptr_t al = (uintptr_t) Q->data | Q->nb[2] | (uintptr_t) dst->data | (uintptr_t) K->data | K->nb[1] | (uintptr_t) V->data | V->nb[1] |
        (S > 1 ? Q->nb[3] | K->nb[3] | V->nb[3] : 0);
    return al % 16 == 0 && ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 4 == 0;
}

void ggml_cuda_amp_attn_mla_run(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * out) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    const int64_t H = Q->ne[2], n_kv = K->ne[1], S = Q->ne[3];
    const int     G = H > 16 ? 2 : 1;
    amp_mla_args a{};
    a.q    = (const char *) Q->data;
    a.nbq  = Q->nb[2];
    a.nbqs = Q->nb[3];
    a.k    = (const char *) K->data;
    a.nbk1 = K->nb[1];
    a.nbks = K->nb[3];
    a.v    = (const char *) V->data;
    a.nbv1 = V->nb[1];
    a.nbvs = V->nb[3];
    a.mask = (const half *) M->data;
    a.mask_stride = M->nb[3]/sizeof(half);
    a.dst  = out;
    a.H    = (int) H;
    a.strips = (int) (n_kv/16);
    memcpy(&a.scale, dst->op_params, sizeof(float));
    // two strips and more a block: one is computed while the next one is on its way
    static const int per = [] { const char * e = getenv("GGML_CUDA_AMP_ATTN_MLA_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 0; }();
    const int64_t room = std::max<int64_t>(ggml_cuda_info().devices[ctx.device].nsm/S, 1);
    a.blocks = (int) std::min<int64_t>(std::min<int64_t>(per ? per : std::min<int64_t>(a.strips/2, 40), room), std::min<int64_t>(a.strips, 80));
    a.count  = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) S*a.blocks*16*G*(AMP_MLA_DV*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) S*a.blocks*16*G*AMP_MLA_DV*sizeof(float));
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, S, 1), dim3(32, AMP_MLA_W, 1), 0, ctx.stream());
    if (G == 2) {
        ggml_cuda_kernel_launch(amp_attn_mla_kernel<2>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_attn_mla_kernel<1>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ATTN_MLA] one-launch decode attention of a latent KV head (%d query heads, %d cells, %d stream(s), %d block(s) each); GGML_CUDA_AMP_ATTN_MLA=0 turns it off\n",
                (int) H, (int) n_kv, (int) S, a.blocks);
    }
}

bool ggml_cuda_amp_attn_mla_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_amp_attn_mla_fits(ctx.device, dst)) {
        return false;
    }
    ggml_cuda_amp_attn_mla_run(ctx, dst, (float *) dst->data);
    return true;
}
